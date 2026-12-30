//! The interactive TUI (port of `modes/interactive/interactive-mode.ts`).
//!
//! # How the pieces talk
//!
//! The TUI (`pi_tui::Tui`) is single-threaded and owns `Rc<RefCell<..>>` components, while
//! the agent runs on tokio worker threads. They are joined like this:
//!
//! ```text
//!  terminal keys ──► Tui::tick ──► input listener (app keys) ──► actions queue ─┐
//!                               └► focused Editor / Picker ──► take_events() ──┤
//!  agent + session events ──► UiSender (from any thread)            ───────────┤
//!  spawned tasks (prompt, compact, bash, tree) ──► same Sender ────────────────┤
//!                                                                               ▼
//!                                          InteractiveUi::step(): handle all, render
//! ```
//!
//! `step` is called in a loop on the main thread (inside `block_in_place`), so the UI
//! never blocks the agent and the agent never touches UI state directly.

use super::components::{
    AssistantMessageView, BashExecutionView, CompactionNoticeView, Expandable, Footer, SummaryView,
    ToolExecutionView, UserMessageView,
};
use super::picker::{Picker, PickerResult};
use super::theme::{set_theme_instance, theme, Theme};
use crate::config::VERSION;
use crate::keybindings::{label, load_and_install_keybindings};
use crate::modes::runtime::SessionRuntime;
use crate::session::{AgentSession, NavigateTreeOptions, SessionOptions};
use crate::session_events::{CompactionReason, SessionEvent};
use crate::session_manager::{session_entry_to_context_messages, SessionManager, SessionTreeNode};
use pi_agent::types::{AgentEvent, AgentMessage};
use pi_ai::types::{Content, StopReason};
use pi_ai::ThinkingLevel;
use pi_tui::tui::InputListenerResult;
use pi_tui::{
    shared, CombinedAutocompleteProvider, ComponentRef, Container, Editor, EditorOptions, Key,
    Loader, SelectItem, SlashCommand, Spacer, Terminal, Text, Tui,
};
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, VecDeque};
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Messages from other threads to the UI thread.
#[allow(clippy::large_enum_variant)]
pub enum UiMsg {
    Agent(AgentEvent),
    Session(SessionEvent),
    /// Output of a running `!command`.
    BashChunk(String),
    BashDone(Result<crate::bash_executor::BashResult, String>),
    /// A background task failed (prompt, compaction, navigation...).
    Error(String),
    /// A dim status line in the chat.
    Status(String),
    /// Tree navigation finished: rebuild the chat and maybe fill the editor.
    Navigated(Option<String>),
    /// A run that was started from the UI ended (prompt returned).
    PromptDone,
    /// 后台检测到更新的发布版本，用于在顶部标题行展示提示。
    UpdateAvailable(String),
    Sessions(u64, Vec<crate::session_manager::SessionInfo>),
}

/// App-level key actions (`app.*` keybindings), queued by the input listener.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Action {
    Interrupt,
    Clear,
    Exit,
    CycleThinking,
    CycleModelForward,
    CycleModelBackward,
    ToggleTools,
    ToggleThinking,
    FollowUp,
    SelectModel,
    Dequeue,
}

/// What an open picker is choosing.
#[derive(Debug, Clone, PartialEq, Eq)]
enum PickerKind {
    Model,
    ScopedModels,
    Thinking,
    Session,
    Tree,
    /// Second step of /tree: summarize the branch that is left?
    TreeSummary(String),
    Fork,
    Settings,
    Tools,
    Theme,
    Logout,
}

#[derive(PartialEq)]
struct MenuPreferences {
    efficiency: [bool; 6],
    tools: Vec<String>,
    transport: String,
}

const OPTIONAL_TOOLS: [(&str, &str); 5] = [
    ("grep", "Search file contents"),
    ("find", "Find files by pattern"),
    ("ls", "List directory contents"),
    ("codemode", "Run tools with JavaScript"),
    ("apply_patch", "Apply multi-file patches"),
];

/// Built-in slash commands (`BUILTIN_SLASH_COMMANDS`).
pub const BUILTIN_COMMANDS: &[(&str, &str)] = &[
    ("settings", "Open settings menu"),
    ("model", "Select model (opens selector UI)"),
    ("tree", "Navigate session tree (switch branches)"),
    ("thinking", "Set thinking level"),
    ("scoped-models", "Enable/disable models for Ctrl+P cycling"),
    (
        "export",
        "Export session (HTML default, or specify path: .html/.jsonl)",
    ),
    (
        "import",
        "Import a JSONL session, preserving its ID and working directory",
    ),
    ("share", "Share session as a secret GitHub gist"),
    ("bug", "Report a bug to the Pi developers"),
    ("copy", "Copy last agent message to clipboard"),
    ("name", "Set session display name"),
    ("session", "Show session info and stats"),
    ("changelog", "Show changelog entries"),
    ("hotkeys", "Show all keyboard shortcuts"),
    ("fork", "Create a new fork from a previous user message"),
    (
        "clone",
        "Duplicate the current session at the current position",
    ),
    ("trust", "Save project trust decision for future sessions"),
    ("login", "Configure provider authentication"),
    ("logout", "Remove provider authentication"),
    ("new", "Start a new session"),
    ("compact", "Manually compact the session context"),
    ("resume", "Resume another session"),
    (
        "reload",
        "Reload settings, keybindings, skills, prompts, themes, and context files (restart to reload extensions)",
    ),
    ("quit", "Quit pi-rs"),
];

/// Options for [`run_interactive_mode`].
#[derive(Default)]
pub struct InteractiveOptions {
    pub initial_message: Option<String>,
    pub scoped_model_patterns: Option<Vec<String>>,
    pub initial_images: Vec<pi_ai::ImageContent>,
    /// Extra prompts sent after the first (`pi "a" "b"`).
    pub messages: Vec<String>,
    /// Open the session picker first (`--resume`).
    pub resume_picker: bool,
    /// 启动时后台检查 GitHub 最新发行版（单测默认为 `false`，真实交互模式按全局设置传入）。
    pub check_for_updates: bool,
}

struct QueuedPrompt {
    id: u64,
    text: String,
    kind: &'static str,
}

/// The whole interactive UI. Driven by [`InteractiveUi::step`].
pub struct InteractiveUi {
    tui: Tui,
    rt: Arc<SessionRuntime>,
    handle: tokio::runtime::Handle,
    tasks: crate::modes::BackgroundTasks,
    tx: UiSender,
    scoped_model_patterns: Option<Vec<String>>,
    theme: Arc<Theme>,
    theme_setting: String,

    header: Rc<RefCell<Text>>,
    chat: Rc<RefCell<Container>>,
    pending: Rc<RefCell<Container>>,
    status: Rc<RefCell<Container>>,
    editor_slot: Rc<RefCell<Container>>,
    editor: Rc<RefCell<Editor>>,
    footer: Rc<RefCell<Footer>>,

    actions: Rc<RefCell<VecDeque<Action>>>,
    session_list_generation: u64,
    picker_open: Rc<Cell<bool>>,
    menu_baseline: Option<(std::sync::Weak<AgentSession>, MenuPreferences)>,
    picker: Option<(PickerKind, Rc<RefCell<Picker>>)>,

    streaming: Option<Rc<RefCell<AssistantMessageView>>>,
    pending_tools: HashMap<String, Rc<RefCell<ToolExecutionView>>>,
    expandables: Vec<Rc<RefCell<dyn Expandable>>>,
    assistant_views: Vec<Rc<RefCell<AssistantMessageView>>>,
    pending_prompts: usize,
    running_bash: Option<Rc<RefCell<BashExecutionView>>>,
    loader: Option<Rc<RefCell<Loader>>>,
    last_status: Option<ComponentRef>,
    /// Steering/follow-up texts not yet delivered (shown above the editor).
    queued: Vec<QueuedPrompt>,
    next_prompt_id: u64,
    /// 只存 ID，避免同文消息互相误删。
    compaction_queue: Vec<u64>,

    tool_expanded: bool,
    hide_thinking: bool,
    border_key: &'static str,
    last_escape: Option<Instant>,
    last_ctrl_c: Option<Instant>,
    live_compaction_notice_tokens: Option<u64>,
    available_update: Option<String>,
    exit: bool,
}

#[derive(Default)]
struct UiInbox {
    session_generation: u64,
    queue: VecDeque<UiMsg>,
}

/// 订阅回调与异步任务在创建时绑定实例代号；同一会话重载也产生新代号。
#[derive(Clone, Default)]
struct UiSender {
    inbox: Arc<Mutex<UiInbox>>,
    generation: u64,
}

impl UiSender {
    fn current(&self) -> Self {
        Self {
            inbox: self.inbox.clone(),
            generation: self.inbox.lock().unwrap().session_generation,
        }
    }

    fn send(&self, msg: UiMsg) -> Result<(), ()> {
        let mut inbox = self.inbox.lock().unwrap();
        if self.generation != inbox.session_generation {
            return Err(());
        }
        // 只合并相邻的可替换快照，Start/End、工具、错误等均构成顺序边界。
        match (inbox.queue.back_mut(), msg) {
            (
                Some(last @ UiMsg::Agent(AgentEvent::MessageUpdate { .. })),
                next @ UiMsg::Agent(AgentEvent::MessageUpdate { .. }),
            ) => *last = next,
            (Some(UiMsg::BashChunk(tail)), UiMsg::BashChunk(chunk)) => {
                super::components::append_bash_tail(tail, &chunk);
            }
            (_, other) => inbox.queue.push_back(other),
        }
        Ok(())
    }
}

fn binder(tx: UiSender) -> impl Fn(&Arc<AgentSession>) -> (u64, u64) + Send + Sync {
    move |s| {
        {
            let mut inbox = tx.inbox.lock().unwrap();
            inbox.session_generation += 1;
            inbox.queue.clear();
        }
        let a_tx = tx.current();
        let b_tx = a_tx.clone();
        let a = s.subscribe(move |e| {
            let _ = a_tx.send(UiMsg::Agent(e.clone()));
        });
        let b = s.events.subscribe(move |e| {
            let _ = b_tx.send(UiMsg::Session(e.clone()));
        });
        (a, b)
    }
}

impl InteractiveUi {
    pub fn new(
        terminal: Box<dyn Terminal>,
        template: SessionOptions,
        session: AgentSession,
        handle: tokio::runtime::Handle,
    ) -> Self {
        let tx = UiSender::default();
        let rt = SessionRuntime::new(template, session, binder(tx.clone()));
        let theme = theme();
        let s = rt.session();
        let key_warning = load_and_install_keybindings(&s.agent_dir);
        let hide_thinking = s.settings.read().hide_thinking_block();

        let mut tui = Tui::new(terminal);
        let header = shared(Text::new(header_text(&theme), 1, 1));
        let chat = shared(Container::new());
        let pending = shared(Container::new());
        let status = shared(Container::new());
        let editor_slot = shared(Container::new());
        let mut ed = Editor::new(
            theme.editor_theme(),
            EditorOptions {
                padding_x: 1,
                autocomplete_max_visible: 8,
            },
        );
        ed.set_size_handle(tui.size_handle());
        let editor = shared(ed);
        editor_slot.borrow_mut().add_child(editor.clone());
        let footer = shared(Footer::new(&theme, s.clone()));

        tui.add_child(header.clone());
        tui.add_child(chat.clone());
        tui.add_child(pending.clone());
        tui.add_child(status.clone());
        tui.add_child(editor_slot.clone());
        tui.add_child(footer.clone());
        tui.set_focus(Some(editor.clone()));

        let actions = Rc::new(RefCell::new(VecDeque::new()));
        let picker_open = Rc::new(Cell::new(false));
        Self::install_key_listener(&mut tui, &actions, &picker_open, &editor);

        let mut ui = InteractiveUi {
            tui,
            rt,
            handle,
            tasks: Default::default(),
            tx: tx.current(),
            scoped_model_patterns: None,
            theme,
            theme_setting: s
                .settings
                .read()
                .theme()
                .unwrap_or_else(|| super::theme::SYSTEM_THEME_NAME.into()),
            header,
            chat,
            pending,
            status,
            editor_slot,
            editor,
            footer,
            actions,
            picker_open,
            session_list_generation: 0,
            picker: None,
            menu_baseline: None,
            streaming: None,
            pending_tools: HashMap::new(),
            expandables: Vec::new(),
            assistant_views: Vec::new(),
            pending_prompts: 0,
            running_bash: None,
            loader: None,
            last_status: None,
            queued: Vec::new(),
            next_prompt_id: 0,
            compaction_queue: Vec::new(),
            tool_expanded: false,
            hide_thinking,
            border_key: "",
            last_escape: None,
            last_ctrl_c: None,
            live_compaction_notice_tokens: None,
            available_update: None,
            exit: false,
        };
        ui.setup_autocomplete();
        ui.update_editor_border();
        ui.render_session(true);
        if let Some(warning) = key_warning {
            ui.show_warning(&warning);
        }
        ui
    }

    /// App keys are caught before the focused component sees them (what `CustomEditor`
    /// does in the original). Keys the editor needs (escape closing autocomplete) pass.
    fn install_key_listener(
        tui: &mut Tui,
        actions: &Rc<RefCell<VecDeque<Action>>>,
        picker_open: &Rc<Cell<bool>>,
        editor: &Rc<RefCell<Editor>>,
    ) {
        let actions = actions.clone();
        let picker_open = picker_open.clone();
        let editor = editor.clone();
        tui.add_input_listener(move |key: &Key| {
            if picker_open.get() || key.is_release() {
                return InputListenerResult::Pass;
            }
            let kb = pi_tui::get_keybindings();
            let bound = |id| kb.matches(key.raw(), id);
            let action = if bound("app.interrupt") {
                let ed = editor.borrow();
                if ed.is_showing_autocomplete() || ed.is_in_jump_mode() {
                    return InputListenerResult::Pass;
                }
                Action::Interrupt
            } else if bound("app.clear") {
                Action::Clear
            } else if bound("app.exit") {
                if !editor.borrow().text().is_empty() {
                    return InputListenerResult::Pass;
                }
                Action::Exit
            } else if bound("app.thinking.cycle") {
                Action::CycleThinking
            } else if bound("app.model.cycleBackward") {
                Action::CycleModelBackward
            } else if bound("app.model.cycleForward") {
                Action::CycleModelForward
            } else if bound("app.tools.expand") {
                Action::ToggleTools
            } else if bound("app.thinking.toggle") {
                Action::ToggleThinking
            } else if bound("app.message.followUp") {
                Action::FollowUp
            } else if bound("app.model.select") {
                Action::SelectModel
            } else if bound("app.message.dequeue") {
                Action::Dequeue
            } else {
                return InputListenerResult::Pass;
            };
            // 全局动作均为单次触发；未绑定的按键仍交给焦点组件处理连发。
            if !key.is_repeat() {
                actions.borrow_mut().push_back(action);
            }
            InputListenerResult::Consume
        });
    }

    fn session(&self) -> Arc<AgentSession> {
        self.rt.session()
    }

    /// Slash commands plus `/skill:name` for each loaded skill, and file path completion.
    fn setup_autocomplete(&mut self) {
        let s = self.session();
        let mut commands: Vec<SlashCommand> = BUILTIN_COMMANDS
            .iter()
            .map(|(n, d)| SlashCommand::new(*n).with_description(*d))
            .collect();
        for (_, command) in s.extensions.commands() {
            commands.push(
                SlashCommand::new(command.name)
                    .with_description(command.description.unwrap_or_default()),
            );
        }
        for template in &s.templates {
            let mut cmd = SlashCommand::new(&template.name).with_description(&template.description);
            if let Some(hint) = &template.argument_hint {
                cmd = cmd.with_argument_hint(hint);
            }
            commands.push(cmd);
        }
        if s.settings.read().enable_skill_commands() {
            for sk in &s.skills {
                commands.push(
                    SlashCommand::new(format!("skill:{}", sk.name))
                        .with_description(&sk.description),
                );
            }
        }
        let mut names = std::collections::HashSet::new();
        commands.retain(|cmd| names.insert(cmd.name.clone()));
        let cwd = s.session_manager.lock().unwrap().cwd().to_string();
        self.editor
            .borrow_mut()
            .set_autocomplete_provider(Box::new(CombinedAutocompleteProvider::new(commands, cwd)));
    }

    /// The editor border shows the thinking level (or bash mode for `!` input).
    fn update_editor_border(&mut self) {
        let text = self.editor.borrow().text();
        let key = if text.starts_with('!') {
            "bashMode"
        } else {
            Theme::thinking_border_token(self.session().thinking_level())
        };
        if key != self.border_key {
            self.border_key = key;
            let mut et = self.theme.editor_theme();
            et.border_color = self.theme.fg_fn(key);
            self.editor.borrow_mut().set_theme(et);
            self.tui.request_render();
        }
    }

    // -----------------------------------------------------------------------
    // Main loop
    // -----------------------------------------------------------------------

    /// Start the terminal, then process input and events until the user quits.
    pub fn run(&mut self, opts: InteractiveOptions) -> std::io::Result<()> {
        self.start(opts)?;
        while self.step(Duration::from_millis(16)) {}
        self.shutdown();
        self.handle.block_on(self.tasks.drain());
        Ok(())
    }

    pub fn start(&mut self, opts: InteractiveOptions) -> std::io::Result<()> {
        self.scoped_model_patterns = opts.scoped_model_patterns;
        self.tui.start()?;
        self.tui.request_full_render();
        if opts.check_for_updates {
            let agent_dir = self.session().agent_dir.clone();
            let tx = self.tx.clone();
            self.handle.spawn(async move {
                if let Some(latest) =
                    crate::self_update::check_for_update_background(agent_dir).await
                {
                    let _ = tx.send(UiMsg::UpdateAvailable(latest));
                }
            });
        }
        if opts.resume_picker {
            self.open_session_picker();
        }
        let mut prompts = Vec::new();
        if let Some(text) = opts.initial_message {
            prompts.push((text, opts.initial_images));
        }
        prompts.extend(opts.messages.into_iter().map(|m| (m, Vec::new())));
        if !prompts.is_empty() {
            self.send_prompts(prompts);
        }
        Ok(())
    }

    // 必须在下一键派发前完成编辑器与选择器之间的焦点转换。
    fn flush_ui_transitions(&mut self) {
        while !self.exit {
            let a = self.actions.borrow_mut().pop_front();
            match a {
                Some(a) => self.handle_action(a),
                None => break,
            }
        }

        if self.exit {
            return;
        }
        // 编辑器提交。
        let error = self.editor.borrow_mut().take_submit_error();
        if let Some(error) = error {
            self.show_error(error);
        }
        let events = self.editor.borrow_mut().take_events();
        for pi_tui::EditorEvent::Submit(text) in events {
            self.handle_submit(text);
            if self.exit {
                return;
            }
        }

        // 选择器结果。
        if let Some((kind, p)) = self.picker.clone() {
            let r = p.borrow_mut().take_result();
            if let Some(r) = r {
                if kind != PickerKind::ScopedModels || r == PickerResult::Cancelled {
                    self.close_picker();
                }
                self.handle_picker_result(kind, r);
                self.apply_pending_preferences();
            }
        }
    }

    /// 每帧限制事件数量，避免连续输入使后台消息与重绘饥饿。
    pub fn step(&mut self, timeout: Duration) -> bool {
        const MAX_EVENTS_PER_STEP: usize = 256;
        self.flush_ui_transitions();
        for i in 0..MAX_EVENTS_PER_STEP {
            if self.exit || !self.tui.poll_and_handle_one((i == 0).then_some(timeout)) {
                break;
            }
            self.flush_ui_transitions();
        }

        // 后台任务消息。
        for _ in 0..MAX_EVENTS_PER_STEP {
            let msg = self.tx.inbox.lock().unwrap().queue.pop_front();
            let Some(msg) = msg else { break };
            self.handle_msg(msg);
            self.tui.request_render();
        }

        self.apply_pending_preferences();
        // 刷新加载动画。
        let mut tick = false;
        if let Some(l) = &self.loader {
            tick |= l.borrow_mut().tick();
        }
        if let Some(b) = &self.running_bash {
            tick |= b.borrow_mut().tick();
        }
        if tick {
            self.tui.request_render();
        }
        self.update_editor_border();
        self.tui.render_if_needed();
        !self.exit
    }

    pub fn shutdown(&mut self) {
        self.tasks.stop(&self.session());
        self.tui.stop();
    }

    /// Whether the agent is idle (for tests).
    pub fn is_idle(&self) -> bool {
        let s = self.session();
        self.pending_prompts == 0
            && !s.run_busy()
            && !s.is_streaming()
            && !s.is_compacting()
            && self.running_bash.is_none()
    }

    // -----------------------------------------------------------------------
    // Chat helpers
    // -----------------------------------------------------------------------

    fn add_chat(&mut self, c: ComponentRef) {
        self.chat.borrow_mut().add_child(c);
        self.last_status = None;
    }

    fn add_spacer_if_needed(&mut self) {
        if !self.chat.borrow().is_empty() {
            self.chat.borrow_mut().add_child(shared(Spacer::new(1)));
        }
    }

    /// A dim status line; consecutive ones replace each other (`showStatus`).
    fn show_status(&mut self, text: &str) {
        let line: ComponentRef = shared(Text::new(self.theme.fg("dim", text), 1, 0));
        let mut chat = self.chat.borrow_mut();
        if let Some(prev) = &self.last_status {
            let n = chat.len();
            if n >= 1 && pi_tui::tui::same_component(&chat.children()[n - 1], prev) {
                chat.remove_child(prev);
            } else {
                chat.add_child(shared(Spacer::new(1)));
            }
        } else {
            chat.add_child(shared(Spacer::new(1)));
        }
        chat.add_child(line.clone());
        drop(chat);
        self.last_status = Some(line);
        self.tui.request_render();
    }

    fn show_error(&mut self, text: &str) {
        let t = self.theme.fg("error", &format!("Error: {text}"));
        self.add_chat(shared(Spacer::new(1)));
        self.add_chat(shared(Text::new(t, 1, 0)));
        self.tui.request_render();
    }

    fn show_warning(&mut self, text: &str) {
        let t = self.theme.fg("warning", text);
        self.add_chat(shared(Spacer::new(1)));
        self.add_chat(shared(Text::new(t, 1, 0)));
        self.tui.request_render();
    }

    /// Multi-line info block (session info, hotkeys).
    fn show_info(&mut self, lines: &[String]) {
        self.add_chat(shared(Spacer::new(1)));
        self.add_chat(shared(Text::new(lines.join("\n"), 1, 0)));
        self.tui.request_render();
    }

    fn set_loader(&mut self, message: &str) {
        self.clear_loader();
        let mut l = Loader::new(
            self.theme.fg_fn("accent"),
            self.theme.fg_fn("muted"),
            message,
        );
        l.start();
        let l = shared(l);
        self.status.borrow_mut().add_child(l.clone());
        self.loader = Some(l);
    }

    fn clear_loader(&mut self) {
        self.status.borrow_mut().clear();
        self.loader = None;
    }

    fn enqueue(&mut self, text: String, kind: &'static str) {
        self.next_prompt_id += 1;
        let id = self.next_prompt_id;
        if kind == "Queued" {
            self.compaction_queue.push(id);
        }
        self.queued.push(QueuedPrompt { id, text, kind });
    }

    fn take_compaction_queue(&mut self) -> Vec<String> {
        let ids = std::mem::take(&mut self.compaction_queue);
        let mut texts = Vec::new();
        self.queued.retain_mut(|q| {
            if ids.binary_search(&q.id).is_err() {
                return true;
            }
            texts.push(std::mem::take(&mut q.text));
            false
        });
        texts
    }

    fn restore_draft(&mut self, mut texts: Vec<String>) {
        if !texts.is_empty() {
            let draft = self.editor.borrow_mut().take_expanded_text();
            let draft = match draft {
                Ok(text) => text,
                Err(error) => {
                    for text in texts {
                        self.enqueue(text, "Draft");
                    }
                    self.refresh_pending();
                    self.show_error(error);
                    return;
                }
            };
            if !draft.is_empty() {
                texts.push(draft);
            }
            self.editor.borrow_mut().set_text(&texts.join("\n\n"));
        }
        self.refresh_pending();
    }

    fn dequeue(&mut self) -> bool {
        let (steer, follow) = self.session().clear_queue();
        let mut steer = steer.into_iter();
        let mut follow = follow.into_iter();
        let mut texts = Vec::new();
        for q in self.queued.drain(..) {
            let text = match q.kind {
                "Queued" | "Draft" => Some(q.text),
                "Steering" => steer.next(),
                _ => follow.next(),
            };
            texts.extend(text);
        }
        self.compaction_queue.clear();
        texts.extend(steer.chain(follow));
        let restored = !texts.is_empty();
        self.restore_draft(texts);
        restored
    }

    fn refresh_pending(&mut self) {
        let mut p = self.pending.borrow_mut();
        p.clear();
        for QueuedPrompt { text, kind, .. } in &self.queued {
            let line = format!(
                "{} {}",
                self.theme.fg("dim", &format!("{kind}:")),
                self.theme.fg("muted", text)
            );
            p.add_child(shared(pi_tui::TruncatedText::new(line, 1, 0)));
        }
    }

    fn add_tool_view(
        &mut self,
        name: &str,
        id: &str,
        args: serde_json::Value,
    ) -> Rc<RefCell<ToolExecutionView>> {
        let v = shared(ToolExecutionView::new(&self.theme, name, id, args));
        v.borrow_mut().set_expanded(self.tool_expanded);
        self.add_chat(v.clone());
        self.expandables.push(v.clone());
        self.pending_tools.insert(id.to_string(), v.clone());
        v
    }

    fn add_message(&mut self, m: &AgentMessage, populate_history: bool) {
        match m {
            AgentMessage::User(u) => {
                let text = u.content.text();
                if text.is_empty() {
                    return;
                }
                self.add_spacer_if_needed();
                self.add_chat(shared(UserMessageView::new(&text, &self.theme)));
                if populate_history {
                    self.editor.borrow_mut().add_to_history(&text);
                }
            }
            AgentMessage::Assistant(a) => {
                let v = shared(AssistantMessageView::new(&self.theme, self.hide_thinking));
                v.borrow_mut().update(a.clone());
                self.add_chat(v.clone());
                self.assistant_views.push(v);
            }
            AgentMessage::BashExecution(b) => {
                let v = shared(BashExecutionView::new(
                    &self.theme,
                    &b.command,
                    b.exclude_from_context.unwrap_or(false),
                ));
                {
                    let mut vb = v.borrow_mut();
                    vb.append_output(&b.output);
                    vb.set_complete(
                        b.exit_code,
                        b.cancelled,
                        b.truncated,
                        b.full_output_path.clone(),
                    );
                    vb.set_expanded(self.tool_expanded);
                }
                self.add_chat(v.clone());
                self.expandables.push(v);
            }
            AgentMessage::CompactionSummary(c) => {
                self.add_chat(shared(Spacer::new(1)));
                let v = shared(SummaryView::compaction(
                    &self.theme,
                    &c.summary,
                    c.tokens_before,
                ));
                v.borrow_mut().set_expanded(self.tool_expanded);
                self.add_chat(v.clone());
                self.expandables.push(v);
            }
            AgentMessage::BranchSummary(b) => {
                self.add_chat(shared(Spacer::new(1)));
                let v = shared(SummaryView::branch(&self.theme, &b.summary));
                v.borrow_mut().set_expanded(self.tool_expanded);
                self.add_chat(v.clone());
                self.expandables.push(v);
            }
            AgentMessage::Custom(c) if c.display => {
                let label = self.theme.fg(
                    "customMessageLabel",
                    &format!("\x1b[1m[{}]\x1b[22m", c.custom_type),
                );
                let body = self.theme.fg("customMessageText", &c.content.text());
                self.add_chat(shared(Spacer::new(1)));
                let bg = self.theme.bg_fn("customMessageBg");
                self.add_chat(shared(Text::with_bg(
                    format!("{label}\n\n{body}"),
                    1,
                    1,
                    bg,
                )));
            }
            _ => {}
        }
    }

    /// Rebuild the chat from the session's current branch (startup, after compaction,
    /// resume, tree navigation).
    fn render_session(&mut self, populate_history: bool) {
        if populate_history {
            self.live_compaction_notice_tokens = None;
        }
        self.chat.borrow_mut().clear();
        if let Some(tokens) = self.live_compaction_notice_tokens {
            self.add_chat(shared(Spacer::new(1)));
            self.add_chat(shared(CompactionNoticeView::new(&self.theme, tokens)));
        }
        self.expandables.clear();
        self.assistant_views.clear();
        self.pending_tools.clear();
        self.streaming = None;
        self.last_status = None;
        let s = self.session();
        let messages: Vec<AgentMessage> = {
            let sm = s.session_manager.lock().unwrap();
            sm.build_context_entries()
                .into_iter()
                .flat_map(session_entry_to_context_messages)
                .collect()
        };
        let mut tools: HashMap<String, Rc<RefCell<ToolExecutionView>>> = HashMap::new();
        for m in &messages {
            match m {
                AgentMessage::Assistant(a) => {
                    self.add_message(m, populate_history);
                    for c in &a.content {
                        if let Content::ToolCall(tc) = c {
                            let v = self.add_tool_view(&tc.name, &tc.id, tc.arguments.clone());
                            if matches!(a.stop_reason, StopReason::Aborted | StopReason::Error) {
                                let msg = if a.stop_reason == StopReason::Aborted {
                                    "Operation aborted".to_string()
                                } else {
                                    a.error_message.clone().unwrap_or_else(|| "Error".into())
                                };
                                v.borrow_mut().update_result(
                                    pi_agent::types::AgentToolResult {
                                        content: vec![Content::text(msg)],
                                        ..Default::default()
                                    },
                                    true,
                                    false,
                                    None,
                                );
                            } else {
                                tools.insert(tc.id.clone(), v);
                            }
                        }
                    }
                }
                AgentMessage::ToolResult(r) => {
                    if let Some(v) = tools.remove(&r.tool_call_id) {
                        v.borrow_mut().update_result(
                            pi_agent::types::AgentToolResult {
                                content: r.content.clone(),
                                details: r.details.clone().unwrap_or_default(),
                                is_error: r.is_error,
                                terminate: false,
                            },
                            r.is_error,
                            false,
                            r.duration_ms,
                        );
                    }
                }
                _ => self.add_message(m, populate_history),
            }
        }
        self.pending_tools.clear();
        self.footer.borrow_mut().set_session(s);
        self.tui.request_full_render();
    }

    // -----------------------------------------------------------------------
    // Agent and session events
    // -----------------------------------------------------------------------

    fn handle_msg(&mut self, msg: UiMsg) {
        match msg {
            UiMsg::Agent(e) => self.handle_agent_event(e),
            UiMsg::Session(e) => self.handle_session_event(e),
            UiMsg::BashChunk(c) => {
                if let Some(b) = &self.running_bash {
                    b.borrow_mut().append_output(&c);
                }
            }
            UiMsg::BashDone(r) => {
                if let Some(b) = self.running_bash.take() {
                    match r {
                        Ok(r) => {
                            let mut view = b.borrow_mut();
                            view.replace_output(&r.output);
                            view.set_complete(
                                r.exit_code,
                                r.cancelled,
                                r.truncated,
                                r.full_output_path,
                            );
                            if let Some(error) = r.full_output_error {
                                self.show_warning(&error);
                            }
                        }
                        Err(e) => {
                            b.borrow_mut().set_complete(Some(1), false, false, None);
                            self.show_error(&e);
                        }
                    }
                }
            }
            UiMsg::Error(e) => {
                self.clear_loader();
                self.show_error(&e);
            }
            UiMsg::Status(s) => self.show_status(&s),
            UiMsg::Navigated(text) => {
                self.live_compaction_notice_tokens = None;
                self.clear_loader();
                self.render_session(false);
                if let Some(t) = text {
                    self.editor.borrow_mut().set_text(&t);
                }
                self.show_status("Navigated to selected point");
            }
            UiMsg::PromptDone => self.pending_prompts = self.pending_prompts.saturating_sub(1),
            UiMsg::Sessions(generation, items) => {
                if generation == self.session_list_generation
                    && matches!(self.picker, Some((PickerKind::Session, _)))
                {
                    self.close_picker();
                    self.show_sessions(items);
                }
            }
            UiMsg::UpdateAvailable(latest) => {
                self.available_update = Some(latest);
                self.refresh_header();
            }
        }
    }

    fn handle_agent_event(&mut self, e: AgentEvent) {
        match e {
            AgentEvent::AgentStart => {
                self.set_loader("Working... (escape to interrupt)");
            }
            AgentEvent::MessageStart { message } => match &message {
                AgentMessage::User(u) => {
                    // A queued steering/follow-up message was delivered.
                    let text = u.content.text();
                    if let Some(i) = self
                        .queued
                        .iter()
                        .position(|q| q.kind != "Queued" && q.text == text)
                    {
                        self.queued.remove(i);
                        self.refresh_pending();
                    }
                    self.add_message(&message, false);
                }
                AgentMessage::Assistant(a) => {
                    let v = shared(AssistantMessageView::new(&self.theme, self.hide_thinking));
                    v.borrow_mut().update(a.clone());
                    self.add_chat(v.clone());
                    self.assistant_views.push(v.clone());
                    self.streaming = Some(v);
                }
                AgentMessage::Custom(_) => self.add_message(&message, false),
                _ => {}
            },
            AgentEvent::MessageUpdate { message, .. } => {
                if let AgentMessage::Assistant(a) = message {
                    if let Some(v) = &self.streaming {
                        v.borrow_mut().update(a.clone());
                    }
                    // Tool calls appear as soon as the model starts streaming them.
                    for c in &a.content {
                        if let Content::ToolCall(tc) = c {
                            match self.pending_tools.get(&tc.id) {
                                Some(v) => v.borrow_mut().update_args(tc.arguments.clone()),
                                None => {
                                    self.add_tool_view(&tc.name, &tc.id, tc.arguments.clone());
                                }
                            }
                        }
                    }
                }
            }
            AgentEvent::MessageEnd { message } => {
                if let AgentMessage::Assistant(a) = message {
                    if let Some(v) = self.streaming.take() {
                        v.borrow_mut().update(a.clone());
                    }
                    for c in &a.content {
                        if let Content::ToolCall(tc) = c {
                            if let Some(view) = self.pending_tools.get(&tc.id) {
                                view.borrow_mut().update_args(tc.arguments.clone());
                            } else {
                                self.add_tool_view(&tc.name, &tc.id, tc.arguments.clone());
                            }
                        }
                    }
                    // A failed or aborted response never runs its tool calls.
                    if matches!(a.stop_reason, StopReason::Aborted | StopReason::Error) {
                        let msg = if a.stop_reason == StopReason::Aborted {
                            "Operation aborted".to_string()
                        } else {
                            a.error_message.clone().unwrap_or_else(|| "Error".into())
                        };
                        for (_, v) in self.pending_tools.drain() {
                            v.borrow_mut().update_result(
                                pi_agent::types::AgentToolResult {
                                    content: vec![Content::text(msg.clone())],
                                    ..Default::default()
                                },
                                true,
                                false,
                                None,
                            );
                        }
                    }
                }
            }
            AgentEvent::ToolExecutionStart {
                tool_call_id,
                tool_name,
                args,
            } => {
                if let Some(view) = self.pending_tools.get(&tool_call_id) {
                    view.borrow_mut().update_args(args);
                } else {
                    self.add_tool_view(&tool_name, &tool_call_id, args);
                }
            }
            AgentEvent::ToolExecutionUpdate {
                tool_call_id,
                partial_result,
                ..
            } => {
                if let Some(v) = self.pending_tools.get(&tool_call_id) {
                    v.borrow_mut()
                        .update_result(partial_result, false, true, None);
                }
            }
            AgentEvent::ToolExecutionEnd {
                tool_call_id,
                result,
                is_error,
                duration_ms,
                ..
            } => {
                if let Some(v) = self.pending_tools.remove(&tool_call_id) {
                    v.borrow_mut()
                        .update_result(result, is_error, false, duration_ms);
                }
            }
            AgentEvent::AgentEnd { .. } => {
                self.clear_loader();
                self.streaming = None;
                self.pending_tools.clear();
            }
            AgentEvent::TurnStart | AgentEvent::TurnEnd { .. } => {}
        }
    }

    fn handle_session_event(&mut self, e: SessionEvent) {
        match e {
            SessionEvent::CompactionStart { reason } => {
                let label = match reason {
                    CompactionReason::Manual => "Compacting context...",
                    CompactionReason::Threshold => "Auto-compacting...",
                    CompactionReason::Overflow => "Context overflow detected, compacting...",
                };
                self.set_loader(&format!("{label} (escape to cancel)"));
            }
            SessionEvent::CompactionEnd {
                result,
                aborted,
                will_retry,
                error_message,
                ..
            } => {
                let failed = aborted || error_message.is_some() || result.is_none();
                let continuing = !failed && (self.session().is_streaming() || will_retry);
                if continuing {
                    self.set_loader("Working... (escape to interrupt)");
                } else {
                    self.clear_loader();
                }
                if aborted {
                    self.show_status("Compaction cancelled");
                } else if let Some(e) = error_message {
                    self.show_error(&e);
                } else if let Some(result) = result {
                    self.live_compaction_notice_tokens = Some(result.tokens_before);
                    self.render_session(false);
                }
                let queued = self.take_compaction_queue();
                if failed {
                    self.restore_draft(queued);
                    return;
                }
                for text in queued {
                    if continuing {
                        if let Err(e) = self.session().steer(&text, vec![]) {
                            self.restore_draft(vec![text]);
                            self.show_error(&e);
                            continue;
                        }
                        self.enqueue(text, "Steering");
                    } else {
                        self.send_prompt(text, vec![]);
                    }
                }
                self.refresh_pending();
            }
            SessionEvent::AutoRetryStart {
                attempt,
                max_attempts,
                delay_ms,
                ..
            } => {
                self.set_loader(&format!(
                    "Retrying ({attempt}/{max_attempts}) in {}s... (escape to cancel)",
                    delay_ms.div_ceil(1000)
                ));
            }
            SessionEvent::AutoRetryEnd {
                success,
                attempt,
                final_error,
            } => {
                if !success {
                    self.clear_loader();
                    self.show_error(&format!(
                        "Retry failed after {attempt} attempts: {}",
                        final_error.unwrap_or_else(|| "Unknown error".into())
                    ));
                }
            }
            SessionEvent::SummarizationRetryScheduled {
                attempt,
                max_attempts,
                ..
            } => self.show_status(&format!(
                "Summary request failed, retrying ({attempt}/{max_attempts})..."
            )),
            SessionEvent::SummarizationRetryFinished => {}
        }
    }

    // -----------------------------------------------------------------------
    // Keys
    // -----------------------------------------------------------------------

    fn handle_action(&mut self, a: Action) {
        // 全局快捷键绕过编辑器；不能把待跳转状态遗留给下一次输入。
        self.editor.borrow_mut().cancel_jump_mode();
        let s = self.session();
        match a {
            Action::Interrupt => {
                if self.running_bash.is_some() {
                    s.abort_bash();
                }
                if s.run_busy()
                    || s.is_streaming()
                    || s.is_compacting()
                    || self.loader.is_some()
                    || !self.compaction_queue.is_empty()
                {
                    s.abort();
                    self.dequeue();
                } else if self.running_bash.is_none() && self.editor.borrow().text().is_empty() {
                    let now = Instant::now();
                    let double = self
                        .last_escape
                        .is_some_and(|t| now.duration_since(t) < Duration::from_millis(500));
                    self.last_escape = Some(now);
                    if double {
                        self.last_escape = None;
                        let action = s.settings.read().double_escape_action();
                        match action.as_str() {
                            "fork" => self.open_fork_picker(),
                            "none" => {}
                            _ => self.open_tree_picker(),
                        }
                    }
                }
            }
            Action::Clear => {
                let now = Instant::now();
                if !self.editor.borrow().text().is_empty() {
                    self.editor.borrow_mut().set_text("");
                    self.last_ctrl_c = None;
                } else if !self.is_idle() || self.loader.is_some() {
                    self.last_ctrl_c = None;
                    self.handle_action(Action::Interrupt);
                    self.show_status("已请求中断当前任务");
                } else if self
                    .last_ctrl_c
                    .is_some_and(|t| now.duration_since(t) < Duration::from_secs(1))
                {
                    self.exit = true;
                } else {
                    self.last_ctrl_c = Some(now);
                    let key = label(&pi_tui::get_keybindings(), "app.clear");
                    self.show_status(&format!("一秒内再次按 {key} 退出"));
                }
            }
            Action::Exit => self.exit = true,
            Action::CycleThinking => match s.cycle_thinking_level() {
                Ok(Some(level)) => self.show_status(&format!("Thinking level: {}", level.as_str())),
                Ok(None) => self.show_status("Current model does not support thinking"),
                Err(e) => self.show_error(&e),
            },
            Action::CycleModelForward | Action::CycleModelBackward => {
                let r = cycle_interactive_model(
                    &s,
                    a == Action::CycleModelBackward,
                    self.scoped_model_patterns.as_deref(),
                );
                match r {
                    Ok(Some((m, level))) => {
                        let thinking = if m.reasoning {
                            format!(" (thinking: {})", level.as_str())
                        } else {
                            String::new()
                        };
                        self.show_status(&format!("Switched to {}/{}{thinking}", m.provider, m.id));
                        if let Some(err) = s.compaction_config_error(&m) {
                            self.show_warning(&err);
                        }
                    }
                    Ok(None) => self.show_status("Only one model available"),
                    Err(e) => self.show_error(&e),
                }
            }
            Action::ToggleTools => {
                self.tool_expanded = !self.tool_expanded;
                for e in &self.expandables {
                    e.borrow_mut().set_expanded(self.tool_expanded);
                }
                self.tui.request_full_render();
            }
            Action::ToggleThinking => {
                self.hide_thinking = !self.hide_thinking;
                for v in &self.assistant_views {
                    v.borrow_mut().set_hide_thinking(self.hide_thinking);
                }
                let errors_before = s.settings.read().errors.len();
                s.settings
                    .write()
                    .set_hide_thinking_block(self.hide_thinking);
                self.show_status(if self.hide_thinking {
                    "Thinking blocks hidden"
                } else {
                    "Thinking blocks visible"
                });
                self.report_setting_save("hideThinkingBlock", None, errors_before);
                self.tui.request_full_render();
            }
            Action::FollowUp => {
                let draft = self.editor.borrow_mut().take_expanded_text();
                let text = match draft {
                    Ok(text) => text.trim().to_string(),
                    Err(error) => return self.show_error(error),
                };
                if text.is_empty() {
                    return;
                }
                if s.is_streaming() && text.split_whitespace().next() != Some("/login") {
                    self.editor.borrow_mut().add_to_history(&text);
                    if let Err(e) = s.follow_up(&text, vec![]) {
                        self.restore_draft(vec![text]);
                        self.show_error(&e);
                        return;
                    }
                    self.enqueue(text, "Follow-up");
                    self.refresh_pending();
                } else {
                    self.handle_submit(text);
                }
            }
            Action::SelectModel => self.open_model_picker(""),
            Action::Dequeue => {
                if !self.dequeue() {
                    self.show_status("No queued messages");
                }
            }
        }
        self.tui.request_render();
    }

    // -----------------------------------------------------------------------
    // Submitting input
    // -----------------------------------------------------------------------

    fn handle_submit(&mut self, text: String) {
        let text = text.trim().to_string();
        if text.is_empty() {
            return;
        }
        if let Some(rest) = text.strip_prefix('/') {
            let (name, arg) = match rest.split_once(char::is_whitespace) {
                Some((n, a)) => (n, a.trim()),
                None => (rest, ""),
            };
            if BUILTIN_COMMANDS.iter().any(|(n, _)| *n == name) {
                if name != "login" {
                    self.editor.borrow_mut().add_to_history(&text);
                }
                self.run_command(name, arg);
                return;
            }
            // Anything else (`/skill:x`, unknown) goes to the model as text.
        }
        if let Some(cmd) = text.strip_prefix('!') {
            let (cmd, exclude) = match cmd.strip_prefix('!') {
                Some(c) => (c.trim(), true),
                None => (cmd.trim(), false),
            };
            if !cmd.is_empty() {
                self.editor.borrow_mut().add_to_history(&text);
                self.run_bash(cmd.to_string(), exclude);
                return;
            }
        }
        let s = self.session();
        self.editor.borrow_mut().add_to_history(&text);
        if s.is_compacting() {
            self.enqueue(text, "Queued");
            self.refresh_pending();
            return;
        }
        if s.is_streaming() {
            if let Err(e) = s.steer(&text, vec![]) {
                self.restore_draft(vec![text]);
                self.show_error(&e);
                return;
            }
            self.enqueue(text, "Steering");
            self.refresh_pending();
            return;
        }
        self.send_prompt(text, vec![]);
    }

    fn send_prompt(&mut self, text: String, images: Vec<pi_ai::ImageContent>) {
        self.send_prompts(vec![(text, images)]);
    }

    fn send_prompts(&mut self, prompts: Vec<(String, Vec<pi_ai::ImageContent>)>) {
        self.apply_pending_preferences();
        self.pending_prompts += 1;
        let s = self.session();
        let tx = self.tx.clone();
        self.tasks.spawn(&self.handle, async move {
            for (text, images) in prompts {
                if tx.generation != tx.current().generation {
                    break;
                }
                if let Err(e) = s.prompt(&text, images).await {
                    let _ = tx.send(UiMsg::Error(e));
                }
            }
            let _ = tx.send(UiMsg::PromptDone);
        });
    }

    fn run_bash(&mut self, command: String, exclude: bool) {
        if self.running_bash.is_some() {
            self.show_warning(
                "A bash command is already running. Press escape to cancel it first.",
            );
            return;
        }
        let v = shared(BashExecutionView::new(&self.theme, &command, exclude));
        v.borrow_mut().set_expanded(self.tool_expanded);
        self.add_chat(v.clone());
        self.expandables.push(v.clone());
        self.running_bash = Some(v);
        let s = self.session();
        let tx = self.tx.clone();
        self.tasks.spawn(&self.handle, async move {
            let chunk_tx = tx.clone();
            let r = s
                .execute_bash(&command, exclude, move |c| {
                    let _ = chunk_tx.send(UiMsg::BashChunk(c.to_string()));
                })
                .await;
            let _ = tx.send(UiMsg::BashDone(r));
        });
    }

    // -----------------------------------------------------------------------
    // Slash commands
    // -----------------------------------------------------------------------

    fn run_command(&mut self, name: &str, arg: &str) {
        let s = self.session();
        match name {
            "model" => {
                if !arg.is_empty() {
                    let models = s.available_models();
                    let exact: Vec<_> = models
                        .iter()
                        .filter(|m| format!("{}/{}", m.provider, m.id) == arg || m.id == arg)
                        .collect();
                    if exact.len() == 1 {
                        let m = exact[0].clone();
                        self.select_model(m);
                        return;
                    }
                }
                self.open_model_picker(arg);
            }
            "thinking" => {
                if !arg.is_empty() {
                    match ThinkingLevel::parse(arg) {
                        Some(l) => self.set_thinking(l),
                        None => self.show_error(&format!("Unknown thinking level: {arg}")),
                    }
                } else {
                    self.open_thinking_picker();
                }
            }
            "settings" => self.open_settings_picker(),
            "tree" => self.open_tree_picker(),
            "fork" => self.open_fork_picker(),
            "resume" => self.open_session_picker(),
            "clone" => {
                let leaf = s.session_manager.lock().unwrap().leaf_id().map(String::from);
                match leaf {
                    None => self.show_error("Nothing to clone yet"),
                    Some(leaf) => match self.handle.block_on(self.rt.fork(&leaf, true)) {
                        Ok(_) => {
                            self.after_session_switch();
                            self.show_status("Cloned session");
                        }
                        Err(e) => self.show_error(&e),
                    },
                }
            }
            "new" => {
                let parent = s.session_file();
                match self.handle.block_on(self.rt.new_session(parent)) {
                    Ok(()) => {
                        self.after_session_switch();
                        self.show_status("New session started");
                    }
                    Err(e) => self.show_error(&e),
                }
            }
            "compact" => {
                let instructions = (!arg.is_empty()).then(|| arg.to_string());
                let tx = self.tx.clone();
                self.tasks.spawn(&self.handle, async move {
                    // 只补报本次命令启动前的错误；启动后由 CompactionEnd 统一显示。
                    let mut started=false;
                    if let Err(e)=s.compact_with_start(instructions.as_deref(),||started=true).await {
                        if !started {let _=tx.send(UiMsg::Error(e));}
                    }
                });
            }
            "name" => {
                if arg.is_empty() {
                    match s.session_name() {
                        Some(n) => self.show_status(&format!("Session name: {n}")),
                        None => self.show_status("Usage: /name <name>"),
                    }
                } else {
                    match self.handle.block_on(s.set_session_name(arg)) {
                        Ok(()) => self.show_status(&format!("Session name set: {arg}")),
                        Err(e) => self.show_error(&e),
                    }
                }
            }
            "session" => self.show_session_info(),
            "hotkeys" => {
                let kb = pi_tui::get_keybindings();
                let mut lines = vec![self.theme.bold("Keyboard shortcuts")];
                for def in kb.definitions().iter().filter(|d| {
                    d.id.starts_with("app.") || d.id.starts_with("tui.select.")
                        || matches!(d.id.as_str(), "tui.input.submit" | "tui.input.newLine")
                }) {
                    let mut key = label(&kb, &def.id);
                    if def.id == "tui.input.newLine" {
                        key.push_str(" / \\+enter");
                    }
                    lines.push(format!("{} {}", self.theme.fg("accent", &format!("{key:<22}")), def.description));
                }
                lines.push("!cmd / !!cmd           运行命令（!! 不将输出加入上下文）".into());
                self.show_info(&lines);
            }
            "copy" => match s.last_assistant_text() {
                Some(t) => {
                    copy_to_clipboard(&mut self.tui, &t);
                    self.show_status("Copied last agent message to clipboard");
                }
                None => self.show_error("No agent messages to copy yet."),
            },
            "export" => self.export(arg),
            "import" => self.import(arg),
            "login" => self.login(arg),
            "logout" => self.open_logout_picker(),
            "reload" => {
                if !self.is_idle() || self.loader.is_some() {
                    self.show_warning("请等待当前任务结束后重载");
                } else {
                    let warning = load_and_install_keybindings(&s.agent_dir);
                    match self.handle.block_on(self.rt.reload()) {
                        Ok(()) => {
                            self.after_session_switch();
                            self.show_status("已重载设置、快捷键、技能、主题和上下文文件");
                        }
                        Err(e) => {
                            self.refresh_header();
                            self.show_error(&e);
                        }
                    }
                    if let Some(w) = warning { self.show_warning(&w); }
                    for e in &self.session().settings.read().errors { self.show_warning(e); }
                }
            }
            "trust" => match arg {
                "yes" | "no" => match crate::trust::save(&s.agent_dir,&s.cwd,arg=="yes") {
                    Ok(()) => self.show_status("Trust decision saved. Restart pi to apply it."),
                    Err(e) => self.show_error(&e.to_string()),
                },
                _ => self.show_status(&format!("Project trust this session: {}. Save with /trust yes or /trust no.",s.project_trusted)),
            },
            "quit" => self.exit = true,
            "changelog" => self.show_status(&format!("pi-agent-rust {VERSION}")),
            "bug" => self.show_status("Report bugs at the project's issue tracker (no network calls are made from here)"),
            "share" if arg == "confirm" => {
                let tx = self.tx.clone();
                self.handle.spawn(async move {
                    let msg = match crate::share::share(&s).await {
                        Ok(link) => UiMsg::Status(link),
                        Err(e) => UiMsg::Error(format!("Share failed: {e}")),
                    };
                    let _ = tx.send(msg);
                });
            }
            "share" => self.show_status("This uploads the complete session HTML, including all branches and tool output, to a secret GitHub gist. Anyone with the link can read it. Run /share confirm to upload."),
            "scoped-models" => self.open_scoped_models(),
            _ => {}
        }
        self.tui.request_render();
    }

    fn select_model(&mut self, m: pi_ai::Model) {
        let s = self.session();
        match s.set_model(m.clone()) {
            Ok(()) => {
                s.persist_default_model(&m);
                let cfg_err = s.compaction_config_error(&m);
                self.footer.borrow_mut().set_session(s);
                self.show_status(&format!("Model: {}/{}", m.provider, m.id));
                if let Some(err) = cfg_err {
                    self.show_warning(&err);
                }
            }
            Err(e) => self.show_error(&e),
        }
    }

    fn set_thinking(&mut self, level: ThinkingLevel) {
        let s = self.session();
        match s.set_thinking_level(level) {
            Ok(l) => {
                s.persist_default_thinking_level(l);
                self.show_status(&format!("Thinking level: {}", l.as_str()));
            }
            Err(e) => self.show_error(&e),
        }
    }

    /// After new/resume/fork/clone: the chat, footer and completions follow the new session.
    fn after_session_switch(&mut self) {
        self.tx = self.tx.current();
        self.pending_prompts = 0;
        self.running_bash = None;
        self.menu_baseline = None;
        self.session_list_generation += 1;
        let s = self.session();
        let settings = s.settings.read();
        let mut warnings = Vec::new();
        let resources = crate::packages::Resources::load_with_warnings(
            &settings,
            &s.agent_dir,
            &s.cwd,
            s.project_trusted,
            |w| warnings.push(w),
        );
        let mut themes = settings.theme_paths();
        themes.extend(resources.themes);
        super::theme::register_package_themes_with_warnings(themes, |w| warnings.push(w));
        self.theme_setting = settings
            .theme()
            .unwrap_or_else(|| super::theme::SYSTEM_THEME_NAME.into());
        if let Some(w) = super::theme::init_theme(Some(&self.theme_setting)) {
            self.theme_setting = theme().name.clone();
            warnings.push(w);
        }
        self.hide_thinking = settings.hide_thinking_block();
        drop(settings);
        let restored = self.take_compaction_queue();
        self.queued.clear();
        self.clear_loader();
        self.editor.borrow_mut().set_text("");
        self.restore_draft(restored);
        self.setup_autocomplete();
        self.apply_theme(theme(), true);
        for warning in warnings {
            self.show_warning(&warning);
        }
    }

    fn refresh_header(&self) {
        self.header.borrow_mut().set_text(header_text_with_update(
            &self.theme,
            self.available_update.as_deref(),
        ));
    }

    fn apply_theme(&mut self, new_theme: Arc<Theme>, populate_history: bool) {
        self.theme = new_theme;
        self.refresh_header();
        self.footer.borrow_mut().set_theme(&self.theme);
        self.border_key = "";
        self.update_editor_border();
        self.refresh_pending();
        self.render_session(populate_history);
    }

    fn show_session_info(&mut self) {
        let s = self.session();
        let st = match s.session_stats() {
            Ok(stats) => stats,
            Err(error) => return self.show_error(&error),
        };
        let t = &self.theme;
        let mut lines = vec![t.bold("Session info")];
        let row = |k: &str, v: String| format!("{} {v}", t.fg("dim", &format!("{k:<14}")));
        lines.push(row(
            "File",
            st.session_file.clone().unwrap_or("(in memory)".into()),
        ));
        lines.push(row("ID", st.session_id.clone()));
        if let Some(n) = s.session_name() {
            lines.push(row("Name", n));
        }
        lines.push(row(
            "Messages",
            format!(
                "{} user, {} assistant, {} tool calls",
                st.user_messages, st.assistant_messages, st.tool_calls
            ),
        ));
        lines.push(row(
            "Tokens",
            format!(
                "{} in, {} out, {} cache read, {} cache write",
                st.tokens.input, st.tokens.output, st.tokens.cache_read, st.tokens.cache_write
            ),
        ));
        lines.push(row("Cost", format!("${:.4}", st.cost)));
        if let Some(c) = &st.context_usage {
            let pct = c.percent.map(|p| format!("{p:.1}%")).unwrap_or("?".into());
            lines.push(row("Context", format!("{pct} of {}", c.context_window)));
        }
        self.show_info(&lines);
    }

    fn export(&mut self, arg: &str) {
        let s = self.session();
        let Some(file) = s.session_file() else {
            self.show_error("Nothing to export: the session is not saved yet");
            return;
        };
        if arg.ends_with(".jsonl") {
            match crate::export_html::export_jsonl(
                std::path::Path::new(&file),
                std::path::Path::new(arg),
            ) {
                Ok(_) => self.show_status(&format!("Exported session to {arg}")),
                Err(e) => self.show_error(&format!("Export failed: {e}")),
            }
        } else {
            match crate::share::export(&s, (!arg.is_empty()).then_some(arg)) {
                Ok(path) => self.show_status(&format!("Exported to: {}", path.display())),
                Err(e) => self.show_error(&e),
            }
        }
    }

    fn import(&mut self, arg: &str) {
        if arg.is_empty() {
            self.show_status("Usage: /import <path.jsonl>");
            return;
        }
        let s = self.session();
        let dir = s
            .session_manager
            .lock()
            .unwrap()
            .session_dir()
            .to_path_buf();
        let src = std::path::PathBuf::from(arg);
        let Some(name) = src.file_name() else {
            self.show_error("Invalid path");
            return;
        };
        let dest = dir.join(name);
        let r = self.handle.block_on(self.rt.import_session(&src, &dest));
        match r {
            Ok(()) => {
                self.after_session_switch();
                self.show_status(&format!("Imported {arg}"));
            }
            Err(e) => self.show_error(&e),
        }
    }

    // 目录刷新会读取 models.json，不能阻塞登录任务所在的异步工作线程。
    async fn finish_login(
        registry: crate::model_registry::ModelRegistry,
        provider: &str,
        result: anyhow::Result<()>,
    ) -> UiMsg {
        if let Err(e) = result {
            return UiMsg::Error(format!("登录失败：{e}"));
        }
        match tokio::task::spawn_blocking(move || {
            registry.refresh();
            registry.error().is_none()
        })
        .await
        {
            Ok(true) => UiMsg::Status(format!("已登录 {provider}")),
            Ok(false) => UiMsg::Error("登录成功，但模型配置加载失败，请检查 models.json".into()),
            Err(_) => UiMsg::Error("登录成功，但无法刷新模型目录".into()),
        }
    }

    fn login(&mut self, arg: &str) {
        let mut parts = arg.split_whitespace();
        match (parts.next(), parts.next()) {
            (Some(provider), Some(key)) => {
                let s = self.session();
                let r = s.registry.auth_storage().set(
                    provider,
                    crate::auth_storage::Credential::ApiKey {
                        key: Some(key.to_string()),
                        env: None,
                    },
                );
                match r {
                    Ok(()) => {
                        s.registry.refresh();
                        self.show_status(&format!("Saved API key for {provider}"));
                    }
                    Err(e) => self.show_error(&e.to_string()),
                }
            }
            (Some(provider), None) => {
                let provider = provider.to_owned();
                let s = self.session();
                let tx = self.tx.clone();
                self.handle.spawn(async move {
                    let result = crate::oauth::login(s.registry.auth_storage(), &provider, |msg| {
                        let _ = tx.send(UiMsg::Status(msg.to_string()));
                    })
                    .await;
                    let _ =
                        tx.send(Self::finish_login(s.registry.clone(), &provider, result).await);
                });
            }
            _ => self.show_status(&format!(
                "Usage: /login <provider> [api-key]. OAuth: {}",
                crate::oauth::PROVIDERS
            )),
        }
    }

    // -----------------------------------------------------------------------
    // Pickers
    // -----------------------------------------------------------------------

    fn open_picker(&mut self, kind: PickerKind, mut picker: Picker) {
        {
            let mut editor = self.editor.borrow_mut();
            editor.cancel_jump_mode();
            editor.cancel_autocomplete();
        }
        picker.set_size_handle(self.tui.size_handle());
        let p = shared(picker);
        {
            let mut slot = self.editor_slot.borrow_mut();
            slot.clear();
            slot.add_child(p.clone());
        }
        self.tui.set_focus(Some(p.clone()));
        self.picker_open.set(true);
        self.picker = Some((kind, p));
        self.tui.request_render();
    }

    fn close_picker(&mut self) {
        self.session_list_generation += 1;
        {
            let mut slot = self.editor_slot.borrow_mut();
            slot.clear();
            slot.add_child(self.editor.clone());
        }
        self.tui.set_focus(Some(self.editor.clone()));
        self.picker_open.set(false);
        self.picker = None;
        self.tui.request_render();
    }

    fn open_model_picker(&mut self, query: &str) {
        let s = self.session();
        let current = s.model().map(|m| format!("{}/{}", m.provider, m.id));
        let mut models = s.available_models();
        models.sort_by(|a, b| pi_ai::preferred::compare_providers(&a.provider, &b.provider));
        let items: Vec<SelectItem> = models
            .into_iter()
            .map(|m| {
                let v = format!("{}/{}", m.provider, m.id);
                let mark = if Some(&v) == current.as_ref() {
                    " ✓"
                } else {
                    ""
                };
                SelectItem::new(v, format!("{}{mark}", m.id)).with_description(m.provider)
            })
            .collect();
        if items.is_empty() {
            self.show_error(
                "No models available. Configure an API key with /login or an environment variable.",
            );
            return;
        }
        let mut p = Picker::new(&self.theme, "Select model", items).with_query(query);
        if let Some(c) = &current {
            p = p.with_selected(c);
        }
        self.open_picker(PickerKind::Model, p);
    }

    fn open_scoped_models(&mut self) {
        let s = self.session();
        let models = s.available_models();
        if models.is_empty() {
            return self.show_error("没有可用模型，请先配置模型凭据");
        }
        let patterns = s.settings.read().enabled_models().unwrap_or_default();
        let picker = Picker::new(&self.theme, "模型循环范围", scope_items(&models, &patterns))
            .with_hint("Enter 切换勾选，Esc 返回；未勾选时循环全部可用模型");
        self.open_picker(PickerKind::ScopedModels, picker);
    }

    fn toggle_scoped_model(&mut self, value: &str) {
        let s = self.session();
        let models = s.available_models();
        if !models.iter().any(|m| model_key(m) == value) {
            return;
        }
        let mut settings = s.settings.write();
        if settings.is_overridden_by_project("enabledModels", None) {
            drop(settings);
            return self.show_warning("项目设置已指定 enabledModels，请在项目配置中调整");
        }
        let patterns = settings.enabled_models().unwrap_or_default();
        let mut catalog = s.registry.all();
        for m in &models {
            if !catalog
                .iter()
                .any(|x| x.provider == m.provider && x.id == m.id)
            {
                catalog.push(m.clone());
            }
        }
        let updated = toggle_scope(&patterns, &catalog, value);
        let errors_before = settings.errors.len();
        settings.set_enabled_models((!updated.is_empty()).then_some(updated));
        let effective = settings.enabled_models().unwrap_or_default();
        drop(settings);
        if let Some((PickerKind::ScopedModels, p)) = &self.picker {
            p.borrow_mut()
                .replace_items(scope_items(&models, &effective), value);
        }
        self.report_setting_save("enabledModels", None, errors_before);
        self.tui.request_render();
    }

    fn open_thinking_picker(&mut self) {
        let s = self.session();
        let levels = s.available_thinking_levels();
        if levels.len() <= 1 {
            self.show_status("Current model does not support thinking");
            return;
        }
        let items = levels
            .iter()
            .map(|l| SelectItem::new(l.as_str(), l.as_str()))
            .collect();
        let p = Picker::new(&self.theme, "Thinking level", items)
            .without_search()
            .with_selected(s.thinking_level().as_str());
        self.open_picker(PickerKind::Thinking, p);
    }

    fn open_session_picker(&mut self) {
        let s = self.session();
        let (cwd, dir, current) = {
            let sm = s.session_manager.lock().unwrap();
            (
                sm.cwd().to_string(),
                sm.custom_session_dir().map(|p| p.to_path_buf()),
                sm.session_file().map(|p| p.to_path_buf()),
            )
        };
        self.session_list_generation += 1;
        let generation = self.session_list_generation;
        let tx = self.tx.clone();
        self.open_picker(
            PickerKind::Session,
            Picker::new(&self.theme, "Loading sessions…", vec![]),
        );
        self.handle.spawn_blocking(move || {
            let mut sessions = SessionManager::list_info(&cwd, dir.as_deref(), false);
            sessions.retain(|i| Some(&i.path) != current.as_ref() && i.message_count > 0);
            let _ = tx.send(UiMsg::Sessions(generation, sessions));
        });
    }
    fn show_sessions(&mut self, sessions: Vec<crate::session_manager::SessionInfo>) {
        if sessions.is_empty() {
            self.show_status("No other sessions in this directory");
            return;
        }
        let items = sessions
            .into_iter()
            .map(|i| {
                let label = i
                    .name
                    .clone()
                    .unwrap_or_else(|| i.first_message.lines().next().unwrap_or("").to_string());
                let when = chrono::DateTime::from_timestamp_millis(i.modified_ms)
                    .map(|d| {
                        d.with_timezone(&chrono::Local)
                            .format("%Y-%m-%d %H:%M")
                            .to_string()
                    })
                    .unwrap_or_default();
                SelectItem::new(i.path.to_string_lossy(), label)
                    .with_description(format!("{when} · {} messages", i.message_count))
            })
            .collect();
        let p = Picker::new(&self.theme, "Resume session", items);
        self.open_picker(PickerKind::Session, p);
    }

    fn open_tree_picker(&mut self) {
        let s = self.session();
        let (nodes, leaf) = {
            let sm = s.session_manager.lock().unwrap();
            (sm.tree(), sm.leaf_id().map(String::from))
        };
        let mut items = Vec::new();
        flatten_tree(&self.theme, &nodes, 0, leaf.as_deref(), &mut items);
        if items.is_empty() {
            self.show_status("The session is empty");
            return;
        }
        let mut p = Picker::new(&self.theme, "Session tree", items)
            .with_hint("enter: go to entry · type to search")
            .with_max_visible(15)
            .without_value_search();
        if let Some(l) = &leaf {
            p = p.with_selected(l);
        }
        self.open_picker(PickerKind::Tree, p);
    }

    fn open_fork_picker(&mut self) {
        let s = self.session();
        let items: Vec<SelectItem> = s
            .user_messages_for_forking()
            .into_iter()
            .map(|(id, text)| SelectItem::new(id, text.lines().next().unwrap_or("").to_string()))
            .collect();
        if items.is_empty() {
            self.show_status("No user messages to fork from");
            return;
        }
        let p = Picker::new(&self.theme, "Fork from message", items)
            .without_value_search()
            .with_hint("The new session starts before the chosen message");
        self.open_picker(PickerKind::Fork, p);
    }

    fn menu_preferences(&self) -> MenuPreferences {
        let s = self.session();
        let settings = s.settings.read();
        MenuPreferences {
            efficiency: settings.efficiency_flags(false),
            tools: self
                .rt
                .selected_tools(settings.default_tools())
                .unwrap_or_default(),
            transport: settings.transport(),
        }
    }

    fn apply_pending_preferences(&mut self) {
        if self.menu_baseline.is_none()
            || self.picker.is_some()
            || self.pending_prompts != 0
            || self.session().run_busy()
            || !self.is_idle()
            || self.loader.is_some()
        {
            return;
        }
        let Some((session, before)) = self.menu_baseline.take() else {
            return;
        };
        if !session.ptr_eq(&Arc::downgrade(&self.session())) || before == self.menu_preferences() {
            return;
        }
        let s = self.session();
        let settings = s.settings.read();
        if settings.global_load_failed() || !settings.errors.is_empty() {
            self.show_warning(
                "设置保存或读取异常，保留当前会话。请检查 settings.json 后用 /reload 重试",
            );
            return;
        }
        drop(settings);
        if let Err(error) = self.handle.block_on(self.rt.apply_menu_settings()) {
            self.show_warning(&format!(
                "偏好已保存，当前会话未能应用：{error}。请用 /reload 重试"
            ));
            return;
        }
        self.tx = self.tx.current();
        self.setup_autocomplete();
        self.footer.borrow_mut().set_session(self.session());
        self.refresh_header();
        self.show_status("设置已应用，项目和命令行覆盖仍然有效");
    }

    fn open_settings_picker(&mut self) {
        if self.menu_baseline.is_none() {
            self.menu_baseline = Some((Arc::downgrade(&self.session()), self.menu_preferences()));
        }
        self.open_settings_picker_selected(None);
    }

    fn open_settings_picker_selected(&mut self, selected: Option<&str>) {
        let s = self.session();
        let on = |b: bool| if b { "on" } else { "off" };
        let settings = s.settings.read();
        let mut efficiency = settings.efficiency_mode(true).to_owned();
        if settings.efficiency_flags(true) != settings.efficiency_flags(false) {
            efficiency.push_str(&format!(
                " ({}: {})",
                if settings.project_settings().get("experimental").is_some() {
                    "project"
                } else {
                    "override"
                },
                settings.efficiency_mode(false)
            ));
        }
        if settings.experimental_codex_zstd() && !pi_ai::supports_codex_zstd() {
            efficiency.push_str(" (Zstd unavailable)");
        }
        let compact_threshold = {
            let model = s.model();
            let key = model.as_ref().map(|m| (m.provider.as_str(), m.id.as_str()));
            match settings.global_compaction_trigger_percent() {
                Err(_) => "invalid triggerPercent".to_owned(),
                Ok(global_pct) => {
                    let mut label = format_trigger_percent(global_pct);
                    match settings.compaction_trigger_percent(key) {
                        Err(_) => label.push_str(" (invalid override)"),
                        Ok(effective) if effective != global_pct => {
                            let source = settings
                                .compaction_trigger_percent_override_source(key)
                                .unwrap_or("override");
                            label.push_str(&format!(
                                " ({source}: {})",
                                format_trigger_percent(effective)
                            ));
                        }
                        Ok(_) => {}
                    }
                    label
                }
            }
        };
        let items = vec![
            SelectItem::new("autoCompact", "Auto-compact")
                .with_description(on(s.auto_compaction_enabled()).to_string()),
            SelectItem::new("compactThreshold", "Compact threshold")
                .with_description(compact_threshold),
            SelectItem::new("autoRetry", "Auto-retry")
                .with_description(on(s.auto_retry_enabled()).to_string()),
            SelectItem::new("hideThinking", "Hide thinking blocks")
                .with_description(on(self.hide_thinking).to_string()),
            SelectItem::new("steeringMode", "Steering mode")
                .with_description(s.steering_mode().to_string()),
            SelectItem::new("followUpMode", "Follow-up mode")
                .with_description(s.follow_up_mode().to_string()),
            SelectItem::new("theme", "Theme").with_description(self.theme_setting.clone()),
            SelectItem::new("thinking", "Thinking level")
                .with_description(s.thinking_level().as_str().to_string()),
            SelectItem::new("efficiency", "Efficiency mode").with_description(efficiency),
            SelectItem::new("tools", "Tools").with_description(match settings.global_tools() {
                Ok(names) => {
                    let n = OPTIONAL_TOOLS
                        .iter()
                        .filter(|(k, _)| names.iter().any(|v| v == k))
                        .count();
                    format!("{n}/5 enabled ›")
                }
                Err(_) => "invalid defaultTools".into(),
            }),
            SelectItem::new("transport", "Transport").with_description({
                let mut value = settings.global_transport().to_owned();
                let actual = settings.transport();
                if actual != value {
                    value.push_str(&format!(
                        " ({}: {actual})",
                        if settings.is_overridden_by_project("transport", None) {
                            "project"
                        } else {
                            "override"
                        }
                    ));
                }
                if !pi_ai::supports_codex_ws() {
                    value.push_str(" (WS unavailable)");
                } else if actual == "websocket"
                    && s.model().is_some_and(|m| m.api != "openai-codex-responses")
                {
                    value.push_str(" (Codex only)");
                }
                value
            }),
            SelectItem::new("checkForUpdates", "Check for updates")
                .with_description(on(settings.check_for_updates()).to_string()),
        ];
        drop(settings);
        let p = Picker::new(&self.theme, "Settings", items)
            .with_compact_value_column()
            .without_search()
            .with_hint("↑/↓: select · enter: change value · escape: close");
        let mut p = p;
        if let Some(key) = selected {
            p.set_selected(key);
        }
        self.open_picker(PickerKind::Settings, p);
    }

    fn open_tools_picker(&mut self, selected: Option<&str>) {
        let s = self.session();
        let settings = s.settings.read();
        let names = match settings.global_tools() {
            Ok(names) => names,
            Err(e) => {
                drop(settings);
                self.show_error(&e);
                return self.open_settings_picker_selected(Some("tools"));
            }
        };
        let defaults = settings.default_tools();
        let effective = self.rt.selected_tools(defaults.clone()).unwrap_or_default();
        let items = OPTIONAL_TOOLS
            .iter()
            .map(|&(key, help)| {
                let on = names.iter().any(|n| n == key);
                let active = effective.iter().any(|n| n == key);
                let help = if on != active {
                    let project = defaults
                        .as_ref()
                        .is_some_and(|d| d.iter().any(|n| n == key) == active);
                    format!(
                        "{help} ({}: {})",
                        if project { "project" } else { "CLI" },
                        if active { "on" } else { "off" }
                    )
                } else {
                    help.to_owned()
                };
                SelectItem::new(key, format!("[{}] {key}", if on { "✓" } else { " " }))
                    .with_description(help)
            })
            .collect();
        drop(settings);
        let mut picker = Picker::new(&self.theme, "Settings › Tools", items)
            .without_search()
            .with_space_selection()
            .with_hint("↑/↓: select · space/enter: toggle · escape: back");
        if let Some(name) = selected {
            picker.set_selected(name);
        }
        self.open_picker(PickerKind::Tools, picker);
    }

    fn open_logout_picker(&mut self) {
        let s = self.session();
        let items: Vec<SelectItem> = s
            .registry
            .auth_storage()
            .list()
            .into_iter()
            .map(|c| {
                SelectItem::new(c.provider_id.clone(), c.provider_id)
                    .with_description(c.r#type.to_string())
            })
            .collect();
        if items.is_empty() {
            self.show_status("No stored credentials");
            return;
        }
        let p = Picker::new(&self.theme, "Remove credentials", items)
            .with_compact_value_column()
            .without_search();
        self.open_picker(PickerKind::Logout, p);
    }

    fn handle_picker_result(&mut self, kind: PickerKind, r: PickerResult) {
        let PickerResult::Selected(value) = r else {
            if kind == PickerKind::Tools {
                self.open_settings_picker_selected(Some("tools"));
            }
            if kind == PickerKind::Theme {
                self.open_settings_picker_selected(Some("theme"));
            }
            return;
        };
        let s = self.session();
        match kind {
            PickerKind::ScopedModels => self.toggle_scoped_model(&value),
            PickerKind::Model => {
                if let Some(m) = s
                    .available_models()
                    .into_iter()
                    .find(|m| format!("{}/{}", m.provider, m.id) == value)
                {
                    self.select_model(m);
                }
            }
            PickerKind::Thinking => {
                if let Some(l) = ThinkingLevel::parse(&value) {
                    self.set_thinking(l);
                }
            }
            PickerKind::Session => match self.handle.block_on(self.rt.switch_session(&value)) {
                Ok(()) => {
                    self.after_session_switch();
                    self.show_status("Resumed session");
                }
                Err(e) => self.show_error(&e),
            },
            PickerKind::Fork => match self.handle.block_on(self.rt.fork(&value, false)) {
                Ok(text) => {
                    self.after_session_switch();
                    if let Some(t) = text {
                        self.editor.borrow_mut().set_text(&t);
                    }
                    self.show_status("Forked to new session");
                }
                Err(e) => self.show_error(&e),
            },
            PickerKind::Tree => {
                let skip = s.settings.read().branch_summary_skip_prompt();
                if skip {
                    self.navigate(value, false);
                } else {
                    let items = vec![
                        SelectItem::new("no", "No summary"),
                        SelectItem::new("yes", "Summarize the branch I'm leaving"),
                    ];
                    let p = Picker::new(&self.theme, "Summarize branch?", items).without_search();
                    self.open_picker(PickerKind::TreeSummary(value), p);
                }
            }
            PickerKind::TreeSummary(target) => self.navigate(target, value == "yes"),
            PickerKind::Tools => {
                self.save_preference("defaultTools", |settings| settings.toggle_tool(&value));
                self.open_tools_picker(Some(&value));
            }
            PickerKind::Settings => {
                if value == "tools" {
                    return self.open_tools_picker(None);
                }
                self.change_setting(&value);
                // Stay in the menu so several values can be changed.
                if value != "theme" {
                    self.open_settings_picker_selected(Some(&value));
                }
            }
            PickerKind::Theme => {
                // 先验证再替换，主题损坏时保留当前配色与用户设置。
                match super::theme::load_theme(&value) {
                    Ok(selected) => set_theme_instance(selected),
                    Err(e) => {
                        self.show_error(&e);
                        return self.open_settings_picker_selected(Some("theme"));
                    }
                }
                self.theme_setting.clone_from(&value);
                let errors_before = s.settings.read().errors.len();
                s.settings.write().set_theme(&value);
                self.apply_theme(theme(), false);
                self.open_settings_picker_selected(Some("theme"));
                self.show_status(&format!("主题：{value}"));
                self.report_setting_save("theme", None, errors_before);
            }
            PickerKind::Logout => match s.registry.auth_storage().delete(&value) {
                Ok(()) => {
                    s.registry.refresh();
                    self.show_status(&format!("Removed credentials for {value}"));
                }
                Err(e) => self.show_error(&e.to_string()),
            },
        }
    }

    fn change_setting(&mut self, key: &str) {
        let s = self.session();
        let errors_before = s.settings.read().errors.len();
        let toggle = |mode: &str| {
            if mode == "all" {
                "one-at-a-time"
            } else {
                "all"
            }
        };
        let (field, nested) = match key {
            "autoCompact" => {
                let enabled = !s.auto_compaction_enabled();
                s.set_auto_compaction_enabled(enabled);
                s.settings.write().set_compaction_enabled(enabled);
                ("compaction", Some("enabled"))
            }
            "compactThreshold" => {
                return self.save_compaction_threshold();
            }
            "autoRetry" => {
                let enabled = !s.auto_retry_enabled();
                s.set_auto_retry_enabled(enabled);
                s.settings.write().set_retry_enabled(enabled);
                ("retry", Some("enabled"))
            }
            "hideThinking" => return self.handle_action(Action::ToggleThinking),
            "steeringMode" => {
                let mode = toggle(s.steering_mode());
                s.set_steering_mode(mode);
                s.settings.write().set_steering_mode(mode);
                ("steeringMode", None)
            }
            "followUpMode" => {
                let mode = toggle(s.follow_up_mode());
                s.set_follow_up_mode(mode);
                s.settings.write().set_follow_up_mode(mode);
                ("followUpMode", None)
            }
            "thinking" => match s.cycle_thinking_level() {
                Ok(Some(level)) => {
                    s.persist_default_thinking_level(level);
                    self.update_editor_border();
                    ("defaultThinkingLevel", None)
                }
                Ok(None) => return self.show_status("Current model does not support thinking"),
                Err(e) => return self.show_error(&e),
            },
            "theme" => {
                let items = super::theme::available_themes()
                    .into_iter()
                    .map(|t| SelectItem::new(t.clone(), t))
                    .collect();
                let current = self.theme_setting.clone();
                let p = Picker::new(&self.theme, "Theme", items)
                    .without_search()
                    .with_selected(&current);
                return self.open_picker(PickerKind::Theme, p);
            }
            "efficiency" => {
                return self.save_preference("experimental", |settings| {
                    settings.toggle_efficiency();
                    Ok(())
                })
            }
            "transport" => {
                return self.save_preference("transport", |settings| {
                    settings.cycle_transport(pi_ai::supports_codex_ws());
                    Ok(())
                })
            }
            "checkForUpdates" => {
                let enabled = !s.settings.read().check_for_updates();
                s.settings.write().set_check_for_updates(enabled);
                ("checkForUpdates", None)
            }
            _ => return,
        };
        self.report_setting_save(field, nested, errors_before);
    }

    // 只发布保存成功的偏好，避免失败的修改被下一次无关保存带入磁盘。
    fn save_preference(
        &mut self,
        field: &str,
        update: impl FnOnce(&mut crate::settings::SettingsManager) -> Result<(), String>,
    ) {
        let s = self.session();
        let mut settings = s.settings.write();
        if settings.global_load_failed() {
            drop(settings);
            return self
                .show_warning("全局设置读取失败，未修改。请修复 settings.json 后执行 /reload");
        }
        let mut next = settings.clone();
        if let Err(e) = update(&mut next) {
            drop(settings);
            return self.show_error(&e);
        }
        if next.errors.len() != settings.errors.len() {
            drop(settings);
            return self
                .show_warning("未保存，已保留原偏好。请检查 settings.json 和写入权限后重试");
        }
        let overridden = next.is_overridden_by_project(field, None);
        *settings = next;
        drop(settings);
        self.show_status(if overridden {
            "已保存全局偏好，项目配置仍优先"
        } else {
            "已保存全局偏好，退出设置后空闲时应用"
        });
    }

    fn save_compaction_threshold(&mut self) {
        let s = self.session();
        let mut settings = s.settings.write();
        if settings.global_load_failed() {
            drop(settings);
            return self
                .show_warning("全局设置读取失败，未修改。请修复 settings.json 后执行 /reload");
        }
        let mut next = settings.clone();
        let updated = match next.cycle_compaction_trigger_percent() {
            Ok(v) => v,
            Err(e) => {
                drop(settings);
                return self.show_error(&e);
            }
        };
        if next.errors.len() != settings.errors.len() {
            drop(settings);
            return self
                .show_warning("未保存，已保留原偏好。请检查 settings.json 和写入权限后重试");
        }
        let model = s.model();
        let key = model.as_ref().map(|m| (m.provider.as_str(), m.id.as_str()));
        let overridden = next
            .compaction_trigger_percent(key)
            .map(|eff| eff != updated)
            .unwrap_or(true);
        *settings = next;
        drop(settings);
        self.show_status(if overridden {
            "已保存全局压缩阈值，当前模型或项目覆盖仍优先"
        } else {
            "已保存全局压缩阈值"
        });
    }

    fn report_setting_save(&mut self, field: &str, nested: Option<&str>, errors_before: usize) {
        let s = self.session();
        let settings = s.settings.read();
        if settings.global_load_failed() || settings.errors.len() > errors_before {
            self.show_warning("设置仅在当前进程生效：无法保存全局设置，请检查 settings.json");
        } else if settings.is_overridden_by_project(field, nested) {
            self.show_warning("当前会话已更新；新会话将优先使用项目设置");
        }
    }

    fn navigate(&mut self, target: String, summarize: bool) {
        let s = self.session();
        let tx = self.tx.clone();
        if summarize {
            self.set_loader("Summarizing branch... (escape to cancel)");
        }
        self.handle.spawn(async move {
            let r = s
                .navigate_tree(
                    &target,
                    NavigateTreeOptions {
                        summarize,
                        ..Default::default()
                    },
                )
                .await;
            let _ = match r {
                Ok(r) if r.cancelled => tx.send(UiMsg::Status("Navigation cancelled".into())),
                Ok(r) => tx.send(UiMsg::Navigated(r.editor_text)),
                Err(e) => tx.send(UiMsg::Error(e)),
            };
        });
    }

    /// Lines currently in the terminal viewport, for tests.
    pub fn render_text(&mut self, width: usize) -> Vec<String> {
        self.tui.render_lines(width)
    }
}

/// Backward model cycling: step back through the available models.
fn model_key(m: &pi_ai::Model) -> String {
    format!("{}/{}", m.provider, m.id)
}

fn scope_items(models: &[pi_ai::Model], patterns: &[String]) -> Vec<SelectItem> {
    let (scope, _) = crate::model_resolver::resolve_model_scope(patterns, models);
    let mut ordered: Vec<_> = models.iter().collect();
    ordered.sort_by(|a, b| pi_ai::preferred::compare_providers(&a.provider, &b.provider));
    ordered
        .into_iter()
        .map(|m| {
            let enabled = scope
                .iter()
                .any(|x| x.model.provider == m.provider && x.model.id == m.id);
            let mark = if enabled { "✓ " } else { "  " };
            SelectItem::new(model_key(m), format!("{mark}{}", m.id))
                .with_description(m.provider.clone())
        })
        .collect()
}

fn toggle_scope(patterns: &[String], catalog: &[pi_ai::Model], key: &str) -> Vec<String> {
    // 仅展开命中待移除模型的通配符；保留其他模式、未配置凭据的模型和思考等级。
    let mut removed = false;
    let mut result = Vec::new();
    for pattern in patterns {
        let (matches, _) =
            crate::model_resolver::resolve_model_scope(std::slice::from_ref(pattern), catalog);
        if !matches.iter().any(|m| model_key(&m.model) == key) {
            result.push(pattern.clone());
            continue;
        }
        removed = true;
        for item in matches {
            let mut name = model_key(&item.model);
            if name == key {
                continue;
            }
            if let Some(level) = item.thinking_level {
                name.push(':');
                name.push_str(level.as_str());
            }
            if !result.contains(&name) {
                result.push(name);
            }
        }
    }
    if !removed {
        result.push(key.to_owned());
    }
    result
}

fn cycle_interactive_model(
    s: &AgentSession,
    backward: bool,
    cli_scope: Option<&[String]>,
) -> Result<Option<(pi_ai::Model, ThinkingLevel)>, String> {
    let models = s.available_models();
    let patterns = cli_scope
        .map(<[String]>::to_vec)
        .or_else(|| s.settings.read().enabled_models())
        .unwrap_or_default();
    let scope = if patterns.is_empty() {
        models
            .into_iter()
            .map(|model| crate::model_resolver::ScopedModel {
                model,
                thinking_level: None,
            })
            .collect()
    } else {
        crate::model_resolver::resolve_model_scope(&patterns, &models).0
    };
    let n = scope.len();
    if n == 0 {
        return Err("循环范围内没有可用模型，请检查 /scoped-models".into());
    }
    let current = s.model().and_then(|m| {
        scope
            .iter()
            .position(|item| item.model.provider == m.provider && item.model.id == m.id)
    });
    let idx = match current {
        Some(_) if n == 1 => return Ok(None),
        Some(i) if backward => (i + n - 1) % n,
        Some(i) => (i + 1) % n,
        None if backward => n - 1,
        None => 0,
    };
    let next = &scope[idx];
    s.set_model(next.model.clone())?;
    if let Some(level) = next.thinking_level {
        s.set_thinking_level(level)?;
    }
    Ok(Some((next.model.clone(), s.thinking_level())))
}

/// Tree entries as picker rows, indented by depth (only branch points add depth).
fn flatten_tree(
    t: &Theme,
    nodes: &[SessionTreeNode],
    depth: usize,
    leaf: Option<&str>,
    out: &mut Vec<SelectItem>,
) {
    let mut stack: Vec<_> = nodes.iter().rev().map(|n| (n, depth)).collect();
    while let Some((n, depth)) = stack.pop() {
        let e = &n.entry;
        let text = match e.message() {
            Some(AgentMessage::User(u)) => Some(format!("user: {}", u.content.text())),
            Some(AgentMessage::Assistant(a)) => {
                let txt = a.text();
                if txt.trim().is_empty() {
                    let calls: Vec<String> =
                        a.tool_calls().iter().map(|c| c.name.clone()).collect();
                    Some(format!("assistant: [{}]", calls.join(", ")))
                } else {
                    Some(format!("assistant: {txt}"))
                }
            }
            Some(AgentMessage::BranchSummary(b)) => Some(format!("[branch summary] {}", b.summary)),
            Some(AgentMessage::CompactionSummary(_)) => Some("[compaction]".into()),
            Some(AgentMessage::BashExecution(b)) => Some(format!("! {}", b.command)),
            _ => None,
        };
        // Bookkeeping entries (model changes, labels, tool results) are not shown.
        let shown = text.is_some();
        if let Some(text) = text {
            let first = text.lines().next().unwrap_or("").to_string();
            let mut label = format!("{}{first}", "  ".repeat(depth));
            if let Some(l) = &n.label {
                label = format!("{label} {}", t.fg("accent", &format!("[{l}]")));
            }
            if Some(e.id.as_str()) == leaf {
                label = format!("{label} {}", t.fg("success", "← current"));
            }
            out.push(SelectItem::new(e.id.clone(), label));
        }
        let child_depth = if n.children.len() > 1 {
            depth + 1
        } else {
            depth
        };
        let child_depth = if shown || n.children.len() > 1 {
            child_depth
        } else {
            depth
        };
        stack.extend(n.children.iter().rev().map(|n| (n, child_depth)));
    }
}

/// Logo line plus key hints (`quietStartup` hides nothing here; it is one line).
fn header_text(t: &Theme) -> String {
    header_text_with_update(t, None)
}

fn header_text_with_update(t: &Theme, available_update: Option<&str>) -> String {
    let mut title = format!(
        "{} {}",
        t.bold(&t.fg("accent", "pi-rs")),
        t.fg("dim", &format!("v{VERSION}"))
    );
    if let Some(latest) = available_update {
        title.push_str(&format!(
            "  {}",
            t.fg(
                "warning",
                &format!("↑ v{latest} available · run pi-rs self-update")
            )
        ));
    }
    let hint = |k: &str, d: &str| format!("{}{}", t.fg("dim", k), t.fg("muted", &format!(" {d}")));
    let kb = pi_tui::get_keybindings();
    let hints = [
        hint(&label(&kb, "app.interrupt"), "interrupt"),
        hint(&label(&kb, "app.clear"), "clear"),
        hint(&label(&kb, "app.exit"), "exit"),
        hint("/", "commands"),
        hint("!", "bash"),
        hint(&label(&kb, "app.thinking.cycle"), "thinking"),
        hint(&label(&kb, "app.tools.expand"), "expand tools"),
    ]
    .join(t.fg("dim", " · ").as_str());
    format!("{title}\n{hints}")
}

/// OSC 52 clipboard write (works over SSH in most terminals).
fn copy_to_clipboard(tui: &mut Tui, text: &str) {
    use base64::Engine;
    let b64 = base64::engine::general_purpose::STANDARD.encode(text);
    tui.terminal_mut().write(&format!("\x1b]52;c;{b64}\x07"));
}

/// Run interactive mode on the real terminal until the user quits.
pub async fn run_interactive_mode(
    template: SessionOptions,
    session: AgentSession,
    opts: InteractiveOptions,
) -> i32 {
    let handle = tokio::runtime::Handle::current();
    // The TUI loop blocks; `block_in_place` lets tokio move other tasks off this worker.
    tokio::task::block_in_place(move || {
        let terminal = Box::new(pi_tui::ProcessTerminal::new());
        let mut ui = InteractiveUi::new(terminal, template, session, handle);
        tokio::runtime::Handle::current().block_on(ui.session().start_extensions("startup"));
        let result = ui.run(opts);
        tokio::runtime::Handle::current().block_on(ui.session().extensions.shutdown());
        match result {
            Ok(()) => 0,
            Err(e) => {
                eprintln!("Error: {e}");
                1
            }
        }
    })
}

/// Make sure the global theme exists before building components.
pub fn ensure_theme(t: Arc<Theme>) {
    set_theme_instance((*t).clone());
}

fn format_trigger_percent(v: Option<f64>) -> String {
    match v {
        None => "Default (reserve only)".to_owned(),
        Some(p) => {
            let pct = p * 100.0;
            if (pct - pct.round()).abs() < 1e-6 {
                format!("{}%", pct.round() as u64)
            } else {
                let s = format!("{pct:.2}");
                let s = s.trim_end_matches('0').trim_end_matches('.');
                format!("{s}%")
            }
        }
    }
}

#[cfg(test)]
mod tests {
    //! End-to-end tests: a real `InteractiveUi` on a `VirtualTerminal`, the faux provider
    //! answering. Keys go in as raw terminal bytes, assertions read the virtual screen.
    use super::*;
    use crate::auth_storage::AuthStorage;
    use crate::model_registry::ModelRegistry;
    use crate::settings::{SettingsManager, SharedSettings};
    use pi_tui::VirtualTerminal;

    fn make_ui(term: &VirtualTerminal) -> (InteractiveUi, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        let settings = Arc::new(SharedSettings::new(SettingsManager::in_memory(
            serde_json::json!({}),
        )));
        let registry =
            ModelRegistry::new(Arc::new(AuthStorage::in_memory(Default::default())), None);
        let mut o = SessionOptions::new(
            dir.path().to_path_buf(),
            dir.path().join("agent"),
            settings,
            registry,
        );
        o.model = Some(pi_ai::providers::faux::FauxProvider::model());
        o.no_context_files = true;
        o.no_skills = true;
        let template = o.template();
        let session = AgentSession::new(o).unwrap();
        let ui = InteractiveUi::new(
            Box::new(term.clone()),
            template,
            session,
            tokio::runtime::Handle::current(),
        );
        (ui, dir)
    }

    fn screen(term: &VirtualTerminal) -> String {
        pi_tui::utils::strip_ansi(&term.viewport().join("\n"))
    }

    /// Step the UI until `pred(screen)` holds (or fail after a few seconds).
    fn step_until(ui: &mut InteractiveUi, term: &VirtualTerminal, pred: impl Fn(&str) -> bool) {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            ui.step(Duration::from_millis(5));
            if pred(&screen(term)) {
                return;
            }
            assert!(
                Instant::now() < deadline,
                "timed out; screen:\n{}",
                screen(term)
            );
        }
    }

    fn type_line(term: &VirtualTerminal, text: &str) {
        term.send_input(text);
        term.send_input("\r");
    }

    #[tokio::test]
    async fn batch_41_cli_scope_overrides_settings_only_for_this_ui() {
        let term = VirtualTerminal::new(100, 40);
        let (mut ui, _d) = make_ui(&term);
        let session = ui.session();
        let saved = Some(vec!["not-a-model".to_string()]);
        session.settings.write().set_enabled_models(saved.clone());
        ui.start(InteractiveOptions {
            scoped_model_patterns: Some(vec!["faux/faux-1".into()]),
            ..Default::default()
        })
        .unwrap();
        ui.handle_action(Action::CycleModelForward);
        ui.step(Duration::ZERO);
        assert!(
            screen(&term).contains("Only one model available"),
            "{}",
            screen(&term)
        );
        assert_eq!(session.settings.read().enabled_models(), saved);
        ui.shutdown();
    }

    #[tokio::test]
    async fn batch_41_shortcuts_ignore_kitty_release_and_repeat() {
        let term = VirtualTerminal::new(100, 40);
        let (mut ui, _d) = make_ui(&term);
        for c in [99, 111] {
            for phase in [1, 2, 3] {
                ui.tui
                    .handle_input(&Key::new(format!("\x1b[{c};5:{phase}u")));
            }
        }
        assert_eq!(
            ui.actions.borrow().iter().copied().collect::<Vec<_>>(),
            [Action::Clear, Action::ToggleTools]
        );
    }

    #[tokio::test]
    async fn batch_41_follow_up_and_interrupt_preserve_paste() {
        use pi_tui::Component;
        let term = VirtualTerminal::new(100, 40);
        let (mut ui, _d) = make_ui(&term);
        let pasted = "界".repeat(1200);
        ui.editor.borrow_mut().handle_input(&Key::paste(&pasted));
        ui.handle_action(Action::FollowUp);
        assert_eq!(ui.editor.borrow().history()[0], pasted);
        ui.editor.borrow_mut().handle_input(&Key::paste(&pasted));
        ui.enqueue("queued".into(), "Queued");
        ui.handle_action(Action::Interrupt);
        assert_eq!(ui.editor.borrow().text(), format!("queued\n\n{pasted}"));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn batch_41_queued_and_late_events_do_not_cross_session_bindings() {
        let term = VirtualTerminal::new(100, 40);
        let (mut ui, _d) = make_ui(&term);
        tokio::task::block_in_place(|| {
            ui.start(InteractiveOptions::default()).unwrap();
            for command in ["reload", "new"] {
                let old = ui.tx.clone();
                old.send(UiMsg::Navigated(Some("queued old".into())))
                    .unwrap();
                let previous = ui.session();
                ui.run_command(command, "");
                assert!(!Arc::ptr_eq(&previous, &ui.session()));
                let _ = old.send(UiMsg::Navigated(Some("late old".into())));
                let _ = old.send(UiMsg::PromptDone);
                ui.pending_prompts = 1;
                ui.step(Duration::ZERO);
                assert!(ui.editor.borrow().text().is_empty());
                assert_eq!(ui.pending_prompts, 1);
                ui.pending_prompts = 0;
            }
            ui.shutdown();
        });
    }

    #[tokio::test]
    async fn batch_41_frame_budget_and_coalesced_snapshots() {
        let term = VirtualTerminal::new(100, 40);
        let (mut ui, _d) = make_ui(&term);
        ui.start(InteractiveOptions::default()).unwrap();
        ui.pending_prompts = 512;
        for _ in 0..512 {
            ui.tx.send(UiMsg::PromptDone).unwrap();
        }
        ui.step(Duration::ZERO);
        assert!((1..512).contains(&ui.pending_prompts));
        for _ in 0..16 {
            ui.step(Duration::ZERO);
        }
        assert_eq!(ui.pending_prompts, 0);
        let mut a = pi_ai::AssistantMessage::empty(&ui.session().model().unwrap());
        for n in 0..1024 {
            a.content = vec![Content::text(n.to_string())];
            ui.tx
                .send(UiMsg::Agent(AgentEvent::MessageUpdate {
                    message: AgentMessage::Assistant(a.clone()),
                    assistant_message_event: pi_ai::AssistantMessageEvent::Start {
                        partial: a.clone(),
                    },
                }))
                .unwrap();
        }
        ui.tx
            .send(UiMsg::Agent(AgentEvent::MessageEnd {
                message: AgentMessage::Assistant(a),
            }))
            .unwrap();
        ui.pending_prompts = 1;
        ui.tx.send(UiMsg::PromptDone).unwrap();
        {
            let inbox = ui.tx.inbox.lock().unwrap();
            assert_eq!(inbox.queue.len(), 3);
            assert!(
                matches!(&inbox.queue[0],UiMsg::Agent(AgentEvent::MessageUpdate{message: AgentMessage::Assistant(a),..}) if a.text()=="1023")
            );
            assert!(matches!(
                &inbox.queue[1],
                UiMsg::Agent(AgentEvent::MessageEnd { .. })
            ));
        }
        ui.step(Duration::ZERO);
        assert_eq!(ui.pending_prompts, 0);
        ui.shutdown();
    }

    #[tokio::test]
    async fn batch_41_bash_done_uses_final_snapshot_not_chunks() {
        use pi_tui::Component;
        let term = VirtualTerminal::new(100, 40);
        let (mut ui, _d) = make_ui(&term);
        let view = shared(BashExecutionView::new(&ui.theme, "cmd", false));
        ui.running_bash = Some(view.clone());
        ui.handle_msg(UiMsg::BashChunk("preview".into()));
        ui.handle_msg(UiMsg::BashDone(Ok(crate::bash_executor::BashResult {
            output: "final".into(),
            truncated: true,
            full_output_path: Some("out.log".into()),
            ..Default::default()
        })));
        let text = view.borrow_mut().render(100).join(" ");
        assert!(text.contains("final") && text.contains("out.log") && !text.contains("preview"));
    }

    #[tokio::test]
    async fn batch_41_existing_card_gets_both_final_argument_updates() {
        use pi_tui::Component;
        use serde_json::json;
        let term = VirtualTerminal::new(100, 40);
        let (mut ui, _d) = make_ui(&term);
        ui.add_tool_view("read", "a", json!({"path":"preview"}));
        let view = ui.pending_tools["a"].clone();
        let mut a = pi_ai::AssistantMessage::empty(&ui.session().model().unwrap());
        a.content = vec![Content::ToolCall(
            serde_json::from_value(json!({"id":"a","name":"read","arguments":{"path":"end.txt"}}))
                .unwrap(),
        )];
        ui.handle_agent_event(AgentEvent::MessageEnd {
            message: AgentMessage::Assistant(a),
        });
        assert!(view.borrow_mut().render(100).join(" ").contains("end.txt"));
        ui.handle_agent_event(AgentEvent::ToolExecutionStart {
            tool_call_id: "a".into(),
            tool_name: "read".into(),
            args: json!({"path":"start.txt"}),
        });
        assert!(view
            .borrow_mut()
            .render(100)
            .join(" ")
            .contains("start.txt"));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn batch_41_startup_prompts_are_pending_until_sequence_completes() {
        let term = VirtualTerminal::new(100, 40);
        let (mut ui, _d) = make_ui(&term);
        tokio::task::block_in_place(|| {
            ui.start(InteractiveOptions {
                initial_message: Some("alpha".into()),
                messages: vec!["beta".into(), "gamma".into()],
                ..Default::default()
            })
            .unwrap();
            assert!(!ui.is_idle());
            step_until(&mut ui, &term, |s| s.contains("faux: gamma"));
            let visible = screen(&term);
            let positions =
                ["alpha", "beta", "gamma"].map(|s| visible.find(&format!("faux: {s}")).unwrap());
            assert!(positions[0] < positions[1] && positions[1] < positions[2]);
            ui.shutdown();
        });
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn oauth_login_refreshes_catalog_only_on_success() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("models.json");
        let registry = ModelRegistry::new(
            Arc::new(AuthStorage::in_memory(Default::default())),
            Some(path.clone()),
        );
        std::fs::write(&path, r#"{"providers":{"local":{"api":"openai-completions","baseUrl":"http://localhost","models":[{"id":"new"}]}}}"#).unwrap();
        let failed =
            InteractiveUi::finish_login(registry.clone(), "local", Err(anyhow::anyhow!("已取消")))
                .await;
        assert!(matches!(failed, UiMsg::Error(_)));
        assert!(registry.find("local", "new").is_none());
        let ok = InteractiveUi::finish_login(registry.clone(), "local", Ok(())).await;
        assert!(matches!(ok, UiMsg::Status(_)));
        assert!(registry.find("local", "new").is_some());
        std::fs::write(path, "{").unwrap();
        let invalid = InteractiveUi::finish_login(registry, "local", Ok(())).await;
        assert!(matches!(invalid, UiMsg::Error(msg) if msg.contains("models.json")));
    }

    fn compaction_end(tokens: u64, aborted: bool, error_message: Option<String>) -> SessionEvent {
        SessionEvent::CompactionEnd {
            reason: CompactionReason::Manual,
            aborted,
            error_message,
            will_retry: false,
            result: Some(crate::compaction::CompactionResult {
                summary: "摘要".into(),
                first_kept_entry_id: String::new(),
                tokens_before: tokens,
                estimated_tokens_after: None,
                usage: None,
                details: None,
            }),
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn live_compaction_shows_top_notice_without_mutating_session() {
        let term = VirtualTerminal::new(100, 40);
        let (mut ui, _dir) = make_ui(&term);
        ui.start(InteractiveOptions::default()).unwrap();
        let s = ui.session();
        let count = {
            let mut sm = s.session_manager.lock().unwrap();
            sm.append_compaction("摘要", None, 42_000, None, None, None)
                .unwrap();
            sm.entries().len()
        };
        for tokens in [42_000, 55_000] {
            ui.handle_session_event(compaction_end(tokens, false, None));
            ui.step(Duration::ZERO);
            let text = screen(&term);
            let title = "[earlier messages compacted]";
            assert_eq!(text.matches(title).count(), 1, "{text}");
            let (notice, _) = text.split_once("[compaction]").unwrap();
            assert!(notice.contains(title) && notice.contains("/tree"));
            assert!(notice.contains(&super::super::components::format_thousands(tokens)));
        }
        ui.apply_theme(ui.theme.clone(), false);
        ui.step(Duration::ZERO);
        assert!(screen(&term).contains("[earlier messages compacted]"));
        ui.handle_msg(UiMsg::Navigated(None));
        ui.step(Duration::ZERO);
        assert!(!screen(&term).contains("[earlier messages compacted]"));
        ui.handle_session_event(compaction_end(42_000, false, None));
        ui.render_session(true);
        ui.step(Duration::ZERO);
        assert!(!screen(&term).contains("[earlier messages compacted]"));
        assert_eq!(s.session_manager.lock().unwrap().entries().len(), count);
        ui.shutdown();
    }

    #[tokio::test]
    async fn batch_13_compaction_cancel_restores_drafts_without_resending() {
        for action in [Some(Action::Interrupt), Some(Action::Dequeue), None] {
            let term = VirtualTerminal::new(100, 40);
            let (mut ui, _dir) = make_ui(&term);
            ui.handle_session_event(SessionEvent::CompactionStart {
                reason: CompactionReason::Manual,
            });
            for text in ["first", "first", "last"] {
                ui.enqueue(text.into(), "Queued");
            }
            ui.editor.borrow_mut().set_text("draft");
            if let Some(a) = action {
                ui.handle_action(a);
            }
            ui.handle_session_event(compaction_end(1, true, None));
            assert_eq!(ui.pending_prompts, 0);
            assert_eq!(ui.editor.borrow().text(), "first\n\nfirst\n\nlast\n\ndraft");
            assert!(ui.queued.is_empty());
        }
    }

    #[tokio::test]
    async fn batch_51_manual_compact_early_error_is_displayed_once() {
        let term = VirtualTerminal::new(100, 40);
        let (mut ui, _dir) = make_ui(&term);
        ui.start(InteractiveOptions::default()).unwrap();
        ui.run_command("compact", "");
        ui.tasks.drain().await;
        ui.step(Duration::ZERO);
        assert_eq!(screen(&term).matches("Nothing to compact").count(), 1);
        ui.shutdown();
    }

    #[tokio::test]
    async fn batch_13_shutdown_prevents_not_yet_polled_commands() {
        let term = VirtualTerminal::new(100, 40);
        let (mut ui, dir) = make_ui(&term);
        ui.run_bash("echo ran > late-marker".into(), false);
        ui.shutdown();
        ui.tasks.drain().await;
        assert!(!dir.path().join("late-marker").exists());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn aborted_or_failed_compaction_shows_no_top_notice() {
        let term = VirtualTerminal::new(100, 40);
        let (mut ui, _dir) = make_ui(&term);
        ui.start(InteractiveOptions::default()).unwrap();
        for event in [
            compaction_end(1, true, None),
            compaction_end(2, false, Some("失败".into())),
        ] {
            ui.handle_session_event(event);
            ui.step(Duration::ZERO);
            assert!(!screen(&term).contains("[earlier messages compacted]"));
        }
        ui.shutdown();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn prompt_shows_user_and_assistant_messages() {
        let term = VirtualTerminal::new(80, 30);
        let (mut ui, _d) = make_ui(&term);
        tokio::task::block_in_place(|| {
            ui.start(InteractiveOptions::default()).unwrap();
            step_until(&mut ui, &term, |s| {
                s.contains("faux/faux-1") || s.contains("faux-1")
            });
            type_line(&term, "hello there");
            step_until(&mut ui, &term, |s| s.contains("faux: hello there"));
            let s = screen(&term);
            assert!(s.contains("hello there"));
            assert!(s.contains("escape"), "header hints missing:\n{s}");
            // Run finished: no spinner left.
            step_until(&mut ui, &term, |s| !s.contains("Working..."));
            assert!(ui.is_idle());
            ui.shutdown();
        });
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn jsonl_transfer_preserves_originals() {
        let term = VirtualTerminal::new(100, 40);
        let (mut ui, dir) = make_ui(&term);
        tokio::task::block_in_place(|| {
            let cwd = dir.path().to_string_lossy();
            let mut sm = crate::session_manager::SessionManager::create(
                &cwd,
                Some(dir.path()),
                Default::default(),
            )
            .unwrap();
            sm.append_message(AgentMessage::user("history")).unwrap();
            let file = sm.session_file().unwrap().to_owned();
            let original = std::fs::read(&file).unwrap();
            *ui.session().session_manager.lock().unwrap() = sm;
            let old = ui.session();
            let backup = tempfile::tempdir().unwrap();
            let src = backup.path().join(file.file_name().unwrap());
            std::fs::write(&src, b"invalid").unwrap();
            ui.import(src.to_str().unwrap());
            assert_eq!(std::fs::read(&file).unwrap(), original);
            assert_eq!(std::fs::read(&src).unwrap(), b"invalid");
            let alias = dir.path().join("alias.jsonl");
            std::fs::hard_link(&file, &alias).unwrap();
            ui.export(alias.to_str().unwrap());
            ui.export(file.to_str().unwrap());
            assert_eq!(std::fs::read(&file).unwrap(), original);
            assert!(same_file::is_same_file(&file, &alias).unwrap());
            let src = backup.path().join("copy.jsonl");
            let dest = dir.path().join("copy.jsonl");
            let mut broken = original.clone();
            broken.extend_from_slice(b"{bad");
            std::fs::write(&src, &broken).unwrap();
            ui.import(src.to_str().unwrap());
            assert!(!dest.exists());
            assert_eq!(std::fs::read(&src).unwrap(), broken);
            assert!(Arc::ptr_eq(&old, &ui.session()));
            std::fs::write(&src, &original).unwrap();
            ui.import(src.to_str().unwrap());
            assert_eq!(ui.session().session_file().unwrap(), dest.to_string_lossy());
            assert_eq!(std::fs::read(dest).unwrap(), original);
        });
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn reload_preserves_saved_branch_root_and_failed_session() {
        let term = VirtualTerminal::new(100, 40);
        let (mut ui, dir) = make_ui(&term);
        tokio::task::block_in_place(|| {
            ui.start(InteractiveOptions::default()).unwrap();
            let mut sm = crate::session_manager::SessionManager::create(
                &dir.path().to_string_lossy(),
                Some(dir.path()),
                Default::default(),
            )
            .unwrap();
            let first = sm.append_message(AgentMessage::user("保留的节点")).unwrap();
            sm.append_message(AgentMessage::user("离开的分支")).unwrap();
            let file = sm.session_file().unwrap().to_owned();
            sm.branch_from(&first).unwrap();
            *ui.session().session_manager.lock().unwrap() = sm;
            let reload = |ui: &mut InteractiveUi| {
                type_line(&term, "/reload");
                ui.step(Duration::ZERO);
            };
            let old = ui.session();
            ui.set_loader("等待重试");
            reload(&mut ui);
            assert!(Arc::ptr_eq(&old, &ui.session()));
            assert!(ui.loader.is_some());
            ui.clear_loader();
            reload(&mut ui);
            assert!(!Arc::ptr_eq(&old, &ui.session()));
            assert_eq!(
                ui.session().session_manager.lock().unwrap().leaf_id(),
                Some(first.as_str())
            );
            assert_eq!(ui.session().conversation_messages().len(), 1);
            ui.session().session_manager.lock().unwrap().reset_leaf();
            reload(&mut ui);
            assert!(ui
                .session()
                .session_manager
                .lock()
                .unwrap()
                .leaf_id()
                .is_none());
            assert!(ui.session().conversation_messages().is_empty());
            let live = ui.session();
            std::fs::write(&file, "not-json").unwrap();
            reload(&mut ui);
            assert!(Arc::ptr_eq(&live, &ui.session()));
            assert_eq!(std::fs::read_to_string(file).unwrap(), "not-json");
            assert!(screen(&term).contains("已保留原会话"));
            ui.shutdown();
        });
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn settings_reload_and_persistence_in_isolated_ui() {
        // 键绑定和主题为进程全局，避免与其他并发交互测试相互覆盖。
        const CHILD: &str = "PI_TEST_ISOLATED_SETTINGS";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "modes::interactive::mode::tests::settings_reload_and_persistence_in_isolated_ui"])
                .env(CHILD, "1").output().unwrap();
            assert!(output.status.success(), "{output:?}");
            return;
        }
        tokio::task::block_in_place(|| {
            let term = VirtualTerminal::new(100, 40);
            let (mut ui, dir) = make_ui(&term);
            let agent = dir.path().join("agent");
            std::fs::create_dir_all(&agent).unwrap();
            let load = || SettingsManager::create(dir.path(), Some(&agent));
            *ui.session().settings.write() = load();
            ui.start(InteractiveOptions::default()).unwrap();
            let original_id = ui
                .session()
                .session_manager
                .lock()
                .unwrap()
                .session_id()
                .to_owned();
            std::fs::write(
                agent.join("settings.json"),
                r#"{"theme":"dark","hideThinkingBlock":true,"retry":{"enabled":false}}"#,
            )
            .unwrap();
            std::fs::write(
                agent.join("keybindings.json"),
                r#"{"app.model.select":"ctrl+n","tui.select.down":"ctrl+k"}"#,
            )
            .unwrap();
            let send = |ui: &mut InteractiveUi, input: &str| {
                term.send_input(input);
                assert!(ui.step(Duration::ZERO));
            };
            send(&mut ui, "/reload\r");
            assert_eq!(
                ui.session().session_manager.lock().unwrap().session_id(),
                original_id
            );
            assert!(ui.hide_thinking);
            assert!(!ui.session().auto_retry_enabled());
            send(&mut ui, "/hotkeys\r");
            assert!(screen(&term).contains("ctrl+n"));
            assert!(screen(&term).contains("ctrl+k"));
            assert!(screen(&term).contains("shift+enter / ctrl+j / \\+enter"));
            send(&mut ui, "\x0e");
            assert!(matches!(ui.picker, Some((PickerKind::Model, _))));
            send(&mut ui, "\x1b");
            send(&mut ui, "/settings\r\x0b\x0b");
            assert_eq!(
                ui.picker
                    .as_ref()
                    .unwrap()
                    .1
                    .borrow()
                    .selected_value()
                    .as_deref(),
                Some("autoRetry")
            );
            send(&mut ui, "\r");
            send(&mut ui, "\x1b");
            for key in [
                "autoCompact",
                "hideThinking",
                "steeringMode",
                "followUpMode",
                "thinking",
            ] {
                ui.change_setting(key);
            }
            let before = ui.header.borrow().text().to_owned();
            ui.handle_picker_result(PickerKind::Theme, PickerResult::Selected("light".into()));
            assert_ne!(ui.header.borrow().text(), before);
            assert_eq!(ui.header.borrow().text(), header_text(&ui.theme));
            assert_eq!(
                ui.picker
                    .as_ref()
                    .unwrap()
                    .1
                    .borrow()
                    .selected_value()
                    .as_deref(),
                Some("theme")
            );
            send(&mut ui, "\r");
            assert!(matches!(ui.picker, Some((PickerKind::Theme, _))));
            send(&mut ui, "\x1b");
            assert_eq!(
                ui.picker
                    .as_ref()
                    .unwrap()
                    .1
                    .borrow()
                    .selected_value()
                    .as_deref(),
                Some("theme")
            );
            send(&mut ui, "\x1b");
            let saved = load();
            assert_eq!(saved.theme().as_deref(), Some("light"));
            assert_eq!(
                saved.compaction_enabled(),
                ui.session().auto_compaction_enabled()
            );
            assert!(saved.retry_enabled());
            assert!(!saved.hide_thinking_block());
            assert_eq!(saved.steering_mode(), "all");
            assert_eq!(saved.follow_up_mode(), "all");
            assert_eq!(
                saved.default_thinking_level(),
                Some(ui.session().thinking_level())
            );
            send(&mut ui, "/new\r");
            assert_ne!(
                ui.session().session_manager.lock().unwrap().session_id(),
                original_id
            );
            assert_eq!(
                ui.session().auto_compaction_enabled(),
                saved.compaction_enabled()
            );
            assert!(ui.session().auto_retry_enabled());
            assert_eq!(ui.session().steering_mode(), "all");
            assert_eq!(ui.session().follow_up_mode(), "all");
            assert_eq!(
                Some(ui.session().thinking_level()),
                saved.default_thinking_level()
            );
            assert!(!ui.hide_thinking);
            let mut model = pi_ai::providers::faux::FauxProvider::model();
            model.reasoning = false;
            ui.session().set_model(model).unwrap();
            ui.change_setting("thinking");
            ui.step(Duration::ZERO);
            assert!(screen(&term).contains("Current model does not support thinking"));
            assert_eq!(
                load().default_thinking_level(),
                saved.default_thinking_level()
            );
            let entry = ui
                .session()
                .session_manager
                .lock()
                .unwrap()
                .append_custom_entry("reload-test", None)
                .unwrap();
            std::fs::write(agent.join("keybindings.json"), "{").unwrap();
            send(&mut ui, "/reload\r");
            assert_eq!(
                ui.session().session_manager.lock().unwrap().leaf_id(),
                Some(entry.as_str())
            );
            assert!(screen(&term).contains("keybindings.json"));
            ui.handle_picker_result(PickerKind::Theme, PickerResult::Selected("system".into()));
            assert_eq!(ui.theme_setting, "system");
            send(&mut ui, "\x1b");
            let project = dir.path().join(".pi");
            std::fs::create_dir_all(&project).unwrap();
            std::fs::write(
                project.join("settings.json"),
                r#"{"retry":{"enabled":false}}"#,
            )
            .unwrap();
            send(&mut ui, "/reload\r");
            ui.change_setting("autoRetry");
            ui.step(Duration::ZERO);
            assert!(screen(&term).contains("优先使用项目设置"));
            std::fs::write(agent.join("settings.json"), "{").unwrap();
            send(&mut ui, "/reload\r");
            send(&mut ui, "\x14");
            assert!(screen(&term).contains("无法保存全局设置"));
            assert_eq!(
                std::fs::read_to_string(agent.join("settings.json")).unwrap(),
                "{"
            );
            send(&mut ui, "\x0c");
            assert!(matches!(ui.picker, Some((PickerKind::Model, _))));
            ui.shutdown();
        });
    }

    fn seed_tree(ui: &InteractiveUi) {
        let session = ui.session();
        let mut sm = session.session_manager.lock().unwrap();
        for i in 0..20 {
            sm.append_message(AgentMessage::user(format!("节点{i}")))
                .unwrap();
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn single_step_batched_keys_route_across_focus_changes() {
        let term = VirtualTerminal::new(100, 40);
        let (mut ui, _dir) = make_ui(&term);
        tokio::task::block_in_place(|| {
            ui.start(InteractiveOptions::default()).unwrap();
            let send = |ui: &mut InteractiveUi, keys: &str| {
                term.send_input(keys);
                assert!(ui.step(Duration::ZERO));
            };
            let selected =
                |ui: &InteractiveUi| ui.picker.as_ref().unwrap().1.borrow().selected_value();
            send(&mut ui, "/settings\r\x1b[B");
            assert_eq!(selected(&ui).as_deref(), Some("compactThreshold"));
            let before = ui.session().auto_compaction_enabled();
            send(&mut ui, "\x1b[A\r\x1b[B");
            assert_ne!(ui.session().auto_compaction_enabled(), before);
            assert_eq!(selected(&ui).as_deref(), Some("compactThreshold"));
            send(&mut ui, "\x1b");
            send(&mut ui, "\x0cclaude");
            assert!(
                screen(&term).contains("Search: claude"),
                "{}",
                screen(&term)
            );
            assert!(ui.editor.borrow().text().is_empty());
            send(&mut ui, "\x1b");
            seed_tree(&ui);
            send(&mut ui, "/tree\r");
            assert!(matches!(ui.picker, Some((PickerKind::Tree, _))));
            send(&mut ui, "\r");
            assert!(matches!(ui.picker, Some((PickerKind::TreeSummary(_), _))));
            send(&mut ui, "\x1b");
            send(&mut ui, "/tree\r");
            send(&mut ui, "\r\x1b");
            assert!(ui.picker.is_none());
            ui.shutdown();
        });
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn short_terminal_clips_picker_without_full_redraw_storm() {
        let term = VirtualTerminal::new(80, 12);
        let (mut ui, _dir) = make_ui(&term);
        tokio::task::block_in_place(|| {
            ui.start(InteractiveOptions::default()).unwrap();
            seed_tree(&ui);
            for (cmd, title) in [("/settings", "Settings"), ("/tree", "Session tree")] {
                type_line(&term, cmd);
                ui.step(Duration::ZERO);
                let redraws = ui.tui.full_redraws();
                let mut last = String::new();
                for i in 0..6 {
                    if i > 0 {
                        term.send_input("\x1b[B");
                        ui.step(Duration::ZERO);
                    }
                    let text = screen(&term);
                    assert!(text.contains(title), "{text}");
                    let line = text
                        .lines()
                        .find(|s| s.contains('→'))
                        .unwrap_or_else(|| panic!("{text}"));
                    assert_ne!(line, last, "{text}");
                    last = line.to_owned();
                    assert_eq!(ui.tui.full_redraws(), redraws, "{text}");
                }
                term.resize(80, 9);
                ui.step(Duration::ZERO);
                assert!(screen(&term).contains('→'));
                term.resize(80, 12);
                term.send_input("\x1b");
                ui.step(Duration::ZERO);
            }
            ui.shutdown();
        });
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn jump_and_completion_do_not_survive_picker_switches() {
        let term = VirtualTerminal::new(90, 30);
        let (mut ui, _dir) = make_ui(&term);
        tokio::task::block_in_place(|| {
            ui.start(InteractiveOptions::default()).unwrap();
            let send = |ui: &mut InteractiveUi, input: &str| {
                term.send_input(input);
                ui.step(Duration::ZERO);
            };
            send(&mut ui, "\x1d");
            assert!(ui.editor.borrow().is_in_jump_mode());
            send(&mut ui, "\x1b");
            send(&mut ui, "a");
            assert_eq!(ui.editor.borrow().text(), "a");
            send(&mut ui, "\x1d\x0fb");
            assert_eq!(ui.editor.borrow().text(), "ab");
            send(&mut ui, "\x1d");
            ui.editor.borrow_mut().set_text("替换");
            assert!(!ui.editor.borrow().is_in_jump_mode());
            send(&mut ui, "\x1d\x0c");
            assert!(!ui.editor.borrow().is_in_jump_mode());
            send(&mut ui, "\x1b");
            send(&mut ui, "\x03/se");
            assert!(ui.editor.borrow().is_showing_autocomplete());
            send(&mut ui, "\x0c");
            assert!(ui.picker.is_some());
            send(&mut ui, "\x1b");
            assert!(!ui.editor.borrow().is_showing_autocomplete());
            assert_eq!(ui.editor.borrow().text(), "/se");
            ui.shutdown();
        });
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn settings_apply_once_after_leaving_tools_and_main_menu() {
        let term = VirtualTerminal::new(100, 18);
        let (mut ui, dir) = make_ui(&term);
        tokio::task::block_in_place(|| {
            let agent = dir.path().join("agent");
            std::fs::create_dir_all(&agent).unwrap();
            *ui.session().settings.write() = SettingsManager::create(dir.path(), Some(&agent));
            ui.start(InteractiveOptions::default()).unwrap();
            let send = |ui: &mut InteractiveUi, s: &str| {
                term.send_input(s);
                ui.step(Duration::from_millis(5));
            };
            let old = ui.session();
            old.verification.note_mutation();
            ui.editor.borrow_mut().set_text("草稿");
            ui.open_settings_picker();
            for _ in 0..8 {
                send(&mut ui, "\x1b[B");
            }
            for key in [
                "\r", "\x1b[B", "\r", " ", "\x1b[B", "\r", "\x1b", "\x1b[B", "\r",
            ] {
                send(&mut ui, key);
            }
            let saved = SettingsManager::create(dir.path(), Some(&agent));
            assert_eq!(saved.efficiency_flags(true), [true; 6]);
            assert_eq!(saved.transport(), "sse");
            assert!(Arc::ptr_eq(&old, &ui.session()));
            old.steer("待处理", vec![]).unwrap();
            ui.pending_prompts = 1;
            send(&mut ui, "\x1b");
            assert!(Arc::ptr_eq(&old, &ui.session()));
            ui.handle_msg(UiMsg::PromptDone);
            ui.step(Duration::ZERO);
            let now = ui.session();
            assert!(!Arc::ptr_eq(&old, &now));
            assert!(Arc::ptr_eq(&old.verification, &now.verification));
            assert!(now.agent.has_queued_messages());
            assert_eq!(ui.editor.borrow().text(), "草稿");
            assert_eq!(
                old.session_manager.lock().unwrap().session_id(),
                now.session_manager.lock().unwrap().session_id()
            );
            assert!(now.agent.system_prompt().contains("Issue independent"));
            for name in ["grep", "find"] {
                assert!(now.agent.tools().iter().any(|t| t.name() == name));
            }
            ui.open_settings_picker();
            for _ in 0..8 {
                send(&mut ui, "\x1b[B");
            }
            for key in ["\r", "\r", "\x1b"] {
                send(&mut ui, key);
            }
            assert!(Arc::ptr_eq(&now, &ui.session()));
            ui.shutdown();
        });
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn settings_failed_write_preserves_session_and_does_not_leak_into_retry() {
        let term = VirtualTerminal::new(100, 25);
        let (mut ui, dir) = make_ui(&term);
        tokio::task::block_in_place(|| {
            let agent = dir.path().join("agent");
            std::fs::create_dir_all(&agent).unwrap();
            let path = agent.join("settings.json");
            let old = ui.session();
            *old.settings.write() = SettingsManager::create(dir.path(), Some(&agent));
            ui.start(InteractiveOptions::default()).unwrap();
            ui.open_settings_picker();
            std::fs::write(&path, b"{").unwrap();
            ui.change_setting("efficiency");
            assert_eq!(std::fs::read(&path).unwrap(), b"{");
            assert_eq!(old.settings.read().efficiency_flags(false), [false; 6]);
            std::fs::write(&path, b"{}").unwrap();
            ui.change_setting("transport");
            ui.close_picker();
            ui.apply_pending_preferences();
            assert!(!Arc::ptr_eq(&old, &ui.session()));
            let saved = SettingsManager::create(dir.path(), Some(&agent));
            assert_eq!(saved.transport(), "sse");
            assert!(saved.global_settings().get("experimental").is_none());
            ui.shutdown();
        });
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn settings_arrow_navigation() {
        let term = VirtualTerminal::new(100, 40);
        let (mut ui, _d) = make_ui(&term);
        tokio::task::block_in_place(|| {
            ui.start(InteractiveOptions::default()).unwrap();
            type_line(&term, "/settings");
            step_until(&mut ui, &term, |s| s.contains("Auto-compact"));
            for (seq, key) in [
                ("\x1b[B", "compactThreshold"),
                ("\x1b[B", "autoRetry"),
                ("\x1b[B", "hideThinking"),
                ("\x1b[A", "autoRetry"),
            ] {
                term.send_input(seq);
                ui.step(Duration::from_millis(5));
                assert_eq!(
                    ui.picker
                        .as_ref()
                        .unwrap()
                        .1
                        .borrow()
                        .selected_value()
                        .as_deref(),
                    Some(key)
                );
            }
            ui.shutdown();
        });
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn slash_commands_and_bash() {
        let term = VirtualTerminal::new(100, 40);
        let (mut ui, _d) = make_ui(&term);
        tokio::task::block_in_place(|| {
            ui.start(InteractiveOptions::default()).unwrap();
            type_line(&term, "/hotkeys");
            step_until(&mut ui, &term, |s| s.contains("Keyboard shortcuts"));
            type_line(&term, "/share");
            step_until(&mut ui, &term, |s| s.contains("/share confirm"));
            type_line(&term, "/login");
            step_until(&mut ui, &term, |s| s.contains("openai-codex"));
            type_line(&term, "/session");
            step_until(&mut ui, &term, |s| s.contains("Session info"));
            type_line(&term, "/name demo");
            step_until(&mut ui, &term, |s| s.contains("Session name set: demo"));
            type_line(&term, "!echo from-bash");
            step_until(&mut ui, &term, |s| {
                s.contains("from-bash") && s.contains("$ echo")
            });
            step_until(&mut ui, &term, |_| ui_idle_hack());
            ui.shutdown();
        });
    }

    fn ui_idle_hack() -> bool {
        true
    }

    #[test]
    fn changing_model_scope_preserves_other_patterns_and_thinking() {
        let first = pi_ai::providers::faux::FauxProvider::model();
        let mut second = first.clone();
        second.id = "faux-2".into();
        let models = [first, second];
        let patterns = vec!["faux/*:high".to_string(), "unavailable/model".to_string()];
        let updated = toggle_scope(&patterns, &models, "faux/faux-1");
        assert_eq!(updated, ["faux/faux-2:high", "unavailable/model"]);
        let items = scope_items(&models, &updated);
        assert!(!items[0].label.contains('✓'));
        assert!(items[1].label.contains('✓'));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn scoped_models_and_prompt_completion() {
        let term = VirtualTerminal::new(100, 40);
        let (mut ui, dir) = make_ui(&term);
        tokio::task::block_in_place(|| {
            let prompts = dir.path().join("agent/prompts");
            std::fs::create_dir_all(&prompts).unwrap();
            std::fs::write(prompts.join("custom-prompt.md"), "测试模板").unwrap();
            ui.start(InteractiveOptions::default()).unwrap();
            let send = |ui: &mut InteractiveUi, keys: &str| {
                term.send_input(keys);
                assert!(ui.step(Duration::ZERO));
            };
            send(&mut ui, "/reload\r");
            send(&mut ui, "/custom-p");
            assert!(screen(&term).contains("custom-prompt"), "{}", screen(&term));
            send(&mut ui, "\x03");
            send(&mut ui, "/scoped-models\rfaux-1\r");
            assert!(matches!(ui.picker, Some((PickerKind::ScopedModels, _))));
            assert!(screen(&term).contains("Search: faux-1"));
            assert_eq!(
                ui.session().settings.read().enabled_models().unwrap(),
                ["faux/faux-1"]
            );
            send(&mut ui, "\r");
            assert!(ui.session().settings.read().enabled_models().is_none());
            send(&mut ui, "\x1b");
            ui.shutdown();
        });
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn model_picker_and_thinking_cycle() {
        let term = VirtualTerminal::new(100, 40);
        let (mut ui, _d) = make_ui(&term);
        tokio::task::block_in_place(|| {
            ui.start(InteractiveOptions::default()).unwrap();
            // ctrl+l opens the model picker, escape closes it again.
            term.send_input("\x0c");
            step_until(&mut ui, &term, |s| s.contains("Select model"));
            term.send_input("\x1b");
            step_until(&mut ui, &term, |s| !s.contains("Select model"));
            // /thinking with a value sets it (the faux model has no reasoning → error or status).
            type_line(&term, "/thinking nonsense");
            step_until(&mut ui, &term, |s| s.contains("Unknown thinking level"));
            ui.shutdown();
        });
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn ctrl_c_twice_exits_and_ctrl_d_exits_on_empty() {
        let term = VirtualTerminal::new(80, 24);
        let (mut ui, _d) = make_ui(&term);
        tokio::task::block_in_place(|| {
            ui.start(InteractiveOptions::default()).unwrap();
            term.send_input("abc");
            ui.step(Duration::from_millis(5));
            // 先清空编辑器，忙碌期只请求中断；空闲时才允许连续两次退出。
            term.send_input("\x03");
            assert!(ui.step(Duration::from_millis(5)));
            ui.set_loader("等待任务");
            term.send_input("\x03");
            assert!(ui.step(Duration::ZERO));
            assert!(ui.last_ctrl_c.is_none());
            ui.clear_loader();
            term.send_input("\x03");
            assert!(ui.step(Duration::from_millis(5)));
            assert!(screen(&term).contains("一秒内再次按"));
            ui.last_ctrl_c = Some(Instant::now() - Duration::from_millis(600));
            term.send_input("\x03");
            assert!(!ui.step(Duration::from_millis(5)));
            ui.shutdown();
        });
        let term = VirtualTerminal::new(80, 24);
        let (mut ui, _d) = make_ui(&term);
        tokio::task::block_in_place(|| {
            ui.start(InteractiveOptions::default()).unwrap();
            term.send_input("\x04");
            assert!(!ui.step(Duration::from_millis(5)));
            ui.shutdown();
        });
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn new_session_and_tree_navigation() {
        let term = VirtualTerminal::new(100, 40);
        let (mut ui, _d) = make_ui(&term);
        tokio::task::block_in_place(|| {
            ui.start(InteractiveOptions::default()).unwrap();
            type_line(&term, "first question");
            step_until(&mut ui, &term, |s| s.contains("faux: first question"));
            step_until(&mut ui, &term, |_| true);
            while !ui.is_idle() {
                ui.step(Duration::from_millis(5));
            }
            // /tree lists the entries; picking the user message puts its text back in the
            // editor (summary choice: "No summary").
            type_line(&term, "/tree");
            step_until(&mut ui, &term, |s| s.contains("Session tree"));
            step_until(&mut ui, &term, |s| s.contains("user: first question"));
            term.send_input("first");
            ui.step(Duration::from_millis(5));
            term.send_input("\r");
            step_until(&mut ui, &term, |s| s.contains("Summarize branch?"));
            term.send_input("\r");
            step_until(&mut ui, &term, |s| {
                s.contains("Navigated to selected point")
            });
            assert!(!screen(&term).contains("faux: first question"));
            assert_eq!(ui.editor.borrow().text(), "first question");
            // /new clears the chat.
            ui.editor.borrow_mut().set_text("");
            type_line(&term, "/new");
            step_until(&mut ui, &term, |s| s.contains("New session started"));
            ui.shutdown();
        });
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn update_available_shows_english_header_notice_and_toggles_setting() {
        let term = VirtualTerminal::new(100, 40);
        let (mut ui, _d) = make_ui(&term);
        ui.start(InteractiveOptions::default()).unwrap();
        ui.handle_msg(UiMsg::UpdateAvailable("9.9.9".into()));
        ui.step(Duration::ZERO);
        let expected = "↑ v9.9.9 available · run pi-rs self-update";
        assert!(screen(&term).contains(expected), "{}", screen(&term));

        // 切换主题后顶部更新提示依然保留。
        ui.apply_theme(Arc::new(Theme::light()), false);
        ui.step(Duration::ZERO);
        assert!(screen(&term).contains(expected), "{}", screen(&term));

        // /settings 菜单可以切换 checkForUpdates 全局开关。
        assert!(ui.session().settings.read().check_for_updates());
        ui.change_setting("checkForUpdates");
        assert!(!ui.session().settings.read().check_for_updates());
        ui.change_setting("checkForUpdates");
        assert!(ui.session().settings.read().check_for_updates());
        ui.shutdown();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn e01_settings_menu_cycles_compact_threshold_and_preserves_custom_until_changed() {
        let term = VirtualTerminal::new(100, 40);
        let (mut ui, _d) = make_ui(&term);
        ui.start(InteractiveOptions::default()).unwrap();

        // 手填非预设比例（0.75）打开菜单只展示，不自动取整写回。
        ui.session()
            .settings
            .write()
            .set_compaction_trigger_percent(Some(0.75))
            .unwrap();
        ui.open_settings_picker_selected(Some("compactThreshold"));
        ui.step(Duration::ZERO);
        assert!(screen(&term).contains("75%"), "{}", screen(&term));
        assert_eq!(
            ui.session()
                .settings
                .read()
                .global_compaction_trigger_percent()
                .unwrap(),
            Some(0.75)
        );

        // 显式在菜单切换后按预设依次下降到 Default。
        ui.change_setting("compactThreshold");
        assert_eq!(
            ui.session()
                .settings
                .read()
                .global_compaction_trigger_percent()
                .unwrap(),
            Some(0.6)
        );
        ui.change_setting("compactThreshold");
        assert_eq!(
            ui.session()
                .settings
                .read()
                .global_compaction_trigger_percent()
                .unwrap(),
            Some(0.5)
        );
        ui.change_setting("compactThreshold");
        assert_eq!(
            ui.session()
                .settings
                .read()
                .global_compaction_trigger_percent()
                .unwrap(),
            None
        );
        ui.change_setting("compactThreshold");
        assert_eq!(
            ui.session()
                .settings
                .read()
                .global_compaction_trigger_percent()
                .unwrap(),
            Some(0.9)
        );
        ui.shutdown();
    }
}
