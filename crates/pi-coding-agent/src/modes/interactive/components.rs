//! Chat components for interactive mode (ports of `modes/interactive/components/*.ts`):
//! user and assistant messages, tool executions, user bash commands, compaction and branch
//! summaries, plain notices and the footer.
//!
//! Every component renders to plain lines for a given width; the TUI does the differential
//! drawing. Components that can collapse implement [`Expandable`] so ctrl+o can toggle all
//! of them at once.

use super::theme::Theme;
use super::tool_render::{key_hint, render_call, render_result, ResultView, EXPAND_KEY};
use crate::session::AgentSession;
use pi_agent::types::AgentToolResult;
use pi_ai::types::{AssistantMessage, Content, StopReason};
use pi_tui::components::markdown::DefaultTextStyle;
use pi_tui::utils::{apply_background_to_line, truncate_to_width, visible_width};
use pi_tui::{Component, Loader, Markdown, Text};
use serde_json::Value;
use std::sync::Arc;

/// A component whose details can be shown or hidden with ctrl+o.
pub trait Expandable: Component {
    fn set_expanded(&mut self, expanded: bool);
}

/// Wrap `lines` to the content width and put them in a padded, optionally colored box
/// (what `Box` does in pi-tui).
pub fn boxed(
    lines: &[String],
    width: usize,
    padding_x: usize,
    padding_y: usize,
    bg: Option<&dyn Fn(&str) -> String>,
) -> Vec<String> {
    let content_width = width.saturating_sub(padding_x * 2).max(1);
    let pad = " ".repeat(padding_x);
    let mut out = Vec::new();
    let finish = |l: String| match bg {
        Some(bg) => apply_background_to_line(&l, width, bg),
        None => l,
    };
    for _ in 0..padding_y {
        out.push(finish(String::new()));
    }
    for line in lines {
        for w in pi_tui::wrap_text_with_ansi(line, content_width) {
            out.push(finish(format!("{pad}{w}")));
        }
    }
    for _ in 0..padding_y {
        out.push(finish(String::new()));
    }
    out
}

// ---------------------------------------------------------------------------
// User message
// ---------------------------------------------------------------------------

/// A user message: markdown on the userMessageBg background, padded by one line.
pub struct UserMessageView {
    md: Markdown,
}

impl UserMessageView {
    pub fn new(text: &str, theme: &Arc<Theme>) -> Self {
        let md = Markdown::new(text, 1, 1, theme.markdown_theme()).with_default_style(
            DefaultTextStyle {
                color: Some(theme.fg_fn("userMessageText")),
                bg_color: Some(theme.bg_fn("userMessageBg")),
                ..Default::default()
            },
        );
        UserMessageView { md }
    }
}

impl Component for UserMessageView {
    fn render(&mut self, width: usize) -> Vec<String> {
        self.md.render(width)
    }
    fn invalidate(&mut self) {
        self.md.invalidate();
    }
}

// ---------------------------------------------------------------------------
// Assistant message
// ---------------------------------------------------------------------------

/// An assistant message: text blocks as markdown, thinking runs in italics (or a
/// "Thinking..." label when hidden), and a line for truncated, aborted or failed responses.
pub struct AssistantMessageView {
    theme: Arc<Theme>,
    hide_thinking: bool,
    message: Option<AssistantMessage>,
    parts: Vec<Box<dyn Component>>,
}

impl AssistantMessageView {
    pub fn new(theme: &Arc<Theme>, hide_thinking: bool) -> Self {
        AssistantMessageView {
            theme: theme.clone(),
            hide_thinking,
            message: None,
            parts: Vec::new(),
        }
    }

    pub fn message(&self) -> Option<&AssistantMessage> {
        self.message.as_ref()
    }

    pub fn set_hide_thinking(&mut self, hide: bool) {
        self.hide_thinking = hide;
        if let Some(m) = self.message.take() {
            self.update(m);
        }
    }

    /// Rebuild from the latest (possibly still streaming) message.
    pub fn update(&mut self, message: AssistantMessage) {
        let t = &self.theme;
        let mut parts: Vec<Box<dyn Component>> = Vec::new();
        // A blank line goes before the first visible block, and after each thinking run.
        let mut needs_spacer = true;
        let push = |parts: &mut Vec<Box<dyn Component>>, c: Box<dyn Component>, ns: &mut bool| {
            if *ns {
                parts.push(Box::new(pi_tui::Spacer::new(1)));
                *ns = false;
            }
            parts.push(c);
        };
        let mut i = 0;
        while i < message.content.len() {
            match &message.content[i] {
                Content::Text(tc) if !tc.text.trim().is_empty() => {
                    let md = Markdown::new(tc.text.trim(), 1, 0, t.markdown_theme());
                    push(&mut parts, Box::new(md), &mut needs_spacer);
                }
                Content::Thinking(_) => {
                    // Consecutive thinking blocks render as one run.
                    let mut blocks = Vec::new();
                    while let Some(Content::Thinking(th)) = message.content.get(i) {
                        if !th.thinking.trim().is_empty() {
                            blocks.push(th.thinking.trim().to_string());
                        }
                        i += 1;
                    }
                    i -= 1;
                    if !blocks.is_empty() {
                        let c: Box<dyn Component> = if self.hide_thinking {
                            Box::new(Text::new(
                                t.italic(&t.fg("thinkingText", "Thinking...")),
                                1,
                                0,
                            ))
                        } else {
                            Box::new(
                                Markdown::new(blocks.join("\n\n"), 1, 0, t.markdown_theme())
                                    .with_default_style(DefaultTextStyle {
                                        color: Some(t.fg_fn("thinkingText")),
                                        italic: true,
                                        ..Default::default()
                                    }),
                            )
                        };
                        push(&mut parts, c, &mut needs_spacer);
                        needs_spacer = true;
                    }
                }
                _ => {}
            }
            i += 1;
        }

        let has_tool_calls = message
            .content
            .iter()
            .any(|c| matches!(c, Content::ToolCall(_)));
        let status = match message.stop_reason {
            StopReason::Length => Some("Response was truncated before completion.".to_string()),
            StopReason::Aborted if !has_tool_calls => Some(
                message
                    .error_message
                    .clone()
                    .filter(|m| m != "Request was aborted")
                    .unwrap_or_else(|| "Operation aborted".into()),
            ),
            StopReason::Error if !has_tool_calls => Some(format!(
                "Error: {}",
                message
                    .error_message
                    .clone()
                    .unwrap_or_else(|| "Unknown error".into())
            )),
            _ => None,
        };
        if let Some(s) = status {
            parts.push(Box::new(pi_tui::Spacer::new(1)));
            parts.push(Box::new(Text::new(t.fg("error", &s), 1, 0)));
        }
        self.parts = parts;
        self.message = Some(message);
    }
}

impl Component for AssistantMessageView {
    fn render(&mut self, width: usize) -> Vec<String> {
        self.parts
            .iter_mut()
            .flat_map(|p| p.render(width))
            .collect()
    }
    fn invalidate(&mut self) {
        if let Some(m) = self.message.take() {
            self.update(m);
        }
    }
}

// ---------------------------------------------------------------------------
// Tool execution
// ---------------------------------------------------------------------------

/// One tool call: a colored box with the call header and the (partial) result.
pub struct ToolExecutionView {
    theme: Arc<Theme>,
    pub name: String,
    pub tool_call_id: String,
    args: Value,
    result: Option<AgentToolResult>,
    is_error: bool,
    is_partial: bool,
    expanded: bool,
    duration_ms: Option<u64>,
}

impl ToolExecutionView {
    pub fn new(theme: &Arc<Theme>, name: &str, tool_call_id: &str, args: Value) -> Self {
        ToolExecutionView {
            theme: theme.clone(),
            name: name.to_string(),
            tool_call_id: tool_call_id.to_string(),
            args,
            result: None,
            is_error: false,
            is_partial: true,
            expanded: false,
            duration_ms: None,
        }
    }

    /// Arguments grew while the model was still streaming the call.
    pub fn update_args(&mut self, args: Value) {
        self.args = args;
    }

    /// A partial (`is_partial`) or final result.
    pub fn update_result(
        &mut self,
        result: AgentToolResult,
        is_error: bool,
        is_partial: bool,
        duration_ms: Option<u64>,
    ) {
        self.is_error = is_error || result.is_error;
        self.result = Some(result);
        self.is_partial = is_partial;
        self.duration_ms = duration_ms;
    }

    pub fn is_done(&self) -> bool {
        !self.is_partial
    }
}

impl Component for ToolExecutionView {
    fn render(&mut self, width: usize) -> Vec<String> {
        let t = &self.theme;
        let token = if self.is_partial {
            "toolPendingBg"
        } else if self.is_error {
            "toolErrorBg"
        } else {
            "toolSuccessBg"
        };
        let mut body = vec![render_call(t, &self.name, &self.args)];
        if let Some(r) = &self.result {
            let lines = render_result(
                t,
                &ResultView {
                    name: &self.name,
                    args: &self.args,
                    result: r,
                    is_error: self.is_error,
                    is_partial: self.is_partial,
                    expanded: self.expanded,
                    duration_ms: self.duration_ms,
                    width: width.saturating_sub(2),
                },
            );
            if !lines.is_empty() {
                // Bash results bring their own leading blank line.
                if self.name != "bash" && !lines[0].is_empty() {
                    body.push(String::new());
                }
                body.extend(lines);
            }
        }
        let bg = |s: &str| t.bg(token, s);
        let mut out = vec![String::new()];
        out.extend(boxed(&body, width, 1, 1, Some(&bg)));
        out
    }
}

impl Expandable for ToolExecutionView {
    fn set_expanded(&mut self, expanded: bool) {
        self.expanded = expanded;
    }
}

// ---------------------------------------------------------------------------
// User bash command (`!cmd`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BashStatus {
    Running,
    Complete,
    Cancelled,
    Error,
}

/// A `!command` the user ran: borders, the command, output preview and its exit status.
pub struct BashExecutionView {
    theme: Arc<Theme>,
    command: String,
    /// `!!` commands are dim: their output stays out of the model context.
    exclude_from_context: bool,
    output: String,
    status: BashStatus,
    exit_code: Option<i32>,
    truncated: bool,
    full_output_path: Option<String>,
    expanded: bool,
    loader: Loader,
}

const BASH_PREVIEW_LINES: usize = 20;

/// 接收端和视图用相同的尾窗，避免渲染前的分块在通道中积成全文。
pub(super) fn append_bash_tail(output: &mut String, chunk: &str) -> bool {
    use crate::tools::truncate::{DEFAULT_MAX_BYTES, DEFAULT_MAX_LINES};
    // 历史消息可能一次交来整个大块。先定位尾部，避免 drain 后仍保留全文容量。
    let mut skipped = false;
    let mut chunk = chunk;
    if chunk.len() > DEFAULT_MAX_BYTES {
        let mut bytes = 0;
        for (pos, c) in chunk.char_indices().rev().filter(|(_, c)| *c != '\r') {
            bytes += c.len_utf8();
            if bytes > DEFAULT_MAX_BYTES {
                chunk = &chunk[pos + c.len_utf8()..];
                output.clear();
                skipped = true;
                break;
            }
        }
    }
    for part in chunk.split('\r') {
        output.push_str(part);
    }
    let mut start = output.len().saturating_sub(DEFAULT_MAX_BYTES);
    while !output.is_char_boundary(start) {
        start += 1;
    }
    let tail = &output[start..];
    if let Some((pos, _)) = tail
        .strip_suffix('\n')
        .unwrap_or(tail)
        .rmatch_indices('\n')
        .nth(DEFAULT_MAX_LINES - 1)
    {
        start += pos + 1;
    }
    if start > 0 {
        output.drain(..start);
    }
    skipped || start > 0
}

impl BashExecutionView {
    pub fn new(theme: &Arc<Theme>, command: &str, exclude_from_context: bool) -> Self {
        let key = if exclude_from_context {
            "dim"
        } else {
            "bashMode"
        };
        let mut loader = Loader::new(
            theme.fg_fn(key),
            theme.fg_fn("muted"),
            "Running... (escape to cancel)",
        );
        loader.start();
        BashExecutionView {
            theme: theme.clone(),
            command: command.to_string(),
            exclude_from_context,
            output: String::new(),
            status: BashStatus::Running,
            exit_code: None,
            truncated: false,
            full_output_path: None,
            expanded: false,
            loader,
        }
    }

    pub fn append_output(&mut self, chunk: &str) {
        self.truncated |= append_bash_tail(&mut self.output, chunk);
    }

    pub(super) fn replace_output(&mut self, text: &str) {
        self.output.clear();
        self.truncated = append_bash_tail(&mut self.output, text);
    }

    pub fn set_complete(
        &mut self,
        exit_code: Option<i32>,
        cancelled: bool,
        truncated: bool,
        full_output_path: Option<String>,
    ) {
        self.exit_code = exit_code;
        self.status = if cancelled {
            BashStatus::Cancelled
        } else if exit_code.is_some_and(|c| c != 0) {
            BashStatus::Error
        } else {
            BashStatus::Complete
        };
        self.truncated |= truncated;
        self.full_output_path = full_output_path;
        self.loader.stop();
    }

    /// Advance the spinner; true when it needs a redraw.
    pub fn tick(&mut self) -> bool {
        self.status == BashStatus::Running && self.loader.tick()
    }
}

impl Component for BashExecutionView {
    fn render(&mut self, width: usize) -> Vec<String> {
        let t = &self.theme;
        let key = if self.exclude_from_context {
            "dim"
        } else {
            "bashMode"
        };
        let border = t.fg(key, &"─".repeat(width.max(1)));
        let mut content = vec![t.fg(key, &t.bold(&format!("$ {}", self.command)))];

        let trimmed = self.output.trim_end_matches('\n');
        let lines: Vec<&str> = if trimmed.is_empty() {
            vec![]
        } else {
            trimmed.split('\n').collect()
        };
        let shown: &[&str] = if self.expanded || lines.len() <= BASH_PREVIEW_LINES {
            &lines
        } else {
            &lines[lines.len() - BASH_PREVIEW_LINES..]
        };
        let hidden = lines.len() - shown.len();
        if !shown.is_empty() {
            content.push(String::new());
            content.extend(shown.iter().map(|l| t.fg("muted", l)));
        }

        let mut out = vec![String::new(), border.clone()];
        out.extend(boxed(&content, width, 1, 0, None));
        if self.status == BashStatus::Running {
            out.extend(self.loader.render(width));
        } else {
            let mut status = Vec::new();
            if self.expanded && lines.len() > BASH_PREVIEW_LINES {
                status.push(format!(
                    "{}{}{}",
                    t.fg("muted", "("),
                    key_hint(t, EXPAND_KEY, "to collapse"),
                    t.fg("muted", ")")
                ));
            } else if hidden > 0 {
                status.push(format!(
                    "{}{}{}",
                    t.fg("muted", &format!("... {hidden} more lines (")),
                    key_hint(t, EXPAND_KEY, "to expand"),
                    t.fg("muted", ")")
                ));
            }
            match self.status {
                BashStatus::Cancelled => status.push(t.fg("warning", "(cancelled)")),
                BashStatus::Error => {
                    status.push(t.fg("error", &format!("(exit {})", self.exit_code.unwrap_or(-1))))
                }
                _ => {}
            }
            if self.truncated {
                let note = match &self.full_output_path {
                    Some(p) => format!("Output truncated. Full output: {p}"),
                    None => "Output truncated.".to_string(),
                };
                status.push(t.fg("warning", &note));
            }
            if !status.is_empty() {
                let mut s = vec![String::new()];
                s.extend(status);
                out.extend(boxed(&s, width, 1, 0, None));
            }
        }
        out.push(border);
        out
    }
}

impl Expandable for BashExecutionView {
    fn set_expanded(&mut self, expanded: bool) {
        self.expanded = expanded;
    }
}

// ---------------------------------------------------------------------------
// Compaction and branch summaries
// ---------------------------------------------------------------------------

/// 仅在当前视图压缩成功后置顶，不进入会话或模型上下文。
pub struct CompactionNoticeView {
    theme: Arc<Theme>,
    tokens_before: u64,
}

impl CompactionNoticeView {
    pub fn new(theme: &Arc<Theme>, tokens_before: u64) -> Self {
        Self {
            theme: theme.clone(),
            tokens_before,
        }
    }
}

impl Component for CompactionNoticeView {
    fn render(&mut self, width: usize) -> Vec<String> {
        let t = &self.theme;
        let n = format_thousands(self.tokens_before);
        let content = [
            t.fg(
                "customMessageLabel",
                "\x1b[1m[earlier messages compacted]\x1b[22m",
            ),
            t.fg(
                "customMessageText",
                &format!(
                    "{n} tokens compacted into the summary below. Use /tree to view full history."
                ),
            ),
        ];
        boxed(&content, width, 1, 1, Some(&|s| t.bg("customMessageBg", s)))
    }
}

/// `[compaction]` / `[branch]` boxes: collapsed to one line, expanded to the summary.
pub struct SummaryView {
    theme: Arc<Theme>,
    label: &'static str,
    collapsed_text: String,
    header: String,
    summary: String,
    expanded: bool,
    md: Option<Markdown>,
}

impl SummaryView {
    pub fn compaction(theme: &Arc<Theme>, summary: &str, tokens_before: u64) -> Self {
        let n = format_thousands(tokens_before);
        SummaryView {
            theme: theme.clone(),
            label: "[compaction]",
            collapsed_text: format!("Compacted from {n} tokens"),
            header: format!("**Compacted from {n} tokens**\n\n"),
            summary: summary.to_string(),
            expanded: false,
            md: None,
        }
    }

    pub fn branch(theme: &Arc<Theme>, summary: &str) -> Self {
        SummaryView {
            theme: theme.clone(),
            label: "[branch]",
            collapsed_text: "Branch summary".into(),
            header: "**Branch Summary**\n\n".into(),
            summary: summary.to_string(),
            expanded: false,
            md: None,
        }
    }
}

impl Component for SummaryView {
    fn render(&mut self, width: usize) -> Vec<String> {
        let t = self.theme.clone();
        let mut content = vec![
            t.fg(
                "customMessageLabel",
                &format!("\x1b[1m{}\x1b[22m", self.label),
            ),
            String::new(),
        ];
        let inner = width.saturating_sub(2).max(1);
        if self.expanded {
            let md = self.md.get_or_insert_with(|| {
                Markdown::new(
                    format!("{}{}", self.header, self.summary),
                    0,
                    0,
                    t.markdown_theme(),
                )
                .with_default_style(DefaultTextStyle {
                    color: Some(t.fg_fn("customMessageText")),
                    ..Default::default()
                })
            });
            content.extend(md.render(inner));
        } else {
            content.push(format!(
                "{}{}{}",
                t.fg("customMessageText", &format!("{} (", self.collapsed_text)),
                t.fg("dim", EXPAND_KEY),
                t.fg("customMessageText", " to expand)")
            ));
        }
        let bg = |s: &str| t.bg("customMessageBg", s);
        boxed(&content, width, 1, 1, Some(&bg))
    }
    fn invalidate(&mut self) {
        self.md = None;
    }
}

impl Expandable for SummaryView {
    fn set_expanded(&mut self, expanded: bool) {
        self.expanded = expanded;
    }
}

/// `1234567` → `1,234,567` (`toLocaleString` in en-US).
pub fn format_thousands(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

// ---------------------------------------------------------------------------
// Footer
// ---------------------------------------------------------------------------

/// `999`, `1.2k`, `45k`, `1.5M`, `12M` (`formatTokens`).
pub fn format_tokens(n: u64) -> String {
    if n < 1000 {
        n.to_string()
    } else if n < 10_000 {
        format!("{:.1}k", n as f64 / 1000.0)
    } else if n < 1_000_000 {
        format!("{}k", (n as f64 / 1000.0).round() as u64)
    } else if n < 10_000_000 {
        format!("{:.1}M", n as f64 / 1_000_000.0)
    } else {
        format!("{}M", (n as f64 / 1_000_000.0).round() as u64)
    }
}

/// `~/dir` when the cwd is inside the home directory.
pub fn format_cwd(cwd: &str) -> String {
    crate::tools::path_utils::shorten_home_path(cwd)
}

/// The current git branch: reads `.git/HEAD` in the cwd or a parent directory.
pub fn git_branch(cwd: &str) -> Option<String> {
    let mut dir = Some(std::path::Path::new(cwd));
    while let Some(d) = dir {
        let git = d.join(".git");
        let head_path = if git.is_dir() {
            Some(git.join("HEAD"))
        } else if git.is_file() {
            // Worktree: `gitdir: <path>`.
            std::fs::read_to_string(&git).ok().and_then(|s| {
                s.trim()
                    .strip_prefix("gitdir: ")
                    .map(|p| d.join(p).join("HEAD"))
            })
        } else {
            None
        };
        if let Some(h) = head_path {
            let head = std::fs::read_to_string(h).ok()?;
            let head = head.trim();
            return Some(match head.strip_prefix("ref: refs/heads/") {
                Some(b) => b.chars().filter(|c| !c.is_control()).collect(),
                None => "detached".into(),
            });
        }
        dir = d.parent();
    }
    None
}

/// Two lines under the editor: cwd (git branch, session name) and token/cost/context
/// stats with the model on the right.
pub struct Footer {
    theme: Arc<Theme>,
    session: Arc<AgentSession>,
    provider_count: usize,
    branch: Option<String>,
}

impl Footer {
    pub fn new(theme: &Arc<Theme>, session: Arc<AgentSession>) -> Self {
        let mut f = Footer {
            theme: theme.clone(),
            session: session.clone(),
            provider_count: 0,
            branch: None,
        };
        f.set_session(session);
        f
    }

    pub fn set_session(&mut self, session: Arc<AgentSession>) {
        let mut providers: Vec<String> = session
            .available_models()
            .into_iter()
            .map(|m| m.provider)
            .collect();
        providers.sort();
        providers.dedup();
        self.provider_count = providers.len();
        let cwd = session.session_manager.lock().unwrap().cwd().to_string();
        self.branch = git_branch(&cwd);
        self.session = session;
    }

    pub fn set_theme(&mut self, theme: &Arc<Theme>) {
        self.theme = theme.clone();
    }
}

impl Component for Footer {
    fn render(&mut self, width: usize) -> Vec<String> {
        let t = &self.theme;
        let s = &self.session;
        let (cwd, name) = {
            let sm = s.session_manager.lock().unwrap();
            (sm.cwd().to_string(), sm.session_name())
        };
        let mut pwd = format_cwd(&cwd);
        if s.save_status().is_err() {
            pwd = format!("未保存（/reload 重试） • {pwd}");
        }
        if let Some(b) = &self.branch {
            pwd = format!("{pwd} ({b})");
        }
        if let Some(n) = name {
            pwd = format!("{pwd} • {n}");
        }

        let stats = match s.session_stats() {
            Ok(stats) => stats,
            Err(error) => {
                return vec![truncate_to_width(
                    &t.fg("error", &error),
                    width,
                    "...",
                    false,
                )]
            }
        };
        let mut parts = Vec::new();
        let tk = &stats.tokens;
        if tk.input > 0 {
            parts.push(format!("↑{}", format_tokens(tk.input)));
        }
        if tk.output > 0 {
            parts.push(format!("↓{}", format_tokens(tk.output)));
        }
        if tk.cache_read > 0 {
            parts.push(format!("R{}", format_tokens(tk.cache_read)));
        }
        if tk.cache_write > 0 {
            parts.push(format!("W{}", format_tokens(tk.cache_write)));
        }
        if stats.cost > 0.0 {
            parts.push(format!("${:.3}", stats.cost));
        }
        let model = s.model();
        let window = stats
            .context_usage
            .as_ref()
            .map(|c| c.context_window)
            .or(model.as_ref().map(|m| m.context_window))
            .unwrap_or(0);
        let percent = stats.context_usage.as_ref().and_then(|c| c.percent);
        let auto = if s.auto_compaction_enabled() {
            " (auto)"
        } else {
            ""
        };
        let ctx = match percent {
            Some(p) => format!("{p:.1}%/{}{auto}", format_tokens(window)),
            None => format!("?/{}{auto}", format_tokens(window)),
        };
        let pv = percent.unwrap_or(0.0);
        parts.push(if pv > 90.0 {
            t.fg("error", &ctx)
        } else if pv > 70.0 {
            t.fg("warning", &ctx)
        } else {
            ctx
        });
        let mut left = parts.join(" ");
        if visible_width(&left) > width {
            left = truncate_to_width(&left, width, "...", false);
        }
        let left_w = visible_width(&left);

        let model_name = model
            .as_ref()
            .map(|m| m.id.clone())
            .unwrap_or("no-model".into());
        let mut right_plain = model_name.clone();
        if model.as_ref().is_some_and(|m| m.reasoning) {
            let level = s.thinking_level();
            right_plain = if level.as_str() == "off" {
                format!("{model_name} • thinking off")
            } else {
                format!("{model_name} • {}", level.as_str())
            };
        }
        let mut right = right_plain.clone();
        if self.provider_count > 1 {
            if let Some(m) = &model {
                let with = format!("({}) {right_plain}", m.provider);
                if left_w + 2 + visible_width(&with) <= width {
                    right = with;
                }
            }
        }
        let right_w = visible_width(&right);
        let remainder = if left_w + 2 + right_w <= width {
            format!("{}{right}", " ".repeat(width - left_w - right_w))
        } else if width > left_w + 2 {
            let r = truncate_to_width(&right, width - left_w - 2, "", false);
            format!("{}{r}", " ".repeat(width - left_w - visible_width(&r)))
        } else {
            String::new()
        };
        // Dim the two halves separately: the context percentage may carry its own color.
        let stats_line = format!("{}{}", t.fg("dim", &left), t.fg("dim", &remainder));
        let pwd_line = truncate_to_width(&t.fg("dim", &pwd), width, &t.fg("dim", "..."), false);
        vec![pwd_line, stats_line]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pi_tui::utils::strip_ansi;

    #[test]
    fn formats() {
        assert_eq!(format_tokens(999), "999");
        assert_eq!(format_tokens(1234), "1.2k");
        assert_eq!(format_tokens(45_600), "46k");
        assert_eq!(format_tokens(1_500_000), "1.5M");
        assert_eq!(format_thousands(1234567), "1,234,567");
        assert_eq!(format_thousands(12), "12");
    }

    #[test]
    fn assistant_view_shows_thinking_text_and_errors() {
        let t = Arc::new(Theme::dark());
        let mut v = AssistantMessageView::new(&t, false);
        let mut m = AssistantMessage {
            content: vec![
                Content::Thinking(pi_ai::types::ThinkingContent {
                    thinking: "hmm".into(),
                    thinking_signature: None,
                    redacted: None,
                }),
                Content::text("**Hi** there"),
            ],
            ..Default::default()
        };
        m.stop_reason = StopReason::Error;
        m.error_message = Some("boom".into());
        v.update(m.clone());
        let lines: Vec<String> = v
            .render(40)
            .iter()
            .map(|l| strip_ansi(l).trim_end().to_string())
            .collect();
        assert_eq!(lines, vec!["", " hmm", "", " Hi there", "", " Error: boom"]);
        v.set_hide_thinking(true);
        let lines: Vec<String> = v
            .render(40)
            .iter()
            .map(|l| strip_ansi(l).trim_end().to_string())
            .collect();
        assert_eq!(lines[1], " Thinking...");
    }

    #[test]
    fn batch_41_bash_view_bounds_lines_and_utf8_tail() {
        let mut b = BashExecutionView::new(&Arc::new(Theme::dark()), "cmd", false);
        b.append_output(&"界".repeat(60_000));
        assert!(b.output.len() <= 50 * 1024 && b.output.ends_with('界'));
        assert!(b.output.capacity() <= 100 * 1024, "{}", b.output.capacity());
        b.append_output(&"a\n".repeat(5000));
        b.append_output("last");
        assert!(b.output.lines().count() <= 2000 && b.output.ends_with("last"));
        b.set_expanded(true);
        assert!(b.render(80).len() < 2050);
    }

    #[test]
    fn tool_and_bash_views() {
        let t = Arc::new(Theme::dark());
        let mut v = ToolExecutionView::new(&t, "ls", "1", serde_json::json!({"path": "src"}));
        let r = AgentToolResult {
            content: vec![Content::text("a.rs\nb.rs")],
            ..Default::default()
        };
        v.update_result(r, false, false, None);
        let lines: Vec<String> = v
            .render(30)
            .iter()
            .map(|l| strip_ansi(l).trim_end().to_string())
            .collect();
        assert_eq!(lines, vec!["", "", " ls src", "", " a.rs", " b.rs", ""]);
        assert!(v.render(30)[2].contains("\x1b[48;"), "success background");

        let mut b = BashExecutionView::new(&t, "echo hi", false);
        b.append_output("hi\n");
        b.set_complete(Some(2), false, false, None);
        let lines: Vec<String> = b
            .render(20)
            .iter()
            .map(|l| strip_ansi(l).trim_end().to_string())
            .collect();
        assert_eq!(lines[1], "─".repeat(20));
        assert_eq!(&lines[2..6], &[" $ echo hi", "", " hi", ""]);
        assert_eq!(lines[6], " (exit 2)");
    }
}
