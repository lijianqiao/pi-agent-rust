//! Stateful wrapper around the agent loop.
//!
//! Port of `packages/agent/src/agent.ts`. `Agent` owns the transcript, executes tools through
//! the loop, emits events to subscribers and offers steering / follow-up queues. It is cheap to
//! clone (all clones share one agent), so a UI can keep a handle and call `steer()` or `abort()`
//! while a `prompt()` future runs in another task.

use crate::agent_loop::{run_agent_loop, run_agent_loop_continue};
use crate::types::*;
use async_trait::async_trait;
use pi_ai::transcript::{
    create_initial_system_message, get_current_system_message, system_message_text,
};
use pi_ai::{
    AssistantMessage, CancellationToken, ImageContent, Message, Model, StopReason, ThinkingLevel,
    ToolCall, UserMessage,
};
use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use tokio::sync::watch;

/// Snapshot of the agent's state.
#[derive(Clone)]
pub struct AgentState {
    pub model: Model,
    pub thinking_level: ThinkingLevel,
    pub tools: Vec<ArcTool>,
    pub messages: Vec<AgentMessage>,
    /// True while a prompt or continuation runs.
    pub is_streaming: bool,
    /// Partial message of the current streamed response.
    pub streaming_message: Option<AgentMessage>,
    /// Tool call ids currently executing.
    pub pending_tool_calls: HashSet<String>,
    /// Error of the most recent failed or aborted turn.
    pub error_message: Option<String>,
}

impl AgentState {
    /// Current system prompt, replayed from the transcript's system messages.
    pub fn system_prompt(&self) -> String {
        let systems: Vec<_> = agent_system_messages(&self.messages).cloned().collect();
        get_current_system_message(systems.iter())
            .map(|m| system_message_text(&m))
            .unwrap_or_default()
    }
}

/// Initial state; `system_prompt` and `tools` become the leading system message unless
/// `messages` already starts with one.
#[derive(Default)]
pub struct AgentInitialState {
    pub system_prompt: String,
    pub model: Option<Model>,
    pub thinking_level: ThinkingLevel,
    pub tools: Vec<ArcTool>,
    pub messages: Vec<AgentMessage>,
}

/// Options for [`Agent::new`].
pub struct AgentOptions {
    pub initial_state: AgentInitialState,
    pub hooks: Arc<dyn AgentHooks>,
    pub stream_fn: StreamFn,
    /// Base request options (API key, session id, budgets, headers, ...).
    pub stream_options: pi_ai::StreamOptions,
    pub steering_mode: QueueMode,
    pub follow_up_mode: QueueMode,
    pub tool_execution: ToolExecutionMode,
}

impl Default for AgentOptions {
    fn default() -> Self {
        AgentOptions {
            initial_state: Default::default(),
            hooks: Arc::new(NoHooks),
            stream_fn: default_stream_fn(),
            stream_options: Default::default(),
            steering_mode: QueueMode::OneAtATime,
            follow_up_mode: QueueMode::OneAtATime,
            tool_execution: ToolExecutionMode::Parallel,
        }
    }
}

const QUEUE_MESSAGES: usize = 64;
const QUEUE_BYTES: usize = 16 * 1024 * 1024;
const QUEUE_FULL: &str = "待发消息队列已满（合计最多 64 条、16 MiB）";

// 按真实 JSON 字节计算图片、转义字符和扩展消息；不复制整个编码结果。
#[derive(Default)]
struct EncodedSize(usize);
impl std::io::Write for EncodedSize {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if buf.len() > QUEUE_BYTES - self.0 {
            return Err(std::io::Error::other(QUEUE_FULL));
        }
        self.0 += buf.len();
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[derive(Default)]
struct PendingMessageQueue {
    messages: Vec<(AgentMessage, usize)>,
    mode: QueueMode,
}

impl PendingMessageQueue {
    fn next_count(&self) -> usize {
        match self.mode {
            QueueMode::All => self.messages.len(),
            QueueMode::OneAtATime => self.messages.len().min(1),
        }
    }
    fn snapshot(&self, n: usize) -> Vec<AgentMessage> {
        self.messages
            .iter()
            .take(n)
            .map(|(m, _)| m.clone())
            .collect()
    }
    fn take(&mut self, n: usize) -> Vec<AgentMessage> {
        self.messages.drain(..n).map(|(m, _)| m).collect()
    }
    fn drain(&mut self) -> Vec<AgentMessage> {
        self.take(self.next_count())
    }
}

// 两种队列共用一把锁。额度随消息移除，不另存容易漂移的计数器。
struct PendingQueues {
    steering: PendingMessageQueue,
    follow_up: PendingMessageQueue,
}
impl PendingQueues {
    fn len(&self) -> usize {
        self.steering.messages.len() + self.follow_up.messages.len()
    }
}

/// Listener of agent events.
pub type AgentListener = Arc<dyn Fn(&AgentEvent) + Send + Sync>;

struct ActiveRun {
    cancel: CancellationToken,
}

struct Settings {
    hooks: Arc<dyn AgentHooks>,
    stream_fn: StreamFn,
    stream_options: pi_ai::StreamOptions,
    tool_execution: ToolExecutionMode,
}

struct Inner {
    state: Mutex<AgentState>,
    tools_changed: AtomicBool,
    listeners: Mutex<Vec<(u64, AgentListener)>>,
    next_listener: AtomicU64,
    queues: Mutex<PendingQueues>,
    active: Mutex<Option<Arc<ActiveRun>>>,
    /// `true` while idle; `wait_for_idle` waits for it.
    idle: watch::Sender<bool>,
    settings: Mutex<Settings>,
}

/// The agent. Clones share the same state.
#[derive(Clone)]
pub struct Agent {
    inner: Arc<Inner>,
}

/// 钩子只持有弱引用，不能反过来延长 Agent 的生命周期。
#[derive(Clone)]
pub struct WeakAgent(std::sync::Weak<Inner>);

impl WeakAgent {
    pub fn upgrade(&self) -> Option<Agent> {
        self.0.upgrade().map(|inner| Agent { inner })
    }
}

struct RunGuard<'a> {
    agent: &'a Agent,
    run: Arc<ActiveRun>,
}

impl Drop for RunGuard<'_> {
    fn drop(&mut self) {
        self.run.cancel.cancel();
        let inner = &self.agent.inner;
        // active 在复位完成前始终由本次运行占有，不嵌套持有状态锁和 active 锁。
        if !inner
            .active
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|r| Arc::ptr_eq(r, &self.run))
        {
            return;
        }
        {
            let mut s = inner.state.lock().unwrap_or_else(|e| e.into_inner());
            s.is_streaming = false;
            s.streaming_message = None;
            s.pending_tool_calls.clear();
        }
        let mut active = inner.active.lock().unwrap();
        *active = None;
        inner.idle.send_replace(true);
    }
}

fn default_model() -> Model {
    let mut m = Model::new("unknown", "unknown", "unknown", "");
    m.name = "unknown".into();
    m.context_window = 0;
    m.max_tokens = 0;
    m
}

impl Agent {
    pub fn downgrade(&self) -> WeakAgent {
        WeakAgent(Arc::downgrade(&self.inner))
    }

    pub fn new(options: AgentOptions) -> Self {
        let init = options.initial_state;
        let mut messages = init.messages;
        let tool_decls: Vec<_> = init.tools.iter().map(|t| t.to_tool()).collect();
        if !matches!(messages.first(), Some(AgentMessage::System(_))) {
            if let Some(sys) = create_initial_system_message(&init.system_prompt, &tool_decls) {
                messages.insert(0, AgentMessage::System(sys));
            }
        }
        let state = AgentState {
            model: init.model.unwrap_or_else(default_model),
            thinking_level: init.thinking_level,
            tools: init.tools,
            messages,
            is_streaming: false,
            streaming_message: None,
            pending_tool_calls: HashSet::new(),
            error_message: None,
        };
        let (idle, _) = watch::channel(true);
        Agent {
            inner: Arc::new(Inner {
                state: Mutex::new(state),
                tools_changed: AtomicBool::new(false),
                listeners: Mutex::new(vec![]),
                next_listener: AtomicU64::new(1),
                queues: Mutex::new(PendingQueues {
                    steering: PendingMessageQueue {
                        mode: options.steering_mode,
                        ..Default::default()
                    },
                    follow_up: PendingMessageQueue {
                        mode: options.follow_up_mode,
                        ..Default::default()
                    },
                }),
                active: Mutex::new(None),
                idle,
                settings: Mutex::new(Settings {
                    hooks: options.hooks,
                    stream_fn: options.stream_fn,
                    stream_options: options.stream_options,
                    tool_execution: options.tool_execution,
                }),
            }),
        }
    }

    // ---- subscriptions ----

    /// Subscribe to events. Returns an id for [`Agent::unsubscribe`].
    /// Listeners run synchronously, in subscription order.
    pub fn subscribe(&self, listener: impl Fn(&AgentEvent) + Send + Sync + 'static) -> u64 {
        let id = self.inner.next_listener.fetch_add(1, Ordering::SeqCst);
        self.inner
            .listeners
            .lock()
            .unwrap()
            .push((id, Arc::new(listener)));
        id
    }

    pub fn unsubscribe(&self, id: u64) {
        self.inner
            .listeners
            .lock()
            .unwrap()
            .retain(|(i, _)| *i != id);
    }

    // ---- state ----

    /// A snapshot of the current state.
    pub fn state(&self) -> AgentState {
        self.inner.state.lock().unwrap().clone()
    }

    /// Run `f` with the state locked (for cheap reads).
    pub fn with_state<R>(&self, f: impl FnOnce(&AgentState) -> R) -> R {
        f(&self.inner.state.lock().unwrap())
    }

    pub fn messages(&self) -> Vec<AgentMessage> {
        self.with_state(|s| s.messages.clone())
    }
    pub fn set_messages(&self, messages: Vec<AgentMessage>) {
        self.inner.state.lock().unwrap().messages = messages;
    }
    /// Append a message to the transcript without running the loop.
    pub fn append_message(&self, message: AgentMessage) {
        self.inner.state.lock().unwrap().messages.push(message);
    }
    pub fn model(&self) -> Model {
        self.with_state(|s| s.model.clone())
    }
    pub fn set_model(&self, model: Model) {
        self.inner.state.lock().unwrap().model = model;
    }
    /// 在同一把状态锁内切换模型并同步系统消息，避免下一次请求看到旧身份。
    /// 回调只修改传入的消息，不得重新访问 Agent。
    pub fn set_model_with_system_update(
        &self,
        model: Model,
        mut update: impl FnMut(&mut pi_ai::SystemMessage),
    ) {
        let mut state = self.inner.state.lock().unwrap();
        for message in &mut state.messages {
            if let AgentMessage::System(system) = message {
                update(system);
            }
        }
        state.model = model;
    }

    pub fn thinking_level(&self) -> ThinkingLevel {
        self.with_state(|s| s.thinking_level)
    }
    pub fn set_thinking_level(&self, level: ThinkingLevel) {
        self.inner.state.lock().unwrap().thinking_level = level;
    }
    pub fn tools(&self) -> Vec<ArcTool> {
        self.with_state(|s| s.tools.clone())
    }
    /// Replace the executable tools. Differences are announced to the model before the next request.
    pub fn set_tools(&self, tools: Vec<ArcTool>) {
        self.inner.state.lock().unwrap().tools = tools;
        self.inner.tools_changed.store(true, Ordering::Release);
    }
    pub fn system_prompt(&self) -> String {
        self.with_state(|s| s.system_prompt())
    }
    pub fn is_streaming(&self) -> bool {
        self.with_state(|s| s.is_streaming)
    }

    pub fn set_hooks(&self, hooks: Arc<dyn AgentHooks>) {
        self.inner.settings.lock().unwrap().hooks = hooks;
    }
    pub fn stream_fn(&self) -> StreamFn {
        self.inner.settings.lock().unwrap().stream_fn.clone()
    }
    pub fn set_stream_fn(&self, stream_fn: StreamFn) {
        self.inner.settings.lock().unwrap().stream_fn = stream_fn;
    }
    pub fn set_stream_options(&self, options: pi_ai::StreamOptions) {
        self.inner.settings.lock().unwrap().stream_options = options;
    }
    pub fn update_stream_options(&self, f: impl FnOnce(&mut pi_ai::StreamOptions)) {
        f(&mut self.inner.settings.lock().unwrap().stream_options);
    }
    pub fn set_tool_execution(&self, mode: ToolExecutionMode) {
        self.inner.settings.lock().unwrap().tool_execution = mode;
    }

    // ---- queues ----

    pub fn steering_mode(&self) -> QueueMode {
        self.inner.queues.lock().unwrap().steering.mode
    }
    pub fn set_steering_mode(&self, mode: QueueMode) {
        self.inner.queues.lock().unwrap().steering.mode = mode;
    }
    pub fn follow_up_mode(&self) -> QueueMode {
        self.inner.queues.lock().unwrap().follow_up.mode
    }
    pub fn set_follow_up_mode(&self, mode: QueueMode) {
        self.inner.queues.lock().unwrap().follow_up.mode = mode;
    }

    fn enqueue(
        &self,
        message: AgentMessage,
        select: fn(&mut PendingQueues) -> &mut PendingMessageQueue,
    ) -> Result<(), String> {
        let mut size = EncodedSize::default();
        serde_json::to_writer(&mut size, &message).map_err(|e| e.to_string())?;
        let mut q = self.inner.queues.lock().unwrap();
        let used: usize = q
            .steering
            .messages
            .iter()
            .chain(&q.follow_up.messages)
            .map(|(_, n)| *n)
            .sum();
        if q.len() >= QUEUE_MESSAGES || size.0 > QUEUE_BYTES - used {
            return Err(QUEUE_FULL.into());
        }
        select(&mut q).messages.push((message, size.0));
        Ok(())
    }
    /// 当前工具批次结束后优先注入。
    pub fn steer(&self, message: AgentMessage) -> Result<(), String> {
        self.enqueue(message, |q| &mut q.steering)
    }
    /// 仅在运行即将停止时注入。
    pub fn follow_up(&self, message: AgentMessage) -> Result<(), String> {
        self.enqueue(message, |q| &mut q.follow_up)
    }
    pub fn clear_steering_queue(&self) {
        self.inner.queues.lock().unwrap().steering.messages.clear();
    }
    pub fn clear_follow_up_queue(&self) {
        self.inner.queues.lock().unwrap().follow_up.messages.clear();
    }
    pub fn clear_all_queues(&self) {
        let mut q = self.inner.queues.lock().unwrap();
        q.steering.messages.clear();
        q.follow_up.messages.clear();
    }
    pub fn take_all_queued(&self) -> (Vec<AgentMessage>, Vec<AgentMessage>) {
        let mut q = self.inner.queues.lock().unwrap();
        let s = q.steering.messages.len();
        let f = q.follow_up.messages.len();
        (q.steering.take(s), q.follow_up.take(f))
    }
    pub fn queued_message_count(&self) -> usize {
        self.inner.queues.lock().unwrap().len()
    }
    pub fn has_queued_messages(&self) -> bool {
        self.queued_message_count() != 0
    }
    pub fn peek_queued_messages(&self) -> Vec<AgentMessage> {
        let q = self.inner.queues.lock().unwrap();
        let next = if q.steering.messages.is_empty() {
            &q.follow_up
        } else {
            &q.steering
        };
        next.snapshot(next.next_count())
    }
    pub fn queued_messages(&self) -> (Vec<AgentMessage>, Vec<AgentMessage>) {
        let q = self.inner.queues.lock().unwrap();
        (
            q.steering.snapshot(q.steering.messages.len()),
            q.follow_up.snapshot(q.follow_up.messages.len()),
        )
    }

    // ---- run control ----

    /// Cancellation token of the current run, if any.
    pub fn cancel_token(&self) -> Option<CancellationToken> {
        self.inner
            .active
            .lock()
            .unwrap()
            .as_ref()
            .map(|r| r.cancel.clone())
    }

    /// Abort the current run, if one is active.
    pub fn abort(&self) {
        if let Some(r) = self.inner.active.lock().unwrap().as_ref() {
            r.cancel.cancel();
        }
    }

    /// Resolve when no run is active.
    pub async fn wait_for_idle(&self) {
        let mut rx = self.inner.idle.subscribe();
        let _ = rx.wait_for(|idle| *idle).await;
    }

    /// Clear the transcript (keeping the replayed prompt/tool baseline) and the queues.
    pub fn reset(&self) -> Result<(), String> {
        if self.inner.active.lock().unwrap().is_some() {
            return Err(
                "Agent is already processing. Wait for completion before resetting.".into(),
            );
        }
        let mut s = self.inner.state.lock().unwrap();
        let systems: Vec<_> = agent_system_messages(&s.messages).cloned().collect();
        let baseline = get_current_system_message(systems.iter());
        s.messages = baseline.map(AgentMessage::System).into_iter().collect();
        s.is_streaming = false;
        s.streaming_message = None;
        s.pending_tool_calls.clear();
        s.error_message = None;
        drop(s);
        self.clear_all_queues();
        Ok(())
    }

    /// Start a run from text and optional images.
    pub async fn prompt_text(&self, text: &str, images: Vec<ImageContent>) -> Result<(), String> {
        let msg = if images.is_empty() {
            UserMessage::new(text)
        } else {
            UserMessage::with_images(text, images)
        };
        self.prompt(vec![AgentMessage::User(msg)]).await
    }

    /// 把已解析的模型地址和认证绑定到一次运行，后续默认配置修改不影响它。
    pub fn bind_request(
        &self,
        model: Model,
        configure: impl FnOnce(&mut pi_ai::StreamOptions),
    ) -> RunRequest {
        let mut options = self.inner.settings.lock().unwrap().stream_options.clone();
        configure(&mut options);
        RunRequest { model, options }
    }

    /// Start a run from one or more messages.
    pub async fn prompt(&self, messages: Vec<AgentMessage>) -> Result<(), String> {
        self.prompt_with_request(messages, None).await
    }

    pub async fn prompt_with_request(
        &self,
        messages: Vec<AgentMessage>,
        request: Option<&RunRequest>,
    ) -> Result<(), String> {
        if self.inner.active.lock().unwrap().is_some() {
            return Err("Agent is already processing a prompt. Use steer() or followUp() to queue messages, or wait for completion.".into());
        }
        self.run_prompt_messages(messages, false, request).await
    }

    /// Continue from the current transcript. The last message must be a user or tool result;
    /// after an assistant message, queued steering or follow-up messages are used instead.
    pub async fn continue_run(&self) -> Result<(), String> {
        self.continue_with_request(None).await
    }

    pub async fn continue_with_request(&self, request: Option<&RunRequest>) -> Result<(), String> {
        if self.inner.active.lock().unwrap().is_some() {
            return Err(
                "Agent is already processing. Wait for completion before continuing.".into(),
            );
        }
        let (last_is_assistant, empty) = self.with_state(|s| {
            (
                matches!(s.messages.last(), Some(AgentMessage::Assistant(_))),
                s.messages
                    .iter()
                    .all(|m| matches!(m, AgentMessage::System(_))),
            )
        });
        if empty {
            return Err("No messages to continue from".into());
        }
        if last_is_assistant {
            let steering = self.inner.queues.lock().unwrap().steering.drain();
            if !steering.is_empty() {
                return self.run_prompt_messages(steering, true, request).await;
            }
            let follow_ups = self.inner.queues.lock().unwrap().follow_up.drain();
            if !follow_ups.is_empty() {
                return self.run_prompt_messages(follow_ups, false, request).await;
            }
            return Err("Cannot continue from message role: assistant".into());
        }
        self.run_continuation(request).await
    }

    fn snapshot(&self) -> AgentContext {
        self.inner.tools_changed.store(false, Ordering::Release);
        self.with_state(|s| AgentContext {
            messages: s.messages.clone(),
            tools: s.tools.clone(),
        })
    }

    fn loop_config(
        &self,
        skip_initial_steering_poll: bool,
        request: Option<&RunRequest>,
    ) -> (AgentLoopConfig, StreamFn) {
        let settings = self.inner.settings.lock().unwrap();
        let (model, level, stream_options) = self.with_state(|s| match request {
            Some(req) => (req.model.clone(), s.thinking_level, req.options.clone()),
            None => (
                s.model.clone(),
                s.thinking_level,
                settings.stream_options.clone(),
            ),
        });
        let hooks: Arc<dyn AgentHooks> = Arc::new(RunHooks {
            inner: settings.hooks.clone(),
            agent: Arc::downgrade(&self.inner),
            skip_initial_steering_poll: AtomicBool::new(skip_initial_steering_poll),
        });
        (
            AgentLoopConfig {
                model,
                reasoning: level_to_reasoning(level),
                stream_options,
                tool_execution: settings.tool_execution,
                hooks,
            },
            settings.stream_fn.clone(),
        )
    }

    fn begin_run(&self, request: Option<&RunRequest>) -> Result<RunGuard<'_>, String> {
        let mut active = self.inner.active.lock().unwrap();
        if active.is_some() {
            return Err("Agent is already processing.".into());
        }
        let cancel = request.map_or_else(CancellationToken::new, |req| {
            req.options.cancel.child_token()
        });
        if cancel.is_cancelled() {
            return Err("Aborted".into());
        }
        let guard = RunGuard {
            agent: self,
            run: Arc::new(ActiveRun { cancel }),
        };
        *active = Some(guard.run.clone());
        self.inner.idle.send_replace(false);
        drop(active);
        let mut s = self.inner.state.lock().unwrap();
        s.is_streaming = true;
        s.streaming_message = None;
        s.error_message = None;
        Ok(guard)
    }

    fn sink(&self) -> EventSink {
        let weak = Arc::downgrade(&self.inner);
        Arc::new(move |event: &AgentEvent| {
            if let Some(inner) = weak.upgrade() {
                process_event(&inner, event);
            }
        })
    }

    async fn run_prompt_messages(
        &self,
        messages: Vec<AgentMessage>,
        skip_initial_steering_poll: bool,
        request: Option<&RunRequest>,
    ) -> Result<(), String> {
        let guard = self.begin_run(request)?;
        let cancel = guard.run.cancel.clone();
        let (config, stream_fn) = self.loop_config(skip_initial_steering_poll, request);
        let context = self.snapshot();
        run_agent_loop(messages, context, config, self.sink(), cancel, stream_fn).await;
        Ok(())
    }

    async fn run_continuation(&self, request: Option<&RunRequest>) -> Result<(), String> {
        let guard = self.begin_run(request)?;
        let cancel = guard.run.cancel.clone();
        let (config, stream_fn) = self.loop_config(false, request);
        let context = self.snapshot();
        let result =
            run_agent_loop_continue(context, config, self.sink(), cancel.clone(), stream_fn).await;
        if let Err(e) = result {
            // The original reports a failed run as an error assistant message.
            self.handle_run_failure(e, cancel.is_cancelled());
        }
        Ok(())
    }

    fn handle_run_failure(&self, error: String, aborted: bool) {
        let model = self.model();
        let failure = AgentMessage::Assistant(AssistantMessage {
            content: vec![pi_ai::Content::text("")],
            api: model.api.clone(),
            provider: model.provider.clone(),
            model: model.id.clone(),
            stop_reason: if aborted {
                StopReason::Aborted
            } else {
                StopReason::Error
            },
            error_message: Some(error),
            timestamp: pi_ai::now_ms(),
            ..Default::default()
        });
        process_event(
            &self.inner,
            &AgentEvent::MessageStart {
                message: failure.clone(),
            },
        );
        process_event(
            &self.inner,
            &AgentEvent::MessageEnd {
                message: failure.clone(),
            },
        );
        process_event(
            &self.inner,
            &AgentEvent::TurnEnd {
                message: failure.clone(),
                tool_results: vec![],
            },
        );
        process_event(
            &self.inner,
            &AgentEvent::AgentEnd {
                messages: vec![failure],
            },
        );
    }
}

/// Reduce the agent's state for a loop event, then call listeners.
fn process_event(inner: &Inner, event: &AgentEvent) {
    {
        let mut s = inner.state.lock().unwrap();
        match event {
            AgentEvent::MessageStart { message } | AgentEvent::MessageUpdate { message, .. } => {
                s.streaming_message = Some(message.clone());
            }
            AgentEvent::MessageEnd { message } => {
                s.streaming_message = None;
                s.messages.push(message.clone());
            }
            AgentEvent::ToolExecutionStart { tool_call_id, .. } => {
                s.pending_tool_calls.insert(tool_call_id.clone());
            }
            AgentEvent::ToolExecutionEnd { tool_call_id, .. } => {
                s.pending_tool_calls.remove(tool_call_id);
            }
            AgentEvent::TurnEnd {
                message: AgentMessage::Assistant(m),
                ..
            } => {
                if let Some(e) = &m.error_message {
                    s.error_message = Some(e.clone());
                }
            }
            AgentEvent::AgentEnd { .. } => {
                s.streaming_message = None;
            }
            _ => {}
        }
    }
    // Copy the listener list first: a listener may call back into the agent (steer, subscribe).
    let listeners: Vec<AgentListener> = inner
        .listeners
        .lock()
        .unwrap()
        .iter()
        .map(|(_, l)| l.clone())
        .collect();
    for l in listeners {
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| l(event))).is_err() {
            use std::io::Write;
            let _ = writeln!(
                std::io::stderr(),
                "Agent事件监听器发生异常，已继续通知其他监听器"
            );
        }
    }
}

/// Hooks for one run: the user's hooks, plus the agent's queues for steering and follow-up.
struct RunHooks {
    inner: Arc<dyn AgentHooks>,
    agent: std::sync::Weak<Inner>,
    skip_initial_steering_poll: AtomicBool,
}

#[async_trait]
impl AgentHooks for RunHooks {
    async fn convert_to_llm(&self, messages: &[AgentMessage]) -> Vec<Message> {
        self.inner.convert_to_llm(messages).await
    }
    async fn transform_context(
        &self,
        messages: Vec<AgentMessage>,
        cancel: &CancellationToken,
    ) -> Vec<AgentMessage> {
        self.inner.transform_context(messages, cancel).await
    }
    async fn get_api_key(&self, provider: &str) -> Option<String> {
        self.inner.get_api_key(provider).await
    }
    async fn before_tool_call(
        &self,
        ctx: &BeforeToolCallContext<'_>,
        cancel: &CancellationToken,
    ) -> Option<BeforeToolCallResult> {
        self.inner.before_tool_call(ctx, cancel).await
    }
    async fn after_tool_call(
        &self,
        ctx: &AfterToolCallContext<'_>,
        cancel: &CancellationToken,
    ) -> anyhow::Result<Option<AfterToolCallResult>> {
        self.inner.after_tool_call(ctx, cancel).await
    }
    fn missing_tool_error(&self, tool_call: &ToolCall) -> Option<String> {
        self.inner.missing_tool_error(tool_call)
    }
    async fn finish_turn(
        &self,
        turn: &AgentTurnContext<'_>,
        cancel: &CancellationToken,
    ) -> Option<TurnDecision> {
        self.inner.finish_turn(turn, cancel).await
    }
    fn observe_request(&self, request: &PrepareRequestContext<'_>) {
        self.inner.observe_request(request);
    }
    async fn prepare_request(
        &self,
        request: &PrepareRequestContext<'_>,
        cancel: &CancellationToken,
    ) -> Option<RequestUpdate> {
        self.inner.prepare_request(request, cancel).await
    }
    async fn prepare_next_turn(&self, turn: &AgentTurnContext<'_>) -> Option<TurnUpdate> {
        let mut update = self.inner.prepare_next_turn(turn).await;
        // A tool such as tool_search can register more tools during a run.
        if let Some(agent) = self.agent.upgrade() {
            if agent.tools_changed.swap(false, Ordering::AcqRel) {
                update
                    .get_or_insert_with(TurnUpdate::default)
                    .context
                    .get_or_insert_with(|| turn.context.clone())
                    .tools = agent.state.lock().unwrap().tools.clone();
            }
        }
        update
    }
    async fn get_steering_messages(&self) -> Vec<AgentMessage> {
        if self
            .skip_initial_steering_poll
            .swap(false, Ordering::SeqCst)
        {
            return vec![];
        }
        match self.agent.upgrade() {
            Some(a) => a.queues.lock().unwrap().steering.drain(),
            None => vec![],
        }
    }
    async fn get_follow_up_messages(&self) -> Vec<AgentMessage> {
        match self.agent.upgrade() {
            Some(a) => a.queues.lock().unwrap().follow_up.drain(),
            None => vec![],
        }
    }
}
