//! Extensions (port of `core/extensions/{runner,types,loader}.ts`).
//!
//! The original loads TypeScript modules into the agent process. A Rust binary cannot do
//! that, so extensions run behind one interface, [`Extension`], with three kinds:
//!
//! 1. Rust types compiled into the binary (implement [`Extension`] directly).
//! 2. Process extensions: any executable that speaks the JSON-RPC protocol of
//!    [`process`] on stdin/stdout.
//! 3. TypeScript/JavaScript extensions written for the original pi: they run in a small
//!    Node host ([`node`]) that implements `ExtensionAPI` and talks the same protocol.
//!
//! The [`ExtensionRunner`] owns the loaded extensions, dispatches events with the
//! original's chaining rules (input → transform/handled, tool_call → block/patch input,
//! tool_result → patch result, context → replace messages, before_agent_start → system
//! prompt / extra messages) and answers the extensions' requests (send a message, read the
//! context, ask the UI, ...).

pub mod loader;
pub mod node;
pub mod process;

use crate::session::AgentSession;
use async_trait::async_trait;
use pi_agent::types::{
    AfterToolCallResult, AgentMessage, AgentTool, AgentToolResult, ArcTool, BeforeToolCallResult,
    CustomMessage, ToolUpdateFn,
};
use pi_ai::{Content, ImageContent, MessageContent};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, RwLock, Weak};
use tokio_util::sync::CancellationToken;

/// A tool an extension registers (`pi.registerTool`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct ToolDef {
    pub name: String,
    pub label: Option<String>,
    pub description: String,
    pub parameters: Value,
    /// One line for the system prompt's tool list.
    pub prompt_snippet: Option<String>,
    pub exposure: Option<String>,
}

impl ToolDef {
    pub fn exposure(&self) -> &str {
        self.exposure.as_deref().unwrap_or("direct")
    }
    pub fn is_searchable(&self) -> bool {
        self.exposure() == "deferred"
    }
}

/// A slash command an extension registers (`pi.registerCommand`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct CommandDef {
    pub name: String,
    pub description: Option<String>,
}

/// A CLI flag an extension registers (`pi.registerFlag`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct FlagDef {
    pub name: String,
    pub description: Option<String>,
    #[serde(rename = "type")]
    pub kind: Option<String>,
    pub default: Value,
}

/// What an extension registered.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct ExtensionManifest {
    pub tools: Vec<ToolDef>,
    pub commands: Vec<CommandDef>,
    pub flags: Vec<FlagDef>,
    /// Event types the extension has handlers for; only these are sent to it.
    pub events: Vec<String>,
}

/// One loaded extension.
///
/// `ctx` arguments are the snapshot of [`ExtensionRunner::context_snapshot`] (cwd, model,
/// idle state, ...), so an extension can answer the original's synchronous getters.
#[async_trait]
pub trait Extension: Send + Sync {
    /// Where it came from (a path, or a name for built-in ones).
    fn path(&self) -> &str;
    /// What it currently registers (may change, see [`HostHandle::tools_changed`]).
    fn manifest(&self) -> ExtensionManifest;
    /// Called once with the handle used for requests to pi.
    fn attach(&self, _host: HostHandle) {}
    /// Deliver an event. `Value::Null` means "no result".
    async fn emit(&self, event: Value, ctx: Value) -> anyhow::Result<Value>;
    async fn execute_tool(
        &self,
        name: &str,
        tool_call_id: &str,
        args: Value,
        ctx: Value,
        on_update: ToolUpdateFn,
        cancel: CancellationToken,
    ) -> anyhow::Result<AgentToolResult>;
    async fn execute_command(&self, name: &str, args: &str, ctx: Value) -> anyhow::Result<()>;
    async fn shutdown(&self) {}
}

/// How extensions ask the user something. Each mode supplies one; without one,
/// `ctx.hasUI` is false, selects return nothing and notifications go to stderr.
#[async_trait]
pub trait ExtensionUi: Send + Sync {
    async fn select(&self, title: &str, options: &[String]) -> Option<String>;
    async fn confirm(&self, title: &str, message: &str) -> bool;
    async fn input(&self, title: &str, placeholder: Option<&str>) -> Option<String>;
    fn notify(&self, message: &str, level: &str);
    fn set_status(&self, _key: &str, _text: Option<&str>) {}
}

/// An extension's way back to pi (requests by method name, see
/// [`ExtensionRunner::handle_request`]).
#[derive(Clone, Default)]
pub struct HostHandle(Weak<ExtensionRunner>);

impl HostHandle {
    pub fn session(&self) -> Option<Arc<AgentSession>> {
        self.0.upgrade()?.session()
    }

    pub fn log(&self, line: &str) {
        eprintln!("{line}");
    }

    fn subscribe(&self, path: &str, events: Vec<String>) {
        if let Some(r) = self.0.upgrade() {
            r.subscribe_late(path, events);
        }
    }

    pub async fn request(&self, method: &str, params: Value) -> anyhow::Result<Value> {
        match self.0.upgrade() {
            Some(r) => r.handle_request(method, params).await,
            None => anyhow::bail!("pi is shutting down"),
        }
    }
    /// The extension registered or removed tools after loading.
    pub fn tools_changed(&self) {
        if let Some(r) = self.0.upgrade() {
            if let Some(s) = r.session() {
                s.refresh_extension_tools();
            }
        }
    }
    /// Record a handler error (shown to the user, never fatal).
    pub fn report_error(&self, path: &str, event: &str, error: &str) {
        if let Some(r) = self.0.upgrade() {
            r.record_error(path, event, error);
        }
    }
    pub fn snapshot(&self) -> Value {
        self.0
            .upgrade()
            .map(|r| r.context_snapshot())
            .unwrap_or(Value::Null)
    }
}

/// An error raised by an extension handler.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ExtensionError {
    pub extension_path: String,
    pub event: String,
    pub error: String,
}

/// Where a prompt came from (`InputSource`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputSource {
    Interactive,
    Rpc,
    Extension,
}

impl InputSource {
    pub fn as_str(self) -> &'static str {
        match self {
            InputSource::Interactive => "interactive",
            InputSource::Rpc => "rpc",
            InputSource::Extension => "extension",
        }
    }
}

/// Outcome of the `input` event.
#[derive(Debug, Clone, PartialEq)]
pub enum InputOutcome {
    /// Go on with this (possibly transformed) text.
    Continue(String, Vec<ImageContent>),
    /// An extension handled it; nothing is sent to the model.
    Handled,
}

/// The loaded extensions plus the session they act on.
pub struct ExtensionRunner {
    extensions: Vec<Arc<dyn Extension>>,
    session: RwLock<Weak<AgentSession>>,
    ui: RwLock<Option<Arc<dyn ExtensionUi>>>,
    mode: RwLock<String>,
    /// Values of extension flags from the command line.
    flag_values: Mutex<HashMap<String, Value>>,
    errors: Mutex<Vec<ExtensionError>>,
    /// Extra event subscriptions announced after loading (`pi.on` inside a handler).
    late_events: Mutex<HashMap<String, HashSet<String>>>,
    /// System prompt override for the current run (`before_agent_start`).
    turn_system_prompt: Mutex<Option<String>>,
    /// Messages queued with `deliverAs: "nextTurn"`.
    next_turn: Mutex<Vec<AgentMessage>>,
}

impl ExtensionRunner {
    pub fn new(extensions: Vec<Arc<dyn Extension>>) -> Arc<Self> {
        let r = Arc::new(ExtensionRunner {
            extensions,
            session: RwLock::new(Weak::new()),
            ui: RwLock::new(None),
            mode: RwLock::new("print".into()),
            flag_values: Mutex::new(HashMap::new()),
            errors: Mutex::new(vec![]),
            late_events: Mutex::new(HashMap::new()),
            turn_system_prompt: Mutex::new(None),
            next_turn: Mutex::new(vec![]),
        });
        for e in &r.extensions {
            e.attach(HostHandle(Arc::downgrade(&r)));
        }
        r
    }

    /// A runner with no extensions (`--no-extensions`, tests).
    pub fn empty() -> Arc<Self> {
        Self::new(vec![])
    }

    pub fn is_empty(&self) -> bool {
        self.extensions.is_empty()
    }
    pub fn extensions(&self) -> &[Arc<dyn Extension>] {
        &self.extensions
    }
    pub fn paths(&self) -> Vec<String> {
        self.extensions
            .iter()
            .map(|e| e.path().to_string())
            .collect()
    }

    pub fn bind_session(&self, session: &Arc<AgentSession>) {
        *self.session.write().unwrap() = Arc::downgrade(session);
    }
    pub fn session(&self) -> Option<Arc<AgentSession>> {
        self.session.read().unwrap().upgrade()
    }
    pub fn set_ui(&self, ui: Option<Arc<dyn ExtensionUi>>) {
        *self.ui.write().unwrap() = ui;
    }
    fn ui(&self) -> Option<Arc<dyn ExtensionUi>> {
        self.ui.read().unwrap().clone()
    }
    pub fn has_ui(&self) -> bool {
        self.ui.read().unwrap().is_some()
    }
    pub fn set_mode(&self, mode: &str) {
        *self.mode.write().unwrap() = mode.to_string();
    }
    pub fn set_flag_values(&self, values: HashMap<String, Value>) {
        *self.flag_values.lock().unwrap() = values;
    }
    pub fn flag_values(&self) -> HashMap<String, Value> {
        self.flag_values.lock().unwrap().clone()
    }

    /// Flags registered by all extensions (for `--help` and flag parsing).
    pub fn flags(&self) -> Vec<FlagDef> {
        self.extensions
            .iter()
            .flat_map(|e| e.manifest().flags)
            .collect()
    }

    pub fn record_error(&self, path: &str, event: &str, error: &str) {
        let e = ExtensionError {
            extension_path: path.into(),
            event: event.into(),
            error: error.into(),
        };
        match self.ui() {
            Some(ui) => ui.notify(
                &format!("Extension error ({}): {}", e.event, e.error),
                "error",
            ),
            None => eprintln!(
                "Extension error in {} ({}): {}",
                e.extension_path, e.event, e.error
            ),
        }
        self.errors.lock().unwrap().push(e);
    }
    pub fn take_errors(&self) -> Vec<ExtensionError> {
        std::mem::take(&mut self.errors.lock().unwrap())
    }

    pub(crate) fn subscribe_late(&self, path: &str, events: Vec<String>) {
        self.late_events
            .lock()
            .unwrap()
            .entry(path.to_string())
            .or_default()
            .extend(events);
    }

    fn subscribed(&self, ext: &Arc<dyn Extension>, event_type: &str) -> bool {
        ext.manifest().events.iter().any(|e| e == event_type)
            || self
                .late_events
                .lock()
                .unwrap()
                .get(ext.path())
                .is_some_and(|s| s.contains(event_type))
    }

    /// Whether any extension handles `event_type`.
    pub fn has_handlers(&self, event_type: &str) -> bool {
        self.extensions
            .iter()
            .any(|e| self.subscribed(e, event_type))
    }

    /// Run `event` through every subscribed extension in load order. Errors are recorded
    /// and skipped, like the original runner.
    async fn each(
        &self,
        event_type: &str,
        mut f: impl FnMut(&Value) -> Option<Value>,
        mut event: Value,
        mut on_result: impl FnMut(&mut Value, Value) -> bool,
    ) {
        for ext in &self.extensions {
            if !self.subscribed(ext, event_type) {
                continue;
            }
            if let Some(next) = f(&event) {
                event = next;
            }
            match ext.emit(event.clone(), self.context_snapshot()).await {
                Ok(r) => {
                    if !r.is_null() && on_result(&mut event, r) {
                        return;
                    }
                }
                Err(e) => self.record_error(ext.path(), event_type, &e.to_string()),
            }
        }
    }

    /// Fire-and-forget event (agent lifecycle, session_start, ...).
    pub async fn emit(&self, event: Value) {
        let t = event["type"].as_str().unwrap_or_default().to_string();
        if !self.has_handlers(&t) {
            return;
        }
        self.each(&t, |_| None, event, |_, _| false).await;
    }

    /// `input`: transform or swallow user input before skill/template expansion.
    pub async fn emit_input(
        &self,
        text: &str,
        images: Vec<ImageContent>,
        source: InputSource,
        streaming_behavior: Option<&str>,
    ) -> InputOutcome {
        if !self.has_handlers("input") {
            return InputOutcome::Continue(text.to_string(), images);
        }
        let mut out = (text.to_string(), images);
        let mut handled = false;
        let mut event = json!({"type": "input", "text": text, "source": source.as_str()});
        if !out.1.is_empty() {
            event["images"] = serde_json::to_value(&out.1).unwrap_or_default();
        }
        if let Some(b) = streaming_behavior {
            event["streamingBehavior"] = json!(b);
        }
        self.each(
            "input",
            |_| None,
            event,
            |ev, r| match r["action"].as_str() {
                Some("handled") => {
                    handled = true;
                    true
                }
                Some("transform") => {
                    if let Some(t) = r["text"].as_str() {
                        out.0 = t.to_string();
                        ev["text"] = json!(t);
                    }
                    if let Some(i) = r.get("images").filter(|i| !i.is_null()) {
                        out.1 = serde_json::from_value(i.clone()).unwrap_or_default();
                        ev["images"] = i.clone();
                    }
                    false
                }
                _ => false,
            },
        )
        .await;
        if handled {
            InputOutcome::Handled
        } else {
            InputOutcome::Continue(out.0, out.1)
        }
    }

    /// `tool_call`: the first `block` wins; `input` patches carry on to later extensions
    /// and to the tool (the original mutates `event.input` in place).
    pub async fn emit_tool_call(
        &self,
        tool_call_id: &str,
        tool_name: &str,
        input: &Value,
    ) -> Option<BeforeToolCallResult> {
        if !self.has_handlers("tool_call") {
            return None;
        }
        let mut result: Option<BeforeToolCallResult> = None;
        let mut patched: Option<Value> = None;
        let event = json!({"type": "tool_call", "toolCallId": tool_call_id, "toolName": tool_name, "input": input});
        self.each(
            "tool_call",
            |_| None,
            event,
            |ev, r| {
                if let Some(i) = r
                    .get("input")
                    .filter(|i| i.is_object() && *i != &ev["input"])
                {
                    ev["input"] = i.clone();
                    patched = Some(i.clone());
                }
                if r["block"].as_bool() == Some(true) {
                    result = Some(BeforeToolCallResult {
                        block: true,
                        reason: r["reason"].as_str().map(str::to_string),
                        terminate: r["terminate"].as_bool().unwrap_or(false),
                        args: None,
                    });
                    return true;
                }
                false
            },
        )
        .await;
        match (result, patched) {
            (Some(mut r), p) => {
                r.args = p;
                Some(r)
            }
            (None, Some(p)) => Some(BeforeToolCallResult {
                args: Some(p),
                ..Default::default()
            }),
            (None, None) => None,
        }
    }

    /// `tool_result`: each extension may replace content, details and the error flag.
    pub async fn emit_tool_result(
        &self,
        tool_call_id: &str,
        tool_name: &str,
        input: &Value,
        result: &AgentToolResult,
        is_error: bool,
    ) -> Option<AfterToolCallResult> {
        if !self.has_handlers("tool_result") {
            return None;
        }
        let mut out = AfterToolCallResult::default();
        let mut changed = false;
        let event = json!({
            "type": "tool_result", "toolCallId": tool_call_id, "toolName": tool_name,
            "input": input, "content": result.content, "details": result.details, "isError": is_error,
        });
        self.each(
            "tool_result",
            |_| None,
            event,
            |ev, r| {
                if let Some(c) = r.get("content").filter(|c| c.is_array()) {
                    if let Ok(content) = serde_json::from_value::<Vec<Content>>(c.clone()) {
                        out.content = Some(content);
                        ev["content"] = c.clone();
                        changed = true;
                    }
                }
                if let Some(d) = r.get("details") {
                    out.details = Some(d.clone());
                    ev["details"] = d.clone();
                    changed = true;
                }
                if let Some(e) = r["isError"].as_bool() {
                    out.is_error = Some(e);
                    ev["isError"] = json!(e);
                    changed = true;
                }
                false
            },
        )
        .await;
        changed.then_some(out)
    }

    /// `context`: extensions may replace the messages sent to the model (system messages
    /// are kept by pi, as in the original).
    pub async fn emit_context(&self, messages: Vec<AgentMessage>) -> Vec<AgentMessage> {
        let override_prompt = self.turn_system_prompt.lock().unwrap().clone();
        let messages = match override_prompt {
            Some(p) => apply_system_prompt_override(messages, &p),
            None => messages,
        };
        if !self.has_handlers("context") {
            return messages;
        }
        let (system, rest): (Vec<_>, Vec<_>) = messages
            .into_iter()
            .partition(|m| matches!(m, AgentMessage::System(_)));
        let mut current = rest;
        let event = json!({"type": "context", "messages": current});
        self.each(
            "context",
            |_| None,
            event,
            |ev, r| {
                if let Some(m) = r.get("messages").filter(|m| m.is_array()) {
                    match serde_json::from_value::<Vec<AgentMessage>>(m.clone()) {
                        Ok(msgs) => {
                            current = msgs
                                .into_iter()
                                .filter(|m| !matches!(m, AgentMessage::System(_)))
                                .collect();
                            ev["messages"] = m.clone();
                        }
                        Err(e) => eprintln!("Extension context result ignored: {e}"),
                    }
                }
                false
            },
        )
        .await;
        system.into_iter().chain(current).collect()
    }

    /// `before_agent_start`: returns the messages to add before the prompt; a system
    /// prompt override applies to this run only.
    pub async fn emit_before_agent_start(
        &self,
        prompt: &str,
        images: &[ImageContent],
        system_prompt: &str,
    ) -> Vec<AgentMessage> {
        *self.turn_system_prompt.lock().unwrap() = None;
        let mut extra: Vec<AgentMessage> = std::mem::take(&mut self.next_turn.lock().unwrap());
        if !self.has_handlers("before_agent_start") {
            return extra;
        }
        let mut current_prompt: Option<String> = None;
        let mut event = json!({
            "type": "before_agent_start", "messageType": "user", "prompt": prompt,
            "systemPrompt": system_prompt,
        });
        if !images.is_empty() {
            event["images"] = serde_json::to_value(images).unwrap_or_default();
        }
        self.each(
            "before_agent_start",
            |_| None,
            event,
            |ev, r| {
                if let Some(p) = r["systemPrompt"].as_str() {
                    current_prompt = Some(p.to_string());
                    ev["systemPrompt"] = json!(p);
                }
                let msgs = match r.get("messages") {
                    Some(Value::Array(a)) => a.clone(),
                    _ => r
                        .get("message")
                        .filter(|m| m.is_object())
                        .cloned()
                        .into_iter()
                        .collect(),
                };
                for m in msgs {
                    extra.push(AgentMessage::Custom(custom_message_from(&m)));
                }
                false
            },
        )
        .await;
        *self.turn_system_prompt.lock().unwrap() = current_prompt;
        extra
    }

    /// The run ended: drop the per-run system prompt override.
    pub fn end_run(&self) {
        *self.turn_system_prompt.lock().unwrap() = None;
    }

    /// Commands registered by all extensions, with the extension that owns each.
    pub fn commands(&self) -> Vec<(Arc<dyn Extension>, CommandDef)> {
        self.extensions
            .iter()
            .flat_map(|e| {
                e.manifest()
                    .commands
                    .into_iter()
                    .map(move |c| (e.clone(), c))
            })
            .collect()
    }

    /// Run `/name args` if an extension registered `name`. Returns whether it did.
    pub async fn try_execute_command(&self, text: &str) -> bool {
        let Some(rest) = text.strip_prefix('/') else {
            return false;
        };
        let (name, args) = match rest.find(char::is_whitespace) {
            Some(i) => (&rest[..i], rest[i..].trim_start()),
            None => (rest, ""),
        };
        let Some((ext, _)) = self.commands().into_iter().find(|(_, c)| c.name == name) else {
            return false;
        };
        if let Err(e) = ext
            .execute_command(name, args, self.context_snapshot())
            .await
        {
            self.record_error(ext.path(), &format!("command:{name}"), &e.to_string());
        }
        true
    }

    /// Tools registered by all extensions, as agent tools. A later extension's tool with
    /// the same name wins over an earlier one (and over a built-in, as in the original).
    pub fn tool_defs(&self) -> Vec<ToolDef> {
        self.extensions
            .iter()
            .flat_map(|e| e.manifest().tools)
            .collect()
    }

    pub fn tools(self: &Arc<Self>) -> Vec<ArcTool> {
        let mut out: Vec<ArcTool> = vec![];
        for ext in &self.extensions {
            for def in ext.manifest().tools {
                out.retain(|t| t.name() != def.name);
                out.push(Arc::new(ExtensionTool {
                    ext: ext.clone(),
                    def,
                    runner: Arc::downgrade(self),
                }));
            }
        }
        out
    }

    /// Prompt snippets of extension tools (name → snippet) for the system prompt.
    pub fn tool_snippets(&self) -> Vec<(String, String)> {
        self.extensions
            .iter()
            .flat_map(|e| e.manifest().tools)
            .map(|t| {
                let s = t
                    .prompt_snippet
                    .clone()
                    .unwrap_or_else(|| t.description.clone());
                (t.name, s)
            })
            .collect()
    }

    /// What extensions can read synchronously (`ctx.cwd`, `ctx.model`, `pi.getActiveTools()`, ...).
    pub fn context_snapshot(&self) -> Value {
        let has_ui = self.has_ui();
        let mode = self.mode.read().unwrap().clone();
        let flags = self.flag_values();
        let Some(s) = self.session() else {
            return json!({"hasUI": has_ui, "mode": mode, "flags": flags, "isIdle": true});
        };
        let model = s.model().map(|m| json!({"provider": m.provider, "id": m.id, "name": m.name, "contextWindow": m.context_window}));
        let tools = s.agent.tools();
        json!({
            "cwd": s.cwd.to_string_lossy(),
            "model": model,
            "thinkingLevel": s.thinking_level().as_str(),
            "isIdle": !s.is_streaming(),
            "systemPrompt": s.agent.system_prompt(),
            "sessionName": s.session_name(),
            "sessionFile": s.session_file(),
            "sessionId": s.session_id(),
            "activeTools": tools.iter().map(|t| t.name().to_string()).collect::<Vec<_>>(),
            "allTools": s.all_tools().iter().map(|t| json!({"name": t.name(), "description": t.description(), "parameters": t.parameters()})).collect::<Vec<_>>(),
            "hasUI": has_ui,
            "mode": mode,
            "flags": flags,
        })
    }

    /// Answer a request from an extension (`pi.*` and `ctx.*` calls that need pi).
    pub async fn handle_request(&self, method: &str, p: Value) -> anyhow::Result<Value> {
        let s = || {
            self.session()
                .ok_or_else(|| anyhow::anyhow!("No active session for {method}"))
        };
        let str_of = |k: &str| p[k].as_str().unwrap_or_default().to_string();
        Ok(match method {
            "pi/getContext" => self.context_snapshot(),
            "pi/notify" => {
                let (msg, level) = (str_of("message"), p["level"].as_str().unwrap_or("info"));
                match self.ui() {
                    Some(ui) => ui.notify(&msg, level),
                    None => eprintln!("{msg}"),
                }
                Value::Null
            }
            "pi/ui.setStatus" => {
                if let Some(ui) = self.ui() {
                    ui.set_status(&str_of("key"), p["text"].as_str());
                }
                Value::Null
            }
            "pi/ui.select" => {
                let options: Vec<String> = p["options"]
                    .as_array()
                    .map(|a| {
                        a.iter()
                            .map(|o| match o {
                                Value::String(s) => s.clone(),
                                other => other["label"].as_str().unwrap_or_default().to_string(),
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                match self.ui() {
                    Some(ui) => json!(ui.select(&str_of("title"), &options).await),
                    None => Value::Null,
                }
            }
            "pi/ui.confirm" => match self.ui() {
                Some(ui) => json!(ui.confirm(&str_of("title"), &str_of("message")).await),
                None => json!(false),
            },
            "pi/ui.input" => match self.ui() {
                Some(ui) => json!(ui.input(&str_of("title"), p["placeholder"].as_str()).await),
                None => Value::Null,
            },
            "pi/getMessages" => serde_json::to_value(s()?.conversation_messages())?,
            "pi/getSessionName" => json!(s()?.session_name()),
            "pi/setSessionName" => {
                s()?.set_session_name(&str_of("name"))
                    .await
                    .map_err(anyhow::Error::msg)?;
                Value::Null
            }
            "pi/setLabel" => {
                let label = p["label"].as_str().map(str::to_string);
                let id = str_of("entryId");
                s()?.edit_session(move |sm| sm.append_label_change(&id, label.as_deref()))
                    .await
                    .map_err(anyhow::Error::msg)?;
                Value::Null
            }
            "pi/appendEntry" => {
                let ty = str_of("customType");
                let data = p.get("data").cloned();
                let id = s()?
                    .edit_session(move |sm| sm.append_custom_entry(&ty, data))
                    .await
                    .map_err(anyhow::Error::msg)?;
                json!(id)
            }
            "pi/abort" => {
                s()?.abort();
                Value::Null
            }
            "pi/getActiveTools" => json!(s()?.tool_names_active()),
            "pi/getAllTools" => self.context_snapshot()["allTools"].clone(),
            "pi/setActiveTools" => {
                let names: Vec<String> =
                    serde_json::from_value(p["names"].clone()).unwrap_or_default();
                s()?.set_active_tools(&names);
                Value::Null
            }
            "pi/setModel" => {
                let session = s()?;
                let found = session.registry.find(&str_of("provider"), &str_of("id"));
                match found {
                    Some(m) if session.registry.has_configured_auth(&m.provider) => {
                        session.set_model(m).map_err(anyhow::Error::msg)?;
                        json!(true)
                    }
                    _ => json!(false),
                }
            }
            "pi/getThinkingLevel" => json!(s()?.thinking_level().as_str()),
            "pi/setThinkingLevel" => {
                if let Some(l) = pi_ai::ThinkingLevel::parse(&str_of("level")) {
                    s()?.set_thinking_level(l).map_err(anyhow::Error::msg)?;
                }
                Value::Null
            }
            "pi/sendUserMessage" => {
                let session = s()?;
                let (text, images) = split_content(&p["content"]);
                if session.is_streaming() {
                    if p["deliverAs"].as_str() == Some("followUp") {
                        session
                            .follow_up(&text, images)
                            .map_err(anyhow::Error::msg)?;
                    } else {
                        session.steer(&text, images).map_err(anyhow::Error::msg)?;
                    }
                } else {
                    // Idle: start a run in the background (the caller is usually inside an
                    // event handler or command and must not wait for the whole run).
                    tokio::spawn(async move {
                        if let Err(e) = session
                            .prompt_from(&text, images, InputSource::Extension)
                            .await
                        {
                            eprintln!("{e}");
                        }
                    });
                }
                Value::Null
            }
            "pi/sendMessage" => {
                let session = s()?;
                let mut msg = custom_message_from(&p["message"]);
                msg.timestamp = chrono::Utc::now().timestamp_millis();
                let msg = crate::session_manager::validate_input(AgentMessage::Custom(msg), None)
                    .map_err(anyhow::Error::msg)?;
                let opts = &p["options"];
                let deliver = opts["deliverAs"].as_str();
                if deliver == Some("nextTurn") {
                    self.next_turn.lock().unwrap().push(msg);
                } else if session.is_streaming() {
                    if deliver == Some("followUp") {
                        session.agent.follow_up(msg).map_err(anyhow::Error::msg)?;
                    } else {
                        session.agent.steer(msg).map_err(anyhow::Error::msg)?;
                    }
                } else if opts["triggerTurn"].as_bool() == Some(true) {
                    tokio::spawn(async move {
                        if let Err(e) = session.run_messages(vec![msg]).await {
                            eprintln!("{e}");
                        }
                    });
                } else {
                    session
                        .append_custom_message(msg)
                        .await
                        .map_err(anyhow::Error::msg)?;
                }
                Value::Null
            }
            "pi/compact" => {
                let session = s()?;
                let instructions = p["customInstructions"].as_str().map(str::to_string);
                tokio::spawn(async move {
                    if let Err(e) = session.compact(instructions.as_deref()).await {
                        eprintln!("Compaction failed: {e}");
                    }
                });
                Value::Null
            }
            other => anyhow::bail!("Unsupported extension request: {other}"),
        })
    }

    /// 按加载顺序发送关闭事件。事件预算不能占用最后回收子进程的时间。
    pub async fn shutdown(&self) {
        use tokio::time::{timeout_at, Duration, Instant};
        const EVENT: &str = "session_shutdown";
        let deadline = Instant::now() + Duration::from_secs(5);
        for ext in &self.extensions {
            if !self.subscribed(ext, EVENT) {
                continue;
            }
            let now = Instant::now();
            if now >= deadline {
                self.record_error(ext.path(), EVENT, "关闭事件总预算超时");
                continue;
            }
            let until = deadline.min(now + Duration::from_secs(2));
            let event = ext.emit(json!({"type": EVENT}), self.context_snapshot());
            match timeout_at(until, event).await {
                Ok(Ok(_)) => {}
                Ok(Err(e)) => self.record_error(ext.path(), EVENT, &e.to_string()),
                Err(_) => self.record_error(ext.path(), EVENT, "扩展关闭事件超时"),
            }
        }
        for e in &self.extensions {
            e.shutdown().await;
        }
    }
}

/// Replace the system prompt for one request: the first system message gets the new
/// text and section patches are dropped (later system messages keep tool changes).
fn apply_system_prompt_override(messages: Vec<AgentMessage>, prompt: &str) -> Vec<AgentMessage> {
    let mut first = true;
    messages
        .into_iter()
        .map(|m| match m {
            AgentMessage::System(mut s) => {
                if first {
                    s.content = MessageContent::Text(prompt.to_string());
                    first = false;
                }
                s.sections = None;
                AgentMessage::System(s)
            }
            other => other,
        })
        .collect()
}

/// `{customType, content, display, details}` → [`CustomMessage`].
pub(crate) fn custom_message_from(v: &Value) -> CustomMessage {
    let content = match &v["content"] {
        Value::String(s) => MessageContent::Text(s.clone()),
        other => serde_json::from_value(other.clone())
            .unwrap_or_else(|_| MessageContent::Text(String::new())),
    };
    CustomMessage {
        custom_type: v["customType"].as_str().unwrap_or("extension").to_string(),
        content,
        display: v["display"].as_bool().unwrap_or(true),
        details: v.get("details").filter(|d| !d.is_null()).cloned(),
        timestamp: chrono::Utc::now().timestamp_millis(),
    }
}

/// `string | (TextContent | ImageContent)[]` → text and images.
fn split_content(v: &Value) -> (String, Vec<ImageContent>) {
    match v {
        Value::String(s) => (s.clone(), vec![]),
        Value::Array(parts) => {
            let mut text = vec![];
            let mut images = vec![];
            for p in parts {
                match p["type"].as_str() {
                    Some("text") => text.push(p["text"].as_str().unwrap_or_default().to_string()),
                    Some("image") => {
                        if let Ok(i) = serde_json::from_value::<ImageContent>(p.clone()) {
                            images.push(i);
                        }
                    }
                    _ => {}
                }
            }
            (text.join("\n"), images)
        }
        _ => (String::new(), vec![]),
    }
}

/// An extension tool as an agent tool: execution is forwarded to the extension.
struct ExtensionTool {
    ext: Arc<dyn Extension>,
    def: ToolDef,
    runner: Weak<ExtensionRunner>,
}

#[async_trait]
impl AgentTool for ExtensionTool {
    fn name(&self) -> &str {
        &self.def.name
    }
    fn label(&self) -> &str {
        self.def.label.as_deref().unwrap_or(&self.def.name)
    }
    fn description(&self) -> &str {
        &self.def.description
    }
    fn parameters(&self) -> Value {
        if self.def.parameters.is_object() {
            self.def.parameters.clone()
        } else {
            json!({"type": "object", "properties": {}})
        }
    }
    async fn execute(
        &self,
        tool_call_id: &str,
        args: Value,
        cancel: CancellationToken,
        on_update: ToolUpdateFn,
    ) -> anyhow::Result<AgentToolResult> {
        let ctx = self
            .runner
            .upgrade()
            .map(|r| r.context_snapshot())
            .unwrap_or(Value::Null);
        self.ext
            .execute_tool(&self.def.name, tool_call_id, args, ctx, on_update, cancel)
            .await
    }
}

/// An agent event as the extension event of the same name (`agent_start`, `turn_end`,
/// `tool_execution_start`, ...), or `None` for events extensions do not receive.
pub fn agent_event_for_extensions(event: &pi_agent::types::AgentEvent) -> Option<Value> {
    let v = crate::modes::json_event::to_json_event(event);
    let t = v["type"].as_str()?;
    matches!(
        t,
        "agent_start"
            | "agent_end"
            | "turn_start"
            | "turn_end"
            | "message_start"
            | "message_end"
            | "tool_execution_start"
            | "tool_execution_update"
            | "tool_execution_end"
    )
    .then_some(v)
}

#[cfg(test)]
pub(crate) mod tests;
