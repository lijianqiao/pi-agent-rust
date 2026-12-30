//! Agent types: messages, tools, events and hooks.
//!
//! Port of `packages/agent/src/types.ts`. TypeScript extends `AgentMessage` with declaration
//! merging; Rust lists the message kinds the coding agent needs directly in the enum, and
//! `convert_to_llm` decides how each reaches the model.

use async_trait::async_trait;
use pi_ai::{
    AssistantMessage, AssistantMessageEvent, CancellationToken, Content, Message, MessageContent,
    Model, SystemMessage, ThinkingLevel, Tool, ToolCall, ToolResultMessage, UserMessage,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::sync::Arc;

// ---------------------------------------------------------------------------
// Messages
// ---------------------------------------------------------------------------

/// A `!command` run by the user (`!!` keeps it out of the model's context).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct BashExecutionMessage {
    pub command: String,
    pub output: String,
    #[serde(default)]
    pub exit_code: Option<i32>,
    #[serde(default)]
    pub cancelled: bool,
    #[serde(default)]
    pub truncated: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub full_output_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub full_output_error: Option<String>,
    #[serde(default)]
    pub timestamp: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exclude_from_context: Option<bool>,
}

/// A message injected by an extension (`sendMessage`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct CustomMessage {
    pub custom_type: String,
    pub content: MessageContent,
    #[serde(default)]
    pub display: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub details: Option<Value>,
    #[serde(default)]
    pub timestamp: i64,
}

/// Summary of a branch the conversation came back from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct BranchSummaryMessage {
    pub summary: String,
    #[serde(default)]
    pub from_id: Option<String>,
    #[serde(default)]
    pub timestamp: i64,
}

/// Summary that replaces compacted history.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct CompactionSummaryMessage {
    pub summary: String,
    #[serde(default)]
    pub tokens_before: u64,
    #[serde(default)]
    pub timestamp: i64,
}

/// Every message the agent keeps in its transcript: the four LLM message kinds plus app kinds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "role")]
pub enum AgentMessage {
    #[serde(rename = "system")]
    System(SystemMessage),
    #[serde(rename = "user")]
    User(UserMessage),
    #[serde(rename = "assistant")]
    Assistant(AssistantMessage),
    #[serde(rename = "toolResult")]
    ToolResult(ToolResultMessage),
    #[serde(rename = "bashExecution")]
    BashExecution(BashExecutionMessage),
    #[serde(rename = "custom")]
    Custom(CustomMessage),
    #[serde(rename = "branchSummary")]
    BranchSummary(BranchSummaryMessage),
    #[serde(rename = "compactionSummary")]
    CompactionSummary(CompactionSummaryMessage),
}

impl AgentMessage {
    pub fn role(&self) -> &'static str {
        match self {
            AgentMessage::System(_) => "system",
            AgentMessage::User(_) => "user",
            AgentMessage::Assistant(_) => "assistant",
            AgentMessage::ToolResult(_) => "toolResult",
            AgentMessage::BashExecution(_) => "bashExecution",
            AgentMessage::Custom(_) => "custom",
            AgentMessage::BranchSummary(_) => "branchSummary",
            AgentMessage::CompactionSummary(_) => "compactionSummary",
        }
    }

    pub fn timestamp(&self) -> i64 {
        match self {
            AgentMessage::System(m) => m.timestamp,
            AgentMessage::User(m) => m.timestamp,
            AgentMessage::Assistant(m) => m.timestamp,
            AgentMessage::ToolResult(m) => m.timestamp,
            AgentMessage::BashExecution(m) => m.timestamp,
            AgentMessage::Custom(m) => m.timestamp,
            AgentMessage::BranchSummary(m) => m.timestamp,
            AgentMessage::CompactionSummary(m) => m.timestamp,
        }
    }

    /// The message as an LLM message, if it is one of the four LLM kinds.
    pub fn as_llm(&self) -> Option<Message> {
        match self {
            AgentMessage::System(m) => Some(Message::System(m.clone())),
            AgentMessage::User(m) => Some(Message::User(m.clone())),
            AgentMessage::Assistant(m) => Some(Message::Assistant(m.clone())),
            AgentMessage::ToolResult(m) => Some(Message::ToolResult(m.clone())),
            _ => None,
        }
    }

    pub fn as_system(&self) -> Option<&SystemMessage> {
        match self {
            AgentMessage::System(m) => Some(m),
            _ => None,
        }
    }

    pub fn as_assistant(&self) -> Option<&AssistantMessage> {
        match self {
            AgentMessage::Assistant(m) => Some(m),
            _ => None,
        }
    }

    /// A user message from plain text.
    pub fn user(text: impl Into<String>) -> Self {
        AgentMessage::User(UserMessage::new(text))
    }
}

impl From<Message> for AgentMessage {
    fn from(m: Message) -> Self {
        match m {
            Message::System(m) => AgentMessage::System(m),
            Message::User(m) => AgentMessage::User(m),
            Message::Assistant(m) => AgentMessage::Assistant(m),
            Message::ToolResult(m) => AgentMessage::ToolResult(m),
        }
    }
}

impl From<AssistantMessage> for AgentMessage {
    fn from(m: AssistantMessage) -> Self {
        AgentMessage::Assistant(m)
    }
}
impl From<UserMessage> for AgentMessage {
    fn from(m: UserMessage) -> Self {
        AgentMessage::User(m)
    }
}
impl From<SystemMessage> for AgentMessage {
    fn from(m: SystemMessage) -> Self {
        AgentMessage::System(m)
    }
}
impl From<ToolResultMessage> for AgentMessage {
    fn from(m: ToolResultMessage) -> Self {
        AgentMessage::ToolResult(m)
    }
}

/// System messages among agent messages, in order.
pub fn agent_system_messages(messages: &[AgentMessage]) -> impl Iterator<Item = &SystemMessage> {
    messages.iter().filter_map(|m| m.as_system())
}

/// The default `convert_to_llm`: keep the four LLM message kinds, drop the rest.
pub fn default_convert_to_llm(messages: &[AgentMessage]) -> Vec<Message> {
    messages.iter().filter_map(|m| m.as_llm()).collect()
}

// ---------------------------------------------------------------------------
// Tools
// ---------------------------------------------------------------------------

/// How the tool calls of one assistant message run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ToolExecutionMode {
    /// Each call is prepared, executed and finalized before the next one starts.
    Sequential,
    /// Calls are prepared one by one, then the allowed ones execute concurrently.
    #[default]
    Parallel,
}

/// How many queued messages are injected at one drain point.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum QueueMode {
    #[serde(rename = "all")]
    All,
    #[default]
    #[serde(rename = "one-at-a-time")]
    OneAtATime,
}

/// Final or partial result of a tool.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AgentToolResult {
    /// Text or image content returned to the model.
    pub content: Vec<Content>,
    /// Structured details for logs and UI rendering.
    #[serde(default)]
    pub details: Value,
    /// Report a failure without returning `Err`; `details` is kept for the UI.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub is_error: bool,
    /// Stop after this batch (only when every result in the batch sets it).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub terminate: bool,
}

impl AgentToolResult {
    pub fn text(text: impl Into<String>) -> Self {
        AgentToolResult {
            content: vec![Content::text(text)],
            details: Value::Object(Default::default()),
            ..Default::default()
        }
    }
    pub fn error(text: impl Into<String>) -> Self {
        AgentToolResult {
            is_error: true,
            ..Self::text(text)
        }
    }
    pub fn with_details(mut self, details: Value) -> Self {
        self.details = details;
        self
    }
}

/// Callback a tool uses to stream partial results while it runs.
pub type ToolUpdateFn = Arc<dyn Fn(AgentToolResult) + Send + Sync>;

/// A tool the agent can execute.
#[async_trait]
pub trait AgentTool: Send + Sync {
    fn name(&self) -> &str;
    /// Human-readable label for the UI.
    fn label(&self) -> &str {
        self.name()
    }
    fn description(&self) -> &str;
    /// JSON Schema of the arguments object.
    fn parameters(&self) -> Value;
    fn constrained_sampling(&self) -> Option<pi_ai::constrained::ConstrainedSampling> {
        None
    }
    /// Per-tool override of the execution mode.
    fn execution_mode(&self) -> Option<ToolExecutionMode> {
        None
    }
    /// Compatibility shim for raw arguments, applied before validation.
    fn prepare_arguments(&self, args: Value) -> Value {
        args
    }
    /// Run the tool. Return `Err` (or a result with `is_error`) on failure.
    async fn execute(
        &self,
        tool_call_id: &str,
        args: Value,
        cancel: CancellationToken,
        on_update: ToolUpdateFn,
    ) -> anyhow::Result<AgentToolResult>;

    /// The declaration sent to the model.
    fn to_tool(&self) -> Tool {
        Tool {
            name: self.name().to_string(),
            description: self.description().to_string(),
            parameters: self.parameters(),
            constrained_sampling: self.constrained_sampling(),
        }
    }
}

pub type ArcTool = Arc<dyn AgentTool>;

/// Outcome of one tool call after the hooks ran.
#[derive(Debug, Clone, PartialEq)]
pub struct AgentToolCallOutcome {
    pub tool_call: ToolCall,
    pub result: AgentToolResult,
    pub is_error: bool,
    /// How long `execute` took; `None` when the tool did not run.
    pub duration_ms: Option<u64>,
}

/// The context a loop runs with.
#[derive(Clone, Default)]
pub struct AgentContext {
    /// Transcript visible to the model.
    pub messages: Vec<AgentMessage>,
    /// Tools available for execution in this run.
    pub tools: Vec<ArcTool>,
}

impl std::fmt::Debug for AgentContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AgentContext")
            .field("messages", &self.messages.len())
            .field(
                "tools",
                &self
                    .tools
                    .iter()
                    .map(|t| t.name().to_string())
                    .collect::<Vec<_>>(),
            )
            .finish()
    }
}

// ---------------------------------------------------------------------------
// Events
// ---------------------------------------------------------------------------

/// Events for UI updates. `AgentEnd` is the last event of a run.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[allow(
    clippy::large_enum_variant,
    reason = "Keep the public enum payload types stable"
)]
pub enum AgentEvent {
    AgentStart,
    AgentEnd {
        messages: Vec<AgentMessage>,
    },
    /// A turn is one assistant response plus its tool calls and results.
    TurnStart,
    TurnEnd {
        message: AgentMessage,
        #[serde(rename = "toolResults")]
        tool_results: Vec<ToolResultMessage>,
    },
    MessageStart {
        message: AgentMessage,
    },
    /// Only for assistant messages while streaming.
    MessageUpdate {
        message: AgentMessage,
        #[serde(rename = "assistantMessageEvent")]
        assistant_message_event: AssistantMessageEvent,
    },
    MessageEnd {
        message: AgentMessage,
    },
    ToolExecutionStart {
        #[serde(rename = "toolCallId")]
        tool_call_id: String,
        #[serde(rename = "toolName")]
        tool_name: String,
        args: Value,
    },
    ToolExecutionUpdate {
        #[serde(rename = "toolCallId")]
        tool_call_id: String,
        #[serde(rename = "toolName")]
        tool_name: String,
        args: Value,
        #[serde(rename = "partialResult")]
        partial_result: AgentToolResult,
    },
    ToolExecutionEnd {
        #[serde(rename = "toolCallId")]
        tool_call_id: String,
        #[serde(rename = "toolName")]
        tool_name: String,
        result: AgentToolResult,
        #[serde(rename = "isError")]
        is_error: bool,
        #[serde(rename = "durationMs", skip_serializing_if = "Option::is_none")]
        duration_ms: Option<u64>,
    },
}

impl AgentEvent {
    pub fn type_name(&self) -> &'static str {
        match self {
            AgentEvent::AgentStart => "agent_start",
            AgentEvent::AgentEnd { .. } => "agent_end",
            AgentEvent::TurnStart => "turn_start",
            AgentEvent::TurnEnd { .. } => "turn_end",
            AgentEvent::MessageStart { .. } => "message_start",
            AgentEvent::MessageUpdate { .. } => "message_update",
            AgentEvent::MessageEnd { .. } => "message_end",
            AgentEvent::ToolExecutionStart { .. } => "tool_execution_start",
            AgentEvent::ToolExecutionUpdate { .. } => "tool_execution_update",
            AgentEvent::ToolExecutionEnd { .. } => "tool_execution_end",
        }
    }
}

/// Receives loop events. Called synchronously, in order (decision D3).
pub type EventSink = Arc<dyn Fn(&AgentEvent) + Send + Sync>;

// ---------------------------------------------------------------------------
// Hooks
// ---------------------------------------------------------------------------

/// Result of `before_tool_call`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct BeforeToolCallResult {
    pub args: Option<Value>,
    /// Prevent the tool from running; the loop records an error result.
    pub block: bool,
    /// Text of that error result (default "Tool execution was blocked").
    pub reason: Option<String>,
    pub terminate: bool,
}

/// Field-by-field overrides returned from `after_tool_call`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AfterToolCallResult {
    pub content: Option<Vec<Content>>,
    pub details: Option<Value>,
    pub is_error: Option<bool>,
    pub terminate: Option<bool>,
}

pub struct BeforeToolCallContext<'a> {
    pub assistant_message: &'a AssistantMessage,
    pub tool_call: &'a ToolCall,
    /// Validated arguments.
    pub args: &'a Value,
    pub context: &'a AgentContext,
}

pub struct AfterToolCallContext<'a> {
    pub assistant_message: &'a AssistantMessage,
    pub tool_call: &'a ToolCall,
    pub args: &'a Value,
    /// The executed result before overrides.
    pub result: &'a AgentToolResult,
    pub is_error: bool,
    pub context: &'a AgentContext,
}

/// A completed turn: the assistant message and its tool results.
pub struct AgentTurnContext<'a> {
    pub message: &'a AssistantMessage,
    pub tool_results: &'a [ToolResultMessage],
    /// Context after the turn's messages were appended.
    pub context: &'a AgentContext,
    /// What the loop would return if it stopped now.
    pub new_messages: &'a [AgentMessage],
}

/// Decision returned by `finish_turn`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TurnDecision {
    /// Make sure one more provider request happens.
    Continue,
    /// End the run now.
    End,
}

/// Replacement state before the next turn.
#[derive(Default)]
pub struct TurnUpdate {
    pub context: Option<AgentContext>,
    /// Messages appended before the next request.
    pub messages: Option<Vec<AgentMessage>>,
    pub model: Option<Model>,
    pub thinking_level: Option<ThinkingLevel>,
}

/// State right before a provider request.
pub struct PrepareRequestContext<'a> {
    pub context: &'a AgentContext,
    pub model: &'a Model,
    pub thinking_level: ThinkingLevel,
}

/// Replacement state for the request being prepared.
#[derive(Default)]
pub struct RequestUpdate {
    pub context: Option<AgentContext>,
    pub model: Option<Model>,
    pub thinking_level: Option<ThinkingLevel>,
}

/// Every callback of the loop, with the original's defaults. Implement only what you need.
///
/// Contract (as in the original): hooks must not panic; return a safe fallback instead.
#[async_trait]
pub trait AgentHooks: Send + Sync {
    /// AgentMessage[] → Message[] before each request. Default: keep the four LLM kinds.
    async fn convert_to_llm(&self, messages: &[AgentMessage]) -> Vec<Message> {
        default_convert_to_llm(messages)
    }
    /// Transform the transcript before `convert_to_llm` (pruning, injection).
    async fn transform_context(
        &self,
        messages: Vec<AgentMessage>,
        _cancel: &CancellationToken,
    ) -> Vec<AgentMessage> {
        messages
    }
    /// Resolve an API key for each request (short-lived tokens).
    async fn get_api_key(&self, _provider: &str) -> Option<String> {
        None
    }
    async fn before_tool_call(
        &self,
        _ctx: &BeforeToolCallContext<'_>,
        _cancel: &CancellationToken,
    ) -> Option<BeforeToolCallResult> {
        None
    }
    async fn after_tool_call(
        &self,
        _ctx: &AfterToolCallContext<'_>,
        _cancel: &CancellationToken,
    ) -> anyhow::Result<Option<AfterToolCallResult>> {
        Ok(None)
    }
    /// Error text for a call naming an unknown tool. `None`: "Tool X not found".
    fn missing_tool_error(&self, _tool_call: &ToolCall) -> Option<String> {
        None
    }
    /// After a turn's messages, right before `turn_end`.
    async fn finish_turn(
        &self,
        _turn: &AgentTurnContext<'_>,
        _cancel: &CancellationToken,
    ) -> Option<TurnDecision> {
        None
    }
    /// 在请求更新和上下文变换完成后只读观察，不影响下一轮上下文。
    fn observe_request(&self, _request: &PrepareRequestContext<'_>) {}
    /// Right before every provider request.
    async fn prepare_request(
        &self,
        _request: &PrepareRequestContext<'_>,
        _cancel: &CancellationToken,
    ) -> Option<RequestUpdate> {
        None
    }
    /// After `turn_end` when the loop goes on, before the next turn starts.
    async fn prepare_next_turn(&self, _turn: &AgentTurnContext<'_>) -> Option<TurnUpdate> {
        None
    }
    /// Messages typed while the agent works, injected after the current turn.
    async fn get_steering_messages(&self) -> Vec<AgentMessage> {
        vec![]
    }
    /// Messages processed when the agent would otherwise stop.
    async fn get_follow_up_messages(&self) -> Vec<AgentMessage> {
        vec![]
    }
}

/// Hooks with every default.
pub struct NoHooks;
#[async_trait]
impl AgentHooks for NoHooks {}

/// Model call used by the loop (default `pi_ai::stream_simple`; tests use faux).
pub type StreamFn = Arc<
    dyn Fn(&Model, &pi_ai::Context, &pi_ai::StreamOptions) -> pi_ai::AssistantStream + Send + Sync,
>;

pub fn default_stream_fn() -> StreamFn {
    Arc::new(pi_ai::stream_simple)
}

/// 同一次提示、自动重试和压缩续跑共用的请求身份，不写回 Agent 默认值。
pub struct RunRequest {
    pub(crate) model: Model,
    pub(crate) options: pi_ai::StreamOptions,
}

impl RunRequest {
    pub fn model(&self) -> &Model {
        &self.model
    }
}

/// Configuration of one loop run.
#[derive(Clone)]
pub struct AgentLoopConfig {
    pub model: Model,
    /// Requested reasoning level; `None` = off.
    pub reasoning: Option<ThinkingLevel>,
    /// Base request options (API key, budgets, session id, headers, ...). `reasoning` and
    /// `cancel` are filled by the loop.
    pub stream_options: pi_ai::StreamOptions,
    pub tool_execution: ToolExecutionMode,
    pub hooks: Arc<dyn AgentHooks>,
}

impl AgentLoopConfig {
    pub fn new(model: Model) -> Self {
        AgentLoopConfig {
            model,
            reasoning: None,
            stream_options: Default::default(),
            tool_execution: ToolExecutionMode::Parallel,
            hooks: Arc::new(NoHooks),
        }
    }
}

/// `"off"` maps to `None`, like the original's `reasoning: undefined`.
pub(crate) fn level_to_reasoning(level: ThinkingLevel) -> Option<ThinkingLevel> {
    if level == ThinkingLevel::Off {
        None
    } else {
        Some(level)
    }
}
