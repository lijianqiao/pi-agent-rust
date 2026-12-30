//! Core message, content, usage and model types.
//!
//! Field names serialize in camelCase so JSON produced here is byte-compatible with
//! the original TypeScript `@earendil-works/pi-ai` types (sessions, RPC, JSON mode).

use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;

/// Milliseconds since the Unix epoch.
pub fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// Content blocks
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TextContent {
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_signature: Option<String>,
}

impl TextContent {
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            text_signature: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ThinkingContent {
    pub thinking: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_signature: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub redacted: Option<bool>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ImageContent {
    /// Base64-encoded image bytes.
    pub data: String,
    pub mime_type: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    /// JSON object with the tool arguments.
    #[serde(default = "empty_object")]
    pub arguments: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thought_signature: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub namespace: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arguments_error: Option<String>,
}

pub fn empty_object() -> Value {
    Value::Object(Default::default())
}

/// Every kind of content block. Which kinds may appear depends on the message role:
/// user: text/image, assistant: text/thinking/toolCall, toolResult: text/image.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum Content {
    #[serde(rename = "text")]
    Text(TextContent),
    #[serde(rename = "thinking")]
    Thinking(ThinkingContent),
    #[serde(rename = "image")]
    Image(ImageContent),
    #[serde(rename = "toolCall")]
    ToolCall(ToolCall),
}

impl Content {
    pub fn text(text: impl Into<String>) -> Self {
        Content::Text(TextContent {
            text: text.into(),
            text_signature: None,
        })
    }
    pub fn image(data: impl Into<String>, mime_type: impl Into<String>) -> Self {
        Content::Image(ImageContent {
            data: data.into(),
            mime_type: mime_type.into(),
        })
    }
    pub fn as_text(&self) -> Option<&str> {
        match self {
            Content::Text(t) => Some(&t.text),
            _ => None,
        }
    }
}

/// User and system message content is either a plain string or a list of blocks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Blocks(Vec<Content>),
}

impl Default for MessageContent {
    fn default() -> Self {
        MessageContent::Text(String::new())
    }
}

impl From<&str> for MessageContent {
    fn from(s: &str) -> Self {
        MessageContent::Text(s.to_string())
    }
}
impl From<String> for MessageContent {
    fn from(s: String) -> Self {
        MessageContent::Text(s)
    }
}

impl MessageContent {
    /// Joined text of all text blocks.
    pub fn text(&self) -> String {
        match self {
            MessageContent::Text(s) => s.clone(),
            MessageContent::Blocks(b) => content_text(b, "\n"),
        }
    }
    /// The content as a block list.
    pub fn blocks(&self) -> Vec<Content> {
        match self {
            MessageContent::Text(s) => vec![Content::text(s.clone())],
            MessageContent::Blocks(b) => b.clone(),
        }
    }
    pub fn images(&self) -> Vec<ImageContent> {
        match self {
            MessageContent::Text(_) => vec![],
            MessageContent::Blocks(b) => b
                .iter()
                .filter_map(|c| match c {
                    Content::Image(i) => Some(i.clone()),
                    _ => None,
                })
                .collect(),
        }
    }
}

/// Join the text blocks of a content list.
pub fn content_text(content: &[Content], separator: &str) -> String {
    content
        .iter()
        .filter_map(|c| c.as_text())
        .collect::<Vec<_>>()
        .join(separator)
}

// ---------------------------------------------------------------------------
// Usage
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UsageCost {
    #[serde(default)]
    pub input: f64,
    #[serde(default)]
    pub output: f64,
    #[serde(default)]
    pub cache_read: f64,
    #[serde(default)]
    pub cache_write: f64,
    #[serde(default)]
    pub total: f64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Usage {
    #[serde(default)]
    pub input: u64,
    #[serde(default)]
    pub output: u64,
    #[serde(default)]
    pub cache_read: u64,
    #[serde(default)]
    pub cache_write: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<u64>,
    #[serde(default)]
    pub total_tokens: u64,
    #[serde(default)]
    pub cost: UsageCost,
}

impl Usage {
    /// Tokens that count against the context window for this response.
    pub fn context_tokens(&self) -> u64 {
        if self.total_tokens > 0 {
            self.total_tokens
        } else {
            self.input
                .saturating_add(self.output)
                .saturating_add(self.cache_read)
                .saturating_add(self.cache_write)
        }
    }
    /// 合并分轮用量，字段溢出时不提交部分结果。推理已包含在输出中。
    pub fn add(&mut self, other: &Usage) -> Result<(), &'static str> {
        let sum = |a: u64, b: u64| a.checked_add(b).ok_or("合计用量超出范围");
        let reasoning = match (self.reasoning, other.reasoning) {
            (Some(a), Some(b)) => Some(sum(a, b)?),
            (left, right) => left.or(right),
        };
        (
            self.input,
            self.output,
            self.cache_read,
            self.cache_write,
            self.total_tokens,
        ) = (
            sum(self.input, other.input)?,
            sum(self.output, other.output)?,
            sum(self.cache_read, other.cache_read)?,
            sum(self.cache_write, other.cache_write)?,
            sum(self.total_tokens, other.total_tokens)?,
        );
        self.reasoning = reasoning;
        self.cost.input += other.cost.input;
        self.cost.output += other.cost.output;
        self.cost.cache_read += other.cost.cache_read;
        self.cost.cache_write += other.cost.cache_write;
        self.cost.total += other.cost.total;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Messages
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum StopReason {
    Pending,
    #[default]
    Stop,
    Length,
    ToolUse,
    Error,
    Aborted,
    Deferred,
}

impl StopReason {
    pub fn as_str(&self) -> &'static str {
        match self {
            StopReason::Pending => "pending",
            StopReason::Stop => "stop",
            StopReason::Length => "length",
            StopReason::ToolUse => "toolUse",
            StopReason::Error => "error",
            StopReason::Aborted => "aborted",
            StopReason::Deferred => "deferred",
        }
    }
}

/// A tool declaration as the model sees it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Tool {
    pub name: String,
    pub description: String,
    /// JSON Schema of the arguments object.
    pub parameters: Value,
    #[serde(
        default,
        deserialize_with = "crate::constrained::deserialize_optional",
        skip_serializing_if = "Option::is_none"
    )]
    pub constrained_sampling: Option<crate::constrained::ConstrainedSampling>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolReference {
    pub name: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct SystemMessage {
    pub content: MessageContent,
    /// Named prompt sections patched by later system messages; `null` removes a section.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sections: Option<IndexMap<String, Option<String>>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools_added: Option<Vec<Tool>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools_removed: Option<Vec<ToolReference>>,
    #[serde(default)]
    pub timestamp: i64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UserMessage {
    pub content: MessageContent,
    #[serde(default)]
    pub timestamp: i64,
}

impl UserMessage {
    pub fn new(text: impl Into<String>) -> Self {
        UserMessage {
            content: MessageContent::Text(text.into()),
            timestamp: now_ms(),
        }
    }
    pub fn with_images(text: impl Into<String>, images: Vec<ImageContent>) -> Self {
        let mut blocks = vec![Content::text(text)];
        blocks.extend(images.into_iter().map(Content::Image));
        UserMessage {
            content: MessageContent::Blocks(blocks),
            timestamp: now_ms(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct AssistantMessage {
    pub content: Vec<Content>,
    pub api: String,
    pub provider: String,
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_level: Option<String>,
    #[serde(default)]
    pub usage: Usage,
    pub stop_reason: StopReason,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_message: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_stop_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub diagnostics: Vec<Value>,
    #[serde(default)]
    pub timestamp: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration_ms: Option<u64>,
}

impl AssistantMessage {
    pub fn empty(model: &Model) -> Self {
        AssistantMessage {
            content: vec![],
            api: model.api.clone(),
            provider: model.provider.clone(),
            model: model.id.clone(),
            stop_reason: StopReason::Stop,
            timestamp: now_ms(),
            ..Default::default()
        }
    }
    pub fn text(&self) -> String {
        content_text(&self.content, "\n")
    }
    pub fn tool_calls(&self) -> Vec<&ToolCall> {
        self.content
            .iter()
            .filter_map(|c| match c {
                Content::ToolCall(t) => Some(t),
                _ => None,
            })
            .collect()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolResultMessage {
    pub tool_call_id: String,
    pub tool_name: String,
    pub content: Vec<Content>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub details: Option<Value>,
    #[serde(default)]
    pub is_error: bool,
    #[serde(default)]
    pub timestamp: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration_ms: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "role")]
pub enum Message {
    #[serde(rename = "system")]
    System(SystemMessage),
    #[serde(rename = "user")]
    User(UserMessage),
    #[serde(rename = "assistant")]
    Assistant(AssistantMessage),
    #[serde(rename = "toolResult")]
    ToolResult(ToolResultMessage),
}

impl Message {
    pub fn role(&self) -> &'static str {
        match self {
            Message::System(_) => "system",
            Message::User(_) => "user",
            Message::Assistant(_) => "assistant",
            Message::ToolResult(_) => "toolResult",
        }
    }
    pub fn timestamp(&self) -> i64 {
        match self {
            Message::System(m) => m.timestamp,
            Message::User(m) => m.timestamp,
            Message::Assistant(m) => m.timestamp,
            Message::ToolResult(m) => m.timestamp,
        }
    }
}

/// A request transcript. System messages inside carry the prompt and tool declarations
/// (see [`crate::transcript`]).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Context {
    pub messages: Vec<Message>,
}

// ---------------------------------------------------------------------------
// Thinking levels
// ---------------------------------------------------------------------------

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default, PartialOrd, Ord,
)]
#[serde(rename_all = "lowercase")]
pub enum ThinkingLevel {
    #[default]
    Off,
    Minimal,
    Low,
    Medium,
    High,
    Xhigh,
    Max,
}

impl ThinkingLevel {
    pub const ALL: [ThinkingLevel; 7] = [
        ThinkingLevel::Off,
        ThinkingLevel::Minimal,
        ThinkingLevel::Low,
        ThinkingLevel::Medium,
        ThinkingLevel::High,
        ThinkingLevel::Xhigh,
        ThinkingLevel::Max,
    ];
    pub fn as_str(&self) -> &'static str {
        match self {
            ThinkingLevel::Off => "off",
            ThinkingLevel::Minimal => "minimal",
            ThinkingLevel::Low => "low",
            ThinkingLevel::Medium => "medium",
            ThinkingLevel::High => "high",
            ThinkingLevel::Xhigh => "xhigh",
            ThinkingLevel::Max => "max",
        }
    }
    pub fn parse(s: &str) -> Option<ThinkingLevel> {
        ThinkingLevel::ALL
            .iter()
            .copied()
            .find(|l| l.as_str() == s.trim().to_ascii_lowercase())
    }
}

impl std::fmt::Display for ThinkingLevel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Token budgets per thinking level for budget-based providers.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ThinkingBudgets {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub minimal: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub low: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub medium: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub high: Option<u64>,
}

// ---------------------------------------------------------------------------
// Models
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CostTier {
    pub input_tokens_above: f64,
    #[serde(default)]
    pub input: f64,
    #[serde(default)]
    pub output: f64,
    #[serde(default)]
    pub cache_read: f64,
    #[serde(default)]
    pub cache_write: f64,
}

/// USD per million tokens.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelCost {
    #[serde(default)]
    pub input: f64,
    #[serde(default)]
    pub output: f64,
    #[serde(default)]
    pub cache_read: f64,
    #[serde(default)]
    pub cache_write: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tiers: Option<Vec<CostTier>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Model {
    pub id: String,
    #[serde(default)]
    pub name: String,
    pub api: String,
    #[serde(default)]
    pub provider: String,
    #[serde(default)]
    pub base_url: String,
    #[serde(default)]
    pub reasoning: bool,
    #[serde(default = "default_input")]
    pub input: Vec<String>,
    #[serde(default)]
    pub cost: ModelCost,
    #[serde(default = "default_context_window")]
    pub context_window: u64,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub headers: Option<HashMap<String, String>>,
    /// API-specific compatibility flags (kept as raw JSON; adapters read what they need).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compat: Option<Value>,
    /// Maps pi thinking levels to provider values; `null` means unsupported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_level_map: Option<IndexMap<String, Option<String>>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_cache: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_limits: Option<Value>,
    #[serde(default, rename = "type", skip_serializing_if = "Option::is_none")]
    pub model_type: Option<String>,
}

fn default_input() -> Vec<String> {
    vec!["text".into()]
}
fn default_context_window() -> u64 {
    128_000
}
fn default_max_tokens() -> u64 {
    16_384
}

impl Model {
    pub fn supports_images(&self) -> bool {
        self.input.iter().any(|i| i == "image")
    }
    /// Read a boolean compat flag.
    pub fn compat_bool(&self, key: &str) -> Option<bool> {
        self.compat.as_ref()?.get(key)?.as_bool()
    }
    pub fn compat_str(&self, key: &str) -> Option<&str> {
        self.compat_value(key)?.as_str()
    }
    pub fn compat_value(&self, key: &str) -> Option<&Value> {
        self.compat.as_ref()?.get(key)
    }
    /// Thinking levels this model supports, in order.
    pub fn supported_thinking_levels(&self) -> Vec<ThinkingLevel> {
        if !self.reasoning {
            return vec![ThinkingLevel::Off];
        }
        let map = self.thinking_level_map.as_ref();
        ThinkingLevel::ALL
            .iter()
            .copied()
            .filter(|level| {
                match map.and_then(|m| m.get(level.as_str())) {
                    // Explicit null means unsupported, including "off".
                    Some(None) => false,
                    Some(Some(_)) => true,
                    // Not mentioned: xhigh/max need explicit opt-in.
                    None => !matches!(level, ThinkingLevel::Xhigh | ThinkingLevel::Max),
                }
            })
            .collect()
    }
    /// Prefer the next supported level, falling back to the highest available.
    pub fn clamp_thinking_level(&self, level: ThinkingLevel) -> ThinkingLevel {
        let supported = self.supported_thinking_levels();
        supported
            .iter()
            .copied()
            .find(|v| *v >= level)
            .or_else(|| supported.last().copied())
            .unwrap_or(ThinkingLevel::Off)
    }

    pub fn map_thinking_level(&self, level: ThinkingLevel) -> Option<String> {
        match self
            .thinking_level_map
            .as_ref()
            .and_then(|m| m.get(level.as_str()))
        {
            Some(Some(v)) => Some(v.clone()),
            Some(None) => None,
            None => Some(level.as_str().to_string()),
        }
    }
    /// Construct a minimal model, mostly for tests and custom providers.
    pub fn new(id: &str, api: &str, provider: &str, base_url: &str) -> Self {
        Model {
            id: id.into(),
            name: id.into(),
            api: api.into(),
            provider: provider.into(),
            base_url: base_url.into(),
            reasoning: false,
            input: default_input(),
            cost: ModelCost::default(),
            context_window: default_context_window(),
            max_tokens: default_max_tokens(),
            headers: None,
            compat: None,
            thinking_level_map: None,
            prompt_cache: None,
            input_limits: None,
            model_type: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_51_reasoning_aggregation_preserves_unknown_and_totals() {
        for (left, right, expected) in [
            (None, None, None),
            (Some(0), None, Some(0)),
            (None, Some(40), Some(40)),
            (Some(100), Some(40), Some(140)),
        ] {
            let mut a = Usage {
                output: 120,
                total_tokens: 130,
                reasoning: left,
                ..Default::default()
            };
            a.add(&Usage {
                output: 60,
                total_tokens: 65,
                reasoning: right,
                ..Default::default()
            })
            .unwrap();
            assert_eq!(
                (a.reasoning, a.output, a.total_tokens),
                (expected, 180, 195)
            );
        }
    }

    #[test]
    fn batch_51_usage_overflow_does_not_publish_partial_totals() {
        let mut a = Usage {
            reasoning: Some(u64::MAX),
            ..Default::default()
        };
        let prior = a.clone();
        assert!(a
            .add(&Usage {
                input: 3,
                reasoning: Some(1),
                ..Default::default()
            })
            .is_err());
        assert_eq!(a, prior);
    }

    #[test]
    fn batch_51_extreme_context_fallback() {
        let u = Usage {
            input: u64::MAX,
            output: 1,
            ..Default::default()
        };
        assert_eq!(u.context_tokens(), u64::MAX);
    }

    #[test]
    fn message_json_roundtrip_matches_ts_shape() {
        let msg = Message::Assistant(AssistantMessage {
            content: vec![
                Content::text("hi"),
                Content::ToolCall(ToolCall {
                    id: "t1".into(),
                    name: "read".into(),
                    arguments: serde_json::json!({"path": "a.txt"}),
                    thought_signature: None,
                    namespace: None,
                    arguments_error: None,
                }),
            ],
            api: "faux".into(),
            provider: "faux".into(),
            model: "m".into(),
            stop_reason: StopReason::ToolUse,
            timestamp: 1,
            ..Default::default()
        });
        let v = serde_json::to_value(&msg).unwrap();
        assert_eq!(v["role"], "assistant");
        assert_eq!(v["stopReason"], "toolUse");
        assert_eq!(v["content"][1]["type"], "toolCall");
        assert_eq!(v["content"][1]["arguments"]["path"], "a.txt");
        let back: Message = serde_json::from_value(v).unwrap();
        assert_eq!(back, msg);
    }

    #[test]
    fn user_content_string_or_blocks() {
        let a: Message =
            serde_json::from_str(r#"{"role":"user","content":"hello","timestamp":5}"#).unwrap();
        let b: Message = serde_json::from_str(
            r#"{"role":"user","content":[{"type":"text","text":"hello"}],"timestamp":5}"#,
        )
        .unwrap();
        match (a, b) {
            (Message::User(a), Message::User(b)) => {
                assert_eq!(a.content.text(), "hello");
                assert_eq!(b.content.text(), "hello");
            }
            _ => panic!(),
        }
    }

    #[test]
    fn thinking_levels() {
        let mut m = Model::new("x", "faux", "faux", "");
        assert_eq!(m.supported_thinking_levels(), vec![ThinkingLevel::Off]);
        m.reasoning = true;
        assert_eq!(m.supported_thinking_levels().len(), 5);
        let mut map = IndexMap::new();
        map.insert("xhigh".to_string(), Some("xhigh".to_string()));
        map.insert("minimal".to_string(), None);
        m.thinking_level_map = Some(map);
        let levels = m.supported_thinking_levels();
        assert!(levels.contains(&ThinkingLevel::Xhigh));
        assert!(!levels.contains(&ThinkingLevel::Minimal));
        assert!(!levels.contains(&ThinkingLevel::Max));
    }
}
