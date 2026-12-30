//! `openai-completions` API: OpenAI Chat Completions and every compatible service
//! (OpenRouter, Groq, xAI, DeepSeek, Together, Fireworks, Cerebras, z.ai, Qwen, local
//! llama.cpp / vLLM, ...).
//!
//! Port of `packages/ai/src/api/openai-completions.ts` and `openai-completions-reasoning.ts`.

use super::common::*;
use crate::cost::calculate_cost;
use crate::provider::{
    base_url, finalize_payload, ApiProvider, CacheRetention, StreamOptions, ToolChoice,
};
use crate::stream::{AssistantStream, StreamWriter};
use crate::transcript::collapse;
use crate::types::*;
use serde_json::{json, Map, Value};
use std::collections::HashMap;

pub const OPENAI_COMPLETIONS_API: &str = "openai-completions";
const DEFAULT_BASE_URL: &str = "https://api.openai.com/v1";

/// Assistant message fields that carry plain reasoning text, in the order the stream prefers them.
const REASONING_FIELDS: [&str; 3] = ["reasoning_content", "reasoning", "reasoning_text"];

/// Resolved compatibility settings (auto-detected, then overridden by `model.compat`).
#[derive(Debug, Clone)]
pub struct CompletionsCompat {
    pub supports_store: bool,
    pub supports_developer_role: bool,
    pub supports_reasoning_effort: bool,
    pub supports_usage_in_streaming: bool,
    pub supports_finish_reason: bool,
    pub max_tokens_field: String,
    pub requires_tool_result_name: bool,
    pub requires_assistant_after_tool_result: bool,
    pub requires_non_null_assistant_content: bool,
    pub requires_tools_with_tool_history: bool,
    pub requires_thinking_as_text: bool,
    pub requires_reasoning_content_on_assistant_messages: bool,
    pub thinking_format: String,
    pub open_router_routing: Option<Value>,
    pub vercel_gateway_routing: Option<Value>,
    pub chat_template_kwargs: Map<String, Value>,
    pub chat_template_args: Map<String, Value>,
    pub zai_tool_stream: bool,
    pub supports_thinking_token_budget: bool,
    pub thinking_token_budget_field: Option<String>,
    pub supports_strict_mode: bool,
    pub cache_control_format: Option<String>,
    pub send_session_affinity_headers: bool,
    pub session_affinity_format: String,
    pub supports_long_cache_retention: bool,
    pub prompt_cache_key_mode: Option<String>,
    pub vllm_priority: Option<Value>,
}

fn detect_compat(model: &Model) -> CompletionsCompat {
    let provider = model.provider.as_str();
    let base = model.base_url.as_str();
    let is_zai = provider == "zai"
        || provider == "zai-coding-cn"
        || base.contains("api.z.ai")
        || base.contains("open.bigmodel.cn");
    let is_together = provider == "together"
        || base.contains("api.together.ai")
        || base.contains("api.together.xyz");
    let is_moonshot =
        provider == "moonshotai" || provider == "moonshotai-cn" || base.contains("api.moonshot.");
    let is_openrouter = provider == "openrouter" || base.contains("openrouter.ai");
    let is_cf_workers = provider == "cloudflare-workers-ai" || base.contains("api.cloudflare.com");
    let is_cf_gateway =
        provider == "cloudflare-ai-gateway" || base.contains("gateway.ai.cloudflare.com");
    let is_nvidia = provider == "nvidia" || base.contains("integrate.api.nvidia.com");
    let is_ant_ling = provider == "ant-ling" || base.contains("api.ant-ling.com");
    let is_cerebras = provider == "cerebras" || base.contains("cerebras.ai");
    let is_deepseek = provider == "deepseek" || base.to_lowercase().contains("deepseek.com");
    let is_grok = provider == "xai" || base.contains("api.x.ai");
    let is_chutes = base.contains("chutes.ai");
    let is_opencode = provider == "opencode" || base.contains("opencode.ai");
    let is_non_standard = is_nvidia
        || is_cerebras
        || is_grok
        || is_together
        || is_chutes
        || is_deepseek
        || is_zai
        || is_moonshot
        || is_opencode
        || is_cf_workers
        || is_cf_gateway
        || is_ant_ling;
    let use_max_tokens = is_chutes
        || is_deepseek
        || is_moonshot
        || is_cf_gateway
        || is_together
        || is_nvidia
        || is_ant_ling
        || is_zai;
    let is_openai = provider == "openai" || base.contains("api.openai.com");
    let thinking_format = if is_deepseek || is_ant_ling {
        "deepseek"
    } else if is_zai {
        "zai"
    } else if is_together {
        "together"
    } else if is_openrouter {
        "openrouter"
    } else {
        "openai"
    };
    CompletionsCompat {
        supports_store: !is_non_standard,
        supports_developer_role: is_openai,
        supports_reasoning_effort: !is_grok
            && !is_zai
            && !is_moonshot
            && !is_together
            && !is_cf_gateway
            && !is_nvidia
            && !is_ant_ling,
        supports_usage_in_streaming: true,
        supports_finish_reason: true,
        max_tokens_field: if use_max_tokens {
            "max_tokens"
        } else {
            "max_completion_tokens"
        }
        .into(),
        requires_tool_result_name: false,
        requires_assistant_after_tool_result: false,
        requires_non_null_assistant_content: false,
        requires_tools_with_tool_history: false,
        requires_thinking_as_text: false,
        requires_reasoning_content_on_assistant_messages: is_deepseek,
        thinking_format: thinking_format.into(),
        open_router_routing: None,
        vercel_gateway_routing: None,
        chat_template_kwargs: Map::new(),
        chat_template_args: Map::new(),
        zai_tool_stream: false,
        supports_thinking_token_budget: false,
        thinking_token_budget_field: None,
        supports_strict_mode: false,
        cache_control_format: (provider == "openrouter" && model.id.starts_with("anthropic/"))
            .then(|| "anthropic".to_string()),
        send_session_affinity_headers: is_openrouter,
        session_affinity_format: if is_openrouter {
            "openrouter"
        } else {
            "openai"
        }
        .into(),
        supports_long_cache_retention: !(is_together
            || is_cf_workers
            || is_cf_gateway
            || is_nvidia
            || is_ant_ling),
        prompt_cache_key_mode: None,
        vllm_priority: None,
    }
}

/// Auto-detected compat settings overridden by explicit `model.compat` entries.
pub fn get_compat(model: &Model) -> CompletionsCompat {
    let mut c = detect_compat(model);
    let Some(Value::Object(o)) = &model.compat else {
        return c;
    };
    let b = |k: &str, d: &mut bool| {
        if let Some(v) = o.get(k).and_then(|v| v.as_bool()) {
            *d = v;
        }
    };
    let s = |k: &str| o.get(k).and_then(|v| v.as_str()).map(String::from);
    b("supportsStore", &mut c.supports_store);
    b("supportsDeveloperRole", &mut c.supports_developer_role);
    b("supportsReasoningEffort", &mut c.supports_reasoning_effort);
    b(
        "supportsUsageInStreaming",
        &mut c.supports_usage_in_streaming,
    );
    b("supportsFinishReason", &mut c.supports_finish_reason);
    b("requiresToolResultName", &mut c.requires_tool_result_name);
    b(
        "requiresAssistantAfterToolResult",
        &mut c.requires_assistant_after_tool_result,
    );
    b(
        "requiresNonNullAssistantContent",
        &mut c.requires_non_null_assistant_content,
    );
    b(
        "requiresToolsWithToolHistory",
        &mut c.requires_tools_with_tool_history,
    );
    b("requiresThinkingAsText", &mut c.requires_thinking_as_text);
    b(
        "requiresReasoningContentOnAssistantMessages",
        &mut c.requires_reasoning_content_on_assistant_messages,
    );
    b("zaiToolStream", &mut c.zai_tool_stream);
    b(
        "supportsThinkingTokenBudget",
        &mut c.supports_thinking_token_budget,
    );
    b("supportsStrictMode", &mut c.supports_strict_mode);
    b(
        "sendSessionAffinityHeaders",
        &mut c.send_session_affinity_headers,
    );
    b(
        "supportsLongCacheRetention",
        &mut c.supports_long_cache_retention,
    );
    if let Some(v) = s("maxTokensField") {
        c.max_tokens_field = v;
    }
    if let Some(v) = s("thinkingFormat") {
        c.thinking_format = if v == "ant-ling" {
            "deepseek".into()
        } else {
            v
        };
    }
    if let Some(v) = o.get("openRouterRouting") {
        c.open_router_routing = Some(v.clone());
    }
    if let Some(v) = o.get("vercelGatewayRouting") {
        c.vercel_gateway_routing = Some(v.clone());
    }
    if let Some(Value::Object(v)) = o.get("chatTemplateKwargs") {
        c.chat_template_kwargs = v.clone();
    }
    if let Some(Value::Object(v)) = o.get("chatTemplateArgs") {
        c.chat_template_args = v.clone();
    }
    if let Some(v) = s("thinkingTokenBudgetField") {
        c.thinking_token_budget_field = Some(v);
    }
    if let Some(v) = s("cacheControlFormat") {
        c.cache_control_format = Some(v);
    }
    if let Some(v) = s("sessionAffinityFormat") {
        c.session_affinity_format = v;
    }
    c.prompt_cache_key_mode = s("promptCacheKeyMode");
    c.vllm_priority = o.get("vllmPriority").cloned();
    c
}

// ---------------------------------------------------------------------------
// Reasoning replay data stored in thinkingSignature
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
enum ThinkingSignature {
    Field(String),
    Details(Vec<Value>),
    Opaque {
        field: Option<String>,
        opaque: String,
    },
}

fn is_reasoning_field(s: &str) -> bool {
    REASONING_FIELDS.contains(&s)
}

fn common_detail_fields_valid(d: &Map<String, Value>) -> bool {
    d.get("id").is_none_or(|v| v.is_null() || v.is_string())
        && d.get("format").is_none_or(|v| v.is_string())
        && d.get("index").is_none_or(|v| v.is_number())
}

fn is_reasoning_detail(d: &Value) -> bool {
    let Some(o) = d.as_object() else { return false };
    if !common_detail_fields_valid(o) {
        return false;
    }
    match o.get("type").and_then(|t| t.as_str()) {
        Some("reasoning.summary") => o.get("summary").is_some_and(|v| v.is_string()),
        Some("reasoning.encrypted") => o.get("data").is_some_and(|v| v.is_string()),
        Some("reasoning.text") => {
            o.get("text").is_some_and(|v| v.is_string())
                && o.get("signature")
                    .is_none_or(|v| v.is_null() || v.is_string())
        }
        _ => false,
    }
}

/// Validate a streamed `reasoning_details` delta (signature-only text deltas get `text: ""`).
fn parse_reasoning_detail(d: &Value) -> Option<Value> {
    if is_reasoning_detail(d) {
        return Some(d.clone());
    }
    let o = d.as_object()?;
    if common_detail_fields_valid(o)
        && o.get("type").and_then(|t| t.as_str()) == Some("reasoning.text")
        && o.get("text").is_none_or(|v| v.is_null())
        && o.get("signature")
            .and_then(|v| v.as_str())
            .is_some_and(|s| !s.is_empty())
    {
        let mut o = o.clone();
        o.insert("text".into(), json!(""));
        return Some(Value::Object(o));
    }
    None
}

/// Merge consecutive text / summary deltas of the same entry.
fn append_reasoning_detail(details: &mut Vec<Value>, detail: Value) {
    if let Some(last) = details.last_mut() {
        let idx_last = last.get("index").cloned();
        let idx_new = detail.get("index").cloned();
        let same_index = idx_new.is_none() || idx_last.is_none() || idx_new == idx_last;
        let t_last = last.get("type").and_then(|t| t.as_str()).map(String::from);
        let t_new = detail
            .get("type")
            .and_then(|t| t.as_str())
            .map(String::from);
        if same_index
            && t_last == t_new
            && matches!(
                t_new.as_deref(),
                Some("reasoning.text" | "reasoning.summary")
            )
        {
            let key = if t_new.as_deref() == Some("reasoning.text") {
                "text"
            } else {
                "summary"
            };
            let add = detail
                .get(key)
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let cur = last
                .get(key)
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            last[key] = json!(cur + &add);
            if key == "text" {
                let has_sig = last
                    .get("signature")
                    .and_then(|v| v.as_str())
                    .is_some_and(|s| !s.is_empty());
                if let Some(sig) = detail
                    .get("signature")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                {
                    if !has_sig {
                        last["signature"] = json!(sig);
                    }
                }
            }
            for k in ["id", "index"] {
                if last.get(k).is_none_or(|v| v.is_null()) {
                    if let Some(v) = detail.get(k) {
                        last[k] = v.clone();
                    }
                }
            }
            if last
                .get("format")
                .and_then(|v| v.as_str())
                .is_none_or(|s| s.is_empty())
            {
                if let Some(v) = detail.get("format") {
                    last["format"] = v.clone();
                }
            }
            return;
        }
    }
    details.push(detail);
}

fn decode_signature(sig: Option<&str>) -> Option<ThinkingSignature> {
    let sig = sig.filter(|s| !s.is_empty())?;
    if is_reasoning_field(sig) {
        return Some(ThinkingSignature::Field(sig.to_string()));
    }
    match sig.as_bytes()[0] {
        b'[' => {
            let v: Value = serde_json::from_str(sig).ok()?;
            let arr = v.as_array()?;
            if !arr.is_empty() && arr.iter().all(is_reasoning_detail) {
                Some(ThinkingSignature::Details(arr.clone()))
            } else {
                None
            }
        }
        b'{' => {
            let v: Value = serde_json::from_str(sig).ok()?;
            let o = v.as_object()?;
            let opaque = o
                .get("reasoning_opaque")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())?
                .to_string();
            match o.get("field") {
                None | Some(Value::Null) => Some(ThinkingSignature::Opaque {
                    field: None,
                    opaque,
                }),
                Some(Value::String(f)) if is_reasoning_field(f) => {
                    Some(ThinkingSignature::Opaque {
                        field: Some(f.clone()),
                        opaque,
                    })
                }
                _ => None,
            }
        }
        _ => None,
    }
}

fn encode_signature(sig: &ThinkingSignature) -> String {
    match sig {
        ThinkingSignature::Field(f) => f.clone(),
        ThinkingSignature::Details(d) => serde_json::to_string(d).unwrap_or_default(),
        ThinkingSignature::Opaque { field, opaque } => {
            let mut o = Map::new();
            if let Some(f) = field {
                o.insert("field".into(), json!(f));
            }
            o.insert("reasoning_opaque".into(), json!(opaque));
            Value::Object(o).to_string()
        }
    }
}

fn decode_legacy_tool_call_detail(sig: Option<&str>) -> Option<Value> {
    let sig = sig.filter(|s| s.starts_with('{'))?;
    let v: Value = serde_json::from_str(sig).ok()?;
    if is_reasoning_detail(&v)
        && v["type"] == "reasoning.encrypted"
        && v.get("id")
            .and_then(|i| i.as_str())
            .is_some_and(|s| !s.is_empty())
        && v.get("data")
            .and_then(|d| d.as_str())
            .is_some_and(|s| !s.is_empty())
    {
        Some(v)
    } else {
        None
    }
}

fn resolve_reasoning_replay(
    thinking: &[&ThinkingContent],
    tool_calls: &[&ToolCall],
) -> Option<ThinkingSignature> {
    let sigs: Vec<Option<ThinkingSignature>> = thinking
        .iter()
        .map(|b| decode_signature(b.thinking_signature.as_deref()))
        .collect();
    if let Some(d) = sigs
        .iter()
        .flatten()
        .find(|s| matches!(s, ThinkingSignature::Details(_)))
    {
        return Some(d.clone());
    }
    let legacy: Vec<Value> = tool_calls
        .iter()
        .filter_map(|tc| decode_legacy_tool_call_detail(tc.thought_signature.as_deref()))
        .collect();
    if !legacy.is_empty() {
        return Some(ThinkingSignature::Details(legacy));
    }
    if let Some(o) = sigs
        .iter()
        .rev()
        .flatten()
        .find(|s| matches!(s, ThinkingSignature::Opaque { .. }))
    {
        return Some(o.clone());
    }
    let first_with_text = thinking
        .iter()
        .position(|b| !b.thinking.trim().is_empty())?;
    match &sigs[first_with_text] {
        Some(f @ ThinkingSignature::Field(_)) => Some(f.clone()),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Request building
// ---------------------------------------------------------------------------

fn normalize_tool_call_id(model: &Model, id: &str) -> String {
    if let Some(sep) = id.find('|') {
        let call_id = sanitize_id(&id[..sep]);
        let item_id = sanitize_id(&id[sep + 1..]);
        let combined = if item_id.is_empty() {
            call_id.clone()
        } else {
            format!("{call_id}_{item_id}")
        };
        if combined.chars().count() <= 40 {
            return combined;
        }
        let hash = take_chars(&short_hash(id), 8);
        let prefix = take_chars(&call_id, 1usize.max(40 - hash.chars().count() - 1));
        return format!("{prefix}_{hash}");
    }
    if model.provider == "openai" && id.chars().count() > 40 {
        return take_chars(id, 40);
    }
    id.to_string()
}

fn has_tool_history(messages: &[Message]) -> bool {
    messages.iter().any(|m| match m {
        Message::ToolResult(_) => true,
        Message::Assistant(a) => a.content.iter().any(|c| matches!(c, Content::ToolCall(_))),
        _ => false,
    })
}

/// Convert the collapsed transcript to Chat Completions messages.
pub fn convert_messages(
    model: &Model,
    system_prompt: &str,
    messages: &[Message],
    compat: &CompletionsCompat,
) -> Vec<Value> {
    let normalize = |id: &str, _: &AssistantMessage| normalize_tool_call_id(model, id);
    let transformed = transform_messages(messages, model, Some(&normalize));
    let instruction_role = if model.reasoning && compat.supports_developer_role {
        "developer"
    } else {
        "system"
    };
    let mut params: Vec<Value> = vec![];
    if !system_prompt.is_empty() {
        params.push(json!({"role": instruction_role, "content": system_prompt}));
    }
    let mut last_role: Option<&'static str> = None;
    let mut i = 0;
    while i < transformed.len() {
        let msg = &transformed[i];
        if compat.requires_assistant_after_tool_result
            && last_role == Some("toolResult")
            && matches!(msg, Message::User(_))
        {
            params.push(
                json!({"role": "assistant", "content": "I have processed the tool results."}),
            );
        }
        match msg {
            Message::System(_) => {}
            Message::User(u) => {
                match &u.content {
                    MessageContent::Text(s) => params.push(json!({"role": "user", "content": s})),
                    MessageContent::Blocks(blocks) => {
                        let content: Vec<Value> = blocks
                        .iter()
                        .filter_map(|b| match b {
                            Content::Text(t) if !t.text.is_empty() => Some(json!({"type": "text", "text": t.text})),
                            Content::Image(img) => Some(json!({"type": "image_url", "image_url": {"url": data_url(img)}})),
                            _ => None,
                        })
                        .collect();
                        if content.is_empty() {
                            i += 1;
                            continue;
                        }
                        params.push(json!({"role": "user", "content": content}));
                    }
                }
            }
            Message::Assistant(a) => {
                let mut am = Map::new();
                am.insert("role".into(), json!("assistant"));
                let empty_content = compat.requires_assistant_after_tool_result
                    || compat.requires_non_null_assistant_content;
                am.insert(
                    "content".into(),
                    if empty_content {
                        json!("")
                    } else {
                        Value::Null
                    },
                );
                let text_parts: Vec<&str> = a
                    .content
                    .iter()
                    .filter_map(|c| c.as_text())
                    .filter(|t| !t.trim().is_empty())
                    .collect();
                let assistant_text: String = text_parts.concat();
                let thinking: Vec<&ThinkingContent> = a
                    .content
                    .iter()
                    .filter_map(|c| match c {
                        Content::Thinking(t) => Some(t),
                        _ => None,
                    })
                    .collect();
                let tool_calls: Vec<&ToolCall> = a
                    .content
                    .iter()
                    .filter_map(|c| match c {
                        Content::ToolCall(t) => Some(t),
                        _ => None,
                    })
                    .collect();
                let replay = resolve_reasoning_replay(&thinking, &tool_calls);
                let non_empty_thinking: Vec<&&ThinkingContent> = thinking
                    .iter()
                    .filter(|t| !t.thinking.trim().is_empty())
                    .collect();
                if !non_empty_thinking.is_empty() {
                    if compat.requires_thinking_as_text {
                        let thinking_text = non_empty_thinking
                            .iter()
                            .map(|t| t.thinking.as_str())
                            .collect::<Vec<_>>()
                            .join("\n\n");
                        let mut parts = vec![json!({"type": "text", "text": thinking_text})];
                        parts.extend(
                            text_parts
                                .iter()
                                .map(|t| json!({"type": "text", "text": t})),
                        );
                        am.insert("content".into(), Value::Array(parts));
                    } else {
                        if !assistant_text.is_empty() {
                            am.insert("content".into(), json!(assistant_text));
                        }
                        let field = match &replay {
                            Some(ThinkingSignature::Details(_)) => None,
                            Some(ThinkingSignature::Field(f)) => Some(f.clone()),
                            Some(ThinkingSignature::Opaque { field, .. }) => field.clone(),
                            None => None,
                        };
                        let field = match field {
                            Some(f) if model.provider == "opencode-go" && f == "reasoning" => {
                                Some("reasoning_content".to_string())
                            }
                            f => f,
                        };
                        if let Some(f) = field {
                            let joined = non_empty_thinking
                                .iter()
                                .map(|t| t.thinking.as_str())
                                .collect::<Vec<_>>()
                                .join("\n");
                            am.insert(f, json!(joined));
                        }
                    }
                } else if !assistant_text.is_empty() {
                    am.insert("content".into(), json!(assistant_text));
                }
                if !tool_calls.is_empty() {
                    let calls: Vec<Value> = tool_calls
                        .iter()
                        .map(|tc| {
                            json!({
                                "id": tc.id,
                                "type": "function",
                                "function": {"name": tc.name, "arguments": serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".into())},
                            })
                        })
                        .collect();
                    am.insert("tool_calls".into(), Value::Array(calls));
                }
                match &replay {
                    Some(ThinkingSignature::Details(d)) => {
                        am.insert("reasoning_details".into(), Value::Array(d.clone()));
                    }
                    Some(ThinkingSignature::Opaque { opaque, .. }) => {
                        am.insert("reasoning_opaque".into(), json!(opaque));
                    }
                    _ => {}
                }
                if compat.requires_reasoning_content_on_assistant_messages
                    && model.reasoning
                    && !am.contains_key("reasoning_content")
                {
                    am.insert("reasoning_content".into(), json!(""));
                }
                let has_content = match am.get("content") {
                    Some(Value::String(s)) => !s.is_empty(),
                    Some(Value::Array(a)) => !a.is_empty(),
                    _ => false,
                };
                if !has_content && !am.contains_key("tool_calls") {
                    i += 1;
                    continue;
                }
                params.push(Value::Object(am));
            }
            Message::ToolResult(_) => {
                let mut images: Vec<Value> = vec![];
                let mut j = i;
                while let Some(Message::ToolResult(r)) = transformed.get(j) {
                    let text = text_of(&r.content);
                    let has_images = r.content.iter().any(|c| matches!(c, Content::Image(_)));
                    let out = if !text.trim().is_empty() {
                        text
                    } else if has_images {
                        "(see attached image)".to_string()
                    } else {
                        "(no tool output)".to_string()
                    };
                    let mut tm =
                        json!({"role": "tool", "content": out, "tool_call_id": r.tool_call_id});
                    if compat.requires_tool_result_name && !r.tool_name.is_empty() {
                        tm["name"] = json!(r.tool_name);
                    }
                    params.push(tm);
                    if has_images && model.supports_images() {
                        for img in images_of(&r.content) {
                            images.push(
                                json!({"type": "image_url", "image_url": {"url": data_url(img)}}),
                            );
                        }
                    }
                    j += 1;
                }
                i = j;
                if !images.is_empty() {
                    if compat.requires_assistant_after_tool_result {
                        params.push(json!({"role": "assistant", "content": "I have processed the tool results."}));
                    }
                    let mut content = vec![
                        json!({"type": "text", "text": "Attached image(s) from tool result:"}),
                    ];
                    content.extend(images);
                    params.push(json!({"role": "user", "content": content}));
                    last_role = Some("user");
                } else {
                    last_role = Some("toolResult");
                }
                continue;
            }
        }
        last_role = Some(match msg {
            Message::User(_) => "user",
            Message::Assistant(_) => "assistant",
            Message::System(_) => "system",
            Message::ToolResult(_) => "toolResult",
        });
        i += 1;
    }
    params
}

fn convert_tools(tools: &[Tool], compat: &CompletionsCompat) -> Vec<Value> {
    tools
        .iter()
        .map(|t| {
            let mut f =
                json!({"name": t.name, "description": t.description, "parameters": t.parameters});
            if compat.supports_strict_mode {
                f["strict"] = json!(false);
            }
            json!({"type": "function", "function": f})
        })
        .collect()
}

fn add_cache_control_to_text_content(msg: &mut Value, cc: &Value) -> bool {
    match msg.get_mut("content") {
        Some(Value::String(s)) => {
            if s.is_empty() {
                return false;
            }
            let text = std::mem::take(s);
            msg["content"] = json!([{"type": "text", "text": text, "cache_control": cc}]);
            true
        }
        Some(Value::Array(parts)) => {
            for p in parts.iter_mut().rev() {
                if p["type"] == "text" {
                    p["cache_control"] = cc.clone();
                    return true;
                }
            }
            false
        }
        _ => false,
    }
}

fn apply_anthropic_cache_control(
    messages: &mut [Value],
    tools: Option<&mut Vec<Value>>,
    cc: &Value,
) {
    if let Some(m) = messages
        .iter_mut()
        .find(|m| m["role"] == "system" || m["role"] == "developer")
    {
        add_cache_control_to_text_content(m, cc);
    }
    if let Some(tools) = tools {
        if let Some(last) = tools.last_mut() {
            last["cache_control"] = cc.clone();
        }
    }
    for m in messages.iter_mut().rev() {
        if matches!(m["role"].as_str(), Some("user" | "assistant" | "tool"))
            && add_cache_control_to_text_content(m, cc)
        {
            return;
        }
    }
}

fn resolve_chat_template_value(
    model: &Model,
    effort: Option<ThinkingLevel>,
    v: &Value,
    budget: Option<u64>,
) -> Option<Value> {
    let Value::Object(o) = v else {
        return Some(v.clone());
    };
    if effort.is_none() && o.get("omitWhenOff").and_then(|b| b.as_bool()) == Some(true) {
        return None;
    }
    match o.get("$var").and_then(|v| v.as_str()) {
        Some("thinking.enabled") => return Some(json!(effort.is_some())),
        Some("thinking.budget") => return budget.map(|b| json!(b)),
        _ => {}
    }
    let key = effort.map(|e| e.as_str()).unwrap_or("off");
    match level_map_entry(model, key) {
        None => effort.map(|e| json!(e.as_str())),
        Some(Some(s)) => Some(json!(s)),
        Some(None) => None,
    }
}

fn build_chat_template_values(
    model: &Model,
    effort: Option<ThinkingLevel>,
    values: &Map<String, Value>,
    budget: Option<u64>,
) -> Option<Value> {
    let mut out = Map::new();
    for (k, v) in values {
        if let Some(r) = resolve_chat_template_value(model, effort, v, budget) {
            out.insert(k.clone(), r);
        }
    }
    (!out.is_empty()).then_some(Value::Object(out))
}

/// A fully built request.
#[derive(Clone)]
pub struct CompletionsRequest {
    pub url: String,
    pub headers: Vec<(String, String)>,
    pub body: Value,
}

/// Build the request for a model, transcript and options (no network).
pub fn build_request(
    model: &Model,
    context: &Context,
    options: &StreamOptions,
) -> Result<CompletionsRequest, String> {
    let key = api_key(options);
    let header_auth = has_header(model, options, "authorization")
        || has_header(model, options, "cf-aig-authorization");
    if key.is_none() && !header_auth {
        return Err(no_api_key_error(model));
    }
    let compat = get_compat(model);
    let collapsed = collapse(context);
    let effort = clamped_reasoning(model, options);
    let max_tokens = base_max_tokens(model, context, options);
    let retention = options.cache_retention;

    let mut messages = convert_messages(
        model,
        &collapsed.system_prompt,
        &collapsed.messages,
        &compat,
    );
    let mut body = Map::new();
    body.insert("model".into(), json!(model.id));

    let mode = compat.prompt_cache_key_mode.as_deref().unwrap_or("auto");
    let supports_prompt_cache_key = mode == "enabled"
        || (mode == "auto"
            && (model.base_url.contains("api.openai.com")
                || (retention == CacheRetention::Long && compat.supports_long_cache_retention)));
    body.insert("stream".into(), json!(true));
    if retention != CacheRetention::None && supports_prompt_cache_key {
        if let Some(sid) = &options.session_id {
            body.insert("prompt_cache_key".into(), json!(take_chars(sid, 64)));
        }
    }
    if retention == CacheRetention::Long && compat.supports_long_cache_retention {
        body.insert("prompt_cache_retention".into(), json!("24h"));
    }
    if compat.supports_usage_in_streaming {
        body.insert("stream_options".into(), json!({"include_usage": true}));
    }
    if compat.supports_store {
        body.insert("store".into(), json!(false));
    }
    if max_tokens > 0 {
        let field = if compat.max_tokens_field == "max_tokens" {
            "max_tokens"
        } else {
            "max_completion_tokens"
        };
        body.insert(field.into(), json!(max_tokens));
    }
    if let Some(t) = options.temperature {
        body.insert("temperature".into(), json!(t));
    }
    let mut tools: Option<Vec<Value>> = None;
    if !collapsed.tools.is_empty() {
        tools = Some(convert_tools(&collapsed.tools, &compat));
        if compat.zai_tool_stream {
            body.insert("tool_stream".into(), json!(true));
        }
    } else if compat.requires_tools_with_tool_history && has_tool_history(&collapsed.messages) {
        tools = Some(vec![]);
    }
    if compat.cache_control_format.as_deref() == Some("anthropic")
        && retention != CacheRetention::None
    {
        let cc = if retention == CacheRetention::Long && compat.supports_long_cache_retention {
            json!({"type": "ephemeral", "ttl": "1h"})
        } else {
            json!({"type": "ephemeral"})
        };
        apply_anthropic_cache_control(&mut messages, tools.as_mut(), &cc);
    }
    body.insert("messages".into(), Value::Array(messages));
    if let Some(t) = tools {
        body.insert("tools".into(), Value::Array(t));
    }
    if options.tool_choice == ToolChoice::None {
        body.insert("tool_choice".into(), json!("none"));
    }
    if let Some(p) = &compat.vllm_priority {
        body.insert("priority".into(), p.clone());
    }

    let budget_field = compat.thinking_token_budget_field.clone().or_else(|| {
        compat
            .supports_thinking_token_budget
            .then(|| "thinking_token_budget".to_string())
    });
    let thinking_budget = match effort {
        Some(level) if model.reasoning => {
            let b = clamp_thinking_budget_to_answer_room(
                thinking_budget_for_level(level, options.thinking_budgets.as_ref()),
                max_tokens,
            );
            (b > 0).then_some(b)
        }
        _ => None,
    };
    let mapped = |level: ThinkingLevel| mapped_level_or_self(model, level);
    let off_entry = level_map_entry(model, "off");
    if model.reasoning {
        match compat.thinking_format.as_str() {
            "zai" => {
                body.insert(
                    "thinking".into(),
                    if effort.is_some() {
                        json!({"type": "enabled", "clear_thinking": false})
                    } else {
                        json!({"type": "disabled"})
                    },
                );
                if let (Some(e), true) = (effort, compat.supports_reasoning_effort) {
                    match level_map_entry(model, e.as_str()) {
                        None => {
                            body.insert("reasoning_effort".into(), json!(e.as_str()));
                        }
                        Some(Some(v)) => {
                            body.insert("reasoning_effort".into(), json!(v));
                        }
                        Some(None) => {}
                    }
                }
            }
            "qwen" => {
                body.insert("enable_thinking".into(), json!(effort.is_some()));
                if let (Some(e), true) = (effort, compat.supports_reasoning_effort) {
                    body.insert("reasoning_effort".into(), json!(mapped(e)));
                }
            }
            "qwen-chat-template" => {
                body.insert(
                    "chat_template_kwargs".into(),
                    json!({"enable_thinking": effort.is_some(), "preserve_thinking": true}),
                );
            }
            "chat-template" => {
                if let Some(v) = build_chat_template_values(
                    model,
                    effort,
                    &compat.chat_template_kwargs,
                    thinking_budget,
                ) {
                    body.insert("chat_template_kwargs".into(), v);
                }
            }
            "baseten" => {
                if let Some(v) = build_chat_template_values(
                    model,
                    effort,
                    &compat.chat_template_args,
                    thinking_budget,
                ) {
                    body.insert("chat_template_args".into(), v);
                }
                if compat.supports_reasoning_effort {
                    let entry = level_map_entry(model, effort.map(|e| e.as_str()).unwrap_or("off"));
                    let value = match entry {
                        None => effort.map(|e| e.as_str().to_string()),
                        Some(Some(v)) => Some(v.to_string()),
                        Some(None) => None,
                    };
                    if let Some(v) = value {
                        body.insert("reasoning_effort".into(), json!(v));
                    }
                }
            }
            "deepseek" => {
                if effort.is_some() {
                    body.insert("thinking".into(), json!({"type": "enabled"}));
                } else if !matches!(off_entry, Some(None)) {
                    body.insert("thinking".into(), json!({"type": "disabled"}));
                }
                if let (Some(e), true) = (effort, compat.supports_reasoning_effort) {
                    body.insert("reasoning_effort".into(), json!(mapped(e)));
                }
            }
            "openrouter" => {
                if let Some(e) = effort {
                    body.insert("reasoning".into(), json!({"effort": mapped(e)}));
                } else if !matches!(off_entry, Some(None)) {
                    let off = match off_entry {
                        Some(Some(v)) => v.to_string(),
                        _ => "none".to_string(),
                    };
                    body.insert("reasoning".into(), json!({"effort": off}));
                }
            }
            "together" => {
                body.insert("reasoning".into(), json!({"enabled": effort.is_some()}));
                if let (Some(e), true) = (effort, compat.supports_reasoning_effort) {
                    body.insert("reasoning_effort".into(), json!(mapped(e)));
                }
            }
            "string-thinking" => {
                if let Some(e) = effort {
                    body.insert("thinking".into(), json!(mapped(e)));
                } else if !matches!(off_entry, Some(None)) {
                    let off = match off_entry {
                        Some(Some(v)) => v.to_string(),
                        _ => "none".to_string(),
                    };
                    body.insert("thinking".into(), json!(off));
                }
            }
            _ => {
                if compat.supports_reasoning_effort {
                    if let Some(e) = effort {
                        body.insert("reasoning_effort".into(), json!(mapped(e)));
                    } else if let Some(Some(off)) = off_entry {
                        body.insert("reasoning_effort".into(), json!(off));
                    }
                }
            }
        }
    }
    if let (Some(field), Some(b)) = (&budget_field, thinking_budget) {
        body.insert(field.clone(), json!(b));
    }
    if let Some(r) = &compat.open_router_routing {
        body.insert("provider".into(), r.clone());
    }
    if let Some(Value::Object(r)) = &compat.vercel_gateway_routing {
        let mut gw = Map::new();
        for k in ["only", "order"] {
            if let Some(v) = r.get(k) {
                gw.insert(k.into(), v.clone());
            }
        }
        if !gw.is_empty() {
            body.insert("providerOptions".into(), json!({"gateway": gw}));
        }
    }
    let mut body = Value::Object(body);
    if let Some(sp) = &options.sampling_params {
        merge_object(&mut body, sp);
    }

    // Headers.
    let mut headers: Vec<(String, String)> = vec![];
    if let Some(k) = &key {
        headers.push(("authorization".into(), format!("Bearer {k}")));
    }
    if model.provider == "github-copilot" {
        headers.extend(copilot_headers(&collapsed.messages));
    }
    if retention != CacheRetention::None && compat.send_session_affinity_headers {
        if let Some(sid) = &options.session_id {
            if compat.session_affinity_format == "openrouter" {
                headers.push(("x-session-id".into(), sid.clone()));
            } else {
                if compat.session_affinity_format == "openai" {
                    headers.push(("session_id".into(), sid.clone()));
                }
                headers.push(("x-client-request-id".into(), sid.clone()));
                headers.push(("x-session-affinity".into(), sid.clone()));
            }
        }
    }
    Ok(CompletionsRequest {
        url: format!("{}/chat/completions", base_url(model, DEFAULT_BASE_URL)),
        headers,
        body,
    })
}

// ---------------------------------------------------------------------------
// Streaming
// ---------------------------------------------------------------------------

fn parse_usage(raw: &Value, model: &Model) -> Usage {
    let g = |p: &str| raw.pointer(p).and_then(|v| v.as_u64());
    let prompt = g("/prompt_tokens").unwrap_or(0);
    let cache_read = g("/prompt_tokens_details/cached_tokens")
        .or_else(|| g("/prompt_cache_hit_tokens"))
        .or_else(|| g("/cached_tokens"))
        .unwrap_or(0);
    let cache_write = g("/prompt_tokens_details/cache_write_tokens").unwrap_or(0);
    let input = prompt
        .saturating_sub(cache_read)
        .saturating_sub(cache_write);
    let output = g("/completion_tokens").unwrap_or(0);
    let reasoning = g("/completion_tokens_details/reasoning_tokens")
        .filter(|v| *v > 0)
        .or_else(|| g("/reasoning_tokens"))
        .unwrap_or(0);
    let mut u = Usage {
        input,
        output,
        cache_read,
        cache_write,
        reasoning: Some(reasoning),
        total_tokens: input
            .saturating_add(output)
            .saturating_add(cache_read)
            .saturating_add(cache_write),
        cost: Default::default(),
    };
    calculate_cost(model, &mut u);
    u
}

fn map_finish_reason(reason: &str) -> Result<StopReason, String> {
    match reason {
        "stop" | "end" => Ok(StopReason::Stop),
        "length" => Ok(StopReason::Length),
        "function_call" | "tool_calls" => Ok(StopReason::ToolUse),
        other => Err(format!("Provider finish_reason: {}", public_reason(other))),
    }
}

/// Per-tool-call stream state.
struct ToolSlot {
    content_index: usize,
    json: String,
}

struct StreamState<'a> {
    model: &'a Model,
    has_finish: bool,
    stop: Option<Result<StopReason, String>>,
    replay_bytes: usize,
    reasoning_details: Option<Vec<Value>>,
    reasoning_field: Option<String>,
    reasoning_opaque: Option<String>,
    thinking_created: bool,
    tools_by_index: HashMap<i64, usize>,
    tools_by_id: HashMap<String, usize>,
    slots: Vec<ToolSlot>,
}

impl StreamState<'_> {
    fn ensure_thinking(&mut self, w: &mut StreamWriter, signature: &str) {
        if !self.thinking_created {
            self.thinking_created = true;
            w.thinking_start();
            w.set_thinking_signature(signature.to_string(), false);
        }
    }

    /// Replay data for thinking blocks (reasoning_details / opaque), if any.
    fn replay_signature(&self) -> Option<String> {
        if let Some(d) = &self.reasoning_details {
            return Some(encode_signature(&ThinkingSignature::Details(d.clone())));
        }
        self.reasoning_opaque.as_ref().map(|o| {
            encode_signature(&ThinkingSignature::Opaque {
                field: self.reasoning_field.clone(),
                opaque: o.clone(),
            })
        })
    }

    fn apply_replay(&mut self, w: &mut StreamWriter) {
        w.release_cache(&mut self.replay_bytes);
        if let Some(sig) = self.replay_signature() {
            for index in 0..w.partial.content.len() {
                if matches!(w.partial.content[index], Content::Thinking(_)) {
                    w.signature_at(index, sig.len(), || sig.clone());
                    if w.is_finished() {
                        break;
                    }
                }
            }
        }
    }

    fn handle_tool_call(&mut self, w: &mut StreamWriter, tc: &Value) {
        let index = tc.get("index").and_then(|v| v.as_i64());
        let id = tc
            .get("id")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty());
        let name = tc
            .pointer("/function/name")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty());
        let args = tc
            .pointer("/function/arguments")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let mut slot = index.and_then(|i| self.tools_by_index.get(&i).copied());
        if slot.is_none() {
            slot = id.and_then(|i| self.tools_by_id.get(i).copied());
        }
        let slot = match slot {
            Some(s) => s,
            None => {
                w.toolcall_start(id.unwrap_or(""), name.unwrap_or(""));
                let Some(content_index) = w.open_index() else {
                    return;
                };
                self.slots.push(ToolSlot {
                    content_index,
                    json: String::new(),
                });
                self.slots.len() - 1
            }
        };
        if let Some(i) = index {
            self.tools_by_index.entry(i).or_insert(slot);
        }
        if let Some(id) = id {
            self.tools_by_id.insert(id.to_string(), slot);
        }
        let content_index = self.slots[slot].content_index;
        w.tool_identity(content_index, id, name, None);
        w.tool_slot(content_index, &mut self.slots[slot].json, args, false);
    }

    fn handle_chunk(&mut self, w: &mut StreamWriter, chunk: &Value) -> Result<(), String> {
        if !chunk["error"].is_null() {
            return Err(crate::provider::remote_json_error(chunk).into());
        }
        if w.partial.response_id.is_none() {
            if let Some(id) = chunk
                .get("id")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
            {
                w.partial.response_id = Some(id.to_string());
            }
        }
        if let Some(m) = chunk.get("model").and_then(|v| v.as_str()) {
            if !m.is_empty() && m != self.model.id && w.partial.response_model.is_none() {
                w.partial.response_model = Some(m.to_string());
            }
        }
        if let Some(u) = chunk.get("usage").filter(|u| u.is_object()) {
            w.partial.usage = parse_usage(u, self.model);
        }
        let Some(choice) = chunk
            .get("choices")
            .and_then(|c| c.as_array())
            .and_then(|c| c.first())
        else {
            return Ok(());
        };
        if chunk.get("usage").is_none_or(|u| u.is_null()) {
            if let Some(u) = choice.get("usage").filter(|u| u.is_object()) {
                w.partial.usage = parse_usage(u, self.model);
            }
        }
        if let Some(reason) = choice.get("finish_reason").and_then(|v| v.as_str()) {
            w.partial.raw_stop_reason = Some(public_reason(reason).to_owned());
            self.stop = Some(map_finish_reason(reason));
            self.has_finish = true;
        }
        let Some(delta) = choice.get("delta").filter(|d| d.is_object()) else {
            return Ok(());
        };

        // Reasoning first: proxies may aggregate reasoning and answer into one delta.
        let found = REASONING_FIELDS
            .iter()
            .find(|f| {
                delta
                    .get(**f)
                    .and_then(|v| v.as_str())
                    .is_some_and(|s| !s.is_empty())
            })
            .copied();
        if let Some(field) = found {
            let text = delta[field].as_str().unwrap_or("");
            let sig = if self.model.provider == "opencode-go" && field == "reasoning" {
                "reasoning_content"
            } else {
                field
            };
            self.reasoning_field = Some(sig.to_string());
            if !self.thinking_created {
                self.ensure_thinking(w, sig);
            }
            w.thinking_delta(text);
        }
        if let Some(op) = delta
            .get("reasoning_opaque")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
        {
            self.ensure_thinking(w, "");
            let growth = op
                .len()
                .saturating_sub(self.reasoning_opaque.as_ref().map_or(0, String::len));
            if !w.reserve_cache(growth, &mut self.replay_bytes) {
                return Ok(());
            }
            self.reasoning_opaque = Some(op.to_string());
        }
        if let Some(details) = delta.get("reasoning_details").and_then(|v| v.as_array()) {
            for raw in details {
                if let Some(d) = parse_reasoning_detail(raw) {
                    self.ensure_thinking(w, "");
                    if !w.reserve_cache(crate::stream::json_bytes(&d), &mut self.replay_bytes) {
                        return Ok(());
                    }
                    append_reasoning_detail(self.reasoning_details.get_or_insert_with(Vec::new), d);
                }
            }
        }
        if let Some(text) = delta
            .get("content")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
        {
            w.text_delta(text);
        }
        if let Some(calls) = delta.get("tool_calls").and_then(|v| v.as_array()) {
            for tc in calls {
                self.handle_tool_call(w, tc);
                if w.is_finished() {
                    break;
                }
            }
        }
        Ok(())
    }

    /// Re-parse tool calls whose deltas arrived after they were closed.
    fn finalize_closed_tool_calls(&self, w: &mut StreamWriter) {
        for slot in &self.slots {
            if w.open_index() == Some(slot.content_index) {
                continue;
            }
            w.finalize_tool_slot(slot.content_index, &slot.json, true);
        }
    }
}

async fn run(
    model: &Model,
    req: CompletionsRequest,
    options: &StreamOptions,
    w: &mut StreamWriter,
) -> Result<StopReason, String> {
    let compat = get_compat(model);
    let body = finalize_payload(req.body.clone(), options);
    let mut state = StreamState {
        model,
        has_finish: false,
        stop: None,
        replay_bytes: 0,
        reasoning_details: None,
        reasoning_field: None,
        reasoning_opaque: None,
        thinking_created: false,
        tools_by_index: HashMap::new(),
        tools_by_id: HashMap::new(),
        slots: vec![],
    };
    let mut started = false;
    let result = post_and_stream_sse(&req.url, req.headers.clone(), &body, model, options, |ev| {
        if !started {
            started = true;
            w.start();
        }
        let data = ev.data.trim();
        if data.is_empty() {
            return Ok(Flow::Continue);
        }
        if data == "[DONE]" {
            return Ok(Flow::Stop);
        }
        let chunk: Value =
            serde_json::from_str(data).map_err(|_| "Could not parse stream chunk")?;
        if ev.event.as_deref() == Some("error") {
            return Err(crate::provider::remote_json_error(&chunk).into());
        }
        state.handle_chunk(w, &chunk)?;
        Ok(Flow::Continue)
    })
    .await;
    if !w.is_finished() {
        state.apply_replay(w);
    }
    result?;
    state.finalize_closed_tool_calls(w);
    if !state.has_finish && !compat.supports_finish_reason {
        let has_tools = w
            .partial
            .content
            .iter()
            .any(|c| matches!(c, Content::ToolCall(_)));
        return Ok(if has_tools {
            StopReason::ToolUse
        } else {
            StopReason::Stop
        });
    }
    match state.stop {
        Some(Err(e)) => Err(e),
        Some(Ok(r)) => Ok(r),
        None => Err("Stream ended without finish_reason".into()),
    }
}

/// The `openai-completions` provider.
#[derive(Debug, Clone, Default)]
pub struct OpenAICompletionsProvider;

impl OpenAICompletionsProvider {
    pub fn new() -> Self {
        OpenAICompletionsProvider
    }
}

impl ApiProvider for OpenAICompletionsProvider {
    fn api(&self) -> &str {
        OPENAI_COMPLETIONS_API
    }

    fn stream(&self, model: &Model, context: &Context, options: &StreamOptions) -> AssistantStream {
        let req = match build_request(model, context, options) {
            Ok(r) => r,
            Err(e) => return AssistantStream::error(model, e),
        };
        let (mut w, stream, options) = AssistantStream::channel_for(model, options);
        w.partial.stop_reason = StopReason::Pending;
        let model = model.clone();
        tokio::spawn(async move {
            let result = run(&model, req, &options, &mut w).await;
            finish(&mut w, &options.cancel, result);
        });
        stream
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::providers::test_server::*;
    use crate::transcript::normalize_context;

    #[test]
    fn batch_51_completions_extreme_usage() {
        let u = parse_usage(
            &json!({"prompt_tokens":u64::MAX,"completion_tokens":2}),
            &model(),
        );
        assert_eq!(u.total_tokens, u64::MAX);
    }

    fn model() -> Model {
        let mut m = Model::new(
            "gpt-5-mini",
            OPENAI_COMPLETIONS_API,
            "openai",
            "https://api.openai.com/v1",
        );
        m.reasoning = true;
        m.input = vec!["text".into(), "image".into()];
        m.cost.input = 0.25;
        m.cost.output = 2.0;
        m.cost.cache_read = 0.025;
        m.max_tokens = 32000;
        m
    }

    fn opts() -> StreamOptions {
        StreamOptions {
            api_key: Some("sk-test".into()),
            ..Default::default()
        }
    }

    fn tool() -> Tool {
        Tool {
            constrained_sampling: None,
            name: "read".into(),
            description: "Read a file".into(),
            parameters: json!({"type":"object","properties":{"path":{"type":"string"}}}),
        }
    }

    #[test]
    fn request_body_conversion() {
        let m = model();
        let prev = AssistantMessage {
            content: vec![
                Content::Thinking(ThinkingContent {
                    thinking: "think".into(),
                    thinking_signature: Some("reasoning_content".into()),
                    redacted: None,
                }),
                Content::text("calling"),
                Content::ToolCall(ToolCall {
                    id: "call_1|fc_abc".into(),
                    name: "read".into(),
                    arguments: json!({"path":"a"}),
                    thought_signature: None,
                    namespace: None,
                    arguments_error: None,
                }),
            ],
            api: "openai-responses".into(),
            provider: "openai".into(),
            model: "gpt-5".into(),
            stop_reason: StopReason::ToolUse,
            ..Default::default()
        };
        let ctx = normalize_context(
            "Be brief.",
            &[tool()],
            vec![
                Message::User(UserMessage::with_images(
                    "see",
                    vec![ImageContent {
                        data: "AAA".into(),
                        mime_type: "image/png".into(),
                    }],
                )),
                Message::Assistant(prev),
                Message::ToolResult(ToolResultMessage {
                    tool_call_id: "call_1|fc_abc".into(),
                    tool_name: "read".into(),
                    content: vec![
                        Content::text("contents"),
                        Content::image("BBB", "image/jpeg"),
                    ],
                    details: None,
                    is_error: false,
                    timestamp: 1,
                    duration_ms: None,
                }),
            ],
        );
        let mut o = opts();
        o.reasoning = Some(ThinkingLevel::High);
        o.max_tokens = Some(1000);
        o.session_id = Some("sess-1".into());
        let mut sp = Map::new();
        sp.insert("top_p".into(), json!(0.9));
        o.sampling_params = Some(sp);
        let req = build_request(&m, &ctx, &o).unwrap();
        let b = &req.body;
        assert_eq!(req.url, "https://api.openai.com/v1/chat/completions");
        assert_eq!(b["stream"], true);
        assert_eq!(b["stream_options"], json!({"include_usage": true}));
        assert_eq!(b["store"], false);
        assert_eq!(b["max_completion_tokens"], 1000);
        assert_eq!(b["reasoning_effort"], "high");
        assert_eq!(b["prompt_cache_key"], "sess-1");
        assert_eq!(b["top_p"], 0.9);
        assert_eq!(
            b["tools"][0],
            json!({"type":"function","function":{"name":"read","description":"Read a file","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}})
        );
        let msgs = b["messages"].as_array().unwrap();
        assert_eq!(msgs[0], json!({"role":"developer","content":"Be brief."}));
        assert_eq!(
            msgs[1]["content"][1],
            json!({"type":"image_url","image_url":{"url":"data:image/png;base64,AAA"}})
        );
        // Foreign thinking dropped, pipe id normalized.
        assert_eq!(msgs[2]["content"], "calling");
        assert!(msgs[2].get("reasoning_content").is_none());
        assert_eq!(msgs[2]["tool_calls"][0]["id"], "call_1_fc_abc");
        assert_eq!(
            msgs[2]["tool_calls"][0]["function"]["arguments"],
            "{\"path\":\"a\"}"
        );
        assert_eq!(
            msgs[3],
            json!({"role":"tool","content":"contents","tool_call_id":"call_1_fc_abc"})
        );
        assert_eq!(msgs[4]["role"], "user");
        assert_eq!(
            msgs[4]["content"][1]["image_url"]["url"],
            "data:image/jpeg;base64,BBB"
        );
        let h: HashMap<_, _> = req.headers.iter().cloned().collect();
        assert_eq!(h["authorization"], "Bearer sk-test");
    }

    #[test]
    fn compat_flags() {
        // DeepSeek: max_tokens field, deepseek thinking format, reasoning_content replay.
        let mut m = Model::new(
            "deepseek-chat",
            OPENAI_COMPLETIONS_API,
            "deepseek",
            "https://api.deepseek.com",
        );
        m.reasoning = true;
        let same = AssistantMessage {
            content: vec![
                Content::Thinking(ThinkingContent {
                    thinking: "hmm".into(),
                    thinking_signature: Some("reasoning_content".into()),
                    redacted: None,
                }),
                Content::text("answer"),
            ],
            api: m.api.clone(),
            provider: m.provider.clone(),
            model: m.id.clone(),
            ..Default::default()
        };
        let ctx = normalize_context(
            "sys",
            &[],
            vec![
                Message::User(UserMessage::new("q")),
                Message::Assistant(same),
                Message::User(UserMessage::new("q2")),
            ],
        );
        let req = build_request(&m, &ctx, &opts()).unwrap();
        let b = &req.body;
        assert!(b.get("max_tokens").is_some());
        assert!(b.get("store").is_none());
        assert_eq!(b["thinking"], json!({"type":"disabled"}));
        assert_eq!(b["messages"][0]["role"], "system");
        assert_eq!(b["messages"][2]["reasoning_content"], "hmm");
        assert_eq!(b["messages"][2]["content"], "answer");

        // qwen thinking + explicit compat override.
        let mut q = Model::new(
            "qwen3",
            OPENAI_COMPLETIONS_API,
            "custom",
            "http://localhost:8080/v1",
        );
        q.reasoning = true;
        q.compat = Some(
            json!({"thinkingFormat":"qwen","supportsStrictMode":true,"maxTokensField":"max_tokens","thinkingTokenBudgetField":"thinking_budget"}),
        );
        let mut o = opts();
        o.reasoning = Some(ThinkingLevel::Low);
        let ctx = normalize_context("", &[tool()], vec![Message::User(UserMessage::new("q"))]);
        let req = build_request(&q, &ctx, &o).unwrap();
        assert_eq!(req.body["enable_thinking"], true);
        assert_eq!(req.body["reasoning_effort"], "low");
        assert_eq!(req.body["thinking_budget"], 2048);
        assert_eq!(req.body["tools"][0]["function"]["strict"], false);

        // OpenRouter anthropic models get cache_control markers.
        let r = Model::new(
            "anthropic/claude-sonnet-4.5",
            OPENAI_COMPLETIONS_API,
            "openrouter",
            "https://openrouter.ai/api/v1",
        );
        let ctx = normalize_context("sys", &[tool()], vec![Message::User(UserMessage::new("q"))]);
        let mut o = opts();
        o.session_id = Some("s".into());
        let req = build_request(&r, &ctx, &o).unwrap();
        assert_eq!(
            req.body["messages"][0]["content"][0]["cache_control"],
            json!({"type":"ephemeral"})
        );
        assert_eq!(
            req.body["messages"][1]["content"][0]["cache_control"],
            json!({"type":"ephemeral"})
        );
        assert_eq!(
            req.body["tools"][0]["cache_control"],
            json!({"type":"ephemeral"})
        );
        let h: HashMap<_, _> = req.headers.iter().cloned().collect();
        assert_eq!(h["x-session-id"], "s");
    }

    #[test]
    fn missing_key() {
        let ctx = normalize_context("", &[], vec![Message::User(UserMessage::new("q"))]);
        let result = build_request(&model(), &ctx, &StreamOptions::default());
        assert_eq!(
            result.err().as_deref(),
            Some("No API key for provider: openai")
        );
    }

    fn chunk(delta: Value, finish: Value) -> Value {
        json!({"id":"chatcmpl-123","object":"chat.completion.chunk","created":1,"model":"gpt-5-mini-2025-08-07","choices":[{"index":0,"delta":delta,"finish_reason":finish}]})
    }

    #[tokio::test]
    async fn streams_recorded_response() {
        let mut body = sse_body(&[
            (
                "",
                chunk(
                    json!({"role":"assistant","content":null,"reasoning_content":"Need "}),
                    Value::Null,
                ),
            ),
            (
                "",
                chunk(json!({"reasoning_content":"to read."}), Value::Null),
            ),
            ("", chunk(json!({"content":"Let me "}), Value::Null)),
            ("", chunk(json!({"content":"check."}), Value::Null)),
            (
                "",
                chunk(
                    json!({"tool_calls":[{"index":0,"id":"call_A","type":"function","function":{"name":"read","arguments":""}}]}),
                    Value::Null,
                ),
            ),
            (
                "",
                chunk(
                    json!({"tool_calls":[{"index":0,"function":{"arguments":"{\"path\":"}}]}),
                    Value::Null,
                ),
            ),
            (
                "",
                chunk(
                    json!({"tool_calls":[{"index":0,"function":{"arguments":"\"a.txt\"}"}}]}),
                    Value::Null,
                ),
            ),
            (
                "",
                chunk(
                    json!({"tool_calls":[{"index":1,"id":"call_B","type":"function","function":{"name":"read","arguments":"{\"path\":\"b.txt\"}"}}]}),
                    Value::Null,
                ),
            ),
            ("", chunk(json!({}), json!("tool_calls"))),
            (
                "",
                json!({"id":"chatcmpl-123","object":"chat.completion.chunk","model":"gpt-5-mini-2025-08-07","choices":[],"usage":{"prompt_tokens":1200,"completion_tokens":300,"total_tokens":1500,"prompt_tokens_details":{"cached_tokens":1000},"completion_tokens_details":{"reasoning_tokens":100}}}),
            ),
        ]);
        body.push_str("data: [DONE]\n\n");
        let server = serve(Canned::sse(body)).await;
        let mut m = model();
        m.base_url = server.base_url.clone();
        let ctx = normalize_context(
            "sys",
            &[tool()],
            vec![Message::User(UserMessage::new("read a and b"))],
        );
        let (types, msg) = collect(OpenAICompletionsProvider.stream(&m, &ctx, &opts())).await;
        assert_eq!(
            types,
            vec![
                "start",
                "thinking_start",
                "thinking_delta",
                "thinking_delta",
                "thinking_end",
                "text_start",
                "text_delta",
                "text_delta",
                "text_end",
                "toolcall_start",
                "toolcall_delta",
                "toolcall_delta",
                "toolcall_delta",
                "toolcall_end",
                "toolcall_start",
                "toolcall_delta",
                "toolcall_end",
                "done"
            ]
        );
        assert_eq!(msg.stop_reason, StopReason::ToolUse);
        assert_eq!(msg.response_id.as_deref(), Some("chatcmpl-123"));
        assert_eq!(msg.response_model.as_deref(), Some("gpt-5-mini-2025-08-07"));
        match &msg.content[0] {
            Content::Thinking(t) => {
                assert_eq!(t.thinking, "Need to read.");
                assert_eq!(t.thinking_signature.as_deref(), Some("reasoning_content"));
            }
            other => panic!("{other:?}"),
        }
        assert_eq!(msg.text(), "Let me check.");
        let calls = msg.tool_calls();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].id, "call_A");
        assert_eq!(calls[0].arguments, json!({"path":"a.txt"}));
        assert_eq!(calls[1].arguments, json!({"path":"b.txt"}));
        assert_eq!(msg.usage.input, 200);
        assert_eq!(msg.usage.cache_read, 1000);
        assert_eq!(msg.usage.output, 300);
        assert_eq!(msg.usage.reasoning, Some(100));
        assert_eq!(msg.usage.total_tokens, 1500);
        let expected = (200.0 * 0.25 + 300.0 * 2.0 + 1000.0 * 0.025) / 1e6;
        assert!((msg.usage.cost.total - expected).abs() < 1e-12);
        let req = server.last();
        assert_eq!(req.path, "/chat/completions");
        assert_eq!(req.headers["authorization"], "Bearer sk-test");
        assert_eq!(req.body["messages"][1]["content"], "read a and b");
    }

    #[test]
    fn batch_31_completions_closed_slot_budget() {
        let m = model();
        let (mut w, _s) = AssistantStream::channel(&m);
        let mut state = StreamState {
            model: &m,
            has_finish: false,
            stop: None,
            replay_bytes: 0,
            reasoning_details: None,
            reasoning_field: None,
            reasoning_opaque: None,
            thinking_created: false,
            tools_by_index: HashMap::new(),
            tools_by_id: HashMap::new(),
            slots: vec![],
        };
        for i in 0..2 {
            state.handle_tool_call(&mut w, &json!({"index":i,"function":{"name":"read"}}));
        }
        w.test_remaining(1);
        state.handle_tool_call(&mut w, &json!({"index":0,"function":{"arguments":"{}"}}));
        assert!(w.is_finished());
        assert!(state.slots[0].json.is_empty());
    }

    #[tokio::test]
    async fn batch_11_closed_slot_rejects_trailing_invalid_arguments() {
        let body = sse_body(&[
            (
                "",
                chunk(
                    json!({"tool_calls":[
                        {"index":0,"id":"a","function":{"name":"read","arguments":"{}"}},
                        {"index":1,"id":"b","function":{"name":"read","arguments":"{}"}}
                    ]}),
                    Value::Null,
                ),
            ),
            (
                "",
                chunk(
                    json!({"tool_calls":[{"index":0,"function":{"arguments":"{"}}]}),
                    json!("tool_calls"),
                ),
            ),
        ]);
        let server = serve(Canned::sse(body)).await;
        let mut m = model();
        m.base_url = server.base_url.clone();
        let ctx = normalize_context("", &[tool()], vec![Message::User(UserMessage::new("go"))]);
        let msg = OpenAICompletionsProvider
            .stream(&m, &ctx, &opts())
            .result()
            .await;
        assert_eq!(msg.stop_reason, StopReason::ToolUse);
        assert!(msg.tool_calls()[0].arguments_error.is_some());
        assert!(msg.tool_calls()[1].arguments_error.is_none());
    }

    #[tokio::test]
    async fn reasoning_details_and_interleaved_tool_calls() {
        let body = sse_body(&[
            (
                "",
                chunk(
                    json!({"reasoning_details":[{"type":"reasoning.text","text":"abc","index":0,"format":"anthropic-claude-v1"}]}),
                    Value::Null,
                ),
            ),
            (
                "",
                chunk(
                    json!({"reasoning_details":[{"type":"reasoning.text","signature":"SIG","index":0}]}),
                    Value::Null,
                ),
            ),
            (
                "",
                chunk(
                    json!({"tool_calls":[{"index":0,"id":"c0","function":{"name":"read","arguments":"{\"pa"}}]}),
                    Value::Null,
                ),
            ),
            (
                "",
                chunk(
                    json!({"tool_calls":[{"index":1,"id":"c1","function":{"name":"read","arguments":"{\"path\":\"y\"}"}}]}),
                    Value::Null,
                ),
            ),
            (
                "",
                chunk(
                    json!({"tool_calls":[{"index":0,"function":{"arguments":"th\":\"x\"}"}}]}),
                    json!("tool_calls"),
                ),
            ),
        ]) + "data: [DONE]\n\n";
        let server = serve(Canned::sse(body)).await;
        let mut m = model();
        m.base_url = server.base_url.clone();
        let ctx = normalize_context("", &[tool()], vec![Message::User(UserMessage::new("go"))]);
        let msg = OpenAICompletionsProvider
            .stream(&m, &ctx, &opts())
            .result()
            .await;
        assert_eq!(
            msg.stop_reason,
            StopReason::ToolUse,
            "{:?}",
            msg.error_message
        );
        let calls = msg.tool_calls();
        assert_eq!(calls[0].arguments, json!({"path":"x"}));
        assert_eq!(calls[1].arguments, json!({"path":"y"}));
        match &msg.content[0] {
            Content::Thinking(t) => {
                let sig: Value =
                    serde_json::from_str(t.thinking_signature.as_deref().unwrap()).unwrap();
                assert_eq!(
                    sig,
                    json!([{"type":"reasoning.text","text":"abc","index":0,"format":"anthropic-claude-v1","signature":"SIG"}])
                );
            }
            other => panic!("{other:?}"),
        }
    }

    #[tokio::test]
    async fn batch_21_stream_errors_do_not_echo_remote_data() {
        let ctx = normalize_context("", &[], vec![Message::User(UserMessage::new("go"))]);
        for data in [
            r#"{"error":{"message":"remote-marker"}}"#,
            r#"{"choices":[{"delta":{},"finish_reason":"remote-marker"}]}"#,
            "remote-marker",
        ] {
            let server = serve(Canned::sse(format!("data: {data}\n\n"))).await;
            let mut m = model();
            m.base_url = server.base_url.clone();
            let msg = OpenAICompletionsProvider
                .stream(&m, &ctx, &opts())
                .result()
                .await;
            assert_eq!(msg.stop_reason, StopReason::Error);
            assert!(!msg.error_message.unwrap().contains("remote-marker"));
        }
    }

    #[tokio::test]
    async fn http_error_and_missing_finish_reason() {
        let server = serve(Canned::json(
            429,
            r#"{"error":{"message":"Rate limit reached","type":"requests"}}"#,
        ))
        .await;
        let mut m = model();
        m.base_url = server.base_url.clone();
        let ctx = normalize_context("", &[], vec![Message::User(UserMessage::new("go"))]);
        let msg = OpenAICompletionsProvider
            .stream(&m, &ctx, &opts())
            .result()
            .await;
        assert_eq!(msg.stop_reason, StopReason::Error);
        assert_eq!(
            msg.error_message.as_deref(),
            Some("HTTP 429: Rate limit reached")
        );

        let server = serve(Canned::sse(sse_body(&[(
            "",
            chunk(json!({"content":"hi"}), Value::Null),
        )])))
        .await;
        m.base_url = server.base_url.clone();
        let msg = OpenAICompletionsProvider
            .stream(&m, &ctx, &opts())
            .result()
            .await;
        assert_eq!(msg.stop_reason, StopReason::Error);
        assert_eq!(
            msg.error_message.as_deref(),
            Some("Stream ended without finish_reason")
        );
        assert_eq!(msg.text(), "hi");

        let server = serve(Canned::sse(sse_body(&[(
            "",
            chunk(json!({"content":"x"}), json!("content_filter")),
        )])))
        .await;
        m.base_url = server.base_url.clone();
        let msg = OpenAICompletionsProvider
            .stream(&m, &ctx, &opts())
            .result()
            .await;
        assert_eq!(
            msg.error_message.as_deref(),
            Some("Provider finish_reason: content_filter")
        );
    }

    #[tokio::test]
    async fn cancellation_aborts() {
        let server = serve(
            Canned::sse(sse_body(&[(
                "",
                chunk(json!({"content":"partial"}), Value::Null),
            )]))
            .hanging(),
        )
        .await;
        let mut m = model();
        m.base_url = server.base_url.clone();
        let ctx = normalize_context("", &[], vec![Message::User(UserMessage::new("go"))]);
        let o = opts();
        let mut s = OpenAICompletionsProvider.stream(&m, &ctx, &o);
        while let Some(ev) = s.next().await {
            if ev.type_name() == "text_delta" {
                break;
            }
        }
        o.cancel.cancel();
        let msg = s.result().await;
        assert_eq!(msg.stop_reason, StopReason::Aborted);
        assert_eq!(msg.text(), "partial");
    }
}
