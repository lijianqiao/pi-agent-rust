//! `anthropic-messages` API: Anthropic Messages streaming, and compatible endpoints
//! (kimi-coding, minimax, z.ai, GitHub Copilot's Claude models, ...).
//!
//! Port of `packages/ai/src/api/anthropic-messages.ts`.

use super::common::*;
use crate::constrained::{self, StrictFallback, SCHEMA_FAILURE};
use crate::cost::calculate_cost;
use crate::provider::{
    base_url, finalize_payload, ApiProvider, CacheRetention, StreamOptions, ToolChoice,
};
use crate::stream::{AssistantStream, StreamWriter};
use crate::transcript::collapse;
use crate::types::*;
use serde_json::{json, Map, Value};

pub const ANTHROPIC_MESSAGES_API: &str = "anthropic-messages";
const DEFAULT_BASE_URL: &str = "https://api.anthropic.com";
const ANTHROPIC_VERSION: &str = "2023-06-01";
const CLAUDE_CODE_VERSION: &str = "2.1.322";

const FINE_GRAINED_TOOL_STREAMING_BETA: &str = "fine-grained-tool-streaming-2025-05-14";
const INTERLEAVED_THINKING_BETA: &str = "interleaved-thinking-2025-05-14";
const SERVER_SIDE_FALLBACK_BETA: &str = "server-side-fallback-2026-07-01";
const MID_CONVERSATION_OUTPUT_CONFIG_BETA: &str = "mid-conversation-output-config-2026-07-01";
const THINKING_BINDING_CONTROLS_BETA: &str = "thinking-binding-controls-2026-08-01";

/// Claude Code 2.x tool names (canonical casing), used with OAuth tokens.
const CLAUDE_CODE_TOOLS: &[&str] = &[
    "Read",
    "Write",
    "Edit",
    "Bash",
    "Grep",
    "Glob",
    "AskUserQuestion",
    "EnterPlanMode",
    "ExitPlanMode",
    "KillShell",
    "NotebookEdit",
    "Skill",
    "Task",
    "TaskOutput",
    "TodoWrite",
    "WebFetch",
    "WebSearch",
];

fn to_claude_code_name(name: &str) -> String {
    CLAUDE_CODE_TOOLS
        .iter()
        .find(|t| t.eq_ignore_ascii_case(name))
        .map(|t| t.to_string())
        .unwrap_or_else(|| name.to_string())
}

fn from_claude_code_name(name: &str, tools: &[Tool]) -> String {
    tools
        .iter()
        .find(|t| t.name.eq_ignore_ascii_case(name))
        .map(|t| t.name.clone())
        .unwrap_or_else(|| name.to_string())
}

/// Resolved `model.compat` flags for this API.
struct Compat {
    supports_eager_tool_input_streaming: bool,
    supports_long_cache_retention: bool,
    send_session_affinity_headers: bool,
    session_affinity_format: Option<String>,
    supports_cache_control_on_tools: bool,
    supports_temperature: bool,
    allow_empty_signature: bool,
    force_adaptive_thinking: bool,
    supports_mid_convo_effort: bool,
    allowed_fallback_models: Vec<Value>,
}

fn get_compat(model: &Model) -> Compat {
    // 自定义端点的日期别名可能没有目录中的能力标记。
    static CLAUDE_55_56: once_cell::sync::Lazy<regex::Regex> = once_cell::sync::Lazy::new(|| {
        regex::Regex::new(r"^(?:anthropic/)?claude-(?:opus|sonnet)-5[.-][56](?:-[0-9]{8})?$")
            .unwrap()
    });
    let adaptive = CLAUDE_55_56.is_match(&model.id);
    let is_openrouter = model.provider == "openrouter" || model.base_url.contains("openrouter.ai");
    let b = |k: &str, d: bool| model.compat_bool(k).unwrap_or(d);
    Compat {
        supports_eager_tool_input_streaming: b("supportsEagerToolInputStreaming", true),
        supports_long_cache_retention: b("supportsLongCacheRetention", true),
        send_session_affinity_headers: b("sendSessionAffinityHeaders", is_openrouter),
        session_affinity_format: model
            .compat_value("sessionAffinityFormat")
            .and_then(|v| v.as_str())
            .map(String::from)
            .or_else(|| is_openrouter.then(|| "openrouter".to_string())),
        supports_cache_control_on_tools: b("supportsCacheControlOnTools", true),
        supports_temperature: b("supportsTemperature", true),
        allow_empty_signature: b("allowEmptySignature", false),
        force_adaptive_thinking: b("forceAdaptiveThinking", adaptive),
        supports_mid_convo_effort: b("supportsMidConvoEffort", adaptive),
        allowed_fallback_models: model
            .compat_value("allowedFallbackModels")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default(),
    }
}

fn is_oauth_token(key: &str) -> bool {
    key.contains("sk-ant-oat")
}

fn cache_control(model: &Model, retention: CacheRetention, compat: &Compat) -> Option<Value> {
    match retention {
        CacheRetention::None => None,
        CacheRetention::Short => Some(json!({"type": "ephemeral"})),
        CacheRetention::Long => {
            if compat.supports_long_cache_retention {
                Some(json!({"type": "ephemeral", "ttl": "1h"}))
            } else {
                let _ = model;
                Some(json!({"type": "ephemeral"}))
            }
        }
    }
}

/// `thinkingLevelMap[level]` when it is a string, else the default effort for the level.
fn map_thinking_level_to_effort(model: &Model, level: ThinkingLevel) -> String {
    if let Some(Some(v)) = level_map_entry(model, level.as_str()) {
        return v.to_string();
    }
    match level {
        ThinkingLevel::Minimal | ThinkingLevel::Low => "low",
        ThinkingLevel::Medium => "medium",
        _ => "high",
    }
    .to_string()
}

fn is_anthropic_effort(v: &str) -> bool {
    matches!(v, "low" | "medium" | "high" | "xhigh" | "max")
}

/// The per-request options `streamSimple` derives from the generic options.
struct Settings {
    thinking_enabled: bool,
    effort: Option<String>,
    budget_tokens: Option<u64>,
    max_tokens: u64,
}

fn settings(
    model: &Model,
    context: &Context,
    options: &StreamOptions,
    compat: &Compat,
) -> Settings {
    let base = base_max_tokens(model, context, options);
    let Some(level) = requested_reasoning(options) else {
        return Settings {
            thinking_enabled: false,
            effort: None,
            budget_tokens: None,
            max_tokens: base,
        };
    };
    if compat.force_adaptive_thinking {
        return Settings {
            thinking_enabled: true,
            effort: Some(map_thinking_level_to_effort(model, level)),
            budget_tokens: None,
            max_tokens: base,
        };
    }
    let (max, budget) = adjust_max_tokens_for_thinking(
        Some(base),
        model.max_tokens,
        level,
        options.thinking_budgets.as_ref(),
    );
    let max = clamp_max_tokens_to_context(model, context, max);
    Settings {
        thinking_enabled: true,
        effort: None,
        budget_tokens: Some(budget.min(max.saturating_sub(MIN_ANSWER_TOKENS))),
        max_tokens: max,
    }
}

/// A fully built request.
#[derive(Clone)]
pub struct AnthropicRequest {
    pub url: String,
    pub headers: Vec<(String, String)>,
    pub body: Value,
    /// Tools are sent under Claude Code names (OAuth).
    pub claude_code_tool_names: bool,
    /// Tool set of the request (to map Claude Code names back).
    pub tools: Vec<Tool>,
    /// Effort recorded on the reply for later mid-conversation effort markers.
    pub provider_thinking_level: Option<String>,
    fallback: StrictFallback,
}

/// Normalize tool call ids to Anthropic's pattern `^[a-zA-Z0-9_-]{1,64}$`.
fn normalize_tool_call_id(id: &str) -> String {
    take_chars(&sanitize_id(id), 64)
}

fn image_block(image: &ImageContent) -> Value {
    json!({"type": "image", "source": {"type": "base64", "media_type": image.mime_type, "data": image.data}})
}

/// Tool result content: a string when text-only, else blocks (with a placeholder text if only images).
fn convert_content_blocks(content: &[Content]) -> Value {
    let has_images = content.iter().any(|c| matches!(c, Content::Image(_)));
    if !has_images {
        return Value::String(
            content
                .iter()
                .filter_map(|c| c.as_text())
                .collect::<Vec<_>>()
                .join("\n"),
        );
    }
    let mut blocks: Vec<Value> = content
        .iter()
        .filter_map(|c| match c {
            Content::Text(t) => Some(json!({"type": "text", "text": t.text})),
            Content::Image(i) => Some(image_block(i)),
            _ => None,
        })
        .collect();
    if !blocks.iter().any(|b| b["type"] == "text") {
        blocks.insert(0, json!({"type": "text", "text": "(see attached image)"}));
    }
    Value::Array(blocks)
}

/// Convert transformed messages to Anthropic params. Returns the messages and, per message index,
/// the effort recorded on earlier replies of this provider (for mid-conversation effort markers).
fn convert_messages(
    messages: &[Message],
    claude_code_tool_names: bool,
    cache_control: Option<&Value>,
    allow_empty_signature: bool,
    managed_provider: Option<&str>,
) -> (Vec<Value>, Vec<(usize, String)>) {
    let mut params: Vec<Value> = vec![];
    let mut levels: Vec<(usize, String)> = vec![];
    let mut i = 0;
    while i < messages.len() {
        match &messages[i] {
            Message::System(_) => {}
            Message::User(u) => match &u.content {
                MessageContent::Text(s) => {
                    if !s.trim().is_empty() {
                        params.push(json!({"role": "user", "content": s}));
                    }
                }
                MessageContent::Blocks(blocks) => {
                    let blocks: Vec<Value> = blocks
                        .iter()
                        .filter_map(|b| match b {
                            Content::Text(t) if !t.text.trim().is_empty() => {
                                Some(json!({"type": "text", "text": t.text}))
                            }
                            Content::Image(img) => Some(image_block(img)),
                            _ => None,
                        })
                        .collect();
                    if !blocks.is_empty() {
                        params.push(json!({"role": "user", "content": blocks}));
                    }
                }
            },
            Message::Assistant(a) => {
                let mut blocks: Vec<Value> = vec![];
                for block in &a.content {
                    match block {
                        Content::Text(t) => {
                            if t.text.trim().is_empty() {
                                continue;
                            }
                            blocks.push(json!({"type": "text", "text": t.text}));
                        }
                        Content::Thinking(t) => {
                            if t.redacted == Some(true) {
                                blocks.push(json!({"type": "redacted_thinking", "data": t.thinking_signature.clone().unwrap_or_default()}));
                                continue;
                            }
                            let sig = t
                                .thinking_signature
                                .as_deref()
                                .filter(|s| !s.trim().is_empty());
                            if t.thinking.trim().is_empty() && sig.is_none() {
                                continue;
                            }
                            match sig {
                                Some(sig) => blocks.push(json!({"type": "thinking", "thinking": t.thinking, "signature": sig})),
                                None if allow_empty_signature => {
                                    blocks.push(json!({"type": "thinking", "thinking": t.thinking, "signature": ""}))
                                }
                                None => blocks.push(json!({"type": "text", "text": t.thinking})),
                            }
                        }
                        Content::ToolCall(tc) => {
                            let name = if claude_code_tool_names {
                                to_claude_code_name(&tc.name)
                            } else {
                                tc.name.clone()
                            };
                            let input = if tc.arguments.is_object() {
                                tc.arguments.clone()
                            } else {
                                json!({})
                            };
                            blocks.push(json!({"type": "tool_use", "id": tc.id, "name": name, "input": input}));
                        }
                        Content::Image(_) => {}
                    }
                }
                if blocks.is_empty() {
                    i += 1;
                    continue;
                }
                let index = params.len();
                params.push(json!({"role": "assistant", "content": blocks}));
                if let (Some(p), Some(level)) = (managed_provider, a.thinking_level.as_deref()) {
                    if a.api == ANTHROPIC_MESSAGES_API
                        && a.provider == p
                        && is_anthropic_effort(level)
                    {
                        levels.push((index, level.to_string()));
                    }
                }
            }
            Message::ToolResult(_) => {
                // Consecutive tool results go into one user message; error images follow all results.
                let mut results: Vec<Value> = vec![];
                let mut error_images: Vec<Value> = vec![];
                let mut j = i;
                while let Some(Message::ToolResult(r)) = messages.get(j) {
                    let split = split_error_tool_result_images(r);
                    let content = split
                        .as_ref()
                        .map(|s| s.content.as_slice())
                        .unwrap_or(&r.content);
                    results.push(json!({
                        "type": "tool_result",
                        "tool_use_id": r.tool_call_id,
                        "content": convert_content_blocks(content),
                        "is_error": r.is_error,
                    }));
                    if let Some(s) = split {
                        error_images.push(json!({"type": "text", "text": s.caption}));
                        error_images.extend(s.images.iter().map(image_block));
                    }
                    j += 1;
                }
                results.extend(error_images);
                params.push(json!({"role": "user", "content": results}));
                i = j;
                continue;
            }
        }
        i += 1;
    }

    // Cache the conversation history: mark the last block of a trailing user message.
    if let Some(cc) = cache_control {
        if let Some(last) = params.last_mut() {
            if last["role"] == "user" {
                match &mut last["content"] {
                    Value::Array(blocks) => {
                        if let Some(b) = blocks.last_mut() {
                            if matches!(b["type"].as_str(), Some("text" | "image" | "tool_result"))
                            {
                                b["cache_control"] = cc.clone();
                            }
                        }
                    }
                    Value::String(s) => {
                        let text = std::mem::take(s);
                        last["content"] =
                            json!([{"type": "text", "text": text, "cache_control": cc}]);
                    }
                    _ => {}
                }
            }
        }
    }
    (params, levels)
}

fn insert_thinking_level_messages(
    messages: Vec<Value>,
    levels: &[(usize, String)],
    active: &str,
) -> Vec<Value> {
    let mut out = vec![];
    for (i, m) in messages.into_iter().enumerate() {
        if let Some((_, level)) = levels.iter().find(|(idx, _)| *idx == i) {
            out.push(json!({"role": "system", "content": [], "output_config": {"effort": level}}));
        }
        out.push(m);
    }
    out.push(json!({"role": "system", "content": [], "output_config": {"effort": active}}));
    out
}

fn unsupported_strict_keyword(key: &str, value: &Value) -> bool {
    match key {
        "minimum" | "maximum" | "exclusiveMinimum" | "exclusiveMaximum" | "multipleOf"
        | "maxItems" | "uniqueItems" | "minContains" | "maxContains" | "minProperties"
        | "maxProperties" => true,
        "minItems" => !matches!(value.as_u64(), Some(0 | 1)),
        "format" => !matches!(
            value.as_str(),
            Some(
                "date-time"
                    | "time"
                    | "date"
                    | "duration"
                    | "email"
                    | "hostname"
                    | "uri"
                    | "ipv4"
                    | "ipv6"
                    | "uuid"
            )
        ),
        _ => false,
    }
}

fn convert_tools(
    tools: &[Tool],
    cc_names: bool,
    eager: bool,
    cache_control: Option<&Value>,
) -> Vec<Value> {
    tools
        .iter()
        .enumerate()
        .map(|(i, tool)| {
            let p = &tool.parameters;
            let mut schema = Map::new();
            schema.insert("type".into(), json!("object"));
            schema.insert(
                "properties".into(),
                p.get("properties").cloned().unwrap_or_else(|| json!({})),
            );
            schema.insert(
                "required".into(),
                p.get("required").cloned().unwrap_or_else(|| json!([])),
            );
            for k in ["additionalProperties", "$schema", "$defs", "definitions"] {
                if let Some(v) = p.get(k) {
                    schema.insert(k.into(), v.clone());
                }
            }
            let mut t = Map::new();
            t.insert(
                "name".into(),
                json!(if cc_names {
                    to_claude_code_name(&tool.name)
                } else {
                    tool.name.clone()
                }),
            );
            t.insert("description".into(), json!(tool.description));
            if eager {
                t.insert("eager_input_streaming".into(), json!(true));
            }
            t.insert("input_schema".into(), Value::Object(schema));
            if let Some(cc) = cache_control {
                if i == tools.len() - 1 {
                    t.insert("cache_control".into(), cc.clone());
                }
            }
            Value::Object(t)
        })
        .collect()
}

/// Configured `anthropic-beta` header: `None` = not configured, `Some(None)` = explicitly removed.
fn configured_betas(model: &Model, options: &StreamOptions) -> Option<Option<String>> {
    let mut configured: Option<Option<String>> = None;
    if let Some(h) = &model.headers {
        for (k, v) in h {
            if k.eq_ignore_ascii_case("anthropic-beta") {
                configured = Some(Some(v.clone()));
            }
        }
    }
    for (k, v) in &options.headers {
        if k.eq_ignore_ascii_case("anthropic-beta") {
            configured = Some(v.clone());
        }
    }
    configured
}

/// Build the request for a model, transcript and options (no network).
pub fn build_request(
    model: &Model,
    context: &Context,
    options: &StreamOptions,
) -> Result<AnthropicRequest, String> {
    let compat = get_compat(model);
    let key = api_key(options);
    let has_auth = key.is_some()
        || has_header(model, options, "authorization")
        || has_header(model, options, "x-api-key")
        || has_header(model, options, "cf-aig-authorization");
    if !has_auth {
        return Err(no_api_key_error(model));
    }
    let is_copilot = model.provider == "github-copilot";
    let oauth = !is_copilot && key.as_deref().is_some_and(is_oauth_token);
    let cc_names = oauth;
    let collapsed = collapse(context);
    let s = settings(model, context, options, &compat);
    let cc = cache_control(model, options.cache_retention, &compat);
    let session_id = if options.cache_retention == CacheRetention::None {
        None
    } else {
        options.session_id.clone()
    };

    let transformed = transform_messages(
        &collapsed.messages,
        model,
        Some(&|id: &str, _: &AssistantMessage| normalize_tool_call_id(id)),
    );
    let thinking_disabled = model.reasoning && !s.thinking_enabled && !off_is_null(model);
    let effort_messages = compat.supports_mid_convo_effort && !thinking_disabled;
    let (messages, levels) = convert_messages(
        &transformed,
        cc_names,
        cc.as_ref(),
        compat.allow_empty_signature,
        effort_messages.then_some(model.provider.as_str()),
    );
    let active_effort = s.effort.clone().unwrap_or_else(|| "high".to_string());
    let messages = if effort_messages {
        insert_thinking_level_messages(messages, &levels, &active_effort)
    } else {
        messages
    };

    let mut body = Map::new();
    body.insert("model".into(), json!(model.id));
    body.insert("messages".into(), Value::Array(messages));
    body.insert("max_tokens".into(), json!(s.max_tokens));
    body.insert("stream".into(), json!(true));

    // System prompt (OAuth tokens must identify as Claude Code).
    let mut system: Vec<Value> = vec![];
    let with_cc = |text: &str| {
        let mut b = json!({"type": "text", "text": text});
        if let Some(cc) = &cc {
            b["cache_control"] = cc.clone();
        }
        b
    };
    if oauth {
        system.push(with_cc(
            "You are Claude Code, Anthropic's official CLI for Claude.",
        ));
    }
    if !collapsed.system_prompt.is_empty() {
        system.push(with_cc(&collapsed.system_prompt));
    }
    if !system.is_empty() {
        body.insert("system".into(), Value::Array(system));
    }

    if let Some(t) = options.temperature {
        if !s.thinking_enabled && !compat.supports_mid_convo_effort && compat.supports_temperature {
            body.insert("temperature".into(), json!(t));
        }
    }

    let mut fallback = StrictFallback::default();
    if !collapsed.tools.is_empty() {
        let tool_cc = if compat.supports_cache_control_on_tools {
            cc.as_ref()
        } else {
            None
        };
        let mut definitions = convert_tools(
            &collapsed.tools,
            cc_names,
            compat.supports_eager_tool_input_streaming,
            tool_cc,
        );
        fallback = StrictFallback::prepare(
            &collapsed.tools,
            &mut definitions,
            model,
            options.session_id.as_deref(),
            Some(unsupported_strict_keyword),
        )?;
        body.insert("tools".into(), Value::Array(definitions));
    }

    if thinking_disabled {
        body.insert("thinking".into(), json!({"type": "disabled"}));
    } else if effort_messages {
        body.insert(
            "thinking".into(),
            json!({"type": "adaptive", "display": "summarized", "block_binding": {"prefix_mismatch_behavior": "drop_block"}}),
        );
        body.insert("output_config".into(), json!({"effort": "low"}));
    } else if model.reasoning && s.thinking_enabled {
        if compat.force_adaptive_thinking {
            body.insert(
                "thinking".into(),
                json!({"type": "adaptive", "display": "summarized"}),
            );
            if let Some(e) = &s.effort {
                body.insert("output_config".into(), json!({"effort": e}));
            }
        } else {
            let budget = s.budget_tokens.filter(|b| *b > 0).unwrap_or(1024);
            body.insert(
                "thinking".into(),
                json!({"type": "enabled", "budget_tokens": budget, "display": "summarized"}),
            );
        }
    }

    if let Some(user_id) = options
        .metadata
        .as_ref()
        .and_then(|m| m.get("user_id"))
        .and_then(|v| v.as_str())
    {
        body.insert("metadata".into(), json!({"user_id": user_id}));
    }
    if options.tool_choice == ToolChoice::None {
        body.insert("tool_choice".into(), json!({"type": "none"}));
    }
    if !compat.allowed_fallback_models.is_empty() {
        let fallbacks: Vec<Value> = compat
            .allowed_fallback_models
            .iter()
            .filter_map(|f| f.get("model"))
            .map(|m| json!({"model": m}))
            .collect();
        body.insert("fallbacks".into(), Value::Array(fallbacks));
    }

    // Beta features (sent as the anthropic-beta header).
    let betas: Vec<String> = match configured_betas(model, options) {
        Some(None) => vec![],
        Some(Some(v)) => {
            let mut out: Vec<String> = vec![];
            for f in v.split(',').map(str::trim).filter(|f| !f.is_empty()) {
                if !out.iter().any(|o| o == f) {
                    out.push(f.to_string());
                }
            }
            out
        }
        None => {
            let mut f: Vec<&str> = vec![];
            if oauth {
                f.push("claude-code-20250219");
                f.push("oauth-2025-04-20");
            }
            if !collapsed.tools.is_empty() && !compat.supports_eager_tool_input_streaming {
                f.push(FINE_GRAINED_TOOL_STREAMING_BETA);
            }
            if model.reasoning && s.thinking_enabled && !compat.force_adaptive_thinking {
                f.push(INTERLEAVED_THINKING_BETA);
            }
            if !compat.allowed_fallback_models.is_empty() {
                f.push(SERVER_SIDE_FALLBACK_BETA);
            }
            if compat.supports_mid_convo_effort {
                f.push(MID_CONVERSATION_OUTPUT_CONFIG_BETA);
                f.push(THINKING_BINDING_CONTROLS_BETA);
            }
            let mut out: Vec<String> = vec![];
            for x in f {
                if !out.iter().any(|o| o == x) {
                    out.push(x.to_string());
                }
            }
            out
        }
    };

    // Headers.
    let mut headers: Vec<(String, String)> = vec![
        ("accept".into(), "application/json".into()),
        ("anthropic-version".into(), ANTHROPIC_VERSION.into()),
        (
            "anthropic-dangerous-direct-browser-access".into(),
            "true".into(),
        ),
    ];
    if is_copilot {
        if let Some(k) = &key {
            headers.push(("authorization".into(), format!("Bearer {k}")));
        }
        headers.extend(copilot_headers(&collapsed.messages));
    } else if oauth {
        headers.push((
            "authorization".into(),
            format!("Bearer {}", key.clone().unwrap_or_default()),
        ));
        headers.push((
            "user-agent".into(),
            format!("claude-cli/{CLAUDE_CODE_VERSION}"),
        ));
        headers.push(("x-app".into(), "cli".into()));
    } else {
        if let Some(k) = &key {
            headers.push(("x-api-key".into(), k.clone()));
        }
        if let (Some(sid), true) = (&session_id, compat.send_session_affinity_headers) {
            let name = if compat.session_affinity_format.as_deref() == Some("openrouter") {
                "x-session-id"
            } else {
                "x-session-affinity"
            };
            headers.push((name.into(), sid.clone()));
        }
    }
    if !betas.is_empty() {
        headers.push(("anthropic-beta".into(), betas.join(",")));
    }

    Ok(AnthropicRequest {
        fallback,
        url: format!("{}/v1/messages", base_url(model, DEFAULT_BASE_URL)),
        headers,
        body: Value::Object(body),
        claude_code_tool_names: cc_names,
        tools: collapsed.tools,
        provider_thinking_level: effort_messages.then_some(active_effort),
    })
}

fn map_stop_reason(reason: &str) -> Result<StopReason, String> {
    match reason {
        "end_turn" | "pause_turn" | "stop_sequence" => Ok(StopReason::Stop),
        "max_tokens" => Ok(StopReason::Length),
        "tool_use" => Ok(StopReason::ToolUse),
        "refusal" => Err("The model refused to complete the request".into()),
        SCHEMA_FAILURE => Err(constrained::SCHEMA_ERROR.into()),
        "sensitive" => Err("Provider stopped with: sensitive".into()),
        other => Err(format!("Unhandled stop reason: {}", public_reason(other))),
    }
}

#[derive(Clone, Copy, PartialEq)]
enum OpenKind {
    Text,
    Thinking,
    ToolCall,
}

/// Stream state while reading Anthropic events.
struct StreamState<'a> {
    model: &'a Model,
    usage_model: Model,
    tools: &'a [Tool],
    cc_names: bool,
    /// Anthropic block index of the open block and its kind.
    open: Option<(i64, OpenKind)>,
    saw_start: bool,
    saw_stop: bool,
    /// `None` while pending.
    stop: Option<Result<StopReason, String>>,
}

impl StreamState<'_> {
    fn update_usage(&self, w: &mut StreamWriter, usage: &Value, from_start: bool) {
        let u = &mut w.partial.usage;
        let get = |k: &str| usage.get(k).and_then(|v| v.as_u64());
        if from_start {
            u.input = get("input_tokens").unwrap_or(0);
            u.output = get("output_tokens").unwrap_or(0);
            u.cache_read = get("cache_read_input_tokens").unwrap_or(0);
            u.cache_write = get("cache_creation_input_tokens").unwrap_or(0);
        } else {
            if let Some(v) = get("input_tokens") {
                u.input = v;
            }
            if let Some(v) = get("output_tokens") {
                u.output = v;
            }
            if let Some(v) = get("cache_read_input_tokens") {
                u.cache_read = v;
            }
            if let Some(v) = get("cache_creation_input_tokens") {
                u.cache_write = v;
            }
            if let Some(v) = usage
                .pointer("/output_tokens_details/thinking_tokens")
                .and_then(|v| v.as_u64())
            {
                u.reasoning = Some(v);
            }
        }
        u.total_tokens = u.input + u.output + u.cache_read + u.cache_write;
        calculate_cost(&self.usage_model, u);
    }

    fn handle(&mut self, w: &mut StreamWriter, event: &Value) -> Result<(), String> {
        let ty = event.get("type").and_then(|t| t.as_str()).unwrap_or("");
        match ty {
            "message_start" => {
                self.saw_start = true;
                let msg = &event["message"];
                if let Some(id) = msg.get("id").and_then(|v| v.as_str()) {
                    w.partial.response_id = Some(id.to_string());
                }
                if let Some(rm) = msg.get("model").and_then(|v| v.as_str()) {
                    if rm != self.model.id {
                        w.partial.response_model = Some(rm.to_string());
                        let fallback_cost = self
                            .model
                            .compat_value("allowedFallbackModels")
                            .and_then(|v| v.as_array())
                            .and_then(|arr| {
                                arr.iter().find(|f| {
                                    f.get("provider").and_then(|p| p.as_str())
                                        == Some(self.model.provider.as_str())
                                        && f.get("model").and_then(|m| m.as_str()) == Some(rm)
                                })
                            })
                            .and_then(|f| f.get("cost"))
                            .and_then(|c| serde_json::from_value::<ModelCost>(c.clone()).ok());
                        if let Some(cost) = fallback_cost {
                            let mut m = self.model.clone();
                            m.id = rm.to_string();
                            m.cost = cost;
                            self.usage_model = m;
                        }
                    }
                }
                if let Some(u) = msg.get("usage") {
                    self.update_usage(w, u, true);
                }
            }
            "content_block_start" => {
                let index = event.get("index").and_then(|v| v.as_i64()).unwrap_or(-1);
                let block = &event["content_block"];
                match block.get("type").and_then(|t| t.as_str()).unwrap_or("") {
                    "fallback" => {
                        if !w.partial.content.is_empty() {
                            return Err(
                                "Anthropic performed an unsupported mid-output model fallback"
                                    .into(),
                            );
                        }
                    }
                    "text" => {
                        w.text_start();
                        self.open = Some((index, OpenKind::Text));
                        if let Some(t) = block.get("text").and_then(|t| t.as_str()) {
                            w.text_delta(t);
                        }
                    }
                    "thinking" => {
                        w.thinking_start();
                        self.open = Some((index, OpenKind::Thinking));
                        let signature = block
                            .get("signature")
                            .and_then(|s| s.as_str())
                            .unwrap_or("")
                            .to_string();
                        w.set_thinking_signature(signature, false);
                        if let Some(t) = block.get("thinking").and_then(|t| t.as_str()) {
                            w.thinking_delta(t);
                        }
                    }
                    "redacted_thinking" => {
                        w.thinking_start();
                        self.open = Some((index, OpenKind::Thinking));
                        let data = block
                            .get("data")
                            .and_then(|d| d.as_str())
                            .unwrap_or("")
                            .to_string();
                        if let Some(index) = w.open_index() {
                            w.replace_text(index, &["[Reasoning redacted]"], "");
                        }
                        w.set_thinking_signature(data, true);
                    }
                    "tool_use" => {
                        let id = block.get("id").and_then(|v| v.as_str()).unwrap_or("");
                        let raw_name = block.get("name").and_then(|v| v.as_str()).unwrap_or("");
                        let name = if self.cc_names {
                            from_claude_code_name(raw_name, self.tools)
                        } else {
                            raw_name.to_string()
                        };
                        w.toolcall_start(id, &name);
                        if let Some(input @ Value::Object(map)) = block.get("input") {
                            if !map.is_empty() && w.accept(crate::stream::json_bytes(input)) {
                                w.with_open_toolcall(|tc| tc.arguments = input.clone());
                            }
                        }
                        self.open = Some((index, OpenKind::ToolCall));
                    }
                    _ => {}
                }
            }
            "content_block_delta" => {
                let index = event.get("index").and_then(|v| v.as_i64()).unwrap_or(-1);
                let Some((open_index, kind)) = self.open else {
                    return Ok(());
                };
                if open_index != index {
                    return Ok(());
                }
                let delta = &event["delta"];
                match (
                    delta.get("type").and_then(|t| t.as_str()).unwrap_or(""),
                    kind,
                ) {
                    ("text_delta", OpenKind::Text) => {
                        w.text_delta(delta["text"].as_str().unwrap_or(""))
                    }
                    ("thinking_delta", OpenKind::Thinking) => {
                        w.thinking_delta(delta["thinking"].as_str().unwrap_or(""))
                    }
                    ("input_json_delta", OpenKind::ToolCall) => {
                        w.toolcall_delta(delta["partial_json"].as_str().unwrap_or(""))
                    }
                    ("signature_delta", OpenKind::Thinking) => {
                        w.thinking_signature_delta(delta["signature"].as_str().unwrap_or(""));
                    }
                    _ => {}
                }
            }
            "content_block_stop" => {
                let index = event.get("index").and_then(|v| v.as_i64()).unwrap_or(-1);
                if let Some((open_index, _)) = self.open {
                    if open_index == index {
                        self.open = None;
                        w.end_block();
                    }
                }
            }
            "message_delta" => {
                if let Some(reason) = event.pointer("/delta/stop_reason").and_then(|v| v.as_str()) {
                    w.partial.raw_stop_reason = Some(public_reason(reason).to_owned());
                    self.stop = Some(map_stop_reason(reason));
                }
                if let Some(u) = event.get("usage").filter(|u| u.is_object()) {
                    self.update_usage(w, u, false);
                } else {
                    let u = w.partial.usage.clone();
                    let mut u2 = u;
                    u2.total_tokens = u2.input + u2.output + u2.cache_read + u2.cache_write;
                    calculate_cost(&self.usage_model, &mut u2);
                    w.partial.usage = u2;
                }
            }
            "message_stop" => self.saw_stop = true,
            _ => {}
        }
        Ok(())
    }
}

/// The `anthropic-messages` provider.
#[derive(Debug, Clone, Default)]
pub struct AnthropicProvider;

impl AnthropicProvider {
    pub fn new() -> Self {
        AnthropicProvider
    }
}

fn strict_rejection(body: &str) -> Option<&'static str> {
    let data: Value = serde_json::from_str(body).ok()?;
    let error = &data["error"];
    if error["type"] != "invalid_request_error" {
        return None;
    }
    constrained::strict_tool_rejection_reason(error["message"].as_str()?)
}

async fn run(
    model: &Model,
    mut req: AnthropicRequest,
    options: &StreamOptions,
    w: &mut StreamWriter,
) -> Result<StopReason, String> {
    use crate::provider::{bounded_body, format_http_error, merge_headers, send_json};
    const DIAGNOSTIC: &str = "anthropic_strict_tools_fallback";
    let session = options.session_id.as_deref();
    let headers = merge_headers(req.headers, model, options);
    let (resp, preferred) = loop {
        let body = finalize_payload(req.body.clone(), options);
        let preferred = req.fallback.sent(&body["tools"]);
        let resp = send_json(&req.url, headers.clone(), &body, options).await?;
        let status = resp.status().as_u16();
        if resp.status().is_success() {
            break (resp, preferred);
        }
        let text = bounded_body(resp, &options.cancel).await?;
        if preferred && status == 400 {
            if let Some(reason) = strict_rejection(&text) {
                constrained::record_rejection(&mut w.partial, session, DIAGNOSTIC, reason);
                req.fallback.restore(&mut req.body["tools"]);
                continue;
            }
        }
        return Err(format_http_error(status, &text));
    };
    let mut state = StreamState {
        model,
        usage_model: model.clone(),
        tools: &req.tools,
        cc_names: req.claude_code_tool_names,
        open: None,
        saw_start: false,
        saw_stop: false,
        stop: None,
    };
    let mut started = false;
    drive_sse(resp, &options.cancel, &mut |ev| {
        if !started {
            started = true;
            w.start();
        }
        let name = ev.event.as_deref().unwrap_or("");
        if name == "error" {
            return Err(crate::provider::remote_body_error(&ev.data).into());
        }
        if !matches!(
            name,
            "message_start"
                | "message_delta"
                | "message_stop"
                | "content_block_start"
                | "content_block_delta"
                | "content_block_stop"
        ) {
            return Ok(Flow::Continue);
        }
        let event: Value =
            serde_json::from_str(&ev.data).map_err(|_| "Could not parse Anthropic SSE event")?;
        state.handle(w, &event)?;
        Ok(if state.saw_stop {
            Flow::Stop
        } else {
            Flow::Continue
        })
    })
    .await?;
    if state.saw_start && !state.saw_stop {
        return Err("Anthropic stream ended before message_stop".into());
    }
    if preferred && w.partial.raw_stop_reason.as_deref() == Some(SCHEMA_FAILURE) {
        constrained::record_rejection(&mut w.partial, session, DIAGNOSTIC, SCHEMA_FAILURE);
    }
    match state.stop {
        None => Err("Anthropic stream ended without a stop reason".into()),
        Some(r) => r,
    }
}

impl ApiProvider for AnthropicProvider {
    fn api(&self) -> &str {
        ANTHROPIC_MESSAGES_API
    }

    fn stream(&self, model: &Model, context: &Context, options: &StreamOptions) -> AssistantStream {
        let req = match build_request(model, context, options) {
            Ok(r) => r,
            Err(e) => return AssistantStream::error(model, e),
        };
        let (mut w, stream, options) = AssistantStream::channel_for(model, options);
        w.partial.stop_reason = StopReason::Pending;
        w.partial.thinking_level = req.provider_thinking_level.clone();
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

    fn model() -> Model {
        let mut m = Model::new(
            "claude-sonnet-4-5",
            ANTHROPIC_MESSAGES_API,
            "anthropic",
            "https://api.anthropic.com",
        );
        m.reasoning = true;
        m.input = vec!["text".into(), "image".into()];
        m.cost.input = 3.0;
        m.cost.output = 15.0;
        m.cost.cache_read = 0.3;
        m.cost.cache_write = 3.75;
        m.max_tokens = 64000;
        m.context_window = 200000;
        m
    }

    fn opts() -> StreamOptions {
        StreamOptions {
            api_key: Some("sk-ant-api-test".into()),
            ..Default::default()
        }
    }

    fn tool(name: &str) -> Tool {
        Tool {
            constrained_sampling: None,
            name: name.into(),
            description: format!("{name} tool"),
            parameters: json!({"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}),
        }
    }

    fn assistant_with(content: Vec<Content>, m: &Model) -> AssistantMessage {
        AssistantMessage {
            content,
            api: m.api.clone(),
            provider: m.provider.clone(),
            model: m.id.clone(),
            stop_reason: StopReason::ToolUse,
            ..Default::default()
        }
    }

    fn tool_result(id: &str, content: Vec<Content>, is_error: bool) -> Message {
        Message::ToolResult(ToolResultMessage {
            tool_call_id: id.into(),
            tool_name: "read".into(),
            content,
            details: None,
            is_error,
            timestamp: 1,
            duration_ms: None,
        })
    }

    #[test]
    fn request_body_conversion() {
        let m = model();
        let tc = |id: &str| {
            Content::ToolCall(ToolCall {
                id: id.into(),
                name: "read".into(),
                arguments: json!({"path": "a.txt"}),
                thought_signature: None,
                namespace: None,
                arguments_error: None,
            })
        };
        let ctx = normalize_context(
            "You are helpful.",
            &[tool("read")],
            vec![
                Message::User(UserMessage::with_images(
                    "look",
                    vec![ImageContent {
                        data: "AAAA".into(),
                        mime_type: "image/png".into(),
                    }],
                )),
                Message::Assistant(assistant_with(
                    vec![
                        Content::Thinking(ThinkingContent {
                            thinking: "plan".into(),
                            thinking_signature: Some("sig1".into()),
                            redacted: None,
                        }),
                        Content::Thinking(ThinkingContent {
                            thinking: String::new(),
                            thinking_signature: Some("opaque".into()),
                            redacted: Some(true),
                        }),
                        Content::text("ok"),
                        tc("toolu_1"),
                        tc("toolu_2"),
                    ],
                    &m,
                )),
                tool_result("toolu_1", vec![Content::text("file a")], false),
                tool_result(
                    "toolu_2",
                    vec![Content::text("boom"), Content::image("BBBB", "image/png")],
                    true,
                ),
            ],
        );
        let mut o = opts();
        o.reasoning = Some(ThinkingLevel::Medium);
        o.max_tokens = Some(4000);
        o.temperature = Some(0.5);
        let req = build_request(&m, &ctx, &o).unwrap();
        let b = &req.body;
        assert_eq!(req.url, "https://api.anthropic.com/v1/messages");
        assert_eq!(b["model"], "claude-sonnet-4-5");
        assert_eq!(b["stream"], true);
        assert_eq!(b["max_tokens"], 12192);
        assert_eq!(
            b["thinking"],
            json!({"type":"enabled","budget_tokens":8192,"display":"summarized"})
        );
        assert!(
            b.get("temperature").is_none(),
            "temperature is dropped with thinking"
        );
        assert_eq!(
            b["system"],
            json!([{"type":"text","text":"You are helpful.","cache_control":{"type":"ephemeral"}}])
        );
        assert_eq!(b["tools"][0]["name"], "read");
        assert_eq!(b["tools"][0]["eager_input_streaming"], true);
        assert_eq!(b["tools"][0]["input_schema"]["required"], json!(["path"]));
        assert_eq!(b["tools"][0]["cache_control"], json!({"type":"ephemeral"}));
        let msgs = b["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 3);
        assert_eq!(msgs[0]["content"][1]["type"], "image");
        assert_eq!(msgs[0]["content"][1]["source"]["media_type"], "image/png");
        let a = &msgs[1]["content"];
        assert_eq!(
            a[0],
            json!({"type":"thinking","thinking":"plan","signature":"sig1"})
        );
        assert_eq!(a[1], json!({"type":"redacted_thinking","data":"opaque"}));
        assert_eq!(a[2], json!({"type":"text","text":"ok"}));
        assert_eq!(
            a[3],
            json!({"type":"tool_use","id":"toolu_1","name":"read","input":{"path":"a.txt"}})
        );
        // Both tool results merged into one user message, error images after the results.
        let r = msgs[2]["content"].as_array().unwrap();
        assert_eq!(msgs[2]["role"], "user");
        assert_eq!(
            r[0],
            json!({"type":"tool_result","tool_use_id":"toolu_1","content":"file a","is_error":false})
        );
        assert_eq!(r[1]["tool_use_id"], "toolu_2");
        assert_eq!(r[1]["is_error"], true);
        assert_eq!(
            r[1]["content"],
            "boom\n(image attached after the tool results)"
        );
        assert_eq!(
            r[2]["text"],
            "Images from the error result of tool call toolu_2 (read):"
        );
        assert_eq!(r[3]["type"], "image");
        assert_eq!(r[3]["cache_control"], json!({"type":"ephemeral"}));
        let h: std::collections::HashMap<_, _> = req.headers.iter().cloned().collect();
        assert_eq!(h["x-api-key"], "sk-ant-api-test");
        assert_eq!(h["anthropic-version"], "2023-06-01");
        assert_eq!(h["anthropic-beta"], INTERLEAVED_THINKING_BETA);
    }

    #[test]
    fn claude_56_effort_and_cost() {
        use ThinkingLevel::*;
        let ctx = normalize_context("", &[], vec![Message::User(UserMessage::new("hi"))]);
        for (family, price) in [("opus", 4.0), ("sonnet", 2.0)] {
            let mut m =
                crate::models::get_model("anthropic", &format!("claude-{family}-5-6")).unwrap();
            assert_eq!((m.context_window, m.max_tokens), (1_000_000, 128_000));
            assert_eq!(
                (
                    m.cost.input,
                    m.cost.output,
                    m.cost.cache_read,
                    m.cost.cache_write
                ),
                (price, price * 5.0, price / 20.0, price * 1.25)
            );
            assert_eq!(
                m.supported_thinking_levels(),
                [Low, Medium, High, Xhigh, Max]
            );
            for flag in [
                "supportsMidConvoSystemMessages",
                "supportsMidConvoToolChanges",
            ] {
                assert_eq!(m.compat_bool(flag), Some(true));
            }
            let req = build_request(&m, &ctx, &opts()).unwrap();
            assert_eq!(req.body["thinking"]["type"], "adaptive");
            m.id = format!("claude-{family}-5.6-20261221");
            m.compat = None;
            let mut o = opts();
            o.reasoning = Some(Max);
            let req = build_request(&m, &ctx, &o).unwrap();
            assert_eq!(req.provider_thinking_level.as_deref(), Some("max"));
        }
    }

    #[test]
    fn oauth_adaptive_and_effort() {
        let mut m = model();
        m.compat = Some(json!({"forceAdaptiveThinking": true}));
        let ctx = normalize_context(
            "sys",
            &[tool("bash")],
            vec![Message::User(UserMessage::new("hi"))],
        );
        let mut o = opts();
        o.api_key = Some("sk-ant-oat01-xyz".into());
        o.reasoning = Some(ThinkingLevel::Low);
        o.cache_retention = CacheRetention::Long;
        let req = build_request(&m, &ctx, &o).unwrap();
        let b = &req.body;
        assert_eq!(
            b["thinking"],
            json!({"type":"adaptive","display":"summarized"})
        );
        assert_eq!(b["output_config"], json!({"effort":"low"}));
        assert_eq!(
            b["system"][0]["text"],
            "You are Claude Code, Anthropic's official CLI for Claude."
        );
        assert_eq!(
            b["system"][1]["cache_control"],
            json!({"type":"ephemeral","ttl":"1h"})
        );
        assert_eq!(b["tools"][0]["name"], "Bash");
        assert_eq!(
            b["messages"][0]["content"],
            json!([{"type":"text","text":"hi","cache_control":{"type":"ephemeral","ttl":"1h"}}])
        );
        let h: std::collections::HashMap<_, _> = req.headers.iter().cloned().collect();
        assert_eq!(h["authorization"], "Bearer sk-ant-oat01-xyz");
        assert!(!h.contains_key("x-api-key"));
        assert_eq!(h["anthropic-beta"], "claude-code-20250219,oauth-2025-04-20");

        // Thinking off on a reasoning model: explicit disable.
        let mut o2 = opts();
        o2.reasoning = None;
        o2.temperature = Some(0.2);
        let req = build_request(&model(), &ctx, &o2).unwrap();
        assert_eq!(req.body["thinking"], json!({"type":"disabled"}));
        assert_eq!(req.body["temperature"], 0.2);

        // Mid-conversation effort markers.
        let mut m3 = model();
        m3.compat = Some(json!({"forceAdaptiveThinking": true, "supportsMidConvoEffort": true}));
        let mut prev = assistant_with(vec![Content::text("earlier")], &m3);
        prev.stop_reason = StopReason::Stop;
        prev.thinking_level = Some("medium".into());
        let ctx3 = normalize_context(
            "",
            &[],
            vec![
                Message::User(UserMessage::new("a")),
                Message::Assistant(prev),
                Message::User(UserMessage::new("b")),
            ],
        );
        let mut o3 = opts();
        o3.reasoning = Some(ThinkingLevel::High);
        let req = build_request(&m3, &ctx3, &o3).unwrap();
        let msgs = req.body["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 5);
        assert_eq!(
            msgs[1],
            json!({"role":"system","content":[],"output_config":{"effort":"medium"}})
        );
        assert_eq!(msgs[4]["output_config"]["effort"], "high");
        assert_eq!(req.body["output_config"], json!({"effort":"low"}));
        assert_eq!(req.provider_thinking_level.as_deref(), Some("high"));
    }

    #[test]
    fn missing_key_errors() {
        let ctx = normalize_context("", &[], vec![Message::User(UserMessage::new("hi"))]);
        let result = build_request(&model(), &ctx, &StreamOptions::default());
        assert_eq!(
            result.err().as_deref(),
            Some("No API key for provider: anthropic")
        );
    }

    fn recorded_sse() -> String {
        sse_body(&[
            (
                "message_start",
                json!({"type":"message_start","message":{"id":"msg_01","type":"message","role":"assistant","model":"claude-sonnet-4-5","content":[],"stop_reason":null,"usage":{"input_tokens":120,"output_tokens":1,"cache_read_input_tokens":1000,"cache_creation_input_tokens":50}}}),
            ),
            ("ping", json!({"type":"ping"})),
            (
                "content_block_start",
                json!({"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}),
            ),
            (
                "content_block_delta",
                json!({"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Let me "}}),
            ),
            (
                "content_block_delta",
                json!({"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"think."}}),
            ),
            (
                "content_block_delta",
                json!({"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"EqQBCgIYAhIM"}}),
            ),
            (
                "content_block_stop",
                json!({"type":"content_block_stop","index":0}),
            ),
            (
                "content_block_start",
                json!({"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}),
            ),
            (
                "content_block_delta",
                json!({"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Reading "}}),
            ),
            (
                "content_block_delta",
                json!({"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"the file."}}),
            ),
            (
                "content_block_stop",
                json!({"type":"content_block_stop","index":1}),
            ),
            (
                "content_block_start",
                json!({"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"toolu_01A","name":"read","input":{}}}),
            ),
            (
                "content_block_delta",
                json!({"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":""}}),
            ),
            (
                "content_block_delta",
                json!({"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\"path\": \"src/"}}),
            ),
            (
                "content_block_delta",
                json!({"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"main.rs\"}"}}),
            ),
            (
                "content_block_stop",
                json!({"type":"content_block_stop","index":2}),
            ),
            (
                "message_delta",
                json!({"type":"message_delta","delta":{"stop_reason":"tool_use","stop_sequence":null},"usage":{"output_tokens":89}}),
            ),
            ("message_stop", json!({"type":"message_stop"})),
        ])
    }

    #[tokio::test]
    async fn batch_31_message_stop_does_not_wait_for_eof() {
        let ctx = normalize_context("", &[], vec![Message::User(UserMessage::new("hi"))]);
        let server = serve(Canned::sse(recorded_sse()).hanging()).await;
        let mut m = model();
        m.base_url = server.base_url.clone();
        let stream = AnthropicProvider.stream(&m, &ctx, &opts());
        let msg = tokio::time::timeout(std::time::Duration::from_secs(2), stream.result())
            .await
            .unwrap();
        assert_eq!(msg.stop_reason, StopReason::ToolUse);
    }

    #[tokio::test]
    async fn strict_schema_rejection_retries_once_and_preserves_required_tools() {
        let server = serve_fn(|r| {
            if r.body["tools"][0]["strict"] == true {
                Canned::json(400, json!({"error":{"type":"invalid_request_error","message":
                    "property 'x-order' is not supported, because it is not a JSON Schema keyword. Remove it."}}).to_string())
            } else { Canned::sse(recorded_sse()) }
        }).await;
        let mut m = model();
        m.base_url = server.base_url.clone();
        m.compat = Some(json!({"supportsStrictTools":true}));
        let mut read = tool("read");
        read.parameters["required"] = json!([]);
        read.parameters["properties"]["path"]["x-order"] = json!(1);
        read.constrained_sampling = Some(constrained::PREFER_STRICT);
        let mut write = tool("write");
        write.constrained_sampling = Some(constrained::ConstrainedSampling::JsonSchema {
            strict: constrained::StrictPreference::Require,
        });
        let ctx = normalize_context(
            "",
            &[read, write],
            vec![Message::User(UserMessage::new("hi"))],
        );
        let mut o = opts();
        o.session_id = Some("schema-unsupported".into());
        let msg = AnthropicProvider.stream(&m, &ctx, &o).result().await;
        assert_eq!(
            msg.stop_reason,
            StopReason::ToolUse,
            "{:?}",
            msg.error_message
        );
        assert_eq!(
            msg.diagnostics[0]["details"]["reason"],
            "strict_tool_schema_unsupported"
        );
        let next = AnthropicProvider.stream(&m, &ctx, &o).result().await;
        assert!(next.diagnostics.is_empty());
        let requests = server.requests.lock().unwrap();
        assert_eq!(requests.len(), 3);
        let first = &requests[0].body["tools"];
        assert_eq!(first[0]["input_schema"]["required"], json!(["path"]));
        let retry = &requests[1].body["tools"];
        assert!(retry[0].get("strict").is_none());
        assert_eq!(retry[0]["input_schema"]["required"], json!([]));
        assert_eq!(retry[1]["strict"], true);
        assert_eq!(retry, &requests[2].body["tools"]);
        constrained::cleanup_session(o.session_id.as_deref());
    }

    #[tokio::test]
    async fn strict_rejection_without_session_cannot_loop() {
        let server = serve(Canned::json(
            400,
            json!({"error":{"type":"invalid_request_error",
            "message":"The compiled grammar is too large"}})
            .to_string(),
        ))
        .await;
        let mut m = model();
        m.base_url = server.base_url.clone();
        m.compat = Some(json!({"supportsStrictTools":true}));
        let mut read = tool("read");
        read.constrained_sampling = Some(constrained::PREFER_STRICT);
        let ctx = normalize_context("", &[read], vec![Message::User(UserMessage::new("hi"))]);
        let msg = AnthropicProvider.stream(&m, &ctx, &opts()).result().await;
        assert_eq!(msg.stop_reason, StopReason::Error);
        assert_eq!(server.requests.lock().unwrap().len(), 2);
        assert!(!constrained::have_strict_tools_been_rejected(None));
        assert_eq!(
            strict_rejection(r#"{"error":{"type":"other","message":"Too many strict tools ("}}"#),
            None
        );
    }

    #[tokio::test]
    async fn schema_failure_is_retryable_and_marks_only_sent_preferred_tools() {
        let server = serve(Canned::sse(sse_body(&[
            (
                "message_delta",
                json!({"type":"message_delta","delta":{"stop_reason":SCHEMA_FAILURE}}),
            ),
            ("message_stop", json!({"type":"message_stop"})),
        ])))
        .await;
        let mut m = model();
        m.base_url = server.base_url.clone();
        m.compat = Some(json!({"supportsStrictTools":true}));
        let mut o = opts();
        o.session_id = Some("enforcement-failed".into());
        let mut read = tool("read");
        read.constrained_sampling = Some(constrained::PREFER_STRICT);
        let ctx = normalize_context("", &[read], vec![Message::User(UserMessage::new("hi"))]);
        for sent in [true, false] {
            let msg = AnthropicProvider.stream(&m, &ctx, &o).result().await;
            assert_eq!(msg.stop_reason, StopReason::Error);
            assert!(crate::retry::is_retryable_assistant_error(&msg));
            assert_eq!(server.last().body["tools"][0]["strict"] == true, sent);
            assert_eq!(!msg.diagnostics.is_empty(), sent);
            if sent {
                assert_eq!(msg.diagnostics[0]["details"]["reason"], SCHEMA_FAILURE);
            }
        }
        constrained::cleanup_session(o.session_id.as_deref());
    }

    #[tokio::test]
    async fn streams_recorded_response() {
        let server = serve(Canned::sse(recorded_sse())).await;
        let mut m = model();
        m.base_url = server.base_url.clone();
        let ctx = normalize_context(
            "sys",
            &[tool("read")],
            vec![Message::User(UserMessage::new("read main"))],
        );
        let mut o = opts();
        o.session_id = Some("s1".into());
        let (types, msg) = collect(AnthropicProvider.stream(&m, &ctx, &o)).await;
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
                "done"
            ]
        );
        assert_eq!(msg.stop_reason, StopReason::ToolUse);
        assert_eq!(msg.raw_stop_reason.as_deref(), Some("tool_use"));
        assert_eq!(msg.response_id.as_deref(), Some("msg_01"));
        assert!(msg.response_model.is_none());
        match &msg.content[0] {
            Content::Thinking(t) => {
                assert_eq!(t.thinking, "Let me think.");
                assert_eq!(t.thinking_signature.as_deref(), Some("EqQBCgIYAhIM"));
            }
            other => panic!("{other:?}"),
        }
        assert_eq!(msg.text(), "Reading the file.");
        let tc = msg.tool_calls()[0];
        assert_eq!(tc.id, "toolu_01A");
        assert_eq!(tc.arguments, json!({"path": "src/main.rs"}));
        assert_eq!(msg.usage.input, 120);
        assert_eq!(msg.usage.output, 89);
        assert_eq!(msg.usage.cache_read, 1000);
        assert_eq!(msg.usage.cache_write, 50);
        assert_eq!(msg.usage.total_tokens, 120 + 89 + 1000 + 50);
        let expected = (120.0 * 3.0 + 89.0 * 15.0 + 1000.0 * 0.3 + 50.0 * 3.75) / 1e6;
        assert!((msg.usage.cost.total - expected).abs() < 1e-12);

        let req = server.last();
        assert_eq!(req.method, "POST");
        assert_eq!(req.path, "/v1/messages");
        assert_eq!(req.headers["x-api-key"], "sk-ant-api-test");
        assert_eq!(req.body["messages"][0]["content"][0]["text"], "read main");
    }

    #[tokio::test]
    async fn http_error_is_reported() {
        let server = serve(Canned::json(
            400,
            r#"{"type":"error","error":{"type":"invalid_request_error","message":"prompt is too long: 250000 tokens > 200000 maximum"}}"#,
        ))
        .await;
        let mut m = model();
        m.base_url = server.base_url.clone();
        let ctx = normalize_context("", &[], vec![Message::User(UserMessage::new("hi"))]);
        let (types, msg) = collect(AnthropicProvider.stream(&m, &ctx, &opts())).await;
        assert_eq!(types, vec!["error"]);
        assert_eq!(msg.stop_reason, StopReason::Error);
        assert_eq!(
            msg.error_message.as_deref(),
            Some("HTTP 400: context length exceeded")
        );
    }

    #[tokio::test]
    async fn stream_error_event_and_refusal() {
        let body = sse_body(&[
            (
                "message_start",
                json!({"type":"message_start","message":{"id":"msg_2","model":"claude-sonnet-4-5","usage":{"input_tokens":5,"output_tokens":0}}}),
            ),
            (
                "error",
                json!({"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}),
            ),
        ]);
        let server = serve(Canned::sse(body)).await;
        let mut m = model();
        m.base_url = server.base_url.clone();
        let ctx = normalize_context("", &[], vec![Message::User(UserMessage::new("hi"))]);
        let msg = AnthropicProvider.stream(&m, &ctx, &opts()).result().await;
        assert_eq!(msg.stop_reason, StopReason::Error);
        assert!(msg.error_message.unwrap().contains("Overloaded"));

        let body = sse_body(&[
            (
                "message_start",
                json!({"type":"message_start","message":{"id":"msg_3","model":"claude-sonnet-4-5","usage":{"input_tokens":5,"output_tokens":0}}}),
            ),
            (
                "message_delta",
                json!({"type":"message_delta","delta":{"stop_reason":"refusal","stop_details":{"explanation":"Nope"}},"usage":{"output_tokens":1}}),
            ),
            ("message_stop", json!({"type":"message_stop"})),
        ]);
        let server = serve(Canned::sse(body)).await;
        m.base_url = server.base_url.clone();
        let msg = AnthropicProvider.stream(&m, &ctx, &opts()).result().await;
        assert_eq!(msg.stop_reason, StopReason::Error);
        assert_eq!(
            msg.error_message.as_deref(),
            Some("The model refused to complete the request")
        );
    }

    #[tokio::test]
    async fn cancellation_aborts() {
        let partial = sse_body(&[
            (
                "message_start",
                json!({"type":"message_start","message":{"id":"msg_4","model":"claude-sonnet-4-5","usage":{"input_tokens":5,"output_tokens":0}}}),
            ),
            (
                "content_block_start",
                json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}),
            ),
            (
                "content_block_delta",
                json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"partial"}}),
            ),
        ]);
        let server = serve(Canned::sse(partial).hanging()).await;
        let mut m = model();
        m.base_url = server.base_url.clone();
        let ctx = normalize_context("", &[], vec![Message::User(UserMessage::new("hi"))]);
        let o = opts();
        let mut s = AnthropicProvider.stream(&m, &ctx, &o);
        loop {
            let ev = s.next().await.expect("stream ended early");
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
