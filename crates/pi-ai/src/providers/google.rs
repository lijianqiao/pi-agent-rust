//! `google-generative-ai` API: Gemini `streamGenerateContent` over SSE.
//!
//! Port of `packages/ai/src/api/google-generative-ai.ts` and `google-shared.ts`. The TS version
//! goes through the `@google/genai` SDK; this talks to the REST endpoint directly with the same
//! request shape.

use super::common::*;
use crate::cost::calculate_cost;
use crate::provider::{base_url, finalize_payload, ApiProvider, StreamOptions, ToolChoice};
use crate::stream::{AssistantStream, StreamWriter};
use crate::transcript::collapse;
use crate::types::*;
use once_cell::sync::Lazy;
use regex::Regex;
use serde_json::{json, Map, Value};
use std::sync::atomic::{AtomicU64, Ordering};

pub const GOOGLE_GENERATIVE_AI_API: &str = "google-generative-ai";
const DEFAULT_BASE_URL: &str = "https://generativelanguage.googleapis.com/v1beta";

/// Counter for generated tool call ids (`{name}_{ms}_{n}`).
static TOOL_CALL_COUNTER: AtomicU64 = AtomicU64::new(0);

use crate::google_compat::{self, gemini_major_version};
pub use crate::google_compat::{
    requires_tool_call_id_by_id as requires_tool_call_id, uses_google_thinking_level,
};
static BASE64_SIGNATURE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"^[A-Za-z0-9+/_-]+={0,2}$").unwrap());

fn supports_multimodal_function_response(model_id: &str) -> bool {
    gemini_major_version(model_id).is_none_or(|v| v >= 3)
}

/// Resolve a pi level (through `thinkingLevelMap`) to one of minimal/low/medium/high/xhigh.
fn resolve_google_thinking_level(
    model: &Model,
    level: ThinkingLevel,
) -> Result<&'static str, String> {
    let entry = level_map_entry(model, level.as_str());
    let resolved = match entry {
        Some(Some(s)) => s.to_lowercase(),
        _ => level.as_str().to_string(),
    };
    match resolved.as_str() {
        "minimal" => Ok("minimal"),
        "low" => Ok("low"),
        "medium" => Ok("medium"),
        "high" => Ok("high"),
        "xhigh" => Ok("xhigh"),
        _ => {
            let mapped = match entry {
                Some(Some(s)) => s.to_string(),
                Some(None) => "null".to_string(),
                None => "undefined".to_string(),
            };
            Err(format!(
                "Unsupported Google thinking level mapping for {}/{}: {} -> {}",
                model.provider,
                model.id,
                level.as_str(),
                mapped
            ))
        }
    }
}

fn to_google_thinking_level(level: &str) -> String {
    level.to_uppercase()
}

/// Token budget for `thinkingBudget` models: custom budgets, then per-model defaults, else -1 (dynamic).
fn google_budget(model: &Model, resolved: &str, budgets: Option<&ThinkingBudgets>) -> i64 {
    let level = if resolved == "xhigh" {
        "high"
    } else {
        resolved
    };
    let custom = budgets.and_then(|b| match level {
        "minimal" => b.minimal,
        "low" => b.low,
        "medium" => b.medium,
        _ => b.high,
    });
    if let Some(c) = custom {
        return c as i64;
    }
    let table: [i64; 4] = if model.id.contains("2.5-pro") {
        [128, 2048, 8192, 32768]
    } else if model.id.contains("2.5-flash-lite") {
        [512, 2048, 8192, 24576]
    } else if model.id.contains("2.5-flash") {
        [128, 2048, 8192, 24576]
    } else {
        return -1;
    };
    match level {
        "minimal" => table[0],
        "low" => table[1],
        "medium" => table[2],
        _ => table[3],
    }
}

fn disabled_thinking_config(model: &Model) -> Result<Value, String> {
    if !uses_google_thinking_level(model) {
        return Ok(json!({"thinkingBudget": 0}));
    }
    let fallback = model.clamp_thinking_level(ThinkingLevel::Off);
    if fallback == ThinkingLevel::Off {
        return Ok(json!({"thinkingBudget": 0}));
    }
    let resolved = resolve_google_thinking_level(model, fallback)?;
    Ok(json!({"thinkingLevel": to_google_thinking_level(resolved)}))
}

fn is_valid_thought_signature(sig: Option<&str>) -> bool {
    match sig {
        Some(s) if !s.is_empty() => s.len() % 4 == 0 && BASE64_SIGNATURE.is_match(s),
        _ => false,
    }
}

fn resolve_thought_signature(same: bool, sig: Option<&str>) -> Option<String> {
    (same && is_valid_thought_signature(sig)).then(|| sig.unwrap_or_default().to_string())
}

fn inline_data(img: &ImageContent) -> Value {
    json!({"inlineData": {"mimeType": img.mime_type, "data": img.data}})
}

/// Convert the collapsed transcript to Gemini `contents`.
fn convert_messages(model: &Model, messages: &[Message]) -> Vec<Value> {
    let needs_id = google_compat::requires_tool_call_id(model);
    let normalize = |id: &str, _src: &AssistantMessage| -> String {
        if !needs_id {
            return id.to_string();
        }
        let s: String = id
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        take_chars(&s, 64)
    };
    let transformed = transform_messages(messages, model, Some(&normalize));
    let mut contents: Vec<Value> = vec![];
    let mut response_index = None;
    for msg in &transformed {
        if !matches!(msg, Message::ToolResult(_)) {
            response_index = None;
        }
        match msg {
            Message::System(_) => {}
            Message::User(u) => {
                let parts: Vec<Value> = match &u.content {
                    MessageContent::Text(s) => vec![json!({"text": s})],
                    MessageContent::Blocks(b) => b
                        .iter()
                        .filter_map(|c| match c {
                            Content::Text(t) => Some(json!({"text": t.text})),
                            Content::Image(i) => Some(inline_data(i)),
                            _ => None,
                        })
                        .collect(),
                };
                if parts.is_empty() {
                    continue;
                }
                contents.push(json!({"role": "user", "parts": parts}));
            }
            Message::Assistant(a) => {
                let same = a.provider == model.provider && a.model == model.id;
                let mut parts: Vec<Value> = vec![];
                for block in &a.content {
                    match block {
                        Content::Text(t) => {
                            let sig = resolve_thought_signature(same, t.text_signature.as_deref());
                            if t.text.trim().is_empty() && sig.is_none() {
                                continue;
                            }
                            let mut p = json!({"text": t.text});
                            if let Some(s) = sig {
                                p["thoughtSignature"] = json!(s);
                            }
                            parts.push(p);
                        }
                        Content::Thinking(t) => {
                            if same {
                                let sig = resolve_thought_signature(
                                    same,
                                    t.thinking_signature.as_deref(),
                                );
                                if t.thinking.trim().is_empty() && sig.is_none() {
                                    continue;
                                }
                                let mut p = json!({"thought": true, "text": t.thinking});
                                if let Some(s) = sig {
                                    p["thoughtSignature"] = json!(s);
                                }
                                parts.push(p);
                            } else {
                                if t.thinking.trim().is_empty() {
                                    continue;
                                }
                                parts.push(json!({"text": t.thinking}));
                            }
                        }
                        Content::ToolCall(tc) => {
                            let sig =
                                resolve_thought_signature(same, tc.thought_signature.as_deref());
                            let args = if tc.arguments.is_object() {
                                tc.arguments.clone()
                            } else {
                                json!({})
                            };
                            let mut fc = json!({"name": tc.name, "args": args});
                            if needs_id {
                                fc["id"] = json!(tc.id);
                            }
                            let mut p = json!({"functionCall": fc});
                            if let Some(s) = sig {
                                p["thoughtSignature"] = json!(s);
                            }
                            parts.push(p);
                        }
                        Content::Image(_) => {}
                    }
                }
                if parts.is_empty() {
                    continue;
                }
                contents.push(json!({"role": "model", "parts": parts}));
            }
            Message::ToolResult(r) => {
                let text = r
                    .content
                    .iter()
                    .filter_map(|c| match c {
                        Content::Text(t) => Some(t.text.as_str()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                let images: Vec<&ImageContent> = if model.supports_images() {
                    images_of(&r.content)
                } else {
                    vec![]
                };
                let has_text = !text.trim().is_empty();
                let has_images = !images.is_empty();
                let multimodal = supports_multimodal_function_response(&model.id);
                let value = if has_text {
                    text
                } else if has_images {
                    "(see attached image)".to_string()
                } else {
                    String::new()
                };
                let image_parts: Vec<Value> = images.iter().map(|i| inline_data(i)).collect();
                let mut fr = Map::new();
                fr.insert("name".into(), json!(r.tool_name));
                fr.insert(
                    "response".into(),
                    if r.is_error {
                        json!({"error": value})
                    } else {
                        json!({"output": value})
                    },
                );
                if has_images && multimodal {
                    fr.insert("parts".into(), Value::Array(image_parts.clone()));
                }
                if needs_id {
                    fr.insert("id".into(), json!(r.tool_call_id));
                }
                let part = json!({"functionResponse": Value::Object(fr)});
                // All function responses of one turn go in a single user turn.
                let index = *response_index.get_or_insert_with(|| {
                    contents.push(json!({"role": "user", "parts": []}));
                    contents.len() - 1
                });
                if let Some(parts) = contents[index]["parts"].as_array_mut() {
                    parts.push(part);
                }
                if has_images && !multimodal {
                    let mut parts = vec![json!({"text": "Tool result image:"})];
                    parts.extend(image_parts);
                    contents.push(json!({"role": "user", "parts": parts}));
                }
            }
        }
    }
    contents
}

const SCHEMA_NAME_MAPS: [&str; 6] = [
    "properties",
    "patternProperties",
    "$defs",
    "definitions",
    "dependentSchemas",
    "dependencies",
];
const SCHEMA_SUBSCHEMAS: [&str; 16] = [
    "additionalProperties",
    "unevaluatedProperties",
    "propertyNames",
    "items",
    "prefixItems",
    "additionalItems",
    "unevaluatedItems",
    "contains",
    "allOf",
    "anyOf",
    "oneOf",
    "not",
    "if",
    "then",
    "else",
    "contentSchema",
];

/// Rewrite string/number `const` to a single-value `enum` (Gemini ignores `const`).
pub fn rewrite_const_as_enum(schema: &Value, is_name_map: bool) -> Value {
    match schema {
        Value::Array(items) => Value::Array(
            items
                .iter()
                .map(|i| rewrite_const_as_enum(i, false))
                .collect(),
        ),
        Value::Object(obj) => {
            let mut out = Map::new();
            for (k, v) in obj {
                let nv = if is_name_map || SCHEMA_SUBSCHEMAS.contains(&k.as_str()) {
                    rewrite_const_as_enum(v, false)
                } else if SCHEMA_NAME_MAPS.contains(&k.as_str()) {
                    rewrite_const_as_enum(v, true)
                } else {
                    v.clone()
                };
                out.insert(k.clone(), nv);
            }
            if !is_name_map && !out.contains_key("enum") {
                if let Some(c) = out
                    .get("const")
                    .filter(|c| c.is_string() || c.is_number())
                    .cloned()
                {
                    out.remove("const");
                    out.insert("enum".into(), json!([c]));
                }
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

fn convert_tools(tools: &[Tool]) -> Value {
    let decls: Vec<Value> = tools
        .iter()
        .map(|t| json!({"name": t.name, "description": t.description, "parametersJsonSchema": rewrite_const_as_enum(&t.parameters, false)}))
        .collect();
    json!([{"functionDeclarations": decls}])
}

/// A fully built request.
#[derive(Clone)]
pub struct GoogleRequest {
    pub url: String,
    pub headers: Vec<(String, String)>,
    pub body: Value,
}

/// Build the REST request for a model, transcript and options (no network).
pub fn build_request(
    model: &Model,
    context: &Context,
    options: &StreamOptions,
) -> Result<GoogleRequest, String> {
    let Some(key) = api_key(options) else {
        return Err(no_api_key_error(model));
    };
    let body = build_body(model, context, options)?;
    let model_path = if model.id.starts_with("models/") || model.id.starts_with("tunedModels/") {
        model.id.clone()
    } else {
        format!("models/{}", model.id)
    };
    Ok(GoogleRequest {
        url: format!(
            "{}/{}:streamGenerateContent?alt=sse",
            base_url(model, DEFAULT_BASE_URL),
            model_path
        ),
        headers: vec![("x-goog-api-key".into(), key)],
        body,
    })
}

pub(super) fn build_body(
    model: &Model,
    context: &Context,
    options: &StreamOptions,
) -> Result<Value, String> {
    let collapsed = collapse(context);
    let mut body = Map::new();
    body.insert(
        "contents".into(),
        Value::Array(convert_messages(model, &collapsed.messages)),
    );
    if !collapsed.system_prompt.is_empty() {
        body.insert(
            "systemInstruction".into(),
            json!({"parts": [{"text": collapsed.system_prompt}]}),
        );
    }
    if !collapsed.tools.is_empty() {
        body.insert("tools".into(), convert_tools(&collapsed.tools));
        if options.tool_choice == ToolChoice::None {
            body.insert(
                "toolConfig".into(),
                json!({"functionCallingConfig": {"mode": "NONE"}}),
            );
        }
    }
    let mut gen = Map::new();
    if let Some(t) = options.temperature {
        gen.insert("temperature".into(), json!(t));
    }
    let max_tokens = base_max_tokens(model, context, options);
    if max_tokens > 0 {
        gen.insert("maxOutputTokens".into(), json!(max_tokens));
    }
    if model.reasoning {
        let thinking = match clamped_reasoning(model, options) {
            Some(level) => {
                let resolved = resolve_google_thinking_level(model, level)?;
                if uses_google_thinking_level(model) {
                    json!({"includeThoughts": true, "thinkingLevel": to_google_thinking_level(resolved)})
                } else {
                    json!({"includeThoughts": true, "thinkingBudget": google_budget(model, resolved, options.thinking_budgets.as_ref())})
                }
            }
            None => disabled_thinking_config(model)?,
        };
        gen.insert("thinkingConfig".into(), thinking);
    }
    if !gen.is_empty() {
        body.insert("generationConfig".into(), Value::Object(gen));
    }
    Ok(Value::Object(body))
}

// ---------------------------------------------------------------------------
// Streaming
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq)]
enum Current {
    None,
    Text,
    Thinking,
}

fn map_finish_reason(reason: &str) -> Option<StopReason> {
    match reason {
        "STOP" => Some(StopReason::Stop),
        "MAX_TOKENS" | "CONTINUATION" => Some(StopReason::Length),
        _ => None,
    }
}

fn prompt_block_error(feedback: &Value) -> String {
    let mut details = vec![format!(
        "Google prompt blocked: {}",
        feedback
            .get("blockReason")
            .and_then(|b| b.as_str())
            .unwrap_or("unknown reason")
    )];
    if let Some(m) = feedback
        .get("blockReasonMessage")
        .and_then(|m| m.as_str())
        .filter(|s| !s.is_empty())
    {
        details.push(m.to_string());
    }
    if let Some(ratings) = feedback.get("safetyRatings").and_then(|r| r.as_array()) {
        let list: Vec<String> = ratings
            .iter()
            .filter_map(|r| {
                let cat = r
                    .get("category")
                    .and_then(|c| c.as_str())
                    .filter(|s| !s.is_empty())?;
                Some(
                    match r
                        .get("probability")
                        .and_then(|p| p.as_str())
                        .filter(|s| !s.is_empty())
                    {
                        Some(p) => format!("{cat} ({p})"),
                        None => cat.to_string(),
                    },
                )
            })
            .collect();
        if !list.is_empty() {
            details.push(format!(
                "Safety rating{}: {}",
                if list.len() == 1 { "" } else { "s" },
                list.join(", ")
            ));
        }
    }
    details.join(". ")
}

struct State<'a> {
    model: &'a Model,
    current: Current,
    chunks: usize,
    prompt_block: Option<String>,
    stop: Option<Result<StopReason, String>>,
}

impl State<'_> {
    fn close_current(&mut self, w: &mut StreamWriter) {
        if self.current != Current::None {
            w.end_block();
            self.current = Current::None;
        }
    }

    fn handle_chunk(&mut self, w: &mut StreamWriter, chunk: &Value) -> Result<(), String> {
        if let Some(err) = chunk.get("error") {
            return Err(json_error_message(chunk).unwrap_or_else(|| err.to_string()));
        }
        self.chunks += 1;
        if let Some(fb) = chunk
            .get("promptFeedback")
            .filter(|f| f.get("blockReason").is_some())
        {
            if self.prompt_block.is_none() {
                self.prompt_block = Some(prompt_block_error(fb));
            }
        }
        if w.partial.response_id.is_none() {
            if let Some(id) = chunk
                .get("responseId")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
            {
                w.partial.response_id = Some(id.to_string());
            }
        }
        if let Some(mv) = chunk
            .get("modelVersion")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
        {
            if mv != self.model.id && w.partial.response_model.is_none() {
                w.partial.response_model = Some(mv.to_string());
            }
        }
        let candidate = chunk.pointer("/candidates/0");
        if let Some(parts) = candidate
            .and_then(|c| c.pointer("/content/parts"))
            .and_then(|p| p.as_array())
        {
            for part in parts {
                let sig = part
                    .get("thoughtSignature")
                    .and_then(|s| s.as_str())
                    .filter(|s| !s.is_empty());
                if let Some(text) = part.get("text").and_then(|t| t.as_str()) {
                    let thinking = part.get("thought").and_then(|t| t.as_bool()) == Some(true);
                    let want = if thinking {
                        Current::Thinking
                    } else {
                        Current::Text
                    };
                    if self.current != want {
                        self.close_current(w);
                        if thinking {
                            w.thinking_start();
                        } else {
                            w.text_start();
                        }
                        self.current = want;
                    }
                    if thinking {
                        w.thinking_delta(text);
                        if let Some(s) = sig {
                            w.set_thinking_signature(s.to_string(), false);
                        }
                    } else {
                        w.text_delta(text);
                        if let Some(s) = sig {
                            w.set_text_signature(s.to_string());
                        }
                    }
                }
                if let Some(fc) = part.get("functionCall") {
                    self.close_current(w);
                    let name = fc.get("name").and_then(|n| n.as_str()).unwrap_or("");
                    let provided = fc
                        .get("id")
                        .and_then(|i| i.as_str())
                        .filter(|s| !s.is_empty());
                    let duplicate = provided.is_some_and(|p| {
                        w.partial
                            .content
                            .iter()
                            .any(|c| matches!(c, Content::ToolCall(tc) if tc.id == p))
                    });
                    let id = match provided {
                        Some(p) if !duplicate => p.to_string(),
                        _ => format!(
                            "{name}_{}_{}",
                            now_ms(),
                            TOOL_CALL_COUNTER.fetch_add(1, Ordering::Relaxed) + 1
                        ),
                    };
                    let args = fc
                        .get("args")
                        .filter(|a| a.is_object())
                        .cloned()
                        .unwrap_or_else(|| json!({}));
                    w.toolcall_complete(&id, name, args, sig.map(String::from));
                }
            }
        }
        if let Some(reason) = candidate
            .and_then(|c| c.get("finishReason"))
            .and_then(|r| r.as_str())
        {
            w.partial.raw_stop_reason = Some(reason.to_string());
            self.stop = Some(match map_finish_reason(reason) {
                Some(StopReason::Stop)
                    if w.partial
                        .content
                        .iter()
                        .any(|c| matches!(c, Content::ToolCall(_))) =>
                {
                    Ok(StopReason::ToolUse)
                }
                Some(r) => Ok(r),
                None => Err(format!("Provider stopped with: {reason}")),
            });
        }
        if let Some(u) = chunk.get("usageMetadata").filter(|u| u.is_object()) {
            let g = |k: &str| u.get(k).and_then(|v| v.as_u64()).unwrap_or(0);
            let cached = g("cachedContentTokenCount");
            let thoughts = g("thoughtsTokenCount");
            w.partial.usage = Usage {
                input: g("promptTokenCount").saturating_sub(cached),
                output: g("candidatesTokenCount") + thoughts,
                cache_read: cached,
                cache_write: 0,
                reasoning: Some(thoughts),
                total_tokens: g("totalTokenCount"),
                cost: Default::default(),
            };
            calculate_cost(self.model, &mut w.partial.usage);
        }
        Ok(())
    }
}

pub(super) async fn run(
    model: &Model,
    req: GoogleRequest,
    options: &StreamOptions,
    w: &mut StreamWriter,
) -> Result<StopReason, String> {
    let body = finalize_payload(req.body.clone(), options);
    let mut state = State {
        model,
        current: Current::None,
        chunks: 0,
        prompt_block: None,
        stop: None,
    };
    let mut started = false;
    post_and_stream_sse(&req.url, req.headers.clone(), &body, model, options, |ev| {
        if !started {
            started = true;
            w.start();
        }
        let data = ev.data.trim();
        if data.is_empty() || data == "[DONE]" {
            return Ok(Flow::Continue);
        }
        let chunk: Value = serde_json::from_str(data)
            .map_err(|e| format!("Could not parse Google stream chunk: {e}; data={data}"))?;
        state.handle_chunk(w, &chunk)?;
        Ok(Flow::Continue)
    })
    .await?;
    state.close_current(w);
    match state.stop.take() {
        Some(r) => r,
        None => {
            if let Some(e) = state.prompt_block.take() {
                return Err(e);
            }
            let label = if state.chunks == 1 { "chunk" } else { "chunks" };
            Err(format!(
                "Google stream ended without a finish reason after receiving {} {label}",
                state.chunks
            ))
        }
    }
}

/// The `google-generative-ai` provider.
#[derive(Debug, Clone, Default)]
pub struct GoogleProvider;

impl GoogleProvider {
    pub fn new() -> Self {
        GoogleProvider
    }
}

impl ApiProvider for GoogleProvider {
    fn api(&self) -> &str {
        GOOGLE_GENERATIVE_AI_API
    }

    fn stream(&self, model: &Model, context: &Context, options: &StreamOptions) -> AssistantStream {
        let req = match build_request(model, context, options) {
            Ok(r) => r,
            Err(e) => return AssistantStream::error(model, e),
        };
        let (mut w, stream) = AssistantStream::channel(model);
        w.partial.stop_reason = StopReason::Pending;
        let model = model.clone();
        let options = options.clone();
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

    fn model(id: &str) -> Model {
        let mut m = Model::new(
            id,
            GOOGLE_GENERATIVE_AI_API,
            "google",
            "https://generativelanguage.googleapis.com/v1beta",
        );
        m.reasoning = true;
        m.input = vec!["text".into(), "image".into()];
        m.cost.input = 0.3;
        m.cost.output = 2.5;
        m.cost.cache_read = 0.075;
        m.max_tokens = 65536;
        m.context_window = 1_048_576;
        m
    }

    fn opts() -> StreamOptions {
        StreamOptions {
            api_key: Some("g-key".into()),
            ..Default::default()
        }
    }

    fn tool() -> Tool {
        Tool {
            constrained_sampling: None,
            name: "read".into(),
            description: "Read a file".into(),
            parameters: json!({"type":"object","properties":{"path":{"type":"string"},"mode":{"const":"text"}},"required":["path"]}),
        }
    }

    const SIG: &str = "c2lnbmF0dXJl";

    fn history(m: &Model) -> Vec<Message> {
        let prev = AssistantMessage {
            content: vec![
                Content::Thinking(ThinkingContent {
                    thinking: "plan".into(),
                    thinking_signature: Some(SIG.into()),
                    redacted: None,
                }),
                Content::Text(TextContent {
                    text: "".into(),
                    text_signature: Some("not base64!".into()),
                }),
                Content::ToolCall(ToolCall {
                    id: "call/1".into(),
                    name: "read".into(),
                    arguments: json!({"path":"a.png"}),
                    thought_signature: Some(SIG.into()),
                    namespace: None,
                    arguments_error: None,
                }),
                Content::ToolCall(ToolCall {
                    id: "call2".into(),
                    name: "read".into(),
                    arguments: json!({"path":"b"}),
                    thought_signature: None,
                    namespace: None,
                    arguments_error: None,
                }),
            ],
            api: m.api.clone(),
            provider: m.provider.clone(),
            model: m.id.clone(),
            stop_reason: StopReason::ToolUse,
            ..Default::default()
        };
        vec![
            Message::User(UserMessage::new("look")),
            Message::Assistant(prev),
            Message::ToolResult(ToolResultMessage {
                tool_call_id: "call/1".into(),
                tool_name: "read".into(),
                content: vec![Content::Image(ImageContent {
                    data: "AAAA".into(),
                    mime_type: "image/png".into(),
                })],
                details: None,
                is_error: false,
                timestamp: 1,
                duration_ms: None,
            }),
            Message::ToolResult(ToolResultMessage {
                tool_call_id: "call2".into(),
                tool_name: "read".into(),
                content: vec![Content::text("missing")],
                details: None,
                is_error: true,
                timestamp: 1,
                duration_ms: None,
            }),
        ]
    }

    #[test]
    fn request_body_conversion_gemini_25() {
        let m = model("gemini-2.5-flash");
        let ctx = normalize_context("Be brief.", &[tool()], history(&m));
        let mut o = opts();
        o.reasoning = Some(ThinkingLevel::Medium);
        o.temperature = Some(0.5);
        o.max_tokens = Some(1000);
        let req = build_request(&m, &ctx, &o).unwrap();
        assert_eq!(req.url, "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse");
        assert_eq!(
            req.headers,
            vec![("x-goog-api-key".to_string(), "g-key".to_string())]
        );
        let b = &req.body;
        assert_eq!(
            b["systemInstruction"],
            json!({"parts":[{"text":"Be brief."}]})
        );
        assert_eq!(
            b["generationConfig"],
            json!({"temperature":0.5,"maxOutputTokens":1000,"thinkingConfig":{"includeThoughts":true,"thinkingBudget":8192}})
        );
        assert_eq!(
            b["tools"][0]["functionDeclarations"][0],
            json!({"name":"read","description":"Read a file","parametersJsonSchema":{"type":"object","properties":{"path":{"type":"string"},"mode":{"enum":["text"]}},"required":["path"]}})
        );
        assert!(b.get("toolConfig").is_none());
        let c = b["contents"].as_array().unwrap();
        assert_eq!(c[0], json!({"role":"user","parts":[{"text":"look"}]}));
        // Invalid text signature + empty text is dropped; valid signatures are kept; no ids for 2.5.
        assert_eq!(
            c[1],
            json!({"role":"model","parts":[
                {"thought":true,"text":"plan","thoughtSignature":SIG},
                {"functionCall":{"name":"read","args":{"path":"a.png"}},"thoughtSignature":SIG},
                {"functionCall":{"name":"read","args":{"path":"b"}}}
            ]})
        );
        // Both responses merged into one user turn; Gemini < 3 gets images in a separate turn.
        assert_eq!(
            c[2],
            json!({"role":"user","parts":[
                {"functionResponse":{"name":"read","response":{"output":"(see attached image)"}}},
                {"functionResponse":{"name":"read","response":{"error":"missing"}}}
            ]})
        );
        assert_eq!(
            c[3],
            json!({"role":"user","parts":[{"text":"Tool result image:"},{"inlineData":{"mimeType":"image/png","data":"AAAA"}}]})
        );
        assert_eq!(c.len(), 4);

        // Reasoning off on a budget model.
        let mut o = opts();
        o.tool_choice = ToolChoice::None;
        let req = build_request(&m, &ctx, &o).unwrap();
        assert_eq!(
            req.body["generationConfig"]["thinkingConfig"],
            json!({"thinkingBudget":0})
        );
        assert_eq!(
            req.body["toolConfig"],
            json!({"functionCallingConfig":{"mode":"NONE"}})
        );
    }

    #[test]
    fn request_body_respects_compat_flags_for_unversioned_model() {
        let mut m = model("gemini-helium");
        m.compat = Some(json!({"thinkingConfig":"level","requiresToolCallId":true}));
        let mut o = opts();
        o.reasoning = Some(ThinkingLevel::High);
        for api in [GOOGLE_GENERATIVE_AI_API, "google-vertex"] {
            m.api = api.into();
            let ctx = normalize_context("", &[tool()], history(&m));
            let body = if api == GOOGLE_GENERATIVE_AI_API {
                build_request(&m, &ctx, &o).unwrap().body
            } else {
                build_body(&m, &ctx, &o).unwrap()
            };
            let config = &body["generationConfig"]["thinkingConfig"];
            assert_eq!(config["thinkingLevel"], "HIGH");
            assert!(config.get("thinkingBudget").is_none());
            assert_eq!(
                body["contents"][1]["parts"][1]["functionCall"]["id"],
                "call/1"
            );
            assert_eq!(
                body["contents"][2]["parts"][0]["functionResponse"]["id"],
                "call/1"
            );
        }
    }

    #[test]
    fn request_body_conversion_gemini_3() {
        let mut m = model("gemini-3-pro-preview");
        let mut map = indexmap::IndexMap::new();
        map.insert("off".to_string(), None);
        map.insert("minimal".to_string(), None);
        m.thinking_level_map = Some(map);
        let ctx = normalize_context("", &[tool()], history(&m));
        let mut o = opts();
        o.reasoning = Some(ThinkingLevel::High);
        let req = build_request(&m, &ctx, &o).unwrap();
        assert!(req.body.get("systemInstruction").is_none());
        assert_eq!(
            req.body["generationConfig"]["thinkingConfig"],
            json!({"includeThoughts":true,"thinkingLevel":"HIGH"})
        );
        let c = req.body["contents"].as_array().unwrap();
        assert_eq!(c[1]["parts"][1]["functionCall"]["id"], "call/1");
        assert_eq!(
            c[2]["parts"][0],
            json!({"functionResponse":{"name":"read","response":{"output":"(see attached image)"},"parts":[{"inlineData":{"mimeType":"image/png","data":"AAAA"}}],"id":"call/1"}})
        );
        assert_eq!(c.len(), 3);
        // Off can't be sent: it clamps to the lowest supported level.
        let req = build_request(&m, &ctx, &opts()).unwrap();
        assert_eq!(
            req.body["generationConfig"]["thinkingConfig"],
            json!({"thinkingLevel":"LOW"})
        );
    }

    #[test]
    fn foreign_ids_are_normalized_and_signatures_dropped() {
        let m = model("gemini-3-flash");
        let foreign = AssistantMessage {
            content: vec![Content::ToolCall(ToolCall {
                id: "call_1|fc+x".into(),
                name: "read".into(),
                arguments: json!({}),
                thought_signature: Some(SIG.into()),
                namespace: None,
                arguments_error: None,
            })],
            api: "openai-responses".into(),
            provider: "openai".into(),
            model: "gpt-5".into(),
            stop_reason: StopReason::ToolUse,
            ..Default::default()
        };
        let ctx = normalize_context(
            "",
            &[],
            vec![
                Message::User(UserMessage::new("q")),
                Message::Assistant(foreign),
            ],
        );
        let req = build_request(&m, &ctx, &opts()).unwrap();
        let c = req.body["contents"].as_array().unwrap();
        assert_eq!(
            c[1]["parts"][0],
            json!({"functionCall":{"name":"read","args":{},"id":"call_1_fc_x"}})
        );
        assert_eq!(c[2]["parts"][0]["functionResponse"]["id"], "call_1_fc_x");
        assert_eq!(
            c[2]["parts"][0]["functionResponse"]["response"],
            json!({"error":"No result provided"})
        );
    }

    #[test]
    fn missing_key() {
        let ctx = normalize_context("", &[], vec![Message::User(UserMessage::new("q"))]);
        let result = build_request(&model("gemini-2.5-pro"), &ctx, &StreamOptions::default());
        assert_eq!(
            result.err().as_deref(),
            Some("No API key for provider: google")
        );
    }

    #[tokio::test]
    async fn streams_recorded_response() {
        let body = sse_body(&[
            (
                "",
                json!({"candidates":[{"content":{"parts":[{"text":"**Checking** the file","thought":true}],"role":"model"},"index":0}],"usageMetadata":{"promptTokenCount":120,"totalTokenCount":140,"thoughtsTokenCount":20},"modelVersion":"gemini-2.5-flash-001","responseId":"resp-abc"}),
            ),
            (
                "",
                json!({"candidates":[{"content":{"parts":[{"text":"I'll read it."}],"role":"model"},"index":0}],"modelVersion":"gemini-2.5-flash-001","responseId":"resp-abc"}),
            ),
            (
                "",
                json!({"candidates":[{"content":{"parts":[{"functionCall":{"name":"read","args":{"path":"README.md"}},"thoughtSignature":SIG}],"role":"model"},"finishReason":"STOP","index":0}],"usageMetadata":{"promptTokenCount":120,"candidatesTokenCount":30,"totalTokenCount":170,"cachedContentTokenCount":100,"thoughtsTokenCount":20},"modelVersion":"gemini-2.5-flash-001","responseId":"resp-abc"}),
            ),
        ]);
        let server = serve(Canned::sse(body)).await;
        let mut m = model("gemini-2.5-flash");
        m.base_url = server.base_url.clone();
        let ctx = normalize_context(
            "sys",
            &[tool()],
            vec![Message::User(UserMessage::new("read README"))],
        );
        let mut o = opts();
        o.reasoning = Some(ThinkingLevel::Low);
        let (types, msg) = collect(GoogleProvider.stream(&m, &ctx, &o)).await;
        assert_eq!(
            types,
            vec![
                "start",
                "thinking_start",
                "thinking_delta",
                "thinking_end",
                "text_start",
                "text_delta",
                "text_end",
                "toolcall_start",
                "toolcall_delta",
                "toolcall_end",
                "done"
            ]
        );
        assert_eq!(msg.stop_reason, StopReason::ToolUse);
        assert_eq!(msg.raw_stop_reason.as_deref(), Some("STOP"));
        assert_eq!(msg.response_id.as_deref(), Some("resp-abc"));
        assert_eq!(msg.response_model.as_deref(), Some("gemini-2.5-flash-001"));
        assert!(
            matches!(&msg.content[0], Content::Thinking(t) if t.thinking == "**Checking** the file")
        );
        assert_eq!(msg.text(), "I'll read it.");
        let tc = msg.tool_calls()[0];
        assert!(tc.id.starts_with("read_"), "{}", tc.id);
        assert_eq!(tc.arguments, json!({"path":"README.md"}));
        assert_eq!(tc.thought_signature.as_deref(), Some(SIG));
        assert_eq!(msg.usage.input, 20);
        assert_eq!(msg.usage.cache_read, 100);
        assert_eq!(msg.usage.output, 50);
        assert_eq!(msg.usage.reasoning, Some(20));
        assert_eq!(msg.usage.total_tokens, 170);
        let expected = (20.0 * 0.3 + 50.0 * 2.5 + 100.0 * 0.075) / 1e6;
        assert!((msg.usage.cost.total - expected).abs() < 1e-12);
        let req = server.last();
        assert_eq!(
            req.path,
            "/models/gemini-2.5-flash:streamGenerateContent?alt=sse"
        );
        assert_eq!(req.headers["x-goog-api-key"], "g-key");
        assert_eq!(
            req.body["generationConfig"]["thinkingConfig"]["thinkingBudget"],
            2048
        );
    }

    #[tokio::test]
    async fn errors_and_stop_reasons() {
        let ctx = normalize_context("", &[], vec![Message::User(UserMessage::new("hi"))]);
        let mut m = model("gemini-2.5-flash");

        let server = serve(Canned::json(400, r#"{"error":{"code":400,"message":"API key not valid. Please pass a valid API key.","status":"INVALID_ARGUMENT"}}"#)).await;
        m.base_url = server.base_url.clone();
        let msg = GoogleProvider.stream(&m, &ctx, &opts()).result().await;
        assert_eq!(msg.stop_reason, StopReason::Error);
        assert_eq!(
            msg.error_message.as_deref(),
            Some("HTTP 400: API key not valid. Please pass a valid API key.")
        );

        let body = sse_body(&[(
            "",
            json!({"candidates":[{"content":{"parts":[{"text":"long"}]},"finishReason":"MAX_TOKENS"}]}),
        )]);
        let server = serve(Canned::sse(body)).await;
        m.base_url = server.base_url.clone();
        let msg = GoogleProvider.stream(&m, &ctx, &opts()).result().await;
        assert_eq!(msg.stop_reason, StopReason::Length);
        assert_eq!(msg.text(), "long");

        let body = sse_body(&[(
            "",
            json!({"candidates":[{"content":{"parts":[]},"finishReason":"SAFETY"}]}),
        )]);
        let server = serve(Canned::sse(body)).await;
        m.base_url = server.base_url.clone();
        let msg = GoogleProvider.stream(&m, &ctx, &opts()).result().await;
        assert_eq!(
            msg.error_message.as_deref(),
            Some("Provider stopped with: SAFETY")
        );

        let body = sse_body(&[(
            "",
            json!({"promptFeedback":{"blockReason":"PROHIBITED_CONTENT","safetyRatings":[{"category":"HARM_CATEGORY_HARASSMENT","probability":"HIGH"}]}}),
        )]);
        let server = serve(Canned::sse(body)).await;
        m.base_url = server.base_url.clone();
        let msg = GoogleProvider.stream(&m, &ctx, &opts()).result().await;
        assert_eq!(msg.error_message.as_deref(), Some("Google prompt blocked: PROHIBITED_CONTENT. Safety rating: HARM_CATEGORY_HARASSMENT (HIGH)"));

        let body = sse_body(&[(
            "",
            json!({"candidates":[{"content":{"parts":[{"text":"x"}]}}]}),
        )]);
        let server = serve(Canned::sse(body)).await;
        m.base_url = server.base_url.clone();
        let msg = GoogleProvider.stream(&m, &ctx, &opts()).result().await;
        assert_eq!(
            msg.error_message.as_deref(),
            Some("Google stream ended without a finish reason after receiving 1 chunk")
        );
    }

    #[tokio::test]
    async fn cancellation_aborts() {
        let body = sse_body(&[(
            "",
            json!({"candidates":[{"content":{"parts":[{"text":"partial"}]}}]}),
        )]);
        let server = serve(Canned::sse(body).hanging()).await;
        let mut m = model("gemini-2.5-flash");
        m.base_url = server.base_url.clone();
        let ctx = normalize_context("", &[], vec![Message::User(UserMessage::new("hi"))]);
        let o = opts();
        let mut s = GoogleProvider.stream(&m, &ctx, &o);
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
