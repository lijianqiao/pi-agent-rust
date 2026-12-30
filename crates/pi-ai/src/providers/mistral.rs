//! `mistral-conversations` API: Mistral's native chat completions streaming endpoint.
//!
//! Port of `packages/ai/src/api/mistral-conversations.ts` (which talks to
//! `POST {baseUrl}/v1/chat/completions` with `stream: true`).

use super::common::*;
use crate::cost::calculate_cost;
use crate::provider::{
    base_url, finalize_payload, provider_post, ApiProvider, CacheRetention, StreamOptions,
    ToolChoice, ABORTED,
};
use crate::stream::{AssistantStream, StreamWriter};
use crate::transcript::collapse;
use crate::types::*;
use serde_json::{json, Map, Value};
use std::cell::RefCell;
use std::collections::HashMap;

pub const MISTRAL_CONVERSATIONS_API: &str = "mistral-conversations";
const DEFAULT_BASE_URL: &str = "https://api.mistral.ai";
const MISTRAL_TOOL_CALL_ID_LENGTH: usize = 9;

/// Mistral tool call ids are exactly 9 alphanumeric characters.
fn derive_tool_call_id(id: &str, attempt: usize) -> String {
    let normalized: String = id.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
    if attempt == 0 && normalized.chars().count() == MISTRAL_TOOL_CALL_ID_LENGTH {
        return normalized;
    }
    let seed_base = if normalized.is_empty() {
        id.to_string()
    } else {
        normalized
    };
    let seed = if attempt == 0 {
        seed_base
    } else {
        format!("{seed_base}:{attempt}")
    };
    short_hash(&seed)
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .take(MISTRAL_TOOL_CALL_ID_LENGTH)
        .collect()
}

/// Collision-free id normalizer for one request.
#[derive(Default)]
struct IdNormalizer {
    ids: RefCell<HashMap<String, String>>,
    owners: RefCell<HashMap<String, String>>,
}

impl IdNormalizer {
    fn normalize(&self, id: &str) -> String {
        if let Some(e) = self.ids.borrow().get(id) {
            return e.clone();
        }
        let mut attempt = 0;
        loop {
            let candidate = derive_tool_call_id(id, attempt);
            let owner = self.owners.borrow().get(&candidate).cloned();
            if owner.as_deref().is_none_or(|o| o == id) {
                self.ids
                    .borrow_mut()
                    .insert(id.to_string(), candidate.clone());
                self.owners
                    .borrow_mut()
                    .insert(candidate.clone(), id.to_string());
                return candidate;
            }
            attempt += 1;
        }
    }
}

fn tool_result_text(text: &str, has_images: bool, supports_images: bool, is_error: bool) -> String {
    let trimmed = text.trim();
    let prefix = if is_error { "[tool error] " } else { "" };
    if !trimmed.is_empty() {
        let suffix = if has_images && !supports_images {
            "\n[tool image omitted: model does not support images]"
        } else {
            ""
        };
        return format!("{prefix}{trimmed}{suffix}");
    }
    if has_images {
        if supports_images {
            return format!("{prefix}(see attached image)");
        }
        return format!("{prefix}(image omitted: model does not support images)");
    }
    format!("{prefix}(no tool output)")
}

fn to_chat_messages(
    system_prompt: &str,
    messages: &[Message],
    supports_images: bool,
) -> Vec<Value> {
    let mut out = vec![];
    if !system_prompt.is_empty() {
        out.push(json!({"role": "system", "content": system_prompt}));
    }
    for msg in messages {
        match msg {
            Message::System(_) => {}
            Message::User(u) => match &u.content {
                MessageContent::Text(s) => out.push(json!({"role": "user", "content": s})),
                MessageContent::Blocks(blocks) => {
                    let had_images = blocks.iter().any(|b| matches!(b, Content::Image(_)));
                    let content: Vec<Value> = blocks
                        .iter()
                        .filter_map(|b| match b {
                            Content::Text(t) => Some(json!({"type": "text", "text": t.text})),
                            Content::Image(i) if supports_images => {
                                Some(json!({"type": "image_url", "image_url": data_url(i)}))
                            }
                            _ => None,
                        })
                        .collect();
                    if !content.is_empty() {
                        out.push(json!({"role": "user", "content": content}));
                    } else if had_images && !supports_images {
                        out.push(json!({"role": "user", "content": "(image omitted: model does not support images)"}));
                    }
                }
            },
            Message::Assistant(a) => {
                let mut parts = vec![];
                let mut calls = vec![];
                for b in &a.content {
                    match b {
                        Content::Text(t) if !t.text.trim().is_empty() => {
                            parts.push(json!({"type": "text", "text": t.text}));
                        }
                        Content::Thinking(t) if !t.thinking.trim().is_empty() => {
                            parts.push(json!({"type": "thinking", "thinking": [{"type": "text", "text": t.thinking}]}));
                        }
                        Content::ToolCall(tc) => calls.push(json!({
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.name, "arguments": serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".into())},
                            "index": 0,
                        })),
                        _ => {}
                    }
                }
                if parts.is_empty() && calls.is_empty() {
                    continue;
                }
                let mut m = Map::new();
                m.insert("role".into(), json!("assistant"));
                m.insert("prefix".into(), json!(false));
                if !parts.is_empty() {
                    m.insert("content".into(), Value::Array(parts));
                }
                if !calls.is_empty() {
                    m.insert("tool_calls".into(), Value::Array(calls));
                }
                out.push(Value::Object(m));
            }
            Message::ToolResult(r) => {
                let text = r
                    .content
                    .iter()
                    .filter_map(|c| c.as_text())
                    .collect::<Vec<_>>()
                    .join("\n");
                let has_images = r.content.iter().any(|c| matches!(c, Content::Image(_)));
                let mut content = vec![
                    json!({"type": "text", "text": tool_result_text(&text, has_images, supports_images, r.is_error)}),
                ];
                if supports_images {
                    for img in images_of(&r.content) {
                        content.push(json!({"type": "image_url", "image_url": data_url(img)}));
                    }
                }
                out.push(json!({
                    "role": "tool",
                    "tool_call_id": r.tool_call_id,
                    "name": r.tool_name,
                    "content": content,
                }));
            }
        }
    }
    out
}

fn to_function_tools(tools: &[Tool]) -> Vec<Value> {
    tools
        .iter()
        .map(|t| {
            json!({
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                    "strict": false,
                }
            })
        })
        .collect()
}

/// A fully built request.
#[derive(Clone)]
pub struct MistralRequest {
    pub url: String,
    pub headers: Vec<(String, String)>,
    pub body: Value,
}

fn header_overridden(model: &Model, options: &StreamOptions, name: &str) -> bool {
    model
        .headers
        .as_ref()
        .is_some_and(|h| h.keys().any(|k| k.eq_ignore_ascii_case(name)))
        || options.headers.keys().any(|k| k.eq_ignore_ascii_case(name))
}

/// Build the request for a model, transcript and options (no network).
pub fn build_request(
    model: &Model,
    context: &Context,
    options: &StreamOptions,
) -> Result<MistralRequest, String> {
    let Some(key) = api_key(options) else {
        return Err(no_api_key_error(model));
    };
    let collapsed = collapse(context);
    let ids = IdNormalizer::default();
    let normalize = |id: &str, _: &AssistantMessage| ids.normalize(id);
    let transformed = transform_messages(&collapsed.messages, model, Some(&normalize));

    let mut body = Map::new();
    body.insert("model".into(), json!(model.id));
    body.insert("stream".into(), json!(true));
    body.insert(
        "messages".into(),
        Value::Array(to_chat_messages(
            &collapsed.system_prompt,
            &transformed,
            model.supports_images(),
        )),
    );
    if !collapsed.tools.is_empty() {
        body.insert(
            "tools".into(),
            Value::Array(to_function_tools(&collapsed.tools)),
        );
    }
    if let Some(t) = options.temperature {
        body.insert("temperature".into(), json!(t));
    }
    body.insert(
        "max_tokens".into(),
        json!(base_max_tokens(model, context, options)),
    );
    if options.tool_choice == ToolChoice::None {
        body.insert("tool_choice".into(), json!("none"));
    }
    // Models with a thinking level map use `reasoning_effort`; other reasoning models use `prompt_mode`.
    let reasoning = clamped_reasoning(model, options);
    let effort_map = if model.reasoning {
        model.thinking_level_map.as_ref()
    } else {
        None
    };
    match effort_map {
        Some(map) => {
            let effort = match reasoning {
                Some(level) => Some(
                    map.get(level.as_str())
                        .cloned()
                        .flatten()
                        .unwrap_or_else(|| "high".into()),
                ),
                None => map.get("off").cloned().flatten(),
            };
            if let Some(e) = effort {
                body.insert("reasoning_effort".into(), json!(e));
            }
        }
        None => {
            if model.reasoning && reasoning.is_some() {
                body.insert("prompt_mode".into(), json!("reasoning"));
            }
        }
    }
    let caching = options.cache_retention != CacheRetention::None
        && options.session_id.as_deref().is_some_and(|s| !s.is_empty());
    if caching {
        body.insert(
            "prompt_cache_key".into(),
            json!(options.session_id.clone().unwrap_or_default()),
        );
    }
    let mut body = Value::Object(body);
    if let Some(sp) = &options.sampling_params {
        merge_object(&mut body, sp);
    }

    let mut headers = vec![
        ("accept".to_string(), "text/event-stream".to_string()),
        ("authorization".to_string(), format!("Bearer {key}")),
        ("content-type".to_string(), "application/json".to_string()),
    ];
    if caching && !header_overridden(model, options, "x-affinity") {
        // Option headers are merged on top later; x-affinity is not among them here.
        headers.push((
            "x-affinity".into(),
            options.session_id.clone().unwrap_or_default(),
        ));
    }
    Ok(MistralRequest {
        url: format!("{}/v1/chat/completions", base_url(model, DEFAULT_BASE_URL)),
        headers,
        body,
    })
}

// ---------------------------------------------------------------------------
// Streaming
// ---------------------------------------------------------------------------

fn map_finish_reason(reason: &str) -> Result<StopReason, String> {
    match reason {
        "stop" => Ok(StopReason::Stop),
        "length" | "model_length" => Ok(StopReason::Length),
        "tool_calls" => Ok(StopReason::ToolUse),
        other => Err(format!("Provider stopped with: {}", public_reason(other))),
    }
}

fn cached_prompt_tokens(usage: &Value, prompt: u64) -> u64 {
    let cached = [
        "/promptTokensDetails/cachedTokens",
        "/prompt_tokens_details/cached_tokens",
        "/promptTokenDetails/cachedTokens",
        "/prompt_token_details/cached_tokens",
        "/numCachedTokens",
        "/num_cached_tokens",
    ]
    .iter()
    .find_map(|p| usage.pointer(p).filter(|v| !v.is_null()))
    .and_then(|v| v.as_f64())
    .unwrap_or(0.0);
    (cached.max(0.0) as u64).min(prompt)
}

struct ToolSlot {
    content_index: usize,
    json: String,
}

struct State<'a> {
    model: &'a Model,
    tools: Vec<(String, ToolSlot)>,
    stop: Option<Result<StopReason, String>>,
}

impl State<'_> {
    fn handle(&mut self, w: &mut StreamWriter, chunk: &Value) -> Result<(), String> {
        if w.partial.response_id.is_none() {
            if let Some(id) = chunk
                .get("id")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
            {
                w.partial.response_id = Some(id.to_string());
            }
        }
        if let Some(u) = chunk.get("usage").filter(|u| u.is_object()) {
            let g = |k: &str| u.get(k).and_then(|v| v.as_u64()).unwrap_or(0);
            let prompt = g("prompt_tokens");
            let cached = cached_prompt_tokens(u, prompt);
            let input = prompt.saturating_sub(cached);
            let output = g("completion_tokens");
            let total = match g("total_tokens") {
                0 => input.saturating_add(output).saturating_add(cached),
                t => t,
            };
            w.partial.usage = Usage {
                input,
                output,
                cache_read: cached,
                cache_write: 0,
                reasoning: None,
                total_tokens: total,
                cost: Default::default(),
            };
            calculate_cost(self.model, &mut w.partial.usage);
        }
        let Some(choice) = chunk.pointer("/choices/0") else {
            return Ok(());
        };
        if let Some(reason) = choice.get("finish_reason").and_then(|r| r.as_str()) {
            w.partial.raw_stop_reason = Some(public_reason(reason).to_owned());
            self.stop = Some(map_finish_reason(reason));
        }
        let delta = choice.get("delta").cloned().unwrap_or(Value::Null);
        match delta.get("content") {
            Some(Value::String(s)) => {
                if !s.is_empty() {
                    w.text_delta(s);
                }
            }
            Some(Value::Array(items)) => {
                for item in items {
                    if let Some(s) = item.as_str() {
                        if !s.is_empty() {
                            w.text_delta(s);
                        }
                        continue;
                    }
                    match item.get("type").and_then(|t| t.as_str()) {
                        Some("thinking") => {
                            let text: String = item
                                .get("thinking")
                                .and_then(|t| t.as_array())
                                .map(|parts| {
                                    parts
                                        .iter()
                                        .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
                                        .collect()
                                })
                                .unwrap_or_default();
                            if !text.is_empty() {
                                w.thinking_delta(&text);
                            }
                        }
                        Some("text") => {
                            let text = item.get("text").and_then(|t| t.as_str()).unwrap_or("");
                            if !text.is_empty() {
                                w.text_delta(text);
                            }
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
        if let Some(calls) = delta.get("tool_calls").and_then(|t| t.as_array()) {
            for call in calls {
                let index = call.get("index").and_then(|i| i.as_i64());
                let id = call
                    .get("id")
                    .and_then(|i| i.as_str())
                    .filter(|s| !s.is_empty() && *s != "null")
                    .map(String::from)
                    .unwrap_or_else(|| {
                        derive_tool_call_id(&format!("toolcall:{}", index.unwrap_or(0)), 0)
                    });
                let key = match index {
                    Some(i) => format!("#{i}"),
                    None => id.clone(),
                };
                let name = call
                    .pointer("/function/name")
                    .and_then(|n| n.as_str())
                    .unwrap_or("");
                let args = match call.pointer("/function/arguments") {
                    Some(Value::String(s)) => s.clone(),
                    Some(v) if !v.is_null() => v.to_string(),
                    _ => String::new(),
                };
                let pos = self.tools.iter().position(|(k, _)| *k == key);
                let pos = match pos {
                    Some(p) => p,
                    None => {
                        w.toolcall_start(&id, name);
                        let Some(content_index) = w.open_index() else {
                            return Ok(());
                        };
                        self.tools.push((
                            key,
                            ToolSlot {
                                content_index,
                                json: String::new(),
                            },
                        ));
                        self.tools.len() - 1
                    }
                };
                let slot = &mut self.tools[pos].1;
                w.tool_slot(slot.content_index, &mut slot.json, &args, false);
                if w.is_finished() {
                    break;
                }
            }
        }
        Ok(())
    }
}

async fn run(
    model: &Model,
    req: MistralRequest,
    options: &StreamOptions,
    w: &mut StreamWriter,
) -> Result<StopReason, String> {
    if options.cancel.is_cancelled() {
        return Err(ABORTED.into());
    }
    let body = finalize_payload(req.body.clone(), options);
    let headers = crate::provider::merge_headers(req.headers.clone(), model, options);
    let mut rb = provider_post(&req.url).headers(headers).json(&body);
    if let Some(t) = options.timeout {
        rb = rb.timeout(t);
    }
    let resp = tokio::select! {
        r = rb.send() => r.map_err(crate::provider::transport_error)?,
        _ = options.cancel.cancelled() => return Err(ABORTED.into()),
    };
    if !resp.status().is_success() {
        let status = resp.status().as_u16();
        let text = crate::provider::bounded_body(resp, &options.cancel).await?;
        return Err(crate::provider::format_http_error(status, &text));
    }
    w.start();
    let mut state = State {
        model,
        tools: vec![],
        stop: None,
    };
    let mut on_event = |ev: crate::sse::SseEvent| -> Result<Flow, String> {
        let data = ev.data.trim();
        if data.is_empty() {
            return Ok(Flow::Continue);
        }
        if data == "[DONE]" {
            return Ok(Flow::Stop);
        }
        let chunk: Value =
            serde_json::from_str(data).map_err(|_| "Invalid Mistral streaming event")?;
        if ev.event.as_deref() == Some("error") || !chunk["error"].is_null() {
            return Err(crate::provider::remote_json_error(&chunk).into());
        }
        if !chunk.is_object() || !chunk.get("choices").is_some_and(|c| c.is_array()) {
            return Err("Invalid Mistral streaming event".into());
        }
        state.handle(w, &chunk)?;
        Ok(Flow::Continue)
    };
    drive_sse(resp, &options.cancel, &mut on_event).await?;
    for (_, slot) in &state.tools {
        if w.open_index() != Some(slot.content_index) {
            w.finalize_tool_slot(slot.content_index, &slot.json, true);
        }
    }
    match state.stop.take() {
        None => Err("Mistral stream ended without a finish reason".into()),
        Some(r) => r,
    }
}

/// The `mistral-conversations` provider.
#[derive(Debug, Clone, Default)]
pub struct MistralProvider;

impl MistralProvider {
    pub fn new() -> Self {
        MistralProvider
    }
}

impl ApiProvider for MistralProvider {
    fn api(&self) -> &str {
        MISTRAL_CONVERSATIONS_API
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
    use indexmap::IndexMap;

    fn model(base: &str) -> Model {
        let mut m = Model::new(
            "mistral-medium-latest",
            MISTRAL_CONVERSATIONS_API,
            "mistral",
            base,
        );
        m.input = vec!["text".into(), "image".into()];
        m.cost.input = 0.4;
        m.cost.output = 2.0;
        m
    }

    fn opts() -> StreamOptions {
        StreamOptions {
            api_key: Some("mk".into()),
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn batch_21_mistral_http_and_sse_omit_response_body() {
        let ctx = normalize_context("", &[], vec![Message::User(UserMessage::new("go"))]);
        for response in [
            Canned::json(502, "remote-marker"),
            Canned::sse(sse_body(&[(
                "error",
                json!({"error":{"message":"remote-marker"}}),
            )])),
        ] {
            let server = serve(response).await;
            let msg = MistralProvider
                .stream(&model(&server.base_url), &ctx, &opts())
                .result()
                .await;
            assert_eq!(msg.stop_reason, StopReason::Error);
            assert!(!msg.error_message.unwrap().contains("remote-marker"));
        }
    }

    #[test]
    fn tool_call_ids() {
        assert_eq!(derive_tool_call_id("abcDEF123", 0), "abcDEF123");
        let d = derive_tool_call_id("call_0123456789abcdef", 0);
        assert_eq!(d.len(), 9);
        assert!(d.chars().all(|c| c.is_ascii_alphanumeric()));
        assert_ne!(d, derive_tool_call_id("call_0123456789abcdef", 1));
        let n = IdNormalizer::default();
        let a = n.normalize("toolu_01ABC");
        assert_eq!(n.normalize("toolu_01ABC"), a);
        assert_eq!(n.normalize("a-b-c-1-2-3-x-y-z"), "abc123xyz");
    }

    #[test]
    fn request_body() {
        let m = model("https://api.mistral.ai/");
        let foreign = AssistantMessage {
            content: vec![
                Content::text("calling"),
                Content::ToolCall(ToolCall {
                    id: "toolu_01XYZ".into(),
                    name: "read".into(),
                    arguments: json!({"path":"a"}),
                    thought_signature: None,
                    namespace: None,
                    arguments_error: None,
                }),
            ],
            api: "anthropic-messages".into(),
            provider: "anthropic".into(),
            model: "claude".into(),
            stop_reason: StopReason::ToolUse,
            ..Default::default()
        };
        let tool = Tool {
            constrained_sampling: None,
            name: "read".into(),
            description: "Read".into(),
            parameters: json!({"type":"object"}),
        };
        let ctx = normalize_context(
            "sys",
            &[tool],
            vec![
                Message::User(UserMessage::with_images(
                    "look",
                    vec![ImageContent {
                        data: "AAA".into(),
                        mime_type: "image/png".into(),
                    }],
                )),
                Message::Assistant(foreign),
                Message::ToolResult(ToolResultMessage {
                    tool_call_id: "toolu_01XYZ".into(),
                    tool_name: "read".into(),
                    content: vec![],
                    details: None,
                    is_error: true,
                    timestamp: 1,
                    duration_ms: None,
                }),
            ],
        );
        let mut o = opts();
        o.session_id = Some("sess".into());
        let req = build_request(&m, &ctx, &o).unwrap();
        assert_eq!(req.url, "https://api.mistral.ai/v1/chat/completions");
        let b = &req.body;
        assert_eq!(b["stream"], true);
        assert_eq!(b["prompt_cache_key"], "sess");
        assert!(b["max_tokens"].as_u64().unwrap() > 0);
        assert_eq!(
            b["tools"][0]["function"],
            json!({"name":"read","description":"Read","parameters":{"type":"object"},"strict":false})
        );
        let msgs = b["messages"].as_array().unwrap();
        assert_eq!(msgs[0], json!({"role":"system","content":"sys"}));
        assert_eq!(
            msgs[1]["content"][1],
            json!({"type":"image_url","image_url":"data:image/png;base64,AAA"})
        );
        let id = derive_tool_call_id("toolu_01XYZ", 0);
        assert_eq!(id.len(), 9);
        assert_eq!(msgs[2]["prefix"], false);
        assert_eq!(msgs[2]["tool_calls"][0]["id"], json!(id));
        assert_eq!(
            msgs[2]["tool_calls"][0]["function"]["arguments"],
            "{\"path\":\"a\"}"
        );
        assert_eq!(msgs[3]["role"], "tool");
        assert_eq!(msgs[3]["tool_call_id"], json!(id));
        assert_eq!(
            msgs[3]["content"][0]["text"],
            "[tool error] (no tool output)"
        );
        assert!(req
            .headers
            .contains(&("x-affinity".to_string(), "sess".to_string())));
        assert!(b.get("prompt_mode").is_none());

        // Reasoning: prompt_mode without a level map, reasoning_effort with one.
        let mut rm = m.clone();
        rm.reasoning = true;
        let mut o = opts();
        o.reasoning = Some(ThinkingLevel::Medium);
        let req = build_request(&rm, &ctx, &o).unwrap();
        assert_eq!(req.body["prompt_mode"], "reasoning");
        let mut map = IndexMap::new();
        map.insert("off".to_string(), Some("none".to_string()));
        map.insert("medium".to_string(), None);
        rm.thinking_level_map = Some(map);
        o.reasoning = Some(ThinkingLevel::High);
        let req = build_request(&rm, &ctx, &o).unwrap();
        assert_eq!(req.body["reasoning_effort"], "high");
        let req = build_request(&rm, &ctx, &opts()).unwrap();
        assert_eq!(req.body["reasoning_effort"], "none");
        assert!(req.body.get("prompt_mode").is_none());
    }

    #[test]
    fn batch_51_mistral_extreme_usage() {
        let m = model("");
        let (mut w, _s) = AssistantStream::channel(&m);
        let mut state = State {
            model: &m,
            tools: vec![],
            stop: None,
        };
        state
            .handle(
                &mut w,
                &json!({"usage":{"prompt_tokens":u64::MAX,"completion_tokens":3}}),
            )
            .unwrap();
        assert_eq!(w.partial.usage.total_tokens, u64::MAX);
    }

    #[test]
    fn batch_31_mistral_closed_slot_budget() {
        let m = model("");
        let (mut w, _s) = AssistantStream::channel(&m);
        let mut state = State {
            model: &m,
            tools: vec![],
            stop: None,
        };
        let delta = |calls: Value| json!({"choices":[{"delta":{"tool_calls":calls}}]});
        state.handle(&mut w,&delta(json!([{"index":0,"function":{"name":"a"}},{"index":1,"function":{"name":"b"}}]))).unwrap();
        w.test_remaining(1);
        state
            .handle(
                &mut w,
                &delta(json!([{"index":0,"function":{"arguments":"{}"}}])),
            )
            .unwrap();
        assert!(w.is_finished());
        assert!(state.tools[0].1.json.is_empty());
    }

    #[tokio::test]
    async fn batch_31_missing_argument_delta_is_not_an_object() {
        let body = sse_body(&[
            (
                "",
                json!({"choices":[{"delta":{"tool_calls":[{"index":0,"id":"a","function":{"name":"read"}},{"index":1,"id":"b","function":{"name":"empty","arguments":null}}]}}]}),
            ),
            (
                "",
                json!({"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"path\":1}"}},{"index":0,"function":{"arguments":null}}]},"finish_reason":"tool_calls"}]}),
            ),
        ]);
        let server = serve(Canned::sse(body)).await;
        let ctx = normalize_context("", &[], vec![Message::User(UserMessage::new("go"))]);
        let msg = MistralProvider
            .stream(&model(&server.base_url), &ctx, &opts())
            .result()
            .await;
        let calls = msg.tool_calls();
        assert_eq!(calls[0].arguments, json!({"path":1}));
        assert_eq!(calls[1].arguments, json!({}));
        assert!(calls.iter().all(|c| c.arguments_error.is_none()));
    }

    #[tokio::test]
    async fn batch_11_closed_slots_use_complete_arguments() {
        let body = sse_body(&[
            (
                "",
                json!({"choices":[{"delta":{"tool_calls":[
                    {"index":0,"id":"a","function":{"name":"read","arguments":"{"}},
                    {"index":1,"id":"b","function":{"name":"read","arguments":"{}"}},
                    {"index":2,"id":"c","function":{"name":"read","arguments":"{}"}}
                ]}}]}),
            ),
            (
                "",
                json!({"choices":[{"delta":{"tool_calls":[
                {"index":0,"function":{"arguments":"\"path\":\"x\"}"}},
                {"index":1,"function":{"arguments":"{"}}
            ]},"finish_reason":"tool_calls"}]}),
            ),
        ]);
        let server = serve(Canned::sse(body)).await;
        let ctx = normalize_context("", &[], vec![Message::User(UserMessage::new("go"))]);
        let msg = MistralProvider
            .stream(&model(&server.base_url), &ctx, &opts())
            .result()
            .await;
        let calls = msg.tool_calls();
        assert_eq!(calls[0].arguments, json!({"path":"x"}));
        assert!(calls[0].arguments_error.is_none());
        assert!(calls[1].arguments_error.is_some());
    }

    #[tokio::test]
    async fn streams_chunks() {
        let body = sse_body(&[
            (
                "",
                json!({"id":"cmpl-1","choices":[{"index":0,"delta":{"role":"assistant","content":""}}]}),
            ),
            (
                "",
                json!({"id":"cmpl-1","choices":[{"index":0,"delta":{"content":[{"type":"thinking","thinking":[{"type":"text","text":"Let me "}]}]}}]}),
            ),
            (
                "",
                json!({"id":"cmpl-1","choices":[{"index":0,"delta":{"content":[{"type":"thinking","thinking":[{"type":"text","text":"think."}]}]}}]}),
            ),
            (
                "",
                json!({"id":"cmpl-1","choices":[{"index":0,"delta":{"content":"Reading "}}]}),
            ),
            (
                "",
                json!({"id":"cmpl-1","choices":[{"index":0,"delta":{"content":"file."}}]}),
            ),
            (
                "",
                json!({"id":"cmpl-1","choices":[{"index":0,"delta":{"tool_calls":[{"id":"D681PevKs","function":{"name":"read","arguments":"{\"path\": \"a.txt\"}"},"index":0}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":100,"completion_tokens":20,"total_tokens":120,"prompt_tokens_details":{"cached_tokens":40}}}),
            ),
        ]) + "data: [DONE]\n\n";
        let server = serve(Canned::sse(body)).await;
        let m = model(&server.base_url);
        let ctx = normalize_context("", &[], vec![Message::User(UserMessage::new("read"))]);
        let (types, msg) = collect(MistralProvider.stream(&m, &ctx, &opts())).await;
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
                "toolcall_end",
                "done"
            ]
        );
        assert_eq!(msg.stop_reason, StopReason::ToolUse);
        assert_eq!(msg.response_id.as_deref(), Some("cmpl-1"));
        assert_eq!(msg.text(), "Reading file.");
        assert_eq!(msg.tool_calls()[0].id, "D681PevKs");
        assert_eq!(msg.tool_calls()[0].arguments, json!({"path":"a.txt"}));
        assert_eq!(msg.usage.input, 60);
        assert_eq!(msg.usage.cache_read, 40);
        assert_eq!(msg.usage.output, 20);
        let req = server.last();
        assert_eq!(req.path, "/v1/chat/completions");
        assert_eq!(req.headers["authorization"], "Bearer mk");
    }

    #[tokio::test]
    async fn errors() {
        let ctx = normalize_context("", &[], vec![Message::User(UserMessage::new("hi"))]);
        let server = serve(Canned::json(401, r#"{"message":"Unauthorized"}"#)).await;
        let msg = MistralProvider
            .stream(&model(&server.base_url), &ctx, &opts())
            .result()
            .await;
        assert_eq!(
            msg.error_message.as_deref(),
            Some("HTTP 401: authentication failed")
        );

        let body = sse_body(&[(
            "",
            json!({"choices":[{"delta":{"content":"x"},"finish_reason":"error"}]}),
        )]);
        let server = serve(Canned::sse(body)).await;
        let msg = MistralProvider
            .stream(&model(&server.base_url), &ctx, &opts())
            .result()
            .await;
        assert_eq!(
            msg.error_message.as_deref(),
            Some("Provider stopped with: error")
        );

        let body = sse_body(&[("", json!({"choices":[{"delta":{"content":"x"}}]}))]);
        let server = serve(Canned::sse(body)).await;
        let msg = MistralProvider
            .stream(&model(&server.base_url), &ctx, &opts())
            .result()
            .await;
        assert_eq!(
            msg.error_message.as_deref(),
            Some("Mistral stream ended without a finish reason")
        );

        let body = sse_body(&[("", json!({"object":"error"}))]);
        let server = serve(Canned::sse(body)).await;
        let msg = MistralProvider
            .stream(&model(&server.base_url), &ctx, &opts())
            .result()
            .await;
        assert_eq!(
            msg.error_message.as_deref(),
            Some("Invalid Mistral streaming event")
        );
    }
}
