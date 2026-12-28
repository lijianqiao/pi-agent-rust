//! `openai-codex-responses` API: the ChatGPT backend (`chatgpt.com/backend-api/codex/responses`)
//! used with a ChatGPT (Plus/Pro) OAuth sign-in.
//!
//! Port of `packages/ai/src/api/openai-codex-responses.ts`, SSE transport only. The WebSocket
//! transport of the TypeScript version (an optimisation with SSE fallback) is not ported; zstd
//! request compression and the service-tier option are not ported either (the backend accepts
//! plain JSON bodies).

use super::common::*;
use super::openai_responses::{
    convert_input_with, convert_tools_with, decorate_error, InputOptions, StreamState,
};
use crate::provider::{provider_post, ApiProvider, StreamOptions, ToolChoice, ABORTED};
use crate::stream::{AssistantStream, StreamWriter};
use crate::transcript::collapse;
use crate::types::*;
use base64::Engine;
use serde_json::{json, Map, Value};

pub const OPENAI_CODEX_RESPONSES_API: &str = "openai-codex-responses";
const DEFAULT_CODEX_BASE_URL: &str = "https://chatgpt.com/backend-api";
const JWT_CLAIM_PATH: &str = "https://api.openai.com/auth";
const CODEX_TOOL_CALL_PROVIDERS: [&str; 3] = ["openai", "openai-codex", "opencode"];
const MIN_OUTPUT_TOKENS: u64 = 16;
#[cfg(feature = "codex-zstd")]
const REQUEST_COMPRESSION_ZSTD_LEVEL: i32 = 3;
#[cfg(feature = "codex-zstd")]
const REQUEST_COMPRESSION_MIN_BYTES: usize = 1024;
const CODEX_RESPONSE_STATUSES: [&str; 6] = [
    "completed",
    "incomplete",
    "failed",
    "cancelled",
    "queued",
    "in_progress",
];

/// Decode the payload of a JWT (base64url or base64, padding optional).
pub fn decode_jwt_payload(token: &str) -> Option<Value> {
    let parts: Vec<&str> = token.split('.').collect();
    if parts.len() != 3 {
        return None;
    }
    let raw = parts[1].trim_end_matches('=');
    let bytes = base64::engine::general_purpose::URL_SAFE_NO_PAD
        .decode(raw)
        .or_else(|_| base64::engine::general_purpose::STANDARD_NO_PAD.decode(raw))
        .ok()?;
    serde_json::from_slice(&bytes).ok()
}

/// ChatGPT account id from an access token (`https://api.openai.com/auth`.chatgpt_account_id).
pub fn extract_account_id(token: &str) -> Result<String, String> {
    decode_jwt_payload(token)
        .and_then(|p| {
            p.get(JWT_CLAIM_PATH)?
                .get("chatgpt_account_id")?
                .as_str()
                .filter(|s| !s.is_empty())
                .map(String::from)
        })
        .ok_or_else(|| "Failed to extract accountId from token".to_string())
}

/// `{base}/codex/responses` (accepts bases already ending in `/codex` or `/codex/responses`).
pub fn resolve_codex_url(base_url: &str) -> String {
    let raw = if base_url.trim().is_empty() {
        DEFAULT_CODEX_BASE_URL
    } else {
        base_url
    };
    let normalized = raw.trim_end_matches('/');
    if normalized.ends_with("/codex/responses") {
        normalized.to_string()
    } else if normalized.ends_with("/codex") {
        format!("{normalized}/responses")
    } else {
        format!("{normalized}/codex/responses")
    }
}

/// Provider-native effort for a level (`"none"` = off); `None` when the model takes no field.
fn resolve_reasoning_effort(model: &Model, effort: &str) -> Option<String> {
    if effort == "none" {
        return match level_map_entry(model, "off") {
            None => Some("none".into()),
            Some(v) => v.map(String::from),
        };
    }
    match level_map_entry(model, effort) {
        Some(Some(v)) => Some(v.to_string()),
        _ => Some(effort.to_string()),
    }
}

/// A fully built request.
#[derive(Clone)]
pub struct CodexRequest {
    pub url: String,
    /// Final headers (model and option headers already applied).
    pub headers: Vec<(String, String)>,
    pub body: Value,
    pub provider_thinking_level: Option<String>,
    pub grammar_inputs: std::collections::HashMap<String, String>,
}

fn set_header(headers: &mut Vec<(String, String)>, name: &str, value: Option<String>) {
    headers.retain(|(k, _)| !k.eq_ignore_ascii_case(name));
    if let Some(v) = value {
        headers.push((name.to_string(), v));
    }
}

/// Build the request for a model, transcript and options (no network).
pub fn build_request(
    model: &Model,
    context: &Context,
    options: &StreamOptions,
) -> Result<CodexRequest, String> {
    let Some(token) = api_key(options) else {
        return Err(no_api_key_error(model));
    };
    let account_id = extract_account_id(&token)?;
    let collapsed = collapse(context);

    // Off is sent as effort "none" so that switching to it keeps the cache.
    let reasoning_effort: Option<String> = match clamped_reasoning(model, options) {
        Some(level) => Some(level.as_str().to_string()),
        None if model.reasoning => Some("none".into()),
        None => None,
    };
    let configuration_update_effort = if model.compat_bool("supportsMidConvoEffort") == Some(true) {
        reasoning_effort
            .as_deref()
            .and_then(|e| resolve_reasoning_effort(model, e))
    } else {
        None
    };
    let cache_session_id = if options.cache_retention == crate::provider::CacheRetention::None {
        None
    } else {
        options.session_id.as_deref().map(|s| take_chars(s, 64))
    };

    let supports_grammar_tools = model.compat_bool("supportsGrammarTools").unwrap_or(false);
    let grammar_inputs =
        crate::constrained::grammar_input_properties(&collapsed.tools, supports_grammar_tools);

    let (input, baseline) = convert_input_with(
        model,
        &collapsed.system_prompt,
        &collapsed.messages,
        model.compat_bool("supportsDeveloperRole").unwrap_or(true),
        &InputOptions {
            tool_call_providers: &CODEX_TOOL_CALL_PROVIDERS,
            configuration_update_effort: configuration_update_effort.as_deref(),
            effort_baseline_initial: true,
            grammar_inputs: &grammar_inputs,
        },
    );

    let mut body = Map::new();
    body.insert("model".into(), json!(model.id));
    body.insert("store".into(), json!(false));
    body.insert("stream".into(), json!(true));
    body.insert("input".into(), Value::Array(input));
    body.insert("text".into(), json!({"verbosity": "low"}));
    body.insert("include".into(), json!(["reasoning.encrypted_content"]));
    if let Some(sid) = &cache_session_id {
        body.insert("prompt_cache_key".into(), json!(sid));
    }
    body.insert(
        "tool_choice".into(),
        json!(if options.tool_choice == ToolChoice::None {
            "none"
        } else {
            "auto"
        }),
    );
    body.insert("parallel_tool_calls".into(), json!(true));
    let max_tokens = base_max_tokens(model, context, options);
    if max_tokens > 0 && model.compat_bool("supportsMaxOutputTokens").unwrap_or(true) {
        body.insert(
            "max_output_tokens".into(),
            json!(max_tokens.max(MIN_OUTPUT_TOKENS)),
        );
    }
    if let Some(t) = options.temperature {
        body.insert("temperature".into(), json!(t));
    }
    if !collapsed.tools.is_empty() {
        let strict = model.compat_bool("supportsStrictMode").unwrap_or(true);
        body.insert(
            "tools".into(),
            Value::Array(convert_tools_with(
                &collapsed.tools,
                strict.then_some(Value::Null),
                supports_grammar_tools,
            )),
        );
    }
    if let Some(e) = &reasoning_effort {
        if let Some(effort) = baseline.or_else(|| resolve_reasoning_effort(model, e)) {
            body.insert(
                "reasoning".into(),
                json!({"effort": effort, "summary": "auto"}),
            );
        }
    }

    // Defaults first so model and caller headers can override them.
    let mut headers: Vec<(String, String)> = vec![("originator".into(), "pi".into())];
    if let Some(h) = &model.headers {
        for (k, v) in h {
            set_header(&mut headers, k, Some(v.clone()));
        }
    }
    for (k, v) in &options.headers {
        set_header(&mut headers, k, v.clone());
    }
    set_header(
        &mut headers,
        "Authorization",
        Some(format!("Bearer {token}")),
    );
    set_header(&mut headers, "chatgpt-account-id", Some(account_id));
    set_header(
        &mut headers,
        "OpenAI-Beta",
        Some("responses=experimental".into()),
    );
    set_header(&mut headers, "accept", Some("text/event-stream".into()));
    set_header(
        &mut headers,
        "content-type",
        Some("application/json".into()),
    );
    if let Some(sid) = &cache_session_id {
        set_header(&mut headers, "session-id", Some(sid.clone()));
        set_header(&mut headers, "x-client-request-id", Some(sid.clone()));
    }

    Ok(CodexRequest {
        url: resolve_codex_url(&model.base_url),
        headers,
        body: Value::Object(body),
        provider_thinking_level: configuration_update_effort,
        grammar_inputs,
    })
}

/// Error text for a failed Codex HTTP response (friendly usage-limit message when applicable).
pub fn parse_error_response(status: u16, raw: &str) -> String {
    let mut message = if raw.is_empty() {
        format!("Request failed with status {status}")
    } else {
        raw.to_string()
    };
    let mut friendly: Option<String> = None;
    if let Ok(v) = serde_json::from_str::<Value>(raw) {
        if let Some(err) = v.get("error").filter(|e| e.is_object()) {
            let s = |k: &str| err.get(k).and_then(|x| x.as_str()).unwrap_or("");
            let code = if s("code").is_empty() {
                s("type")
            } else {
                s("code")
            };
            let lc = code.to_ascii_lowercase();
            if lc.contains("usage_limit_reached")
                || lc.contains("usage_not_included")
                || lc.contains("rate_limit_exceeded")
                || status == 429
            {
                let plan = err
                    .get("plan_type")
                    .and_then(|p| p.as_str())
                    .filter(|p| !p.is_empty())
                    .map(|p| format!(" ({} plan)", p.to_lowercase()))
                    .unwrap_or_default();
                let when = err
                    .get("resets_at")
                    .and_then(|r| r.as_f64())
                    .filter(|r| *r != 0.0)
                    .map(|r| {
                        let mins = ((r * 1000.0 - now_ms() as f64) / 60000.0).round().max(0.0);
                        format!(" Try again in ~{} min.", mins as i64)
                    })
                    .unwrap_or_default();
                friendly = Some(
                    format!("You have hit your ChatGPT usage limit{plan}.{when}")
                        .trim()
                        .to_string(),
                );
            }
            let m = s("message");
            message = if !m.is_empty() {
                m.to_string()
            } else {
                friendly.clone().unwrap_or(message)
            };
        }
    }
    friendly.unwrap_or(message)
}

/// Map a raw Codex event to the event the shared Responses processor expects.
/// Returns `Ok(None)` to skip, and `Ok(Some((event, terminal)))` otherwise.
fn map_codex_event(event: Value) -> Result<Option<(Value, bool)>, String> {
    let Some(ty) = event.get("type").and_then(|t| t.as_str()).map(String::from) else {
        return Ok(None);
    };
    match ty.as_str() {
        "error" => {
            let pick = |k: &str| {
                event
                    .get(k)
                    .and_then(|v| v.as_str())
                    .or_else(|| event.get("error").and_then(|e| e.get(k)?.as_str()))
                    .filter(|s| !s.is_empty())
                    .map(String::from)
            };
            let detail = pick("message")
                .or_else(|| pick("code"))
                .unwrap_or_else(|| event.to_string());
            Err(format!("Codex error: {detail}"))
        }
        "response.failed" => Err(event
            .pointer("/response/error/message")
            .and_then(|m| m.as_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("Codex response failed")
            .to_string()),
        "response.done" | "response.completed" | "response.incomplete" => {
            let mut e = event;
            if let Some(resp) = e.get_mut("response").and_then(|r| r.as_object_mut()) {
                let valid = resp
                    .get("status")
                    .and_then(|s| s.as_str())
                    .is_some_and(|s| CODEX_RESPONSE_STATUSES.contains(&s));
                if !valid {
                    resp.remove("status");
                }
            }
            e["type"] = json!("response.completed");
            Ok(Some((e, true)))
        }
        _ => Ok(Some((event, false))),
    }
}

#[cfg(feature = "codex-zstd")]
fn supports_zstd_endpoint(url: &str) -> bool {
    reqwest::Url::parse(url).is_ok_and(|u| u.path().ends_with("/codex/responses"))
}

/// 按上游等级 3 在阻塞线程池压缩 SSE 请求体；仅在编译了 `codex-zstd`、显式开启、端点支持且确实缩小体积时启用。
async fn encode_sse_body(
    body: &Value,
    url: &str,
    enable_zstd: bool,
) -> Result<(Vec<u8>, bool), String> {
    let raw =
        serde_json::to_vec(body).map_err(|e| format!("Failed to serialize Codex request: {e}"))?;
    #[cfg(feature = "codex-zstd")]
    {
        if enable_zstd && raw.len() >= REQUEST_COMPRESSION_MIN_BYTES && supports_zstd_endpoint(url)
        {
            let original_len = raw.len();
            let raw_clone = raw.clone();
            if let Ok(Ok(compressed)) = tokio::task::spawn_blocking(move || {
                zstd::bulk::compress(&raw_clone, REQUEST_COMPRESSION_ZSTD_LEVEL)
            })
            .await
            {
                if compressed.len() < original_len {
                    return Ok((compressed, true));
                }
            }
        }
    }
    #[cfg(not(feature = "codex-zstd"))]
    let _ = (url, enable_zstd);
    Ok((raw, false))
}

async fn run(
    model: &Model,
    req: CodexRequest,
    options: &StreamOptions,
    w: &mut StreamWriter,
) -> Result<StopReason, String> {
    if options.cancel.is_cancelled() {
        return Err(ABORTED.into());
    }
    let body = crate::provider::finalize_payload(req.body.clone(), options);
    let (payload_bytes, is_zstd) = encode_sse_body(&body, &req.url, options.codex_zstd).await?;
    let mut headers = reqwest::header::HeaderMap::new();
    for (k, v) in &req.headers {
        if let (Ok(n), Ok(v)) = (
            reqwest::header::HeaderName::from_bytes(k.as_bytes()),
            reqwest::header::HeaderValue::from_str(v),
        ) {
            headers.insert(n, v);
        }
    }
    if is_zstd {
        headers.insert(
            reqwest::header::CONTENT_ENCODING,
            reqwest::header::HeaderValue::from_static("zstd"),
        );
    }
    let mut rb = provider_post(&req.url).headers(headers).body(payload_bytes);
    if let Some(t) = options.timeout {
        rb = rb.timeout(t);
    }
    let resp = tokio::select! {
        r = rb.send() => r.map_err(|e| format!("Request failed: {e}"))?,
        _ = options.cancel.cancelled() => return Err(ABORTED.into()),
    };
    if !resp.status().is_success() {
        let status = resp.status().as_u16();
        let text = crate::provider::bounded_body(resp, &options.cancel).await?;
        return Err(parse_error_response(status, &text));
    }
    w.start();
    let mut state = StreamState::with_grammar(model, req.grammar_inputs);
    let mut on_event = |ev: crate::sse::SseEvent| -> Result<Flow, String> {
        let data = ev.data.trim();
        if data.is_empty() || data == "[DONE]" {
            return Ok(Flow::Continue);
        }
        let event: Value =
            serde_json::from_str(data).map_err(|e| format!("Invalid Codex SSE JSON: {e}"))?;
        match map_codex_event(event)? {
            None => Ok(Flow::Continue),
            Some((e, terminal)) => {
                state.handle(w, &e)?;
                Ok(if terminal { Flow::Stop } else { Flow::Continue })
            }
        }
    };
    drive_sse(resp, &options.cancel, &mut on_event).await?;
    state.finish(w, "Codex stream ended without a stop reason")
}

/// The `openai-codex-responses` provider.
#[derive(Debug, Clone, Default)]
pub struct OpenAICodexResponsesProvider;

impl OpenAICodexResponsesProvider {
    pub fn new() -> Self {
        OpenAICodexResponsesProvider
    }
}

impl ApiProvider for OpenAICodexResponsesProvider {
    fn api(&self) -> &str {
        OPENAI_CODEX_RESPONSES_API
    }

    fn stream(&self, model: &Model, context: &Context, options: &StreamOptions) -> AssistantStream {
        let req = match build_request(model, context, options) {
            Ok(r) => r,
            Err(e) => return AssistantStream::error(model, e),
        };
        let (mut w, stream) = AssistantStream::channel(model);
        w.partial.stop_reason = StopReason::Pending;
        w.partial.thinking_level = req.provider_thinking_level.clone();
        let model = model.clone();
        let options = options.clone();
        tokio::spawn(async move {
            let result = run(&model, req, &options, &mut w)
                .await
                .map_err(decorate_error);
            finish(&mut w, &options.cancel, result);
        });
        stream
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::providers::test_server::*;
    use crate::transcript::normalize_context;
    use std::collections::HashMap;

    /// A fake (unsigned) ChatGPT access token carrying an account id.
    pub(crate) fn fake_token(account: &str) -> String {
        let b64 = |v: &Value| {
            base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(v.to_string().as_bytes())
        };
        format!(
            "{}.{}.sig",
            b64(&json!({"alg":"none"})),
            b64(&json!({JWT_CLAIM_PATH: {"chatgpt_account_id": account}, "exp": 1}))
        )
    }

    fn model(base: &str) -> Model {
        let mut m = Model::new(
            "gpt-5.1-codex",
            OPENAI_CODEX_RESPONSES_API,
            "openai-codex",
            base,
        );
        m.reasoning = true;
        m.max_tokens = 128000;
        m.context_window = 400000;
        m
    }

    fn opts() -> StreamOptions {
        StreamOptions {
            api_key: Some(fake_token("acct_123")),
            ..Default::default()
        }
    }

    #[test]
    fn urls_and_account_id() {
        assert_eq!(
            resolve_codex_url(""),
            "https://chatgpt.com/backend-api/codex/responses"
        );
        assert_eq!(
            resolve_codex_url("https://x/backend-api/"),
            "https://x/backend-api/codex/responses"
        );
        assert_eq!(
            resolve_codex_url("https://x/codex"),
            "https://x/codex/responses"
        );
        assert_eq!(
            resolve_codex_url("https://x/codex/responses"),
            "https://x/codex/responses"
        );
        assert_eq!(extract_account_id(&fake_token("a1")).unwrap(), "a1");
        assert_eq!(
            extract_account_id("sk-abc").unwrap_err(),
            "Failed to extract accountId from token"
        );
    }

    #[test]
    fn request_body_and_headers() {
        let mut m = model("https://chatgpt.com/backend-api");
        m.headers = Some(HashMap::from([("X-Model".to_string(), "1".to_string())]));
        let tool = Tool {
            constrained_sampling: None,
            name: "bash".into(),
            description: "Run".into(),
            parameters: json!({"type":"object"}),
        };
        let ctx = normalize_context("sys", &[tool], vec![Message::User(UserMessage::new("hi"))]);
        let mut o = opts();
        o.session_id = Some("sess-1".into());
        o.reasoning = Some(ThinkingLevel::High);
        o.headers.insert("originator".into(), Some("custom".into()));
        o.headers
            .insert("Authorization".into(), Some("Bearer ignored".into()));
        let req = build_request(&m, &ctx, &o).unwrap();
        assert_eq!(req.url, "https://chatgpt.com/backend-api/codex/responses");
        let b = &req.body;
        assert_eq!(b["model"], "gpt-5.1-codex");
        assert_eq!(b["store"], false);
        assert_eq!(b["text"], json!({"verbosity":"low"}));
        assert_eq!(b["include"], json!(["reasoning.encrypted_content"]));
        assert_eq!(b["prompt_cache_key"], "sess-1");
        assert_eq!(b["tool_choice"], "auto");
        assert_eq!(b["parallel_tool_calls"], true);
        assert_eq!(b["tools"][0]["strict"], Value::Null);
        assert!(b["tools"][0].as_object().unwrap().contains_key("strict"));
        assert_eq!(b["reasoning"], json!({"effort":"high","summary":"auto"}));
        assert_eq!(b["input"][0], json!({"role":"developer","content":"sys"}));
        let h: HashMap<String, String> = req
            .headers
            .iter()
            .map(|(k, v)| (k.to_ascii_lowercase(), v.clone()))
            .collect();
        assert_eq!(
            h["authorization"],
            format!("Bearer {}", fake_token("acct_123"))
        );
        assert_eq!(h["chatgpt-account-id"], "acct_123");
        assert_eq!(h["openai-beta"], "responses=experimental");
        assert_eq!(h["originator"], "custom");
        assert_eq!(h["x-model"], "1");
        assert_eq!(h["session-id"], "sess-1");
        assert_eq!(h["x-client-request-id"], "sess-1");

        // Reasoning off on a reasoning model is effort "none".
        let req = build_request(&m, &ctx, &opts()).unwrap();
        assert_eq!(
            req.body["reasoning"],
            json!({"effort":"none","summary":"auto"})
        );
        assert!(req.body.get("prompt_cache_key").is_none());
    }

    #[test]
    fn mid_convo_effort_uses_initial_baseline() {
        let mut m = model("");
        m.compat = Some(json!({"supportsMidConvoEffort": true}));
        let mut own = AssistantMessage {
            content: vec![Content::text("ok")],
            api: m.api.clone(),
            provider: m.provider.clone(),
            model: m.id.clone(),
            ..Default::default()
        };
        own.thinking_level = Some("low".into());
        let ctx = normalize_context(
            "",
            &[],
            vec![
                Message::User(UserMessage::new("a")),
                Message::Assistant(own.clone()),
                Message::User(UserMessage::new("b")),
                Message::Assistant(own),
                Message::User(UserMessage::new("c")),
            ],
        );
        let mut o = opts();
        o.reasoning = Some(ThinkingLevel::High);
        let req = build_request(&m, &ctx, &o).unwrap();
        // The first effort ("low") is the request baseline; the repeat is dropped; "high" is an item.
        assert_eq!(req.body["reasoning"]["effort"], "low");
        let items: Vec<&Value> = req.body["input"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|i| i["type"] == "configuration_update")
            .collect();
        assert_eq!(items.len(), 1);
        assert_eq!(items[0]["reasoning"]["effort"], "high");
        assert_eq!(req.provider_thinking_level.as_deref(), Some("high"));
    }

    #[test]
    fn error_responses() {
        assert_eq!(
            parse_error_response(
                429,
                r#"{"error":{"code":"usage_limit_reached","plan_type":"PLUS"}}"#
            ),
            "You have hit your ChatGPT usage limit (plus plan)."
        );
        assert_eq!(
            parse_error_response(400, r#"{"error":{"message":"bad input","type":"invalid"}}"#),
            "bad input"
        );
        assert_eq!(parse_error_response(502, "upstream down"), "upstream down");
        assert_eq!(
            parse_error_response(500, ""),
            "Request failed with status 500"
        );
    }

    #[tokio::test]
    async fn streams_codex_events() {
        let body = sse_body(&[
            (
                "response.created",
                json!({"type":"response.created","response":{"id":"resp_1"}}),
            ),
            (
                "response.output_item.added",
                json!({"type":"response.output_item.added","output_index":0,"item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"bash","arguments":""}}),
            ),
            (
                "response.function_call_arguments.delta",
                json!({"type":"response.function_call_arguments.delta","output_index":0,"delta":"{\"command\":\"ls\"}"}),
            ),
            (
                "response.output_item.done",
                json!({"type":"response.output_item.done","output_index":0,"item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"bash","arguments":"{\"command\":\"ls\"}"}}),
            ),
            (
                "response.done",
                json!({"type":"response.done","response":{"id":"resp_1","status":"weird","usage":{"input_tokens":3,"output_tokens":4,"total_tokens":7}}}),
            ),
            (
                "response.output_text.delta",
                json!({"type":"response.output_text.delta","output_index":5,"delta":"ignored after terminal"}),
            ),
        ]);
        let server = serve(Canned::sse(body)).await;
        let m = model(&server.base_url);
        let ctx = normalize_context("", &[], vec![Message::User(UserMessage::new("ls"))]);
        let (types, msg) = collect(OpenAICodexResponsesProvider.stream(&m, &ctx, &opts())).await;
        assert_eq!(
            types,
            vec![
                "start",
                "toolcall_start",
                "toolcall_delta",
                "toolcall_end",
                "done"
            ]
        );
        assert_eq!(msg.stop_reason, StopReason::ToolUse);
        assert_eq!(msg.tool_calls()[0].id, "call_1|fc_1");
        assert_eq!(msg.usage.total_tokens, 7);
        let req = server.last();
        assert_eq!(req.path, "/codex/responses");
        assert_eq!(req.headers["chatgpt-account-id"], "acct_123");
        assert_eq!(req.headers["originator"], "pi");

        // Error events and failed responses.
        let body = sse_body(&[(
            "error",
            json!({"type":"error","error":{"code":"context_length_exceeded","message":"Too long"}}),
        )]);
        let server = serve(Canned::sse(body)).await;
        let msg = OpenAICodexResponsesProvider
            .stream(&model(&server.base_url), &ctx, &opts())
            .result()
            .await;
        assert_eq!(msg.error_message.as_deref(), Some("Codex error: Too long"));

        let body = sse_body(&[(
            "response.failed",
            json!({"type":"response.failed","response":{"error":{}}}),
        )]);
        let server = serve(Canned::sse(body)).await;
        let msg = OpenAICodexResponsesProvider
            .stream(&model(&server.base_url), &ctx, &opts())
            .result()
            .await;
        assert_eq!(msg.error_message.as_deref(), Some("Codex response failed"));

        let server = serve(Canned::json(
            429,
            r#"{"error":{"type":"usage_limit_reached","message":"limit"}}"#,
        ))
        .await;
        let msg = OpenAICodexResponsesProvider
            .stream(&model(&server.base_url), &ctx, &opts())
            .result()
            .await;
        assert_eq!(
            msg.error_message.as_deref(),
            Some("You have hit your ChatGPT usage limit.")
        );
    }

    #[tokio::test]
    async fn cancellation_aborts() {
        let body = sse_body(&[(
            "response.output_item.added",
            json!({"type":"response.output_item.added","output_index":0,"item":{"type":"message","id":"m","content":[]}}),
        )]);
        let server = serve(Canned::sse(body).hanging()).await;
        let o = opts();
        let ctx = normalize_context("", &[], vec![Message::User(UserMessage::new("x"))]);
        let mut s = OpenAICodexResponsesProvider.stream(&model(&server.base_url), &ctx, &o);
        while let Some(ev) = s.next().await {
            if ev.type_name() == "text_start" {
                break;
            }
        }
        o.cancel.cancel();
        assert_eq!(s.result().await.stop_reason, StopReason::Aborted);
    }

    #[tokio::test]
    async fn sse_zstd_respects_flag_threshold_and_roundtrips() {
        let ok_sse = sse_body(&[(
            "response.done",
            json!({"type":"response.done","response":{"id":"r1","status":"completed"}}),
        )]);
        let server = serve(Canned::sse(ok_sse)).await;
        let m = model(&server.base_url);

        // 关闭开关时发送原始 JSON 且无 content-encoding
        let big_text = "repetitive context payload ".repeat(120);
        let ctx_big = normalize_context("", &[], vec![Message::User(UserMessage::new(&big_text))]);
        let mut o_off = opts();
        o_off.codex_zstd = false;
        let res = OpenAICodexResponsesProvider
            .stream(&m, &ctx_big, &o_off)
            .result()
            .await;
        assert_eq!(res.stop_reason, StopReason::Stop);
        let rec_off = server.last();
        assert!(!rec_off.headers.contains_key("content-encoding"));
        assert!(rec_off.body.is_object());

        // 开启开关但小请求 (< 1024 B) 不压缩
        let ctx_small = normalize_context("", &[], vec![Message::User(UserMessage::new("hi"))]);
        let mut o_on = opts();
        o_on.codex_zstd = true;
        let _ = OpenAICodexResponsesProvider
            .stream(&m, &ctx_small, &o_on)
            .result()
            .await;
        let rec_small = server.last();
        assert!(!rec_small.headers.contains_key("content-encoding"));

        // 开启开关且大请求：编入 codex-zstd 时发送压缩体并可等价解压，否则保持原始 JSON
        let expected_body = build_request(&m, &ctx_big, &o_on).unwrap().body;
        let _ = OpenAICodexResponsesProvider
            .stream(&m, &ctx_big, &o_on)
            .result()
            .await;
        let rec_big = server.last();
        #[cfg(feature = "codex-zstd")]
        {
            assert_eq!(
                rec_big.headers.get("content-encoding").map(String::as_str),
                Some("zstd")
            );
            let raw_expected = serde_json::to_vec(&expected_body).unwrap();
            assert!(rec_big.raw_bytes.len() < raw_expected.len());
            let decoded =
                zstd::bulk::decompress(&rec_big.raw_bytes, raw_expected.len() * 2).unwrap();
            let parsed: Value = serde_json::from_slice(&decoded).unwrap();
            assert_eq!(parsed, expected_body);
        }
        #[cfg(not(feature = "codex-zstd"))]
        {
            assert!(!rec_big.headers.contains_key("content-encoding"));
            assert_eq!(rec_big.body, expected_body);
        }
    }
}
