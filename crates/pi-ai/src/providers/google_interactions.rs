//! `google-interactions` API: the Google Interactions API on the Google AI Ultra plan.
//!
//! Port of `packages/ai/src/api/google-interactions.ts` and `google-interactions-errors.ts`.
//! `POST <baseUrl>/interactions:createPerUserQuota` with the OAuth token in the `Authorization`
//! header (set by the provider's auth). Stateless: every request sends `store: false` and the
//! whole conversation as typed steps (`user_input`, `thought`, `function_call`,
//! `function_result`, `model_output`). The response is SSE of step events (`step.start`,
//! `step.delta`, `step.stop`) closed by `interaction.completed`.

use super::common::*;
use super::google::uses_google_thinking_level;
use crate::cost::calculate_cost;
use crate::provider::{
    finalize_payload, http_client, merge_headers, ApiProvider, StreamOptions, ToolChoice, ABORTED,
};
use crate::stream::{AssistantStream, StreamWriter};
use crate::transcript::collapse;
use crate::types::*;
use once_cell::sync::Lazy;
use regex::Regex;
use serde_json::{json, Map, Value};

pub const GOOGLE_INTERACTIONS_API: &str = "google-interactions";

/// Signature Google documents for replaying function calls the model did not sign.
const SKIP_THOUGHT_SIGNATURE: &str = "skip_thought_signature_validator";

// ---------------------------------------------------------------------------
// Request
// ---------------------------------------------------------------------------

fn content_part(c: &Content) -> Option<Value> {
    match c {
        Content::Text(t) => Some(json!({"type": "text", "text": &t.text})),
        Content::Image(i) => {
            Some(json!({"type": "image", "mime_type": i.mime_type, "data": i.data}))
        }
        _ => None,
    }
}

/// The transcript as Interactions steps. Signed thought steps are kept only for the same model
/// (`transform_messages` drops other models' signatures).
pub fn convert_messages(model: &Model, messages: &[Message]) -> Vec<Value> {
    let messages = transform_messages(messages, model, None);
    let mut steps: Vec<Value> = vec![];
    for message in &messages {
        match message {
            Message::User(u) => {
                let content: Vec<Value> =
                    u.content.blocks().iter().filter_map(content_part).collect();
                if !content.is_empty() {
                    steps.push(json!({"type": "user_input", "content": content}));
                }
            }
            Message::Assistant(a) => {
                let mut signed = false;
                for block in &a.content {
                    match block {
                        Content::Thinking(t) => {
                            signed |= t
                                .thinking_signature
                                .as_deref()
                                .is_some_and(|s| !s.is_empty());
                            let mut step = json!({"type": "thought"});
                            if let Some(sig) =
                                t.thinking_signature.as_deref().filter(|s| !s.is_empty())
                            {
                                step["signature"] = json!(sig);
                            }
                            if !t.thinking.trim().is_empty() {
                                step["summary"] = json!([{"type": "text", "text": &t.thinking}]);
                            }
                            steps.push(step);
                        }
                        Content::Text(t) => {
                            if t.text.is_empty() {
                                continue;
                            }
                            let text = json!({"type": "text", "text": &t.text});
                            match steps.last_mut() {
                                Some(prev) if prev["type"] == "model_output" => {
                                    prev["content"].as_array_mut().unwrap().push(text);
                                }
                                _ => steps.push(json!({"type": "model_output", "content": [text]})),
                            }
                        }
                        Content::ToolCall(tc) => {
                            // Gemini rejects this turn's function calls without a signed thought before
                            // them, e.g. after switching models mid tool loop. Google's sentinel skips it.
                            if !signed {
                                steps.push(
                                    json!({"type": "thought", "signature": SKIP_THOUGHT_SIGNATURE}),
                                );
                                signed = true;
                            }
                            steps.push(json!({"type": "function_call", "id": tc.id, "name": tc.name, "arguments": tc.arguments}));
                        }
                        Content::Image(_) => {}
                    }
                }
            }
            Message::ToolResult(r) => {
                let images: Vec<Value> = r
                    .content
                    .iter()
                    .filter(|c| matches!(c, Content::Image(_)))
                    .filter_map(content_part)
                    .collect();
                let text = r
                    .content
                    .iter()
                    .filter_map(|c| match c {
                        Content::Text(t) => Some(t.text.as_str()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                let result = if images.is_empty() {
                    json!(&text)
                } else {
                    let mut parts = vec![];
                    if !text.is_empty() {
                        parts.push(json!({"type": "text", "text": &text}));
                    }
                    parts.extend(images);
                    Value::Array(parts)
                };
                let mut step = json!({"type": "function_result", "call_id": r.tool_call_id, "name": r.tool_name, "result": result});
                if r.is_error {
                    step["is_error"] = json!(true);
                }
                steps.push(step);
            }
            _ => {}
        }
    }
    steps
}

/// The thinking level to request, or `None` for the model default (thinking off).
fn thinking_level(model: &Model, options: &StreamOptions) -> Option<String> {
    let level = clamped_reasoning(model, options)?;
    let mapped = model.map_thinking_level(level)?;
    // Levels map onto Google's LOW/MEDIUM/HIGH names the same way as the Gemini API.
    let _ = uses_google_thinking_level(model);
    Some(match mapped.as_str() {
        "minimal" | "low" | "medium" | "high" => mapped,
        "xhigh" | "max" => "high".into(),
        other => other.to_lowercase(),
    })
}

pub fn build_request(model: &Model, context: &Context, options: &StreamOptions) -> Value {
    let collapsed = collapse(context);
    let mut gen = Map::new();
    if let Some(level) = thinking_level(model, options) {
        gen.insert("thinking_level".into(), json!(level));
        gen.insert("thinking_summaries".into(), json!("auto"));
    }
    if let Some(m) = options.max_tokens {
        gen.insert("max_output_tokens".into(), json!(m));
    }
    if !collapsed.tools.is_empty() && options.tool_choice == ToolChoice::None {
        gen.insert("tool_choice".into(), json!("none"));
    }
    let mut req = Map::new();
    req.insert("model".into(), json!(model.id));
    req.insert("store".into(), json!(false));
    req.insert("stream".into(), json!(true));
    if !collapsed.system_prompt.is_empty() {
        req.insert("system_instruction".into(), json!(&collapsed.system_prompt));
    }
    if !collapsed.tools.is_empty() {
        let tools: Vec<Value> = collapsed
            .tools
            .iter()
            .map(|t| json!({"type": "function", "name": t.name, "description": t.description, "parameters": t.parameters}))
            .collect();
        req.insert("tools".into(), Value::Array(tools));
    }
    if !gen.is_empty() {
        req.insert("generation_config".into(), Value::Object(gen));
    }
    req.insert(
        "input".into(),
        Value::Array(convert_messages(model, &collapsed.messages)),
    );
    Value::Object(req)
}

// ---------------------------------------------------------------------------
// Errors (google-interactions-errors.ts)
// ---------------------------------------------------------------------------

const UPGRADE_URL: &str = "https://ai.dev/ultra";
const GUIDE_URL: &str = "https://ai.dev/connect";
const SIGN_IN_AGAIN: &str = "Run /login to sign in again.";
const MIN_RESET_SECONDS: f64 = 300.0;

#[derive(Debug, Default)]
struct ErrorBody {
    message: String,
    reason: Option<String>,
    /// `(is_allowance, limit)` of the quota violation.
    quota: Option<(bool, Option<f64>)>,
}

fn parse_error_body(body: &str) -> ErrorBody {
    let trimmed = body.trim();
    let raw = || ErrorBody {
        message: trimmed.to_string(),
        ..Default::default()
    };
    let json_text = if trimmed.starts_with('{') || trimmed.starts_with('[') {
        Some(trimmed.to_string())
    } else {
        trimmed
            .lines()
            .find(|l| l.starts_with("data:"))
            .map(|l| l[5..].trim().to_string())
    };
    let Some(parsed) = json_text.and_then(|t| serde_json::from_str::<Value>(&t).ok()) else {
        return raw();
    };
    let first = if parsed.is_array() {
        parsed.get(0).cloned().unwrap_or(Value::Null)
    } else {
        parsed
    };
    let error = &first["error"];
    let Some(message) = error["message"].as_str() else {
        return raw();
    };
    let details = error["details"].as_array().cloned().unwrap_or_default();
    let of_type = |t: &str| {
        details
            .iter()
            .find(|d| d["@type"].as_str().is_some_and(|x| x.ends_with(t)))
            .cloned()
    };
    let reason =
        of_type("google.rpc.ErrorInfo").and_then(|d| d["reason"].as_str().map(String::from));
    let violations = of_type("google.rpc.QuotaFailure")
        .and_then(|d| d["violations"].as_array().cloned())
        .unwrap_or_default();
    static ALLOWANCE_ID: Lazy<Regex> =
        Lazy::new(|| Regex::new("Month|Per30Days|Week|PerDay").unwrap());
    let is_allowance = |v: &Value| {
        v["quotaId"]
            .as_str()
            .is_some_and(|q| ALLOWANCE_ID.is_match(q))
    };
    let violation = violations
        .iter()
        .find(|v| is_allowance(v))
        .or(violations.first());
    let quota = violation.map(|v| {
        // `quotaValue` is an int64, which JSON carries as a string.
        let limit = match &v["quotaValue"] {
            Value::Number(n) => n.as_f64(),
            Value::String(s) if !s.trim().is_empty() => s.trim().parse().ok(),
            _ => None,
        };
        (is_allowance(v), limit)
    });
    ErrorBody {
        message: message.to_string(),
        reason,
        quota,
    }
}

fn format_duration(seconds: f64) -> String {
    let total = (seconds / 60.0).ceil() as u64;
    let (days, hours, minutes) = (total / 1440, (total % 1440) / 60, total % 60);
    if days > 0 {
        format!("{days}d {hours}h")
    } else if hours > 0 {
        format!("{hours}h {minutes}m")
    } else {
        format!("{minutes}m")
    }
}

fn not_on_plan(model_id: &str) -> String {
    format!("{model_id} is not available on the Google AI Ultra plan. Choose another model.")
}

/// Google's message for a non-2xx response plus a hint where it does not say what to do.
pub fn classify_error(
    status: u16,
    retry_after: Option<&str>,
    body: &str,
    model_id: &str,
) -> String {
    let error = parse_error_body(body);
    let message = |hint: Option<String>| {
        [
            Some(status.to_string()),
            Some(error.message.clone()).filter(|m| !m.is_empty()),
            hint,
        ]
        .into_iter()
        .flatten()
        .collect::<Vec<_>>()
        .join(" ")
    };
    if status == 429 {
        static ALLOWANCE: Lazy<Regex> = Lazy::new(|| {
            Regex::new(r"(?i)reached (?:your monthly|today's) .*?(?:allowance|limit)").unwrap()
        });
        static SANITIZED: Lazy<Regex> = Lazy::new(|| {
            Regex::new(r"(?i)rate limit exceeded(?: for model \S+)? \((?:limit: (\d+) )?(?:tokens|requests|usage|allowance) per (?:month|day)\)").unwrap()
        });
        let wait = retry_after
            .and_then(|r| r.trim().parse::<f64>().ok())
            .filter(|w| *w >= 0.0);
        let allowance_message = ALLOWANCE.is_match(&error.message);
        let sanitized = SANITIZED.captures(&error.message);
        let upgrade_only = error.message.contains("Please upgrade your tier")
            && !error.message.contains("Please retry in")
            && wait.is_none();
        let limit_zero = error.quota.and_then(|q| q.1) == Some(0.0);
        if sanitized
            .as_ref()
            .and_then(|c| c.get(1))
            .map(|m| m.as_str())
            == Some("0")
            || (!allowance_message && (limit_zero || upgrade_only))
        {
            return message(Some(not_on_plan(model_id)));
        }
        let long_wait = wait.filter(|w| *w >= MIN_RESET_SECONDS);
        if allowance_message
            || sanitized.is_some()
            || error.quota.is_some_and(|q| q.0)
            || long_wait.is_some()
        {
            let resets_in = long_wait.map(format_duration);
            let learn_more = format!("Learn more: {GUIDE_URL}");
            let hint = if allowance_message {
                [
                    resets_in.map(|r| format!("Resets in {r}.")),
                    Some(learn_more),
                ]
                .into_iter()
                .flatten()
                .collect::<Vec<_>>()
                .join(" ")
            } else {
                format!(
                    "Monthly Google AI Ultra allowance reached{}. Use a Gemini API key until then. {learn_more}",
                    resets_in.map(|r| format!(" (resets in {r})")).unwrap_or_default()
                )
            };
            return message(Some(hint));
        }
        return message(None);
    }
    static NOT_SUPPORTED: Lazy<Regex> = Lazy::new(|| {
        Regex::new(
            r"(?i)not supported for per-user quota|(?:isn't|aren't) supported for this request",
        )
        .unwrap()
    });
    static SCOPES: Lazy<Regex> =
        Lazy::new(|| Regex::new(r"(?i)insufficient authentication scopes").unwrap());
    static CLIENT: Lazy<Regex> =
        Lazy::new(|| Regex::new(r"(?i)oauth client is not authorized").unwrap());
    let reason = error.reason.as_deref();
    let hint = if status == 400 && NOT_SUPPORTED.is_match(&error.message) {
        Some(not_on_plan(model_id))
    } else if status == 401
        || (status == 403
            && (reason == Some("ACCESS_TOKEN_SCOPE_INSUFFICIENT")
                || SCOPES.is_match(&error.message)))
    {
        Some(SIGN_IN_AGAIN.into())
    } else if status == 403
        && (reason == Some("SERVICE_DISABLED") || CLIENT.is_match(&error.message))
    {
        Some("The Google AI Ultra plan is currently unavailable in Pi.".into())
    } else if status == 402 || status == 403 {
        Some(format!(
            "Your Google account does not have an eligible Google AI Ultra plan. Upgrade at {UPGRADE_URL}, or use a Gemini API key."
        ))
    } else {
        None
    };
    message(hint)
}

// ---------------------------------------------------------------------------
// Stream
// ---------------------------------------------------------------------------

struct Converter<'a> {
    model: &'a Model,
    /// Wire step index of the block being built.
    open_step: Option<i64>,
    status: Option<String>,
}

impl Converter<'_> {
    fn handle(&mut self, w: &mut StreamWriter, ev: &Value) -> Result<(), String> {
        let index = ev["index"].as_i64();
        match ev["event_type"].as_str().unwrap_or("") {
            "step.start" => {
                let step = &ev["step"];
                match step["type"].as_str().unwrap_or("") {
                    "thought" => {
                        w.thinking_start();
                        if let Some(sig) = step["signature"].as_str() {
                            w.set_thinking_signature(sig.into(), false);
                        }
                    }
                    "model_output" => w.text_start(),
                    "function_call" => w.toolcall_start(
                        step["id"].as_str().unwrap_or(""),
                        step["name"].as_str().unwrap_or(""),
                    ),
                    // Server-side tool steps (code execution, search, ...) are not shown yet.
                    _ => return Ok(()),
                }
                self.open_step = index;
            }
            "step.delta" if index.is_some() && index == self.open_step => {
                let delta = &ev["delta"];
                match delta["type"].as_str().unwrap_or("") {
                    "text" => w.text_delta(delta["text"].as_str().unwrap_or("")),
                    "thought_summary" => {
                        if delta["content"]["type"] == "text" {
                            w.thinking_delta(delta["content"]["text"].as_str().unwrap_or(""));
                        }
                    }
                    "thought_signature" => {
                        let add = delta["signature"].as_str().unwrap_or("");
                        let current = match w.open_index().and_then(|i| w.partial.content.get(i)) {
                            Some(Content::Thinking(t)) => {
                                t.thinking_signature.clone().unwrap_or_default()
                            }
                            _ => return Ok(()),
                        };
                        w.set_thinking_signature(format!("{current}{add}"), false);
                    }
                    "arguments_delta" => {
                        w.toolcall_delta(delta["arguments"].as_str().unwrap_or(""))
                    }
                    _ => {}
                }
            }
            "step.stop" if index.is_some() && index == self.open_step => {
                self.open_step = None;
                w.end_block();
            }
            "interaction.completed" => {
                let interaction = &ev["interaction"];
                if w.partial.response_id.is_none() {
                    w.partial.response_id = interaction["id"].as_str().map(String::from);
                }
                let usage = &interaction["usage"];
                if usage.is_object() {
                    let n = |k: &str| usage[k].as_u64().unwrap_or(0);
                    let (cached, thought) = (n("total_cached_tokens"), n("total_thought_tokens"));
                    w.partial.usage = Usage {
                        input: n("total_input_tokens").saturating_sub(cached),
                        output: n("total_output_tokens") + thought,
                        cache_read: cached,
                        cache_write: 0,
                        reasoning: Some(thought),
                        total_tokens: n("total_tokens"),
                        cost: Default::default(),
                    };
                    calculate_cost(self.model, &mut w.partial.usage);
                }
                self.status = Some(interaction["status"].as_str().unwrap_or("").to_string());
            }
            "error" => {
                return Err(ev["error"]["message"]
                    .as_str()
                    .unwrap_or("Google stream error")
                    .to_string());
            }
            _ => {}
        }
        Ok(())
    }
}

async fn run(
    model: &Model,
    context: &Context,
    options: &StreamOptions,
    w: &mut StreamWriter,
) -> Result<StopReason, String> {
    let has_auth = options
        .headers
        .iter()
        .any(|(k, v)| k.eq_ignore_ascii_case("authorization") && v.is_some())
        || model
            .headers
            .iter()
            .flat_map(|h| h.keys())
            .any(|k| k.eq_ignore_ascii_case("authorization"));
    if !has_auth {
        return Err(format!("No credentials for provider: {}", model.provider));
    }
    let url = format!(
        "{}/interactions:createPerUserQuota",
        model.base_url.trim_end_matches('/')
    );
    let body = finalize_payload(build_request(model, context, options), options);
    let headers = merge_headers(
        vec![
            ("accept".into(), "text/event-stream".into()),
            ("content-type".into(), "application/json".into()),
        ],
        model,
        options,
    );
    let mut req = http_client().post(&url).headers(headers).json(&body);
    if let Some(t) = options.timeout {
        req = req.timeout(t);
    }
    let resp = tokio::select! {
        r = req.send() => r.map_err(|e| format!("Request failed: {e}"))?,
        _ = options.cancel.cancelled() => return Err(ABORTED.into()),
    };
    if !resp.status().is_success() {
        let status = resp.status().as_u16();
        let retry_after = resp
            .headers()
            .get("retry-after")
            .and_then(|v| v.to_str().ok())
            .map(String::from);
        let text = crate::provider::bounded_body(resp, &options.cancel).await?;
        return Err(classify_error(
            status,
            retry_after.as_deref(),
            &text,
            &model.id,
        ));
    }
    w.start();
    let mut conv = Converter {
        model,
        open_step: None,
        status: None,
    };
    drive_sse(resp, &options.cancel, &mut |ev: crate::sse::SseEvent| {
        // Google sends `[DONE]` after `interaction.completed`.
        if ev.data.is_empty() || ev.data == "[DONE]" {
            return Ok(Flow::Continue);
        }
        let v: Value = serde_json::from_str(&ev.data)
            .map_err(|e| format!("Could not parse Google stream event: {e}"))?;
        conv.handle(w, &v)?;
        Ok(if conv.status.is_some() {
            Flow::Stop
        } else {
            Flow::Continue
        })
    })
    .await?;
    // A stream that closes before interaction.completed is an interrupted turn, not a short answer.
    let Some(status) = conv.status else {
        return Err("Google stream ended before interaction.completed".into());
    };
    w.partial.raw_stop_reason = Some(status.clone());
    match status.as_str() {
        "completed" => Ok(StopReason::Stop),
        "requires_action" => Ok(StopReason::ToolUse),
        "incomplete" => Ok(StopReason::Length),
        other => Err(format!("Interaction ended with status {other}")),
    }
}

/// The `google-interactions` provider.
#[derive(Debug, Clone, Default)]
pub struct GoogleInteractionsProvider;

impl GoogleInteractionsProvider {
    pub fn new() -> Self {
        GoogleInteractionsProvider
    }
}

impl ApiProvider for GoogleInteractionsProvider {
    fn api(&self) -> &str {
        GOOGLE_INTERACTIONS_API
    }

    fn stream(&self, model: &Model, context: &Context, options: &StreamOptions) -> AssistantStream {
        let (mut w, stream) = AssistantStream::channel(model);
        w.partial.stop_reason = StopReason::Pending;
        let model = model.clone();
        let context = context.clone();
        let options = options.clone();
        tokio::spawn(async move {
            let result = run(&model, &context, &options, &mut w).await;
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

    fn model(base: &str) -> Model {
        let mut m = Model::new(
            "gemini-3-pro",
            GOOGLE_INTERACTIONS_API,
            "google-ai-ultra",
            base,
        );
        m.reasoning = true;
        m
    }

    fn auth() -> StreamOptions {
        let mut o = StreamOptions::default();
        o.headers
            .insert("Authorization".into(), Some("Bearer tok".into()));
        o
    }

    #[tokio::test]
    async fn streams_steps() {
        let body = sse_body(&[
            (
                "",
                json!({"event_type": "step.start", "index": 0, "step": {"type": "thought", "signature": "a"}}),
            ),
            (
                "",
                json!({"event_type": "step.delta", "index": 0, "delta": {"type": "thought_summary", "content": {"type": "text", "text": "plan"}}}),
            ),
            (
                "",
                json!({"event_type": "step.delta", "index": 0, "delta": {"type": "thought_signature", "signature": "b"}}),
            ),
            ("", json!({"event_type": "step.stop", "index": 0})),
            (
                "",
                json!({"event_type": "step.start", "index": 1, "step": {"type": "model_output"}}),
            ),
            (
                "",
                json!({"event_type": "step.delta", "index": 1, "delta": {"type": "text", "text": "ok"}}),
            ),
            ("", json!({"event_type": "step.stop", "index": 1})),
            (
                "",
                json!({"event_type": "step.start", "index": 2, "step": {"type": "function_call", "id": "f1", "name": "read"}}),
            ),
            (
                "",
                json!({"event_type": "step.delta", "index": 2, "delta": {"type": "arguments_delta", "arguments": "{\"path\":\"x\"}"}}),
            ),
            ("", json!({"event_type": "step.stop", "index": 2})),
            (
                "",
                json!({"event_type": "interaction.completed", "interaction": {"id": "i1", "status": "requires_action", "usage": {"total_input_tokens": 10, "total_cached_tokens": 4, "total_output_tokens": 3, "total_thought_tokens": 2, "total_tokens": 15}}}),
            ),
        ]);
        let server = serve(Canned::sse(body)).await;
        let ctx = normalize_context(
            "sys",
            &[Tool {
                name: "read".into(),
                description: "r".into(),
                parameters: json!({"type": "object"}),
            }],
            vec![Message::User(UserMessage::new("hi"))],
        );
        let opts = StreamOptions {
            reasoning: Some(ThinkingLevel::High),
            ..auth()
        };
        let (_, msg) = collect(GoogleInteractionsProvider::new().stream(
            &model(&server.base_url),
            &ctx,
            &opts,
        ))
        .await;
        assert_eq!(
            msg.stop_reason,
            StopReason::ToolUse,
            "{:?}",
            msg.error_message
        );
        assert!(
            matches!(&msg.content[0], Content::Thinking(t) if t.thinking == "plan" && t.thinking_signature.as_deref() == Some("ab"))
        );
        assert!(
            matches!(&msg.content[2], Content::ToolCall(t) if t.arguments == json!({"path": "x"}))
        );
        assert_eq!(
            (msg.usage.input, msg.usage.output, msg.usage.cache_read),
            (6, 5, 4)
        );
        let req = server.last();
        assert_eq!(req.path, "/interactions:createPerUserQuota");
        assert_eq!(req.headers["authorization"], "Bearer tok");
        assert_eq!(req.body["store"], false);
        assert_eq!(req.body["system_instruction"], "sys");
        assert_eq!(req.body["generation_config"]["thinking_level"], "high");
        assert_eq!(
            req.body["input"],
            json!([{"type": "user_input", "content": [{"type": "text", "text": "hi"}]}])
        );
    }

    #[test]
    fn unsigned_tool_calls_get_the_sentinel_thought() {
        let m = model("");
        let mut other = AssistantMessage::empty(&m);
        other.provider = "openai".into();
        other.model = "gpt".into();
        other.content = vec![
            Content::text("calling"),
            Content::ToolCall(ToolCall {
                id: "c".into(),
                name: "read".into(),
                arguments: json!({}),
                thought_signature: None,
                namespace: None,
                arguments_error: None,
            }),
        ];
        let steps = convert_messages(
            &m,
            &[
                Message::User(UserMessage::new("go")),
                Message::Assistant(other),
            ],
        );
        assert_eq!(steps[1]["type"], "model_output");
        assert_eq!(
            steps[2],
            json!({"type": "thought", "signature": SKIP_THOUGHT_SIGNATURE})
        );
        assert_eq!(steps[3]["type"], "function_call");
    }

    #[test]
    fn classifies_plan_errors() {
        let body = r#"{"error":{"message":"You have reached your monthly allowance."}}"#;
        assert_eq!(
            classify_error(429, Some("90000"), body, "m"),
            "429 You have reached your monthly allowance. Resets in 1d 1h. Learn more: https://ai.dev/connect"
        );
        let body = r#"{"error":{"message":"Quota exceeded","details":[{"@type":"type.googleapis.com/google.rpc.QuotaFailure","violations":[{"quotaId":"PerMinute","quotaValue":"0"}]}]}}"#;
        assert!(classify_error(429, None, body, "gemini-x").ends_with(
            "gemini-x is not available on the Google AI Ultra plan. Choose another model."
        ));
        assert_eq!(
            classify_error(429, Some("5"), r#"{"error":{"message":"slow"}}"#, "m"),
            "429 slow"
        );
        assert_eq!(
            classify_error(401, None, r#"[{"error":{"message":"bad token"}}]"#, "m"),
            "401 bad token Run /login to sign in again."
        );
        assert!(
            classify_error(403, None, "data: {\"error\":{\"message\":\"nope\"}}", "m")
                .contains("eligible Google AI Ultra plan")
        );
        assert_eq!(classify_error(500, None, "oops", "m"), "500 oops");
    }

    #[tokio::test]
    async fn needs_credentials_and_a_completed_event() {
        let server = serve(Canned::sse(sse_body(&[(
            "",
            json!({"event_type": "step.start", "index": 0, "step": {"type": "model_output"}}),
        )])))
        .await;
        let (_, msg) = collect(GoogleInteractionsProvider::new().stream(
            &model(&server.base_url),
            &normalize_context("", &[], vec![]),
            &StreamOptions::default(),
        ))
        .await;
        assert_eq!(
            msg.error_message.as_deref(),
            Some("No credentials for provider: google-ai-ultra")
        );
        let (_, msg) = collect(GoogleInteractionsProvider::new().stream(
            &model(&server.base_url),
            &normalize_context("", &[], vec![]),
            &auth(),
        ))
        .await;
        assert_eq!(
            msg.error_message.as_deref(),
            Some("Google stream ended before interaction.completed")
        );
    }
}
