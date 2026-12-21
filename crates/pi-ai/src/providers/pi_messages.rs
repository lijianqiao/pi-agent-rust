//! `pi-messages` API: pi's own message protocol.
//!
//! Port of `packages/ai/src/api/pi-messages.ts`. The request is one POST of
//! `{model, context, options}` to `<baseUrl>/messages`; the response is SSE whose data are pi's
//! own assistant-message events (`text_delta`, `toolcall_end`, ...) ending with `done` or
//! `error`. This is the wire protocol of the Radius gateway; any backend can speak it (e.g. a
//! models.json custom provider with `"api": "pi-messages"`).
//!
//! Because the events already have pi's shape, the provider only replays them onto the
//! [`StreamWriter`], checking that each `contentIndex` names the block being built.

use super::common::*;
use crate::provider::{
    finalize_payload, http_client, merge_headers, ApiProvider, CacheRetention, StreamOptions,
    ToolChoice, ABORTED,
};
use crate::stream::{AssistantStream, StreamWriter};
use crate::types::*;
use serde_json::{json, Map, Value};

pub const PI_MESSAGES_API: &str = "pi-messages";

fn cache_retention(options: &StreamOptions) -> Option<&'static str> {
    // `Short` is our default, i.e. "unset": the backend's defaults apply. Only an explicit
    // choice, or the legacy env opt-in, is sent.
    match options.cache_retention {
        CacheRetention::Long => Some("long"),
        CacheRetention::None => Some("none"),
        CacheRetention::Short => {
            (std::env::var("PI_CACHE_RETENTION").as_deref() == Ok("long")).then_some("long")
        }
    }
}

/// The request body (before `on_payload`).
pub fn build_payload(model: &Model, context: &Context, options: &StreamOptions) -> Value {
    let mut opts = Map::new();
    if let Some(t) = options.temperature {
        opts.insert("temperature".into(), json!(t));
    }
    if let Some(m) = options.max_tokens {
        opts.insert("maxTokens".into(), json!(m));
    }
    if let Some(r) = options.reasoning {
        opts.insert("reasoning".into(), json!(r));
    }
    if let Some(c) = cache_retention(options) {
        opts.insert("cacheRetention".into(), json!(c));
    }
    if let Some(s) = &options.session_id {
        opts.insert("sessionId".into(), json!(s));
    }
    if options.tool_choice == ToolChoice::None {
        opts.insert("toolChoice".into(), json!("none"));
    }
    json!({"model": model.id, "context": context, "options": opts})
}

/// `"<status> <reason>: <message> (<code>)"`, as in the original.
fn format_response_error(status: reqwest::StatusCode, body: &str) -> String {
    let error = serde_json::from_str::<Value>(body)
        .ok()
        .and_then(|v| v.get("error").filter(|e| e.is_object()).cloned());
    let message = error
        .as_ref()
        .and_then(|e| e.get("message"))
        .and_then(Value::as_str)
        .unwrap_or(body);
    let code = error
        .as_ref()
        .and_then(|e| e.get("code"))
        .and_then(Value::as_str)
        .map(|c| format!(" ({c})"))
        .unwrap_or_default();
    format!(
        "{} {}: {message}{code}",
        status.as_u16(),
        status.canonical_reason().unwrap_or("")
    )
}

fn index_of(event: &Value) -> Option<Result<usize, ()>> {
    let v = event.get("contentIndex")?;
    Some(v.as_u64().map(|n| n as usize).ok_or(()))
}

/// Replay one wire event. Returns `Some(result)` for the terminal `done`/`error` event.
fn apply(
    w: &mut StreamWriter,
    event: &Value,
) -> Result<Option<Result<StopReason, String>>, String> {
    let ty = event.get("type").and_then(Value::as_str).unwrap_or("");
    // The index comes from the wire. A start adds the next block; anything else must name the
    // block that is open.
    if let Some(index) = index_of(event) {
        let expected = if ty.ends_with("_start") {
            Some(w.partial.content.len())
        } else {
            w.open_index()
        };
        if index.ok() != expected || expected.is_none() {
            return Err(format!(
                "Invalid contentIndex {} in pi-messages {ty} event",
                event["contentIndex"]
            ));
        }
    }
    let s = |k: &str| {
        event
            .get(k)
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string()
    };
    match ty {
        "start" => w.start(),
        "text_start" => w.text_start(),
        "text_delta" => w.text_delta(&s("delta")),
        "text_end" => {
            let content = s("content");
            let sig = event
                .get("contentSignature")
                .and_then(Value::as_str)
                .map(String::from);
            if let Some(Content::Text(t)) =
                w.open_index().and_then(|i| w.partial.content.get_mut(i))
            {
                t.text = content;
                t.text_signature = sig;
            }
            w.end_block();
        }
        "thinking_start" => w.thinking_start(),
        "thinking_delta" => w.thinking_delta(&s("delta")),
        "thinking_end" => {
            let content = s("content");
            let sig = event
                .get("contentSignature")
                .and_then(Value::as_str)
                .map(String::from);
            let redacted = event.get("redacted").and_then(Value::as_bool);
            if let Some(Content::Thinking(t)) =
                w.open_index().and_then(|i| w.partial.content.get_mut(i))
            {
                t.thinking = content;
                t.thinking_signature = sig;
                t.redacted = redacted;
            }
            w.end_block();
        }
        "toolcall_start" => w.toolcall_start(&s("id"), &s("toolName")),
        "toolcall_delta" => w.toolcall_delta(&s("delta")),
        "toolcall_end" => {
            let tc: ToolCall =
                serde_json::from_value(event.get("toolCall").cloned().unwrap_or(Value::Null))
                    .map_err(|e| {
                        format!("Invalid toolCall in pi-messages toolcall_end event: {e}")
                    })?;
            let json = tc.arguments.to_string();
            w.with_open_toolcall(|open| *open = tc);
            // The final arguments win over the streamed ones.
            w.set_toolcall_json(&json);
            w.end_block();
        }
        "done" | "error" => {
            if let Some(u) = event.get("usage") {
                if let Ok(u) = serde_json::from_value::<Usage>(u.clone()) {
                    w.partial.usage = u;
                }
            }
            if let Some(id) = event.get("responseId").and_then(Value::as_str) {
                w.partial.response_id = Some(id.into());
            }
            if let Some(m) = event.get("responseModel").and_then(Value::as_str) {
                w.partial.response_model = Some(m.into());
            }
            let reason: StopReason =
                serde_json::from_value(event.get("reason").cloned().unwrap_or(Value::Null))
                    .unwrap_or(if ty == "done" {
                        StopReason::Stop
                    } else {
                        StopReason::Error
                    });
            if ty == "done" {
                return Ok(Some(Ok(reason)));
            }
            let msg = event
                .get("errorMessage")
                .and_then(Value::as_str)
                .unwrap_or("An unknown error occurred")
                .to_string();
            return Ok(Some(Err(if reason == StopReason::Aborted {
                ABORTED.into()
            } else {
                msg
            })));
        }
        // Unknown event types are ignored, like the TS converter's fall-through.
        _ => {}
    }
    Ok(None)
}

async fn run(
    model: &Model,
    context: &Context,
    options: &StreamOptions,
    w: &mut StreamWriter,
) -> Result<StopReason, String> {
    let Some(key) = api_key(options) else {
        return Err(format!(
            "No API key provided for provider \"{}\"",
            model.provider
        ));
    };
    let url = format!("{}/messages", model.base_url.trim_end_matches('/'));
    let body = finalize_payload(build_payload(model, context, options), options);
    let headers = merge_headers(
        vec![
            ("authorization".into(), format!("Bearer {key}")),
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
        let status = resp.status();
        let text = crate::provider::bounded_body(resp, &options.cancel).await?;
        return Err(format_response_error(status, &text));
    }
    let mut outcome = None;
    drive_sse(resp, &options.cancel, &mut |ev: crate::sse::SseEvent| {
        let data = ev.data.trim();
        if data.is_empty() || data == "[DONE]" {
            return Ok(Flow::Continue);
        }
        let event: Value = serde_json::from_str(data)
            .map_err(|e| format!("Could not parse pi-messages event: {e}"))?;
        if event.is_null() {
            return Ok(Flow::Continue);
        }
        match apply(w, &event)? {
            Some(r) => {
                outcome = Some(r);
                Ok(Flow::Stop)
            }
            None => Ok(Flow::Continue),
        }
    })
    .await?;
    outcome.unwrap_or_else(|| {
        Err(format!(
            "{} stream ended without a terminal event",
            model.provider
        ))
    })
}

/// The `pi-messages` provider.
#[derive(Debug, Clone, Default)]
pub struct PiMessagesProvider;

impl PiMessagesProvider {
    pub fn new() -> Self {
        PiMessagesProvider
    }
}

impl ApiProvider for PiMessagesProvider {
    fn api(&self) -> &str {
        PI_MESSAGES_API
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
        Model::new("radius/auto", PI_MESSAGES_API, "radius", base)
    }

    fn ctx() -> Context {
        normalize_context("sys", &[], vec![Message::User(UserMessage::new("hi"))])
    }

    #[tokio::test]
    async fn replays_wire_events() {
        let body = sse_body(&[
            ("", json!({"type": "start"})),
            ("", json!({"type": "thinking_start", "contentIndex": 0})),
            (
                "",
                json!({"type": "thinking_delta", "contentIndex": 0, "delta": "hm"}),
            ),
            (
                "",
                json!({"type": "thinking_end", "contentIndex": 0, "content": "hmm", "contentSignature": "s1"}),
            ),
            ("", json!({"type": "text_start", "contentIndex": 1})),
            (
                "",
                json!({"type": "text_delta", "contentIndex": 1, "delta": "Hi"}),
            ),
            (
                "",
                json!({"type": "text_end", "contentIndex": 1, "content": "Hi"}),
            ),
            (
                "",
                json!({"type": "toolcall_start", "contentIndex": 2, "id": "c1", "toolName": "read"}),
            ),
            (
                "",
                json!({"type": "toolcall_delta", "contentIndex": 2, "delta": "{\"pa"}),
            ),
            (
                "",
                json!({"type": "toolcall_end", "contentIndex": 2, "toolCall": {"type": "toolCall", "id": "c1", "name": "read", "arguments": {"path": "a"}}}),
            ),
            (
                "",
                json!({"type": "done", "reason": "toolUse", "responseId": "r9", "usage": {"input": 5, "output": 3, "cacheRead": 0, "cacheWrite": 0, "totalTokens": 8, "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "total": 0.5}}}),
            ),
        ]);
        let server = serve(Canned::sse(body)).await;
        let opts = StreamOptions {
            api_key: Some("k".into()),
            reasoning: Some(ThinkingLevel::High),
            session_id: Some("sess".into()),
            ..Default::default()
        };
        let (types, msg) =
            collect(PiMessagesProvider::new().stream(&model(&server.base_url), &ctx(), &opts))
                .await;
        assert_eq!(
            msg.stop_reason,
            StopReason::ToolUse,
            "{:?}",
            msg.error_message
        );
        assert_eq!(types.iter().filter(|t| t.ends_with("_end")).count(), 3);
        assert!(
            matches!(&msg.content[0], Content::Thinking(t) if t.thinking == "hmm" && t.thinking_signature.as_deref() == Some("s1"))
        );
        assert!(
            matches!(&msg.content[2], Content::ToolCall(t) if t.arguments == json!({"path": "a"}))
        );
        assert_eq!(msg.usage.total_tokens, 8);
        assert_eq!(msg.response_id.as_deref(), Some("r9"));
        let req = server.last();
        assert_eq!(req.path, "/messages");
        assert_eq!(req.headers["authorization"], "Bearer k");
        assert_eq!(req.body["model"], "radius/auto");
        assert_eq!(
            req.body["options"],
            json!({"reasoning": "high", "sessionId": "sess"})
        );
        assert_eq!(req.body["context"]["messages"][0]["role"], "system");
    }

    #[tokio::test]
    async fn errors_and_bad_indexes() {
        let opts = StreamOptions {
            api_key: Some("k".into()),
            ..Default::default()
        };
        let server = serve(Canned::json(
            429,
            r#"{"error":{"message":"slow down","code":"rate_limited"}}"#,
        ))
        .await;
        let (_, msg) =
            collect(PiMessagesProvider::new().stream(&model(&server.base_url), &ctx(), &opts))
                .await;
        assert_eq!(
            msg.error_message.as_deref(),
            Some("429 Too Many Requests: slow down (rate_limited)")
        );

        let body = sse_body(&[(
            "",
            json!({"type": "error", "reason": "error", "errorMessage": "upstream failed", "usage": {"input": 1, "output": 0, "cacheRead": 0, "cacheWrite": 0, "totalTokens": 1, "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "total": 0}}}),
        )]);
        let server = serve(Canned::sse(body)).await;
        let (_, msg) =
            collect(PiMessagesProvider::new().stream(&model(&server.base_url), &ctx(), &opts))
                .await;
        assert_eq!(msg.stop_reason, StopReason::Error);
        assert_eq!(msg.error_message.as_deref(), Some("upstream failed"));

        let body = sse_body(&[(
            "",
            json!({"type": "text_delta", "contentIndex": 5, "delta": "x"}),
        )]);
        let server = serve(Canned::sse(body)).await;
        let (_, msg) =
            collect(PiMessagesProvider::new().stream(&model(&server.base_url), &ctx(), &opts))
                .await;
        assert_eq!(
            msg.error_message.as_deref(),
            Some("Invalid contentIndex 5 in pi-messages text_delta event")
        );

        let server = serve(Canned::sse(sse_body(&[("", json!({"type": "start"}))]))).await;
        let (_, msg) =
            collect(PiMessagesProvider::new().stream(&model(&server.base_url), &ctx(), &opts))
                .await;
        assert_eq!(
            msg.error_message.as_deref(),
            Some("radius stream ended without a terminal event")
        );

        let (_, msg) = collect(PiMessagesProvider::new().stream(
            &model(&server.base_url),
            &ctx(),
            &StreamOptions::default(),
        ))
        .await;
        assert_eq!(
            msg.error_message.as_deref(),
            Some("No API key provided for provider \"radius\"")
        );
    }
}
