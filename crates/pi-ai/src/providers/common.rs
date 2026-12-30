//! Helpers shared by the HTTP provider adapters.
//!
//! Ports of `transform-messages.ts`, `simple-options.ts`, `utils/estimate.ts` and
//! `utils/hash.ts` from the TypeScript package, plus the SSE driving loop.

use crate::provider::{fail, merge_headers, post_json, StreamOptions, ABORTED};
use crate::sse::{sse_stream, SseEvent};
use crate::stream::StreamWriter;
use crate::types::*;
use futures::StreamExt;
use serde_json::Value;
use tokio_util::sync::CancellationToken;

// ---------------------------------------------------------------------------
// Hashing
// ---------------------------------------------------------------------------

/// Port of the TS `shortHash` (cyrb53-style over UTF-16 code units, base-36 output).
pub fn short_hash(s: &str) -> String {
    let mut h1: u32 = 0xdeadbeef;
    let mut h2: u32 = 0x41c6ce57;
    for ch in s.encode_utf16() {
        let ch = ch as u32;
        h1 = (h1 ^ ch).wrapping_mul(2654435761);
        h2 = (h2 ^ ch).wrapping_mul(1597334677);
    }
    h1 = (h1 ^ (h1 >> 16)).wrapping_mul(2246822507) ^ (h2 ^ (h2 >> 13)).wrapping_mul(3266489909);
    h2 = (h2 ^ (h2 >> 16)).wrapping_mul(2246822507) ^ (h1 ^ (h1 >> 13)).wrapping_mul(3266489909);
    format!("{}{}", to_base36(h2), to_base36(h1))
}

fn to_base36(mut n: u32) -> String {
    if n == 0 {
        return "0".into();
    }
    let digits = b"0123456789abcdefghijklmnopqrstuvwxyz";
    let mut out = vec![];
    while n > 0 {
        out.push(digits[(n % 36) as usize]);
        n /= 36;
    }
    out.reverse();
    String::from_utf8(out).unwrap_or_default()
}

/// Replace every character outside `[a-zA-Z0-9_-]` with `_`.
pub fn sanitize_id(id: &str) -> String {
    id.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

/// First `n` characters of `s`.
pub fn take_chars(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

// ---------------------------------------------------------------------------
// Token estimates and max_tokens clamping (simple-options.ts)
// ---------------------------------------------------------------------------

const CHARS_PER_TOKEN: f64 = 3.5;
const ESTIMATED_IMAGE_CHARS: usize = 4800;
const CONTEXT_SAFETY_TOKENS: i64 = 4096;
const CONTEXT_SAFETY_RATIO: f64 = 0.15;
const MIN_OUTPUT_WITH_RATIO_MARGIN: i64 = 32768;
/// Tokens always left for the answer when a thinking budget shares the response ceiling.
pub const MIN_ANSWER_TOKENS: u64 = 1024;

fn utf16_len(s: &str) -> usize {
    s.encode_utf16().count()
}

fn tokens_for_chars(chars: usize) -> u64 {
    (chars as f64 / CHARS_PER_TOKEN).ceil() as u64
}

fn content_chars(content: &[Content]) -> usize {
    content
        .iter()
        .map(|b| match b {
            Content::Text(t) => utf16_len(&t.text),
            Content::Image(_) => ESTIMATED_IMAGE_CHARS,
            Content::Thinking(t) => utf16_len(&t.thinking),
            Content::ToolCall(tc) => utf16_len(&tc.name) + utf16_len(&tc.arguments.to_string()),
        })
        .sum()
}

/// Rough token count of one message (chars / 3.5).
pub fn estimate_message_tokens(m: &Message) -> u64 {
    match m {
        Message::System(s) => {
            let mut t = tokens_for_chars(utf16_len(&crate::transcript::system_message_text(s)));
            if let Some(tools) = &s.tools_added {
                if !tools.is_empty() {
                    t += tokens_for_chars(utf16_len(
                        &serde_json::to_string(tools).unwrap_or_default(),
                    ));
                }
            }
            if let Some(tools) = &s.tools_removed {
                if !tools.is_empty() {
                    t += tokens_for_chars(utf16_len(
                        &serde_json::to_string(tools).unwrap_or_default(),
                    ));
                }
            }
            t
        }
        Message::User(u) => match &u.content {
            MessageContent::Text(s) => tokens_for_chars(utf16_len(s)),
            MessageContent::Blocks(b) => tokens_for_chars(content_chars(b)),
        },
        Message::ToolResult(r) => tokens_for_chars(content_chars(&r.content)),
        Message::Assistant(a) => tokens_for_chars(content_chars(&a.content)),
    }
}

fn usage_context_tokens(u: &Usage) -> u64 {
    if u.total_tokens > 0 {
        u.total_tokens
    } else {
        u.input + u.output + u.cache_read + u.cache_write
    }
}

/// Estimated context tokens: last usable assistant usage + estimates of what follows it.
pub fn estimate_context_tokens(messages: &[Message]) -> u64 {
    let mut latest_prefix = i64::MIN;
    let mut usage_info: Option<(u64, usize)> = None;
    for (i, m) in messages.iter().enumerate() {
        if let Message::Assistant(a) = m {
            if a.timestamp >= latest_prefix
                && !matches!(a.stop_reason, StopReason::Aborted | StopReason::Error)
                && usage_context_tokens(&a.usage) > 0
            {
                usage_info = Some((usage_context_tokens(&a.usage), i));
            }
        }
        latest_prefix = latest_prefix.max(m.timestamp());
    }
    match usage_info {
        Some((tokens, idx)) => {
            tokens
                + messages[idx + 1..]
                    .iter()
                    .map(estimate_message_tokens)
                    .sum::<u64>()
        }
        None => messages.iter().map(estimate_message_tokens).sum(),
    }
}

/// Fit `max_tokens` into the context window, leaving room for an input that counts higher than estimated.
pub fn clamp_max_tokens_to_context(model: &Model, context: &Context, max_tokens: u64) -> u64 {
    if model.context_window == 0 {
        return max_tokens.max(1);
    }
    let input = estimate_context_tokens(&context.messages) as i64;
    let window = model.context_window as i64;
    let margin = CONTEXT_SAFETY_TOKENS.max((input as f64 * CONTEXT_SAFETY_RATIO).ceil() as i64);
    let mut room = window - input - margin;
    if room < MIN_OUTPUT_WITH_RATIO_MARGIN {
        room = MIN_OUTPUT_WITH_RATIO_MARGIN.min(window - input - CONTEXT_SAFETY_TOKENS);
    }
    (max_tokens as i64).min(room.max(1)).max(1) as u64
}

/// `options.max_tokens ?? model.max_tokens`, clamped to the context (TS `buildBaseOptions`).
pub fn base_max_tokens(model: &Model, context: &Context, options: &StreamOptions) -> u64 {
    clamp_max_tokens_to_context(
        model,
        context,
        options.max_tokens.unwrap_or(model.max_tokens),
    )
}

/// Thinking budget for a level; xhigh and max use the high budget (TS `thinkingBudgetForLevel`).
pub fn thinking_budget_for_level(level: ThinkingLevel, budgets: Option<&ThinkingBudgets>) -> u64 {
    let level = match level {
        ThinkingLevel::Xhigh | ThinkingLevel::Max => ThinkingLevel::High,
        l => l,
    };
    crate::provider::thinking_budget(level, budgets)
}

/// Cap a thinking budget so at least [`MIN_ANSWER_TOKENS`] remain under a shared ceiling.
pub fn clamp_thinking_budget_to_answer_room(budget: u64, ceiling: u64) -> u64 {
    budget.min(ceiling.saturating_sub(MIN_ANSWER_TOKENS))
}

/// TS `adjustMaxTokensForThinking`: returns `(max_tokens, thinking_budget)`.
pub fn adjust_max_tokens_for_thinking(
    base_max_tokens: Option<u64>,
    model_max_tokens: u64,
    level: ThinkingLevel,
    budgets: Option<&ThinkingBudgets>,
) -> (u64, u64) {
    let mut budget = thinking_budget_for_level(level, budgets);
    let max_tokens = match base_max_tokens {
        None => model_max_tokens,
        Some(b) => (b + budget).min(model_max_tokens),
    };
    if max_tokens <= budget {
        budget = clamp_thinking_budget_to_answer_room(budget, max_tokens);
    }
    (max_tokens, budget)
}

/// The requested reasoning level, clamped to the model; `None` when off.
pub fn clamped_reasoning(model: &Model, options: &StreamOptions) -> Option<ThinkingLevel> {
    let level = options.reasoning?;
    if level == ThinkingLevel::Off {
        return None;
    }
    let clamped = model.clamp_thinking_level(level);
    if clamped == ThinkingLevel::Off {
        None
    } else {
        Some(clamped)
    }
}

/// The requested reasoning level without clamping; `None` when off.
pub fn requested_reasoning(options: &StreamOptions) -> Option<ThinkingLevel> {
    options.reasoning.filter(|l| *l != ThinkingLevel::Off)
}

/// Raw `thinkingLevelMap` entry: `None` = not mentioned, `Some(None)` = explicit null.
pub fn level_map_entry<'a>(model: &'a Model, key: &str) -> Option<Option<&'a str>> {
    model
        .thinking_level_map
        .as_ref()?
        .get(key)
        .map(|v| v.as_deref())
}

/// `thinkingLevelMap[level] ?? level` (TS idiom): mapped string, or the level name when unmapped or null.
pub fn mapped_level_or_self(model: &Model, level: ThinkingLevel) -> String {
    match level_map_entry(model, level.as_str()) {
        Some(Some(v)) => v.to_string(),
        _ => level.as_str().to_string(),
    }
}

/// Whether `thinkingLevelMap.off` is an explicit null (thinking cannot be turned off).
pub fn off_is_null(model: &Model) -> bool {
    matches!(level_map_entry(model, "off"), Some(None))
}

// ---------------------------------------------------------------------------
// Message transformation (transform-messages.ts)
// ---------------------------------------------------------------------------

const NON_VISION_USER_IMAGE_PLACEHOLDER: &str = "(image omitted: model does not support images)";
const NON_VISION_TOOL_IMAGE_PLACEHOLDER: &str =
    "(tool image omitted: model does not support images)";
const ERROR_TOOL_IMAGE_PLACEHOLDER: &str = "(image attached after the tool results)";

fn replace_images_with_placeholder(content: &[Content], placeholder: &str) -> Vec<Content> {
    let mut out = vec![];
    let mut previous_was_placeholder = false;
    for block in content {
        if matches!(block, Content::Image(_)) {
            if !previous_was_placeholder {
                out.push(Content::text(placeholder));
            }
            previous_was_placeholder = true;
            continue;
        }
        previous_was_placeholder = block.as_text() == Some(placeholder);
        out.push(block.clone());
    }
    out
}

/// An error tool result split into a text-only result and the images to send after the results.
pub struct SplitErrorToolResult {
    pub content: Vec<Content>,
    pub caption: String,
    pub images: Vec<ImageContent>,
}

/// Split the images out of an error tool result (Anthropic rejects images in error results).
pub fn split_error_tool_result_images(msg: &ToolResultMessage) -> Option<SplitErrorToolResult> {
    if !msg.is_error {
        return None;
    }
    let images: Vec<ImageContent> = msg
        .content
        .iter()
        .filter_map(|c| match c {
            Content::Image(i) => Some(i.clone()),
            _ => None,
        })
        .collect();
    if images.is_empty() {
        return None;
    }
    Some(SplitErrorToolResult {
        content: replace_images_with_placeholder(&msg.content, ERROR_TOOL_IMAGE_PLACEHOLDER),
        caption: format!(
            "Images from the error result of tool call {} ({}):",
            msg.tool_call_id, msg.tool_name
        ),
        images,
    })
}

/// Normalizes a tool call id from a foreign assistant message: `(id, source message) -> id`.
pub type NormalizeToolCallId<'a> = &'a dyn Fn(&str, &AssistantMessage) -> String;

/// Port of `transformMessages`: downgrade images for non-vision models, drop foreign thinking,
/// normalize foreign tool call ids, drop errored/aborted assistant turns and add synthetic
/// results for orphaned tool calls.
pub fn transform_messages(
    messages: &[Message],
    model: &Model,
    normalize: Option<NormalizeToolCallId>,
) -> Vec<Message> {
    let vision = model.supports_images();
    let mut id_map: std::collections::HashMap<String, String> = Default::default();

    let transformed: Vec<Message> = messages
        .iter()
        .map(|msg| match msg {
            Message::System(_) => msg.clone(),
            Message::User(u) => {
                if vision {
                    return msg.clone();
                }
                match &u.content {
                    MessageContent::Blocks(b) => Message::User(UserMessage {
                        content: MessageContent::Blocks(replace_images_with_placeholder(
                            b,
                            NON_VISION_USER_IMAGE_PLACEHOLDER,
                        )),
                        timestamp: u.timestamp,
                    }),
                    _ => msg.clone(),
                }
            }
            Message::ToolResult(r) => {
                let mut r = r.clone();
                if !vision {
                    r.content = replace_images_with_placeholder(
                        &r.content,
                        NON_VISION_TOOL_IMAGE_PLACEHOLDER,
                    );
                }
                if let Some(n) = id_map.get(&r.tool_call_id) {
                    r.tool_call_id = n.clone();
                }
                Message::ToolResult(r)
            }
            Message::Assistant(a) => {
                let same_model =
                    a.provider == model.provider && a.api == model.api && a.model == model.id;
                let mut out = a.clone();
                out.content = a
                    .content
                    .iter()
                    .filter_map(|block| match block {
                        Content::Thinking(t) => {
                            if !same_model {
                                return None;
                            }
                            if t.redacted == Some(true)
                                || t.thinking_signature
                                    .as_deref()
                                    .is_some_and(|s| !s.is_empty())
                            {
                                return Some(block.clone());
                            }
                            if t.thinking.trim().is_empty() {
                                return None;
                            }
                            Some(block.clone())
                        }
                        Content::Text(t) => {
                            if same_model {
                                Some(block.clone())
                            } else {
                                Some(Content::text(t.text.clone()))
                            }
                        }
                        Content::ToolCall(tc) => {
                            let mut tc = tc.clone();
                            if !same_model {
                                tc.thought_signature = None;
                                if let Some(f) = normalize {
                                    let n = f(&tc.id, a);
                                    if n != tc.id {
                                        id_map.insert(tc.id.clone(), n.clone());
                                        tc.id = n;
                                    }
                                }
                            }
                            Some(Content::ToolCall(tc))
                        }
                        Content::Image(_) => Some(block.clone()),
                    })
                    .collect();
                Message::Assistant(out)
            }
        })
        .collect();

    // Second pass: drop failed turns, add synthetic results for orphaned tool calls.
    let mut result: Vec<Message> = vec![];
    let mut pending: Vec<ToolCall> = vec![];
    let mut existing: std::collections::HashSet<String> = Default::default();
    let mut held_system: Vec<Message> = vec![];
    fn close(
        result: &mut Vec<Message>,
        pending: &mut Vec<ToolCall>,
        existing: &mut std::collections::HashSet<String>,
        held: &mut Vec<Message>,
    ) {
        for tc in pending.drain(..) {
            if !existing.contains(&tc.id) {
                result.push(Message::ToolResult(ToolResultMessage {
                    tool_call_id: tc.id.clone(),
                    tool_name: tc.name.clone(),
                    content: vec![Content::text("No result provided")],
                    details: None,
                    is_error: true,
                    timestamp: now_ms(),
                    duration_ms: None,
                }));
            }
        }
        existing.clear();
        result.append(held);
    }
    for msg in transformed {
        match &msg {
            Message::Assistant(a) => {
                close(&mut result, &mut pending, &mut existing, &mut held_system);
                if matches!(a.stop_reason, StopReason::Error | StopReason::Aborted) {
                    continue;
                }
                let calls: Vec<ToolCall> = a
                    .content
                    .iter()
                    .filter_map(|c| match c {
                        Content::ToolCall(tc) => Some(tc.clone()),
                        _ => None,
                    })
                    .collect();
                if !calls.is_empty() {
                    pending = calls;
                    existing.clear();
                }
                result.push(msg);
            }
            Message::ToolResult(r) => {
                existing.insert(r.tool_call_id.clone());
                result.push(msg);
            }
            Message::System(_) => {
                if pending.is_empty() {
                    result.push(msg);
                } else {
                    held_system.push(msg);
                }
            }
            Message::User(_) => {
                close(&mut result, &mut pending, &mut existing, &mut held_system);
                result.push(msg);
            }
        }
    }
    close(&mut result, &mut pending, &mut existing, &mut held_system);
    result
}

// ---------------------------------------------------------------------------
// Headers and auth
// ---------------------------------------------------------------------------

/// Effective value of a header after model and option headers are applied (None = absent/removed).
pub fn effective_header(model: &Model, options: &StreamOptions, name: &str) -> Option<String> {
    let mut value: Option<String> = None;
    if let Some(h) = &model.headers {
        for (k, v) in h {
            if k.eq_ignore_ascii_case(name) {
                value = Some(v.clone());
            }
        }
    }
    for (k, v) in &options.headers {
        if k.eq_ignore_ascii_case(name) {
            value = v.clone();
        }
    }
    value
}

/// Whether a non-empty header is configured.
pub fn has_header(model: &Model, options: &StreamOptions, name: &str) -> bool {
    effective_header(model, options, name).is_some_and(|v| !v.trim().is_empty())
}

/// The API key, if any (empty strings count as missing).
pub fn api_key(options: &StreamOptions) -> Option<String> {
    options.api_key.clone().filter(|k| !k.is_empty())
}

pub fn no_api_key_error(model: &Model) -> String {
    format!("No API key for provider: {}", model.provider)
}

/// GitHub Copilot dynamic headers (X-Initiator, Openai-Intent, Copilot-Vision-Request).
pub fn copilot_headers(messages: &[Message]) -> Vec<(String, String)> {
    let initiator = match messages.last() {
        Some(m) if m.role() != "user" => "agent",
        _ => "user",
    };
    let has_images = messages.iter().any(|m| match m {
        Message::User(u) => matches!(&u.content, MessageContent::Blocks(b) if b.iter().any(|c| matches!(c, Content::Image(_)))),
        Message::ToolResult(r) => r.content.iter().any(|c| matches!(c, Content::Image(_))),
        _ => false,
    });
    let mut h = vec![
        ("X-Initiator".to_string(), initiator.to_string()),
        (
            "Openai-Intent".to_string(),
            "conversation-edits".to_string(),
        ),
    ];
    if has_images {
        h.push(("Copilot-Vision-Request".into(), "true".into()));
    }
    h
}

/// Merge `extra` into a JSON object body (later keys win).
pub fn merge_object(body: &mut Value, extra: &serde_json::Map<String, Value>) {
    if let Value::Object(map) = body {
        for (k, v) in extra {
            map.insert(k.clone(), v.clone());
        }
    }
}

/// Data URL for an image block.
pub fn data_url(image: &ImageContent) -> String {
    format!("data:{};base64,{}", image.mime_type, image.data)
}

/// Joined text of the text blocks of a content list.
pub fn text_of(content: &[Content]) -> String {
    content_text(content, "\n")
}

pub fn images_of(content: &[Content]) -> Vec<&ImageContent> {
    content
        .iter()
        .filter_map(|c| match c {
            Content::Image(i) => Some(i),
            _ => None,
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Request / SSE driving
// ---------------------------------------------------------------------------

/// What an SSE handler wants next.
pub enum Flow {
    Continue,
    Stop,
}

/// Send the request (respecting cancellation) and feed every SSE event to `on_event`.
/// Returns `Err(ABORTED)` when cancelled.
pub async fn post_and_stream_sse<F>(
    url: &str,
    headers: Vec<(String, String)>,
    body: &Value,
    model: &Model,
    options: &StreamOptions,
    mut on_event: F,
) -> Result<(), String>
where
    F: FnMut(SseEvent) -> Result<Flow, String>,
{
    if options.cancel.is_cancelled() {
        return Err(ABORTED.into());
    }
    let headers = merge_headers(headers, model, options);
    let resp = post_json(url, headers, body, options).await?;
    drive_sse(resp, &options.cancel, &mut on_event).await
}

/// Feed every SSE event of a response body to `on_event` until the body ends, the handler stops, or
/// the token is cancelled.
pub async fn drive_sse<F>(
    resp: reqwest::Response,
    cancel: &CancellationToken,
    on_event: &mut F,
) -> Result<(), String>
where
    F: FnMut(SseEvent) -> Result<Flow, String>,
{
    let body = Box::pin(resp.bytes_stream());
    let mut events = Box::pin(sse_stream(body));
    loop {
        let next = tokio::select! {
            biased;
            _ = cancel.cancelled() => return Err(ABORTED.into()),
            ev = events.next() => ev,
        };
        match next {
            None => return Ok(()),
            Some(Err(e)) if e == "SSE 行或事件超出输入预算" => return Err(e),
            Some(Err(_)) => return Err("upstream_stream_read_error".into()),
            Some(Ok(ev)) => {
                if let Flow::Stop = on_event(ev)? {
                    return Ok(());
                }
            }
        }
    }
}

/// Finish the writer from a run result: `Ok(reason)` → done, `Err` → error/aborted.
pub fn finish(
    writer: &mut StreamWriter,
    cancel: &CancellationToken,
    result: Result<StopReason, String>,
) {
    match result {
        Ok(reason) => {
            if cancel.is_cancelled() {
                writer.aborted();
            } else {
                writer.done(reason);
            }
        }
        Err(e) => {
            if cancel.is_cancelled() {
                writer.aborted();
            } else {
                fail(writer, e);
            }
        }
    }
}

/// 只返回公开诊断，保留原有无 message 时返回 None 的接口。
pub fn json_error_message(v: &Value) -> Option<String> {
    let e = v.get("error").unwrap_or(v);
    e.as_str().or_else(|| e["message"].as_str())?;
    Some(crate::provider::remote_json_error(v).to_owned())
}

/// 停止原因也会写进 JSONL，仅保留已知的协议枚举值。
pub(super) fn public_reason(reason: &str) -> &str {
    match reason {
        "stop"
        | "end"
        | "length"
        | "function_call"
        | "tool_calls"
        | "error"
        | "content_filter"
        | "stop_sequence"
        | "end_turn"
        | "pause_turn"
        | "tool_use"
        | "max_tokens"
        | "refusal"
        | "schema_enforcement_failed"
        | "sensitive"
        | "model_length"
        | "model_context_window_exceeded"
        | "completed"
        | "in_progress"
        | "queued"
        | "incomplete"
        | "max_output_tokens"
        | "failed"
        | "cancelled"
        | "requires_action"
        | "STOP"
        | "MAX_TOKENS"
        | "CONTINUATION"
        | "SAFETY"
        | "RECITATION"
        | "PROHIBITED_CONTENT"
        | "BLOCKLIST"
        | "SPII"
        | "MALFORMED_FUNCTION_CALL"
        | "guardrail_intervened"
        | "content_filtered"
        | "malformed_response" => reason,
        _ => "unknown",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_hash_matches_ts() {
        // Values computed with the TypeScript implementation.
        assert_eq!(short_hash(""), "k4n83c7h0j2b");
        assert_eq!(short_hash("abc"), "y0biex7f9bbh");
        assert_ne!(short_hash("abc"), short_hash("abd"));
    }

    #[test]
    fn adjust_thinking_budget() {
        assert_eq!(
            adjust_max_tokens_for_thinking(Some(4000), 64000, ThinkingLevel::Medium, None),
            (12192, 8192)
        );
        assert_eq!(
            adjust_max_tokens_for_thinking(None, 8000, ThinkingLevel::High, None),
            (8000, 6976)
        );
        assert_eq!(
            adjust_max_tokens_for_thinking(Some(100), 64000, ThinkingLevel::Xhigh, None),
            (16484, 16384)
        );
    }

    #[test]
    fn transform_adds_orphan_results_and_drops_failed_turns() {
        let model = Model::new("m", "anthropic-messages", "anthropic", "");
        let tc = ToolCall {
            id: "call|weird/id".into(),
            name: "read".into(),
            arguments: serde_json::json!({}),
            thought_signature: Some("sig".into()),
            namespace: None,
            arguments_error: None,
        };
        let foreign = AssistantMessage {
            content: vec![
                Content::Thinking(ThinkingContent {
                    thinking: "hmm".into(),
                    thinking_signature: None,
                    redacted: None,
                }),
                Content::ToolCall(tc),
            ],
            api: "openai-responses".into(),
            provider: "openai".into(),
            model: "gpt".into(),
            stop_reason: StopReason::ToolUse,
            ..Default::default()
        };
        let failed = AssistantMessage {
            stop_reason: StopReason::Error,
            content: vec![Content::text("x")],
            ..Default::default()
        };
        let msgs = vec![
            Message::User(UserMessage::new("hi")),
            Message::Assistant(foreign),
            Message::User(UserMessage::new("again")),
            Message::Assistant(failed),
        ];
        let norm = |id: &str, _: &AssistantMessage| sanitize_id(id);
        let out = transform_messages(&msgs, &model, Some(&norm));
        assert_eq!(out.len(), 4);
        match &out[1] {
            Message::Assistant(a) => {
                assert_eq!(a.content.len(), 1, "foreign thinking dropped");
                let tc = a.tool_calls()[0];
                assert_eq!(tc.id, "call_weird_id");
                assert!(tc.thought_signature.is_none());
            }
            _ => panic!(),
        }
        match &out[2] {
            Message::ToolResult(r) => {
                assert_eq!(r.tool_call_id, "call_weird_id");
                assert!(r.is_error);
            }
            _ => panic!(),
        }
    }
}
