//! `bedrock-converse-stream` API: Amazon Bedrock's ConverseStream.
//!
//! Port of `packages/ai/src/api/bedrock-converse-stream.ts`. The original uses the AWS SDK; here
//! the request is plain HTTP: `POST {endpoint}/model/{modelId}/converse-stream` with a JSON body,
//! signed with SigV4 ([`sigv4`]) or sent with a Bedrock API key (`Authorization: Bearer`). The
//! response is an AWS event stream ([`eventstream`]): binary frames whose `:event-type` header
//! names the event (`messageStart`, `contentBlockDelta`, ...) and whose payload is its JSON.
//!
//! Credentials, in the SDK's order: `AWS_BEDROCK_SKIP_AUTH=1` (unsigned, for proxies), a bearer
//! token (`AWS_BEARER_TOKEN_BEDROCK` or the API key), a profile (`AWS_PROFILE`, static keys in
//! `~/.aws/credentials`), env keys (`AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` /
//! `AWS_SESSION_TOKEN`), the default profile, then ECS container credentials. SSO and
//! web-identity profiles need the AWS CLI's cache or STS and are not supported.

pub mod eventstream;
pub mod sigv4;

use super::common::*;
use crate::constrained::{self, StrictFallback, SCHEMA_FAILURE};
use crate::cost::calculate_cost;
use crate::provider::{
    http_client, merge_headers, ApiProvider, CacheRetention, StreamOptions, ToolChoice, ABORTED,
};
use crate::stream::{AssistantStream, StreamWriter};
use crate::transcript::collapse;
use crate::types::*;
use serde_json::{json, Map, Value};
use std::path::PathBuf;

pub const BEDROCK_API: &str = "bedrock-converse-stream";
const EMPTY_TEXT_PLACEHOLDER: &str = "<empty>";
const THINKING_BINDING_CONTROLS_BETA: &str = "thinking-binding-controls-2026-08-01";
const REDACTED_THINKING_PLACEHOLDER: &str = "[Reasoning redacted]";
const DATA_RETENTION_DOCS_URL: &str =
    "https://docs.aws.amazon.com/bedrock/latest/userguide/data-retention.html";

fn env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.is_empty())
}

// ---------------------------------------------------------------------------
// Model families
// ---------------------------------------------------------------------------

/// Lower-cased id and name, each also with separators turned into `-` (application inference
/// profiles carry the family only in the name).
fn match_candidates(model: &Model) -> Vec<String> {
    let mut values = vec![model.id.as_str()];
    if !model.name.is_empty() {
        values.push(&model.name);
    }
    values
        .into_iter()
        .flat_map(|v| {
            let lower = v.to_lowercase();
            let dashed = dash_separators(&lower);
            [lower, dashed]
        })
        .collect()
}

/// `/[\s_.:]+/g → "-"`: runs of separators become one dash.
fn dash_separators(original: &str) -> String {
    let mut out = String::new();
    let mut prev_sep = false;
    for o in original.chars() {
        let sep = o.is_whitespace() || matches!(o, '_' | '.' | ':');
        if sep {
            if !prev_sep {
                out.push('-');
            }
        } else {
            out.push(o);
        }
        prev_sep = sep;
    }
    out
}

fn any_contains(c: &[String], needles: &[&str]) -> bool {
    c.iter().any(|s| needles.iter().any(|n| s.contains(n)))
}

fn supports_adaptive_thinking(model: &Model) -> bool {
    any_contains(
        &match_candidates(model),
        &[
            "opus-4-6",
            "opus-4-7",
            "opus-4-8",
            "opus-5",
            "sonnet-4-6",
            "sonnet-5",
            "haiku-5",
            "fable-5",
        ],
    )
}

fn supports_native_xhigh(model: &Model) -> bool {
    any_contains(
        &match_candidates(model),
        &[
            "opus-4-7", "opus-4-8", "opus-5", "sonnet-5", "haiku-5", "fable-5",
        ],
    )
}

/// Opus 4.6 and Sonnet 4.6 reject `thinking.block_binding`.
fn supports_block_binding(model: &Model) -> bool {
    supports_native_xhigh(model)
}

pub fn is_anthropic_claude(model: &Model) -> bool {
    let id = model.id.to_lowercase();
    let name = model.name.to_lowercase();
    id.contains("anthropic.claude") || id.contains("anthropic/claude") || name.contains("claude")
}

fn supports_prompt_caching(model: &Model) -> bool {
    let c = match_candidates(model);
    if !c.iter().any(|s| s.contains("claude")) {
        return env("AWS_BEDROCK_FORCE_CACHE").as_deref() == Some("1");
    }
    any_contains(
        &c,
        &[
            "fable-5",
            "opus-5",
            "sonnet-5",
            "haiku-5",
            "-4-",
            "claude-3-7-sonnet",
            "claude-3-5-haiku",
        ],
    )
}

fn map_thinking_level_to_effort(model: &Model, level: ThinkingLevel) -> String {
    if level == ThinkingLevel::Xhigh && supports_native_xhigh(model) {
        return "xhigh".into();
    }
    if let Some(Some(mapped)) = level_map_entry(model, level.as_str()) {
        return mapped.to_string();
    }
    match level {
        ThinkingLevel::Minimal | ThinkingLevel::Low => "low",
        ThinkingLevel::Medium => "medium",
        _ => "high",
    }
    .into()
}

fn configured_region() -> Option<String> {
    env("AWS_REGION").or_else(|| env("AWS_DEFAULT_REGION"))
}

fn is_gov_cloud(model: &Model) -> bool {
    if configured_region().is_some_and(|r| r.to_lowercase().starts_with("us-gov-")) {
        return true;
    }
    let id = model.id.to_lowercase();
    id.starts_with("us-gov.") || id.starts_with("arn:aws-us-gov:")
}

fn compat_bool(model: &Model, key: &str) -> Option<bool> {
    model.compat.as_ref()?.get(key)?.as_bool()
}

// ---------------------------------------------------------------------------
// Request body
// ---------------------------------------------------------------------------

fn cache_point(retention: CacheRetention) -> Value {
    if retention == CacheRetention::Long {
        json!({"cachePoint": {"type": "default", "ttl": "1h"}})
    } else {
        json!({"cachePoint": {"type": "default"}})
    }
}

fn normalize_tool_call_id(id: &str) -> String {
    id.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .take(64)
        .collect()
}

fn non_blank_text(text: &str) -> Option<Value> {
    (!text.trim().is_empty()).then(|| json!({"text": text}))
}

fn required_text(text: &str) -> Value {
    non_blank_text(text).unwrap_or_else(|| json!({"text": EMPTY_TEXT_PLACEHOLDER}))
}

/// Bedrock documents reject empty object keys.
fn sanitize_document(v: &Value) -> Value {
    match v {
        Value::Array(a) => Value::Array(a.iter().map(sanitize_document).collect()),
        Value::Object(o) => Value::Object(
            o.iter()
                .filter(|(k, _)| !k.is_empty())
                .map(|(k, v)| (k.clone(), sanitize_document(v)))
                .collect(),
        ),
        other => other.clone(),
    }
}

/// An image block. Blobs travel as base64 in the JSON protocol, so the data passes through.
fn image_block(image: &ImageContent) -> Result<Value, String> {
    let format = match image.mime_type.as_str() {
        "image/jpeg" | "image/jpg" => "jpeg",
        "image/png" => "png",
        "image/gif" => "gif",
        "image/webp" => "webp",
        other => return Err(format!("Unknown image type: {other}")),
    };
    Ok(json!({"image": {"format": format, "source": {"bytes": image.data}}}))
}

fn tool_result_content(content: &[Content]) -> Result<Vec<Value>, String> {
    let mut out = vec![];
    for c in content {
        match c {
            Content::Image(i) => out.push(image_block(i)?),
            Content::Text(t) => out.extend(non_blank_text(&t.text)),
            _ => {}
        }
    }
    if out.is_empty() {
        out.push(json!({"text": EMPTY_TEXT_PLACEHOLDER}));
    }
    Ok(out)
}

fn convert_messages(
    messages: &[Message],
    model: &Model,
    retention: CacheRetention,
) -> Result<Vec<Value>, String> {
    let transformed = transform_messages(
        messages,
        model,
        Some(&|id: &str, _: &AssistantMessage| normalize_tool_call_id(id)),
    );
    let claude = is_anthropic_claude(model);
    let limit = model
        .input_limits
        .as_ref()
        .and_then(|v| v.pointer("/images/maxPerMessage"))
        .and_then(Value::as_u64);
    let count_images = |blocks: &[Content], previous: u64| -> Result<u64, String> {
        let count = previous.saturating_add(
            blocks
                .iter()
                .filter(|c| matches!(c, Content::Image(_)))
                .count() as u64,
        );
        if let Some(max) = limit.filter(|max| count > *max) {
            return Err(format!(
                "Bedrock 单条消息最多允许 {max} 张图片，本条至少包含 {count} 张"
            ));
        }
        Ok(count)
    };
    let mut result: Vec<Value> = vec![];
    let mut i = 0;
    while i < transformed.len() {
        match &transformed[i] {
            Message::System(_) => {}
            Message::User(u) => {
                let content = match &u.content {
                    MessageContent::Text(s) => vec![required_text(s)],
                    MessageContent::Blocks(blocks) => {
                        count_images(blocks, 0)?;
                        let mut out = vec![];
                        for b in blocks {
                            match b {
                                Content::Text(t) => out.extend(non_blank_text(&t.text)),
                                Content::Image(img) => out.push(image_block(img)?),
                                _ => {}
                            }
                        }
                        if out.is_empty() {
                            out.push(json!({"text": EMPTY_TEXT_PLACEHOLDER}));
                        }
                        out
                    }
                };
                result.push(json!({"role": "user", "content": content}));
            }
            Message::Assistant(a) => {
                let mut blocks = vec![];
                for c in &a.content {
                    match c {
                        Content::Text(t) => blocks.extend(non_blank_text(&t.text)),
                        Content::ToolCall(tc) => blocks.push(json!({"toolUse": {
                            "toolUseId": normalize_tool_call_id(&tc.id), "name": tc.name, "input": sanitize_document(&tc.arguments)
                        }})),
                        Content::Thinking(t) => {
                            if compat_bool(model, "supportsReasoningReplay") == Some(false) {
                                continue;
                            }
                            let sig = t.thinking_signature.as_deref().unwrap_or("");
                            if t.redacted == Some(true) {
                                // Opaque encrypted reasoning: replay the stored base64 payload as is.
                                let valid = !sig.is_empty()
                                    && base64::Engine::decode(&base64::engine::general_purpose::STANDARD, sig).is_ok();
                                if valid {
                                    blocks.push(json!({"reasoningContent": {"redactedContent": sig}}));
                                }
                                continue;
                            }
                            if t.thinking.trim().is_empty() {
                                continue;
                            }
                            if claude {
                                // A replayed reasoning block without its signature is rejected: send text.
                                if sig.trim().is_empty() {
                                    blocks.push(json!({"text": t.thinking}));
                                } else {
                                    blocks.push(json!({"reasoningContent": {"reasoningText": {"text": t.thinking, "signature": sig}}}));
                                }
                            } else {
                                // Only Claude accepts the signature field.
                                blocks.push(json!({"reasoningContent": {"reasoningText": {"text": t.thinking}}}));
                            }
                        }
                        _ => {}
                    }
                }
                if !blocks.is_empty() {
                    result.push(json!({"role": "assistant", "content": blocks}));
                }
            }
            Message::ToolResult(_) => {
                // Bedrock wants every tool result of a turn in one user message. Claude rejects
                // images in error results, so for Claude those follow all the results.
                let mut results = vec![];
                let mut error_images = vec![];
                let mut images = 0;
                while let Some(Message::ToolResult(r)) = transformed.get(i) {
                    // Claude 错误图片虽移到结果之后，仍属于同一条 user 消息。
                    images = count_images(&r.content, images)?;
                    let split = if claude {
                        split_error_tool_result_images(r)
                    } else {
                        None
                    };
                    let content = split.as_ref().map(|s| &s.content).unwrap_or(&r.content);
                    results.push(json!({"toolResult": {
                        "toolUseId": normalize_tool_call_id(&r.tool_call_id),
                        "content": tool_result_content(content)?,
                        "status": if r.is_error { "error" } else { "success" },
                    }}));
                    if let Some(s) = split {
                        error_images.push(json!({"text": s.caption}));
                        for img in &s.images {
                            error_images.push(image_block(img)?);
                        }
                    }
                    i += 1;
                }
                results.extend(error_images);
                result.push(json!({"role": "user", "content": results}));
                continue;
            }
        }
        i += 1;
    }
    if retention != CacheRetention::None && supports_prompt_caching(model) {
        if let Some(last) = result.last_mut() {
            if last["role"] == "user" {
                if let Some(c) = last["content"].as_array_mut() {
                    c.push(cache_point(retention));
                }
            }
        }
    }
    Ok(result)
}

fn convert_tool_config(tools: &[Tool], choice: ToolChoice) -> Option<Value> {
    if tools.is_empty() || choice == ToolChoice::None {
        return None;
    }
    let specs: Vec<Value> = tools
        .iter()
        .map(|t| json!({"toolSpec": {"name": t.name, "description": t.description, "inputSchema": {"json": t.parameters}}}))
        .collect();
    Some(json!({"tools": specs, "toolChoice": {"auto": {}}}))
}

fn additional_fields(
    model: &Model,
    reasoning: Option<ThinkingLevel>,
    budgets: Option<&ThinkingBudgets>,
) -> Option<Value> {
    if !model.reasoning {
        return None;
    }
    let c = match_candidates(model);
    let gpt = c.iter().any(|s| s.contains("gpt-"));
    let claude = is_anthropic_claude(model);
    if !claude && !gpt {
        // Kimi, GLM, ...: a flat reasoning_effort, only with values the model's map lists.
        let key = reasoning.map(|l| l.as_str()).unwrap_or("off");
        return match level_map_entry(model, key) {
            Some(Some(effort)) => Some(json!({"reasoning_effort": effort})),
            _ => None,
        };
    }
    let level = reasoning?;
    if claude {
        let gov = is_gov_cloud(model);
        let display = (!gov).then_some("summarized");
        let binding = !gov && supports_block_binding(model);
        let adaptive = supports_adaptive_thinking(model);
        let mut result = if adaptive {
            let mut thinking = json!({"type": "adaptive"});
            if let Some(d) = display {
                thinking["display"] = json!(d);
            }
            if binding {
                thinking["block_binding"] = json!({"prefix_mismatch_behavior": "drop_block"});
            }
            let mut r = json!({"thinking": thinking, "output_config": {"effort": map_thinking_level_to_effort(model, level)}});
            if binding {
                r["anthropic_beta"] = json!([THINKING_BINDING_CONTROLS_BETA]);
            }
            r
        } else {
            let default = match level {
                ThinkingLevel::Minimal => 1024,
                ThinkingLevel::Low => 2048,
                ThinkingLevel::Medium => 8192,
                _ => 16384,
            };
            let custom = budgets.and_then(|b| match level {
                ThinkingLevel::Minimal => b.minimal,
                ThinkingLevel::Low => b.low,
                ThinkingLevel::Medium => b.medium,
                _ => b.high,
            });
            let mut thinking =
                json!({"type": "enabled", "budget_tokens": custom.unwrap_or(default)});
            if let Some(d) = display {
                thinking["display"] = json!(d);
            }
            json!({"thinking": thinking})
        };
        if !adaptive {
            result["anthropic_beta"] = json!(["interleaved-thinking-2025-05-14"]);
        }
        return Some(result);
    }
    if c.iter().any(|s| s.contains("gpt-oss")) {
        let effort = match level {
            ThinkingLevel::Medium => "medium",
            ThinkingLevel::High | ThinkingLevel::Xhigh | ThinkingLevel::Max => "high",
            _ => "low",
        };
        return Some(json!({"reasoning_effort": effort}));
    }
    let effort = match level_map_entry(model, level.as_str()) {
        Some(Some(m)) => m.to_string(),
        _ => match level {
            ThinkingLevel::Minimal | ThinkingLevel::Low => "low".into(),
            l => l.as_str().to_string(),
        },
    };
    Some(json!({"reasoning": {"effort": effort}}))
}

/// The ConverseStream body (the SDK command input minus `modelId`) and the model id.
pub fn build_body(
    model: &Model,
    context: &Context,
    options: &StreamOptions,
) -> Result<Value, String> {
    build_request(model, context, options).map(|(body, _)| body)
}

fn build_request(
    model: &Model,
    context: &Context,
    options: &StreamOptions,
) -> Result<(Value, StrictFallback), String> {
    let collapsed = collapse(context);
    let retention = if options.cache_retention == CacheRetention::Short
        && env("PI_CACHE_RETENTION").as_deref() == Some("long")
    {
        CacheRetention::Long
    } else {
        options.cache_retention
    };
    let claude = is_anthropic_claude(model);
    // Budget-based Claude thinking needs room for the budget on top of the answer (streamSimple).
    let reasoning = requested_reasoning(options);
    let mut budgets = options.thinking_budgets.clone();
    let mut max_tokens = options.max_tokens.or(claude.then_some(model.max_tokens));
    if let (Some(level), true) = (reasoning, claude && !supports_adaptive_thinking(model)) {
        let (adjusted, budget) = adjust_max_tokens_for_thinking(
            options.max_tokens,
            model.max_tokens,
            level,
            options.thinking_budgets.as_ref(),
        );
        let mt = clamp_max_tokens_to_context(model, context, adjusted);
        let budget = budget.min(mt.saturating_sub(1024));
        let b = budgets.get_or_insert_with(Default::default);
        match model.clamp_thinking_level(level) {
            ThinkingLevel::Minimal => b.minimal = Some(budget),
            ThinkingLevel::Low => b.low = Some(budget),
            ThinkingLevel::Medium => b.medium = Some(budget),
            _ => b.high = Some(budget),
        }
        max_tokens = Some(mt);
    }
    let mut body = Map::new();
    body.insert(
        "messages".into(),
        json!(convert_messages(&collapsed.messages, model, retention)?),
    );
    if !collapsed.system_prompt.is_empty() {
        let mut system = vec![json!({"text": collapsed.system_prompt})];
        if retention != CacheRetention::None && supports_prompt_caching(model) {
            system.push(cache_point(retention));
        }
        body.insert("system".into(), json!(system));
    }
    let mut inference = Map::new();
    if let Some(m) = max_tokens {
        inference.insert("maxTokens".into(), json!(m));
    }
    if let Some(t) = options.temperature {
        inference.insert("temperature".into(), json!(t));
    }
    body.insert("inferenceConfig".into(), Value::Object(inference));
    let mut fallback = StrictFallback::default();
    if let Some(mut tc) = convert_tool_config(&collapsed.tools, options.tool_choice) {
        if let Some(definitions) = tc["tools"].as_array_mut() {
            fallback = StrictFallback::prepare(
                &collapsed.tools,
                definitions,
                model,
                options.session_id.as_deref(),
                None,
            )?;
        }
        body.insert("toolConfig".into(), tc);
    }
    if let Some(f) = additional_fields(model, reasoning, budgets.as_ref()) {
        body.insert("additionalModelRequestFields".into(), f);
    }
    if let Some(Value::Object(meta)) = &options.metadata {
        let tags: Map<String, Value> = meta
            .iter()
            .filter(|(_, v)| v.is_string())
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        if !tags.is_empty() {
            body.insert("requestMetadata".into(), Value::Object(tags));
        }
    }
    Ok((Value::Object(body), fallback))
}

// ---------------------------------------------------------------------------
// Endpoint, region and credentials
// ---------------------------------------------------------------------------

/// `bedrock-runtime[-fips].<region>.amazonaws.com[.cn]` → region.
fn standard_endpoint_region(base_url: &str) -> Option<String> {
    let host = url::Url::parse(base_url).ok()?.host_str()?.to_lowercase();
    let rest = host
        .strip_prefix("bedrock-runtime-fips.")
        .or_else(|| host.strip_prefix("bedrock-runtime."))?;
    let region = rest
        .strip_suffix(".amazonaws.com")
        .or_else(|| rest.strip_suffix(".amazonaws.com.cn"))?;
    (!region.is_empty()
        && region
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-'))
    .then(|| region.to_string())
}

/// Region from an inference-profile ARN (`arn:aws[-x]:bedrock:<region>:...`).
fn arn_region(model_id: &str) -> Option<String> {
    let rest = model_id.strip_prefix("arn:aws")?;
    let mut parts = rest.split(':');
    let partition_suffix = parts.next()?;
    if !(partition_suffix.is_empty() || partition_suffix.starts_with('-'))
        || parts.next()? != "bedrock"
    {
        return None;
    }
    parts.next().filter(|r| !r.is_empty()).map(String::from)
}

/// The endpoint and signing region, following the original's rules: a custom endpoint is kept, a
/// standard catalog endpoint only when no region or `AWS_PROFILE` is configured.
pub fn resolve_endpoint(model: &Model) -> (String, String) {
    let configured = configured_region();
    let ambient_profile = env("AWS_PROFILE").is_some();
    let endpoint_region = standard_endpoint_region(&model.base_url);
    let explicit = !model.base_url.is_empty()
        && (endpoint_region.is_none() || (configured.is_none() && !ambient_profile));
    let profile_region = || profile_value(&profile_name(), "region", true);
    let region = arn_region(&model.id)
        .or(configured)
        .or_else(|| endpoint_region.clone().filter(|_| explicit))
        .or_else(|| {
            if ambient_profile {
                profile_region()
            } else {
                None
            }
        })
        .unwrap_or_else(|| "us-east-1".into());
    let endpoint = if explicit {
        model.base_url.trim_end_matches('/').to_string()
    } else {
        let suffix = if region.starts_with("cn-") {
            "amazonaws.com.cn"
        } else {
            "amazonaws.com"
        };
        format!("https://bedrock-runtime.{region}.{suffix}")
    };
    (endpoint, region)
}

fn home() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .or_else(std::env::home_dir)
}

fn profile_name() -> String {
    env("AWS_PROFILE").unwrap_or_else(|| "default".into())
}

/// A key of a profile in `~/.aws/credentials` (or `~/.aws/config` when `config` is set, where
/// non-default sections are named `profile <name>`).
fn profile_value(profile: &str, key: &str, config: bool) -> Option<String> {
    let path = if config {
        env("AWS_CONFIG_FILE")
            .map(PathBuf::from)
            .or_else(|| home().map(|h| h.join(".aws/config")))?
    } else {
        env("AWS_SHARED_CREDENTIALS_FILE")
            .map(PathBuf::from)
            .or_else(|| home().map(|h| h.join(".aws/credentials")))?
    };
    let text = std::fs::read_to_string(path).ok()?;
    let wanted = [profile.to_string(), format!("profile {profile}")];
    let mut in_section = false;
    for line in text.lines() {
        let line = line.trim();
        if line.starts_with('#') || line.starts_with(';') || line.is_empty() {
            continue;
        }
        if let Some(name) = line.strip_prefix('[').and_then(|l| l.strip_suffix(']')) {
            in_section = wanted.iter().any(|w| w == name.trim());
            continue;
        }
        if in_section {
            if let Some((k, v)) = line.split_once('=') {
                if k.trim() == key {
                    return Some(v.trim().to_string()).filter(|v| !v.is_empty());
                }
            }
        }
    }
    None
}

pub(crate) fn has_default_credentials() -> bool {
    profile_credentials("default").is_some()
}

fn profile_credentials(profile: &str) -> Option<sigv4::Credentials> {
    let get =
        |k: &str| profile_value(profile, k, false).or_else(|| profile_value(profile, k, true));
    Some(sigv4::Credentials {
        access_key_id: get("aws_access_key_id")?,
        secret_access_key: get("aws_secret_access_key")?,
        session_token: get("aws_session_token"),
    })
}

fn env_credentials() -> Option<sigv4::Credentials> {
    Some(sigv4::Credentials {
        access_key_id: env("AWS_ACCESS_KEY_ID")?,
        secret_access_key: env("AWS_SECRET_ACCESS_KEY")?,
        session_token: env("AWS_SESSION_TOKEN"),
    })
}

/// ECS / EKS pod identity container credentials.
async fn container_credentials() -> Option<sigv4::Credentials> {
    let url = match (
        env("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI"),
        env("AWS_CONTAINER_CREDENTIALS_FULL_URI"),
    ) {
        (Some(rel), _) => format!("http://169.254.170.2{rel}"),
        (None, Some(full)) => full,
        _ => return None,
    };
    let mut req = http_client()
        .get(url)
        .timeout(std::time::Duration::from_secs(5));
    if let Some(token) = env("AWS_CONTAINER_AUTHORIZATION_TOKEN").or_else(|| {
        env("AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE").and_then(|p| {
            std::fs::read_to_string(p)
                .ok()
                .map(|s| s.trim().to_string())
        })
    }) {
        req = req.header("authorization", token);
    }
    let v: Value = req.send().await.ok()?.json().await.ok()?;
    Some(sigv4::Credentials {
        access_key_id: v["AccessKeyId"].as_str()?.into(),
        secret_access_key: v["SecretAccessKey"].as_str()?.into(),
        session_token: v["Token"].as_str().map(String::from),
    })
}

/// How a request authenticates.
#[derive(Debug, Clone, PartialEq)]
pub enum BedrockAuth {
    None,
    Bearer(String),
    SigV4(sigv4::Credentials),
}

pub async fn resolve_auth(options: &StreamOptions) -> Result<BedrockAuth, String> {
    if env("AWS_BEDROCK_SKIP_AUTH").as_deref() == Some("1") {
        return Ok(BedrockAuth::None);
    }
    let key = options
        .api_key
        .clone()
        .filter(|k| !k.is_empty() && k != "<authenticated>");
    if let Some(token) = key.or_else(|| env("AWS_BEARER_TOKEN_BEDROCK")) {
        return Ok(BedrockAuth::Bearer(token));
    }
    // A configured profile wins over ambient env keys (#6957).
    if let Some(p) = env("AWS_PROFILE") {
        return profile_credentials(&p).map(BedrockAuth::SigV4).ok_or_else(|| {
            format!("AWS profile \"{p}\" has no static credentials (SSO and assume-role profiles are not supported; run `aws configure export-credentials` or set AWS_ACCESS_KEY_ID)")
        });
    }
    if let Some(c) = env_credentials() {
        return Ok(BedrockAuth::SigV4(c));
    }
    if let Some(c) = profile_credentials("default") {
        return Ok(BedrockAuth::SigV4(c));
    }
    if let Some(c) = container_credentials().await {
        return Ok(BedrockAuth::SigV4(c));
    }
    Err("No AWS credentials found for Amazon Bedrock. Set AWS_PROFILE, AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY or AWS_BEARER_TOKEN_BEDROCK.".into())
}

// ---------------------------------------------------------------------------
// Response stream
// ---------------------------------------------------------------------------

fn prefix_for(exception: &str) -> String {
    match exception {
        "internalServerException" | "InternalServerException" => "Internal server error".into(),
        "modelStreamErrorException" | "ModelStreamErrorException" => "Model stream error".into(),
        "validationException" | "ValidationException" => "Validation error".into(),
        "throttlingException" | "ThrottlingException" => "Throttling error".into(),
        "serviceUnavailableException" | "ServiceUnavailableException" => {
            "Service unavailable".into()
        }
        _ => "Bedrock error".into(),
    }
}

fn format_error(exception: Option<&str>, message: &str) -> String {
    let prefix = prefix_for(exception.unwrap_or_default());
    if message.to_ascii_lowercase().contains("data retention mode") {
        return format!("{prefix}: data retention mode. See {DATA_RETENTION_DOCS_URL} for supported data retention modes.");
    }
    format!("{prefix}: {}", crate::provider::remote_diagnostic(message))
}

fn map_stop_reason(reason: &str) -> Result<StopReason, String> {
    match reason {
        "end_turn" | "stop_sequence" => Ok(StopReason::Stop),
        "max_tokens" | "model_context_window_exceeded" => Ok(StopReason::Length),
        "tool_use" => Ok(StopReason::ToolUse),
        SCHEMA_FAILURE => Err(constrained::SCHEMA_ERROR.into()),
        "" => Err("An unknown error occurred".into()),
        other => Err(format!("Provider stopped with: {}", public_reason(other))),
    }
}

struct State<'a> {
    model: &'a Model,
    /// Bedrock `contentBlockIndex` of the open block.
    open: Option<i64>,
    /// Encrypted reasoning of the open thinking block (base64 chunks, decoded and re-joined at the end).
    redacted: Vec<u8>,
    redacted_bytes: usize,
    stop: Option<Result<StopReason, String>>,
}

impl State<'_> {
    fn close(&mut self, w: &mut StreamWriter) {
        if !self.redacted.is_empty() {
            let b64 = base64::Engine::encode(
                &base64::engine::general_purpose::STANDARD,
                std::mem::take(&mut self.redacted),
            );
            w.release_cache(&mut self.redacted_bytes);
            w.set_thinking_signature(b64, true);
        }
        w.end_block();
        self.open = None;
    }

    /// Switch to block `index`; a new index closes the previous block.
    fn ensure(&mut self, w: &mut StreamWriter, index: i64) -> bool {
        if self.open == Some(index) {
            return false;
        }
        if self.open.is_some() {
            self.close(w);
        }
        self.open = Some(index);
        true
    }

    fn handle(&mut self, w: &mut StreamWriter, event: &str, p: &Value) -> Result<(), String> {
        match event {
            "messageStart" => {
                if p["role"].as_str().is_some_and(|r| r != "assistant") {
                    return Err(
                        "Unexpected assistant message start but got user message start instead"
                            .into(),
                    );
                }
                w.start();
            }
            "contentBlockStart" => {
                let index = p["contentBlockIndex"].as_i64().unwrap_or(0);
                if let Some(tu) = p["start"].get("toolUse") {
                    self.ensure(w, index);
                    w.toolcall_start(
                        tu["toolUseId"].as_str().unwrap_or(""),
                        tu["name"].as_str().unwrap_or(""),
                    );
                }
            }
            "contentBlockDelta" => {
                let index = p["contentBlockIndex"].as_i64().unwrap_or(0);
                let d = &p["delta"];
                if let Some(text) = d.get("text").and_then(Value::as_str) {
                    // Text blocks get no contentBlockStart.
                    if self.ensure(w, index) || w.open_index().is_none() {
                        w.text_start();
                    }
                    w.text_delta(text);
                } else if let Some(tu) = d.get("toolUse") {
                    if self.open == Some(index) && w.has_open_toolcall() {
                        w.toolcall_delta(tu["input"].as_str().unwrap_or(""));
                    }
                } else if let Some(rc) = d.get("reasoningContent") {
                    if self.ensure(w, index) || w.open_index().is_none() {
                        w.thinking_start();
                    }
                    if let Some(t) = rc
                        .get("text")
                        .and_then(Value::as_str)
                        .filter(|t| !t.is_empty())
                    {
                        w.thinking_delta(t);
                    }
                    let is_redacted = !self.redacted.is_empty();
                    if let Some(sig) = rc
                        .get("signature")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                    {
                        if !is_redacted {
                            w.thinking_signature_delta(sig);
                        }
                    }
                    if let Some(rd) = rc
                        .get("redactedContent")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                    {
                        if !is_redacted {
                            w.set_thinking_signature(String::new(), true);
                            w.thinking_delta(REDACTED_THINKING_PLACEHOLDER);
                        }
                        let bytes =
                            base64::Engine::decode(&base64::engine::general_purpose::STANDARD, rd)
                                .map_err(|_| "Invalid redacted reasoning")?;
                        if w.reserve_cache(bytes.len(), &mut self.redacted_bytes) {
                            self.redacted.extend(bytes);
                        }
                    }
                }
            }
            "contentBlockStop" => {
                if self.open == p["contentBlockIndex"].as_i64() {
                    self.close(w);
                }
            }
            "messageStop" => {
                let reason = p["stopReason"].as_str().unwrap_or("");
                w.partial.raw_stop_reason = Some(public_reason(reason).to_owned());
                self.stop = Some(map_stop_reason(reason));
            }
            "metadata" => {
                if let Some(u) = p.get("usage") {
                    let n = |k: &str| u[k].as_u64().unwrap_or(0);
                    let usage = &mut w.partial.usage;
                    usage.input = n("inputTokens");
                    usage.output = n("outputTokens");
                    usage.cache_read = n("cacheReadInputTokens");
                    usage.cache_write = n("cacheWriteInputTokens");
                    usage.total_tokens = u["totalTokens"]
                        .as_u64()
                        .unwrap_or_else(|| usage.input.saturating_add(usage.output));
                    calculate_cost(self.model, usage);
                }
            }
            _ => {}
        }
        Ok(())
    }
}

/// `true` when a URL path segment byte needs no escaping.
fn path_safe(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~')
}

/// The model id as one path segment (ARNs carry `:` and `/`).
pub fn encode_model_id(id: &str) -> String {
    id.bytes()
        .map(|b| {
            if path_safe(b) {
                (b as char).to_string()
            } else {
                format!("%{b:02X}")
            }
        })
        .collect()
}

async fn send(
    model: &Model,
    body: &Value,
    options: &StreamOptions,
) -> Result<reqwest::Response, String> {
    if options.cancel.is_cancelled() {
        return Err(ABORTED.into());
    }
    let (endpoint, region) = resolve_endpoint(model);
    let url = format!(
        "{endpoint}/model/{}/converse-stream",
        encode_model_id(&model.id)
    );
    let payload = serde_json::to_vec(body).map_err(|e| e.to_string())?;
    let auth = resolve_auth(options).await?;
    // Caller headers first; `authorization` and `host` stay ours.
    let mut headers: Vec<(String, String)> = merge_headers(
        vec![("user-agent".into(), crate::provider::user_agent(&url))],
        model,
        options,
    )
    .iter()
    .filter(|(k, _)| !matches!(k.as_str(), "authorization" | "host"))
    .filter_map(|(k, v)| Some((k.as_str().to_string(), v.to_str().ok()?.to_string())))
    .collect();
    headers.push(("content-type".into(), "application/json".into()));
    headers.push(("accept".into(), "application/vnd.amazon.eventstream".into()));
    match &auth {
        BedrockAuth::None => {}
        BedrockAuth::Bearer(t) => headers.push(("authorization".into(), format!("Bearer {t}"))),
        BedrockAuth::SigV4(creds) => {
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs() as i64)
                .unwrap_or(0);
            let signed = sigv4::sign(
                creds,
                &region,
                "bedrock",
                "POST",
                &url,
                &headers,
                &payload,
                &sigv4::amz_date(now),
            )?;
            headers.extend(
                signed
                    .added_headers
                    .into_iter()
                    .filter(|(k, _)| k != "host"),
            );
            headers.push(("authorization".into(), signed.authorization));
        }
    }
    let mut req = http_client().post(&url).body(payload);
    for (k, v) in &headers {
        req = req.header(k.as_str(), v.as_str());
    }
    if let Some(t) = options.timeout {
        req = req.timeout(t);
    }
    let resp = tokio::select! {
        r = req.send() => r.map_err(crate::provider::transport_error)?,
        _ = options.cancel.cancelled() => return Err(ABORTED.into()),
    };
    Ok(resp)
}

async fn run(
    model: &Model,
    (mut body, mut fallback): (Value, StrictFallback),
    options: &StreamOptions,
    w: &mut StreamWriter,
) -> Result<StopReason, String> {
    use futures::StreamExt;
    const DIAGNOSTIC: &str = "bedrock_strict_tools_fallback";
    let session = options.session_id.as_deref();
    let (resp, preferred) = loop {
        let payload = crate::provider::finalize_payload(body.clone(), options);
        let preferred = fallback.sent(&payload["toolConfig"]["tools"]);
        let resp = send(model, &payload, options).await?;
        if resp.status().is_success() {
            break (resp, preferred);
        }
        let status = resp.status().as_u16();
        let error_type = resp
            .headers()
            .get("x-amzn-errortype")
            .and_then(|v| v.to_str().ok())
            .map(|v| v.split(':').next().unwrap_or(v).to_string());
        let text = crate::provider::bounded_body(resp, &options.cancel).await?;
        let data = serde_json::from_str::<Value>(&text).ok();
        let error_type = error_type
            .as_deref()
            .or_else(|| data.as_ref()?["__type"].as_str()?.rsplit('#').next());
        let message = data
            .as_ref()
            .and_then(|v| {
                v.get("message")
                    .or(v.get("Message"))
                    .and_then(Value::as_str)
                    .map(String::from)
            })
            .unwrap_or_else(|| format!("{status}: {}", text.trim()));
        if preferred && status == 400 && error_type == Some("ValidationException") {
            if let Some(reason) = constrained::strict_tool_rejection_reason(&message) {
                constrained::record_rejection(&mut w.partial, session, DIAGNOSTIC, reason);
                fallback.restore(&mut body["toolConfig"]["tools"]);
                continue;
            }
        }
        return Err(if error_type.is_some() {
            format_error(error_type, &message)
        } else {
            crate::provider::format_http_error(status, &message)
        });
    };
    let mut state = State {
        model,
        open: None,
        redacted: vec![],
        redacted_bytes: 0,
        stop: None,
    };
    let mut decoder = eventstream::Decoder::default();
    let mut body = resp.bytes_stream();
    loop {
        let chunk = tokio::select! {
            biased;
            _ = options.cancel.cancelled() => return Err(ABORTED.into()),
            c = body.next() => c,
        };
        let Some(chunk) = chunk else { break };
        let chunk = chunk.map_err(|_| "upstream_stream_read_error")?;
        decoder.push(&chunk);
        while let Some(msg) = decoder.next_message()? {
            let payload: Value = if msg.payload.is_empty() {
                json!({})
            } else {
                serde_json::from_slice(&msg.payload).map_err(|_| "Invalid Bedrock event")?
            };
            match msg.header(":message-type") {
                Some("exception") | Some("error") => {
                    let kind = msg.header(":exception-type").or(msg.header(":error-code"));
                    let message = payload["message"]
                        .as_str()
                        .or(payload["Message"].as_str())
                        .or(msg.header(":error-message"))
                        .unwrap_or("Unknown error");
                    return Err(format_error(kind, message));
                }
                _ => {}
            }
            let event = msg.header(":event-type").unwrap_or("").to_string();
            state.handle(w, &event, &payload)?;
            if options.cancel.is_cancelled() {
                return Err(ABORTED.into());
            }
        }
    }
    if state.open.is_some() {
        state.close(w);
    }
    if preferred && w.partial.raw_stop_reason.as_deref() == Some(SCHEMA_FAILURE) {
        constrained::record_rejection(&mut w.partial, session, DIAGNOSTIC, SCHEMA_FAILURE);
    }
    match state.stop {
        None => Err("Bedrock stream ended without a stop reason".into()),
        Some(r) => r,
    }
}

/// The `bedrock-converse-stream` provider.
#[derive(Debug, Clone, Default)]
pub struct BedrockProvider;

impl BedrockProvider {
    pub fn new() -> Self {
        BedrockProvider
    }
}

impl ApiProvider for BedrockProvider {
    fn api(&self) -> &str {
        BEDROCK_API
    }

    fn stream(&self, model: &Model, context: &Context, options: &StreamOptions) -> AssistantStream {
        let body = match build_request(model, context, options) {
            Ok(b) => b,
            Err(e) => return AssistantStream::error(model, e),
        };
        let (mut w, stream, options) = AssistantStream::channel_for(model, options);
        w.partial.stop_reason = StopReason::Pending;
        let model = model.clone();
        tokio::spawn(async move {
            let result = run(&model, body, &options, &mut w).await;
            finish(&mut w, &options.cancel, result);
        });
        stream
    }
}

#[cfg(test)]
mod tests;
