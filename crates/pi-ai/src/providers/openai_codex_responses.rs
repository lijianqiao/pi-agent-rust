//! `openai-codex-responses` API: the ChatGPT backend (`chatgpt.com/backend-api/codex/responses`)
//! used with a ChatGPT (Plus/Pro) OAuth sign-in.
//!
//! 实现流程：
//! 1. 构造与上游一致的 Responses 请求体与鉴权头，支持 Grammar 自定义工具声明与回放。
//! 2. 可选 `codex-zstd` 特性：在 SSE 通道达到阈值且显式开启时于阻塞线程池按等级 3 压缩正文。
//! 3. 可选 `codex-ws` 特性：仅在显式 `Transport::WebSocket` 时按 `(url, account_id, session_id)` 复用连接，
//!    严格验证增量前缀不变量后携带 `previous_response_id` 仅发后缀；仅在尚未派发任何流事件前允许安全回退 SSE。

use super::common::*;
use super::openai_responses::{
    convert_input_with, convert_tools_with, decorate_error, supports_grammar_tools, InputOptions,
    StreamState,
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
    pub account_id: String,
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

    let supports_grammar_tools = supports_grammar_tools(model);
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
            grammar_inputs: supports_grammar_tools.then_some(&grammar_inputs),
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
    set_header(&mut headers, "chatgpt-account-id", Some(account_id.clone()));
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
        account_id,
    })
}

/// Error text for a failed Codex HTTP response (friendly usage-limit message when applicable).
pub fn parse_error_response(status: u16, raw: &str) -> String {
    let message = crate::provider::format_http_error(status, raw);
    if message.contains("insufficient_quota") || message.contains("subscription_sharing_") {
        return message;
    }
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
                || (status == 429 && err.get("resets_at").is_some())
            {
                let plan = err
                    .get("plan_type")
                    .and_then(|p| p.as_str())
                    .map(str::to_ascii_lowercase)
                    .filter(|p| {
                        matches!(
                            p.as_str(),
                            "free" | "plus" | "pro" | "team" | "enterprise" | "business" | "edu"
                        )
                    })
                    .map(|p| format!(" ({p} plan)"))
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
        "error" => Err(format!(
            "Codex error: {}",
            crate::provider::remote_json_error(&event)
        )),
        "response.failed" => Err(format!(
            "Codex response failed: {}",
            crate::provider::remote_json_error(&event["response"])
        )),
        "response.done" | "response.completed" | "response.incomplete" => {
            let mut e = event;
            // done 是通用终帧；原生 incomplete 和未知状态不得被改写为成功。
            if ty == "response.done" {
                e["type"] = if e["response"]["status"] == "incomplete" {
                    json!("response.incomplete")
                } else {
                    json!("response.completed")
                };
            }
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

/// WebSocket 增量发送前缀状态：记录除 input/previous_response_id/max_output_tokens/stream 外的请求不变部分、
/// 上一轮已确认完整前缀（上次输入 + 上次响应输出项）及 `previous_response_id`。
#[cfg(any(feature = "codex-ws", test))]
#[derive(Clone, Debug, PartialEq)]
struct WsIncrementalState {
    invariant_body: Map<String, Value>,
    confirmed_prefix: Vec<Value>,
    previous_response_id: String,
}

#[cfg(any(feature = "codex-ws", test))]
fn ws_invariant_body(body: &Value) -> Map<String, Value> {
    let mut map = body.as_object().cloned().unwrap_or_default();
    map.remove("input");
    map.remove("previous_response_id");
    map.remove("max_output_tokens");
    map.remove("stream");
    map
}

/// 构造 WebSocket `response.create` 帧：仅在除 input / previous_response_id / max_output_tokens 外
/// 请求体一致，且新 input 严格以上一轮已确认前缀开头时才发送增量并附带 `previous_response_id`。
#[cfg(any(feature = "codex-ws", test))]
fn build_ws_create_frame(full_body: &Value, prev: Option<&WsIncrementalState>) -> (Value, bool) {
    let mut frame = full_body.as_object().cloned().unwrap_or_default();
    frame.remove("stream");
    frame.insert("type".into(), json!("response.create"));
    let current_input = full_body
        .get("input")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let current_invariant = ws_invariant_body(full_body);
    if let Some(prev) = prev {
        if !prev.previous_response_id.is_empty()
            && prev.invariant_body == current_invariant
            && current_input.len() >= prev.confirmed_prefix.len()
            && current_input[..prev.confirmed_prefix.len()] == prev.confirmed_prefix[..]
        {
            frame.insert(
                "input".into(),
                Value::Array(current_input[prev.confirmed_prefix.len()..].to_vec()),
            );
            frame.insert(
                "previous_response_id".into(),
                json!(prev.previous_response_id),
            );
            return (Value::Object(frame), true);
        }
    }
    frame.remove("previous_response_id");
    (Value::Object(frame), false)
}

/// 会话释放时回收无人使用的连接；进行中的调用仍持有自己的槽。
pub fn cleanup_codex_ws_session(session_id: &str) {
    #[cfg(feature = "codex-ws")]
    ws_transport::cleanup(session_id);
    #[cfg(not(feature = "codex-ws"))]
    let _ = session_id;
}

#[cfg(feature = "codex-ws")]
mod ws_transport {
    use super::*;
    use futures::{SinkExt, StreamExt};
    use once_cell::sync::Lazy;
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex as StdMutex};
    use std::time::{Duration, Instant};
    use tokio::net::TcpStream;
    use tokio::sync::Mutex as AsyncMutex;
    use tokio_tungstenite::tungstenite::client::IntoClientRequest;
    use tokio_tungstenite::tungstenite::http::header::{HeaderName, HeaderValue};
    use tokio_tungstenite::tungstenite::Message as WsMessage;
    use tokio_tungstenite::{MaybeTlsStream, WebSocketStream};

    fn output_matches(actual: &Value, replay: &Value) -> bool {
        if actual["type"] != replay["type"]
            || actual["id"] != replay["id"]
            || actual["id"].as_str().is_none_or(str::is_empty)
            || actual.get("status").is_some_and(|s| s != "completed")
        {
            return false;
        }
        match actual["type"].as_str() {
            Some("message") => {
                let text = |v: &Value| -> Option<String> {
                    let mut text = String::new();
                    for part in v["content"].as_array()? {
                        if part["type"] != "output_text" {
                            return None;
                        }
                        text.push_str(part["text"].as_str()?);
                    }
                    Some(text)
                };
                actual.get("role").is_none_or(|s| s == "assistant")
                    && actual["phase"] == replay["phase"]
                    && text(actual).is_some_and(|t| Some(t) == text(replay))
            }
            Some("function_call" | "custom_tool_call") => {
                if ["name", "call_id", "namespace"]
                    .iter()
                    .any(|k| actual[*k] != replay[*k])
                {
                    return false;
                }
                if actual["type"] == "custom_tool_call" {
                    return actual["input"] == replay["input"];
                }
                let args = |v: &Value| -> Option<Value> {
                    let value = match &v["arguments"] {
                        Value::String(s) => serde_json::from_str(s).ok()?,
                        v => v.clone(),
                    };
                    value.is_object().then_some(value)
                };
                args(actual).is_some_and(|a| Some(a) == args(replay))
            }
            Some("reasoning") => ["summary", "content", "encrypted_content"]
                .iter()
                .all(|k| actual[*k] == replay[*k]),
            _ => false,
        }
    }

    // 终帧可能仅有 id。沿用历史回放的转换器，无法证明输出完整时放弃续传。
    fn continuation(
        model: &Model,
        req: &CodexRequest,
        body: &Value,
        reply: &AssistantMessage,
        terminal: &Value,
    ) -> Option<WsIncrementalState> {
        let id = terminal.get("id")?.as_str().filter(|id| !id.is_empty())?;
        if terminal["status"] != "completed" || reply.content.is_empty() {
            return None;
        }
        let output = terminal.get("output")?.as_array()?;
        if reply
            .tool_calls()
            .iter()
            .any(|call| call.arguments_error.is_some())
        {
            return None;
        }
        let (mut items, _) = convert_input_with(
            model,
            "",
            &[Message::Assistant(reply.clone())],
            true,
            &InputOptions {
                tool_call_providers: &CODEX_TOOL_CALL_PROVIDERS,
                configuration_update_effort: None,
                effort_baseline_initial: true,
                grammar_inputs: supports_grammar_tools(model).then_some(&req.grammar_inputs),
            },
        );
        // 单独转换助手消息会补出孤立调用的占位结果；它不是服务端确认的输出。
        items.retain(|v| {
            !matches!(
                v["type"].as_str(),
                Some("function_call_output" | "custom_tool_call_output")
            )
        });
        if items.len() != reply.content.len()
            || output.len() != items.len()
            || !output.iter().zip(&items).all(|(a, b)| output_matches(a, b))
        {
            return None;
        }
        let mut prefix = body.get("input")?.as_array()?.clone();
        prefix.extend(items);
        Some(WsIncrementalState {
            invariant_body: ws_invariant_body(body),
            confirmed_prefix: prefix,
            previous_response_id: id.into(),
        })
    }

    const WS_IDLE_TTL: Duration = Duration::from_secs(300);
    const MAX_SLOTS: usize = 32;

    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    struct PoolKey {
        url: String,
        account_id: String,
        session_id: String,
    }

    struct PooledConn {
        stream: WebSocketStream<MaybeTlsStream<TcpStream>>,
        last_used: Instant,
        incremental: Option<WsIncrementalState>,
    }

    type Slot = Arc<AsyncMutex<Option<PooledConn>>>;

    static WS_POOL: Lazy<StdMutex<HashMap<PoolKey, Slot>>> =
        Lazy::new(|| StdMutex::new(HashMap::new()));

    // 唯一强引用属于池才算空闲：即使等待者尚未拿到异步锁，也不能替换同键锁。
    fn idle(slot: &Slot) -> bool {
        Arc::strong_count(slot) == 1
    }

    pub(super) fn cleanup(session_id: &str) {
        WS_POOL
            .lock()
            .unwrap()
            .retain(|key, slot| key.session_id != session_id || !idle(slot));
    }

    fn pool_slot(key: &PoolKey) -> Slot {
        let mut map = WS_POOL.lock().unwrap();
        map.retain(|_, slot| {
            !idle(slot)
                || slot.try_lock().map_or(true, |conn| {
                    conn.as_ref()
                        .is_some_and(|c| c.last_used.elapsed() < WS_IDLE_TTL)
                })
        });
        if let Some(slot) = map.get(key) {
            return slot.clone();
        }
        if map.len() >= MAX_SLOTS {
            let victim = map
                .iter()
                .filter(|(_, slot)| idle(slot))
                .filter_map(|(key, slot)| {
                    let guard = slot.try_lock().ok()?;
                    Some((guard.as_ref()?.last_used, key.clone()))
                })
                .min_by_key(|(instant, _)| *instant);
            if let Some((_, victim)) = victim {
                map.remove(&victim);
            }
        }
        let slot = Arc::new(AsyncMutex::new(None));
        // 全部借出时使用一次性连接，不能驱逐活动槽，也不能扩大池。
        if map.len() < MAX_SLOTS {
            map.insert(key.clone(), slot.clone());
        }
        slot
    }

    #[test]
    fn batch_32_ws_pool_bounds_unused_slots_without_replacing_active_lock() {
        let prefix = uuid::Uuid::new_v4().to_string();
        let key = |n: usize| PoolKey {
            url: "ws://localhost".into(),
            account_id: prefix.clone(),
            session_id: format!("{prefix}-{n}"),
        };
        let active = pool_slot(&key(0));
        for n in 1..100 {
            drop(pool_slot(&key(n)));
        }
        assert!(Arc::ptr_eq(&active, &pool_slot(&key(0))));
        let count = WS_POOL
            .lock()
            .unwrap()
            .keys()
            .filter(|k| k.account_id == prefix)
            .count();
        assert!(count <= MAX_SLOTS, "剩余 {count} 个池槽");
        cleanup_codex_ws_session(&key(0).session_id);
        assert!(Arc::ptr_eq(&active, &pool_slot(&key(0))));
        drop(active);
        cleanup_codex_ws_session(&key(0).session_id);
        assert!(!WS_POOL.lock().unwrap().contains_key(&key(0)));
    }

    #[tokio::test]
    async fn batch_32_ws_next_borrow_cleans_expired_other_session() {
        use tokio_tungstenite::tungstenite::protocol::Role;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap())
            .await
            .unwrap();
        let (_peer, _) = listener.accept().await.unwrap();
        let stream =
            WebSocketStream::from_raw_socket(MaybeTlsStream::Plain(client), Role::Client, None)
                .await;
        let key = PoolKey {
            url: "ws://localhost".into(),
            account_id: "test".into(),
            session_id: uuid::Uuid::new_v4().to_string(),
        };
        let slot = pool_slot(&key);
        *slot.lock().await = Some(PooledConn {
            stream,
            last_used: Instant::now() - WS_IDLE_TTL,
            incremental: None,
        });
        let expired = Arc::downgrade(&slot);
        drop(slot);
        let other = PoolKey {
            session_id: uuid::Uuid::new_v4().to_string(),
            ..key
        };
        drop(pool_slot(&other));
        assert!(expired.upgrade().is_none());
        cleanup_codex_ws_session(&other.session_id);
    }

    #[test]
    fn batch_32_ws_terminal_must_agree_with_replayed_items() {
        let m = Model::new("m", OPENAI_CODEX_RESPONSES_API, "openai-codex", "");
        let ctx = crate::transcript::normalize_context(
            "",
            &[],
            vec![Message::User(UserMessage::new("request"))],
        );
        let options = StreamOptions {
            api_key: Some(super::tests::fake_token("test")),
            ..Default::default()
        };
        let req = build_request(&m, &ctx, &options).unwrap();
        let (mut w, _s) = AssistantStream::channel(&m);
        let mut state = StreamState::with_grammar(&m, Default::default());
        let text = json!({"type":"message","id":"msg_1","role":"assistant","content":[{"type":"output_text","text":"hello"}]});
        state
            .handle(
                &mut w,
                &json!({"type":"response.output_item.done","output_index":0,"item":text}),
            )
            .unwrap();
        let mismatch = json!({"id":"r","status":"completed","output":[{"type":"message","id":"msg_1","role":"assistant","content":[{"type":"output_text","text":"other"}]}]});
        assert!(continuation(&m, &req, &req.body, &w.partial, &mismatch).is_none());
        let (mut w, _s) = AssistantStream::channel(&m);
        let call = json!({"type":"function_call","id":"fc_1","name":"read","call_id":"c","arguments":"{\"a\":1,\"b\":2}"});
        for (index, item) in [&text, &call].into_iter().enumerate() {
            state
                .handle(
                    &mut w,
                    &json!({"type":"response.output_item.done","output_index":index,"item":item}),
                )
                .unwrap();
        }
        let check = |out: Value| {
            continuation(
                &m,
                &req,
                &req.body,
                &w.partial,
                &json!({"id":"r","status":"completed","output":out}),
            )
            .is_some()
        };
        let mut same = json!([text, call]);
        same[1]["arguments"] = json!("{ \"b\": 2, \"a\": 1 }");
        same[0]["content"][0]["annotations"] = json!([]);
        assert!(check(same.clone()));
        for (pointer, changed) in [
            ("/0/content/0/text", "other"),
            ("/1/arguments", "{}"),
            ("/1/name", "write"),
            ("/1/call_id", "different"),
        ] {
            let mut output = same.clone();
            *output.pointer_mut(pointer).unwrap() = json!(changed);
            assert!(!check(output), "{pointer}");
        }
    }

    fn to_ws_url(http_url: &str) -> Result<String, String> {
        if let Some(rest) = http_url.strip_prefix("https://") {
            Ok(format!("wss://{rest}"))
        } else if let Some(rest) = http_url.strip_prefix("http://") {
            Ok(format!("ws://{rest}"))
        } else if http_url.starts_with("wss://") || http_url.starts_with("ws://") {
            Ok(http_url.to_string())
        } else {
            Err("Unsupported WebSocket scheme".into())
        }
    }

    pub(super) enum WsAttempt {
        Completed(StopReason),
        /// 尚未派发任何流事件前连接/首包失败，允许安全回退到 SSE。
        FallbackToSse,
        /// 已派发业务事件后失败或被用户取消，严禁回退重发。
        Error(String),
    }

    async fn connect(
        url: &str,
        headers: &[(String, String)],
        options: &StreamOptions,
    ) -> Result<WebSocketStream<MaybeTlsStream<TcpStream>>, String> {
        let ws_url = to_ws_url(url)?;
        let mut request = ws_url
            .into_client_request()
            .map_err(|_| "Invalid WebSocket request")?;
        let hdrs = request.headers_mut();
        for (k, v) in headers {
            if k.eq_ignore_ascii_case("accept") || k.eq_ignore_ascii_case("content-type") {
                continue;
            }
            if let (Ok(name), Ok(val)) = (
                HeaderName::from_bytes(k.as_bytes()),
                HeaderValue::from_str(v),
            ) {
                hdrs.insert(name, val);
            }
        }
        let connect_fut = tokio_tungstenite::connect_async(request);
        let t = options.timeout.unwrap_or(Duration::from_secs(15));
        let res = tokio::select! {
            biased;
            _=options.cancel.cancelled()=>return Err(ABORTED.into()),
            r=tokio::time::timeout(t,connect_fut)=>r.map_err(|_|"WebSocket connect timed out".to_owned())?.map_err(|_|"WebSocket error: connect failed")?,
        };
        Ok(res.0)
    }

    pub(super) async fn run_ws(
        model: &Model,
        req: &CodexRequest,
        body: &Value,
        options: &StreamOptions,
        w: &mut StreamWriter,
    ) -> WsAttempt {
        let slot = options.session_id.as_ref().map(|sid| {
            pool_slot(&PoolKey {
                url: req.url.clone(),
                account_id: req.account_id.clone(),
                session_id: sid.clone(),
            })
        });

        let timeout = options.timeout.unwrap_or(Duration::from_secs(120));
        let mut pooled_guard = match &slot {
            Some(s) => Some(tokio::select! {
                biased;
                _=options.cancel.cancelled()=>return WsAttempt::Error(ABORTED.into()),
                _=tokio::time::sleep(timeout)=>return WsAttempt::Error("WebSocket lock timed out".into()),
                guard=s.lock()=>guard,
            }),
            None => None,
        };

        // 取出既有活跃连接（过期则丢弃并重建，增量状态一并清空）。
        let mut conn = pooled_guard
            .as_mut()
            .and_then(|g| g.take())
            .filter(|c| c.last_used.elapsed() < WS_IDLE_TTL);

        if conn.is_none() {
            match connect(&req.url, &req.headers, options).await {
                Ok(stream) => {
                    conn = Some(PooledConn {
                        stream,
                        last_used: Instant::now(),
                        incremental: None,
                    });
                }
                Err(e) => {
                    if options.cancel.is_cancelled() || e == ABORTED {
                        return WsAttempt::Error(ABORTED.into());
                    }
                    return WsAttempt::FallbackToSse;
                }
            }
        }
        let mut conn = conn.unwrap();
        let (frame, _used_incremental) = build_ws_create_frame(body, conn.incremental.as_ref());
        let payload = match serde_json::to_string(&frame) {
            Ok(s) => s,
            Err(e) => return WsAttempt::Error(format!("Failed to serialize WS frame: {e}")),
        };

        let send_res = tokio::select! {
            biased;
            _=tokio::time::sleep(timeout)=>return WsAttempt::Error("WebSocket send timed out".into()),
            _ = options.cancel.cancelled() => return WsAttempt::Error(ABORTED.into()),
            r = conn.stream.send(WsMessage::Text(payload.into())) => r,
        };
        if send_res.is_err() {
            // 尚未收到任何服务端事件，安全回退 SSE（连接已丢弃）。
            return WsAttempt::FallbackToSse;
        }

        let mut state = StreamState::with_grammar(model, req.grammar_inputs.clone());
        let mut emitted_any_event = false;
        let mut completed_response: Option<Value> = None;

        loop {
            let next_msg = tokio::select! {
                biased;
                // 直接丢弃连接，取消时不能再等待 close 握手。
                _ = options.cancel.cancelled() => return WsAttempt::Error(ABORTED.into()),
                _=tokio::time::sleep(timeout)=>return WsAttempt::Error("WebSocket idle timed out".into()),
                m = conn.stream.next() => m,
            };
            let msg = match next_msg {
                Some(Ok(m)) => m,
                Some(Err(_)) => {
                    return if !emitted_any_event {
                        WsAttempt::FallbackToSse
                    } else {
                        WsAttempt::Error("WebSocket error: stream read failed".into())
                    };
                }
                None => {
                    return if !emitted_any_event {
                        WsAttempt::FallbackToSse
                    } else {
                        WsAttempt::Error("WebSocket closed before terminal response event".into())
                    };
                }
            };

            match msg {
                WsMessage::Text(text) => {
                    let trimmed = text.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let event: Value = match serde_json::from_str(trimmed) {
                        Ok(v) => v,
                        Err(_) => {
                            return WsAttempt::Error("Invalid Codex WS JSON".into());
                        }
                    };
                    match map_codex_event(event) {
                        Ok(None) => continue,
                        Ok(Some((ev, terminal))) => {
                            if !emitted_any_event {
                                emitted_any_event = true;
                                w.start();
                            }
                            if terminal {
                                completed_response = ev.get("response").cloned();
                            }
                            if let Err(e) = state.handle(w, &ev) {
                                return WsAttempt::Error(e);
                            }
                            if terminal {
                                break;
                            }
                        }
                        Err(e) => {
                            // 若服务端在派发任何内容前返回 previous_response_id 失效类错误，安全回退 SSE。
                            if !emitted_any_event
                                && e.to_ascii_lowercase().contains("previous_response_id")
                            {
                                return WsAttempt::FallbackToSse;
                            }
                            return WsAttempt::Error(e);
                        }
                    }
                }
                WsMessage::Ping(p) => {
                    tokio::select! {
                        _=options.cancel.cancelled()=>return WsAttempt::Error(ABORTED.into()),
                        r=tokio::time::timeout(timeout,conn.stream.send(WsMessage::Pong(p)))=>{
                            if !matches!(r,Ok(Ok(()))){return WsAttempt::Error("WebSocket pong failed".into())}
                        }
                    }
                }
                WsMessage::Pong(_) => {}
                WsMessage::Close(_) => {
                    return if !emitted_any_event {
                        WsAttempt::FallbackToSse
                    } else {
                        WsAttempt::Error("WebSocket closed before terminal response event".into())
                    };
                }
                WsMessage::Binary(_) | WsMessage::Frame(_) => {}
            }
        }

        w.end_block();
        if w.is_finished() || options.cancel.is_cancelled() {
            return WsAttempt::Error(ABORTED.into());
        }
        match state.finish("Codex WebSocket stream ended without a stop reason") {
            Ok(reason) => {
                // 仅在完整成功结束时更新增量状态并归还连接池。
                conn.incremental = completed_response
                    .as_ref()
                    .and_then(|resp| continuation(model, req, body, &w.partial, resp));
                conn.last_used = Instant::now();
                if let Some(mut guard) = pooled_guard {
                    *guard = Some(conn);
                }
                WsAttempt::Completed(reason)
            }
            Err(e) => WsAttempt::Error(e),
        }
    }
}

async fn run_sse(
    model: &Model,
    req: CodexRequest,
    body: Value,
    options: &StreamOptions,
    w: &mut StreamWriter,
) -> Result<StopReason, String> {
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
        r = rb.send() => r.map_err(crate::provider::transport_error)?,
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
        if data == "[DONE]" {
            return Ok(Flow::Stop);
        }
        if data.is_empty() {
            return Ok(Flow::Continue);
        }
        let event: Value = serde_json::from_str(data).map_err(|_| "Invalid Codex SSE JSON")?;
        match map_codex_event(event)? {
            None => Ok(Flow::Continue),
            Some((e, terminal)) => {
                state.handle(w, &e)?;
                Ok(if terminal { Flow::Stop } else { Flow::Continue })
            }
        }
    };
    drive_sse(resp, &options.cancel, &mut on_event).await?;
    state.finish("Codex stream ended without a stop reason")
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
    #[cfg(feature = "codex-ws")]
    if options.transport == crate::provider::Transport::WebSocket {
        match ws_transport::run_ws(model, &req, &body, options, w).await {
            ws_transport::WsAttempt::Completed(reason) => return Ok(reason),
            ws_transport::WsAttempt::Error(e) => return Err(e),
            ws_transport::WsAttempt::FallbackToSse => {}
        }
    }
    if options.cancel.is_cancelled() {
        return Err(ABORTED.into());
    }
    run_sse(model, req, body, options, w).await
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
        let (mut w, stream, options) = AssistantStream::channel_for(model, options);
        w.partial.stop_reason = StopReason::Pending;
        w.partial.thinking_level = req.provider_thinking_level.clone();
        let model = model.clone();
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

    #[tokio::test]
    async fn batch_31_codex_preserves_incomplete_and_unknown_status() {
        let ctx = normalize_context("", &[], vec![Message::User(UserMessage::new("hi"))]);
        for (event, expected) in [
            (
                json!({"type":"response.incomplete","response":{"incomplete_details":{"reason":"max_output_tokens"}}}),
                StopReason::Length,
            ),
            (
                json!({"type":"response.done","response":{"status":"weird"}}),
                StopReason::Error,
            ),
        ] {
            let server = serve(Canned::sse(sse_body(&[("", event)]))).await;
            let m = model(&server.base_url);
            let msg = OpenAICodexResponsesProvider
                .stream(&m, &ctx, &opts())
                .result()
                .await;
            assert_eq!(msg.stop_reason, expected);
        }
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
            "HTTP 400"
        );
        assert_eq!(parse_error_response(502, "upstream down"), "HTTP 502");
        assert_eq!(parse_error_response(500, ""), "HTTP 500");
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
                json!({"type":"response.done","response":{"id":"resp_1","status":"completed","usage":{"input_tokens":3,"output_tokens":4,"total_tokens":7}}}),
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
        assert_eq!(
            msg.error_message.as_deref(),
            Some("Codex error: context length exceeded")
        );

        let body = sse_body(&[(
            "response.failed",
            json!({"type":"response.failed","response":{"error":{}}}),
        )]);
        let server = serve(Canned::sse(body)).await;
        let msg = OpenAICodexResponsesProvider
            .stream(&model(&server.base_url), &ctx, &opts())
            .result()
            .await;
        assert_eq!(
            msg.error_message.as_deref(),
            Some("Codex response failed: Provider error")
        );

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

    #[test]
    fn ws_incremental_frame_enforces_prefix_and_invariant_fields() {
        let b1 = json!({
            "model": "gpt-6",
            "stream": true,
            "max_output_tokens": 1000,
            "tools": [{"type": "function", "name": "read"}],
            "input": [{"role": "user", "content": [{"type": "input_text", "text": "hi"}]}]
        });
        let (f1, inc1) = build_ws_create_frame(&b1, None);
        assert!(!inc1);
        assert_eq!(f1["type"], "response.create");
        assert!(f1.get("previous_response_id").is_none());

        let prev = WsIncrementalState {
            invariant_body: ws_invariant_body(&b1),
            confirmed_prefix: vec![
                json!({"role": "user", "content": [{"type": "input_text", "text": "hi"}]}),
                json!({"type": "message", "role": "assistant", "id": "m1", "status": "completed", "content": [{"type": "output_text", "text": "ok", "annotations": []}]}),
            ],
            previous_response_id: "resp_1".into(),
        };

        // 仅 input 追加后缀且 max_output_tokens 变化 -> 允许增量发送
        let b2 = json!({
            "model": "gpt-6",
            "stream": true,
            "max_output_tokens": 2000,
            "tools": [{"type": "function", "name": "read"}],
            "input": [
                {"role": "user", "content": [{"type": "input_text", "text": "hi"}]},
                {"type": "message", "role": "assistant", "id": "m1", "status": "completed", "content": [{"type": "output_text", "text": "ok", "annotations": []}]},
                {"role": "user", "content": [{"type": "input_text", "text": "next"}]}
            ]
        });
        let (f2, inc2) = build_ws_create_frame(&b2, Some(&prev));
        assert!(inc2);
        assert_eq!(f2["previous_response_id"], "resp_1");
        assert_eq!(f2["input"].as_array().unwrap().len(), 1);

        // 工具列表变化或压缩/切分支导致前缀不一致 -> 退回完整发送且不带 previous_response_id
        let mut b3 = b2.clone();
        b3["tools"] = json!([]);
        let (f3, inc3) = build_ws_create_frame(&b3, Some(&prev));
        assert!(!inc3);
        assert!(f3.get("previous_response_id").is_none());
        assert_eq!(f3["input"].as_array().unwrap().len(), 3);

        let b_compacted = json!({
            "model": "gpt-6",
            "stream": true,
            "tools": [{"type": "function", "name": "read"}],
            "input": [{"role": "user", "content": [{"type": "input_text", "text": "summary"}]}]
        });
        let (f4, inc4) = build_ws_create_frame(&b_compacted, Some(&prev));
        assert!(!inc4);
        assert!(f4.get("previous_response_id").is_none());
    }

    #[cfg(feature = "codex-ws")]
    #[tokio::test]
    async fn ws_streams_incrementally_and_falls_back_safely_only_before_events() {
        use futures::{SinkExt, StreamExt};
        use std::sync::{Arc, Mutex};
        use tokio::net::TcpListener;
        use tokio_tungstenite::tungstenite::Message as WsMsg;

        // 1. 本地 WebSocket 模拟服务端：验证第 1 轮全量、第 2 轮增量、第 3 轮压缩重置全量
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let received = Arc::new(Mutex::new(Vec::<Value>::new()));
        let rec_clone = received.clone();
        tokio::spawn(async move {
            let (sock, _) = listener.accept().await.unwrap();
            let mut ws = tokio_tungstenite::accept_async(sock).await.unwrap();
            for turn in 1..=3 {
                let Some(Ok(WsMsg::Text(txt))) = ws.next().await else {
                    break;
                };
                let v: Value = serde_json::from_str(&txt).unwrap();
                rec_clone.lock().unwrap().push(v);
                let msg_id = format!("msg_{turn}");
                let resp_id = format!("resp_{turn}");
                let text = format!("reply-{turn}");
                let item = json!({
                    "type": "message",
                    "role": "assistant",
                    "id": msg_id,
                    "status": "completed",
                    "content": [{"type": "output_text", "text": text, "annotations": []}]
                });
                let events = [
                    json!({"type": "response.output_item.added", "output_index": 0, "item": {"type": "message", "id": msg_id, "content": []}}),
                    json!({"type": "response.output_text.delta", "output_index": 0, "delta": text}),
                    json!({"type": "response.output_item.done", "output_index": 0, "item": item}),
                    json!({"type": "response.completed", "response": {"id": resp_id, "status": "completed", "output": [item]}}),
                ];
                for ev in events {
                    ws.send(WsMsg::Text(ev.to_string().into())).await.unwrap();
                }
            }
        });

        let m = model(&format!("http://{addr}"));
        let mut o = opts();
        o.transport = crate::provider::Transport::WebSocket;
        o.session_id = Some(format!("ws-sess-{}", uuid::Uuid::new_v4()));

        // Turn 1: 全量
        let ctx1 = normalize_context("", &[], vec![Message::User(UserMessage::new("one"))]);
        let r1 = OpenAICodexResponsesProvider
            .stream(&m, &ctx1, &o)
            .result()
            .await;
        assert_eq!(r1.stop_reason, StopReason::Stop);
        assert_eq!(r1.text(), "reply-1");

        // Turn 2: 接续 Turn 1 -> 携带 previous_response_id="resp_1" 且仅发新增 user("two")
        let ctx2 = normalize_context(
            "",
            &[],
            vec![
                Message::User(UserMessage::new("one")),
                Message::Assistant(r1),
                Message::User(UserMessage::new("two")),
            ],
        );
        let r2 = OpenAICodexResponsesProvider
            .stream(&m, &ctx2, &o)
            .result()
            .await;
        assert_eq!(r2.stop_reason, StopReason::Stop);
        assert_eq!(r2.text(), "reply-2");

        // Turn 3: 模拟压缩后前缀重置 -> 重新发全量，无 previous_response_id
        let ctx3 = normalize_context("", &[], vec![Message::User(UserMessage::new("compacted"))]);
        let r3 = OpenAICodexResponsesProvider
            .stream(&m, &ctx3, &o)
            .result()
            .await;
        assert_eq!(r3.stop_reason, StopReason::Stop);

        let frames = received.lock().unwrap().clone();
        assert_eq!(frames.len(), 3);
        assert!(frames[0].get("previous_response_id").is_none());
        assert_eq!(frames[1]["previous_response_id"], "resp_1");
        assert_eq!(frames[1]["input"].as_array().unwrap().len(), 1);
        assert!(frames[2].get("previous_response_id").is_none());

        // 2. 握手失败（未发出任何流事件）-> 自动安全回退 SSE，仅收到 1 份完整结果
        let sse_ok = sse_body(&[
            (
                "response.output_item.added",
                json!({"type":"response.output_item.added","output_index":0,"item":{"type":"message","id":"m_sse","content":[]}}),
            ),
            (
                "response.output_text.delta",
                json!({"type":"response.output_text.delta","output_index":0,"delta":"via-sse"}),
            ),
            (
                "response.output_item.done",
                json!({"type":"response.output_item.done","output_index":0,"item":{"type":"message","id":"m_sse","content":[{"type":"output_text","text":"via-sse"}]}}),
            ),
            (
                "response.done",
                json!({"type":"response.done","response":{"id":"r_sse","status":"completed"}}),
            ),
        ]);
        let sse_server = serve(Canned::sse(sse_ok)).await;
        let mut o_fb = opts();
        o_fb.transport = crate::provider::Transport::WebSocket;
        o_fb.session_id = Some(format!("ws-fb-{}", uuid::Uuid::new_v4()));
        let fb_msg = OpenAICodexResponsesProvider
            .stream(&model(&sse_server.base_url), &ctx1, &o_fb)
            .result()
            .await;
        assert_eq!(fb_msg.stop_reason, StopReason::Stop);
        assert_eq!(fb_msg.text(), "via-sse");

        // 3. 已派发 toolcall_start 后连接断开 -> 绝不回退 SSE，直接报错防止工具重复执行
        let drop_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let drop_addr = drop_listener.local_addr().unwrap();
        let drop_hits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let drop_hits_clone = drop_hits.clone();
        tokio::spawn(async move {
            while let Ok((sock, _)) = drop_listener.accept().await {
                drop_hits_clone.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                if let Ok(mut ws) = tokio_tungstenite::accept_async(sock).await {
                    let _ = ws.next().await;
                    let ev = json!({
                        "type": "response.output_item.added",
                        "output_index": 0,
                        "item": {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "bash", "arguments": ""}
                    });
                    let _ = ws.send(WsMsg::Text(ev.to_string().into())).await;
                    drop(ws);
                }
            }
        });
        let mut o_drop = opts();
        o_drop.transport = crate::provider::Transport::WebSocket;
        o_drop.session_id = Some(format!("ws-drop-{}", uuid::Uuid::new_v4()));
        let dropped = OpenAICodexResponsesProvider
            .stream(&model(&format!("http://{drop_addr}")), &ctx1, &o_drop)
            .result()
            .await;
        assert_eq!(dropped.stop_reason, StopReason::Error);
        assert_eq!(drop_hits.load(std::sync::atomic::Ordering::SeqCst), 1);
    }
    #[cfg(feature = "codex-ws")]
    #[tokio::test]
    async fn ws_missing_terminal_output_never_duplicates_reply() {
        use futures::{SinkExt, StreamExt};
        use tokio_tungstenite::tungstenite::Message as WsMsg;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let m = model(&format!("http://{}", listener.local_addr().unwrap()));
        let mut o = opts();
        o.transport = crate::provider::Transport::WebSocket;
        o.session_id = Some("review".into());
        let server = tokio::spawn(async move {
            let (sock, _) = listener.accept().await.unwrap();
            let mut ws = tokio_tungstenite::accept_async(sock).await.unwrap();
            ws.next().await.unwrap().unwrap();
            for e in [
                json!({"type":"response.output_item.added","output_index":0,"item":{"type":"message","id":"m1","content":[]}}),
                json!({"type":"response.output_text.delta","output_index":0,"delta":"hello"}),
                json!({"type":"response.output_item.done","output_index":0,"item":{"type":"message","id":"m1","content":[{"type":"output_text","text":"hello"}]}}),
                json!({"type":"response.done","response":{"id":"r1","status":"completed"}}),
            ] {
                ws.send(WsMsg::Text(e.to_string().into())).await.unwrap();
            }
            let frame: Value =
                serde_json::from_str(ws.next().await.unwrap().unwrap().to_text().unwrap()).unwrap();
            ws.send(WsMsg::Text(
                json!({"type":"response.done","response":{"id":"r2","status":"completed"}})
                    .to_string()
                    .into(),
            ))
            .await
            .unwrap();
            frame
        });
        let ctx = normalize_context("", &[], vec![Message::User(UserMessage::new("one"))]);
        let r1 = OpenAICodexResponsesProvider
            .stream(&m, &ctx, &o)
            .result()
            .await;
        assert_eq!(r1.text(), "hello");
        let ctx = normalize_context(
            "",
            &[],
            vec![
                Message::User(UserMessage::new("one")),
                Message::Assistant(r1),
                Message::User(UserMessage::new("two")),
            ],
        );
        OpenAICodexResponsesProvider
            .stream(&m, &ctx, &o)
            .result()
            .await;
        let frame = server.await.unwrap();
        assert!(
            frame.get("previous_response_id").is_none()
                || frame["input"].as_array().unwrap().len() == 1,
            "{}",
            frame
        );
    }
    #[cfg(feature = "codex-ws")]
    #[tokio::test]
    async fn batch_31_ws_consumer_drop_disconnects_before_terminal() {
        use futures::{SinkExt, StreamExt};
        use tokio_tungstenite::tungstenite::Message as WsMsg;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let m = model(&format!("http://{}", listener.local_addr().unwrap()));
        let mut o = opts();
        o.transport = crate::provider::Transport::WebSocket;
        let server = tokio::spawn(async move {
            let (sock, _) = listener.accept().await.unwrap();
            let mut ws = tokio_tungstenite::accept_async(sock).await.unwrap();
            ws.next().await.unwrap().unwrap();
            ws.send(WsMsg::Text(
                json!({"type":"response.created","response":{"id":"r1"}})
                    .to_string()
                    .into(),
            ))
            .await
            .unwrap();
            assert!(matches!(
                ws.next().await,
                None | Some(Err(_)) | Some(Ok(WsMsg::Close(_)))
            ));
        });
        let ctx = normalize_context("", &[], vec![Message::User(UserMessage::new("test"))]);
        let mut stream = OpenAICodexResponsesProvider.stream(&m, &ctx, &o);
        assert_eq!(stream.next().await.unwrap().type_name(), "start");
        drop(stream);
        tokio::time::timeout(std::time::Duration::from_secs(2), server)
            .await
            .unwrap()
            .unwrap();
        assert!(!o.cancel.is_cancelled());
    }

    #[cfg(feature = "codex-ws")]
    #[tokio::test]
    async fn ws_idle_timeout_after_created() {
        use futures::{SinkExt, StreamExt};
        use tokio::time::{timeout, Duration};
        use tokio_tungstenite::tungstenite::Message as WsMsg;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let m = model(&format!("http://{}", listener.local_addr().unwrap()));
        let mut o = opts();
        o.transport = crate::provider::Transport::WebSocket;
        o.timeout = Some(Duration::from_millis(150));
        tokio::spawn(async move {
            let (sock, _) = listener.accept().await.unwrap();
            let mut ws = tokio_tungstenite::accept_async(sock).await.unwrap();
            ws.next().await.unwrap().unwrap();
            ws.send(WsMsg::Text(
                json!({"type":"response.created","response":{"id":"r1"}})
                    .to_string()
                    .into(),
            ))
            .await
            .unwrap();
            tokio::time::sleep(Duration::from_secs(4)).await;
        });
        let ctx = normalize_context("", &[], vec![Message::User(UserMessage::new("one"))]);
        let result = timeout(
            Duration::from_millis(900),
            OpenAICodexResponsesProvider.stream(&m, &ctx, &o).result(),
        )
        .await;
        o.cancel.cancel();
        assert_eq!(result.unwrap().stop_reason, StopReason::Error);
    }
}
