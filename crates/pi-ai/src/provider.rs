//! Provider trait, global registry and shared HTTP helpers.

use crate::stream::{AssistantStream, StreamWriter};
use crate::types::*;
use once_cell::sync::Lazy;
use std::collections::HashMap;
use std::sync::{Arc, RwLock};
use std::time::Duration;
use tokio_util::sync::CancellationToken;

/// Prompt cache retention preference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CacheRetention {
    None,
    #[default]
    Short,
    Long,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ToolChoice {
    #[default]
    Auto,
    None,
}

/// 传输方式偏好（由上层设置透传，pi-ai 不读取设置文件）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Transport {
    #[default]
    Auto,
    Sse,
    WebSocket,
}

impl Transport {
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "sse" => Self::Sse,
            "websocket" | "ws" => Self::WebSocket,
            _ => Self::Auto,
        }
    }
}

/// 当前构建是否编入了 Codex SSE Zstd 压缩能力。
pub const fn supports_codex_zstd() -> bool {
    cfg!(feature = "codex-zstd")
}

/// 当前构建是否编入了 Codex WebSocket 增量传输能力。
pub const fn supports_codex_ws() -> bool {
    cfg!(feature = "codex-ws")
}

pub type PayloadHook = Arc<dyn Fn(&serde_json::Value) -> Option<serde_json::Value> + Send + Sync>;

/// Options for one provider request (union of TS `StreamOptions` + `SimpleStreamOptions`).
#[derive(Clone, Default)]
pub struct StreamOptions {
    pub api_key: Option<String>,
    /// Requested reasoning level; `None` = off.
    pub reasoning: Option<ThinkingLevel>,
    pub thinking_budgets: Option<ThinkingBudgets>,
    pub max_tokens: Option<u64>,
    pub temperature: Option<f64>,
    pub cancel: CancellationToken,
    pub session_id: Option<String>,
    /// Extra headers; a `None` value suppresses a default header.
    pub headers: HashMap<String, Option<String>>,
    pub cache_retention: CacheRetention,
    pub tool_choice: ToolChoice,
    /// Per-request HTTP timeout.
    pub timeout: Option<Duration>,
    /// Extra JSON merged into the request body (OpenAI-compatible adapters).
    pub sampling_params: Option<serde_json::Map<String, serde_json::Value>>,
    /// Observe the JSON payload before sending (may replace it).
    pub on_payload: Option<PayloadHook>,
    pub metadata: Option<serde_json::Value>,
    /// 传输方式偏好（Codex WebSocket 仅在显式 WebSocket 且启用对应特性时尝试）。
    pub transport: Transport,
    /// 是否对支持的 Codex SSE 端点启用 Zstd 请求体压缩（需同时编入 `codex-zstd` 特性）。
    pub codex_zstd: bool,
}

impl std::fmt::Debug for StreamOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamOptions")
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field("reasoning", &self.reasoning)
            .field("max_tokens", &self.max_tokens)
            .field("session_id", &self.session_id)
            .finish()
    }
}

/// One API implementation ("anthropic-messages", "openai-completions", ...).
pub trait ApiProvider: Send + Sync {
    fn api(&self) -> &str;
    /// Start a streaming request. Must not block; spawns its own task.
    fn stream(&self, model: &Model, context: &Context, options: &StreamOptions) -> AssistantStream;
}

static REGISTRY: Lazy<RwLock<HashMap<String, Arc<dyn ApiProvider>>>> = Lazy::new(|| {
    let mut m: HashMap<String, Arc<dyn ApiProvider>> = HashMap::new();
    for p in crate::providers::builtin() {
        m.insert(p.api().to_string(), p);
    }
    RwLock::new(m)
});

/// Register (or replace) an API implementation.
pub fn register_provider(p: Arc<dyn ApiProvider>) {
    REGISTRY.write().unwrap().insert(p.api().to_string(), p);
}

pub fn get_provider(api: &str) -> Option<Arc<dyn ApiProvider>> {
    REGISTRY.read().unwrap().get(api).cloned()
}

pub fn registered_apis() -> Vec<String> {
    let mut v: Vec<String> = REGISTRY.read().unwrap().keys().cloned().collect();
    v.sort();
    v
}

/// Stream a response from whichever provider implements `model.api`.
/// Fills in the API key from the environment when not given.
pub fn stream_simple(model: &Model, context: &Context, options: &StreamOptions) -> AssistantStream {
    let Some(p) = get_provider(&model.api) else {
        return AssistantStream::error(
            model,
            format!("No provider registered for API \"{}\"", model.api),
        );
    };
    let mut opts = options.clone();
    if opts.api_key.is_none() {
        opts.api_key = crate::env_keys::get_env_api_key(&model.provider);
    }
    p.stream(model, context, &opts)
}

/// Convenience: run a request to completion.
pub async fn complete_simple(
    model: &Model,
    context: &Context,
    options: &StreamOptions,
) -> AssistantMessage {
    stream_simple(model, context, options).result().await
}

// ---------------------------------------------------------------------------
// HTTP helpers for adapters
// ---------------------------------------------------------------------------

static HTTP: Lazy<reqwest::Client> = Lazy::new(|| {
    reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .read_timeout(Duration::from_secs(120))
        .connect_timeout(Duration::from_secs(30))
        .user_agent(user_agent(""))
        .build()
        .expect("http client")
});

/// 仅向 pi.dev 自有服务附加客户端标识。使用最终请求地址，避免代理或配置覆盖导致误判。
pub fn user_agent(url: &str) -> String {
    let first_party = reqwest::Url::parse(url).is_ok_and(|u| {
        matches!(u.scheme(), "https" | "http")
            && u.host_str()
                .is_some_and(|h| h == "pi.dev" || h.ends_with(".pi.dev"))
    });
    let client = if first_party { " pi-agent-rust" } else { "" };
    format!(
        "pi/{} ({}; rust; {}){client}",
        env!("CARGO_PKG_VERSION"),
        std::env::consts::OS,
        std::env::consts::ARCH
    )
}

#[test]
fn user_agent_only_identifies_client_to_first_party() {
    for target in ["https://pi.dev", "https://RADIUS.pi.dev:443/v1"] {
        assert!(user_agent(target).ends_with(" pi-agent-rust"));
    }
    for target in [
        "invalid",
        "https://notpi.dev",
        "https://pi.dev.example",
        "https://pi.dev@other.example",
        "https://api.github.com",
        "https://bedrock-runtime.us-east-1.amazonaws.com",
    ] {
        assert!(!user_agent(target).contains("pi-agent-rust"));
    }
}

pub(crate) fn provider_post(url: &str) -> reqwest::RequestBuilder {
    http_client()
        .post(url)
        .header(reqwest::header::USER_AGENT, user_agent(url))
}

pub fn http_client() -> &'static reqwest::Client {
    &HTTP
}

/// Merge model headers, adapter defaults and option headers (option headers win; `None` removes).
pub fn merge_headers(
    defaults: Vec<(String, String)>,
    model: &Model,
    options: &StreamOptions,
) -> reqwest::header::HeaderMap {
    let mut map: Vec<(String, String)> = defaults;
    let mut set = |k: &str, v: Option<String>| {
        map.retain(|(mk, _)| !mk.eq_ignore_ascii_case(k));
        if let Some(v) = v {
            map.push((k.to_string(), v));
        }
    };
    if let Some(h) = &model.headers {
        for (k, v) in h {
            set(k, Some(v.clone()));
        }
    }
    for (k, v) in &options.headers {
        set(k, v.clone());
    }
    let mut out = reqwest::header::HeaderMap::new();
    for (k, v) in map {
        if let (Ok(name), Ok(val)) = (
            reqwest::header::HeaderName::from_bytes(k.as_bytes()),
            reqwest::header::HeaderValue::from_str(&v),
        ) {
            out.insert(name, val);
        }
    }
    out
}

/// Apply `on_payload` and `sampling_params`.
pub fn finalize_payload(mut body: serde_json::Value, options: &StreamOptions) -> serde_json::Value {
    if let Some(cb) = &options.on_payload {
        if let Some(replacement) = cb(&body) {
            body = replacement;
        }
    }
    body
}

/// Send a JSON POST and return the response if 2xx, else a formatted error string.
pub async fn post_json(
    url: &str,
    headers: reqwest::header::HeaderMap,
    body: &serde_json::Value,
    options: &StreamOptions,
) -> Result<reqwest::Response, String> {
    let resp = send_json(url, headers, body, options).await?;
    if resp.status().is_success() {
        return Ok(resp);
    }
    let status = resp.status();
    let text = bounded_body(resp, &options.cancel).await?;
    Err(format_http_error(status.as_u16(), &text))
}

pub(crate) async fn send_json(
    url: &str,
    headers: reqwest::header::HeaderMap,
    body: &serde_json::Value,
    options: &StreamOptions,
) -> Result<reqwest::Response, String> {
    if options.cancel.is_cancelled() {
        return Err(ABORTED.into());
    }
    let mut req = provider_post(url).headers(headers).json(body);
    if let Some(t) = options.timeout {
        req = req.timeout(t);
    }
    let fut = req.send();
    let resp = tokio::select! {
        r = fut => r.map_err(transport_error)?,
        _ = options.cancel.cancelled() => return Err(ABORTED.into()),
    };
    Ok(resp)
}

pub(crate) async fn bounded_body(
    mut response: reqwest::Response,
    cancel: &tokio_util::sync::CancellationToken,
) -> Result<String, String> {
    const LIMIT: usize = 64 * 1024;
    let mut bytes = Vec::new();
    loop {
        let chunk = tokio::select! {
            _ = cancel.cancelled() => return Err(ABORTED.into()),
            r = response.chunk() => r.map_err(|_| "upstream_stream_read_error".to_owned())?,
        };
        let Some(chunk) = chunk else { break };
        bytes.extend_from_slice(&chunk[..chunk.len().min(LIMIT - bytes.len())]);
        if bytes.len() == LIMIT {
            break;
        }
    }
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

pub(crate) fn valid_host_label(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 63
        && !s.starts_with('-')
        && !s.ends_with('-')
        && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
}

#[test]
fn http_diagnostics_exclude_remote_content() {
    for body in [r#"{"error":{"message":"dummy-marker"}}"#, "dummy-marker"] {
        assert!(!format_http_error(400, body).contains("dummy-marker"));
    }
}

#[test]
fn batch_21_http_errors_retain_only_safe_classification() {
    for (status, body, expected) in [
        (
            400,
            r#"{"error":{"code":"context_length_exceeded","message":"remote-marker"}}"#,
            "context length exceeded",
        ),
        (
            429,
            r#"{"error":{"code":"insufficient_quota","message":"remote-marker"}}"#,
            "insufficient_quota",
        ),
        (400, "remote-marker overloaded", "Overloaded"),
    ] {
        let msg = format_http_error(status, body);
        assert!(!msg.contains("remote-marker"));
        assert!(msg.contains(expected), "{msg}");
    }
}

#[test]
fn batch_31_retry_classification_survives_redaction() {
    use crate::retry::is_retryable_error_text as retry;
    let public = |code: &str| {
        format_http_error(
            429,
            &serde_json::json!({"error":{"code":code,"message":"remote-marker"}}).to_string(),
        )
    };
    assert!(retry(&public("rate_limit_exceeded")));
    assert!(!retry(&public("insufficient_quota")));
    let overflow = public("context_length_exceeded");
    assert!(crate::overflow::is_context_overflow_error(&overflow));
    assert!(!retry(&overflow));
    assert!(!overflow.contains("remote-marker"));
    for legacy in [
        "Connection failed",
        "Stream read failed: SSE 响应读取失败",
        "Failed to read response body",
    ] {
        assert!(retry(legacy), "{legacy}");
    }
    assert!(!retry(ABORTED));
    assert!(!retry("SSE 行或事件超出输入预算"));
}

#[test]
fn service_host_labels() {
    assert!(valid_host_label("us-east5"));
    for invalid in ["", "bad.host", "host#", "abc/", "abc@other", "a:42"] {
        assert!(!valid_host_label(invalid));
    }
}

pub const ABORTED: &str = "__aborted__";

/// reqwest 错误可能带完整 URL，不能将 Display 文本送到会话。
pub(crate) fn transport_error(e: reqwest::Error) -> String {
    if e.is_timeout() {
        "Request timed out"
    } else if e.is_connect() {
        "Connection error"
    } else if e.is_builder() {
        "Invalid request"
    } else {
        "Network error"
    }
    .to_owned()
}

const GENERIC: &str = "Provider error";

/// 只从远端文本提取分类，永不返回匹配到的原文。
pub(crate) fn remote_diagnostic(raw: &str) -> &'static str {
    for code in [
        "subscription_sharing_usage_limit_exceeded",
        "subscription_sharing_workplace_individual_usage_limit_exceeded",
        "subscription_sharing_usage_unavailable",
        "subscription_sharing_user_unavailable",
        "schema_enforcement_failed",
    ] {
        if raw.contains(code) {
            return code;
        }
    }
    if crate::retry::is_quota_error(raw) {
        return "insufficient_quota";
    }
    if crate::overflow::is_context_overflow_error(raw) {
        return "context length exceeded";
    }
    let lower = raw.to_ascii_lowercase();
    if lower.contains("overloaded") {
        return "Overloaded";
    }
    if lower.contains("rate limit")
        || lower.contains("rate_limit")
        || lower.contains("too many requests")
    {
        return "Rate limit reached";
    }
    if raw == "api_error" || crate::retry::is_retryable_error_text(raw) {
        return "server_error";
    }
    GENERIC
}

pub(crate) fn remote_json_error(v: &serde_json::Value) -> &'static str {
    let error = v.get("error").unwrap_or(v);
    let error = error.get(0).unwrap_or(error);
    let error = error.get("error").unwrap_or(error);
    let code = error.get("code");
    if code.is_some_and(|v| v == 1308 || v == "1308") {
        return "insufficient_quota";
    }
    let fields = [
        code.and_then(|v| v.as_str()),
        error["type"].as_str(),
        error["message"].as_str(),
        error.as_str(),
    ];
    let mut result = GENERIC;
    for field in fields.into_iter().flatten() {
        let diagnostic = remote_diagnostic(field);
        if diagnostic == "insufficient_quota" {
            return diagnostic;
        }
        if result == GENERIC || diagnostic == "context length exceeded" {
            result = diagnostic;
        }
    }
    result
}

pub(crate) fn remote_body_error(body: &str) -> &'static str {
    match serde_json::from_str(body) {
        Ok(value) => remote_json_error(&value),
        Err(_) => remote_diagnostic(body),
    }
}

/// 仅转发固定诊断，避免服务端回显的请求参数进入持久化消息。
pub fn format_http_error(status: u16, body: &str) -> String {
    let category = remote_body_error(body);
    match status {
        401 | 403 => format!("HTTP {status}: authentication failed"),
        413 => "HTTP 413: request_too_large".into(),
        429 if category != "insufficient_quota"
            && category != "context length exceeded"
            && !category.starts_with("subscription_sharing_") =>
        {
            "HTTP 429: Rate limit reached".into()
        }
        _ if category != GENERIC => format!("HTTP {status}: {category}"),
        _ => format!("HTTP {status}"),
    }
}

/// Finish a writer with an error string, mapping the abort sentinel to `aborted`.
pub fn fail(writer: &mut StreamWriter, err: String) {
    if err == ABORTED {
        writer.aborted();
    } else {
        writer.error(err);
    }
}

/// Strip a trailing slash from a base URL.
pub fn base_url(model: &Model, default: &str) -> String {
    let b = if model.base_url.is_empty() {
        default
    } else {
        &model.base_url
    };
    b.trim_end_matches('/').to_string()
}

/// Default thinking token budgets (TS `getThinkingBudget` defaults).
pub fn thinking_budget(level: ThinkingLevel, budgets: Option<&ThinkingBudgets>) -> u64 {
    let custom = budgets.and_then(|b| match level {
        ThinkingLevel::Minimal => b.minimal,
        ThinkingLevel::Low => b.low,
        ThinkingLevel::Medium => b.medium,
        ThinkingLevel::High | ThinkingLevel::Xhigh | ThinkingLevel::Max => b.high,
        ThinkingLevel::Off => None,
    });
    custom.unwrap_or(match level {
        ThinkingLevel::Off => 0,
        ThinkingLevel::Minimal => 1024,
        ThinkingLevel::Low => 2048,
        ThinkingLevel::Medium => 8192,
        ThinkingLevel::High => 16384,
        ThinkingLevel::Xhigh => 32768,
        ThinkingLevel::Max => 63999,
    })
}
