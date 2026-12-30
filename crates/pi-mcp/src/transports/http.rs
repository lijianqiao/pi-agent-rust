//! The Streamable HTTP transport (port of `transports/streamable-http.ts`).
//!
//! Every client message is a POST. A request is answered with `application/json` (one message or a
//! batch) or with a `text/event-stream` that carries the response and any requests or notifications the
//! server sends meanwhile. Notifications and responses are acknowledged with 202.
//!
//! The server assigns a session (`Mcp-Session-Id`) when answering `initialize`; it is sent with every
//! later message, and the transport ends it with DELETE on close. After `notifications/initialized`
//! the transport opens the GET stream for server-initiated messages, reconnecting with backoff (and
//! `Last-Event-ID`) when it drops; a server answering 405 has none.
//!
//! On the stateless revision (`2026-07-28`) there is no session, requests carry `Mcp-Method` and
//! `Mcp-Name` headers, and a 4xx answer may carry a JSON-RPC error in its body.

use super::{McpTransport, SendOptions, TransportEvent, TransportEventSender, TransportEvents};
use crate::jsonrpc::{JsonRpcErrorObject, JsonRpcId, JsonRpcMessage, JsonRpcResponse, McpError};
use crate::stateless::standard_request_headers;
use crate::types::STATELESS_PROTOCOL_VERSION;
use async_trait::async_trait;
use futures::StreamExt;
use serde_json::Value;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio_util::sync::CancellationToken;

const MAX_ERROR_BODY_BYTES: usize = 64 * 1024;
const HTTP_IDLE: Duration = Duration::from_secs(60);
const MAX_RETRY_AFTER: Duration = Duration::from_secs(3600);
const MIN_STABLE_CONNECTION: Duration = Duration::from_secs(60);
const MAX_JITTER_BPS: u32 = 2500; // 25%

type ClockFn = Arc<dyn Fn() -> SystemTime + Send + Sync>;
type JitterBpsFn = Arc<dyn Fn() -> u32 + Send + Sync>;

fn default_clock() -> ClockFn {
    Arc::new(SystemTime::now)
}

/// 轻量非加密抖动生成器：返回 `[0, 2500]`（万分比，即 `[0, 25%]`）。
fn default_jitter_bps() -> JitterBpsFn {
    static COUNTER: AtomicU64 = AtomicU64::new(1);
    Arc::new(|| {
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        let mut x = seq.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(nanos)
            ^ u64::from(std::process::id());
        x ^= x >> 30;
        x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^= x >> 31;
        (x % (u64::from(MAX_JITTER_BPS) + 1)) as u32
    })
}

/// 逐位饱和解析非负整数，避免超长数字串溢出或丢失合法提示。
fn parse_saturating_u64(s: &str) -> Option<u64> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let mut acc = 0u64;
    for b in s.bytes() {
        acc = acc.saturating_mul(10).saturating_add(u64::from(b - b'0'));
    }
    Some(acc)
}

/// 解析 HTTP `Retry-After`（整数秒或 HTTP-date），过去时间取 0，封顶 1 小时。
fn parse_retry_after(raw: &str, now: SystemTime) -> Option<Duration> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(secs) = parse_saturating_u64(trimmed) {
        return Some(Duration::from_secs(secs).min(MAX_RETRY_AFTER));
    }
    let target = chrono::DateTime::parse_from_rfc2822(trimmed)
        .ok()
        .map(|dt| dt.with_timezone(&chrono::Utc))
        .or_else(|| {
            chrono::NaiveDateTime::parse_from_str(trimmed, "%A, %d-%b-%y %H:%M:%S GMT")
                .ok()
                .map(|dt| dt.and_utc())
        })
        .or_else(|| {
            chrono::NaiveDateTime::parse_from_str(trimmed, "%a %b %e %H:%M:%S %Y")
                .ok()
                .map(|dt| dt.and_utc())
        })?;
    let now_utc = chrono::DateTime::<chrono::Utc>::from(now);
    let delta = target.signed_duration_since(now_utc);
    if delta <= chrono::TimeDelta::zero() {
        return Some(Duration::ZERO);
    }
    let secs = u64::try_from(delta.num_seconds()).unwrap_or(u64::MAX);
    let nanos = u32::try_from(delta.subsec_nanos()).unwrap_or(0);
    Some(Duration::new(secs, nanos).min(MAX_RETRY_AFTER))
}

fn should_reset_backoff(elapsed: Duration, threshold: Duration) -> bool {
    elapsed >= threshold
}

struct HttpFailure {
    error: McpError,
    retry_after: Option<Duration>,
}

impl From<McpError> for HttpFailure {
    fn from(error: McpError) -> Self {
        Self {
            error,
            retry_after: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct StreamableHttpOptions {
    pub url: String,
    /// Sent with every request (resolved `headers` of the server's config, an `Authorization`).
    pub headers: Vec<(String, String)>,
    /// Open the server-to-client GET stream after initialization. Default: true.
    pub open_get_stream: bool,
    pub max_message_bytes: usize,
    pub reconnect_initial_delay: Duration,
    pub reconnect_max_delay: Duration,
    pub reconnect_max_retries: u32,
}

impl StreamableHttpOptions {
    pub fn new(url: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            headers: Vec::new(),
            open_get_stream: true,
            max_message_bytes: super::DEFAULT_MAX_MESSAGE_BYTES,
            reconnect_initial_delay: Duration::from_millis(1000),
            reconnect_max_delay: Duration::from_secs(30),
            reconnect_max_retries: 5,
        }
    }
}

/// One server-sent event.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SseEvent {
    pub event: Option<String>,
    pub data: String,
    pub id: Option<String>,
}

/// An incremental SSE parser (lines end with CRLF, LF or a lone CR).
#[derive(Debug, Default)]
pub struct SseParser {
    line: String,
    skip_lf: bool,
    event: Option<String>,
    id: Option<String>,
    data: Vec<String>,
    data_bytes: usize,
    event_bytes: usize,
    max_event_bytes: usize,
    /// The last `id` seen, also on events without data.
    pub last_id: Option<String>,
    /// The last valid `retry`, in milliseconds.
    pub retry_ms: Option<u64>,
}

impl SseParser {
    pub fn new(max_event_bytes: usize) -> Self {
        Self {
            max_event_bytes,
            ..Default::default()
        }
    }

    fn reconnect(&mut self) {
        *self = Self {
            last_id: self.last_id.take(),
            retry_ms: self.retry_ms,
            ..Self::new(self.max_event_bytes)
        };
    }

    pub fn feed(&mut self, text: &str) -> Result<Vec<SseEvent>, McpError> {
        let mut out = Vec::new();
        for ch in text.chars() {
            if self.skip_lf {
                self.skip_lf = false;
                if ch == '\n' {
                    continue;
                }
            }
            match ch {
                '\r' | '\n' => {
                    self.skip_lf = ch == '\r';
                    let line = std::mem::take(&mut self.line);
                    self.process(&line, &mut out)?;
                }
                c => {
                    if self.line.len().saturating_add(c.len_utf8())
                        > self.max_event_bytes.saturating_add(1024)
                    {
                        return Err(McpError::other("MCP SSE frame exceeds byte budget"));
                    }
                    self.line.push(c);
                }
            }
        }
        Ok(out)
    }

    fn process(&mut self, line: &str, out: &mut Vec<SseEvent>) -> Result<(), McpError> {
        if line.is_empty() {
            if !self.data.is_empty() {
                out.push(SseEvent {
                    event: self.event.take(),
                    data: self.data.join("\n"),
                    id: self.id.take(),
                });
            }
            self.event = None;
            self.id = None;
            self.data.clear();
            self.data_bytes = 0;
            self.event_bytes = 0;
            return Ok(());
        }
        if line.starts_with(':') {
            return Ok(());
        }
        self.event_bytes = self
            .event_bytes
            .saturating_add(line.len())
            .saturating_add(1);
        if self.event_bytes > self.max_event_bytes.saturating_add(1024) {
            return Err(McpError::other("MCP SSE frame exceeds byte budget"));
        }
        let (field, value) = match line.find(':') {
            Some(i) => (
                &line[..i],
                line[i + 1..].strip_prefix(' ').unwrap_or(&line[i + 1..]),
            ),
            None => (line, ""),
        };
        match field {
            "data" => {
                self.data_bytes += value.len() + usize::from(!self.data.is_empty());
                if self.data_bytes > self.max_event_bytes {
                    return Err(McpError::other(format!(
                        "MCP SSE event exceeds {} bytes",
                        self.max_event_bytes
                    )));
                }
                self.data.push(value.to_string());
            }
            "event" => self.event = Some(value.to_string()),
            "id" if !value.contains('\0') => {
                self.id = Some(value.to_string());
                self.last_id = Some(value.to_string());
            }
            "retry" if !value.is_empty() && value.bytes().all(|b| b.is_ascii_digit()) => {
                if let Some(ms) = parse_saturating_u64(value) {
                    self.retry_ms = Some(ms.min(MAX_RETRY_AFTER.as_millis() as u64));
                }
            }
            _ => {}
        }
        Ok(())
    }
}

/// The JSON-RPC error in an HTTP error body (servers on the stateless revision send them with 4xx).
pub fn json_rpc_error_in(body: &str) -> Option<JsonRpcErrorObject> {
    let v: Value = serde_json::from_str(body).ok()?;
    JsonRpcErrorObject::from_value(v.get("error")?)
}

fn describe_failure(status: u16, body: &str) -> String {
    let snippet: String = body.trim().chars().take(200).collect();
    if snippet.is_empty() {
        format!("MCP HTTP request failed with status {status}")
    } else {
        format!("MCP HTTP request failed with status {status}: {snippet}")
    }
}

fn content_type(resp: &reqwest::Response) -> Option<String> {
    resp.headers()
        .get(reqwest::header::CONTENT_TYPE)?
        .to_str()
        .ok()?
        .split(';')
        .next()
        .map(|s| s.trim().to_ascii_lowercase())
}

fn needs_auth(resp: &reqwest::Response) -> bool {
    match resp.status().as_u16() {
        401 => true,
        403 => resp
            .headers()
            .get(reqwest::header::WWW_AUTHENTICATE)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| v.contains("insufficient_scope")),
        _ => false,
    }
}

#[derive(Default)]
struct State {
    started: bool,
    closed: bool,
    session_id: Option<String>,
    protocol_version: Option<String>,
    stateless: bool,
}

struct Inner {
    options: StreamableHttpOptions,
    client: reqwest::Client,
    state: Mutex<State>,
    events: OnceLock<TransportEventSender>,
    /// Cancelled on close: ends the GET stream and response streams.
    shutdown: CancellationToken,
    reconnect_stable_reset: Duration,
    clock: ClockFn,
    jitter_bps: JitterBpsFn,
}

pub struct StreamableHttpTransport {
    inner: Arc<Inner>,
}

impl StreamableHttpTransport {
    pub fn new(options: StreamableHttpOptions) -> Self {
        Self::with_client(options, reqwest::Client::new())
    }

    pub fn with_client(options: StreamableHttpOptions, client: reqwest::Client) -> Self {
        Self {
            inner: Arc::new(Inner {
                options,
                client,
                state: Mutex::new(State::default()),
                events: OnceLock::new(),
                shutdown: CancellationToken::new(),
                reconnect_stable_reset: MIN_STABLE_CONNECTION,
                clock: default_clock(),
                jitter_bps: default_jitter_bps(),
            }),
        }
    }

    pub fn session_id(&self) -> Option<String> {
        self.inner.state.lock().unwrap().session_id.clone()
    }
}

impl Inner {
    async fn emit(
        &self,
        event: TransportEvent,
        cancel: &CancellationToken,
    ) -> Result<(), McpError> {
        self.events
            .get()
            .ok_or_else(McpError::closed)?
            .send(event, cancel)
            .await
    }

    fn request(
        &self,
        method: reqwest::Method,
        extra: &[(String, String)],
    ) -> reqwest::RequestBuilder {
        let mut req = self.client.request(method, &self.options.url);
        for (k, v) in self.options.headers.iter().chain(extra) {
            req = req.header(k, v);
        }
        let st = self.state.lock().unwrap();
        if let Some(sid) = &st.session_id {
            req = req.header("Mcp-Session-Id", sid);
        }
        if let Some(v) = &st.protocol_version {
            req = req.header("MCP-Protocol-Version", v);
        }
        req
    }

    fn capture_session(&self, resp: &reqwest::Response) {
        if let Some(sid) = resp
            .headers()
            .get("mcp-session-id")
            .and_then(|v| v.to_str().ok())
        {
            let mut st = self.state.lock().unwrap();
            if !st.stateless {
                st.session_id = Some(sid.to_string());
            }
        }
    }

    /// 普通响应体按块重新计时；长期空闲的 SSE 订阅只受显式取消控制。
    async fn wait_io<T>(
        &self,
        cancel: &CancellationToken,
        io: impl std::future::Future<Output = T>,
    ) -> Result<T, McpError> {
        tokio::select! {
            biased;
            _ = self.shutdown.cancelled() => Err(McpError::closed()),
            _ = cancel.cancelled() => Err(McpError::aborted()),
            r = tokio::time::timeout(HTTP_IDLE, io) => r.map_err(|_| McpError::Timeout(HTTP_IDLE.as_millis() as u64)),
        }
    }

    async fn read_text(
        &self,
        resp: reqwest::Response,
        max: usize,
        cancel: &CancellationToken,
    ) -> Result<String, McpError> {
        let mut stream = resp.bytes_stream();
        let mut out = Vec::new();
        while out.len() < max {
            let Some(chunk) = self.wait_io(cancel, stream.next()).await? else {
                break;
            };
            let chunk = chunk.map_err(|e| McpError::Network(e.to_string()))?;
            out.extend_from_slice(&chunk[..chunk.len().min(max - out.len())]);
        }
        Ok(String::from_utf8_lossy(&out).into_owned())
    }

    async fn check(
        &self,
        resp: reqwest::Response,
        cancel: &CancellationToken,
    ) -> Result<reqwest::Response, McpError> {
        self.check_with_retry_after(resp, cancel)
            .await
            .map_err(|f| f.error)
    }

    async fn check_with_retry_after(
        &self,
        resp: reqwest::Response,
        cancel: &CancellationToken,
    ) -> Result<reqwest::Response, HttpFailure> {
        if resp.status().is_success() {
            return Ok(resp);
        }
        let status = resp.status().as_u16();
        let auth = needs_auth(&resp);
        let www = resp
            .headers()
            .get(reqwest::header::WWW_AUTHENTICATE)
            .and_then(|v| v.to_str().ok())
            .map(str::to_string);
        let retry_after = resp
            .headers()
            .get(reqwest::header::RETRY_AFTER)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| parse_retry_after(v, (self.clock)()));
        // 错误体仅补充诊断；中断或超时不能覆盖已收到的状态、认证挑战和退避提示。
        let body = match self.read_text(resp, MAX_ERROR_BODY_BYTES, cancel).await {
            Ok(body) => body,
            Err(McpError::Network(_) | McpError::Timeout(_)) => String::new(),
            Err(err) => return Err(err.into()),
        };
        if auth {
            return Err(McpError::AuthRequired {
                www_authenticate: www,
                body,
            }
            .into());
        }
        if status == 404 && self.state.lock().unwrap().session_id.is_some() {
            return Err(McpError::SessionExpired { body }.into());
        }
        let error = McpError::Http {
            status,
            message: describe_failure(status, &body),
            body,
        };
        let retry_after = if error.is_transient() {
            retry_after
        } else {
            None
        };
        Err(HttpFailure { error, retry_after })
    }

    /// Read an SSE body, emitting each JSON-RPC message. Returns whether `response_to` was answered,
    /// and the parser's resumption state.
    async fn consume_sse(
        &self,
        resp: reqwest::Response,
        response_to: Option<&JsonRpcId>,
        cancel: &CancellationToken,
        parser: &mut SseParser,
    ) -> Result<bool, McpError> {
        parser.reconnect();
        let mut stream = resp.bytes_stream();
        let mut answered = false;
        let mut carry: Vec<u8> = Vec::new();
        loop {
            let chunk = tokio::select! {
                _ = cancel.cancelled() => return Ok(answered),
                _ = self.shutdown.cancelled() => return Ok(answered),
                c = stream.next() => c,
            };
            let Some(chunk) = chunk else {
                if !carry.is_empty() {
                    return Err(McpError::other("Incomplete UTF-8 in MCP SSE"));
                }
                return Ok(answered);
            };
            let chunk = chunk.map_err(|e| McpError::Network(e.to_string()))?;
            carry.extend_from_slice(&chunk);
            // Decode only complete UTF-8; keep a split character for the next chunk.
            let valid = match std::str::from_utf8(&carry) {
                Ok(_) => carry.len(),
                Err(e) if e.error_len().is_none() => e.valid_up_to(),
                Err(_) => return Err(McpError::other("Invalid UTF-8 in MCP SSE")),
            };
            let text = String::from_utf8_lossy(&carry[..valid]).into_owned();
            carry.drain(..valid);
            for event in parser.feed(&text)? {
                if event.event.as_deref().is_some_and(|e| e != "message") {
                    continue;
                }
                match JsonRpcMessage::parse(&event.data) {
                    Ok(m) => {
                        if let (JsonRpcMessage::Response(r), Some(id)) = (&m, response_to) {
                            if r.id.clone().normalize_own() == *id {
                                answered = true;
                            }
                        }
                        self.emit(TransportEvent::Message(m), cancel).await?;
                        if answered {
                            return Ok(true);
                        }
                    }
                    Err(e) => self.emit(TransportEvent::Error(e), cancel).await?,
                }
            }
        }
    }

    fn delay(
        &self,
        attempt: u32,
        sse_retry_ms: Option<u64>,
        http_retry_after: Option<Duration>,
    ) -> Duration {
        let base_ms = self
            .options
            .reconnect_initial_delay
            .as_millis()
            .min(u128::from(u64::MAX)) as u64;
        let factor = 1u64.checked_shl(attempt).unwrap_or(u64::MAX);
        let exp_ms = base_ms.saturating_mul(factor);
        let bps = u128::from((self.jitter_bps)().min(MAX_JITTER_BPS));
        let jitter_ms =
            (u128::from(exp_ms).saturating_mul(bps) / 10_000).min(u128::from(u64::MAX)) as u64;
        let local = Duration::from_millis(exp_ms.saturating_add(jitter_ms))
            .min(self.options.reconnect_max_delay);
        let sse_hint = sse_retry_ms
            .map(|ms| Duration::from_millis(ms).min(MAX_RETRY_AFTER))
            .unwrap_or(Duration::ZERO);
        let http_hint = http_retry_after
            .map(|d| d.min(MAX_RETRY_AFTER))
            .unwrap_or(Duration::ZERO);
        local.max(sse_hint).max(http_hint)
    }

    async fn sleep(&self, d: Duration, cancel: &CancellationToken) -> bool {
        tokio::select! {
            _ = cancel.cancelled() => false,
            _ = self.shutdown.cancelled() => false,
            _ = tokio::time::sleep(d) => true,
        }
    }

    /// Open a GET stream; `None` when the server answers 405 (no GET stream).
    async fn open_get(
        &self,
        last_event_id: Option<&str>,
        cancel: &CancellationToken,
    ) -> Result<Option<reqwest::Response>, HttpFailure> {
        let mut extra = vec![("Accept".to_string(), "text/event-stream".to_string())];
        if let Some(id) = last_event_id {
            extra.push(("Last-Event-ID".into(), id.into()));
        }
        let request = self.request(reqwest::Method::GET, &extra).send();
        let resp = self
            .wait_io(cancel, request)
            .await?
            .map_err(|e| McpError::Network(e.to_string()))?;
        if resp.status().as_u16() == 405 {
            return Ok(None);
        }
        let resp = self.check_with_retry_after(resp, cancel).await?;
        if content_type(&resp).as_deref() != Some("text/event-stream") {
            return Err(McpError::Http {
                status: resp.status().as_u16(),
                message: "Unsupported MCP GET response content type".into(),
                body: String::new(),
            }
            .into());
        }
        Ok(Some(resp))
    }

    /// Keep the server-to-client stream open, reconnecting with backoff when it drops.
    async fn run_get_stream(self: Arc<Self>) {
        let mut parser = SseParser::new(self.options.max_message_bytes);
        let mut attempt = 0u32;
        let never = CancellationToken::new();
        loop {
            let mut http_retry_after = None;
            match self.open_get(parser.last_id.as_deref(), &never).await {
                Ok(None) => return,
                Ok(Some(resp)) => {
                    let connected_at = tokio::time::Instant::now();
                    if let Err(e) = self.consume_sse(resp, None, &never, &mut parser).await {
                        let _ = self.emit(TransportEvent::Error(e), &never).await;
                    }
                    if should_reset_backoff(connected_at.elapsed(), self.reconnect_stable_reset) {
                        attempt = 0;
                    }
                }
                Err(failure) => {
                    let retry = failure.error.is_transient();
                    http_retry_after = failure.retry_after;
                    let _ = self
                        .emit(TransportEvent::Error(failure.error), &never)
                        .await;
                    if !retry {
                        return;
                    }
                }
            }
            if self.shutdown.is_cancelled() || attempt >= self.options.reconnect_max_retries {
                return;
            }
            if !self
                .sleep(
                    self.delay(attempt, parser.retry_ms, http_retry_after),
                    &never,
                )
                .await
            {
                return;
            }
            attempt = attempt.saturating_add(1);
        }
    }

    /// A response stream that drops before its response: resume it with GET and `Last-Event-ID`, when
    /// the server assigned event ids.
    async fn run_response_stream(
        self: Arc<Self>,
        resp: reqwest::Response,
        id: JsonRpcId,
        cancel: CancellationToken,
    ) {
        let mut parser = SseParser::new(self.options.max_message_bytes);
        let mut resp = Some(resp);
        let mut attempt = 0u32;
        let mut http_retry_after = None;
        loop {
            if let Some(r) = resp.take() {
                let connected_at = tokio::time::Instant::now();
                match self.consume_sse(r, Some(&id), &cancel, &mut parser).await {
                    Ok(true) => return,
                    Ok(false) => {}
                    Err(e) => {
                        let _ = self.emit(TransportEvent::Error(e), &cancel).await;
                    }
                }
                if should_reset_backoff(connected_at.elapsed(), self.reconnect_stable_reset) {
                    attempt = 0;
                }
            }
            if cancel.is_cancelled() || self.shutdown.is_cancelled() {
                return;
            }
            let Some(last) = parser.last_id.clone() else {
                let _ = self
                    .emit(
                        TransportEvent::Error(McpError::other(
                            "MCP response stream ended before the response",
                        )),
                        &cancel,
                    )
                    .await;
                return;
            };
            if attempt >= self.options.reconnect_max_retries
                || !self
                    .sleep(
                        self.delay(attempt, parser.retry_ms, http_retry_after.take()),
                        &cancel,
                    )
                    .await
            {
                return;
            }
            attempt = attempt.saturating_add(1);
            match self.open_get(Some(&last), &cancel).await {
                Ok(Some(r)) => resp = Some(r),
                Ok(None) => return,
                Err(failure) => {
                    let retry = failure.error.is_transient();
                    http_retry_after = failure.retry_after;
                    let _ = self
                        .emit(TransportEvent::Error(failure.error), &cancel)
                        .await;
                    if !retry {
                        return;
                    }
                }
            }
        }
    }
}

#[async_trait]
impl McpTransport for StreamableHttpTransport {
    async fn start(&self) -> Result<TransportEvents, McpError> {
        let mut st = self.inner.state.lock().unwrap();
        if st.started {
            return Err(McpError::other(
                "MCP Streamable HTTP transport already started",
            ));
        }
        if st.closed {
            return Err(McpError::closed());
        }
        st.started = true;
        let (tx, rx) = super::queue::channel_with_close(self.inner.shutdown.clone());
        self.inner.events.set(tx).map_err(|_| McpError::closed())?;
        Ok(rx)
    }

    async fn send(&self, message: JsonRpcMessage, options: SendOptions) -> Result<(), McpError> {
        let inner = &self.inner;
        let stateless = {
            let st = inner.state.lock().unwrap();
            if !st.started || st.closed || inner.shutdown.is_cancelled() {
                return Err(McpError::closed());
            }
            st.stateless
        };
        let is_request = matches!(message, JsonRpcMessage::Request(_));
        // On the stateless revision, aborting the request's response stream already cancelled it.
        if stateless && message.method() == Some("notifications/cancelled") {
            return Ok(());
        }
        let stateless_request = stateless && is_request;
        let mut extra = vec![
            (
                "Accept".to_string(),
                "application/json, text/event-stream".to_string(),
            ),
            ("Content-Type".to_string(), "application/json".to_string()),
        ];
        if let (true, JsonRpcMessage::Request(r)) = (stateless_request, &message) {
            extra.extend(options.headers.iter().cloned());
            extra.extend(standard_request_headers(&r.method, r.params.as_ref()));
        }
        let cancel = options.cancel.clone().unwrap_or_default();
        let fut = inner
            .request(reqwest::Method::POST, &extra)
            .body(message.to_json())
            .send();
        let resp = tokio::select! {
            biased;
            _ = cancel.cancelled() => return Err(McpError::aborted()),
            _ = inner.shutdown.cancelled() => return Err(McpError::closed()),
            r = fut => r.map_err(|e| McpError::Network(e.to_string()))?,
        };
        let status = resp.status().as_u16();
        if stateless_request && (400..500).contains(&status) && status != 401 {
            let body = inner.read_text(resp, MAX_ERROR_BODY_BYTES, &cancel).await?;
            let Some(error) = json_rpc_error_in(&body) else {
                return Err(McpError::Http {
                    status,
                    message: describe_failure(status, &body),
                    body,
                });
            };
            if let JsonRpcMessage::Request(r) = &message {
                inner
                    .emit(
                        TransportEvent::Message(JsonRpcMessage::Response(JsonRpcResponse {
                            id: r.id.clone(),
                            result: Err(error),
                        })),
                        &cancel,
                    )
                    .await?;
            }
            return Ok(());
        }
        let resp = inner.check(resp, &cancel).await?;
        inner.capture_session(&resp);

        let JsonRpcMessage::Request(request) = &message else {
            // Notifications and responses are acknowledged with 202 and carry no reply.
            drop(resp);
            // The server-to-client stream may only open once the session is initialized.
            if message.method() == Some("notifications/initialized")
                && inner.options.open_get_stream
            {
                tokio::spawn(inner.clone().run_get_stream());
            }
            return Ok(());
        };
        if status == 202 || status == 204 {
            return Err(McpError::Http {
                status,
                message: format!(
                    "MCP server accepted request {} without a response",
                    request.method
                ),
                body: String::new(),
            });
        }
        match content_type(&resp).as_deref() {
            Some("application/json") => {
                let text = inner
                    .read_text(
                        resp,
                        inner.options.max_message_bytes.saturating_add(1),
                        &cancel,
                    )
                    .await?;
                if text.len() > inner.options.max_message_bytes {
                    return Err(McpError::other(format!(
                        "MCP JSON response exceeds {} bytes",
                        inner.options.max_message_bytes
                    )));
                }
                let body: Value = serde_json::from_str(&text)
                    .map_err(|e| McpError::invalid(format!("Invalid MCP JSON response: {e}")))?;
                let items = match body {
                    Value::Array(items) => items,
                    other => vec![other],
                };
                for item in items {
                    inner
                        .emit(
                            match JsonRpcMessage::from_value(item) {
                                Ok(m) => TransportEvent::Message(m),
                                Err(e) => TransportEvent::Error(e),
                            },
                            &cancel,
                        )
                        .await?;
                }
                Ok(())
            }
            Some("text/event-stream") => {
                let id = request.id.clone().normalize_own();
                tokio::spawn(inner.clone().run_response_stream(resp, id, cancel));
                Ok(())
            }
            other => Err(McpError::Http {
                status,
                message: format!(
                    "Unsupported MCP response content type: {}",
                    other.unwrap_or("missing")
                ),
                body: String::new(),
            }),
        }
    }

    async fn close(&self) {
        let session = {
            let mut st = self.inner.state.lock().unwrap();
            if st.closed {
                return;
            }
            st.closed = true;
            st.started.then(|| st.session_id.clone()).flatten()
        };
        self.inner.shutdown.cancel();
        if session.is_some() {
            // Best effort: the session expires on the server anyway.
            let req = self.inner.request(reqwest::Method::DELETE, &[]);
            let _ = tokio::time::timeout(Duration::from_secs(2), req.send()).await;
        }
    }

    fn sends_headers(&self) -> bool {
        true
    }

    fn set_protocol_version(&self, version: &str) {
        let mut st = self.inner.state.lock().unwrap();
        st.protocol_version = Some(version.to_string());
        st.stateless = version == STATELESS_PROTOCOL_VERSION;
        // A server that answered `initialize` with the stateless revision may have started a session.
        if st.stateless {
            st.session_id = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    async fn mock_response(
        response: String,
    ) -> (
        Arc<StreamableHttpTransport>,
        tokio::sync::oneshot::Receiver<()>,
    ) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/mcp", listener.local_addr().unwrap());
        let (sent, ready) = tokio::sync::oneshot::channel();
        tokio::spawn(async move {
            let mut socket = listener.accept().await.unwrap().0;
            let mut data = [0; 4096];
            socket.read_exact(&mut data[..1]).await.unwrap();
            socket.write_all(response.as_bytes()).await.unwrap();
            let _ = sent.send(());
            while let Ok(1..) = socket.read(&mut data).await {}
        });
        (
            Arc::new(StreamableHttpTransport::new(StreamableHttpOptions::new(
                url,
            ))),
            ready,
        )
    }

    fn post(
        t: &StreamableHttpTransport,
        cancel: CancellationToken,
    ) -> impl std::future::Future<Output = Result<(), McpError>> + '_ {
        t.send(
            JsonRpcMessage::request(JsonRpcId::Num(1), "ping", None),
            SendOptions {
                cancel: Some(cancel),
                ..Default::default()
            },
        )
    }

    #[tokio::test]
    async fn batch_33_body_read_stops_on_cancel_or_close() {
        for (status, stateless, close) in [
            (200, false, false),
            (500, false, true),
            (400, true, false),
            (401, false, false),
        ] {
            let (t,sent)=mock_response(format!("HTTP/1.1 {status} Test\r\nContent-Type: application/json\r\nContent-Length: 200\r\n\r\n{{")).await;
            let _events = t.start().await.unwrap();
            if stateless {
                t.set_protocol_version(STATELESS_PROTOCOL_VERSION);
            }
            let cancel = CancellationToken::new();
            let send = post(&t, cancel.clone());
            tokio::pin!(send);
            tokio::select! { r=&mut send=>panic!("响应体未结束：{r:?}"), r=sent=>r.unwrap() }
            assert!(tokio::time::timeout(Duration::from_millis(60), &mut send)
                .await
                .is_err());
            if close {
                t.close().await;
            } else {
                cancel.cancel();
            }
            let r = tokio::time::timeout(Duration::from_millis(500), send)
                .await
                .unwrap();
            assert!(matches!(
                r,
                Err(McpError::Aborted(_) | McpError::ConnectionClosed(_))
            ));
        }
    }

    #[tokio::test]
    async fn batch_33_shutdown_interrupts_get_headers_and_error_body() {
        for response in ["", "HTTP/1.1 503 Test\r\nContent-Length: 200\r\n\r\nx"] {
            let (t, sent) = mock_response(response.to_owned()).await;
            let _events = t.start().await.unwrap();
            let get = tokio::spawn(t.inner.clone().run_get_stream());
            sent.await.unwrap();
            tokio::time::sleep(Duration::from_millis(40)).await;
            t.close().await;
            tokio::time::timeout(Duration::from_millis(500), get)
                .await
                .unwrap()
                .unwrap();
        }
    }

    #[tokio::test]
    async fn batch_33_http_queue_backpressures_and_preserves_response_or_closes() {
        for close in [false, true] {
            let progress = r#"{"jsonrpc":"2.0","method":"notifications/progress"},"#;
            let body = format!(
                r#"[{}{{"jsonrpc":"2.0","id":1,"result":true}}]"#,
                progress.repeat(512)
            );
            let (t,sent)=mock_response(format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",body.len())).await;
            let mut events = t.start().await.unwrap();
            let mut producer = tokio::spawn({
                let t = t.clone();
                async move { post(&t, CancellationToken::new()).await }
            });
            sent.await.unwrap();
            assert!(
                tokio::time::timeout(Duration::from_millis(200), &mut producer)
                    .await
                    .is_err()
            );
            if close {
                t.close().await;
                assert!(tokio::time::timeout(Duration::from_secs(1), producer)
                    .await
                    .unwrap()
                    .unwrap()
                    .is_err());
                continue;
            }
            tokio::time::timeout(Duration::from_secs(2), async {
                for _ in 0..512 {
                    assert!(matches!(
                        events.recv().await,
                        Some(TransportEvent::Message(JsonRpcMessage::Notification(_)))
                    ));
                }
                assert!(matches!(
                    events.recv().await,
                    Some(TransportEvent::Message(JsonRpcMessage::Response(_)))
                ));
            })
            .await
            .unwrap();
            producer.await.unwrap().unwrap();
            t.close().await;
        }
    }

    #[test]
    fn sse_parser_handles_fields_and_line_endings() {
        let mut p = SseParser::new(1024);
        let ev = p
            .feed("id: 1\r\nevent: message\r\ndata: {\"a\":\r\ndata: 1}\r\n\r\n: comment\n")
            .unwrap();
        assert_eq!(ev.len(), 1);
        assert_eq!(ev[0].data, "{\"a\":\n1}");
        assert_eq!(ev[0].id.as_deref(), Some("1"));
        let ev = p.feed("retry: 250\rid: 2\r\rdata: x").unwrap();
        assert!(ev.is_empty());
        assert_eq!(p.retry_ms, Some(250));
        assert_eq!(p.last_id.as_deref(), Some("2"));
        let ev = p.feed("\n\n").unwrap();
        assert_eq!(ev[0].data, "x");
        p.feed("id: 3\ndata: old\ndata: partial").unwrap();
        p.reconnect();
        assert_eq!(p.last_id.as_deref(), Some("3"));
        assert_eq!(p.feed("data: new\n\n").unwrap()[0].data, "new");
        assert!(p.feed(&"x".repeat(2049)).is_err());
        p.reconnect();
        p.feed("data: hello\r").unwrap();
        assert!(p.feed(&"\n: 心跳\r".repeat(300)).unwrap().is_empty());
        assert_eq!(p.feed("\ndata: world\n\n").unwrap()[0].data, "hello\nworld");
        assert!(p.feed(&format!(":{}", "中".repeat(700))).is_err());
        p.reconnect();
        assert!(p.feed(&"event: abc\n: ping\n".repeat(200)).is_err());
        let mut small = SseParser::new(4);
        assert!(small.feed("data: 12345\n").is_err());
    }

    #[test]
    fn finds_json_rpc_errors_in_bodies() {
        let e = json_rpc_error_in(
            r#"{"jsonrpc":"2.0","id":1,"error":{"code":-32001,"message":"bad"}}"#,
        )
        .unwrap();
        assert_eq!(e.code, -32001);
        assert!(json_rpc_error_in("oops").is_none());
    }

    fn test_transport(
        options: StreamableHttpOptions,
        stable_reset: Duration,
        clock: ClockFn,
        jitter_bps: JitterBpsFn,
    ) -> Arc<StreamableHttpTransport> {
        Arc::new(StreamableHttpTransport {
            inner: Arc::new(Inner {
                options,
                client: reqwest::Client::builder().no_proxy().build().unwrap(),
                state: Mutex::new(State::default()),
                events: OnceLock::new(),
                shutdown: CancellationToken::new(),
                reconnect_stable_reset: stable_reset,
                clock,
                jitter_bps,
            }),
        })
    }

    #[tokio::test]
    async fn review_truncated_error_body_preserves_status_and_retry_after() {
        for status in [429, 503, 401] {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("http://{}/mcp", listener.local_addr().unwrap());
            let server = tokio::spawn(async move {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut request = [0; 1024];
                assert!(socket.read(&mut request).await.unwrap() > 0);
                let response = format!("HTTP/1.1 {status} Error\r\nRetry-After: 120\r\nContent-Length: 16\r\nConnection: close\r\n\r\nshort");
                socket.write_all(response.as_bytes()).await.unwrap();
                socket.shutdown().await.unwrap();
            });
            let transport = test_transport(
                StreamableHttpOptions::new(url),
                MIN_STABLE_CONNECTION,
                default_clock(),
                Arc::new(|| 0),
            );
            let failure = transport
                .inner
                .open_get(None, &CancellationToken::new())
                .await
                .unwrap_err();
            server.await.unwrap();
            if status == 401 {
                assert!(matches!(failure.error, McpError::AuthRequired { .. }));
                assert_eq!(failure.retry_after, None);
            } else {
                assert_eq!(failure.retry_after, Some(Duration::from_secs(120)));
                assert!(
                    matches!(failure.error, McpError::Http { status: code, .. } if code == status)
                );
            }
        }
    }

    #[test]
    fn u03_parse_retry_after_and_sse_retry_bounds() {
        let now = SystemTime::from(
            chrono::DateTime::parse_from_rfc2822("Wed, 21 Oct 2015 07:28:00 GMT").unwrap(),
        );
        // 整数秒与极大值饱和封顶 1 小时
        assert_eq!(parse_retry_after("0", now), Some(Duration::ZERO));
        assert_eq!(
            parse_retry_after(" 120 ", now),
            Some(Duration::from_secs(120))
        );
        assert_eq!(parse_retry_after("7200", now), Some(MAX_RETRY_AFTER));
        assert_eq!(
            parse_retry_after("99999999999999999999999999999999999999", now),
            Some(MAX_RETRY_AFTER)
        );
        // HTTP-date：未来、过去、超 1 小时封顶、asctime/RFC850
        assert_eq!(
            parse_retry_after("Wed, 21 Oct 2015 07:30:00 GMT", now),
            Some(Duration::from_secs(120))
        );
        assert_eq!(
            parse_retry_after("Wed, 21 Oct 2015 07:27:00 GMT", now),
            Some(Duration::ZERO)
        );
        assert_eq!(
            parse_retry_after("Wed, 21 Oct 2015 10:28:00 GMT", now),
            Some(MAX_RETRY_AFTER)
        );
        assert_eq!(
            parse_retry_after("Wed Oct 21 07:29:00 2015", now),
            Some(Duration::from_secs(60))
        );
        // 非法值忽略
        for bad in ["", "   ", "-5", "abc", "12s", "not a date"] {
            assert_eq!(parse_retry_after(bad, now), None, "bad={bad}");
        }
        // SSE retry 超大数饱和封顶且非法值不覆盖上次合法值
        let mut p = SseParser::new(1024);
        p.feed("retry: 2500\nretry: nope\n").unwrap();
        assert_eq!(p.retry_ms, Some(2500));
        p.feed("retry: 99999999999999999999999999\n").unwrap();
        assert_eq!(p.retry_ms, Some(MAX_RETRY_AFTER.as_millis() as u64));
    }

    #[test]
    fn u03_delay_jitter_bounds_and_server_hint_priority() {
        let mut opts = StreamableHttpOptions::new("http://127.0.0.1/mcp");
        opts.reconnect_initial_delay = Duration::from_secs(1);
        opts.reconnect_max_delay = Duration::from_secs(30);

        let t0 = test_transport(
            opts.clone(),
            MIN_STABLE_CONNECTION,
            default_clock(),
            Arc::new(|| 0),
        );
        let t25 = test_transport(
            opts.clone(),
            MIN_STABLE_CONNECTION,
            default_clock(),
            Arc::new(|| MAX_JITTER_BPS),
        );
        // attempt 0 -> 1s..=1.25s, attempt 1 -> 2s..=2.5s, attempt 6 -> capped at 30s
        assert_eq!(t0.inner.delay(0, None, None), Duration::from_millis(1000));
        assert_eq!(t25.inner.delay(0, None, None), Duration::from_millis(1250));
        assert_eq!(t0.inner.delay(1, None, None), Duration::from_millis(2000));
        assert_eq!(t25.inner.delay(1, None, None), Duration::from_millis(2500));
        assert_eq!(t25.inner.delay(6, None, None), Duration::from_secs(30));
        assert_eq!(
            t25.inner.delay(u32::MAX, None, None),
            Duration::from_secs(30)
        );

        // 服务端要求 120 秒不能被本地 30 秒上限截短；三者取最大；封顶 1 小时
        assert_eq!(
            t25.inner.delay(0, None, Some(Duration::from_secs(120))),
            Duration::from_secs(120)
        );
        assert_eq!(
            t25.inner
                .delay(0, Some(90_000), Some(Duration::from_secs(120))),
            Duration::from_secs(120)
        );
        assert_eq!(
            t25.inner
                .delay(0, Some(150_000), Some(Duration::from_secs(120))),
            Duration::from_secs(150)
        );
        assert_eq!(
            t25.inner
                .delay(0, Some(9_000_000), Some(Duration::from_secs(9000))),
            MAX_RETRY_AFTER
        );
        // 默认随机抖动始终在 [0, 25%] 范围内
        let t_rand = StreamableHttpTransport::new(opts);
        for _ in 0..64 {
            let d = t_rand.inner.delay(0, None, None);
            assert!(d >= Duration::from_millis(1000) && d <= Duration::from_millis(1250));
        }
    }

    #[test]
    fn u03_stable_reset_boundary_59s_vs_60s() {
        assert!(!should_reset_backoff(
            Duration::from_secs(59),
            MIN_STABLE_CONNECTION
        ));
        assert!(!should_reset_backoff(
            Duration::from_millis(59_999),
            MIN_STABLE_CONNECTION
        ));
        assert!(should_reset_backoff(
            Duration::from_secs(60),
            MIN_STABLE_CONNECTION
        ));
    }

    #[tokio::test]
    async fn u03_get_stream_short_drops_exhaust_retries_and_stable_resets() {
        use std::sync::atomic::AtomicUsize;

        // 1) 短命连接连续断开：不能重置退避计数，恰好消耗 reconnect_max_retries 次重连后停止
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/mcp", listener.local_addr().unwrap());
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_srv = hits.clone();
        let srv = tokio::spawn(async move {
            while let Ok((mut sock, _)) = listener.accept().await {
                hits_srv.fetch_add(1, Ordering::SeqCst);
                let mut buf = [0u8; 1024];
                let _ = sock.read(&mut buf).await;
                let _ = sock
                    .write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n")
                    .await;
                let _ = sock.shutdown().await;
            }
        });
        let mut opts = StreamableHttpOptions::new(url);
        opts.reconnect_initial_delay = Duration::from_millis(5);
        opts.reconnect_max_delay = Duration::from_millis(20);
        opts.reconnect_max_retries = 2;
        let t = test_transport(
            opts,
            Duration::from_secs(60),
            default_clock(),
            Arc::new(|| 0),
        );
        let _events = t.start().await.unwrap();
        tokio::time::timeout(Duration::from_secs(2), t.inner.clone().run_get_stream())
            .await
            .unwrap();
        // 首次连接 + 2 次重连 = 3 次
        assert_eq!(hits.load(Ordering::SeqCst), 3);
        t.close().await;
        srv.abort();

        // 2) 稳定连接持续 >= stable_reset 后断开：重置计数，允许超过 reconnect_max_retries 次继续重连
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/mcp", listener.local_addr().unwrap());
        let hits2 = Arc::new(AtomicUsize::new(0));
        let hits2_srv = hits2.clone();
        let srv2 = tokio::spawn(async move {
            while let Ok((mut sock, _)) = listener.accept().await {
                let n = hits2_srv.fetch_add(1, Ordering::SeqCst) + 1;
                let mut buf = [0u8; 1024];
                let _ = sock.read(&mut buf).await;
                if n <= 3 {
                    let _ = sock
                        .write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n")
                        .await;
                    tokio::time::sleep(Duration::from_millis(60)).await;
                } else {
                    let _ = sock
                        .write_all(b"HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\n\r\n")
                        .await;
                }
                let _ = sock.shutdown().await;
            }
        });
        let mut opts2 = StreamableHttpOptions::new(url);
        opts2.reconnect_initial_delay = Duration::from_millis(5);
        opts2.reconnect_max_delay = Duration::from_millis(20);
        opts2.reconnect_max_retries = 1;
        let t2 = test_transport(
            opts2,
            Duration::from_millis(40),
            default_clock(),
            Arc::new(|| 0),
        );
        let _events2 = t2.start().await.unwrap();
        tokio::time::timeout(Duration::from_secs(2), t2.inner.clone().run_get_stream())
            .await
            .unwrap();
        assert_eq!(hits2.load(Ordering::SeqCst), 4);
        t2.close().await;
        srv2.abort();
    }

    #[tokio::test]
    async fn u03_retry_after_cancel_during_long_wait_and_response_stream_resume() {
        use std::sync::atomic::AtomicUsize;

        // 1) GET 收到 429 Retry-After: 3600 后，关闭运输应立刻中止等待且不再发请求
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/mcp", listener.local_addr().unwrap());
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_srv = hits.clone();
        let (first_done, wait_first) = tokio::sync::oneshot::channel();
        let first_done = Arc::new(Mutex::new(Some(first_done)));
        let srv = tokio::spawn(async move {
            while let Ok((mut sock, _)) = listener.accept().await {
                hits_srv.fetch_add(1, Ordering::SeqCst);
                let mut buf = [0u8; 1024];
                let _ = sock.read(&mut buf).await;
                let _ = sock
                    .write_all(
                        b"HTTP/1.1 429 Too Many Requests\r\nRetry-After: 3600\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    )
                    .await;
                let _ = sock.shutdown().await;
                if let Some(tx) = first_done.lock().unwrap().take() {
                    let _ = tx.send(());
                }
            }
        });
        let mut opts = StreamableHttpOptions::new(url);
        opts.reconnect_initial_delay = Duration::from_millis(5);
        opts.reconnect_max_retries = 3;
        let t = test_transport(opts, MIN_STABLE_CONNECTION, default_clock(), Arc::new(|| 0));
        let _events = t.start().await.unwrap();
        let task = tokio::spawn(t.inner.clone().run_get_stream());
        wait_first.await.unwrap();
        tokio::time::sleep(Duration::from_millis(30)).await;
        // 正在长退避中，不能发第二次请求
        assert_eq!(hits.load(Ordering::SeqCst), 1);
        t.close().await;
        tokio::time::timeout(Duration::from_millis(500), task)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(hits.load(Ordering::SeqCst), 1);
        srv.abort();

        // 2) 响应流中断后经 GET + Last-Event-ID 续接，遇 503 Retry-After 正确退避且不重放 POST
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/mcp", listener.local_addr().unwrap());
        let methods = Arc::new(Mutex::new(Vec::<String>::new()));
        let methods_srv = methods.clone();
        let srv2 = tokio::spawn(async move {
            let mut get_count = 0usize;
            while let Ok((mut sock, _)) = listener.accept().await {
                let mut buf = [0u8; 2048];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]).into_owned();
                let line = req.lines().next().unwrap_or("").to_string();
                methods_srv.lock().unwrap().push(line.clone());
                if line.starts_with("POST ") {
                    let body = "id: ev-1\nretry: 5\ndata: {\"jsonrpc\":\"2.0\",\"method\":\"notifications/progress\"}\n\n";
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n{body}"
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                } else {
                    get_count += 1;
                    assert!(
                        req.contains("Last-Event-ID: ev-1") || req.contains("last-event-id: ev-1")
                    );
                    if get_count == 1 {
                        let _ = sock
                            .write_all(
                                b"HTTP/1.1 503 Service Unavailable\r\nRetry-After: 0\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                            )
                            .await;
                    } else {
                        let body = "id: ev-2\ndata: {\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{\"ok\":true}}\n\n";
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n{body}"
                        );
                        let _ = sock.write_all(resp.as_bytes()).await;
                    }
                }
                let _ = sock.shutdown().await;
            }
        });
        let mut opts2 = StreamableHttpOptions::new(url);
        opts2.open_get_stream = false;
        opts2.reconnect_initial_delay = Duration::from_millis(5);
        opts2.reconnect_max_retries = 3;
        let t2 = test_transport(
            opts2,
            MIN_STABLE_CONNECTION,
            default_clock(),
            Arc::new(|| 0),
        );
        let mut events = t2.start().await.unwrap();
        post(&t2, CancellationToken::new()).await.unwrap();
        let got_response = tokio::time::timeout(Duration::from_secs(2), async {
            while let Some(ev) = events.recv().await {
                if let TransportEvent::Message(JsonRpcMessage::Response(r)) = ev {
                    return r;
                }
            }
            panic!("missing resumed response");
        })
        .await
        .unwrap();
        assert_eq!(got_response.result, Ok(serde_json::json!({"ok": true})));
        let seen = methods.lock().unwrap().clone();
        assert_eq!(seen.iter().filter(|l| l.starts_with("POST ")).count(), 1);
        assert_eq!(seen.iter().filter(|l| l.starts_with("GET ")).count(), 2);
        t2.close().await;
        srv2.abort();

        // 3) 响应流续接遇 401/403（即使带 Retry-After）也属于非重试错误，立刻停止不重试
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/mcp", listener.local_addr().unwrap());
        let get_hits = Arc::new(AtomicUsize::new(0));
        let get_hits_srv = get_hits.clone();
        let srv3 = tokio::spawn(async move {
            while let Ok((mut sock, _)) = listener.accept().await {
                let mut buf = [0u8; 2048];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]).into_owned();
                if req.starts_with("POST ") {
                    let body = "id: ev-1\ndata: {\"jsonrpc\":\"2.0\",\"method\":\"notifications/progress\"}\n\n";
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n{body}"
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                } else {
                    get_hits_srv.fetch_add(1, Ordering::SeqCst);
                    let _ = sock
                        .write_all(
                            b"HTTP/1.1 401 Unauthorized\r\nRetry-After: 0\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                        )
                        .await;
                }
                let _ = sock.shutdown().await;
            }
        });
        let mut opts3 = StreamableHttpOptions::new(url);
        opts3.open_get_stream = false;
        opts3.reconnect_initial_delay = Duration::from_millis(5);
        opts3.reconnect_max_retries = 3;
        let t3 = test_transport(
            opts3,
            MIN_STABLE_CONNECTION,
            default_clock(),
            Arc::new(|| 0),
        );
        let mut events3 = t3.start().await.unwrap();
        post(&t3, CancellationToken::new()).await.unwrap();
        tokio::time::timeout(Duration::from_secs(2), async {
            while let Some(ev) = events3.recv().await {
                if let TransportEvent::Error(McpError::AuthRequired { .. }) = ev {
                    return;
                }
            }
            panic!("expected AuthRequired");
        })
        .await
        .unwrap();
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(get_hits.load(Ordering::SeqCst), 1);
        t3.close().await;
        srv3.abort();
    }
}
