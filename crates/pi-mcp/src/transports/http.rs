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
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;
use tokio_util::sync::CancellationToken;

const MAX_ERROR_BODY_BYTES: usize = 64 * 1024;
const HTTP_IDLE: Duration = Duration::from_secs(60);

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
                self.retry_ms = value.parse().ok();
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
        let body = self.read_text(resp, MAX_ERROR_BODY_BYTES, cancel).await?;
        if auth {
            return Err(McpError::AuthRequired {
                www_authenticate: www,
                body,
            });
        }
        if status == 404 && self.state.lock().unwrap().session_id.is_some() {
            return Err(McpError::SessionExpired { body });
        }
        Err(McpError::Http {
            status,
            message: describe_failure(status, &body),
            body,
        })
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

    fn delay(&self, attempt: u32, server_ms: Option<u64>) -> Duration {
        if let Some(ms) = server_ms {
            return Duration::from_millis(ms).min(self.options.reconnect_max_delay);
        }
        let base = self.options.reconnect_initial_delay.as_millis() as u64;
        Duration::from_millis(base.saturating_mul(1u64 << attempt.min(16)))
            .min(self.options.reconnect_max_delay)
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
    ) -> Result<Option<reqwest::Response>, McpError> {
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
        let resp = self.check(resp, cancel).await?;
        if content_type(&resp).as_deref() != Some("text/event-stream") {
            return Err(McpError::Http {
                status: resp.status().as_u16(),
                message: "Unsupported MCP GET response content type".into(),
                body: String::new(),
            });
        }
        Ok(Some(resp))
    }

    /// Keep the server-to-client stream open, reconnecting with backoff when it drops.
    async fn run_get_stream(self: Arc<Self>) {
        let mut parser = SseParser::new(self.options.max_message_bytes);
        let mut attempt = 0;
        let never = CancellationToken::new();
        loop {
            match self.open_get(parser.last_id.as_deref(), &never).await {
                Ok(None) => return,
                Ok(Some(resp)) => {
                    attempt = 0;
                    if let Err(e) = self.consume_sse(resp, None, &never, &mut parser).await {
                        let _ = self.emit(TransportEvent::Error(e), &never).await;
                    }
                }
                Err(e) => {
                    let retry = e.is_transient();
                    let _ = self.emit(TransportEvent::Error(e), &never).await;
                    if !retry {
                        return;
                    }
                }
            }
            if self.shutdown.is_cancelled() || attempt >= self.options.reconnect_max_retries {
                return;
            }
            if !self
                .sleep(self.delay(attempt, parser.retry_ms), &never)
                .await
            {
                return;
            }
            attempt += 1;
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
        let mut attempt = 0;
        loop {
            if let Some(r) = resp.take() {
                match self.consume_sse(r, Some(&id), &cancel, &mut parser).await {
                    Ok(true) => return,
                    Ok(false) => {}
                    Err(e) => {
                        let _ = self.emit(TransportEvent::Error(e), &cancel).await;
                    }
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
                    .sleep(self.delay(attempt, parser.retry_ms), &cancel)
                    .await
            {
                return;
            }
            attempt += 1;
            match self.open_get(Some(&last), &cancel).await {
                Ok(Some(r)) => resp = Some(r),
                Ok(None) => return,
                Err(e) => {
                    let _ = self.emit(TransportEvent::Error(e), &cancel).await;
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
}
