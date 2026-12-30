//! Minimal HTTP/1.1 server for adapter tests: replays a canned response and records requests.

use serde_json::Value;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

#[derive(Debug, Clone)]
pub struct Recorded {
    pub method: String,
    pub path: String,
    /// Header names lower-cased.
    pub headers: HashMap<String, String>,
    pub body: Value,
    pub raw_body: String,
    #[allow(dead_code)]
    pub raw_bytes: Vec<u8>,
}

#[derive(Clone)]
pub struct Canned {
    pub status: u16,
    pub content_type: String,
    pub body: Vec<u8>,
    /// Keep the connection open after the body (to test cancellation).
    pub hang: bool,
}

impl Canned {
    pub fn sse(body: impl Into<String>) -> Self {
        Canned {
            status: 200,
            content_type: "text/event-stream".into(),
            body: body.into().into_bytes(),
            hang: false,
        }
    }
    pub fn json(status: u16, body: impl Into<String>) -> Self {
        Canned {
            status,
            content_type: "application/json".into(),
            body: body.into().into_bytes(),
            hang: false,
        }
    }
    pub fn bytes(status: u16, content_type: &str, body: Vec<u8>) -> Self {
        Self {
            status,
            content_type: content_type.into(),
            body,
            hang: false,
        }
    }
    pub fn hanging(mut self) -> Self {
        self.hang = true;
        self
    }
}

pub struct TestServer {
    pub base_url: String,
    pub requests: Arc<Mutex<Vec<Recorded>>>,
    pub disconnected: Arc<tokio::sync::Notify>,
}

impl TestServer {
    pub fn last(&self) -> Recorded {
        self.requests
            .lock()
            .unwrap()
            .last()
            .cloned()
            .expect("no request recorded")
    }
}

/// Start a server answering every connection with `canned`.
pub async fn serve(canned: Canned) -> TestServer {
    serve_fn(move |_| canned.clone()).await
}

pub async fn serve_fn(f: impl Fn(&Recorded) -> Canned + Send + Sync + 'static) -> TestServer {
    let f = Arc::new(f);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let requests: Arc<Mutex<Vec<Recorded>>> = Default::default();
    let reqs = requests.clone();
    let disconnected = Arc::new(tokio::sync::Notify::new());
    let closed = disconnected.clone();
    tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else {
                return;
            };
            let f = f.clone();
            let reqs = reqs.clone();
            let closed = closed.clone();
            tokio::spawn(async move {
                let mut buf = Vec::new();
                let mut tmp = [0u8; 8192];
                // Read headers.
                let header_end = loop {
                    let n = match sock.read(&mut tmp).await {
                        Ok(0) | Err(_) => return,
                        Ok(n) => n,
                    };
                    buf.extend_from_slice(&tmp[..n]);
                    if let Some(p) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        break p + 4;
                    }
                };
                let head = String::from_utf8_lossy(&buf[..header_end]).to_string();
                let mut lines = head.split("\r\n");
                let request_line = lines.next().unwrap_or_default().to_string();
                let mut parts = request_line.split(' ');
                let method = parts.next().unwrap_or_default().to_string();
                let path = parts.next().unwrap_or_default().to_string();
                let mut headers = HashMap::new();
                for l in lines {
                    if let Some((k, v)) = l.split_once(':') {
                        headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
                    }
                }
                let len: usize = headers
                    .get("content-length")
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(0);
                while buf.len() < header_end + len {
                    let n = match sock.read(&mut tmp).await {
                        Ok(0) | Err(_) => break,
                        Ok(n) => n,
                    };
                    buf.extend_from_slice(&tmp[..n]);
                }
                let body_bytes = &buf[header_end..(header_end + len).min(buf.len())];
                let body = serde_json::from_slice(body_bytes).unwrap_or(Value::Null);
                let recorded = Recorded {
                    method,
                    path,
                    headers,
                    body,
                    raw_body: String::from_utf8_lossy(body_bytes).into_owned(),
                    raw_bytes: body_bytes.to_vec(),
                };
                let canned = f(&recorded);
                reqs.lock().unwrap().push(recorded);

                let reason = match canned.status {
                    200 => "OK",
                    400 => "Bad Request",
                    401 => "Unauthorized",
                    429 => "Too Many Requests",
                    _ => "Status",
                };
                let head = format!(
                    "HTTP/1.1 {} {}\r\ncontent-type: {}\r\nconnection: close\r\n\r\n",
                    canned.status, reason, canned.content_type
                );
                let _ = sock.write_all(head.as_bytes()).await;
                let _ = sock.write_all(&canned.body).await;
                let _ = sock.flush().await;
                if canned.hang {
                    let mut buf = [0; 1];
                    if matches!(
                        tokio::time::timeout(
                            std::time::Duration::from_secs(30),
                            sock.read(&mut buf)
                        )
                        .await,
                        Ok(Ok(0) | Err(_))
                    ) {
                        closed.notify_one();
                    }
                }
                let _ = sock.shutdown().await;
            });
        }
    });
    TestServer {
        base_url: format!("http://{addr}"),
        requests,
        disconnected,
    }
}

/// Build an SSE body from `(event, data)` pairs (`event` may be empty for data-only events).
pub fn sse_body(events: &[(&str, Value)]) -> String {
    let mut out = String::new();
    for (ev, data) in events {
        if !ev.is_empty() {
            out.push_str(&format!("event: {ev}\n"));
        }
        out.push_str(&format!(
            "data: {}\n\n",
            serde_json::to_string(data).unwrap()
        ));
    }
    out
}

/// Collect every event type name of a stream plus the final message.
pub async fn collect(
    mut s: crate::stream::AssistantStream,
) -> (Vec<&'static str>, crate::types::AssistantMessage) {
    let mut types = vec![];
    let mut last = None;
    while let Some(ev) = s.next().await {
        types.push(ev.type_name());
        last = Some(ev.message().clone());
    }
    (types, last.expect("no events"))
}
