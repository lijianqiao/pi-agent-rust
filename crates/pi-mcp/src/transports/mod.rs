//! MCP transports. A transport owns framing and I/O: it delivers single JSON-RPC messages to the
//! client as [`TransportEvent`]s; the client owns request correlation, initialization, timeouts,
//! cancellation, and server requests.

pub mod http;
pub mod memory;
pub mod stdio;

use crate::jsonrpc::{JsonRpcMessage, McpError};
use async_trait::async_trait;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

/// Default upper bound of one message.
pub const DEFAULT_MAX_MESSAGE_BYTES: usize = 16 * 1024 * 1024;

/// What a transport reports to its client.
#[derive(Debug, Clone)]
pub enum TransportEvent {
    Message(JsonRpcMessage),
    /// A failure that does not end the connection (an unparsable line, a dropped stream).
    Error(McpError),
    /// The connection ended. Sent at most once, last.
    Closed,
}

pub type TransportEvents = mpsc::UnboundedReceiver<TransportEvent>;
pub type TransportEventSender = mpsc::UnboundedSender<TransportEvent>;

/// Options for one message.
#[derive(Debug, Clone, Default)]
pub struct SendOptions {
    /// Cancelled once the sender no longer waits for a reply (the request was cancelled, timed out,
    /// answered, or the client closed). A transport must not dispatch the message after that.
    pub cancel: Option<CancellationToken>,
    /// HTTP headers for this message (`Mcp-Param-*` of MCP 2026-07-28), for transports that send headers.
    pub headers: Vec<(String, String)>,
}

#[async_trait]
pub trait McpTransport: Send + Sync {
    /// Open the connection. Returns the channel of everything the transport receives.
    async fn start(&self) -> Result<TransportEvents, McpError>;

    /// Send one message. For HTTP, a request's answer arrives through the events.
    async fn send(&self, message: JsonRpcMessage, options: SendOptions) -> Result<(), McpError>;

    /// Close the connection. Idempotent; emits [`TransportEvent::Closed`].
    async fn close(&self);

    /// Whether messages are HTTP requests, which carry [`SendOptions::headers`].
    fn sends_headers(&self) -> bool {
        false
    }

    /// The negotiated protocol version, for transports that send it with every message.
    fn set_protocol_version(&self, _version: &str) {}

    /// The last part of a local server's stderr, for diagnostics.
    fn stderr_tail(&self) -> Option<String> {
        None
    }
}
