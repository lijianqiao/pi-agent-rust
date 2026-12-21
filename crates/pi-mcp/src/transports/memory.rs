//! An in-memory transport for client tests: the test plays the server.

use super::{McpTransport, SendOptions, TransportEvent, TransportEventSender, TransportEvents};
use crate::jsonrpc::{JsonRpcMessage, McpError};
use async_trait::async_trait;
use std::sync::Mutex;
use tokio::sync::mpsc;

/// The client side of an in-memory connection.
pub struct InMemoryTransport {
    to_server: mpsc::UnboundedSender<JsonRpcMessage>,
    to_client: Mutex<Option<TransportEventSender>>,
    pending_events: Mutex<Option<TransportEvents>>,
}

/// The server side: receives what the client sends, and sends messages to the client.
pub struct InMemoryServer {
    pub from_client: mpsc::UnboundedReceiver<JsonRpcMessage>,
    to_client: TransportEventSender,
}

impl InMemoryServer {
    pub fn send(&self, message: JsonRpcMessage) {
        let _ = self.to_client.send(TransportEvent::Message(message));
    }

    /// End the connection from the server's side.
    pub fn close(&self) {
        let _ = self.to_client.send(TransportEvent::Closed);
    }

    pub async fn recv(&mut self) -> Option<JsonRpcMessage> {
        self.from_client.recv().await
    }
}

/// A connected client transport and server end.
pub fn in_memory_pair() -> (InMemoryTransport, InMemoryServer) {
    let (to_server, from_client) = mpsc::unbounded_channel();
    let (to_client, events) = mpsc::unbounded_channel();
    (
        InMemoryTransport {
            to_server,
            to_client: Mutex::new(Some(to_client.clone())),
            pending_events: Mutex::new(Some(events)),
        },
        InMemoryServer {
            from_client,
            to_client,
        },
    )
}

#[async_trait]
impl McpTransport for InMemoryTransport {
    async fn start(&self) -> Result<TransportEvents, McpError> {
        self.pending_events
            .lock()
            .unwrap()
            .take()
            .ok_or_else(|| McpError::other("transport already started"))
    }

    async fn send(&self, message: JsonRpcMessage, _options: SendOptions) -> Result<(), McpError> {
        if self.to_client.lock().unwrap().is_none() {
            return Err(McpError::closed());
        }
        self.to_server
            .send(message)
            .map_err(|_| McpError::ConnectionClosed("In-memory MCP peer is not connected".into()))
    }

    async fn close(&self) {
        if let Some(tx) = self.to_client.lock().unwrap().take() {
            let _ = tx.send(TransportEvent::Closed);
        }
    }
}
