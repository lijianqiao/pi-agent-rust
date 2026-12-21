//! The stdio transport: the server is a child process; messages are newline-delimited JSON on its
//! stdin/stdout, and stderr is kept as a bounded tail for diagnostics (port of `transports/stdio.ts`
//! and `lines.ts`).
//!
//! Shutdown follows the spec: close stdin, give the server a moment to exit, then SIGTERM, then
//! SIGKILL. On Unix the server runs in its own process group, so wrappers like `npx` or `uvx` do not
//! leave the real server behind.

use super::{
    McpTransport, SendOptions, TransportEvent, TransportEventSender, TransportEvents,
    DEFAULT_MAX_MESSAGE_BYTES,
};
use crate::jsonrpc::{JsonRpcMessage, McpError};
use async_trait::async_trait;
use std::collections::HashMap;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::mpsc;

const DEFAULT_MAX_STDERR_BYTES: usize = 64 * 1024;
const DEFAULT_CLOSE_TIMEOUT: Duration = Duration::from_secs(2);
/// How long a server gets to exit on its own after stdin closes, before it is sent SIGTERM.
const STDIN_CLOSE_GRACE: Duration = Duration::from_millis(500);

#[derive(Debug, Clone, Default)]
pub struct StdioTransportOptions {
    pub command: String,
    pub args: Vec<String>,
    pub cwd: Option<PathBuf>,
    pub env: HashMap<String, String>,
    /// Start from an empty environment instead of the host's. Default: inherit.
    pub clear_env: bool,
    pub max_message_bytes: Option<usize>,
    pub max_stderr_bytes: Option<usize>,
    pub close_timeout: Option<Duration>,
}

/// Splits stdout into messages: complete lines are parsed, an oversized line is reported and dropped.
pub struct LineReader {
    pending: Vec<u8>,
    max: usize,
    /// Set while an oversized message is being skipped up to its newline.
    skipping: bool,
}

impl LineReader {
    pub fn new(max_message_bytes: usize) -> Self {
        Self {
            pending: Vec::new(),
            max: max_message_bytes,
            skipping: false,
        }
    }

    /// Takes the next bytes and returns every complete message, or the error parsing it.
    pub fn read(&mut self, chunk: &[u8]) -> Vec<Result<JsonRpcMessage, McpError>> {
        let mut out = Vec::new();
        let mut rest = chunk;
        while let Some(pos) = rest.iter().position(|b| *b == b'\n') {
            let (line, tail) = rest.split_at(pos);
            rest = &tail[1..];
            if self.skipping {
                self.skipping = false;
                self.pending.clear();
                continue;
            }
            self.pending.extend_from_slice(line);
            let bytes = std::mem::take(&mut self.pending);
            if bytes.len() > self.max {
                out.push(Err(self.too_large()));
                continue;
            }
            let text = String::from_utf8_lossy(&bytes);
            let text = text.trim_end_matches('\r');
            if text.trim().is_empty() {
                continue;
            }
            out.push(JsonRpcMessage::parse(text));
        }
        if !self.skipping {
            self.pending.extend_from_slice(rest);
            if self.pending.len() > self.max {
                self.pending.clear();
                self.skipping = true;
                out.push(Err(self.too_large()));
            }
        }
        out
    }

    /// End of stdout: a message without its newline is an error.
    pub fn end(&mut self) -> Option<McpError> {
        let incomplete =
            !self.skipping && !String::from_utf8_lossy(&self.pending).trim().is_empty();
        self.pending.clear();
        incomplete
            .then(|| McpError::other("MCP stdio server closed with an incomplete JSON-RPC message"))
    }

    fn too_large(&self) -> McpError {
        McpError::other(format!("MCP stdio message exceeds {} bytes", self.max))
    }
}

struct Running {
    child: Arc<tokio::sync::Mutex<Option<Child>>>,
    stdin: Arc<tokio::sync::Mutex<Option<ChildStdin>>>,
    pid: Option<u32>,
    /// Resolves when stdout is done (the server exited or closed it).
    exited: tokio::sync::watch::Receiver<bool>,
}

pub struct StdioTransport {
    pub options: StdioTransportOptions,
    running: Mutex<Option<Running>>,
    events: Mutex<Option<TransportEventSender>>,
    stderr: Arc<Mutex<Vec<u8>>>,
    started: Mutex<bool>,
    closed: Mutex<bool>,
}

impl StdioTransport {
    pub fn new(options: StdioTransportOptions) -> Self {
        Self {
            options,
            running: Mutex::new(None),
            events: Mutex::new(None),
            stderr: Arc::new(Mutex::new(Vec::new())),
            started: Mutex::new(false),
            closed: Mutex::new(false),
        }
    }

    pub fn pid(&self) -> Option<u32> {
        self.running.lock().unwrap().as_ref().and_then(|r| r.pid)
    }

    fn emit(&self, event: TransportEvent) {
        if let Some(tx) = self.events.lock().unwrap().as_ref() {
            let _ = tx.send(event);
        }
    }
}

#[cfg(unix)]
fn signal_group(pid: Option<u32>, signal: i32) {
    if let Some(pid) = pid {
        // Negative pid: the whole process group the server leads.
        unsafe {
            if libc::kill(-(pid as i32), signal) != 0 {
                libc::kill(pid as i32, signal);
            }
        }
    }
}

#[async_trait]
impl McpTransport for StdioTransport {
    async fn start(&self) -> Result<TransportEvents, McpError> {
        {
            let mut started = self.started.lock().unwrap();
            if *started {
                return Err(McpError::other("MCP stdio transport already started"));
            }
            if *self.closed.lock().unwrap() {
                return Err(McpError::closed());
            }
            *started = true;
        }
        let o = &self.options;
        let mut cmd = Command::new(&o.command);
        // stdio 服务通过管道通信，不共享调用方的交互控制台。
        #[cfg(windows)]
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        cmd.args(&o.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        if o.clear_env {
            cmd.env_clear();
        }
        cmd.envs(&o.env);
        if let Some(cwd) = &o.cwd {
            cmd.current_dir(cwd);
        }
        #[cfg(unix)]
        cmd.process_group(0);
        let mut child = cmd.spawn().map_err(|e| {
            McpError::Io(format!("Failed to start MCP server `{}`: {e}", o.command))
        })?;
        let pid = child.id();
        let stdin = child.stdin.take();
        let mut stdout = child.stdout.take().expect("piped stdout");
        let mut stderr = child.stderr.take().expect("piped stderr");

        let (tx, rx) = mpsc::unbounded_channel();
        *self.events.lock().unwrap() = Some(tx.clone());

        // stderr: a bounded tail.
        let tail = self.stderr.clone();
        let max_stderr = o.max_stderr_bytes.unwrap_or(DEFAULT_MAX_STDERR_BYTES);
        tokio::spawn(async move {
            let mut buf = [0u8; 4096];
            while let Ok(n) = stderr.read(&mut buf).await {
                if n == 0 {
                    break;
                }
                let mut t = tail.lock().unwrap();
                t.extend_from_slice(&buf[..n]);
                if t.len() > max_stderr {
                    let cut = t.len() - max_stderr;
                    t.drain(..cut);
                }
            }
        });

        // stdout: messages, then Closed once the server is gone.
        let (exit_tx, exit_rx) = tokio::sync::watch::channel(false);
        let max = o.max_message_bytes.unwrap_or(DEFAULT_MAX_MESSAGE_BYTES);
        let child = Arc::new(tokio::sync::Mutex::new(Some(child)));
        let child_for_reader = child.clone();
        tokio::spawn(async move {
            let mut reader = LineReader::new(max);
            let mut buf = vec![0u8; 64 * 1024];
            loop {
                match stdout.read(&mut buf).await {
                    Ok(0) | Err(_) => break,
                    Ok(n) => {
                        for item in reader.read(&buf[..n]) {
                            let _ = tx.send(match item {
                                Ok(m) => TransportEvent::Message(m),
                                Err(e) => TransportEvent::Error(e),
                            });
                        }
                    }
                }
            }
            if let Some(e) = reader.end() {
                let _ = tx.send(TransportEvent::Error(e));
            }
            if let Some(mut c) = child_for_reader.lock().await.take() {
                let _ = c.wait().await;
            }
            let _ = exit_tx.send(true);
            let _ = tx.send(TransportEvent::Closed);
        });

        *self.running.lock().unwrap() = Some(Running {
            child,
            stdin: Arc::new(tokio::sync::Mutex::new(stdin)),
            pid,
            exited: exit_rx,
        });
        Ok(rx)
    }

    async fn send(&self, message: JsonRpcMessage, _options: SendOptions) -> Result<(), McpError> {
        if *self.closed.lock().unwrap() {
            return Err(McpError::closed());
        }
        let stdin = match self.running.lock().unwrap().as_ref() {
            Some(r) => r.stdin.clone(),
            None => return Err(McpError::closed()),
        };
        let mut guard = stdin.lock().await;
        let Some(stdin) = guard.as_mut() else {
            return Err(McpError::closed());
        };
        let mut line = message.to_json();
        line.push('\n');
        // A write to a server that is gone (EPIPE) means the connection is lost.
        stdin
            .write_all(line.as_bytes())
            .await
            .map_err(|_| McpError::closed())?;
        stdin.flush().await.map_err(|_| McpError::closed())
    }

    async fn close(&self) {
        {
            let mut closed = self.closed.lock().unwrap();
            if *closed {
                return;
            }
            *closed = true;
        }
        let running = self.running.lock().unwrap().take();
        let Some(running) = running else {
            self.emit(TransportEvent::Closed);
            return;
        };
        // 1. Close stdin and let the server exit on its own.
        running.stdin.lock().await.take();
        let mut exited = running.exited.clone();
        let wait = |d: Duration| {
            let mut exited = exited.clone();
            async move {
                let _ = tokio::time::timeout(d, exited.wait_for(|e| *e)).await;
                *exited.borrow()
            }
        };
        let timeout = self.options.close_timeout.unwrap_or(DEFAULT_CLOSE_TIMEOUT);
        let grace = STDIN_CLOSE_GRACE.min(timeout);
        if !wait(grace).await {
            // 2. SIGTERM, then 3. SIGKILL.
            #[cfg(unix)]
            signal_group(running.pid, libc::SIGTERM);
            if !wait(timeout).await {
                #[cfg(unix)]
                signal_group(running.pid, libc::SIGKILL);
                if let Some(c) = running.child.lock().await.as_mut() {
                    let _ = c.start_kill();
                }
                let _ = tokio::time::timeout(Duration::from_secs(1), exited.wait_for(|e| *e)).await;
            }
        }
        // Children of the server that ignored stdin closing would otherwise outlive it.
        #[cfg(unix)]
        signal_group(running.pid, libc::SIGTERM);
    }

    fn stderr_tail(&self) -> Option<String> {
        let t = self.stderr.lock().unwrap();
        (!t.is_empty()).then(|| String::from_utf8_lossy(&t).into_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn line_reader_frames_messages() {
        let mut r = LineReader::new(64);
        let out = r.read(b"{\"jsonrpc\":\"2.0\",\"method\":\"a\"}\n{\"jsonrpc\":\"2.0\",");
        assert_eq!(out.len(), 1);
        assert!(out[0].is_ok());
        let out = r.read(b"\"method\":\"b\"}\r\n\n");
        assert_eq!(out[0].as_ref().unwrap().method(), Some("b"));
        // oversized: reported once, then skipped up to its newline
        let out = r.read(&[b'x'; 100]);
        assert_eq!(out.len(), 1);
        assert!(out[0].is_err());
        let out = r.read(b"yyy\n{\"jsonrpc\":\"2.0\",\"method\":\"c\"}\n");
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].as_ref().unwrap().method(), Some("c"));
        assert!(r.read(b"not json\n")[0].is_err());
        r.read(b"{\"partial");
        assert!(r.end().is_some());
    }
}
