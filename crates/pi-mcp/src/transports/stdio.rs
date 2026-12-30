//! The stdio transport: the server is a child process; messages are newline-delimited JSON on its
//! stdin/stdout, and stderr is kept as a bounded tail for diagnostics (port of `transports/stdio.ts`
//! and `lines.ts`).
//!
//! Shutdown follows the spec: close stdin, give the server a moment to exit, then SIGTERM, then
//! SIGKILL. On Unix the server runs in its own process group, so wrappers like `npx` or `uvx` do not
//! leave the real server behind.

use super::{
    McpTransport, SendOptions, TransportEvent, TransportEvents, DEFAULT_MAX_MESSAGE_BYTES,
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
use tokio_util::sync::CancellationToken;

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
    stop: CancellationToken,
    events_closed: CancellationToken,
    stdin: Arc<tokio::sync::Mutex<Option<ChildStdin>>>,
    pid: Option<u32>,
    /// 只在监督任务完成子进程回收后唤醒关闭方。
    exited: tokio::sync::watch::Receiver<bool>,
}

impl Drop for Running {
    fn drop(&mut self) {
        self.events_closed.cancel();
        self.stop.cancel();
    }
}

pub struct StdioTransport {
    pub options: StdioTransportOptions,
    running: Mutex<Option<Running>>,
    stderr: Arc<Mutex<Vec<u8>>>,
    started: Mutex<bool>,
    closed: Mutex<bool>,
}

impl StdioTransport {
    pub fn new(options: StdioTransportOptions) -> Self {
        Self {
            options,
            running: Mutex::new(None),
            stderr: Arc::new(Mutex::new(Vec::new())),
            started: Mutex::new(false),
            closed: Mutex::new(false),
        }
    }

    pub fn pid(&self) -> Option<u32> {
        self.running.lock().unwrap().as_ref().and_then(|r| r.pid)
    }
}

#[cfg(unix)]
fn signal_group(pid: Option<u32>, signal: i32) {
    if let Some(pid) = pid {
        // SAFETY: 只向本次创建的独立进程组发信号，不能回退到已被复用的单个 PID。
        unsafe {
            libc::kill(-(pid as i32), signal);
        }
    }
}

#[cfg(windows)]
fn server_job(child: &Child) -> std::io::Result<std::os::windows::io::OwnedHandle> {
    use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
    use windows_sys::Win32::System::JobObjects::*;
    let process = child
        .raw_handle()
        .ok_or_else(|| std::io::Error::other("MCP 子进程句柄无效"))?;
    // SAFETY: 创建匿名作业；返回值非空后交给 OwnedHandle 独占。
    let raw = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
    if raw.is_null() {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: 已确认返回的是有效的、由调用方负责关闭的句柄。
    let job = unsafe { OwnedHandle::from_raw_handle(raw) };
    let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    // SAFETY: 结构体类型与大小一致，进程和作业句柄在调用期间有效。
    if unsafe {
        SetInformationJobObject(
            job.as_raw_handle(),
            JobObjectExtendedLimitInformation,
            (&limits as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast(),
            std::mem::size_of_val(&limits) as u32,
        )
    } == 0
        || unsafe { AssignProcessToJobObject(job.as_raw_handle(), process) } == 0
    {
        return Err(std::io::Error::last_os_error());
    }
    Ok(job)
}

// 只有这个任务持有 Child。stdout 提前关闭只请求关停，不接管进程句柄。
async fn supervise(
    mut child: Child,
    stdin: Arc<tokio::sync::Mutex<Option<ChildStdin>>>,
    stop: CancellationToken,
    budget: Duration,
    #[cfg(windows)] job: std::os::windows::io::OwnedHandle,
) {
    #[cfg(unix)]
    let pid = child.id();
    let exited = tokio::select! {
        result = child.wait() => result.is_ok(),
        _ = stop.cancelled() => false,
    };
    stop.cancel();
    if !exited {
        if let Ok(mut pipe) = stdin.try_lock() {
            pipe.take();
        }
        let grace = STDIN_CLOSE_GRACE.min(budget / 3);
        if !matches!(tokio::time::timeout(grace, child.wait()).await, Ok(Ok(_))) {
            #[cfg(unix)]
            signal_group(pid, libc::SIGTERM);
            #[cfg(unix)]
            let _ = tokio::time::timeout(budget / 3, child.wait()).await;
            #[cfg(unix)]
            signal_group(pid, libc::SIGKILL);
            let _ = child.start_kill();
            let _ = child.wait().await;
        }
    }
    #[cfg(unix)]
    signal_group(pid, libc::SIGKILL);
    #[cfg(windows)]
    drop(job);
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
        #[cfg(windows)]
        let job =
            server_job(&child).map_err(|e| McpError::Io(format!("无法创建 MCP 作业：{e}")))?;
        let stdin = Arc::new(tokio::sync::Mutex::new(child.stdin.take()));
        let mut stdout = child.stdout.take().ok_or_else(McpError::closed)?;
        let mut stderr = child.stderr.take().ok_or_else(McpError::closed)?;

        let (tx, rx) = super::event_channel();
        let events_closed = tx.closed.clone();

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
        let stop = CancellationToken::new();
        let reader_stop = stop.clone();
        tokio::spawn(async move {
            let mut reader = LineReader::new(max);
            let mut buf = vec![0u8; 64 * 1024];
            // 正常退出时仍需排空 stdout，故不以监督任务的 stop 取消最后的响应。
            let never = CancellationToken::new();
            'read: loop {
                let result = tokio::select! {
                    _ = tx.closed.cancelled() => break,
                    r = stdout.read(&mut buf) => r,
                };
                match result {
                    Ok(0) | Err(_) => break,
                    Ok(n) => {
                        for item in reader.read(&buf[..n]) {
                            let event = match item {
                                Ok(m) => TransportEvent::Message(m),
                                Err(e) => TransportEvent::Error(e),
                            };
                            if tx.send(event, &never).await.is_err() {
                                break 'read;
                            }
                        }
                    }
                }
            }
            if let Some(e) = reader.end() {
                let _ = tx.send(TransportEvent::Error(e), &never).await;
            }
            reader_stop.cancel();
            tx.close();
        });
        let timeout = o.close_timeout.unwrap_or(DEFAULT_CLOSE_TIMEOUT);
        let supervisor = supervise(
            child,
            stdin.clone(),
            stop.clone(),
            timeout,
            #[cfg(windows)]
            job,
        );
        tokio::spawn(async move {
            supervisor.await;
            exit_tx.send_replace(true);
        });
        let running = Running {
            stop,
            events_closed,
            stdin,
            pid,
            exited: exit_rx,
        };
        let closed = self.closed.lock().unwrap();
        if *closed {
            return Err(McpError::closed());
        }
        *self.running.lock().unwrap() = Some(running);
        Ok(rx)
    }

    async fn send(&self, message: JsonRpcMessage, options: SendOptions) -> Result<(), McpError> {
        let (stdin, stop) = match self.running.lock().unwrap().as_ref() {
            Some(r) => (r.stdin.clone(), r.stop.clone()),
            None => return Err(McpError::closed()),
        };
        let cancel = options.cancel.unwrap_or_default();
        let mut guard = tokio::select! {
            biased;
            _ = stop.cancelled() => return Err(McpError::closed()),
            _ = cancel.cancelled() => return Err(McpError::aborted()),
            guard = stdin.lock() => guard,
        };
        let pipe = guard.as_mut().ok_or_else(McpError::closed)?;
        let mut line = message.to_json();
        line.push('\n');
        if cancel.is_cancelled() {
            return Err(McpError::aborted());
        }
        // 写入一旦启动，失败、取消或外层超时丢弃 future 时都不能再复用可能残缺的帧。
        let incomplete = stop.clone().drop_guard();
        tokio::select! {
            biased;
            _ = stop.cancelled() => return Err(McpError::closed()),
            _ = cancel.cancelled() => return Err(McpError::aborted()),
            result = async { pipe.write_all(line.as_bytes()).await?; pipe.flush().await } => {
                result.map_err(|_| McpError::closed())?;
            }
        }
        incomplete.disarm();
        Ok(())
    }

    async fn close(&self) {
        let timeout = self.options.close_timeout.unwrap_or(DEFAULT_CLOSE_TIMEOUT);
        let mut exited = {
            let mut closed = self.closed.lock().unwrap();
            *closed = true;
            let running = self.running.lock().unwrap();
            let Some(running) = running.as_ref() else {
                return;
            };
            running.events_closed.cancel();
            running.stop.cancel();
            running.exited.clone()
        };
        let _ = tokio::time::timeout(timeout, exited.wait_for(|e| *e)).await;
        self.running.lock().unwrap().take();
    }

    fn stderr_tail(&self) -> Option<String> {
        let t = self.stderr.lock().unwrap();
        (!t.is_empty()).then(|| String::from_utf8_lossy(&t).into_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn fixture_transport(script: &str) -> (StdioTransport, TransportEvents) {
        // Windows 上直接查找 bash 可能启动 WSL，而不是 Git Bash。使用系统自带的
        // Windows PowerShell，经标准管道产生相同的 JSONL，避免依赖 WSL 发行版。
        #[cfg(windows)]
        let (command, args) = (
            "powershell.exe",
            vec!["-NoProfile", "-NonInteractive", "-Command", script],
        );
        #[cfg(not(windows))]
        let (command, args) = ("bash", vec!["-c", script]);
        let t = StdioTransport::new(StdioTransportOptions {
            command: command.into(),
            args: args.into_iter().map(String::from).collect(),
            close_timeout: Some(Duration::from_millis(400)),
            ..Default::default()
        });
        let events = t.start().await.unwrap();
        (t, events)
    }

    #[tokio::test]
    async fn batch_33_stdio_full_queue_does_not_block_close() {
        #[cfg(windows)]
        let script = r#"
            $msg = @{jsonrpc='2.0'; method='progress'} | ConvertTo-Json -Compress
            for ($i = 0; $i -lt 1000; $i++) { [Console]::WriteLine($msg) }
            [void][Console]::ReadLine()
        "#;
        #[cfg(not(windows))]
        let script = r#"for ((i=0;i<1000;i++)); do echo '{"jsonrpc":"2.0","method":"progress"}'; done; read -r line"#;
        let (t, mut events) = fixture_transport(script).await;
        tokio::time::timeout(Duration::from_secs(10), async {
            while events.len() < 256 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        })
        .await
        .unwrap_or_else(|_| panic!("排队 {}，stderr: {:?}", events.len(), t.stderr_tail()));
        tokio::time::timeout(Duration::from_secs(1), t.close())
            .await
            .unwrap();
        let count = tokio::time::timeout(Duration::from_secs(1), async {
            let mut n = 0;
            loop {
                match events.recv().await {
                    Some(TransportEvent::Closed) => return n,
                    Some(TransportEvent::Message(_)) => n += 1,
                    other => panic!("{other:?}"),
                }
            }
        })
        .await
        .unwrap();
        assert!((1..=256).contains(&count), "{count}");
    }

    #[tokio::test]
    async fn batch_13_stdio_send_cancelled_while_waiting_for_lock() {
        #[cfg(windows)]
        let script = "[void][Console]::ReadLine()";
        #[cfg(not(windows))]
        let script = "read -r line";
        let (t, _events) = fixture_transport(script).await;
        let stdin = t.running.lock().unwrap().as_ref().unwrap().stdin.clone();
        let held = stdin.lock().await;
        let cancel = tokio_util::sync::CancellationToken::new();
        let send = t.send(
            JsonRpcMessage::notification("noop", None),
            SendOptions {
                cancel: Some(cancel.clone()),
                ..Default::default()
            },
        );
        tokio::pin!(send);
        assert!(tokio::time::timeout(Duration::from_millis(10), &mut send)
            .await
            .is_err());
        cancel.cancel();
        let result = tokio::time::timeout(Duration::from_millis(100), &mut send).await;
        drop(held);
        tokio::time::timeout(Duration::from_secs(1), t.close())
            .await
            .unwrap();
        assert!(matches!(result, Ok(Err(_))));
    }

    // Windows 的 Node 与 MSYS 可能另存 stdout 句柄，使用独立原生子进程制造真实 EOF。
    #[cfg(windows)]
    #[test]
    fn stdout_eof_helper() {
        use std::os::windows::io::AsRawHandle;
        if std::env::var_os("PI_TEST_MCP_EOF_HELPER").is_none() {
            return;
        }
        // SAFETY: 仅在专用测试子进程内关闭继承的输出管道，之后不再访问 stdout。
        let closed = unsafe {
            windows_sys::Win32::Foundation::CloseHandle(std::io::stdout().as_raw_handle())
        };
        if closed == 0 {
            std::process::exit(2);
        }
        eprintln!("stdout 已关闭");
        std::thread::sleep(Duration::from_secs(4));
        std::process::exit(0);
    }

    #[tokio::test]
    async fn batch_13_stdio_stdout_eof_does_not_wait_for_live_server() {
        #[cfg(not(windows))]
        let (t, mut events) = fixture_transport("exec 1>&-; exec sleep 4").await;
        #[cfg(windows)]
        let (t, mut events) = {
            let t = StdioTransport::new(StdioTransportOptions {
                command: std::env::current_exe()
                    .unwrap()
                    .to_string_lossy()
                    .into_owned(),
                args: vec!["stdout_eof_helper".into(), "--nocapture".into()],
                env: HashMap::from([("PI_TEST_MCP_EOF_HELPER".into(), "1".into())]),
                close_timeout: Some(Duration::from_millis(500)),
                ..Default::default()
            });
            let events = t.start().await.unwrap();
            (t, events)
        };
        let exited = t.running.lock().unwrap().as_ref().unwrap().exited.clone();
        let event = tokio::time::timeout(Duration::from_secs(1), async {
            loop {
                match events.recv().await {
                    Some(TransportEvent::Error(_)) => continue,
                    event => break event,
                }
            }
        })
        .await;
        let closed = tokio::time::timeout(Duration::from_secs(1), t.close()).await;
        assert!(
            matches!(event, Ok(Some(TransportEvent::Closed))),
            "{event:?}, stderr: {:?}",
            t.stderr_tail()
        );
        assert!(closed.is_ok());
        assert!(*exited.borrow(), "关闭返回时子进程仍未回收");
        #[cfg(windows)]
        assert!(t
            .stderr_tail()
            .unwrap_or_default()
            .contains("stdout 已关闭"));
    }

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
