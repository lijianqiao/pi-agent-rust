//! Process extensions: an extension in another process, spoken to with newline-delimited
//! JSON-RPC 2.0 over its stdin/stdout. Requests go both ways.
//!
//! pi → extension:
//! - `initialize {cwd, flags, hasUI, mode}` → [`ExtensionManifest`]
//! - `event {event, context}` → handler result or `null`
//! - `tool/execute {name, toolCallId, args, context}` → `{content, details, isError}`
//! - `command/execute {name, args, context}` → `null`
//! - `shutdown` → `null`
//! - notification `tool/cancel {toolCallId}`
//!
//! extension → pi: requests `pi/*` (see [`ExtensionRunner::handle_request`]) and the
//! notifications `pi/toolUpdate {toolCallId, partial}`, `pi/subscribe {events}`,
//! `pi/toolsChanged {tools}`, `pi/commandsChanged {commands}`, `pi/error {event, error}`.
//!
//! 扩展的非协议输出不能直接进入终端或持久化记录。

use super::{Extension, ExtensionManifest, HostHandle};
use async_trait::async_trait;
use pi_agent::types::{AgentToolResult, ToolUpdateFn};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::Path;
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;
use tokio::io::{AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;

type Pending = Arc<Mutex<HashMap<u64, oneshot::Sender<Result<Value, String>>>>>;

// 调用方取消 future 时也要注销请求，不能依赖对端最终回复。
struct PendingCall<'a>(&'a Pending, u64);

impl Drop for PendingCall<'_> {
    fn drop(&mut self) {
        self.0.lock().unwrap().remove(&self.1);
    }
}

/// How to start an extension process.
pub struct ProcessSpec {
    /// Shown in errors and used as the extension's identity.
    pub path: String,
    pub program: String,
    pub args: Vec<String>,
    pub cwd: std::path::PathBuf,
    pub env: Vec<(String, String)>,
}

pub struct ProcessExtension {
    path: String,
    manifest: Arc<RwLock<ExtensionManifest>>,
    stdin: Arc<tokio::sync::Mutex<ChildStdin>>,
    pending: Pending,
    next_id: AtomicU64,
    updates: Arc<Mutex<HashMap<String, ToolUpdateFn>>>,
    host: Arc<RwLock<HostHandle>>,
    child: Mutex<Option<Child>>,
}

/// Write one JSON line.
async fn write_line(stdin: &tokio::sync::Mutex<ChildStdin>, v: &Value) -> std::io::Result<()> {
    let mut line = serde_json::to_vec(v).unwrap_or_default();
    line.push(b'\n');
    let mut w = stdin.lock().await;
    w.write_all(&line).await?;
    w.flush().await
}

impl ProcessExtension {
    /// Start the process and run `initialize`.
    pub async fn spawn(spec: ProcessSpec, init: Value) -> anyhow::Result<Arc<Self>> {
        let mut cmd = Command::new(&spec.program);
        // 仅使用管道通信，避免扩展宿主共享交互控制台。
        #[cfg(windows)]
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        cmd.args(&spec.args)
            .current_dir(&spec.cwd)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        for (k, v) in &spec.env {
            cmd.env(k, v);
        }
        let mut child = cmd
            .spawn()
            .map_err(|e| anyhow::anyhow!("Failed to start {}: {e}", spec.program))?;
        let stdin = Arc::new(tokio::sync::Mutex::new(child.stdin.take().unwrap()));
        let stdout = child.stdout.take().unwrap();
        let stderr = child.stderr.take().unwrap();

        let ext = Arc::new(ProcessExtension {
            path: spec.path.clone(),
            manifest: Arc::new(RwLock::new(ExtensionManifest::default())),
            stdin: stdin.clone(),
            pending: Arc::new(Mutex::new(HashMap::new())),
            next_id: AtomicU64::new(1),
            updates: Arc::new(Mutex::new(HashMap::new())),
            host: Arc::new(RwLock::new(HostHandle::default())),
            child: Mutex::new(Some(child)),
        });

        tokio::spawn(async move {
            let _ = tokio::io::copy(&mut { stderr }, &mut tokio::io::sink()).await;
        });

        // stdout: responses, requests and notifications from the extension.
        let (pending, updates, host, manifest, path) = (
            ext.pending.clone(),
            ext.updates.clone(),
            ext.host.clone(),
            ext.manifest.clone(),
            spec.path.clone(),
        );
        tokio::spawn(async move {
            let mut lines = BufReader::new(stdout);
            let mut requests = tokio::task::JoinSet::new();
            while let Ok(Some(line)) =
                crate::input_limits::read_line(&mut lines, crate::input_limits::PROTOCOL_BYTES)
                    .await
            {
                let Ok(msg) = serde_json::from_slice::<Value>(&line) else {
                    continue;
                };
                let method = msg["method"].as_str().map(str::to_string);
                match (method, msg.get("id").and_then(Value::as_u64)) {
                    // A response to one of our requests.
                    (None, Some(id)) => {
                        if let Some(tx) = pending.lock().unwrap().remove(&id) {
                            let r = match msg.get("error") {
                                Some(e) if !e.is_null() => Err(e["message"]
                                    .as_str()
                                    .unwrap_or("extension error")
                                    .to_string()),
                                _ => Ok(msg.get("result").cloned().unwrap_or(Value::Null)),
                            };
                            let _ = tx.send(r);
                        }
                    }
                    // A request from the extension: answer it without blocking the reader
                    // (the answer may need another round trip, e.g. a UI dialog).
                    (Some(method), Some(id)) => {
                        while requests.try_join_next().is_some() {}
                        // 不阻塞响应读取。超出预算时关闭协议管道并取消全部宿主请求。
                        if requests.len() >= 32 {
                            break;
                        }
                        let h = host.read().unwrap().clone();
                        let stdin = stdin.clone();
                        let params = msg.get("params").cloned().unwrap_or(Value::Null);
                        requests.spawn(async move {
                            let reply = match h.request(&method, params).await {
                                Ok(v) => json!({"jsonrpc": "2.0", "id": id, "result": v}),
                                Err(e) => {
                                    json!({"jsonrpc": "2.0", "id": id, "error": {"code": -32000, "message": e.to_string()}})
                                }
                            };
                            let _ = write_line(&stdin, &reply).await;
                        });
                    }
                    // A notification.
                    (Some(method), None) => {
                        let p = &msg["params"];
                        let h = host.read().unwrap().clone();
                        match method.as_str() {
                            "pi/toolUpdate" => {
                                let id = p["toolCallId"].as_str().unwrap_or_default();
                                let f = updates.lock().unwrap().get(id).cloned();
                                if let (Some(f), Ok(partial)) = (
                                    f,
                                    serde_json::from_value::<AgentToolResult>(p["partial"].clone()),
                                ) {
                                    f(partial);
                                }
                            }
                            "pi/subscribe" => {
                                let events: Vec<String> =
                                    serde_json::from_value(p["events"].clone()).unwrap_or_default();
                                h.subscribe(&path, events);
                            }
                            "pi/toolsChanged" => {
                                if let Ok(t) = serde_json::from_value(p["tools"].clone()) {
                                    manifest.write().unwrap().tools = t;
                                }
                                h.tools_changed();
                            }
                            "pi/commandsChanged" => {
                                if let Ok(c) = serde_json::from_value(p["commands"].clone()) {
                                    manifest.write().unwrap().commands = c;
                                }
                            }
                            "pi/error" => h.report_error(
                                &path,
                                p["event"].as_str().unwrap_or("unknown"),
                                "扩展报告错误，已隐藏外部诊断内容",
                            ),
                            _ => {}
                        }
                    }
                    (None, None) => {}
                }
            }
            // The process is gone: fail what is still waiting.
            for (_, tx) in pending.lock().unwrap().drain() {
                let _ = tx.send(Err("Extension process exited".into()));
            }
        });

        let m = ext
            .call("initialize", init, Some(Duration::from_secs(30)))
            .await
            .map_err(|e| anyhow::anyhow!("Failed to load extension {}: {e}", spec.path))?;
        *ext.manifest.write().unwrap() = serde_json::from_value(m)
            .map_err(|e| anyhow::anyhow!("Invalid manifest from {}: {e}", spec.path))?;
        Ok(ext)
    }

    /// Send a request and wait for its answer.
    async fn call(
        &self,
        method: &str,
        params: Value,
        timeout: Option<Duration>,
    ) -> anyhow::Result<Value> {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let (tx, rx) = oneshot::channel();
        self.pending.lock().unwrap().insert(id, tx);
        let _pending = PendingCall(&self.pending, id);
        let req = json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params});
        // 初始化与关闭的期限包含等待写锁和写管道，子进程可能已停止读取。
        let exchange = async {
            write_line(&self.stdin, &req)
                .await
                .map_err(|e| anyhow::anyhow!("Extension process is not running: {e}"))?;
            rx.await
                .map_err(|_| anyhow::anyhow!("Extension process exited"))?
                .map_err(|_| anyhow::anyhow!("扩展请求 {method} 失败"))
        };
        match timeout {
            Some(t) => tokio::time::timeout(t, exchange)
                .await
                .map_err(|_| anyhow::anyhow!("Extension did not answer {method} in time"))?,
            None => exchange.await,
        }
    }

    async fn notify(&self, method: &str, params: Value) {
        let _ = write_line(
            &self.stdin,
            &json!({"jsonrpc": "2.0", "method": method, "params": params}),
        )
        .await;
    }
}

#[async_trait]
impl Extension for ProcessExtension {
    fn path(&self) -> &str {
        &self.path
    }
    fn manifest(&self) -> ExtensionManifest {
        self.manifest.read().unwrap().clone()
    }
    fn attach(&self, host: HostHandle) {
        *self.host.write().unwrap() = host;
    }
    async fn emit(&self, event: Value, ctx: Value) -> anyhow::Result<Value> {
        self.call("event", json!({"event": event, "context": ctx}), None)
            .await
    }
    async fn execute_tool(
        &self,
        name: &str,
        tool_call_id: &str,
        args: Value,
        ctx: Value,
        on_update: ToolUpdateFn,
        cancel: CancellationToken,
    ) -> anyhow::Result<AgentToolResult> {
        self.updates
            .lock()
            .unwrap()
            .insert(tool_call_id.to_string(), on_update);
        struct UpdateGuard<'a>(&'a Mutex<HashMap<String, ToolUpdateFn>>, &'a str);
        impl Drop for UpdateGuard<'_> {
            fn drop(&mut self) {
                self.0.lock().unwrap().remove(self.1);
            }
        }
        let _update = UpdateGuard(&self.updates, tool_call_id);
        let params =
            json!({"name": name, "toolCallId": tool_call_id, "args": args, "context": ctx});
        let call = self.call("tool/execute", params, None);
        tokio::pin!(call);
        // On abort tell the extension (its AbortSignal fires) and still wait for its answer.
        let r = tokio::select! {
            r = &mut call => r,
            _ = cancel.cancelled() => {
                match tokio::time::timeout(Duration::from_secs(2), async {
                    self.notify("tool/cancel", json!({"toolCallId": tool_call_id})).await;
                    call.await
                }).await {
                    Ok(result) => result,
                    Err(_) => {
                        if let Some(mut child) = self.child.lock().unwrap().take() {
                            let _ = child.start_kill();
                        }
                        self.pending.lock().unwrap().clear();
                        self.updates.lock().unwrap().clear();
                        Err(anyhow::anyhow!("Extension did not respond to cancellation"))
                    }
                }
            }
        };
        Ok(serde_json::from_value(r?)?)
    }
    async fn execute_command(&self, name: &str, args: &str, ctx: Value) -> anyhow::Result<()> {
        self.call(
            "command/execute",
            json!({"name": name, "args": args, "context": ctx}),
            None,
        )
        .await?;
        Ok(())
    }
    async fn shutdown(&self) {
        // 等待关闭应答前接管子进程；即使此 future 被丢弃，kill_on_drop 仍会生效。
        let Some(mut child) = self.child.lock().unwrap().take() else {
            return;
        };
        let _ = self
            .call("shutdown", Value::Null, Some(Duration::from_secs(2)))
            .await;
        let _ = tokio::time::timeout(Duration::from_secs(2), child.kill()).await;
    }
}

/// Start an executable extension at `path`.
pub async fn load_process_extension(
    path: &Path,
    cwd: &Path,
    init: Value,
) -> anyhow::Result<Arc<dyn Extension>> {
    let file = path.to_string_lossy().into_owned();
    let (program, args) = if path.extension().is_some_and(|ext| ext == "py") {
        ("python3".into(), vec![file.clone()])
    } else {
        (file.clone(), vec![])
    };
    let spec = ProcessSpec {
        path: file,
        program,
        args,
        cwd: cwd.to_path_buf(),
        env: vec![],
    };
    Ok(ProcessExtension::spawn(spec, init).await?)
}
