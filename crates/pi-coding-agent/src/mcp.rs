//! Built-in MCP integration (port of `extensions/mcp/{index,tools,resources}.ts` and
//! `extensions/tool-search`).
//!
//! It is a Rust [`Extension`], loaded like any other, so every MCP call goes through pi's tool
//! pipeline: `tool_call` / `tool_result` hooks and permission extensions apply to MCP tools too.
//!
//! - Servers come from `<agentDir>/mcp.json` and, for trusted projects, `<cwd>/.pi/mcp.json`
//!   (see [`pi_mcp::config`]). They connect in the background when the session starts; the
//!   first prompt waits (up to 10 s) for servers with direct or codemode tools.
//! - Tools are registered as `mcp__<server>__<tool>`. Exposure decides how they reach the model:
//!   `direct` declares them right away, `deferred` registers them inactive until `tool_search`
//!   loads them. Hidden tools are omitted. The default exposure is via codemode.
//! - Servers with resources are reached through `list_mcp_resources`,
//!   `list_mcp_resource_templates` and `read_mcp_resource` (the tools Codex uses).
//! - `/mcp` lists the servers, their state and their tools; `/mcp reconnect <name>` reconnects.
//!
//! Not ported: OAuth sign-in (servers that need it are reported; an `Authorization` header in
//! the config works), the `/mcp` manager UI, and `pi.registerMcpServer()` from extensions.

use crate::extensions::{CommandDef, Extension, ExtensionManifest, HostHandle, ToolDef};
use crate::tools::output::write_output_file;
use async_trait::async_trait;
use pi_agent::types::{AgentToolResult, ToolUpdateFn};
use pi_ai::{Content, ImageContent, TextContent};
use pi_mcp::client::{McpClient, McpClientOptions, RequestOptions};
use pi_mcp::config::{
    expand_home, resolve_pairs_async, McpConfig, McpExposure, McpServerEntry, McpTransportConfig,
};
use pi_mcp::content::{
    limit_mcp_content, to_mcp_model_content, LlmContent, McpModelContentOptions, McpOutputSaver,
};
use pi_mcp::jsonrpc::McpError;
use pi_mcp::naming::{create_mcp_tool_name, mcp_server_summary};
use pi_mcp::schema::{is_mcp_input_schema_declarable, normalize_mcp_input_schema};
use pi_mcp::transports::http::{StreamableHttpOptions, StreamableHttpTransport};
use pi_mcp::transports::stdio::{StdioTransport, StdioTransportOptions};
use pi_mcp::transports::McpTransport;
use pi_mcp::types::{Root, Tool as McpTool};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;

pub const TOOL_SEARCH_TOOL: &str = "tool_search";
pub const LIST_MCP_RESOURCES_TOOL: &str = "list_mcp_resources";
pub const LIST_MCP_RESOURCE_TEMPLATES_TOOL: &str = "list_mcp_resource_templates";
pub const READ_MCP_RESOURCE_TOOL: &str = "read_mcp_resource";
const DEFAULT_TOOL_SEARCH_LIMIT: usize = 8;
const DEFAULT_STARTUP_WAIT: Duration = Duration::from_secs(10);

/// Where a configured server stands.
#[derive(Debug, Clone, PartialEq)]
pub enum ServerState {
    Disabled,
    Connecting,
    Connected,
    /// Needs a sign-in the Rust port cannot do (OAuth).
    NeedsAuth,
    Failed(String),
}

impl ServerState {
    fn describe(&self) -> String {
        match self {
            ServerState::Disabled => "disabled".into(),
            ServerState::Connecting => "connecting".into(),
            ServerState::Connected => "connected".into(),
            ServerState::NeedsAuth => {
                "needs sign-in (OAuth is not supported; set an Authorization header)".into()
            }
            ServerState::Failed(e) => format!("failed: {e}"),
        }
    }
}

/// 从握手开始持有未登记的客户端。正常失败时等待清理，连接任务被丢弃时仍发起关闭。
#[derive(Default)]
struct ConnectingClient(Option<McpClient>);

impl ConnectingClient {
    fn start_close(&mut self) -> Option<tokio::task::JoinHandle<()>> {
        let client = self.0.take()?;
        let runtime = tokio::runtime::Handle::try_current().ok()?;
        Some(runtime.spawn(async move { client.close().await }))
    }
}

impl Drop for ConnectingClient {
    fn drop(&mut self) {
        self.start_close();
    }
}

/// One configured server and its connection.
struct McpServer {
    entry: McpServerEntry,
    state: Mutex<ServerState>,
    client: Mutex<Option<McpClient>>,
    tools: Mutex<Vec<McpTool>>,
    has_resources: AtomicBool,
    summary: Mutex<String>,
    /// `true` once the current connection attempt ended (connected or failed).
    done: watch::Sender<bool>,
}

impl McpServer {
    fn new(entry: McpServerEntry) -> Arc<Self> {
        let enabled = entry.config.is_enabled();
        let (done, _) = watch::channel(!enabled);
        let summary = mcp_server_summary(entry.config.description.as_deref(), None);
        Arc::new(McpServer {
            state: Mutex::new(if enabled {
                ServerState::Connecting
            } else {
                ServerState::Disabled
            }),
            entry,
            client: Mutex::new(None),
            tools: Mutex::new(Vec::new()),
            has_resources: AtomicBool::new(false),
            summary: Mutex::new(summary),
            done,
        })
    }

    fn name(&self) -> &str {
        &self.entry.name
    }

    fn timeout(&self) -> Duration {
        Duration::from_millis(self.entry.config.timeout_ms())
    }

    fn exposures(&self) -> HashSet<McpExposure> {
        let c = &self.entry.config;
        let mut set: HashSet<_> = c.tool_exposure.iter().map(|(_, e)| *e).collect();
        set.insert(c.exposure.unwrap_or_default());
        set
    }

    fn client(&self) -> Option<McpClient> {
        self.client.lock().unwrap().clone()
    }

    /// Wait until the current connection attempt ended, at most `limit`.
    async fn wait_ready(&self, limit: Duration) {
        let mut rx = self.done.subscribe();
        let _ = tokio::time::timeout(limit, rx.wait_for(|d| *d)).await;
    }
}

/// A registered MCP tool: its pi definition and where calls go.
#[derive(Clone)]
struct Registered {
    def: ToolDef,
    server: String,
    tool: String,
}

pub struct McpOptions {
    pub cwd: PathBuf,
    pub agent_dir: PathBuf,
    pub project_trusted: bool,
    /// How long the first prompt waits for servers with direct tools.
    pub startup_wait: Duration,
}

pub struct McpExtension {
    cwd: PathBuf,
    servers: Vec<Arc<McpServer>>,
    pub auto_enable_codemode: bool,
    config_errors: Vec<String>,
    registered: RwLock<Vec<Registered>>,
    host: Mutex<HostHandle>,
    started: AtomicBool,
    waited_for_startup: AtomicBool,
    startup_wait: Duration,
    /// Cancelled on shutdown: ends background connects.
    shutdown: CancellationToken,
}

impl McpExtension {
    /// Read `mcp.json` (global and trusted project). `None` when no server is configured.
    pub fn load(o: McpOptions) -> Option<Arc<Self>> {
        let config = McpConfig::load_layered(&o.agent_dir, &o.cwd, o.project_trusted);
        Self::from_config(config, &o.cwd, o.startup_wait)
    }

    pub fn from_config(config: McpConfig, cwd: &Path, startup_wait: Duration) -> Option<Arc<Self>> {
        if config.servers.is_empty() && config.errors.is_empty() {
            return None;
        }
        let mcp = Arc::new(McpExtension {
            cwd: cwd.to_path_buf(),
            auto_enable_codemode: config.auto_enable_codemode.unwrap_or(true)
                && config.servers.iter().any(|e| {
                    e.config.is_enabled()
                        && (e.config.exposure.unwrap_or_default() == McpExposure::Codemode
                            || e.config
                                .tool_exposure
                                .iter()
                                .any(|(_, e)| *e == McpExposure::Codemode))
                }),
            servers: config.servers.into_iter().map(McpServer::new).collect(),
            config_errors: config.errors,
            registered: RwLock::new(Vec::new()),
            host: Mutex::new(HostHandle::default()),
            started: AtomicBool::new(false),
            waited_for_startup: AtomicBool::new(false),
            startup_wait,
            shutdown: CancellationToken::new(),
        });
        mcp.register();
        Some(mcp)
    }

    pub fn default_startup_wait() -> Duration {
        std::env::var("PI_MCP_STARTUP_WAIT_MS")
            .ok()
            .and_then(|v| v.parse().ok())
            .map(Duration::from_millis)
            .unwrap_or(DEFAULT_STARTUP_WAIT)
    }

    fn host(&self) -> HostHandle {
        self.host.lock().unwrap().clone()
    }

    fn server(&self, name: &str) -> Option<&Arc<McpServer>> {
        self.servers.iter().find(|s| s.name() == name)
    }

    /// Problems worth telling the user once: config errors and failed servers.
    pub fn problems(&self) -> Vec<String> {
        let mut out = self.config_errors.clone();
        for s in &self.servers {
            match &*s.state.lock().unwrap() {
                ServerState::Failed(e) => {
                    out.push(format!("MCP server \"{}\" failed: {e}", s.name()))
                }
                ServerState::NeedsAuth => out.push(format!(
                    "MCP server \"{}\" needs a sign-in, which pi-agent-rust does not support yet",
                    s.name()
                )),
                _ => {}
            }
        }
        out
    }

    /// Build the transport for a server from its config (env and header values resolved now).
    async fn transport(&self, server: &McpServer) -> Result<Arc<dyn McpTransport>, String> {
        match &server.entry.config.transport {
            McpTransportConfig::Stdio {
                command,
                args,
                env,
                cwd,
            } => {
                let env =
                    resolve_pairs_async(env, &format!("env of MCP server \"{}\"", server.name()))
                        .await?;
                let cwd = cwd.as_ref().map(|c| {
                    let p = PathBuf::from(expand_home(c));
                    if p.is_absolute() {
                        p
                    } else {
                        self.cwd.join(p)
                    }
                });
                Ok(Arc::new(StdioTransport::new(StdioTransportOptions {
                    command: expand_home(command),
                    args: args.clone(),
                    cwd: Some(cwd.unwrap_or_else(|| self.cwd.clone())),
                    env: env.into_iter().collect(),
                    ..Default::default()
                })))
            }
            McpTransportConfig::Http {
                url,
                headers,
                auth_provider,
                ..
            } => {
                if auth_provider.is_some() {
                    return Err("`auth.provider` is not supported by pi-agent-rust yet".into());
                }
                let headers = resolve_pairs_async(
                    headers,
                    &format!("header of MCP server \"{}\"", server.name()),
                )
                .await?;
                let mut o = StreamableHttpOptions::new(url);
                o.headers = headers;
                Ok(Arc::new(StreamableHttpTransport::new(o)))
            }
        }
    }

    /// Connect one server, list its tools and register them. Never fails: the outcome is the
    /// server's state.
    async fn connect(self: &Arc<Self>, server: Arc<McpServer>) {
        server.done.send_replace(false);
        *server.state.lock().unwrap() = ServerState::Connecting;
        let mut connecting = ConnectingClient::default();
        let outcome = tokio::select! {
            biased;
            _ = self.shutdown.cancelled() => Err(ServerState::Failed("MCP 已关闭".into())),
            r = self.try_connect(&server, &mut connecting) => r,
        };
        if let Some(cleanup) = connecting.start_close() {
            let _ = cleanup.await;
        }
        let state = match outcome {
            Ok(()) => ServerState::Connected,
            Err(s) => s,
        };
        *server.state.lock().unwrap() = state;
        self.register_tools();
        server.done.send_replace(true);
    }

    async fn try_connect(
        self: &Arc<Self>,
        server: &Arc<McpServer>,
        connecting: &mut ConnectingClient,
    ) -> Result<(), ServerState> {
        let transport = tokio::time::timeout(server.timeout(), self.transport(server))
            .await
            .map_err(|_| ServerState::Failed("MCP 配置解析超时".into()))?
            .map_err(ServerState::Failed)?;
        let mut o = McpClientOptions::new("pi-agent-rust", env!("CARGO_PKG_VERSION"));
        o.request_timeout = server.timeout();
        if let Some(p) = server.entry.config.protocol {
            o.protocol = p;
        }
        o.roots = Some(vec![Root {
            uri: root_uri(&self.cwd)?,
            name: None,
        }]);
        let client = connecting.0.insert(McpClient::new(o));
        let init = client.connect(transport).await.map_err(|e| match e {
            McpError::AuthRequired { .. } => ServerState::NeedsAuth,
            _ => ServerState::Failed("MCP 连接失败，已省略服务端诊断".into()),
        })?;
        *server.summary.lock().unwrap() = mcp_server_summary(
            server.entry.config.description.as_deref(),
            init.instructions.as_deref(),
        );
        let caps = init.capabilities;
        server.has_resources.store(
            caps.extra.contains_key("resources") || caps_has(&caps, "resources"),
            Ordering::SeqCst,
        );
        let tools = if caps_has(&caps, "tools")
            || caps.extra.contains_key("tools")
            || caps.tools.is_some()
        {
            client
                .list_tools(&RequestOptions::default())
                .await
                .map_err(|_| ServerState::Failed("MCP 首次列工具失败，已省略服务端诊断".into()))?
        } else {
            Vec::new()
        };
        // 与 close_all 互斥移交，防止关闭方检查空槽后又登记新连接。
        let mut slot = server.client.lock().unwrap();
        if self.shutdown.is_cancelled() {
            return Err(ServerState::Failed("MCP 已关闭".into()));
        }
        *server.tools.lock().unwrap() = tools;
        // The server's tool list changed: list again and re-register.
        let weak = Arc::downgrade(self);
        let srv = server.clone();
        client.on_notification("notifications/tools/list_changed", move |_| {
            let (Some(ext), srv) = (weak.upgrade(), srv.clone()) else {
                return;
            };
            tokio::spawn(async move {
                if let Some(c) = srv.client() {
                    if let Ok(t) = c.list_tools(&RequestOptions::default()).await {
                        *srv.tools.lock().unwrap() = t;
                        ext.register_tools();
                    }
                }
            });
        });
        let srv = server.clone();
        let weak = Arc::downgrade(self);
        client.on_close(move || {
            if *srv.state.lock().unwrap() == ServerState::Connected {
                *srv.state.lock().unwrap() = ServerState::Failed("connection closed".into());
                srv.tools.lock().unwrap().clear();
                if let Some(ext) = weak.upgrade() {
                    ext.register_tools();
                }
            }
        });
        *slot = connecting.0.take();
        Ok(())
    }

    /// Rebuild the tool list from the connected servers and tell pi.
    fn register_tools(&self) {
        let mut out: Vec<Registered> = Vec::new();
        let mut taken: HashSet<String> = HashSet::new();
        let mut searchable = false;
        let mut resource_exposures: HashSet<McpExposure> = HashSet::new();
        for s in &self.servers {
            if s.exposures().contains(&McpExposure::Deferred) {
                searchable = true;
            }
            if *s.state.lock().unwrap() != ServerState::Connected {
                continue;
            }
            if s.has_resources.load(Ordering::SeqCst) {
                resource_exposures.insert(s.entry.config.exposure.unwrap_or_default());
            }
            for t in s.tools.lock().unwrap().iter() {
                let mut exposure = s.entry.config.tool_exposure_of(&t.name);
                if exposure == McpExposure::Hidden {
                    continue;
                }
                // A tool whose parameter names providers reject would fail every request.
                if exposure == McpExposure::Direct
                    && !is_mcp_input_schema_declarable(&t.input_schema)
                {
                    exposure = McpExposure::Codemode;
                }
                let name = create_mcp_tool_name(s.name(), &t.name, |n| taken.contains(n));
                taken.insert(name.clone());
                let title = t
                    .title
                    .clone()
                    .or_else(|| t.annotations.as_ref().and_then(|a| a.title.clone()));
                let description = t
                    .description
                    .as_deref()
                    .map(str::trim)
                    .filter(|d| !d.is_empty())
                    .map(str::to_string)
                    .or(title)
                    .unwrap_or_else(|| format!("MCP tool {} from server {}", t.name, s.name()));
                out.push(Registered {
                    def: ToolDef {
                        name,
                        label: Some(format!("{}/{}", s.name(), t.name)),
                        description,
                        parameters: normalize_mcp_input_schema(&t.input_schema),
                        prompt_snippet: None,
                        exposure: Some(exposure.as_str().into()),
                    },
                    server: s.name().into(),
                    tool: t.name.clone(),
                });
            }
        }
        if searchable {
            out.push(Registered {
                def: self.tool_search_def(),
                server: String::new(),
                tool: TOOL_SEARCH_TOOL.into(),
            });
        }
        // Resource tools take the widest exposure of the servers they reach.
        let resource_exposure = [
            McpExposure::Direct,
            McpExposure::Codemode,
            McpExposure::Deferred,
        ]
        .into_iter()
        .find(|e| resource_exposures.contains(e));
        if let Some(e) = resource_exposure {
            for def in resource_tool_defs(e.as_str()) {
                out.push(Registered {
                    tool: def.name.clone(),
                    def,
                    server: String::new(),
                });
            }
        }
        *self.registered.write().unwrap() = out;
        self.host().tools_changed();
    }

    fn tool_search_def(&self) -> ToolDef {
        let servers: Vec<String> = self
            .servers
            .iter()
            .filter(|s| s.entry.config.is_enabled())
            .map(|s| {
                let summary = s.summary.lock().unwrap().clone();
                if summary.is_empty() {
                    s.name().to_string()
                } else {
                    format!("{} ({summary})", s.name())
                }
            })
            .collect();
        ToolDef {
            name: TOOL_SEARCH_TOOL.into(),
            label: Some(TOOL_SEARCH_TOOL.into()),
            description: format!(
                "# Tool discovery\n\nSearches over deferred tool metadata with BM25 and exposes matching tools for the next model call.\n\nSome of the tools, such as tools of MCP servers, may not have been provided to you upfront, and you should use this tool (`{TOOL_SEARCH_TOOL}`) to search for the required tools. For MCP tool discovery, always use `{TOOL_SEARCH_TOOL}`."
            ),
            parameters: json!({
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query for deferred tools."},
                    "limit": {"type": "number", "description": format!("Maximum number of tools to return. Defaults to {DEFAULT_TOOL_SEARCH_LIMIT}.")}
                },
                "required": ["query"]
            }),
            prompt_snippet: Some(format!(
                "Search for tools that are not loaded yet and load the matches (MCP servers: {})",
                servers.join(", ")
            )),
            exposure: Some("direct".into()),
        }
    }

    /// Wait for every enabled server's connection attempt (`tool_search`, resource tools).
    async fn wait_for_all(&self) {
        for s in &self.servers {
            s.wait_ready(s.timeout()).await;
        }
    }

    /// `tool_search`: rank the searchable tools that are not active yet and activate the matches.
    async fn tool_search(&self, args: &Value) -> anyhow::Result<AgentToolResult> {
        let query = args["query"].as_str().unwrap_or_default();
        if query.trim().is_empty() {
            anyhow::bail!("query must not be empty");
        }
        let limit = match args.get("limit") {
            None | Some(Value::Null) => DEFAULT_TOOL_SEARCH_LIMIT,
            Some(v) => match v.as_f64() {
                Some(f) if f.fract() == 0.0 && f > 0.0 => f as usize,
                _ => anyhow::bail!("limit must be a positive integer"),
            },
        };
        self.wait_for_all().await;
        let Some(session) = self.host().session() else {
            anyhow::bail!("No active session");
        };
        let active = session.tool_names_active();
        let candidates: Vec<ToolDef> = session
            .extensions
            .tool_defs()
            .into_iter()
            .filter(|d| {
                d.is_searchable()
                    && !active.contains(&d.name)
                    && is_mcp_input_schema_declarable(&d.parameters)
            })
            .collect();
        let matches = bm25_search(&candidates, query, limit);
        if !matches.is_empty() {
            let mut names = active.clone();
            names.extend(matches.iter().map(|d| d.name.clone()));
            session.set_active_tools(&names);
        }
        let text = if matches.is_empty() {
            "No matching tools found.".to_string()
        } else {
            format!(
                "Loaded {} tool{}. They are available from your next call:\n{}",
                matches.len(),
                if matches.len() == 1 { "" } else { "s" },
                matches
                    .iter()
                    .map(|d| format!(
                        "- {}: {}",
                        d.name,
                        d.description.trim().lines().next().unwrap_or("")
                    ))
                    .collect::<Vec<_>>()
                    .join("\n")
            )
        };
        Ok(AgentToolResult {
            content: vec![Content::Text(TextContent::new(text))],
            details: json!({ "loaded": matches.iter().map(|d| d.name.clone()).collect::<Vec<_>>() }),
            ..Default::default()
        })
    }

    /// Servers whose resources the resource tools reach.
    fn resource_servers(&self) -> Vec<Arc<McpServer>> {
        self.servers
            .iter()
            .filter(|s| {
                *s.state.lock().unwrap() == ServerState::Connected
                    && s.has_resources.load(Ordering::SeqCst)
                    && s.entry.config.exposure != Some(McpExposure::Hidden)
            })
            .cloned()
            .collect()
    }

    async fn resource_tool(
        &self,
        name: &str,
        args: &Value,
        cancel: CancellationToken,
    ) -> anyhow::Result<AgentToolResult> {
        self.wait_for_all().await;
        let servers = self.resource_servers();
        let wanted = args["server"].as_str();
        let pick = |w: &str| {
            servers
                .iter()
                .find(|s| s.name() == w)
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("Unknown MCP server with resources: {w}"))
        };
        let opts = RequestOptions::with_cancel(cancel);
        let json_result = |v: Value| AgentToolResult {
            content: vec![Content::Text(TextContent::new(
                serde_json::to_string_pretty(&v).unwrap_or_default(),
            ))],
            details: v,
            ..Default::default()
        };
        let targets = match wanted {
            Some(w) => vec![pick(w)?],
            None => servers.clone(),
        };
        match name {
            LIST_MCP_RESOURCES_TOOL | LIST_MCP_RESOURCE_TEMPLATES_TOOL => {
                let templates = name == LIST_MCP_RESOURCE_TEMPLATES_TOOL;
                let mut items = Vec::new();
                for s in targets {
                    let Some(c) = s.client() else { continue };
                    let listed: Vec<Value> = if templates {
                        c.list_resource_templates(&opts)
                            .await?
                            .into_iter()
                            .map(|r| serde_json::to_value(r).unwrap_or_default())
                            .collect()
                    } else {
                        c.list_resources(&opts)
                            .await?
                            .into_iter()
                            .map(|r| serde_json::to_value(r).unwrap_or_default())
                            .collect()
                    };
                    for mut item in listed {
                        // MCP App user interfaces are for hosts that render them.
                        let uri = item
                            .get("uri")
                            .or(item.get("uriTemplate"))
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        let mime = item.get("mimeType").and_then(Value::as_str).unwrap_or("");
                        if uri.starts_with("ui://") || mime.contains("profile=mcp-app") {
                            continue;
                        }
                        if let Some(o) = item.as_object_mut() {
                            o.remove("_meta");
                            o.remove("icons");
                        }
                        let mut tagged = json!({ "server": s.name() });
                        if let (Some(t), Some(o)) = (tagged.as_object_mut(), item.as_object()) {
                            t.extend(o.clone());
                        }
                        items.push(tagged);
                    }
                }
                let key = if templates {
                    "resourceTemplates"
                } else {
                    "resources"
                };
                let mut v = json!({ key: items });
                if let Some(w) = wanted {
                    v["server"] = json!(w);
                }
                Ok(json_result(v))
            }
            _ => {
                let Some(w) = wanted else {
                    anyhow::bail!("server is required")
                };
                let uri = args["uri"]
                    .as_str()
                    .ok_or_else(|| anyhow::anyhow!("uri is required"))?;
                let s = pick(w)?;
                let c = s
                    .client()
                    .ok_or_else(|| anyhow::anyhow!("MCP server {w} is not connected"))?;
                let result = c.read_resource(uri, &opts).await?;
                // Contents as embedded resources: same conversion as tool results.
                let blocks: Vec<Value> = serde_json::to_value(&result)?["contents"]
                    .as_array()
                    .cloned()
                    .unwrap_or_default()
                    .into_iter()
                    .map(|r| json!({"type": "resource", "resource": r}))
                    .collect();
                let call: pi_mcp::types::CallToolResult =
                    serde_json::from_value(json!({ "content": blocks }))?;
                Ok(convert_result(w, uri, &call, false).await)
            }
        }
    }

    async fn call_mcp_tool(
        &self,
        reg: &Registered,
        args: Value,
        on_update: ToolUpdateFn,
        cancel: CancellationToken,
    ) -> anyhow::Result<AgentToolResult> {
        let server = self
            .server(&reg.server)
            .ok_or_else(|| anyhow::anyhow!("Unknown MCP server {}", reg.server))?
            .clone();
        if *server.state.lock().unwrap() == ServerState::Connecting {
            server.wait_ready(server.timeout()).await;
        }
        let client = server
            .client()
            .filter(|_| *server.state.lock().unwrap() == ServerState::Connected)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "MCP server {} is {}",
                    reg.server,
                    server.state.lock().unwrap().describe()
                )
            })?;
        let (srv, tool) = (reg.server.clone(), reg.tool.clone());
        let opts = RequestOptions {
            cancel: Some(cancel),
            timeout: Some(server.timeout()),
            on_progress: Some(Arc::new(move |p| {
                let total = p.total.map(|t| format!("/{t}")).unwrap_or_default();
                let text = p
                    .message
                    .clone()
                    .unwrap_or_else(|| format!("Progress {}{total}", p.progress));
                on_update(AgentToolResult {
                    content: vec![Content::Text(TextContent::new(text))],
                    details: json!({ "server": srv, "tool": tool }),
                    ..Default::default()
                });
            })),
        };
        let args = if args.is_object() { args } else { json!({}) };
        let result = client.call_tool(&reg.tool, Some(args), &opts).await?;
        Ok(convert_result(
            &reg.server,
            &reg.tool,
            &result,
            server.has_resources.load(Ordering::SeqCst),
        )
        .await)
    }

    async fn status(&self) -> String {
        if self.servers.is_empty() {
            return "No MCP servers configured.".into();
        }
        let registered = self.registered.read().unwrap().clone();
        let mut lines = Vec::new();
        for s in &self.servers {
            let tools: Vec<&Registered> =
                registered.iter().filter(|r| r.server == s.name()).collect();
            let exposure = s.entry.config.exposure.unwrap_or_default().as_str();
            let state = s.state.lock().unwrap().describe();
            let count = if tools.is_empty() {
                String::new()
            } else {
                format!(", {} tools", tools.len())
            };
            lines.push(format!("{}: {state}{count} ({exposure})", s.name()));
            for t in tools {
                lines.push(format!("  - {} [{}]", t.def.name, t.def.exposure()));
            }
        }
        lines.extend(self.config_errors.iter().cloned());
        lines.join("\n")
    }
}

fn root_uri(cwd: &Path) -> Result<String, ServerState> {
    reqwest::Url::from_file_path(cwd)
        .map(String::from)
        .map_err(|_| ServerState::Failed("无法将 MCP 工作目录转换为文件 URL".into()))
}

fn caps_has(caps: &pi_mcp::types::ServerCapabilities, key: &str) -> bool {
    serde_json::to_value(caps)
        .ok()
        .is_some_and(|v| v.get(key).is_some_and(|x| !x.is_null()))
}

/// Saves the full text of a truncated result, or a binary resource, to a temp file.
fn saver() -> McpOutputSaver {
    Arc::new(|data: Vec<u8>, ext: String| {
        Box::pin(async move {
            write_output_file("pi-mcp", &ext, &data)
                .map(|p| p.display().to_string())
                .map_err(|e| e.to_string())
        })
    })
}

/// Convert an MCP result to pi's model-facing content. Text over the limit keeps its start and end
/// and the full text goes to a temp file; `isError` becomes an error result.
pub async fn convert_result(
    server: &str,
    tool: &str,
    result: &pi_mcp::types::CallToolResult,
    readable_resources: bool,
) -> AgentToolResult {
    let save = saver();
    let options = McpModelContentOptions {
        save_output: Some(save.clone()),
        read_resource_tool: readable_resources.then(|| READ_MCP_RESOURCE_TOOL.to_string()),
    };
    let mut converted = to_mcp_model_content(server, result, &options).await;
    let has_text = converted
        .iter()
        .any(|b| matches!(b, LlmContent::Text { text } if !text.is_empty()));
    if result.is_error() && !has_text {
        converted.push(LlmContent::text(format!(
            "MCP tool {server}/{tool} returned an error"
        )));
    }
    let limited = limit_mcp_content(converted, Some(&save)).await;
    let content = limited
        .content
        .into_iter()
        .map(|b| match b {
            LlmContent::Text { text } => Content::Text(TextContent::new(text)),
            LlmContent::Image { data, mime_type } => {
                Content::Image(ImageContent { data, mime_type })
            }
        })
        .collect();
    let mut details = json!({ "server": server, "tool": tool });
    if let Some(p) = limited.full_output_path {
        details["fullOutputPath"] = json!(p);
    }
    if let Some(sc) = &result.structured_content {
        details["structuredContent"] = sc.clone();
    }
    AgentToolResult {
        content,
        details,
        is_error: result.is_error(),
        ..Default::default()
    }
}

fn resource_tool_defs(exposure: &str) -> Vec<ToolDef> {
    let s = |d: &str| json!({"type": "string", "description": d});
    let list_params = json!({
        "type": "object",
        "properties": {
            "server": s("MCP server name. Omit to list every server with resources."),
            "cursor": s("Opaque cursor from a previous call with the same server; omit for the first page.")
        },
        "additionalProperties": false
    });
    let def = |name: &str, description: &str, parameters: Value| ToolDef {
        name: name.into(),
        label: Some(name.into()),
        description: description.into(),
        parameters,
        prompt_snippet: None,
        exposure: Some(exposure.into()),
    };
    vec![
        def(
            LIST_MCP_RESOURCES_TOOL,
            "Lists resources provided by MCP servers. Resources allow servers to share data that provides context to language models, such as files, database schemas, or application-specific information. Prefer resources over web search when possible.",
            list_params.clone(),
        ),
        def(
            LIST_MCP_RESOURCE_TEMPLATES_TOOL,
            "Lists resource templates provided by MCP servers. Parameterized resource templates allow servers to share data that takes parameters and provides context to language models, such as files, database schemas, or application-specific information. Prefer resource templates over web search when possible.",
            list_params,
        ),
        def(
            READ_MCP_RESOURCE_TOOL,
            "Read a specific resource from an MCP server given the server name and resource URI.",
            json!({
                "type": "object",
                "properties": {
                    "server": s("MCP server name exactly as configured. Must match the 'server' field returned by list_mcp_resources."),
                    "uri": s("Resource URI to read. Must be one of the URIs returned by list_mcp_resources.")
                },
                "required": ["server", "uri"],
                "additionalProperties": false
            }),
        ),
    ]
}

/// Words of a tool's metadata: `mcp__srv__get_file` → mcp, srv, get, file; camelCase split too.
fn tokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut prev_lower = false;
    for c in text.chars() {
        if c.is_alphanumeric() {
            if c.is_uppercase() && prev_lower && !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
            prev_lower = c.is_lowercase() || c.is_ascii_digit();
            cur.extend(c.to_lowercase());
        } else {
            prev_lower = false;
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Rank tools for a query with BM25 over name, description and parameter names.
pub fn bm25_search(tools: &[ToolDef], query: &str, limit: usize) -> Vec<ToolDef> {
    let docs: Vec<Vec<String>> = tools
        .iter()
        .map(|t| {
            let mut words = tokens(&t.name);
            // The name counts twice: it is the strongest signal.
            words.extend(tokens(&t.name));
            words.extend(tokens(&t.description));
            if let Some(props) = t.parameters.get("properties").and_then(Value::as_object) {
                for (k, v) in props {
                    words.extend(tokens(k));
                    if let Some(d) = v.get("description").and_then(Value::as_str) {
                        words.extend(tokens(d));
                    }
                }
            }
            words
        })
        .collect();
    let n = docs.len() as f64;
    if n == 0.0 {
        return vec![];
    }
    let avg = docs.iter().map(Vec::len).sum::<usize>() as f64 / n;
    let mut df: HashMap<&str, f64> = HashMap::new();
    for d in &docs {
        for w in d.iter().collect::<HashSet<_>>() {
            *df.entry(w.as_str()).or_default() += 1.0;
        }
    }
    let q = tokens(query);
    let (k1, b) = (1.2, 0.75);
    let mut scored: Vec<(f64, usize)> = docs
        .iter()
        .enumerate()
        .map(|(i, d)| {
            let len = d.len() as f64;
            let score: f64 = q
                .iter()
                .map(|term| {
                    let tf = d.iter().filter(|w| *w == term).count() as f64;
                    if tf == 0.0 {
                        return 0.0;
                    }
                    let dfi = df.get(term.as_str()).copied().unwrap_or(0.0);
                    let idf = ((n - dfi + 0.5) / (dfi + 0.5) + 1.0).ln();
                    idf * tf * (k1 + 1.0) / (tf + k1 * (1.0 - b + b * len / avg.max(1.0)))
                })
                .sum();
            (score, i)
        })
        .filter(|(s, _)| *s > 0.0)
        .collect();
    scored.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.1.cmp(&b.1))
    });
    scored
        .into_iter()
        .take(limit)
        .map(|(_, i)| tools[i].clone())
        .collect()
}

#[async_trait]
impl Extension for McpExtension {
    fn path(&self) -> &str {
        "<builtin:mcp>"
    }

    fn manifest(&self) -> ExtensionManifest {
        ExtensionManifest {
            tools: self
                .registered
                .read()
                .unwrap()
                .iter()
                .map(|r| r.def.clone())
                .collect(),
            commands: vec![CommandDef {
                name: "mcp".into(),
                description: Some("Show MCP servers; /mcp reconnect <name> reconnects one".into()),
            }],
            flags: vec![],
            events: ["session_start", "before_agent_start", "session_shutdown"]
                .map(String::from)
                .to_vec(),
        }
    }

    fn attach(&self, host: HostHandle) {
        *self.host.lock().unwrap() = host;
    }

    async fn emit(&self, event: Value, _ctx: Value) -> anyhow::Result<Value> {
        match event["type"].as_str().unwrap_or_default() {
            "session_start" => {
                // Connect once per process, in the background.
                if !self.started.swap(true, Ordering::SeqCst) {
                    let me = self.self_arc();
                    for s in self.servers.iter().filter(|s| s.entry.config.is_enabled()) {
                        let (me, s) = (me.clone(), s.clone());
                        tokio::spawn(async move { me.connect(s).await });
                    }
                }
            }
            "before_agent_start" => {
                // The first prompt waits for servers whose tools are declared right away.
                if !self.waited_for_startup.swap(true, Ordering::SeqCst) {
                    let waiting: Vec<_> = self
                        .servers
                        .iter()
                        .filter(|s| {
                            s.entry.config.is_enabled()
                                && s.exposures().iter().any(|e| {
                                    matches!(e, McpExposure::Direct | McpExposure::Codemode)
                                })
                        })
                        .cloned()
                        .collect();
                    let wait = self.startup_wait;
                    let _ = tokio::time::timeout(wait, async {
                        for s in waiting {
                            s.wait_ready(wait).await;
                        }
                    })
                    .await;
                    for p in self.problems() {
                        self.host().log(&format!("Warning: {p}"));
                    }
                }
            }
            "session_shutdown" => self.close_all().await,
            _ => {}
        }
        Ok(Value::Null)
    }

    async fn execute_tool(
        &self,
        name: &str,
        _tool_call_id: &str,
        args: Value,
        _ctx: Value,
        on_update: ToolUpdateFn,
        cancel: CancellationToken,
    ) -> anyhow::Result<AgentToolResult> {
        match name {
            TOOL_SEARCH_TOOL => self.tool_search(&args).await,
            LIST_MCP_RESOURCES_TOOL | LIST_MCP_RESOURCE_TEMPLATES_TOOL | READ_MCP_RESOURCE_TOOL => {
                self.resource_tool(name, &args, cancel).await
            }
            _ => {
                let reg = self
                    .registered
                    .read()
                    .unwrap()
                    .iter()
                    .find(|r| r.def.name == name)
                    .cloned()
                    .ok_or_else(|| anyhow::anyhow!("Unknown MCP tool {name}"))?;
                self.call_mcp_tool(&reg, args, on_update, cancel).await
            }
        }
    }

    async fn execute_command(&self, _name: &str, args: &str, _ctx: Value) -> anyhow::Result<()> {
        let mut words = args.split_whitespace();
        let message = match (words.next(), words.next()) {
            (Some("reconnect"), Some(name)) => match self.server(name).cloned() {
                None => format!("Unknown MCP server: {name}"),
                Some(s) if !s.entry.config.is_enabled() => format!("MCP server {name} is disabled"),
                Some(s) => {
                    if let Some(c) = s.client.lock().unwrap().take() {
                        tokio::spawn(async move { c.close().await });
                    }
                    self.self_arc().connect(s.clone()).await;
                    format!("{name}: {}", s.state.lock().unwrap().describe())
                }
            },
            _ => self.status().await,
        };
        self.host()
            .request("pi/notify", json!({ "message": message, "level": "info" }))
            .await?;
        Ok(())
    }

    async fn shutdown(&self) {
        self.close_all().await;
    }
}

impl McpExtension {
    /// The extension as an `Arc` (it is always created as one; see [`McpExtension::load`]).
    fn self_arc(&self) -> Arc<McpExtension> {
        SELF_REGISTRY
            .lock()
            .unwrap()
            .iter()
            .filter_map(|w| w.upgrade())
            .find(|a| std::ptr::eq(Arc::as_ptr(a), self))
            .expect("McpExtension is registered")
    }

    /// Register the extension so background work can hold it (call once after creating it).
    pub fn register(self: &Arc<Self>) {
        let mut reg = SELF_REGISTRY.lock().unwrap();
        reg.retain(|w| w.strong_count() > 0);
        reg.push(Arc::downgrade(self));
    }

    async fn close_all(&self) {
        self.shutdown.cancel();
        for s in &self.servers {
            let client = s.client.lock().unwrap().take();
            if let Some(c) = client {
                c.close().await;
            }
        }
    }
}

static SELF_REGISTRY: std::sync::LazyLock<Mutex<Vec<std::sync::Weak<McpExtension>>>> =
    std::sync::LazyLock::new(|| Mutex::new(Vec::new()));

#[cfg(test)]
mod tests;
