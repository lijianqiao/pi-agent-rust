//! The MCP client (port of `packages/mcp/src/client.ts`).
//!
//! The client owns everything above framing: request ids and correlation, the `initialize`
//! handshake (or `server/discover` on the stateless revision), timeouts that progress notifications
//! re-arm, cancellation (`notifications/cancelled`), answering server requests (`ping`,
//! `roots/list`), notification listeners, and paginated lists.
//!
//! ```text
//!   McpClient ──send──▶ McpTransport (stdio / Streamable HTTP / in-memory)
//!       ▲                    │
//!       └── event loop ◀─────┘  TransportEvent::{Message, Error, Closed}
//! ```
//!
//! Not ported: `subscriptions/listen` streams of the stateless revision and MCP extension result
//! types (`upload_required`, …), which fail the request with an error.

use crate::jsonrpc::{error_codes, JsonRpcId, JsonRpcMessage, McpError};
use crate::stateless::{
    read_stateless_result, tool_header_bindings, tool_param_headers, validate_discover_result,
    with_stateless_meta, StatelessRequestMeta, StatelessResult, ToolHeaderBinding,
    HEADER_MISMATCH_ERROR_CODE, STATELESS_ERROR_CODES,
};
use crate::transports::{McpTransport, SendOptions, TransportEvent, TransportEvents};
use crate::types::{
    CallToolResult, Implementation, InitializeResult, McpProtocolMode, ProgressNotification,
    ReadResourceResult, Resource, ResourceTemplate, Root, ServerCapabilities, Tool,
    LATEST_PROTOCOL_VERSION, STATELESS_PROTOCOL_VERSION, SUPPORTED_PROTOCOL_VERSIONS,
};
use futures::future::BoxFuture;
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::{oneshot, Notify};
use tokio_util::sync::CancellationToken;

const DEFAULT_REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_LIST_PAGES: usize = 1_000;
/// Bounds `server/discover` after a rejected `initialize`: a legacy server that ignores the request
/// must not hold up the error.
const DISCOVER_AFTER_INITIALIZE_TIMEOUT: Duration = Duration::from_secs(10);
/// Rounds of input a server may ask for before one request completes.
const MAX_INPUT_ROUNDS: usize = 16;
/// Methods whose results may ask for input on the stateless revision.
const INPUT_METHODS: &[&str] = &["tools/call", "resources/read", "prompts/get"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClientState {
    Idle,
    Connecting,
    Connected,
    Closed,
}

pub type RequestHandler = Arc<
    dyn Fn(Option<Value>, CancellationToken) -> BoxFuture<'static, Result<Value, McpError>>
        + Send
        + Sync,
>;
pub type NotificationListener = Arc<dyn Fn(Option<&Value>) + Send + Sync>;
pub type CloseListener = Arc<dyn Fn() + Send + Sync>;
pub type ErrorListener = Arc<dyn Fn(&McpError) + Send + Sync>;
pub type ProgressFn = Arc<dyn Fn(&ProgressNotification) + Send + Sync>;

#[derive(Clone)]
pub struct McpClientOptions {
    pub client_info: Implementation,
    pub capabilities: Value,
    /// Version the `initialize` handshake asks for.
    pub protocol_version: String,
    pub protocol: McpProtocolMode,
    /// Servers on the stateless revision send log messages only for requests that name a level.
    pub log_level: Option<String>,
    pub request_timeout: Duration,
    /// Timeout of `initialize` / `server/discover`. Default: `request_timeout`.
    pub connect_timeout: Option<Duration>,
    pub roots: Option<Vec<Root>>,
}

impl McpClientOptions {
    pub fn new(name: impl Into<String>, version: impl Into<String>) -> Self {
        Self {
            client_info: Implementation {
                name: name.into(),
                version: version.into(),
                title: None,
            },
            capabilities: json!({}),
            protocol_version: LATEST_PROTOCOL_VERSION.into(),
            protocol: McpProtocolMode::Auto,
            log_level: None,
            request_timeout: DEFAULT_REQUEST_TIMEOUT,
            connect_timeout: None,
            roots: None,
        }
    }
}

/// Options for one request.
#[derive(Clone, Default)]
pub struct RequestOptions {
    pub cancel: Option<CancellationToken>,
    pub timeout: Option<Duration>,
    pub on_progress: Option<ProgressFn>,
}

impl RequestOptions {
    pub fn with_cancel(cancel: CancellationToken) -> Self {
        Self {
            cancel: Some(cancel),
            ..Default::default()
        }
    }
}

struct Pending {
    tx: oneshot::Sender<Result<Value, McpError>>,
    /// Cancelled once the request settles, so the transport does not dispatch it afterwards.
    send_cancel: CancellationToken,
    /// Re-arms the request's timeout (a progress notification arrived).
    rearm: Arc<Notify>,
    on_progress: Option<ProgressFn>,
    progress_token: Option<JsonRpcId>,
}

#[derive(Default)]
struct ServerFacts {
    info: Option<Implementation>,
    capabilities: Option<ServerCapabilities>,
    instructions: Option<String>,
    protocol_version: Option<String>,
}

struct Inner {
    options: McpClientOptions,
    meta: StatelessRequestMeta,
    state: Mutex<ClientState>,
    transport: Mutex<Option<Arc<dyn McpTransport>>>,
    next_id: AtomicI64,
    stateless: AtomicBool,
    facts: Mutex<ServerFacts>,
    pending: Mutex<HashMap<JsonRpcId, Pending>>,
    progress: Mutex<HashMap<JsonRpcId, JsonRpcId>>,
    incoming: Mutex<HashMap<JsonRpcId, CancellationToken>>,
    handlers: Mutex<HashMap<String, RequestHandler>>,
    listeners: Mutex<HashMap<String, Vec<(u64, NotificationListener)>>>,
    error_listeners: Mutex<Vec<(u64, ErrorListener)>>,
    close_listeners: Mutex<Vec<(u64, CloseListener)>>,
    next_listener: AtomicU64,
    /// `Mcp-Param-*` bindings of the tools last listed (stateless revision over HTTP).
    tool_headers: Mutex<HashMap<String, Vec<ToolHeaderBinding>>>,
}

/// A connection to one MCP server. Cheap to clone.
#[derive(Clone)]
pub struct McpClient {
    inner: Arc<Inner>,
}

fn invalid(message: impl Into<String>) -> McpError {
    McpError::invalid(message)
}

/// What a failed `initialize` tells about the server: `Some(true)` when the error has a code only the
/// stateless revision uses, `Some(false)` for other answered rejections, `None` for failures that are no
/// answer (timeouts, closed connections, authorization).
fn initialize_rejection(error: &McpError) -> Option<bool> {
    let code = match error {
        McpError::Rpc { code, .. } => Some(*code),
        McpError::Http {
            status: 400, body, ..
        } => crate::transports::http::json_rpc_error_in(body).map(|e| e.code),
        _ => return None,
    };
    if matches!(error, McpError::Http { .. }) && code.is_none() {
        return Some(false);
    }
    Some(code.is_some_and(|c| STATELESS_ERROR_CODES.contains(&c)))
}

impl McpClient {
    pub fn new(options: McpClientOptions) -> Self {
        let mut capabilities = options.capabilities.clone();
        if options.roots.is_some() {
            if let Some(obj) = capabilities.as_object_mut() {
                obj.entry("roots").or_insert(json!({}));
            }
        }
        let meta = StatelessRequestMeta {
            client_info: options.client_info.clone(),
            client_capabilities: capabilities,
            log_level: options.log_level.clone(),
        };
        let client = McpClient {
            inner: Arc::new(Inner {
                options: options.clone(),
                meta,
                state: Mutex::new(ClientState::Idle),
                transport: Mutex::new(None),
                next_id: AtomicI64::new(1),
                stateless: AtomicBool::new(false),
                facts: Mutex::new(ServerFacts::default()),
                pending: Mutex::new(HashMap::new()),
                progress: Mutex::new(HashMap::new()),
                incoming: Mutex::new(HashMap::new()),
                handlers: Mutex::new(HashMap::new()),
                listeners: Mutex::new(HashMap::new()),
                error_listeners: Mutex::new(Vec::new()),
                close_listeners: Mutex::new(Vec::new()),
                next_listener: AtomicU64::new(1),
                tool_headers: Mutex::new(HashMap::new()),
            }),
        };
        client.set_request_handler("ping", |_, _| async { Ok(json!({})) });
        if let Some(roots) = options.roots {
            client.set_request_handler("roots/list", move |_, _| {
                let roots = roots.clone();
                async move { Ok(json!({ "roots": roots })) }
            });
        }
        client
    }

    pub fn state(&self) -> ClientState {
        *self.inner.state.lock().unwrap()
    }
    pub fn server_info(&self) -> Option<Implementation> {
        self.inner.facts.lock().unwrap().info.clone()
    }
    pub fn server_capabilities(&self) -> Option<ServerCapabilities> {
        self.inner.facts.lock().unwrap().capabilities.clone()
    }
    pub fn instructions(&self) -> Option<String> {
        self.inner.facts.lock().unwrap().instructions.clone()
    }
    pub fn protocol_version(&self) -> Option<String> {
        self.inner.facts.lock().unwrap().protocol_version.clone()
    }
    pub fn is_stateless(&self) -> bool {
        self.inner.stateless.load(Ordering::SeqCst)
    }
    /// The last part of a local server's stderr.
    pub fn stderr_tail(&self) -> Option<String> {
        self.inner.transport.lock().unwrap().as_ref()?.stderr_tail()
    }

    /// Answer requests of `method` from the server (also input requests of the stateless revision).
    pub fn set_request_handler<F, Fut>(&self, method: &str, handler: F)
    where
        F: Fn(Option<Value>, CancellationToken) -> Fut + Send + Sync + 'static,
        Fut: std::future::Future<Output = Result<Value, McpError>> + Send + 'static,
    {
        let h: RequestHandler = Arc::new(move |p, c| Box::pin(handler(p, c)));
        self.inner
            .handlers
            .lock()
            .unwrap()
            .insert(method.to_string(), h);
    }

    /// Listen to notifications of `method`. Returns an id for [`McpClient::off`].
    pub fn on_notification(
        &self,
        method: &str,
        listener: impl Fn(Option<&Value>) + Send + Sync + 'static,
    ) -> u64 {
        let id = self.inner.next_listener.fetch_add(1, Ordering::SeqCst);
        self.inner
            .listeners
            .lock()
            .unwrap()
            .entry(method.to_string())
            .or_default()
            .push((id, Arc::new(listener)));
        id
    }

    pub fn on_error(&self, listener: impl Fn(&McpError) + Send + Sync + 'static) -> u64 {
        let id = self.inner.next_listener.fetch_add(1, Ordering::SeqCst);
        self.inner
            .error_listeners
            .lock()
            .unwrap()
            .push((id, Arc::new(listener)));
        id
    }

    /// Called once when the connection closes, whether the transport dropped or `close()` was called.
    pub fn on_close(&self, listener: impl Fn() + Send + Sync + 'static) -> u64 {
        let id = self.inner.next_listener.fetch_add(1, Ordering::SeqCst);
        self.inner
            .close_listeners
            .lock()
            .unwrap()
            .push((id, Arc::new(listener)));
        id
    }

    /// Remove a listener added with one of the `on_*` methods.
    pub fn off(&self, id: u64) {
        for list in self.inner.listeners.lock().unwrap().values_mut() {
            list.retain(|(i, _)| *i != id);
        }
        self.inner
            .error_listeners
            .lock()
            .unwrap()
            .retain(|(i, _)| *i != id);
        self.inner
            .close_listeners
            .lock()
            .unwrap()
            .retain(|(i, _)| *i != id);
    }

    /// Connect over `transport`. Returns what the server reported about itself; for servers on the
    /// stateless revision, a result in the shape of `initialize` built from `server/discover`.
    pub async fn connect(
        &self,
        transport: Arc<dyn McpTransport>,
    ) -> Result<InitializeResult, McpError> {
        {
            let mut st = self.inner.state.lock().unwrap();
            if *st != ClientState::Idle {
                return Err(McpError::other(format!(
                    "Cannot connect MCP client in {st:?} state"
                )));
            }
            *st = ClientState::Connecting;
        }
        *self.inner.transport.lock().unwrap() = Some(transport.clone());
        let result = async {
            let events = transport.start().await?;
            tokio::spawn(event_loop(Arc::downgrade(&self.inner), events));
            if self.inner.options.protocol == McpProtocolMode::Stateless {
                self.discover(&transport, self.connect_timeout()).await
            } else {
                self.initialize_or_discover(&transport).await
            }
        }
        .await;
        match result {
            Ok(r) => {
                *self.inner.state.lock().unwrap() = ClientState::Connected;
                Ok(r)
            }
            Err(e) => {
                self.close().await;
                Err(e)
            }
        }
    }

    fn connect_timeout(&self) -> Duration {
        self.inner
            .options
            .connect_timeout
            .unwrap_or(self.inner.options.request_timeout)
    }

    /// `initialize` first, so servers of every earlier revision see what they always saw. Only a
    /// server that rejects it is asked with `server/discover`.
    async fn initialize_or_discover(
        &self,
        transport: &Arc<dyn McpTransport>,
    ) -> Result<InitializeResult, McpError> {
        let error = match self.initialize(transport).await {
            Ok(r) => return Ok(r),
            Err(InitError::StatelessAnswer) => None,
            Err(InitError::Failed(e)) => Some(e),
        };
        let stateless_proof = match &error {
            None => true,
            Some(e) => match initialize_rejection(e) {
                None => return Err(error.unwrap()),
                Some(s) => s,
            },
        };
        let timeout = if stateless_proof {
            self.connect_timeout()
        } else {
            self.connect_timeout()
                .min(DISCOVER_AFTER_INITIALIZE_TIMEOUT)
        };
        match self.discover(transport, timeout).await {
            Ok(r) => Ok(r),
            Err(discover_error) => {
                let answered = matches!(discover_error, McpError::Rpc { .. });
                if stateless_proof && !answered && !discover_error.is_connection_lost() {
                    return Err(discover_error);
                }
                let rejection = error.unwrap_or_else(|| {
                    McpError::other(
                        "MCP server answered initialize with the stateless protocol revision",
                    )
                });
                let message = if stateless_proof && answered {
                    discover_error.to_string()
                } else {
                    rejection.to_string()
                };
                Err(McpError::InitializeRejected {
                    message,
                    rejection: Box::new(rejection),
                    discover_error: Box::new(discover_error),
                })
            }
        }
    }

    async fn initialize(
        &self,
        transport: &Arc<dyn McpTransport>,
    ) -> Result<InitializeResult, InitError> {
        let params = json!({
            "protocolVersion": self.inner.options.protocol_version,
            "capabilities": self.inner.meta.client_capabilities,
            "clientInfo": self.inner.meta.client_info,
        });
        let opts = RequestOptions {
            timeout: Some(self.connect_timeout()),
            ..Default::default()
        };
        let value = self
            .request_internal("initialize", Some(params), &opts, true, Vec::new())
            .await
            .map_err(InitError::Failed)?;
        let result: InitializeResult = serde_json::from_value(value)
            .map_err(|_| InitError::Failed(invalid("Invalid MCP initialize result")))?;
        if result.protocol_version == STATELESS_PROTOCOL_VERSION {
            return Err(InitError::StatelessAnswer);
        }
        if !SUPPORTED_PROTOCOL_VERSIONS.contains(&result.protocol_version.as_str()) {
            return Err(InitError::Failed(McpError::other(format!(
                "MCP server selected unsupported protocol version {}",
                result.protocol_version
            ))));
        }
        {
            let mut f = self.inner.facts.lock().unwrap();
            f.protocol_version = Some(result.protocol_version.clone());
            f.info = Some(result.server_info.clone());
            f.capabilities = Some(result.capabilities.clone());
            f.instructions = result.instructions.clone();
        }
        transport.set_protocol_version(&result.protocol_version);
        self.notify_internal("notifications/initialized", None, true)
            .await
            .map_err(InitError::Failed)?;
        Ok(result)
    }

    /// Speak the stateless revision: no handshake, `server/discover` tells what the server offers.
    async fn discover(
        &self,
        transport: &Arc<dyn McpTransport>,
        timeout: Duration,
    ) -> Result<InitializeResult, McpError> {
        self.inner.stateless.store(true, Ordering::SeqCst);
        transport.set_protocol_version(STATELESS_PROTOCOL_VERSION);
        let opts = RequestOptions {
            timeout: Some(timeout),
            ..Default::default()
        };
        let value = self
            .request_internal("server/discover", None, &opts, true, Vec::new())
            .await?;
        let d = validate_discover_result(&value)?;
        if !d
            .supported_versions
            .iter()
            .any(|v| v == STATELESS_PROTOCOL_VERSION)
        {
            return Err(McpError::other(format!(
                "MCP server supports none of this client's protocol versions: {}",
                d.supported_versions.join(", ")
            )));
        }
        let mut f = self.inner.facts.lock().unwrap();
        f.protocol_version = Some(STATELESS_PROTOCOL_VERSION.into());
        f.info = d.server_info.clone();
        f.capabilities = Some(d.capabilities.clone());
        f.instructions = d.instructions.clone();
        Ok(InitializeResult {
            protocol_version: STATELESS_PROTOCOL_VERSION.into(),
            capabilities: d.capabilities,
            server_info: d.server_info.unwrap_or(Implementation {
                name: String::new(),
                version: String::new(),
                title: None,
            }),
            instructions: d.instructions,
        })
    }

    /// Send a request on the connection and wait for its result.
    pub async fn request(
        &self,
        method: &str,
        params: Option<Value>,
        options: &RequestOptions,
    ) -> Result<Value, McpError> {
        self.request_connected(method, params, options, Vec::new())
            .await
    }

    pub async fn notify(&self, method: &str, params: Option<Value>) -> Result<(), McpError> {
        self.notify_internal(method, params, false).await
    }

    /// Check that the server answers (`server/discover` on the stateless revision, which has no `ping`).
    pub async fn ping(&self, options: &RequestOptions) -> Result<(), McpError> {
        let method = if self.is_stateless() {
            "server/discover"
        } else {
            "ping"
        };
        self.request(method, None, options).await.map(|_| ())
    }

    /// Every tool, following `nextCursor` through all pages.
    pub async fn list_tools(&self, options: &RequestOptions) -> Result<Vec<Tool>, McpError> {
        let items = self
            .list_all(
                "tools/list",
                "tools",
                |t| {
                    t.get("name").is_some_and(Value::is_string)
                        && t.get("inputSchema").is_some_and(Value::is_object)
                },
                options,
            )
            .await?;
        let mut tools = Vec::new();
        for item in items {
            tools.push(
                serde_json::from_value::<Tool>(item)
                    .map_err(|_| invalid("Invalid entry in MCP tools/list result"))?,
            );
        }
        let sends_headers = self
            .inner
            .transport
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|t| t.sends_headers());
        if !self.is_stateless() || !sends_headers {
            return Ok(tools);
        }
        let mut kept = Vec::new();
        let mut headers = HashMap::new();
        for tool in tools {
            match tool_header_bindings(&tool.input_schema) {
                Err(reason) => self.emit_error(&McpError::other(format!(
                    "Excluded MCP tool \"{}\": {reason}",
                    tool.name
                ))),
                Ok(b) => {
                    if !b.is_empty() {
                        headers.insert(tool.name.clone(), b);
                    }
                    kept.push(tool);
                }
            }
        }
        *self.inner.tool_headers.lock().unwrap() = headers;
        Ok(kept)
    }

    /// Every resource, following `nextCursor` through all pages.
    pub async fn list_resources(
        &self,
        options: &RequestOptions,
    ) -> Result<Vec<Resource>, McpError> {
        let items = self
            .list_all(
                "resources/list",
                "resources",
                |r| {
                    r.get("uri").is_some_and(Value::is_string)
                        && r.get("name").is_none_or(Value::is_string)
                },
                options,
            )
            .await?;
        items
            .into_iter()
            .map(|mut r| {
                // `name` is required by the spec, but some servers omit it; the URI stands in.
                if r.get("name").is_none() {
                    let uri = r["uri"].clone();
                    r["name"] = uri;
                }
                serde_json::from_value(r)
                    .map_err(|_| invalid("Invalid entry in MCP resources/list result"))
            })
            .collect()
    }

    pub async fn list_resource_templates(
        &self,
        options: &RequestOptions,
    ) -> Result<Vec<ResourceTemplate>, McpError> {
        let items = self
            .list_all(
                "resources/templates/list",
                "resourceTemplates",
                |r| {
                    r.get("uriTemplate").is_some_and(Value::is_string)
                        && r.get("name").is_none_or(Value::is_string)
                },
                options,
            )
            .await?;
        items
            .into_iter()
            .map(|mut r| {
                if r.get("name").is_none() {
                    let uri = r["uriTemplate"].clone();
                    r["name"] = uri;
                }
                serde_json::from_value(r)
                    .map_err(|_| invalid("Invalid entry in MCP resources/templates/list result"))
            })
            .collect()
    }

    pub async fn read_resource(
        &self,
        uri: &str,
        options: &RequestOptions,
    ) -> Result<ReadResourceResult, McpError> {
        let v = self
            .request("resources/read", Some(json!({ "uri": uri })), options)
            .await?;
        let ok = v
            .get("contents")
            .and_then(Value::as_array)
            .is_some_and(|c| {
                c.iter().all(|x| {
                    x.get("uri").is_some_and(Value::is_string)
                        && (x.get("text").is_some_and(Value::is_string)
                            || x.get("blob").is_some_and(Value::is_string))
                })
            });
        if !ok {
            return Err(invalid("Invalid MCP resources/read result"));
        }
        serde_json::from_value(v).map_err(|_| invalid("Invalid MCP resources/read result"))
    }

    /// Call a tool. On the stateless revision, arguments marked `x-mcp-header` also go into
    /// `Mcp-Param-*` headers; on a header mismatch the tools are listed again and the call retried once.
    pub async fn call_tool(
        &self,
        name: &str,
        args: Option<Value>,
        options: &RequestOptions,
    ) -> Result<CallToolResult, McpError> {
        let mut params = json!({ "name": name });
        if let Some(a) = &args {
            params["arguments"] = a.clone();
        }
        let call = || async {
            let headers = self
                .inner
                .tool_headers
                .lock()
                .unwrap()
                .get(name)
                .map(|b| tool_param_headers(b, args.as_ref()))
                .unwrap_or_default();
            let v = self
                .request_connected("tools/call", Some(params.clone()), options, headers)
                .await?;
            if !v.is_object() || v.get("content").is_some_and(|c| !c.is_array()) {
                return Err(invalid("Invalid MCP tools/call result"));
            }
            serde_json::from_value::<CallToolResult>(v)
                .map_err(|e| invalid(format!("Invalid MCP tools/call result: {e}")))
        };
        match call().await {
            Err(e) if self.is_stateless() && e.code() == Some(HEADER_MISMATCH_ERROR_CODE) => {
                self.list_tools(&RequestOptions {
                    cancel: options.cancel.clone(),
                    ..Default::default()
                })
                .await?;
                call().await
            }
            other => other,
        }
    }

    pub async fn close(&self) {
        let transport = self.inner.transport.lock().unwrap().take();
        self.inner.mark_closed(McpError::closed());
        if let Some(t) = transport {
            t.close().await;
        }
    }

    async fn list_all(
        &self,
        method: &str,
        key: &str,
        is_item: impl Fn(&Value) -> bool,
        options: &RequestOptions,
    ) -> Result<Vec<Value>, McpError> {
        let mut items = Vec::new();
        let mut seen = HashSet::new();
        let mut cursor: Option<String> = None;
        for _ in 0..MAX_LIST_PAGES {
            let params = cursor.as_ref().map(|c| json!({ "cursor": c }));
            let page = self.request(method, params, options).await?;
            let list = page
                .get(key)
                .and_then(Value::as_array)
                .ok_or_else(|| invalid(format!("Invalid MCP {method} result")))?;
            for item in list {
                if !item.is_object() || !is_item(item) {
                    return Err(invalid(format!("Invalid entry in MCP {method} result")));
                }
                items.push(item.clone());
            }
            // Some servers end pagination with `null` or `""` instead of omitting the cursor.
            match page.get("nextCursor") {
                None | Some(Value::Null) => return Ok(items),
                Some(Value::String(s)) if s.is_empty() => return Ok(items),
                Some(Value::String(s)) => {
                    if !seen.insert(s.clone()) {
                        return Err(McpError::other(format!(
                            "MCP {method} returned duplicate cursor: {s}"
                        )));
                    }
                    cursor = Some(s.clone());
                }
                Some(_) => return Err(invalid(format!("Invalid MCP {method} cursor"))),
            }
        }
        Err(McpError::other(format!(
            "MCP {method} exceeded {MAX_LIST_PAGES} pages"
        )))
    }

    /// A request on the connection. On the stateless revision a result that asks for input is
    /// answered with the request handlers and the request sent again, until it completes.
    async fn request_connected(
        &self,
        method: &str,
        params: Option<Value>,
        options: &RequestOptions,
        headers: Vec<(String, String)>,
    ) -> Result<Value, McpError> {
        if !self.is_stateless() {
            return self
                .request_internal(method, params, options, false, headers)
                .await;
        }
        let mut input = Map::new();
        for round in 0.. {
            let mut p = params
                .clone()
                .and_then(|p| p.as_object().cloned())
                .unwrap_or_default();
            p.extend(input.clone());
            let p = (!p.is_empty() || params.is_some()).then_some(Value::Object(p));
            let value = self
                .request_internal(method, p, options, false, headers.clone())
                .await?;
            match read_stateless_result(method, value)? {
                StatelessResult::Complete(v) => return Ok(v),
                StatelessResult::Extension { result_type, .. } => {
                    return Err(invalid(format!(
                        "Unsupported MCP {method} result type: {result_type}"
                    )))
                }
                StatelessResult::InputRequired {
                    input_requests,
                    request_state,
                } => {
                    if round + 1 >= MAX_INPUT_ROUNDS {
                        return Err(McpError::other(format!(
                            "MCP {method} still asks for input after {MAX_INPUT_ROUNDS} rounds"
                        )));
                    }
                    if !INPUT_METHODS.contains(&method) {
                        return Err(McpError::other(format!(
                            "MCP {method} result asks for input, which it may not"
                        )));
                    }
                    let cancel = options.cancel.clone().unwrap_or_default();
                    let mut responses = Map::new();
                    for (key, req) in input_requests {
                        let handler = self
                            .inner
                            .handlers
                            .lock()
                            .unwrap()
                            .get(&req.method)
                            .cloned();
                        let Some(handler) = handler else {
                            return Err(McpError::other(format!(
                                "MCP server asked for input this client does not provide: {}",
                                req.method
                            )));
                        };
                        responses.insert(key, handler(req.params, cancel.clone()).await?);
                    }
                    input = Map::new();
                    input.insert("inputResponses".into(), Value::Object(responses));
                    if let Some(s) = request_state {
                        input.insert("requestState".into(), json!(s));
                    }
                }
            }
        }
        unreachable!()
    }

    fn require_transport(&self, allow_connecting: bool) -> Result<Arc<dyn McpTransport>, McpError> {
        let st = *self.inner.state.lock().unwrap();
        let t = self.inner.transport.lock().unwrap().clone();
        match t {
            Some(t)
                if st == ClientState::Connected
                    || (allow_connecting && st == ClientState::Connecting) =>
            {
                Ok(t)
            }
            _ => Err(McpError::ConnectionClosed(
                format!("MCP client is {st:?}").to_lowercase(),
            )),
        }
    }

    /// The core of a request: a new id, a pending entry, the send, then wait for the answer, the
    /// timeout (re-armed by progress) or cancellation (which tells the server).
    async fn request_internal(
        &self,
        method: &str,
        params: Option<Value>,
        options: &RequestOptions,
        allow_connecting: bool,
        headers: Vec<(String, String)>,
    ) -> Result<Value, McpError> {
        let transport = self.require_transport(allow_connecting)?;
        let cancel = options.cancel.clone().unwrap_or_default();
        if cancel.is_cancelled() {
            return Err(McpError::aborted());
        }
        let id = JsonRpcId::Num(self.inner.next_id.fetch_add(1, Ordering::SeqCst));
        let progress_token = options.on_progress.as_ref().map(|_| id.clone());

        // 1. Params: stateless metadata, then the progress token in `_meta`.
        let mut params = if self.is_stateless() {
            Some(with_stateless_meta(params.as_ref(), &self.inner.meta))
        } else {
            params
        };
        if let Some(token) = &progress_token {
            let p = params.get_or_insert_with(|| json!({}));
            if let Some(obj) = p.as_object_mut() {
                let meta = obj.entry("_meta").or_insert_with(|| json!({}));
                if !meta.is_object() {
                    *meta = json!({});
                }
                meta["progressToken"] = token.to_value();
            }
        }

        // 2. Register before sending, so a fast answer finds its entry.
        let (tx, rx) = oneshot::channel();
        let send_cancel = CancellationToken::new();
        let rearm = Arc::new(Notify::new());
        {
            let mut pending = self.inner.pending.lock().unwrap();
            pending.insert(
                id.clone(),
                Pending {
                    tx,
                    send_cancel: send_cancel.clone(),
                    rearm: rearm.clone(),
                    on_progress: options.on_progress.clone(),
                    progress_token: progress_token.clone(),
                },
            );
            if let Some(t) = &progress_token {
                self.inner
                    .progress
                    .lock()
                    .unwrap()
                    .insert(t.clone(), id.clone());
            }
        }
        struct PendingGuard<'a>(&'a Inner, &'a JsonRpcId);
        impl Drop for PendingGuard<'_> {
            fn drop(&mut self) {
                self.0.settle(self.1, Err(McpError::aborted()));
            }
        }
        let _guard = PendingGuard(&self.inner, &id);

        // 3. Send in the background; a failed send fails the request.
        let message = JsonRpcMessage::request(id.clone(), method, params);
        let weak = Arc::downgrade(&self.inner);
        let send_id = id.clone();
        tokio::spawn(async move {
            let r = transport
                .send(
                    message,
                    SendOptions {
                        cancel: Some(send_cancel),
                        headers,
                    },
                )
                .await;
            if let (Err(e), Some(inner)) = (r, weak.upgrade()) {
                inner.settle(&send_id, Err(e));
            }
        });

        // 4. Wait. `initialize` may not be cancelled per the spec.
        let cancellable = method != "initialize";
        let timeout = options
            .timeout
            .unwrap_or(self.inner.options.request_timeout);
        let mut rx = rx;
        loop {
            tokio::select! {
                r = &mut rx => return r.unwrap_or_else(|_| Err(McpError::closed())),
                _ = cancel.cancelled() => {
                    self.inner.cancel_pending(&id, McpError::aborted(), cancellable, "Aborted").await;
                    return Err(McpError::aborted());
                }
                _ = rearm.notified() => continue,
                _ = tokio::time::sleep(timeout), if !timeout.is_zero() => {
                    let ms = timeout.as_millis() as u64;
                    self.inner.cancel_pending(&id, McpError::Timeout(ms), cancellable, "Request timed out").await;
                    return Err(McpError::Timeout(ms));
                }
            }
        }
    }

    async fn notify_internal(
        &self,
        method: &str,
        params: Option<Value>,
        allow_connecting: bool,
    ) -> Result<(), McpError> {
        self.require_transport(allow_connecting)?
            .send(
                JsonRpcMessage::notification(method, params),
                SendOptions::default(),
            )
            .await
    }

    fn emit_error(&self, error: &McpError) {
        self.inner.emit_error(error);
    }
}

enum InitError {
    /// `initialize` was answered with the stateless revision, which has no handshake.
    StatelessAnswer,
    Failed(McpError),
}

/// Reads the transport's events until it closes. Holds the client weakly, so dropping every
/// `McpClient` ends it.
async fn event_loop(inner: std::sync::Weak<Inner>, mut events: TransportEvents) {
    while let Some(event) = events.recv().await {
        let Some(inner) = inner.upgrade() else { return };
        match event {
            TransportEvent::Message(m) => inner.handle_message(m),
            // Transport errors are reported only; pending requests fail when the transport closes.
            TransportEvent::Error(e) => inner.emit_error(&e),
            TransportEvent::Closed => {
                inner.mark_closed(McpError::closed());
                return;
            }
        }
    }
    if let Some(inner) = inner.upgrade() {
        inner.mark_closed(McpError::closed());
    }
}

impl Inner {
    fn settle(&self, id: &JsonRpcId, result: Result<Value, McpError>) -> bool {
        let Some(p) = self.pending.lock().unwrap().remove(id) else {
            return false;
        };
        if let Some(t) = &p.progress_token {
            self.progress.lock().unwrap().remove(t);
        }
        p.send_cancel.cancel();
        let _ = p.tx.send(result);
        true
    }

    async fn cancel_pending(
        &self,
        id: &JsonRpcId,
        error: McpError,
        notify_server: bool,
        reason: &str,
    ) {
        if !self.settle(id, Err(error)) || !notify_server {
            return;
        }
        let transport = self.transport.lock().unwrap().clone();
        if let Some(t) = transport {
            let msg = JsonRpcMessage::notification(
                "notifications/cancelled",
                Some(json!({ "requestId": id.to_value(), "reason": reason })),
            );
            // 取消通知仅尽力投递，不能让已到期的请求继续排队等写锁。
            if let Ok(Err(e)) = tokio::time::timeout(
                Duration::from_millis(100),
                t.send(msg, SendOptions::default()),
            )
            .await
            {
                self.emit_error(&e);
            }
        }
    }

    fn handle_message(self: &Arc<Self>, message: JsonRpcMessage) {
        match message {
            JsonRpcMessage::Response(r) => {
                let id = r.id.clone().normalize_own();
                let result = r.result.map_err(McpError::from);
                if !self.settle(&id, result) {
                    self.emit_error(&McpError::other(format!(
                        "Received response for unknown MCP request {}",
                        r.id.to_value()
                    )));
                }
            }
            JsonRpcMessage::Request(req) => {
                let inner = self.clone();
                tokio::spawn(async move { inner.handle_request(req).await });
            }
            JsonRpcMessage::Notification(n) => {
                self.handle_notification(&n.method, n.params.as_ref())
            }
        }
    }

    async fn handle_request(&self, req: crate::jsonrpc::JsonRpcRequest) {
        let Some(transport) = self.transport.lock().unwrap().clone() else {
            return;
        };
        let handler = self.handlers.lock().unwrap().get(&req.method).cloned();
        let response = match handler {
            None => Err(McpError::rpc(
                error_codes::METHOD_NOT_FOUND,
                format!("Method not found: {}", req.method),
            )),
            Some(h) => {
                let cancel = CancellationToken::new();
                self.incoming
                    .lock()
                    .unwrap()
                    .insert(req.id.clone(), cancel.clone());
                let r = h(req.params.clone(), cancel).await;
                self.incoming.lock().unwrap().remove(&req.id);
                r
            }
        };
        let msg = JsonRpcMessage::Response(crate::jsonrpc::JsonRpcResponse {
            id: req.id,
            result: response.map_err(|e| e.to_error_object()),
        });
        if let Err(e) = transport.send(msg, SendOptions::default()).await {
            self.emit_error(&e);
        }
    }

    fn handle_notification(&self, method: &str, params: Option<&Value>) {
        match method {
            "notifications/progress" => self.handle_progress(params),
            // Servers cancel requests they sent.
            "notifications/cancelled" => {
                if let Some(id) = params
                    .and_then(|p| p.get("requestId"))
                    .and_then(JsonRpcId::from_value)
                {
                    if let Some(c) = self.incoming.lock().unwrap().get(&id) {
                        c.cancel();
                    }
                }
            }
            _ => {}
        }
        let listeners: Vec<_> = self
            .listeners
            .lock()
            .unwrap()
            .get(method)
            .map(|l| l.iter().map(|(_, f)| f.clone()).collect())
            .unwrap_or_default();
        for l in listeners {
            l(params);
        }
    }

    fn handle_progress(&self, params: Option<&Value>) {
        let Some(p) = params else { return };
        let Ok(progress) = serde_json::from_value::<ProgressNotification>(p.clone()) else {
            return;
        };
        let Some(token) = JsonRpcId::from_value(&progress.progress_token) else {
            return;
        };
        let Some(request_id) = self
            .progress
            .lock()
            .unwrap()
            .get(&token.normalize_own())
            .cloned()
        else {
            return;
        };
        let (rearm, on_progress) = match self.pending.lock().unwrap().get(&request_id) {
            Some(e) => (e.rearm.clone(), e.on_progress.clone()),
            None => return,
        };
        rearm.notify_one();
        if let Some(f) = on_progress {
            f(&progress);
        }
    }

    /// Idempotent: fails in-flight requests, aborts server requests being served, flips the state.
    fn mark_closed(&self, error: McpError) {
        let was_closed = {
            let mut st = self.state.lock().unwrap();
            let was = *st == ClientState::Closed;
            *st = ClientState::Closed;
            was
        };
        let ids: Vec<_> = self.pending.lock().unwrap().keys().cloned().collect();
        for id in ids {
            self.settle(&id, Err(error.clone()));
        }
        for (_, c) in self.incoming.lock().unwrap().drain() {
            c.cancel();
        }
        if was_closed {
            return;
        }
        let listeners: Vec<_> = self
            .close_listeners
            .lock()
            .unwrap()
            .iter()
            .map(|(_, f)| f.clone())
            .collect();
        for l in listeners {
            l();
        }
    }

    fn emit_error(&self, error: &McpError) {
        let listeners: Vec<_> = self
            .error_listeners
            .lock()
            .unwrap()
            .iter()
            .map(|(_, f)| f.clone())
            .collect();
        for l in listeners {
            l(error);
        }
    }
}

#[cfg(test)]
mod tests;
