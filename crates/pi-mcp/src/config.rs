//! The `mcp.json` configuration the coding agent shares with other MCP clients.
//!
//! ```json
//! {
//!   "mcpServers": {
//!     "filesystem": { "command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "."] },
//!     "docs": { "url": "https://example.com/mcp", "headers": { "Authorization": "Bearer ${DOCS_TOKEN}" } }
//!   }
//! }
//! ```
//!
//! Servers are read from `mcp.json` in the agent directory and, for trusted projects, from
//! `<project>/.pi/mcp.json` ([`McpConfig::load_layered`]). Project entries replace global entries with
//! the same name; a project entry without `command`, `url`, or `type` overrides only `enabled`,
//! `exposure`, and `toolExposure` of the global server with the same name.
//!
//! Values of `env`, `headers` and `oauth.clientSecret` may reference environment variables (`${NAME}`,
//! `$NAME`) or run a command (`!command`); see [`resolve_config_value`]. They are resolved when a server
//! is connected, not when the file is loaded.

use crate::types::{McpProtocolMode, STATELESS_PROTOCOL_VERSION};
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// Directory of project configuration (`<project>/.pi/mcp.json`).
pub const CONFIG_DIR_NAME: &str = ".pi";

/// Default per-request timeout of a server, in seconds.
pub const DEFAULT_TIMEOUT_SECONDS: f64 = 60.0;

/// The fields a project entry without `command`, `url`, or `type` may override.
pub const OVERRIDE_KEYS: &[&str] = &["enabled", "exposure", "toolExposure"];

/// How a server's tools reach the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum McpExposure {
    /// Callable from codemode scripts, but not declared to the model (default).
    #[default]
    Codemode,
    /// Not declared until `tool_search` loads it; then called directly.
    Deferred,
    /// Declared to the model like a built-in tool.
    Direct,
    /// Omitted from direct, deferred and codemode tool registries.
    Hidden,
}

impl McpExposure {
    pub const ALL: [McpExposure; 4] = [Self::Codemode, Self::Deferred, Self::Direct, Self::Hidden];

    /// Parse an exposure name, resolving the alias `codemode-deferred`.
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "codemode" | "codemode-deferred" => Some(Self::Codemode),
            "deferred" => Some(Self::Deferred),
            "direct" => Some(Self::Direct),
            "hidden" => Some(Self::Hidden),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Codemode => "codemode",
            Self::Deferred => "deferred",
            Self::Direct => "direct",
            Self::Hidden => "hidden",
        }
    }
}

/// How a server is reached.
#[derive(Debug, Clone, PartialEq)]
pub enum McpTransportConfig {
    /// A local program that speaks MCP over stdin and stdout.
    Stdio {
        command: String,
        args: Vec<String>,
        env: Vec<(String, String)>,
        cwd: Option<String>,
    },
    /// A Streamable HTTP endpoint.
    Http {
        url: String,
        headers: Vec<(String, String)>,
        /// OAuth client settings, validated but used only by an application's auth provider.
        oauth: Option<Value>,
        /// `auth.provider`: send the credential of a pi provider as a bearer token.
        auth_provider: Option<String>,
    },
}

/// One validated server entry.
#[derive(Debug, Clone, PartialEq)]
pub struct McpServerConfig {
    pub transport: McpTransportConfig,
    pub description: Option<String>,
    pub enabled: Option<bool>,
    /// Per-request timeout in seconds.
    pub timeout: Option<f64>,
    pub protocol: Option<McpProtocolMode>,
    pub exposure: Option<McpExposure>,
    /// Exposure of single tools: exact names or `*` patterns, in file order.
    pub tool_exposure: Vec<(String, McpExposure)>,
    /// The entry as given, with exposure aliases resolved; unknown fields are kept.
    pub raw: Map<String, Value>,
}

impl McpServerConfig {
    pub fn is_enabled(&self) -> bool {
        self.enabled != Some(false)
    }

    pub fn is_http(&self) -> bool {
        matches!(self.transport, McpTransportConfig::Http { .. })
    }

    pub fn timeout_ms(&self) -> u64 {
        (self.timeout.unwrap_or(DEFAULT_TIMEOUT_SECONDS) * 1000.0) as u64
    }

    /// The server's URL, for HTTP servers.
    pub fn url(&self) -> Option<&str> {
        match &self.transport {
            McpTransportConfig::Http { url, .. } => Some(url),
            _ => None,
        }
    }

    /// The `auth.provider` of an HTTP server.
    pub fn auth_provider(&self) -> Option<&str> {
        match &self.transport {
            McpTransportConfig::Http { auth_provider, .. } => auth_provider.as_deref(),
            _ => None,
        }
    }

    /// HTTP servers authenticate with OAuth unless the config supplies an `Authorization` header or `auth`.
    pub fn uses_oauth(&self) -> bool {
        match &self.transport {
            McpTransportConfig::Http {
                headers,
                auth_provider,
                ..
            } => {
                auth_provider.is_none()
                    && !headers
                        .iter()
                        .any(|(k, _)| k.eq_ignore_ascii_case("authorization"))
            }
            _ => false,
        }
    }

    /// Exposure of one tool: its `toolExposure` entry (exact name first, then the first matching
    /// pattern), else the server's `exposure`.
    pub fn tool_exposure_of(&self, tool_name: &str) -> McpExposure {
        if let Some((_, e)) = self.tool_exposure.iter().find(|(k, _)| k == tool_name) {
            return *e;
        }
        for (pattern, exposure) in &self.tool_exposure {
            if pattern.contains('*') && glob_match(pattern, tool_name) {
                return *exposure;
            }
        }
        self.exposure.unwrap_or_default()
    }
}

/// Exposure of one tool of a server (see [`McpServerConfig::tool_exposure_of`]).
pub fn get_mcp_tool_exposure(config: &McpServerConfig, tool_name: &str) -> McpExposure {
    config.tool_exposure_of(tool_name)
}

/// `*` matches any characters (including none); everything else matches itself.
pub fn glob_match(pattern: &str, text: &str) -> bool {
    let parts: Vec<&str> = pattern.split('*').collect();
    if parts.len() == 1 {
        return pattern == text;
    }
    let mut rest = text;
    let first = parts[0];
    if !rest.starts_with(first) {
        return false;
    }
    rest = &rest[first.len()..];
    let last = parts[parts.len() - 1];
    for part in &parts[1..parts.len() - 1] {
        match rest.find(part) {
            Some(i) => rest = &rest[i + part.len()..],
            None => return false,
        }
    }
    rest.len() >= last.len() && rest.ends_with(last)
}

/// Where an entry came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum McpConfigScope {
    Global,
    Project,
    /// Registered by an extension; changes are not saved.
    Extension,
}

/// A configured server.
#[derive(Debug, Clone, PartialEq)]
pub struct McpServerEntry {
    pub name: String,
    pub config: McpServerConfig,
    /// Config file that defined the entry, or the extension that registered it.
    pub source: String,
    pub scope: McpConfigScope,
    /// Project `mcp.json` with an override of this global server's `enabled`, `exposure`, or `toolExposure`.
    pub override_path: Option<PathBuf>,
}

/// Loaded configuration: servers in file order, invalid entries reported in `errors` and skipped.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct McpConfig {
    pub servers: Vec<McpServerEntry>,
    /// Activate the codemode tool when `codemode` servers connect. Default: true.
    pub auto_enable_codemode: Option<bool>,
    pub errors: Vec<String>,
    /// The project `mcp.json` when the project is trusted.
    pub project_config: Option<PathBuf>,
}

fn strip_bom(text: &str) -> &str {
    text.strip_prefix('\u{feff}').unwrap_or(text)
}

impl McpConfig {
    /// Load one `mcp.json` (missing file: no servers). Disabled servers are included.
    pub fn load(path: impl AsRef<Path>) -> McpConfig {
        let mut config = McpConfig::default();
        config.read_file(path.as_ref(), McpConfigScope::Global);
        config
    }

    /// Parse the text of one `mcp.json`. `source` names it in errors.
    pub fn parse_str(text: &str, source: &str) -> McpConfig {
        let mut config = McpConfig::default();
        config.read_text(text, source, McpConfigScope::Global);
        config
    }

    /// Load the global `<agent_dir>/mcp.json` and, when the project is trusted, `<cwd>/.pi/mcp.json`.
    pub fn load_layered(
        agent_dir: impl AsRef<Path>,
        cwd: impl AsRef<Path>,
        project_trusted: bool,
    ) -> McpConfig {
        let mut config = McpConfig::default();
        config.read_file(&agent_dir.as_ref().join("mcp.json"), McpConfigScope::Global);
        if project_trusted {
            let project = cwd.as_ref().join(CONFIG_DIR_NAME).join("mcp.json");
            config.read_file(&project, McpConfigScope::Project);
            config.project_config = Some(project);
        }
        config
    }

    /// The server named `name`.
    pub fn server(&self, name: &str) -> Option<&McpServerEntry> {
        self.servers.iter().find(|s| s.name == name)
    }

    /// Add or replace a server registered by an extension. A file-configured server with the same name
    /// takes precedence; returns false then.
    pub fn register_extension_server(
        &mut self,
        name: &str,
        config: McpServerConfig,
        extension: &str,
    ) -> bool {
        if self
            .servers
            .iter()
            .any(|s| s.name == name && s.scope != McpConfigScope::Extension)
        {
            return false;
        }
        self.servers.retain(|s| s.name != name);
        self.servers.push(McpServerEntry {
            name: name.into(),
            config,
            source: extension.into(),
            scope: McpConfigScope::Extension,
            override_path: None,
        });
        true
    }

    fn read_file(&mut self, path: &Path, scope: McpConfigScope) {
        let text = match std::fs::read_to_string(path) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return,
            Err(e) => {
                self.errors.push(format!("{}: {e}", path.display()));
                return;
            }
        };
        self.read_text(&text, &path.display().to_string(), scope);
    }

    fn read_text(&mut self, text: &str, source: &str, scope: McpConfigScope) {
        let parsed: Value = match serde_json::from_str(strip_bom(text)) {
            Ok(v) => v,
            Err(e) => {
                self.errors.push(format!("{source}: {e}"));
                return;
            }
        };
        let Some(obj) = parsed
            .as_object()
            .filter(|o| o.get("mcpServers").is_none_or(Value::is_object))
        else {
            self.errors.push(format!(
                "{source}: expected an object with an \"mcpServers\" object"
            ));
            return;
        };
        match obj.get("autoEnableCodemode") {
            None => {}
            Some(Value::Bool(b)) => self.auto_enable_codemode = Some(*b),
            Some(_) => self
                .errors
                .push(format!("{source}: autoEnableCodemode must be a boolean")),
        }
        let empty = Map::new();
        let servers = obj
            .get("mcpServers")
            .and_then(Value::as_object)
            .unwrap_or(&empty);
        for (name, value) in servers {
            if scope == McpConfigScope::Project
                && value.as_object().is_some_and(is_mcp_server_override)
            {
                let entry = value.as_object().expect("checked");
                let Some(base_index) = self.servers.iter().position(|s| &s.name == name) else {
                    self.errors.push(format!(
                        "{source}: server \"{name}\" needs \"command\" or \"url\", or a global server to override"
                    ));
                    continue;
                };
                if entry.keys().any(|k| !OVERRIDE_KEYS.contains(&k.as_str())) {
                    self.errors.push(format!(
                        "{source}: server \"{name}\": an override can only set {}",
                        OVERRIDE_KEYS.join(", ")
                    ));
                    continue;
                }
                let mut merged = self.servers[base_index].config.raw.clone();
                for (k, v) in entry {
                    merged.insert(k.clone(), v.clone());
                }
                match validate_mcp_server_config(name, &Value::Object(merged)) {
                    Err(e) => self.errors.push(format!("{source}: {e}")),
                    Ok(config) => {
                        let base = &mut self.servers[base_index];
                        base.config = config;
                        base.override_path = Some(PathBuf::from(source));
                    }
                }
                continue;
            }
            let config = match validate_mcp_server_config(name, value) {
                Ok(c) => c,
                Err(e) => {
                    self.errors.push(format!("{source}: {e}"));
                    continue;
                }
            };
            let namespace = crate::naming::mcp_namespace(name);
            if let Some(clash) = self
                .servers
                .iter()
                .find(|s| &s.name != name && crate::naming::mcp_namespace(&s.name) == namespace)
            {
                self.errors.push(format!(
                    "{source}: server \"{name}\" conflicts with \"{}\"",
                    clash.name
                ));
                continue;
            }
            if scope == McpConfigScope::Project && config.auth_provider().is_some() {
                self.errors.push(format!(
                    "{source}: server \"{name}\": auth is only allowed in the global mcp.json"
                ));
                continue;
            }
            let entry = McpServerEntry {
                name: name.clone(),
                config,
                source: source.to_string(),
                scope,
                override_path: None,
            };
            match self.servers.iter().position(|s| &s.name == name) {
                Some(i) => self.servers[i] = entry,
                None => self.servers.push(entry),
            }
        }
    }
}

/// Whether an entry overrides a server defined elsewhere instead of defining one: it has no
/// `command`, `url` or `type`.
pub fn is_mcp_server_override(entry: &Map<String, Value>) -> bool {
    !entry.contains_key("command") && !entry.contains_key("url") && !entry.contains_key("type")
}

fn is_server_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn string_pairs(value: &Value) -> Option<Vec<(String, String)>> {
    value
        .as_object()?
        .iter()
        .map(|(k, v)| Some((k.clone(), v.as_str()?.to_string())))
        .collect()
}

const LOOPBACK_HOSTS: &[&str] = &["localhost", "127.0.0.1", "[::1]"];

fn is_loopback_redirect_uri(value: &str) -> Option<url::Url> {
    let url = url::Url::parse(value).ok()?;
    (url.scheme() == "http"
        && url.host_str().is_some_and(|h| LOOPBACK_HOSTS.contains(&h))
        && url.query().is_none()
        && url.fragment().is_none())
    .then_some(url)
}

/// Whether pi's Client ID Metadata Documents list the loopback `callbackUrl`: `/callback` on
/// localhost and 127.0.0.1, on any port.
pub fn is_client_metadata_document_callback(callback_url: Option<&str>) -> bool {
    let Some(cb) = callback_url else { return true };
    match url::Url::parse(cb) {
        Ok(u) => u.host_str() != Some("[::1]") && u.path() == "/callback",
        Err(_) => false,
    }
}

fn validate_oauth(value: Option<&Value>) -> Result<(), String> {
    let Some(value) = value else { return Ok(()) };
    let Some(o) = value.as_object() else {
        return Err("oauth must be an object".into());
    };
    let is_str = |k: &str| o.get(k).is_none_or(Value::is_string);
    if !is_str("clientId") {
        return Err("oauth.clientId must be a string".into());
    }
    if !is_str("clientSecret") {
        return Err("oauth.clientSecret must be a string".into());
    }
    let port = o.get("callbackPort");
    if let Some(p) = port {
        let ok = p.as_u64().is_some_and(|n| (1..=65535).contains(&n));
        if !ok {
            return Err("oauth.callbackPort must be a port number".into());
        }
    }
    if let Some(cb) = o.get("callbackUrl") {
        let Some(url) = cb.as_str().and_then(is_loopback_redirect_uri) else {
            return Err(
                "oauth.callbackUrl must be an http URI on localhost, 127.0.0.1, or [::1] without query or fragment"
                    .into(),
            );
        };
        if let (Some(url_port), Some(p)) = (url.port(), port.and_then(Value::as_u64)) {
            if u64::from(url_port) != p {
                return Err("oauth.callbackUrl and oauth.callbackPort name different ports".into());
            }
        }
    }
    if !is_str("scope") {
        return Err("oauth.scope must be a string".into());
    }
    if let Some(n) = o.get("clientName") {
        if !n.as_str().is_some_and(|s| !s.trim().is_empty()) {
            return Err("oauth.clientName must be a non-empty string".into());
        }
    }
    match o.get("clientRegistration").map(|v| v.as_str()) {
        None | Some(Some("auto" | "dcr")) => {}
        Some(Some("cimd")) => {
            if o.contains_key("clientId") || o.contains_key("clientName") {
                return Err(
                    "oauth.clientRegistration \"cimd\" cannot be combined with oauth.clientId or oauth.clientName".into(),
                );
            }
            if !is_client_metadata_document_callback(o.get("callbackUrl").and_then(Value::as_str)) {
                return Err("oauth.clientRegistration \"cimd\" requires oauth.callbackUrl on localhost or 127.0.0.1 with path /callback".into());
            }
        }
        _ => return Err("oauth.clientRegistration must be \"auto\", \"dcr\", or \"cimd\"".into()),
    }
    if let Some(m) = o.get("authServerMetadataUrl") {
        let ok = m
            .as_str()
            .and_then(|s| url::Url::parse(s).ok())
            .is_some_and(|u| {
                u.scheme() == "https"
                    || (u.scheme() == "http"
                        && u.host_str().is_some_and(|h| LOOPBACK_HOSTS.contains(&h)))
            });
        if !ok {
            return Err(
                "oauth.authServerMetadataUrl must be an https URL, or http on localhost, 127.0.0.1, or [::1]".into(),
            );
        }
    }
    Ok(())
}

/// Validate one entry of the `mcpServers` shape (configuration files are a trust boundary): the
/// shared fields and pi's own (`exposure`, `toolExposure`, `auth`). Unknown fields are kept in `raw`.
pub fn validate_mcp_server_config(name: &str, raw: &Value) -> Result<McpServerConfig, String> {
    if !is_server_name(name) {
        return Err(format!(
            "invalid server name \"{name}\" (use letters, digits, \"_\" and \"-\")"
        ));
    }
    let Some(obj) = raw.as_object() else {
        return Err(format!("server \"{name}\" must be an object"));
    };
    let mut raw = obj.clone();
    // Resolve exposure aliases.
    if let Some(Value::String(e)) = raw.get("exposure") {
        if let Some(parsed) = McpExposure::parse(e) {
            raw.insert("exposure".into(), Value::String(parsed.as_str().into()));
        }
    }
    if let Some(Value::Object(te)) = raw.get_mut("toolExposure") {
        for v in te.values_mut() {
            if let Some(parsed) = v.as_str().and_then(McpExposure::parse) {
                *v = Value::String(parsed.as_str().into());
            }
        }
    }
    let fail = |e: String| Err(format!("server \"{name}\": {e}"));

    // Base fields.
    if raw.get("enabled").is_some_and(|v| !v.is_boolean()) {
        return fail("enabled must be a boolean".into());
    }
    let protocol = match raw.get("protocol") {
        None => None,
        Some(v) => match v.as_str().and_then(McpProtocolMode::parse) {
            Some(p) => Some(p),
            None => {
                return fail(format!(
                    "protocol must be \"auto\" or \"{STATELESS_PROTOCOL_VERSION}\""
                ))
            }
        },
    };
    if raw.get("description").is_some_and(|v| !v.is_string()) {
        return fail("description must be a string".into());
    }
    let timeout = match raw.get("timeout") {
        None => None,
        Some(v) => match v.as_f64() {
            Some(t) if t > 0.0 => Some(t),
            _ => return fail("timeout must be a positive number of seconds".into()),
        },
    };

    let ty = raw.get("type");
    if ty.and_then(Value::as_str) == Some("sse") {
        return fail("legacy SSE transport is not supported; use the streamable HTTP URL".into());
    }
    let ty_str = ty.map(|t| t.as_str().unwrap_or("\u{0}"));
    let transport = if let (Some(url), true) = (
        raw.get("url").and_then(Value::as_str),
        matches!(ty_str, None | Some("http" | "streamable-http")),
    ) {
        let parsed = url::Url::parse(url)
            .ok()
            .filter(|u| u.scheme() == "http" || u.scheme() == "https");
        let Some(parsed) = parsed else {
            return fail("url must be an http or https URL".into());
        };
        let headers = match raw.get("headers") {
            None => vec![],
            Some(h) => match string_pairs(h) {
                Some(p) => p,
                None => return fail("headers must map names to strings".into()),
            },
        };
        if let Err(e) = validate_oauth(raw.get("oauth")) {
            return fail(e);
        }
        let auth_provider = match raw.get("auth") {
            None => None,
            Some(a) => {
                let Some(provider) = a
                    .get("provider")
                    .and_then(Value::as_str)
                    .filter(|p| !p.is_empty())
                else {
                    return fail("auth.provider must be a provider name".into());
                };
                let loopback = parsed
                    .host_str()
                    .is_some_and(|h| LOOPBACK_HOSTS.contains(&h));
                if parsed.scheme() != "https" && !loopback {
                    return fail(
                        "auth requires an https URL, or http on localhost, 127.0.0.1, or [::1]"
                            .into(),
                    );
                }
                Some(provider.to_string())
            }
        };
        McpTransportConfig::Http {
            url: url.to_string(),
            headers,
            oauth: raw.get("oauth").cloned(),
            auth_provider,
        }
    } else if let (Some(command), true) = (
        raw.get("command").and_then(Value::as_str),
        matches!(ty_str, None | Some("stdio")),
    ) {
        let args = match raw.get("args") {
            None => vec![],
            Some(Value::Array(a)) => match a
                .iter()
                .map(|v| v.as_str().map(str::to_string))
                .collect::<Option<Vec<_>>>()
            {
                Some(a) => a,
                None => return fail("args must be an array of strings".into()),
            },
            Some(_) => return fail("args must be an array of strings".into()),
        };
        let env = match raw.get("env") {
            None => vec![],
            Some(e) => match string_pairs(e) {
                Some(p) => p,
                None => return fail("env must map names to strings".into()),
            },
        };
        let cwd = match raw.get("cwd") {
            None => None,
            Some(Value::String(c)) => Some(c.clone()),
            Some(_) => return fail("cwd must be a string".into()),
        };
        McpTransportConfig::Stdio {
            command: command.to_string(),
            args,
            env,
            cwd,
        }
    } else {
        return Err(format!(
            "server \"{name}\" needs either \"command\" (stdio) or \"url\" (streamable HTTP)"
        ));
    };

    // pi's exposure fields.
    let exposures = McpExposure::ALL
        .iter()
        .map(|e| format!("\"{}\"", e.as_str()))
        .collect::<Vec<_>>()
        .join(", ");
    let exposure = match raw.get("exposure") {
        None => None,
        Some(v) => match v.as_str().and_then(McpExposure::parse) {
            Some(e) => Some(e),
            None => return fail(format!("exposure must be one of {exposures}")),
        },
    };
    let mut tool_exposure = vec![];
    match raw.get("toolExposure") {
        None => {}
        Some(Value::Object(map)) => {
            for (tool, v) in map {
                match v.as_str().and_then(McpExposure::parse) {
                    Some(e) => tool_exposure.push((tool.clone(), e)),
                    None => {
                        return fail(format!(
                            "toolExposure \"{tool}\" must be one of {exposures}"
                        ))
                    }
                }
            }
        }
        Some(_) => return fail("toolExposure must map tool names to exposures".into()),
    }

    Ok(McpServerConfig {
        transport,
        description: raw
            .get("description")
            .and_then(Value::as_str)
            .map(str::to_string),
        enabled: raw.get("enabled").and_then(Value::as_bool),
        timeout,
        protocol,
        exposure,
        tool_exposure,
        raw,
    })
}

// ---------------------------------------------------------------------------------------------
// Editing mcp.json files (`pi mcp add`, `/mcp` enable/disable).

/// Settings `/mcp` changes. `enabled: true` and `exposure: codemode` are the defaults and remove the key.
#[derive(Debug, Clone, Default)]
pub struct McpServerConfigPatch {
    pub enabled: Option<bool>,
    pub exposure: Option<McpExposure>,
}

fn edit_mcp_servers(
    path: &Path,
    edit: impl FnOnce(&mut Map<String, Value>) -> Result<bool, String>,
) -> Result<(), String> {
    let text = match std::fs::read_to_string(path) {
        Ok(t) => Some(t),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(format!("{}: {e}", path.display())),
    };
    let mut parsed: Value = match &text {
        None => Value::Object(Map::new()),
        Some(t) => {
            serde_json::from_str(strip_bom(t)).map_err(|e| format!("{}: {e}", path.display()))?
        }
    };
    let shape_error = || {
        format!(
            "{}: expected an object with an \"mcpServers\" object",
            path.display()
        )
    };
    let root = parsed.as_object_mut().ok_or_else(shape_error)?;
    if root.get("mcpServers").is_some_and(|s| !s.is_object()) {
        return Err(shape_error());
    }
    if !edit(root)? {
        return Ok(());
    }
    let indent = text
        .as_deref()
        .and_then(|t| {
            t.lines().find_map(|line| {
                let ws: String = line
                    .chars()
                    .take_while(|c| *c == ' ' || *c == '\t')
                    .collect();
                (!ws.is_empty() && line.len() > ws.len()).then_some(ws)
            })
        })
        .unwrap_or_else(|| "  ".into());
    let mut out = Vec::new();
    let formatter = serde_json::ser::PrettyFormatter::with_indent(indent.as_bytes());
    let mut ser = serde_json::Serializer::with_formatter(&mut out, formatter);
    serde::Serialize::serialize(&parsed, &mut ser).map_err(|e| e.to_string())?;
    out.push(b'\n');
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    std::fs::write(path, out).map_err(|e| format!("{}: {e}", path.display()))
}

/// Change one server's settings in the `mcp.json` that defines or overrides it. With `as_override`, a
/// missing entry is added as an override.
pub fn update_mcp_server_config(
    path: &Path,
    name: &str,
    patch: &McpServerConfigPatch,
    as_override: bool,
) -> Result<(), String> {
    let display = path.display().to_string();
    edit_mcp_servers(path, |root| {
        let servers = root
            .entry("mcpServers")
            .or_insert_with(|| Value::Object(Map::new()));
        let servers = servers.as_object_mut().expect("checked");
        if !servers.contains_key(name) && as_override {
            servers.insert(name.into(), Value::Object(Map::new()));
        }
        let Some(Value::Object(server)) = servers.get_mut(name) else {
            return Err(format!("{display} does not define MCP server \"{name}\""));
        };
        let keep_defaults = is_mcp_server_override(server);
        if let Some(enabled) = patch.enabled {
            if enabled && !keep_defaults {
                server.remove("enabled");
            } else {
                server.insert("enabled".into(), Value::Bool(enabled));
            }
        }
        if let Some(exposure) = patch.exposure {
            if exposure == McpExposure::Codemode && !keep_defaults {
                server.remove("exposure");
            } else {
                server.insert("exposure".into(), Value::String(exposure.as_str().into()));
            }
        }
        Ok(true)
    })
}

/// Add a server to an `mcp.json`, creating the file when missing. Returns true when an entry was replaced.
pub fn add_mcp_server_config(path: &Path, name: &str, entry: &Value) -> Result<bool, String> {
    let mut replaced = false;
    edit_mcp_servers(path, |root| {
        let servers = root
            .entry("mcpServers")
            .or_insert_with(|| Value::Object(Map::new()));
        let servers = servers.as_object_mut().expect("checked");
        replaced = servers.insert(name.into(), entry.clone()).is_some();
        Ok(true)
    })?;
    Ok(replaced)
}

/// Remove a server from an `mcp.json`. Returns false when the file does not define it.
pub fn remove_mcp_server_config(path: &Path, name: &str) -> Result<bool, String> {
    if !path.exists() {
        return Ok(false);
    }
    let mut removed = false;
    edit_mcp_servers(path, |root| {
        let Some(Value::Object(servers)) = root.get_mut("mcpServers") else {
            return Ok(false);
        };
        removed = servers.shift_remove(name).is_some();
        Ok(removed)
    })?;
    Ok(removed)
}

// ---------------------------------------------------------------------------------------------
// Config values: `${NAME}`, `$NAME`, `!command`.

/// `~` and `~/…` name the home directory, like in a shell.
pub fn expand_home(value: &str) -> String {
    let home = || {
        std::env::var_os("HOME")
            .or_else(|| std::env::var_os("USERPROFILE"))
            .map(PathBuf::from)
    };
    if value == "~" {
        if let Some(h) = home() {
            return h.display().to_string();
        }
    }
    if let Some(rest) = value.strip_prefix("~/").or_else(|| {
        if cfg!(windows) {
            value.strip_prefix("~\\")
        } else {
            None
        }
    }) {
        if let Some(h) = home() {
            return h.join(rest).display().to_string();
        }
    }
    value.to_string()
}

enum TemplatePart {
    Literal(String),
    Env(String),
}

fn is_env_name(name: &str) -> bool {
    let mut chars = name.chars();
    matches!(chars.next(), Some(c) if c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn parse_template(config: &str) -> Vec<TemplatePart> {
    let mut parts: Vec<TemplatePart> = Vec::new();
    let push_lit = |parts: &mut Vec<TemplatePart>, s: &str| {
        if s.is_empty() {
            return;
        }
        if let Some(TemplatePart::Literal(prev)) = parts.last_mut() {
            prev.push_str(s);
        } else {
            parts.push(TemplatePart::Literal(s.to_string()));
        }
    };
    let mut index = 0;
    while index < config.len() {
        let Some(rel) = config[index..].find('$') else {
            push_lit(&mut parts, &config[index..]);
            break;
        };
        let dollar = index + rel;
        push_lit(&mut parts, &config[index..dollar]);
        let next = config[dollar + 1..].chars().next();
        match next {
            Some(c @ ('$' | '!')) => {
                push_lit(&mut parts, &c.to_string());
                index = dollar + 2;
            }
            Some('{') => match config[dollar + 2..].find('}') {
                None => {
                    push_lit(&mut parts, "$");
                    index = dollar + 1;
                }
                Some(end_rel) => {
                    let end = dollar + 2 + end_rel;
                    let name = &config[dollar + 2..end];
                    if is_env_name(name) {
                        parts.push(TemplatePart::Env(name.into()));
                    } else {
                        push_lit(&mut parts, &config[dollar..=end]);
                    }
                    index = end + 1;
                }
            },
            _ => {
                let rest = &config[dollar + 1..];
                let len = rest
                    .char_indices()
                    .take_while(|(i, c)| {
                        if *i == 0 {
                            c.is_ascii_alphabetic() || *c == '_'
                        } else {
                            c.is_ascii_alphanumeric() || *c == '_'
                        }
                    })
                    .count();
                if len > 0 {
                    parts.push(TemplatePart::Env(rest[..len].into()));
                    index = dollar + 1 + len;
                } else {
                    push_lit(&mut parts, "$");
                    index = dollar + 1;
                }
            }
        }
    }
    parts
}

fn env_value(name: &str, env: Option<&HashMap<String, String>>) -> Option<String> {
    env.and_then(|e| e.get(name).cloned())
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var(name).ok().filter(|v| !v.is_empty()))
}

/// Names of the environment variables a config value references.
pub fn config_value_env_var_names(config: &str) -> Vec<String> {
    if config.starts_with('!') {
        return vec![];
    }
    let mut names: Vec<String> = Vec::new();
    for part in parse_template(config) {
        if let TemplatePart::Env(n) = part {
            if !names.contains(&n) {
                names.push(n);
            }
        }
    }
    names
}

fn run_shell_command(command: &str) -> Option<String> {
    // 兼容同步 API；运行时的 MCP 连接直接使用异步入口。
    let command = command.to_owned();
    std::thread::spawn(move || {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .ok()?
            .block_on(command_value(&command))
            .ok()
    })
    .join()
    .ok()
    .flatten()
}

async fn command_value(command: &str) -> Result<String, &'static str> {
    use std::process::Stdio;
    use tokio::io::AsyncReadExt;
    const MAX: u64 = 1024 * 1024;
    #[cfg(windows)]
    let mut cmd = {
        let mut c = tokio::process::Command::new("cmd");
        c.args(["/D", "/S", "/C"]).raw_arg(format!("\"{command}\""));
        c
    };
    #[cfg(not(windows))]
    let mut cmd = {
        let mut c = tokio::process::Command::new("sh");
        c.args(["-c", command]);
        c
    };
    let mut child = cmd
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .stdout(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .map_err(|_| "无法启动辅助命令")?;
    let mut stdout = child
        .stdout
        .take()
        .ok_or("无法读取辅助命令输出")?
        .take(MAX + 1);
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        let mut bytes = vec![];
        stdout
            .read_to_end(&mut bytes)
            .await
            .map_err(|_| "辅助命令读取失败")?;
        if bytes.len() as u64 > MAX {
            return Err("辅助命令输出超过 1 MiB");
        }
        if !child
            .wait()
            .await
            .map_err(|_| "等待辅助命令失败")?
            .success()
        {
            return Err("辅助命令执行失败");
        }
        let value = std::str::from_utf8(&bytes)
            .map_err(|_| "辅助命令输出编码错误")?
            .trim();
        if value.is_empty() {
            return Err("辅助命令没有输出");
        }
        Ok(value.to_owned())
    })
    .await
    .map_err(|_| "辅助命令超过 10 秒")?
}

pub async fn resolve_pairs_async(
    pairs: &[(String, String)],
    description: &str,
) -> Result<Vec<(String, String)>, String> {
    let mut result = Vec::with_capacity(pairs.len());
    for (key, value) in pairs {
        let label = format!("{description} \"{key}\"");
        let resolved = if let Some(command) = value.strip_prefix('!') {
            command_value(command)
                .await
                .map_err(|e| format!("{label}: {e}"))?
        } else {
            resolve_config_value_or_err(value, &label)?
        };
        result.push((key.clone(), resolved));
    }
    Ok(result)
}

static COMMAND_CACHE: Mutex<Option<HashMap<String, Option<String>>>> = Mutex::new(None);

/// Resolve a config value: `!command` runs the command and uses its trimmed stdout (cached for the
/// process); otherwise `$NAME` and `${NAME}` are replaced by environment variables, `$$` escapes `$`
/// and `$!` escapes `!`. `None` when a variable is unset or empty or the command fails.
pub fn resolve_config_value(config: &str, env: Option<&HashMap<String, String>>) -> Option<String> {
    if let Some(command) = config.strip_prefix('!') {
        if let Some(v) = COMMAND_CACHE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .and_then(|m| m.get(config))
            .cloned()
        {
            return v;
        }
        let v = run_shell_command(command);
        COMMAND_CACHE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_or_insert_with(HashMap::new)
            .insert(config.to_string(), v.clone());
        return v;
    }
    resolve_template(config, env)
}

fn resolve_template(config: &str, env: Option<&HashMap<String, String>>) -> Option<String> {
    let mut out = String::new();
    for part in parse_template(config) {
        match part {
            TemplatePart::Literal(s) => out.push_str(&s),
            TemplatePart::Env(n) => out.push_str(&env_value(&n, env)?),
        }
    }
    Some(out)
}

/// [`resolve_config_value`] without the command cache, failing with a message naming what is missing.
pub fn resolve_config_value_or_err(config: &str, description: &str) -> Result<String, String> {
    if let Some(command) = config.strip_prefix('!') {
        return run_shell_command(command)
            .ok_or_else(|| format!("Failed to resolve {description} from shell command"));
    }
    if let Some(v) = resolve_template(config, None) {
        return Ok(v);
    }
    let missing: Vec<String> = config_value_env_var_names(config)
        .into_iter()
        .filter(|n| env_value(n, None).is_none())
        .collect();
    match missing.len() {
        0 => Err(format!("Failed to resolve {description}")),
        1 => Err(format!(
            "Failed to resolve {description} from environment variable: {}",
            missing[0]
        )),
        _ => Err(format!(
            "Failed to resolve {description} from environment variables: {}",
            missing.join(", ")
        )),
    }
}

/// Resolve every value of a header or env map.
pub fn resolve_pairs(
    pairs: &[(String, String)],
    description: &str,
) -> Result<Vec<(String, String)>, String> {
    pairs
        .iter()
        .map(|(k, v)| {
            Ok((
                k.clone(),
                resolve_config_value_or_err(v, &format!("{description} \"{k}\""))?,
            ))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn validates_entries() {
        let c = validate_mcp_server_config(
            "fs",
            &json!({"command": "npx", "args": ["-y", "x"], "env": {"A": "b"}}),
        )
        .unwrap();
        assert!(
            matches!(c.transport, McpTransportConfig::Stdio { ref args, .. } if args.len() == 2)
        );
        let h = validate_mcp_server_config(
            "docs",
            &json!({"url": "https://e.com/mcp", "headers": {"Authorization": "x"}, "timeout": 5, "exposure": "codemode-deferred", "extra": 1}),
        )
        .unwrap();
        assert!(h.is_http());
        assert!(!h.uses_oauth());
        assert_eq!(h.timeout_ms(), 5000);
        assert_eq!(h.exposure, Some(McpExposure::Codemode));
        assert_eq!(h.raw["exposure"], json!("codemode"));
        assert_eq!(h.raw["extra"], json!(1));

        let err = |name: &str, v: Value| validate_mcp_server_config(name, &v).unwrap_err();
        assert!(err("a b", json!({"command": "x"})).contains("invalid server name"));
        assert!(err("s", json!({"url": "http://x", "type": "sse"})).contains("legacy SSE"));
        assert!(err("s", json!({"url": "ftp://x"})).contains("url must be"));
        assert!(err("s", json!({"command": "x", "args": [1]})).contains("args must"));
        assert!(err("s", json!({"command": "x", "timeout": 0})).contains("timeout"));
        assert!(err("s", json!({"command": "x", "protocol": "x"})).contains("protocol"));
        assert!(err("s", json!({"command": "x", "exposure": "nope"}))
            .contains("exposure must be one of"));
        assert!(err("s", json!({})).contains("needs either"));
        assert!(err(
            "s",
            json!({"url": "http://e.com", "auth": {"provider": "p"}})
        )
        .contains("auth requires"));
        assert!(err(
            "s",
            json!({"url": "http://e.com", "oauth": {"callbackPort": 0}})
        )
        .contains("callbackPort"));
        assert!(validate_mcp_server_config(
            "s",
            &json!({"url": "http://localhost:3/x", "auth": {"provider": "p"}})
        )
        .is_ok());
        assert!(err(
            "s",
            json!({"url": "http://e.com", "oauth": {"clientRegistration": "cimd", "clientId": "x"}})
        )
        .contains("cannot be combined"));
    }

    #[test]
    fn codemode_is_the_default_and_respects_tool_overrides() {
        let cfg = validate_mcp_server_config(
            "tools",
            &json!({"command":"local", "toolExposure":{"secret_*":"hidden","public":"direct","other":"codemode-deferred"}}),
        ).unwrap();
        assert_eq!(cfg.tool_exposure_of("ordinary"), McpExposure::Codemode);
        assert_eq!(cfg.tool_exposure_of("secret_note"), McpExposure::Hidden);
        assert_eq!(cfg.tool_exposure_of("public"), McpExposure::Direct);
        assert_eq!(cfg.tool_exposure_of("other"), McpExposure::Codemode);
        for mode in McpExposure::ALL {
            assert_eq!(McpExposure::parse(mode.as_str()), Some(mode));
        }
    }

    #[test]
    fn tool_exposure_patterns() {
        let c = validate_mcp_server_config(
            "g",
            &json!({"command": "x", "exposure": "deferred", "toolExposure": {"get_*": "codemode", "get_one": "direct", "*_x": "hidden"}}),
        )
        .unwrap();
        assert_eq!(c.tool_exposure_of("get_one"), McpExposure::Direct);
        assert_eq!(c.tool_exposure_of("get_two"), McpExposure::Codemode);
        assert_eq!(c.tool_exposure_of("del_x"), McpExposure::Hidden);
        assert_eq!(c.tool_exposure_of("other"), McpExposure::Deferred);
        assert!(glob_match("a*b*c", "aXbYc"));
        assert!(!glob_match("a*b", "ab_"));
        assert!(glob_match("*", ""));
    }

    #[test]
    fn layered_loading() {
        let dir = std::env::temp_dir().join(format!("pi-mcp-config-{}", std::process::id()));
        let agent = dir.join("agent");
        let project = dir.join("project");
        std::fs::create_dir_all(&agent).unwrap();
        std::fs::create_dir_all(project.join(".pi")).unwrap();
        std::fs::write(
            agent.join("mcp.json"),
            "\u{feff}{\"mcpServers\": {\"a\": {\"command\": \"x\", \"env\": {\"K\": \"v\"}}, \"b\": {\"url\": \"https://e.com\"}, \"bad\": {}}, \"autoEnableCodemode\": false}",
        )
        .unwrap();
        std::fs::write(
            project.join(".pi/mcp.json"),
            r#"{"mcpServers": {"a": {"enabled": false}, "b-c": {"command": "y"}, "c": {"enabled": true}, "b": {"command": "z"}}}"#,
        )
        .unwrap();
        let config = McpConfig::load_layered(&agent, &project, true);
        assert_eq!(config.auto_enable_codemode, Some(false));
        let names: Vec<_> = config.servers.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names, vec!["a", "b", "b-c"]);
        let a = config.server("a").unwrap();
        assert!(!a.config.is_enabled());
        assert!(a.override_path.is_some());
        assert!(
            matches!(a.config.transport, McpTransportConfig::Stdio { ref env, .. } if env.len() == 1)
        );
        assert!(!config.server("b").unwrap().config.is_http());
        assert_eq!(config.errors.len(), 2, "{:?}", config.errors);
        assert!(config.errors.iter().any(|e| e.contains("bad")));
        assert!(config
            .errors
            .iter()
            .any(|e| e.contains("server \"c\" needs")));
        let untrusted = McpConfig::load_layered(&agent, &project, false);
        assert!(untrusted.server("a").unwrap().config.is_enabled());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn edits_files() {
        let dir = std::env::temp_dir().join(format!("pi-mcp-edit-{}", std::process::id()));
        let path = dir.join("mcp.json");
        assert!(!add_mcp_server_config(&path, "fs", &json!({"command": "npx"})).unwrap());
        update_mcp_server_config(
            &path,
            "fs",
            &McpServerConfigPatch {
                enabled: Some(false),
                exposure: None,
            },
            false,
        )
        .unwrap();
        let loaded = McpConfig::load(&path);
        assert!(!loaded.server("fs").unwrap().config.is_enabled());
        update_mcp_server_config(
            &path,
            "fs",
            &McpServerConfigPatch {
                enabled: Some(true),
                exposure: None,
            },
            false,
        )
        .unwrap();
        assert!(!std::fs::read_to_string(&path).unwrap().contains("enabled"));
        assert!(remove_mcp_server_config(&path, "fs").unwrap());
        assert!(!remove_mcp_server_config(&path, "fs").unwrap());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn command_errors_never_include_arguments() {
        let error = resolve_config_value_or_err("!exit 1 # dummy-marker", "header").unwrap_err();
        assert!(!error.contains("dummy-marker"));
    }

    #[tokio::test]
    async fn async_command_output_is_bounded() {
        assert_eq!(command_value("echo ok").await.unwrap(), "ok");
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(file.path(), vec![b'x'; 1024 * 1024 + 1]).unwrap();
        let cmd = format!(
            "{} \"{}\"",
            if cfg!(windows) { "type" } else { "cat" },
            file.path().display()
        );
        assert!(command_value(&cmd).await.unwrap_err().contains("1 MiB"));
    }

    #[test]
    fn resolves_values() {
        std::env::set_var("PI_MCP_TEST_TOKEN", "tok");
        assert_eq!(
            resolve_config_value("Bearer ${PI_MCP_TEST_TOKEN}", None).as_deref(),
            Some("Bearer tok")
        );
        assert_eq!(
            resolve_config_value("$PI_MCP_TEST_TOKEN-x", None).as_deref(),
            Some("tok-x")
        );
        assert_eq!(
            resolve_config_value("a$$b$!c", None).as_deref(),
            Some("a$b!c")
        );
        assert_eq!(
            resolve_config_value("${not valid}", None).as_deref(),
            Some("${not valid}")
        );
        assert_eq!(resolve_config_value("${PI_MCP_UNSET_VAR}", None), None);
        let mut env = HashMap::new();
        env.insert("X".to_string(), "1".to_string());
        assert_eq!(resolve_config_value("$X", Some(&env)).as_deref(), Some("1"));
        assert_eq!(
            resolve_config_value("!echo hi", None).as_deref(),
            Some("hi")
        );
        assert!(resolve_config_value_or_err("${PI_MCP_UNSET_VAR}", "header")
            .unwrap_err()
            .contains("environment variable: PI_MCP_UNSET_VAR"));
        assert!(PathBuf::from(expand_home("~/x")).ends_with("x"));
        assert_eq!(expand_home("a/~"), "a/~");
    }
}
