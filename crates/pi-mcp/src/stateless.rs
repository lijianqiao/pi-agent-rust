//! Wire rules of the stateless MCP revision (2026-07-28): request metadata, result types, the
//! `server/discover` result, and the `Mcp-*` HTTP headers mirrored from request bodies.

use crate::jsonrpc::McpError;
use crate::types::{Implementation, ServerCapabilities, SubscriptionFilter};
use base64::Engine;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashSet};

/// Error code of a request whose `Mcp-*` headers do not match its body.
pub const HEADER_MISMATCH_ERROR_CODE: i64 = -32020;

/// Error codes MCP 2026-07-28 reserves: header mismatch, missing required client capability, and
/// unsupported protocol version. Only servers of that revision send them.
pub const STATELESS_ERROR_CODES: &[i64] = &[HEADER_MISMATCH_ERROR_CODE, -32021, -32022];

/// What every stateless request declares about the client in its `_meta`.
#[derive(Debug, Clone)]
pub struct StatelessRequestMeta {
    pub client_info: Implementation,
    pub client_capabilities: Value,
    pub log_level: Option<String>,
}

/// `params` with the stateless request metadata added to its `_meta`, keeping the keys it has.
pub fn with_stateless_meta(params: Option<&Value>, meta: &StatelessRequestMeta) -> Value {
    let mut obj = params
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let mut m = obj
        .get("_meta")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    m.insert(
        "io.modelcontextprotocol/protocolVersion".into(),
        json!(crate::types::STATELESS_PROTOCOL_VERSION),
    );
    m.insert(
        "io.modelcontextprotocol/clientInfo".into(),
        serde_json::to_value(&meta.client_info).unwrap_or_default(),
    );
    m.insert(
        "io.modelcontextprotocol/clientCapabilities".into(),
        meta.client_capabilities.clone(),
    );
    if let Some(level) = &meta.log_level {
        m.insert("io.modelcontextprotocol/logLevel".into(), json!(level));
    }
    obj.insert("_meta".into(), Value::Object(m));
    Value::Object(obj)
}

/// A request the server needs answered before it can complete a request.
#[derive(Debug, Clone, PartialEq)]
pub struct InputRequest {
    pub method: String,
    pub params: Option<Value>,
}

/// A result of a stateless request, by `resultType`.
#[derive(Debug, Clone, PartialEq)]
pub enum StatelessResult {
    Complete(Value),
    InputRequired {
        input_requests: BTreeMap<String, InputRequest>,
        request_state: Option<String>,
    },
    /// A result type an MCP extension defines (`upload_required`, say); the whole result, unchecked.
    Extension {
        result_type: String,
        result: Value,
    },
}

/// Read the `resultType` of a stateless result. A result without one is complete.
pub fn read_stateless_result(method: &str, value: Value) -> Result<StatelessResult, McpError> {
    let Some(obj) = value.as_object() else {
        return Err(McpError::invalid(format!("Invalid MCP {method} result")));
    };
    let result_type = match obj.get("resultType") {
        None => return Ok(StatelessResult::Complete(value)),
        Some(Value::String(t)) if t == "complete" => return Ok(StatelessResult::Complete(value)),
        Some(Value::String(t)) => t.clone(),
        Some(other) => {
            return Err(McpError::invalid(format!(
                "Unsupported MCP {method} result type: {other}"
            )))
        }
    };
    if result_type != "input_required" {
        return Ok(StatelessResult::Extension {
            result_type,
            result: value,
        });
    }
    let mut input_requests = BTreeMap::new();
    match obj.get("inputRequests") {
        None => {}
        Some(Value::Object(map)) => {
            for (key, request) in map {
                let method_name = request.get("method").and_then(Value::as_str);
                let params = request.get("params");
                match (method_name, params) {
                    (Some(m), None) => input_requests.insert(
                        key.clone(),
                        InputRequest {
                            method: m.into(),
                            params: None,
                        },
                    ),
                    (Some(m), Some(p)) if p.is_object() => input_requests.insert(
                        key.clone(),
                        InputRequest {
                            method: m.into(),
                            params: Some(p.clone()),
                        },
                    ),
                    _ => {
                        return Err(McpError::invalid(format!(
                            "Invalid input requests in MCP {method} result"
                        )))
                    }
                };
            }
        }
        Some(_) => {
            return Err(McpError::invalid(format!(
                "Invalid input requests in MCP {method} result"
            )))
        }
    }
    let request_state = match obj.get("requestState") {
        None => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(_) => {
            return Err(McpError::invalid(format!(
                "Invalid request state in MCP {method} result"
            )))
        }
    };
    if !obj.contains_key("inputRequests") && request_state.is_none() {
        return Err(McpError::invalid(format!(
            "MCP {method} result requires input but names neither input requests nor request state"
        )));
    }
    Ok(StatelessResult::InputRequired {
        input_requests,
        request_state,
    })
}

/// The answer to `server/discover`.
#[derive(Debug, Clone, PartialEq)]
pub struct DiscoverResult {
    pub supported_versions: Vec<String>,
    pub capabilities: ServerCapabilities,
    pub instructions: Option<String>,
    pub server_info: Option<Implementation>,
}

/// Validate a `server/discover` result, with the server's name and version from its `_meta`.
pub fn validate_discover_result(value: &Value) -> Result<DiscoverResult, McpError> {
    let invalid = || McpError::invalid("Invalid MCP server/discover result");
    let obj = value.as_object().ok_or_else(invalid)?;
    let versions = obj
        .get("supportedVersions")
        .and_then(Value::as_array)
        .ok_or_else(invalid)?;
    let supported_versions = versions
        .iter()
        .map(|v| v.as_str().map(str::to_string))
        .collect::<Option<Vec<_>>>()
        .ok_or_else(invalid)?;
    let caps = obj
        .get("capabilities")
        .filter(|c| c.is_object())
        .ok_or_else(invalid)?;
    let capabilities: ServerCapabilities =
        serde_json::from_value(caps.clone()).map_err(|_| invalid())?;
    let instructions = match obj.get("instructions") {
        None => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(_) => return Err(invalid()),
    };
    let server_info = obj
        .get("_meta")
        .and_then(|m| m.get("io.modelcontextprotocol/serverInfo"))
        .and_then(|info| {
            Some(Implementation {
                name: info.get("name")?.as_str()?.to_string(),
                version: info.get("version")?.as_str()?.to_string(),
                title: info
                    .get("title")
                    .and_then(Value::as_str)
                    .map(str::to_string),
            })
        });
    Ok(DiscoverResult {
        supported_versions,
        capabilities,
        instructions,
        server_info,
    })
}

/// The subscription a notification belongs to (`_meta`), by the id of its `subscriptions/listen` request.
pub fn subscription_id_of(params: Option<&Value>) -> Option<&Value> {
    params?
        .get("_meta")?
        .get("io.modelcontextprotocol/subscriptionId")
}

/// The notification types a `notifications/subscriptions/acknowledged` agrees to.
pub fn read_subscription_filter(params: Option<&Value>) -> SubscriptionFilter {
    let Some(value) = params
        .and_then(|p| p.get("notifications"))
        .and_then(Value::as_object)
    else {
        return SubscriptionFilter::default();
    };
    let flag = |k: &str| value.get(k).and_then(Value::as_bool);
    let uris = value
        .get("resourceSubscriptions")
        .and_then(Value::as_array)
        .and_then(|a| {
            a.iter()
                .map(|u| u.as_str().map(str::to_string))
                .collect::<Option<Vec<_>>>()
        });
    SubscriptionFilter {
        tools_list_changed: flag("toolsListChanged"),
        prompts_list_changed: flag("promptsListChanged"),
        resources_list_changed: flag("resourcesListChanged"),
        resource_subscriptions: uris,
    }
}

// ---------------------------------------------------------------------------------------------
// HTTP headers mirrored from the request body.

/// One tool argument mirrored into a header: the `properties` path to it and the header name part.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolHeaderBinding {
    pub path: Vec<String>,
    pub header: String,
}

const HEADER_ANNOTATION: &str = "x-mcp-header";
const MAX_SCHEMA_DEPTH: usize = 64;
const HEADER_DATA_KEYWORDS: &[&str] = &["const", "default", "enum", "examples"];

fn is_header_token(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b))
}

/// A header value for `value`: as is when it is plain ASCII without surrounding whitespace, otherwise
/// Base64 of its UTF-8 in the `=?base64?…?=` form.
pub fn encode_header_value(value: &str) -> String {
    let sentinel = value.starts_with("=?base64?") && value.ends_with("?=") && value.len() >= 11;
    let plain =
        value == value.trim() && !sentinel && value.bytes().all(|b| (0x20..=0x7e).contains(&b));
    if plain {
        value.to_string()
    } else {
        format!(
            "=?base64?{}?=",
            base64::engine::general_purpose::STANDARD.encode(value.as_bytes())
        )
    }
}

/// `Mcp-Method`, and `Mcp-Name` for the methods that name a tool, prompt, or resource.
pub fn standard_request_headers(method: &str, params: Option<&Value>) -> Vec<(String, String)> {
    let mut headers = vec![("Mcp-Method".to_string(), method.to_string())];
    let name = match method {
        "resources/read" => params.and_then(|p| p.get("uri")),
        "tools/call" | "prompts/get" => params.and_then(|p| p.get("name")),
        _ => None,
    };
    if let Some(Value::String(name)) = name {
        headers.push(("Mcp-Name".into(), encode_header_value(name)));
    }
    headers
}

/// The arguments a tool mirrors into headers, or why its `x-mcp-header` annotations are invalid.
pub fn tool_header_bindings(input_schema: &Value) -> Result<Vec<ToolHeaderBinding>, String> {
    struct State {
        bindings: Vec<ToolHeaderBinding>,
        seen: HashSet<String>,
        problem: Option<String>,
    }
    fn read_annotation(
        schema: &Map<String, Value>,
        seen: &HashSet<String>,
    ) -> Result<String, String> {
        let invalid = |r: String| format!("{HEADER_ANNOTATION} {r}");
        let header = match schema.get(HEADER_ANNOTATION) {
            Some(Value::String(h)) if !h.is_empty() => h.clone(),
            _ => return Err(invalid("must be a non-empty string".into())),
        };
        if !is_header_token(&header) {
            return Err(invalid(format!("\"{header}\" is not a valid header name")));
        }
        if seen.contains(&header.to_ascii_lowercase()) {
            return Err(invalid(format!("\"{header}\" is not unique")));
        }
        let types: Vec<&Value> = match schema.get("type") {
            Some(Value::Array(a)) => a
                .iter()
                .filter(|t| !t.is_null() && t.as_str() != Some("null"))
                .collect(),
            Some(t) => vec![t],
            None => vec![],
        };
        let ok =
            types.len() == 1 && matches!(types[0].as_str(), Some("string" | "integer" | "boolean"));
        if !ok {
            return Err(invalid(format!(
                "\"{header}\" must be on a string, integer, or boolean property"
            )));
        }
        Ok(header)
    }
    fn visit(state: &mut State, schema: &Value, path: Option<Vec<String>>, depth: usize) {
        if state.problem.is_some() || depth > MAX_SCHEMA_DEPTH {
            return;
        }
        if let Value::Array(items) = schema {
            for item in items {
                visit(state, item, None, depth + 1);
            }
            return;
        }
        let Value::Object(obj) = schema else { return };
        if obj.contains_key(HEADER_ANNOTATION) {
            let Some(p) = &path else {
                state.problem = Some(format!("{HEADER_ANNOTATION} outside of nested properties"));
                return;
            };
            match read_annotation(obj, &state.seen) {
                Err(e) => {
                    state.problem = Some(e);
                    return;
                }
                Ok(header) => {
                    state.seen.insert(header.to_ascii_lowercase());
                    state.bindings.push(ToolHeaderBinding {
                        path: p.clone(),
                        header,
                    });
                }
            }
        }
        for (key, value) in obj {
            if key == "properties" && path.is_some() && value.is_object() {
                for (name, property) in value.as_object().into_iter().flatten() {
                    let mut next = path.clone().unwrap_or_default();
                    next.push(name.clone());
                    visit(state, property, Some(next), depth + 1);
                }
            } else if key != HEADER_ANNOTATION && !HEADER_DATA_KEYWORDS.contains(&key.as_str()) {
                visit(state, value, None, depth + 1);
            }
        }
    }
    let mut state = State {
        bindings: vec![],
        seen: HashSet::new(),
        problem: None,
    };
    if let Some(Value::Object(props)) = input_schema.get("properties") {
        for (name, property) in props {
            visit(&mut state, property, Some(vec![name.clone()]), 1);
        }
    }
    if let Value::Object(obj) = input_schema {
        for (key, value) in obj {
            if key == HEADER_ANNOTATION {
                state
                    .problem
                    .get_or_insert_with(|| format!("{HEADER_ANNOTATION} on the schema root"));
            } else if key != "properties" && !HEADER_DATA_KEYWORDS.contains(&key.as_str()) {
                visit(&mut state, value, None, 1);
            }
        }
    }
    match state.problem {
        Some(p) => Err(p),
        None => Ok(state.bindings),
    }
}

/// `Mcp-Param-*` headers for a tool call. Absent, null, or non-primitive arguments get no header.
pub fn tool_param_headers(
    bindings: &[ToolHeaderBinding],
    args: Option<&Value>,
) -> Vec<(String, String)> {
    let mut headers = Vec::new();
    for binding in bindings {
        let mut value = args;
        for key in &binding.path {
            value = value.and_then(|v| v.as_object()).and_then(|o| o.get(key));
        }
        let encoded = match value {
            Some(Value::String(s)) => Some(encode_header_value(s)),
            Some(Value::Bool(b)) => Some(b.to_string()),
            Some(Value::Number(n)) if n.is_i64() || n.is_u64() => Some(n.to_string()),
            Some(Value::Number(n)) => n
                .as_f64()
                .filter(|f| f.fract() == 0.0)
                .map(|f| format!("{}", f as i64)),
            _ => None,
        };
        if let Some(e) = encoded {
            headers.push((format!("Mcp-Param-{}", binding.header), e));
        }
    }
    headers
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_results() {
        assert!(matches!(
            read_stateless_result("x", json!({"a": 1})).unwrap(),
            StatelessResult::Complete(_)
        ));
        let r = read_stateless_result(
            "tools/call",
            json!({"resultType": "input_required", "inputRequests": {"r": {"method": "roots/list"}}, "requestState": "s"}),
        )
        .unwrap();
        let StatelessResult::InputRequired {
            input_requests,
            request_state,
        } = r
        else {
            panic!()
        };
        assert_eq!(input_requests["r"].method, "roots/list");
        assert_eq!(request_state.as_deref(), Some("s"));
        assert!(read_stateless_result("x", json!({"resultType": "input_required"})).is_err());
        assert!(matches!(
            read_stateless_result("x", json!({"resultType": "upload_required"})).unwrap(),
            StatelessResult::Extension { .. }
        ));
    }

    #[test]
    fn header_values_and_bindings() {
        assert_eq!(encode_header_value("abc"), "abc");
        assert_eq!(encode_header_value(" a"), "=?base64?IGE=?=");
        assert_eq!(encode_header_value("é"), "=?base64?w6k=?=");
        let schema = json!({"type": "object", "properties": {
            "region": {"type": "string", "x-mcp-header": "Region"},
            "opts": {"type": "object", "properties": {"n": {"type": ["integer", "null"], "x-mcp-header": "N"}}}
        }});
        let b = tool_header_bindings(&schema).unwrap();
        assert_eq!(b.len(), 2);
        let h = tool_param_headers(&b, Some(&json!({"region": "eu", "opts": {"n": 3}})));
        assert_eq!(
            h,
            vec![
                ("Mcp-Param-Region".into(), "eu".into()),
                ("Mcp-Param-N".into(), "3".into())
            ]
        );
        assert!(tool_header_bindings(&json!({"x-mcp-header": "A"})).is_err());
        assert!(tool_header_bindings(
            &json!({"properties": {"a": {"type": "object", "x-mcp-header": "A"}}})
        )
        .is_err());
        assert!(
            tool_header_bindings(&json!({"anyOf": [{"x-mcp-header": "A", "type": "string"}]}))
                .is_err()
        );
        let dup = json!({"properties": {"a": {"type": "string", "x-mcp-header": "A"}, "b": {"type": "string", "x-mcp-header": "a"}}});
        assert!(tool_header_bindings(&dup).is_err());
    }

    #[test]
    fn standard_headers() {
        let h = standard_request_headers("tools/call", Some(&json!({"name": "t"})));
        assert_eq!(
            h,
            vec![
                ("Mcp-Method".into(), "tools/call".into()),
                ("Mcp-Name".into(), "t".into())
            ]
        );
    }
}
