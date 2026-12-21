//! JSON-RPC 2.0 framing and the errors of the MCP client.

use serde_json::{json, Map, Value};
use std::fmt;

/// A JSON-RPC request id. The client's own ids are integers.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum JsonRpcId {
    Num(i64),
    Str(String),
}

impl JsonRpcId {
    /// Parse an id from JSON: a string or an integral number.
    pub fn from_value(value: &Value) -> Option<JsonRpcId> {
        match value {
            Value::String(s) => Some(JsonRpcId::Str(s.clone())),
            Value::Number(n) => {
                if let Some(i) = n.as_i64() {
                    Some(JsonRpcId::Num(i))
                } else {
                    let f = n.as_f64()?;
                    if f.is_finite() && f.fract() == 0.0 && f.abs() < 9.0e15 {
                        Some(JsonRpcId::Num(f as i64))
                    } else {
                        // Non-integral ids are valid JSON-RPC but never ours; keep them as text.
                        Some(JsonRpcId::Str(n.to_string()))
                    }
                }
            }
            _ => None,
        }
    }

    pub fn to_value(&self) -> Value {
        match self {
            JsonRpcId::Num(n) => json!(n),
            JsonRpcId::Str(s) => json!(s),
        }
    }

    /// The client's request ids and progress tokens are integers. Some servers echo them back as
    /// strings ("1" for 1); map those to the integer so they match.
    pub fn normalize_own(self) -> JsonRpcId {
        if let JsonRpcId::Str(s) = &self {
            let canonical = s == "0"
                || (!s.is_empty() && !s.starts_with('0') && s.bytes().all(|b| b.is_ascii_digit()));
            if canonical {
                if let Ok(n) = s.parse::<i64>() {
                    return JsonRpcId::Num(n);
                }
            }
        }
        self
    }
}

impl fmt::Display for JsonRpcId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            JsonRpcId::Num(n) => write!(f, "{n}"),
            JsonRpcId::Str(s) => write!(f, "{s}"),
        }
    }
}

/// Standard JSON-RPC error codes.
pub mod error_codes {
    pub const PARSE_ERROR: i64 = -32700;
    pub const INVALID_REQUEST: i64 = -32600;
    pub const METHOD_NOT_FOUND: i64 = -32601;
    pub const INVALID_PARAMS: i64 = -32602;
    pub const INTERNAL_ERROR: i64 = -32603;
}

#[derive(Debug, Clone, PartialEq)]
pub struct JsonRpcErrorObject {
    pub code: i64,
    pub message: String,
    pub data: Option<Value>,
}

impl JsonRpcErrorObject {
    pub fn to_value(&self) -> Value {
        let mut obj = Map::new();
        obj.insert("code".into(), json!(self.code));
        obj.insert("message".into(), json!(self.message));
        if let Some(data) = &self.data {
            obj.insert("data".into(), data.clone());
        }
        Value::Object(obj)
    }

    pub(crate) fn from_value(value: &Value) -> Option<Self> {
        let obj = value.as_object()?;
        let code = obj.get("code")?.as_f64()? as i64;
        let message = obj.get("message")?.as_str()?.to_string();
        Some(Self {
            code,
            message,
            data: obj.get("data").cloned(),
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct JsonRpcRequest {
    pub id: JsonRpcId,
    pub method: String,
    pub params: Option<Value>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct JsonRpcNotification {
    pub method: String,
    pub params: Option<Value>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct JsonRpcResponse {
    pub id: JsonRpcId,
    pub result: Result<Value, JsonRpcErrorObject>,
}

/// One JSON-RPC message. Batches are not supported (as in the TypeScript client).
#[derive(Debug, Clone, PartialEq)]
pub enum JsonRpcMessage {
    Request(JsonRpcRequest),
    Notification(JsonRpcNotification),
    Response(JsonRpcResponse),
}

impl JsonRpcMessage {
    pub fn request(id: JsonRpcId, method: impl Into<String>, params: Option<Value>) -> Self {
        JsonRpcMessage::Request(JsonRpcRequest {
            id,
            method: method.into(),
            params,
        })
    }

    pub fn notification(method: impl Into<String>, params: Option<Value>) -> Self {
        JsonRpcMessage::Notification(JsonRpcNotification {
            method: method.into(),
            params,
        })
    }

    pub fn method(&self) -> Option<&str> {
        match self {
            JsonRpcMessage::Request(r) => Some(&r.method),
            JsonRpcMessage::Notification(n) => Some(&n.method),
            JsonRpcMessage::Response(_) => None,
        }
    }

    pub fn to_value(&self) -> Value {
        let mut obj = Map::new();
        obj.insert("jsonrpc".into(), json!("2.0"));
        match self {
            JsonRpcMessage::Request(r) => {
                obj.insert("id".into(), r.id.to_value());
                obj.insert("method".into(), json!(r.method));
                if let Some(p) = &r.params {
                    obj.insert("params".into(), p.clone());
                }
            }
            JsonRpcMessage::Notification(n) => {
                obj.insert("method".into(), json!(n.method));
                if let Some(p) = &n.params {
                    obj.insert("params".into(), p.clone());
                }
            }
            JsonRpcMessage::Response(r) => {
                obj.insert("id".into(), r.id.to_value());
                match &r.result {
                    Ok(result) => {
                        obj.insert("result".into(), result.clone());
                    }
                    Err(error) => {
                        obj.insert("error".into(), error.to_value());
                    }
                }
            }
        }
        Value::Object(obj)
    }

    /// One line of JSON, without a newline.
    pub fn to_json(&self) -> String {
        self.to_value().to_string()
    }

    /// Validate a parsed JSON value as a JSON-RPC message.
    pub fn from_value(value: Value) -> Result<Self, McpError> {
        let invalid = || McpError::rpc(error_codes::INVALID_REQUEST, "Invalid JSON-RPC message");
        let Value::Object(mut obj) = value else {
            return Err(invalid());
        };
        if obj.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
            return Err(invalid());
        }
        let id = obj.get("id").and_then(JsonRpcId::from_value);
        let method = obj
            .get("method")
            .and_then(Value::as_str)
            .map(str::to_string);
        if let Some(method) = method {
            let params = obj.remove("params");
            return match (obj.contains_key("id"), id) {
                (false, _) => Ok(JsonRpcMessage::Notification(JsonRpcNotification {
                    method,
                    params,
                })),
                (true, Some(id)) => Ok(JsonRpcMessage::Request(JsonRpcRequest {
                    id,
                    method,
                    params,
                })),
                (true, None) => Err(invalid()),
            };
        }
        let id = id.ok_or_else(invalid)?;
        match (obj.remove("result"), obj.get("error")) {
            (Some(result), None) => Ok(JsonRpcMessage::Response(JsonRpcResponse {
                id,
                result: Ok(result),
            })),
            (None, Some(error)) => {
                let error = JsonRpcErrorObject::from_value(error).ok_or_else(invalid)?;
                Ok(JsonRpcMessage::Response(JsonRpcResponse {
                    id,
                    result: Err(error),
                }))
            }
            _ => Err(invalid()),
        }
    }

    pub fn parse(text: &str) -> Result<Self, McpError> {
        let value: Value = serde_json::from_str(text)
            .map_err(|e| McpError::rpc(error_codes::PARSE_ERROR, format!("Invalid JSON: {e}")))?;
        Self::from_value(value)
    }
}

/// Errors of the MCP client and its transports.
#[derive(Debug, Clone, thiserror::Error)]
pub enum McpError {
    /// A JSON-RPC error the server answered with (or a protocol violation of the server).
    #[error("{message}")]
    Rpc {
        code: i64,
        message: String,
        data: Option<Value>,
    },
    #[error("MCP request timed out after {0}ms")]
    Timeout(u64),
    #[error("{0}")]
    Aborted(String),
    #[error("{0}")]
    ConnectionClosed(String),
    #[error("{message}")]
    Http {
        status: u16,
        message: String,
        body: String,
    },
    /// HTTP 401 (or 403 asking for more scope).
    #[error("MCP server requires authentication")]
    AuthRequired {
        www_authenticate: Option<String>,
        body: String,
    },
    /// HTTP 404 for a request with a session id: the server no longer knows the session.
    #[error("MCP session expired")]
    SessionExpired { body: String },
    /// The server rejected `initialize`, and `server/discover` failed too.
    #[error("{message}")]
    InitializeRejected {
        message: String,
        rejection: Box<McpError>,
        discover_error: Box<McpError>,
    },
    /// Network failures (connection refused, reset, DNS), which are worth retrying.
    #[error("{0}")]
    Network(String),
    /// I/O failures of a transport (spawning a program, writing to it).
    #[error("{0}")]
    Io(String),
    #[error("{0}")]
    Other(String),
}

impl McpError {
    pub fn rpc(code: i64, message: impl Into<String>) -> Self {
        McpError::Rpc {
            code,
            message: message.into(),
            data: None,
        }
    }

    pub fn invalid(message: impl Into<String>) -> Self {
        Self::rpc(error_codes::INVALID_REQUEST, message)
    }

    pub fn closed() -> Self {
        McpError::ConnectionClosed("MCP connection closed".into())
    }

    pub fn aborted() -> Self {
        McpError::Aborted("MCP request aborted".into())
    }

    pub fn other(message: impl Into<String>) -> Self {
        McpError::Other(message.into())
    }

    /// The JSON-RPC error code, for [`McpError::Rpc`].
    pub fn code(&self) -> Option<i64> {
        match self {
            McpError::Rpc { code, .. } => Some(*code),
            _ => None,
        }
    }

    pub fn is_method_not_found(&self) -> bool {
        self.code() == Some(error_codes::METHOD_NOT_FOUND)
    }

    /// Network failures and overloaded or restarting servers, which are worth another attempt.
    pub fn is_transient(&self) -> bool {
        match self {
            McpError::Http { status, .. } => {
                *status == 408 || *status == 429 || (*status >= 500 && *status != 501)
            }
            McpError::Network(_) => true,
            _ => false,
        }
    }

    /// The connection closed under a request.
    pub fn is_connection_lost(&self) -> bool {
        matches!(self, McpError::ConnectionClosed(_))
    }

    /// The error as a JSON-RPC error object, to answer a server request with.
    pub fn to_error_object(&self) -> JsonRpcErrorObject {
        match self {
            McpError::Rpc {
                code,
                message,
                data,
            } => JsonRpcErrorObject {
                code: *code,
                message: message.clone(),
                data: data.clone(),
            },
            other => JsonRpcErrorObject {
                code: error_codes::INTERNAL_ERROR,
                message: other.to_string(),
                data: None,
            },
        }
    }
}

impl From<JsonRpcErrorObject> for McpError {
    fn from(error: JsonRpcErrorObject) -> Self {
        McpError::Rpc {
            code: error.code,
            message: error.message,
            data: error.data,
        }
    }
}

pub fn is_object(value: &Value) -> bool {
    value.is_object()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_messages() {
        let m = JsonRpcMessage::parse(r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#).unwrap();
        assert!(matches!(m, JsonRpcMessage::Request(ref r) if r.id == JsonRpcId::Num(1)));
        let m = JsonRpcMessage::parse(r#"{"jsonrpc":"2.0","method":"notifications/x"}"#).unwrap();
        assert!(matches!(m, JsonRpcMessage::Notification(_)));
        let m = JsonRpcMessage::parse(r#"{"jsonrpc":"2.0","id":"7","result":{}}"#).unwrap();
        assert!(matches!(m, JsonRpcMessage::Response(ref r) if r.result.is_ok()));
        let m =
            JsonRpcMessage::parse(r#"{"jsonrpc":"2.0","id":2,"error":{"code":-1,"message":"x"}}"#)
                .unwrap();
        assert!(matches!(m, JsonRpcMessage::Response(ref r) if r.result.is_err()));
        assert!(JsonRpcMessage::parse(r#"{"jsonrpc":"1.0","id":1,"method":"x"}"#).is_err());
        assert!(JsonRpcMessage::parse(r#"{"jsonrpc":"2.0","id":1}"#).is_err());
        assert!(JsonRpcMessage::parse("not json").is_err());
    }

    #[test]
    fn round_trips() {
        let m =
            JsonRpcMessage::request(JsonRpcId::Num(3), "tools/list", Some(json!({"cursor":"a"})));
        assert_eq!(JsonRpcMessage::parse(&m.to_json()).unwrap(), m);
    }

    #[test]
    fn normalizes_string_ids() {
        assert_eq!(
            JsonRpcId::Str("12".into()).normalize_own(),
            JsonRpcId::Num(12)
        );
        assert_eq!(
            JsonRpcId::Str("012".into()).normalize_own(),
            JsonRpcId::Str("012".into())
        );
        assert_eq!(
            JsonRpcId::Str("x".into()).normalize_own(),
            JsonRpcId::Str("x".into())
        );
    }
}
