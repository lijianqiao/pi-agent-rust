//! MCP tool schemas in the shapes LLM tool APIs and code mode scripts accept.

use serde_json::{json, Map, Value};

/// The tool's input schema as an object schema. Tool parameters must be objects, MCP servers may omit
/// `type`, and some providers reject object schemas without `properties`. Other keywords are kept.
pub fn normalize_mcp_input_schema(schema: &Value) -> Value {
    let mut obj = schema.as_object().cloned().unwrap_or_default();
    if obj.get("type").is_none_or(Value::is_null) {
        obj.insert("type".into(), json!("object"));
    }
    if !obj.contains_key("properties") {
        obj.insert("properties".into(), json!({}));
    }
    Value::Object(obj)
}

fn is_property_name(name: &str) -> bool {
    (1..=64).contains(&name.len())
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'.' || b == b'-')
}

/// Whether every property name in the input schema, at any depth, is one LLM tool APIs accept. A tool
/// with another name (`$vectorSearch`) cannot be declared to the model, only called by programs.
pub fn is_mcp_input_schema_declarable(schema: &Value) -> bool {
    match schema {
        Value::Array(items) => items.iter().all(is_mcp_input_schema_declarable),
        Value::Object(obj) => obj.iter().all(|(key, value)| {
            if key == "properties" {
                if let Value::Object(props) = value {
                    return props
                        .iter()
                        .all(|(n, p)| is_property_name(n) && is_mcp_input_schema_declarable(p));
                }
            }
            matches!(key.as_str(), "const" | "enum" | "default" | "examples")
                || is_mcp_input_schema_declarable(value)
        }),
        _ => true,
    }
}

const DATA_KEYWORDS: &[&str] = &["const", "enum", "default", "examples"];
const MAP_KEYWORDS: &[&str] = &[
    "properties",
    "patternProperties",
    "dependentSchemas",
    "dependencies",
    "$defs",
    "definitions",
];

/// Output schema of an MCP tool: the `CallToolResult` programs receive (without `_meta`), with the
/// tool's own output schema as `structuredContent`.
pub fn create_mcp_result_schema(structured_content_schema: Option<&Value>) -> Value {
    let content_block = json!({
        "title": "McpContent",
        "type": "object",
        "properties": {
            "type": {"enum": ["text", "image", "audio", "resource_link", "resource"]},
            "text": {"type": "string"},
            "data": {"type": "string"},
            "mimeType": {"type": "string"}
        },
        "required": ["type"],
        "additionalProperties": true
    });
    let structured = match structured_content_schema {
        Some(s) if s.is_object() => relocate_schema(s, "#/properties/structuredContent"),
        _ => json!({}),
    };
    json!({
        "type": "object",
        "properties": {
            "content": {"type": "array", "items": content_block},
            "structuredContent": structured,
            "isError": {"type": "boolean"}
        },
        "required": ["content"],
        "additionalProperties": true
    })
}

/// `schema` as a subschema at `pointer` of another schema: local references are rewritten to point
/// below `pointer`.
fn relocate_schema(schema: &Value, pointer: &str) -> Value {
    match schema {
        Value::Array(items) => {
            Value::Array(items.iter().map(|i| relocate_schema(i, pointer)).collect())
        }
        Value::Object(obj) => {
            let mut out = Map::new();
            for (key, value) in obj {
                let relocated = match (key.as_str(), value) {
                    ("$ref", Value::String(r)) if r == "#" || r.starts_with("#/") => {
                        Value::String(format!("{pointer}{}", &r[1..]))
                    }
                    (k, v) if DATA_KEYWORDS.contains(&k) => v.clone(),
                    (k, Value::Object(map)) if MAP_KEYWORDS.contains(&k) => Value::Object(
                        map.iter()
                            .map(|(n, s)| (n.clone(), relocate_schema(s, pointer)))
                            .collect(),
                    ),
                    (_, v) => relocate_schema(v, pointer),
                };
                out.insert(key.clone(), relocated);
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes() {
        assert_eq!(
            normalize_mcp_input_schema(&json!({})),
            json!({"type": "object", "properties": {}})
        );
        let s = json!({"type": "object", "properties": {"a": {}}, "required": ["a"]});
        assert_eq!(normalize_mcp_input_schema(&s), s);
    }

    #[test]
    fn declarable() {
        assert!(is_mcp_input_schema_declarable(
            &json!({"properties": {"a.b": {"type": "string"}}})
        ));
        assert!(!is_mcp_input_schema_declarable(
            &json!({"properties": {"$x": {}}})
        ));
        assert!(!is_mcp_input_schema_declarable(
            &json!({"properties": {"a": {"properties": {"b<": {}}}}})
        ));
        assert!(is_mcp_input_schema_declarable(
            &json!({"properties": {"a": {"default": {"$x": 1}}}})
        ));
    }

    #[test]
    fn relocates_refs() {
        let s = create_mcp_result_schema(Some(
            &json!({"$ref": "#/$defs/A", "$defs": {"A": {"const": {"$ref": "#"}}}}),
        ));
        let sc = &s["properties"]["structuredContent"];
        assert_eq!(sc["$ref"], json!("#/properties/structuredContent/$defs/A"));
        assert_eq!(sc["$defs"]["A"]["const"], json!({"$ref": "#"}));
        assert_eq!(
            create_mcp_result_schema(None)["properties"]["structuredContent"],
            json!({})
        );
    }
}
