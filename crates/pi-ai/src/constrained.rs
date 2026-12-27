//! Constrained sampling for tool calls.
//!
//! Port of `packages/ai/src/api/constrained-sampling.ts` and `strict-tool-rejections.ts`.
//!
//! A [`Tool`] can ask the provider to constrain the model's arguments:
//! - `json_schema` with `strict: "prefer" | "require"`: send the tool in the provider's strict
//!   mode, with the schema rewritten to the strict subset (every property required, optional ones
//!   made nullable, `additionalProperties: false`). "prefer" falls back to a normal tool when the
//!   schema or the provider cannot do strict mode; "require" fails instead.
//! - `grammar`: an OpenAI custom tool whose single string argument follows a Lark or regex grammar
//!   (codemode uses this for its script source).

use crate::types::Tool;
use once_cell::sync::Lazy;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StrictPreference {
    Prefer,
    Require,
}

/// Grammar definitions per provider dialect.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct GrammarVariants {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub openai_lark: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub openai_regex: Option<String>,
}

/// `Tool.constrainedSampling`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ConstrainedSampling {
    JsonSchema { strict: StrictPreference },
    Grammar { variants: GrammarVariants },
}

/// Deserializes `false` (the original's "off") as `None`.
pub fn deserialize_optional<'de, D>(d: D) -> Result<Option<ConstrainedSampling>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let v = Value::deserialize(d)?;
    match v {
        Value::Null | Value::Bool(false) => Ok(None),
        other => serde_json::from_value(other)
            .map(Some)
            .map_err(serde::de::Error::custom),
    }
}

/// Returns true when a provider's strict mode rejects this keyword with this value.
pub type UnsupportedKeyword = fn(&str, &Value) -> bool;

const UNSUPPORTED_STRICT_SCHEMA_KEYS: [&str; 16] = [
    "$ref",
    "$defs",
    "definitions",
    "allOf",
    "oneOf",
    "patternProperties",
    "dependentSchemas",
    "dependencies",
    "unevaluatedProperties",
    "propertyNames",
    "contains",
    "prefixItems",
    "not",
    "if",
    "then",
    "else",
];

fn types_of(schema: &Map<String, Value>) -> Vec<&str> {
    match schema.get("type") {
        Some(Value::String(s)) => vec![s.as_str()],
        Some(Value::Array(a)) => a.iter().filter_map(Value::as_str).collect(),
        _ => vec![],
    }
}

fn is_structured(schema: &Value) -> bool {
    let Some(o) = schema.as_object() else {
        return false;
    };
    let t = types_of(o);
    t.contains(&"object")
        || t.contains(&"array")
        || o.contains_key("properties")
        || o.contains_key("items")
}

fn allows_null(schema: &Value) -> bool {
    let Some(o) = schema.as_object() else {
        return false;
    };
    if types_of(o).contains(&"null") {
        return true;
    }
    if o.get("const") == Some(&Value::Null)
        || o.get("enum")
            .and_then(Value::as_array)
            .is_some_and(|e| e.contains(&Value::Null))
    {
        return true;
    }
    o.get("anyOf")
        .and_then(Value::as_array)
        .is_some_and(|a| a.iter().any(allows_null))
}

fn make_node_strict(
    schema: &mut Value,
    unsupported: Option<UnsupportedKeyword>,
) -> Result<(), String> {
    let Some(o) = schema.as_object_mut() else {
        return Err("boolean schemas are unsupported".into());
    };
    for key in UNSUPPORTED_STRICT_SCHEMA_KEYS {
        if o.contains_key(key) {
            return Err(format!("{key} schemas are unsupported"));
        }
    }
    if let Some(check) = unsupported {
        for (k, v) in o.iter() {
            if check(k, v) {
                return Err(format!("{k}: {v} is unsupported"));
            }
        }
    }
    // OpenAI strict mode rejects nodes without a type; a bare enum counts as typed, a bare const does not.
    if !o.contains_key("type") && !o.contains_key("anyOf") && !o.contains_key("enum") {
        return Err("schemas without a type are unsupported".into());
    }
    if let Some(any_of) = o.get_mut("anyOf") {
        let Some(variants) = any_of.as_array_mut().filter(|a| !a.is_empty()) else {
            return Err("anyOf must contain at least one schema".into());
        };
        for v in variants.iter_mut() {
            if is_structured(v) {
                return Err("object and array unions are unsupported".into());
            }
            make_node_strict(v, unsupported)?;
        }
    }
    if let Some(items) = o.get_mut("items") {
        if items.is_array() {
            return Err("tuple schemas are unsupported".into());
        }
        make_node_strict(items, unsupported)?;
    }
    let is_object = o.get("type").and_then(Value::as_str) == Some("object");
    if o.contains_key("properties") && !is_object {
        return Err("properties require type object".into());
    }
    if !is_object {
        return Ok(());
    }
    if let Some(ap) = o.get("additionalProperties") {
        if ap != &Value::Bool(false) {
            return Err("schema-valued or true additionalProperties is unsupported".into());
        }
    }
    if o.get("properties").is_some_and(|p| !p.is_object()) {
        return Err("object properties must be a schema map".into());
    }
    let required: Vec<String> = match o.get("required") {
        None => vec![],
        Some(Value::Array(a)) if a.iter().all(Value::is_string) => {
            a.iter().map(|v| v.as_str().unwrap().to_string()).collect()
        }
        Some(_) => return Err("object required must be a string array".into()),
    };
    let mut properties = match o.remove("properties") {
        Some(Value::Object(p)) => p,
        _ => Map::new(),
    };
    if required.iter().any(|k| !properties.contains_key(k)) {
        return Err("required contains an unknown property".into());
    }
    let names: Vec<String> = properties.keys().cloned().collect();
    for (key, property) in properties.iter_mut() {
        make_node_strict(property, unsupported)?;
        if !required.contains(key) && !allows_null(property) {
            let inner = property.take();
            *property = json!({"anyOf": [inner, {"type": "null"}]});
        }
    }
    o.insert("properties".into(), Value::Object(properties));
    o.insert("required".into(), json!(names));
    o.insert("additionalProperties".into(), json!(false));
    Ok(())
}

/// Convert a tool schema to the strict subset providers expect, or say why it cannot be.
pub fn make_strict_json_schema(
    schema: &Value,
    unsupported: Option<UnsupportedKeyword>,
) -> Result<Value, String> {
    let mut cloned = schema.clone();
    if !cloned.is_object() {
        return Err("root schema must have type object".into());
    }
    make_node_strict(&mut cloned, unsupported)?;
    if cloned.get("type").and_then(Value::as_str) != Some("object") {
        return Err("root schema must have type object".into());
    }
    Ok(cloned)
}

/// Whether a tool asks for strict JSON-schema sampling only when possible.
pub fn prefers_strict(tool: &Tool) -> bool {
    matches!(
        tool.constrained_sampling,
        Some(ConstrainedSampling::JsonSchema {
            strict: StrictPreference::Prefer
        })
    )
}

/// Decide whether a JSON-schema tool goes out in strict mode: `Ok(Some(true))` to send it strict,
/// `Ok(None)` to send it normally, `Err` when the tool requires strict mode and cannot have it.
pub fn resolve_json_schema_strict(
    tool: &Tool,
    supports_strict: bool,
    unsupported: Option<UnsupportedKeyword>,
) -> Result<Option<bool>, String> {
    strict_schema(tool, supports_strict, unsupported).map(|schema| schema.map(|_| true))
}

fn strict_schema(
    tool: &Tool,
    supports_strict: bool,
    unsupported: Option<UnsupportedKeyword>,
) -> Result<Option<Value>, String> {
    let Some(ConstrainedSampling::JsonSchema { strict }) = &tool.constrained_sampling else {
        return Ok(None);
    };
    if supports_strict {
        return match make_strict_json_schema(&tool.parameters, unsupported) {
            Ok(schema) => Ok(Some(schema)),
            Err(e) if *strict == StrictPreference::Require => Err(format!(
                "Tool \"{}\" requires JSON-schema constrained sampling, but {e}.",
                tool.name
            )),
            Err(_) => Ok(None),
        };
    }
    if *strict == StrictPreference::Require {
        return Err(format!(
            "Tool \"{}\" requires JSON-schema constrained sampling, but strict tools are unsupported.",
            tool.name
        ));
    }
    Ok(None)
}

/// The parameters to send: the strict rewrite for strict tools, else the schema as declared.
pub fn tool_parameters(tool: &Tool, strict: Option<bool>) -> Value {
    if strict == Some(true) {
        if let Ok(v) = make_strict_json_schema(&tool.parameters, None) {
            return v;
        }
    }
    tool.parameters.clone()
}

/// A resolved grammar tool.
#[derive(Debug, Clone, PartialEq)]
pub struct GrammarSampling {
    /// `lark` or `regex`.
    pub format: &'static str,
    pub definition: String,
    /// The single required string property the grammar text fills.
    pub input_property: String,
}

fn infer_grammar_input_property(tool: &Tool) -> Result<String, String> {
    let s = &tool.parameters;
    if s.get("type").and_then(Value::as_str) != Some("object") {
        return Err("grammar constrained sampling requires an object parameter schema".into());
    }
    let required = s.get("required").and_then(Value::as_array);
    let Some(prop) = required
        .filter(|r| r.len() == 1)
        .and_then(|r| r[0].as_str())
    else {
        return Err(
            "grammar constrained sampling requires exactly one required string property".into(),
        );
    };
    let Some(def) = s.get("properties").and_then(|p| p.get(prop)) else {
        return Err(format!(
            "grammar constrained sampling requires a properties entry for {prop}"
        ));
    };
    if def.get("type").and_then(Value::as_str) != Some("string") {
        return Err(format!(
            "grammar constrained sampling property {prop} must have type string"
        ));
    }
    Ok(prop.to_string())
}

/// The grammar to send for a grammar tool, when the provider takes OpenAI grammar tools.
pub fn resolve_grammar(
    tool: &Tool,
    supports_grammar_tools: bool,
) -> Result<Option<GrammarSampling>, String> {
    let Some(ConstrainedSampling::Grammar { variants }) = &tool.constrained_sampling else {
        return Ok(None);
    };
    if !supports_grammar_tools {
        return Ok(None);
    }
    let nonempty = |v: &Option<String>| v.clone().filter(|s| !s.trim().is_empty());
    let (format, definition) = match (nonempty(&variants.openai_lark), nonempty(&variants.openai_regex)) {
        (Some(l), _) => ("lark", l),
        (None, Some(r)) => ("regex", r),
        _ => {
            return Err(format!(
                "Tool \"{}\" cannot use grammar constrained sampling: no supported grammar variant was provided.",
                tool.name
            ))
        }
    };
    let input_property = infer_grammar_input_property(tool).map_err(|e| {
        format!(
            "Tool \"{}\" cannot use grammar constrained sampling: {e}.",
            tool.name
        )
    })?;
    Ok(Some(GrammarSampling {
        format,
        definition,
        input_property,
    }))
}

/// Grammar tool name -> its input property, for turning custom tool input back into arguments.
pub fn grammar_input_properties(
    tools: &[Tool],
    supports_grammar_tools: bool,
) -> HashMap<String, String> {
    tools
        .iter()
        .filter_map(|t| {
            resolve_grammar(t, supports_grammar_tools)
                .ok()
                .flatten()
                .map(|g| (t.name.clone(), g.input_property))
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Claude's strict tool limits (shared by Anthropic and Bedrock)
// ---------------------------------------------------------------------------

const STRICT_TOOL_LIMIT_ERROR_MESSAGES: [&str; 3] = [
    "The compiled grammar is too large",
    "Too many strict tools (",
    "Schemas contains too many parameters with union types (",
];

pub const PREFER_STRICT: ConstrainedSampling = ConstrainedSampling::JsonSchema {
    strict: StrictPreference::Prefer,
};
pub(crate) const SCHEMA_FAILURE: &str = "schema_enforcement_failed";
pub(crate) const SCHEMA_ERROR: &str =
    "Claude 输出未匹配严格模式的结构约束 (schema_enforcement_failed)，可以重试";

pub fn strict_tool_rejection_reason(message: &str) -> Option<&'static str> {
    if STRICT_TOOL_LIMIT_ERROR_MESSAGES
        .iter()
        .any(|m| message.contains(m))
    {
        Some("strict_tool_limits_exceeded")
    } else if message.contains("is not supported, because it is not a JSON Schema keyword") {
        Some("strict_tool_schema_unsupported")
    } else if message == SCHEMA_FAILURE {
        Some(SCHEMA_FAILURE)
    } else {
        None
    }
}

/// 只保留实际启用了 prefer 的原始定义，回退时不改 require 工具。
#[derive(Clone, Default)]
pub(crate) struct StrictFallback(Vec<(usize, Value)>);

impl StrictFallback {
    pub fn prepare(
        tools: &[Tool],
        definitions: &mut [Value],
        model: &crate::Model,
        session: Option<&str>,
        unsupported: Option<UnsupportedKeyword>,
    ) -> Result<Self, String> {
        let bedrock = model.api == crate::providers::bedrock::BEDROCK_API;
        let supported = model.compat_bool(if bedrock {
            "supportsStrictMode"
        } else {
            "supportsStrictTools"
        }) == Some(true);
        let rejected = have_strict_tools_been_rejected(session);
        let mut originals = vec![];
        for (i, (tool, def)) in tools.iter().zip(definitions).enumerate() {
            let prefer = prefers_strict(tool);
            if prefer && rejected {
                continue;
            }
            let Some(schema) = strict_schema(tool, supported, unsupported)? else {
                continue;
            };
            if prefer {
                originals.push((i, def.clone()));
            }
            if bedrock {
                def["toolSpec"]["strict"] = json!(true);
                def["toolSpec"]["inputSchema"]["json"] = schema;
            } else {
                def["strict"] = json!(true);
                def["input_schema"] = schema;
            }
        }
        Ok(Self(originals))
    }

    pub fn sent(&self, definitions: &Value) -> bool {
        self.0.iter().any(|(i, def)| {
            let sent = &definitions[*i];
            (sent["strict"] == true && sent["name"] == def["name"])
                || (sent["toolSpec"]["strict"] == true
                    && sent["toolSpec"]["name"] == def["toolSpec"]["name"])
        })
    }

    pub fn restore(&mut self, definitions: &mut Value) {
        for (i, original) in self.0.drain(..) {
            definitions[i] = original;
        }
    }
}

pub(crate) fn record_rejection(
    output: &mut crate::AssistantMessage,
    session: Option<&str>,
    kind: &str,
    reason: &str,
) {
    mark_strict_tools_rejected(session);
    output
        .diagnostics
        .push(json!({"type":kind,"timestamp":crate::now_ms(),"details":{"reason":reason}}));
}

const MAX_SESSIONS_REJECTED: usize = 10_000;
static REJECTED: Lazy<Mutex<VecDeque<String>>> = Lazy::new(|| Mutex::new(VecDeque::new()));

/// Remember that a session's strict tools were rejected, so its later requests send "prefer"
/// tools non-strict right away (trying again would repeat the rejection and miss the cache).
pub fn mark_strict_tools_rejected(session_id: Option<&str>) {
    let Some(id) = session_id else { return };
    let mut set = REJECTED.lock().unwrap_or_else(|e| e.into_inner());
    if !set.iter().any(|s| s == id) {
        set.push_back(id.to_string());
        if set.len() > MAX_SESSIONS_REJECTED {
            set.pop_front();
        }
    }
}

pub fn have_strict_tools_been_rejected(session_id: Option<&str>) -> bool {
    session_id.is_some_and(|id| {
        REJECTED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .any(|s| s == id)
    })
}

/// Forget a session (called when a session ends), or every session with `None`.
pub fn cleanup_session(session_id: Option<&str>) {
    let mut set = REJECTED.lock().unwrap_or_else(|e| e.into_inner());
    match session_id {
        Some(id) => set.retain(|s| s != id),
        None => set.clear(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tool(params: Value, c: Option<ConstrainedSampling>) -> Tool {
        Tool {
            name: "t".into(),
            description: String::new(),
            parameters: params,
            constrained_sampling: c,
        }
    }

    const PREFER: Option<ConstrainedSampling> = Some(ConstrainedSampling::JsonSchema {
        strict: StrictPreference::Prefer,
    });
    const REQUIRE: Option<ConstrainedSampling> = Some(ConstrainedSampling::JsonSchema {
        strict: StrictPreference::Require,
    });

    #[test]
    fn strict_rewrite_makes_optional_properties_nullable() {
        let schema = json!({
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "limit": {"type": "number"},
                "mode": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                "edits": {"type": "array", "items": {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}}
            },
            "required": ["path", "edits"]
        });
        let strict = make_strict_json_schema(&schema, None).unwrap();
        assert_eq!(
            strict["required"],
            json!(["path", "limit", "mode", "edits"])
        );
        assert_eq!(strict["additionalProperties"], false);
        assert_eq!(
            strict["properties"]["limit"],
            json!({"anyOf": [{"type": "number"}, {"type": "null"}]})
        );
        assert_eq!(strict["properties"]["mode"], schema["properties"]["mode"]);
        assert_eq!(
            strict["properties"]["edits"]["items"]["additionalProperties"],
            false
        );
    }

    #[test]
    fn prefer_falls_back_and_require_fails() {
        let bad = json!({"type": "object", "properties": {"x": {"oneOf": [{"type": "string"}]}}});
        assert_eq!(
            resolve_json_schema_strict(&tool(bad.clone(), PREFER), true, None),
            Ok(None)
        );
        assert!(resolve_json_schema_strict(&tool(bad, REQUIRE), true, None)
            .unwrap_err()
            .contains("oneOf schemas are unsupported"));
        let ok = json!({"type": "object", "properties": {"x": {"type": "string"}}});
        assert_eq!(
            resolve_json_schema_strict(&tool(ok.clone(), PREFER), true, None),
            Ok(Some(true))
        );
        assert_eq!(
            resolve_json_schema_strict(&tool(ok.clone(), PREFER), false, None),
            Ok(None)
        );
        assert!(
            resolve_json_schema_strict(&tool(ok.clone(), REQUIRE), false, None)
                .unwrap_err()
                .contains("strict tools are unsupported")
        );
        assert_eq!(
            resolve_json_schema_strict(&tool(ok, None), true, None),
            Ok(None)
        );
        let check: UnsupportedKeyword = |k, _| k == "minimum";
        let min = json!({"type": "object", "properties": {"n": {"type": "number", "minimum": 1}}});
        assert_eq!(
            resolve_json_schema_strict(&tool(min, PREFER), true, Some(check)),
            Ok(None)
        );
    }

    #[test]
    fn grammar_tools_and_serde() {
        let params = json!({"type": "object", "properties": {"source": {"type": "string"}}, "required": ["source"]});
        let g = Some(ConstrainedSampling::Grammar {
            variants: GrammarVariants {
                openai_lark: Some("start: /.+/".into()),
                openai_regex: None,
            },
        });
        let t = tool(params, g);
        assert_eq!(resolve_grammar(&t, false), Ok(None));
        let r = resolve_grammar(&t, true).unwrap().unwrap();
        assert_eq!((r.format, r.input_property.as_str()), ("lark", "source"));
        let v = serde_json::to_value(&t).unwrap();
        assert_eq!(
            v["constrainedSampling"],
            json!({"type": "grammar", "variants": {"openai_lark": "start: /.+/"}})
        );
        let back: Tool = serde_json::from_value(
            json!({"name": "a", "description": "", "parameters": {}, "constrainedSampling": false}),
        )
        .unwrap();
        assert_eq!(back.constrained_sampling, None);
        let back: Tool = serde_json::from_value(json!({"name": "a", "description": "", "parameters": {}, "constrainedSampling": {"type": "json_schema", "strict": "prefer"}})).unwrap();
        assert!(prefers_strict(&back));
    }

    #[test]
    fn strict_limit_sessions() {
        assert_eq!(
            strict_tool_rejection_reason("Too many strict tools (21 > 20)"),
            Some("strict_tool_limits_exceeded")
        );
        assert_eq!(strict_tool_rejection_reason("Invalid tool schema"), None);
        assert_eq!(
            strict_tool_rejection_reason(SCHEMA_FAILURE),
            Some(SCHEMA_FAILURE)
        );
        mark_strict_tools_rejected(Some("s-limits"));
        assert!(have_strict_tools_been_rejected(Some("s-limits")));
        cleanup_session(Some("s-limits"));
        assert!(!have_strict_tools_been_rejected(Some("s-limits")));
    }
}
