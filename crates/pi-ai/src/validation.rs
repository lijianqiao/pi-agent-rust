//! Tool argument validation with coercion.
//!
//! Port of `packages/ai/src/utils/validation.ts` together with the parts of `pi-schema` it relies on
//! (coercion and the error explainer). Models often send `"42"` for a number, a single value for an
//! array, or `null` for an omitted optional property, so arguments are coerced towards the schema
//! first and then checked. Supported keywords: `type` (also arrays), `enum`, `const`, `properties`,
//! `required`, `additionalProperties`, `patternProperties`, `items`, `prefixItems`, `anyOf`, `oneOf`,
//! `allOf`, `not`, `minLength`, `maxLength`, `pattern`, `minimum`, `maximum`, `exclusiveMinimum`,
//! `exclusiveMaximum`, `multipleOf`, `minItems`, `maxItems`, `uniqueItems`, `minProperties`,
//! `maxProperties`, local `$ref` (`#/...`).

use crate::types::{Tool, ToolCall};
use serde_json::{Map, Value};

/// One validation failure: a JSON Pointer and a message.
#[derive(Debug, Clone, PartialEq)]
pub struct ValidationError {
    pub path: String,
    pub message: String,
}

/// Validate (and coerce) the arguments of `tool_call` against `tool.parameters`.
/// Returns the coerced arguments, or the error text the model sees.
pub fn validate_tool_arguments(tool: &Tool, tool_call: &ToolCall) -> Result<Value, String> {
    if let Some(err) = &tool_call.arguments_error {
        return Err(format!(
            "Invalid arguments for tool \"{}\": {}",
            tool_call.name, err
        ));
    }
    let schema = &tool.parameters;
    check_schema(schema)?;
    let coerced = coerce(&tool_call.arguments, schema, schema);
    let errors = validate_at(&coerced, schema, schema, "");
    if errors.is_empty() {
        return Ok(coerced);
    }
    let lines: Vec<String> = errors
        .iter()
        .map(|e| format!("  - {}: {}", format_path(&e.path), e.message))
        .collect();
    Err(format!(
        "Validation failed for tool \"{}\":\n{}\n\nReceived arguments:\n{}",
        tool_call.name,
        lines.join("\n"),
        serde_json::to_string_pretty(&tool_call.arguments).unwrap_or_default()
    ))
}

/// Find a tool by name and validate the call against it.
pub fn validate_tool_call(tools: &[Tool], tool_call: &ToolCall) -> Result<Value, String> {
    let Some(tool) = tools.iter().find(|t| t.name == tool_call.name) else {
        return Err(format!("Tool \"{}\" not found", tool_call.name));
    };
    validate_tool_arguments(tool, tool_call)
}

/// `/edits/0/oldText` -> `edits.0.oldText`; the empty pointer is `root`.
fn format_path(pointer: &str) -> String {
    if pointer.is_empty() {
        return "root".into();
    }
    pointer[1..]
        .split('/')
        .map(|s| s.replace("~1", "/").replace("~0", "~"))
        .collect::<Vec<_>>()
        .join(".")
}

fn pointer(base: &str, key: &str) -> String {
    format!("{}/{}", base, key.replace('~', "~0").replace('/', "~1"))
}

// ---------------------------------------------------------------------------
// $ref resolution
// ---------------------------------------------------------------------------

// Check before either coercion or validation. Bound expanded references as well as depth.
fn check_schema(root: &Value) -> Result<(), String> {
    let mut pending = vec![(root, 0)];
    let mut count = 0;
    while let Some((s, depth)) = pending.pop() {
        count += 1;
        if depth > 32 || count > 8192 {
            return Err("Schema is recursive or too complex".into());
        }
        let Some(obj) = s.as_object() else { continue };
        let mut push = |sub| pending.push((sub, depth + 1));
        for (key, val) in obj {
            match key.as_str() {
                "$ref" => {
                    let sub = val
                        .as_str()
                        .and_then(|v| v.strip_prefix('#'))
                        .and_then(|p| root.pointer(p))
                        .ok_or_else(|| "Invalid local schema reference".to_owned())?;
                    push(sub);
                }
                "pattern" => {
                    regex::Regex::new(val.as_str().ok_or("Invalid pattern")?)
                        .map_err(|_| "Unsupported schema pattern")?;
                }
                "properties" | "patternProperties" => {
                    if let Some(props) = val.as_object() {
                        for (name, sub) in props {
                            if key == "patternProperties" {
                                regex::Regex::new(name)
                                    .map_err(|_| "Unsupported property pattern")?;
                            }
                            push(sub);
                        }
                    }
                }
                "items"
                | "additionalItems"
                | "additionalProperties"
                | "not"
                | "allOf"
                | "anyOf"
                | "oneOf"
                | "prefixItems" => {
                    if let Some(items) = val.as_array() {
                        for sub in items {
                            push(sub)
                        }
                    } else {
                        push(val)
                    }
                }
                _ => {}
            }
        }
    }
    Ok(())
}

fn resolve<'a>(schema: &'a Value, root: &'a Value) -> &'a Value {
    let mut current = schema;
    for _ in 0..32 {
        let Some(r) = current.get("$ref").and_then(|v| v.as_str()) else {
            return current;
        };
        let Some(path) = r.strip_prefix('#') else {
            return current;
        };
        match root.pointer(path) {
            Some(target) => current = target,
            None => return current,
        }
    }
    current
}

fn types_of(schema: &Value) -> Vec<String> {
    match schema.get("type") {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a
            .iter()
            .filter_map(|v| v.as_str().map(String::from))
            .collect(),
        _ => vec![],
    }
}

fn is_type(value: &Value, ty: &str) -> bool {
    match ty {
        "number" => value.is_number(),
        "integer" => match value {
            Value::Number(n) => {
                n.is_i64() || n.is_u64() || n.as_f64().is_some_and(|f| f.fract() == 0.0)
            }
            _ => false,
        },
        "boolean" => value.is_boolean(),
        "string" => value.is_string(),
        "null" => value.is_null(),
        "array" => value.is_array(),
        "object" => value.is_object(),
        _ => false,
    }
}

fn type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(n) => {
            if n.is_i64() || n.is_u64() {
                "integer"
            } else {
                "number"
            }
        }
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

// ---------------------------------------------------------------------------
// Coercion
// ---------------------------------------------------------------------------

fn number_value(f: f64) -> Value {
    if f.fract() == 0.0 && f.abs() < 9.0e15 {
        Value::from(f as i64)
    } else {
        serde_json::Number::from_f64(f)
            .map(Value::Number)
            .unwrap_or(Value::Null)
    }
}

fn coerce_primitive(value: &Value, ty: &str) -> Value {
    match ty {
        "number" | "integer" => match value {
            Value::Null => Value::from(0),
            Value::String(s) if !s.trim().is_empty() => match s.trim().parse::<f64>() {
                Ok(f) if f.is_finite() && (ty == "number" || f.fract() == 0.0) => number_value(f),
                _ => value.clone(),
            },
            Value::Bool(b) => Value::from(if *b { 1 } else { 0 }),
            Value::Number(n) if ty == "integer" => {
                // "3.0" style floats that are whole stay as integers.
                match n.as_f64() {
                    Some(f) if f.fract() == 0.0 => number_value(f),
                    _ => value.clone(),
                }
            }
            _ => value.clone(),
        },
        "boolean" => match value {
            Value::Null => Value::Bool(false),
            Value::String(s) if s == "true" => Value::Bool(true),
            Value::String(s) if s == "false" => Value::Bool(false),
            Value::Number(n) if n.as_f64() == Some(1.0) => Value::Bool(true),
            Value::Number(n) if n.as_f64() == Some(0.0) => Value::Bool(false),
            _ => value.clone(),
        },
        "string" => match value {
            Value::Null => Value::String(String::new()),
            Value::Number(n) => Value::String(n.to_string()),
            Value::Bool(b) => Value::String(b.to_string()),
            _ => value.clone(),
        },
        "null" => match value {
            Value::String(s) if s.is_empty() => Value::Null,
            Value::Bool(false) => Value::Null,
            Value::Number(n) if n.as_f64() == Some(0.0) => Value::Null,
            _ => value.clone(),
        },
        _ => value.clone(),
    }
}

/// Does `schema` accept `null`?
fn accepts_null(schema: &Value, root: &Value) -> bool {
    let s = resolve(schema, root);
    if s.as_bool() == Some(true) {
        return true;
    }
    let types = types_of(s);
    if types.iter().any(|t| t == "null") {
        return true;
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(Value::Array(branches)) = s.get(key) {
            if branches.iter().any(|b| accepts_null(b, root)) {
                return true;
            }
        }
    }
    if s.get("const") == Some(&Value::Null) {
        return true;
    }
    if let Some(Value::Array(e)) = s.get("enum") {
        if e.contains(&Value::Null) {
            return true;
        }
    }
    false
}

fn coerce(value: &Value, schema: &Value, root: &Value) -> Value {
    if value.is_null() {
        return Value::Null;
    }
    let schema = resolve(schema, root);
    if !schema.is_object() {
        return value.clone();
    }
    let mut next = value.clone();

    if let Some(Value::Array(all)) = schema.get("allOf") {
        for member in all {
            next = coerce(&next, member, root);
        }
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(Value::Array(branches)) = schema.get(key) {
            // A union takes the first branch whose coercion passes.
            for b in branches {
                let c = coerce(&next, b, root);
                if validate_at(&c, b, root, "").is_empty() {
                    next = c;
                    break;
                }
            }
        }
    }

    // const / enum: try to coerce a primitive towards a listed value of another type.
    let mut candidates: Vec<Value> = vec![];
    if let Some(c) = schema.get("const") {
        candidates.push(c.clone());
    }
    if let Some(Value::Array(e)) = schema.get("enum") {
        candidates.extend(e.iter().cloned());
    }
    if !candidates.is_empty() && !candidates.contains(&next) {
        for c in &candidates {
            let coerced =
                coerce_primitive(&next, type_name(c).replace("integer", "number").as_str());
            if &coerced == c
                || (c.is_number() && coerced.as_f64() == c.as_f64() && coerced.is_number())
            {
                next = c.clone();
                break;
            }
        }
    }

    let types = types_of(schema);
    if !types.is_empty() && !types.iter().any(|t| is_type(&next, t)) {
        // A single value for an array becomes a one-item array.
        if types.iter().any(|t| t == "array") && !next.is_null() {
            next = Value::Array(vec![next]);
        } else {
            for t in &types {
                let candidate = coerce_primitive(&next, t);
                if is_type(&candidate, t) {
                    next = candidate;
                    break;
                }
            }
        }
    }
    // Integer-valued floats for integer schemas.
    if types.iter().any(|t| t == "integer") {
        if let Value::Number(n) = &next {
            if !(n.is_i64() || n.is_u64()) {
                next = coerce_primitive(&next, "integer");
            }
        }
    }

    let looks_object = types.iter().any(|t| t == "object")
        || (types.is_empty() && schema.get("properties").is_some());
    if looks_object {
        if let Value::Object(obj) = &next {
            next = Value::Object(coerce_properties(obj, schema, root));
        }
    }
    let looks_array = types.iter().any(|t| t == "array")
        || (types.is_empty()
            && (schema.get("items").is_some() || schema.get("prefixItems").is_some()));
    if looks_array {
        if let Value::Array(items) = &next {
            next = Value::Array(coerce_items(items, schema, root));
        }
    }
    next
}

fn coerce_properties(obj: &Map<String, Value>, schema: &Value, root: &Value) -> Map<String, Value> {
    let props = schema.get("properties").and_then(|p| p.as_object());
    let required: Vec<&str> = schema
        .get("required")
        .and_then(|r| r.as_array())
        .map(|a| a.iter().filter_map(|v| v.as_str()).collect())
        .unwrap_or_default();
    let pattern_props = schema.get("patternProperties").and_then(|p| p.as_object());
    let additional = schema.get("additionalProperties");
    let mut out = Map::new();
    for (k, v) in obj {
        let prop_schema = props.and_then(|p| p.get(k));
        if let Some(ps) = prop_schema {
            // A null in an optional property that rejects null is dropped, as if omitted.
            if v.is_null() && !required.contains(&k.as_str()) && !accepts_null(ps, root) {
                continue;
            }
            out.insert(k.clone(), coerce(v, ps, root));
            continue;
        }
        let mut matched = false;
        let mut value = v.clone();
        if let Some(pp) = pattern_props {
            for (pattern, ps) in pp {
                if regex::Regex::new(pattern).is_ok_and(|re| re.is_match(k)) {
                    value = coerce(&value, ps, root);
                    matched = true;
                }
            }
        }
        if !matched {
            if let Some(add) = additional.filter(|a| a.is_object()) {
                value = coerce(&value, add, root);
            }
        }
        out.insert(k.clone(), value);
    }
    out
}

fn coerce_items(items: &[Value], schema: &Value, root: &Value) -> Vec<Value> {
    let prefix = schema
        .get("prefixItems")
        .and_then(|p| p.as_array())
        .or_else(|| schema.get("items").and_then(|i| i.as_array()));
    let rest = schema.get("items").filter(|i| i.is_object());
    items
        .iter()
        .enumerate()
        .map(|(i, item)| {
            if let Some(p) = prefix.and_then(|p| p.get(i)) {
                coerce(item, p, root)
            } else if let Some(r) = rest {
                coerce(item, r, root)
            } else {
                item.clone()
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------------

/// Validate `value` against a schema; an empty list means valid.
pub fn validate(value: &Value, schema: &Value) -> Vec<ValidationError> {
    if let Err(message) = check_schema(schema) {
        return vec![ValidationError {
            path: String::new(),
            message,
        }];
    }
    validate_at(value, schema, schema, "")
}

fn list_values(values: &[Value]) -> String {
    values
        .iter()
        .map(|v| serde_json::to_string(v).unwrap_or_default())
        .collect::<Vec<_>>()
        .join(", ")
}

fn validate_at(value: &Value, schema: &Value, root: &Value, path: &str) -> Vec<ValidationError> {
    let mut errors = vec![];
    let schema = resolve(schema, root);
    match schema {
        Value::Bool(true) => return errors,
        Value::Bool(false) => {
            errors.push(ValidationError {
                path: path.into(),
                message: "no value is allowed here".into(),
            });
            return errors;
        }
        Value::Object(_) => {}
        _ => return errors,
    }
    let mut push = |message: String, at: &str| {
        errors.push(ValidationError {
            path: at.to_string(),
            message,
        })
    };

    let types = types_of(schema);
    if !types.is_empty() && !types.iter().any(|t| is_type(value, t)) {
        push(
            format!("expected {}, got {}", types.join(" or "), type_name(value)),
            path,
        );
        // Further checks would only repeat the type error.
        return errors;
    }
    if let Some(Value::Array(e)) = schema.get("enum") {
        if !e.contains(value) {
            push(format!("expected one of {}", list_values(e)), path);
        }
    }
    if let Some(c) = schema.get("const") {
        if c != value {
            push(
                format!("expected {}", serde_json::to_string(c).unwrap_or_default()),
                path,
            );
        }
    }
    if let Some(not) = schema.get("not") {
        if validate_at(value, not, root, path).is_empty() {
            push("must not match the schema in not".into(), path);
        }
    }

    let mut nested: Vec<ValidationError> = vec![];
    if let Some(Value::Array(all)) = schema.get("allOf") {
        for member in all {
            nested.extend(validate_at(value, member, root, path));
        }
    }
    if let Some(Value::Array(any)) = schema.get("anyOf") {
        let results: Vec<Vec<ValidationError>> = any
            .iter()
            .map(|b| validate_at(value, b, root, path))
            .collect();
        if !results.iter().any(|r| r.is_empty()) {
            // Report the branch with the fewest errors: usually the one the model meant.
            if let Some(best) = results.into_iter().min_by_key(|r| r.len()) {
                nested.extend(best);
            }
        }
    }
    if let Some(Value::Array(one)) = schema.get("oneOf") {
        let results: Vec<Vec<ValidationError>> = one
            .iter()
            .map(|b| validate_at(value, b, root, path))
            .collect();
        let passing = results.iter().filter(|r| r.is_empty()).count();
        if passing == 0 {
            if let Some(best) = results.into_iter().min_by_key(|r| r.len()) {
                nested.extend(best);
            }
        } else if passing > 1 {
            nested.push(ValidationError {
                path: path.into(),
                message: "expected exactly one schema in oneOf to match".into(),
            });
        }
    }

    match value {
        Value::String(s) => {
            let len = s.chars().count() as u64;
            if let Some(min) = schema.get("minLength").and_then(|v| v.as_u64()) {
                if len < min {
                    push(format!("expected at least {min} characters"), path);
                }
            }
            if let Some(max) = schema.get("maxLength").and_then(|v| v.as_u64()) {
                if len > max {
                    push(format!("expected at most {max} characters"), path);
                }
            }
            if let Some(p) = schema.get("pattern").and_then(|v| v.as_str()) {
                if let Ok(re) = regex::Regex::new(p) {
                    if !re.is_match(s) {
                        push(format!("expected to match {p}"), path);
                    }
                }
            }
        }
        Value::Number(n) => {
            let v = n.as_f64().unwrap_or(0.0);
            let num = |k: &str| schema.get(k).and_then(|x| x.as_f64());
            let fmt = |k: &str| schema.get(k).map(|x| x.to_string()).unwrap_or_default();
            if num("minimum").is_some_and(|m| v < m) {
                push(format!("expected >= {}", fmt("minimum")), path);
            }
            if num("maximum").is_some_and(|m| v > m) {
                push(format!("expected <= {}", fmt("maximum")), path);
            }
            if num("exclusiveMinimum").is_some_and(|m| v <= m) {
                push(format!("expected > {}", fmt("exclusiveMinimum")), path);
            }
            if num("exclusiveMaximum").is_some_and(|m| v >= m) {
                push(format!("expected < {}", fmt("exclusiveMaximum")), path);
            }
            if let Some(m) = num("multipleOf") {
                if m > 0.0 && ((v / m) - (v / m).round()).abs() > 1e-9 {
                    push(
                        format!("expected a multiple of {}", fmt("multipleOf")),
                        path,
                    );
                }
            }
        }
        Value::Object(obj) => {
            let props = schema.get("properties").and_then(|p| p.as_object());
            if let Some(Value::Array(req)) = schema.get("required") {
                for r in req.iter().filter_map(|r| r.as_str()) {
                    if !obj.contains_key(r) {
                        push("missing".into(), &pointer(path, r));
                    }
                }
            }
            let pattern_props = schema.get("patternProperties").and_then(|p| p.as_object());
            for (k, v) in obj {
                let mut matched = false;
                if let Some(ps) = props.and_then(|p| p.get(k)) {
                    matched = true;
                    nested.extend(validate_at(v, ps, root, &pointer(path, k)));
                }
                if let Some(pp) = pattern_props {
                    for (pattern, ps) in pp {
                        if regex::Regex::new(pattern).is_ok_and(|re| re.is_match(k)) {
                            matched = true;
                            nested.extend(validate_at(v, ps, root, &pointer(path, k)));
                        }
                    }
                }
                if !matched {
                    match schema.get("additionalProperties") {
                        Some(Value::Bool(false)) => push("unknown field".into(), &pointer(path, k)),
                        Some(add @ Value::Object(_)) => {
                            nested.extend(validate_at(v, add, root, &pointer(path, k)))
                        }
                        _ => {}
                    }
                }
            }
            let n = obj.len() as u64;
            if let Some(min) = schema.get("minProperties").and_then(|v| v.as_u64()) {
                if n < min {
                    push(format!("expected at least {min} properties"), path);
                }
            }
            if let Some(max) = schema.get("maxProperties").and_then(|v| v.as_u64()) {
                if n > max {
                    push(format!("expected at most {max} properties"), path);
                }
            }
        }
        Value::Array(items) => {
            let prefix = schema
                .get("prefixItems")
                .and_then(|p| p.as_array())
                .or_else(|| schema.get("items").and_then(|i| i.as_array()));
            let rest = schema.get("items").filter(|i| !i.is_array());
            for (i, item) in items.iter().enumerate() {
                let p = pointer(path, &i.to_string());
                if let Some(ps) = prefix.and_then(|pr| pr.get(i)) {
                    nested.extend(validate_at(item, ps, root, &p));
                } else if let Some(r) = rest {
                    nested.extend(validate_at(item, r, root, &p));
                }
            }
            let n = items.len() as u64;
            if let Some(min) = schema.get("minItems").and_then(|v| v.as_u64()) {
                if n < min {
                    push(format!("expected at least {min} items"), path);
                }
            }
            if let Some(max) = schema.get("maxItems").and_then(|v| v.as_u64()) {
                if n > max {
                    push(format!("expected at most {max} items"), path);
                }
            }
            if schema.get("uniqueItems") == Some(&Value::Bool(true)) {
                let mut seen: Vec<&Value> = vec![];
                for it in items {
                    if seen.contains(&it) {
                        push("expected unique items".into(), path);
                        break;
                    }
                    seen.push(it);
                }
            }
        }
        _ => {}
    }
    errors.extend(nested);
    errors
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tool(params: Value) -> Tool {
        Tool {
            constrained_sampling: None,
            name: "t".into(),
            description: String::new(),
            parameters: params,
        }
    }
    fn call(args: Value) -> ToolCall {
        ToolCall {
            id: "1".into(),
            name: "t".into(),
            arguments: args,
            thought_signature: None,
            namespace: None,
            arguments_error: None,
        }
    }

    #[test]
    fn coerces_numbers_booleans_arrays_and_nulls() {
        let t = tool(json!({
            "type": "object",
            "properties": {
                "n": {"type": "number"},
                "i": {"type": "integer"},
                "b": {"type": "boolean"},
                "a": {"type": "array", "items": {"type": "string"}},
                "opt": {"type": "string"}
            },
            "required": ["n", "i", "b", "a"]
        }));
        let v = validate_tool_arguments(
            &t,
            &call(json!({"n": "4.5", "i": "3", "b": "true", "a": "x", "opt": null})),
        )
        .unwrap();
        assert_eq!(v, json!({"n": 4.5, "i": 3, "b": true, "a": ["x"]}));
    }

    #[test]
    fn rejects_unsafe_schema_or_required_null() {
        for schema in [
            json!({"$ref":"#"}),
            json!({"anyOf":[{"$ref":"#"}]}),
            json!({"pattern":"(?=a)"}),
        ] {
            assert!(validate_tool_arguments(&tool(schema), &call(json!({}))).is_err());
        }
        let t =
            tool(json!({"type":"object","properties":{"n":{"type":"number"}},"required":["n"]}));
        assert!(validate_tool_arguments(&t, &call(json!({"n":null}))).is_err());
    }

    #[test]
    fn reports_errors_with_dotted_paths() {
        let t = tool(json!({
            "type": "object",
            "properties": {"edits": {"type": "array", "items": {"type": "object", "properties": {"oldText": {"type": "string"}}, "required": ["oldText"]}}},
            "required": ["path", "edits"]
        }));
        let err = validate_tool_arguments(&t, &call(json!({"edits": [{}]}))).unwrap_err();
        assert!(
            err.starts_with("Validation failed for tool \"t\":\n"),
            "{err}"
        );
        assert!(err.contains("  - path: missing"), "{err}");
        assert!(err.contains("  - edits.0.oldText: missing"), "{err}");
        assert!(err.contains("Received arguments:\n{"), "{err}");
    }

    #[test]
    fn arguments_error_is_reported_first() {
        let t = tool(json!({"type": "object"}));
        let mut c = call(json!({}));
        c.arguments_error = Some("bad json".into());
        assert_eq!(
            validate_tool_arguments(&t, &c).unwrap_err(),
            "Invalid arguments for tool \"t\": bad json"
        );
    }

    #[test]
    fn enums_refs_and_unions() {
        let schema = json!({
            "type": "object",
            "$defs": {"mode": {"type": "string", "enum": ["a", "b"]}},
            "properties": {
                "m": {"$ref": "#/$defs/mode"},
                "u": {"anyOf": [{"type": "integer"}, {"type": "string"}]}
            },
            "additionalProperties": false
        });
        assert!(validate(&json!({"m": "a", "u": 1}), &schema).is_empty());
        let errs = validate(&json!({"m": "c", "x": 1}), &schema);
        assert!(errs
            .iter()
            .any(|e| e.message == "expected one of \"a\", \"b\""));
        assert!(errs
            .iter()
            .any(|e| e.message == "unknown field" && e.path == "/x"));
        let t = tool(schema);
        assert_eq!(
            validate_tool_arguments(&t, &call(json!({"u": "5"}))).unwrap(),
            json!({"u": 5})
        );
    }
}
