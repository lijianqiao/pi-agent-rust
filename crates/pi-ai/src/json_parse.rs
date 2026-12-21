//! Best-effort parsing of incomplete JSON, used while tool-call arguments stream in.
//!
//! Strategy: close any open string and containers; if the result still does not parse
//! (for example a dangling key or a half-written literal), cut back to the previous
//! structural boundary (`,` `{` `[` outside of strings) and try again.

use serde_json::Value;

/// Parse possibly-incomplete JSON. Returns `None` for empty input or if nothing salvageable.
pub fn parse_partial_json(input: &str) -> Option<Value> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
        return Some(v);
    }
    // Structural boundaries outside strings, as byte offsets.
    let boundaries = structural_boundaries(trimmed);
    let mut end = trimmed.len();
    for _ in 0..64 {
        let candidate = close_json(&trimmed[..end]);
        if let Ok(v) = serde_json::from_str::<Value>(&candidate) {
            return Some(v);
        }
        // Cut back to the last boundary strictly before `end`.
        match boundaries.iter().rev().find(|&&b| b < end) {
            Some(&b) => {
                // Keep an opening bracket, drop a comma.
                let ch = trimmed.as_bytes()[b];
                end = if ch == b',' { b } else { b + 1 };
                if end == trimmed.len() {
                    return None;
                }
            }
            None => return None,
        }
    }
    None
}

fn structural_boundaries(s: &str) -> Vec<usize> {
    let mut out = vec![];
    let mut in_string = false;
    let mut escape = false;
    for (i, b) in s.bytes().enumerate() {
        if in_string {
            if escape {
                escape = false;
            } else if b == b'\\' {
                escape = true;
            } else if b == b'"' {
                in_string = false;
            }
            continue;
        }
        match b {
            b'"' => in_string = true,
            b',' | b'{' | b'[' => out.push(i),
            _ => {}
        }
    }
    out
}

/// Close open strings and containers of a JSON prefix.
fn close_json(prefix: &str) -> String {
    let mut stack: Vec<u8> = vec![];
    let mut in_string = false;
    let mut escape = false;
    for b in prefix.bytes() {
        if in_string {
            if escape {
                escape = false;
            } else if b == b'\\' {
                escape = true;
            } else if b == b'"' {
                in_string = false;
            }
            continue;
        }
        match b {
            b'"' => in_string = true,
            b'{' => stack.push(b'}'),
            b'[' => stack.push(b']'),
            b'}' | b']' => {
                stack.pop();
            }
            _ => {}
        }
    }
    let mut out = prefix.to_string();
    if in_string {
        if escape {
            out.pop(); // drop a dangling backslash
        }
        out.push('"');
    }
    let t = out.trim_end().to_string();
    let mut out = t;
    if out.ends_with(',') {
        out.pop();
    }
    while let Some(c) = stack.pop() {
        out.push(c as char);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn complete_json() {
        assert_eq!(parse_partial_json(r#"{"a":1}"#), Some(json!({"a":1})));
    }
    #[test]
    fn open_string() {
        assert_eq!(
            parse_partial_json(r#"{"path":"a.t"#),
            Some(json!({"path":"a.t"}))
        );
    }
    #[test]
    fn dangling_key() {
        assert_eq!(
            parse_partial_json(r#"{"a":"x","b":"#),
            Some(json!({"a":"x"}))
        );
        assert_eq!(parse_partial_json(r#"{"a":"x","b"#), Some(json!({"a":"x"})));
    }
    #[test]
    fn nested() {
        assert_eq!(
            parse_partial_json(r#"{"edits":[{"oldText":"a","newText":"b"},{"oldText":"c"#),
            Some(json!({"edits":[{"oldText":"a","newText":"b"},{"oldText":"c"}]}))
        );
    }
    #[test]
    fn partial_literal() {
        assert_eq!(parse_partial_json(r#"{"a":tr"#), Some(json!({})));
        assert_eq!(parse_partial_json(r#"{"n":12"#), Some(json!({"n":12})));
    }
    #[test]
    fn escape_at_end() {
        assert_eq!(parse_partial_json(r#"{"s":"a\"#), Some(json!({"s":"a"})));
    }
    #[test]
    fn empty() {
        assert_eq!(parse_partial_json("  "), None);
        assert_eq!(parse_partial_json("{"), Some(json!({})));
    }
}
