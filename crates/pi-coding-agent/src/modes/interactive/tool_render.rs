//! How tool calls and results look in the chat (port of `core/tools/renderers/*.ts`,
//! `render-utils.ts`, `components/diff.ts` and `keybinding-hints.ts`).
//!
//! Each tool gets a one-line "call" header (`$ ls -la`, `read src/main.rs:1-20`, ...) and a
//! result body. Bodies are collapsed to a short preview until the user toggles expansion
//! with ctrl+o.

use super::theme::Theme;
use pi_agent::types::AgentToolResult;
use pi_ai::types::Content;
use pi_tui::utils::wrap_text_with_ansi;
use serde_json::Value;

/// `ctrl+o` in dim + ` to expand` in muted, like `keyHint("app.tools.expand", "to expand")`.
pub fn key_hint(t: &Theme, key: &str, desc: &str) -> String {
    format!("{}{}", t.fg("dim", key), t.fg("muted", &format!(" {desc}")))
}

/// The key bound to "Toggle tool output".
pub const EXPAND_KEY: &str = "ctrl+o";

fn str_arg<'a>(args: &'a Value, keys: &[&str]) -> Option<&'a str> {
    keys.iter()
        .find_map(|k| args.get(*k).and_then(Value::as_str))
}

/// `[invalid arg]` in the error color.
fn invalid_arg(t: &Theme) -> String {
    t.fg("error", "[invalid arg]")
}

/// Replace the home directory with `~`.
pub fn shorten_path(p: &str) -> String {
    crate::tools::path_utils::shorten_home_path(p)
}

/// A path in the accent color, `...` while the argument is still streaming in.
fn render_path(t: &Theme, args: &Value) -> String {
    match args.get("path").or_else(|| args.get("file_path")) {
        Some(Value::String(p)) if !p.is_empty() => t.fg("accent", &shorten_path(p)),
        Some(Value::String(_)) | None => t.fg("toolOutput", "..."),
        Some(_) => invalid_arg(t),
    }
}

fn title(t: &Theme, s: &str) -> String {
    t.fg("toolTitle", &t.bold(s))
}

/// `:<offset>-<end>` for read calls.
fn read_range(args: &Value) -> String {
    let offset = args.get("offset").and_then(Value::as_u64);
    let limit = args.get("limit").and_then(Value::as_u64);
    match (offset, limit) {
        (None, None) => String::new(),
        (o, l) => {
            let start = o.unwrap_or(1);
            match l {
                Some(l) => format!(":{start}-{}", start + l.saturating_sub(1)),
                None => format!(":{start}"),
            }
        }
    }
}

/// Fallback header: bold name plus muted `key=value` pairs, cut to 100 characters
/// (`formatToolCallWithArgs`).
fn generic_call(t: &Theme, name: &str, args: &Value) -> String {
    let mut parts = Vec::new();
    if let Value::Object(m) = args {
        for (k, v) in m {
            let v = match v {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            };
            parts.push(format!("{k}={v}"));
        }
    }
    let mut s = parts.join(" ");
    if s.chars().count() > 100 {
        s = s.chars().take(97).collect::<String>() + "...";
    }
    if s.is_empty() {
        title(t, name)
    } else {
        format!("{} {}", title(t, name), t.fg("muted", &s))
    }
}

/// The header line for a tool call.
pub fn render_call(t: &Theme, name: &str, args: &Value) -> String {
    match name {
        "bash" => {
            let cmd = match args.get("command") {
                Some(Value::String(c)) if !c.is_empty() => c.clone(),
                Some(Value::String(_)) | None => t.fg("toolOutput", "..."),
                Some(_) => invalid_arg(t),
            };
            let timeout = args
                .get("timeout")
                .and_then(Value::as_f64)
                .filter(|v| *v > 0.0)
                .map(|v| t.fg("muted", &format!(" (timeout {v}s)")))
                .unwrap_or_default();
            format!("{}{timeout}", title(t, &format!("$ {cmd}")))
        }
        "read" => {
            if let Some(compact) = compact_read(t, args) {
                return compact;
            }
            let range = read_range(args);
            let range = if range.is_empty() {
                range
            } else {
                t.fg("warning", &range)
            };
            format!("{} {}{range}", title(t, "read"), render_path(t, args))
        }
        "write" | "edit" => format!("{} {}", title(t, name), render_path(t, args)),
        "grep" => {
            let pattern = str_arg(args, &["pattern"]).unwrap_or("");
            let path = str_arg(args, &["path"]).unwrap_or(".");
            let mut s = format!(
                "{} {} {}",
                title(t, "grep"),
                t.fg("accent", &format!("/{pattern}/")),
                t.fg("toolOutput", &format!("in {}", shorten_path(path)))
            );
            if let Some(g) = str_arg(args, &["glob"]) {
                s.push_str(&t.fg("toolOutput", &format!(" ({g})")));
            }
            if let Some(l) = args.get("limit").and_then(Value::as_u64) {
                s.push_str(&t.fg("toolOutput", &format!(" limit {l}")));
            }
            s
        }
        "find" | "ls" => {
            let path = str_arg(args, &["path"]).unwrap_or(".");
            let mut s = if name == "find" {
                let pattern = str_arg(args, &["pattern"]).unwrap_or("");
                format!(
                    "{} {} {}",
                    title(t, "find"),
                    t.fg("accent", pattern),
                    t.fg("toolOutput", &format!("in {}", shorten_path(path)))
                )
            } else {
                format!("{} {}", title(t, "ls"), t.fg("accent", &shorten_path(path)))
            };
            if let Some(l) = args.get("limit").and_then(Value::as_u64) {
                s.push_str(&t.fg("toolOutput", &format!(" (limit {l})")));
            }
            s
        }
        _ => generic_call(t, name, args),
    }
}

/// SKILL.md and AGENTS.md/CLAUDE.md reads get a one-line form.
fn compact_read(t: &Theme, args: &Value) -> Option<String> {
    let path = str_arg(args, &["path", "file_path"])?;
    let p = std::path::Path::new(path);
    let file = p.file_name()?.to_string_lossy().to_string();
    let hint = t.fg("dim", &format!(" ({EXPAND_KEY} to expand)"));
    let range = read_range(args);
    let range = if range.is_empty() {
        range
    } else {
        t.fg("warning", &range)
    };
    if file == "SKILL.md" {
        let label = p
            .parent()
            .and_then(|d| d.file_name())
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or(file);
        return Some(format!(
            "{}{}{range}{hint}",
            t.fg("customMessageLabel", "\x1b[1m[skill]\x1b[22m "),
            t.fg("customMessageText", &label)
        ));
    }
    if matches!(
        file.as_str(),
        "AGENTS.override.md" | "AGENTS.md" | "AGENTS.MD" | "CLAUDE.md" | "CLAUDE.MD"
    ) {
        return Some(format!(
            "{} {}{range}{hint}",
            title(t, "read resource"),
            t.fg("accent", &shorten_path(path))
        ));
    }
    None
}

/// Text of a tool result (images become a placeholder line).
pub fn result_text(result: &AgentToolResult) -> String {
    result
        .content
        .iter()
        .map(|c| match c {
            Content::Text(t) => t.text.clone(),
            Content::Image(i) => format!("[image: {}]", i.mime_type),
            _ => String::new(),
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn trim_trailing_empty(mut lines: Vec<String>) -> Vec<String> {
    while lines.last().is_some_and(|l| l.is_empty()) {
        lines.pop();
    }
    lines
}

/// `... (N more lines, ctrl+o to expand)`.
fn more_hint(t: &Theme, extra: &str) -> String {
    format!(
        "{} {}{}",
        t.fg("muted", &format!("... ({extra},")),
        key_hint(t, EXPAND_KEY, "to expand"),
        t.fg("muted", ")")
    )
}

/// First `max` lines of `text` in `toolOutput`, with a hint for the rest.
fn head_preview(t: &Theme, text: &str, max: usize, expanded: bool) -> Vec<String> {
    let lines = trim_trailing_empty(text.split('\n').map(str::to_string).collect());
    let show = if expanded { lines.len() } else { max };
    let mut out: Vec<String> = lines
        .iter()
        .take(show)
        .map(|l| t.fg("toolOutput", &l.replace('\t', "   ")))
        .collect();
    if lines.len() > show {
        out.push(more_hint(t, &format!("{} more lines", lines.len() - show)));
    }
    out
}

/// Inputs for rendering a result.
pub struct ResultView<'a> {
    pub name: &'a str,
    pub args: &'a Value,
    pub result: &'a AgentToolResult,
    pub is_error: bool,
    pub is_partial: bool,
    pub expanded: bool,
    pub duration_ms: Option<u64>,
    /// Width available inside the tool box (for bash's visual-line preview).
    pub width: usize,
}

/// The body lines under the header. Lines may be wider than `width`; the box wraps them.
pub fn render_result(t: &Theme, v: &ResultView) -> Vec<String> {
    let text = result_text(v.result);
    match v.name {
        "bash" => bash_result(t, v, &text),
        "read" => {
            let mut out = Vec::new();
            if let Some(m) = v
                .result
                .details
                .get("imageUnsupportedByModel")
                .and_then(Value::as_str)
            {
                out.push(t.fg(
                    "warning",
                    &format!("[{m} does not support images; it saw a placeholder instead]"),
                ));
            }
            if v.expanded || v.is_error {
                if v.is_error {
                    out.extend(text.lines().map(|l| t.fg("error", l)));
                } else {
                    out.extend(head_preview(t, &text, 10, v.expanded));
                }
            }
            truncation_warning(t, v.result, &mut out);
            out
        }
        "edit" => {
            if v.is_error {
                return text.lines().map(|l| t.fg("error", l)).collect();
            }
            match v.result.details.get("diff").and_then(Value::as_str) {
                Some(d) if !d.is_empty() => render_diff(t, d),
                _ => Vec::new(),
            }
        }
        "write" => {
            if v.is_error {
                return text.lines().map(|l| t.fg("error", l)).collect();
            }
            let content = str_arg(v.args, &["content"]).unwrap_or("");
            if content.is_empty() {
                return Vec::new();
            }
            let lines = trim_trailing_empty(content.split('\n').map(str::to_string).collect());
            let show = if v.expanded { lines.len() } else { 10 };
            let mut out: Vec<String> = lines
                .iter()
                .take(show)
                .map(|l| t.fg("toolOutput", &l.replace('\t', "   ")))
                .collect();
            if lines.len() > show {
                out.push(more_hint(
                    t,
                    &format!("{} more lines, {} total", lines.len() - show, lines.len()),
                ));
            }
            out
        }
        "grep" | "find" | "ls" => {
            if v.is_error {
                return text.lines().map(|l| t.fg("error", l)).collect();
            }
            let max = if v.name == "grep" { 15 } else { 20 };
            let mut out = head_preview(t, text.trim(), max, v.expanded);
            truncation_warning(t, v.result, &mut out);
            out
        }
        _ => {
            if v.is_error {
                text.lines().map(|l| t.fg("error", l)).collect()
            } else {
                head_preview(t, text.trim_end(), 10, v.expanded)
            }
        }
    }
}

fn truncation_warning(t: &Theme, r: &AgentToolResult, out: &mut Vec<String>) {
    let Some(tr) = r.details.get("truncation") else {
        return;
    };
    if tr.get("truncated").and_then(Value::as_bool) != Some(true) {
        return;
    }
    let shown = tr.get("outputLines").and_then(Value::as_u64).unwrap_or(0);
    let total = tr.get("totalLines").and_then(Value::as_u64).unwrap_or(0);
    out.push(t.fg(
        "warning",
        &format!("[Truncated: showing {shown} of {total} lines]"),
    ));
}

fn bash_result(t: &Theme, v: &ResultView, text: &str) -> Vec<String> {
    let details = &v.result.details;
    let full_path = details.get("fullOutputPath").and_then(Value::as_str);
    let full_err = details.get("fullOutputError").and_then(Value::as_str);
    let truncation = details.get("truncation");
    let truncated = truncation
        .and_then(|t| t.get("truncated"))
        .and_then(Value::as_bool)
        .unwrap_or(false);

    // The model sees a footer naming the saved file; the warning below says the same, so
    // drop it from the visible output.
    let mut output = text.trim().to_string();
    if !v.is_partial && truncated {
        if let Some(marker) = full_path.or(full_err) {
            if output.ends_with(']') {
                if let Some(i) = output.rfind("\n\n[") {
                    if output[i..].contains(marker) {
                        output = output[..i].trim_end().to_string();
                    }
                }
            }
        }
    }

    let mut out = Vec::new();
    if !output.is_empty() {
        let styled: Vec<String> = output
            .split('\n')
            .map(|l| t.fg("toolOutput", &l.replace('\t', "   ")))
            .collect();
        out.push(String::new());
        if v.expanded {
            out.extend(styled);
        } else {
            // Keep the last 5 *visual* lines (after wrapping), like VisualLinePreview.
            let mut visual = Vec::new();
            for l in &styled {
                visual.extend(wrap_text_with_ansi(l, v.width.max(1)));
            }
            let keep = 5;
            if visual.len() > keep {
                let hidden = visual.len() - keep;
                out.push(more_hint(t, &format!("{hidden} earlier lines")));
                out.extend(visual.split_off(hidden));
            } else {
                out.extend(visual);
            }
        }
    }

    if truncated || full_path.is_some() || full_err.is_some() {
        let mut warnings = Vec::new();
        if let Some(p) = full_path {
            warnings.push(format!("Full output: {p}"));
        } else if let Some(e) = full_err {
            warnings.push(format!("Could not save the full output: {e}"));
        }
        if truncated {
            let tr = truncation.unwrap();
            let shown = tr.get("outputLines").and_then(Value::as_u64).unwrap_or(0);
            if tr.get("truncatedBy").and_then(Value::as_str) == Some("lines") {
                let total = tr.get("totalLines").and_then(Value::as_u64).unwrap_or(0);
                warnings.push(format!("Truncated: showing {shown} of {total} lines"));
            } else {
                let max = tr
                    .get("maxBytes")
                    .and_then(Value::as_u64)
                    .unwrap_or(50 * 1024);
                warnings.push(format!(
                    "Truncated: {shown} lines shown ({} limit)",
                    format_size(max)
                ));
            }
        }
        out.push(String::new());
        out.push(t.fg("warning", &format!("[{}]", warnings.join(". "))));
    }

    if let Some(ms) = v.duration_ms {
        out.push(String::new());
        out.push(t.fg("muted", &format!("Took {:.1}s", ms as f64 / 1000.0)));
    }
    out
}

/// `50KB`, `1.5MB` (like `formatSize`).
pub fn format_size(bytes: u64) -> String {
    if bytes < 1024 {
        format!("{bytes}B")
    } else if bytes < 1024 * 1024 {
        format!("{:.1}KB", bytes as f64 / 1024.0).replace(".0KB", "KB")
    } else {
        format!("{:.1}MB", bytes as f64 / (1024.0 * 1024.0)).replace(".0MB", "MB")
    }
}

// ---------------------------------------------------------------------------
// Diff rendering (components/diff.ts)
// ---------------------------------------------------------------------------

/// Split a diff line `"+123 content"` into (prefix, line number, content).
fn parse_diff_line(line: &str) -> Option<(char, &str, &str)> {
    let mut chars = line.chars();
    let prefix = chars.next()?;
    if !matches!(prefix, '+' | '-' | ' ') {
        return None;
    }
    let rest = &line[1..];
    // Line number: leading spaces then digits.
    let num_end = rest
        .char_indices()
        .find(|(i, c)| {
            !(c.is_ascii_digit()
                || (*c == ' ' && !rest[..*i].contains(|d: char| d.is_ascii_digit())))
        })
        .map(|(i, _)| i)
        .unwrap_or(rest.len());
    let (num, after) = rest.split_at(num_end);
    // The regex needs one whitespace character after the number; a number that ate the
    // separator space (no digits) gives it back.
    if let Some(content) = after.strip_prefix(' ') {
        return Some((prefix, num, content));
    }
    if after.is_empty() && num.ends_with(' ') {
        return Some((prefix, &num[..num.len() - 1], ""));
    }
    None
}

/// Word-level diff of one changed line; changed words are shown inverse.
fn intra_line_diff(t: &Theme, old: &str, new: &str) -> (String, String) {
    let common: usize = old
        .chars()
        .zip(new.chars())
        .take_while(|(a, b)| a == b && a.is_whitespace())
        .map(|(a, _)| a.len_utf8())
        .sum();
    let indent = &old[..common];
    let mut removed = indent.to_string();
    let mut added = indent.to_string();
    let (mut first_removed, mut first_added) = (true, true);
    let diff = similar::TextDiff::from_words(&old[common..], &new[common..]);
    for change in diff.iter_all_changes() {
        let value = change.value();
        match change.tag() {
            similar::ChangeTag::Delete => {
                let mut v = value;
                if first_removed {
                    let ws = v.len() - v.trim_start().len();
                    removed.push_str(&v[..ws]);
                    v = &v[ws..];
                    first_removed = false;
                }
                if !v.is_empty() {
                    removed.push_str(&t.inverse(v));
                }
            }
            similar::ChangeTag::Insert => {
                let mut v = value;
                if first_added {
                    let ws = v.len() - v.trim_start().len();
                    added.push_str(&v[..ws]);
                    v = &v[ws..];
                    first_added = false;
                }
                if !v.is_empty() {
                    added.push_str(&t.inverse(v));
                }
            }
            similar::ChangeTag::Equal => {
                removed.push_str(value);
                added.push_str(value);
            }
        }
    }
    (removed, added)
}

/// Color a diff produced by the edit tool. A single changed line gets word highlights.
pub fn render_diff(t: &Theme, diff: &str) -> Vec<String> {
    let lines: Vec<&str> = diff.split('\n').collect();
    let tabs = |s: &str| s.replace('\t', "   ");
    let mut out = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        let Some((prefix, num, content)) = parse_diff_line(lines[i]) else {
            out.push(t.fg("toolDiffContext", lines[i]));
            i += 1;
            continue;
        };
        match prefix {
            '-' => {
                let mut removed = Vec::new();
                while let Some(('-', n, c)) = lines.get(i).and_then(|l| parse_diff_line(l)) {
                    removed.push((n, c));
                    i += 1;
                }
                let mut added = Vec::new();
                while let Some(('+', n, c)) = lines.get(i).and_then(|l| parse_diff_line(l)) {
                    added.push((n, c));
                    i += 1;
                }
                if removed.len() == 1 && added.len() == 1 {
                    let (r, a) = intra_line_diff(t, &tabs(removed[0].1), &tabs(added[0].1));
                    out.push(t.fg("toolDiffRemoved", &format!("-{} {r}", removed[0].0)));
                    out.push(t.fg("toolDiffAdded", &format!("+{} {a}", added[0].0)));
                } else {
                    for (n, c) in removed {
                        out.push(t.fg("toolDiffRemoved", &format!("-{n} {}", tabs(c))));
                    }
                    for (n, c) in added {
                        out.push(t.fg("toolDiffAdded", &format!("+{n} {}", tabs(c))));
                    }
                }
            }
            '+' => {
                out.push(t.fg("toolDiffAdded", &format!("+{num} {}", tabs(content))));
                i += 1;
            }
            _ => {
                out.push(t.fg("toolDiffContext", &format!(" {num} {}", tabs(content))));
                i += 1;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use pi_tui::utils::strip_ansi;
    use serde_json::json;

    fn plain(v: Vec<String>) -> Vec<String> {
        v.into_iter().map(|l| strip_ansi(&l)).collect()
    }

    #[test]
    fn call_headers() {
        let t = Theme::dark();
        let s = |n: &str, a: Value| strip_ansi(&render_call(&t, n, &a));
        assert_eq!(
            s("bash", json!({"command": "ls -la", "timeout": 5})),
            "$ ls -la (timeout 5s)"
        );
        assert_eq!(s("bash", json!({})), "$ ...");
        assert_eq!(
            s("read", json!({"path": "a.rs", "offset": 3, "limit": 2})),
            "read a.rs:3-4"
        );
        assert_eq!(s("read", json!({"path": 3})), "read [invalid arg]");
        assert_eq!(
            s("read", json!({"path": "/x/skills/foo/SKILL.md"})),
            "[skill] foo (ctrl+o to expand)"
        );
        assert_eq!(
            s(
                "grep",
                json!({"pattern": "fn", "path": "src", "glob": "*.rs", "limit": 9})
            ),
            "grep /fn/ in src (*.rs) limit 9"
        );
        assert_eq!(s("ls", json!({"limit": 3})), "ls . (limit 3)");
        assert_eq!(s("custom", json!({"a": 1, "b": "x"})), "custom a=1 b=x");
    }

    #[test]
    fn previews_collapse_and_expand() {
        let t = Theme::dark();
        let body = (1..=30)
            .map(|i| i.to_string())
            .collect::<Vec<_>>()
            .join("\n");
        let r = AgentToolResult {
            content: vec![Content::text(body)],
            ..Default::default()
        };
        let args = json!({"pattern": "*"});
        let mut v = ResultView {
            name: "find",
            args: &args,
            result: &r,
            is_error: false,
            is_partial: false,
            expanded: false,
            duration_ms: None,
            width: 80,
        };
        let lines = plain(render_result(&t, &v));
        assert_eq!(lines.len(), 21);
        assert_eq!(lines[20], "... (10 more lines, ctrl+o to expand)");
        v.expanded = true;
        assert_eq!(render_result(&t, &v).len(), 30);

        let args = json!({"command": "seq 30"});
        v.name = "bash";
        v.args = &args;
        v.expanded = false;
        v.duration_ms = Some(4200);
        let lines = plain(render_result(&t, &v));
        assert_eq!(lines[1], "... (25 earlier lines, ctrl+o to expand)");
        assert_eq!(lines[2], "26");
        assert_eq!(lines.last().unwrap(), "Took 4.2s");
    }

    #[test]
    fn diff_lines_and_word_highlight() {
        let t = Theme::dark();
        let d = "  1 keep\n- 2 let a = 1;\n+ 2 let a = 2;\n   ...";
        let out = render_diff(&t, d);
        let p = plain(out.clone());
        assert_eq!(
            p,
            vec!["  1 keep", "- 2 let a = 1;", "+ 2 let a = 2;", "   ..."]
        );
        assert!(out[1].contains("\x1b[7m1;"), "{:?}", out[1]);
        assert_eq!(parse_diff_line("+12 x"), Some(('+', "12", "x")));
        assert_eq!(parse_diff_line("-  3 "), Some(('-', "  3", "")));
    }
}
