//! HTML session export (port of `core/export-html/index.ts`).
//!
//! The page is a self-contained HTML file: the original viewer (template HTML/CSS/JS from
//! pi-mono, MIT, Copyright (c) 2026 Earendil Inc.) plus the vendored marked (MIT),
//! marked-cjk-friendly (MIT) and highlight.js (BSD-3-Clause). The session (header,
//! entries, leaf, system prompt, tools) is embedded as base64 JSON and rendered by the
//! viewer script in the browser.

use crate::config::APP_NAME;
use crate::modes::interactive::theme::{load_theme, theme, Theme};
use crate::session_manager::SessionManager;
use crate::tools::path_utils::{normalize_path, resolve_path};
use base64::Engine;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

const TEMPLATE_HTML: &str = include_str!("../assets/export-html/template.html");
const TEMPLATE_CSS: &str = include_str!("../assets/export-html/template.css");
const TEMPLATE_JS: &str = include_str!("../assets/export-html/template.js");
const MARKED_JS: &str = include_str!("../assets/export-html/vendor/marked.min.js");
const MARKED_CJK_JS: &str = include_str!("../assets/export-html/vendor/marked-cjk-friendly.min.js");
const HIGHLIGHT_JS: &str = include_str!("../assets/export-html/vendor/highlight.min.js");

/// A tool as listed in the export (`name`, `description`, `parameters`).
#[derive(Debug, Clone)]
pub struct ExportTool {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

fn parse_color(c: &str) -> Option<(f64, f64, f64)> {
    let c = c.trim();
    if let Some(h) = c.strip_prefix('#') {
        if h.len() == 6 {
            let p = |i: usize| u8::from_str_radix(&h[i..i + 2], 16).ok().map(f64::from);
            return Some((p(0)?, p(2)?, p(4)?));
        }
        return None;
    }
    let inner = c
        .strip_prefix("rgb")?
        .trim_start()
        .strip_prefix('(')?
        .strip_suffix(')')?;
    let parts: Vec<f64> = inner
        .split(',')
        .map(|p| p.trim().parse::<f64>().ok())
        .collect::<Option<_>>()?;
    (parts.len() == 3).then(|| (parts[0], parts[1], parts[2]))
}

fn luminance(r: f64, g: f64, b: f64) -> f64 {
    let lin = |c: f64| {
        let s = c / 255.0;
        if s <= 0.03928 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    };
    0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)
}

fn adjust_brightness(c: &str, factor: f64) -> String {
    match parse_color(c) {
        None => c.to_string(),
        Some((r, g, b)) => {
            let a = |v: f64| (v * factor).round().clamp(0.0, 255.0) as u8;
            format!("rgb({}, {}, {})", a(r), a(g), a(b))
        }
    }
}

/// Page, card and info backgrounds derived from the user message background.
fn derive_export_colors(base: &str) -> [String; 3] {
    let Some((r, g, b)) = parse_color(base) else {
        return [
            "rgb(24, 24, 30)".into(),
            "rgb(30, 30, 36)".into(),
            "rgb(60, 55, 40)".into(),
        ];
    };
    if luminance(r, g, b) > 0.5 {
        [
            adjust_brightness(base, 0.96),
            base.to_string(),
            format!(
                "rgb({}, {}, {})",
                (r + 10.0).min(255.0),
                (g + 5.0).min(255.0),
                (b - 20.0).max(0.0)
            ),
        ]
    } else {
        [
            adjust_brightness(base, 0.7),
            adjust_brightness(base, 0.85),
            format!(
                "rgb({}, {}, {})",
                (r + 20.0).min(255.0),
                (g + 15.0).min(255.0),
                b
            ),
        ]
    }
}

/// Fill the template with the theme and the base64 session data.
pub fn generate_html(session_data: &Value, theme: &Theme) -> String {
    let colors = theme.resolved_hex_colors();
    let mut vars: Vec<String> = colors
        .iter()
        .filter(|(k, _)| {
            !k.is_empty()
                && k.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
        })
        .map(|(k, v)| format!("--{k}: {v};"))
        .collect();
    let user_bg = colors
        .iter()
        .find(|(k, _)| k == "userMessageBg")
        .map(|(_, v)| v.clone())
        .unwrap_or_else(|| "#343541".into());
    let derived = derive_export_colors(&user_bg);
    let pick = |i: usize| {
        theme.export_colors[i]
            .clone()
            .unwrap_or_else(|| derived[i].clone())
    };
    let (page, card, info) = (pick(0), pick(1), pick(2));
    vars.push(format!("--exportPageBg: {page};"));
    vars.push(format!("--exportCardBg: {card};"));
    vars.push(format!("--exportInfoBg: {info};"));

    let mut projected = std::borrow::Cow::Borrowed(session_data);
    if session_data["entries"].as_array().is_some_and(|rows| {
        rows.iter().any(|row| {
            row["message"]["toolName"] == "bash"
                && row["message"]["details"]["structuredContent"]
                    .get("output")
                    .is_some()
        })
    }) {
        if let Some(entries) = projected.to_mut()["entries"].as_array_mut() {
            for entry in entries {
                crate::session_manager::strip_bash_window(entry);
            }
        }
    }
    let data = base64::engine::general_purpose::STANDARD.encode(projected.to_string());
    // `replacen(.., 1)` inserts text literally (the JS contains `$$` sequences).
    let css = TEMPLATE_CSS
        .replacen("{{THEME_VARS}}", &vars.join("\n      "), 1)
        .replacen("{{BODY_BG}}", &page, 1)
        .replacen("{{CONTAINER_BG}}", &card, 1)
        .replacen("{{INFO_BG}}", &info, 1);
    // Insert the big pieces last so their content is never searched for placeholders.
    let mut html = TEMPLATE_HTML.replacen("{{SESSION_DATA}}", &data, 1);
    for (placeholder, content) in [
        ("{{CSS}}", css.as_str()),
        ("{{MARKED_JS}}", MARKED_JS),
        ("{{MARKED_CJK_FRIENDLY_JS}}", MARKED_CJK_JS),
        ("{{HIGHLIGHT_JS}}", HIGHLIGHT_JS),
        ("{{JS}}", TEMPLATE_JS),
    ] {
        html = splice(&html, placeholder, content);
    }
    html
}

/// Replace the first `placeholder` that is outside already inserted content: placeholders
/// are found in the template part only, by searching from the template's own layout.
fn splice(html: &str, placeholder: &str, content: &str) -> String {
    match html.find(placeholder) {
        Some(i) => {
            let mut out = String::with_capacity(html.len() + content.len());
            out.push_str(&html[..i]);
            out.push_str(content);
            out.push_str(&html[i + placeholder.len()..]);
            out
        }
        None => html.to_string(),
    }
}

fn session_data(
    sm: &SessionManager,
    system_prompt: Option<&str>,
    tools: Option<&[ExportTool]>,
) -> Value {
    let mut v = json!({
        "header": sm.header(),
        "entries": sm.wire_entries().collect::<Vec<_>>(),
        "leafId": sm.leaf_id(),
    });
    if let Some(p) = system_prompt {
        v["systemPrompt"] = json!(p);
    }
    if let Some(t) = tools {
        v["tools"] = Value::Array(
            t.iter()
                .map(|t| json!({"name": t.name, "description": t.description, "parameters": t.parameters}))
                .collect(),
        );
    }
    v
}

fn theme_by_name(name: Option<&str>) -> std::sync::Arc<Theme> {
    match name.and_then(|n| load_theme(n).ok()) {
        Some(t) => std::sync::Arc::new(t),
        None => theme(),
    }
}

fn write_export_html(source: &Path, output: &Path, html: &str) -> std::io::Result<()> {
    use std::io::Write;
    write_export(source, output, |tmp| tmp.write_all(html.as_bytes()))
}

pub(crate) fn export_jsonl(source: &Path, output: &Path) -> std::io::Result<()> {
    if !source.metadata()?.is_file() {
        return Err(std::io::Error::other("会话来源必须是普通文件"));
    }
    use std::io::{BufRead, Read, Write};
    let mut file = std::io::BufReader::new(std::fs::File::open(source)?);
    write_export(source, output, |tmp| {
        let mut line = Vec::new();
        let limit = crate::input_limits::INPUT_BYTES;
        loop {
            line.clear();
            if file
                .by_ref()
                .take(limit as u64 + 1)
                .read_until(b'\n', &mut line)?
                == 0
            {
                break;
            }
            if line.len() > limit {
                return Err(std::io::Error::other("会话记录超过 32 MiB"));
            }
            if !line.iter().all(u8::is_ascii_whitespace) {
                let mut row = serde_json::from_slice(&line)?;
                if crate::session_manager::strip_bash_window(&mut row) {
                    serde_json::to_writer(&mut *tmp, &row)?;
                    if line.ends_with(b"\n") {
                        tmp.write_all(b"\n")?;
                    }
                    continue;
                }
            }
            tmp.write_all(&line)?;
        }
        Ok(())
    })
}

fn write_export(
    source: &Path,
    output: &Path,
    write: impl FnOnce(&mut std::fs::File) -> std::io::Result<()>,
) -> std::io::Result<()> {
    use std::io::{Error, ErrorKind};
    let check = || match output.symlink_metadata() {
        Ok(meta) if !meta.is_file() || same_file::is_same_file(source, output)? => Err(
            Error::other("Cannot overwrite the session or a linked output file"),
        ),
        Ok(_) => Ok(true),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e),
    };
    let existed = check()?;
    let mut tmp = tempfile::NamedTempFile::new_in(output.parent().unwrap_or(Path::new(".")))?;
    write(tmp.as_file_mut())?;
    tmp.as_file().sync_all()?;
    if existed && check()? {
        tmp.persist(output)?;
    } else {
        tmp.persist_noclobber(output)?;
    }
    Ok(())
}

fn default_output(input: &Path) -> PathBuf {
    let stem = input
        .file_name()
        .map(|n| n.to_string_lossy().trim_end_matches(".jsonl").to_string())
        .unwrap_or_default();
    PathBuf::from(format!("{APP_NAME}-session-{stem}.html"))
}

/// Export a live session (`/export`, RPC `export_html`). Returns the written path.
pub fn export_session_to_html(
    sm: &SessionManager,
    system_prompt: Option<&str>,
    tools: Option<&[ExportTool]>,
    output_path: Option<&str>,
    theme_name: Option<&str>,
) -> Result<PathBuf, String> {
    let file = sm
        .session_file()
        .ok_or("Cannot export in-memory session to HTML")?
        .to_path_buf();
    if !file.exists() {
        return Err("Nothing to export yet - start a conversation first".into());
    }
    let html = generate_html(
        &session_data(sm, system_prompt, tools),
        &theme_by_name(theme_name),
    );
    let out = output_path
        .map(|p| PathBuf::from(normalize_path(p)))
        .unwrap_or_else(|| default_output(&file));
    write_export_html(&file, &out, &html).map_err(|e| e.to_string())?;
    Ok(out)
}

/// Export a session file (`pi --export file.jsonl [out.html]`).
pub fn export_from_file(
    input: &str,
    output_path: Option<&str>,
    cwd: &Path,
) -> Result<PathBuf, String> {
    let path = resolve_path(input, cwd);
    if !path.exists() {
        return Err(format!("File not found: {}", path.display()));
    }
    let sm = SessionManager::open_readonly(&path)?;
    let html = generate_html(&session_data(&sm, None, None), &theme());
    let out = output_path
        .map(|p| PathBuf::from(normalize_path(p)))
        .unwrap_or_else(|| default_output(&path));
    write_export_html(&path, &out, &html).map_err(|e| e.to_string())?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derives_colors_like_the_original() {
        let d = derive_export_colors("#343541");
        assert_eq!(d[0], "rgb(36, 37, 46)");
        assert_eq!(d[1], "rgb(44, 45, 55)");
        assert_eq!(d[2], "rgb(72, 68, 65)");
        let l = derive_export_colors("#f0f0f0");
        assert_eq!(l[1], "#f0f0f0");
        assert_eq!(derive_export_colors("bogus")[0], "rgb(24, 24, 30)");
        assert_eq!(parse_color("rgb(1, 2, 3)"), Some((1.0, 2.0, 3.0)));
    }

    #[test]
    fn batch_21_export_strips_legacy_bash_windows() {
        let mut data = json!({"entries":[{"type":"message","message":{"role":"toolResult","toolName":"bash","details":{"structuredContent":{"output":"extra-window","exit_code":0}}}}]});
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("old.jsonl");
        let dst = dir.path().join("out.jsonl");
        std::fs::write(&src, data["entries"][0].to_string()).unwrap();
        let html = generate_html(&data, &Theme::dark());
        data["entries"][0]["message"]["details"]["structuredContent"]
            .as_object_mut()
            .unwrap()
            .remove("output");
        assert!(html.contains(&base64::engine::general_purpose::STANDARD.encode(data.to_string())));
        export_jsonl(&src, &dst).unwrap();
        assert!(!std::fs::read_to_string(dst)
            .unwrap()
            .contains("extra-window"));
        assert!(std::fs::read_to_string(src)
            .unwrap()
            .contains("extra-window"));
    }

    #[test]
    fn html_embeds_session_and_viewer() {
        let data = json!({"header": {"id": "abc"}, "entries": [], "leafId": null});
        let html = generate_html(&data, &Theme::dark());
        assert!(html.starts_with("<!DOCTYPE html>"));
        assert!(!html.contains("{{CSS}}") && !html.contains("{{JS}}"));
        assert!(!html.contains("{{SESSION_DATA}}") && !html.contains("{{THEME_VARS}}"));
        let b64 = base64::engine::general_purpose::STANDARD.encode(data.to_string());
        assert!(html.contains(&b64));
        assert!(html.contains("--userMessageBg: #"));
        assert!(html.contains("--exportPageBg: #"));
        // The viewer script survives untouched (it contains `$$` sequences).
        assert!(html.contains(TEMPLATE_JS));
    }
}

#[test]
fn export_protects_source_and_aliases() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("s");
    let dst = dir.path().join("out");
    std::fs::write(&src, "session").unwrap();
    std::fs::hard_link(&src, &dst).unwrap();
    for p in [&src, &dst] {
        assert!(write_export_html(&src, p, "bad").is_err());
    }
    assert_eq!(std::fs::read(&src).unwrap(), b"session");
    write_export_html(&src, &dir.path().join("new"), "ok").unwrap();
}

#[test]
fn interrupted_export_keeps_existing_file() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("src");
    let output = dir.path().join("dest");
    std::fs::write(&source, b"source").unwrap();
    std::fs::write(&output, b"original").unwrap();
    assert!(write_export(&source, &output, |file| {
        std::io::Write::write_all(file, b"partial")?;
        Err(std::io::Error::other("模拟写入中断"))
    })
    .is_err());
    assert_eq!(std::fs::read(output).unwrap(), b"original");
    assert_eq!(std::fs::read(source).unwrap(), b"source");
}

#[test]
fn export_never_repairs_input() {
    let d = tempfile::tempdir().unwrap();
    let src = d.path().join("s.jsonl");
    let raw = br#"{"type":"session","id":"s","timestamp":"t","cwd":"cwd","version":2}
{broken"#;
    std::fs::write(&src, raw).unwrap();
    SessionManager::open_readonly(&src).unwrap();
    assert_eq!(std::fs::read(&src).unwrap(), raw);
    std::fs::write(&src, "").unwrap();
    assert!(SessionManager::open_readonly(&src).is_err());
    assert_eq!(src.metadata().unwrap().len(), 0);
}
