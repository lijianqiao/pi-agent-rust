//! `grep` tool (port of `core/tools/grep.ts`).
//!
//! The original shells out to ripgrep (`rg --json`). This port searches natively with the same
//! engine family (`ignore` for .gitignore-aware walking and `--glob` overrides, `regex` for
//! patterns) and feeds rg-style match/context events through the same limit state machine, so
//! the output format is identical.

use super::path_utils::read_candidates;
use super::truncate::{
    format_size, truncate_head, truncate_line, TruncationOptions, DEFAULT_MAX_BYTES,
    GREP_MAX_LINE_LENGTH,
};
use async_trait::async_trait;
use pi_agent::{AgentTool, AgentToolResult, ToolUpdateFn};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use tokio_util::sync::CancellationToken;

pub const GREP_SNIPPET: &str = "Search file contents for patterns (respects .gitignore)";
pub const GREP_SEARCH_GUIDELINE: &str =
    "Use grep with path/glob, context, and limit to narrow searches; stop once search context provides enough evidence.";
const DEFAULT_LIMIT: usize = 100;

pub struct GrepTool {
    cwd: PathBuf,
    description: String,
}

impl GrepTool {
    pub fn new(cwd: impl Into<PathBuf>) -> Self {
        GrepTool {
            cwd: cwd.into(),
            description: format!(
                "Search file contents for a pattern. Returns matching lines with file paths and line numbers. Respects .gitignore. Output is truncated to {DEFAULT_LIMIT} matches or {}KB (whichever is hit first). Long lines are truncated to {GREP_MAX_LINE_LENGTH} chars.",
                DEFAULT_MAX_BYTES / 1024
            ),
        }
    }
}

/// Find the first spelling of `p` that names an entry (else the path as written).
pub(crate) fn locate(p: &str, cwd: &Path) -> anyhow::Result<(PathBuf, bool)> {
    let candidates = read_candidates(p, cwd);
    for c in &candidates {
        match std::fs::symlink_metadata(&c.absolute_path) {
            Ok(_) => return Ok((c.absolute_path.clone(), true)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => anyhow::bail!("Could not check {}: {e}", c.absolute_path.display()),
        }
    }
    Ok((candidates[0].absolute_path.clone(), false))
}

/// Walker over `root` like `rg --hidden`: .gitignore/.ignore respected, hidden files included,
/// `.git` skipped, results sorted by path for stable output.
pub(crate) fn walker(
    root: &Path,
    overrides: Option<ignore::overrides::Override>,
    require_git: bool,
) -> ignore::Walk {
    let mut b = ignore::WalkBuilder::new(root);
    b.hidden(false)
        .git_ignore(true)
        .git_exclude(true)
        .git_global(true)
        .ignore(true)
        .parents(true)
        .require_git(require_git);
    b.filter_entry(|e| e.file_name() != ".git");
    b.sort_by_file_path(|a, b| a.cmp(b));
    if let Some(o) = overrides {
        b.overrides(o);
    }
    b.build()
}

struct Event {
    file: String,
    line_number: usize,
    text: String,
    is_match: bool,
}

/// Search one file, producing rg-like events (matches plus `context` lines around them).
fn search_file(
    path: &Path,
    display: &str,
    re: &regex::Regex,
    context: usize,
    cancel: &CancellationToken,
    out: &mut dyn FnMut(Event) -> bool,
) -> anyhow::Result<bool> {
    use std::io::{BufRead, BufReader, Read};
    let Ok(file) = std::fs::File::open(path) else {
        return Ok(true);
    };
    let mut reader = BufReader::with_capacity(8192, file);
    // rg skips binary files (NUL byte) when searching a directory.
    if reader.fill_buf()?.contains(&0) {
        return Ok(true);
    }
    let mut previous = std::collections::VecDeque::<(usize, String)>::new();
    let mut buffered = 0;
    let mut row = 0usize; // next line index not yet emitted
    let mut until = 0;
    let mut bytes = Vec::new();
    loop {
        if cancel.is_cancelled() {
            return Ok(false);
        }
        bytes.clear();
        let n = reader
            .by_ref()
            .take(16 * 1024 * 1024 + 1)
            .read_until(b'\n', &mut bytes)?;
        if n == 0 {
            break;
        }
        anyhow::ensure!(
            n <= 16 * 1024 * 1024,
            "Search line exceeds 16 MiB in {display}"
        );
        row += 1;
        let text = String::from_utf8_lossy(&bytes);
        let hit = re.is_match(text.trim_end_matches('\n').trim_end_matches('\r'));
        if hit {
            for (line_number, text) in previous.drain(..) {
                if !out(Event {
                    file: display.into(),
                    line_number,
                    text,
                    is_match: false,
                }) {
                    return Ok(false);
                }
            }
            buffered = 0;
            until = row.saturating_add(context);
        }
        if row <= until {
            // trailing context (stops early at the next match, which is emitted by its own iteration)
            if !out(Event {
                file: display.into(),
                line_number: row,
                text: text.into_owned(),
                is_match: hit,
            }) {
                return Ok(false);
            }
        } else if context > 0 {
            if previous.len() == context {
                if let Some((_, s)) = previous.pop_front() {
                    buffered -= s.len() + std::mem::size_of::<(usize, String)>();
                }
            }
            buffered += text.len() + std::mem::size_of::<(usize, String)>();
            anyhow::ensure!(
                buffered <= 16 * 1024 * 1024,
                "Search context exceeds 16 MiB in {display}"
            );
            previous.push_back((row, text.into_owned()));
        }
    }
    Ok(true)
}

#[async_trait]
impl AgentTool for GrepTool {
    fn name(&self) -> &str {
        "grep"
    }
    fn description(&self) -> &str {
        &self.description
    }
    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "pattern": { "type": "string", "description": "Search pattern (regex or literal string)" },
                "path": { "type": "string", "description": "Directory or file to search (default: current directory)" },
                "glob": { "type": "string", "description": "Filter files by glob pattern relative to path, e.g. 'src/**/*.ts'. Without '/', e.g. '*.ts', it matches file names at any depth" },
                "ignoreCase": { "type": "boolean", "description": "Case-insensitive search (default: false)" },
                "literal": { "type": "boolean", "description": "Treat pattern as literal string instead of regex (default: false)" },
                "context": { "type": "number", "description": "Number of lines to show before and after each match (default: 0)" },
                "limit": { "type": "number", "description": "Maximum number of matches to return (default: 100)" }
            },
            "required": ["pattern"]
        })
    }

    async fn execute(
        &self,
        _id: &str,
        args: Value,
        cancel: CancellationToken,
        _u: ToolUpdateFn,
    ) -> anyhow::Result<AgentToolResult> {
        if cancel.is_cancelled() {
            anyhow::bail!("Operation aborted");
        }
        let cwd = self.cwd.clone();
        let c2 = cancel.clone();
        let result = tokio::task::spawn_blocking(move || grep_blocking(&cwd, &args, &c2)).await?;
        if cancel.is_cancelled() {
            anyhow::bail!("Operation aborted");
        }
        result
    }
}

fn grep_blocking(
    cwd: &Path,
    args: &Value,
    cancel: &CancellationToken,
) -> anyhow::Result<AgentToolResult> {
    let pattern = args["pattern"].as_str().unwrap_or_default();
    let search_dir = args
        .get("path")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(".");
    let glob = args.get("glob").and_then(|v| v.as_str());
    let ignore_case = args
        .get("ignoreCase")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let literal = args
        .get("literal")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let context = args
        .get("context")
        .and_then(|v| v.as_f64())
        .filter(|c| *c > 0.0)
        .map(|c| c.floor() as usize)
        .unwrap_or(0);
    let limit = (args
        .get("limit")
        .and_then(|v| v.as_f64())
        .unwrap_or(DEFAULT_LIMIT as f64)
        .floor() as i64)
        .max(1) as usize;

    let (search_path, exists) = locate(search_dir, cwd)?;
    if !exists {
        anyhow::bail!("Path not found: {}", search_path.display());
    }
    let is_dir = search_path.is_dir();
    let src = if literal {
        regex::escape(pattern)
    } else {
        pattern.to_string()
    };
    let re = regex::RegexBuilder::new(&src)
        .case_insensitive(ignore_case)
        .build()
        .map_err(|e| anyhow::anyhow!("regex parse error:\n{e}"))?;

    // State machine from the original (limit, trailing context after the limit, byte cap).
    let mut output_lines: Vec<String> = vec![];
    let mut output_bytes = 0usize;
    let mut output_line_count = 0usize;
    let mut match_count = 0usize;
    let mut match_limit_reached = false;
    let mut lines_truncated = false;
    let mut last_file: Option<String> = None;
    let mut limit_hit = false;
    let mut trailing_end = 0usize;
    let mut done = false;
    let mut on_event = |ev: Event| -> bool {
        if done || cancel.is_cancelled() {
            return false;
        }
        let in_window =
            last_file.as_deref() == Some(ev.file.as_str()) && ev.line_number <= trailing_end;
        let mut push = |ev: &Event, is_match: bool| {
            last_file = Some(ev.file.clone());
            let sanitized = ev.text.strip_suffix('\n').unwrap_or(&ev.text);
            let sanitized = sanitized.strip_suffix('\r').unwrap_or(sanitized);
            let (t, was) = truncate_line(sanitized, GREP_MAX_LINE_LENGTH);
            if was {
                lines_truncated = true;
            }
            let line = if is_match {
                format!("{}:{}: {t}", ev.file, ev.line_number)
            } else {
                format!("{}-{}- {t}", ev.file, ev.line_number)
            };
            let len = line.len();
            if output_bytes as i64 - 1 <= DEFAULT_MAX_BYTES as i64 {
                output_lines.push(line);
            }
            output_bytes += len + 1;
            output_line_count += 1;
        };
        if !limit_hit {
            push(&ev, ev.is_match);
            if !ev.is_match {
                return true;
            }
            match_count += 1;
            if match_count >= limit {
                limit_hit = true;
                trailing_end = ev.line_number.saturating_add(context);
            }
            return true;
        }
        if in_window {
            push(&ev, false);
        }
        if ev.is_match {
            match_limit_reached = true;
        }
        if match_limit_reached && !(in_window && ev.line_number < trailing_end) {
            done = true;
            return false;
        }
        true
    };

    if is_dir {
        let overrides = match glob {
            Some(g) => {
                let g = regex::Regex::new(r"^(!?)(?:\./)+")
                    .unwrap()
                    .replace(g, "$1")
                    .into_owned();
                let mut ob = ignore::overrides::OverrideBuilder::new(&search_path);
                ob.add(&g)?;
                Some(ob.build()?)
            }
            None => None,
        };
        for entry in walker(&search_path, overrides, false) {
            let Ok(entry) = entry else { continue };
            if !entry.file_type().map(|t| t.is_file()).unwrap_or(false) {
                continue;
            }
            let rel = entry
                .path()
                .strip_prefix(&search_path)
                .unwrap_or(entry.path())
                .to_string_lossy()
                .replace('\\', "/");
            if !search_file(entry.path(), &rel, &re, context, cancel, &mut on_event)? {
                break;
            }
        }
    } else {
        let name = search_path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        search_file(&search_path, &name, &re, context, cancel, &mut on_event)?;
    }
    if cancel.is_cancelled() {
        anyhow::bail!("Operation aborted");
    }
    if match_count == 0 {
        return Ok(AgentToolResult::text("No matches found").with_details(Value::Null));
    }
    let mut truncation = truncate_head(
        &output_lines.join("\n"),
        TruncationOptions {
            max_lines: Some(usize::MAX),
            max_bytes: None,
        },
    );
    truncation.total_lines = output_line_count;
    truncation.total_bytes = output_bytes - 1;
    let mut output = truncation.content.clone();
    let mut details = serde_json::Map::new();
    let mut notices: Vec<String> = vec![];
    if match_limit_reached {
        notices.push(format!(
            "{limit} matches limit reached. Use limit={} for more, or refine pattern",
            limit * 2
        ));
        details.insert("matchLimitReached".into(), json!(limit));
    }
    if truncation.truncated {
        notices.push(format!("{} limit reached", format_size(DEFAULT_MAX_BYTES)));
        details.insert("truncation".into(), truncation.to_json());
    }
    if lines_truncated {
        notices.push(format!(
            "Some lines truncated to {GREP_MAX_LINE_LENGTH} chars. Use read tool to see full lines"
        ));
        details.insert("linesTruncated".into(), json!(true));
    }
    if !notices.is_empty() {
        output.push_str(&format!("\n\n[{}]", notices.join(". ")));
    }
    Ok(
        AgentToolResult::text(output).with_details(if details.is_empty() {
            Value::Null
        } else {
            Value::Object(details)
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    async fn run(t: &GrepTool, a: Value) -> String {
        let r = t
            .execute("1", a, CancellationToken::new(), Arc::new(|_| {}))
            .await
            .unwrap();
        match &r.content[0] {
            pi_ai::Content::Text(t) => t.text.clone(),
            _ => unreachable!(),
        }
    }

    #[tokio::test]
    async fn large_context_is_bounded_by_input() {
        let d = tempfile::tempdir().unwrap();
        std::fs::write(d.path().join("x"), "one\ntwo\nthree\nfour").unwrap();
        let t = GrepTool::new(d.path());
        let a = run(&t, json!({"path":"x","pattern":"two","context":1e20})).await;
        assert!(a.contains("four") && a.contains("one"));
    }
    #[tokio::test]
    async fn greps_with_context_glob_and_gitignore() {
        let d = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(d.path().join("src")).unwrap();
        std::fs::write(d.path().join("src/a.rs"), "one\nfoo two\nthree\nfour\n").unwrap();
        std::fs::write(d.path().join("b.txt"), "foo\n").unwrap();
        std::fs::write(d.path().join(".gitignore"), "ignored.txt\n").unwrap();
        std::fs::write(d.path().join("ignored.txt"), "foo\n").unwrap();
        let t = GrepTool::new(d.path());
        assert_eq!(
            run(&t, json!({"pattern": "foo"})).await,
            "b.txt:1: foo\nsrc/a.rs:2: foo two"
        );
        assert_eq!(
            run(&t, json!({"pattern": "foo", "glob": "*.rs", "context": 1})).await,
            "src/a.rs-1- one\nsrc/a.rs:2: foo two\nsrc/a.rs-3- three"
        );
        assert_eq!(
            run(
                &t,
                json!({"pattern": "FOO", "ignoreCase": true, "path": "b.txt"})
            )
            .await,
            "b.txt:1: foo"
        );
        assert_eq!(run(&t, json!({"pattern": "zzz"})).await, "No matches found");
        let out = run(&t, json!({"pattern": "foo", "limit": 1})).await;
        assert_eq!(
            out,
            "b.txt:1: foo\n\n[1 matches limit reached. Use limit=2 for more, or refine pattern]"
        );
    }
}
