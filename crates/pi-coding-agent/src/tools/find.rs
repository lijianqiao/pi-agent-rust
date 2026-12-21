//! `find` tool (port of `core/tools/find.ts`).
//!
//! The original runs `fd --glob --hidden`; this port walks natively with `ignore` (gitignore
//! respected, `--no-require-git` outside repos) and matches with `globset` using fd's rules:
//! a pattern without `/` matches file names at any depth, one with `/` matches the path
//! relative to the search directory; all-lowercase patterns match case-insensitively.
//! Directories are listed with a trailing `/`, like fd.

use super::grep::{locate, walker};
use super::truncate::{format_size, truncate_head, TruncationOptions, DEFAULT_MAX_BYTES};
use async_trait::async_trait;
use pi_agent::{AgentTool, AgentToolResult, ToolUpdateFn};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use tokio_util::sync::CancellationToken;

pub const FIND_SNIPPET: &str = "Find files by glob pattern (respects .gitignore)";
const DEFAULT_LIMIT: usize = 1000;

pub struct FindTool {
    cwd: PathBuf,
    description: String,
}

impl FindTool {
    pub fn new(cwd: impl Into<PathBuf>) -> Self {
        FindTool {
            cwd: cwd.into(),
            description: format!(
                "Search for files by glob pattern. Returns matching file paths relative to the search directory. Respects .gitignore. Output is truncated to {DEFAULT_LIMIT} results or {}KB (whichever is hit first).",
                DEFAULT_MAX_BYTES / 1024
            ),
        }
    }
}

fn inside_git_repo(p: &Path) -> bool {
    let mut cur = Some(p);
    while let Some(c) = cur {
        if c.join(".git").exists() {
            return true;
        }
        cur = c.parent();
    }
    false
}

#[async_trait]
impl AgentTool for FindTool {
    fn name(&self) -> &str {
        "find"
    }
    fn description(&self) -> &str {
        &self.description
    }
    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "pattern": { "type": "string", "description": "Glob pattern relative to the search directory, e.g. 'src/**/*.ts'. Without '/', e.g. '*.ts', it matches file names at any depth" },
                "path": { "type": "string", "description": "Directory to search in (default: current directory)" },
                "limit": { "type": "number", "description": "Maximum number of results (default: 1000)" }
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
        let r = tokio::task::spawn_blocking(move || find_blocking(&cwd, &args, &c2)).await?;
        if cancel.is_cancelled() {
            anyhow::bail!("Operation aborted");
        }
        r
    }
}

fn find_blocking(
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
    let limit = (args
        .get("limit")
        .and_then(|v| v.as_f64())
        .unwrap_or(DEFAULT_LIMIT as f64)
        .floor() as i64)
        .max(1) as usize;
    let (search_path, exists) = locate(search_dir, cwd)?;
    if !exists {
        anyhow::bail!(
            "[fd error]: Search path '{}' is not a directory.",
            search_path.display()
        );
    }
    if !search_path.is_dir() {
        anyhow::bail!(
            "[fd error]: Search path '{}' is not a directory.",
            search_path.display()
        );
    }
    let effective = regex::Regex::new(r"^(?:\./)+")
        .unwrap()
        .replace(pattern, "")
        .into_owned();
    let is_path_pattern = effective.contains('/');
    let ignore_case = effective == effective.to_lowercase();
    let matcher = globset::GlobBuilder::new(&effective)
        .literal_separator(true)
        .case_insensitive(ignore_case)
        .build()?
        .compile_matcher();

    let mut stored: Vec<String> = vec![];
    let mut count = 0usize;
    let mut bytes = 0usize;
    let mut limit_reached = false;
    for entry in walker(&search_path, None, inside_git_repo(&search_path)) {
        if cancel.is_cancelled() {
            anyhow::bail!("Operation aborted");
        }
        let Ok(entry) = entry else { continue };
        if entry.depth() == 0 {
            continue;
        }
        let rel = entry
            .path()
            .strip_prefix(&search_path)
            .unwrap_or(entry.path())
            .to_string_lossy()
            .replace('\\', "/");
        let subject = if is_path_pattern || Path::new(&effective).is_absolute() {
            if Path::new(&effective).is_absolute() {
                entry.path().to_string_lossy().into_owned()
            } else {
                rel.clone()
            }
        } else {
            entry.file_name().to_string_lossy().into_owned()
        };
        if !matcher.is_match(&subject) {
            continue;
        }
        let is_dir = entry.file_type().map(|t| t.is_dir()).unwrap_or(false);
        let result = if is_dir { format!("{rel}/") } else { rel };
        if count == limit {
            limit_reached = true;
            break;
        }
        count += 1;
        if bytes as i64 - 1 <= DEFAULT_MAX_BYTES as i64 {
            stored.push(result.clone());
        }
        bytes += result.len() + 1;
    }
    if count == 0 {
        return Ok(
            AgentToolResult::text("No files found matching pattern").with_details(Value::Null)
        );
    }
    let mut truncation = truncate_head(
        &stored.join("\n"),
        TruncationOptions {
            max_lines: Some(usize::MAX),
            max_bytes: None,
        },
    );
    truncation.total_lines = count;
    truncation.total_bytes = bytes - 1;
    let mut output = truncation.content.clone();
    let mut details = serde_json::Map::new();
    let mut notices = vec![];
    if limit_reached {
        notices.push(format!(
            "{limit} results limit reached. Use limit={} for more, or refine pattern",
            limit * 2
        ));
        details.insert("resultLimitReached".into(), json!(limit));
    }
    if truncation.truncated {
        notices.push(format!("{} limit reached", format_size(DEFAULT_MAX_BYTES)));
        details.insert("truncation".into(), truncation.to_json());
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

    async fn run(t: &FindTool, a: Value) -> String {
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
    async fn finds_by_name_and_path() {
        let d = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(d.path().join("src/sub")).unwrap();
        std::fs::write(d.path().join("src/a.rs"), "").unwrap();
        std::fs::write(d.path().join("src/sub/b.rs"), "").unwrap();
        std::fs::write(d.path().join("c.txt"), "").unwrap();
        std::fs::write(d.path().join(".gitignore"), "c.txt\n").unwrap();
        let t = FindTool::new(d.path());
        assert_eq!(
            run(&t, json!({"pattern": "*.rs"})).await,
            "src/a.rs\nsrc/sub/b.rs"
        );
        assert_eq!(run(&t, json!({"pattern": "src/*.rs"})).await, "src/a.rs");
        assert_eq!(
            run(&t, json!({"pattern": "src/**/*.rs"})).await,
            "src/a.rs\nsrc/sub/b.rs"
        );
        assert_eq!(run(&t, json!({"pattern": "sub"})).await, "src/sub/");
        assert_eq!(
            run(&t, json!({"pattern": "*.txt"})).await,
            "No files found matching pattern"
        );
        assert_eq!(
            run(&t, json!({"pattern": "*.rs", "limit": 1})).await,
            "src/a.rs\n\n[1 results limit reached. Use limit=2 for more, or refine pattern]"
        );
    }
}
