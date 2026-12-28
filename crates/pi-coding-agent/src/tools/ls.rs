//! `ls` tool (port of `core/tools/ls.ts`).

use super::grep::locate;
use super::truncate::{format_size, truncate_head, TruncationOptions, DEFAULT_MAX_BYTES};
use async_trait::async_trait;
use pi_agent::{AgentTool, AgentToolResult, ToolUpdateFn};
use serde_json::{json, Value};
use std::path::PathBuf;
use tokio_util::sync::CancellationToken;

pub const LS_SNIPPET: &str = "List directory contents";
const DEFAULT_LIMIT: usize = 500;

pub struct LsTool {
    cwd: PathBuf,
    description: String,
}

impl LsTool {
    pub fn new(cwd: impl Into<PathBuf>) -> Self {
        LsTool {
            cwd: cwd.into(),
            description: format!(
                "List directory contents. Returns entries sorted alphabetically, with '/' suffix for directories. Includes dotfiles. Output is truncated to {DEFAULT_LIMIT} entries or {}KB (whichever is hit first).",
                DEFAULT_MAX_BYTES / 1024
            ),
        }
    }
}

#[async_trait]
impl AgentTool for LsTool {
    fn name(&self) -> &str {
        "ls"
    }
    fn description(&self) -> &str {
        &self.description
    }
    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Directory to list (default: current directory)" },
                "limit": { "type": "number", "description": "Maximum number of entries to return (default: 500)" }
            }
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
        let p = args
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
        let (dir, exists) = locate(p, &self.cwd)?;
        if !exists {
            anyhow::bail!("Path not found: {}", dir.display());
        }
        if !dir.is_dir() {
            anyhow::bail!("Not a directory: {}", dir.display());
        }
        // 每个文件名至少一个字节；超出输出预算后无需保留后续排序项。
        let (results, limit_reached) = tokio::task::spawn_blocking(move || -> anyhow::Result<_> {
            let keep = limit.min(DEFAULT_MAX_BYTES + 1);
            let mut heap = std::collections::BinaryHeap::new();
            let mut count = 0usize;
            for item in std::fs::read_dir(&dir)
                .map_err(|e| anyhow::anyhow!("Cannot read directory: {e}"))?
            {
                anyhow::ensure!(!cancel.is_cancelled(), "Operation aborted");
                let item = item?;
                let name = item.file_name().to_string_lossy().into_owned();
                let Ok(meta) = std::fs::metadata(item.path()) else {
                    continue;
                };
                count += 1;
                heap.push((name.to_lowercase(), name, meta.is_dir()));
                if heap.len() > keep {
                    heap.pop();
                }
            }
            let results: Vec<_> = heap
                .into_sorted_vec()
                .into_iter()
                .map(|(_, name, is_dir)| if is_dir { format!("{name}/") } else { name })
                .collect();
            Ok((results, count > limit))
        })
        .await??;
        if results.is_empty() {
            return Ok(AgentToolResult::text("(empty directory)").with_details(Value::Null));
        }
        let truncation = truncate_head(
            &results.join("\n"),
            TruncationOptions {
                max_lines: Some(usize::MAX),
                max_bytes: None,
            },
        );
        let mut output = truncation.content.clone();
        let mut details = serde_json::Map::new();
        let mut notices = vec![];
        if limit_reached {
            notices.push(format!(
                "{limit} entries limit reached. Use limit={} for more",
                limit.saturating_mul(2)
            ));
            details.insert("entryLimitReached".into(), json!(limit));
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
}

#[cfg(test)]
mod tests {
    use super::*;
    #[tokio::test]
    async fn lists_sorted_with_dir_suffix() {
        let d = tempfile::tempdir().unwrap();
        std::fs::create_dir(d.path().join("Zdir")).unwrap();
        std::fs::write(d.path().join(".hidden"), "").unwrap();
        std::fs::write(d.path().join("a.txt"), "").unwrap();
        let t = LsTool::new(d.path());
        let r = t
            .execute(
                "1",
                json!({}),
                CancellationToken::new(),
                std::sync::Arc::new(|_| {}),
            )
            .await
            .unwrap();
        assert_eq!(r.content[0], pi_ai::Content::text(".hidden\na.txt\nZdir/"));
    }
}
