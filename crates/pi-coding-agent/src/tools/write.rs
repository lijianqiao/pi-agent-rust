//! `write` tool (port of `core/tools/write.ts`).

use super::mutation_queue::with_file_mutation_queue;
use super::path_utils::resolve_to_cwd;
use async_trait::async_trait;
use pi_agent::{AgentTool, AgentToolResult, ToolUpdateFn};
use serde_json::{json, Value};
use std::path::PathBuf;
use tokio_util::sync::CancellationToken;

pub const WRITE_SNIPPET: &str = "Create or overwrite files";
pub const WRITE_GUIDELINES: &[&str] = &["Use write only for new files or complete rewrites."];

pub struct WriteTool {
    cwd: PathBuf,
}

impl WriteTool {
    pub fn new(cwd: impl Into<PathBuf>) -> Self {
        WriteTool { cwd: cwd.into() }
    }
}

#[async_trait]
impl AgentTool for WriteTool {
    fn name(&self) -> &str {
        "write"
    }
    fn description(&self) -> &str {
        "Write content to a file. Creates the file if it doesn't exist, overwrites if it does. Automatically creates parent directories."
    }
    fn constrained_sampling(&self) -> Option<pi_ai::constrained::ConstrainedSampling> {
        Some(pi_ai::constrained::PREFER_STRICT)
    }
    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Path to the file to write (relative or absolute)" },
                "content": { "type": "string", "description": "Content to write to the file" }
            },
            "required": ["path", "content"]
        })
    }

    async fn execute(
        &self,
        _id: &str,
        args: Value,
        cancel: CancellationToken,
        _u: ToolUpdateFn,
    ) -> anyhow::Result<AgentToolResult> {
        let path = args["path"].as_str().unwrap_or_default().to_string();
        let content = args["content"].as_str().unwrap_or_default().to_string();
        let abs = resolve_to_cwd(&path, &self.cwd);
        with_file_mutation_queue(&abs, || async {
            let check = || {
                if cancel.is_cancelled() {
                    Err(anyhow::anyhow!("Operation aborted"))
                } else {
                    Ok(())
                }
            };
            check()?;
            if let Some(dir) = abs.parent() {
                tokio::fs::create_dir_all(dir).await?;
            }
            check()?;
            let target = abs.clone();
            tokio::task::spawn_blocking(move || {
                super::staged_write::Snapshot::open(&target, true)?
                    .commit(content.as_bytes(), &cancel)
            })
            .await??;
            Ok(
                AgentToolResult::text(format!("Successfully wrote to {path}"))
                    .with_details(Value::Null),
            )
        })
        .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[tokio::test]
    async fn refuses_hard_link_without_splitting_or_truncating() {
        let d = tempfile::tempdir().unwrap();
        let path = d.path().join("a");
        std::fs::write(&path, b"original").unwrap();
        std::fs::hard_link(&path, d.path().join("b")).unwrap();
        let tool = WriteTool::new(d.path());
        assert!(tool
            .execute(
                "1",
                json!({"path":"a","content":"new"}),
                CancellationToken::new(),
                std::sync::Arc::new(|_| {})
            )
            .await
            .is_err());
        assert_eq!(std::fs::read(path).unwrap(), b"original");
    }

    #[tokio::test]
    async fn writes_and_creates_dirs() {
        let dir = tempfile::tempdir().unwrap();
        let t = WriteTool::new(dir.path());
        let r = t
            .execute(
                "1",
                json!({"path": "a/b/c.txt", "content": "hi"}),
                CancellationToken::new(),
                std::sync::Arc::new(|_| {}),
            )
            .await
            .unwrap();
        assert_eq!(
            r.content[0],
            pi_ai::Content::text("Successfully wrote to a/b/c.txt")
        );
        assert_eq!(
            std::fs::read_to_string(dir.path().join("a/b/c.txt")).unwrap(),
            "hi"
        );
    }

    #[tokio::test]
    async fn cancelled_before_start_does_not_create_dirs_or_touch_file() {
        let dir = tempfile::tempdir().unwrap();
        let existing = dir.path().join("keep.txt");
        std::fs::write(&existing, b"original-bytes").unwrap();
        let tool = WriteTool::new(dir.path());

        let cancel = CancellationToken::new();
        cancel.cancel();
        let err = tool
            .execute(
                "1",
                json!({"path": "nested/new/file.txt", "content": "should not exist"}),
                cancel.clone(),
                std::sync::Arc::new(|_| {}),
            )
            .await
            .unwrap_err();
        assert_eq!(err.to_string(), "Operation aborted");
        assert!(!dir.path().join("nested").exists());

        let err = tool
            .execute(
                "2",
                json!({"path": "keep.txt", "content": "truncated?"}),
                cancel,
                std::sync::Arc::new(|_| {}),
            )
            .await
            .unwrap_err();
        assert_eq!(err.to_string(), "Operation aborted");
        assert_eq!(std::fs::read(&existing).unwrap(), b"original-bytes");
    }

    #[tokio::test]
    async fn cancelled_overwrite_preserves_existing_file_without_truncating() {
        use super::super::staged_write::{install_commit_hook, CommitHookPoint};

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("target.txt");
        std::fs::write(&path, b"original-content\r\n").unwrap();
        let tool = WriteTool::new(dir.path());
        let big_payload = "x".repeat(70_000);

        for point in [
            CommitHookPoint::AfterFirstChunk,
            CommitHookPoint::BeforePublish,
        ] {
            let cancel = CancellationToken::new();
            let c = cancel.clone();
            let _guard = install_commit_hook(&path, move |p| {
                if p == point {
                    c.cancel();
                }
            });
            let err = tool
                .execute(
                    "1",
                    json!({"path": "target.txt", "content": big_payload}),
                    cancel,
                    std::sync::Arc::new(|_| {}),
                )
                .await
                .unwrap_err();
            assert_eq!(err.to_string(), "Operation aborted");
            assert_eq!(std::fs::read(&path).unwrap(), b"original-content\r\n");
            assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
        }

        // 提交已原子完成后才观察到取消时，必须报告成功而不是谎报未写入。
        let cancel = CancellationToken::new();
        let c = cancel.clone();
        let _guard = install_commit_hook(&path, move |p| {
            if p == CommitHookPoint::AfterPublish {
                c.cancel();
            }
        });
        tool.execute(
            "3",
            json!({"path": "target.txt", "content": "committed"}),
            cancel,
            std::sync::Arc::new(|_| {}),
        )
        .await
        .unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"committed");
    }
}
