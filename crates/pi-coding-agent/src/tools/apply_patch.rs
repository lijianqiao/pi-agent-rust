//! 多文件 `apply_patch` 工具。实现流程：
//! 1. 解析 `*** Begin Patch` / `*** Update File:` / `*** Add File:` / `*** Delete File:` / `*** End Patch` 补丁文本。
//! 2. 校验全部路径位于工作区内、无重复路径且无符号链接逃逸，按规范化路径字典序经 `mutation_queue` 加锁。
//! 3. 写前全量预检（Preflight）：打开 `staged_write::Snapshot`，在内存中用 `edit_diff` 精确/模糊匹配全部 hunk 并保留 BOM 与 CRLF；任一失败则 0 写入返回。
//! 4. 逐文件提交并复核版本；若中途因并发修改、取消或 I/O 失败，诚实列出已写入、失败与未写入路径，不虚构跨文件原子性。

use super::edit_diff::{
    apply_edits_to_normalized_content, apply_replacements_to_original, generate_edit_diff,
    normalize_to_lf, split_bom, Edit,
};
use super::mutation_queue::with_files_mutation_queue;
use super::path_utils::{lexical_normalize, resolve_path};
use super::staged_write::Snapshot;
use async_trait::async_trait;
use pi_agent::{AgentTool, AgentToolResult, ToolUpdateFn};
use pi_ai::constrained::{ConstrainedSampling, GrammarVariants};
use serde_json::{json, Value};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use tokio_util::sync::CancellationToken;

pub const APPLY_PATCH_SNIPPET: &str =
    "Apply a multi-file patch (Add/Update/Delete files) with preflight validation";

/// OpenAI Responses/Codex `type: "custom"` Lark 语法；非 Grammar 提供商自动回退 JSON `{ "patch": "..." }`。
pub const APPLY_PATCH_LARK_GRAMMAR: &str = r#"start: begin_patch hunk+ end_patch
begin_patch: "*** Begin Patch" LF
end_patch: "*** End Patch" LF?
hunk: add_hunk | delete_hunk | update_hunk
add_hunk: "*** Add File: " filename LF add_line+
delete_hunk: "*** Delete File: " filename LF
update_hunk: "*** Update File: " filename LF change_block+
change_block: "@@" /[^\n]*/ LF change_line+
add_line: "+" /[^\n]*/ LF
change_line: (" " | "+" | "-") /[^\n]*/ LF
filename: /[^\n]+/
LF: /\r?\n/
"#;

#[derive(Debug, Clone, PartialEq, Eq)]
enum PatchOp {
    Add { path: String, content: String },
    Delete { path: String },
    Update { path: String, hunks: Vec<Edit> },
}

impl PatchOp {
    fn path(&self) -> &str {
        match self {
            PatchOp::Add { path, .. } | PatchOp::Delete { path } | PatchOp::Update { path, .. } => {
                path
            }
        }
    }
}

fn parse_patch(raw: &str) -> anyhow::Result<Vec<PatchOp>> {
    let normalized = normalize_to_lf(raw);
    let lines: Vec<&str> = normalized.lines().collect();
    let start = lines
        .iter()
        .position(|l| l.trim() == "*** Begin Patch")
        .ok_or_else(|| anyhow::anyhow!("Invalid patch: missing '*** Begin Patch' header"))?;
    let end = lines[start + 1..]
        .iter()
        .position(|l| l.trim() == "*** End Patch")
        .map(|i| start + 1 + i)
        .ok_or_else(|| anyhow::anyhow!("Invalid patch: missing '*** End Patch' footer"))?;

    let body = &lines[start + 1..end];
    let mut ops = Vec::new();
    let mut i = 0;
    while i < body.len() {
        let line = body[i];
        if let Some(path) = line.strip_prefix("*** Add File: ") {
            let path = path.trim();
            anyhow::ensure!(!path.is_empty(), "Invalid patch: empty path in Add File");
            i += 1;
            let mut added = Vec::new();
            while i < body.len() && !body[i].starts_with("*** ") {
                let l = body[i].strip_prefix('+').ok_or_else(|| {
                    anyhow::anyhow!("Invalid Add File line in {path}: expected '+' prefix")
                })?;
                added.push(l);
                i += 1;
            }
            let mut content = added.join("\n");
            if !added.is_empty() {
                content.push('\n');
            }
            ops.push(PatchOp::Add {
                path: path.to_string(),
                content,
            });
        } else if let Some(path) = line.strip_prefix("*** Delete File: ") {
            let path = path.trim();
            anyhow::ensure!(!path.is_empty(), "Invalid patch: empty path in Delete File");
            ops.push(PatchOp::Delete {
                path: path.to_string(),
            });
            i += 1;
        } else if let Some(path) = line.strip_prefix("*** Update File: ") {
            let path = path.trim();
            anyhow::ensure!(!path.is_empty(), "Invalid patch: empty path in Update File");
            i += 1;
            let mut hunks = Vec::new();
            let mut cur_old: Vec<&str> = Vec::new();
            let mut cur_new: Vec<&str> = Vec::new();
            let mut in_hunk = false;
            let flush = |hunks: &mut Vec<Edit>, old: &mut Vec<&str>, new: &mut Vec<&str>| {
                if !old.is_empty() || !new.is_empty() {
                    hunks.push(Edit {
                        old_text: old.join("\n"),
                        new_text: new.join("\n"),
                    });
                    old.clear();
                    new.clear();
                }
            };
            while i < body.len() && !body[i].starts_with("*** ") {
                let l = body[i];
                if l.starts_with("@@") {
                    flush(&mut hunks, &mut cur_old, &mut cur_new);
                    in_hunk = true;
                } else if !in_hunk && l.trim().is_empty() {
                    // 允许块前空行
                } else if let Some(rest) = l.strip_prefix(' ') {
                    in_hunk = true;
                    cur_old.push(rest);
                    cur_new.push(rest);
                } else if let Some(rest) = l.strip_prefix('-') {
                    in_hunk = true;
                    cur_old.push(rest);
                } else if let Some(rest) = l.strip_prefix('+') {
                    in_hunk = true;
                    cur_new.push(rest);
                } else {
                    anyhow::bail!(
                        "Invalid Update File hunk line in {path}: expected '@@', ' ', '+', or '-'"
                    );
                }
                i += 1;
            }
            flush(&mut hunks, &mut cur_old, &mut cur_new);
            anyhow::ensure!(
                !hunks.is_empty(),
                "Invalid patch: Update File {path} has no changes"
            );
            ops.push(PatchOp::Update {
                path: path.to_string(),
                hunks,
            });
        } else if line.trim().is_empty() {
            i += 1;
        } else {
            anyhow::bail!("Invalid patch header line: {line}");
        }
    }
    anyhow::ensure!(!ops.is_empty(), "Invalid patch: no file operations found");
    Ok(ops)
}

fn ensure_inside_cwd(cwd: &Path, raw_path: &str) -> anyhow::Result<PathBuf> {
    let cwd_canon = cwd
        .canonicalize()
        .unwrap_or_else(|_| lexical_normalize(cwd));
    let resolved = resolve_path(raw_path, &cwd_canon);
    let normalized = lexical_normalize(&resolved);
    anyhow::ensure!(
        normalized.starts_with(&cwd_canon),
        "Refusing to patch path outside working directory: {raw_path}"
    );
    // 若目标或最近存在的祖先目录存在符号链接，规范化后仍必须位于 cwd 内。
    for ancestor in normalized.ancestors() {
        if ancestor.exists() {
            let canon = ancestor.canonicalize()?;
            anyhow::ensure!(
                canon.starts_with(&cwd_canon),
                "Refusing to patch symlink outside working directory: {raw_path}"
            );
            break;
        }
    }
    Ok(normalized)
}

enum StagedOp {
    Update {
        shown: String,
        snapshot: Snapshot,
        final_bytes: Vec<u8>,
        diff: String,
    },
    Add {
        shown: String,
        target: PathBuf,
        final_bytes: Vec<u8>,
    },
    Delete {
        shown: String,
        snapshot: Snapshot,
    },
}

impl StagedOp {
    fn shown(&self) -> &str {
        match self {
            StagedOp::Update { shown, .. }
            | StagedOp::Add { shown, .. }
            | StagedOp::Delete { shown, .. } => shown,
        }
    }
}

pub struct ApplyPatchTool {
    cwd: PathBuf,
}

impl ApplyPatchTool {
    pub fn new(cwd: impl Into<PathBuf>) -> Self {
        Self { cwd: cwd.into() }
    }
}

#[async_trait]
impl AgentTool for ApplyPatchTool {
    fn name(&self) -> &str {
        "apply_patch"
    }

    fn description(&self) -> &str {
        "Apply a multi-file patch in *** Begin Patch / *** End Patch format supporting *** Update File:, *** Add File:, and *** Delete File:. All hunks are validated before any file is written. On partial failure during commit, applied, failed, and not-applied paths are reported explicitly."
    }

    fn constrained_sampling(&self) -> Option<ConstrainedSampling> {
        Some(ConstrainedSampling::Grammar {
            variants: GrammarVariants {
                openai_lark: Some(APPLY_PATCH_LARK_GRAMMAR.to_string()),
                openai_regex: None,
            },
        })
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "patch": {
                    "type": "string",
                    "description": "Multi-file patch enclosed in *** Begin Patch and *** End Patch"
                }
            },
            "required": ["patch"]
        })
    }

    async fn execute(
        &self,
        _id: &str,
        args: Value,
        cancel: CancellationToken,
        _on_update: ToolUpdateFn,
    ) -> anyhow::Result<AgentToolResult> {
        let patch = args["patch"]
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("apply_patch requires a string 'patch' argument"))?;
        let ops = parse_patch(patch)?;
        let mut resolved_paths = Vec::with_capacity(ops.len());
        let mut seen = HashSet::new();
        for op in &ops {
            let abs = ensure_inside_cwd(&self.cwd, op.path())?;
            anyhow::ensure!(
                seen.insert(abs.clone()),
                "Duplicate target path in patch: {}",
                op.path()
            );
            resolved_paths.push(abs);
        }

        let lock_paths = resolved_paths.clone();
        with_files_mutation_queue(&lock_paths, || async move {
            tokio::task::spawn_blocking(move || {
                let check_cancel = || {
                    if cancel.is_cancelled() {
                        Err(anyhow::anyhow!("Operation aborted"))
                    } else {
                        Ok(())
                    }
                };
                check_cancel()?;

                // 第 1 阶段：全量预检（任一失败则 0 文件落盘）
                let mut staged = Vec::with_capacity(ops.len());
                for (op, abs) in ops.into_iter().zip(resolved_paths) {
                    check_cancel()?;
                    match op {
                        PatchOp::Update { path, hunks } => {
                            let snapshot = Snapshot::open(&abs, false).map_err(|e| {
                                anyhow::anyhow!("Preflight failed for {path}: {e}")
                            })?;
                            let raw = std::str::from_utf8(&snapshot.bytes).map_err(|_| {
                                anyhow::anyhow!("Preflight failed for {path}: file is not UTF-8")
                            })?;
                            let (bom, content) = split_bom(raw);
                            let normalized = normalize_to_lf(content);
                            let applied =
                                apply_edits_to_normalized_content(&normalized, &hunks, &path)?;
                            let diff = generate_edit_diff(
                                &path,
                                &applied.base_content,
                                &applied.new_content,
                            );
                            let final_str = format!(
                                "{bom}{}",
                                if content == normalized {
                                    applied.new_content
                                } else {
                                    apply_replacements_to_original(content, &applied.replacements)
                                }
                            );
                            staged.push(StagedOp::Update {
                                shown: path,
                                snapshot,
                                final_bytes: final_str.into_bytes(),
                                diff: diff.diff,
                            });
                        }
                        PatchOp::Add { path, content } => {
                            anyhow::ensure!(
                                abs.symlink_metadata().is_err(),
                                "Preflight failed for {path}: file already exists"
                            );
                            staged.push(StagedOp::Add {
                                shown: path,
                                target: abs,
                                final_bytes: content.into_bytes(),
                            });
                        }
                        PatchOp::Delete { path } => {
                            let snapshot = Snapshot::open(&abs, false).map_err(|e| {
                                anyhow::anyhow!("Preflight failed for {path}: {e}")
                            })?;
                            staged.push(StagedOp::Delete {
                                shown: path,
                                snapshot,
                            });
                        }
                    }
                }

                // 第 2 阶段：逐文件提交；中途失败时诚实报告三组路径
                let mut applied: Vec<String> = Vec::new();
                let mut diffs: Vec<Value> = Vec::new();
                let total = staged.len();
                let mut iter = staged.into_iter();
                while let Some(item) = iter.next() {
                    let shown = item.shown().to_string();
                    let step_res: anyhow::Result<Option<String>> = match item {
                        StagedOp::Update {
                            snapshot,
                            final_bytes,
                            diff,
                            ..
                        } => snapshot.commit(&final_bytes, &cancel).map(|()| Some(diff)),
                        StagedOp::Add {
                            target,
                            final_bytes,
                            ..
                        } => (|| {
                            check_cancel()?;
                            if let Some(parent) = target.parent() {
                                std::fs::create_dir_all(parent)?;
                            }
                            let snapshot = Snapshot::open(&target, true)?;
                            snapshot.commit(&final_bytes, &cancel)?;
                            Ok(None)
                        })(),
                        StagedOp::Delete { snapshot, .. } => {
                            snapshot.remove(&cancel).map(|()| None)
                        }
                    };
                    match step_res {
                        Ok(diff) => {
                            applied.push(shown.clone());
                            if let Some(d) = diff {
                                diffs.push(json!({"path": shown, "diff": d}));
                            }
                        }
                        Err(e) => {
                            let remaining: Vec<String> =
                                iter.map(|r| r.shown().to_string()).collect();
                            anyhow::bail!(
                                "Patch partially failed (cross-file atomicity is not guaranteed).\nApplied: {:?}\nFailed: {} ({})\nNot applied: {:?}",
                                applied,
                                shown,
                                e,
                                remaining
                            );
                        }
                    }
                }

                Ok(AgentToolResult::text(format!(
                    "Successfully applied patch to {total} file(s): {}",
                    applied.join(", ")
                ))
                .with_details(json!({
                    "applied": applied,
                    "diffs": diffs,
                })))
            })
            .await?
        })
        .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn noop() -> ToolUpdateFn {
        Arc::new(|_| {})
    }

    #[tokio::test]
    async fn multi_file_update_add_delete_preserves_bom_and_crlf() {
        let dir = tempfile::tempdir().unwrap();
        let a = dir.path().join("a.rs");
        let old = dir.path().join("old.txt");
        std::fs::write(&a, "\u{feff}fn one() {}\r\nfn two() {}\r\n").unwrap();
        std::fs::write(&old, "remove me\n").unwrap();

        let patch = r#"*** Begin Patch
*** Update File: a.rs
@@
 fn one() {}
-fn two() {}
+fn two_updated() {}
*** Add File: sub/new.txt
+hello
+world
*** Delete File: old.txt
*** End Patch
"#;

        let tool = ApplyPatchTool::new(dir.path());
        let res = tool
            .execute(
                "1",
                json!({"patch": patch}),
                CancellationToken::new(),
                noop(),
            )
            .await
            .unwrap();
        assert!(!res.is_error);
        assert_eq!(
            std::fs::read_to_string(&a).unwrap(),
            "\u{feff}fn one() {}\r\nfn two_updated() {}\r\n"
        );
        assert_eq!(
            std::fs::read_to_string(dir.path().join("sub/new.txt")).unwrap(),
            "hello\nworld\n"
        );
        assert!(!old.exists());
    }

    #[tokio::test]
    async fn preflight_rejects_ambiguous_or_escaping_patch_with_zero_writes() {
        let dir = tempfile::tempdir().unwrap();
        let a = dir.path().join("a.txt");
        let b = dir.path().join("b.txt");
        std::fs::write(&a, "ok\n").unwrap();
        std::fs::write(&b, "dup\ndup\n").unwrap();

        let ambiguous = "*** Begin Patch\n\
*** Update File: a.txt\n\
@@\n\
-ok\n\
+changed\n\
*** Update File: b.txt\n\
@@\n\
-dup\n\
+once\n\
*** End Patch\n";
        let tool = ApplyPatchTool::new(dir.path());
        assert!(tool
            .execute(
                "1",
                json!({"patch": ambiguous}),
                CancellationToken::new(),
                noop()
            )
            .await
            .is_err());
        // 预检失败，第一个文件也绝不能被写入
        assert_eq!(std::fs::read_to_string(&a).unwrap(), "ok\n");

        let escape = "*** Begin Patch\n*** Add File: ../outside.txt\n+bad\n*** End Patch\n";
        assert!(tool
            .execute(
                "2",
                json!({"patch": escape}),
                CancellationToken::new(),
                noop()
            )
            .await
            .is_err());
    }

    #[tokio::test]
    async fn cancellation_and_grammar_schema_fallback_work() {
        let dir = tempfile::tempdir().unwrap();
        let a = dir.path().join("a.txt");
        std::fs::write(&a, "one\n").unwrap();
        let tool = ApplyPatchTool::new(dir.path());
        let cancel = CancellationToken::new();
        cancel.cancel();
        let patch = "*** Begin Patch\n*** Update File: a.txt\n@@\n-one\n+two\n*** End Patch\n";
        assert!(tool
            .execute("1", json!({"patch": patch}), cancel, noop())
            .await
            .is_err());
        assert_eq!(std::fs::read_to_string(&a).unwrap(), "one\n");

        // Grammar 定义在支持的提供商上可解析出 `patch` 单字符串输入属性，不支持时自动回退 None（即普通 JSON）。
        let tool_def = tool.to_tool();
        let g = pi_ai::constrained::resolve_grammar(&tool_def, true)
            .unwrap()
            .expect("grammar resolved");
        assert_eq!(g.format, "lark");
        assert_eq!(g.input_property, "patch");
        assert!(pi_ai::constrained::resolve_grammar(&tool_def, false)
            .unwrap()
            .is_none());
    }
}
