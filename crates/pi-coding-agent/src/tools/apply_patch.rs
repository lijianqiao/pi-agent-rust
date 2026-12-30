//! 多文件 `apply_patch` 工具。实现流程：
//! 1. 解析 `*** Begin Patch` / `*** Update File:` / `*** Add File:` / `*** Delete File:` / `*** End Patch` 补丁文本。
//! 2. 校验全部路径位于工作区内、无重复路径且无符号链接逃逸，按规范化路径字典序经 `mutation_queue` 加锁。
//! 3. 写前全量预检（Preflight）：打开 `staged_write::Snapshot`，在内存中用 `edit_diff` 精确/模糊匹配全部 hunk 并保留 BOM 与 CRLF；任一失败则 0 写入返回。
//! 4. 逐文件提交并复核版本；若中途因并发修改、取消或 I/O 失败，诚实列出已写入、失败与未写入路径，不虚构跨文件原子性。

use super::edit_diff::{
    apply_replacements_to_original, generate_edit_diff, normalize_for_fuzzy_match, normalize_to_lf,
    split_bom, Edit, TextReplacement,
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
                        old_text: old.join("\n") + if old.is_empty() { "" } else { "\n" },
                        new_text: new.join("\n") + if new.is_empty() { "" } else { "\n" },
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

// 每个 hunk 以整行定位，保留原始偏移以便映射混合换行。无末尾换行的文件也能匹配最后一行。
fn apply_hunks(content: &str, hunks: &[Edit], path: &str) -> anyhow::Result<String> {
    let mut base = normalize_to_lf(content);
    let unterminated = !base.is_empty() && !base.ends_with('\n');
    if unterminated {
        base.push('\n');
    }
    let mut offsets = vec![0];
    offsets.extend(base.match_indices('\n').map(|(i, _)| i + 1));
    let fuzzy = std::cell::LazyCell::new(|| normalize_for_fuzzy_match(&base));
    let mut replacements = Vec::new();
    for hunk in hunks {
        let count = hunk.old_text.lines().count();
        anyhow::ensure!(count > 0, "{path}: missing context for insertion");
        let locate = |text: &str, needle: &str| -> anyhow::Result<Option<usize>> {
            let mut start = 0;
            let mut hit = None;
            for (line, part) in text.split_inclusive('\n').enumerate() {
                if text[start..].starts_with(needle) {
                    anyhow::ensure!(hit.is_none(), "{path}: ambiguous patch context");
                    hit = Some(line);
                }
                start += part.len();
            }
            Ok(hit)
        };
        let line = match locate(&base, &hunk.old_text)? {
            Some(i) => i,
            None => {
                locate(&fuzzy, &normalize_for_fuzzy_match(&hunk.old_text))?.ok_or_else(|| {
                    anyhow::anyhow!(
                        "{path}: no complete line match for {:?}",
                        hunk.old_text.lines().next()
                    )
                })?
            }
        };
        let start = offsets[line];
        let end = offsets[line + count];
        let mut new_text = hunk.new_text.clone();
        let trim = unterminated && end == base.len();
        if trim {
            new_text.pop();
        }
        replacements.push(TextReplacement {
            match_index: start,
            match_length: end - start - usize::from(trim),
            new_text,
        });
    }
    replacements.sort_by_key(|r| r.match_index);
    anyhow::ensure!(
        replacements
            .windows(2)
            .all(|pair| pair[0].match_index + pair[0].match_length <= pair[1].match_index),
        "{path}: overlapping patch hunks"
    );
    Ok(apply_replacements_to_original(content, &replacements))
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

// 只在可能重名时检查卷/目录的大小写语义，不通过写入探测文件改变工作树。
#[cfg(windows)]
fn case_sensitive(dir: &Path) -> bool {
    use std::ffi::c_void;
    use std::os::windows::{fs::OpenOptionsExt, io::AsRawHandle};
    #[link(name = "kernel32")]
    extern "system" {
        fn GetFileInformationByHandleEx(
            handle: *mut c_void,
            class: i32,
            data: *mut c_void,
            len: u32,
        ) -> i32;
    }
    let Ok(file) = std::fs::OpenOptions::new()
        .access_mode(0x80)
        .custom_flags(0x02000000)
        .open(dir)
    else {
        return false;
    };
    let mut flags = 0u32;
    // SAFETY: 句柄在调用期间有效，FileCaseSensitiveInfo (23) 输出一个 DWORD。
    let ok = unsafe {
        GetFileInformationByHandleEx(file.as_raw_handle(), 23, (&mut flags as *mut u32).cast(), 4)
    };
    ok != 0 && flags & 1 != 0
}

#[cfg(not(windows))]
fn case_sensitive(dir: &Path) -> bool {
    // macOS 常见卷忽略大小写。优先用同目录已有条目确认实际行为。
    if let Ok(entries) = std::fs::read_dir(dir) {
        for e in entries.flatten() {
            let name = e.file_name();
            let Some(s) = name.to_str() else { continue };
            let upper = s.to_uppercase();
            let alt = if upper == s { s.to_lowercase() } else { upper };
            if alt != s {
                return !same_file::is_same_file(e.path(), dir.join(alt)).unwrap_or(false);
            }
        }
    }
    !cfg!(target_os = "macos")
}

// 沿现有祖先解析目录别名，并在预检时拒绝普通文件作为父目录。
fn target_key(path: &Path) -> anyhow::Result<(PathBuf, PathBuf)> {
    for ancestor in path.ancestors() {
        match ancestor.symlink_metadata() {
            Ok(_) => {
                let real = ancestor.canonicalize()?;
                if ancestor == path {
                    return Ok((real, ancestor.to_owned()));
                }
                anyhow::ensure!(real.is_dir(), "Not a directory: {}", ancestor.display());
                let suffix = path.strip_prefix(ancestor)?;
                return Ok((real.join(suffix), real));
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e.into()),
        }
    }
    anyhow::bail!("No existing ancestor for {}", path.display())
}

const MAX_SNAPSHOTS: usize = 128;
const MAX_PREFLIGHT_BYTES: usize = 128 * 1024 * 1024;

struct PatchBudget(usize);
impl PatchBudget {
    fn charge(&mut self, bytes: usize) -> anyhow::Result<()> {
        self.0 = self
            .0
            .checked_sub(bytes)
            .ok_or_else(|| anyhow::anyhow!("补丁预检超出 128 MiB 累计字节预算"))?;
        Ok(())
    }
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
        let handles = ops
            .iter()
            .filter(|op| !matches!(op, PatchOp::Add { .. }))
            .count();
        anyhow::ensure!(
            handles <= MAX_SNAPSHOTS,
            "补丁预检超出 {MAX_SNAPSHOTS} 个快照句柄上限"
        );
        let mut resolved_paths = Vec::with_capacity(ops.len());
        let mut seen = HashSet::new();
        let mut folded = HashSet::new();
        for op in &ops {
            let abs = ensure_inside_cwd(&self.cwd, op.path())?;
            let (key, parent) = target_key(&abs)?;
            let lower = key.to_string_lossy().to_lowercase();
            anyhow::ensure!(
                (folded.insert(lower) || case_sensitive(&parent)) && seen.insert(key),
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
                let mut budget=PatchBudget(MAX_PREFLIGHT_BYTES);
                let mut staged = Vec::with_capacity(ops.len());
                for (op, abs) in ops.into_iter().zip(resolved_paths) {
                    check_cancel()?;
                    match op {
                        PatchOp::Update { path, hunks } => {
                            let snapshot = Snapshot::open_bounded(&abs, false, budget.0).map_err(|e| {
                                anyhow::anyhow!("Preflight failed for {path}: {e}")
                            })?;
                            budget.charge(snapshot.bytes.len())?;
                            let raw = std::str::from_utf8(&snapshot.bytes).map_err(|_| {
                                anyhow::anyhow!("Preflight failed for {path}: file is not UTF-8")
                            })?;
                            let (bom, content) = split_bom(raw);
                            let updated = apply_hunks(content, &hunks, &path)?;
                            budget.charge(bom.len())?;
                            budget.charge(updated.len())?;
                            let diff = generate_edit_diff(&path, &normalize_to_lf(content), &normalize_to_lf(&updated));
                            budget.charge(diff.diff.len())?;
                            let final_str=format!("{bom}{updated}");
                            staged.push(StagedOp::Update {
                                shown: path,
                                snapshot,
                                final_bytes: final_str.into_bytes(),
                                diff: diff.diff,
                            });
                        }
                        PatchOp::Add { path, content } => {
                            anyhow::ensure!(
                                matches!(abs.symlink_metadata(),Err(e) if e.kind()==std::io::ErrorKind::NotFound),
                                "Preflight failed for {path}: file already exists"
                            );
                            budget.charge(content.len())?;
                            staged.push(StagedOp::Add {
                                shown: path,
                                target: abs,
                                final_bytes: content.into_bytes(),
                            });
                        }
                        PatchOp::Delete { path } => {
                            let snapshot = Snapshot::for_delete(&abs, budget.0).map_err(|e| {
                                anyhow::anyhow!("Preflight failed for {path}: {e}")
                            })?;
                            budget.charge(snapshot.bytes.len())?;
                            staged.push(StagedOp::Delete {
                                shown: path,
                                snapshot,
                            });
                        }
                    }
                }

                // 第 2 阶段：逐文件提交；中途失败时诚实报告三组路径
                commit_staged(staged,&cancel)
            })
            .await?
        })
        .await
    }
}

fn commit_staged(
    staged: Vec<StagedOp>,
    cancel: &CancellationToken,
) -> anyhow::Result<AgentToolResult> {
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
            } => snapshot.commit(&final_bytes, cancel).map(|()| Some(diff)),
            StagedOp::Add {
                target,
                final_bytes,
                ..
            } => (|| {
                anyhow::ensure!(!cancel.is_cancelled(), "Operation aborted");
                if let Some(parent) = target.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                let snapshot = Snapshot::new_exclusive(&target)?;
                snapshot.commit(&final_bytes, cancel)?;
                Ok(None)
            })(),
            StagedOp::Delete { snapshot, .. } => snapshot.remove(cancel).map(|()| None),
        };
        match step_res {
            Ok(diff) => {
                applied.push(shown.clone());
                if let Some(d) = diff {
                    diffs.push(json!({"path": shown, "diff": d}));
                }
            }
            Err(e) => {
                let remaining: Vec<String> = iter.map(|r| r.shown().to_string()).collect();
                let mut result=AgentToolResult::text(format!(
                                "Patch partially failed (cross-file atomicity is not guaranteed).\nApplied: {applied:?}\nFailed: {shown} ({e})\nNot applied: {remaining:?}"
                            )).with_details(json!({"applied":applied,"failed":{"path":shown,"reason":e.to_string()},"not_applied":remaining}));
                result.is_error = true;
                return Ok(result);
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

    #[test]
    fn patch_concurrent_creation_cannot_replace_external_file() {
        let dir = tempfile::tempdir().unwrap();
        let batch = ["one", "two", "three"].map(|name| StagedOp::Add {
            shown: name.into(),
            target: dir.path().join(name),
            final_bytes: b"ours".to_vec(),
        });
        std::fs::write(dir.path().join("two"), "external").unwrap();
        let result = commit_staged(batch.into(), &CancellationToken::new()).unwrap();
        assert!(result.is_error);
        assert_eq!(result.details["applied"], json!(["one"]));
        assert_eq!(result.details["failed"]["path"], "two");
        assert_eq!(result.details["not_applied"], json!(["three"]));
        assert_eq!(
            std::fs::read_to_string(dir.path().join("two")).unwrap(),
            "external"
        );
        assert!(!dir.path().join("three").exists());
    }

    async fn patch(dir: &Path, body: &str) -> anyhow::Result<AgentToolResult> {
        ApplyPatchTool::new(dir)
            .execute(
                "test",
                json!({"patch":format!("*** Begin Patch\n{body}\n*** End Patch")}),
                CancellationToken::new(),
                noop(),
            )
            .await
    }

    #[cfg(any(unix, windows))]
    #[tokio::test]
    async fn batch_12_delete_symlink_fails_before_any_write() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("data");
        let link = dir.path().join("link");
        std::fs::write(&target, "original").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&target, &link).unwrap();
        #[cfg(windows)]
        if let Err(e) = std::os::windows::fs::symlink_file(&target, &link) {
            if e.raw_os_error() == Some(1314) {
                eprintln!("本机无创建符号链接权限，跳过");
                return;
            }
            panic!("{e}");
        }
        let result = patch(
            dir.path(),
            "*** Add File: new\n+test\n*** Delete File: link",
        )
        .await;
        assert!(result.is_err());
        assert!(!dir.path().join("new").exists());
        assert!(link.is_symlink());
        // 即使其他调用方直接打开链接，提交阶段也不能删除目标。
        let snapshot = Snapshot::open(&link, false).unwrap();
        assert!(snapshot.remove(&CancellationToken::new()).is_err());
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "original");
    }

    #[tokio::test]
    async fn batch_34_patch_handle_budget_fails_before_first_write() {
        let dir = tempfile::tempdir().unwrap();
        let mut body = String::from("*** Add File: first\n+new");
        for i in 0..129 {
            std::fs::write(dir.path().join(format!("file{i}")), "ok").unwrap();
            body.push_str(&format!("\n*** Delete File: file{i}"));
        }
        let err = patch(dir.path(), &body).await.unwrap_err();
        assert!(err.to_string().contains("句柄"), "{err}");
        assert!(!dir.path().join("first").exists());
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 129);
    }

    #[tokio::test]
    async fn batch_34_patch_input_budget_fails_before_first_write() {
        let dir = tempfile::tempdir().unwrap();
        let mut body = String::from("*** Add File: first\n+new");
        for i in 0..4 {
            std::fs::File::create(dir.path().join(format!("file{i}")))
                .unwrap()
                .set_len(crate::input_limits::INPUT_BYTES as u64)
                .unwrap();
            body.push_str(&format!("\n*** Delete File: file{i}"));
        }
        let err = patch(dir.path(), &body).await.unwrap_err();
        assert!(err.to_string().contains("预算"), "{err}");
        assert!(!dir.path().join("first").exists());
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 4);
    }

    #[tokio::test]
    async fn patch_matches_whole_lines_and_preserves_endings() {
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("a");
        std::fs::write(&f, "foobar\n").unwrap();
        assert!(patch(dir.path(), "*** Update File: a\n@@\n-foo\n+new")
            .await
            .is_err());
        for (input, expected) in [
            ("before\nfoo\nafter\n", "before\nafter\n"),
            ("foo\nbar", "bar"),
            ("bar\nfoo", "bar\n"),
            ("foo", ""),
            ("\u{feff}bar\r\nfoo\r\nbaz", "\u{feff}bar\r\nbaz"),
        ] {
            std::fs::write(&f, input).unwrap();
            let res = patch(dir.path(), "*** Update File: a\n@@\n-foo")
                .await
                .unwrap();
            assert!(!res.is_error, "patch returned tool error: {res:?}");
            assert_eq!(std::fs::read_to_string(&f).unwrap(), expected);
        }
        std::fs::write(&f, "foobar\nfoo").unwrap();
        let res = patch(dir.path(), "*** Update File: a\n@@\n-foo\n+new")
            .await
            .unwrap();
        assert!(!res.is_error, "patch returned tool error: {res:?}");
        assert_eq!(std::fs::read_to_string(f).unwrap(), "foobar\nnew");
    }

    #[tokio::test]
    async fn patch_detects_alias_and_parent_before_writing() {
        let dir = tempfile::tempdir().unwrap();
        let d = dir.path();
        std::fs::write(d.join("file"), "before").unwrap();
        let res = patch(d, "*** Add File: new\n+first\n*** Add File: NEW\n+second").await;
        if d.join("FILE").exists() {
            assert!(res.is_err());
            assert!(!d.join("new").exists());
        } else {
            res.unwrap();
            assert_eq!(std::fs::read_to_string(d.join("new")).unwrap(), "first\n");
        }
        assert!(patch(
            d,
            "*** Add File: ok\n+first\n*** Add File: file/no\n+second"
        )
        .await
        .is_err());
        assert!(!d.join("ok").exists());
    }
}
