//! `edit` tool (port of `core/tools/edit.ts`): exact (then fuzzy) text replacement, multiple
//! disjoint edits per call, BOM and CRLF preserved, diff + unified patch in details.

use super::edit_diff::{
    apply_edits_to_normalized_content, apply_replacements_to_original, generate_edit_diff,
    normalize_to_lf, split_bom, Edit,
};
use super::mutation_queue::with_file_mutation_queue;
use super::path_utils::{find_file, read_candidates};
use async_trait::async_trait;
use pi_agent::{AgentTool, AgentToolResult, ToolUpdateFn};
use serde_json::{json, Value};
use std::path::PathBuf;
use tokio_util::sync::CancellationToken;

pub const EDIT_SNIPPET: &str = "Make precise file edits with exact text replacement, including multiple disjoint edits in one call";
pub const EDIT_GUIDELINES: &[&str] = &[
    "Use edit for targeted changes. Batch changes to one file in a single call.",
    "Each edits[].oldText must exactly and uniquely match the original file. Keep matches short and non-overlapping; merge nearby changes without including large unchanged regions.",
];

pub struct EditTool {
    cwd: PathBuf,
}

impl EditTool {
    pub fn new(cwd: impl Into<PathBuf>) -> Self {
        EditTool { cwd: cwd.into() }
    }
}

fn is_single_edit(v: &Value) -> bool {
    v.is_object() && v["oldText"].is_string() && v["newText"].is_string()
}

/// Accept `edits` as a JSON string or a single object, and the legacy top-level oldText/newText.
pub fn prepare_edit_arguments(mut args: Value) -> Value {
    let Some(obj) = args.as_object_mut() else {
        return args;
    };
    if let Some(Value::String(s)) = obj.get("edits") {
        if let Ok(parsed) = serde_json::from_str::<Value>(s) {
            if parsed.is_array() {
                obj.insert("edits".into(), parsed);
            } else if is_single_edit(&parsed) {
                obj.insert("edits".into(), Value::Array(vec![parsed]));
            }
        }
    } else if obj.get("edits").map(is_single_edit).unwrap_or(false) {
        let e = obj.remove("edits").unwrap();
        obj.insert("edits".into(), Value::Array(vec![e]));
    }
    if obj.get("oldText").map(Value::is_string).unwrap_or(false)
        && obj.get("newText").map(Value::is_string).unwrap_or(false)
    {
        let mut edits = obj
            .get("edits")
            .and_then(|v| v.as_array().cloned())
            .unwrap_or_default();
        let old = obj.remove("oldText").unwrap();
        let new = obj.remove("newText").unwrap();
        edits.push(json!({ "oldText": old, "newText": new }));
        obj.insert("edits".into(), Value::Array(edits));
    }
    args
}

fn access_error_text(e: &std::io::Error) -> String {
    let code = match e.kind() {
        std::io::ErrorKind::NotFound => "ENOENT",
        std::io::ErrorKind::PermissionDenied => "EACCES",
        _ => return e.to_string(),
    };
    format!("Error code: {code}")
}

#[async_trait]
impl AgentTool for EditTool {
    fn name(&self) -> &str {
        "edit"
    }
    fn description(&self) -> &str {
        "Edit a single file using exact text replacement. Every edits[].oldText must match a unique, non-overlapping region of the original file. If two changes affect the same block or nearby lines, merge them into one edit instead of emitting overlapping edits. Do not include large unchanged regions just to connect distant changes."
    }
    fn constrained_sampling(&self) -> Option<pi_ai::constrained::ConstrainedSampling> {
        Some(pi_ai::constrained::PREFER_STRICT)
    }
    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Path to the file to edit (relative or absolute)" },
                "edits": {
                    "type": "array",
                    "description": "One or more targeted replacements. Each edit is matched against the original file, not incrementally. Do not include overlapping or nested edits. If two changes touch the same block or nearby lines, merge them into one edit instead.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "oldText": { "type": "string", "description": "Exact text for one targeted replacement. It must be unique in the original file and must not overlap with any other edits[].oldText in the same call." },
                            "newText": { "type": "string", "description": "Replacement text for this targeted edit." }
                        },
                        "required": ["oldText", "newText"]
                    }
                }
            },
            "required": ["path", "edits"]
        })
    }
    fn prepare_arguments(&self, args: Value) -> Value {
        prepare_edit_arguments(args)
    }

    async fn execute(
        &self,
        _id: &str,
        args: Value,
        cancel: CancellationToken,
        _u: ToolUpdateFn,
    ) -> anyhow::Result<AgentToolResult> {
        let path = args["path"].as_str().unwrap_or_default().to_string();
        let edits: Vec<Edit> = args["edits"]
            .as_array()
            .map(|a| {
                a.iter()
                    .map(|e| Edit {
                        old_text: e["oldText"].as_str().unwrap_or_default().into(),
                        new_text: e["newText"].as_str().unwrap_or_default().into(),
                    })
                    .collect()
            })
            .unwrap_or_default();
        if edits.is_empty() {
            anyhow::bail!(
                "Edit tool input is invalid. edits must contain at least one replacement."
            );
        }
        let candidates = read_candidates(&path, &self.cwd);
        // Queue on the path as written (the common case); the found spelling is usually the same file.
        let queue_path = candidates[0].absolute_path.clone();
        with_file_mutation_queue(&queue_path, || async {
            let check = || {
                if cancel.is_cancelled() {
                    Err(anyhow::anyhow!("Operation aborted"))
                } else {
                    Ok(())
                }
            };
            check()?;
            let candidate = match find_file(&candidates) {
                Ok(c) => c,
                Err(e) => anyhow::bail!(
                    "Could not edit file: {}. {}.",
                    candidates[0].spelling,
                    access_error_text(&e)
                ),
            };
            let shown = candidate.spelling.clone();
            let raw = tokio::fs::read(&candidate.absolute_path).await?;
            let raw = String::from_utf8_lossy(&raw).into_owned();
            check()?;
            let (bom, content) = split_bom(&raw);
            let normalized = normalize_to_lf(content);
            let applied = apply_edits_to_normalized_content(&normalized, &edits, &shown)?;
            let diff = generate_edit_diff(&shown, &applied.base_content, &applied.new_content);
            check()?;
            let final_content = format!(
                "{bom}{}",
                if content == normalized {
                    applied.new_content.clone()
                } else {
                    apply_replacements_to_original(content, &applied.replacements)
                }
            );
            tokio::fs::write(&candidate.absolute_path, final_content.as_bytes()).await?;
            check()?;
            let mut details = json!({ "diff": diff.diff, "patch": diff.patch });
            if let Some(l) = diff.first_changed_line {
                details["firstChangedLine"] = json!(l);
            }
            Ok(AgentToolResult::text(format!(
                "Successfully replaced {} block(s) in {shown}.",
                edits.len()
            ))
            .with_details(details))
        })
        .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[tokio::test]
    async fn edits_file_preserving_crlf_and_bom() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("f.txt");
        std::fs::write(&p, "\u{FEFF}a\r\nb\r\nc\r\n").unwrap();
        let t = EditTool::new(dir.path());
        let args = t.prepare_arguments(json!({"path": "f.txt", "oldText": "b", "newText": "B"}));
        let r = t
            .execute("1", args, CancellationToken::new(), Arc::new(|_| {}))
            .await
            .unwrap();
        assert_eq!(
            r.content[0],
            pi_ai::Content::text("Successfully replaced 1 block(s) in f.txt.")
        );
        assert_eq!(
            std::fs::read_to_string(&p).unwrap(),
            "\u{FEFF}a\r\nB\r\nc\r\n"
        );
        assert_eq!(r.details["firstChangedLine"], 2);
        let e = t
            .execute(
                "1",
                json!({"path": "nope.txt", "edits": [{"oldText": "a", "newText": "b"}]}),
                CancellationToken::new(),
                Arc::new(|_| {}),
            )
            .await
            .unwrap_err();
        assert_eq!(
            e.to_string(),
            "Could not edit file: nope.txt. Error code: ENOENT."
        );
    }

    #[test]
    fn prepares_string_edits() {
        let v = prepare_edit_arguments(
            json!({"path": "x", "edits": "[{\"oldText\":\"a\",\"newText\":\"b\"}]"}),
        );
        assert_eq!(v["edits"][0]["oldText"], "a");
        let v =
            prepare_edit_arguments(json!({"path": "x", "edits": {"oldText": "a", "newText": "b"}}));
        assert!(v["edits"].is_array());
    }
}
