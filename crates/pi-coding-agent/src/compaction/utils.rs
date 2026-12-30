//! Shared helpers for compaction and branch summaries (port of `compaction/utils.ts`).

use crate::tools::truncate::{slice_head, slice_tail};
use pi_agent::types::AgentMessage;
use pi_ai::{content_text, Content, Message, MessageContent};
use std::collections::{BTreeSet, HashMap};

/// Files the conversation read, wrote or edited (from tool call arguments).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FileOperations {
    pub read: BTreeSet<String>,
    pub written: BTreeSet<String>,
    pub edited: BTreeSet<String>,
}

/// 调用只表明意图。按时间顺序用同 ID、同名的结果确认写入；部分成功的补丁以实际清单为准。
pub fn extract_file_ops<'a>(
    messages: impl IntoIterator<Item = &'a AgentMessage>,
    ops: &mut FileOperations,
) {
    let mut pending = HashMap::new();
    for message in messages {
        match message {
            AgentMessage::Assistant(a) => {
                pending.clear();
                for tc in a.tool_calls() {
                    if tc.name == "read" {
                        add_file_op(&tc.name, &tc.arguments, ops);
                    } else if !tc.id.is_empty() {
                        pending.insert(tc.id.as_str(), tc);
                    }
                }
            }
            AgentMessage::ToolResult(result) => {
                let Some(call) = pending.remove(result.tool_call_id.as_str()) else {
                    continue;
                };
                if call.name != result.tool_name {
                    continue;
                }
                if call.name == "apply_patch" {
                    if let Some(applied) = result
                        .details
                        .as_ref()
                        .and_then(|d| d.get("applied"))
                        .and_then(|v| v.as_array())
                    {
                        ops.edited.extend(
                            applied
                                .iter()
                                .filter_map(|v| v.as_str())
                                .filter(|s| !s.is_empty())
                                .map(str::to_owned),
                        );
                    }
                } else if !result.is_error {
                    add_file_op(&call.name, &call.arguments, ops);
                }
            }
            _ => {}
        }
    }
}

fn add_file_op(tool: &str, args: &serde_json::Value, ops: &mut FileOperations) {
    let Some(path) = args.get("path").and_then(|p| p.as_str()) else {
        return;
    };
    if path.is_empty() {
        return;
    }
    match tool {
        "read" => {
            ops.read.insert(path.into());
        }
        "write" => {
            ops.written.insert(path.into());
        }
        "edit" => {
            ops.edited.insert(path.into());
        }
        _ => {}
    }
}

/// `(read-only files, modified files)`, each sorted.
pub fn compute_file_lists(ops: &FileOperations) -> (Vec<String>, Vec<String>) {
    let modified: BTreeSet<String> = ops.edited.union(&ops.written).cloned().collect();
    let read = ops
        .read
        .iter()
        .filter(|f| !modified.contains(*f))
        .cloned()
        .collect();
    (read, modified.into_iter().collect())
}

/// File lists as XML tags appended to a summary.
pub fn format_file_operations(read: &[String], modified: &[String]) -> String {
    let mut sections = vec![];
    if !read.is_empty() {
        sections.push(format!("<read-files>\n{}\n</read-files>", read.join("\n")));
    }
    if !modified.is_empty() {
        sections.push(format!(
            "<modified-files>\n{}\n</modified-files>",
            modified.join("\n")
        ));
    }
    if sections.is_empty() {
        return String::new();
    }
    format!("\n\n{}", sections.join("\n\n"))
}

/// Maximum characters of one tool result in a serialized conversation.
const TOOL_RESULT_MAX_CHARS: usize = 2000;

fn truncate_for_summary(text: &str, max: usize) -> String {
    let n = text.chars().count();
    if n <= max {
        return text.to_string();
    }
    format!(
        "{}\n\n[... {} more characters truncated]\n\n{}",
        slice_head(text, max / 2),
        n - max,
        slice_tail(text, max - max / 2)
    )
}

fn message_content_text(c: &MessageContent) -> String {
    match c {
        MessageContent::Text(s) => s.clone(),
        MessageContent::Blocks(b) => content_text(b, "\n"),
    }
}

/// Serialize LLM messages as plain text, so the summarizer reads them as a document rather
/// than a conversation to continue. Thinking is left out; tool results are truncated.
pub fn serialize_conversation(messages: &[Message]) -> String {
    let mut parts = vec![];
    for m in messages {
        match m {
            Message::User(u) => {
                let t = message_content_text(&u.content);
                if !t.is_empty() {
                    parts.push(format!("[User]: {t}"));
                }
            }
            Message::Assistant(a) => {
                let calls: Vec<String> = a
                    .content
                    .iter()
                    .filter_map(|b| match b {
                        Content::ToolCall(tc) => {
                            let args = tc
                                .arguments
                                .as_object()
                                .map(|o| {
                                    o.iter()
                                        .map(|(k, v)| format!("{k}={v}"))
                                        .collect::<Vec<_>>()
                                        .join(", ")
                                })
                                .unwrap_or_default();
                            Some(format!("{}({args})", tc.name))
                        }
                        _ => None,
                    })
                    .collect();
                if a.content.iter().any(|b| matches!(b, Content::Text(_))) {
                    parts.push(format!("[Assistant]: {}", content_text(&a.content, "\n")));
                }
                if !calls.is_empty() {
                    parts.push(format!("[Assistant tool calls]: {}", calls.join("; ")));
                }
            }
            Message::ToolResult(t) => {
                let c = content_text(&t.content, "\n");
                let body = if c.trim().is_empty() {
                    "(no output)".to_owned()
                } else {
                    truncate_for_summary(&c, TOOL_RESULT_MAX_CHARS)
                };
                parts.push(format!(
                    "[Tool result: {}, is_error={}]: {body}",
                    t.tool_name, t.is_error
                ));
            }
            Message::System(_) => {}
        }
    }
    parts.join("\n\n")
}

pub const SUMMARIZATION_SYSTEM_PROMPT: &str = "You are a context summarization assistant. Your task is to read a conversation between a user and an AI assistant, then produce a structured summary following the exact format specified.

Do NOT continue the conversation. Do NOT respond to any questions in the conversation. ONLY output the structured summary.";

#[cfg(test)]
mod tests {
    use super::*;
    use pi_ai::{AssistantMessage, ToolCall, ToolResultMessage, UserMessage};
    use serde_json::json;

    #[test]
    fn batch_23_summary_retains_tool_failure_and_tail() {
        let result = |s: String| {
            Message::ToolResult(ToolResultMessage {
                tool_call_id: "id".into(),
                tool_name: "bash".into(),
                content: vec![Content::text(s)],
                details: None,
                is_error: true,
                timestamp: 0,
                duration_ms: None,
            })
        };
        let tail = "Full output: test.log\nCommand exited with code 42";
        let text = serialize_conversation(&[
            result(format!("first{}{tail}", "字".repeat(5000))),
            result(String::new()),
        ]);
        assert!(text.contains("first") && text.contains(tail));
        assert_eq!(text.matches("bash").count(), 2);
        assert_eq!(text.matches("is_error=true").count(), 2);
        assert!(text.contains("(no output)"));
    }

    #[test]
    fn batch_51_only_confirmed_modifications_in_both_summaries() {
        use crate::session_manager::SessionManager;
        let mut sm = SessionManager::in_memory(".", Default::default());
        let mut messages = vec![AgentMessage::Assistant(AssistantMessage {
            content: [
                ("1", "write", "ok"),
                ("2", "edit", "failed"),
                ("3", "apply_patch", "not-a-path"),
                ("4", "write", "unrun"),
                ("5", "edit", "mismatch"),
            ]
            .into_iter()
            .map(|(id, name, path)| {
                Content::ToolCall(
                    serde_json::from_value(json!({"id":id,"name":name,"arguments":{"path":path}}))
                        .unwrap(),
                )
            })
            .collect(),
            ..Default::default()
        })];
        for (id, name, err) in [
            ("2", "edit", true),
            ("3", "apply_patch", true),
            ("1", "write", false),
            ("5", "write", false),
        ] {
            messages.push(AgentMessage::ToolResult(ToolResultMessage {
                tool_call_id: id.into(),
                tool_name: name.into(),
                is_error: err,
                details: Some(json!({"applied":["patch-a","patch-b"]})),
                content: vec![],
                timestamp: 0,
                duration_ms: None,
            }));
        }
        let mut ops = FileOperations::default();
        for m in &messages {
            sm.append_message(m.clone()).unwrap();
        }
        extract_file_ops(&messages, &mut ops);
        let branch = crate::compaction::prepare_branch_entries(sm.entries(), None);
        for files in [ops, branch.file_ops] {
            assert_eq!(compute_file_lists(&files).1, ["ok", "patch-a", "patch-b"]);
        }
        assert!(branch
            .messages
            .iter()
            .all(|m| !matches!(m, AgentMessage::ToolResult(_))));
    }

    #[test]
    fn serializes_and_tracks_files() {
        let call = Content::ToolCall(ToolCall {
            id: "1".into(),
            name: "edit".into(),
            arguments: json!({"path": "a.rs", "oldText": "x"}),
            thought_signature: None,
            ..serde_json::from_value(json!({"id":"1","name":"edit"})).unwrap()
        });
        let a = AssistantMessage {
            content: vec![Content::text("ok"), call],
            ..Default::default()
        };
        let msgs = vec![
            Message::User(UserMessage {
                content: MessageContent::Text("hi".into()),
                timestamp: 0,
            }),
            Message::Assistant(a.clone()),
            Message::ToolResult(ToolResultMessage {
                tool_call_id: "1".into(),
                tool_name: "edit".into(),
                content: vec![Content::text("x".repeat(2005))],
                details: None,
                is_error: false,
                timestamp: 0,
                duration_ms: None,
            }),
        ];
        let s = serialize_conversation(&msgs);
        assert!(s.starts_with("[User]: hi\n\n[Assistant]: ok\n\n[Assistant tool calls]: edit(path=\"a.rs\", oldText=\"x\")"));
        assert!(s.contains("[... 5 more characters truncated]"));
        assert!(s.ends_with(&"x".repeat(1000)));

        let mut ops = FileOperations::default();
        ops.read.insert("a.rs".into());
        ops.read.insert("b.rs".into());
        let Message::ToolResult(result) = &msgs[2] else {
            unreachable!()
        };
        extract_file_ops(
            &[
                AgentMessage::Assistant(a),
                AgentMessage::ToolResult(result.clone()),
            ],
            &mut ops,
        );
        let (r, m) = compute_file_lists(&ops);
        assert_eq!(
            (r, m.clone()),
            (vec!["b.rs".to_string()], vec!["a.rs".to_string()])
        );
        assert_eq!(
            format_file_operations(&[], &m),
            "\n\n<modified-files>\na.rs\n</modified-files>"
        );
    }
}
