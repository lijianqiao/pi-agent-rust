//! Branch summaries (port of `compaction/branch-summarization.ts`): when the user moves to
//! another point of the session tree, the branch they leave can be summarized so the new
//! position still knows what was tried there.

use super::core::{
    complete_summarization, estimate_tokens, get_summarization_failure, SummarizationRequest,
};
use super::utils::*;
use crate::messages::convert_to_llm;
use crate::session_manager::{
    apply_edit, session_entry_to_context_messages, ContextReplacement, EntryKind, SessionEntry,
    SessionManager,
};
use pi_agent::types::AgentMessage;
use pi_ai::retry::RetryCallbacks;
use pi_ai::{content_text, Content, StopReason, Usage};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Default, PartialEq)]
pub struct BranchSummaryResult {
    pub summary: Option<String>,
    pub usage: Option<Usage>,
    pub read_files: Vec<String>,
    pub modified_files: Vec<String>,
    pub aborted: bool,
    pub error: Option<String>,
}

/// `details` of a pi-generated branch_summary entry.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BranchSummaryDetails {
    pub read_files: Vec<String>,
    pub modified_files: Vec<String>,
}

#[derive(Debug, Clone, Default)]
pub struct BranchPreparation {
    pub messages: Vec<AgentMessage>,
    pub file_ops: FileOperations,
    pub total_tokens: u64,
}

/// Entries on the old branch after the common ancestor with the new position.
pub fn collect_entries_for_branch_summary(
    session: &SessionManager,
    old_leaf_id: Option<&str>,
    new_leaf_id: Option<&str>,
) -> (Vec<SessionEntry>, Option<String>) {
    let Some(old) = old_leaf_id else {
        return (vec![], None);
    };
    let old_path: HashSet<&str> = session
        .branch(Some(old))
        .iter()
        .map(|e| e.id.as_str())
        .collect();
    let new_path = match new_leaf_id {
        Some(id) => session.branch(Some(id)),
        None => vec![],
    };
    let common = new_path
        .iter()
        .rev()
        .find(|e| old_path.contains(e.id.as_str()))
        .map(|e| e.id.clone());
    let mut out = vec![];
    let mut cur = Some(old.to_string());
    while let Some(id) = cur {
        if Some(&id) == common.as_ref() {
            break;
        }
        let Some(e) = session.entry(&id) else { break };
        out.push(e.clone());
        cur = e.parent_id.clone();
    }
    out.reverse();
    (out, common)
}

fn message_from_entry(
    e: &SessionEntry,
    edit: Option<&Option<ContextReplacement>>,
) -> Option<AgentMessage> {
    match &e.kind {
        EntryKind::Message {
            message: AgentMessage::ToolResult(_),
        } => None,
        EntryKind::Message { .. } | EntryKind::CustomMessage { .. } => {
            apply_edit(session_entry_to_context_messages(e), edit)
                .into_iter()
                .next()
        }
        // Summaries count, without the compaction's system replay.
        EntryKind::BranchSummary { .. } | EntryKind::Compaction { .. } => {
            session_entry_to_context_messages(e)
                .into_iter()
                .find(|m| !matches!(m, AgentMessage::System(_)))
        }
        _ => None,
    }
}

/// 仅 None 表示不限制；Some(0) 不应发送任何历史。
pub fn prepare_branch_entries(
    entries: &[SessionEntry],
    token_budget: Option<u64>,
) -> BranchPreparation {
    let mut prep = BranchPreparation::default();
    if token_budget == Some(0) {
        return prep;
    }
    for e in entries {
        if let EntryKind::BranchSummary {
            from_hook,
            details: Some(d),
            ..
        } = &e.kind
        {
            if from_hook != &Some(true) {
                if let Ok(d) = serde_json::from_value::<BranchSummaryDetails>(d.clone()) {
                    prep.file_ops.read.extend(d.read_files);
                    prep.file_ops.edited.extend(d.modified_files);
                }
            }
        }
    }
    let edits: HashMap<&str, &Option<ContextReplacement>> = entries
        .iter()
        .filter_map(|e| match &e.kind {
            EntryKind::ContextEdit {
                target_id,
                replacement,
            } => Some((target_id.as_str(), replacement)),
            _ => None,
        })
        .collect();
    let mut rev = vec![];
    for e in entries.iter().rev() {
        // 分支摘要不发送工具结果正文，仍借用已选择区间的结果核对修改清单。
        if let EntryKind::Message {
            message: m @ AgentMessage::ToolResult(_),
        } = &e.kind
        {
            if !edits.contains_key(e.id.as_str()) {
                rev.push(Cow::Borrowed(m));
            }
            continue;
        }
        let Some(m) = message_from_entry(e, edits.get(e.id.as_str()).copied()) else {
            continue;
        };
        let t = estimate_tokens(&m);
        if let Some(token_budget) =
            token_budget.filter(|&limit| t > limit.saturating_sub(prep.total_tokens))
        {
            // A summary may still fit when the budget is mostly unused.
            let is_summary = matches!(
                e.kind,
                EntryKind::Compaction { .. } | EntryKind::BranchSummary { .. }
            );
            if is_summary
                && token_budget > 0
                && (prep.total_tokens as f64) < token_budget as f64 * 0.9
            {
                rev.push(Cow::Owned(m));
                prep.total_tokens += t;
            }
            break;
        }
        rev.push(Cow::Owned(m));
        prep.total_tokens += t;
    }
    rev.reverse();
    extract_file_ops(rev.iter().map(Cow::as_ref), &mut prep.file_ops);
    prep.messages = rev
        .into_iter()
        .filter_map(|m| match m {
            Cow::Owned(m) => Some(m),
            Cow::Borrowed(_) => None,
        })
        .collect();
    prep
}

pub const BRANCH_SUMMARY_PREAMBLE: &str =
    "The user explored a different conversation branch before returning here.\nSummary of that exploration:\n\n";

const BRANCH_SUMMARY_PROMPT: &str = r#"Create a structured summary of this conversation branch for context when returning later.

Use this EXACT format:

## Goal
[What was the user trying to accomplish in this branch?]

## Constraints & Preferences
- [Any constraints, preferences, or requirements mentioned]
- [Or "(none)" if none were mentioned]

## Progress
### Done
- [x] [Completed tasks/changes]

### In Progress
- [ ] [Work that was started but not finished]

### Blocked
- [Issues preventing progress, if any]

## Key Decisions
- **[Decision]**: [Brief rationale]

## Next Steps
1. [What should happen next to continue this work]

Keep each section concise. Preserve exact file paths, function names, and error messages."#;

pub struct BranchSummaryOptions<'a> {
    pub custom_instructions: Option<&'a str>,
    /// Use `custom_instructions` instead of the default prompt.
    pub replace_instructions: bool,
    pub reserve_tokens: u64,
}

impl Default for BranchSummaryOptions<'_> {
    fn default() -> Self {
        BranchSummaryOptions {
            custom_instructions: None,
            replace_instructions: false,
            reserve_tokens: 16384,
        }
    }
}

/// Summarize the entries of an abandoned branch.
pub async fn generate_branch_summary(
    entries: &[SessionEntry],
    req: &SummarizationRequest,
    opts: &BranchSummaryOptions<'_>,
    callbacks: &RetryCallbacks<'_>,
) -> BranchSummaryResult {
    let window = if req.model.context_window > 0 {
        req.model.context_window
    } else {
        128_000
    };
    let budget = window.saturating_sub(opts.reserve_tokens);
    if budget == 0 {
        return BranchSummaryResult {
            error: Some("上下文窗口不足以预留分支摘要预算".into()),
            ..Default::default()
        };
    }
    let prep = prepare_branch_entries(entries, Some(budget));
    if prep.messages.is_empty() {
        return BranchSummaryResult {
            summary: Some("No content to summarize".into()),
            ..Default::default()
        };
    }
    let text = serialize_conversation(&convert_to_llm(&prep.messages));
    let instructions = match (opts.custom_instructions, opts.replace_instructions) {
        (Some(ci), true) => ci.to_string(),
        (Some(ci), false) => format!("{BRANCH_SUMMARY_PROMPT}\n\nAdditional focus: {ci}"),
        (None, _) => BRANCH_SUMMARY_PROMPT.to_string(),
    };
    let prompt = format!("<conversation>\n{text}\n</conversation>\n\n{instructions}");
    let r = complete_summarization(
        req,
        &super::core::build_summarization_context(&prompt),
        callbacks,
    )
    .await;
    if r.stop_reason == StopReason::Aborted {
        return BranchSummaryResult {
            aborted: true,
            ..Default::default()
        };
    }
    if let Some(f) = get_summarization_failure(&r, "Branch summarization") {
        return BranchSummaryResult {
            error: Some(f),
            ..Default::default()
        };
    }
    if r.content.iter().any(|b| matches!(b, Content::ToolCall(_))) {
        return BranchSummaryResult {
            error: Some("Branch summarization attempted to call a tool".into()),
            ..Default::default()
        };
    }
    let mut summary = format!(
        "{BRANCH_SUMMARY_PREAMBLE}{}",
        content_text(&r.content, "\n")
    );
    let (read_files, modified_files) = compute_file_lists(&prep.file_ops);
    summary.push_str(&format_file_operations(&read_files, &modified_files));
    BranchSummaryResult {
        summary: Some(summary),
        usage: Some(r.usage),
        read_files,
        modified_files,
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn batch_23_no_branch_budget_is_a_failure() {
        let mut sm = SessionManager::in_memory(".", Default::default());
        sm.append_message(AgentMessage::user("")).unwrap();
        assert!(prepare_branch_entries(sm.entries(), Some(0))
            .messages
            .is_empty());
        let mut model = pi_ai::providers::faux::FauxProvider::model();
        model.context_window = 1024;
        let req = SummarizationRequest::new(model);
        let result =
            generate_branch_summary(&[], &req, &Default::default(), &Default::default()).await;
        assert!(result.error.is_some());
        assert!(result.summary.is_none());
    }

    #[test]
    fn collects_abandoned_branch() {
        let mut sm = SessionManager::in_memory("/tmp", Default::default());
        let root = sm.append_message(AgentMessage::user("root")).unwrap();
        let a = sm.append_message(AgentMessage::user("branch a")).unwrap();
        sm.branch_from(&root).unwrap();
        let b = sm.append_message(AgentMessage::user("branch b")).unwrap();
        let (entries, common) = collect_entries_for_branch_summary(&sm, Some(&a), Some(&b));
        assert_eq!(common.as_deref(), Some(root.as_str()));
        assert_eq!(entries.len(), 1);
        assert!(prepare_branch_entries(&entries, Some(0))
            .messages
            .is_empty());
        let prep = prepare_branch_entries(&entries, None);
        assert_eq!(prep.messages.len(), 1);
    }
}
