//! Compaction logic (port of `compaction/compaction.ts`). Pure functions; the session
//! applies the result by appending a `compaction` entry.
//!
//! Steps:
//! 1. [`prepare_compaction`] walks the branch, estimates tokens and picks a cut point that
//!    keeps about `keep_recent_tokens` of recent conversation.
//! 2. [`compact`] asks the model for a structured summary of everything before the cut
//!    (and, when the cut splits a turn, a separate summary of that turn's start).
//! 3. The caller appends the summary with `SessionManager::append_compaction`.

use super::utils::*;
use crate::messages::convert_to_llm;
use crate::session_manager::{
    build_session_projection, session_entry_to_context_messages, EntryKind, ProjectedEntry,
    SessionEntry, SessionProjection,
};
use pi_agent::types::{AgentMessage, StreamFn};
use pi_ai::retry::{retry_assistant_call, RetryCallbacks, RetryPolicy};
use pi_ai::{
    content_text, AssistantMessage, CacheRetention, Content, Context, Model, StopReason,
    StreamOptions, ThinkingLevel, Usage, UserMessage,
};
use serde::{Deserialize, Serialize};

/// `details` of a pi-generated compaction entry.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CompactionDetails {
    pub read_files: Vec<String>,
    pub modified_files: Vec<String>,
}

/// What [`compact`] produced; the session manager adds ids when saving.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CompactionResult {
    pub summary: String,
    pub first_kept_entry_id: String,
    pub tokens_before: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub estimated_tokens_after: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub details: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompactionSettings {
    pub enabled: bool,
    /// Tokens kept free for the prompt and the response.
    pub reserve_tokens: u64,
    /// Recent tokens kept verbatim after the summary.
    pub keep_recent_tokens: u64,
    /// Optional context ratio in `(0.0, 1.0)` (e.g. `0.9` = 90%); takes the earlier trigger with `reserve_tokens`.
    pub trigger_percent: Option<f64>,
}

pub const DEFAULT_COMPACTION_SETTINGS: CompactionSettings = CompactionSettings {
    enabled: true,
    reserve_tokens: 16384,
    keep_recent_tokens: 20000,
    trigger_percent: None,
};

// ---------------------------------------------------------------------------
// Token accounting
// ---------------------------------------------------------------------------

/// Context size reported by a response: `totalTokens`, or the sum of its parts.
pub fn calculate_context_tokens(u: &Usage) -> u64 {
    if u.total_tokens > 0 {
        u.total_tokens
    } else {
        u.input
            .saturating_add(u.output)
            .saturating_add(u.cache_read)
            .saturating_add(u.cache_write)
    }
}

/// Usage of a successful assistant response with non-zero numbers.
fn assistant_usage(m: &AgentMessage) -> Option<&Usage> {
    match m {
        AgentMessage::Assistant(a)
            if a.stop_reason != StopReason::Aborted
                && a.stop_reason != StopReason::Error
                && calculate_context_tokens(&a.usage) > 0 =>
        {
            Some(&a.usage)
        }
        _ => None,
    }
}

/// Usage of the newest valid assistant response among session entries.
pub fn get_last_assistant_usage(entries: &[SessionEntry]) -> Option<Usage> {
    entries
        .iter()
        .rev()
        .find_map(|e| e.message().and_then(assistant_usage).cloned())
}

#[derive(Debug, Clone, PartialEq)]
pub struct ContextUsageEstimate {
    pub tokens: u64,
    pub usage_tokens: u64,
    pub trailing_tokens: u64,
    pub last_usage_index: Option<usize>,
}

/// Context tokens: the last reported usage plus a chars/4 estimate of what came after it.
pub fn estimate_context_tokens(messages: &[AgentMessage]) -> ContextUsageEstimate {
    let last = messages
        .iter()
        .enumerate()
        .rev()
        .find_map(|(i, m)| assistant_usage(m).map(|u| (i, u)));
    match last {
        None => {
            let t = messages.iter().map(estimate_tokens).sum();
            ContextUsageEstimate {
                tokens: t,
                usage_tokens: 0,
                trailing_tokens: t,
                last_usage_index: None,
            }
        }
        Some((i, u)) => {
            let usage_tokens = calculate_context_tokens(u);
            let trailing: u64 = messages[i + 1..].iter().map(estimate_tokens).sum();
            ContextUsageEstimate {
                tokens: usage_tokens.saturating_add(trailing),
                usage_tokens,
                trailing_tokens: trailing,
                last_usage_index: Some(i),
            }
        }
    }
}

/// Like [`estimate_context_tokens`], but ignores usage reported before a later context edit
/// or compaction on the branch (it describes a larger context than the current one).
pub fn estimate_projected_context_tokens(
    projection: &SessionProjection,
    branch: &[SessionEntry],
) -> ContextUsageEstimate {
    let est = estimate_context_tokens(&projection.messages);
    if let Some(usage_index) = est.last_usage_index {
        let mut idx = 0;
        let mut usage_entry: Option<&str> = None;
        for e in &projection.entries {
            let next = idx + e.messages.len();
            if usage_index < next {
                usage_entry = Some(&e.source.id);
                break;
            }
            idx = next;
        }
        let usage_pos = usage_entry.and_then(|id| branch.iter().position(|e| e.id == id));
        let invalidating = branch.iter().rposition(|e| {
            matches!(
                e.kind,
                EntryKind::ContextEdit { .. } | EntryKind::Compaction { .. }
            )
        });
        let valid = match (usage_pos, invalidating) {
            (Some(u), Some(inv)) => u > inv,
            (Some(_), None) => true,
            _ => false,
        };
        if valid {
            return est;
        }
    }
    let systems: Vec<&pi_ai::SystemMessage> = projection
        .messages
        .iter()
        .filter_map(|m| m.as_system())
        .collect();
    let mut tokens = pi_ai::transcript::get_current_system_message(systems.iter().copied())
        .map(|s| estimate_tokens(&AgentMessage::System(s)))
        .unwrap_or(0);
    for m in &projection.messages {
        if !matches!(m, AgentMessage::System(_)) {
            tokens += estimate_tokens(m);
        }
    }
    ContextUsageEstimate {
        tokens,
        usage_tokens: 0,
        trailing_tokens: tokens,
        last_usage_index: None,
    }
}

/// Effective context token threshold: the earlier of `context_window - reserve_tokens`
/// and `floor(context_window * trigger_percent)` when a valid ratio in `(0.0, 1.0)` is set.
pub fn compaction_threshold_tokens(context_window: u64, s: &CompactionSettings) -> u64 {
    let reserve_limit = context_window.saturating_sub(s.reserve_tokens);
    match s.trigger_percent {
        Some(pct) if pct.is_finite() && pct > 0.0 && pct < 1.0 => {
            let pct_limit = ((context_window as f64) * pct).floor() as u64;
            pct_limit.min(reserve_limit)
        }
        _ => reserve_limit,
    }
}

/// Compact when context tokens exceed the effective compaction threshold.
pub fn should_compact(context_tokens: u64, context_window: u64, s: &CompactionSettings) -> bool {
    s.enabled
        && context_window > 0
        && context_tokens > compaction_threshold_tokens(context_window, s)
}

const ESTIMATED_IMAGE_CHARS: usize = 4800;

fn blocks_chars(blocks: &[Content]) -> usize {
    blocks
        .iter()
        .map(|b| match b {
            Content::Text(t) => t.text.chars().count(),
            Content::Image(_) => ESTIMATED_IMAGE_CHARS,
            _ => 0,
        })
        .sum()
}

fn content_chars(c: &pi_ai::MessageContent) -> usize {
    match c {
        pi_ai::MessageContent::Text(s) => s.chars().count(),
        pi_ai::MessageContent::Blocks(b) => blocks_chars(b),
    }
}

fn ceil4(chars: usize) -> u64 {
    chars.div_ceil(4) as u64
}

/// Conservative token estimate (chars / 4).
pub fn estimate_tokens(m: &AgentMessage) -> u64 {
    match m {
        AgentMessage::System(s) => {
            let mut c = content_chars(&s.content);
            if let Some(sections) = &s.sections {
                c += sections
                    .values()
                    .flatten()
                    .map(|v| v.chars().count())
                    .sum::<usize>();
            }
            if let Some(t) = &s.tools_added {
                c += serde_json::to_string(t)
                    .map(|j| j.chars().count())
                    .unwrap_or(0);
            }
            ceil4(c)
        }
        AgentMessage::User(u) => ceil4(content_chars(&u.content)),
        AgentMessage::Assistant(a) => ceil4(
            a.content
                .iter()
                .map(|b| match b {
                    Content::Text(t) => t.text.chars().count(),
                    Content::Thinking(t) => t.thinking.chars().count(),
                    Content::ToolCall(tc) => {
                        tc.name.chars().count()
                            + serde_json::to_string(&tc.arguments)
                                .map(|j| j.chars().count())
                                .unwrap_or(0)
                    }
                    _ => 0,
                })
                .sum(),
        ),
        AgentMessage::Custom(c) => ceil4(content_chars(&c.content)),
        AgentMessage::ToolResult(t) => ceil4(blocks_chars(&t.content)),
        AgentMessage::BashExecution(b) => {
            if b.exclude_from_context == Some(true) {
                0
            } else {
                ceil4(b.command.chars().count() + b.output.chars().count())
            }
        }
        AgentMessage::BranchSummary(s) => ceil4(s.summary.chars().count()),
        AgentMessage::CompactionSummary(s) => ceil4(s.summary.chars().count()),
    }
}

/// Estimated tokens of a message list.
pub fn estimate_messages_tokens(messages: &[AgentMessage]) -> u64 {
    messages.iter().map(estimate_tokens).sum()
}

// ---------------------------------------------------------------------------
// Cut point
// ---------------------------------------------------------------------------

/// A cut may start at any user-like or assistant message, never at a tool result (it must
/// follow its tool call).
fn is_cut_point_message(m: &AgentMessage) -> bool {
    !matches!(m, AgentMessage::ToolResult(_) | AgentMessage::System(_))
}

fn is_turn_start_message(m: &AgentMessage) -> bool {
    matches!(
        m,
        AgentMessage::User(_)
            | AgentMessage::BashExecution(_)
            | AgentMessage::Custom(_)
            | AgentMessage::BranchSummary(_)
            | AgentMessage::CompactionSummary(_)
    )
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CutPointResult {
    /// Index of the first entry to keep.
    pub first_kept_entry_index: usize,
    /// The entry that starts the turn being split, when the cut splits a turn.
    pub turn_start_index: Option<usize>,
    pub is_split_turn: bool,
}

fn is_compaction(e: &ProjectedEntry) -> bool {
    matches!(e.source.kind, EntryKind::Compaction { .. })
}

fn is_projected_turn_start(e: &ProjectedEntry) -> bool {
    !is_compaction(e) && e.messages.iter().any(is_turn_start_message)
}

fn find_projected_turn_start(
    entries: &[ProjectedEntry],
    from: usize,
    start: usize,
) -> Option<usize> {
    (start..=from)
        .rev()
        .find(|&i| is_projected_turn_start(&entries[i]))
}

/// Walk back from the newest entry, summing estimated tokens, and cut at the closest valid
/// cut point once `keep_recent_tokens` is reached.
pub fn find_projected_cut_point(
    entries: &[ProjectedEntry],
    start: usize,
    end: usize,
    keep_recent_tokens: u64,
) -> CutPointResult {
    let cut_points: Vec<usize> = (start..end)
        .filter(|&i| {
            !is_compaction(&entries[i]) && entries[i].messages.iter().any(is_cut_point_message)
        })
        .collect();
    if cut_points.is_empty() {
        return CutPointResult {
            first_kept_entry_index: start,
            turn_start_index: None,
            is_split_turn: false,
        };
    }
    let mut acc = 0u64;
    let mut exceeded = false;
    let mut cut = cut_points[0];
    for i in (start..end).rev() {
        let t: u64 = entries[i].messages.iter().map(estimate_tokens).sum();
        if t == 0 {
            continue;
        }
        acc += t;
        if acc >= keep_recent_tokens {
            exceeded = true;
            cut = cut_points
                .iter()
                .copied()
                .find(|&c| c >= i)
                .unwrap_or(*cut_points.last().unwrap());
            break;
        }
    }

    // Keep the user's prompt with its first response when the budget falls between them.
    if cut > start + 1
        && is_projected_turn_start(&entries[cut - 1])
        && !is_projected_turn_start(&entries[cut])
    {
        cut -= 1;
    }

    // A failed attempt omitted by context edits after the last visible input is skipped, so
    // the kept range does not start with an invisible entry.
    let suffix = &entries[(cut + 1).min(end)..end];
    let intrinsically_visible = |e: &ProjectedEntry| {
        !matches!(e.source.kind, EntryKind::ContextEdit { .. })
            && !session_entry_to_context_messages(&e.source).is_empty()
    };
    let omitted = |e: &ProjectedEntry| intrinsically_visible(e) && e.messages.is_empty();
    let omitted_ids: Vec<&str> = suffix
        .iter()
        .filter(|e| omitted(e))
        .map(|e| e.source.id.as_str())
        .collect();
    let external_replacement = suffix.iter().any(|e| match &e.source.kind {
        EntryKind::ContextEdit {
            target_id,
            replacement: Some(_),
        } => !omitted_ids.contains(&target_id.as_str()),
        _ => false,
    });
    let recovery_suffix = exceeded
        && !external_replacement
        && suffix
            .iter()
            .any(|e| matches!(e.source.message(), Some(AgentMessage::Assistant(_))) && omitted(e))
        && suffix
            .iter()
            .all(|e| !is_compaction(e) && (!intrinsically_visible(e) || omitted(e)));
    if recovery_suffix {
        cut += 1;
    }

    // Include adjacent metadata entries (model changes, labels) before the cut.
    while cut > start {
        let prev = &entries[cut - 1];
        if is_compaction(prev) || !prev.messages.is_empty() {
            break;
        }
        cut -= 1;
    }
    let starts_turn = entries.get(cut).is_some_and(is_projected_turn_start);
    let turn_start = if starts_turn {
        None
    } else {
        find_projected_turn_start(entries, cut.min(end.saturating_sub(1)), start)
    };
    CutPointResult {
        first_kept_entry_index: cut,
        turn_start_index: turn_start,
        is_split_turn: !starts_turn && turn_start.is_some(),
    }
}

// ---------------------------------------------------------------------------
// Preparation
// ---------------------------------------------------------------------------

/// JSONL v3 兼容的任务状态检查点 `Custom` 条目类型名（随分支自然回溯，不改写历史前缀）。
pub const TASK_CHECKPOINT_CUSTOM_TYPE: &str = "pi-rs:task-checkpoint";

/// 可选的简短任务清单检查点，压缩后原样带入新上下文。
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TaskCheckpoint {
    pub goal: String,
    #[serde(default)]
    pub constraints: Vec<String>,
    #[serde(default)]
    pub done: Vec<String>,
    #[serde(default)]
    pub todo: Vec<String>,
    #[serde(default)]
    pub verify_commands: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verification_status: Option<String>,
}

/// 沿当前分支从根到叶提取最新一份有效任务检查点。
pub fn latest_task_checkpoint(path: &[SessionEntry]) -> Option<TaskCheckpoint> {
    path.iter().rev().find_map(|entry| match &entry.kind {
        EntryKind::Custom {
            custom_type,
            data: Some(data),
        } if custom_type == TASK_CHECKPOINT_CUSTOM_TYPE => {
            serde_json::from_value::<TaskCheckpoint>(data.clone()).ok()
        }
        _ => None,
    })
}

pub fn format_task_checkpoint(cp: &TaskCheckpoint) -> String {
    let mut out = String::from("\n\n<task-checkpoint>\n");
    out.push_str(&format!("Goal: {}\n", cp.goal));
    if !cp.constraints.is_empty() {
        out.push_str("Constraints:\n");
        for c in &cp.constraints {
            out.push_str(&format!("- {c}\n"));
        }
    }
    if !cp.done.is_empty() {
        out.push_str("Done:\n");
        for d in &cp.done {
            out.push_str(&format!("- [x] {d}\n"));
        }
    }
    if !cp.todo.is_empty() {
        out.push_str("Todo:\n");
        for t in &cp.todo {
            out.push_str(&format!("- [ ] {t}\n"));
        }
    }
    if !cp.verify_commands.is_empty() {
        out.push_str("Verify:\n");
        for v in &cp.verify_commands {
            out.push_str(&format!("- `{v}`\n"));
        }
    }
    if let Some(status) = &cp.verification_status {
        out.push_str(&format!("Verification Status: {status}\n"));
    }
    out.push_str("</task-checkpoint>");
    out
}

#[derive(Debug, Clone)]
pub struct CompactionPreparation {
    pub first_kept_entry_id: String,
    /// Messages summarized and dropped.
    pub messages_to_summarize: Vec<AgentMessage>,
    /// The start of a split turn, summarized separately.
    pub turn_prefix_messages: Vec<AgentMessage>,
    pub is_split_turn: bool,
    pub tokens_before: u64,
    /// The previous compaction's summary, updated instead of rewritten.
    pub previous_summary: Option<String>,
    pub file_ops: FileOperations,
    pub settings: CompactionSettings,
    /// 当前分支最新任务检查点（存在时随压缩摘要原样带入新上下文）。
    pub task_checkpoint: Option<TaskCheckpoint>,
}

fn messages_for_compaction(e: &ProjectedEntry) -> Vec<AgentMessage> {
    if is_compaction(e) {
        return vec![];
    }
    // System messages are prompt state; the compaction entry carries their replay.
    e.messages
        .iter()
        .filter(|m| !matches!(m, AgentMessage::System(_)))
        .cloned()
        .collect()
}

/// Decide what to summarize. `None` when there is nothing to compact.
pub fn prepare_compaction(
    path: &[SessionEntry],
    settings: CompactionSettings,
) -> Option<CompactionPreparation> {
    if matches!(
        path.last().map(|e| &e.kind),
        Some(EntryKind::Compaction { .. })
    ) {
        return None;
    }
    let projection = build_session_projection(path, None);
    let entries = &projection.entries;
    // The newest compaction is projected first; older ones contribute nothing.
    let prev = entries
        .iter()
        .position(|e| is_compaction(e) && !e.messages.is_empty());
    let (previous_summary, boundary_start) = match prev {
        Some(i) => match &entries[i].source.kind {
            EntryKind::Compaction { summary, .. } => (Some(summary.clone()), i + 1),
            _ => unreachable!(),
        },
        None => (None, 0),
    };
    let end = entries.len();
    let tokens_before = estimate_projected_context_tokens(&projection, path).tokens;
    let cut = find_projected_cut_point(entries, boundary_start, end, settings.keep_recent_tokens);
    let first_kept = entries.get(cut.first_kept_entry_index)?.source.id.clone();
    let history_end = if cut.is_split_turn {
        cut.turn_start_index.unwrap()
    } else {
        cut.first_kept_entry_index
    };
    let messages_to_summarize: Vec<AgentMessage> = entries
        [boundary_start..history_end.max(boundary_start)]
        .iter()
        .flat_map(messages_for_compaction)
        .collect();
    let turn_prefix_messages: Vec<AgentMessage> = if cut.is_split_turn {
        entries[cut.turn_start_index.unwrap()..cut.first_kept_entry_index]
            .iter()
            .flat_map(messages_for_compaction)
            .collect()
    } else {
        vec![]
    };
    if messages_to_summarize.is_empty() && turn_prefix_messages.is_empty() {
        return None;
    }

    // File operations: carried over from the previous compaction, plus the summarized calls.
    let mut file_ops = FileOperations::default();
    if let Some(i) = prev {
        if let EntryKind::Compaction {
            from_hook,
            details: Some(d),
            ..
        } = &entries[i].source.kind
        {
            if from_hook != &Some(true) {
                if let Ok(d) = serde_json::from_value::<CompactionDetails>(d.clone()) {
                    file_ops.read.extend(d.read_files);
                    file_ops.edited.extend(d.modified_files);
                }
            }
        }
    }
    extract_file_ops(
        messages_to_summarize.iter().chain(&turn_prefix_messages),
        &mut file_ops,
    );
    Some(CompactionPreparation {
        first_kept_entry_id: first_kept,
        messages_to_summarize,
        turn_prefix_messages,
        is_split_turn: cut.is_split_turn,
        tokens_before,
        previous_summary,
        file_ops,
        settings,
        task_checkpoint: latest_task_checkpoint(path),
    })
}

// ---------------------------------------------------------------------------
// Summarization
// ---------------------------------------------------------------------------

const SUMMARIZATION_PROMPT: &str = r#"The messages above are a conversation to summarize. Create a structured context checkpoint summary that another LLM will use to continue the work.

Use this EXACT format:

## Goal
[What is the user trying to accomplish? Can be multiple items if the session covers different tasks.]

## Constraints & Preferences
- [Any constraints, preferences, or requirements mentioned by user]
- [Or "(none)" if none were mentioned]

## Progress
### Done
- [x] [Completed tasks/changes]

### In Progress
- [ ] [Current work]

### Blocked
- [Issues preventing progress, if any]

## Verification Status
- Verified passing: [Exact command confirmed with direct exit code 0 for the current code, or "(none)"]
- Failing: [Exact command, first error message, and file location, or "(none)"]
- Unverified / Running / Stale: [Checks only started, piped/masked, timed out, or invalidated by later edits — NEVER mark these as Done or passed]

## Key Decisions
- **[Decision]**: [Brief rationale]

## Next Steps
1. [Ordered list of what should happen next]

## Critical Context
- [Any data, examples, or references needed to continue]
- [Or "(none)" if not applicable]

Keep each section concise. Preserve exact file paths, function names, and error messages."#;

const UPDATE_SUMMARIZATION_INSTRUCTIONS: &str = r#"Update the existing structured summary with new information. RULES:
- PRESERVE all existing information from the previous summary
- ADD new progress, decisions, and context from the new messages
- UPDATE the Progress section: move items from "In Progress" to "Done" when completed
- UPDATE "Next Steps" based on what was accomplished
- PRESERVE exact file paths, function names, and error messages
- If something is no longer relevant, you may remove it

Use this EXACT format:

## Goal
[Preserve existing goals, add new ones if the task expanded]

## Constraints & Preferences
- [Preserve existing, add new ones discovered]

## Progress
### Done
- [x] [Include previously done items AND newly completed items]

### In Progress
- [ ] [Current work - update based on progress]

### Blocked
- [Current blockers - remove if resolved]

## Verification Status
- Verified passing: [Only checks with confirmed direct exit code 0 on the latest code; mark stale if files changed afterward]
- Failing: [Current failing checks with exact first error and file location]
- Unverified / Running / Stale: [Never promote started, timed-out, or piped/log-only checks to passing]

## Key Decisions
- **[Decision]**: [Brief rationale] (preserve all previous, add new)

## Next Steps
1. [Update based on current state]

## Critical Context
- [Preserve important context, add new if needed]

Keep each section concise. Preserve exact file paths, function names, and error messages."#;

const TURN_PREFIX_SUMMARIZATION_PROMPT: &str = r#"The messages above are earlier context from an ongoing conversation. Later messages are stored separately and do not need to be reconstructed.

Create a concise checkpoint of the user's request and the progress shown above. This checkpoint will be placed before the later messages so the conversation can continue with the necessary context.

## Original Request
[What did the user ask for?]

## Progress So Far
- [Key decisions and work completed in these messages]

## Context Needed to Continue
- [Information from these messages needed to understand the later work]

Only summarize information explicitly present above. Do not infer or recreate later messages."#;

fn update_summarization_prompt() -> String {
    format!("The messages above are NEW conversation messages to incorporate into the existing summary provided in <previous-summary> tags.\n\n{UPDATE_SUMMARIZATION_INSTRUCTIONS}")
}

/// An error text when a summary response must not be saved (errors and length stops).
pub fn get_summarization_failure(r: &AssistantMessage, label: &str) -> Option<String> {
    match r.stop_reason {
        StopReason::Error => Some(format!(
            "{label} failed: {}",
            r.error_message
                .as_deref()
                .filter(|e| !e.is_empty())
                .unwrap_or("Unknown error")
        )),
        StopReason::Length => Some(format!(
            "{label} failed: generation hit the token cap and the summary is incomplete"
        )),
        _ if content_text(&r.content, "\n").trim().is_empty() => {
            Some(format!("{label}：模型未返回摘要正文"))
        }
        _ => None,
    }
}

/// Model, auth and request settings for summary calls.
#[derive(Clone)]
pub struct SummarizationRequest {
    pub model: Model,
    pub api_key: Option<String>,
    pub headers: std::collections::HashMap<String, Option<String>>,
    pub thinking_level: Option<ThinkingLevel>,
    pub cancel: tokio_util::sync::CancellationToken,
    pub session_id: Option<String>,
    /// The session's stream function (so tests and routing apply); `None` → providers.
    pub stream_fn: Option<StreamFn>,
    pub retry: Option<RetryPolicy>,
}

impl SummarizationRequest {
    pub fn new(model: Model) -> Self {
        SummarizationRequest {
            model,
            api_key: None,
            headers: Default::default(),
            thinking_level: None,
            cancel: Default::default(),
            session_id: None,
            stream_fn: None,
            retry: None,
        }
    }

    fn options(&self) -> StreamOptions {
        StreamOptions {
            api_key: self.api_key.clone(),
            headers: self.headers.clone(),
            cancel: self.cancel.clone(),
            session_id: Some(
                self.session_id
                    .clone()
                    .unwrap_or_else(|| uuid::Uuid::now_v7().to_string()),
            ),
            // One-off summaries should not write the prompt cache.
            cache_retention: CacheRetention::None,
            reasoning: self
                .thinking_level
                .filter(|l| self.model.reasoning && *l != ThinkingLevel::Off),
            ..Default::default()
        }
    }
}

/// The single LLM call behind every summary, retried on transient errors.
pub async fn complete_summarization(
    req: &SummarizationRequest,
    context: &Context,
    callbacks: &RetryCallbacks<'_>,
) -> AssistantMessage {
    let options = req.options();
    retry_assistant_call(
        || {
            let stream = match &req.stream_fn {
                Some(f) => f(&req.model, context, &options),
                None => pi_ai::stream_simple(&req.model, context, &options),
            };
            stream.result()
        },
        req.retry.as_ref(),
        Some(&req.cancel),
        callbacks,
    )
    .await
}

/// A standalone request: summarization system prompt and one user message.
pub fn build_summarization_context(prompt_text: &str) -> Context {
    pi_ai::transcript::normalize_context(
        SUMMARIZATION_SYSTEM_PROMPT,
        &[],
        vec![pi_ai::Message::User(UserMessage {
            content: pi_ai::MessageContent::Blocks(vec![Content::text(prompt_text)]),
            timestamp: chrono::Utc::now().timestamp_millis(),
        })],
    )
}

fn check_response(r: &AssistantMessage, label: &str) -> Result<(), String> {
    if r.stop_reason == StopReason::Aborted {
        return Err("Compaction cancelled".into());
    }
    if let Some(f) = get_summarization_failure(r, label) {
        return Err(f);
    }
    if r.content.iter().any(|b| matches!(b, Content::ToolCall(_))) {
        return Err(format!("{label} attempted to call a tool"));
    }
    Ok(())
}

/// Generate (or update, with `previous_summary`) a conversation summary.
pub async fn generate_summary_with_usage(
    messages: &[AgentMessage],
    req: &SummarizationRequest,
    custom_instructions: Option<&str>,
    previous_summary: Option<&str>,
    callbacks: &RetryCallbacks<'_>,
) -> Result<(String, Usage), String> {
    let mut base = match previous_summary {
        Some(_) => update_summarization_prompt(),
        None => SUMMARIZATION_PROMPT.to_string(),
    };
    if let Some(ci) = custom_instructions {
        base = format!("{base}\n\nAdditional focus: {ci}");
    }
    let text = serialize_conversation(&convert_to_llm(messages));
    let mut prompt = format!("<conversation>\n{text}\n</conversation>\n\n");
    if let Some(p) = previous_summary {
        prompt.push_str(&format!("<previous-summary>\n{p}\n</previous-summary>\n\n"));
    }
    prompt.push_str(&base);
    let r = complete_summarization(req, &build_summarization_context(&prompt), callbacks).await;
    check_response(&r, "Summarization")?;
    Ok((content_text(&r.content, "\n"), r.usage))
}

async fn generate_turn_prefix_summary(
    messages: &[AgentMessage],
    req: &SummarizationRequest,
    custom_instructions: Option<&str>,
    callbacks: &RetryCallbacks<'_>,
) -> Result<(String, Usage), String> {
    let text = serialize_conversation(&convert_to_llm(messages));
    let mut prompt =
        format!("# Conversation\n{text}\n\n# Instructions\n{TURN_PREFIX_SUMMARIZATION_PROMPT}");
    if let Some(ci) = custom_instructions {
        prompt = format!("{prompt}\n\nAdditional focus: {ci}");
    }
    let r = complete_summarization(req, &build_summarization_context(&prompt), callbacks).await;
    check_response(&r, "Turn prefix summarization")?;
    Ok((content_text(&r.content, "\n"), r.usage))
}

/// Summarize a prepared compaction.
pub async fn compact(
    prep: &CompactionPreparation,
    req: &SummarizationRequest,
    custom_instructions: Option<&str>,
    callbacks: &RetryCallbacks<'_>,
) -> Result<CompactionResult, String> {
    let (mut summary, usage) = if prep.is_split_turn && !prep.turn_prefix_messages.is_empty() {
        let mut history = prep
            .previous_summary
            .clone()
            .unwrap_or_else(|| "No prior history.".into());
        let mut history_usage = None;
        if !prep.messages_to_summarize.is_empty() {
            let (t, u) = generate_summary_with_usage(
                &prep.messages_to_summarize,
                req,
                custom_instructions,
                prep.previous_summary.as_deref(),
                callbacks,
            )
            .await?;
            history = t;
            history_usage = Some(u);
        }
        let (prefix, prefix_usage) = generate_turn_prefix_summary(
            &prep.turn_prefix_messages,
            req,
            custom_instructions,
            callbacks,
        )
        .await?;
        let usage = match history_usage {
            Some(mut h) => {
                h.add(&prefix_usage)?;
                h
            }
            None => prefix_usage,
        };
        (
            format!("{history}\n\n---\n\n**Turn Context (split turn):**\n\n{prefix}"),
            usage,
        )
    } else {
        generate_summary_with_usage(
            &prep.messages_to_summarize,
            req,
            custom_instructions,
            prep.previous_summary.as_deref(),
            callbacks,
        )
        .await?
    };
    let (read_files, modified_files) = compute_file_lists(&prep.file_ops);
    summary.push_str(&format_file_operations(&read_files, &modified_files));
    if let Some(cp) = &prep.task_checkpoint {
        summary.push_str(&format_task_checkpoint(cp));
    }
    Ok(CompactionResult {
        summary,
        first_kept_entry_id: prep.first_kept_entry_id.clone(),
        tokens_before: prep.tokens_before,
        estimated_tokens_after: None,
        usage: Some(usage),
        details: serde_json::to_value(CompactionDetails {
            read_files,
            modified_files,
        })
        .ok(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session_manager::SessionManager;
    use pi_ai::AssistantMessage;

    fn assistant(text: &str, total: u64) -> AgentMessage {
        AgentMessage::Assistant(AssistantMessage {
            content: vec![Content::text(text)],
            usage: Usage {
                total_tokens: total,
                ..Default::default()
            },
            stop_reason: StopReason::Stop,
            ..Default::default()
        })
    }

    #[test]
    fn batch_23_empty_summary_is_a_failure() {
        for content in [vec![], vec![Content::text(" \n\t")]] {
            let r = AssistantMessage {
                content,
                stop_reason: StopReason::Stop,
                ..Default::default()
            };
            assert!(check_response(&r, "Summarization").is_err());
            assert!(check_response(&r, "Turn prefix summarization").is_err());
            assert!(get_summarization_failure(&r, "Branch summarization").is_some());
        }
    }

    #[test]
    fn estimates_and_thresholds() {
        assert_eq!(estimate_tokens(&AgentMessage::user("abcde")), 2);
        let msgs = vec![
            AgentMessage::user("x"),
            assistant("y", 1000),
            AgentMessage::user("abcdefgh"),
        ];
        let e = estimate_context_tokens(&msgs);
        assert_eq!((e.tokens, e.last_usage_index), (1002, Some(1)));
        let s = DEFAULT_COMPACTION_SETTINGS;
        assert!(should_compact(200_000 - 16_000, 200_000, &s));
        assert!(!should_compact(100_000, 200_000, &s));
        assert!(!should_compact(100_000, 0, &s));
    }

    #[test]
    fn e01_trigger_percent_combines_safely_with_reserve_tokens() {
        assert_eq!(
            compaction_threshold_tokens(1_000_000, &DEFAULT_COMPACTION_SETTINGS),
            1_000_000 - 16_384
        );
        let p90 = CompactionSettings {
            trigger_percent: Some(0.9),
            ..DEFAULT_COMPACTION_SETTINGS
        };
        assert_eq!(compaction_threshold_tokens(1_000_000, &p90), 900_000);
        assert!(!should_compact(900_000, 1_000_000, &p90));
        assert!(should_compact(900_001, 1_000_000, &p90));

        let p80 = CompactionSettings {
            trigger_percent: Some(0.8),
            ..DEFAULT_COMPACTION_SETTINGS
        };
        assert_eq!(compaction_threshold_tokens(272_000, &p80), 217_600);
        assert!(!should_compact(217_600, 272_000, &p80));
        assert!(should_compact(217_601, 272_000, &p80));

        assert_eq!(compaction_threshold_tokens(32_000, &p90), 15_616);
        assert!(!should_compact(15_616, 32_000, &p90));
        assert!(should_compact(15_617, 32_000, &p90));

        for bad in [0.0, -0.5, 1.0, 1.5, f64::NAN, f64::INFINITY] {
            let s = CompactionSettings {
                trigger_percent: Some(bad),
                ..DEFAULT_COMPACTION_SETTINGS
            };
            assert_eq!(compaction_threshold_tokens(200_000, &s), 200_000 - 16_384);
        }
        let off = CompactionSettings {
            enabled: false,
            ..p90
        };
        assert!(!should_compact(999_999, 1_000_000, &off));
        assert!(!should_compact(100, 0, &p90));
    }

    #[test]
    fn prepares_cut_keeping_recent_turns() {
        let mut sm = SessionManager::in_memory("/tmp", Default::default());
        let big = "w".repeat(4000); // ~1000 tokens each
        let mut ids = vec![];
        for i in 0..6 {
            ids.push(
                sm.append_message(AgentMessage::user(format!("q{i} {big}")))
                    .unwrap(),
            );
            sm.append_message(assistant(&format!("a{i} {big}"), 0))
                .unwrap();
        }
        let settings = CompactionSettings {
            keep_recent_tokens: 2500,
            ..DEFAULT_COMPACTION_SETTINGS
        };
        let path: Vec<SessionEntry> = sm.branch(None).into_iter().cloned().collect();
        let p = prepare_compaction(&path, settings).unwrap();
        // ~2 turns kept (4 messages ≈ 4000 tokens ≥ 2500 at the second-to-last user message).
        assert_eq!(p.first_kept_entry_id, ids[4]);
        assert_eq!(p.messages_to_summarize.len(), 8);
        assert!(!p.is_split_turn);
        assert!(p.previous_summary.is_none());

        // After compaction the context is the summary plus the kept turns.
        sm.append_compaction(
            "S1",
            Some(&p.first_kept_entry_id),
            p.tokens_before,
            None,
            None,
            None,
        )
        .unwrap();
        let ctx = sm.build_session_context();
        assert_eq!(ctx.messages.len(), 5);
        assert!(matches!(
            ctx.messages[0],
            AgentMessage::CompactionSummary(_)
        ));
        // A compaction as the leaf has nothing to prepare.
        let path: Vec<SessionEntry> = sm.branch(None).into_iter().cloned().collect();
        assert!(prepare_compaction(&path, settings).is_none());
        // The next one updates the previous summary.
        sm.append_message(AgentMessage::user(format!("q6 {big}")))
            .unwrap();
        sm.append_message(assistant(&format!("a6 {big}"), 0))
            .unwrap();
        let path: Vec<SessionEntry> = sm.branch(None).into_iter().cloned().collect();
        let p2 = prepare_compaction(&path, settings).unwrap();
        assert_eq!(p2.previous_summary.as_deref(), Some("S1"));
    }

    #[test]
    fn split_turn_cut() {
        let mut sm = SessionManager::in_memory("/tmp", Default::default());
        let big = "w".repeat(4000);
        sm.append_message(AgentMessage::user("start")).unwrap();
        for i in 0..4 {
            sm.append_message(assistant(&format!("step{i} {big}"), 0))
                .unwrap();
        }
        let path: Vec<SessionEntry> = sm.branch(None).into_iter().cloned().collect();
        let p = prepare_compaction(
            &path,
            CompactionSettings {
                keep_recent_tokens: 1500,
                ..DEFAULT_COMPACTION_SETTINGS
            },
        )
        .unwrap();
        assert!(p.is_split_turn);
        assert!(p.messages_to_summarize.is_empty());
        assert_eq!(p.turn_prefix_messages.len(), 3); // user + 2 assistant steps
    }

    #[test]
    fn preserves_latest_branch_task_checkpoint_and_verification_section() {
        assert!(SUMMARIZATION_PROMPT.contains("## Verification Status"));
        assert!(UPDATE_SUMMARIZATION_INSTRUCTIONS.contains("## Verification Status"));

        let mut sm = SessionManager::in_memory("/tmp", Default::default());
        let big = "x".repeat(4000);
        sm.append_message(AgentMessage::user(format!("q1 {big}")))
            .unwrap();
        let cp1 = TaskCheckpoint {
            goal: "Preserve Q742".into(),
            constraints: vec!["Do not touch unrelated files".into()],
            done: vec!["Updated limits.rs".into()],
            todo: vec!["Run cargo test".into()],
            verify_commands: vec!["cargo test --workspace".into()],
            verification_status: Some("Unverified after last edit".into()),
        };
        sm.append_custom_entry(
            TASK_CHECKPOINT_CUSTOM_TYPE,
            Some(serde_json::to_value(&cp1).unwrap()),
        )
        .unwrap();
        sm.append_message(assistant(&format!("a1 {big}"), 0))
            .unwrap();
        sm.append_message(AgentMessage::user(format!("q2 {big}")))
            .unwrap();
        sm.append_message(assistant(&format!("a2 {big}"), 0))
            .unwrap();
        let path: Vec<SessionEntry> = sm.branch(None).into_iter().cloned().collect();
        let p = prepare_compaction(
            &path,
            CompactionSettings {
                keep_recent_tokens: 1500,
                ..DEFAULT_COMPACTION_SETTINGS
            },
        )
        .unwrap();
        assert_eq!(p.task_checkpoint, Some(cp1.clone()));
        let formatted = format_task_checkpoint(&cp1);
        assert!(formatted.contains("Preserve Q742"));
        assert!(formatted.contains("Unverified after last edit"));
    }
}
