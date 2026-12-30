//! Session tree navigation (`/tree`): move the leaf to another entry, optionally
//! summarizing the branch that is left behind (port of `AgentSession.navigateTree`).

use super::{AgentSession, Ordering};
use crate::compaction::{
    collect_entries_for_branch_summary, generate_branch_summary, BranchSummaryOptions,
};
use crate::session_manager::{EntryKind, SessionEntry};
use pi_agent::types::AgentMessage;
use pi_ai::CancellationToken;
use serde_json::json;

/// Options for [`AgentSession::navigate_tree`].
#[derive(Debug, Clone, Default)]
pub struct NavigateTreeOptions {
    /// Summarize the abandoned branch into a branch_summary entry.
    pub summarize: bool,
    pub custom_instructions: Option<String>,
    pub replace_instructions: bool,
    /// Label for the summary entry (or the target when not summarizing).
    pub label: Option<String>,
}

/// Outcome of a navigation.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct NavigateTreeResult {
    /// Text for the editor when a user (or custom) message was selected.
    pub editor_text: Option<String>,
    pub cancelled: bool,
    pub aborted: bool,
    /// Id of the branch summary entry that was created.
    pub summary_entry_id: Option<String>,
}

/// Where the leaf goes when `entry` is selected: a user or custom message moves the leaf to
/// its parent and puts its text back into the editor (`resolveTreeNavigationTarget`).
pub fn resolve_tree_navigation_target(entry: &SessionEntry) -> (Option<String>, Option<String>) {
    match &entry.kind {
        EntryKind::Message {
            message: AgentMessage::User(u),
            ..
        } => (entry.parent_id.clone(), Some(u.content.text())),
        EntryKind::CustomMessage { content, .. } => (entry.parent_id.clone(), Some(content.text())),
        _ => (Some(entry.id.clone()), None),
    }
}

impl AgentSession {
    /// Move to `target_id` in the session tree.
    pub async fn navigate_tree(
        &self,
        target_id: &str,
        opts: NavigateTreeOptions,
    ) -> Result<NavigateTreeResult, String> {
        self.check_saved()?;
        if self.agent.is_streaming() {
            return Err(
                "Wait for the current response to finish before navigating the session tree."
                    .into(),
            );
        }
        if self.run.compacting.load(Ordering::SeqCst) {
            return Err("Wait for the current compaction or tree navigation to finish before navigating the session tree.".into());
        }

        // 1. Resolve the new leaf and what was on the old branch.
        let (old_leaf, new_leaf, editor_text, entries) = {
            let sm = self.session_manager.lock().unwrap();
            let old_leaf = sm.leaf_id().map(String::from);
            let target = sm
                .entry(target_id)
                .ok_or_else(|| format!("Entry {target_id} not found"))?;
            let (new_leaf, editor_text) = resolve_tree_navigation_target(target);
            // Selecting the leaf itself (and keeping it) changes nothing.
            if old_leaf.as_deref() == Some(target_id) && new_leaf.as_deref() == Some(target_id) {
                return Ok(NavigateTreeResult::default());
            }
            let (entries, _common) =
                collect_entries_for_branch_summary(&sm, old_leaf.as_deref(), new_leaf.as_deref());
            (old_leaf, new_leaf, editor_text, entries)
        };

        // 2. Summarize the abandoned branch when asked.
        let mut summary: Option<(String, serde_json::Value, Option<pi_ai::Usage>)> = None;
        if opts.summarize && !entries.is_empty() {
            let model = self.model().ok_or("No model available for summarization")?;
            let cancel = CancellationToken::new();
            *self.run.compaction_cancel.lock().unwrap() = Some(cancel.clone());
            self.run.compacting.store(true, Ordering::SeqCst);
            let r = async {
                let req = self.summarization_request(&model, cancel.clone()).await?;
                let reserve = self.settings.read().branch_summary_reserve_tokens();
                let bopts = BranchSummaryOptions {
                    custom_instructions: opts.custom_instructions.as_deref(),
                    replace_instructions: opts.replace_instructions,
                    reserve_tokens: reserve,
                };
                Ok::<_, String>(
                    generate_branch_summary(
                        &entries,
                        &req,
                        &bopts,
                        &self.summarization_callbacks(),
                    )
                    .await,
                )
            }
            .await;
            *self.run.compaction_cancel.lock().unwrap() = None;
            self.run.compacting.store(false, Ordering::SeqCst);
            let r = r?;
            if r.aborted || cancel.is_cancelled() {
                return Ok(NavigateTreeResult {
                    cancelled: true,
                    aborted: true,
                    ..Default::default()
                });
            }
            if let Some(e) = r.error {
                return Err(e);
            }
            if let Some(text) = r.summary {
                let details =
                    json!({ "readFiles": r.read_files, "modifiedFiles": r.modified_files });
                summary = Some((text, details, r.usage));
            }
        }

        // 3. Move the leaf (and attach the summary at the new position).
        let summary_entry_id = {
            let mut sm = self.session_manager.lock().unwrap();
            if sm.leaf_id() != old_leaf.as_deref() {
                return Err("导航期间会话分支已变化，请重试".into());
            }
            if let Some((text, details, usage)) = summary {
                let id = sm.branch_with_summary(
                    new_leaf.as_deref(),
                    &text,
                    Some(details),
                    Some(false),
                    usage,
                )?;
                if let Some(l) = &opts.label {
                    if let Err(e) = sm.append_label_change(&id, Some(l)) {
                        drop(sm);
                        self.refresh_context();
                        return Err(format!("分支摘要已保存，但标签保存失败：{e}"));
                    }
                }
                Some(id)
            } else {
                match &new_leaf {
                    None => sm.reset_leaf(),
                    Some(id) => sm.branch_from(id)?,
                }
                if let Some(l) = &opts.label {
                    if let Err(e) = sm.append_label_change(target_id, Some(l)) {
                        match old_leaf {
                            Some(id) => sm.branch_from(&id)?,
                            None => sm.reset_leaf(),
                        }
                        return Err(e);
                    }
                }
                None
            }
        };

        // 4. The agent now sees the selected branch.
        self.refresh_context();
        Ok(NavigateTreeResult {
            editor_text,
            cancelled: false,
            aborted: false,
            summary_entry_id,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::extensions::{tests::session_with, ExtensionRunner};

    #[tokio::test]
    async fn batch_12_failed_label_rolls_back_navigation() {
        use crate::session_manager::SessionManager;
        let (s, _, dir) = session_with(ExtensionRunner::empty(), vec![]);
        let mut sm = SessionManager::create(".", Some(dir.path()), Default::default()).unwrap();
        let first = sm.append_message(AgentMessage::user("first")).unwrap();
        let last = sm.append_message(AgentMessage::user("last")).unwrap();
        std::fs::remove_file(sm.session_file().unwrap()).unwrap();
        *s.session_manager.lock().unwrap() = sm;
        s.refresh_context();
        let before = s.messages();
        let opts = NavigateTreeOptions {
            label: Some("mark".into()),
            ..Default::default()
        };
        assert!(s.navigate_tree(&first, opts).await.is_err());
        assert_eq!(s.messages(), before);
        assert_eq!(
            s.session_manager.lock().unwrap().leaf_id(),
            Some(last.as_str())
        );
    }

    #[tokio::test]
    async fn navigate_moves_leaf_and_restores_editor_text() {
        let (s, _, _dir) = session_with(ExtensionRunner::empty(), vec![]);
        s.prompt("first", vec![]).await.unwrap();
        s.prompt("second", vec![]).await.unwrap();
        let (first_user, second_user) = {
            let sm = s.session_manager.lock().unwrap();
            let users: Vec<String> = sm
                .entries()
                .iter()
                .filter(|e| matches!(e.message(), Some(AgentMessage::User(_))))
                .map(|e| e.id.clone())
                .collect();
            (users[0].clone(), users[1].clone())
        };
        let r = s
            .navigate_tree(&second_user, NavigateTreeOptions::default())
            .await
            .unwrap();
        assert_eq!(r.editor_text.as_deref(), Some("second"));
        // Context ends with the first exchange now.
        let msgs = s.conversation_messages();
        assert_eq!(msgs.len(), 2);

        // Summarize when going back to the root.
        let r = s
            .navigate_tree(
                &first_user,
                NavigateTreeOptions {
                    summarize: true,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(r.editor_text.as_deref(), Some("first"));
        assert!(r.summary_entry_id.is_some());
        let msgs = s.conversation_messages();
        assert!(matches!(msgs.last(), Some(AgentMessage::BranchSummary(_))));
    }
}
