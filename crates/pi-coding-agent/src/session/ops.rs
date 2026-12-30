//! Session operations used by the RPC and interactive modes: queueing, model and thinking
//! cycling, user bash commands, statistics and session queries (ports of the matching
//! `AgentSession` methods).

use super::{AgentSession, Ordering};
use crate::bash_executor::{execute_bash, BashResult};
use crate::compaction::{calculate_context_tokens, estimate_projected_context_tokens};
use crate::frontmatter::strip_frontmatter;
use crate::session_manager::EntryKind;
use pi_agent::types::{AgentMessage, BashExecutionMessage, QueueMode};
use pi_ai::{content_text, Content, ImageContent, Model, StopReason, ThinkingLevel};
use serde::Serialize;

/// How a prompt sent during a run is queued.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamingBehavior {
    Steer,
    FollowUp,
}

/// What happened to an accepted prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum PromptDisposition {
    Handled,
    Queued,
    Started,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TokenTotals {
    pub input: u64,
    pub output: u64,
    pub cache_read: u64,
    pub cache_write: u64,
    pub total: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ContextUsage {
    pub tokens: Option<u64>,
    pub context_window: u64,
    pub percent: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionStats {
    pub session_file: Option<String>,
    pub session_id: String,
    pub user_messages: u64,
    pub assistant_messages: u64,
    pub tool_calls: u64,
    pub tool_results: u64,
    pub total_messages: u64,
    pub tokens: TokenTotals,
    pub cost: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_usage: Option<ContextUsage>,
}

pub(super) fn user_message(text: &str, images: Vec<ImageContent>) -> AgentMessage {
    let mut blocks = vec![Content::text(text)];
    blocks.extend(images.into_iter().map(Content::Image));
    AgentMessage::User(pi_ai::UserMessage {
        content: pi_ai::MessageContent::Blocks(blocks),
        timestamp: chrono::Utc::now().timestamp_millis(),
    })
}

fn queue_mode_str(m: QueueMode) -> &'static str {
    match m {
        QueueMode::All => "all",
        QueueMode::OneAtATime => "one-at-a-time",
    }
}

impl AgentSession {
    /// `/skill:name args` → the skill's body in a `<skill>` block, then the args.
    pub(super) fn expand_skill_command(&self, text: &str) -> String {
        let Some(rest) = text.strip_prefix("/skill:") else {
            return text.to_string();
        };
        let (name, args) = match rest.find(' ') {
            Some(i) => (&rest[..i], rest[i + 1..].trim()),
            None => (rest, ""),
        };
        let Some(skill) = self.skills.iter().find(|s| s.name == name) else {
            return text.to_string();
        };
        match std::fs::read_to_string(&skill.file_path) {
            Ok(content) => {
                let body = strip_frontmatter(&content);
                let block = format!(
                    "<skill name=\"{}\" location=\"{}\">\nReferences are relative to {}.\n\n{}\n</skill>",
                    skill.name,
                    skill.file_path.display(),
                    skill.base_dir.display(),
                    body.trim()
                );
                if args.is_empty() {
                    block
                } else {
                    format!("{block}\n\n{args}")
                }
            }
            Err(e) => {
                eprintln!("Warning: skill {}: {e}", skill.name);
                text.to_string()
            }
        }
    }

    pub(super) fn queue_prompt(
        &self,
        text: &str,
        images: Vec<ImageContent>,
        behavior: Option<StreamingBehavior>,
        on_disposition: impl FnOnce(PromptDisposition),
    ) -> Result<(), String> {
        match behavior {
            None => Err("Agent is already processing. Specify streamingBehavior ('steer' or 'followUp') to queue the message.".into()),
            Some(StreamingBehavior::Steer) => {
                self.agent.steer(crate::session_manager::validate_input(user_message(text,images),None)?);
                on_disposition(PromptDisposition::Queued);
                Ok(())
            }
            Some(StreamingBehavior::FollowUp) => {
                self.agent.follow_up(crate::session_manager::validate_input(user_message(text,images),None)?);
                on_disposition(PromptDisposition::Queued);
                Ok(())
            }
        }
    }

    /// Queue a message that interrupts the current run after the running tools finish.
    pub fn steer(
        &self,
        text: &str,
        images: Vec<ImageContent>,
    ) -> Result<PromptDisposition, String> {
        let msg = user_message(&self.expand_skill_command(text), images);
        self.agent
            .steer(crate::session_manager::validate_input(msg, None)?);
        Ok(PromptDisposition::Queued)
    }

    /// Queue a message for when the agent would otherwise stop.
    pub fn follow_up(
        &self,
        text: &str,
        images: Vec<ImageContent>,
    ) -> Result<PromptDisposition, String> {
        let msg = user_message(&self.expand_skill_command(text), images);
        self.agent
            .follow_up(crate::session_manager::validate_input(msg, None)?);
        Ok(PromptDisposition::Queued)
    }

    /// Drop queued messages and return their texts (steering, follow-up).
    pub fn clear_queue(&self) -> (Vec<String>, Vec<String>) {
        let (steer, follow) = self.agent.take_all_queued();
        let text = |m: &AgentMessage| match m {
            AgentMessage::User(u) => u.content.text(),
            _ => String::new(),
        };
        (
            steer.iter().map(text).collect(),
            follow.iter().map(text).collect(),
        )
    }

    pub fn pending_message_count(&self) -> usize {
        let (s, f) = self.agent.queued_messages();
        s.len() + f.len()
    }

    pub fn is_streaming(&self) -> bool {
        self.agent.is_streaming()
    }

    pub fn is_compacting(&self) -> bool {
        self.run.compacting.load(Ordering::SeqCst)
    }

    pub fn thinking_level(&self) -> ThinkingLevel {
        self.agent.thinking_level()
    }

    pub fn steering_mode(&self) -> &'static str {
        queue_mode_str(self.agent.steering_mode())
    }

    pub fn follow_up_mode(&self) -> &'static str {
        queue_mode_str(self.agent.follow_up_mode())
    }

    pub fn set_steering_mode(&self, mode: &str) {
        self.agent.set_steering_mode(if mode == "all" {
            QueueMode::All
        } else {
            QueueMode::OneAtATime
        });
    }

    pub fn set_follow_up_mode(&self, mode: &str) {
        self.agent.set_follow_up_mode(if mode == "all" {
            QueueMode::All
        } else {
            QueueMode::OneAtATime
        });
    }

    pub fn auto_compaction_enabled(&self) -> bool {
        self.compaction_settings().enabled
    }

    pub fn set_auto_compaction_enabled(&self, enabled: bool) {
        *self.run.auto_compaction.lock().unwrap() = Some(enabled);
    }

    pub fn auto_retry_enabled(&self) -> bool {
        self.retry_policy().enabled
    }

    pub fn set_auto_retry_enabled(&self, enabled: bool) {
        *self.run.auto_retry.lock().unwrap() = Some(enabled);
    }

    /// Models with configured auth, in registry order.
    pub fn available_models(&self) -> Vec<Model> {
        let mut models = self.registry.available();
        if let Some(active) = self.model().filter(|m| m.provider == "faux") {
            if !models
                .iter()
                .any(|m| m.provider == active.provider && m.id == active.id)
            {
                models.push(active);
            }
        }
        models
    }

    /// Switch to the next available model (wrapping). `None` with fewer than two models.
    pub fn cycle_model(&self) -> Result<Option<(Model, ThinkingLevel)>, String> {
        if self.run_busy() {
            return Err("运行期间不能切换模型".into());
        }
        let models = self.available_models();
        if models.len() < 2 {
            return Ok(None);
        }
        let cur = self.model();
        let idx = cur
            .as_ref()
            .and_then(|c| {
                models
                    .iter()
                    .position(|m| m.provider == c.provider && m.id == c.id)
            })
            .map(|i| (i + 1) % models.len())
            .unwrap_or(0);
        let next = models[idx].clone();
        self.set_model(next.clone())?;
        Ok(Some((next, self.thinking_level())))
    }

    /// Thinking levels the current model supports.
    pub fn available_thinking_levels(&self) -> Vec<ThinkingLevel> {
        match self.model() {
            Some(m) => m.supported_thinking_levels(),
            None => vec![ThinkingLevel::Off],
        }
    }

    /// Next supported thinking level. `None` when the model has no reasoning.
    pub fn cycle_thinking_level(&self) -> Result<Option<ThinkingLevel>, String> {
        let levels = self.available_thinking_levels();
        if levels.len() < 2 {
            return Ok(None);
        }
        let cur = self.thinking_level();
        let idx = levels
            .iter()
            .position(|l| *l == cur)
            .map(|i| (i + 1) % levels.len())
            .unwrap_or(0);
        self.set_thinking_level(levels[idx]).map(Some)
    }

    // --- user bash -----------------------------------------------------------------

    /// Run a user shell command and record it in the conversation (`executeBash`).
    /// `on_chunk` receives output deltas.
    pub async fn execute_bash(
        &self,
        command: &str,
        exclude_from_context: bool,
        on_chunk: impl FnMut(&str),
    ) -> Result<BashResult, String> {
        let cancel = self.run.shutdown.child_token();
        if cancel.is_cancelled() {
            return Err("Aborted".into());
        }
        self.run.bash_cancels.lock().unwrap().push(cancel.clone());
        let cwd = std::path::PathBuf::from(self.session_manager.lock().unwrap().cwd());
        let shell = self.settings.read().shell_path();
        let prefix = self.settings.read().shell_command_prefix();
        let r = execute_bash(
            command,
            &cwd,
            shell.as_deref(),
            prefix.as_deref(),
            &cancel,
            on_chunk,
        )
        .await;
        cancel.cancel();
        self.run
            .bash_cancels
            .lock()
            .unwrap()
            .retain(|c| !c.is_cancelled());
        let result = r.map_err(|e| e.to_string())?;
        self.record_bash_result(command, &result, exclude_from_context);
        self.check_saved().await?;
        Ok(result)
    }

    /// Add a bash result to the conversation; deferred while the agent streams so it cannot
    /// land between a tool call and its result.
    pub fn record_bash_result(&self, command: &str, r: &BashResult, exclude_from_context: bool) {
        let msg = BashExecutionMessage {
            command: command.to_string(),
            output: r.output.clone(),
            exit_code: r.exit_code,
            cancelled: r.cancelled,
            truncated: r.truncated,
            full_output_path: r.full_output_path.clone(),
            full_output_error: r.full_output_error.clone(),
            timestamp: chrono::Utc::now().timestamp_millis(),
            exclude_from_context: exclude_from_context.then_some(true),
        };
        // 与运行收尾的 take 在同一锁下判断，避免已冲刷后才写入待发队列。
        let mut pending = self.run.pending_bash.lock().unwrap();
        if self.agent.is_streaming() {
            pending.push(msg);
        } else {
            drop(pending);
            self.append_bash(msg);
        }
    }

    fn append_bash(&self, msg: BashExecutionMessage) {
        self.session_manager
            .lock()
            .unwrap()
            .record_message(AgentMessage::BashExecution(msg));
        if self.save_status().is_ok() {
            self.refresh_context();
        }
    }

    pub(super) fn flush_pending_bash(&self) {
        let pending: Vec<_> = std::mem::take(&mut *self.run.pending_bash.lock().unwrap());
        for m in pending {
            self.append_bash(m);
        }
    }

    pub fn abort_bash(&self) {
        for c in self.run.bash_cancels.lock().unwrap().iter() {
            c.cancel();
        }
    }

    // --- queries -------------------------------------------------------------------

    pub fn session_id(&self) -> String {
        self.session_manager
            .lock()
            .unwrap()
            .session_id()
            .to_string()
    }

    pub fn session_file(&self) -> Option<String> {
        self.session_manager
            .lock()
            .unwrap()
            .session_file()
            .map(|p| p.to_string_lossy().into_owned())
    }

    pub fn session_name(&self) -> Option<String> {
        self.session_manager.lock().unwrap().session_name()
    }

    pub async fn set_session_name(&self, name: &str) -> Result<(), String> {
        let name = name.to_owned();
        self.edit_session(move |sm| sm.append_session_info(&name).map(|_| ()))
            .await
    }

    /// Text of the last assistant reply that ended normally or has text.
    pub fn last_assistant_text(&self) -> Option<String> {
        self.agent.messages().iter().rev().find_map(|m| match m {
            AgentMessage::Assistant(a)
                if a.stop_reason == StopReason::Stop
                    || a.content
                        .iter()
                        .any(|c| matches!(c, Content::Text(t) if !t.text.trim().is_empty())) =>
            {
                let t = content_text(&a.content, "");
                let t = t.trim();
                Some((!t.is_empty()).then(|| t.to_string()))
            }
            _ => None,
        })?
    }

    /// User messages that a fork can start from: `(entry id, text)`.
    pub fn user_messages_for_forking(&self) -> Vec<(String, String)> {
        self.session_manager
            .lock()
            .unwrap()
            .entries()
            .iter()
            .filter_map(|e| match e.message() {
                Some(AgentMessage::User(u)) => {
                    let t = u.content.text();
                    (!t.is_empty()).then(|| (e.id.clone(), t))
                }
                _ => None,
            })
            .collect()
    }

    /// Context size against the window; tokens unknown right after a compaction.
    pub fn context_usage(&self) -> Option<ContextUsage> {
        let window = self.model()?.context_window;
        if window == 0 {
            return None;
        }
        let sm = self.session_manager.lock().unwrap();
        let projection = sm.build_session_projection();
        let branch: Vec<_> = sm.branch(None).into_iter().cloned().collect();
        drop(sm);
        if let Some(ci) = branch
            .iter()
            .rposition(|e| matches!(e.kind, EntryKind::Compaction { .. }))
        {
            let has_usage = branch[ci + 1..].iter().any(|e| {
                projection.entries.iter().any(|p| {
                    p.source.id == e.id
                        && p.messages.iter().any(|m| {
                            matches!(m, AgentMessage::Assistant(a)
                            if a.stop_reason != StopReason::Aborted
                                && a.stop_reason != StopReason::Error
                                && calculate_context_tokens(&a.usage) > 0)
                        })
                })
            });
            if !has_usage {
                return Some(ContextUsage {
                    tokens: None,
                    context_window: window,
                    percent: None,
                });
            }
        }
        let est = estimate_projected_context_tokens(&projection, &branch);
        Some(ContextUsage {
            tokens: Some(est.tokens),
            context_window: window,
            percent: Some(est.tokens as f64 / window as f64 * 100.0),
        })
    }

    /// Message counts and billed usage over all entries (compacted history included).
    pub fn session_stats(&self) -> Result<SessionStats, String> {
        let mut st = SessionStats {
            session_file: self.session_file(),
            session_id: self.session_id(),
            user_messages: 0,
            assistant_messages: 0,
            tool_calls: 0,
            tool_results: 0,
            total_messages: 0,
            tokens: TokenTotals::default(),
            cost: 0.0,
            context_usage: None,
        };
        let mut totals = crate::session_metrics::Report::default();
        {
            let sm = self.session_manager.lock().unwrap();
            for e in sm.entries() {
                match &e.kind {
                    EntryKind::Usage { usage, .. } => totals.add_usage(usage)?,
                    EntryKind::BranchSummary { usage: Some(u), .. }
                    | EntryKind::Compaction { usage: Some(u), .. } => totals.add_usage(u)?,
                    EntryKind::Message { message } => {
                        st.total_messages += 1;
                        match message {
                            AgentMessage::User(_) => st.user_messages += 1,
                            AgentMessage::ToolResult(_) => st.tool_results += 1,
                            AgentMessage::Assistant(a) => {
                                st.assistant_messages += 1;
                                st.tool_calls +=
                                    a.content
                                        .iter()
                                        .filter(|c| matches!(c, Content::ToolCall(_)))
                                        .count() as u64;
                                totals.add_usage(&a.usage)?;
                            }
                            _ => {}
                        }
                    }
                    _ => {}
                }
            }
        }
        st.tokens = TokenTotals {
            input: totals.input,
            output: totals.output,
            cache_read: totals.cache_read,
            cache_write: totals.cache_write,
            // 与离线报告共用 add_usage，每次累加时已检查四项之和。
            total: totals.input + totals.cache_read + totals.cache_write + totals.output,
        };
        st.cost = totals.cost_usd;
        st.context_usage = self.context_usage();
        Ok(st)
    }
}
