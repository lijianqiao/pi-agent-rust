//! App message kinds → LLM messages (port of `core/messages.ts`).
//!
//! The agent transcript holds more than the four LLM message kinds: `!cmd` runs, extension
//! messages and summaries. Before every request the loop calls `convert_to_llm`; here each app
//! kind becomes a plain user message the model can read.

use async_trait::async_trait;
use pi_agent::types::{AgentHooks, AgentMessage, BashExecutionMessage};
use pi_ai::{Content, Message, MessageContent, UserMessage};

pub const COMPACTION_SUMMARY_PREFIX: &str =
    "The conversation history before this point was compacted into the following summary:\n\n<summary>\n";
pub const COMPACTION_SUMMARY_SUFFIX: &str = "\n</summary>";
pub const BRANCH_SUMMARY_PREFIX: &str =
    "The following is a summary of a branch that this conversation came back from:\n\n<summary>\n";
pub const BRANCH_SUMMARY_SUFFIX: &str = "</summary>";

/// Text the model sees for a `!command` run by the user.
pub fn bash_execution_to_text(msg: &BashExecutionMessage) -> String {
    let mut text = format!("Ran `{}`\n", msg.command);
    if msg.output.is_empty() {
        text.push_str("(no output)");
    } else {
        text.push_str(&format!("```\n{}\n```", msg.output));
    }
    if msg.cancelled {
        text.push_str("\n\n(command cancelled)");
    } else if let Some(code) = msg.exit_code {
        if code != 0 {
            text.push_str(&format!("\n\nCommand exited with code {code}"));
        }
    }
    if msg.truncated {
        let note = if let Some(p) = &msg.full_output_path {
            format!("Output truncated. Full output: {p}")
        } else if let Some(e) = &msg.full_output_error {
            format!("Output truncated. Could not save the full output: {e}")
        } else {
            "Output truncated".to_string()
        };
        text.push_str(&format!("\n\n[{note}]"));
    }
    text
}

fn user_text(text: String, timestamp: i64) -> Message {
    Message::User(UserMessage {
        content: MessageContent::Blocks(vec![Content::text(text)]),
        timestamp,
    })
}

/// Convert the transcript to the messages sent to the model.
pub fn convert_to_llm(messages: &[AgentMessage]) -> Vec<Message> {
    let mut out = Vec::with_capacity(messages.len());
    for m in messages {
        match m {
            AgentMessage::BashExecution(b) => {
                // `!!cmd` runs stay out of the model's context.
                if b.exclude_from_context == Some(true) {
                    continue;
                }
                out.push(user_text(bash_execution_to_text(b), b.timestamp));
            }
            AgentMessage::Custom(c) => {
                let content = match &c.content {
                    MessageContent::Text(s) => MessageContent::Blocks(vec![Content::text(s)]),
                    blocks => blocks.clone(),
                };
                out.push(Message::User(UserMessage {
                    content,
                    timestamp: c.timestamp,
                }));
            }
            AgentMessage::BranchSummary(s) => out.push(user_text(
                format!(
                    "{BRANCH_SUMMARY_PREFIX}{}{BRANCH_SUMMARY_SUFFIX}",
                    s.summary
                ),
                s.timestamp,
            )),
            AgentMessage::CompactionSummary(s) => out.push(user_text(
                format!(
                    "{COMPACTION_SUMMARY_PREFIX}{}{COMPACTION_SUMMARY_SUFFIX}",
                    s.summary
                ),
                s.timestamp,
            )),
            other => {
                if let Some(llm) = other.as_llm() {
                    out.push(llm);
                }
            }
        }
    }
    out
}

/// Hooks of the coding agent: app messages are converted with [`convert_to_llm`].
pub struct CodingHooks {
    pub block_images: bool,
    pub extensions: std::sync::Arc<crate::extensions::ExtensionRunner>,
    pub(crate) compactor: Option<std::sync::Arc<crate::session::AutoCompactor>>,
    pub(crate) settings: Option<std::sync::Arc<crate::settings::SharedSettings>>,
    pub(crate) verification:
        Option<std::sync::Arc<crate::verification_tracker::VerificationTracker>>,
    pub(crate) batch_diagnostics:
        Option<std::sync::Arc<crate::verification_tracker::BatchDiagnosticsRunner>>,
    pub(crate) telemetry: Option<std::sync::Arc<crate::telemetry::CacheTelemetry>>,
    pub(crate) stall: Option<std::sync::Arc<crate::telemetry::StallTracker>>,
}

#[async_trait]
impl AgentHooks for CodingHooks {
    async fn convert_to_llm(&self, messages: &[AgentMessage]) -> Vec<Message> {
        let mut out = convert_to_llm(messages);
        if self.block_images {
            for m in &mut out {
                let blocks = match m {
                    Message::User(u) => match &mut u.content {
                        MessageContent::Blocks(b) => b,
                        _ => continue,
                    },
                    Message::ToolResult(t) => &mut t.content,
                    _ => continue,
                };
                for b in blocks {
                    if matches!(b, Content::Image(_)) {
                        *b = Content::text("[Image omitted]");
                    }
                }
            }
        }
        out
    }

    async fn transform_context(
        &self,
        messages: Vec<AgentMessage>,
        _: &pi_ai::CancellationToken,
    ) -> Vec<AgentMessage> {
        self.extensions.emit_context(messages).await
    }

    async fn prepare_next_turn(
        &self,
        turn: &pi_agent::AgentTurnContext<'_>,
    ) -> Option<pi_agent::TurnUpdate> {
        // 压缩与批次诊断的提前返回解耦：即使无需压缩，也会检查并附带批次诊断结果。
        let compacted = match &self.compactor {
            Some(compactor) => compactor.compact_before_next_turn().await,
            None => None,
        };
        let cancel = self
            .compactor
            .as_ref()
            .and_then(|c| c.cancel_token())
            .unwrap_or_default();
        let diag_message = match &self.batch_diagnostics {
            Some(diag) => diag.take_pending_or_run(&cancel).await,
            None => None,
        };
        if compacted.is_none() && diag_message.is_none() {
            return None;
        }
        Some(pi_agent::TurnUpdate {
            context: compacted.map(|messages| pi_agent::AgentContext {
                messages,
                tools: turn.context.tools.clone(),
            }),
            messages: diag_message.map(|m| vec![m]),
            ..Default::default()
        })
    }

    async fn before_tool_call(
        &self,
        ctx: &pi_agent::BeforeToolCallContext<'_>,
        _: &pi_ai::CancellationToken,
    ) -> Option<pi_agent::BeforeToolCallResult> {
        self.extensions
            .emit_tool_call(&ctx.tool_call.id, &ctx.tool_call.name, ctx.args)
            .await
    }

    async fn prepare_request(
        &self,
        request: &pi_agent::PrepareRequestContext<'_>,
        _: &pi_ai::CancellationToken,
    ) -> Option<pi_agent::RequestUpdate> {
        if let Some(telemetry) = &self.telemetry {
            telemetry.before_request(request.context, request.model, request.thinking_level);
        }
        None
    }

    async fn finish_turn(
        &self,
        turn: &pi_agent::AgentTurnContext<'_>,
        cancel: &pi_ai::CancellationToken,
    ) -> Option<pi_agent::TurnDecision> {
        if let Some(telemetry) = &self.telemetry {
            telemetry.after_response(turn.message);
        }
        // 交付前兜底：模型未再发工具调用准备停止时，若有未覆盖修改代数的项目批次诊断则先核验；
        // 通过时不浪费额外模型轮次，失败时请求再跑一轮把错误交给模型修复。
        if turn.message.stop_reason == pi_ai::StopReason::Stop && turn.tool_results.is_empty() {
            if let Some(diag) = &self.batch_diagnostics {
                if let Some(outcome) = diag.run_once(cancel).await {
                    if !outcome.passed {
                        diag.stash_message(outcome.to_agent_message());
                        return Some(pi_agent::TurnDecision::Continue);
                    }
                }
            }
        }
        None
    }

    async fn after_tool_call(
        &self,
        ctx: &pi_agent::AfterToolCallContext<'_>,
        _: &pi_ai::CancellationToken,
    ) -> anyhow::Result<Option<pi_agent::AfterToolCallResult>> {
        let ext_override = self
            .extensions
            .emit_tool_result(
                &ctx.tool_call.id,
                &ctx.tool_call.name,
                ctx.args,
                ctx.result,
                ctx.is_error,
            )
            .await;

        let effective_content = ext_override
            .as_ref()
            .and_then(|o| o.content.as_deref())
            .unwrap_or(&ctx.result.content);
        let effective_details = ext_override
            .as_ref()
            .and_then(|o| o.details.as_ref())
            .unwrap_or(&ctx.result.details);
        let effective_is_error = ext_override
            .as_ref()
            .and_then(|o| o.is_error)
            .unwrap_or(ctx.is_error);

        let outcome_text = effective_content
            .iter()
            .filter_map(Content::as_text)
            .collect::<Vec<_>>()
            .join("\n");

        let mut extra_notes: Vec<String> = Vec::new();

        if let Some(verification) = &self.verification {
            let name = ctx.tool_call.name.as_str();
            let applied = name == "apply_patch"
                && ctx.result.details["applied"]
                    .as_array()
                    .is_some_and(|a| !a.is_empty());
            if applied || (!ctx.is_error && matches!(name, "edit" | "write" | "apply_patch")) {
                verification.note_mutation();
            } else if ctx.tool_call.name == "bash" {
                let emit_warnings = self
                    .settings
                    .as_ref()
                    .is_some_and(|s| s.read().experimental_verification_tracker());
                let cmd = ctx
                    .args
                    .get("command")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or_default();
                if let Some(warn) = verification.observe_bash_result(
                    cmd,
                    &outcome_text,
                    effective_details,
                    effective_is_error,
                    emit_warnings,
                ) {
                    extra_notes.push(warn);
                }
            }
        }

        if let Some(stall) = &self.stall {
            if self
                .settings
                .as_ref()
                .is_some_and(|s| s.read().experimental_stall_hints())
            {
                let generation = self
                    .verification
                    .as_ref()
                    .map_or(0, |v| v.current_generation());
                if let Some(hint) = stall.observe(
                    &ctx.tool_call.name,
                    ctx.args,
                    &outcome_text,
                    effective_is_error,
                    generation,
                ) {
                    extra_notes.push(hint.to_string());
                }
            }
        }

        if extra_notes.is_empty() {
            return Ok(ext_override);
        }

        let mut new_content = effective_content.to_vec();
        let suffix = extra_notes.join("\n\n");
        if let Some(Content::Text(last_text)) = new_content
            .iter_mut()
            .rev()
            .find(|c| matches!(c, Content::Text(_)))
        {
            if !last_text.text.is_empty() {
                last_text.text.push_str("\n\n");
            }
            last_text.text.push_str(&suffix);
        } else {
            new_content.push(Content::text(suffix));
        }

        let mut merged = ext_override.unwrap_or_default();
        merged.content = Some(new_content);
        Ok(Some(merged))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pi_agent::types::CompactionSummaryMessage;

    #[test]
    fn converts_app_messages() {
        let bash = BashExecutionMessage {
            command: "ls".into(),
            output: "a\nb".into(),
            exit_code: Some(2),
            truncated: true,
            full_output_path: Some("/tmp/x".into()),
            ..Default::default()
        };
        assert_eq!(
            bash_execution_to_text(&bash),
            "Ran `ls`\n```\na\nb\n```\n\nCommand exited with code 2\n\n[Output truncated. Full output: /tmp/x]"
        );
        let hidden = BashExecutionMessage {
            exclude_from_context: Some(true),
            ..Default::default()
        };
        let msgs = vec![
            AgentMessage::user("hi"),
            AgentMessage::BashExecution(hidden),
            AgentMessage::CompactionSummary(CompactionSummaryMessage {
                summary: "S".into(),
                ..Default::default()
            }),
        ];
        let llm = convert_to_llm(&msgs);
        assert_eq!(llm.len(), 2);
        match &llm[1] {
            Message::User(u) => assert!(u.content.text().ends_with("<summary>\nS\n</summary>")),
            _ => panic!(),
        }
    }
}
