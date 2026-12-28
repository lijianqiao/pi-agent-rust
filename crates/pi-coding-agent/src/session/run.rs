//! Shared prompt, retry and compaction lifecycle for all front ends.
use super::*;
use crate::compaction::{self, CompactionResult, CompactionSettings, SummarizationRequest};
use crate::extensions::{InputOutcome, InputSource};
use crate::session_events::{CompactionReason, SessionEvent};
use pi_agent::BashExecutionMessage;
use pi_ai::retry::{is_retryable_assistant_error, retry_delay_ms, RetryCallbacks, RetryPolicy};
use pi_ai::{CancellationToken, StopReason};
use std::sync::atomic::AtomicBool;

#[derive(Default)]
pub(super) struct RunState {
    pub compacting: AtomicBool,
    pub compaction_cancel: Mutex<Option<CancellationToken>>,
    pub auto_compaction: Mutex<Option<bool>>,
    pub auto_retry: Mutex<Option<bool>>,
    pub pending_bash: Mutex<Vec<BashExecutionMessage>>,
    pub bash_cancels: Mutex<Vec<CancellationToken>>,
    retry_cancel: Mutex<Option<CancellationToken>>,
    busy: tokio::sync::Mutex<()>,
}

impl AgentSession {
    pub fn conversation_messages(&self) -> Vec<AgentMessage> {
        self.messages()
            .into_iter()
            .filter(|m| !matches!(m, AgentMessage::System(_)))
            .collect()
    }

    pub(super) fn refresh_context(&self) {
        let model = self.model.lock().unwrap();
        let mut messages = self
            .session_manager
            .lock()
            .unwrap()
            .build_session_context()
            .messages;
        if !matches!(messages.first(), Some(AgentMessage::System(_))) {
            if let Some(m @ AgentMessage::System(_)) =
                self.agent.with_state(|s| s.messages.first().cloned())
            {
                messages.insert(0, m);
            }
        }
        if let Some(model) = model.as_ref() {
            refresh_model_section(&mut messages, model);
        }
        self.agent.set_messages(messages);
    }

    pub fn set_model(&self, model: Model) -> Result<(), String> {
        let mut current = self.model.lock().unwrap();
        self.session_manager
            .lock()
            .unwrap()
            .append_model_change(&model.provider, &model.id)?;
        self.agent
            .set_thinking_level(model.clamp_thinking_level(self.thinking_level()));
        self.agent
            .set_model_with_system_update(model.clone(), model_update(&model));
        *current = Some(model);
        Ok(())
    }

    pub fn set_thinking_level(&self, level: ThinkingLevel) -> Result<ThinkingLevel, String> {
        let level = self.agent.model().clamp_thinking_level(level);
        self.session_manager
            .lock()
            .unwrap()
            .append_thinking_level_change(level.as_str())?;
        self.agent.set_thinking_level(level);
        Ok(level)
    }

    pub fn persist_default_model(&self, m: &Model) {
        self.settings
            .write()
            .set_default_model_and_provider(&m.provider, &m.id);
    }

    pub fn persist_default_thinking_level(&self, l: ThinkingLevel) {
        self.settings.write().set_default_thinking_level(l);
    }

    pub async fn prompt(&self, text: &str, images: Vec<ImageContent>) -> Result<(), String> {
        self.prompt_from(text, images, InputSource::Interactive)
            .await
    }

    pub async fn prompt_from(
        &self,
        text: &str,
        images: Vec<ImageContent>,
        source: InputSource,
    ) -> Result<(), String> {
        self.dispatch(text, images, source, None, |_| {}).await
    }

    pub async fn prompt_with(
        &self,
        text: &str,
        images: Vec<ImageContent>,
        behavior: Option<StreamingBehavior>,
        accepted: impl FnOnce(PromptDisposition),
    ) -> Result<(), String> {
        self.dispatch(text, images, InputSource::Rpc, behavior, accepted)
            .await
    }

    async fn dispatch(
        &self,
        text: &str,
        images: Vec<ImageContent>,
        source: InputSource,
        behavior: Option<StreamingBehavior>,
        accepted: impl FnOnce(PromptDisposition),
    ) -> Result<(), String> {
        if self.extensions.try_execute_command(text).await {
            accepted(PromptDisposition::Handled);
            return Ok(());
        }
        let mode = behavior.map(|b| {
            if b == StreamingBehavior::Steer {
                "steer"
            } else {
                "followUp"
            }
        });
        let InputOutcome::Continue(text, images) =
            self.extensions.emit_input(text, images, source, mode).await
        else {
            accepted(PromptDisposition::Handled);
            return Ok(());
        };
        let text = crate::prompt_templates::expand_prompt_template(
            &self.expand_skill_command(&text),
            &self.templates,
        );
        let Ok(_guard) = self.run.busy.try_lock() else {
            return self.queue_prompt(&text, images, behavior, accepted);
        };
        self.retry_save()?;
        let model = self.validate_model_and_auth().await?;
        self.apply_request_auth(&model).await?;
        accepted(PromptDisposition::Started);
        let mut messages = self
            .extensions
            .emit_before_agent_start(&text, &images, &self.agent.system_prompt())
            .await;
        messages.push(ops::user_message(&text, images));
        let result = self.run_turn(messages, &model).await;
        self.extensions.end_run();
        self.flush_pending_bash();
        self.check_saved()?;
        result
    }

    pub async fn run_messages(&self, messages: Vec<AgentMessage>) -> Result<(), String> {
        let _guard = self
            .run
            .busy
            .try_lock()
            .map_err(|_| "Agent is already processing")?;
        self.retry_save()?;
        let model = self.validate_model_and_auth().await?;
        self.apply_request_auth(&model).await?;
        self.run_turn(messages, &model).await
    }

    async fn run_turn(&self, messages: Vec<AgentMessage>, model: &Model) -> Result<(), String> {
        let policy = self.retry_policy();
        let mut attempt = 0;
        let mut recovered = false;
        self.agent.prompt(messages).await?;
        self.check_saved()?;
        while let Some(AgentMessage::Assistant(last)) = self.messages().last() {
            let overflow = last.stop_reason == StopReason::Error
                && pi_ai::overflow::is_context_overflow_message(last, model.context_window);
            let retry = policy.enabled
                && attempt < policy.max_retries
                && is_retryable_assistant_error(last)
                && !overflow;
            if !retry && !(overflow && !recovered && self.auto_compaction_enabled()) {
                if attempt > 0 {
                    self.events.emit(SessionEvent::AutoRetryEnd {
                        success: last.stop_reason != StopReason::Error,
                        attempt,
                        final_error: last.error_message.clone(),
                    });
                }
                let settings = self.compaction_settings();
                if last.stop_reason == StopReason::Stop
                    && compaction::should_compact(
                        compaction::calculate_context_tokens(&last.usage),
                        model.context_window,
                        &settings,
                    )
                {
                    let _ = self.compact_for(CompactionReason::Threshold, None).await;
                }
                break;
            }
            if retry {
                attempt += 1;
                let delay_ms = retry_delay_ms(&policy, attempt);
                let cancel = CancellationToken::new();
                *self.run.retry_cancel.lock().unwrap() = Some(cancel.clone());
                self.events.emit(SessionEvent::AutoRetryStart {
                    attempt,
                    max_attempts: policy.max_retries,
                    delay_ms,
                    error_message: last.error_message.clone().unwrap_or_default(),
                });
                tokio::select! {
                    _ = cancel.cancelled() => {
                        self.events.emit(SessionEvent::AutoRetryEnd { success: false, attempt, final_error: Some("Aborted".into()) });
                        return Err("Aborted".into());
                    }
                    _ = tokio::time::sleep(std::time::Duration::from_millis(delay_ms)) => {}
                }
                self.run.retry_cancel.lock().unwrap().take();
            }
            {
                let mut sm = self.session_manager.lock().unwrap();
                let id = sm.leaf_id().ok_or("Missing failed response")?.to_owned();
                sm.append_context_edit(&id, None)?;
            }
            self.refresh_context();
            if overflow {
                recovered = true;
                self.compact_for(CompactionReason::Overflow, None).await?;
            }
            self.agent.continue_run().await?;
            self.check_saved()?;
        }
        Ok(())
    }

    pub fn abort_retry(&self) {
        if let Some(cancel) = self.run.retry_cancel.lock().unwrap().take() {
            cancel.cancel();
        }
    }

    pub(super) fn retry_policy(&self) -> RetryPolicy {
        let s = self.settings.read();
        RetryPolicy {
            enabled: self
                .run
                .auto_retry
                .lock()
                .unwrap()
                .unwrap_or_else(|| s.retry_enabled()),
            max_retries: s.retry_max_retries() as u32,
            base_delay_ms: s.retry_base_delay_ms(),
            max_agent_delay_ms: Some(s.retry_max_agent_delay_ms()),
        }
    }

    pub(super) fn compaction_settings(&self) -> CompactionSettings {
        let s = self.settings.read();
        let model = self.model();
        let key = model.as_ref().map(|m| (m.provider.as_str(), m.id.as_str()));
        let defaults = compaction::DEFAULT_COMPACTION_SETTINGS;
        CompactionSettings {
            enabled: self
                .run
                .auto_compaction
                .lock()
                .unwrap()
                .unwrap_or_else(|| s.compaction_enabled()),
            reserve_tokens: s
                .compaction_reserve_tokens(key)
                .unwrap_or(defaults.reserve_tokens),
            keep_recent_tokens: s
                .compaction_keep_recent_tokens(key)
                .unwrap_or(defaults.keep_recent_tokens),
        }
    }

    pub(super) async fn summarization_request(
        &self,
        model: &Model,
        cancel: CancellationToken,
    ) -> Result<SummarizationRequest, String> {
        self.registry.ensure_fresh(&model.provider).await?;
        let mut req = SummarizationRequest::new(model.clone());
        match self.registry.request_auth_async(model).await {
            RequestAuth::Err(e) => return Err(e),
            RequestAuth::Ok {
                api_key,
                headers,
                base_url,
            } => {
                req.api_key = api_key;
                req.headers = headers.into_iter().map(|(k, v)| (k, Some(v))).collect();
                if let Some(url) = base_url {
                    req.model.base_url = url;
                }
            }
        }
        req.cancel = cancel;
        req.retry = Some(self.retry_policy());
        Ok(req)
    }

    pub(super) fn summarization_callbacks(&self) -> RetryCallbacks<'_> {
        RetryCallbacks {
            on_retry_scheduled: Some(Box::new(|attempt, max_attempts, delay_ms, e| {
                self.events.emit(SessionEvent::SummarizationRetryScheduled {
                    attempt,
                    max_attempts,
                    delay_ms,
                    error_message: e.into(),
                })
            })),
            on_retry_finished: Some(Box::new(|_, _, _| {
                self.events.emit(SessionEvent::SummarizationRetryFinished)
            })),
            ..Default::default()
        }
    }

    pub async fn compact(&self, instructions: Option<&str>) -> Result<CompactionResult, String> {
        let _guard = self
            .run
            .busy
            .try_lock()
            .map_err(|_| "Agent is already processing")?;
        self.compact_for(CompactionReason::Manual, instructions)
            .await
    }

    async fn compact_for(
        &self,
        reason: CompactionReason,
        instructions: Option<&str>,
    ) -> Result<CompactionResult, String> {
        self.check_saved()?;
        let cancel = CancellationToken::new();
        let req = self
            .summarization_request(&self.validate_model_and_auth().await?, cancel.clone())
            .await?;
        let path: Vec<_> = self
            .session_manager
            .lock()
            .unwrap()
            .branch(None)
            .into_iter()
            .cloned()
            .collect();
        let prep = compaction::prepare_compaction(&path, self.compaction_settings())
            .ok_or("Nothing to compact")?;
        if self.run.compacting.swap(true, Ordering::SeqCst) {
            return Err("Already compacting".into());
        }
        *self.run.compaction_cancel.lock().unwrap() = Some(cancel.clone());
        self.events.emit(SessionEvent::CompactionStart { reason });
        let result =
            compaction::compact(&prep, &req, instructions, &self.summarization_callbacks())
                .await
                .and_then(|r| {
                    self.session_manager.lock().unwrap().append_compaction(
                        &r.summary,
                        Some(&r.first_kept_entry_id),
                        r.tokens_before,
                        r.details.clone(),
                        None,
                        r.usage.clone(),
                    )?;
                    self.refresh_context();
                    Ok(r)
                });
        self.run.compaction_cancel.lock().unwrap().take();
        self.run.compacting.store(false, Ordering::SeqCst);
        self.events.emit(SessionEvent::CompactionEnd {
            reason,
            result: result.clone().ok(),
            aborted: cancel.is_cancelled(),
            will_retry: reason == CompactionReason::Overflow && result.is_ok(),
            error_message: result.clone().err(),
        });
        result
    }
}
