//! Shared prompt, retry and compaction lifecycle for all front ends.
use super::*;
use crate::compaction::{self, CompactionResult, CompactionSettings, SummarizationRequest};
use crate::extensions::{InputOutcome, InputSource};
use crate::session_events::{CompactionReason, SessionEvent};
use crate::session_manager::EntryKind;
use pi_agent::BashExecutionMessage;
use pi_ai::retry::{is_retryable_assistant_error, retry_delay_ms, RetryCallbacks, RetryPolicy};
use pi_ai::{AssistantMessage, CancellationToken, StopReason};
use std::sync::atomic::AtomicBool;

#[derive(Default)]
pub(super) struct RunState {
    pub compacting: AtomicBool,
    pub compaction_cancel: Mutex<Option<Arc<CancellationToken>>>,
    pub auto_compaction: Mutex<Option<bool>>,
    pub auto_retry: Mutex<Option<bool>>,
    pub pending_bash: Mutex<Vec<BashExecutionMessage>>,
    pub bash_cancels: Mutex<Vec<CancellationToken>>,
    retry_cancel: Mutex<Option<CancellationToken>>,
    pub(super) dispatch_cancel: Mutex<Option<Arc<CancellationToken>>>,
    pub(super) shutdown: CancellationToken,
    pub(super) busy: tokio::sync::Mutex<()>,
    pub(super) extension_events:
        std::sync::OnceLock<tokio::sync::mpsc::UnboundedSender<serde_json::Value>>,
    last_valid_trigger_percent: Mutex<std::collections::HashMap<(String, String), f64>>,
    reported_compaction_error: Mutex<Option<String>>,
}
// 注册时分配唯一的所有权标识；旧守卫不能误清除后续运行的令牌。
pub(super) struct RunSlot<'a> {
    slot: &'a Mutex<Option<Arc<CancellationToken>>>,
    token: Arc<CancellationToken>,
    compacting: Option<&'a AtomicBool>,
}

impl Drop for RunSlot<'_> {
    fn drop(&mut self) {
        let mut slot = self.slot.lock().unwrap();
        if slot
            .as_ref()
            .is_some_and(|token| Arc::ptr_eq(token, &self.token))
        {
            *slot = None;
            if let Some(flag) = self.compacting {
                flag.store(false, Ordering::SeqCst);
            }
        }
        drop(slot);
        self.token.cancel();
    }
}

impl RunState {
    fn register_dispatch(&self, cancel: &CancellationToken) -> RunSlot<'_> {
        let token = Arc::new(cancel.clone());
        *self.dispatch_cancel.lock().unwrap() = Some(token.clone());
        RunSlot {
            slot: &self.dispatch_cancel,
            token,
            compacting: None,
        }
    }

    pub(super) fn register_compaction(
        &self,
        cancel: &CancellationToken,
    ) -> Result<RunSlot<'_>, String> {
        let mut slot = self.compaction_cancel.lock().unwrap();
        if slot.is_some() {
            return Err("Already compacting".into());
        }
        let token = Arc::new(cancel.clone());
        *slot = Some(token.clone());
        self.compacting.store(true, Ordering::SeqCst);
        Ok(RunSlot {
            slot: &self.compaction_cancel,
            token,
            compacting: Some(&self.compacting),
        })
    }
}

struct RetryGuard<'a> {
    session: &'a AgentSession,
    attempt: u32,
    error: Option<String>,
}

impl Drop for RetryGuard<'_> {
    fn drop(&mut self) {
        self.session.run.retry_cancel.lock().unwrap().take();
        self.session.events.emit(SessionEvent::AutoRetryEnd {
            attempt: self.attempt,
            success: self.error.is_none(),
            final_error: self.error.take(),
        });
    }
}

#[derive(Clone)]
pub(crate) struct AutoCompactor {
    pub(super) agent: pi_agent::WeakAgent,
    pub(super) session_manager: Arc<Mutex<SessionManager>>,
    pub(super) registry: ModelRegistry,
    pub(super) settings: Arc<SharedSettings>,
    pub(super) events: SessionEventBus,
    pub(super) run: Arc<RunState>,
    pub(super) model: Arc<Mutex<Option<Model>>>,
    pub(super) telemetry: Arc<crate::telemetry::CacheTelemetry>,
}

impl AutoCompactor {
    fn refresh_context(&self) {
        let Some(agent) = self.agent.upgrade() else {
            return;
        };
        let model = self.model.lock().unwrap();
        let mut messages = self
            .session_manager
            .lock()
            .unwrap()
            .build_session_context()
            .messages;
        if !matches!(messages.first(), Some(AgentMessage::System(_))) {
            if let Some(m @ AgentMessage::System(_)) =
                agent.with_state(|s| s.messages.first().cloned())
            {
                messages.insert(0, m);
            }
        }
        if let Some(model) = model.as_ref() {
            refresh_model_section(&mut messages, model);
        }
        agent.set_messages(messages);
    }

    fn retry_policy(&self) -> RetryPolicy {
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

    fn compaction_settings(&self) -> CompactionSettings {
        let s = self.settings.read();
        let model = self.model.lock().unwrap().clone();
        let key = model.as_ref().map(|m| (m.provider.as_str(), m.id.as_str()));
        let defaults = compaction::DEFAULT_COMPACTION_SETTINGS;
        let model_key = key.map(|(provider, id)| (provider.to_owned(), id.to_owned()));
        let trigger_percent = match s.compaction_trigger_percent(key) {
            Ok(pct) => {
                if let Some(key) = model_key {
                    let mut cache = self.run.last_valid_trigger_percent.lock().unwrap();
                    if let Some(pct) = pct {
                        cache.insert(key, pct);
                    } else {
                        cache.remove(&key);
                    }
                }
                *self.run.reported_compaction_error.lock().unwrap() = None;
                pct
            }
            Err(err) => {
                let previous = model_key.as_ref().and_then(|key| {
                    self.run
                        .last_valid_trigger_percent
                        .lock()
                        .unwrap()
                        .get(key)
                        .copied()
                });
                let msg = err.to_string();
                let mut reported = self.run.reported_compaction_error.lock().unwrap();
                if reported.as_deref() != Some(msg.as_str()) {
                    let fallback = if previous.is_some() {
                        "沿用当前模型上次有效压缩阈值"
                    } else {
                        "仅按保留量计算压缩阈值"
                    };
                    eprintln!("警告：{msg}（{fallback}）");
                    *reported = Some(msg);
                }
                previous
            }
        };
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
            trigger_percent,
        }
    }

    async fn validate_model_and_auth(&self) -> Result<Model, String> {
        let model = self
            .model
            .lock()
            .unwrap()
            .clone()
            .ok_or_else(format_no_model_selected_message)?;
        let registry = self.registry.clone();
        let provider = model.provider.clone();
        let available =
            tokio::task::spawn_blocking(move || registry.try_configured_auth(&provider))
                .await
                .map_err(|_| "凭据读取任务失败")?
                .map_err(|e| e.to_string())?;
        if !available {
            return Err(format_no_api_key_found_message(Some(&model.provider)));
        }
        Ok(model)
    }

    async fn summarization_request(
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
        req.stream_fn = Some(self.agent.upgrade().ok_or("会话已关闭")?.stream_fn());
        req.retry = Some(self.retry_policy());
        Ok(req)
    }

    fn summarization_callbacks(&self) -> RetryCallbacks<'_> {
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

    fn projected_tokens(&self) -> Option<u64> {
        let sm = self.session_manager.lock().unwrap();
        if sm.check_saved().is_err() {
            return None;
        }
        let projection = sm.build_session_projection();
        let branch: Vec<_> = sm.branch(None).into_iter().cloned().collect();
        Some(compaction::estimate_projected_context_tokens(&projection, &branch).tokens)
    }

    pub(crate) fn cancel_token(&self) -> Option<CancellationToken> {
        self.agent.upgrade()?.cancel_token()
    }

    pub(crate) async fn compact_before_next_turn(&self) -> Option<Vec<AgentMessage>> {
        let agent = self.agent.upgrade()?;
        if agent.cancel_token().is_some_and(|c| c.is_cancelled()) {
            return None;
        }
        let model = self.model.lock().unwrap().clone()?;
        if model.context_window == 0 {
            return None;
        }
        let settings = self.compaction_settings();
        if !settings.enabled {
            return None;
        }
        let barrier = self.session_manager.lock().unwrap().save_barrier(false);
        barrier.await.ok()?;
        let tokens = self.projected_tokens()?;
        if !compaction::should_compact(tokens, model.context_window, &settings) {
            return None;
        }
        self.compact_for(
            CompactionReason::Threshold,
            None,
            false,
            agent.cancel_token(),
            || {},
        )
        .await
        .ok()?;
        Some(agent.messages())
    }

    async fn compact_for(
        &self,
        reason: CompactionReason,
        instructions: Option<&str>,
        will_retry_on_success: bool,
        parent_cancel: Option<CancellationToken>,
        on_start: impl FnOnce(),
    ) -> Result<CompactionResult, String> {
        let barrier = self.session_manager.lock().unwrap().save_barrier(false);
        barrier.await?;
        let cancel = parent_cancel
            .as_ref()
            .unwrap_or(&self.run.shutdown)
            .child_token();
        if cancel.is_cancelled() {
            return Err("Aborted".into());
        }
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
        let guard = self.run.register_compaction(&cancel)?;
        self.events.emit(SessionEvent::CompactionStart { reason });
        on_start();
        let result = async {
            let r = compaction::compact(&prep, &req, instructions, &self.summarization_callbacks())
                .await?;
            let sm = self.session_manager.clone();
            let r = tokio::task::spawn_blocking(move || {
                sm.lock().unwrap().append_compaction(
                    &r.summary,
                    Some(&r.first_kept_entry_id),
                    r.tokens_before,
                    r.details.clone(),
                    None,
                    r.usage.clone(),
                )?;
                Ok::<_, String>(r)
            })
            .await
            .map_err(|e| e.to_string())??;
            self.refresh_context();
            self.telemetry.note_compaction();
            Ok::<_, String>(r)
        }
        .await;
        let aborted = cancel.is_cancelled();
        drop(guard);
        self.events.emit(SessionEvent::CompactionEnd {
            reason,
            result: result.clone().ok(),
            aborted,
            will_retry: will_retry_on_success && result.is_ok(),
            error_message: result.clone().err(),
        });
        result
    }
}

// 允许标签等元数据位于失败响应之后，但不能跨过用户输入或其他会话消息。
fn failed_response_id<'a>(
    sm: &'a SessionManager,
    failed: &AssistantMessage,
) -> Result<&'a str, String> {
    for entry in sm.branch(None).into_iter().rev() {
        match &entry.kind {
            EntryKind::Message {
                message: AgentMessage::Assistant(m),
            } if m == failed => return Ok(&entry.id),
            EntryKind::Message { .. }
            | EntryKind::CustomMessage { .. }
            | EntryKind::ContextEdit { .. }
            | EntryKind::Compaction { .. }
            | EntryKind::BranchSummary { .. } => break,
            _ => {}
        }
    }
    Err("失败响应不再是当前分支最后一条消息，停止自动重试".into())
}

impl AgentSession {
    // 包含尚未开始流式输出的鉴权、压缩以及重试间隔。
    pub(crate) fn run_busy(&self) -> bool {
        self.run.busy.try_lock().is_err()
    }

    pub fn conversation_messages(&self) -> Vec<AgentMessage> {
        self.messages()
            .into_iter()
            .filter(|m| !matches!(m, AgentMessage::System(_)))
            .collect()
    }

    pub(super) fn refresh_context(&self) {
        self.compactor().refresh_context();
    }

    fn compactor(&self) -> AutoCompactor {
        AutoCompactor {
            agent: self.agent.downgrade(),
            session_manager: self.session_manager.clone(),
            registry: self.registry.clone(),
            settings: self.settings.clone(),
            events: self.events.clone(),
            run: self.run.clone(),
            model: self.model.clone(),
            telemetry: self.telemetry.clone(),
        }
    }

    pub fn set_model(&self, model: Model) -> Result<(), String> {
        let _guard = self
            .run
            .busy
            .try_lock()
            .map_err(|_| "运行期间不能切换模型")?;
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

    /// 检查给定模型的压缩百分比配置是否有效；无效时返回带具体配置路径的诊断文本。
    pub fn compaction_config_error(&self, model: &Model) -> Option<String> {
        let key = Some((model.provider.as_str(), model.id.as_str()));
        self.settings
            .read()
            .compaction_trigger_percent(key)
            .err()
            .map(|e| e.to_string())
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
        let cancel = self.run.shutdown.child_token();
        let _dispatch = self.run.register_dispatch(&cancel);
        self.retry_save().await?;
        let model = self.validate_model_and_auth().await?;
        let request = self.request_snapshot(&model, &cancel).await?;
        if cancel.is_cancelled() {
            return Err("Aborted".into());
        }
        accepted(PromptDisposition::Started);
        let result = async {
            let system = self.agent.system_prompt();
            let mut messages = tokio::select! {
                biased;
                _ = cancel.cancelled() => return Err("Aborted".into()),
                messages = self.extensions.emit_before_agent_start(&text, &images, &system) => messages,
            };
            messages.push(ops::user_message(&text, images));
            self.start_turn(messages, &request, &cancel).await
        }.await;
        self.finish_dispatch(result).await
    }

    async fn finish_dispatch(&self, result: Result<(), String>) -> Result<(), String> {
        self.extensions.end_run();
        self.flush_pending_bash();
        self.check_saved().await?;
        result
    }

    pub async fn run_messages(&self, messages: Vec<AgentMessage>) -> Result<(), String> {
        let _guard = self
            .run
            .busy
            .try_lock()
            .map_err(|_| "Agent is already processing")?;
        let cancel = self.run.shutdown.child_token();
        let _dispatch = self.run.register_dispatch(&cancel);
        self.retry_save().await?;
        let model = self.validate_model_and_auth().await?;
        let request = self.request_snapshot(&model, &cancel).await?;
        let result = self.start_turn(messages, &request, &cancel).await;
        self.finish_dispatch(result).await
    }

    async fn start_turn(
        &self,
        messages: Vec<AgentMessage>,
        request: &pi_agent::RunRequest,
        cancel: &CancellationToken,
    ) -> Result<(), String> {
        self.batch_diagnostics.begin_run();
        let parent = self
            .session_manager
            .lock()
            .unwrap()
            .leaf_id()
            .map(str::to_owned);
        let (messages, incoming) = tokio::task::spawn_blocking(move || {
            let mut validated = Vec::with_capacity(messages.len());
            let mut incoming = 0u64;
            for message in messages {
                let message = crate::session_manager::validate_input(message, parent.as_deref())?;
                incoming = incoming.saturating_add(compaction::estimate_tokens(&message));
                validated.push(message);
            }
            Ok::<_, String>((validated, incoming))
        })
        .await
        .map_err(|e| e.to_string())??;
        let model = request.model();
        if model.context_window > 0 && incoming > model.context_window {
            return Err(format!(
                "本次输入预计 {incoming} 个 token，超过模型上下文窗口 {}，请缩小输入或附件",
                model.context_window
            ));
        }
        self.compact_before_prompt(model, incoming, cancel).await;
        self.run_turn(messages, request, cancel).await
    }

    async fn compact_before_prompt(
        &self,
        model: &Model,
        incoming: u64,
        cancel: &CancellationToken,
    ) {
        if cancel.is_cancelled() {
            return;
        }
        let settings = self.compaction_settings();
        if !settings.enabled || model.context_window == 0 {
            return;
        }
        let Some(tokens) = self.compactor().projected_tokens() else {
            return;
        };
        if compaction::should_compact(
            tokens.saturating_add(incoming),
            model.context_window,
            &settings,
        ) {
            let _ = self
                .compactor()
                .compact_for(
                    CompactionReason::Threshold,
                    None,
                    false,
                    Some(cancel.clone()),
                    || {},
                )
                .await;
        }
    }

    fn can_compact_without_leaf(&self) -> bool {
        let settings = self.compaction_settings();
        let sm = self.session_manager.lock().unwrap();
        let mut branch: Vec<_> = sm.branch(None).into_iter().cloned().collect();
        branch.pop();
        compaction::prepare_compaction(&branch, settings).is_some()
    }

    fn threshold_context_tokens(&self, last: &AssistantMessage) -> u64 {
        let direct = compaction::calculate_context_tokens(&last.usage);
        let sm = self.session_manager.lock().unwrap();
        let branch: Vec<_> = sm.branch(None).into_iter().cloned().collect();
        if matches!(
            branch.last().map(|e| &e.kind),
            Some(EntryKind::Compaction { .. })
        ) {
            return 0;
        }
        let has_edits = branch
            .iter()
            .any(|e| matches!(e.kind, EntryKind::ContextEdit { .. }));
        if has_edits || last.stop_reason == StopReason::Error || direct == 0 {
            let projection = sm.build_session_projection();
            compaction::estimate_projected_context_tokens(&projection, &branch).tokens
        } else {
            direct
        }
    }

    async fn run_turn(
        &self,
        messages: Vec<AgentMessage>,
        request: &pi_agent::RunRequest,
        cancel: &CancellationToken,
    ) -> Result<(), String> {
        if cancel.is_cancelled() {
            return Err("Aborted".into());
        }
        let model = request.model();
        let policy = self.retry_policy();
        let mut attempt = 0;
        let mut recovered = false;
        self.agent
            .prompt_with_request(messages, Some(request))
            .await?;
        self.check_saved().await?;
        while let Some(AgentMessage::Assistant(last)) = self.messages().last() {
            let same_model = last.provider == model.provider && last.model == model.id;
            let context_overflow = same_model
                && pi_ai::overflow::is_context_overflow_message(last, model.context_window);
            let recoverable_length =
                same_model && pi_ai::overflow::is_recoverable_length(last, model.max_tokens);
            let overflow_or_length = context_overflow || recoverable_length;
            let retry = policy.enabled
                && attempt < policy.max_retries
                && is_retryable_assistant_error(last)
                && !overflow_or_length;

            if retry {
                let id = {
                    let sm = self.session_manager.lock().unwrap();
                    failed_response_id(&sm, last)?.to_owned()
                };
                attempt += 1;
                let delay_ms = retry_delay_ms(&policy, attempt);
                let delay_cancel = cancel.child_token();
                *self.run.retry_cancel.lock().unwrap() = Some(delay_cancel.clone());
                let mut guard = RetryGuard {
                    session: self,
                    attempt,
                    error: Some("Aborted".into()),
                };
                self.events.emit(SessionEvent::AutoRetryStart {
                    attempt,
                    max_attempts: policy.max_retries,
                    delay_ms,
                    error_message: last.error_message.clone().unwrap_or_default(),
                });
                let result = async {
                    tokio::select! {
                        biased;
                        _ = delay_cancel.cancelled() => return Err("Aborted".to_owned()),
                        _ = tokio::time::sleep(std::time::Duration::from_millis(delay_ms)) => {}
                    }
                    self.run.retry_cancel.lock().unwrap().take();
                    {
                        let mut sm = self.session_manager.lock().unwrap();
                        if delay_cancel.is_cancelled() {
                            return Err("Aborted".into());
                        }
                        if failed_response_id(&sm, last)? != id {
                            return Err("分支已变更，停止自动重试".into());
                        }
                        sm.append_context_edit(&id, None)?;
                        self.telemetry.note_context_edit();
                    }
                    self.refresh_context();
                    self.agent.continue_with_request(Some(request)).await?;
                    self.check_saved().await
                }
                .await;
                guard.error = match &result {
                    Err(e) => Some(e.clone()),
                    Ok(()) => self.agent.with_state(|state| match state.messages.last() {
                        Some(AgentMessage::Assistant(m))
                            if matches!(m.stop_reason, StopReason::Error | StopReason::Aborted) =>
                        {
                            Some(
                                m.error_message
                                    .clone()
                                    .unwrap_or_else(|| "自动重试未完成".into()),
                            )
                        }
                        _ => None,
                    }),
                };
                result?;
                continue;
            }

            if last.stop_reason == StopReason::Aborted {
                break;
            }

            if overflow_or_length && self.auto_compaction_enabled() {
                if last.stop_reason == StopReason::Stop {
                    let _ = self
                        .compactor()
                        .compact_for(
                            CompactionReason::Overflow,
                            None,
                            false,
                            Some(cancel.clone()),
                            || {},
                        )
                        .await;
                    break;
                }
                if recovered {
                    let msg = if context_overflow {
                        "Context overflow recovery failed after one compact-and-retry attempt. Try reducing context or switching to a larger-context model."
                    } else {
                        "Truncated response recovery failed after one compact-and-retry attempt."
                    };
                    self.events.emit(SessionEvent::CompactionEnd {
                        reason: CompactionReason::Overflow,
                        result: None,
                        aborted: false,
                        will_retry: false,
                        error_message: Some(msg.into()),
                    });
                    break;
                }
                if !self.can_compact_without_leaf() {
                    break;
                }
                recovered = true;
                {
                    let mut sm = self.session_manager.lock().unwrap();
                    let id = failed_response_id(&sm, last)?.to_owned();
                    sm.append_context_edit(&id, None)?;
                    self.telemetry.note_context_edit();
                }
                self.refresh_context();
                self.compactor()
                    .compact_for(
                        CompactionReason::Overflow,
                        None,
                        true,
                        Some(cancel.clone()),
                        || {},
                    )
                    .await?;
                self.agent.continue_with_request(Some(request)).await?;
                self.check_saved().await?;
                continue;
            }

            let settings = self.compaction_settings();
            let tokens = self.threshold_context_tokens(last);
            if compaction::should_compact(tokens, model.context_window, &settings) {
                let _ = self
                    .compactor()
                    .compact_for(
                        CompactionReason::Threshold,
                        None,
                        false,
                        Some(cancel.clone()),
                        || {},
                    )
                    .await;
            }
            break;
        }
        Ok(())
    }

    pub fn abort_retry(&self) {
        if let Some(cancel) = self.run.retry_cancel.lock().unwrap().take() {
            cancel.cancel();
        }
    }

    pub(super) fn retry_policy(&self) -> RetryPolicy {
        self.compactor().retry_policy()
    }

    pub(super) fn compaction_settings(&self) -> CompactionSettings {
        self.compactor().compaction_settings()
    }

    pub(super) async fn summarization_request(
        &self,
        model: &Model,
        cancel: CancellationToken,
    ) -> Result<SummarizationRequest, String> {
        self.compactor().summarization_request(model, cancel).await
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
        self.compact_with_start(instructions, || {}).await
    }

    pub(crate) async fn compact_with_start(
        &self,
        instructions: Option<&str>,
        on_start: impl FnOnce(),
    ) -> Result<CompactionResult, String> {
        let _guard = self
            .run
            .busy
            .try_lock()
            .map_err(|_| "Agent is already processing")?;
        self.compactor()
            .compact_for(
                CompactionReason::Manual,
                instructions,
                false,
                None,
                on_start,
            )
            .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auth_storage::AuthStorage;
    use crate::settings::SettingsManager;
    use pi_ai::providers::faux::{FauxBlock, FauxProvider, FauxResponse};
    use pi_ai::{AssistantMessage, Content, Usage};
    use serde_json::json;

    fn test_session(
        context_window: u64,
        max_tokens: u64,
        keep_recent_tokens: u64,
    ) -> (
        Arc<AgentSession>,
        FauxProvider,
        Arc<Mutex<Vec<SessionEvent>>>,
        tempfile::TempDir,
    ) {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("note.txt"), "hello tool").unwrap();
        let settings = Arc::new(SharedSettings::new(SettingsManager::in_memory(json!({
            "compaction": {
                "enabled": true,
                "reserveTokens": 16384,
                "keepRecentTokens": keep_recent_tokens
            }
        }))));
        let registry =
            ModelRegistry::new(Arc::new(AuthStorage::in_memory(Default::default())), None);
        let mut o = SessionOptions::new(
            dir.path().to_path_buf(),
            dir.path().join("agent"),
            settings,
            registry,
        );
        let mut model = FauxProvider::model();
        model.context_window = context_window;
        model.max_tokens = max_tokens;
        o.model = Some(model);
        o.no_context_files = true;
        o.no_skills = true;
        let s = Arc::new(AgentSession::new(o).unwrap());
        let faux = FauxProvider::new();
        let f = faux.clone();
        s.agent.set_stream_fn(Arc::new(move |m, c, o| {
            use pi_ai::provider::ApiProvider;
            f.stream(m, c, o)
        }));
        let seen = Arc::new(Mutex::new(Vec::new()));
        let sink = seen.clone();
        s.events
            .subscribe(move |e| sink.lock().unwrap().push(e.clone()));
        (s, faux, seen, dir)
    }

    fn seed_history(s: &AgentSession, turns: usize, chars_per_msg: usize, last_input_tokens: u64) {
        let filler = "x".repeat(chars_per_msg);
        let model = s.model().unwrap();
        let mut sm = s.session_manager.lock().unwrap();
        for i in 0..turns {
            sm.append_message(AgentMessage::user(format!("u{i} {filler}")))
                .unwrap();
            let input = if i + 1 == turns {
                last_input_tokens
            } else {
                100
            };
            sm.append_message(AgentMessage::Assistant(AssistantMessage {
                content: vec![Content::text(format!("a{i} {filler}"))],
                api: model.api.clone(),
                provider: model.provider.clone(),
                model: model.id.clone(),
                usage: Usage {
                    input,
                    output: 50,
                    total_tokens: input + 50,
                    ..Default::default()
                },
                stop_reason: StopReason::Stop,
                timestamp: (i as i64 + 1) * 1000,
                ..Default::default()
            }))
            .unwrap();
        }
        drop(sm);
        s.refresh_context();
    }

    #[tokio::test]
    async fn batch_42_image_queue_and_busy_prompt_share_bytes() {
        let (s, _, _, _dir) = test_session(100000, 4096, 1024);
        let img = || pi_ai::ImageContent {
            data: "A".repeat(8 * 1024 * 1024),
            mime_type: "image/png".into(),
        };
        s.steer("first", vec![img()]).unwrap();
        let busy = s.run.busy.lock().await;
        let second = s
            .prompt_with(
                "second",
                vec![img()],
                Some(StreamingBehavior::FollowUp),
                |_| {},
            )
            .await;
        assert!(second.is_err(), "字节配额应覆盖两种队列及图片");
        assert_eq!(s.pending_message_count(), 1);
        drop(busy);
        s.agent.clear_steering_queue();
        s.follow_up("again", vec![img()]).unwrap();
        assert_eq!(s.clear_queue().1, ["again"]);
    }

    #[tokio::test]
    async fn batch_23_permanent_error_does_not_block_next_message() {
        let (s, _, _, dir) = test_session(100_000, 4096, 1000);
        let sm = SessionManager::create(".", Some(dir.path()), Default::default()).unwrap();
        *s.session_manager.lock().unwrap() = sm;
        s.session_manager
            .lock()
            .unwrap()
            .record_message(AgentMessage::user(
                "\u{1}".repeat(crate::input_limits::INPUT_BYTES / 6 + 1),
            ));
        assert!(s.check_saved().await.is_err());
        s.retry_save().await.unwrap();
        let mut sm = s.session_manager.lock().unwrap();
        sm.append_message(AgentMessage::user("next")).unwrap();
        assert_eq!(sm.entry_count(), 1);
    }

    #[tokio::test]
    async fn batch_23_broken_disk_retries_ordered_suffix() {
        let (s, _, _, dir) = test_session(100_000, 4096, 1000);
        let mut sm = SessionManager::create(".", Some(dir.path()), Default::default()).unwrap();
        sm.append_message(AgentMessage::user("first")).unwrap();
        let path = sm.session_file().unwrap().to_owned();
        let saved = dir.path().join("saved");
        std::fs::rename(&path, &saved).unwrap();
        sm.record_message(AgentMessage::user("second"));
        sm.record_message(AgentMessage::user("third"));
        *s.session_manager.lock().unwrap() = sm;
        assert!(s.check_saved().await.is_err());
        assert_eq!(s.session_manager.lock().unwrap().entry_count(), 3);
        std::fs::rename(saved, &path).unwrap();
        s.retry_save().await.unwrap();
        let sm = SessionManager::open_readonly(&path).unwrap();
        assert_eq!(sm.branch(None).len(), 3);
        assert_eq!(sm.leaf_id(), s.session_manager.lock().unwrap().leaf_id());
    }

    #[tokio::test]
    async fn batch_23_oversize_encoded_prompt_never_reaches_model() {
        let (s, faux, _, _dir) = test_session(10_000_000, 4096, 1000);
        faux.push(FauxResponse::text("not reached"));
        let text = "\u{1}".repeat(crate::input_limits::INPUT_BYTES / 6 + 1);
        let result = s.run_messages(vec![AgentMessage::user(text)]).await;
        assert!(result.is_err());
        assert!(faux.requests.lock().unwrap().is_empty());
        assert!(s.check_saved().await.is_ok());
    }

    #[tokio::test]
    async fn batch_23_preflight_compacts_with_incoming_tokens() {
        let (s, faux, events, _dir) = test_session(25_000, 4096, 1000);
        seed_history(&s, 3, 2400, 8100);
        faux.push_all(vec![
            FauxResponse::text("summary"),
            FauxResponse::text("answer"),
        ]);
        s.prompt(&"p".repeat(4000), vec![]).await.unwrap();
        assert_eq!(faux.requests.lock().unwrap().len(), 2);
        assert!(events.lock().unwrap().iter().any(|e| matches!(
            e,
            SessionEvent::CompactionEnd {
                result: Some(_),
                ..
            }
        )));
        assert!(s.prompt(&"x".repeat(120_000), vec![]).await.is_err());
        assert_eq!(faux.requests.lock().unwrap().len(), 2);
    }

    #[tokio::test]
    async fn batch_23_failed_custom_message_not_published() {
        let (s, _, _, dir) = test_session(100_000, 4096, 1000);
        let mut sm = SessionManager::create(".", Some(dir.path()), Default::default()).unwrap();
        sm.append_message(AgentMessage::user("first")).unwrap();
        std::fs::remove_file(sm.session_file().unwrap()).unwrap();
        *s.session_manager.lock().unwrap() = sm;
        s.extensions.bind_session(&s);
        let count = s.messages().len();
        let r = s
            .extensions
            .handle_request(
                "pi/sendMessage",
                json!({"message":{"customType":"note","content":"unsaved"}}),
            )
            .await;
        assert!(r.is_err());
        assert_eq!(s.messages().len(), count);
    }

    #[test]
    fn batch_23_stats_detect_overflow_without_poison() {
        let (s, _, _, _dir) = test_session(100_000, 4096, 1000);
        for input in [u64::MAX, 1] {
            s.session_manager
                .lock()
                .unwrap()
                .append_message(AgentMessage::Assistant(AssistantMessage {
                    usage: Usage {
                        input,
                        ..Default::default()
                    },
                    ..Default::default()
                }))
                .unwrap();
        }
        assert!(s.session_stats().is_err());
        assert!(s.session_manager.lock().is_ok());
        let (s, _, _, _dir) = test_session(100_000, 4096, 1000);
        for _ in 0..2 {
            let mut response = AssistantMessage::default();
            response.usage.cost.total = f64::MAX;
            s.session_manager
                .lock()
                .unwrap()
                .append_message(AgentMessage::Assistant(response))
                .unwrap();
        }
        assert!(s.session_stats().unwrap_err().contains("费用"));
        assert!(s.session_manager.lock().is_ok());
    }

    #[tokio::test]
    async fn auto_compacts_mid_run_between_tool_turns() {
        let (s, faux, events, _dir) = test_session(25_000, 4_096, 1_000);
        seed_history(&s, 3, 2_400, 2_000);

        faux.push_all(vec![
            FauxResponse {
                blocks: vec![FauxBlock::ToolCall {
                    id: Some("tc-1".into()),
                    name: "read".into(),
                    arguments: json!({"path": "note.txt"}),
                }],
                stop_reason: Some(StopReason::ToolUse),
                usage: Some(Usage {
                    input: 18_000,
                    output: 200,
                    total_tokens: 18_200,
                    ..Default::default()
                }),
                ..Default::default()
            },
            FauxResponse::text("Goal: mid-run summary"),
            FauxResponse::text("done after mid-run compaction"),
        ]);

        s.prompt("inspect note", vec![]).await.unwrap();

        let recorded = events.lock().unwrap().clone();
        assert!(
            recorded.iter().any(|e| matches!(
                e,
                SessionEvent::CompactionEnd {
                    reason: CompactionReason::Threshold,
                    result: Some(_),
                    will_retry: false,
                    ..
                }
            )),
            "expected mid-run threshold compaction, got: {recorded:?}"
        );
        assert!(s
            .messages()
            .iter()
            .any(|m| matches!(m, AgentMessage::CompactionSummary(c) if c.summary.contains("mid-run summary"))));
        let msgs = s.messages();
        let last = msgs.last().unwrap();
        assert!(
            matches!(last, AgentMessage::Assistant(a) if a.text().contains("done after mid-run compaction"))
        );
    }

    #[tokio::test]
    async fn recovers_from_context_squeezed_length_truncation() {
        let (s, faux, events, _dir) = test_session(272_000, 32_000, 1_000);
        seed_history(&s, 3, 2_400, 100_000);

        faux.push_all(vec![
            FauxResponse {
                blocks: vec![FauxBlock::Text {
                    text: "partial truncated output".into(),
                }],
                stop_reason: Some(StopReason::Length),
                usage: Some(Usage {
                    input: 268_000,
                    output: 4_000,
                    total_tokens: 272_000,
                    ..Default::default()
                }),
                ..Default::default()
            },
            FauxResponse::text("Goal: squeezed window summary"),
            FauxResponse::text("completed cleanly after compaction"),
        ]);

        s.prompt("apply large edit", vec![]).await.unwrap();

        let recorded = events.lock().unwrap().clone();
        assert!(
            recorded.iter().any(|e| matches!(
                e,
                SessionEvent::CompactionEnd {
                    reason: CompactionReason::Overflow,
                    result: Some(_),
                    will_retry: true,
                    ..
                }
            )),
            "expected overflow compaction with retry on squeezed length stop, got: {recorded:?}"
        );
        let msgs = s.messages();
        let last = msgs.last().unwrap();
        assert!(
            matches!(last, AgentMessage::Assistant(a) if a.stop_reason == StopReason::Stop && a.text().contains("completed cleanly after compaction")),
            "unexpected last message: {last:?}"
        );
    }

    #[tokio::test]
    async fn threshold_compacts_after_non_recoverable_length_stop() {
        let (s, faux, events, _dir) = test_session(25_000, 4_096, 1_000);
        seed_history(&s, 3, 2_400, 5_000);

        faux.push_all(vec![
            FauxResponse {
                blocks: vec![FauxBlock::Text {
                    text: "hit max_tokens cap".into(),
                }],
                stop_reason: Some(StopReason::Length),
                usage: Some(Usage {
                    input: 16_000,
                    output: 4_096,
                    total_tokens: 20_096,
                    ..Default::default()
                }),
                ..Default::default()
            },
            FauxResponse::text("Goal: post-length threshold summary"),
        ]);

        s.prompt("write long essay", vec![]).await.unwrap();

        let recorded = events.lock().unwrap().clone();
        assert!(
            recorded.iter().any(|e| matches!(
                e,
                SessionEvent::CompactionEnd {
                    reason: CompactionReason::Threshold,
                    result: Some(_),
                    will_retry: false,
                    ..
                }
            )),
            "expected post-turn threshold compaction after StopReason::Length, got: {recorded:?}"
        );
    }

    #[tokio::test]
    async fn batch_22_dropped_compaction_releases_owned_slot() {
        let run = Arc::new(RunState::default());
        let cancel = CancellationToken::new();
        let ready = CancellationToken::new();
        let task = tokio::spawn({
            let run = run.clone();
            let cancel = cancel.clone();
            let ready = ready.clone();
            async move {
                let _guard = run.register_compaction(&cancel).unwrap();
                ready.cancel();
                std::future::pending::<()>().await;
            }
        });
        ready.cancelled().await;
        assert!(run.register_compaction(&CancellationToken::new()).is_err());
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        assert!(cancel.is_cancelled());
        assert!(!run.compacting.load(Ordering::SeqCst));
        assert!(run.compaction_cancel.lock().unwrap().is_none());
        assert!(run.register_compaction(&CancellationToken::new()).is_ok());
    }

    #[tokio::test]
    async fn batch_22_dropped_retry_emits_end_and_releases_dispatch() {
        let (s, faux, events, _dir) = test_session(100_000, 4096, 1000);
        *s.settings.write() =
            SettingsManager::in_memory(json!({"retry":{"enabled":true,"baseDelayMs":30000}}));
        faux.push(FauxResponse::error("HTTP 503"));
        let started = CancellationToken::new();
        let signal = started.clone();
        s.events.subscribe(move |e| {
            if matches!(e, SessionEvent::AutoRetryStart { .. }) {
                signal.cancel();
            }
        });
        let session = s.clone();
        let task = tokio::spawn(async move { session.prompt("go", vec![]).await });
        tokio::time::timeout(std::time::Duration::from_secs(3), started.cancelled())
            .await
            .unwrap();
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        assert!(!s.run_busy());
        assert!(s.run.dispatch_cancel.lock().unwrap().is_none());
        assert!(s.run.retry_cancel.lock().unwrap().is_none());
        assert!(matches!(
            events.lock().unwrap().last(),
            Some(SessionEvent::AutoRetryEnd { success: false, .. })
        ));
    }

    #[test]
    fn batch_22_drop_session_releases_compactor_state() {
        let (s, _, _, _dir) = test_session(100_000, 4096, 1000);
        let weak = Arc::downgrade(&s.session_manager);
        drop(s);
        assert!(weak.upgrade().is_none());
    }

    #[tokio::test]
    async fn batch_22_retry_never_edits_a_new_input() {
        let (s, faux, events, _dir) = test_session(100_000, 4096, 1000);
        *s.settings.write() =
            SettingsManager::in_memory(json!({"retry":{"enabled":true,"baseDelayMs":1}}));
        faux.push(FauxResponse::error("HTTP 503"));
        faux.push(FauxResponse::text("must not run"));
        let sm = s.session_manager.clone();
        s.events.subscribe(move |e| {
            if matches!(e, SessionEvent::AutoRetryStart { .. }) {
                sm.lock()
                    .unwrap()
                    .append_message(AgentMessage::user("inserted"))
                    .unwrap();
            }
        });
        let _ = s.prompt("go", vec![]).await;
        assert_eq!(faux.requests.lock().unwrap().len(), 1);
        let events = events.lock().unwrap();
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(e, SessionEvent::AutoRetryStart { .. }))
                .count(),
            1
        );
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(e, SessionEvent::AutoRetryEnd { success: false, .. }))
                .count(),
            1
        );
        let sm = s.session_manager.lock().unwrap();
        assert!(matches!(
            sm.leaf_entry().unwrap().message(),
            Some(AgentMessage::User(_))
        ));
    }

    #[tokio::test]
    async fn batch_22_retry_end_per_attempt_and_listener_isolation() {
        let (s, faux, events, _dir) = test_session(100_000, 4096, 1000);
        *s.settings.write() = SettingsManager::in_memory(
            json!({"retry":{"enabled":true,"maxRetries":2,"baseDelayMs":1}}),
        );
        faux.push_all(vec![
            FauxResponse::error("HTTP 503"),
            FauxResponse::error("HTTP 503"),
            FauxResponse::text("ok"),
        ]);
        s.events.subscribe(|e| {
            if matches!(e, SessionEvent::AutoRetryStart { .. }) {
                panic!("模拟监听失败")
            }
        });
        s.prompt("go", vec![]).await.unwrap();
        let pairs = events
            .lock()
            .unwrap()
            .iter()
            .filter_map(|e| match e {
                SessionEvent::AutoRetryStart { attempt, .. } => Some((*attempt, None)),
                SessionEvent::AutoRetryEnd {
                    success, attempt, ..
                } => Some((*attempt, Some(*success))),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(
            pairs,
            vec![(1, None), (1, Some(false)), (2, None), (2, Some(true))]
        );
    }

    #[tokio::test]
    async fn batch_22_run_messages_flushes_pending_bash() {
        let (s, faux, _, _dir) = test_session(100_000, 4096, 1000);
        faux.push(FauxResponse::text("ok"));
        let session = Arc::downgrade(&s);
        s.subscribe(move |e| {
            if matches!(e, AgentEvent::AgentStart) {
                session
                    .upgrade()
                    .unwrap()
                    .record_bash_result("test", &Default::default(), false);
            }
        });
        s.run_messages(vec![AgentMessage::user("go")])
            .await
            .unwrap();
        assert!(s.run.pending_bash.lock().unwrap().is_empty());
        assert!(matches!(
            s.messages().last(),
            Some(AgentMessage::BashExecution(_))
        ));
    }

    #[tokio::test]
    async fn batch_13_abort_at_acceptance_prevents_first_request() {
        let (s, faux, _, _dir) = test_session(25_000, 4_096, 1_000);
        faux.push(FauxResponse::text("not sent"));
        let result = s.prompt_with("stop", vec![], None, |_| s.abort()).await;
        assert_eq!(faux.pending(), 1);
        assert_eq!(result.unwrap_err(), "Aborted");
        assert!(!s.run_busy());
        s.prompt("next", vec![]).await.unwrap();
        assert_eq!(faux.pending(), 0);
    }

    #[tokio::test]
    async fn pre_prompt_compacts_leftover_threshold_after_aborted_turn() {
        let (s, faux, events, _dir) = test_session(25_000, 4_096, 1_000);
        seed_history(&s, 3, 2_400, 21_000);
        {
            let model = s.model().unwrap();
            let mut sm = s.session_manager.lock().unwrap();
            sm.append_message(AgentMessage::user("interrupted question"))
                .unwrap();
            sm.append_message(AgentMessage::Assistant(AssistantMessage {
                content: vec![Content::text("")],
                api: model.api,
                provider: model.provider,
                model: model.id,
                stop_reason: StopReason::Aborted,
                timestamp: 9_999,
                ..Default::default()
            }))
            .unwrap();
        }
        s.refresh_context();

        faux.push_all(vec![
            FauxResponse::text("Goal: pre-prompt summary"),
            FauxResponse::text("fresh answer after pre-prompt compaction"),
        ]);

        s.prompt("continue working", vec![]).await.unwrap();

        let recorded = events.lock().unwrap().clone();
        assert!(
            recorded.iter().any(|e| matches!(
                e,
                SessionEvent::CompactionEnd {
                    reason: CompactionReason::Threshold,
                    result: Some(_),
                    will_retry: false,
                    ..
                }
            )),
            "expected pre-prompt threshold compaction, got: {recorded:?}"
        );
        let msgs = s.messages();
        let last = msgs.last().unwrap();
        assert!(
            matches!(last, AgentMessage::Assistant(a) if a.text().contains("fresh answer after pre-prompt compaction"))
        );
    }

    #[tokio::test]
    async fn review_invalid_threshold_falls_back_only_within_the_same_model() {
        let (s, _, _, _dir) = test_session(100_000, 4096, 1000);
        let first = s.model().unwrap();
        let mut second = first.clone();
        second.provider = "other".into();
        let mut third = first.clone();
        third.id = "different".into();
        let threshold = || s.compactor().compaction_settings().trigger_percent;
        s.settings
            .write()
            .set_compaction_trigger_percent(Some(0.5))
            .unwrap();
        assert_eq!(threshold(), Some(0.5));
        s.settings
            .write()
            .apply_overrides(json!({"compaction":{"triggerPercent":90}}));
        for model in [second, third] {
            s.set_model(model).unwrap();
            assert_eq!(threshold(), None);
            s.set_model(first.clone()).unwrap();
            assert_eq!(threshold(), Some(0.5));
        }
        s.settings
            .write()
            .apply_overrides(json!({"compaction":{"triggerPercent":null}}));
        assert_eq!(threshold(), None);
        s.settings
            .write()
            .apply_overrides(json!({"compaction":{"triggerPercent":90}}));
        assert_eq!(threshold(), None);
    }

    #[tokio::test]
    async fn e01_trigger_percent_drives_pre_prompt_compaction_and_keeps_last_valid_on_invalid_setting(
    ) {
        // 窗口 100,000，reserveTokens=16,384（默认阈值 83,616），triggerPercent=0.5（阈值 50,000）
        let (s, faux, events, _dir) = test_session(100_000, 4_096, 1_000);
        s.settings
            .write()
            .set_compaction_trigger_percent(Some(0.5))
            .unwrap();
        seed_history(&s, 3, 2_400, 55_000);
        s.refresh_context();

        faux.push_all(vec![
            FauxResponse::text("Goal: percent-based summary"),
            FauxResponse::text("answer after 50% compaction"),
        ]);
        s.prompt("next", vec![]).await.unwrap();
        assert!(events.lock().unwrap().iter().any(|e| matches!(
            e,
            SessionEvent::CompactionEnd {
                reason: CompactionReason::Threshold,
                result: Some(_),
                ..
            }
        )));

        // 若后续通过覆盖注入非法值（例如 90），不得静默覆盖上次有效的 0.5，且能返回具体路径错误
        s.settings
            .write()
            .apply_overrides(json!({"compaction": {"triggerPercent": 90}}));
        let model = s.model().unwrap();
        let err = s.compaction_config_error(&model).unwrap();
        assert!(err.contains("compaction.triggerPercent"), "{err}");
        assert_eq!(
            s.compactor().compaction_settings().trigger_percent,
            Some(0.5)
        );
    }
}
