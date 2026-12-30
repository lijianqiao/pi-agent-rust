//! A coding-agent session: an [`Agent`] wired with tools, system prompt, model and auth.
//!
mod ops;
mod run;
use crate::extensions::ExtensionRunner;
use crate::prompt_templates::{load_prompt_templates, LoadPromptTemplatesOptions, PromptTemplate};
use crate::session_events::SessionEventBus;
use crate::session_manager::SessionManager;
use crate::skills::Skill;
pub(crate) use run::AutoCompactor;
use run::RunState;
mod ext;
mod tree;
use crate::auth_guidance::{format_no_api_key_found_message, format_no_model_selected_message};
use crate::messages::CodingHooks;
use crate::model_registry::{ModelRegistry, RequestAuth};
use crate::resource_loader::{
    discover_append_system_prompt_file, discover_system_prompt_file, load_project_context_files,
    resolve_prompt_input,
};
use crate::settings::{
    apply_tool_modifiers, get_tool_list_error, is_tool_modifier, SharedSettings,
};
use crate::skills::{load_configured_skills, LoadSkillsOptions, ResourceDiagnostic};
use crate::system_prompt::{
    build_system_prompt, model_update, BuildSystemPromptOptions, PromptExperimentFlags,
    SystemPromptModel,
};
use crate::tools::{
    create_tool, BashToolOptions, ToolsOptions, ALL_TOOL_NAMES, DEFAULT_TOOL_NAMES,
};
use globset::{GlobBuilder, GlobSetBuilder};
pub use ops::*;
use pi_agent::types::{AgentEvent, AgentMessage, QueueMode};
use pi_agent::{Agent, AgentInitialState, AgentOptions, AgentState};
use pi_ai::{ImageContent, Model, ThinkingLevel};
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
pub use tree::*;

/// Which tools `--no-tools` / `--no-builtin-tools` turn off by default.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NoTools {
    All,
    Builtin,
}

/// Everything needed to build a session.
pub struct SessionOptions {
    pub(crate) resource_policy: Option<crate::app::ResourcePolicy>,
    pub session_manager: Option<SessionManager>,
    pub extensions: Option<Arc<ExtensionRunner>>,
    pub prompt_paths: Vec<String>,
    pub no_prompts: bool,
    pub cwd: PathBuf,
    pub agent_dir: PathBuf,
    pub settings: Arc<SharedSettings>,
    pub registry: ModelRegistry,
    pub model: Option<Model>,
    pub thinking_level: ThinkingLevel,
    /// `--tools` (names, patterns, or only `+name`/`-name` modifiers).
    pub tools: Option<Vec<String>>,
    pub exclude_tools: Option<Vec<String>>,
    pub no_tools: Option<NoTools>,
    /// `--system-prompt` (text or a file path).
    pub system_prompt: Option<String>,
    /// `--append-system-prompt` (texts or file paths).
    pub append_system_prompt: Vec<String>,
    pub no_context_files: bool,
    pub no_skills: bool,
    pub skill_paths: Vec<String>,
    /// Project-local files (`.pi/SYSTEM.md`, `.pi/skills`) are used. Trust prompts come with M5.
    pub project_trusted: bool,
}

impl SessionOptions {
    pub fn template(&self) -> Self {
        Self {
            session_manager: None,
            resource_policy: self.resource_policy.clone(),
            extensions: self.extensions.clone(),
            prompt_paths: self.prompt_paths.clone(),
            no_prompts: self.no_prompts,
            cwd: self.cwd.clone(),
            agent_dir: self.agent_dir.clone(),
            settings: self.settings.clone(),
            registry: self.registry.clone(),
            model: self.model.clone(),
            thinking_level: self.thinking_level,
            tools: self.tools.clone(),
            exclude_tools: self.exclude_tools.clone(),
            no_tools: self.no_tools,
            system_prompt: self.system_prompt.clone(),
            append_system_prompt: self.append_system_prompt.clone(),
            no_context_files: self.no_context_files,
            no_skills: self.no_skills,
            skill_paths: self.skill_paths.clone(),
            project_trusted: self.project_trusted,
        }
    }

    pub fn new(
        cwd: PathBuf,
        agent_dir: PathBuf,
        settings: Arc<SharedSettings>,
        registry: ModelRegistry,
    ) -> Self {
        SessionOptions {
            session_manager: None,
            resource_policy: None,
            extensions: None,
            prompt_paths: vec![],
            no_prompts: false,
            cwd,
            agent_dir,
            settings,
            registry,
            model: None,
            thinking_level: ThinkingLevel::Off,
            tools: None,
            exclude_tools: None,
            no_tools: None,
            system_prompt: None,
            append_system_prompt: vec![],
            no_context_files: false,
            no_skills: false,
            skill_paths: vec![],
            project_trusted: false,
        }
    }
}

fn name_matcher(patterns: &[String]) -> impl Fn(&str) -> bool {
    let mut b = GlobSetBuilder::new();
    for p in patterns {
        if let Ok(g) = GlobBuilder::new(p).literal_separator(false).build() {
            b.add(g);
        }
    }
    let set = b
        .build()
        .unwrap_or_else(|_| GlobSetBuilder::new().build().unwrap());
    move |name: &str| set.is_match(name)
}

/// Names of the built-in tools active at start (port of the selection in `createAgentSession`).
pub fn select_tool_names(
    tools: Option<&[String]>,
    exclude: Option<&[String]>,
    no_tools: Option<NoTools>,
    default_tools: Option<Vec<String>>,
) -> Result<Vec<String>, String> {
    if no_tools.is_some() {
        return Ok(vec![]);
    }
    if let Some(t) = tools {
        if let Some(e) = get_tool_list_error(t) {
            return Err(format!("Invalid tools option: {e}"));
        }
    }
    let defaults =
        default_tools.unwrap_or_else(|| DEFAULT_TOOL_NAMES.iter().map(|s| s.to_string()).collect());
    let selected: Vec<String> = match tools {
        // Only `+name`/`-name`: change the defaults instead of replacing them.
        Some(t) if t.iter().any(|e| is_tool_modifier(e)) => apply_tool_modifiers(&defaults, t),
        // An allowlist of names or patterns, matched against the built-in tools.
        Some(t) => {
            let m = name_matcher(t);
            ALL_TOOL_NAMES
                .iter()
                .chain(std::iter::once(&"codemode"))
                .filter(|n| m(n))
                .map(|s| s.to_string())
                .collect()
        }
        None => defaults,
    };
    let excluded = exclude.map(name_matcher);
    Ok(selected
        .into_iter()
        .filter(|n| n == "codemode" || ALL_TOOL_NAMES.contains(&n.as_str()))
        .filter(|n| excluded.as_ref().is_none_or(|m| !m(n)))
        .collect())
}

/// A running coding-agent session.
pub struct AgentSession {
    pub session_manager: Arc<Mutex<SessionManager>>,
    pub extensions: Arc<ExtensionRunner>,
    pub events: SessionEventBus,
    pub skills: Vec<Skill>,
    pub templates: Vec<PromptTemplate>,
    builtin_tools: Vec<pi_agent::ArcTool>,
    run: Arc<RunState>,
    pub agent: Agent,
    pub registry: ModelRegistry,
    pub settings: Arc<SharedSettings>,
    pub cwd: PathBuf,
    pub project_trusted: bool,
    pub agent_dir: PathBuf,
    pub tool_names: Vec<String>,
    /// Problems found while loading resources (skills), for stderr.
    pub diagnostics: Vec<ResourceDiagnostic>,
    pub verification: Arc<crate::verification_tracker::VerificationTracker>,
    batch_diagnostics: Arc<crate::verification_tracker::BatchDiagnosticsRunner>,
    pub telemetry: Arc<crate::telemetry::CacheTelemetry>,
    pub stall: Arc<crate::telemetry::StallTracker>,
    model: Arc<Mutex<Option<Model>>>,
}

impl Drop for AgentSession {
    fn drop(&mut self) {
        if let Ok(manager) = self.session_manager.lock() {
            pi_ai::constrained::cleanup_session(Some(manager.session_id()));
            pi_ai::providers::openai_codex_responses::cleanup_codex_ws_session(
                manager.session_id(),
            );
        }
    }
}

pub(super) fn refresh_model_section(messages: &mut [AgentMessage], model: &Model) {
    if !matches!(messages.first(), Some(AgentMessage::System(_))) {
        return;
    }
    let mut update = model_update(model);
    for message in messages {
        if let AgentMessage::System(system) = message {
            update(system);
        }
    }
}

impl AgentSession {
    pub fn new(o: SessionOptions) -> Result<Self, String> {
        Self::build(o, None)
    }

    // 菜单只更新本会话的偏好，保留修改代数、已诊断批次及队列状态。
    pub(crate) fn build(o: SessionOptions, previous: Option<&Self>) -> Result<Self, String> {
        let settings = o.settings.read();
        let extensions = o.extensions.unwrap_or_else(ExtensionRunner::empty);
        let mut manager = o.session_manager.unwrap_or_else(|| {
            SessionManager::in_memory(&o.cwd.to_string_lossy(), Default::default())
        });
        let session_id = manager.session_id().to_owned();
        // Thinking level is clamped to what the model supports; no model → off.
        let thinking = match &o.model {
            Some(m) => m.clamp_thinking_level(o.thinking_level),
            None => ThinkingLevel::Off,
        };

        // --- tools ---------------------------------------------------------------
        let tool_names = select_tool_names(
            o.tools.as_deref(),
            o.exclude_tools.as_deref(),
            o.no_tools,
            settings.default_tools(),
        )?;
        let current_model = Arc::new(Mutex::new(o.model.clone()));
        let verification = previous.map(|s| s.verification.clone()).unwrap_or_default();
        let tools_options = ToolsOptions {
            bash: BashToolOptions {
                command_prefix: settings.shell_command_prefix(),
                shell_path: settings.shell_path(),
                session_env: None,
                spawn_hook: None,
                verification: Some((
                    verification.clone(),
                    settings.experimental_verification_tracker(),
                )),
            },
            disable_image_resize: !settings.image_auto_resize(),
            image_unsupported_model: None,
            current_model: Some(current_model.clone()),
        };
        let mut tools = tool_names
            .iter()
            .filter(|n| *n != "codemode")
            .map(|n| create_tool(n, &o.cwd, &tools_options).map_err(|e| e.to_string()))
            .collect::<Result<Vec<_>, _>>()?;

        if tool_names.iter().any(|n| n == "codemode") {
            let inline = settings.experimental_codemode_inline_signatures();
            tools.push(Arc::new(crate::codemode::Codemode::new(
                extensions.clone(),
                inline,
                &tool_names,
            )));
        }

        // --- resources: context files, skills, SYSTEM.md -------------------------
        let context_files = if o.no_context_files {
            vec![]
        } else if !o.project_trusted {
            crate::resource_loader::load_context_file_from_dir(&o.agent_dir)
                .into_iter()
                .collect()
        } else {
            load_project_context_files(&o.cwd, &o.agent_dir)
        };
        let mut skill_paths = if o.no_skills {
            vec![]
        } else {
            settings.skill_paths()
        };
        skill_paths.extend(o.skill_paths.iter().cloned());
        let skills = load_configured_skills(
            &LoadSkillsOptions {
                cwd: o.cwd.clone(),
                agent_dir: Some(o.agent_dir.clone()),
                skill_paths,
                include_defaults: !o.no_skills,
                project_trusted: o.project_trusted,
            },
            &crate::tools::path_utils::home_dir(),
            settings.global_settings()["skills"]
                .as_array()
                .map(Vec::as_slice)
                .unwrap_or_default(),
            settings.project_settings()["skills"]
                .as_array()
                .map(Vec::as_slice)
                .unwrap_or_default(),
        );
        let system_source = o
            .system_prompt
            .clone()
            .or_else(|| discover_system_prompt_file(&o.cwd, &o.agent_dir, o.project_trusted));
        let custom_prompt = resolve_prompt_input(system_source.as_deref(), "system prompt");
        let append_sources = if o.append_system_prompt.is_empty() {
            discover_append_system_prompt_file(&o.cwd, &o.agent_dir, o.project_trusted)
                .into_iter()
                .collect()
        } else {
            o.append_system_prompt.clone()
        };
        let append: Vec<String> = append_sources
            .iter()
            .filter_map(|s| resolve_prompt_input(Some(s), "append system prompt"))
            .collect();

        let mut prompt = BuildSystemPromptOptions::new(o.cwd.display().to_string());
        prompt.custom_prompt = custom_prompt;
        prompt.selected_tools = tool_names.clone();
        prompt.append_system_prompt = append.join("\n\n");
        prompt.context_files = context_files;
        prompt.skills = skills.skills.clone();
        let mut prompt_paths = if o.no_prompts {
            vec![]
        } else {
            settings.prompt_template_paths()
        };
        prompt_paths.extend(o.prompt_paths);
        let templates = load_prompt_templates(&LoadPromptTemplatesOptions {
            cwd: o.cwd.clone(),
            agent_dir: o.agent_dir.clone(),
            prompt_paths,
            include_defaults: !o.no_prompts,
            project_trusted: o.project_trusted,
        });
        prompt.model = o.model.as_ref().map(SystemPromptModel::from);
        prompt.experimental = PromptExperimentFlags {
            parallel_prompt_rules: settings.experimental_parallel_prompt_rules(),
            search_prompt_rules: settings.experimental_search_prompt_rules(),
            codemode_inline_signatures: settings.experimental_codemode_inline_signatures(),
        };
        let prompt = prompt.with_builtin_tool_contributions(false);
        let system_prompt = build_system_prompt(&prompt).map_err(|e| e.to_string())?;
        let declarations: Vec<_> = tools.iter().map(|t| t.to_tool()).collect();
        manager.base_system =
            pi_ai::transcript::create_initial_system_message(&system_prompt, &declarations);
        let mut messages = manager.build_session_context().messages;
        let session_manager = Arc::new(Mutex::new(manager));
        if let Some(model) = &o.model {
            refresh_model_section(&mut messages, model);
        }

        // --- the agent ------------------------------------------------------------
        let queue_mode = |s: String| {
            if s == "all" {
                QueueMode::All
            } else {
                QueueMode::OneAtATime
            }
        };
        let stream_options = pi_ai::StreamOptions {
            session_id: Some(session_id.clone()),
            timeout: settings
                .provider_timeout_ms()
                .map(std::time::Duration::from_millis),
            thinking_budgets: settings.thinking_budgets(),
            transport: pi_ai::Transport::parse(&settings.transport()),
            codex_zstd: settings.experimental_codex_zstd(),
            ..Default::default()
        };
        let block_images = settings.block_images();
        let events = SessionEventBus::default();
        let run = previous.map(|s| s.run.clone()).unwrap_or_default();
        let batch_diagnostics = previous
            .map(|s| s.batch_diagnostics.clone())
            .unwrap_or_else(|| {
                Arc::new(crate::verification_tracker::BatchDiagnosticsRunner::new(
                    o.cwd.clone(),
                    o.project_trusted,
                    o.settings.clone(),
                    verification.clone(),
                ))
            });
        let telemetry = Arc::new(crate::telemetry::CacheTelemetry::new(
            o.settings.clone(),
            &o.agent_dir,
            &session_id,
        ));
        let stall = Arc::new(crate::telemetry::StallTracker::new());
        let agent = Agent::new(AgentOptions {
            initial_state: AgentInitialState {
                system_prompt,
                model: o.model.clone(),
                thinking_level: thinking,
                tools: tools.clone(),
                messages,
            },
            hooks: Arc::new(CodingHooks {
                extensions: extensions.clone(),
                block_images,
                compactor: None,
                settings: Some(o.settings.clone()),
                verification: Some(verification.clone()),
                batch_diagnostics: Some(batch_diagnostics.clone()),
                telemetry: Some(telemetry.clone()),
                stall: Some(stall.clone()),
            }),
            stream_options,
            steering_mode: queue_mode(settings.steering_mode()),
            follow_up_mode: queue_mode(settings.follow_up_mode()),
            ..Default::default()
        });
        let compactor = Arc::new(AutoCompactor {
            agent: agent.downgrade(),
            session_manager: session_manager.clone(),
            registry: o.registry.clone(),
            settings: o.settings.clone(),
            events: events.clone(),
            run: run.clone(),
            model: current_model.clone(),
            telemetry: telemetry.clone(),
        });
        agent.set_hooks(Arc::new(CodingHooks {
            extensions: extensions.clone(),
            block_images,
            compactor: Some(compactor),
            settings: Some(o.settings.clone()),
            verification: Some(verification.clone()),
            batch_diagnostics: Some(batch_diagnostics.clone()),
            telemetry: Some(telemetry.clone()),
            stall: Some(stall.clone()),
        }));

        drop(settings);
        let sm = session_manager.clone();
        agent.subscribe(move |event| {
            if let AgentEvent::MessageEnd { message } = event {
                sm.lock().unwrap().record_message(message.clone());
            }
        });
        let session = AgentSession {
            agent,
            registry: o.registry,
            settings: o.settings,
            extensions,
            session_manager,
            events,
            run,
            builtin_tools: tools,
            skills: skills.skills,
            templates: templates.templates,
            cwd: o.cwd,
            agent_dir: o.agent_dir,
            project_trusted: o.project_trusted,
            tool_names,
            diagnostics: skills
                .diagnostics
                .into_iter()
                .chain(templates.diagnostics)
                .collect(),
            verification,
            batch_diagnostics,
            telemetry,
            stall,
            model: current_model,
        };
        if o.no_tools != Some(NoTools::All) {
            session.refresh_extension_tools();
        }
        if let Some(old) = previous {
            // 保留扩展主动选取的工具，只增减本次菜单变更的内置工具。
            let mut active = old.tool_names_active();
            active
                .retain(|name| !old.tool_names.contains(name) || session.tool_names.contains(name));
            for name in &session.tool_names {
                if !old.tool_names.contains(name) && !active.contains(name) {
                    active.push(name.clone());
                }
            }
            session.set_active_tools(&active);
            session.forward_extension_events();
        }
        Ok(session)
    }

    pub(crate) fn save_status(&self) -> Result<(), String> {
        self.session_manager.lock().unwrap().save_status()
    }

    pub async fn check_saved(&self) -> Result<(), String> {
        let barrier = self.session_manager.lock().unwrap().save_barrier(false);
        barrier.await.map(|_| ())
    }

    // 元数据可能紧跟在同步 agent_end 之后，必须排在已入队消息之后提交。
    pub(crate) async fn edit_session<T: Send + 'static>(
        &self,
        edit: impl FnOnce(&mut SessionManager) -> Result<T, String> + Send + 'static,
    ) -> Result<T, String> {
        self.check_saved().await?;
        let sm = self.session_manager.clone();
        tokio::task::spawn_blocking(move || edit(&mut sm.lock().unwrap()))
            .await
            .map_err(|e| e.to_string())?
    }

    pub async fn retry_save(&self) -> Result<(), String> {
        let barrier = self.session_manager.lock().unwrap().save_barrier(true);
        let recovered = barrier.await?;
        if recovered {
            self.refresh_context();
        }
        Ok(())
    }

    pub fn model(&self) -> Option<Model> {
        self.model.lock().unwrap().clone()
    }

    pub fn state(&self) -> AgentState {
        self.agent.state()
    }

    pub fn messages(&self) -> Vec<AgentMessage> {
        self.agent.messages()
    }

    pub fn subscribe(&self, listener: impl Fn(&AgentEvent) + Send + Sync + 'static) -> u64 {
        self.agent.subscribe(listener)
    }

    /// Fail fast when no model is selected or its provider has no auth (`_validateModelAndAuth`).
    async fn validate_model_and_auth(&self) -> Result<Model, String> {
        let model = self.model().ok_or_else(format_no_model_selected_message)?;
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

    /// 解析后只返回本次运行的请求快照，不向共享 Agent 写入凭据。
    async fn request_snapshot(
        &self,
        model: &Model,
        cancel: &pi_ai::CancellationToken,
    ) -> Result<pi_agent::RunRequest, String> {
        self.registry.ensure_fresh(&model.provider).await?;
        match self.registry.request_auth_async(model).await {
            RequestAuth::Err(e) => Err(e),
            RequestAuth::Ok {
                api_key,
                headers,
                base_url,
            } => {
                let mut m = model.clone();
                if let Some(url) = base_url {
                    m.base_url = url;
                }
                Ok(self.agent.bind_request(m, |o| {
                    o.cancel = cancel.clone();
                    o.api_key = api_key;
                    o.headers = headers.into_iter().map(|(k, v)| (k, Some(v))).collect();
                }))
            }
        }
    }

    pub(crate) fn stop_background_work(&self) {
        self.run.shutdown.cancel();
        self.abort();
        self.abort_bash();
    }

    pub fn abort(&self) {
        if let Some(cancel) = self.run.dispatch_cancel.lock().unwrap().as_ref() {
            cancel.cancel();
        }
        self.abort_retry();
        if let Some(c) = &*self.run.compaction_cancel.lock().unwrap() {
            c.cancel();
        }
        self.agent.abort();
    }

    pub async fn wait_for_idle(&self) {
        // 包括首个 Agent 调用之前的鉴权、压缩和扩展钩子。
        let _guard = self.run.busy.lock().await;
        self.agent.wait_for_idle().await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(s: &[&str]) -> Vec<String> {
        s.iter().map(|x| x.to_string()).collect()
    }

    #[tokio::test]
    async fn failed_save_stops_turn_and_retries_in_order() {
        use pi_ai::providers::faux::FauxResponse;
        let (s, _, dir) = crate::extensions::tests::session_with(
            ExtensionRunner::empty(),
            vec![FauxResponse::text("one"), FauxResponse::text("two")],
        );
        let store = dir.path().join("sessions");
        std::fs::write(&store, b"blocked").unwrap();
        *s.session_manager.lock().unwrap() = SessionManager::create(
            dir.path().to_str().unwrap(),
            Some(&store),
            Default::default(),
        )
        .unwrap();
        let err = s.prompt("first", vec![]).await.unwrap_err();
        assert!(err.contains("未保存"), "{err}");
        assert!(s.compact(None).await.unwrap_err().contains("未保存"));
        std::fs::remove_file(&store).unwrap();
        s.prompt("second", vec![]).await.unwrap();
        let sm = s.session_manager.lock().unwrap();
        let saved = SessionManager::open_readonly(sm.session_file().unwrap()).unwrap();
        assert_eq!(saved.entries(), sm.entries());
        assert_eq!(
            saved
                .entries()
                .iter()
                .filter(|e| matches!(e.message(), Some(AgentMessage::User(_))))
                .count(),
            2
        );
    }

    #[tokio::test]
    async fn image_hint_tracks_switches_without_changing_previous_results() {
        let (s, _, dir) = crate::extensions::tests::session_with(ExtensionRunner::empty(), vec![]);
        image::DynamicImage::new_rgb8(2, 2)
            .save(dir.path().join("a.png"))
            .unwrap();
        let tool = s.builtin_tools.iter().find(|t| t.name() == "read").unwrap();
        let read = || {
            tool.execute(
                "1",
                serde_json::json!({"path":"a.png"}),
                tokio_util::sync::CancellationToken::new(),
                Arc::new(|_| {}),
            )
        };
        let mut model = s.model().unwrap();
        model.id = "text-only".into();
        model.input = vec!["text".into()];
        s.set_model(model.clone()).unwrap();
        let previous = read().await.unwrap();
        model.id = "multimodal".into();
        model.input.push("image".into());
        s.set_model(model).unwrap();
        s.refresh_context();
        assert!(read()
            .await
            .unwrap()
            .details
            .get("imageUnsupportedByModel")
            .is_none());
        assert_eq!(previous.details["imageUnsupportedByModel"], "text-only");
    }

    #[tokio::test]
    async fn batch_11_cannot_switch_model_after_acceptance() {
        use pi_ai::providers::faux::FauxResponse;
        let (s, _, _dir) = crate::extensions::tests::session_with(
            ExtensionRunner::empty(),
            vec![FauxResponse::text("ok")],
        );
        let initial = s.model().unwrap();
        let other = Model::new("other", "faux", "other", "");
        s.prompt_with("test", vec![], None, |_| {
            assert!(s.set_model(other.clone()).is_err());
            assert!(s.cycle_model().is_err());
        })
        .await
        .unwrap();
        assert_eq!(s.model().unwrap().provider, initial.provider);
        s.set_model(other).unwrap();
    }

    #[tokio::test]
    async fn batch_11_run_uses_bound_request_even_if_agent_defaults_change() {
        use pi_ai::provider::ApiProvider;
        use pi_ai::providers::faux::FauxResponse;
        let (s, faux, _dir) = crate::extensions::tests::session_with(
            ExtensionRunner::empty(),
            vec![FauxResponse::text("ok")],
        );
        let initial = s.model().unwrap();
        s.agent.set_stream_fn(Arc::new(move |m, c, o| {
            assert_eq!(m.provider, initial.provider);
            assert_eq!(m.base_url, initial.base_url);
            assert!(!o.headers.contains_key("x-later"));
            faux.stream(m, c, o)
        }));
        s.prompt_with("test", vec![], None, |_| {
            s.agent.set_model(Model::new(
                "other",
                "faux",
                "other",
                "https://example.invalid",
            ));
            s.agent.update_stream_options(|o| {
                o.headers.insert("x-later".into(), Some("changed".into()));
            });
        })
        .await
        .unwrap();
    }

    #[test]
    fn batch_11_tool_only_history_preserves_base_through_refresh_and_compaction() {
        use crate::{auth_storage::AuthStorage, settings::SettingsManager};
        use pi_ai::{SystemMessage, ToolReference};
        let dir = tempfile::tempdir().unwrap();
        let mut manager = SessionManager::in_memory(".", Default::default());
        manager
            .append_message(AgentMessage::System(SystemMessage {
                tools_removed: Some(vec![ToolReference {
                    name: "bash".into(),
                }]),
                ..Default::default()
            }))
            .unwrap();
        let mut o = SessionOptions::new(
            dir.path().into(),
            dir.path().join("agent"),
            Arc::new(SharedSettings::new(SettingsManager::in_memory(
                serde_json::json!({}),
            ))),
            ModelRegistry::new(Arc::new(AuthStorage::in_memory(Default::default())), None),
        );
        o.model = Some(Model::new("current", "faux", "faux", ""));
        o.system_prompt = Some("base-marker".into());
        o.session_manager = Some(manager);
        let s = AgentSession::new(o).unwrap();
        let check = || {
            assert_eq!(s.agent.system_prompt().matches("base-marker").count(), 1);
            let messages = s.messages();
            let tools = pi_ai::transcript::get_current_tools(
                messages.iter().filter_map(AgentMessage::as_system),
            );
            assert!(tools.iter().any(|t| t.name == "read"));
            assert!(!tools.iter().any(|t| t.name == "bash"));
        };
        check();
        s.refresh_context();
        check();
        s.session_manager
            .lock()
            .unwrap()
            .append_compaction("summary", None, 42, None, None, None)
            .unwrap();
        s.refresh_context();
        check();
    }

    #[test]
    fn switched_model_survives_context_refresh() {
        let (s, _, _dir) = crate::extensions::tests::session_with(ExtensionRunner::empty(), vec![]);
        let original = s.agent.system_prompt();
        let mut model = Model::new("new-model", "faux", "new-provider", "");
        model.name = "New model".into();
        s.set_model(model).unwrap();
        for _ in 0..2 {
            let text = s.agent.system_prompt();
            assert_ne!(text, original);
            assert_eq!(text.matches("<model>").count(), 1);
            assert!(text.contains("New model (id: new-model, provider: new-provider)"));
            s.refresh_context();
        }
    }

    #[test]
    fn restored_model_keeps_extension_sections_and_tool_deltas() {
        use crate::{auth_storage::AuthStorage, settings::SettingsManager};
        use pi_ai::{MessageContent, SystemMessage, ToolReference};
        let dir = tempfile::tempdir().unwrap();
        let mut manager = SessionManager::in_memory(".", Default::default());
        let old = SystemMessage {
            content: MessageContent::Text("custom".into()),
            sections: Some(
                [
                    ("model".into(), Some("<model>old</model>".into())),
                    ("extra".into(), Some("keep".into())),
                ]
                .into_iter()
                .collect(),
            ),
            ..Default::default()
        };
        manager.append_message(AgentMessage::System(old)).unwrap();
        manager
            .append_compaction("summary", None, 42, None, None, None)
            .unwrap();
        let delta = SystemMessage {
            content: MessageContent::Text("extension".into()),
            tools_removed: Some(vec![ToolReference {
                name: "gone".into(),
            }]),
            tools_added: Some(vec![serde_json::from_value(
                serde_json::json!({"name":"kept","description":"test","parameters":{}}),
            )
            .unwrap()]),
            ..Default::default()
        };
        manager
            .append_message(AgentMessage::System(delta.clone()))
            .unwrap();
        let mut o = SessionOptions::new(
            dir.path().into(),
            dir.path().join("agent"),
            Arc::new(SharedSettings::new(SettingsManager::in_memory(
                serde_json::json!({}),
            ))),
            ModelRegistry::new(Arc::new(AuthStorage::in_memory(Default::default())), None),
        );
        o.model = Some(Model::new("current", "faux", "faux", ""));
        o.session_manager = Some(manager);
        let s = AgentSession::new(o).unwrap();
        for name in ["current", "next"] {
            if name == "next" {
                s.set_model(Model::new(name, "faux", "faux", "")).unwrap();
            }
            for _ in 0..2 {
                let text = s.agent.system_prompt();
                for part in ["custom", "keep", "extension", name] {
                    assert!(text.contains(part), "{text}");
                }
                assert!(!text.contains("old"));
                assert_eq!(text.matches("<model>").count(), 1);
                assert!(s.messages().contains(&AgentMessage::System(delta.clone())));
                s.refresh_context();
            }
        }
        let ctx = s.session_manager.lock().unwrap().build_session_context();
        assert!(ctx.messages[0]
            .as_system()
            .unwrap()
            .sections
            .as_ref()
            .unwrap()["model"]
            .as_ref()
            .unwrap()
            .contains("old"));
    }

    #[test]
    fn tool_selection() {
        assert_eq!(
            select_tool_names(None, None, None, None).unwrap(),
            v(&["read", "bash", "edit", "write"])
        );
        assert_eq!(
            select_tool_names(Some(&v(&["+grep", "-bash"])), None, None, None).unwrap(),
            v(&["read", "edit", "write", "grep"])
        );
        assert_eq!(
            select_tool_names(Some(&v(&["read", "g*"])), Some(&v(&["grep"])), None, None).unwrap(),
            v(&["read"])
        );
        assert!(select_tool_names(None, None, Some(NoTools::All), None)
            .unwrap()
            .is_empty());
        assert!(
            select_tool_names(Some(&v(&["+codemode"])), None, Some(NoTools::All), None)
                .unwrap()
                .is_empty()
        );
    }
}
