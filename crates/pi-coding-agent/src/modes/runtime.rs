use crate::session::{AgentSession, SessionOptions};
use crate::session_manager::{NewSessionOptions, SessionManager};
use pi_ai::ThinkingLevel;
use std::sync::{Arc, Mutex};

type Binder = dyn Fn(&Arc<AgentSession>) -> (u64, u64) + Send + Sync;

/// The current session plus what is needed to replace it (new, switch, fork).
pub struct SessionRuntime {
    template: Mutex<SessionOptions>,
    binder: Box<Binder>,
    session: Mutex<Arc<AgentSession>>,
    /// Listener ids on the current session (agent, session events).
    subscriptions: Mutex<(u64, u64)>,
}

impl SessionRuntime {
    pub fn new(
        template: SessionOptions,
        session: AgentSession,
        binder: impl Fn(&Arc<AgentSession>) -> (u64, u64) + Send + Sync + 'static,
    ) -> Arc<Self> {
        let rt = Arc::new(SessionRuntime {
            template: Mutex::new(template),
            binder: Box::new(binder),
            session: Mutex::new(Arc::new(session)),
            subscriptions: Mutex::new((0, 0)),
        });
        rt.bind();
        rt
    }

    pub fn session(&self) -> Arc<AgentSession> {
        self.session.lock().unwrap().clone()
    }

    pub(crate) fn selected_tools(
        &self,
        defaults: Option<Vec<String>>,
    ) -> Result<Vec<String>, String> {
        let o = self.template.lock().unwrap();
        crate::session::select_tool_names(
            o.tools.as_deref(),
            o.exclude_tools.as_deref(),
            o.no_tools,
            defaults,
        )
    }

    /// Forward the current session's events to stdout.
    fn bind(&self) {
        let s = self.session();
        s.extensions.bind_session(&s);
        *self.subscriptions.lock().unwrap() = (self.binder)(&s);
    }

    /// Swap in a session built on `sm`. The model and thinking level come from the session
    /// file when it has them (and auth exists), else from the current session.
    fn replace(&self, sm: SessionManager) -> Result<(), String> {
        let options = self.template.lock().unwrap().template();
        self.replace_with(sm, options, || Ok(()))
    }

    fn replace_with(
        &self,
        sm: SessionManager,
        mut o: SessionOptions,
        publish: impl FnOnce() -> Result<(), String>,
    ) -> Result<(), String> {
        let old = self.session();
        let ctx = sm.build_session_context();
        let restored = ctx.model.as_ref().and_then(|r| {
            old.registry
                .find(&r.provider, &r.model_id)
                .filter(|m| old.registry.has_configured_auth(&m.provider))
        });
        o.model = restored.or_else(|| old.model());
        o.thinking_level = if ctx.messages.is_empty() {
            old.thinking_level()
        } else {
            ThinkingLevel::parse(&ctx.thinking_level).unwrap_or_else(|| old.thinking_level())
        };
        o.cwd = std::path::PathBuf::from(sm.cwd());
        o.session_manager = Some(sm);
        let template = o.template();
        let new = AgentSession::new(o)?;
        old.session_manager.lock().unwrap().check_saved()?;
        publish()?;
        self.install(template, new);
        Ok(())
    }

    fn install(&self, template: SessionOptions, new: AgentSession) {
        let old = self.session();
        // 构造失败时旧会话必须仍可接收事件。
        old.abort();
        old.abort_bash();
        *self.template.lock().unwrap() = template;
        let (a, b) = *self.subscriptions.lock().unwrap();
        old.agent.unsubscribe(a);
        old.events.unsubscribe(b);
        *self.session.lock().unwrap() = Arc::new(new);
        self.bind();
    }

    pub(crate) async fn apply_menu_settings(&self) -> Result<(), String> {
        let old = self.session();
        old.check_saved().await?;
        let mut options = self.template.lock().unwrap().template();
        options.model = old.model();
        options.thinking_level = old.thinking_level();
        options.extensions = Some(old.extensions.clone());
        options.settings = old.settings.clone();
        let template = options.template();
        let current = old.session_manager.lock().unwrap();
        if let Some(path) = current.session_file() {
            if path.try_exists().map_err(|e| e.to_string())? {
                let header =
                    crate::session_manager::read_session_header(path).ok_or("无法读取会话头")?;
                if header.id != current.session_id() || header.cwd != current.header().cwd {
                    return Err("会话文件已被替换".into());
                }
            }
        }
        options.session_manager = Some(current.reload_snapshot());
        drop(current);
        let new = AgentSession::build(options, Some(&old))?;
        let (steering, follow_up) = old.agent.take_all_queued();
        for msg in steering {
            new.agent.steer(msg)?;
        }
        for msg in follow_up {
            new.agent.follow_up(msg)?;
        }
        self.install(template, new);
        Ok(())
    }

    pub async fn new_session(&self, parent_session: Option<String>) -> Result<(), String> {
        let s = self.session();
        s.check_saved().await?;
        let (persisted, dir, cwd) = {
            let sm = s.session_manager.lock().unwrap();
            (
                sm.is_persisted(),
                sm.custom_session_dir().map(|p| p.to_path_buf()),
                sm.cwd().to_string(),
            )
        };
        let opts = NewSessionOptions {
            id: None,
            parent_session,
        };
        let sm = if persisted {
            SessionManager::create(&cwd, dir.as_deref(), opts)?
        } else {
            let mut sm = SessionManager::in_memory(&cwd, Default::default());
            sm.new_session(opts)?;
            sm
        };
        self.replace(sm)
    }

    pub async fn reload(&self) -> Result<(), String> {
        let session = self.session();
        session.retry_save().await?;
        let sm = {
            let current = session.session_manager.lock().unwrap();
            match current.session_file() {
                Some(path) if path.try_exists().map_err(|e| e.to_string())? => {
                    // 普通 open 会把空文件初始化为新会话。重载不能改写损坏或被替换的文件。
                    let header = crate::session_manager::read_session_header(path)
                        .ok_or_else(|| "无法读取会话头，已保留原会话".to_string())?;
                    if header.id != current.session_id() || header.cwd != current.header().cwd {
                        return Err("会话文件已被替换，已取消重载".into());
                    }
                    let mut reopened =
                        SessionManager::open(path, current.custom_session_dir(), None)?;
                    // 无摘要树导航只改变内存中的叶节点，并不会追加 JSONL 记录。
                    match current.leaf_id() {
                        Some(id) => reopened.branch_from(id)?,
                        None => reopened.reset_leaf(),
                    }
                    reopened
                }
                _ => current.reload_snapshot(),
            }
        };
        self.activate(sm, true, || Ok(())).await
    }

    async fn activate(
        &self,
        mut sm: SessionManager,
        reload: bool,
        publish: impl FnOnce() -> Result<(), String>,
    ) -> Result<(), String> {
        let old = self.session();
        let mut o = self.template.lock().unwrap().template();
        let target = std::path::PathBuf::from(sm.cwd());
        let policy = o.resource_policy.clone();
        let disabled = policy.as_ref().is_none_or(|p| p.no_project);
        let changed = crate::trust::restored_settings(&o.agent_dir, &old.cwd, &target, disabled)?;
        let refresh = reload || changed.is_some();
        if let Some((trusted, settings)) = changed {
            o.project_trusted = trusted;
            o.cwd = target;
            o.extensions = None;
            o.prompt_paths.clear();
            o.skill_paths.clear();
            let dir = policy
                .as_ref()
                .and_then(|p| p.session_dir.clone())
                .or_else(|| settings.session_dir().map(Into::into));
            sm.set_storage(dir);
            o.settings = Arc::new(crate::settings::SharedSettings::new(settings));
        } else if reload {
            let mut settings = o.settings.read().clone();
            settings.reload();
            o.settings = Arc::new(crate::settings::SharedSettings::new(settings));
        }
        if let Some(p) = policy.filter(|_| refresh) {
            p.load(&mut o).await;
        }
        let candidate = o.extensions.clone();
        if let Err(e) = self.replace_with(sm, o, publish) {
            if let Some(runner) = candidate.filter(|r| !Arc::ptr_eq(r, &old.extensions)) {
                runner.shutdown().await;
            }
            return Err(e);
        }
        let new = self.session();
        if !Arc::ptr_eq(&new.extensions, &old.extensions) {
            old.extensions.shutdown().await;
        }
        new.start_extensions(if reload { "reload" } else { "resume" })
            .await;
        Ok(())
    }

    pub async fn import_session(
        &self,
        src: &std::path::Path,
        dest: &std::path::Path,
    ) -> Result<(), String> {
        let (sm, tmp) = {
            let session = self.session();
            session.check_saved().await?;
            let current = session.session_manager.lock().unwrap();
            SessionManager::stage_import(src, dest, current.custom_session_dir())?
        };
        self.activate(sm, false, move || {
            tmp.persist_noclobber(dest).map_err(|e| e.to_string())
        })
        .await
    }

    pub async fn switch_session(&self, path: &str) -> Result<(), String> {
        self.session().check_saved().await?;
        let dir = self
            .session()
            .session_manager
            .lock()
            .unwrap()
            .custom_session_dir()
            .map(|p| p.to_path_buf());
        let sm = SessionManager::resume(std::path::Path::new(path), dir.as_deref())?;
        self.activate(sm, false, || Ok(())).await
    }

    /// Fork before a user message (`at == false`, returns its text) or at an entry (clone).
    pub async fn fork(&self, entry_id: &str, at: bool) -> Result<Option<String>, String> {
        let s = self.session();
        s.check_saved().await?;
        let (target, selected, persisted, file, dir, cwd) = {
            let sm = s.session_manager.lock().unwrap();
            let e = sm
                .entry(entry_id)
                .ok_or_else(|| "Invalid entry ID for forking".to_string())?;
            let (target, selected) = if at {
                (Some(e.id.clone()), None)
            } else {
                match e.message() {
                    Some(pi_agent::types::AgentMessage::User(u)) => {
                        (e.parent_id.clone(), Some(u.content.text()))
                    }
                    _ => return Err("Invalid entry ID for forking".into()),
                }
            };
            (
                target,
                selected,
                sm.is_persisted(),
                sm.session_file().map(|p| p.to_path_buf()),
                sm.custom_session_dir().map(|p| p.to_path_buf()),
                sm.cwd().to_string(),
            )
        };
        let new_opts = |parent: Option<&std::path::Path>| NewSessionOptions {
            id: None,
            parent_session: parent.map(|p| p.to_string_lossy().into_owned()),
        };
        let sm = if persisted {
            let file = file.ok_or("Persisted session is missing a session file")?;
            match &target {
                None => SessionManager::create(&cwd, dir.as_deref(), new_opts(Some(&file)))?,
                Some(leaf) => {
                    if !file.exists() {
                        return Err(
                            "This session has not been saved yet. Send a message before cloning or forking it.".into(),
                        );
                    }
                    let mut sm = SessionManager::open(&file, dir.as_deref(), Some(&cwd))?;
                    sm.create_branched_session(leaf)?
                        .ok_or("Failed to create forked session")?;
                    sm
                }
            }
        } else {
            // In-memory: rebuild from the current entries.
            let mut sm = std::mem::replace(
                &mut *s.session_manager.lock().unwrap(),
                SessionManager::in_memory(&cwd, Default::default()),
            );
            match &target {
                None => {
                    sm.new_session(new_opts(None))?;
                }
                Some(leaf) => {
                    sm.create_branched_session(leaf)?;
                }
            }
            sm
        };
        self.replace(sm)?;
        Ok(selected)
    }
}
