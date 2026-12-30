//! CLI entry point and startup shared by all modes.

use crate::auth_storage::AuthStorage;
use crate::cli::args::{Args, Mode, SelfUpdateArgs};
use crate::cli::file_processor::process_files;
use crate::cli::initial_message::build_initial_message;
use crate::cli::list_models::list_models;
use crate::config::{get_agent_dir, ENV_AGENT_DIR};
use crate::extensions::{loader, ExtensionRunner};
use crate::mcp::{McpExtension, McpOptions};
use crate::model_registry::ModelRegistry;
use crate::model_resolver::{
    find_initial_model, pick_scoped_model, resolve_cli_model, resolve_model_scope, ScopedModel,
    DEFAULT_THINKING_LEVEL,
};
use crate::modes::print_mode::{run_print_mode, PrintModeOptions, PrintOutput};
use crate::session::{AgentSession, NoTools, SessionOptions};
use crate::session_manager::SessionManager;
use crate::settings::SettingsManager;
use crate::settings::SharedSettings;
use clap::Parser;
use pi_ai::ThinkingLevel;
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Process-level facts the run depends on (injectable for tests).
pub struct Env {
    pub cwd: PathBuf,
    pub stdin_is_tty: bool,
    pub stdout_is_tty: bool,
}

impl Env {
    pub fn current() -> Self {
        Env {
            cwd: std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
            stdin_is_tty: std::io::stdin().is_terminal(),
            stdout_is_tty: std::io::stdout().is_terminal(),
        }
    }
}

fn read_piped_stdin(is_tty: bool) -> anyhow::Result<Option<String>> {
    if is_tty {
        return Ok(None);
    }
    let bytes =
        crate::input_limits::read_bytes(std::io::stdin().lock(), crate::input_limits::INPUT_BYTES)?;
    let t = std::str::from_utf8(&bytes)?.trim();
    Ok((!t.is_empty()).then(|| t.to_string()))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AppMode {
    Interactive,
    Print,
    Json,
    Rpc,
}

/// Run `pi` with `args` (without the program name). Returns the exit code.
pub async fn run(args: Vec<String>, env: Env) -> i32 {
    if args.first().is_some_and(|s| s == "uninstall") {
        return crate::uninstall::run(&args[1..], &env);
    }
    let guard = |exclusive| {
        std::env::current_exe()
            .map_err(anyhow::Error::from)
            .and_then(|p| crate::uninstall::installation_lock(&p, exclusive))
    };
    if args.first().map(String::as_str) == Some("self-update") {
        let parsed = match SelfUpdateArgs::try_parse_from(
            std::iter::once("pi-rs self-update".to_owned()).chain(args.into_iter().skip(1)),
        ) {
            Ok(parsed) => parsed,
            Err(e) => return cli_error(e),
        };
        if let Some(d) = &parsed.agent_dir {
            std::env::set_var(
                ENV_AGENT_DIR,
                crate::tools::path_utils::resolve_path(&d.to_string_lossy(), &env.cwd),
            );
        }
        let _guard = match guard(!parsed.check) {
            Ok(g) => g,
            Err(e) => {
                eprintln!("{e}");
                return 1;
            }
        };
        crate::self_update::cleanup_old_binary().await;
        let agent_dir = get_agent_dir();
        return crate::self_update::run_cli(
            crate::self_update::SelfUpdateOptions {
                check_only: parsed.check,
                tag: parsed.tag,
                force: parsed.force,
            },
            &agent_dir,
        )
        .await;
    }
    let _guard = match guard(false) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };
    crate::self_update::cleanup_old_binary().await;
    let mut parsed = match Args::try_parse_from(std::iter::once("pi-rs".to_owned()).chain(args)) {
        Ok(parsed) => parsed,
        Err(e) if e.kind() == clap::error::ErrorKind::DisplayVersion => {
            println!("{}", crate::config::VERSION);
            return 0;
        }
        Err(e) => return cli_error(e),
    };
    if let Some(d) = &parsed.agent_dir {
        std::env::set_var(
            ENV_AGENT_DIR,
            crate::tools::path_utils::resolve_path(&d.to_string_lossy(), &env.cwd),
        );
    }
    if let Some(path) = &parsed.export {
        return match crate::export_html::export_from_file(
            path,
            parsed.messages.first().map(String::as_str),
            &env.cwd,
        ) {
            Ok(out) => {
                println!("Exported to: {}", out.display());
                0
            }
            Err(e) => {
                eprintln!("{e}");
                1
            }
        };
    }
    let cwd = env.cwd.clone();
    let agent_dir = get_agent_dir();
    let mut settings = SettingsManager::for_project(&cwd, Some(&agent_dir), false);
    if !parsed.print
        && parsed.mode.is_none()
        && matches!(
            parsed.messages.first().map(String::as_str),
            Some("install" | "remove" | "list" | "update")
        )
    {
        if parsed.local {
            if parsed.no_project {
                eprintln!("--local conflicts with --no-project");
                return 1;
            }
            settings = SettingsManager::create(&cwd, Some(&agent_dir));
        }
        return match crate::packages::command(
            &parsed.messages,
            parsed.local,
            &cwd,
            &agent_dir,
            &mut settings,
        )
        .await
        {
            Ok(()) => 0,
            Err(e) => {
                eprintln!("{e}");
                1
            }
        };
    }
    let (file_args, messages): (Vec<_>, _) = parsed
        .messages
        .into_iter()
        .partition(|s| s.starts_with('@'));
    let file_args: Vec<_> = file_args.into_iter().map(|s| s[1..].to_owned()).collect();
    parsed.messages = messages;
    let app_mode = match parsed.mode {
        Some(Mode::Rpc) => AppMode::Rpc,
        Some(Mode::Json) => AppMode::Json,
        _ if parsed.print || !env.stdin_is_tty || !env.stdout_is_tty => AppMode::Print,
        _ => AppMode::Interactive,
    };
    if parsed.resume && app_mode != AppMode::Interactive {
        eprintln!("Error: --resume requires interactive mode. Use --continue or --session <id|path> instead.");
        return 1;
    }
    if app_mode == AppMode::Rpc && !file_args.is_empty() {
        eprintln!("Error: @file arguments are not supported in RPC mode");
        return 1;
    }

    // --- settings, auth, models ------------------------------------------------------
    for e in &settings.errors {
        eprintln!("Warning: {e}");
    }
    let auth = Arc::new(AuthStorage::create(Some(agent_dir.join("auth.json"))));
    if parsed.messages.first().is_some_and(|s| s == "login")
        && !parsed.print
        && parsed.mode.is_none()
    {
        if parsed.messages.len() != 2 {
            eprintln!(
                "Usage: pi-rs login <provider> ({})",
                crate::oauth::PROVIDERS
            );
            return 1;
        }
        return match crate::oauth::login(&auth, &parsed.messages[1], |msg| eprintln!("{msg}")).await
        {
            Ok(()) => {
                println!("Logged in to {}", parsed.messages[1]);
                0
            }
            Err(e) => {
                eprintln!("Login failed: {e}");
                1
            }
        };
    }
    let registry = ModelRegistry::new(auth, Some(agent_dir.join("models.json")));
    if let Some(e) = registry.error() {
        eprintln!("Warning: {e}");
    }

    if let Some(lm) = &parsed.list_models {
        list_models(&registry, (!lm.is_empty()).then_some(lm.as_str()));
        return 0;
    }
    let mut trusted = !parsed.no_project
        && (parsed.approve
            || crate::trust::resolve(
                &agent_dir,
                &cwd,
                app_mode == AppMode::Interactive,
                settings.global_settings(),
            ));
    if trusted {
        settings = SettingsManager::create(&cwd, Some(&agent_dir));
        for e in &settings.errors {
            eprintln!("Warning: {e}");
        }
    }
    let dir = parsed
        .session_dir
        .clone()
        .or_else(|| settings.session_dir().map(PathBuf::from));
    let cwd_str = cwd.to_string_lossy();
    let manager = if parsed.no_session {
        Ok(SessionManager::in_memory(&cwd_str, Default::default()))
    } else if let Some(path) = parsed.session.as_ref().or(parsed.fork.as_ref()) {
        let path = SessionManager::find_by_id(&cwd_str, path, dir.as_deref())
            .unwrap_or_else(|| cwd.join(path));
        if parsed.fork.is_some() {
            SessionManager::fork_from(&path, &cwd_str, dir.as_deref(), Default::default())
        } else {
            SessionManager::resume(&path, dir.as_deref())
        }
    } else if parsed.continue_session {
        SessionManager::continue_recent(&cwd_str, dir.as_deref())
    } else {
        SessionManager::create(&cwd_str, dir.as_deref(), Default::default())
    };
    let mut manager = match manager {
        Ok(sm) => sm,
        Err(e) => {
            eprintln!("Error: {e}");
            return 1;
        }
    };
    let invocation = cwd;
    let cwd = PathBuf::from(manager.cwd());
    match crate::trust::restored_settings(&agent_dir, &invocation, &cwd, parsed.no_project) {
        Ok(Some((decision, target))) => {
            trusted = decision;
            settings = target;
            manager.set_storage(
                parsed
                    .session_dir
                    .clone()
                    .or_else(|| settings.session_dir().map(PathBuf::from)),
            );
        }
        Ok(None) => {}
        Err(e) => {
            eprintln!("Error: {e}");
            return 1;
        }
    }
    let restored = manager.build_session_context();

    // --- model --------------------------------------------------------------------
    let mut errors: Vec<String> = vec![];
    let mut model = restored
        .model
        .and_then(|m| registry.find(&m.provider, &m.model_id));
    let mut thinking = parsed.thinking;
    if parsed.provider.is_some() && parsed.model.is_none() {
        errors.push(format!(
            "--provider requires --model (for example: --provider {} --model <pattern>)",
            parsed.provider.as_deref().unwrap_or_default()
        ));
    }
    if parsed.model.is_some() {
        let r = resolve_cli_model(
            parsed.provider.as_deref(),
            parsed.model.as_deref(),
            parsed.thinking,
            parsed.api_key.is_some(),
            &registry,
        );
        if let Some(w) = r.warning {
            eprintln!("Warning: {w}");
        }
        if parsed.model.as_deref() == Some("faux/faux-1") {
            model = Some(pi_ai::providers::faux::FauxProvider::model());
        } else if let Some(e) = r.error {
            errors.push(e);
        }
        if let Some(m) = r.model {
            model = Some(m);
            // "--model <pattern>:<thinking>" shorthand; explicit --thinking wins.
            if parsed.thinking.is_none() {
                thinking = r.thinking_level.or(thinking);
            }
        }
    }
    let patterns = parsed
        .models
        .clone()
        .or_else(|| settings.enabled_models())
        .unwrap_or_default();
    let scoped: Vec<ScopedModel> = if patterns.is_empty() {
        vec![]
    } else {
        let (s, diags) = resolve_model_scope(&patterns, &registry.all());
        for d in diags {
            eprintln!("Warning: {}", d.message);
        }
        s
    };
    if model.is_none() && parsed.model.is_none() {
        if let Some(pick) = pick_scoped_model(
            &scoped,
            settings.default_provider().as_deref(),
            settings.default_model().as_deref(),
            &registry,
            parsed.api_key.is_some(),
        ) {
            model = Some(pick.model.clone());
            if parsed.thinking.is_none() {
                thinking = pick.thinking_level.or(thinking);
            }
        }
    }
    if let Some(key) = &parsed.api_key {
        match &model {
            None => errors.push(
                "--api-key requires a model to be specified via --model, --provider/--model, or --models"
                    .into(),
            ),
            Some(m) => registry.set_runtime_api_key(&m.provider, key),
        }
    }
    if !errors.is_empty() {
        for e in &errors {
            eprintln!("Error: {e}");
        }
        return 1;
    }
    if model.is_none() {
        let s = &settings;
        let r = find_initial_model(
            &[],
            false,
            settings.default_provider().as_deref(),
            settings.default_model().as_deref(),
            settings.default_thinking_level(),
            &move |p, id| s.model_thinking_level(p, id),
            &registry,
        );
        model = r.model;
    }
    let thinking = thinking
        .or_else(|| {
            if restored.messages.is_empty() {
                None
            } else {
                ThinkingLevel::parse(&restored.thinking_level)
            }
        })
        .or_else(|| {
            model
                .as_ref()
                .and_then(|m| settings.model_thinking_level(&m.provider, &m.id))
        })
        .or_else(|| settings.default_thinking_level())
        .unwrap_or(DEFAULT_THINKING_LEVEL);

    // --- initial message (stdin + @files + first message) ------------------------
    let stdin = match read_piped_stdin(env.stdin_is_tty || app_mode == AppMode::Rpc) {
        Ok(value) => value,
        Err(e) => {
            eprintln!("读取标准输入失败：{e}");
            return 1;
        }
    };
    let files = match process_files(&file_args, &invocation, settings.image_auto_resize()) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };
    let initial = build_initial_message(
        &mut parsed.messages,
        &files.text,
        files.images,
        stdin.as_deref(),
    );

    // --- session --------------------------------------------------------------------
    let mode = match app_mode {
        AppMode::Interactive => "interactive",
        AppMode::Print => "print",
        AppMode::Rpc => "rpc",
        AppMode::Json => "json",
    };
    let policy = ResourcePolicy {
        mode,
        no_project: parsed.no_project,
        no_extensions: parsed.no_extensions,
        no_mcp: parsed.no_mcp || parsed.no_tools,
        extensions: resolve_cli_paths(&invocation, &parsed.extensions),
        prompts: resolve_cli_paths(&invocation, &parsed.prompts),
        skills: resolve_cli_paths(&invocation, &parsed.skills),
        tools: parsed.tools.clone(),
        session_dir: parsed.session_dir.clone(),
    };
    let shared = Arc::new(SharedSettings::new(settings));
    let mut o = SessionOptions::new(cwd.clone(), agent_dir.clone(), shared, registry);
    o.session_manager = Some(manager);
    o.resource_policy = Some(policy.clone());
    o.no_prompts = parsed.no_prompt_templates;
    o.model = model;
    o.thinking_level = thinking;
    o.tools = parsed.tools.clone();
    o.exclude_tools = parsed.exclude_tools.clone();
    o.no_tools = if parsed.no_tools {
        Some(NoTools::All)
    } else if parsed.no_builtin_tools {
        Some(NoTools::Builtin)
    } else {
        None
    };
    o.system_prompt = parsed.system_prompt.clone();
    o.append_system_prompt = parsed.append_system_prompt.clone();
    o.no_context_files = parsed.no_context_files;
    o.no_skills = parsed.no_skills;
    o.project_trusted = trusted;
    let themes = policy.load(&mut o).await;
    let template = o.template();
    let session = match AgentSession::new(o) {
        Ok(s) => s,
        Err(e) => {
            if let Some(runner) = template.extensions {
                runner.shutdown().await;
            }
            eprintln!("Error: {e}");
            return 1;
        }
    };
    for d in &session.diagnostics {
        eprintln!("Warning: {}", d.message);
    }

    match app_mode {
        AppMode::Rpc => crate::modes::rpc_mode::run_rpc_mode(template, session).await,
        AppMode::Interactive => {
            use crate::modes::interactive::{mode::*, theme};
            let mut configured = session.settings.read().theme_paths();
            configured.extend(themes);
            theme::register_package_themes(configured);
            theme::init_theme(session.settings.read().theme().as_deref());
            let check_for_updates = session.settings.read().check_for_updates()
                && !crate::self_update::is_update_check_disabled_by_env();
            run_interactive_mode(
                template,
                session,
                InteractiveOptions {
                    scoped_model_patterns: parsed.models,
                    initial_message: initial.text,
                    initial_images: initial.images,
                    messages: parsed.messages,
                    resume_picker: parsed.resume,
                    check_for_updates,
                },
            )
            .await
        }
        _ => {
            let session = Arc::new(session);
            session.start_extensions("startup").await;
            let code = run_print_mode(
                &session,
                PrintModeOptions {
                    mode: if app_mode == AppMode::Json {
                        PrintOutput::Json
                    } else {
                        PrintOutput::Text
                    },
                    messages: parsed.messages.clone(),
                    initial_message: initial.text,
                    initial_images: initial.images,
                    header: None,
                },
            )
            .await;
            session.extensions.shutdown().await;
            code
        }
    }
}

/// 仅保留调用者显式指定的路径和开关，不缓存上一个项目的包或扩展。
#[derive(Clone)]
pub(crate) struct ResourcePolicy {
    pub no_project: bool,
    pub session_dir: Option<PathBuf>,
    mode: &'static str,
    no_extensions: bool,
    no_mcp: bool,
    extensions: Vec<String>,
    prompts: Vec<String>,
    skills: Vec<String>,
    tools: Option<Vec<String>>,
}

impl ResourcePolicy {
    pub async fn load(&self, o: &mut SessionOptions) -> Vec<String> {
        let (cwd, agent_dir, trusted) = (&o.cwd, &o.agent_dir, o.project_trusted);
        let (mut configured, resources) = {
            let settings = o.settings.read();
            let transport = settings.transport();
            let supported = matches!(transport.as_str(), "auto" | "sse")
                || (transport == "websocket" && pi_ai::supports_codex_ws());
            if !supported {
                eprintln!("当前版本不支持所配置的 transport，使用提供商默认 HTTP 流式传输");
            }
            let configured = if self.no_extensions {
                vec![]
            } else {
                settings.discover_extensions()
            };
            (
                configured,
                crate::packages::Resources::load(&settings, agent_dir, cwd, trusted),
            )
        };
        if !self.no_extensions {
            configured.extend(resources.extensions);
        }
        configured.extend(self.extensions.iter().cloned());
        o.prompt_paths = self.prompts.clone();
        o.skill_paths = self.skills.clone();
        if !o.no_prompts {
            o.prompt_paths.extend(resources.prompts);
        }
        if !o.no_skills {
            o.skill_paths.extend(resources.skills);
        }
        let paths = loader::discover_extension_paths(&loader::DiscoverOptions {
            cwd,
            agent_dir,
            configured,
            // 自动发现已按配置来源执行；这里仅合并包和显式 CLI 并按真实路径去重。
            discover: false,
            project_trusted: trusted,
        });
        let (mut exts, errors) =
            loader::load_extensions(&paths, cwd, &Default::default(), false, self.mode).await;
        for e in errors {
            eprintln!("Warning: {e}");
        }
        o.tools = self.tools.clone();
        if !self.no_mcp {
            if let Some(mcp) = McpExtension::load(McpOptions {
                cwd: cwd.clone(),
                agent_dir: agent_dir.clone(),
                project_trusted: trusted,
                startup_wait: McpExtension::default_startup_wait(),
            }) {
                if mcp.auto_enable_codemode && o.tools.is_none() && o.no_tools.is_none() {
                    o.tools = Some(vec!["+codemode".into()]);
                }
                exts.push(mcp);
            }
        }
        let runner = ExtensionRunner::new(exts);
        runner.set_mode(self.mode);
        o.extensions = Some(runner);
        resources.themes
    }
}

fn resolve_cli_paths(cwd: &Path, paths: &[String]) -> Vec<String> {
    paths
        .iter()
        .map(|p| {
            let local =
                p.starts_with('.') || p.starts_with('/') || p.starts_with('~') || !p.contains(':');
            if local {
                crate::tools::path_utils::resolve_path(
                    &crate::tools::path_utils::normalize_path(p),
                    cwd,
                )
                .display()
                .to_string()
            } else {
                p.clone()
            }
        })
        .collect()
}

fn cli_error(e: clap::Error) -> i32 {
    if !e.use_stderr() {
        let _ = e.print();
        return 0;
    }
    if let Some(clap::error::ContextValue::String(flag)) =
        e.get(clap::error::ContextKind::InvalidArg)
    {
        eprintln!("Error: Unknown option: {flag}");
    } else {
        let _ = e.print();
    }
    1
}
