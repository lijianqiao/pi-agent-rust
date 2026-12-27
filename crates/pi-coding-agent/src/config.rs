//! Paths and constants (port of `config.ts`).

use std::path::PathBuf;

pub const APP_NAME: &str = "pi";
pub const APP_TITLE: &str = "π";
pub const CONFIG_DIR_NAME: &str = ".pi";
pub const PACKAGE_NAME: &str = "pi-agent-rust";
/// Version of this port.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
pub const ENV_AGENT_DIR: &str = "PI_CODING_AGENT_DIR";
pub const ENV_SESSION_DIR: &str = "PI_CODING_AGENT_SESSION_DIR";

pub fn expand_tilde_path(path: &str) -> PathBuf {
    PathBuf::from(crate::tools::path_utils::normalize_path(path))
}

/// `$PI_CODING_AGENT_DIR` or `~/.pi/agent`.
pub fn get_agent_dir() -> PathBuf {
    match std::env::var(ENV_AGENT_DIR) {
        Ok(d) if !d.is_empty() => expand_tilde_path(&d),
        _ => crate::tools::path_utils::home_dir()
            .join(CONFIG_DIR_NAME)
            .join("agent"),
    }
}

pub fn get_models_path() -> PathBuf {
    get_agent_dir().join("models.json")
}
pub fn get_auth_path() -> PathBuf {
    get_agent_dir().join("auth.json")
}
pub fn get_settings_path() -> PathBuf {
    get_agent_dir().join("settings.json")
}
pub fn get_tools_dir() -> PathBuf {
    get_agent_dir().join("tools")
}
pub fn get_bin_dir() -> PathBuf {
    get_agent_dir().join("bin")
}
pub fn get_prompts_dir() -> PathBuf {
    get_agent_dir().join("prompts")
}
pub fn get_sessions_dir() -> PathBuf {
    match std::env::var(ENV_SESSION_DIR) {
        Ok(d) if !d.is_empty() => expand_tilde_path(&d),
        _ => get_agent_dir().join("sessions"),
    }
}
pub fn get_custom_themes_dir() -> PathBuf {
    get_agent_dir().join("themes")
}
pub fn get_debug_log_path() -> PathBuf {
    get_agent_dir().join(format!("{APP_NAME}-debug.log"))
}
pub fn get_update_check_path(agent_dir: &std::path::Path) -> PathBuf {
    agent_dir.join("update-check.json")
}

/// Package root used for docs paths (the workspace root of this repository, or `$PI_PACKAGE_DIR`).
pub fn get_package_dir() -> PathBuf {
    if let Ok(p) = std::env::var("PI_PACKAGE_DIR") {
        if !p.is_empty() {
            return PathBuf::from(p);
        }
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .components()
        .collect()
}
pub fn get_readme_path() -> PathBuf {
    get_package_dir().join("README.md")
}
pub fn get_docs_path() -> PathBuf {
    get_package_dir().join("docs")
}
pub fn get_examples_path() -> PathBuf {
    get_package_dir().join("examples")
}
