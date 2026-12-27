//! Paths and constants (port of `config.ts`).

use std::path::PathBuf;

pub const APP_NAME: &str = "pi-rs";
pub const APP_TITLE: &str = "π";
/// 项目级配置目录（保留 `.pi` 以兼容原版项目中的技能、提示词、MCP 与设置）。
pub const CONFIG_DIR_NAME: &str = ".pi";
/// 全局用户配置根目录（独立于原版 `~/.pi`，避免并发写入与配置互串）。
pub const GLOBAL_CONFIG_DIR_NAME: &str = ".pi-rs";
pub const PACKAGE_NAME: &str = "pi-agent-rust";
/// Version of this port.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
pub const ENV_AGENT_DIR: &str = "PI_RS_AGENT_DIR";
pub const ENV_LEGACY_AGENT_DIR: &str = "PI_CODING_AGENT_DIR";
pub const ENV_SESSION_DIR: &str = "PI_RS_SESSION_DIR";
pub const ENV_LEGACY_SESSION_DIR: &str = "PI_CODING_AGENT_SESSION_DIR";

pub fn expand_tilde_path(path: &str) -> PathBuf {
    PathBuf::from(crate::tools::path_utils::normalize_path(path))
}

fn non_empty_env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.is_empty())
}

/// `$PI_RS_AGENT_DIR`、`$PI_CODING_AGENT_DIR`（兼容）或 `~/.pi-rs/agent`。
pub fn get_agent_dir() -> PathBuf {
    if let Some(d) = non_empty_env(ENV_AGENT_DIR).or_else(|| non_empty_env(ENV_LEGACY_AGENT_DIR)) {
        return expand_tilde_path(&d);
    }
    crate::tools::path_utils::home_dir()
        .join(GLOBAL_CONFIG_DIR_NAME)
        .join("agent")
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
    sessions_dir_for(&get_agent_dir())
}

pub(crate) fn sessions_dir_for(agent_dir: &std::path::Path) -> PathBuf {
    if let Some(d) =
        non_empty_env(ENV_SESSION_DIR).or_else(|| non_empty_env(ENV_LEGACY_SESSION_DIR))
    {
        return expand_tilde_path(&d);
    }
    agent_dir.join("sessions")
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_global_dir_is_isolated_from_original_pi() {
        let home = PathBuf::from("/tmp/example-home");
        let default_dir = home.join(GLOBAL_CONFIG_DIR_NAME).join("agent");
        assert_eq!(default_dir, PathBuf::from("/tmp/example-home/.pi-rs/agent"));
        assert_eq!(CONFIG_DIR_NAME, ".pi");
        assert_eq!(APP_NAME, "pi-rs");
    }
}
