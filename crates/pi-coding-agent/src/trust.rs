//! Resolve trust using only personal configuration before reading any project settings.
use serde_json::Value;
use std::path::Path;

fn key(path: &Path) -> std::io::Result<String> {
    let path = path.canonicalize()?;
    let path = path
        .to_str()
        .ok_or_else(|| std::io::Error::other("Invalid project path"))?;
    #[cfg(windows)]
    let path = path.strip_prefix(r"\\?\").unwrap_or(path);
    Ok(path.to_owned())
}

/// 只有同一目录才能沿用本次授权；切换时不在 RPC 或 TUI 事件循环中读取终端。
pub(crate) fn restored_settings(
    agent: &Path,
    origin: &Path,
    target: &Path,
    no_project: bool,
) -> Result<Option<(bool, crate::settings::SettingsManager)>, String> {
    if !target.is_dir() {
        return Err(format!("会话工作目录不存在: {}", target.display()));
    }
    if same_file::is_same_file(origin, target).map_err(|e| e.to_string())? {
        return Ok(None);
    }
    let global = crate::settings::SettingsManager::for_project(target, Some(agent), false);
    let trusted = !no_project && resolve(agent, target, false, global.global_settings());
    let settings = if trusted {
        crate::settings::SettingsManager::create(target, Some(agent))
    } else {
        global
    };
    Ok(Some((trusted, settings)))
}

pub fn save(agent: &Path, cwd: &Path, decision: bool) -> anyhow::Result<()> {
    let key = key(cwd)?;
    let data = serde_json::json!({(key.clone()): decision});
    crate::settings::persist(
        &agent.join("trust.json"),
        &data,
        &[(key, Default::default())].into(),
    )
}

pub fn resolve(agent: &Path, cwd: &Path, interactive: bool, settings: &Value) -> bool {
    let Ok(key) = key(cwd) else { return false };
    match std::fs::read(agent.join("trust.json")) {
        Ok(bytes) => {
            let Ok(data) = serde_json::from_slice::<Value>(&bytes) else {
                return false;
            };
            let Some(map) = data.as_object() else {
                return false;
            };
            if let Some(v) = map.get(&key).and_then(Value::as_bool) {
                return v;
            }
            let mut matched = None;
            for (entry, val) in map {
                if let Some(v) = val.as_bool() {
                    if self::key(Path::new(entry)).is_ok_and(|k| k == key) {
                        matched = Some(matched.unwrap_or(true) && v);
                    }
                }
            }
            if let Some(v) = matched {
                return v;
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(_) => return false,
    }
    match settings.get("defaultProjectTrust").and_then(Value::as_str) {
        Some("always") => return true,
        Some("never") => return false,
        _ => {}
    }
    if !interactive {
        return false;
    }
    let pi = cwd.join(".pi");
    let resources = [
        "settings.json",
        "mcp.json",
        "extensions",
        "skills",
        "prompts",
        "themes",
        "SYSTEM.md",
        "APPEND_SYSTEM.md",
    ];
    if !resources.iter().any(|n| pi.join(n).exists())
        && !crate::skills::project_skill_dirs(cwd, &crate::tools::path_utils::home_dir())
            .iter()
            .any(|d| d.is_dir())
        && !cwd.ancestors().any(|d| {
            ["AGENTS.md", "CLAUDE.md", "AGENTS.override.md"]
                .iter()
                .any(|n| d.join(n).is_file())
        })
    {
        return false;
    }
    eprintln!("Trust project {key:?}? Project extensions and MCP servers can run commands. [y]es / [n]o to remember, Enter to skip once.");
    let mut answer = String::new();
    if std::io::stdin().read_line(&mut answer).is_err() {
        return false;
    }
    let yes = match answer.trim().to_ascii_lowercase().as_str() {
        "yes" | "y" => true,
        "no" | "n" => false,
        _ => return false,
    };
    if let Err(e) = save(agent, cwd, yes) {
        eprintln!("Failed to save trust decision: {e}");
    }
    yes
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn resolve_matches_non_canonical_trust_entries_and_stays_fail_closed() {
        let dir = tempfile::tempdir().unwrap();
        let agent = dir.path().join("agent");
        let nested = dir.path().join("workspace").join("project");
        std::fs::create_dir_all(&agent).unwrap();
        std::fs::create_dir_all(&nested).unwrap();

        // 模拟 macOS `/var -> /private/var`、Windows `RUNNER~1` 短路径或手写相对段/斜杠等非规范键。
        let non_canonical = dir
            .path()
            .join("workspace")
            .join(".")
            .join("project")
            .to_string_lossy()
            .into_owned();
        std::fs::write(
            agent.join("trust.json"),
            json!({ non_canonical.clone(): true }).to_string(),
        )
        .unwrap();
        assert!(resolve(&agent, &nested, false, &json!({})));

        #[cfg(unix)]
        {
            let link = dir.path().join("project-link");
            std::os::unix::fs::symlink(&nested, &link).unwrap();
            std::fs::write(
                agent.join("trust.json"),
                json!({ link.to_string_lossy().into_owned(): true }).to_string(),
            )
            .unwrap();
            assert!(resolve(&agent, &nested, false, &json!({})));
        }

        #[cfg(windows)]
        {
            let slash_variant = nested.to_string_lossy().replace('\\', "/");
            let toggled_drive = {
                let mut chars = slash_variant.chars();
                let first = chars.next().unwrap();
                let flipped = if first.is_ascii_uppercase() {
                    first.to_ascii_lowercase()
                } else {
                    first.to_ascii_uppercase()
                };
                format!("{flipped}{}/", chars.as_str())
            };
            std::fs::write(
                agent.join("trust.json"),
                json!({ toggled_drive: true }).to_string(),
            )
            .unwrap();
            assert!(resolve(&agent, &nested, false, &json!({})));
        }

        // 多个非规范别名指向同一目录但取值冲突时，安全收敛为 false。
        let alias_b = dir
            .path()
            .join("workspace")
            .join("project")
            .join("..")
            .join("project")
            .to_string_lossy()
            .into_owned();
        std::fs::write(
            agent.join("trust.json"),
            json!({ non_canonical.clone(): true, alias_b: false }).to_string(),
        )
        .unwrap();
        assert!(!resolve(&agent, &nested, false, &json!({})));

        // 通过 save() 写入的规范化决定（例如 `/trust no`）优先于遗留的手写非规范 true 条目。
        std::fs::write(
            agent.join("trust.json"),
            json!({ non_canonical: true }).to_string(),
        )
        .unwrap();
        save(&agent, &nested, false).unwrap();
        assert!(!resolve(&agent, &nested, false, &json!({})));
    }
}
