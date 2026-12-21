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
            if let Some(v) = data.get(&key).and_then(Value::as_bool) {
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
