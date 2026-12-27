//! Config values that may be shell commands, env var templates or literals
//! (port of `core/resolve-config-value.ts`).
//!
//! - `"!cmd"` runs `cmd` in a shell and uses trimmed stdout (cached for the process).
//! - `"$VAR"` / `"${VAR}"` interpolate environment variables; `"$$"` and `"$!"` escape.
//! - anything else is a literal.

use once_cell::sync::Lazy;
use std::collections::HashMap;
use std::sync::Mutex;
use std::time::Duration;

static COMMAND_CACHE: Lazy<Mutex<HashMap<String, Option<String>>>> =
    Lazy::new(|| Mutex::new(HashMap::new()));

#[derive(Debug, Clone, PartialEq)]
enum Part {
    Literal(String),
    Env(String),
}

enum Reference {
    Command(String),
    Template(Vec<Part>),
}

fn is_env_name(s: &str) -> bool {
    let mut c = s.chars();
    matches!(c.next(), Some(ch) if ch.is_ascii_alphabetic() || ch == '_')
        && c.all(|ch| ch.is_ascii_alphanumeric() || ch == '_')
}

fn push_lit(parts: &mut Vec<Part>, v: &str) {
    if v.is_empty() {
        return;
    }
    if let Some(Part::Literal(prev)) = parts.last_mut() {
        prev.push_str(v);
    } else {
        parts.push(Part::Literal(v.to_string()));
    }
}

fn parse_template(config: &str) -> Vec<Part> {
    let mut parts = vec![];
    let mut i = 0;
    let bytes = config.as_bytes();
    while i < config.len() {
        let Some(off) = config[i..].find('$') else {
            push_lit(&mut parts, &config[i..]);
            break;
        };
        let d = i + off;
        push_lit(&mut parts, &config[i..d]);
        match bytes.get(d + 1) {
            Some(b'$') | Some(b'!') => {
                push_lit(&mut parts, &config[d + 1..d + 2]);
                i = d + 2;
            }
            Some(b'{') => match config[d + 2..].find('}') {
                None => {
                    push_lit(&mut parts, "$");
                    i = d + 1;
                }
                Some(e) => {
                    let end = d + 2 + e;
                    let name = &config[d + 2..end];
                    if is_env_name(name) {
                        parts.push(Part::Env(name.to_string()));
                    } else {
                        push_lit(&mut parts, &config[d..=end]);
                    }
                    i = end + 1;
                }
            },
            _ => {
                let rest = &config[d + 1..];
                let len = rest
                    .char_indices()
                    .take_while(|(k, ch)| {
                        if *k == 0 {
                            ch.is_ascii_alphabetic() || *ch == '_'
                        } else {
                            ch.is_ascii_alphanumeric() || *ch == '_'
                        }
                    })
                    .count();
                if len > 0 {
                    parts.push(Part::Env(rest[..len].to_string()));
                    i = d + 1 + len;
                } else {
                    push_lit(&mut parts, "$");
                    i = d + 1;
                }
            }
        }
    }
    parts
}

fn parse(config: &str) -> Reference {
    if config.starts_with('!') {
        Reference::Command(config.to_string())
    } else {
        Reference::Template(parse_template(config))
    }
}

fn env_value(name: &str, env: Option<&HashMap<String, String>>) -> Option<String> {
    env.and_then(|e| e.get(name))
        .filter(|v| !v.is_empty())
        .cloned()
        .or_else(|| std::env::var(name).ok().filter(|v| !v.is_empty()))
}

fn resolve_template(parts: &[Part], env: Option<&HashMap<String, String>>) -> Option<String> {
    let mut out = String::new();
    for p in parts {
        match p {
            Part::Literal(s) => out.push_str(s),
            Part::Env(n) => out.push_str(&env_value(n, env)?),
        }
    }
    Some(out)
}

fn env_names(parts: &[Part]) -> Vec<String> {
    let mut names: Vec<String> = vec![];
    for p in parts {
        if let Part::Env(n) = p {
            if !names.contains(n) {
                names.push(n.clone());
            }
        }
    }
    names
}

/// The env var name when the value is exactly one `$VAR` reference.
pub fn get_config_value_env_var_name(config: &str) -> Option<String> {
    match parse(config) {
        Reference::Template(p) if p.len() == 1 => match &p[0] {
            Part::Env(n) => Some(n.clone()),
            _ => None,
        },
        _ => None,
    }
}

pub fn get_missing_config_value_env_var_names(
    config: &str,
    env: Option<&HashMap<String, String>>,
) -> Vec<String> {
    match parse(config) {
        Reference::Template(p) => env_names(&p)
            .into_iter()
            .filter(|n| env_value(n, env).is_none())
            .collect(),
        Reference::Command(_) => vec![],
    }
}

pub fn is_command_config_value(config: &str) -> bool {
    config.starts_with('!')
}

pub fn is_config_value_configured(config: &str, env: Option<&HashMap<String, String>>) -> bool {
    get_missing_config_value_env_var_names(config, env).is_empty()
}

fn execute_uncached(command_config: &str) -> Option<String> {
    let command = &command_config[1..];
    let mut cmd =
        std::process::Command::new(crate::tools::shell::get_shell_config(None).ok()?.shell);
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    let mut child = cmd
        .arg("-c")
        .arg(command)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .ok()?;
    // 10 second timeout like the original.
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    let stdout = child.stdout.take()?;
    let (tx, rx) = std::sync::mpsc::channel();
    const MAX_BYTES: u64 = 1024 * 1024;
    std::thread::spawn(move || {
        use std::io::Read;
        let mut out = String::new();
        let read = stdout.take(MAX_BYTES + 1).read_to_string(&mut out);
        let _ = tx.send(read.ok().filter(|&n| n <= MAX_BYTES as usize).map(|_| out));
    });
    let mut result = None;
    loop {
        if result.is_none() {
            match rx.try_recv() {
                Ok(Some(out)) => result = Some(out),
                Err(std::sync::mpsc::TryRecvError::Empty) => (),
                _ => break,
            }
        }
        if std::time::Instant::now() >= deadline {
            break;
        }
        if let Some(out) = &result {
            match child.try_wait() {
                Ok(Some(status)) => {
                    return (status.success() && !out.trim().is_empty())
                        .then(|| out.trim().to_string())
                }
                Ok(None) => (),
                Err(_) => break,
            }
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    crate::tools::shell::kill_process_tree(child.id());
    let _ = child.kill();
    let _ = child.wait();
    None
}

fn execute(command_config: &str) -> Option<String> {
    if let Some(v) = COMMAND_CACHE.lock().unwrap().get(command_config) {
        return v.clone();
    }
    let v = execute_uncached(command_config);
    COMMAND_CACHE
        .lock()
        .unwrap()
        .insert(command_config.to_string(), v.clone());
    v
}

/// Resolve a config value (cached for commands).
pub fn resolve_config_value(config: &str, env: Option<&HashMap<String, String>>) -> Option<String> {
    match parse(config) {
        Reference::Command(c) => execute(&c),
        Reference::Template(p) => resolve_template(&p, env),
    }
}

pub fn resolve_config_value_uncached(
    config: &str,
    env: Option<&HashMap<String, String>>,
) -> Option<String> {
    match parse(config) {
        Reference::Command(c) => execute_uncached(&c),
        Reference::Template(p) => resolve_template(&p, env),
    }
}

pub fn resolve_config_value_or_throw(
    config: &str,
    description: &str,
    env: Option<&HashMap<String, String>>,
) -> anyhow::Result<String> {
    if let Some(v) = resolve_config_value_uncached(config, env) {
        return Ok(v);
    }
    if let Some(cmd) = config.strip_prefix('!') {
        anyhow::bail!("Failed to resolve {description} from shell command: {cmd}");
    }
    let missing = get_missing_config_value_env_var_names(config, env);
    match missing.len() {
        1 => anyhow::bail!(
            "Failed to resolve {description} from environment variable: {}",
            missing[0]
        ),
        n if n > 1 => anyhow::bail!(
            "Failed to resolve {description} from environment variables: {}",
            missing.join(", ")
        ),
        _ => anyhow::bail!("Failed to resolve {description}"),
    }
}

pub fn resolve_headers(
    headers: Option<&HashMap<String, String>>,
    env: Option<&HashMap<String, String>>,
) -> Option<HashMap<String, String>> {
    let mut out = HashMap::new();
    for (k, v) in headers? {
        if let Some(r) = resolve_config_value(v, env).filter(|s| !s.is_empty()) {
            out.insert(k.clone(), r);
        }
    }
    (!out.is_empty()).then_some(out)
}

pub fn clear_config_value_cache_entry(config: &str) {
    COMMAND_CACHE.lock().unwrap().remove(config);
}

pub fn clear_config_value_cache() {
    COMMAND_CACHE.lock().unwrap().clear();
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn templates_commands_literals() {
        let env: HashMap<String, String> = [("PI_T_A".to_string(), "x".to_string())]
            .into_iter()
            .collect();
        assert_eq!(
            resolve_config_value("sk-literal", None).unwrap(),
            "sk-literal"
        );
        assert_eq!(
            resolve_config_value("$PI_T_A-${PI_T_A}", Some(&env)).unwrap(),
            "x-x"
        );
        assert_eq!(resolve_config_value("a$$b$!c", None).unwrap(), "a$b!c");
        assert_eq!(
            resolve_config_value("${not valid}", None).unwrap(),
            "${not valid}"
        );
        assert!(resolve_config_value("$PI_T_MISSING_ZZ", None).is_none());
        assert_eq!(
            get_config_value_env_var_name("$PI_T_A").as_deref(),
            Some("PI_T_A")
        );
        assert_eq!(resolve_config_value("!echo hi", None).unwrap(), "hi");
        assert!(resolve_config_value("!exit 3", None).is_none());
        let e = resolve_config_value_or_throw("$PI_T_MISSING_ZZ", "API key", None).unwrap_err();
        assert_eq!(
            e.to_string(),
            "Failed to resolve API key from environment variable: PI_T_MISSING_ZZ"
        );
    }
}

#[test]
fn config_command_drains_large_pipe() {
    assert_eq!(
        execute_uncached("!printf '%131072s' x").as_deref(),
        Some("x")
    );
    assert!(execute_uncached("!printf '%1048577s' x").is_none());
}
