//! Shell discovery and process-tree killing (port of `utils/shell.ts`).

use std::collections::HashMap;
use std::path::Path;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShellConfig {
    pub shell: String,
    pub args: Vec<String>,
}

fn find_executable_on_path(name: &str) -> Option<String> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path)
        .map(|d| d.join(name))
        .find(|p| p.is_file())
        .map(|p| p.to_string_lossy().into_owned())
}

/// `/bin/bash`, then `bash` on PATH, then `sh -c`. A custom path must exist.
pub fn get_shell_config(custom_shell_path: Option<&str>) -> anyhow::Result<ShellConfig> {
    if let Some(p) = custom_shell_path {
        if Path::new(p).exists() {
            return Ok(ShellConfig {
                shell: p.into(),
                args: vec!["-c".into()],
            });
        }
        anyhow::bail!("Custom shell path not found: {p}");
    }
    #[cfg(windows)]
    if let Some(git) = find_executable_on_path("git.exe") {
        if let Some(root) = Path::new(&git).parent().and_then(Path::parent) {
            let bash = root.join("bin/bash.exe");
            if bash.is_file() {
                return Ok(ShellConfig {
                    shell: bash.to_string_lossy().into_owned(),
                    args: vec!["-c".into()],
                });
            }
        }
    }
    if Path::new("/bin/bash").exists() {
        return Ok(ShellConfig {
            shell: "/bin/bash".into(),
            args: vec!["-c".into()],
        });
    }
    if let Some(b) = find_executable_on_path("bash") {
        return Ok(ShellConfig {
            shell: b,
            args: vec!["-c".into()],
        });
    }
    Ok(ShellConfig {
        shell: "sh".into(),
        args: vec!["-c".into()],
    })
}

/// Process environment with `~/.pi/agent/bin` prepended to PATH.
pub fn get_shell_env() -> HashMap<String, String> {
    let mut env: HashMap<String, String> = std::env::vars().collect();
    let bin = crate::config::get_bin_dir().to_string_lossy().into_owned();
    let key = env
        .keys()
        .find(|k| k.eq_ignore_ascii_case("path"))
        .cloned()
        .unwrap_or_else(|| "PATH".into());
    let current = env.get(&key).cloned().unwrap_or_default();
    let has = std::env::split_paths(&current).any(|p| p.to_string_lossy() == bin);
    if !has {
        let joined = if current.is_empty() {
            bin
        } else {
            format!("{bin}{}{current}", if cfg!(windows) { ";" } else { ":" })
        };
        env.insert(key, joined);
    }
    env
}

/// Remove control characters that break terminal rendering (keeps \t \n \r).
pub fn sanitize_binary_output(s: &str) -> String {
    s.chars()
        .filter(|&c| !matches!(c, '\u{00}'..='\u{08}' | '\u{0B}' | '\u{0C}' | '\u{0E}'..='\u{1F}' | '\u{FFF9}'..='\u{FFFB}'))
        .collect()
}

/// Kill a detached child's whole process group with SIGKILL (falls back to the pid).
pub fn kill_process_tree(pid: u32) {
    #[cfg(unix)]
    unsafe {
        if libc::kill(-(pid as i32), libc::SIGKILL) != 0 {
            libc::kill(pid as i32, libc::SIGKILL);
        }
    }
    #[cfg(not(unix))]
    {
        use std::process::{Command, Stdio};
        let mut command = Command::new("taskkill");
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            command.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        }
        let _ = command
            .args(["/F", "/T", "/PID", &pid.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
}
