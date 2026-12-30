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
    // SpawnHook 使用字符串映射；不能无损转换的环境项整项跳过，避免替换字符造成键碰撞。
    let mut env: HashMap<String, String> = std::env::vars_os()
        .filter_map(|(key, value)| Some((key.into_string().ok()?, value.into_string().ok()?)))
        .collect();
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

/// Windows 的进程树不能在父进程退出后再按 PID 查找；启动后立即登记到独立作业。
#[cfg(windows)]
pub(crate) struct ShellJob(std::os::windows::io::OwnedHandle);

#[cfg(windows)]
impl ShellJob {
    pub fn attach(child: &tokio::process::Child) -> std::io::Result<Self> {
        use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
        use windows_sys::Win32::System::JobObjects::*;
        let process = child
            .raw_handle()
            .ok_or_else(|| std::io::Error::other("子进程没有有效句柄"))?;
        // SAFETY: 使用默认安全属性和匿名作业。成功返回的句柄由 OwnedHandle 独占。
        let raw = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
        if raw.is_null() {
            return Err(std::io::Error::last_os_error());
        }
        // SAFETY: raw 已验证非空，child 和作业句柄在登记期间均存活。
        let job = unsafe { OwnedHandle::from_raw_handle(raw) };
        let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        // SAFETY: 使用扩展限制对应的结构体与长度，句柄和参数在调用期间有效。
        if unsafe {
            SetInformationJobObject(
                job.as_raw_handle(),
                JobObjectExtendedLimitInformation,
                (&limits as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast(),
                std::mem::size_of_val(&limits) as u32,
            )
        } == 0
        {
            return Err(std::io::Error::last_os_error());
        }
        // SAFETY: 仅将本次启动的进程加入仍存活的匿名作业。
        if unsafe { AssignProcessToJobObject(job.as_raw_handle(), process) } == 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(Self(job))
    }
    pub fn terminate(&self) -> std::io::Result<()> {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::System::JobObjects::TerminateJobObject;
        // SAFETY: 仅终止本次启动创建并持有的作业，句柄在调用期间不释放。
        if unsafe { TerminateJobObject(self.0.as_raw_handle(), 1) } == 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(())
    }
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
