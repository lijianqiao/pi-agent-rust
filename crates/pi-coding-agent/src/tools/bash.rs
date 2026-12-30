//! `bash` tool (port of `core/tools/bash.ts`).
//!
//! Runs a command with `bash -c` in its own process group, streams combined stdout/stderr
//! through an [`OutputAccumulator`] (tail truncation, full output to a temp file), sends
//! throttled partial updates, and supports timeout (seconds) and abort (kills the group).

use super::output::{OutputAccumulator, OutputFileResult, OutputSnapshot};
use super::shell::{get_shell_config, get_shell_env};
use super::truncate::{format_size, TruncatedBy, DEFAULT_MAX_BYTES, DEFAULT_MAX_LINES};
use async_trait::async_trait;
use pi_agent::{AgentTool, AgentToolResult, ToolUpdateFn};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::io::AsyncReadExt;
use tokio_util::sync::CancellationToken;

pub const BASH_UPDATE_THROTTLE_MS: u64 = 100;
const MAX_TIMEOUT_MS: f64 = 2_147_483_647.0;
const STRUCTURED_OUTPUT_MAX_BYTES: usize = 1024 * 1024;

tokio::task_local! {
    // 仅在 Codemode 桥接调用的 future 内可读，不接受模型参数开启。
    pub(crate) static STRUCTURED_WINDOW: ();
}

pub const BASH_SNIPPET: &str = "Execute bash commands (ls, grep, find, etc.)";
pub const BASH_GUIDELINES: &[&str] =
    &["You can inspect PI_* environment variables for current model and session details."];

/// Values exposed to commands as PI_SESSION_ID, PI_SESSION_FILE, PI_PROVIDER, PI_MODEL, PI_REASONING_LEVEL.
pub type SessionEnvFn = Arc<dyn Fn() -> Vec<(String, String)> + Send + Sync>;

/// Rewrite the command, cwd or environment before spawning.
pub type SpawnHook = Arc<dyn Fn(BashSpawnContext) -> BashSpawnContext + Send + Sync>;

#[derive(Debug, Clone)]
pub struct BashSpawnContext {
    pub command: String,
    pub cwd: PathBuf,
    pub env: HashMap<String, String>,
}

#[derive(Default, Clone)]
pub struct BashToolOptions {
    pub command_prefix: Option<String>,
    pub shell_path: Option<String>,
    /// `None` hides the PI_* guideline and variables.
    pub session_env: Option<SessionEnvFn>,
    pub spawn_hook: Option<SpawnHook>,
    pub verification: Option<(Arc<crate::verification_tracker::VerificationTracker>, bool)>,
}

pub struct BashTool {
    cwd: PathBuf,
    options: BashToolOptions,
    description: String,
}

impl BashTool {
    pub fn new(cwd: impl Into<PathBuf>, options: BashToolOptions) -> Self {
        BashTool {
            cwd: cwd.into(),
            options,
            description: format!(
                "Execute a bash command in the current working directory. Returns stdout and stderr. Output is truncated to last {DEFAULT_MAX_LINES} lines or {}KB (whichever is hit first). If truncated, full output is saved to a temp file. Optionally provide a timeout in seconds.",
                DEFAULT_MAX_BYTES / 1024
            ),
        }
    }

    pub fn exposes_session_env(&self) -> bool {
        self.options.session_env.is_some()
    }
}

/// How a shell run ended.
#[derive(Debug)]
pub enum ExecOutcome {
    Exited(Option<i32>),
    Aborted,
    TimedOut {
        secs: String,
        shell_exit: Option<(i32, f64)>,
    },
}

/// Run `command` in `cwd`, feeding output chunks to `on_data`. Shared with the `!` command.
pub async fn exec_shell(
    command: &str,
    cwd: &std::path::Path,
    env: &HashMap<String, String>,
    shell_path: Option<&str>,
    timeout_secs: Option<f64>,
    cancel: &CancellationToken,
    (output, mut on_data): (
        &mut OutputAccumulator,
        impl FnMut(&[u8], &mut OutputAccumulator),
    ),
) -> anyhow::Result<ExecOutcome> {
    let timeout_ms = match timeout_secs {
        None => None,
        Some(t) if !t.is_finite() || t <= 0.0 => {
            anyhow::bail!("Invalid timeout: must be a finite number of seconds")
        }
        Some(t) if t * 1000.0 > MAX_TIMEOUT_MS => anyhow::bail!(
            "Invalid timeout: maximum is {} seconds",
            MAX_TIMEOUT_MS / 1000.0
        ),
        Some(t) => Some(t * 1000.0),
    };
    if cancel.is_cancelled() {
        return Ok(ExecOutcome::Aborted);
    }
    let shell = get_shell_config(shell_path)?;
    if !cwd.exists() {
        anyhow::bail!(
            "Working directory does not exist: {}\nCannot execute bash commands.",
            cwd.display()
        );
    }
    let mut cmd = tokio::process::Command::new(&shell.shell);
    cmd.args(&shell.args)
        .arg(command)
        .current_dir(cwd)
        .env_clear()
        .envs(env);
    cmd.stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    #[cfg(unix)]
    cmd.process_group(0);
    // 管道子进程不能改写交互式终端的 CONIN$ 模式。
    #[cfg(windows)]
    cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    cmd.kill_on_drop(true);
    if cancel.is_cancelled() {
        return Ok(ExecOutcome::Aborted);
    }
    let mut child = cmd.spawn()?;
    let started = tokio::time::Instant::now();
    let deadline = timeout_ms.map(|ms| started + Duration::from_millis(ms as u64));
    #[cfg(windows)]
    let job = super::shell::ShellJob::attach(&child)?;
    #[cfg(unix)]
    struct ProcessGroup(Option<u32>);
    #[cfg(unix)]
    impl Drop for ProcessGroup {
        fn drop(&mut self) {
            if let Some(pid) = self.0 {
                // SAFETY: 仅清理本次以 process_group(0) 创建的独立进程组。
                unsafe {
                    libc::kill(-(pid as i32), libc::SIGKILL);
                }
            }
        }
    }
    #[cfg(unix)]
    let pid = child.id();
    #[cfg(unix)]
    let mut group = ProcessGroup(pid);
    let terminate = || -> anyhow::Result<()> {
        #[cfg(windows)]
        job.terminate()
            .map_err(|e| anyhow::anyhow!("无法终止 Shell 作业：{e}"))?;
        #[cfg(unix)]
        if let Some(pid) = pid {
            // SAFETY: 子进程以独立进程组启动；仅向该组发送终止信号。
            if unsafe { libc::kill(-(pid as i32), libc::SIGKILL) } != 0 {
                let e = std::io::Error::last_os_error();
                if e.raw_os_error() != Some(libc::ESRCH) {
                    return Err(e.into());
                }
            }
        }
        Ok(())
    };
    let (tx, mut rx) = tokio::sync::mpsc::channel::<Vec<u8>>(32);
    let mut readers = vec![];
    if let Some(mut out) = child.stdout.take() {
        let tx = tx.clone();
        readers.push(tokio::spawn(async move {
            let mut buf = vec![0u8; 8192];
            while let Ok(n) = out.read(&mut buf).await {
                if n == 0 || tx.send(buf[..n].to_vec()).await.is_err() {
                    break;
                }
            }
        }));
    }
    if let Some(mut err) = child.stderr.take() {
        let tx = tx.clone();
        readers.push(tokio::spawn(async move {
            let mut buf = vec![0u8; 8192];
            while let Ok(n) = err.read(&mut buf).await {
                if n == 0 || tx.send(buf[..n].to_vec()).await.is_err() {
                    break;
                }
            }
        }));
    }
    drop(tx);

    let mut status: Option<std::process::ExitStatus> = None;
    let mut shell_exited_after: Option<f64> = None;
    let mut streams_open = true;
    let mut timed_out = false;
    let mut exited_before_deadline: Option<f64> = None;
    // Wait for both: the shell exiting and its output pipes closing (background children may keep them open).
    loop {
        if status.is_some() && !streams_open {
            break;
        }
        let sleep = async {
            match deadline {
                Some(d) if !timed_out => tokio::time::sleep_until(d).await,
                _ => std::future::pending::<()>().await,
            }
        };
        tokio::select! {
            chunk = rx.recv(), if streams_open => match chunk {
                Some(c) => {
                    output.append(&c, cancel, deadline).await;
                    on_data(&c, output);
                }
                None => streams_open = false,
            },
            st = child.wait(), if status.is_none() => {
                status = Some(st?);
                shell_exited_after = Some(started.elapsed().as_secs_f64() * 1000.0);
            },
            _ = cancel.cancelled() => {
                terminate()?;
                for r in &readers {r.abort();}
                tokio::time::timeout(Duration::from_secs(2),child.wait()).await.map_err(|_|anyhow::anyhow!("取消后等待 Shell 退出超时"))??;
                #[cfg(unix)]
                { group.0 = None; }
                return Ok(ExecOutcome::Aborted);
            },
            _ = sleep => {
                timed_out = true;
                exited_before_deadline = shell_exited_after;
                terminate()?;
                if status.is_none(){status=Some(tokio::time::timeout(Duration::from_secs(2),child.wait()).await.map_err(|_|anyhow::anyhow!("超时后 Shell 未退出"))??);}
            },
        }
        if timed_out && status.is_some() && streams_open {
            // 持续输出不能重置收尾期限。
            let until = tokio::time::Instant::now() + Duration::from_millis(200);
            while tokio::time::Instant::now() < until {
                let Ok(Some(c)) = tokio::time::timeout_at(until, rx.recv()).await else {
                    break;
                };
                output.append(&c, cancel, Some(until)).await;
                on_data(&c, output);
            }
            for r in &readers {
                r.abort();
            }
            streams_open = false;
        }
    }
    #[cfg(unix)]
    {
        group.0 = None;
    }
    let status = status.unwrap();
    let code = status.code().or({
        #[cfg(unix)]
        {
            use std::os::unix::process::ExitStatusExt;
            status.signal().map(|s| 128 + s)
        }
        #[cfg(not(unix))]
        {
            Some(1)
        }
    });
    if timed_out {
        let secs = timeout_secs.map(fmt_num).unwrap_or_default();
        let shell_exit = exited_before_deadline.map(|ms| {
            (
                code.unwrap_or(1),
                ((ms / 100.0).round() / 10.0).min(timeout_secs.unwrap_or_default()),
            )
        });
        return Ok(ExecOutcome::TimedOut { secs, shell_exit });
    }
    Ok(ExecOutcome::Exited(code))
}

/// Format a number the way JS `String(n)` does for simple values.
pub fn fmt_num(n: f64) -> String {
    if n.fract() == 0.0 && n.abs() < 1e15 {
        format!("{}", n as i64)
    } else {
        format!("{n}")
    }
}

fn output_file_details(s: &OutputSnapshot, details: &mut serde_json::Map<String, Value>) {
    match &s.full_output_file {
        Some(OutputFileResult::Saved(p)) => {
            details.insert("fullOutputPath".into(), json!(p.to_string_lossy()));
        }
        Some(file) => {
            details.insert("fullOutputError".into(), json!(file.error()));
        }
        None => {}
    }
}

/// Text shown to the model for a snapshot, plus details when truncated.
fn format_output(s: &OutputSnapshot, last_line_bytes: usize, empty_text: &str) -> (String, Value) {
    let t = &s.truncation;
    let mut text = if s.content.is_empty() {
        empty_text.to_string()
    } else {
        s.content.clone()
    };
    let mut details = serde_json::Map::new();
    if t.truncated {
        details.insert("truncation".into(), t.to_json());
        output_file_details(s, &mut details);
        let full = match &s.full_output_file {
            Some(OutputFileResult::Failed(e)) => format!("Could not save the full output: {e}"),
            Some(file @ OutputFileResult::Partial(_)) => file.error().unwrap_or_default(),
            Some(OutputFileResult::Saved(p)) => format!("Full output: {}", p.display()),
            None => "Full output: undefined".into(),
        };
        let start = t.total_lines + 1 - t.output_lines.min(t.total_lines + 1);
        let end = t.total_lines;
        if t.last_line_partial {
            text.push_str(&format!(
                "\n\n[Showing last {} of line {start} (line is {}). {full}]",
                format_size(t.output_bytes),
                format_size(last_line_bytes)
            ));
        } else if t.truncated_by == Some(TruncatedBy::Lines) {
            text.push_str(&format!(
                "\n\n[Showing lines {start}-{end} of {}. {full}]",
                t.total_lines
            ));
        } else {
            text.push_str(&format!(
                "\n\n[Showing lines {start}-{end} of {} ({} limit). {full}]",
                t.total_lines,
                format_size(DEFAULT_MAX_BYTES)
            ));
        }
    }
    (
        text,
        if details.is_empty() {
            Value::Null
        } else {
            Value::Object(details)
        },
    )
}

fn append_status(text: &str, status: &str) -> String {
    if text.is_empty() {
        status.to_string()
    } else {
        format!("{text}\n\n{status}")
    }
}

#[async_trait]
impl AgentTool for BashTool {
    fn name(&self) -> &str {
        "bash"
    }
    fn description(&self) -> &str {
        &self.description
    }
    fn constrained_sampling(&self) -> Option<pi_ai::constrained::ConstrainedSampling> {
        Some(pi_ai::constrained::PREFER_STRICT)
    }
    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "command": { "type": "string", "description": "Shell command to execute" },
                "timeout": { "type": "number", "description": "Timeout in seconds (optional, no default timeout)" }
            },
            "required": ["command"]
        })
    }

    async fn execute(
        &self,
        _id: &str,
        args: Value,
        cancel: CancellationToken,
        on_update: ToolUpdateFn,
    ) -> anyhow::Result<AgentToolResult> {
        let command = args["command"].as_str().unwrap_or_default();
        let timeout = args.get("timeout").and_then(|v| v.as_f64());
        let command = match &self.options.command_prefix {
            Some(p) => format!("{p}\n{command}"),
            None => command.to_string(),
        };
        // Environment: drop inherited PI_* session vars, then set ours.
        let mut env = get_shell_env();
        for k in [
            "PI_SESSION_ID",
            "PI_SESSION_FILE",
            "PI_PROVIDER",
            "PI_MODEL",
            "PI_REASONING_LEVEL",
        ] {
            env.remove(k);
        }
        if let Some(f) = &self.options.session_env {
            env.extend(f());
        }
        let mut ctx = BashSpawnContext {
            command,
            cwd: self.cwd.clone(),
            env,
        };
        if let Some(h) = &self.options.spawn_hook {
            ctx = h(ctx);
        }

        on_update(AgentToolResult {
            content: vec![],
            details: Value::Null,
            ..Default::default()
        });
        let mut output = OutputAccumulator::new("pi-bash");
        let started = Instant::now();
        let mut last_update = Instant::now() - Duration::from_millis(BASH_UPDATE_THROTTLE_MS);
        let mut dirty = false;
        let emit = |output: &mut OutputAccumulator| {
            let s = output.snapshot(true);
            let mut d = serde_json::Map::new();
            if s.truncation.truncated {
                d.insert("truncation".into(), s.truncation.to_json());
            }
            output_file_details(&s, &mut d);
            on_update(AgentToolResult {
                content: vec![pi_ai::Content::text(s.content)],
                details: Value::Object(d),
                ..Default::default()
            });
        };
        let generation = self
            .options
            .verification
            .as_ref()
            .map(|(v, _)| v.current_generation());
        let mut first = crate::verification_tracker::FirstError::default();
        let outcome = exec_shell(
            &ctx.command,
            &ctx.cwd,
            &ctx.env,
            self.options.shell_path.as_deref(),
            timeout,
            &cancel,
            (&mut output, |data, output| {
                if generation.is_some() {
                    first.append(data);
                }
                dirty = true;
                // Throttle: at most one partial update per BASH_UPDATE_THROTTLE_MS.
                if last_update.elapsed() >= Duration::from_millis(BASH_UPDATE_THROTTLE_MS) {
                    last_update = Instant::now();
                    dirty = false;
                    emit(output);
                }
            }),
        )
        .await;
        output.finish();
        output.close_temp_file(&cancel).await;
        if dirty {
            emit(&mut output);
        }
        let snapshot = output.snapshot(true);
        let outcome = match outcome {
            Ok(outcome) => outcome,
            Err(e) => {
                if let Some((tracker, _)) = &self.options.verification {
                    tracker.observe_bash_result(&ctx.command, "", &Value::Null, true, false);
                }
                return Err(e);
            }
        };
        let mut warning = None;
        if let (Some((tracker, warn)), Some(generation)) = (&self.options.verification, generation)
        {
            let (code, status) = match &outcome {
                ExecOutcome::Exited(code) => (*code, ""),
                ExecOutcome::TimedOut { .. } => (None, "Command timed out"),
                ExecOutcome::Aborted => (None, "Command aborted"),
            };
            let path = match &snapshot.full_output_file {
                Some(OutputFileResult::Saved(p)) => Some(p),
                _ => None,
            };
            let details = json!({"structuredContent":{"exit_code":code},"fullOutputPath":path});
            let evidence = format!(
                "{status}\n{}\n{}",
                first.finish().unwrap_or_default(),
                snapshot.content
            );
            warning = tracker.observe_started(
                &ctx.command,
                &evidence,
                &details,
                code != Some(0),
                *warn,
                generation,
            );
        }
        match outcome {
            ExecOutcome::Aborted => {
                let (text, _) = format_output(&snapshot, output.last_line_bytes(), "");
                anyhow::bail!(append_status(&text, "Command aborted"));
            }
            ExecOutcome::TimedOut { secs, shell_exit } => {
                let (text, _) = format_output(&snapshot, output.last_line_bytes(), "");
                let mut status = format!("Command timed out after {secs} seconds");
                if let Some((code, after)) = shell_exit {
                    status.push_str(&format!(". The shell exited with code {code} after {after} seconds, but background processes it started kept writing output until the timeout."));
                }
                anyhow::bail!(append_status(&text, &status));
            }
            ExecOutcome::Exited(code) => {
                let (text, details) =
                    format_output(&snapshot, output.last_line_bytes(), "(no output)");
                let Some(code) = code else {
                    anyhow::bail!(append_status(
                        &text,
                        "Command terminated without an exit code"
                    ));
                };
                let wall = (started.elapsed().as_secs_f64() * 10.0).round() / 10.0;
                let mut structured = json!({ "exit_code": code, "wall_time_seconds": wall });
                let truncated = if STRUCTURED_WINDOW.try_with(|_| ()).is_ok() {
                    let (full, truncated) = tokio::task::spawn_blocking(move || {
                        output.read_full_output(STRUCTURED_OUTPUT_MAX_BYTES)
                    })
                    .await?;
                    structured["output"] = Value::String(full);
                    truncated
                } else {
                    snapshot.truncation.truncated
                };
                structured["truncated"] = json!(truncated);
                if truncated {
                    match &snapshot.full_output_file {
                        Some(OutputFileResult::Saved(p)) => {
                            structured["full_output_path"] = json!(p.to_string_lossy())
                        }
                        Some(file) => structured["full_output_error"] = json!(file.error()),
                        None => {}
                    }
                }
                let mut details = if details.is_null() {
                    json!({})
                } else {
                    details
                };
                details["structuredContent"] = structured;
                if code != 0 {
                    return Ok(AgentToolResult {
                        content: vec![pi_ai::Content::text(append_status(
                            &text,
                            &format!("Command exited with code {code}"),
                        ))],
                        details,
                        is_error: true,
                        terminate: false,
                    });
                }
                let text = match warning {
                    Some(note) => append_status(&text, &note),
                    None => text,
                };
                Ok(AgentToolResult {
                    content: vec![pi_ai::Content::text(text)],
                    details,
                    ..Default::default()
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noop() -> ToolUpdateFn {
        Arc::new(|_| {})
    }
    fn text(r: &AgentToolResult) -> String {
        match &r.content[0] {
            pi_ai::Content::Text(t) => t.text.clone(),
            _ => panic!(),
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn batch_34_non_unicode_environment_does_not_break_bash() {
        use std::os::unix::ffi::OsStrExt;
        const MARKER: &str = "PI_TEST_NON_UNICODE_ENV";
        if std::env::var_os(MARKER).is_none() {
            // 在独立进程中设置环境，避免改动并行用例。
            let status = tokio::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "tools::bash::tests::batch_34_non_unicode_environment_does_not_break_bash",
                ])
                .env(MARKER, std::ffi::OsStr::from_bytes(b"raw-\xff"))
                .env(std::ffi::OsStr::from_bytes(b"PI_TEST_\xfe"), "x")
                .status()
                .await
                .unwrap();
            assert!(status.success());
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let t = BashTool::new(dir.path(), Default::default());
        let r = t
            .execute(
                "test",
                json!({"command":"printf ok"}),
                CancellationToken::new(),
                noop(),
            )
            .await
            .unwrap();
        assert_eq!(text(&r), "ok");
    }

    #[tokio::test]
    async fn runs_commands_and_reports_exit_codes() {
        let dir = tempfile::tempdir().unwrap();
        let t = BashTool::new(dir.path(), Default::default());
        let r = t
            .execute(
                "1",
                json!({"command": "echo hi; echo err >&2"}),
                CancellationToken::new(),
                noop(),
            )
            .await
            .unwrap();
        assert!(text(&r).contains("hi\n") && text(&r).contains("err"));
        let r = t
            .execute(
                "1",
                json!({"command": "true"}),
                CancellationToken::new(),
                noop(),
            )
            .await
            .unwrap();
        assert_eq!(text(&r), "(no output)");
        let r = t
            .execute(
                "1",
                json!({"command": "echo x; exit 3"}),
                CancellationToken::new(),
                noop(),
            )
            .await
            .unwrap();
        assert!(r.is_error);
        assert_eq!(text(&r), "x\n\n\nCommand exited with code 3");
    }

    #[tokio::test]
    async fn reports_shell_runtime_when_child_keeps_pipe_open() {
        let dir = tempfile::tempdir().unwrap();
        let t = BashTool::new(dir.path(), Default::default());
        let e = t
            .execute(
                "1",
                json!({"command": "sleep 2 & sleep 0.2; exit 3", "timeout": 1}),
                CancellationToken::new(),
                noop(),
            )
            .await
            .unwrap_err()
            .to_string();
        let after = e
            .split_once("exited with code 3 after ")
            .and_then(|(_, s)| s.split_whitespace().next())
            .and_then(|s| s.parse::<f64>().ok());
        assert!(after.is_some_and(|s| (0.2..=1.0).contains(&s)), "{e}");
    }

    #[tokio::test]
    async fn deadline_stops_descendant_after_shell_exits() {
        let dir = tempfile::tempdir().unwrap();
        let t = BashTool::new(dir.path(), Default::default());
        let start = std::time::Instant::now();
        let result=t.execute("1",json!({"command":"(sleep 1.5; echo alive > marker) & sleep 0.1; exit 0","timeout":0.5}),CancellationToken::new(),noop()).await;
        let elapsed = start.elapsed();
        tokio::time::sleep(Duration::from_millis(1600)).await;
        assert!(result.is_err());
        assert!(
            !dir.path().join("marker").exists(),
            "子进程仍在运行，返回耗时 {elapsed:?}"
        );
        assert!(elapsed < Duration::from_secs(2));
    }

    #[tokio::test]
    async fn timeout_and_abort() {
        let dir = tempfile::tempdir().unwrap();
        let t = BashTool::new(dir.path(), Default::default());
        let e = t
            .execute(
                "1",
                json!({"command": "echo start; sleep 5", "timeout": 0.3}),
                CancellationToken::new(),
                noop(),
            )
            .await
            .unwrap_err();
        assert_eq!(
            e.to_string(),
            "start\n\n\nCommand timed out after 0.3 seconds"
        );
        let cancel = CancellationToken::new();
        let c2 = cancel.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(200)).await;
            c2.cancel();
        });
        let e = t
            .execute("1", json!({"command": "sleep 5"}), cancel, noop())
            .await
            .unwrap_err();
        assert_eq!(e.to_string(), "Command aborted");
        let e = t
            .execute(
                "1",
                json!({"command": "true", "timeout": -1}),
                CancellationToken::new(),
                noop(),
            )
            .await
            .unwrap_err();
        assert_eq!(
            e.to_string(),
            "Invalid timeout: must be a finite number of seconds"
        );
    }

    #[tokio::test]
    async fn batch_21_direct_bash_omits_extra_output() {
        let dir = tempfile::tempdir().unwrap();
        let r = BashTool::new(dir.path(), Default::default())
            .execute(
                "direct",
                json!({"command":"echo visible"}),
                CancellationToken::new(),
                noop(),
            )
            .await
            .unwrap();
        assert!(text(&r).contains("visible"));
        let structured = &r.details["structuredContent"];
        assert_eq!(structured["exit_code"], 0);
        assert!(structured.get("output").is_none());
    }

    #[tokio::test]
    async fn truncates_long_output_to_tail() {
        let dir = tempfile::tempdir().unwrap();
        let t = BashTool::new(dir.path(), Default::default());
        let r = t
            .execute(
                "1",
                json!({"command": "seq 1 3000"}),
                CancellationToken::new(),
                noop(),
            )
            .await
            .unwrap();
        let s = text(&r);
        assert!(s.starts_with("1001\n"));
        assert!(s.contains("[Showing lines 1001-3000 of 3000. Full output: "));
        let p = r.details["fullOutputPath"].as_str().unwrap();
        assert!(std::fs::read_to_string(p).unwrap().starts_with("1\n2\n"));
        let _ = std::fs::remove_file(p);
    }
}
