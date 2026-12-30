//! 验证任务状态跟踪与防误报模块。实现流程：
//! 1. 维护原子递增的文件修改代数 `mutation_generation`，任意写操作落盘后推进代数，使旧的通过状态自动失效。
//! 2. 解析 `bash`（以及可选批次诊断）命令与输出，区分正常通过、失败、超时、中止、管道/日志掩盖失败与状态未知。
//! 3. 提取首个有效编译或测试错误及落盘日志路径；仅在开启 `experimental.verificationTracker` 且检出掩盖或未知状态风险时返回简短核验警告。

use crate::settings::SharedSettings;
use crate::tools::bash::{exec_shell, ExecOutcome};
use crate::tools::output::{OutputAccumulator, OutputFileResult};
use crate::tools::shell::get_shell_env;
use pi_agent::AgentMessage;
use serde_json::Value;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use tokio_util::sync::CancellationToken;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VerificationState {
    Running,
    Passed {
        generation: u64,
    },
    Failed {
        generation: u64,
        first_error: Option<String>,
        log_path: Option<PathBuf>,
    },
    PipelineMaskedFailure {
        generation: u64,
        first_error: Option<String>,
    },
    TimedOut {
        generation: u64,
    },
    Aborted {
        generation: u64,
    },
    StatusUnknown {
        reason: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerificationRecord {
    pub kind: String,
    pub state: VerificationState,
    command: Option<String>,
}

#[derive(Default)]
pub struct VerificationTracker {
    mutation_generation: AtomicU64,
    last: Mutex<Option<VerificationRecord>>,
}

impl VerificationTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn current_generation(&self) -> u64 {
        self.mutation_generation.load(Ordering::SeqCst)
    }

    /// 文件内容发生变化（如 edit / write / apply_patch 或写型命令）时递增代数。
    pub fn note_mutation(&self) -> u64 {
        self.mutation_generation.fetch_add(1, Ordering::SeqCst) + 1
    }

    pub fn last_record(&self) -> Option<VerificationRecord> {
        self.last.lock().unwrap().clone()
    }

    pub fn last_state(&self) -> Option<VerificationState> {
        self.last.lock().unwrap().as_ref().map(|r| r.state.clone())
    }

    /// 仅当最近一次验证明确通过且覆盖当前最新文件修改代数时返回 true。
    pub fn has_valid_pass_for_current(&self) -> bool {
        let current = self.current_generation();
        matches!(
            self.last.lock().unwrap().as_ref().map(|r| &r.state),
            Some(VerificationState::Passed { generation }) if *generation == current
        )
    }

    pub fn record_state(&self, kind: impl Into<String>, state: VerificationState) {
        *self.last.lock().unwrap() = Some(VerificationRecord {
            command: None,
            kind: kind.into(),
            state,
        });
    }

    fn can_reuse(&self, command: &str) -> bool {
        self.last_record().is_some_and(|r|r.command.as_deref()==Some(command.trim()) &&
            matches!(r.state,VerificationState::Passed{generation} if generation==self.current_generation()))
    }

    /// 观察一次 `bash` 工具执行结果。
    /// - 总是更新修改代数与内部状态（供批次诊断复用）；
    /// - 仅当 `emit_warnings == true` 且存在管道掩盖或终态未知风险时返回追加给模型的单行警示文本。
    pub fn observe_bash_result(
        &self,
        command: &str,
        text: &str,
        details: &Value,
        is_error: bool,
        emit_warnings: bool,
    ) -> Option<String> {
        self.observe_started(
            command,
            text,
            details,
            is_error,
            emit_warnings,
            self.current_generation(),
        )
    }

    pub(crate) fn observe_started(
        &self,
        command: &str,
        text: &str,
        details: &Value,
        is_error: bool,
        emit_warnings: bool,
        started: u64,
    ) -> Option<String> {
        let is_verify = is_verification_command(command);
        let mutates = command_may_mutate_files(command);
        if mutates && !is_verify {
            self.note_mutation();
            return None;
        }
        if mutates && is_verify {
            // 既改文件又跑测试的复合命令，先推进代数再记录本次结果。
            self.note_mutation();
        }

        let generation = self.current_generation();
        let exit_code = details
            .pointer("/structuredContent/exit_code")
            .and_then(Value::as_i64);
        let log_path = details
            .get("fullOutputPath")
            .or_else(|| details.pointer("/structuredContent/full_output_path"))
            .and_then(Value::as_str)
            .map(PathBuf::from);
        let first_error = extract_first_error(text);
        let has_failure_marker = first_error.is_some() || contains_failure_marker(text);
        let uncertain = uncertain_status(command) || exit_code != Some(0) || started != generation;

        if !is_verify && !has_failure_marker {
            return None;
        }

        let kind = verification_kind(command);

        if text.contains("Command aborted") {
            self.record_state(kind, VerificationState::Aborted { generation });
            return None;
        }
        if text.contains("Command timed out") {
            self.record_state(kind, VerificationState::TimedOut { generation });
            return None;
        }
        if is_error || exit_code.is_some_and(|c| c != 0) {
            self.record_state(
                kind,
                VerificationState::Failed {
                    generation,
                    first_error,
                    log_path,
                },
            );
            return None;
        }

        // 外层退出码为 0（或未报错），排查是否被管道、后台任务或仅读日志掩盖。
        if has_failure_marker {
            let err_hint = first_error.clone();
            self.record_state(
                kind,
                VerificationState::PipelineMaskedFailure {
                    generation,
                    first_error,
                },
            );
            if emit_warnings {
                let mut msg = String::from(
                    "[Verification warning: exit code 0 may come from a pipeline/log command while output contains failure markers; do not report tests as passing without a direct non-piped exit code 0.",
                );
                if let Some(e) = err_hint {
                    msg.push_str(&format!(" First failure: {e}"));
                }
                msg.push(']');
                return Some(msg);
            }
            return None;
        }

        if is_verify && uncertain {
            self.record_state(
                kind,
                VerificationState::StatusUnknown {
                    reason: "indirect_or_stale".into(),
                },
            );
            if emit_warnings {
                return Some(
                    "[Verification warning: the current revision or direct check exit status is unknown; do not report it as passed until you obtain its direct exit status.]".into(),
                );
            }
            return None;
        }

        if is_verify {
            *self.last.lock().unwrap() = Some(VerificationRecord {
                kind,
                state: VerificationState::Passed { generation },
                command: Some(command.trim().to_owned()),
            });
        }
        None
    }
}

/// 判断命令是否为构建、静态检查或测试验证命令。
pub fn is_verification_command(command: &str) -> bool {
    let lower = command.to_ascii_lowercase();
    let patterns = [
        "cargo test",
        "cargo check",
        "cargo clippy",
        "cargo nextest",
        "cargo build",
        "pytest",
        "python -m pytest",
        "python -m unittest",
        "uv run pytest",
        "pnpm test",
        "pnpm check",
        "pnpm lint",
        "npm test",
        "yarn test",
        "go test",
        "vitest",
        "jest",
        "ctest",
        "mypy",
        "ruff check",
    ];
    let cmd = lower.trim_start();
    patterns.iter().any(|p| {
        cmd.strip_prefix(p)
            .is_some_and(|tail| tail.is_empty() || tail.starts_with(char::is_whitespace))
    })
}

fn verification_kind(command: &str) -> String {
    let lower = command.to_ascii_lowercase();
    for (needle, label) in [
        ("cargo test", "cargo-test"),
        ("cargo clippy", "cargo-clippy"),
        ("cargo check", "cargo-check"),
        ("cargo build", "cargo-build"),
        ("pytest", "pytest"),
        ("pnpm test", "pnpm-test"),
        ("npm test", "npm-test"),
        ("go test", "go-test"),
    ] {
        if lower.contains(needle) {
            return label.into();
        }
    }
    "check".into()
}

fn command_may_mutate_files(command: &str) -> bool {
    // 只给能辨认的简单只读命令豁免。复合命令、重定向、未知脚本都可能写工作树。
    if uncertain_status(command) || command.contains(['>', '<']) {
        return true;
    }
    let mut words = command.split_whitespace();
    let Some(program) = words.next() else {
        return false;
    };
    let args: Vec<_> = words.collect();
    let sub = args.first().copied().unwrap_or_default();
    let flag = |s: &str| args.iter().take_while(|a| **a != "--").any(|a| *a == s);
    if args.iter().any(|a| {
        matches!(
            *a,
            "--fix"
                | "--fix-only"
                | "--write"
                | "--output"
                | "--output-file"
                | "--apply"
                | "--no-dry-run"
                | "--no-check"
                | "--ext-diff"
                | "--pre"
        ) || a.starts_with("--output=")
            || a.starts_with("--output-file=")
    }) {
        return true;
    }
    match program {
        "git" => match sub {
            "diff" | "log" | "status" | "rev-parse" | "ls-files" | "show" | "grep" | "blame" => {
                false
            }
            "stash" => !matches!(args.get(1), Some(&"list" | &"show")),
            "apply" => !flag("--check"),
            "clean" => {
                !flag("--dry-run")
                    && !args.iter().take_while(|a| **a != "--").any(|a| {
                        // -e 后面是排除模式，不能把模式里的 n 当成 -n。
                        a.strip_prefix('-').is_some_and(|s| {
                            s.contains('n') && s.chars().all(|c| "dfiqnxX".contains(c))
                        })
                    })
            }
            // git pull -n 表示 --no-stat，仍可能更新工作树。
            "pull" => !flag("--dry-run"),
            "push" | "add" | "rm" | "mv" => !flag("--dry-run") && !flag("-n"),
            _ => true,
        },
        "cargo" if sub == "fmt" => !args.contains(&"--check"),
        "ruff" if sub == "format" => !flag("--check") && !flag("--diff"),
        "cat" | "pwd" | "ls" | "head" | "tail" | "wc" | "echo" | "true" | "false" | "rg"
        | "grep" => false,
        _ => !is_verification_command(command),
    }
}

// 只认可可直接核实退出码的单命令。复合 shell 语法即便最后成功也不能为前序步骤背书。
fn uncertain_status(command: &str) -> bool {
    command_has_unprotected_pipe(command)
        || command_has_background_job(command)
        || command.contains(['|', ';', '\n', '\r', '\x60', '$', '(', ')'])
        || command.contains("&&")
}

// 在日志进入滚动尾缓冲之前逐行检查。只留一行和首错位置，超长行有固定上限。
#[derive(Default)]
pub(crate) struct FirstError {
    line: Vec<u8>,
    first: Option<String>,
    done: bool,
}
impl FirstError {
    pub(crate) fn append(&mut self, data: &[u8]) {
        for part in data.split_inclusive(|b| *b == b'\n') {
            if self.done {
                break;
            }
            let n = part.len().min(4096 - self.line.len());
            self.line.extend_from_slice(&part[..n]);
            if part.ends_with(b"\n") {
                let line = String::from_utf8_lossy(&self.line);
                if let Some(first) = &mut self.first {
                    if line.trim_start().starts_with("--> ") {
                        first.push_str(&format!(
                            " ({})",
                            line.trim().chars().take(120).collect::<String>()
                        ));
                    }
                    self.done = true;
                } else {
                    self.first = extract_first_error(&line);
                }
                self.line.clear();
            }
        }
    }
    pub(crate) fn finish(mut self) -> Option<String> {
        self.append(b"\n");
        self.first
    }
}

/// 检测命令中是否存在未受 `pipefail` 保护的管道 `|`（忽略 `||` 与引号内字符）。
pub fn command_has_unprotected_pipe(command: &str) -> bool {
    let lower = command.to_ascii_lowercase();
    if lower.contains("set -o pipefail") || lower.contains("set -euo pipefail") {
        return false;
    }
    let bytes = command.as_bytes();
    let mut i = 0;
    let mut quote: Option<u8> = None;
    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = quote {
            if b == b'\\' && q == b'"' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if b == q {
                quote = None;
            }
            i += 1;
            continue;
        }
        match b {
            b'\'' | b'"' => quote = Some(b),
            b'|' => {
                if bytes.get(i + 1) == Some(&b'|') {
                    i += 2;
                    continue;
                }
                return true;
            }
            _ => {}
        }
        i += 1;
    }
    false
}

/// 检测命令是否启动了后台任务（独立 `&`、`nohup`、`Start-Process` 等，忽略 `&&` 与 `2>&1`）。
pub fn command_has_background_job(command: &str) -> bool {
    let lower = command.to_ascii_lowercase();
    if lower.contains("nohup ") || lower.contains("start-process") || lower.contains("start-job") {
        return true;
    }
    let bytes = command.as_bytes();
    let mut i = 0;
    let mut quote: Option<u8> = None;
    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = quote {
            if b == b'\\' && q == b'"' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if b == q {
                quote = None;
            }
            i += 1;
            continue;
        }
        match b {
            b'\'' | b'"' => quote = Some(b),
            b'&' => {
                let prev = i.checked_sub(1).map(|p| bytes[p]);
                let next = bytes.get(i + 1).copied();
                if next == Some(b'&') {
                    i += 2;
                    continue;
                }
                if prev == Some(b'>') || prev == Some(b'<') || next == Some(b'>') {
                    i += 1;
                    continue;
                }
                return true;
            }
            _ => {}
        }
        i += 1;
    }
    false
}

fn contains_failure_marker(text: &str) -> bool {
    [
        "test result: FAILED",
        "error[E",
        "panicked at",
        "AssertionError",
        "Traceback (most recent call last)",
        "FAILED (",
    ]
    .iter()
    .any(|m| text.contains(m))
}

/// 提取输出中第一条有效编译或测试错误，优先附带紧随其后的文件位置行（如 `--> src/lib.rs:10:5`）。
pub fn extract_first_error(text: &str) -> Option<String> {
    let lines: Vec<&str> = text.lines().collect();
    for (idx, line) in lines.iter().enumerate() {
        let trimmed = line.trim();
        let is_err = trimmed.starts_with("error[E")
            || trimmed.starts_with("error:")
            || trimmed.contains("test result: FAILED")
            || trimmed.contains("panicked at")
            || trimmed.starts_with("FAILED ")
            || trimmed.starts_with("AssertionError");
        if is_err {
            let mut summary = trimmed.chars().take(180).collect::<String>();
            if let Some(next) = lines.get(idx + 1).map(|l| l.trim()) {
                if next.starts_with("--> ") {
                    summary.push_str(" (");
                    summary.push_str(&next.chars().take(120).collect::<String>());
                    summary.push(')');
                }
            }
            return Some(summary);
        }
    }
    None
}

const MAX_DIAGNOSTIC_LINES: usize = 20;
const MAX_DIAGNOSTIC_BYTES: usize = 4096;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchDiagnosticsOutcome {
    pub passed: bool,
    pub text: String,
}

impl BatchDiagnosticsOutcome {
    pub fn to_agent_message(&self) -> AgentMessage {
        AgentMessage::Custom(pi_agent::types::CustomMessage {
            custom_type: "pi-rs:batch-diagnostics".into(),
            content: pi_ai::MessageContent::Text(self.text.clone()),
            display: true,
            details: None,
            timestamp: chrono::Utc::now().timestamp_millis(),
        })
    }
}

/// 受信任项目的可选批次诊断执行器（P3.1）。
/// 严格要求同时满足 `experimental.batchDiagnostics == true`、`project_trusted == true`
/// 以及项目 `.pi/settings.json` 显式配置了非空 `diagnostics.command` 才会启动子进程。
pub struct BatchDiagnosticsRunner {
    cwd: PathBuf,
    project_trusted: bool,
    settings: Arc<SharedSettings>,
    verification: Arc<VerificationTracker>,
    last_diagnosed_generation: AtomicU64,
    attempted_generation: AtomicU64,
    pending_message: Mutex<Option<AgentMessage>>,
}

impl BatchDiagnosticsRunner {
    pub fn new(
        cwd: PathBuf,
        project_trusted: bool,
        settings: Arc<SharedSettings>,
        verification: Arc<VerificationTracker>,
    ) -> Self {
        Self {
            cwd,
            project_trusted,
            settings,
            verification,
            last_diagnosed_generation: AtomicU64::new(0),
            attempted_generation: AtomicU64::new(0),
            pending_message: Mutex::new(None),
        }
    }

    /// 检查全部三个门禁条件，缺一不可。
    pub fn configured_command(&self) -> Option<(String, f64, Option<String>)> {
        if !self.project_trusted {
            return None;
        }
        let s = self.settings.read();
        if !s.experimental_batch_diagnostics() {
            return None;
        }
        let cmd = s.project_diagnostics_command()?;
        let timeout = s.project_diagnostics_timeout_secs();
        let shell_path = s.shell_path();
        Some((cmd, timeout, shell_path))
    }

    // 只在外层运行开始时重置，同一次运行的续轮、重试共享尝试标记。
    pub(crate) fn begin_run(&self) {
        self.attempted_generation.store(0, Ordering::SeqCst);
        self.pending_message.lock().unwrap().take();
    }

    fn pending_run(&self) -> Option<(String, f64, Option<String>, u64)> {
        let (cmd, timeout, shell_path) = self.configured_command()?;
        let current = self.verification.current_generation();
        if current == 0 || current == self.last_diagnosed_generation.load(Ordering::SeqCst) {
            return None;
        }
        if self.settings.read().experimental_verification_tracker()
            && self.verification.can_reuse(&cmd)
        {
            self.last_diagnosed_generation
                .store(current, Ordering::SeqCst);
            return None;
        }
        if self.attempted_generation.swap(current, Ordering::SeqCst) == current {
            return None;
        }
        Some((cmd, timeout, shell_path, current))
    }

    pub fn stash_message(&self, msg: AgentMessage) {
        *self.pending_message.lock().unwrap() = Some(msg);
    }

    pub async fn take_pending_or_run(&self, cancel: &CancellationToken) -> Option<AgentMessage> {
        if let Some(msg) = self.pending_message.lock().unwrap().take() {
            return Some(msg);
        }
        self.run_once(cancel).await.map(|o| o.to_agent_message())
    }

    pub async fn run_once(&self, cancel: &CancellationToken) -> Option<BatchDiagnosticsOutcome> {
        let (cmd, timeout, shell_path, generation) = self.pending_run()?;
        let mut output = OutputAccumulator::new("pi-diag");
        let mut first = FirstError::default();
        let exec = exec_shell(
            &cmd,
            &self.cwd,
            &get_shell_env(),
            shell_path.as_deref(),
            Some(timeout),
            cancel,
            (&mut output, |chunk, _| first.append(chunk)),
        )
        .await;
        output.finish();
        output.close_temp_file(cancel).await;
        let snapshot = output.snapshot(true);
        // 仅失败退出和超时结果会发布日志路径。其余分支（包括未核实、取消）不保留全文。
        if matches!(
            exec,
            Ok(ExecOutcome::Exited(Some(0)) | ExecOutcome::Aborted) | Err(_)
        ) {
            if let Some(OutputFileResult::Saved(path) | OutputFileResult::Partial(path)) =
                &snapshot.full_output_file
            {
                let _ = tokio::fs::remove_file(path).await;
            }
        }
        let log_path = match &snapshot.full_output_file {
            Some(OutputFileResult::Saved(p)) => Some(p.clone()),
            _ => None,
        };
        let partial = snapshot
            .full_output_file
            .as_ref()
            .filter(|f| matches!(f, OutputFileResult::Partial(_)))
            .and_then(OutputFileResult::error);
        let record_tracker = self.settings.read().experimental_verification_tracker();
        if matches!(
            exec,
            Ok(ExecOutcome::Exited(_) | ExecOutcome::TimedOut { .. })
        ) {
            self.last_diagnosed_generation
                .store(generation, Ordering::SeqCst);
        }

        let first_error = first
            .finish()
            .or_else(|| extract_first_error(&snapshot.content));
        match exec {
            Ok(ExecOutcome::Exited(Some(0)))
                if uncertain_status(&cmd)
                    || generation != self.verification.current_generation()
                    || first_error.is_some()
                    || contains_failure_marker(&snapshot.content) =>
            {
                let status = if first_error.is_some() || contains_failure_marker(&snapshot.content)
                {
                    VerificationState::PipelineMaskedFailure {
                        generation,
                        first_error: first_error.clone(),
                    }
                } else {
                    VerificationState::StatusUnknown {
                        reason: "indirect_or_stale".into(),
                    }
                };
                if record_tracker {
                    self.verification.record_state("batch-diagnostics", status);
                }
                Some(BatchDiagnosticsOutcome {
                    passed: false,
                    text: format!(
                        "[Batch diagnostics unverified: {cmd}] {}",
                        first_error
                            .as_deref()
                            .unwrap_or("Obtain a direct exit status on the latest revision.")
                    ),
                })
            }
            Ok(ExecOutcome::Exited(Some(0))) => {
                if record_tracker {
                    self.verification.record_state(
                        "batch-diagnostics",
                        VerificationState::Passed { generation },
                    );
                }
                Some(BatchDiagnosticsOutcome {
                    passed: true,
                    text: format!("[Batch diagnostics passed: {cmd}]"),
                })
            }
            Ok(ExecOutcome::Aborted) => {
                if record_tracker {
                    self.verification.record_state(
                        "batch-diagnostics",
                        VerificationState::Aborted { generation },
                    );
                }
                Some(BatchDiagnosticsOutcome {
                    passed: false,
                    text: format!("[Batch diagnostics aborted: {cmd}]"),
                })
            }
            Ok(ExecOutcome::TimedOut { secs, .. }) => {
                if record_tracker {
                    self.verification.record_state(
                        "batch-diagnostics",
                        VerificationState::TimedOut { generation },
                    );
                }
                let mut text = format!("[Batch diagnostics timed out after {secs}s: {cmd}]");
                if let Some(p) = &log_path {
                    text.push_str(&format!("\nFull output: {}", p.display()));
                } else if let Some(reason) = &partial {
                    text.push_str(&format!("\n{reason}"));
                }
                Some(BatchDiagnosticsOutcome {
                    passed: false,
                    text,
                })
            }
            Ok(ExecOutcome::Exited(code)) => {
                if record_tracker {
                    self.verification.record_state(
                        "batch-diagnostics",
                        VerificationState::Failed {
                            generation,
                            first_error: first_error.clone(),
                            log_path: log_path.clone(),
                        },
                    );
                }
                let mut excerpt = truncate_diagnostic_head(&snapshot.content);
                if let Some(error) = first_error.filter(|e| !excerpt.contains(e)) {
                    excerpt = truncate_diagnostic_head(&format!("{error}\n{excerpt}"));
                }
                let code_str = code.map_or_else(|| "unknown".into(), |c| c.to_string());
                let mut text =
                    format!("[Batch diagnostics failed (exit {code_str}): {cmd}]\n{excerpt}");
                if let Some(p) = &log_path {
                    text.push_str(&format!("\n[Full output: {}]", p.display()));
                } else if let Some(reason) = &partial {
                    text.push_str(&format!("\n{reason}"));
                }
                Some(BatchDiagnosticsOutcome {
                    passed: false,
                    text,
                })
            }
            Err(e) => Some(BatchDiagnosticsOutcome {
                passed: false,
                text: format!("[Batch diagnostics could not run ({cmd}): {e}]"),
            }),
        }
    }
}

fn truncate_diagnostic_head(text: &str) -> String {
    let mut out = String::new();
    for (lines, line) in text.lines().enumerate() {
        if lines >= MAX_DIAGNOSTIC_LINES || out.len() + line.len() + 1 > MAX_DIAGNOSTIC_BYTES {
            out.push_str("\n... (truncated)");
            break;
        }
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(line);
    }
    if out.is_empty() {
        "(no output)".into()
    } else {
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn pipeline_masked_failure_is_flagged_only_when_enabled() {
        let tracker = VerificationTracker::new();
        let details = json!({"structuredContent": {"exit_code": 0}});
        let out = "running 3 tests\ntest foo ... FAILED\ntest result: FAILED. 2 passed; 1 failed;";

        // 开关关闭：记录内部状态但不附加警示文本，保持原版输出语义。
        let warn_off =
            tracker.observe_bash_result("cargo test | tail -n 20", out, &details, false, false);
        assert!(warn_off.is_none());
        assert!(matches!(
            tracker.last_state(),
            Some(VerificationState::PipelineMaskedFailure { .. })
        ));
        assert!(!tracker.has_valid_pass_for_current());

        // 开关开启：附带防误报单行提示。
        let warn_on =
            tracker.observe_bash_result("cargo test | tail -n 20", out, &details, false, true);
        let msg = warn_on.expect("warning expected");
        assert!(msg.contains("Verification warning"));
        assert!(msg.contains("test result: FAILED"));
    }

    #[test]
    fn background_and_pipe_without_failure_mark_status_unknown() {
        let tracker = VerificationTracker::new();
        let details = json!({"structuredContent": {"exit_code": 0}});
        let warn = tracker
            .observe_bash_result("cargo test > out.log &", "started", &details, false, true)
            .expect("unknown warning expected");
        assert!(warn.contains("exit status is unknown"));
        assert!(matches!(
            tracker.last_state(),
            Some(VerificationState::StatusUnknown { .. })
        ));
        assert!(!tracker.has_valid_pass_for_current());
    }

    #[test]
    fn captures_split_first_error_before_tail_truncation() {
        let mut scan = FirstError::default();
        scan.append(b"error[E03");
        scan.append(b"08]: mismatch\n  --> src/lib.rs:1:5\n");
        scan.append(&vec![b'x'; 100_000]);
        assert_eq!(
            scan.finish().unwrap(),
            "error[E0308]: mismatch (--> src/lib.rs:1:5)"
        );
    }
    #[test]
    fn verification_requires_direct_exit_and_matching_command() {
        let tracker = VerificationTracker::new();
        let ok = json!({"structuredContent":{"exit_code":0}});
        for command in [
            "echo 'cargo test'",
            "cargo test || true",
            "cargo test; echo done",
            "cargo test | tail",
            "cargo test && cargo fmt",
        ] {
            tracker.observe_bash_result(command, "", &ok, false, true);
            assert!(!tracker.has_valid_pass_for_current(), "{command}");
        }
        tracker.observe_bash_result("cargo test", "", &Value::Null, false, true);
        assert!(!tracker.has_valid_pass_for_current());
    }

    #[tokio::test]
    async fn batch_42_incomplete_diagnostics_only_consume_local_attempt() {
        use crate::settings::SettingsManager;
        for abort in [true, false] {
            let dir = tempfile::tempdir().unwrap();
            let project = dir.path().join(".pi");
            std::fs::create_dir_all(&project).unwrap();
            std::fs::write(project.join("settings.json"),json!({"experimental":{"batchDiagnostics":true},"diagnostics":{"command":"echo pass"}}).to_string()).unwrap();
            let settings = Arc::new(SharedSettings::new(SettingsManager::for_project(
                dir.path(),
                Some(&dir.path().join("agent")),
                true,
            )));
            let tracker = Arc::new(VerificationTracker::new());
            let mut runner =
                BatchDiagnosticsRunner::new(dir.path().to_owned(), true, settings, tracker.clone());
            tracker.note_mutation();
            let cancel = CancellationToken::new();
            if abort {
                cancel.cancel();
            } else {
                runner.cwd = dir.path().join("missing");
            }
            let out = runner.run_once(&cancel).await.unwrap();
            assert!(!out.passed);
            assert!(runner.run_once(&CancellationToken::new()).await.is_none());
            assert_eq!(
                runner.last_diagnosed_generation.load(Ordering::SeqCst),
                0,
                "{}",
                out.text
            );
            runner.cwd = dir.path().to_owned();
            runner.begin_run();
            assert!(
                runner
                    .run_once(&CancellationToken::new())
                    .await
                    .unwrap()
                    .passed
            );
            runner.begin_run();
            assert!(runner.run_once(&CancellationToken::new()).await.is_none());
        }
    }

    #[test]
    fn batch_42_changes_expire_pass_but_read_only_checks_do_not() {
        let ok = json!({"structuredContent":{"exit_code":0}});
        for cmd in [
            "git switch next",
            "git pull",
            "git pull -n",
            "git clean -fd -enotes",
            "git clean -fd --dry-run --no-dry-run",
            "git apply --check --apply diff",
            "git clean -f -- -n",
            "git merge other",
            "git rebase HEAD~2",
            "git cherry-pick rev",
            "git stash pop",
            "git clean -fd",
            "git -C dir switch next",
            "./generate",
            "cargo fmt",
            "ruff format a.py",
            "git diff >result",
            "cargo fmt --check && git switch next",
            "ruff check --fix",
        ] {
            let tracker = VerificationTracker::new();
            tracker.observe_bash_result("cargo test", "", &ok, false, true);
            assert!(tracker.has_valid_pass_for_current());
            tracker.observe_bash_result(cmd, "", &ok, false, true);
            assert!(!tracker.has_valid_pass_for_current(), "{cmd}");
            assert!(tracker.current_generation() > 0, "{cmd}");
        }
        for cmd in [
            "cargo fmt --check",
            "cargo fmt --all -- --check",
            "ruff format --check a.py",
            "git clean -nd",
            "git clean --dry-run",
            "git pull --dry-run",
            "git stash list",
            "git diff",
            "git status --short",
            "git apply --check diff",
            "echo 'git switch next'",
            "cargo test",
        ] {
            assert!(!command_may_mutate_files(cmd), "{cmd}");
        }
    }

    #[test]
    fn batch_51_diagnostic_log_ownership() {
        // 子进程独占临时目录，不扫描或删除其他会话的日志。
        if std::env::var_os("PI_TEST_DIAG_CHILD").is_none() {
            let tmp = tempfile::tempdir().unwrap();
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .arg("batch_51_diagnostic_log_ownership")
                .arg("--nocapture")
                .env("PI_TEST_DIAG_CHILD", "1")
                .env("TMP", tmp.path())
                .env("TEMP", tmp.path())
                .env("TMPDIR", tmp.path())
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "{}",
                String::from_utf8_lossy(&out.stderr)
            );
            return;
        }
        tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap().block_on(async {
            use crate::settings::SettingsManager;
            let dir=tempfile::tempdir().unwrap();
            let project=dir.path().join(".pi");
            std::fs::create_dir_all(&project).unwrap();
            for (suffix,keep) in [("",false),("; true",false),("; exit 1",true)] {
                let command=format!("printf '%060000d' 1{suffix}");
                std::fs::write(project.join("settings.json"),json!({"experimental":{"batchDiagnostics":true},"diagnostics":{"command":command}}).to_string()).unwrap();
                let settings=Arc::new(SharedSettings::new(SettingsManager::for_project(dir.path(),Some(&dir.path().join("agent")),true)));
                let tracker=Arc::new(VerificationTracker::new());
                let runner=BatchDiagnosticsRunner::new(dir.path().to_owned(),true,settings,tracker.clone());
                tracker.note_mutation();
                let result=runner.run_once(&CancellationToken::new()).await.unwrap();
                assert_eq!(result.passed,suffix.is_empty());
                let logs=std::fs::read_dir(std::env::temp_dir()).unwrap().flatten().filter(|e|e.file_name().to_string_lossy().starts_with("pi-diag-")).collect::<Vec<_>>();
                assert_eq!(logs.len(),usize::from(keep),"{suffix}");
                if keep {assert!(result.text.contains(logs[0].path().to_str().unwrap()));}
            }
        });
    }

    #[tokio::test]
    async fn verification_rejects_masked_diagnostic() {
        use crate::settings::SettingsManager;
        let dir = tempfile::tempdir().unwrap();
        let project = dir.path().join(".pi");
        std::fs::create_dir_all(&project).unwrap();
        std::fs::write(project.join("settings.json"),json!({"experimental":{"batchDiagnostics":true,"verificationTracker":true},"diagnostics":{"command":"echo 'test result: FAILED' | tail -n 1"}}).to_string()).unwrap();
        let settings = Arc::new(SharedSettings::new(SettingsManager::for_project(
            dir.path(),
            Some(&dir.path().join("agent")),
            true,
        )));
        let tracker = Arc::new(VerificationTracker::new());
        let runner =
            BatchDiagnosticsRunner::new(dir.path().to_owned(), true, settings, tracker.clone());
        tracker.note_mutation();
        let res = runner.run_once(&CancellationToken::new()).await.unwrap();
        assert!(!res.passed);
        assert!(!tracker.has_valid_pass_for_current());
        assert!(runner.run_once(&CancellationToken::new()).await.is_none());
    }

    #[test]
    fn clean_pass_invalidates_after_mutation() {
        let tracker = VerificationTracker::new();
        let details = json!({"structuredContent": {"exit_code": 0}});
        let warn = tracker.observe_bash_result(
            "cargo test --workspace",
            "test result: ok. 10 passed; 0 failed;",
            &details,
            false,
            true,
        );
        assert!(warn.is_none());
        assert!(tracker.has_valid_pass_for_current());

        tracker.note_mutation();
        assert!(!tracker.has_valid_pass_for_current());
    }

    #[test]
    fn timeout_abort_and_first_error_extraction() {
        let tracker = VerificationTracker::new();
        let err_out =
            "error[E0308]: mismatched types\n  --> crates/pi-ai/src/lib.rs:42:9\n   |\nerror: aborting";
        tracker.observe_bash_result(
            "cargo check",
            err_out,
            &json!({"fullOutputPath": "/tmp/out.log", "structuredContent": {"exit_code": 101}}),
            true,
            true,
        );
        match tracker.last_state() {
            Some(VerificationState::Failed {
                first_error,
                log_path,
                ..
            }) => {
                let err = first_error.unwrap();
                assert!(err.contains("error[E0308]"));
                assert!(err.contains("crates/pi-ai/src/lib.rs:42:9"));
                assert_eq!(log_path, Some(PathBuf::from("/tmp/out.log")));
            }
            other => panic!("unexpected state: {other:?}"),
        }

        tracker.observe_bash_result(
            "cargo test",
            "Command timed out after 10 seconds",
            &Value::Null,
            true,
            true,
        );
        assert!(matches!(
            tracker.last_state(),
            Some(VerificationState::TimedOut { .. })
        ));
    }

    #[test]
    fn pipe_and_background_detectors_ignore_logical_operators_and_redirects() {
        assert!(!command_has_unprotected_pipe("cargo test || echo fail"));
        assert!(!command_has_unprotected_pipe(
            "set -o pipefail; cargo test | tee log"
        ));
        assert!(command_has_unprotected_pipe("cargo test | tail -n 5"));
        assert!(!command_has_background_job(
            "cargo check && cargo test 2>&1"
        ));
        assert!(command_has_background_job("cargo test &"));
    }

    #[tokio::test]
    async fn batch_diagnostics_requires_all_three_gates_and_reuses_valid_pass() {
        use crate::settings::SettingsManager;
        let dir = tempfile::tempdir().unwrap();
        let agent = dir.path().join("agent");
        let proj = dir.path().join(".pi");
        std::fs::create_dir_all(&agent).unwrap();
        std::fs::create_dir_all(&proj).unwrap();
        let marker = dir.path().join("ran.txt");
        let cmd = format!(
            "echo ok > \"{}\"",
            marker.display().to_string().replace('\\', "/")
        );
        std::fs::write(
            proj.join("settings.json"),
            serde_json::json!({
                "experimental": {"batchDiagnostics": true, "verificationTracker": true},
                "diagnostics": {"command": cmd, "timeoutSecs": 10}
            })
            .to_string(),
        )
        .unwrap();

        // 门禁 1：未信任项目绝不启动子进程
        let tracker = Arc::new(VerificationTracker::new());
        tracker.note_mutation();
        let untrusted_settings = Arc::new(SharedSettings::new(SettingsManager::for_project(
            dir.path(),
            Some(&agent),
            false,
        )));
        let runner = BatchDiagnosticsRunner::new(
            dir.path().to_path_buf(),
            false,
            untrusted_settings,
            tracker.clone(),
        );
        assert!(runner.run_once(&CancellationToken::new()).await.is_none());
        assert!(!marker.exists());

        // 门禁 2：只复用范围和代数都匹配的检查。
        let trusted_settings = Arc::new(SharedSettings::new(SettingsManager::for_project(
            dir.path(),
            Some(&agent),
            true,
        )));
        // 相同代数的其他命令不能替代配置的检查。
        let ok = json!({"structuredContent":{"exit_code":0}});
        tracker.observe_bash_result("cargo check", "", &ok, false, true);
        assert!(!tracker.can_reuse(&cmd));
        assert!(tracker.can_reuse("cargo check"));
        let start = tracker.current_generation();
        tracker.note_mutation();
        tracker.observe_started("cargo check", "", &ok, false, true, start);
        assert!(!tracker.can_reuse("cargo check"));
        let runner = BatchDiagnosticsRunner::new(
            dir.path().to_path_buf(),
            true,
            trusted_settings.clone(),
            tracker.clone(),
        );
        assert!(
            runner
                .run_once(&CancellationToken::new())
                .await
                .unwrap()
                .passed
        );
        assert!(marker.exists());
        std::fs::remove_file(&marker).unwrap();

        // 再次修改文件后代数推进 -> 真正执行诊断一次，同代数二次调用不重复跑
        tracker.note_mutation();
        let outcome = runner
            .run_once(&CancellationToken::new())
            .await
            .expect("diagnostics should run after new mutation");
        assert!(outcome.passed);
        assert!(outcome.text.contains("Batch diagnostics passed"));
        assert!(marker.exists());
        assert!(runner.run_once(&CancellationToken::new()).await.is_none());
    }
}
