//! User-initiated shell commands (`!cmd` in the editor, `bash` in RPC), port of
//! `core/bash-executor.ts`. Output is stripped of ANSI codes, tail-truncated, and the full
//! output goes to a temp file when it is too large.

use crate::tools::bash::{exec_shell, ExecOutcome};
use crate::tools::output::{OutputAccumulator, OutputFileResult};
use crate::tools::shell::get_shell_env;
use serde::Serialize;
use std::path::Path;
use tokio_util::sync::CancellationToken;

#[derive(Debug, Clone, Default, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BashResult {
    pub output: String,
    pub exit_code: Option<i32>,
    pub cancelled: bool,
    pub truncated: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub full_output_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub full_output_error: Option<String>,
}

/// Strip ANSI escape sequences (CSI and OSC) from command output.
pub fn strip_ansi(s: &str) -> String {
    static RE: once_cell::sync::Lazy<regex::Regex> = once_cell::sync::Lazy::new(|| {
        regex::Regex::new(
            r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b[@-Z\\-_]",
        )
        .unwrap()
    });
    RE.replace_all(s, "").into_owned()
}

/// Run `command` (with the optional prefix) in `cwd`. `on_chunk` gets cleaned text deltas.
pub async fn execute_bash(
    command: &str,
    cwd: &Path,
    shell_path: Option<&str>,
    command_prefix: Option<&str>,
    cancel: &CancellationToken,
    mut on_chunk: impl FnMut(&str),
) -> anyhow::Result<BashResult> {
    let resolved = match command_prefix {
        Some(p) => format!("{p}\n{command}"),
        None => command.to_string(),
    };
    let mut output = OutputAccumulator::new("pi-bash");
    let outcome = exec_shell(
        &resolved,
        cwd,
        &get_shell_env(),
        shell_path,
        None,
        cancel,
        |data| {
            output.append(data);
            let text = strip_ansi(&String::from_utf8_lossy(data)).replace('\r', "");
            if !text.is_empty() {
                on_chunk(&text);
            }
        },
    )
    .await?;
    output.finish();
    output.close_temp_file();
    let snap = output.snapshot(true);
    let cancelled = matches!(outcome, ExecOutcome::Aborted) || cancel.is_cancelled();
    let exit_code = match outcome {
        ExecOutcome::Exited(c) if !cancelled => c,
        _ => None,
    };
    let (full_output_path, full_output_error) = match &snap.full_output_file {
        Some(OutputFileResult::Saved(p)) => (Some(p.to_string_lossy().into_owned()), None),
        Some(OutputFileResult::Failed(e)) if snap.truncation.truncated => (None, Some(e.clone())),
        _ => (None, None),
    };
    Ok(BashResult {
        output: strip_ansi(&snap.content).replace('\r', ""),
        exit_code,
        cancelled,
        truncated: snap.truncation.truncated,
        full_output_path,
        full_output_error,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn runs_and_strips_ansi() {
        let dir = tempfile::tempdir().unwrap();
        let mut chunks = String::new();
        let r = execute_bash(
            "printf '\\033[31mred\\033[0m\\n'; exit 3",
            dir.path(),
            None,
            None,
            &CancellationToken::new(),
            |c| chunks.push_str(c),
        )
        .await
        .unwrap();
        assert_eq!(r.output, "red\n");
        assert_eq!(r.exit_code, Some(3));
        assert!(!r.cancelled && !r.truncated);
        assert_eq!(chunks, "red\n");
    }
}
