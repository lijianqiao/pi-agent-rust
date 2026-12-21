//! Print mode (single shot): send the prompts, print the result, exit (port of
//! `modes/print-mode.ts`).
//!
//! - `pi -p "prompt"`: text mode, prints the final assistant text.
//! - `pi --mode json "prompt"`: one JSON line per agent event.

use super::json_event::to_json_event;
use crate::session::AgentSession;
use pi_agent::types::AgentMessage;
use pi_ai::{Content, ImageContent, StopReason};
use std::io::Write;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrintOutput {
    Text,
    Json,
}

pub struct PrintModeOptions {
    pub mode: PrintOutput,
    /// Prompts sent after the initial message.
    pub messages: Vec<String>,
    /// First prompt (stdin + `@file` text + first CLI message).
    pub initial_message: Option<String>,
    pub initial_images: Vec<ImageContent>,
    /// Session header line written first in JSON mode (sessions arrive in M4).
    pub header: Option<serde_json::Value>,
}

/// Run print mode and return the process exit code.
pub async fn run_print_mode(session: &AgentSession, o: PrintModeOptions) -> i32 {
    if o.mode == PrintOutput::Json {
        if let Some(h) = &o.header {
            println!("{h}");
        }
        // Every agent event becomes one line on stdout, written as it happens.
        session.events.subscribe(|event| {
            if let Ok(line) = serde_json::to_string(event) {
                println!("{line}");
            }
        });
        session.subscribe(|event| {
            let line = to_json_event(event).to_string();
            let mut out = std::io::stdout().lock();
            let _ = writeln!(out, "{line}");
            let _ = out.flush();
        });
    }

    let result = async {
        if let Some(text) = &o.initial_message {
            session.prompt(text, o.initial_images.clone()).await?;
        }
        for m in &o.messages {
            session.prompt(m, vec![]).await?;
        }
        Ok::<(), String>(())
    }
    .await;
    if let Err(e) = result {
        eprintln!("{e}");
        return 1;
    }

    let mut exit_code = 0;
    if o.mode == PrintOutput::Text {
        if let Some(AgentMessage::Assistant(a)) = session.messages().last() {
            if matches!(a.stop_reason, StopReason::Error | StopReason::Aborted) {
                let msg = a
                    .error_message
                    .clone()
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| format!("Request {}", a.stop_reason.as_str()));
                eprintln!("{msg}");
                exit_code = 1;
            } else {
                let mut out = std::io::stdout().lock();
                for c in &a.content {
                    if let Content::Text(t) = c {
                        let _ = writeln!(out, "{}", t.text);
                    }
                }
                let _ = out.flush();
                if a.stop_reason == StopReason::Length {
                    eprintln!("Response was truncated: the model reached its output token limit.");
                    exit_code = 1;
                }
            }
        }
    }
    let _ = std::io::stdout().flush();
    exit_code
}
