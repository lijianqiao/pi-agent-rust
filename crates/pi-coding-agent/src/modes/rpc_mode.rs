//! RPC mode (port of `modes/rpc/rpc-mode.ts`, `rpc-types.ts`, `jsonl.ts`): headless
//! operation over JSON lines.
//!
//! - stdin: commands `{"id"?, "type": "...", ...}`, one per line.
//! - stdout: responses `{"id"?, "type": "response", "command", "success", "data"?|"error"?}`
//!   and every agent/session event as it happens.
//!
//! A `prompt` responds as soon as the prompt is accepted (`disposition`), then streams its
//! events; other commands respond when done. The process exits when stdin closes.

use super::json_event::to_json_event;
pub use super::runtime::SessionRuntime as RpcRuntime;
use crate::session::{AgentSession, SessionOptions, StreamingBehavior};
use pi_ai::{ImageContent, ThinkingLevel};
use serde_json::{json, Value};
use std::io::Write;
use std::sync::{Arc, Mutex};
use tokio::io::AsyncBufReadExt;

/// Write one JSON line to stdout.
fn output(v: &Value) {
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "{v}");
    let _ = out.flush();
}

fn success(id: &Option<Value>, command: &str, data: Option<Value>) -> Value {
    let mut v = json!({ "type": "response", "command": command, "success": true });
    if let Some(id) = id {
        v["id"] = id.clone();
    }
    if let Some(d) = data {
        v["data"] = d;
    }
    v
}

fn error(id: &Option<Value>, command: &str, message: &str) -> Value {
    let mut v =
        json!({ "type": "response", "command": command, "success": false, "error": message });
    if let Some(id) = id {
        v["id"] = id.clone();
    }
    v
}

fn images(v: &Value) -> Vec<ImageContent> {
    v.get("images")
        .and_then(|i| serde_json::from_value(i.clone()).ok())
        .unwrap_or_default()
}

fn str_field<'a>(v: &'a Value, k: &str) -> Option<&'a str> {
    v.get(k).and_then(Value::as_str)
}

/// Handle one command. `None` when the response is sent later (prompt).
async fn handle_command(rt: &Arc<RpcRuntime>, cmd: &Value) -> Result<Option<Value>, String> {
    let id = cmd.get("id").cloned();
    let ty = str_field(cmd, "type").unwrap_or("");
    let s = rt.session();
    let ok = |data: Option<Value>| Ok(Some(success(&id, ty, data)));
    match ty {
        "prompt" => {
            let message = str_field(cmd, "message").unwrap_or_default().to_string();
            let behavior = match str_field(cmd, "streamingBehavior") {
                Some("steer") => Some(StreamingBehavior::Steer),
                Some("followUp") => Some(StreamingBehavior::FollowUp),
                _ => None,
            };
            let imgs = images(cmd);
            // The run continues in the background; the response goes out once the prompt
            // is accepted, and errors before that become the response.
            tokio::spawn(async move {
                let accepted = Arc::new(Mutex::new(false));
                let acc = accepted.clone();
                let id2 = id.clone();
                let r = s
                    .prompt_with(&message, imgs, behavior, move |d| {
                        *acc.lock().unwrap() = true;
                        output(&success(&id2, "prompt", Some(json!({ "disposition": d }))));
                    })
                    .await;
                if let Err(e) = r {
                    if !*accepted.lock().unwrap() {
                        output(&error(&id, "prompt", &e));
                    }
                }
            });
            Ok(None)
        }
        "steer" => {
            let d = s.steer(str_field(cmd, "message").unwrap_or_default(), images(cmd));
            ok(Some(json!({ "disposition": d })))
        }
        "follow_up" => {
            let d = s.follow_up(str_field(cmd, "message").unwrap_or_default(), images(cmd));
            ok(Some(json!({ "disposition": d })))
        }
        "abort" => {
            s.abort();
            s.wait_for_idle().await;
            ok(None)
        }
        "clear_queue" => {
            let (steering, follow_up) = s.clear_queue();
            ok(Some(json!({ "steering": steering, "followUp": follow_up })))
        }
        "new_session" => {
            rt.new_session(str_field(cmd, "parentSession").map(String::from))?;
            ok(Some(json!({ "cancelled": false })))
        }
        "get_state" => {
            let mut state = json!({
                "thinkingLevel": s.thinking_level().as_str(),
                "isStreaming": s.is_streaming(),
                "isCompacting": s.is_compacting(),
                "steeringMode": s.steering_mode(),
                "followUpMode": s.follow_up_mode(),
                "sessionId": s.session_id(),
                "autoCompactionEnabled": s.auto_compaction_enabled(),
                "messageCount": s.conversation_messages().len(),
                "pendingMessageCount": s.pending_message_count(),
            });
            if let Err(e) = s.check_saved() {
                state["saveError"] = json!(e);
            }
            if let Some(m) = s.model() {
                state["model"] = serde_json::to_value(m).unwrap_or_default();
            }
            if let Some(f) = s.session_file() {
                state["sessionFile"] = json!(f);
            }
            if let Some(n) = s.session_name() {
                state["sessionName"] = json!(n);
            }
            ok(Some(state))
        }
        "set_model" => {
            let (p, m) = (
                str_field(cmd, "provider").unwrap_or_default(),
                str_field(cmd, "modelId").unwrap_or_default(),
            );
            let Some(model) = s
                .available_models()
                .into_iter()
                .find(|x| x.provider == p && x.id == m)
            else {
                return Ok(Some(error(&id, ty, &format!("Model not found: {p}/{m}"))));
            };
            s.set_model(model.clone())?;
            ok(Some(serde_json::to_value(model).unwrap_or_default()))
        }
        "cycle_model" => match s.cycle_model()? {
            None => ok(Some(Value::Null)),
            Some((model, level)) => ok(Some(json!({
                "model": model, "thinkingLevel": level.as_str(), "isScoped": false
            }))),
        },
        "get_available_models" => ok(Some(json!({ "models": s.available_models() }))),
        "set_thinking_level" => {
            let level = str_field(cmd, "level")
                .and_then(ThinkingLevel::parse)
                .ok_or_else(|| "Invalid thinking level".to_string())?;
            s.set_thinking_level(level)?;
            ok(None)
        }
        "cycle_thinking_level" => match s.cycle_thinking_level()? {
            None => ok(Some(Value::Null)),
            Some(l) => ok(Some(json!({ "level": l.as_str() }))),
        },
        "get_available_thinking_levels" => {
            let levels: Vec<&str> = s
                .available_thinking_levels()
                .iter()
                .map(|l| l.as_str())
                .collect();
            ok(Some(json!({ "levels": levels })))
        }
        "set_steering_mode" => {
            s.set_steering_mode(str_field(cmd, "mode").unwrap_or("one-at-a-time"));
            ok(None)
        }
        "set_follow_up_mode" => {
            s.set_follow_up_mode(str_field(cmd, "mode").unwrap_or("one-at-a-time"));
            ok(None)
        }
        "compact" => {
            let r = s.compact(str_field(cmd, "customInstructions")).await?;
            ok(Some(serde_json::to_value(r).unwrap_or_default()))
        }
        "set_auto_compaction" => {
            s.set_auto_compaction_enabled(
                cmd.get("enabled").and_then(Value::as_bool).unwrap_or(true),
            );
            ok(None)
        }
        "set_auto_retry" => {
            s.set_auto_retry_enabled(cmd.get("enabled").and_then(Value::as_bool).unwrap_or(true));
            ok(None)
        }
        "abort_retry" => {
            s.abort_retry();
            ok(None)
        }
        "bash" => {
            let command = str_field(cmd, "command").unwrap_or_default().to_string();
            let exclude = cmd
                .get("excludeFromContext")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let id2 = id.clone();
            let r = s
                .execute_bash(&command, exclude, move |delta| {
                    let mut v = json!({ "type": "bash_execution_update", "delta": delta });
                    if let Some(i) = &id2 {
                        v["id"] = i.clone();
                    }
                    output(&v);
                })
                .await?;
            ok(Some(serde_json::to_value(r).unwrap_or_default()))
        }
        "abort_bash" => {
            s.abort_bash();
            ok(None)
        }
        "get_session_stats" => ok(Some(
            serde_json::to_value(s.session_stats()).unwrap_or_default(),
        )),
        "export_html" => {
            let path = crate::share::export(&s, str_field(cmd, "outputPath"))?;
            ok(Some(json!({"path":path})))
        }
        "switch_session" => {
            rt.switch_session(str_field(cmd, "sessionPath").unwrap_or_default())
                .await?;
            ok(Some(json!({ "cancelled": false })))
        }
        "fork" => {
            let text = rt.fork(str_field(cmd, "entryId").unwrap_or_default(), false)?;
            ok(Some(json!({ "text": text, "cancelled": false })))
        }
        "clone" => {
            let leaf = s
                .session_manager
                .lock()
                .unwrap()
                .leaf_id()
                .map(String::from);
            let Some(leaf) = leaf else {
                return Ok(Some(error(
                    &id,
                    ty,
                    "Cannot clone session: no current entry selected",
                )));
            };
            rt.fork(&leaf, true)?;
            ok(Some(json!({ "cancelled": false })))
        }
        "get_fork_messages" => {
            let messages: Vec<Value> = s
                .user_messages_for_forking()
                .into_iter()
                .map(|(entry_id, text)| json!({ "entryId": entry_id, "text": text }))
                .collect();
            ok(Some(json!({ "messages": messages })))
        }
        "get_entries" => {
            let sm = s.session_manager.lock().unwrap();
            let mut entries = sm.entries();
            if let Some(since) = str_field(cmd, "since") {
                match entries.iter().position(|e| e.id == since) {
                    Some(i) => entries = &entries[i + 1..],
                    None => return Ok(Some(error(&id, ty, &format!("Entry not found: {since}")))),
                }
            }
            ok(Some(json!({ "entries": entries, "leafId": sm.leaf_id() })))
        }
        "get_tree" => {
            let sm = s.session_manager.lock().unwrap();
            ok(Some(
                json!({ "tree": sm.rpc_tree()?, "leafId": sm.leaf_id() }),
            ))
        }
        "get_last_assistant_text" => ok(Some(json!({ "text": s.last_assistant_text() }))),
        "set_session_name" => {
            let name = str_field(cmd, "name").unwrap_or_default().trim();
            if name.is_empty() {
                return Ok(Some(error(&id, ty, "Session name cannot be empty")));
            }
            s.set_session_name(name)?;
            ok(None)
        }
        "get_messages" => ok(Some(json!({ "messages": s.conversation_messages() }))),
        "get_commands" => {
            let commands: Vec<Value> = s
                .skills
                .iter()
                .map(|sk| {
                    json!({
                        "name": format!("skill:{}", sk.name),
                        "description": sk.description,
                        "source": "skill",
                        "sourceInfo": {
                            "path": sk.file_path,
                            "source": sk.source,
                            "scope": if sk.source == "project" { "project" } else { "user" },
                            "origin": "top-level",
                            "baseDir": sk.base_dir,
                        }
                    })
                })
                .collect();
            ok(Some(json!({ "commands": commands })))
        }
        other => Ok(Some(error(
            &id,
            other,
            &format!("Unknown command: {other}"),
        ))),
    }
}

/// Run RPC mode until stdin closes. Returns the exit code.
pub async fn run_rpc_mode(template: SessionOptions, session: AgentSession) -> i32 {
    let rt = RpcRuntime::new(template, session, |s| {
        let a = s.subscribe(|e| output(&to_json_event(e)));
        let b = s
            .events
            .subscribe(|e| output(&serde_json::to_value(e).unwrap_or_default()));
        (a, b)
    });
    rt.session().start_extensions("startup").await;
    let mut lines = tokio::io::BufReader::new(tokio::io::stdin()).lines();
    loop {
        let line = match lines.next_line().await {
            Ok(Some(l)) => l,
            Ok(None) | Err(_) => break,
        };
        let line = line.strip_suffix('\r').unwrap_or(&line);
        if line.trim().is_empty() {
            continue;
        }
        let cmd: Value = match serde_json::from_str(line) {
            Ok(v) => v,
            Err(e) => {
                output(&error(
                    &None,
                    "parse",
                    &format!("Failed to parse command: {e}"),
                ));
                continue;
            }
        };
        if !cmd.is_object() {
            output(&error(&None, "parse", "Expected a JSON object"));
            continue;
        }
        if cmd.get("type").and_then(Value::as_str) == Some("extension_ui_response") {
            // Extension UI requests come with extensions (M6); nothing is pending yet.
            continue;
        }
        let ty = cmd
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let id = cmd.get("id").cloned();
        let rt2 = rt.clone();
        // Long commands (compact, bash) run concurrently so `abort` and queries still work.
        let concurrent = matches!(ty.as_str(), "compact" | "bash");
        let fut = async move {
            match handle_command(&rt2, &cmd).await {
                Ok(Some(resp)) => output(&resp),
                Ok(None) => {}
                Err(e) => output(&error(&id, &ty, &e)),
            }
        };
        if concurrent {
            tokio::spawn(fut);
        } else {
            fut.await;
        }
    }
    // stdin closed: stop work in progress and exit.
    let s = rt.session();
    s.abort();
    s.abort_bash();
    s.extensions.shutdown().await;
    0
}
