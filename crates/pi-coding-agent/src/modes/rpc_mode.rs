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
use super::output::Output;
pub use super::runtime::SessionRuntime as RpcRuntime;
use crate::input_limits::{read_line, PROTOCOL_BYTES};
use crate::session::{AgentSession, SessionOptions, StreamingBehavior};
use pi_ai::{ImageContent, ThinkingLevel};
use serde_json::{json, Value};
use std::sync::Arc;
use tokio::sync::Semaphore;

#[tokio::test]
async fn batch_21_rpc_model_does_not_expose_headers() {
    use crate::auth_storage::AuthStorage;
    use crate::model_registry::ModelRegistry;
    use crate::settings::{SettingsManager, SharedSettings};
    let dir = tempfile::tempdir().unwrap();
    let mut o = SessionOptions::new(
        dir.path().to_owned(),
        dir.path().join("agent"),
        Arc::new(SharedSettings::new(SettingsManager::in_memory(json!({})))),
        ModelRegistry::new(Arc::new(AuthStorage::in_memory(Default::default())), None),
    );
    let mut model = pi_ai::providers::faux::FauxProvider::model();
    model.headers = Some(std::collections::HashMap::from([(
        "x-test".into(),
        "rpc-private-marker".into(),
    )]));
    o.model = Some(model.clone());
    o.no_context_files = true;
    o.no_skills = true;
    let rt = RpcRuntime::new(o.template(), AgentSession::new(o).unwrap(), |_| (0, 0));
    let output = Output::new(std::io::sink()).unwrap();
    let resp = handle_command(&rt, &json!({"type":"get_state"}), rt.session(), &output)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(resp["data"]["model"]["id"], model.id);
    assert!(resp["data"]["model"].get("headers").is_none());
    assert!(!resp.to_string().contains("rpc-private-marker"));
    assert_eq!(rt.session().model().unwrap().headers, model.headers);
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

fn validate(cmd: &Value) -> Result<Vec<ImageContent>, String> {
    use base64::Engine;
    let ty = str_field(cmd, "type").ok_or("缺少命令类型")?;
    let required = |k: &str| str_field(cmd, k).ok_or_else(|| format!("{k} 必须为字符串"));
    match ty {
        "prompt" | "steer" | "follow_up" => {
            required("message")?;
            if cmd.get("streamingBehavior").is_some()
                && !matches!(
                    str_field(cmd, "streamingBehavior"),
                    Some("steer" | "followUp")
                )
            {
                return Err("streamingBehavior 无效".into());
            }
            if let Some(images) = cmd.get("images") {
                let items = images.as_array().ok_or("images 必须为数组")?;
                if items.len() > 16 {
                    return Err("每条命令最多 16 张图片".into());
                }
                let mut result = vec![];
                for item in items {
                    if item.get("type").is_some_and(|v| v != "image") {
                        return Err("图片类型无效".into());
                    }
                    let img: ImageContent =
                        serde_json::from_value(item.clone()).map_err(|_| "图片字段无效")?;
                    let bytes = base64::engine::general_purpose::STANDARD
                        .decode(&img.data)
                        .map_err(|_| "图片 Base64 无效")?;
                    if crate::tools::mime::detect_supported_image_mime_type(&bytes)
                        != Some(img.mime_type.as_str())
                    {
                        return Err("图片格式与 MIME 类型不符".into());
                    }
                    result.push(img);
                }
                return Ok(result);
            }
        }
        "set_auto_retry" | "set_auto_compaction" => {
            cmd["enabled"].as_bool().ok_or("enabled 必须为布尔值")?;
        }
        "set_steering_mode" | "set_follow_up_mode" => {
            if !matches!(required("mode")?, "all" | "one-at-a-time") {
                return Err("队列模式无效".into());
            }
        }
        "set_model" => {
            required("provider")?;
            required("modelId")?;
        }
        "bash" => {
            required("command")?;
            if cmd
                .get("excludeFromContext")
                .is_some_and(|v| !v.is_boolean())
            {
                return Err("excludeFromContext 必须为布尔值".into());
            }
        }
        "switch_session" => {
            required("sessionPath")?;
        }
        "fork" => {
            required("entryId")?;
        }
        "set_session_name" => {
            required("name")?;
        }
        _ => {}
    }
    for key in ["parentSession", "outputPath", "since", "customInstructions"] {
        if cmd.get(key).is_some() {
            required(key)?;
        }
    }
    Ok(vec![])
}

fn str_field<'a>(v: &'a Value, k: &str) -> Option<&'a str> {
    v.get(k).and_then(Value::as_str)
}

/// Handle one command. `None` when the response is sent later (prompt).
fn sanitize_model_for_rpc(model: &pi_ai::Model) -> Value {
    let mut value = serde_json::to_value(model).unwrap_or_default();
    if let Some(fields) = value.as_object_mut() {
        fields.remove("headers");
    }
    value
}

async fn handle_command(
    rt: &Arc<RpcRuntime>,
    cmd: &Value,
    s: Arc<AgentSession>,
    output: &Output,
) -> Result<Option<Value>, String> {
    let imgs = validate(cmd)?;
    let id = cmd.get("id").cloned();
    let ty = str_field(cmd, "type").unwrap_or("");
    let ok = |data: Option<Value>| Ok(Some(success(&id, ty, data)));
    if matches!(
        ty,
        "set_model" | "cycle_model" | "set_thinking_level" | "cycle_thinking_level"
    ) {
        s.check_saved().await?;
    }
    match ty {
        "prompt" => {
            let message = str_field(cmd, "message").unwrap_or_default().to_string();
            let behavior = match str_field(cmd, "streamingBehavior") {
                Some("steer") => Some(StreamingBehavior::Steer),
                Some("followUp") => Some(StreamingBehavior::FollowUp),
                _ => None,
            };
            // 外层任务持有许可和会话，不在这里再启动脱离监管的任务。
            let mut accepted = false;
            let result = s
                .prompt_with(&message, imgs, behavior, |d| {
                    accepted = true;
                    output.json(&success(&id, "prompt", Some(json!({ "disposition": d }))));
                })
                .await;
            if let Err(e) = result {
                if !accepted {
                    return Err(e);
                }
                // 确认后不得再回第二条 response，也不能把 agent_end 当作保存成功。
                let event = if s.save_status().is_err() {
                    "save"
                } else {
                    "prompt"
                };
                let mut notice = json!({"type":"extension_error","extensionPath":"session","event":event,"error":e});
                if let Some(id) = id {
                    notice["id"] = id;
                }
                output.json(&notice);
            }
            Ok(None)
        }
        "steer" => {
            let d = s.steer(str_field(cmd, "message").unwrap_or_default(), imgs)?;
            ok(Some(json!({ "disposition": d })))
        }
        "follow_up" => {
            let d = s.follow_up(str_field(cmd, "message").unwrap_or_default(), imgs)?;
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
            rt.new_session(str_field(cmd, "parentSession").map(String::from))
                .await?;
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
            if let Err(e) = s.save_status() {
                state["saveError"] = json!(e);
            }
            if let Some(m) = s.model() {
                state["model"] = sanitize_model_for_rpc(&m);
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
            ok(Some(sanitize_model_for_rpc(&model)))
        }
        "cycle_model" => match s.cycle_model()? {
            None => ok(Some(Value::Null)),
            Some((model, level)) => ok(Some(json!({
                "model": sanitize_model_for_rpc(&model), "thinkingLevel": level.as_str(), "isScoped": false
            }))),
        },
        "get_available_models" => ok(Some(
            json!({ "models": s.available_models().iter().map(sanitize_model_for_rpc).collect::<Vec<_>>() }),
        )),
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
            let output = output.clone();
            let r = s
                .execute_bash(&command, exclude, move |delta| {
                    let mut v = json!({ "type": "bash_execution_update", "delta": delta });
                    if let Some(i) = &id2 {
                        v["id"] = i.clone();
                    }
                    output.json(&v);
                })
                .await?;
            ok(Some(serde_json::to_value(r).unwrap_or_default()))
        }
        "abort_bash" => {
            s.abort_bash();
            ok(None)
        }
        "get_session_stats" => ok(Some(
            serde_json::to_value(s.session_stats()?).unwrap_or_default(),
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
            let text = rt
                .fork(str_field(cmd, "entryId").unwrap_or_default(), false)
                .await?;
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
            rt.fork(&leaf, true).await?;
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
            let start = sm.entries().len() - entries.len();
            let entries = sm.wire_entries().skip(start).collect::<Vec<_>>();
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
            s.set_session_name(name).await?;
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
    let Ok(output) = Output::new(std::io::stdout()) else {
        return 1;
    };
    let events = output.clone();
    let rt = RpcRuntime::new(template, session, move |s| {
        let agent = events.clone();
        let session = events.clone();
        let a = s.subscribe(move |e| agent.json(&to_json_event(e)));
        let b = s.events.subscribe(move |e| session.json(e));
        (a, b)
    });
    let mut background = super::BackgroundTasks::default();
    let code = tokio::select! {
        biased;
        _=output.wait()=>1,
        code=commands(&rt,&output,&mut background)=>code,
    };
    let s = rt.session();
    background.stop(&s);
    background.drain().await;
    s.extensions.shutdown().await;
    if output.finish().await {
        code
    } else {
        1
    }
}

async fn commands(
    rt: &Arc<RpcRuntime>,
    output: &Output,
    background: &mut super::BackgroundTasks,
) -> i32 {
    rt.session().start_extensions("startup").await;
    let mut input = tokio::io::BufReader::new(tokio::io::stdin());
    let tasks = Arc::new(Semaphore::new(8));
    let mut code = 0;
    while !output.failed() {
        let line = match read_line(&mut input, PROTOCOL_BYTES).await {
            Ok(Some(l)) => l,
            Ok(None) => break,
            Err(e) => {
                output.json(&error(&None, "read", &e.to_string()));
                code = 1;
                break;
            }
        };
        if line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        let cmd: Value = match serde_json::from_slice(&line) {
            Ok(v) => v,
            Err(e) => {
                output.json(&error(
                    &None,
                    "parse",
                    &format!("Failed to parse command: {e}"),
                ));
                continue;
            }
        };
        if !cmd.is_object() {
            output.json(&error(&None, "parse", "Expected a JSON object"));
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
        let concurrent = matches!(ty.as_str(), "compact" | "bash" | "prompt");
        let permit = if concurrent {
            let Ok(guard) = tasks.clone().try_acquire_owned() else {
                output.json(&error(&id, &ty, "并发任务已达上限"));
                continue;
            };
            Some(guard)
        } else {
            None
        };
        let session = rt.session();
        let output = output.clone();
        let fut = async move {
            let _permit = permit;
            match handle_command(&rt2, &cmd, session, &output).await {
                Ok(Some(resp)) => output.json(&resp),
                Ok(None) => {}
                Err(e) => output.json(&error(&id, &ty, &e)),
            }
        };
        if concurrent {
            background.spawn(&tokio::runtime::Handle::current(), fut);
        } else {
            fut.await;
        }
    }
    code
}
