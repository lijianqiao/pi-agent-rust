//! Extension tests on the faux provider: a Rust extension, a process extension (Python)
//! and the Node host running examples from the original pi.
//!
//! Every command a test expects an extension to block is harmless if it ran anyway.

use super::*;
use crate::auth_storage::AuthStorage;
use crate::model_registry::ModelRegistry;
use crate::session::SessionOptions;
use crate::settings::{SettingsManager, SharedSettings};
use pi_ai::providers::faux::{FauxBlock, FauxProvider, FauxResponse};
use pi_ai::{Message, StopReason};
use std::path::PathBuf;

/// A session on a private faux provider, with `extensions` loaded.
pub(crate) fn session_with(
    extensions: Arc<ExtensionRunner>,
    responses: Vec<FauxResponse>,
) -> (Arc<AgentSession>, FauxProvider, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    let settings = Arc::new(SharedSettings::new(SettingsManager::in_memory(json!({}))));
    let registry = ModelRegistry::new(Arc::new(AuthStorage::in_memory(Default::default())), None);
    let mut o = SessionOptions::new(
        dir.path().to_path_buf(),
        dir.path().join("agent"),
        settings,
        registry,
    );
    o.model = Some(FauxProvider::model());
    o.no_context_files = true;
    o.no_skills = true;
    o.extensions = Some(extensions);
    let s = Arc::new(AgentSession::new(o).unwrap());
    let faux = FauxProvider::new();
    faux.push_all(responses);
    let f = faux.clone();
    s.agent.set_stream_fn(Arc::new(move |m, c, o| {
        use pi_ai::provider::ApiProvider;
        f.stream(m, c, o)
    }));
    (s, faux, dir)
}

pub(crate) fn tool_call(id: &str, name: &str, args: Value) -> FauxResponse {
    FauxResponse {
        blocks: vec![FauxBlock::ToolCall {
            id: Some(id.into()),
            name: name.into(),
            arguments: args,
        }],
        stop_reason: Some(StopReason::ToolUse),
        ..Default::default()
    }
}

pub(crate) fn tool_results(s: &AgentSession) -> Vec<(String, String, bool)> {
    s.messages()
        .iter()
        .filter_map(|m| match m {
            AgentMessage::ToolResult(r) => Some((
                r.tool_name.clone(),
                r.content
                    .iter()
                    .filter_map(|c| match c {
                        Content::Text(t) => Some(t.text.clone()),
                        _ => None,
                    })
                    .collect::<String>(),
                r.is_error,
            )),
            _ => None,
        })
        .collect()
}

fn user_texts(ctx: &pi_ai::Context) -> Vec<String> {
    ctx.messages
        .iter()
        .filter_map(|m| match m {
            Message::User(u) => Some(u.content.text()),
            _ => None,
        })
        .collect()
}

/// Records what it saw; reacts like a typical extension.
#[derive(Default)]
pub(crate) struct TestExt {
    hang_on_shutdown: bool,
    seen: Mutex<Vec<String>>,
    host: Mutex<HostHandle>,
}

#[async_trait]
impl Extension for TestExt {
    fn path(&self) -> &str {
        "<test>"
    }
    fn manifest(&self) -> ExtensionManifest {
        ExtensionManifest {
            tools: vec![ToolDef {
                name: "hello".into(),
                description: "Greet someone".into(),
                parameters: json!({"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}),
                ..Default::default()
            }],
            commands: vec![CommandDef {
                name: "ping".into(),
                description: Some("Pong".into()),
            }],
            flags: vec![],
            events: [
                "session_start",
                "session_shutdown",
                "input",
                "before_agent_start",
                "tool_call",
                "tool_result",
                "agent_end",
            ]
            .map(String::from)
            .to_vec(),
        }
    }
    fn attach(&self, host: HostHandle) {
        *self.host.lock().unwrap() = host;
    }
    async fn emit(&self, event: Value, _ctx: Value) -> anyhow::Result<Value> {
        let t = event["type"].as_str().unwrap_or_default().to_string();
        self.seen.lock().unwrap().push(t.clone());
        Ok(match t.as_str() {
            "session_shutdown" if self.hang_on_shutdown => std::future::pending().await,
            "input" => {
                let text = event["text"].as_str().unwrap_or_default();
                if let Some(q) = text.strip_prefix("?q ") {
                    json!({"action": "transform", "text": format!("brief: {q}")})
                } else if text == "swallow" {
                    json!({"action": "handled"})
                } else {
                    json!({"action": "continue"})
                }
            }
            "before_agent_start" => json!({
                "systemPrompt": "OVERRIDE",
                "message": {"customType": "note", "content": "ctx-note", "display": false},
            }),
            "tool_call" => {
                let cmd = event["input"]["command"].as_str().unwrap_or_default();
                if cmd.contains("blocked-marker") {
                    json!({"block": true, "reason": "nope"})
                } else if cmd == "echo a" {
                    json!({"input": {"command": "echo patched"}})
                } else {
                    Value::Null
                }
            }
            "tool_result" if event["toolName"] == "hello" => {
                let text = event["content"][0]["text"].as_str().unwrap_or_default();
                json!({"content": [{"type": "text", "text": format!("{text} (patched)")}]})
            }
            _ => Value::Null,
        })
    }
    async fn execute_tool(
        &self,
        _name: &str,
        _id: &str,
        args: Value,
        ctx: Value,
        _on_update: ToolUpdateFn,
        _cancel: CancellationToken,
    ) -> anyhow::Result<AgentToolResult> {
        // The snapshot is there for synchronous getters.
        assert_eq!(ctx["isIdle"], json!(false));
        Ok(AgentToolResult::text(format!(
            "Hello {}",
            args["name"].as_str().unwrap_or("?")
        )))
    }
    async fn execute_command(&self, name: &str, args: &str, _ctx: Value) -> anyhow::Result<()> {
        self.seen.lock().unwrap().push(format!("{name}:{args}"));
        let host = self.host.lock().unwrap().clone();
        host.request("pi/setSessionName", json!({"name": "pinged"}))
            .await?;
        Ok(())
    }
    async fn shutdown(&self) {
        self.seen.lock().unwrap().push("stop".into());
    }
}

#[tokio::test]
async fn batch_33_shutdown_skips_hung_handlers_but_stops_every_extension() {
    let exts = [true, false, true, true, true].map(|hang_on_shutdown| {
        Arc::new(TestExt {
            hang_on_shutdown,
            ..Default::default()
        })
    });
    let runner = ExtensionRunner::new(
        exts.iter()
            .map(|e| e.clone() as Arc<dyn Extension>)
            .collect(),
    );
    tokio::time::timeout(std::time::Duration::from_secs(6), runner.shutdown())
        .await
        .unwrap();
    assert_eq!(*exts[1].seen.lock().unwrap(), ["session_shutdown", "stop"]);
    assert!(exts
        .iter()
        .all(|e| e.seen.lock().unwrap().last().unwrap() == "stop"));
    let errors = runner.take_errors();
    assert_eq!(errors.len(), 4);
    assert!(errors
        .iter()
        .all(|e| e.event == "session_shutdown" && e.error.contains("超时")));
}

#[tokio::test]
async fn rust_extension_events_tools_and_commands() {
    let ext = Arc::new(TestExt::default());
    let runner = ExtensionRunner::new(vec![ext.clone()]);
    let (s, faux, _d) = session_with(
        runner.clone(),
        vec![
            tool_call("c1", "bash", json!({"command": "echo blocked-marker"})),
            tool_call("c2", "hello", json!({"name": "Ann"})),
            tool_call("c3", "bash", json!({"command": "echo a"})),
            FauxResponse::text("done"),
        ],
    );
    assert!(s.tool_names_active().contains(&"hello".to_string()));
    s.start_extensions("startup").await;

    s.prompt("?q what", vec![]).await.unwrap();
    let reqs = faux.requests.lock().unwrap().clone();
    // input transform + before_agent_start message
    let users = user_texts(&reqs[0]);
    assert_eq!(users.last().unwrap(), "brief: what");
    let all = serde_json::to_string(&reqs[0]).unwrap();
    assert!(all.contains("ctx-note"), "custom message sent");
    // per-run system prompt override
    let system = reqs[0]
        .messages
        .iter()
        .find_map(|m| match m {
            Message::System(sm) => Some(sm.content.text()),
            _ => None,
        })
        .unwrap();
    assert_eq!(system, "OVERRIDE");

    let results = tool_results(&s);
    assert_eq!(results[0], ("bash".into(), "nope".into(), true));
    assert_eq!(
        results[1],
        ("hello".into(), "Hello Ann (patched)".into(), false)
    );
    assert_eq!(
        results[2].1.trim(),
        "patched",
        "tool_call input patch reached bash"
    );

    // The override is for that run only.
    assert!(s.agent.system_prompt() != "OVERRIDE");

    // Extension command: runs instead of a prompt and can call back into pi.
    let before = faux.requests.lock().unwrap().len();
    s.prompt("/ping hi there", vec![]).await.unwrap();
    s.prompt("swallow", vec![]).await.unwrap();
    assert_eq!(faux.requests.lock().unwrap().len(), before);
    assert_eq!(s.session_name().as_deref(), Some("pinged"));

    // Lifecycle events arrive in order through the forwarding task.
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    let seen = ext.seen.lock().unwrap().clone();
    assert_eq!(seen[0], "session_start");
    assert!(seen.contains(&"agent_end".to_string()));
    assert!(seen.contains(&"ping:hi there".to_string()));
}

#[tokio::test]
async fn settings_refresh_preserves_extension_events_and_active_tools() {
    let ext = Arc::new(TestExt::default());
    let dir = tempfile::tempdir().unwrap();
    let settings = Arc::new(SharedSettings::new(SettingsManager::in_memory(json!({}))));
    let registry = ModelRegistry::new(Arc::new(AuthStorage::in_memory(Default::default())), None);
    let mut o = SessionOptions::new(
        dir.path().to_owned(),
        dir.path().join("agent"),
        settings.clone(),
        registry,
    );
    o.extensions = Some(ExtensionRunner::new(vec![ext.clone()]));
    o.model = Some(FauxProvider::model());
    o.no_skills = true;
    o.no_context_files = true;
    let rt = crate::modes::runtime::SessionRuntime::new(
        o.template(),
        AgentSession::new(o).unwrap(),
        |_| (0, 0),
    );
    let old = rt.session();
    old.start_extensions("startup").await;
    old.set_active_tools(&["read".into(), "hello".into()]);
    settings.write().toggle_tool("grep").unwrap();
    rt.apply_menu_settings().await.unwrap();
    settings.write().toggle_efficiency();
    rt.apply_menu_settings().await.unwrap();
    let now = rt.session();
    let fake = FauxProvider::new();
    fake.push_all(vec![FauxResponse::text("done")]);
    now.agent.set_stream_fn(Arc::new(move |m, c, o| {
        use pi_ai::provider::ApiProvider;
        fake.stream(m, c, o)
    }));
    now.prompt("hello", vec![]).await.unwrap();
    tokio::time::timeout(std::time::Duration::from_secs(2), async {
        while !ext.seen.lock().unwrap().iter().any(|e| e == "agent_end") {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("设置更新后扩展仍应收到 agent_end");
    let seen = ext.seen.lock().unwrap();
    for key in ["session_start", "agent_end"] {
        assert_eq!(seen.iter().filter(|e| e.as_str() == key).count(), 1);
    }
    let mut names = now.tool_names_active();
    names.sort();
    assert_eq!(names, ["grep", "hello", "read"]);
}

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/extensions")
        .join(name)
}

fn have(cmd: &str) -> bool {
    std::process::Command::new(cmd)
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
}

/// Captures notifications and answers selects.
struct FakeUi {
    answer: Option<String>,
    notes: Mutex<Vec<String>>,
}

#[async_trait]
impl ExtensionUi for FakeUi {
    async fn select(&self, _title: &str, _options: &[String]) -> Option<String> {
        self.answer.clone()
    }
    async fn confirm(&self, _t: &str, _m: &str) -> bool {
        false
    }
    async fn input(&self, _t: &str, _p: Option<&str>) -> Option<String> {
        None
    }
    fn notify(&self, message: &str, _level: &str) {
        self.notes.lock().unwrap().push(message.to_string());
    }
}

#[tokio::test]
async fn process_extension_speaks_the_protocol() {
    if !have("python3") {
        eprintln!("skipped: python3 not found");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let (exts, errors) = loader::load_extensions(
        &[fixture("echo_ext.py")],
        dir.path(),
        &HashMap::new(),
        true,
        "rpc",
    )
    .await;
    assert!(errors.is_empty(), "{errors:?}");
    let runner = ExtensionRunner::new(exts);
    let ui = Arc::new(FakeUi {
        answer: None,
        notes: Mutex::new(vec![]),
    });
    runner.set_ui(Some(ui.clone()));
    let (s, faux, _d) = session_with(
        runner.clone(),
        vec![
            tool_call("c1", "shout", json!({"text": "hey"})),
            FauxResponse::text("ok"),
        ],
    );
    s.start_extensions("startup").await;
    s.prompt("!up quiet words", vec![]).await.unwrap();
    let reqs = faux.requests.lock().unwrap().clone();
    assert_eq!(user_texts(&reqs[0]).last().unwrap(), "QUIET WORDS");
    assert_eq!(tool_results(&s)[0], ("shout".into(), "HEY".into(), false));

    s.prompt("/stamp now", vec![]).await.unwrap();
    assert_eq!(s.session_name().as_deref(), Some("stamped now"));
    assert_eq!(ui.notes.lock().unwrap().last().unwrap(), "name=stamped now");
    runner.shutdown().await;
}

#[tokio::test]
async fn node_host_runs_original_pi_extensions() {
    if !have(&node::node_binary()) {
        eprintln!("skipped: node not found");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    // A path that does not exist: `chmod 777` on it fails harmlessly if ever run.
    let missing = dir.path().join("does-not-exist");
    let gated = format!("chmod 777 {}", missing.display());
    let paths = [
        fixture("hello.ts"),
        fixture("permission-gate.ts"),
        fixture("input-transform.ts"),
    ];
    let (exts, errors) =
        loader::load_extensions(&paths, dir.path(), &HashMap::new(), true, "interactive").await;
    assert!(errors.is_empty(), "{errors:?}");
    let runner = ExtensionRunner::new(exts);
    let ui = Arc::new(FakeUi {
        answer: Some("No".into()),
        notes: Mutex::new(vec![]),
    });
    runner.set_ui(Some(ui.clone()));
    let (s, faux, _d) = session_with(
        runner.clone(),
        vec![
            tool_call("c1", "hello", json!({"name": "Ann"})),
            tool_call("c2", "bash", json!({"command": gated})),
            FauxResponse::text("ok"),
        ],
    );
    s.start_extensions("startup").await;

    // hello.ts registers a tool (TypeBox schema → JSON Schema).
    let hello = s
        .all_tools()
        .into_iter()
        .find(|t| t.name() == "hello")
        .unwrap();
    assert_eq!(hello.parameters()["required"], json!(["name"]));

    // input-transform.ts: `?quick` rewrites, `ping` is handled with a notification.
    s.prompt("?quick What is Rust?", vec![]).await.unwrap();
    let reqs = faux.requests.lock().unwrap().clone();
    assert_eq!(
        user_texts(&reqs[0]).last().unwrap(),
        "Respond briefly in 1-2 sentences: What is Rust?"
    );
    let results = tool_results(&s);
    assert_eq!(results[0], ("hello".into(), "Hello, Ann!".into(), false));
    // permission-gate.ts asked the UI, which said "No".
    assert_eq!(results[1], ("bash".into(), "Blocked by user".into(), true));

    let n = faux.requests.lock().unwrap().len();
    s.prompt("ping", vec![]).await.unwrap();
    assert_eq!(faux.requests.lock().unwrap().len(), n);
    assert!(ui.notes.lock().unwrap().contains(&"pong".to_string()));

    // Without a UI the gate blocks by itself.
    runner.set_ui(None);
    faux.push_all(vec![
        tool_call("c3", "bash", json!({"command": gated})),
        FauxResponse::text("ok"),
    ]);
    s.prompt("again", vec![]).await.unwrap();
    let last = tool_results(&s).pop().unwrap();
    assert_eq!(last.1, "Dangerous command blocked (no UI for confirmation)");
    runner.shutdown().await;
}

#[test]
fn discovery_follows_the_original_rules() {
    let d = tempfile::tempdir().unwrap();
    let cwd = d.path().join("proj");
    let agent = d.path().join("agent");
    let local = cwd.join(".pi/extensions");
    std::fs::create_dir_all(local.join("pkg")).unwrap();
    std::fs::create_dir_all(local.join("withindex")).unwrap();
    std::fs::create_dir_all(agent.join("extensions")).unwrap();
    std::fs::write(local.join("a.ts"), "").unwrap();
    std::fs::write(local.join("notes.md"), "").unwrap();
    std::fs::write(local.join("withindex/index.ts"), "").unwrap();
    std::fs::write(local.join("pkg/main.js"), "").unwrap();
    std::fs::write(
        local.join("pkg/package.json"),
        r#"{"pi": {"extensions": ["main.js"]}}"#,
    )
    .unwrap();
    std::fs::write(agent.join("extensions/g.js"), "").unwrap();
    let names = |paths: Vec<PathBuf>| -> Vec<String> {
        paths
            .iter()
            .map(|p| {
                p.strip_prefix(d.path())
                    .unwrap()
                    .to_string_lossy()
                    .replace('\\', "/")
            })
            .collect()
    };
    let o = loader::DiscoverOptions {
        cwd: &cwd,
        agent_dir: &agent,
        configured: vec!["../agent/extensions/g.js".into(), "extra.ts".into()],
        discover: true,
        project_trusted: true,
    };
    assert_eq!(
        names(loader::discover_extension_paths(&o)),
        [
            "proj/.pi/extensions/a.ts",
            "proj/.pi/extensions/pkg/main.js",
            "proj/.pi/extensions/withindex/index.ts",
            "agent/extensions/g.js",
            "proj/extra.ts",
        ]
    );
    let o = loader::DiscoverOptions {
        discover: false,
        project_trusted: true,
        configured: vec!["extra.ts".into()],
        ..o
    };
    assert_eq!(
        names(loader::discover_extension_paths(&o)),
        ["proj/extra.ts"]
    );
}
