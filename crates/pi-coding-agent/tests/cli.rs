//! End-to-end tests of the `pi` binary. No network and no API key: the `faux` provider plays
//! the model from a JSON script (`PI_FAUX_SCRIPT`).

use serde_json::{json, Value};
use std::io::Write;
use std::process::{Command, Output, Stdio};

struct Sandbox {
    dir: tempfile::TempDir,
}

impl Sandbox {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("agent")).unwrap();
        std::fs::create_dir_all(dir.path().join("work")).unwrap();
        Sandbox { dir }
    }
    fn work(&self) -> std::path::PathBuf {
        self.dir.path().join("work")
    }
    fn cmd(&self, script: Option<Value>) -> Command {
        let mut c = Command::new(env!("CARGO_BIN_EXE_pi-rs"));
        c.current_dir(self.work())
            .env("HOME", self.dir.path())
            .env("USERPROFILE", self.dir.path())
            .env("PI_RS_AGENT_DIR", self.dir.path().join("agent"))
            .env_remove("PI_CODING_AGENT_DIR")
            .env_remove("PI_FAUX_SCRIPT");
        for k in [
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "ANTHROPIC_OAUTH_TOKEN",
            "GEMINI_API_KEY",
        ] {
            c.env_remove(k);
        }
        if let Some(s) = script {
            let p = self.dir.path().join("script.json");
            std::fs::write(&p, s.to_string()).unwrap();
            c.env("PI_FAUX_SCRIPT", p);
        }
        c
    }
    fn run(&self, script: Option<Value>, args: &[&str], stdin: Option<&str>) -> Output {
        let mut c = self.cmd(script);
        c.args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = c.spawn().unwrap();
        {
            let mut i = child.stdin.take().unwrap();
            if let Some(s) = stdin {
                i.write_all(s.as_bytes()).unwrap();
            }
        }
        child.wait_with_output().unwrap()
    }
}

fn s(b: &[u8]) -> String {
    String::from_utf8_lossy(b).to_string()
}

#[test]
fn version_and_help() {
    let sb = Sandbox::new();
    let o = sb.run(None, &["--version"], None);
    assert!(o.status.success());
    assert_eq!(s(&o.stdout).trim(), env!("CARGO_PKG_VERSION"));
    let o = sb.run(None, &["--help"], None);
    assert!(s(&o.stdout).contains("Usage:"));
    let o = sb.run(None, &["-z"], None);
    assert_eq!(o.status.code(), Some(1));
    assert!(s(&o.stderr).contains("Error: Unknown option: -z"));
}

#[test]
fn print_mode_runs_tools_and_prints_answer() {
    let sb = Sandbox::new();
    let script = json!([
        { "blocks": [{ "type": "toolCall", "name": "write",
            "arguments": { "path": "hello.txt", "content": "hi from pi\n" } }],
          "stopReason": "toolUse" },
        { "blocks": [{ "type": "text", "text": "Wrote hello.txt" }] }
    ]);
    let o = sb.run(
        Some(script),
        &["--model", "faux/faux-1", "-p", "create hello.txt"],
        None,
    );
    assert!(o.status.success(), "stderr: {}", s(&o.stderr));
    assert_eq!(s(&o.stdout), "Wrote hello.txt\n");
    assert_eq!(
        std::fs::read_to_string(sb.work().join("hello.txt")).unwrap(),
        "hi from pi\n"
    );
}

#[test]
fn json_mode_streams_events_without_partial() {
    let sb = Sandbox::new();
    let script = json!([
        { "blocks": [{ "type": "toolCall", "id": "call_1", "name": "ls", "arguments": {} }],
          "stopReason": "toolUse" },
        { "blocks": [{ "type": "text", "text": "done" }] }
    ]);
    let o = sb.run(
        Some(script),
        &[
            "--model",
            "faux/faux-1",
            "--tools",
            "ls",
            "--mode",
            "json",
            "list",
        ],
        None,
    );
    assert!(o.status.success(), "stderr: {}", s(&o.stderr));
    let events: Vec<Value> = s(&o.stdout)
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let types: Vec<&str> = events.iter().map(|e| e["type"].as_str().unwrap()).collect();
    assert_eq!(types.first(), Some(&"agent_start"));
    assert_eq!(types.last(), Some(&"agent_end"));
    assert!(types.contains(&"tool_execution_end"));
    for e in events.iter().filter(|e| e["type"] == "message_update") {
        assert!(e["assistantMessageEvent"].get("partial").is_none());
        assert!(e.get("usage").is_some());
    }
    let start = events
        .iter()
        .find(|e| e["assistantMessageEvent"]["type"] == "toolcall_start")
        .unwrap();
    assert_eq!(start["assistantMessageEvent"]["id"], "call_1");
    assert_eq!(start["assistantMessageEvent"]["toolName"], "ls");
}

#[test]
fn stdin_and_file_args_build_the_prompt() {
    let sb = Sandbox::new();
    std::fs::write(sb.work().join("notes.md"), "NOTES").unwrap();
    // Empty script → the faux model echoes the last user message.
    let o = sb.run(
        Some(json!([])),
        &["--model", "faux/faux-1", "@notes.md", "summarize"],
        Some("PIPED\n"),
    );
    assert!(o.status.success(), "stderr: {}", s(&o.stderr));
    let out = s(&o.stdout);
    assert!(out.starts_with("faux: PIPED<file name=\""), "{out}");
    assert!(
        out.contains("notes.md\">\nNOTES\n</file>\nsummarize"),
        "{out}"
    );
}

#[test]
fn explicit_and_restored_models_precede_scope_without_saving_defaults() {
    let sb = Sandbox::new();
    let session = sb.work().join("saved.jsonl");
    let settings = sb.dir.path().join("agent/settings.json");
    let other = pi_ai::models::models_for_provider("openai").remove(0).id;
    let scope = format!("openai/{other}");
    for (provider, model, explicit) in [("faux", "faux-1", false), ("openai", other.as_str(), true)]
    {
        let header = json!({"type":"session","version":3,"id":"saved","timestamp":"2026-12-21T00:00:00Z","cwd":sb.work()});
        let change = json!({"type":"model_change","id":"change","parentId":null,"timestamp":"2026-12-21T00:00:00Z","provider":provider,"modelId":model});
        std::fs::write(&session, format!("{header}\n{change}\n")).unwrap();
        let mut args = vec!["--session", "saved.jsonl", "--models", &scope, "-p", "hi"];
        if explicit {
            args.extend(["--model", "faux/faux-1"]);
        }
        let out = sb.run(Some(json!([])), &args, None);
        assert!(out.status.success(), "{}", s(&out.stderr));
        assert_eq!(s(&out.stdout).trim(), "faux: hi");
        assert!(!settings.exists());
    }
}

#[test]
fn errors_without_auth_or_model() {
    let sb = Sandbox::new();
    let id = pi_ai::models::models_for_provider("openai").remove(0).id;
    let o = sb.run(
        None,
        &["--model", &format!("openai/{id}"), "-p", "hi"],
        None,
    );
    assert_eq!(o.status.code(), Some(1));
    assert!(
        s(&o.stderr).starts_with("No API key found for openai."),
        "{}",
        s(&o.stderr)
    );

    let o = sb.run(None, &["-p", "hi"], None);
    assert_eq!(o.status.code(), Some(1));
    assert!(
        s(&o.stderr).starts_with("No model selected."),
        "{}",
        s(&o.stderr)
    );

    let o = sb.run(None, &["--list-models"], None);
    assert!(s(&o.stdout).starts_with("No models available."));
    let o = sb.run(Some(json!([])), &["--list-models", "faux"], None);
    assert!(
        s(&o.stdout).contains("faux      faux-1"),
        "{}",
        s(&o.stdout)
    );
}

#[test]
fn batch_42_print_rejects_earlier_failure_but_honors_retries() {
    let sb = Sandbox::new();
    let run = |reason: &str, error: &str| {
        sb.run(
            Some(json!([
                {"blocks":[],"stopReason":reason,"errorMessage":error},
                {"blocks":[{"type":"text","text":"next"}]}
            ])),
            &["--model", "faux/faux-1", "-p", "first", "second"],
            None,
        )
    };
    for reason in ["error", "aborted", "length"] {
        let out = run(reason, "boom");
        assert_eq!(out.status.code(), Some(1), "{reason}: {}", s(&out.stdout));
        assert!(!s(&out.stdout).contains("next"));
    }
    std::fs::write(
        sb.dir.path().join("agent/settings.json"),
        r#"{"retry":{"baseDelayMs":1}}"#,
    )
    .unwrap();
    let out=sb.run(Some(json!([{"stopReason":"error","errorMessage":"503 Service Unavailable: overloaded"},{"blocks":[{"type":"text","text":"recovered"}]}])), &["--model","faux/faux-1","-p","retry"],None);
    assert!(out.status.success(), "{}", s(&out.stderr));
    assert_eq!(s(&out.stdout), "recovered\n");
}

#[test]
fn batch_42_empty_print_does_not_replay_history() {
    let sb = Sandbox::new();
    let args = ["--model", "faux/faux-1", "-p", "first"];
    let out = sb.run(
        Some(json!([{"blocks":[{"type":"text","text":"history"}]}])),
        &args,
        None,
    );
    assert_eq!(s(&out.stdout), "history\n");
    let out = sb.run(
        Some(json!([])),
        &["--model", "faux/faux-1", "--continue", "-p"],
        None,
    );
    assert!(out.status.success(), "{}", s(&out.stderr));
    assert!(out.stdout.is_empty(), "{}", s(&out.stdout));
}

#[test]
fn batch_42_rpc_accepted_save_error_is_correlated_and_not_a_second_response() {
    let sb = Sandbox::new();
    let mut rpc = RpcClient::start(&sb, json!([{"blocks":[{"type":"text","text":"ok"}]}]), &[]);
    let state = rpc.call("before", json!({"type":"get_state"}));
    let file = state["data"]["sessionFile"].as_str().unwrap();
    std::fs::create_dir_all(file).unwrap();
    let reply = rpc.call("p", json!({"type":"prompt","message":"hello"}));
    assert_eq!(reply["data"]["disposition"], "started", "{reply}");
    rpc.wait_for(|v| v["type"] == "agent_end");
    let until = std::time::Instant::now() + std::time::Duration::from_secs(3);
    loop {
        let state = rpc.call("after", json!({"type":"get_state"}));
        if state["data"]["saveError"].is_string()
            && rpc.seen.iter().any(|v| v["type"] == "extension_error")
        {
            break;
        }
        if std::time::Instant::now() > until {
            panic!("缺少保存失败通知: {}", state["data"]["saveError"]);
        }
        std::thread::sleep(std::time::Duration::from_millis(25));
    }
    let events: Vec<_> = rpc.seen.iter().filter(|v| v["id"] == "p").collect();
    assert_eq!(events.len(), 2);
    assert_eq!(events[1]["type"], "extension_error");
    assert_eq!(events[1]["event"], "save");
    assert_eq!(events[1]["extensionPath"], "session");
    assert!(events[1]["error"].is_string());
    drop(rpc.stdin.take());
    assert!(rpc.child.wait().unwrap().success());
}

#[test]
fn batch_42_rpc_queue_limit_is_shared_and_clear_returns_credit() {
    let sb = Sandbox::new();
    let mut rpc = RpcClient::start(&sb, json!([]), &[]);
    for i in 0..64 {
        let ty = if i % 2 == 0 { "steer" } else { "follow_up" };
        assert_eq!(
            rpc.call("q", json!({"type":ty,"message":"queued"}))["success"],
            true
        );
    }
    let full = rpc.call("q", json!({"type":"follow_up","message":"overflow"}));
    assert_eq!(full["success"], false, "{full}");
    assert!(full["error"].as_str().unwrap().contains("队列"));
    let cleared = rpc.call("c", json!({"type":"clear_queue"}));
    for k in ["steering", "followUp"] {
        assert_eq!(cleared["data"][k].as_array().unwrap().len(), 32);
    }
    assert_eq!(
        rpc.call("q", json!({"type":"steer","message":"again"}))["success"],
        true
    );
    drop(rpc.stdin.take());
    assert!(rpc.child.wait().unwrap().success());
}

fn wait_pipe_failure(mut child: std::process::Child) {
    let until = std::time::Instant::now() + std::time::Duration::from_secs(8);
    loop {
        if let Some(status) = child.try_wait().unwrap() {
            assert_eq!(status.code(), Some(1));
            break;
        }
        if std::time::Instant::now() > until {
            let _ = child.kill();
            let _ = child.wait();
            panic!("管道失败后未退出");
        }
        std::thread::sleep(std::time::Duration::from_millis(25));
    }
}

#[test]
fn batch_42_rpc_unread_pipe_stops_even_with_stdin_open() {
    let sb = Sandbox::new();
    let mut child = sb
        .cmd(Some(json!([])))
        .args(["--mode", "rpc", "--model", "faux/faux-1"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let sender = std::thread::spawn(move || {
        for i in 0..2048 {
            if writeln!(stdin, "{}", json!({"id":i,"type":"get_state"})).is_err() {
                break;
            }
        }
        stdin
    });
    wait_pipe_failure(child);
    drop(sender.join().unwrap());
}

#[test]
fn batch_42_idle_rpc_stalled_on_one_large_response() {
    let sb = Sandbox::new();
    let mut child = sb
        .cmd(Some(json!([])))
        .args(["--mode", "rpc", "--model", "faux/faux-1"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    writeln!(
        stdin,
        "{}",
        json!({"id":"x".repeat(2*1024*1024),"type":"get_state"})
    )
    .unwrap();
    wait_pipe_failure(child);
    drop(stdin);
}

#[test]
fn batch_42_broken_stdout_is_failure_without_panic() {
    for mode in ["rpc", "json", "text"] {
        let sb = Sandbox::new();
        let mut cmd = sb.cmd(Some(json!([{"blocks":[{"type":"text","text":"answer"}]}])));
        cmd.args(["--model", "faux/faux-1"]);
        if mode == "text" {
            cmd.args(["-p", "first"]);
        } else {
            cmd.args(["--mode", mode]);
            if mode == "json" {
                cmd.arg("first");
            }
        }
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        drop(child.stdout.take());
        if mode == "rpc" {
            writeln!(
                child.stdin.as_mut().unwrap(),
                "{}",
                json!({"type":"get_state"})
            )
            .unwrap();
        }
        let out = child.wait_with_output().unwrap();
        assert_eq!(out.status.code(), Some(1), "{mode}: {}", s(&out.stderr));
        assert!(!s(&out.stderr).contains("panicked"));
    }
}

#[test]
fn model_error_is_reported_with_exit_code() {
    let sb = Sandbox::new();
    let script = json!([{ "blocks": [], "stopReason": "error", "errorMessage": "boom" }]);
    let o = sb.run(Some(script), &["--model", "faux/faux-1", "-p", "hi"], None);
    assert_eq!(o.status.code(), Some(1));
    assert_eq!(s(&o.stderr).trim(), "boom");
}

fn json_events(o: &Output) -> Vec<Value> {
    s(&o.stdout)
        .lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .collect()
}

#[test]
fn retries_transient_errors_and_compacts_full_context() {
    let sb = Sandbox::new();
    std::fs::write(
        sb.dir.path().join("agent").join("settings.json"),
        json!({ "retry": { "baseDelayMs": 1 }, "compaction": { "keepRecentTokens": 1 } })
            .to_string(),
    )
    .unwrap();

    // A 503 is retried; the failed attempt is omitted from the model's context.
    let script = json!([
        { "stopReason": "error", "errorMessage": "503 Service Unavailable: overloaded" },
        { "blocks": [{ "type": "text", "text": "ok after retry" }] }
    ]);
    let o = sb.run(Some(script), &["--mode", "json", "hello"], None);
    assert!(o.status.success(), "{}", s(&o.stderr));
    let ev = json_events(&o);
    let types: Vec<&str> = ev.iter().filter_map(|e| e["type"].as_str()).collect();
    assert!(types.contains(&"auto_retry_start"), "{types:?}");
    let end = ev.iter().find(|e| e["type"] == "auto_retry_end").unwrap();
    assert_eq!(end["success"], true);
    assert_eq!(end["attempt"], 1);
    let file = &session_files(&sb)[0];
    let text = std::fs::read_to_string(file).unwrap();
    assert!(text.contains("\"type\":\"context_edit\""));

    // A response that fills the window triggers threshold compaction; the next scripted
    // response is the summary.
    let sb = Sandbox::new();
    std::fs::write(
        sb.dir.path().join("agent").join("settings.json"),
        json!({ "compaction": { "keepRecentTokens": 1 } }).to_string(),
    )
    .unwrap();
    let script = json!([
        { "blocks": [{ "type": "text", "text": "big answer" }], "usage": { "totalTokens": 120000 } },
        { "blocks": [{ "type": "text", "text": "SUMMARY OF EARLIER WORK" }] }
    ]);
    let o = sb.run(Some(script), &["--mode", "json", "hello"], None);
    assert!(o.status.success(), "{}", s(&o.stderr));
    let ev = json_events(&o);
    let start = ev.iter().find(|e| e["type"] == "compaction_start").unwrap();
    assert_eq!(start["reason"], "threshold");
    let end = ev.iter().find(|e| e["type"] == "compaction_end").unwrap();
    assert_eq!(end["aborted"], false);
    assert_eq!(end["willRetry"], false);
    let summary = end["result"]["summary"].as_str().unwrap();
    assert!(summary.contains("SUMMARY OF EARLIER WORK"), "{summary}");
    let file = &session_files(&sb)[0];
    let text = std::fs::read_to_string(file).unwrap();
    assert!(text.contains("\"type\":\"compaction\""));
}

/// Drives `pi --mode rpc` over stdin/stdout like an embedding client would.
struct RpcClient {
    child: std::process::Child,
    stdin: Option<std::process::ChildStdin>,
    lines: std::sync::mpsc::Receiver<Value>,
    seen: Vec<Value>,
}

impl RpcClient {
    fn start(sb: &Sandbox, script: Value, args: &[&str]) -> Self {
        let mut c = sb.cmd(Some(script));
        c.args(["--mode", "rpc", "--model", "faux/faux-1"])
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        let mut child = c.spawn().unwrap();
        let stdin = child.stdin.take();
        let stdout = child.stdout.take().unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            use std::io::BufRead;
            for line in std::io::BufReader::new(stdout)
                .lines()
                .map_while(Result::ok)
            {
                if let Ok(v) = serde_json::from_str::<Value>(&line) {
                    if tx.send(v).is_err() {
                        break;
                    }
                }
            }
        });
        RpcClient {
            child,
            stdin,
            lines: rx,
            seen: vec![],
        }
    }

    fn send(&mut self, v: Value) {
        let i = self.stdin.as_mut().unwrap();
        writeln!(i, "{v}").unwrap();
        i.flush().unwrap();
    }

    /// Read lines until one matches; everything read is kept in `seen`.
    fn wait_for(&mut self, pred: impl Fn(&Value) -> bool) -> Value {
        loop {
            let v = self
                .lines
                .recv_timeout(std::time::Duration::from_secs(20))
                .expect("timed out waiting for RPC output");
            self.seen.push(v.clone());
            if pred(&v) {
                return v;
            }
        }
    }

    /// Send a command with an id and return its response.
    fn call(&mut self, id: &str, mut cmd: Value) -> Value {
        cmd["id"] = json!(id);
        self.send(cmd);
        let id = id.to_string();
        self.wait_for(move |v| v["type"] == "response" && v["id"] == json!(id))
    }
}

#[test]
fn invalid_rpc_fields_are_rejected_before_dispatch() {
    let sb = Sandbox::new();
    let mut rpc = RpcClient::start(&sb, json!([]), &[]);
    for cmd in [
        json!({"type":"set_auto_retry","enabled":"false"}),
        json!({"type":"set_auto_compaction"}),
        json!({"type":"set_follow_up_mode","mode":"bad"}),
        json!({"type":"prompt","images":[]}),
        json!({"type":"steer","message":"x","images":[{"type":"image","data":"?","mimeType":"image/png"}]}),
        json!({"type":"bash","command":7}),
    ] {
        let r = rpc.call("bad", cmd);
        assert_eq!(r["success"], false, "{r}");
    }
    assert_eq!(
        rpc.call("live", json!({"type":"get_state"}))["success"],
        true
    );
    drop(rpc.stdin.take());
    assert!(rpc.child.wait().unwrap().success());
}

#[test]
fn rpc_settings_do_not_overwrite_global_defaults() {
    let sb = Sandbox::new();
    let file = sb.dir.path().join("agent/settings.json");
    let original = r#"{"compaction":{"enabled":true},"steeringMode":"one-at-a-time"}"#;
    std::fs::write(&file, original).unwrap();
    let mut rpc = RpcClient::start(&sb, json!([]), &[]);
    for (id, command) in [
        ("1", json!({"type":"set_auto_compaction", "enabled":false})),
        ("2", json!({"type":"set_steering_mode", "mode":"all"})),
        ("3", json!({"type":"set_auto_retry", "enabled":false})),
        ("4", json!({"type":"set_follow_up_mode", "mode":"all"})),
        ("5", json!({"type":"set_thinking_level", "level":"low"})),
        ("6", json!({"type":"cycle_thinking_level"})),
    ] {
        let result = rpc.call(id, command);
        assert_eq!(result["success"], true, "{result}");
    }
    drop(rpc.stdin.take());
    assert!(rpc.child.wait().unwrap().success());
    assert_eq!(std::fs::read_to_string(file).unwrap(), original);
}

#[test]
fn rpc_mode_runs_prompts_and_session_commands() {
    let sb = Sandbox::new();
    let script = json!([
        { "blocks": [{ "type": "text", "text": "first answer" }] },
        { "blocks": [{ "type": "text", "text": "second answer" }] }
    ]);
    let mut rpc = RpcClient::start(&sb, script, &[]);

    // Bad input and unknown commands get error responses, the process keeps going.
    rpc.send(json!("not an object").to_string().replace('"', "").into());
    let r = rpc.wait_for(|v| v["type"] == "response");
    assert_eq!(r["command"], "parse");
    assert_eq!(r["success"], false);
    let r = rpc.call("u", json!({ "type": "nope" }));
    assert_eq!(r["error"], "Unknown command: nope");

    let st = rpc.call("1", json!({ "type": "get_state" }));
    assert_eq!(st["success"], true);
    assert_eq!(st["data"]["model"]["id"], "faux-1");
    assert_eq!(st["data"]["isStreaming"], false);
    assert_eq!(st["data"]["messageCount"], 0);

    // prompt: an immediate response, then the run's events.
    let r = rpc.call("2", json!({ "type": "prompt", "message": "hello" }));
    assert_eq!(r["success"], true, "{r}");
    assert_eq!(r["data"]["disposition"], "started");
    rpc.wait_for(|v| v["type"] == "agent_end");
    assert!(rpc.seen.iter().any(|v| v["type"] == "message_update"));

    let r = rpc.call("3", json!({ "type": "get_last_assistant_text" }));
    assert_eq!(r["data"]["text"], "first answer");
    let r = rpc.call("4", json!({ "type": "get_messages" }));
    assert_eq!(r["data"]["messages"].as_array().unwrap().len(), 2);

    let r = rpc.call("5", json!({ "type": "set_session_name", "name": "  " }));
    assert_eq!(r["error"], "Session name cannot be empty");
    let r = rpc.call(
        "6",
        json!({ "type": "set_session_name", "name": "rpc test" }),
    );
    assert_eq!(r["success"], true);

    let file = sb.work().join("rpc.html");
    let r = rpc.call("export", json!({"type":"export_html","outputPath":file}));
    assert_eq!(r["data"]["path"], json!(file), "{r}");
    assert!(file.is_file());

    // bash runs in the session's cwd and lands in context as a bashExecution message.
    let r = rpc.call("7", json!({ "type": "bash", "command": "echo from-bash" }));
    assert_eq!(r["data"]["exitCode"], 0, "{r}");
    assert!(r["data"]["output"].as_str().unwrap().contains("from-bash"));

    let r = rpc.call("8", json!({ "type": "get_session_stats" }));
    assert_eq!(r["data"]["userMessages"], 1, "{r}");
    assert_eq!(r["data"]["assistantMessages"], 1);

    let entries = rpc.call("9", json!({ "type": "get_entries" }));
    let list = entries["data"]["entries"].as_array().unwrap().clone();
    assert!(list.iter().any(|e| e["type"] == "session_info"));
    let r = rpc.call("10", json!({ "type": "get_entries", "since": "missing" }));
    assert_eq!(r["error"], "Entry not found: missing");
    let r = rpc.call("11", json!({ "type": "get_tree" }));
    assert!(r["data"]["tree"].as_array().is_some_and(|t| !t.is_empty()));

    // Fork before the first user message: back to an empty session, the text is returned.
    let forks = rpc.call("12", json!({ "type": "get_fork_messages" }));
    let first = forks["data"]["messages"][0].clone();
    assert_eq!(first["text"], "hello");
    let r = rpc.call("13", json!({ "type": "fork", "entryId": first["entryId"] }));
    assert_eq!(r["data"]["text"], "hello", "{r}");
    let r = rpc.call("14", json!({ "type": "get_messages" }));
    assert_eq!(r["data"]["messages"].as_array().unwrap().len(), 0);

    // A second prompt in the forked session, then a fresh session.
    rpc.call("15", json!({ "type": "prompt", "message": "again" }));
    rpc.wait_for(|v| v["type"] == "agent_end");
    let r = rpc.call("16", json!({ "type": "get_last_assistant_text" }));
    assert_eq!(r["data"]["text"], "second answer");
    let r = rpc.call("17", json!({ "type": "new_session" }));
    assert_eq!(r["data"]["cancelled"], false);
    let r = rpc.call("18", json!({ "type": "get_state" }));
    assert_eq!(r["data"]["messageCount"], 0);
    assert_eq!(r["data"]["model"]["id"], "faux-1");

    // Closing stdin ends the process.
    drop(rpc.stdin.take());
    let status = rpc.child.wait().unwrap();
    assert!(status.success());
}

#[test]
fn export_writes_html_and_prompt_templates_expand() {
    let sb = Sandbox::new();
    // A project prompt template: `/greet Ann` becomes "Say hello to Ann politely."
    let prompts = sb.work().join(".pi/prompts");
    std::fs::create_dir_all(&prompts).unwrap();
    std::fs::write(prompts.join("greet.md"), "Say hello to $1 ${2:-politely}.").unwrap();
    let o = sb.run(
        None,
        &["--approve", "--model", "faux/faux-1", "-p", "/greet Ann"],
        None,
    );
    assert!(o.status.success(), "stderr: {}", s(&o.stderr));
    // Without a script the faux model echoes the (expanded) user text.
    assert_eq!(s(&o.stdout).trim(), "faux: Say hello to Ann politely.");

    let file = session_files(&sb).pop().expect("session file");
    let out = sb.work().join("out.html");
    let o = sb.run(
        None,
        &["--export", file.to_str().unwrap(), out.to_str().unwrap()],
        None,
    );
    assert!(o.status.success(), "stderr: {}", s(&o.stderr));
    assert!(s(&o.stdout).contains("Exported to:"));
    let html = std::fs::read_to_string(&out).unwrap();
    assert!(html.starts_with("<!DOCTYPE html>"));
    assert!(!html.contains("{{SESSION_DATA}}"));
    let o = sb.run(None, &["--export", "missing.jsonl"], None);
    assert_eq!(o.status.code(), Some(1));
    assert!(s(&o.stderr).contains("File not found"));
}

fn session_files(sb: &Sandbox) -> Vec<std::path::PathBuf> {
    ignore::Walk::new(sb.dir.path().join("agent/sessions"))
        .flatten()
        .filter(|e| e.path().extension().is_some_and(|x| x == "jsonl"))
        .map(|e| e.into_path())
        .collect()
}

#[test]
fn package_lifecycle_preserves_sources_and_respects_scope() {
    let sb = Sandbox::new();
    let dir = sb.work().join("bundle");
    std::fs::create_dir_all(dir.join("custom")).unwrap();
    std::fs::write(dir.join("package.json"), r#"{"pi":{"prompts":["custom"]}}"#).unwrap();
    let prompt = dir.join("custom/welcome.md");
    std::fs::write(&prompt, "Welcome $1").unwrap();
    for cmd in ["install", "install", "update"] {
        let o = sb.run(None, &[cmd, "--local", "./bundle"], None);
        assert!(o.status.success(), "{}", s(&o.stderr));
    }
    assert_eq!(
        s(&sb.run(None, &["list", "-l"], None).stdout)
            .lines()
            .count(),
        1
    );
    assert!(sb.run(None, &["list"], None).stdout.is_empty());
    let run = |project: bool| {
        let mut args = vec!["--model", "faux/faux-1", "-p", "/welcome Ann"];
        args.push(if project { "--approve" } else { "--no-project" });
        s(&sb.run(None, &args, None).stdout).trim().to_string()
    };
    assert_eq!(run(true), "faux: Welcome Ann");
    assert_eq!(run(false), "faux: /welcome Ann");
    assert!(sb
        .run(None, &["remove", "-l", "./bundle"], None)
        .status
        .success());
    assert!(prompt.exists());
    assert_eq!(run(true), "faux: /welcome Ann");
    assert!(!sb
        .run(None, &["install", "./missing"], None)
        .status
        .success());
}

#[test]
fn codemode_uses_session_tools_and_exclusions() {
    let sb = Sandbox::new();
    let script = json!([
        {"blocks":[{"type":"toolCall","name":"codemode","arguments":{
            "code":"await tools.write({path:'note',content:typeof tools.bash})"
        }}],"stopReason":"toolUse"},
        {"blocks":[{"type":"text","text":"done"}]}
    ]);
    let o = sb.run(
        Some(script),
        &[
            "--model",
            "faux/faux-1",
            "-p",
            "--tools",
            "write,codemode",
            "do it",
        ],
        None,
    );
    assert!(o.status.success(), "{}", s(&o.stderr));
    assert_eq!(
        std::fs::read_to_string(sb.work().join("note")).unwrap(),
        "undefined"
    );
}

#[test]
fn mcp_default_exposure_invokes_tools_only_through_codemode() {
    if !Command::new("python3")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
    {
        return;
    }
    let sb = Sandbox::new();
    let mock = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../pi-mcp/tests/fixtures/mock_server.py");
    let config = json!({"mcpServers":{"mock":{"command":"python3","args":[mock],"toolExposure":{"add":"hidden"}}}});
    std::fs::write(sb.dir.path().join("agent/mcp.json"), config.to_string()).unwrap();
    let script = json!([
        {"blocks":[{"type":"toolCall","name":"codemode","arguments":{
            "code":"const value = await tools.mcp__mock__echo({text:'ok'}); await tools.write({path:'note',content:value + ':' + typeof tools.mcp__mock__add})"
        }}],"stopReason":"toolUse"},
        {"blocks":[{"type":"text","text":"done"}]}
    ]);
    let o = sb.run(
        Some(script),
        &["--model", "faux/faux-1", "-p", "echo"],
        None,
    );
    assert!(o.status.success(), "{}", s(&o.stderr));
    assert_eq!(
        std::fs::read_to_string(sb.work().join("note")).unwrap(),
        "ok:undefined"
    );
}

#[test]
fn project_trust_gates_settings_and_resources() {
    let sb = Sandbox::new();
    let dir = sb.work().join(".pi");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("project.md"), "loaded").unwrap();
    let agent = sb.dir.path().join("agent");
    std::fs::create_dir_all(&agent).unwrap();
    std::fs::write(
        agent.join("settings.json"),
        json!({"prompts":["global.md"]}).to_string(),
    )
    .unwrap();
    std::fs::write(agent.join("global.md"), "global").unwrap();
    std::fs::write(sb.work().join("global.md"), "wrong").unwrap();
    std::fs::write(sb.work().join("project.md"), "wrong").unwrap();
    std::fs::write(
        dir.join("settings.json"),
        json!({"sessionDir":sb.work().join("redirect"),"defaultProjectTrust":"always","prompts":["project.md"]}).to_string(),
    )
    .unwrap();
    let check = |extra: &[&str], expected: &str| {
        let mut args = vec!["--model", "faux/faux-1", "-p", "/project"];
        args.extend_from_slice(extra);
        let o = sb.run(None, &args, None);
        assert_eq!(s(&o.stdout).trim(), expected, "{}", s(&o.stderr));
        args[3] = "/global";
        let o = sb.run(None, &args, None);
        assert_eq!(s(&o.stdout).trim(), "faux: global", "{}", s(&o.stderr));
    };
    check(&[], "faux: /project");
    assert!(!sb.work().join("redirect").exists());
    check(&["--approve"], "faux: loaded");
    check(&[], "faux: /project");
    std::fs::write(
        sb.dir.path().join("agent/trust.json"),
        json!({sb.work().to_str().unwrap():true}).to_string(),
    )
    .unwrap();
    check(&[], "faux: loaded");
    check(&["--no-project"], "faux: /project");
}

#[test]
fn restored_project_rechecks_trust_and_resolves_cli_from_invocation() {
    let sb = Sandbox::new();
    let other = sb.dir.path().join("other");
    for (cwd, text) in [(sb.work(), "origin"), (other.clone(), "target")] {
        std::fs::create_dir_all(cwd.join(".pi/prompts")).unwrap();
        std::fs::write(cwd.join(".pi/prompts/where.md"), text).unwrap();
    }
    let file = sb.work().join("other.jsonl");
    let header = json!({"type":"session","version":3,"id":"saved","timestamp":"2026-12-21T00:00:00Z","cwd":other});
    std::fs::write(&file, format!("{header}\n")).unwrap();
    let run = |flag: &str| {
        let out = sb.run(
            None,
            &[
                "--model",
                "faux/faux-1",
                "--session",
                "other.jsonl",
                flag,
                "-p",
                "/where",
            ],
            None,
        );
        assert!(out.status.success(), "{}", s(&out.stderr));
        s(&out.stdout).trim().to_string()
    };
    assert_eq!(run("--approve"), "faux: /where");
    std::fs::write(
        sb.dir.path().join("agent/trust.json"),
        json!({other.to_str().unwrap():true}).to_string(),
    )
    .unwrap();
    assert_eq!(run("--approve"), "faux: target");
    assert_eq!(run("--no-project"), "faux: /where");
    std::fs::write(sb.work().join("explicit.md"), "invocation").unwrap();
    std::fs::write(other.join("explicit.md"), "wrong").unwrap();
    let out = sb.run(
        None,
        &[
            "--model",
            "faux/faux-1",
            "--session",
            "other.jsonl",
            "--prompt-template",
            "explicit.md",
            "-p",
            "/explicit",
        ],
        None,
    );
    assert_eq!(s(&out.stdout).trim(), "faux: invocation");
}

#[test]
fn rpc_switch_rechecks_trust_and_keeps_current_session_on_error() {
    let sb = Sandbox::new();
    let target = sb.dir.path().join("target");
    let skill = target.join(".pi/skills/target");
    std::fs::create_dir_all(&skill).unwrap();
    std::fs::write(
        skill.join("SKILL.md"),
        "---\nname: target\ndescription: target only\n---\ntext",
    )
    .unwrap();
    std::fs::write(target.join("marker"), "in-target").unwrap();
    let path = sb.work().join("target.jsonl");
    let header = json!({"type":"session","version":3,"id":"target-id","timestamp":"2026-12-21T00:00:00Z","cwd":target});
    std::fs::write(&path, format!("{header}\n")).unwrap();
    for (flag, remembered, visible) in [
        ("--approve", false, false),
        ("--approve", true, true),
        ("--no-project", true, false),
    ] {
        if remembered {
            std::fs::write(
                sb.dir.path().join("agent/trust.json"),
                json!({target.to_str().unwrap():true}).to_string(),
            )
            .unwrap();
        }
        let mut rpc = RpcClient::start(&sb, json!([]), &[flag]);
        let r = rpc.call(
            "switch",
            json!({"type":"switch_session","sessionPath":path}),
        );
        assert_eq!(r["success"], true, "{r}");
        let r = rpc.call("commands", json!({"type":"get_commands"}));
        assert_eq!(
            r["data"]["commands"]
                .as_array()
                .unwrap()
                .iter()
                .any(|c| c["name"] == "skill:target"),
            visible,
            "{r}"
        );
        let r = rpc.call(
            "missing",
            json!({"type":"switch_session","sessionPath":sb.work().join("missing.jsonl")}),
        );
        assert_eq!(r["success"], false);
        let r = rpc.call("state", json!({"type":"get_state"}));
        assert_eq!(r["data"]["sessionId"], "target-id");
        let r = rpc.call("pwd", json!({"type":"bash","command":"cat marker"}));
        assert_eq!(r["data"]["output"], "in-target", "{r}");
        drop(rpc.stdin.take());
        assert!(rpc.child.wait().unwrap().success());
    }
}

#[cfg(windows)]
#[test]
fn batch_52_windows_startup_warns_only_about_unmarked_update_backup() {
    let sb = Sandbox::new();
    let exe = sb.work().join("pi-rs.exe");
    std::fs::copy(env!("CARGO_BIN_EXE_pi-rs"), &exe).unwrap();
    let backup = sb.work().join(format!(
        "pi-rs.exe.pi-rs-update.{}.old",
        uuid::Uuid::new_v4()
    ));
    let unrelated = sb.work().join("pi-rs.exe.pi-rs-update.manual.old");
    for p in [&backup, &unrelated] {
        std::fs::write(p, b"old").unwrap();
    }
    let check = || {
        let output = Command::new(&exe)
            .current_dir(sb.work())
            .arg("--version")
            .output()
            .unwrap();
        assert!(output.status.success());
        assert_eq!(s(&output.stdout).trim(), env!("CARGO_PKG_VERSION"));
        s(&output.stderr)
    };
    let warning = check();
    assert!(
        warning.contains("更新备份")
            && warning.contains(backup.file_name().unwrap().to_str().unwrap())
            && warning.contains("恢复"),
        "{warning}"
    );
    assert!(!warning.contains("manual.old"));
    assert_eq!(std::fs::read(&backup).unwrap(), b"old");
    std::fs::write(backup.with_extension("cleanup"), b"").unwrap();
    assert!(!check().contains("更新备份"));
    assert!(!backup.exists() && unrelated.exists());
}

#[test]
fn self_update_help_invalid_flag_and_prompt_passthrough() {
    let sb = Sandbox::new();
    let o = sb.run(None, &["self-update", "--help"], None);
    assert!(o.status.success(), "{}", s(&o.stderr));
    let help = s(&o.stdout);
    assert!(help.contains("pi-rs self-update"), "{help}");
    assert!(help.contains("--check"), "{help}");
    assert!(help.contains("--tag"), "{help}");

    let o = sb.run(None, &["self-update", "--bogus"], None);
    assert_eq!(o.status.code(), Some(1));
    assert!(s(&o.stderr).contains("Error: Unknown option: --bogus"));

    let o = sb.run(
        Some(json!([])),
        &["--model", "faux/faux-1", "-p", "self-update"],
        None,
    );
    assert!(o.status.success(), "{}", s(&o.stderr));
    assert_eq!(s(&o.stdout).trim(), "faux: self-update");
}

#[test]
fn pi_rs_agent_dir_overrides_legacy_env() {
    let sb = Sandbox::new();
    let legacy = sb.dir.path().join("legacy-agent");
    let primary = sb.dir.path().join("primary-agent");
    std::fs::create_dir_all(legacy.join("prompts")).unwrap();
    std::fs::create_dir_all(primary.join("prompts")).unwrap();
    std::fs::write(legacy.join("prompts/who.md"), "from-legacy").unwrap();
    std::fs::write(primary.join("prompts/who.md"), "from-primary").unwrap();

    let mut c = Command::new(env!("CARGO_BIN_EXE_pi-rs"));
    let o = c
        .current_dir(sb.work())
        .env("PI_RS_AGENT_DIR", &primary)
        .env("PI_CODING_AGENT_DIR", &legacy)
        .env_remove("PI_FAUX_SCRIPT")
        .args(["--model", "faux/faux-1", "--no-session", "-p", "/who"])
        .output()
        .unwrap();
    assert!(o.status.success(), "{}", s(&o.stderr));
    assert_eq!(s(&o.stdout).trim(), "faux: from-primary");
}

#[test]
fn session_root_is_used_for_new_and_continued_sessions() {
    let sb = Sandbox::new();
    let primary = sb.dir.path().join("primary");
    let legacy = sb.dir.path().join("legacy");
    let run = |use_primary: bool, more: &[&str]| {
        let mut cmd = sb.cmd(None);
        cmd.env("PI_CODING_AGENT_SESSION_DIR", &legacy)
            .env_remove("PI_RS_SESSION_DIR");
        if use_primary {
            cmd.env("PI_RS_SESSION_DIR", &primary);
        }
        let o = cmd
            .args(["--model", "faux/faux-1", "--no-project", "-p"])
            .args(more)
            .output()
            .unwrap();
        assert!(o.status.success(), "{}", s(&o.stderr));
    };
    run(true, &["first"]);
    run(true, &["--continue", "second"]);
    assert!(!legacy.exists());
    assert!(!sb.dir.path().join("agent/sessions").exists());
    let project = std::fs::read_dir(&primary)
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let entries: Vec<_> = std::fs::read_dir(project)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    assert_eq!(entries.len(), 2);
    let jsonl = entries
        .iter()
        .find(|p| p.extension().is_some_and(|x| x == "jsonl"))
        .unwrap();
    assert!(entries.contains(&jsonl.with_extension("jsonl.lock")));
    let session = std::fs::read_to_string(jsonl).unwrap();
    assert!(session.contains("first") && session.contains("second"));
    run(false, &["legacy"]);
    assert!(legacy.is_dir());
    let explicit = sb.dir.path().join("explicit");
    run(
        true,
        &["--session-dir", explicit.to_str().unwrap(), "explicit"],
    );
    assert!(std::fs::read_dir(explicit).unwrap().any(|e| e
        .unwrap()
        .path()
        .extension()
        .is_some_and(|ext| ext == "jsonl")));
}

#[test]
fn resume_requires_interaction() {
    let sb = Sandbox::new();
    for mode in ["json", "rpc", "text"] {
        let out = sb.run(None, &["--mode", mode, "--resume", "-p", "probe"], None);
        assert!(
            !out.status.success() && out.stdout.is_empty() && s(&out.stderr).contains("--continue")
        );
    }
}

#[test]
fn uninstall_never_runs_without_terminal() {
    let sb = Sandbox::new();
    let out = sb.run(None, &["uninstall"], None);
    assert!(!out.status.success() && s(&out.stderr).contains("interactive terminal"));
    let out = sb.run(None, &["uninstall", "--help"], None);
    assert!(out.status.success() && s(&out.stdout).contains("pi-rs uninstall"));
}

#[test]
fn project_pi_rs_only_discovers_trusted_skills() {
    let sb = Sandbox::new();
    let base = sb.work().join(".pi-rs");
    let d = base.join("skills/demo");
    std::fs::create_dir_all(&d).unwrap();
    std::fs::write(
        d.join("SKILL.md"),
        "---\nname: demo\ndescription: test demo\n---\nONLY_DEMO",
    )
    .unwrap();
    std::fs::write(base.join("settings.json"), "invalid").unwrap();
    for (flags, visible) in [
        (vec!["--approve"], true),
        (vec!["--no-project"], false),
        (vec!["--approve", "--no-skills"], false),
        (vec![], false),
    ] {
        let mut args = vec!["--model", "faux/faux-1", "--mode", "json", "--no-session"];
        args.extend(flags);
        args.push("/skill:demo go");
        let o = sb.run(
            Some(json!([{"blocks":[{"type":"text","text":"done"}]}])),
            &args,
            None,
        );
        assert!(o.status.success(), "{}", s(&o.stderr));
        assert_eq!(s(&o.stdout).contains("ONLY_DEMO"), visible);
        assert!(!s(&o.stderr).contains(".pi-rs/settings.json"));
    }
}
