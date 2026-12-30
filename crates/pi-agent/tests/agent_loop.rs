//! Agent loop and Agent tests, driven by the faux provider (no network, no keys).

use async_trait::async_trait;
use pi_agent::*;
use pi_ai::providers::faux::{FauxBlock, FauxProvider, FauxResponse};
use pi_ai::{ApiProvider, CancellationToken, Content, StopReason, ToolCall};
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};
use std::time::Duration;

fn faux_stream(faux: &FauxProvider) -> StreamFn {
    let f = faux.clone();
    Arc::new(move |m, c, o| f.stream(m, c, o))
}

fn recorder() -> (EventSink, Arc<Mutex<Vec<AgentEvent>>>) {
    let events = Arc::new(Mutex::new(vec![]));
    let e = events.clone();
    (
        Arc::new(move |ev: &AgentEvent| e.lock().unwrap().push(ev.clone())),
        events,
    )
}

fn types(events: &[AgentEvent]) -> Vec<&'static str> {
    events.iter().map(|e| e.type_name()).collect()
}

fn tc(id: &str, name: &str, args: Value) -> FauxBlock {
    FauxBlock::ToolCall {
        id: Some(id.into()),
        name: name.into(),
        arguments: args,
    }
}

/// A tool that sleeps `ms` (from its args) and echoes its `value`.
struct EchoTool {
    name: String,
    mode: Option<ToolExecutionMode>,
    terminate: bool,
    log: Arc<Mutex<Vec<String>>>,
}

impl EchoTool {
    fn new(name: &str, log: Arc<Mutex<Vec<String>>>) -> Self {
        EchoTool {
            name: name.into(),
            mode: None,
            terminate: false,
            log,
        }
    }
}

#[async_trait]
impl AgentTool for EchoTool {
    fn name(&self) -> &str {
        &self.name
    }
    fn description(&self) -> &str {
        "Echo a value"
    }
    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {"value": {"type": "string"}, "ms": {"type": "integer"}},
            "required": ["value"]
        })
    }
    fn execution_mode(&self) -> Option<ToolExecutionMode> {
        self.mode
    }
    async fn execute(
        &self,
        _id: &str,
        args: Value,
        cancel: CancellationToken,
        on_update: ToolUpdateFn,
    ) -> anyhow::Result<AgentToolResult> {
        let value = args["value"].as_str().unwrap_or_default().to_string();
        self.log.lock().unwrap().push(format!("start {value}"));
        on_update(AgentToolResult::text(format!("working on {value}")));
        let ms = args["ms"].as_u64().unwrap_or(0);
        tokio::select! {
            _ = tokio::time::sleep(Duration::from_millis(ms)) => {}
            _ = cancel.cancelled() => anyhow::bail!("cancelled"),
        }
        self.log.lock().unwrap().push(format!("end {value}"));
        if value == "fail" {
            anyhow::bail!("boom");
        }
        let mut r = AgentToolResult::text(format!("echo: {value}"));
        r.terminate = self.terminate;
        Ok(r)
    }
}

fn config(hooks: Arc<dyn AgentHooks>) -> AgentLoopConfig {
    let mut c = AgentLoopConfig::new(FauxProvider::model());
    c.hooks = hooks;
    c
}

fn context(tools: Vec<ArcTool>) -> AgentContext {
    AgentContext {
        messages: vec![],
        tools,
    }
}

#[tokio::test]
async fn text_only_run_emits_events_in_order() {
    let faux = FauxProvider::new();
    faux.push(FauxResponse::text("hello"));
    let (sink, events) = recorder();
    let msgs = run_agent_loop(
        vec![AgentMessage::user("hi")],
        context(vec![]),
        config(Arc::new(NoHooks)),
        sink,
        CancellationToken::new(),
        faux_stream(&faux),
    )
    .await;
    assert_eq!(msgs.len(), 2);
    let ev = events.lock().unwrap();
    let t = types(&ev);
    assert_eq!(
        t[..4],
        ["agent_start", "turn_start", "message_start", "message_end"]
    );
    assert_eq!(t[t.len() - 2..], ["turn_end", "agent_end"]);
    assert!(t.contains(&"message_update"));
    let AgentMessage::Assistant(a) = &msgs[1] else {
        panic!()
    };
    assert_eq!(a.text(), "hello");
    assert_eq!(a.thinking_level.as_deref(), Some("off"));
}

#[tokio::test]
async fn tool_round_trip() {
    let faux = FauxProvider::new();
    faux.push(FauxResponse::default().with_block(tc("c1", "echo", json!({"value": "a"}))));
    faux.push(FauxResponse::text("done"));
    let log = Arc::new(Mutex::new(vec![]));
    let (sink, events) = recorder();
    let msgs = run_agent_loop(
        vec![AgentMessage::user("go")],
        context(vec![Arc::new(EchoTool::new("echo", log.clone()))]),
        config(Arc::new(NoHooks)),
        sink,
        CancellationToken::new(),
        faux_stream(&faux),
    )
    .await;
    // system (tool declaration), user, assistant(tool call), toolResult, assistant(text)
    let roles: Vec<_> = msgs.iter().map(|m| m.role()).collect();
    assert_eq!(
        roles,
        ["system", "user", "assistant", "toolResult", "assistant"]
    );
    let AgentMessage::System(s) = &msgs[0] else {
        panic!()
    };
    assert_eq!(s.tools_added.as_ref().unwrap()[0].name, "echo");
    let AgentMessage::ToolResult(r) = &msgs[3] else {
        panic!()
    };
    assert_eq!(r.content[0].as_text(), Some("echo: a"));
    assert!(!r.is_error);
    assert!(r.duration_ms.is_some());
    let ev = events.lock().unwrap();
    let t = types(&ev);
    let start = t.iter().position(|x| *x == "tool_execution_start").unwrap();
    assert_eq!(t[start + 1], "tool_execution_update");
    assert_eq!(t[start + 2], "tool_execution_end");
    assert_eq!(t.iter().filter(|x| **x == "turn_start").count(), 2);
    // The second request saw the tool result.
    let reqs = faux.requests.lock().unwrap();
    assert_eq!(reqs.len(), 2);
    assert!(matches!(
        reqs[1].messages.last(),
        Some(pi_ai::Message::ToolResult(_))
    ));
}

#[tokio::test]
async fn parallel_tools_end_in_completion_order_results_in_source_order() {
    let faux = FauxProvider::new();
    faux.push(
        FauxResponse::default()
            .with_block(tc("slow", "echo", json!({"value": "slow", "ms": 80})))
            .with_block(tc("fast", "echo", json!({"value": "fast", "ms": 5}))),
    );
    faux.push(FauxResponse::text("ok"));
    let log = Arc::new(Mutex::new(vec![]));
    let (sink, events) = recorder();
    let msgs = run_agent_loop(
        vec![AgentMessage::user("go")],
        context(vec![Arc::new(EchoTool::new("echo", log.clone()))]),
        config(Arc::new(NoHooks)),
        sink,
        CancellationToken::new(),
        faux_stream(&faux),
    )
    .await;
    // Both started before either ended: they ran concurrently.
    assert_eq!(
        log.lock().unwrap()[..2],
        ["start slow".to_string(), "start fast".to_string()]
    );
    let ev = events.lock().unwrap();
    let ends: Vec<_> = ev
        .iter()
        .filter_map(|e| match e {
            AgentEvent::ToolExecutionEnd { tool_call_id, .. } => Some(tool_call_id.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(ends, ["fast", "slow"]);
    let results: Vec<_> = msgs
        .iter()
        .filter_map(|m| match m {
            AgentMessage::ToolResult(r) => Some(r.tool_call_id.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(results, ["slow", "fast"]);
}

#[tokio::test]
async fn a_sequential_tool_makes_the_batch_sequential() {
    let faux = FauxProvider::new();
    faux.push(
        FauxResponse::default()
            .with_block(tc("1", "seq", json!({"value": "x", "ms": 30})))
            .with_block(tc("2", "seq", json!({"value": "y", "ms": 1}))),
    );
    faux.push(FauxResponse::text("ok"));
    let log = Arc::new(Mutex::new(vec![]));
    let mut tool = EchoTool::new("seq", log.clone());
    tool.mode = Some(ToolExecutionMode::Sequential);
    let (sink, _) = recorder();
    run_agent_loop(
        vec![AgentMessage::user("go")],
        context(vec![Arc::new(tool)]),
        config(Arc::new(NoHooks)),
        sink,
        CancellationToken::new(),
        faux_stream(&faux),
    )
    .await;
    assert_eq!(
        *log.lock().unwrap(),
        ["start x", "end x", "start y", "end y"]
    );
}

#[tokio::test]
async fn length_stop_fails_every_tool_call() {
    let faux = FauxProvider::new();
    let mut r = FauxResponse::default().with_block(tc("1", "echo", json!({"value": "a"})));
    r.stop_reason = Some(StopReason::Length);
    faux.push(r);
    faux.push(FauxResponse::text("retry"));
    let log = Arc::new(Mutex::new(vec![]));
    let (sink, _) = recorder();
    let msgs = run_agent_loop(
        vec![AgentMessage::user("go")],
        context(vec![Arc::new(EchoTool::new("echo", log.clone()))]),
        config(Arc::new(NoHooks)),
        sink,
        CancellationToken::new(),
        faux_stream(&faux),
    )
    .await;
    assert!(log.lock().unwrap().is_empty(), "tool must not run");
    let r = msgs
        .iter()
        .find_map(|m| match m {
            AgentMessage::ToolResult(r) => Some(r.clone()),
            _ => None,
        })
        .unwrap();
    assert!(r.is_error);
    assert_eq!(
        r.content[0].as_text().unwrap(),
        "Tool call \"echo\" was not executed: the response hit the output token limit, so its arguments may be truncated. Re-issue the tool call with complete arguments."
    );
    // The loop continued so the model can re-issue the call.
    assert_eq!(faux.requests.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn terminate_when_every_result_asks() {
    let faux = FauxProvider::new();
    faux.push(FauxResponse::default().with_block(tc("1", "echo", json!({"value": "a"}))));
    faux.push(FauxResponse::text("should not be requested"));
    let mut tool = EchoTool::new("echo", Arc::new(Mutex::new(vec![])));
    tool.terminate = true;
    let (sink, _) = recorder();
    run_agent_loop(
        vec![AgentMessage::user("go")],
        context(vec![Arc::new(tool)]),
        config(Arc::new(NoHooks)),
        sink,
        CancellationToken::new(),
        faux_stream(&faux),
    )
    .await;
    assert_eq!(faux.requests.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn missing_tool_validation_and_thrown_errors() {
    let faux = FauxProvider::new();
    faux.push(
        FauxResponse::default()
            .with_block(tc("1", "nope", json!({})))
            .with_block(tc("2", "echo", json!({})))
            .with_block(tc("3", "echo", json!({"value": "fail"}))),
    );
    faux.push(FauxResponse::text("ok"));
    let (sink, _) = recorder();
    let msgs = run_agent_loop(
        vec![AgentMessage::user("go")],
        context(vec![Arc::new(EchoTool::new(
            "echo",
            Arc::new(Mutex::new(vec![])),
        ))]),
        config(Arc::new(NoHooks)),
        sink,
        CancellationToken::new(),
        faux_stream(&faux),
    )
    .await;
    let results: Vec<_> = msgs
        .iter()
        .filter_map(|m| match m {
            AgentMessage::ToolResult(r) => Some(r.clone()),
            _ => None,
        })
        .collect();
    assert!(results.iter().all(|r| r.is_error));
    assert_eq!(results[0].content[0].as_text(), Some("Tool nope not found"));
    assert!(results[1].content[0]
        .as_text()
        .unwrap()
        .starts_with("Validation failed for tool \"echo\":\n  - value: missing"));
    assert_eq!(results[2].content[0].as_text(), Some("boom"));
}

struct PolicyHooks {
    finished: Mutex<usize>,
}

#[async_trait]
impl AgentHooks for PolicyHooks {
    async fn before_tool_call(
        &self,
        ctx: &BeforeToolCallContext<'_>,
        _c: &CancellationToken,
    ) -> Option<BeforeToolCallResult> {
        (ctx.args["value"] == "secret").then(|| BeforeToolCallResult {
            block: true,
            reason: Some("not allowed".into()),
            args: None,
            terminate: false,
        })
    }
    async fn after_tool_call(
        &self,
        ctx: &AfterToolCallContext<'_>,
        _c: &CancellationToken,
    ) -> anyhow::Result<Option<AfterToolCallResult>> {
        Ok(
            (ctx.args["value"] == "redact").then(|| AfterToolCallResult {
                content: Some(vec![Content::text("[redacted]")]),
                ..Default::default()
            }),
        )
    }
    fn missing_tool_error(&self, tool_call: &ToolCall) -> Option<String> {
        Some(format!("{} lives elsewhere", tool_call.name))
    }
    async fn finish_turn(
        &self,
        _t: &AgentTurnContext<'_>,
        _c: &CancellationToken,
    ) -> Option<TurnDecision> {
        *self.finished.lock().unwrap() += 1;
        None
    }
}

#[tokio::test]
async fn before_and_after_hooks() {
    let faux = FauxProvider::new();
    faux.push(
        FauxResponse::default()
            .with_block(tc("1", "echo", json!({"value": "secret"})))
            .with_block(tc("2", "echo", json!({"value": "redact"})))
            .with_block(tc("3", "gone", json!({}))),
    );
    faux.push(FauxResponse::text("ok"));
    let log = Arc::new(Mutex::new(vec![]));
    let hooks = Arc::new(PolicyHooks {
        finished: Mutex::new(0),
    });
    let (sink, _) = recorder();
    let msgs = run_agent_loop(
        vec![AgentMessage::user("go")],
        context(vec![Arc::new(EchoTool::new("echo", log.clone()))]),
        config(hooks.clone()),
        sink,
        CancellationToken::new(),
        faux_stream(&faux),
    )
    .await;
    let results: Vec<_> = msgs
        .iter()
        .filter_map(|m| match m {
            AgentMessage::ToolResult(r) => Some(r.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(results[0].content[0].as_text(), Some("not allowed"));
    assert!(results[0].is_error);
    assert_eq!(results[1].content[0].as_text(), Some("[redacted]"));
    assert_eq!(
        results[2].content[0].as_text(),
        Some("gone lives elsewhere")
    );
    assert_eq!(*log.lock().unwrap(), ["start redact", "end redact"]);
    assert_eq!(*hooks.finished.lock().unwrap(), 2);
}

struct EndAfterFirst;
#[async_trait]
impl AgentHooks for EndAfterFirst {
    async fn finish_turn(
        &self,
        _t: &AgentTurnContext<'_>,
        _c: &CancellationToken,
    ) -> Option<TurnDecision> {
        Some(TurnDecision::End)
    }
}

struct ContinueOnce(Mutex<bool>);
#[async_trait]
impl AgentHooks for ContinueOnce {
    async fn finish_turn(
        &self,
        _t: &AgentTurnContext<'_>,
        _c: &CancellationToken,
    ) -> Option<TurnDecision> {
        let mut first = self.0.lock().unwrap();
        if *first {
            *first = false;
            Some(TurnDecision::Continue)
        } else {
            None
        }
    }
}

#[tokio::test]
async fn finish_turn_end_and_continue() {
    let faux = FauxProvider::new();
    faux.push(FauxResponse::default().with_block(tc("1", "echo", json!({"value": "a"}))));
    let (sink, _) = recorder();
    run_agent_loop(
        vec![AgentMessage::user("go")],
        context(vec![Arc::new(EchoTool::new(
            "echo",
            Arc::new(Mutex::new(vec![])),
        ))]),
        config(Arc::new(EndAfterFirst)),
        sink,
        CancellationToken::new(),
        faux_stream(&faux),
    )
    .await;
    assert_eq!(faux.requests.lock().unwrap().len(), 1);

    let faux = FauxProvider::new();
    faux.push(FauxResponse::text("one"));
    faux.push(FauxResponse::text("two"));
    let (sink, _) = recorder();
    let msgs = run_agent_loop(
        vec![AgentMessage::user("go")],
        context(vec![]),
        config(Arc::new(ContinueOnce(Mutex::new(true)))),
        sink,
        CancellationToken::new(),
        faux_stream(&faux),
    )
    .await;
    assert_eq!(faux.requests.lock().unwrap().len(), 2);
    assert_eq!(msgs.len(), 3);
}

#[tokio::test]
async fn error_response_ends_the_run() {
    let faux = FauxProvider::new();
    faux.push(FauxResponse::error("rate limited"));
    let (sink, events) = recorder();
    let msgs = run_agent_loop(
        vec![AgentMessage::user("go")],
        context(vec![]),
        config(Arc::new(NoHooks)),
        sink,
        CancellationToken::new(),
        faux_stream(&faux),
    )
    .await;
    let AgentMessage::Assistant(a) = msgs.last().unwrap() else {
        panic!()
    };
    assert_eq!(a.stop_reason, StopReason::Error);
    assert_eq!(a.error_message.as_deref(), Some("rate limited"));
    let t = types(&events.lock().unwrap());
    assert_eq!(t[t.len() - 2..], ["turn_end", "agent_end"]);
}

#[test]
fn declare_tool_changes_inserts_and_rewrites_system_messages() {
    let log = Arc::new(Mutex::new(vec![]));
    let ctx = AgentContext {
        messages: vec![],
        tools: vec![Arc::new(EchoTool::new("echo", log))],
    };
    // No pending system message: one is inserted before the first non-system message.
    let out = declare_tool_changes(&ctx, vec![AgentMessage::user("x")]);
    assert_eq!(out.len(), 2);
    assert_eq!(out[0].role(), "system");
    // Already declared: nothing changes.
    let mut ctx2 = ctx.clone();
    ctx2.messages = out.clone();
    let again = declare_tool_changes(&ctx2, vec![AgentMessage::user("y")]);
    assert_eq!(again.len(), 1);
    // Tools removed: the removal is declared.
    let ctx3 = AgentContext {
        messages: out,
        tools: vec![],
    };
    let removed = declare_tool_changes(&ctx3, vec![]);
    let AgentMessage::System(s) = &removed[0] else {
        panic!()
    };
    assert_eq!(s.tools_removed.as_ref().unwrap()[0].name, "echo");
}

// ---------------------------------------------------------------------------
// Agent
// ---------------------------------------------------------------------------

fn agent_with(faux: &FauxProvider, tools: Vec<ArcTool>) -> Agent {
    Agent::new(AgentOptions {
        initial_state: AgentInitialState {
            system_prompt: "You are a test.".into(),
            model: Some(FauxProvider::model()),
            tools,
            ..Default::default()
        },
        stream_fn: faux_stream(faux),
        ..Default::default()
    })
}

#[tokio::test]
async fn agent_prompt_updates_state_and_notifies_listeners() {
    let faux = FauxProvider::new();
    faux.push(FauxResponse::text("hi there"));
    let agent = agent_with(&faux, vec![]);
    assert_eq!(agent.system_prompt(), "You are a test.");
    let seen = Arc::new(Mutex::new(vec![]));
    let s = seen.clone();
    agent.subscribe(move |e| s.lock().unwrap().push(e.type_name()));
    agent.prompt_text("hello", vec![]).await.unwrap();
    let msgs = agent.messages();
    assert_eq!(
        msgs.iter().map(|m| m.role()).collect::<Vec<_>>(),
        ["system", "user", "assistant"]
    );
    assert!(!agent.is_streaming());
    assert_eq!(seen.lock().unwrap().last(), Some(&"agent_end"));
    // Request carried the system prompt.
    let req = &faux.requests.lock().unwrap()[0];
    assert!(matches!(&req.messages[0], pi_ai::Message::System(_)));
    // reset keeps only the baseline system message.
    agent.reset().unwrap();
    assert_eq!(agent.messages().len(), 1);
}

#[tokio::test]
async fn agent_steering_is_injected_after_the_turn() {
    let faux = FauxProvider::new();
    faux.push(FauxResponse::default().with_block(tc("1", "echo", json!({"value": "a", "ms": 50}))));
    faux.push(FauxResponse::text("saw steering"));
    let agent = agent_with(
        &faux,
        vec![Arc::new(EchoTool::new(
            "echo",
            Arc::new(Mutex::new(vec![])),
        ))],
    );
    let a2 = agent.clone();
    let steered = Arc::new(Mutex::new(false));
    let st = steered.clone();
    agent.subscribe(move |e| {
        if let AgentEvent::ToolExecutionStart { .. } = e {
            let mut s = st.lock().unwrap();
            if !*s {
                *s = true;
                a2.steer(AgentMessage::user("also do b")).unwrap();
            }
        }
    });
    agent.prompt_text("go", vec![]).await.unwrap();
    let roles: Vec<_> = agent.messages().iter().map(|m| m.role()).collect();
    assert_eq!(
        roles,
        [
            "system",
            "user",
            "assistant",
            "toolResult",
            "user",
            "assistant"
        ]
    );
    assert_eq!(faux.requests.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn agent_follow_up_runs_after_stop() {
    let faux = FauxProvider::new();
    faux.push(FauxResponse::text("first"));
    faux.push(FauxResponse::text("second"));
    let agent = agent_with(&faux, vec![]);
    agent.follow_up(AgentMessage::user("then this")).unwrap();
    agent.prompt_text("go", vec![]).await.unwrap();
    let roles: Vec<_> = agent.messages().iter().map(|m| m.role()).collect();
    assert_eq!(roles, ["system", "user", "assistant", "user", "assistant"]);
}

#[test]
fn batch_42_concurrent_queue_reservations_and_release() {
    let agent = agent_with(&FauxProvider::new(), vec![]);
    let mut workers = vec![];
    for n in 0..4 {
        let a = agent.clone();
        workers.push(std::thread::spawn(move || {
            (0..64)
                .filter(|_| {
                    let msg = AgentMessage::user("queued");
                    if n % 2 == 0 {
                        a.steer(msg)
                    } else {
                        a.follow_up(msg)
                    }
                    .is_ok()
                })
                .count()
        }));
    }
    let accepted: usize = workers.into_iter().map(|w| w.join().unwrap()).sum();
    assert_eq!(accepted, 64);
    assert_eq!(agent.queued_message_count(), 64);
    let (s, f) = agent.take_all_queued();
    assert_eq!(s.len() + f.len(), 64);
    for _ in 0..64 {
        agent.steer(AgentMessage::user("again")).unwrap();
    }
    agent.clear_all_queues();
    assert_eq!(agent.queued_message_count(), 0);
}

#[tokio::test]
async fn agent_one_at_a_time_queue() {
    let faux = FauxProvider::new();
    faux.push(FauxResponse::text("1"));
    faux.push(FauxResponse::text("2"));
    faux.push(FauxResponse::text("3"));
    let agent = agent_with(&faux, vec![]);
    agent.follow_up(AgentMessage::user("a")).unwrap();
    agent.follow_up(AgentMessage::user("b")).unwrap();
    assert_eq!(agent.peek_queued_messages().len(), 1);
    agent.prompt_text("go", vec![]).await.unwrap();
    assert_eq!(faux.requests.lock().unwrap().len(), 3);
    assert!(!agent.has_queued_messages());
}

#[tokio::test]
async fn batch_22_dropped_prompt_releases_agent_and_cancels_stream() {
    let faux = FauxProvider::new();
    let mut slow = FauxResponse::text("slow");
    slow.chunk_delay_ms = Some(500);
    faux.push(slow);
    let agent = agent_with(&faux, vec![]);
    let other = agent.clone();
    let task = tokio::spawn(async move { other.prompt_text("first", vec![]).await });
    tokio::time::timeout(Duration::from_secs(2), async {
        while faux.requests.lock().unwrap().is_empty() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    let cancel = agent.cancel_token().unwrap();
    task.abort();
    assert!(task.await.unwrap_err().is_cancelled());
    assert!(cancel.is_cancelled());
    assert!(!agent.is_streaming());
    tokio::time::timeout(Duration::from_secs(1), agent.wait_for_idle())
        .await
        .unwrap();
    faux.push(FauxResponse::text("ok"));
    agent.prompt_text("second", vec![]).await.unwrap();
}

#[tokio::test]
async fn batch_22_listener_panic_is_isolated() {
    let faux = FauxProvider::new();
    faux.push(FauxResponse::text("ok"));
    let agent = agent_with(&faux, vec![]);
    agent.subscribe(|event| {
        if matches!(event, AgentEvent::AgentStart) {
            panic!("监听器测试");
        }
    });
    let (sink, events) = recorder();
    agent.subscribe(move |e| sink(e));
    agent.prompt_text("go", vec![]).await.unwrap();
    let events = events.lock().unwrap();
    assert!(matches!(events.first(), Some(AgentEvent::AgentStart)));
    assert!(matches!(events.last(), Some(AgentEvent::AgentEnd { .. })));
    assert!(!agent.is_streaming());
}

#[tokio::test]
async fn batch_22_tool_end_waits_for_inflight_update() {
    struct BackgroundTool(CancellationToken);
    #[async_trait]
    impl AgentTool for BackgroundTool {
        fn name(&self) -> &str {
            "background"
        }
        fn description(&self) -> &str {
            "并发进度"
        }
        fn parameters(&self) -> Value {
            json!({"type":"object"})
        }
        async fn execute(
            &self,
            _: &str,
            _: Value,
            _: CancellationToken,
            update: ToolUpdateFn,
        ) -> anyhow::Result<AgentToolResult> {
            std::thread::spawn(move || update(AgentToolResult::text("progress")));
            tokio::time::timeout(Duration::from_secs(1), self.0.cancelled()).await?;
            Ok(AgentToolResult::text("done"))
        }
    }
    let faux = FauxProvider::new();
    faux.push(FauxResponse::default().with_block(tc("bg", "background", json!({}))));
    faux.push(FauxResponse::text("done"));
    let started = CancellationToken::new();
    let agent = agent_with(&faux, vec![Arc::new(BackgroundTool(started.clone()))]);
    let (sink, events) = recorder();
    let finished = CancellationToken::new();
    let signal = finished.clone();
    agent.subscribe(move |e| {
        if matches!(e, AgentEvent::ToolExecutionUpdate { .. }) {
            started.cancel();
            std::thread::sleep(Duration::from_millis(100));
            sink(e);
            signal.cancel();
        } else {
            sink(e);
        }
    });
    agent.prompt_text("go", vec![]).await.unwrap();
    tokio::time::timeout(Duration::from_secs(2), finished.cancelled())
        .await
        .unwrap();
    let events = events.lock().unwrap();
    let update = events
        .iter()
        .position(|e| matches!(e, AgentEvent::ToolExecutionUpdate { .. }))
        .unwrap();
    let end = events
        .iter()
        .position(|e| matches!(e, AgentEvent::ToolExecutionEnd { .. }))
        .unwrap();
    assert!(update < end);
}

#[tokio::test]
async fn batch_22_consecutive_truncated_calls_stop_with_terminal_error() {
    let faux = FauxProvider::new();
    for i in 0..3 {
        let mut response = FauxResponse::default().with_block(tc(
            &i.to_string(),
            "echo",
            json!({"value":"never"}),
        ));
        response.stop_reason = Some(StopReason::Length);
        faux.push(response);
    }
    faux.push(FauxResponse::text("too late"));
    let log = Arc::new(Mutex::new(vec![]));
    let agent = agent_with(&faux, vec![Arc::new(EchoTool::new("echo", log.clone()))]);
    let (sink, events) = recorder();
    agent.subscribe(move |e| sink(e));
    agent.prompt_text("go", vec![]).await.unwrap();
    assert_eq!(faux.requests.lock().unwrap().len(), 2);
    assert!(log.lock().unwrap().is_empty());
    let events = events.lock().unwrap();
    assert!(matches!(events.last(), Some(AgentEvent::AgentEnd { .. })));
    assert!(
        matches!(&events[events.len()-2],AgentEvent::TurnEnd{message:AgentMessage::Assistant(m),..} if m.stop_reason == StopReason::Error && m.error_message.is_some())
    );
    assert!(agent.state().error_message.is_some());
}

#[tokio::test]
async fn batch_13_idle_subscriber_joins_after_start() {
    let faux = FauxProvider::new();
    let mut slow = FauxResponse::text("waiting for abort");
    slow.chunk_delay_ms = Some(200);
    faux.push(slow);
    let agent = agent_with(&faux, vec![]);
    let other = agent.clone();
    let task = tokio::spawn(async move { other.prompt_text("go", vec![]).await });
    tokio::time::timeout(Duration::from_secs(2), async {
        while !agent.is_streaming() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    let early = tokio::time::timeout(Duration::from_millis(10), agent.wait_for_idle()).await;
    agent.abort();
    task.await.unwrap().unwrap();
    assert!(early.is_err());
    tokio::time::timeout(Duration::from_secs(1), agent.wait_for_idle())
        .await
        .unwrap();
}

#[tokio::test]
async fn agent_abort_ends_with_aborted_message() {
    let faux = FauxProvider::new();
    let mut slow = FauxResponse::text("this is a long reply that streams slowly");
    slow.chunk_delay_ms = Some(20);
    faux.push(slow);
    let agent = agent_with(&faux, vec![]);
    let a2 = agent.clone();
    let task = tokio::spawn(async move { a2.prompt_text("go", vec![]).await });
    tokio::time::sleep(Duration::from_millis(60)).await;
    assert!(agent.is_streaming());
    agent.abort();
    task.await.unwrap().unwrap();
    agent.wait_for_idle().await;
    let msgs = agent.messages();
    let AgentMessage::Assistant(a) = msgs.last().unwrap() else {
        panic!()
    };
    assert_eq!(a.stop_reason, StopReason::Aborted);
    assert_eq!(
        agent.state().error_message.as_deref(),
        Some("Request was aborted")
    );
}

#[tokio::test]
async fn agent_rejects_concurrent_prompts_and_bad_continue() {
    let faux = FauxProvider::new();
    let agent = agent_with(&faux, vec![]);
    assert_eq!(
        agent.continue_run().await.unwrap_err(),
        "No messages to continue from"
    );
    faux.push(FauxResponse::text("x"));
    agent.prompt_text("go", vec![]).await.unwrap();
    assert_eq!(
        agent.continue_run().await.unwrap_err(),
        "Cannot continue from message role: assistant"
    );

    let mut slow = FauxResponse::text("slow slow slow");
    slow.chunk_delay_ms = Some(30);
    faux.push(slow);
    let a2 = agent.clone();
    let task = tokio::spawn(async move { a2.prompt_text("again", vec![]).await });
    tokio::time::sleep(Duration::from_millis(20)).await;
    assert!(agent
        .prompt_text("third", vec![])
        .await
        .unwrap_err()
        .starts_with("Agent is already processing"));
    task.await.unwrap().unwrap();
}

#[tokio::test]
async fn agent_continue_from_user_message() {
    let faux = FauxProvider::new();
    faux.push(FauxResponse::text("answer"));
    let agent = agent_with(&faux, vec![]);
    agent.append_message(AgentMessage::user("question"));
    agent.continue_run().await.unwrap();
    let AgentMessage::Assistant(a) = agent.messages().last().unwrap().clone() else {
        panic!()
    };
    assert_eq!(a.text(), "answer");
}

#[tokio::test]
async fn set_tools_is_announced_before_next_request() {
    let faux = FauxProvider::new();
    faux.push(FauxResponse::text("a"));
    faux.push(FauxResponse::text("b"));
    let agent = agent_with(&faux, vec![]);
    agent.prompt_text("one", vec![]).await.unwrap();
    agent.set_tools(vec![Arc::new(EchoTool::new(
        "echo",
        Arc::new(Mutex::new(vec![])),
    ))]);
    agent.prompt_text("two", vec![]).await.unwrap();
    let msgs = agent.messages();
    let sys_count = msgs.iter().filter(|m| m.role() == "system").count();
    assert_eq!(sys_count, 2);
    let AgentMessage::System(s) = &msgs[3] else {
        panic!("{:?}", msgs[3].role())
    };
    assert_eq!(s.tools_added.as_ref().unwrap()[0].name, "echo");
}

#[tokio::test]
async fn run_tool_call_applies_hooks() {
    let tools: Vec<ArcTool> = vec![Arc::new(EchoTool::new(
        "echo",
        Arc::new(Mutex::new(vec![])),
    ))];
    let hooks = PolicyHooks {
        finished: Mutex::new(0),
    };
    let assistant = pi_ai::AssistantMessage::default();
    let ctx = AgentContext::default();
    let call = ToolCall {
        id: "x".into(),
        name: "echo".into(),
        arguments: json!({"value": "secret"}),
        thought_signature: None,
        namespace: None,
        arguments_error: None,
    };
    let out = run_tool_call(
        &call,
        RunToolCallOptions {
            tools: &tools,
            assistant_message: &assistant,
            context: &ctx,
            hooks: &hooks,
            cancel: CancellationToken::new(),
            on_update: None,
        },
    )
    .await;
    assert!(out.is_error);
    assert_eq!(out.result.content[0].as_text(), Some("not allowed"));
}

#[tokio::test]
async fn event_stream_api() {
    let faux = FauxProvider::new();
    faux.push(FauxResponse::text("streamed"));
    let mut s = agent_loop(
        vec![AgentMessage::user("go")],
        context(vec![]),
        config(Arc::new(NoHooks)),
        CancellationToken::new(),
        faux_stream(&faux),
    );
    let mut last = "";
    while let Some(e) = s.next().await {
        last = e.type_name();
        if last == "agent_end" {
            break;
        }
    }
    assert_eq!(last, "agent_end");
    assert_eq!(s.result().await.len(), 2);
}
