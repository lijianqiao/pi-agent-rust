//! Each invocation gets a fresh QuickJS runtime with a single validated tool bridge.
use crate::extensions::ExtensionRunner;
use crate::messages::CodingHooks;
use anyhow::{anyhow, bail, ensure, Result};
use async_trait::async_trait;
use pi_agent::{
    run_tool_call, AgentContext, AgentTool, AgentToolResult, ArcTool, RunToolCallOptions,
    ToolUpdateFn,
};
use pi_ai::{AssistantMessage, Content, ToolCall};
use rquickjs::{Context, Function, Promise, Runtime};
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::Duration;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

const DEFAULT_CODEMODE_DESCRIPTION: &str = "Run an async JavaScript function body in QuickJS. Use text(ALL_TOOLS) to discover tools, await tools.name(args) to call one, and return or text(value) to show results. No Node APIs. Default deadline 60 seconds.";
const CODEMODE_PROBE_HINT_BASE: &str =
    "When probing paths that may not exist in parallel, prefer Promise.allSettled.";
const CODEMODE_PROBE_HINT_WITH_LS: &str =
    "When probing paths that may not exist in parallel, prefer Promise.allSettled or check directories with ls first.";

pub const CODEMODE_SNIPPET: &str =
    "Run JavaScript in QuickJS to filter, combine, and summarize tool results locally";
pub const CODEMODE_GUIDELINE: &str = "When you can write filtering rules upfront and codemode is enabled, filter paths and merge read ranges locally in one codemode script, returning only paths, line numbers, and necessary snippets (e.g., const hits = await tools.grep({pattern, path}); ...; return summary).";

/// 为已启用的核心内置工具生成紧凑参数签名与返回值说明（仅描述当前会话真正启用的工具）。
pub fn build_codemode_description(inline_signatures: bool, enabled_tools: &[String]) -> String {
    let has_ls = enabled_tools.iter().any(|name| name == "ls");
    let probe_hint = if has_ls {
        CODEMODE_PROBE_HINT_WITH_LS
    } else {
        CODEMODE_PROBE_HINT_BASE
    };
    if !inline_signatures {
        return format!("{DEFAULT_CODEMODE_DESCRIPTION} {probe_hint}");
    }
    let mut lines: Vec<&'static str> = Vec::new();
    for name in enabled_tools {
        let sig = match name.as_str() {
            "read" => "tools.read({path, offset?, limit?}) -> string",
            "grep" => {
                "tools.grep({pattern, path?, glob?, ignoreCase?, literal?, context?, limit?}) -> string"
            }
            "find" => "tools.find({pattern, path?, limit?}) -> string",
            "ls" => "tools.ls({path?, limit?}) -> string",
            "bash" => {
                "tools.bash({command, timeout?}) -> {output, truncated, exit_code, wall_time_seconds, full_output_path?, full_output_error?}"
            }
            "edit" => "tools.edit({path, edits: [{oldText, newText}]}) -> string",
            "write" => "tools.write({path, content}) -> string",
            "apply_patch" => "tools.apply_patch({patch}) -> string",
            _ => continue,
        };
        if !lines.contains(&sig) {
            lines.push(sig);
        }
    }
    let mut desc = format!(
        "Run an async JavaScript function body in QuickJS. Call await tools.name(args) and return or text(value) to show results. No Node APIs. Default deadline 60 seconds. {probe_hint}"
    );
    if !lines.is_empty() {
        desc.push_str(" Enabled core tools: ");
        desc.push_str(&lines.join("; "));
        desc.push('.');
    }
    desc.push_str(" Use text(ALL_TOOLS) to discover extension and MCP tools on demand.");
    desc
}

pub struct Codemode {
    pub extensions: Arc<ExtensionRunner>,
    description: String,
}

impl Codemode {
    pub fn new(
        extensions: Arc<ExtensionRunner>,
        inline_signatures: bool,
        enabled_tools: &[String],
    ) -> Self {
        Self {
            extensions,
            description: build_codemode_description(inline_signatures, enabled_tools),
        }
    }
}

#[async_trait]
impl AgentTool for Codemode {
    fn name(&self) -> &str {
        "codemode"
    }
    fn description(&self) -> &str {
        &self.description
    }
    fn parameters(&self) -> Value {
        json!({"type":"object","properties":{"code":{"type":"string"}},"required":["code"]})
    }
    async fn execute(
        &self,
        id: &str,
        args: Value,
        cancel: CancellationToken,
        _: ToolUpdateFn,
    ) -> Result<AgentToolResult> {
        let code = args["code"]
            .as_str()
            .ok_or_else(|| anyhow!("Expected code"))?
            .to_owned();
        let session = self
            .extensions
            .session()
            .ok_or_else(|| anyhow!("No active session"))?;
        let mut tools = session.agent.tools();
        let defs = self.extensions.tool_defs();
        tools.extend(self.extensions.tools().into_iter().filter(|t| {
            defs.iter()
                .any(|d| d.name == t.name() && d.exposure() == "codemode")
        }));
        tools.retain(|t| t.name() != "codemode");
        let hooks = CodingHooks {
            extensions: self.extensions.clone(),
            block_images: session.settings.read().block_images(),
            compactor: None,
            settings: Some(session.settings.clone()),
            verification: Some(session.verification.clone()),
            batch_diagnostics: None,
            telemetry: None,
            stall: None,
        };
        run(
            code,
            tools,
            hooks,
            Some((id.to_owned(), session.telemetry.clone())),
            cancel,
        )
        .await
    }
}

async fn run(
    code: String,
    tools: Vec<ArcTool>,
    hooks: CodingHooks,
    telemetry: Option<(String, Arc<crate::telemetry::CacheTelemetry>)>,
    cancel: CancellationToken,
) -> Result<AgentToolResult> {
    let options: Value = match code
        .lines()
        .next()
        .and_then(|l| l.strip_prefix("// @options:"))
    {
        Some(s) => serde_json::from_str(s)?,
        None => Value::Null,
    };
    let ms = options["timeout_ms"]
        .as_u64()
        .unwrap_or(60_000)
        .clamp(1, 300_000);
    let deadline = Instant::now() + Duration::from_millis(ms);
    let child = cancel.child_token();
    let _guard = child.clone().drop_guard();
    let mut job = tokio::task::spawn_blocking(move || {
        ensure!(
            !child.is_cancelled() && Instant::now() < deadline,
            "Codemode cancelled or timed out"
        );
        let declarations: Vec<_> = tools.iter().map(|t| t.to_tool()).collect();
        let script = format!(
            r#"
            (async () => {{
                const ALL_TOOLS = {};
                const tools = Object.create(null);
                for (const t of ALL_TOOLS) tools[t.name] = async (args={{}}) => {{
                    const r = JSON.parse(__call(t.name, JSON.stringify(args)));
                    if (r.error) throw Error(r.error);
                    return r.value;
                }};
                const out = [];
                const text = v => {{ out.push(typeof v === "string" ? v : JSON.stringify(v)); }};
                const console = {{ log: (...xs) => xs.forEach(text) }};
                try {{
                    const v = await (async () => {{
                        {code}
                    }})();
                    if (v !== undefined) text(v);
                    return JSON.stringify({{value: out.join("\n")}});
                }} catch (e) {{ return JSON.stringify({{error:String(e)}}); }}
            }})()
        "#,
            serde_json::to_string(&declarations)?
        );
        let rt = Runtime::new()?;
        rt.set_memory_limit(32 * 1024 * 1024);
        let stop = child.clone();
        rt.set_interrupt_handler(Some(Box::new(move || {
            stop.is_cancelled() || Instant::now() >= deadline
        })));
        let cx = Context::full(&rt)?;
        let context = AgentContext {
            tools,
            ..Default::default()
        };
        let handle = tokio::runtime::Handle::current();
        let completed = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counter = completed.clone();
        let observation = telemetry.clone();
        let raw = cx.with(|ctx| -> rquickjs::Result<String> {
            let bridge = Function::new(ctx.clone(), move |name: String, raw: String| -> String {
                let Ok(arguments) = serde_json::from_str(&raw) else { return json!({"error":"Invalid arguments"}).to_string() };
                let call = ToolCall { name, arguments, id:uuid::Uuid::now_v7().to_string(), namespace:None, thought_signature:None, arguments_error:None };
                let token = child.child_token();
                let _guard = token.clone().drop_guard();
                handle.block_on(async {
                    let assistant = AssistantMessage::default();
                    let opts = RunToolCallOptions {
                        tools:&context.tools, context:&context, assistant_message:&assistant, hooks:&hooks, cancel:token.clone(), on_update:None,
                    };
                    let execution = crate::tools::bash::STRUCTURED_WINDOW.scope((), run_tool_call(&call, opts));
                    tokio::pin!(execution);
                    let reason = tokio::select! {
                        biased;
                        _ = child.cancelled() => "Cancelled",
                        _ = tokio::time::sleep_until(deadline) => "Timed out",
                        res = &mut execution => {
                            if let Some((outer_id, tel)) = &telemetry {
                                counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                tel.record_codemode_inner_call(outer_id, &call.name, res.is_error);
                            }
                            let msg = res.result.content.iter().filter_map(Content::as_text).collect::<Vec<_>>().join("\n");
                            return if let Some(value) = res.result.details.get("structuredContent").filter(|_| !res.is_error || call.name == "bash") {
                                json!({"value":value})
                            } else if res.is_error { json!({"error":msg}) }
                            else if let Some(image) = res.result.content.iter().find(|c| matches!(c, Content::Image(_))) {
                                json!({"value":image})
                            }
                            else { json!({"value":msg}) };
                        }
                    };
                    // 继续轮询原调用，给进程树和扩展取消协议留出收尾时间。
                    token.cancel();
                    let _ = tokio::time::timeout(Duration::from_millis(2250), execution).await;
                    json!({"error":reason})
                }).to_string()
            })?;
            ctx.globals().set("__call", bridge)?;
            let promise: Promise = ctx.eval(script)?;
            promise.finish()
        });
        ensure!(Instant::now() < deadline, "Codemode timed out");
        let result: Value =
            serde_json::from_str(&raw.map_err(|e| anyhow!("JavaScript error: {e}"))?)?;
        if let Some(err) = result["error"].as_str() {
            bail!("{err}");
        }
        if let Some((outer_id, tel)) = observation {
            tel.finish_codemode(
                &outer_id,
                completed.load(std::sync::atomic::Ordering::Relaxed),
            );
        }
        let output = result["value"].as_str().unwrap_or("");
        const LIMIT: usize = 50_000;
        if let Some((end, _)) = output.char_indices().nth(LIMIT) {
            let original_length = LIMIT + output[end..].chars().count();
            let text = format!(
                "{}\n\n【输出已截断，仅保留前 50000 个字符】",
                &output[..end]
            );
            Ok(AgentToolResult::text(text).with_details(
                json!({"truncated":true,"unit":"unicodeScalar","originalLength":original_length}),
            ))
        } else {
            Ok(AgentToolResult::text(output))
        }
    });
    let reason = tokio::select! {
        biased;
        _ = cancel.cancelled() => "Codemode cancelled",
        _ = tokio::time::sleep_until(deadline) => "Codemode timed out",
        result = &mut job => return result?,
    };
    let _ = tokio::time::timeout(Duration::from_millis(2500), job).await;
    bail!("{reason}")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hooks() -> CodingHooks {
        CodingHooks {
            extensions: ExtensionRunner::empty(),
            block_images: false,
            compactor: None,
            settings: None,
            verification: None,
            batch_diagnostics: None,
            telemetry: None,
            stall: None,
        }
    }

    #[tokio::test]
    async fn batch_51_codemode_signals_unicode_truncation_only_over_limit() {
        let runner = ExtensionRunner::empty();
        let (session, _, _dir) = crate::extensions::tests::session_with(runner.clone(), vec![]);
        runner.bind_session(&session);
        let tool = Codemode::new(runner, false, &[]);
        for count in [50_000, 50_001] {
            let res = tool
                .execute(
                    "test",
                    json!({"code":format!("return '界'.repeat({count})")}),
                    CancellationToken::new(),
                    Arc::new(|_| {}),
                )
                .await
                .unwrap();
            let text = pi_ai::content_text(&res.content, "");
            assert_eq!(text.matches('界').count(), 50_000);
            if count == 50_000 {
                assert_eq!(text.chars().count(), 50_000);
                assert_eq!(res.details, json!({}));
            } else {
                assert!(text.ends_with("【输出已截断，仅保留前 50000 个字符】"));
                assert_eq!(
                    res.details,
                    json!({"truncated":true,"unit":"unicodeScalar","originalLength":count})
                );
            }
        }
    }

    #[tokio::test]
    async fn calls_only_selected_tools() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("note"), "hello").unwrap();
        let read = crate::tools::create_tool("read", dir.path(), &Default::default()).unwrap();
        let code =
            "text(typeof process); text(typeof tools.bash); return await tools.read({path:'note'})";
        assert_eq!(
            run(
                code.into(),
                vec![read],
                hooks(),
                None,
                CancellationToken::new()
            )
            .await
            .unwrap(),
            AgentToolResult::text("undefined\nundefined\nhello")
        );
        let err = run(
            "return await tools.write({})".into(),
            vec![],
            hooks(),
            None,
            CancellationToken::new(),
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("TypeError"));
    }

    #[tokio::test]
    async fn batch_21_nested_bash_retains_output_window() {
        let d = tempfile::tempdir().unwrap();
        let bash = crate::tools::create_tool("bash", d.path(), &Default::default()).unwrap();
        let code = "const r=await tools.bash({command:'echo bridge'}); return r.output.trim()";
        assert_eq!(
            run(
                code.into(),
                vec![bash],
                hooks(),
                None,
                CancellationToken::new()
            )
            .await
            .unwrap(),
            AgentToolResult::text("bridge")
        );
    }

    #[tokio::test]
    async fn bash_returns_structured_nonzero_exit() {
        let dir = tempfile::tempdir().unwrap();
        let bash = crate::tools::create_tool("bash", dir.path(), &Default::default()).unwrap();
        let code = "const r = await tools.bash({command:'exit 7'}); return r.exit_code";
        assert_eq!(
            run(
                code.into(),
                vec![bash],
                hooks(),
                None,
                CancellationToken::new()
            )
            .await
            .unwrap(),
            AgentToolResult::text("7")
        );
    }

    #[tokio::test]
    async fn batch_13_cancel_waits_for_nested_cleanup() {
        struct Probe(CancellationToken, CancellationToken);
        #[async_trait]
        impl AgentTool for Probe {
            fn name(&self) -> &str {
                "probe"
            }
            fn description(&self) -> &str {
                "取消测试"
            }
            fn parameters(&self) -> Value {
                json!({"type":"object","properties":{}})
            }
            async fn execute(
                &self,
                _: &str,
                _: Value,
                cancel: CancellationToken,
                _: ToolUpdateFn,
            ) -> Result<AgentToolResult> {
                self.0.cancel();
                cancel.cancelled().await;
                tokio::task::yield_now().await;
                self.1.cancel();
                Ok(AgentToolResult::text("stopped"))
            }
        }
        let started = CancellationToken::new();
        let cleaned = CancellationToken::new();
        let cancel = CancellationToken::new();
        let task = tokio::spawn(run(
            "await tools.probe()".into(),
            vec![Arc::new(Probe(started.clone(), cleaned.clone()))],
            hooks(),
            None,
            cancel.clone(),
        ));
        tokio::time::timeout(Duration::from_secs(2), started.cancelled())
            .await
            .unwrap();
        cancel.cancel();
        assert!(task.await.unwrap().is_err());
        assert!(cleaned.is_cancelled());
    }

    #[tokio::test]
    async fn interrupts_infinite_loop() {
        let err = run(
            "// @options: {\"timeout_ms\":25}\nwhile(true){}".into(),
            vec![],
            hooks(),
            None,
            CancellationToken::new(),
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("timed out"));
    }

    #[test]
    fn inline_signatures_only_describe_enabled_core_tools() {
        let off = build_codemode_description(false, &["read".into(), "bash".into()]);
        assert!(off.starts_with(DEFAULT_CODEMODE_DESCRIPTION));
        assert_eq!(off.matches("Promise.allSettled").count(), 1);
        assert!(!off.contains("with ls first"));

        let off_with_ls = build_codemode_description(false, &["read".into(), "ls".into()]);
        assert_eq!(off_with_ls.matches("Promise.allSettled").count(), 1);
        assert!(off_with_ls.contains("with ls first"));

        let on = build_codemode_description(true, &["read".into(), "grep".into(), "bash".into()]);
        assert!(on.contains("tools.read({path, offset?, limit?}) -> string"));
        assert!(on.contains("tools.grep("));
        assert!(on.contains("wall_time_seconds"));
        assert!(!on.contains("tools.edit("));
        assert!(on.contains("ALL_TOOLS"));
        assert_eq!(on.matches("Promise.allSettled").count(), 1);
        assert!(!on.contains("with ls first"));

        let on_with_ls = build_codemode_description(true, &["read".into(), "ls".into()]);
        assert_eq!(on_with_ls.matches("Promise.allSettled").count(), 1);
        assert!(on_with_ls.contains("with ls first"));
    }
}
