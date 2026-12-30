//! The agent loop.
//!
//! 逐段移植自 `packages/agent/src/agent-loop.ts`。这是整个 agent 的核心：没有任何框架，
//! 就是一个「请求模型 → 执行工具 → 把结果放回上下文 → 再请求」的循环。
//!
//! 一次运行（run）的事件顺序：
//!
//! ```text
//! agent_start
//!   turn_start
//!     message_start/end   (本次的 prompt 消息，若有)
//!     message_start → message_update* → message_end   (流式的 assistant 回复)
//!     tool_execution_start → tool_execution_update* → tool_execution_end   (每个工具调用)
//!     message_start/end   (每个 toolResult 消息)
//!   turn_end
//!   turn_start ...        (只要还有工具结果 / steering / follow-up 就继续)
//! agent_end
//! ```
//!
//! 整个循环里的消息一直是 `AgentMessage`，只有在调用模型的那一刻才通过
//! `convert_to_llm` 转成 LLM 认识的 `Message`。

use crate::types::*;
use futures::future::join_all;
use pi_ai::transcript::{
    get_current_tools, to_tool_declaration, tool_state_changes, ToolStateChanges,
};
use pi_ai::validation::validate_tool_arguments;
use pi_ai::{
    AssistantMessage, AssistantMessageEvent, CancellationToken, Content, Context, StopReason,
    SystemMessage, ThinkingLevel, ToolCall, ToolResultMessage,
};
use serde_json::Value;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::mpsc;

// ===========================================================================
// 入口
// ===========================================================================

/// 用新的 prompt 消息启动一次运行。prompt 会被加入上下文，并为它发出事件。
/// 返回本次运行新产生的全部消息（包括 prompt 本身）。
pub async fn run_agent_loop(
    prompts: Vec<AgentMessage>,
    context: AgentContext,
    config: AgentLoopConfig,
    emit: EventSink,
    cancel: CancellationToken,
    stream_fn: StreamFn,
) -> Vec<AgentMessage> {
    // 第 0 步：如果可执行工具集与对话里已声明的工具不一致，先插入一条 system 消息
    // 把差异（toolsAdded / toolsRemoved）告诉模型。
    let initial_messages = declare_tool_changes(&context, prompts);
    let mut new_messages = initial_messages.clone();
    let mut current = context;
    current.messages.extend(initial_messages.iter().cloned());

    emit(&AgentEvent::AgentStart);
    emit(&AgentEvent::TurnStart);
    for message in &initial_messages {
        emit(&AgentEvent::MessageStart {
            message: message.clone(),
        });
        emit(&AgentEvent::MessageEnd {
            message: message.clone(),
        });
    }

    run_loop(
        current,
        &mut new_messages,
        config,
        &cancel,
        &emit,
        &stream_fn,
    )
    .await;
    new_messages
}

/// 不加新消息，从当前上下文继续（用于重试：上下文末尾已经是 user 或 toolResult）。
pub async fn run_agent_loop_continue(
    context: AgentContext,
    config: AgentLoopConfig,
    emit: EventSink,
    cancel: CancellationToken,
    stream_fn: StreamFn,
) -> Result<Vec<AgentMessage>, String> {
    check_can_continue(&context)?;
    let mut new_messages = vec![];
    emit(&AgentEvent::AgentStart);
    emit(&AgentEvent::TurnStart);
    run_loop(
        context,
        &mut new_messages,
        config,
        &cancel,
        &emit,
        &stream_fn,
    )
    .await;
    Ok(new_messages)
}

fn check_can_continue(context: &AgentContext) -> Result<(), String> {
    match context.messages.last() {
        None => Err("Cannot continue: no messages in context".into()),
        Some(AgentMessage::Assistant(_)) => {
            Err("Cannot continue from message role: assistant".into())
        }
        Some(_) => Ok(()),
    }
}

/// Events of a loop run as a stream (the original's `agentLoop()` / `EventStream`).
pub struct AgentEventStream {
    rx: mpsc::UnboundedReceiver<AgentEvent>,
    handle: tokio::task::JoinHandle<Vec<AgentMessage>>,
}

impl AgentEventStream {
    /// Next event; `None` after `agent_end`.
    pub async fn next(&mut self) -> Option<AgentEvent> {
        self.rx.recv().await
    }
    /// Wait for the run and return its new messages.
    pub async fn result(self) -> Vec<AgentMessage> {
        self.handle.await.unwrap_or_default()
    }
}

/// Spawn a run and return its events as a stream.
pub fn agent_loop(
    prompts: Vec<AgentMessage>,
    context: AgentContext,
    config: AgentLoopConfig,
    cancel: CancellationToken,
    stream_fn: StreamFn,
) -> AgentEventStream {
    let (tx, rx) = mpsc::unbounded_channel();
    let emit: EventSink = Arc::new(move |e: &AgentEvent| {
        let _ = tx.send(e.clone());
    });
    let handle = tokio::spawn(run_agent_loop(
        prompts, context, config, emit, cancel, stream_fn,
    ));
    AgentEventStream { rx, handle }
}

/// Spawn a continuation and return its events as a stream.
pub fn agent_loop_continue(
    context: AgentContext,
    config: AgentLoopConfig,
    cancel: CancellationToken,
    stream_fn: StreamFn,
) -> Result<AgentEventStream, String> {
    check_can_continue(&context)?;
    let (tx, rx) = mpsc::unbounded_channel();
    let emit: EventSink = Arc::new(move |e: &AgentEvent| {
        let _ = tx.send(e.clone());
    });
    let handle = tokio::spawn(async move {
        run_agent_loop_continue(context, config, emit, cancel, stream_fn)
            .await
            .unwrap_or_default()
    });
    Ok(AgentEventStream { rx, handle })
}

// ===========================================================================
// 主循环
// ===========================================================================

/// 一个已完成 turn 的快照（拥有所有权，供 `finish_turn` / `prepare_next_turn` 借用）。
struct CompletedTurn {
    message: AssistantMessage,
    tool_results: Vec<ToolResultMessage>,
}

fn turn_ctx<'a>(
    turn: &'a CompletedTurn,
    context: &'a AgentContext,
    new_messages: &'a [AgentMessage],
) -> AgentTurnContext<'a> {
    AgentTurnContext {
        message: &turn.message,
        tool_results: &turn.tool_results,
        context,
        new_messages,
    }
}

/// `run_agent_loop` 与 `run_agent_loop_continue` 共用的主循环。
///
/// 两层循环：
/// - 内层：只要模型还在调工具（`has_more_tool_calls`）或有待注入的 steering 消息，就继续请求模型；
/// - 外层：内层结束（agent 本该停下）时，检查 follow-up 队列，有就再跑一轮内层。
async fn run_loop(
    mut current: AgentContext,
    new_messages: &mut Vec<AgentMessage>,
    mut config: AgentLoopConfig,
    cancel: &CancellationToken,
    emit: &EventSink,
    stream_fn: &StreamFn,
) {
    let hooks = config.hooks.clone();
    let mut last_completed: Option<CompletedTurn> = None;
    // finish_turn 返回 Continue 时，即使没有工具调用也要再请求一次模型。
    let mut explicit_continuation = false;
    let mut truncated_calls = 0u8;
    // 启动时先看一眼 steering 队列（用户可能在等待期间已经输入了内容）。
    let mut pending: Vec<AgentMessage> = hooks.get_steering_messages().await;

    // ---- 外层循环：处理 follow-up ----
    loop {
        let mut has_more_tool_calls = true;

        // ---- 内层循环：处理工具调用和 steering ----
        while has_more_tool_calls || !pending.is_empty() {
            // 第 1 步：从第二个 turn 开始，给应用一个机会替换上下文 / 模型 / 思考级别
            // （例如在这里做上下文压缩），然后发出 turn_start。
            let mut prepared: Vec<AgentMessage> = vec![];
            if let Some(turn) = &last_completed {
                let update = hooks
                    .prepare_next_turn(&turn_ctx(turn, &current, new_messages))
                    .await;
                if let Some(update) = update {
                    if let Some(ctx) = update.context {
                        current = ctx;
                    }
                    prepared = update.messages.unwrap_or_default();
                    if let Some(m) = update.model {
                        config.model = m;
                    }
                    if let Some(level) = update.thinking_level {
                        config.reasoning = level_to_reasoning(level);
                    }
                }
                // 准备可能很耗时（比如压缩），期间又排进来的 steering 消息也要捡起来。
                // 只有前一次没取到东西时才再取，否则 one-at-a-time 模式会一个 turn 注入两条。
                if pending.is_empty() {
                    pending = hooks.get_steering_messages().await;
                }
                emit(&AgentEvent::TurnStart);
            }

            // 第 2 步：把准备好的消息和排队的消息（steering / follow-up）加入上下文，
            // 必要时先声明工具变化。
            let mut queued = prepared;
            queued.append(&mut pending);
            for message in declare_tool_changes(&current, queued) {
                emit(&AgentEvent::MessageStart {
                    message: message.clone(),
                });
                emit(&AgentEvent::MessageEnd {
                    message: message.clone(),
                });
                current.messages.push(message.clone());
                new_messages.push(message);
            }

            // 第 3 步：请求前的最后一个钩子，可以替换本次及之后请求的上下文 / 模型 / 思考级别。
            let update = hooks
                .prepare_request(
                    &PrepareRequestContext {
                        context: &current,
                        model: &config.model,
                        thinking_level: config.reasoning.unwrap_or(ThinkingLevel::Off),
                    },
                    cancel,
                )
                .await;
            if let Some(update) = update {
                if let Some(ctx) = update.context {
                    current = ctx;
                }
                if let Some(m) = update.model {
                    config.model = m;
                }
                if let Some(level) = update.thinking_level {
                    config.reasoning = level_to_reasoning(level);
                }
            }

            // 第 4 步：流式请求模型，得到这一轮的 assistant 消息。
            let message = stream_assistant_response(
                &mut current,
                &config,
                cancel,
                emit,
                stream_fn,
                &mut truncated_calls,
            )
            .await;
            let stalled = truncated_calls >= MAX_TRUNCATED_CALLS;
            new_messages.push(AgentMessage::Assistant(message.clone()));

            // 第 5 步：出错或被中止 → 立即结束整个运行（不执行任何工具）。
            if !stalled && matches!(message.stop_reason, StopReason::Error | StopReason::Aborted) {
                let turn = CompletedTurn {
                    message: message.clone(),
                    tool_results: vec![],
                };
                hooks
                    .finish_turn(&turn_ctx(&turn, &current, new_messages), cancel)
                    .await;
                emit(&AgentEvent::TurnEnd {
                    message: AgentMessage::Assistant(message),
                    tool_results: vec![],
                });
                emit(&AgentEvent::AgentEnd {
                    messages: new_messages.clone(),
                });
                return;
            }

            // 第 6 步：执行这条消息里的工具调用。
            let tool_calls: Vec<ToolCall> = message.tool_calls().into_iter().cloned().collect();
            let mut tool_results: Vec<ToolResultMessage> = vec![];
            has_more_tool_calls = false;
            if !tool_calls.is_empty() {
                // stop_reason 为 length 说明输出被 token 上限截断，所有工具调用的参数都可能残缺。
                // 这时一个都不执行，全部报错，让模型重新发出完整的调用。
                let batch = if truncated_calls != 0 {
                    fail_tool_calls_from_truncated_message(&tool_calls, emit, stalled)
                } else {
                    execute_tool_calls(&current, &message, &tool_calls, &config, cancel, emit).await
                };
                tool_results = batch.messages;
                // 只有整批结果都要求 terminate 时才提前停止；否则把结果交回模型继续。
                has_more_tool_calls = !batch.terminate;
                for result in &tool_results {
                    current
                        .messages
                        .push(AgentMessage::ToolResult(result.clone()));
                    new_messages.push(AgentMessage::ToolResult(result.clone()));
                }
            }

            // 第 7 步：turn 结束。finish_turn 可以决定 End（立即结束）或 Continue（保证再请求一次）。
            let turn = CompletedTurn {
                message: message.clone(),
                tool_results: tool_results.clone(),
            };
            let decision = hooks
                .finish_turn(&turn_ctx(&turn, &current, new_messages), cancel)
                .await;
            emit(&AgentEvent::TurnEnd {
                message: AgentMessage::Assistant(message),
                tool_results,
            });
            last_completed = Some(turn);

            if stalled || decision == Some(TurnDecision::End) {
                emit(&AgentEvent::AgentEnd {
                    messages: new_messages.clone(),
                });
                return;
            }

            // 第 8 步：取 steering 消息。有工具结果或 steering 时，下一轮请求自然会发生，
            // 不需要额外的 Continue。
            explicit_continuation = decision == Some(TurnDecision::Continue);
            pending = hooks.get_steering_messages().await;
            if has_more_tool_calls || !pending.is_empty() {
                explicit_continuation = false;
            }
        }

        // 第 9 步：agent 本该停下了。看看有没有 follow-up 消息，有就作为待处理消息再跑一轮。
        let follow_ups = hooks.get_follow_up_messages().await;
        if !follow_ups.is_empty() {
            explicit_continuation = false;
            pending = follow_ups;
            continue;
        }

        // finish_turn 要求继续但没有自然的下一次请求：用当前上下文再请求一次。
        if explicit_continuation {
            explicit_continuation = false;
            continue;
        }

        // 没有更多消息，结束。
        break;
    }

    emit(&AgentEvent::AgentEnd {
        messages: new_messages.clone(),
    });
}

// ===========================================================================
// 工具声明
// ===========================================================================

/// 把工具集的变化声明给模型。
///
/// `context.tools` 是运行时能执行的工具；对话里的 system 消息声明的是模型能调用的工具。
/// 每次请求前，两者的差异变成某条 system 消息上的 `toolsAdded` / `toolsRemoved`：
/// - 待加入的消息里已有 system 消息时，改写它的工具字段（视为意图，替换为真实差异）；
/// - 否则在第一条非 system 待加入消息之前插入一条新的 system 消息。
///
/// 这样重放对话总能得到恰好等于 `context.tools` 的工具集。
pub fn declare_tool_changes(
    context: &AgentContext,
    pending: Vec<AgentMessage>,
) -> Vec<AgentMessage> {
    let system_index = pending
        .iter()
        .rposition(|m| matches!(m, AgentMessage::System(_)));
    let baseline: Vec<AgentMessage> = match system_index {
        Some(i) => pending
            .iter()
            .enumerate()
            .map(|(idx, m)| match (idx == i, m) {
                (true, AgentMessage::System(s)) => {
                    AgentMessage::System(with_tool_changes(s, &ToolStateChanges::default()))
                }
                _ => m.clone(),
            })
            .collect(),
        None => pending.clone(),
    };
    let declared = get_current_tools(
        agent_system_messages(&context.messages).chain(agent_system_messages(&baseline)),
    );
    let executable: Vec<_> = context
        .tools
        .iter()
        .map(|t| to_tool_declaration(&t.to_tool()))
        .collect();
    let changes = tool_state_changes(&declared, &executable);

    if let Some(i) = system_index {
        let AgentMessage::System(original) = &pending[i] else {
            unreachable!()
        };
        // 调用方的 system 消息本来就没声明工具变化，且确实没有变化：原样返回。
        let declares_nothing = original.tools_added.as_ref().is_none_or(|v| v.is_empty())
            && original.tools_removed.as_ref().is_none_or(|v| v.is_empty());
        if changes.is_empty() && declares_nothing {
            return pending;
        }
        let mut out = baseline;
        out[i] = AgentMessage::System(with_tool_changes(original, &changes));
        return out;
    }
    if changes.is_empty() {
        return pending;
    }
    let update = with_tool_changes(
        &SystemMessage {
            timestamp: pi_ai::now_ms(),
            ..Default::default()
        },
        &changes,
    );
    let insert_at = pending
        .iter()
        .position(|m| !matches!(m, AgentMessage::System(_)))
        .unwrap_or(pending.len());
    let mut out = pending;
    out.insert(insert_at, AgentMessage::System(update));
    out
}

/// 复制一条 system 消息，并用 `changes` 替换其工具字段；空列表省略该字段。
fn with_tool_changes(message: &SystemMessage, changes: &ToolStateChanges) -> SystemMessage {
    let mut m = message.clone();
    m.tools_added = (!changes.tools_added.is_empty()).then(|| changes.tools_added.clone());
    m.tools_removed = (!changes.tools_removed.is_empty()).then(|| changes.tools_removed.clone());
    m
}

// ===========================================================================
// 调用模型
// ===========================================================================

const MAX_TRUNCATED_CALLS: u8 = 2;

/// 流式请求一次模型。这里是 `AgentMessage[]` 转成 `Message[]` 的唯一地方。
async fn stream_assistant_response(
    context: &mut AgentContext,
    config: &AgentLoopConfig,
    cancel: &CancellationToken,
    emit: &EventSink,
    stream_fn: &StreamFn,
    truncated_calls: &mut u8,
) -> AssistantMessage {
    let hooks = &config.hooks;

    // (a) 可选的上下文变换（AgentMessage[] → AgentMessage[]），例如裁剪过长的历史。
    let messages = hooks
        .transform_context(context.messages.clone(), cancel)
        .await;
    // 仅观察临时投影，不把扩展的单次变更写回会话上下文。
    let transformed = AgentContext {
        messages,
        tools: context.tools.clone(),
    };
    hooks.observe_request(&PrepareRequestContext {
        context: &transformed,
        model: &config.model,
        thinking_level: config.reasoning.unwrap_or(ThinkingLevel::Off),
    });
    // (b) 转成 LLM 消息（AgentMessage[] → Message[]）：自定义消息在这里转成 user 消息或丢弃。
    let llm_messages = hooks.convert_to_llm(&transformed.messages).await;
    drop(transformed);
    let llm_context = Context {
        messages: llm_messages,
    };

    // (c) 每次请求都重新解析 API key（OAuth token 可能在长时间的工具执行中过期）。
    let api_key = hooks
        .get_api_key(&config.model.provider)
        .await
        .or_else(|| config.stream_options.api_key.clone());
    let mut options = config.stream_options.clone();
    options.api_key = api_key;
    options.reasoning = config.reasoning;
    options.cancel = cancel.clone();

    let requested_level = config.reasoning.unwrap_or(ThinkingLevel::Off);
    // 记录请求的思考级别，无论哪个 provider 回答。
    let finalize = |mut m: AssistantMessage| {
        m.thinking_level = Some(requested_level.as_str().to_string());
        m
    };

    // (d) 发起请求，逐个消费流事件。
    let mut stream = stream_fn(&config.model, &llm_context, &options);
    let mut added_partial = false;

    while let Some(event) = stream.next().await {
        match &event {
            // 流开始：把部分消息放进上下文，之后每个增量都替换它。
            AssistantMessageEvent::Start { partial } => {
                context
                    .messages
                    .push(AgentMessage::Assistant(partial.clone()));
                added_partial = true;
                emit(&AgentEvent::MessageStart {
                    message: AgentMessage::Assistant(partial.clone()),
                });
            }
            // 结束（done / error）：用最终消息替换部分消息，发出 message_end。
            AssistantMessageEvent::Done { .. } | AssistantMessageEvent::Error { .. } => {
                break;
            }
            // 文本 / 思考 / 工具调用的增量：更新部分消息并发出 message_update。
            _ => {
                if added_partial {
                    let partial = event.message().clone();
                    let last = context.messages.len() - 1;
                    context.messages[last] = AgentMessage::Assistant(partial.clone());
                    emit(&AgentEvent::MessageUpdate {
                        message: AgentMessage::Assistant(partial),
                        assistant_message_event: event,
                    });
                }
            }
        }
    }

    // 流没有正常结束（provider 中途消失）：result() 会合成一条错误消息。
    let mut final_message = finalize(stream.result().await);
    // 在 MessageEnd 前统一终态，避免会话层看见 Length 后再次进入压缩重试。
    if final_message.stop_reason == StopReason::Length && !final_message.tool_calls().is_empty() {
        *truncated_calls += 1;
        if *truncated_calls >= MAX_TRUNCATED_CALLS {
            final_message.stop_reason = StopReason::Error;
            final_message.error_message =
                Some("连续两轮工具调用被截断，已停止运行，请缩小单次工具参数。".into());
        }
    } else {
        *truncated_calls = 0;
    }
    if added_partial {
        let last = context.messages.len() - 1;
        context.messages[last] = AgentMessage::Assistant(final_message.clone());
    } else {
        context
            .messages
            .push(AgentMessage::Assistant(final_message.clone()));
        emit(&AgentEvent::MessageStart {
            message: AgentMessage::Assistant(final_message.clone()),
        });
    }
    emit(&AgentEvent::MessageEnd {
        message: AgentMessage::Assistant(final_message.clone()),
    });
    final_message
}

// ===========================================================================
// 执行工具
// ===========================================================================

struct ExecutedBatch {
    messages: Vec<ToolResultMessage>,
    terminate: bool,
}

/// 输出被截断时，所有工具调用都不执行，逐个报错让模型重发。
fn fail_tool_calls_from_truncated_message(
    tool_calls: &[ToolCall],
    emit: &EventSink,
    terminate: bool,
) -> ExecutedBatch {
    let mut messages = vec![];
    for tc in tool_calls {
        emit_tool_start(tc, emit);
        let finalized = AgentToolCallOutcome {
            tool_call: tc.clone(),
            result: error_result(format!(
                "Tool call \"{}\" was not executed: the response hit the output token limit, so its arguments may be truncated. Re-issue the tool call with complete arguments.",
                tc.name
            )),
            is_error: true,
            duration_ms: None,
        };
        emit_tool_end(&finalized, emit);
        let msg = tool_result_message(&finalized);
        emit_tool_result_message(&msg, emit);
        messages.push(msg);
    }
    ExecutedBatch {
        messages,
        terminate,
    }
}

/// 按模式执行一条 assistant 消息里的所有工具调用。只要有一个工具要求顺序执行，整批都顺序执行。
async fn execute_tool_calls(
    context: &AgentContext,
    assistant: &AssistantMessage,
    tool_calls: &[ToolCall],
    config: &AgentLoopConfig,
    cancel: &CancellationToken,
    emit: &EventSink,
) -> ExecutedBatch {
    let has_sequential = tool_calls.iter().any(|tc| {
        context
            .tools
            .iter()
            .find(|t| t.name() == tc.name)
            .and_then(|t| t.execution_mode())
            == Some(ToolExecutionMode::Sequential)
    });
    let hooks = config.hooks.as_ref();
    if config.tool_execution == ToolExecutionMode::Sequential || has_sequential {
        execute_sequential(context, assistant, tool_calls, hooks, cancel, emit).await
    } else {
        execute_parallel(context, assistant, tool_calls, hooks, cancel, emit).await
    }
}

/// 顺序执行：每个调用 准备 → 执行 → 收尾 → 发出结果，再处理下一个。
async fn execute_sequential(
    context: &AgentContext,
    assistant: &AssistantMessage,
    tool_calls: &[ToolCall],
    hooks: &dyn AgentHooks,
    cancel: &CancellationToken,
    emit: &EventSink,
) -> ExecutedBatch {
    let mut finalized_calls = vec![];
    let mut messages = vec![];
    for tc in tool_calls {
        emit_tool_start(tc, emit);
        let finalized =
            match prepare_tool_call(context, assistant, tc, hooks, cancel, &context.tools).await {
                Preparation::Immediate { result, is_error } => AgentToolCallOutcome {
                    tool_call: tc.clone(),
                    result,
                    is_error,
                    duration_ms: None,
                },
                Preparation::Prepared(prepared) => {
                    let executed = execute_prepared(&prepared, cancel, update_sink(tc, emit)).await;
                    finalize_executed(context, assistant, &prepared, executed, hooks, cancel).await
                }
            };
        emit_tool_end(&finalized, emit);
        let msg = tool_result_message(&finalized);
        emit_tool_result_message(&msg, emit);
        finalized_calls.push(finalized);
        messages.push(msg);
    }
    ExecutedBatch {
        messages,
        terminate: should_terminate(&finalized_calls),
    }
}

/// 并行执行：
/// 1. 按顺序逐个「准备」（查找工具、校验参数、before_tool_call），被拦截的立即出结果；
/// 2. 通过准备的调用并发执行，每个执行完立刻发出 tool_execution_end（完成顺序）；
/// 3. 全部完成后，按 assistant 消息里的原始顺序发出 toolResult 消息。
async fn execute_parallel(
    context: &AgentContext,
    assistant: &AssistantMessage,
    tool_calls: &[ToolCall],
    hooks: &dyn AgentHooks,
    cancel: &CancellationToken,
    emit: &EventSink,
) -> ExecutedBatch {
    enum Entry {
        Done(AgentToolCallOutcome),
        Pending(PreparedToolCall),
    }
    let mut entries = vec![];
    for tc in tool_calls {
        emit_tool_start(tc, emit);
        match prepare_tool_call(context, assistant, tc, hooks, cancel, &context.tools).await {
            Preparation::Immediate { result, is_error } => {
                let finalized = AgentToolCallOutcome {
                    tool_call: tc.clone(),
                    result,
                    is_error,
                    duration_ms: None,
                };
                emit_tool_end(&finalized, emit);
                entries.push(Entry::Done(finalized));
            }
            Preparation::Prepared(p) => entries.push(Entry::Pending(p)),
        }
    }

    // 并发执行：join_all 同时推进所有 future，并按输入顺序返回结果。
    let futures = entries.into_iter().map(|entry| async move {
        match entry {
            Entry::Done(f) => f,
            Entry::Pending(prepared) => {
                // 排队期间已被中止：不再执行。
                if cancel.is_cancelled() {
                    let finalized = AgentToolCallOutcome {
                        tool_call: prepared.tool_call.clone(),
                        result: error_result("Operation aborted"),
                        is_error: true,
                        duration_ms: None,
                    };
                    emit_tool_end(&finalized, emit);
                    return finalized;
                }
                let executed =
                    execute_prepared(&prepared, cancel, update_sink(&prepared.tool_call, emit))
                        .await;
                let finalized =
                    finalize_executed(context, assistant, &prepared, executed, hooks, cancel).await;
                emit_tool_end(&finalized, emit);
                finalized
            }
        }
    });
    let ordered: Vec<AgentToolCallOutcome> = join_all(futures).await;

    let mut messages = vec![];
    for finalized in &ordered {
        let msg = tool_result_message(finalized);
        emit_tool_result_message(&msg, emit);
        messages.push(msg);
    }
    ExecutedBatch {
        messages,
        terminate: should_terminate(&ordered),
    }
}

/// 整批结果都要求 terminate 才提前结束。
fn should_terminate(finalized: &[AgentToolCallOutcome]) -> bool {
    !finalized.is_empty() && finalized.iter().all(|f| f.result.terminate)
}

struct PreparedToolCall {
    tool_call: ToolCall,
    tool: ArcTool,
    args: Value,
}

enum Preparation {
    Prepared(PreparedToolCall),
    Immediate {
        result: AgentToolResult,
        is_error: bool,
    },
}

/// 准备一个工具调用：查找工具 → prepare_arguments → JSON Schema 校验（带类型纠正）→ before_tool_call。
/// 任何一步失败都直接产生错误结果，工具不会执行。
async fn prepare_tool_call(
    context: &AgentContext,
    assistant: &AssistantMessage,
    tool_call: &ToolCall,
    hooks: &dyn AgentHooks,
    cancel: &CancellationToken,
    tools: &[ArcTool],
) -> Preparation {
    let aborted = || Preparation::Immediate {
        result: error_result("Operation aborted"),
        is_error: true,
    };
    // 已中止：跳过准备和钩子，但仍然记录一个结果，保证每个调用都有对应的 toolResult。
    if cancel.is_cancelled() {
        return aborted();
    }
    let Some(tool) = tools.iter().find(|t| t.name() == tool_call.name) else {
        let text = hooks
            .missing_tool_error(tool_call)
            .unwrap_or_else(|| format!("Tool {} not found", tool_call.name));
        return Preparation::Immediate {
            result: error_result(text),
            is_error: true,
        };
    };

    // 参数兼容处理 + 校验。校验用的是副本，工具改参数不会影响对话里的原始调用。
    let mut prepared_call = tool_call.clone();
    prepared_call.arguments = tool.prepare_arguments(tool_call.arguments.clone());
    let mut args = match validate_tool_arguments(&tool.to_tool(), &prepared_call) {
        Ok(a) => a,
        Err(e) => {
            return Preparation::Immediate {
                result: error_result(e),
                is_error: true,
            }
        }
    };

    // before_tool_call：权限检查等可以在这里拦截调用。
    let before = hooks
        .before_tool_call(
            &BeforeToolCallContext {
                assistant_message: assistant,
                tool_call,
                args: &args,
                context,
            },
            cancel,
        )
        .await;
    if cancel.is_cancelled() {
        return aborted();
    }
    if let Some(b) = before {
        if b.block {
            let mut result = error_result(
                b.reason
                    .filter(|r| !r.is_empty())
                    .unwrap_or_else(|| "Tool execution was blocked".into()),
            );
            result.terminate = b.terminate;
            return Preparation::Immediate {
                result,
                is_error: true,
            };
        }
        if let Some(patch) = b.args {
            prepared_call.arguments = patch;
            args = match validate_tool_arguments(&tool.to_tool(), &prepared_call) {
                Ok(a) => a,
                Err(e) => {
                    return Preparation::Immediate {
                        result: error_result(e),
                        is_error: true,
                    }
                }
            };
        }
    }
    Preparation::Prepared(PreparedToolCall {
        tool_call: tool_call.clone(),
        tool: tool.clone(),
        args,
    })
}

struct Executed {
    result: AgentToolResult,
    is_error: bool,
    duration_ms: u64,
}

/// 真正执行工具。工具返回 Err 时转成错误结果；执行结束后的进度回调会被忽略。
async fn execute_prepared(
    prepared: &PreparedToolCall,
    cancel: &CancellationToken,
    on_update: ToolUpdateFn,
) -> Executed {
    let accepting = Arc::new(tokio::sync::RwLock::new(true));
    let gate = accepting.clone();
    let scoped_update: ToolUpdateFn = Arc::new(move |partial| {
        // 写者排队后 try_read 立即拒绝新更新。回调同步执行，结束方异步等待在途回调。
        if let Ok(open) = gate.try_read() {
            if *open {
                on_update(partial);
            }
        }
    });
    let started = Instant::now();
    let outcome = prepared
        .tool
        .execute(
            &prepared.tool_call.id,
            prepared.args.clone(),
            cancel.clone(),
            scoped_update,
        )
        .await;
    let duration_ms = started.elapsed().as_millis() as u64;
    *accepting.write().await = false;
    match outcome {
        Ok(result) => {
            let is_error = result.is_error;
            Executed {
                result,
                is_error,
                duration_ms,
            }
        }
        Err(e) => Executed {
            result: error_result(e.to_string()),
            is_error: true,
            duration_ms,
        },
    }
}

/// 执行后的收尾：after_tool_call 可以逐字段覆盖结果（content、details、isError、terminate）。
async fn finalize_executed(
    context: &AgentContext,
    assistant: &AssistantMessage,
    prepared: &PreparedToolCall,
    executed: Executed,
    hooks: &dyn AgentHooks,
    cancel: &CancellationToken,
) -> AgentToolCallOutcome {
    let mut result = executed.result;
    let mut is_error = executed.is_error;
    let after = hooks
        .after_tool_call(
            &AfterToolCallContext {
                assistant_message: assistant,
                tool_call: &prepared.tool_call,
                args: &prepared.args,
                result: &result,
                is_error,
                context,
            },
            cancel,
        )
        .await;
    match after {
        Ok(Some(o)) => {
            if let Some(c) = o.content {
                result.content = c;
            }
            if let Some(d) = o.details {
                result.details = d;
            }
            if let Some(t) = o.terminate {
                result.terminate = t;
            }
            if let Some(e) = o.is_error {
                is_error = e;
            }
        }
        Ok(None) => {}
        Err(e) => {
            result = error_result(e.to_string());
            is_error = true;
        }
    }
    AgentToolCallOutcome {
        tool_call: prepared.tool_call.clone(),
        result,
        is_error,
        duration_ms: Some(executed.duration_ms),
    }
}

/// Options for [`run_tool_call`].
pub struct RunToolCallOptions<'a> {
    pub tools: &'a [ArcTool],
    pub assistant_message: &'a AssistantMessage,
    pub context: &'a AgentContext,
    pub hooks: &'a dyn AgentHooks,
    pub cancel: CancellationToken,
    pub on_update: Option<ToolUpdateFn>,
}

/// 让工具调用别的工具时也走同一套步骤（准备、校验、before、执行、after），
/// 这样权限检查等钩子对嵌套调用同样生效。不发事件，不加消息，从不返回 Err。
pub async fn run_tool_call(
    tool_call: &ToolCall,
    options: RunToolCallOptions<'_>,
) -> AgentToolCallOutcome {
    let prep = prepare_tool_call(
        options.context,
        options.assistant_message,
        tool_call,
        options.hooks,
        &options.cancel,
        options.tools,
    )
    .await;
    match prep {
        Preparation::Immediate { result, is_error } => AgentToolCallOutcome {
            tool_call: tool_call.clone(),
            result,
            is_error,
            duration_ms: None,
        },
        Preparation::Prepared(prepared) => {
            let on_update = options.on_update.unwrap_or_else(|| Arc::new(|_| {}));
            let executed = execute_prepared(&prepared, &options.cancel, on_update).await;
            finalize_executed(
                options.context,
                options.assistant_message,
                &prepared,
                executed,
                options.hooks,
                &options.cancel,
            )
            .await
        }
    }
}

// ===========================================================================
// 小工具函数
// ===========================================================================

fn error_result(text: impl Into<String>) -> AgentToolResult {
    AgentToolResult {
        content: vec![Content::text(text)],
        details: Value::Object(Default::default()),
        is_error: true,
        terminate: false,
    }
}

fn update_sink(tc: &ToolCall, emit: &EventSink) -> ToolUpdateFn {
    let emit = emit.clone();
    let id = tc.id.clone();
    let name = tc.name.clone();
    let args = tc.arguments.clone();
    Arc::new(move |partial| {
        emit(&AgentEvent::ToolExecutionUpdate {
            tool_call_id: id.clone(),
            tool_name: name.clone(),
            args: args.clone(),
            partial_result: partial,
        })
    })
}

fn emit_tool_start(tc: &ToolCall, emit: &EventSink) {
    emit(&AgentEvent::ToolExecutionStart {
        tool_call_id: tc.id.clone(),
        tool_name: tc.name.clone(),
        args: tc.arguments.clone(),
    });
}

fn emit_tool_end(f: &AgentToolCallOutcome, emit: &EventSink) {
    emit(&AgentEvent::ToolExecutionEnd {
        tool_call_id: f.tool_call.id.clone(),
        tool_name: f.tool_call.name.clone(),
        result: f.result.clone(),
        is_error: f.is_error,
        duration_ms: f.duration_ms,
    });
}

fn tool_result_message(f: &AgentToolCallOutcome) -> ToolResultMessage {
    ToolResultMessage {
        tool_call_id: f.tool_call.id.clone(),
        tool_name: f.tool_call.name.clone(),
        content: f.result.content.clone(),
        details: Some(f.result.details.clone()),
        is_error: f.is_error,
        timestamp: pi_ai::now_ms(),
        duration_ms: f.duration_ms,
    }
}

fn emit_tool_result_message(msg: &ToolResultMessage, emit: &EventSink) {
    emit(&AgentEvent::MessageStart {
        message: AgentMessage::ToolResult(msg.clone()),
    });
    emit(&AgentEvent::MessageEnd {
        message: AgentMessage::ToolResult(msg.clone()),
    });
}
