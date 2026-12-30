//! Streaming protocol shared by every provider.
//!
//! A provider returns an [`AssistantStream`]. Each event carries a snapshot of the
//! partial assistant message, exactly like the TypeScript `AssistantMessageEvent`.
//! Providers build streams with [`StreamWriter`], which keeps the partial message and
//! emits correctly-shaped events.
//!
//! Contract: providers never panic or return `Err`; failures are reported as an
//! `Error` event whose message has `stop_reason` `Error` or `Aborted`.

mod budget;
use crate::json_parse::parse_partial_json;
use crate::types::*;
use crate::{CancellationToken, StreamOptions};
pub(crate) use budget::json_bytes;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::mpsc;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AssistantMessageEvent {
    Start {
        partial: AssistantMessage,
    },
    TextStart {
        #[serde(rename = "contentIndex")]
        content_index: usize,
        partial: AssistantMessage,
    },
    TextDelta {
        #[serde(rename = "contentIndex")]
        content_index: usize,
        delta: String,
        partial: AssistantMessage,
    },
    TextEnd {
        #[serde(rename = "contentIndex")]
        content_index: usize,
        content: String,
        partial: AssistantMessage,
    },
    ThinkingStart {
        #[serde(rename = "contentIndex")]
        content_index: usize,
        partial: AssistantMessage,
    },
    ThinkingDelta {
        #[serde(rename = "contentIndex")]
        content_index: usize,
        delta: String,
        partial: AssistantMessage,
    },
    ThinkingEnd {
        #[serde(rename = "contentIndex")]
        content_index: usize,
        content: String,
        partial: AssistantMessage,
    },
    #[serde(rename = "toolcall_start")]
    ToolcallStart {
        #[serde(rename = "contentIndex")]
        content_index: usize,
        partial: AssistantMessage,
    },
    #[serde(rename = "toolcall_delta")]
    ToolcallDelta {
        #[serde(rename = "contentIndex")]
        content_index: usize,
        delta: String,
        partial: AssistantMessage,
    },
    #[serde(rename = "toolcall_end")]
    ToolcallEnd {
        #[serde(rename = "contentIndex")]
        content_index: usize,
        #[serde(rename = "toolCall")]
        tool_call: ToolCall,
        partial: AssistantMessage,
    },
    Done {
        reason: StopReason,
        message: AssistantMessage,
    },
    Error {
        reason: StopReason,
        error: AssistantMessage,
    },
}

impl AssistantMessageEvent {
    pub fn type_name(&self) -> &'static str {
        match self {
            AssistantMessageEvent::Start { .. } => "start",
            AssistantMessageEvent::TextStart { .. } => "text_start",
            AssistantMessageEvent::TextDelta { .. } => "text_delta",
            AssistantMessageEvent::TextEnd { .. } => "text_end",
            AssistantMessageEvent::ThinkingStart { .. } => "thinking_start",
            AssistantMessageEvent::ThinkingDelta { .. } => "thinking_delta",
            AssistantMessageEvent::ThinkingEnd { .. } => "thinking_end",
            AssistantMessageEvent::ToolcallStart { .. } => "toolcall_start",
            AssistantMessageEvent::ToolcallDelta { .. } => "toolcall_delta",
            AssistantMessageEvent::ToolcallEnd { .. } => "toolcall_end",
            AssistantMessageEvent::Done { .. } => "done",
            AssistantMessageEvent::Error { .. } => "error",
        }
    }
    /// The partial (or final) message carried by the event.
    pub fn message(&self) -> &AssistantMessage {
        match self {
            AssistantMessageEvent::Start { partial }
            | AssistantMessageEvent::TextStart { partial, .. }
            | AssistantMessageEvent::TextDelta { partial, .. }
            | AssistantMessageEvent::TextEnd { partial, .. }
            | AssistantMessageEvent::ThinkingStart { partial, .. }
            | AssistantMessageEvent::ThinkingDelta { partial, .. }
            | AssistantMessageEvent::ThinkingEnd { partial, .. }
            | AssistantMessageEvent::ToolcallStart { partial, .. }
            | AssistantMessageEvent::ToolcallDelta { partial, .. }
            | AssistantMessageEvent::ToolcallEnd { partial, .. } => partial,
            AssistantMessageEvent::Done { message, .. } => message,
            AssistantMessageEvent::Error { error, .. } => error,
        }
    }
    pub fn is_terminal(&self) -> bool {
        matches!(
            self,
            AssistantMessageEvent::Done { .. } | AssistantMessageEvent::Error { .. }
        )
    }
    /// JSON of the event without the bulky `partial` snapshot (used by JSON/RPC modes).
    pub fn to_delta_json(&self) -> Value {
        let mut v = serde_json::to_value(self).unwrap_or(Value::Null);
        if let Value::Object(map) = &mut v {
            map.remove("partial");
        }
        v
    }
}

// 同步写端不能等待消费者；保留一个终止槽，超预算明确失败而不丢中间事件。
const MAX_EVENTS: usize = 1024;
const MAX_QUEUE_BYTES: usize = 32 * 1024 * 1024;
const MAX_MESSAGE_BYTES: usize = 16 * 1024 * 1024;
type Queued = (
    AssistantMessageEvent,
    Option<tokio::sync::OwnedSemaphorePermit>,
);

struct CountBytes(usize);
impl std::io::Write for CountBytes {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        self.0 = self.0.saturating_add(b.len());
        Ok(b.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Receiving end of a provider stream.
pub struct AssistantStream {
    _stop: tokio_util::sync::DropGuard,
    rx: mpsc::Receiver<Queued>,
    fragment: String,
    final_message: Option<AssistantMessage>,
}

impl AssistantStream {
    // 网络驱动原有的取消分支同时响应调用者、写端超限和消费端消失。
    // 每个流独占子令牌，绝不取消同一次运行中的其他请求。
    pub(crate) fn channel_for(
        model: &Model,
        options: &StreamOptions,
    ) -> (StreamWriter, Self, StreamOptions) {
        let mut local = options.clone();
        local.cancel = options.cancel.child_token();
        let (writer, stream) = Self::with_stop(model, local.cancel.clone());
        (writer, stream, local)
    }

    /// Create a connected writer/stream pair.
    pub fn channel(model: &Model) -> (StreamWriter, AssistantStream) {
        Self::with_stop(model, CancellationToken::new())
    }

    fn with_stop(model: &Model, stop: CancellationToken) -> (StreamWriter, Self) {
        let (tx, rx) = mpsc::channel(MAX_EVENTS + 1);
        (
            StreamWriter::new(tx, model, stop.clone()),
            AssistantStream {
                _stop: stop.drop_guard(),
                rx,
                fragment: String::new(),
                final_message: None,
            },
        )
    }

    /// Next event, or `None` after the terminal event / when the writer is dropped.
    pub async fn next(&mut self) -> Option<AssistantMessageEvent> {
        if self.final_message.is_some() {
            return None;
        }
        let (mut ev, _permit) = self.rx.recv().await?;
        // 仅在出队时还原当前块的前缀，外部事件顺序和快照格式不变。
        match &mut ev {
            AssistantMessageEvent::TextDelta {
                content_index,
                delta,
                partial,
            } => {
                self.fragment.push_str(delta);
                if let Some(Content::Text(t)) = partial.content.get_mut(*content_index) {
                    t.text.clone_from(&self.fragment);
                }
            }
            AssistantMessageEvent::ThinkingDelta {
                content_index,
                delta,
                partial,
            } => {
                self.fragment.push_str(delta);
                if let Some(Content::Thinking(t)) = partial.content.get_mut(*content_index) {
                    t.thinking.clone_from(&self.fragment);
                }
            }
            _ => self.fragment.clear(),
        }
        if ev.is_terminal() {
            self.final_message = Some(ev.message().clone());
        }
        Some(ev)
    }

    /// Drain the stream and return the final message.
    pub async fn result(mut self) -> AssistantMessage {
        let mut last = None;
        while let Some(ev) = self.next().await {
            last = Some(ev);
        }
        if let Some(m) = self.final_message.take() {
            return m;
        }
        // The writer vanished without a terminal event: report an error.
        let mut m = last.map(|ev| ev.message().clone()).unwrap_or_default();
        m.stop_reason = StopReason::Error;
        m.error_message = Some("Stream ended without a final message".into());
        m
    }

    /// A stream that immediately fails with `message`.
    pub fn error(model: &Model, message: impl Into<String>) -> AssistantStream {
        let (mut w, s) = AssistantStream::channel(model);
        w.error(message.into());
        s
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Block {
    Text,
    Thinking,
    ToolCall,
}

/// Provider side of a stream. Maintains the partial message and sends events.
pub struct StreamWriter {
    stop: CancellationToken,
    tx: mpsc::Sender<Queued>,
    budget: std::sync::Arc<tokio::sync::Semaphore>,
    message_bytes: usize,
    pub partial: AssistantMessage,
    started: bool,
    finished: bool,
    /// Kind of the currently open block, and its index in `partial.content`.
    open: Option<(Block, usize)>,
    /// Raw JSON text accumulated for the open tool call.
    tool_json: String,
    started_at: std::time::Instant,
}

impl StreamWriter {
    fn new(tx: mpsc::Sender<Queued>, model: &Model, stop: CancellationToken) -> Self {
        StreamWriter {
            stop,
            tx,
            budget: std::sync::Arc::new(tokio::sync::Semaphore::new(MAX_QUEUE_BYTES)),
            message_bytes: 0,
            partial: AssistantMessage::empty(model),
            started: false,
            finished: false,
            open: None,
            tool_json: String::new(),
            started_at: std::time::Instant::now(),
        }
    }

    fn send(&mut self, ev: AssistantMessageEvent) {
        if ev.is_terminal() {
            let _ = self.tx.try_send((ev, None));
            self.stop.cancel();
            return;
        }
        if self.finished {
            return;
        }
        let mut bytes = CountBytes(0);
        let _ = serde_json::to_writer(&mut bytes, &ev);
        let permit = u32::try_from(bytes.0)
            .ok()
            .and_then(|n| self.budget.clone().try_acquire_many_owned(n).ok());
        if permit.is_none() || self.tx.capacity() <= 1 {
            self.error("模型事件队列超出预算，消费者读取过慢".into());
            return;
        }
        if self.tx.try_send((ev, permit)).is_err() {
            self.finished = true;
            self.stop.cancel();
        }
    }

    pub(crate) fn accept(&mut self, bytes: usize) -> bool {
        if self.finished {
            return false;
        }
        self.message_bytes = self.message_bytes.saturating_add(bytes);
        if self.message_bytes > MAX_MESSAGE_BYTES {
            self.error("模型消息超过 16 MiB".into());
            return false;
        }
        true
    }

    fn delta_snapshot(&mut self, idx: usize) -> AssistantMessage {
        let slot = |c: &mut Content| match c {
            Content::Text(t) => std::mem::take(&mut t.text),
            Content::Thinking(t) => std::mem::take(&mut t.thinking),
            _ => String::new(),
        };
        let prefix = slot(&mut self.partial.content[idx]);
        let snapshot = self.partial.clone();
        match &mut self.partial.content[idx] {
            Content::Text(t) => t.text = prefix,
            Content::Thinking(t) => t.thinking = prefix,
            _ => {}
        }
        snapshot
    }

    pub fn is_finished(&self) -> bool {
        self.finished
    }

    /// Emit `start` once.
    pub fn start(&mut self) {
        if !self.started {
            self.started = true;
            self.send(AssistantMessageEvent::Start {
                partial: self.partial.clone(),
            });
        }
    }

    /// 显示块可能早于参数流结束。最终状态只由该槽的完整原文决定，不能沿用预览。
    pub(crate) fn finalize_tool_slot(&mut self, index: usize, raw: &str, allow_empty_object: bool) {
        if self.finished {
            return;
        }
        let Some(Content::ToolCall(tc)) = self.partial.content.get_mut(index) else {
            return;
        };
        let raw = if allow_empty_object && raw.trim().is_empty() {
            "{}"
        } else {
            raw
        };
        (tc.arguments, tc.arguments_error) = match serde_json::from_str::<Value>(raw) {
            Ok(v @ Value::Object(_)) => (v, None),
            Ok(_) => (
                empty_object(),
                Some("Tool arguments are not a JSON object".into()),
            ),
            Err(e) => (
                empty_object(),
                Some(format!("Invalid JSON in tool arguments: {e}")),
            ),
        };
    }

    /// Close whatever block is open.
    pub fn end_block(&mut self) {
        let Some((kind, idx)) = self.open.take() else {
            return;
        };
        match kind {
            Block::Text => {
                let content = match &self.partial.content[idx] {
                    Content::Text(t) => t.text.clone(),
                    _ => String::new(),
                };
                self.send(AssistantMessageEvent::TextEnd {
                    content_index: idx,
                    content,
                    partial: self.partial.clone(),
                });
            }
            Block::Thinking => {
                let content = match &self.partial.content[idx] {
                    Content::Thinking(t) => t.thinking.clone(),
                    _ => String::new(),
                };
                self.send(AssistantMessageEvent::ThinkingEnd {
                    content_index: idx,
                    content,
                    partial: self.partial.clone(),
                });
            }
            Block::ToolCall => {
                let json = std::mem::take(&mut self.tool_json);
                // 部分协议直接写入已解析的对象或上游错误，不应以空缓冲覆盖。
                if !json.trim().is_empty()
                    && matches!(
                        &self.partial.content[idx], Content::ToolCall(tc) if tc.arguments_error.is_none()
                    )
                {
                    self.finalize_tool_slot(idx, &json, false);
                }
                let tool_call = match &self.partial.content[idx] {
                    Content::ToolCall(tc) => tc.clone(),
                    _ => unreachable!(),
                };
                self.send(AssistantMessageEvent::ToolcallEnd {
                    content_index: idx,
                    tool_call,
                    partial: self.partial.clone(),
                });
            }
        }
    }

    fn open_block(&mut self, kind: Block, content: Content) -> usize {
        self.start();
        self.end_block();
        self.partial.content.push(content);
        let idx = self.partial.content.len() - 1;
        self.open = Some((kind, idx));
        idx
    }

    pub fn text_start(&mut self) {
        if !self.accept(1) {
            return;
        }
        let idx = self.open_block(Block::Text, Content::text(""));
        self.send(AssistantMessageEvent::TextStart {
            content_index: idx,
            partial: self.partial.clone(),
        });
    }

    /// Append text, opening a text block if needed.
    pub fn text_delta(&mut self, delta: &str) {
        if delta.is_empty() || !self.accept(delta.len()) {
            return;
        }
        if !matches!(self.open, Some((Block::Text, _))) {
            self.text_start();
        }
        let Some((Block::Text, idx)) = self.open else {
            return;
        };
        if let Content::Text(t) = &mut self.partial.content[idx] {
            t.text.push_str(delta);
        }
        let partial = self.delta_snapshot(idx);
        self.send(AssistantMessageEvent::TextDelta {
            content_index: idx,
            delta: delta.to_string(),
            partial,
        });
    }

    pub fn set_text_signature(&mut self, sig: String) {
        if let Some((Block::Text, idx)) = self.open {
            self.signature_at(idx, sig.len(), || sig);
        }
    }

    pub fn thinking_start(&mut self) {
        if !self.accept(1) {
            return;
        }
        let idx = self.open_block(
            Block::Thinking,
            Content::Thinking(ThinkingContent {
                thinking: String::new(),
                thinking_signature: None,
                redacted: None,
            }),
        );
        self.send(AssistantMessageEvent::ThinkingStart {
            content_index: idx,
            partial: self.partial.clone(),
        });
    }

    pub fn thinking_delta(&mut self, delta: &str) {
        if !self.accept(delta.len()) {
            return;
        }
        if !matches!(self.open, Some((Block::Thinking, _))) {
            self.thinking_start();
        }
        if delta.is_empty() {
            return;
        }
        let Some((Block::Thinking, idx)) = self.open else {
            return;
        };
        if let Content::Thinking(t) = &mut self.partial.content[idx] {
            t.thinking.push_str(delta);
        }
        let partial = self.delta_snapshot(idx);
        self.send(AssistantMessageEvent::ThinkingDelta {
            content_index: idx,
            delta: delta.to_string(),
            partial,
        });
    }

    /// Set the signature of the open thinking block (or the last thinking block).
    pub fn set_thinking_signature(&mut self, sig: String, redacted: bool) {
        let idx = match self.open {
            Some((Block::Thinking, idx)) => Some(idx),
            _ => self
                .partial
                .content
                .iter()
                .rposition(|c| matches!(c, Content::Thinking(_))),
        };
        if let Some(idx) = idx {
            self.signature_at(idx, sig.len(), || sig);
            if !self.finished && redacted {
                if let Content::Thinking(t) = &mut self.partial.content[idx] {
                    t.redacted = Some(true);
                }
            }
        }
    }

    pub fn toolcall_start(&mut self, id: &str, name: &str) {
        if !self.accept(1 + id.len() + name.len()) {
            return;
        }
        let idx = self.open_block(
            Block::ToolCall,
            Content::ToolCall(ToolCall {
                id: id.to_string(),
                name: name.to_string(),
                arguments: empty_object(),
                thought_signature: None,
                namespace: None,
                arguments_error: None,
            }),
        );
        self.tool_json.clear();
        self.send(AssistantMessageEvent::ToolcallStart {
            content_index: idx,
            partial: self.partial.clone(),
        });
    }

    pub fn open_index(&self) -> Option<usize> {
        self.open.map(|(_, idx)| idx)
    }

    pub fn set_toolcall_json(&mut self, json: &str) {
        if self.has_open_toolcall() && self.accept(json.len().saturating_sub(self.tool_json.len()))
        {
            self.tool_json = json.to_owned();
            if let Some(args) = parse_partial_json(json) {
                self.with_open_toolcall(|tc| tc.arguments = args);
            }
        }
    }

    /// Append raw JSON for the open tool call; arguments are re-parsed best-effort.
    pub fn toolcall_delta(&mut self, delta: &str) {
        let Some((Block::ToolCall, idx)) = self.open else {
            return;
        };
        if !self.accept(delta.len()) {
            return;
        }
        self.tool_json.push_str(delta);
        if let Content::ToolCall(tc) = &mut self.partial.content[idx] {
            if let Some(v @ Value::Object(_)) = parse_partial_json(&self.tool_json) {
                tc.arguments = v;
            }
        }
        self.send(AssistantMessageEvent::ToolcallDelta {
            content_index: idx,
            delta: delta.to_string(),
            partial: self.partial.clone(),
        });
    }

    /// Mutate the open tool call (e.g. to set a thought signature or a late id/name).
    pub fn with_open_toolcall(&mut self, f: impl FnOnce(&mut ToolCall)) {
        if let Some((Block::ToolCall, idx)) = self.open {
            if let Content::ToolCall(tc) = &mut self.partial.content[idx] {
                f(tc);
            }
        }
    }

    /// Emit a complete tool call in one go (for APIs that deliver whole calls).
    pub fn toolcall_complete(
        &mut self,
        id: &str,
        name: &str,
        arguments: Value,
        thought_signature: Option<String>,
    ) {
        self.toolcall_start(id, name);
        let json = serde_json::to_string(&arguments).unwrap_or_else(|_| "{}".into());
        if let (Some(index), Some(sig)) = (self.open_index(), thought_signature) {
            self.signature_at(index, sig.len(), || sig);
        }
        self.toolcall_delta(&json);
        self.end_block();
    }

    pub fn has_open_toolcall(&self) -> bool {
        matches!(self.open, Some((Block::ToolCall, _)))
    }

    /// Finish successfully. `reason` should be Stop / Length / ToolUse.
    pub fn done(&mut self, reason: StopReason) {
        if self.finished {
            return;
        }
        self.start();
        self.end_block();
        if self.finished {
            return;
        }
        let mut reason = reason;
        // A response that contains tool calls but reported "stop" is a tool-use stop.
        if reason == StopReason::Stop
            && self
                .partial
                .content
                .iter()
                .any(|c| matches!(c, Content::ToolCall(_)))
        {
            reason = StopReason::ToolUse;
        }
        self.partial.stop_reason = reason;
        self.partial.duration_ms = Some(self.started_at.elapsed().as_millis() as u64);
        self.finished = true;
        self.send(AssistantMessageEvent::Done {
            reason,
            message: self.partial.clone(),
        });
    }

    /// Finish with an error.
    pub fn error(&mut self, message: String) {
        self.fail(StopReason::Error, message);
    }

    /// Finish as aborted.
    pub fn aborted(&mut self) {
        self.fail(StopReason::Aborted, "Request was aborted".into());
    }

    fn fail(&mut self, reason: StopReason, message: String) {
        if self.finished {
            return;
        }
        self.end_block_quiet();
        self.partial.stop_reason = reason;
        self.partial.error_message = Some(message);
        self.partial.duration_ms = Some(self.started_at.elapsed().as_millis() as u64);
        self.finished = true;
        self.send(AssistantMessageEvent::Error {
            reason,
            error: self.partial.clone(),
        });
    }

    /// Close an open block without emitting its end event (used on failure).
    fn end_block_quiet(&mut self) {
        self.open = None;
        self.tool_json.clear();
    }
}

impl Drop for StreamWriter {
    fn drop(&mut self) {
        if !self.finished {
            self.error("Provider stream ended unexpectedly".into());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    impl StreamWriter {
        pub(crate) fn test_remaining(&mut self, bytes: usize) {
            self.message_bytes = MAX_MESSAGE_BYTES - bytes;
        }
    }

    #[test]
    fn batch_31_signatures_share_message_budget() {
        let model = Model::new("m", "faux", "faux", "");
        for thinking in [false, true] {
            let (mut w, _stream) = AssistantStream::channel(&model);
            if thinking {
                w.thinking_start();
            } else {
                w.text_start();
            }
            w.test_remaining(4);
            for sig in ["1234", "1234", "12345"] {
                if thinking {
                    w.set_thinking_signature(sig.into(), false);
                } else {
                    w.set_text_signature(sig.into());
                }
                assert_eq!(w.is_finished(), sig.len() > 4);
            }
            assert_eq!(w.partial.stop_reason, StopReason::Error);
        }
    }

    #[tokio::test]
    async fn slow_consumer_receives_one_terminal_error() {
        let model = Model::new("m", "faux", "faux", "");
        let (mut writer, mut stream) = AssistantStream::channel(&model);
        for _ in 0..2048 {
            writer.text_delta("x");
        }
        writer.done(StopReason::Stop);
        let mut terminal = 0;
        while let Some(ev) = stream.next().await {
            if ev.is_terminal() {
                terminal += 1;
                assert_eq!(ev.message().stop_reason, StopReason::Error);
            }
        }
        assert_eq!(terminal, 1);
    }

    #[tokio::test]
    async fn writer_produces_ordered_events() {
        let model = Model::new("m", "faux", "faux", "");
        let (mut w, mut s) = AssistantStream::channel(&model);
        w.text_delta("Hel");
        w.text_delta("lo");
        w.toolcall_start("c1", "read");
        w.toolcall_delta("{\"path\":");
        w.toolcall_delta("\"a.txt\"}");
        w.done(StopReason::Stop);
        drop(w);
        let mut types = vec![];
        while let Some(ev) = s.next().await {
            if ev.type_name() == "text_delta" {
                assert_eq!(
                    ev.message().text(),
                    if types.len() == 2 { "Hel" } else { "Hello" }
                );
            }
            types.push(ev.type_name());
        }
        assert_eq!(
            types,
            vec![
                "start",
                "text_start",
                "text_delta",
                "text_delta",
                "text_end",
                "toolcall_start",
                "toolcall_delta",
                "toolcall_delta",
                "toolcall_end",
                "done"
            ]
        );
        let msg = s.final_message.unwrap();
        assert_eq!(msg.stop_reason, StopReason::ToolUse);
        assert_eq!(msg.text(), "Hello");
        assert_eq!(msg.tool_calls()[0].arguments["path"], "a.txt");
    }

    #[tokio::test]
    async fn dropped_writer_yields_error() {
        let model = Model::new("m", "faux", "faux", "");
        let (mut w, s) = AssistantStream::channel(&model);
        w.text_delta("x");
        drop(w);
        let m = s.result().await;
        assert_eq!(m.stop_reason, StopReason::Error);
    }

    #[test]
    fn delta_json_drops_partial() {
        let model = Model::new("m", "faux", "faux", "");
        let ev = AssistantMessageEvent::TextDelta {
            content_index: 0,
            delta: "x".into(),
            partial: AssistantMessage::empty(&model),
        };
        let v = ev.to_delta_json();
        assert_eq!(v["type"], "text_delta");
        assert_eq!(v["contentIndex"], 0);
        assert!(v.get("partial").is_none());
    }
}
