//! `faux` provider: a scriptable fake model for tests and offline runs.
//!
//! Responses are taken from a queue (FIFO). Each response is a list of blocks
//! streamed in small chunks. When the queue is empty, the provider echoes the last
//! user message. A script can also be loaded from the `PI_FAUX_SCRIPT` environment
//! variable (path to a JSON file: an array of responses) so the `pi` binary can be
//! driven end-to-end without network access.

use crate::provider::{ApiProvider, StreamOptions};
use crate::stream::AssistantStream;
use crate::types::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

pub const FAUX_API: &str = "faux";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "camelCase")]
pub enum FauxBlock {
    Text {
        text: String,
    },
    Thinking {
        thinking: String,
    },
    ToolCall {
        #[serde(default)]
        id: Option<String>,
        name: String,
        #[serde(default = "empty_object")]
        arguments: Value,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct FauxResponse {
    #[serde(default)]
    pub blocks: Vec<FauxBlock>,
    /// "stop" | "length" | "toolUse" | "error" | "aborted"
    #[serde(default)]
    pub stop_reason: Option<StopReason>,
    #[serde(default)]
    pub error_message: Option<String>,
    #[serde(default)]
    pub usage: Option<Usage>,
    /// Delay between chunks in milliseconds (default 0).
    #[serde(default)]
    pub chunk_delay_ms: Option<u64>,
}

impl FauxResponse {
    pub fn text(t: &str) -> Self {
        FauxResponse {
            blocks: vec![FauxBlock::Text { text: t.into() }],
            ..Default::default()
        }
    }
    pub fn tool_call(name: &str, arguments: Value) -> Self {
        FauxResponse {
            blocks: vec![FauxBlock::ToolCall {
                id: None,
                name: name.into(),
                arguments,
            }],
            ..Default::default()
        }
    }
    pub fn error(message: &str) -> Self {
        FauxResponse {
            stop_reason: Some(StopReason::Error),
            error_message: Some(message.into()),
            ..Default::default()
        }
    }
    pub fn with_block(mut self, b: FauxBlock) -> Self {
        self.blocks.push(b);
        self
    }
}

type Responder = Arc<dyn Fn(&Context) -> FauxResponse + Send + Sync>;

/// The faux provider. Clone shares the same queue.
#[derive(Clone, Default)]
pub struct FauxProvider {
    queue: Arc<Mutex<VecDeque<FauxResponse>>>,
    responder: Arc<Mutex<Option<Responder>>>,
    /// Every context the provider was called with.
    pub requests: Arc<Mutex<Vec<Context>>>,
    loaded_env: Arc<Mutex<bool>>,
}

impl FauxProvider {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn push(&self, r: FauxResponse) {
        self.queue.lock().unwrap().push_back(r);
    }
    pub fn push_all(&self, rs: impl IntoIterator<Item = FauxResponse>) {
        self.queue.lock().unwrap().extend(rs);
    }
    pub fn set_responder(&self, f: impl Fn(&Context) -> FauxResponse + Send + Sync + 'static) {
        *self.responder.lock().unwrap() = Some(Arc::new(f));
    }
    pub fn pending(&self) -> usize {
        self.queue.lock().unwrap().len()
    }
    /// A model handled by this provider.
    pub fn model() -> Model {
        let mut m = Model::new("faux-1", FAUX_API, "faux", "http://localhost:0");
        m.name = "Faux Model".into();
        m.reasoning = true;
        m.input = vec!["text".into(), "image".into()];
        m
    }

    fn load_env_script(&self) {
        let mut loaded = self.loaded_env.lock().unwrap();
        if *loaded {
            return;
        }
        *loaded = true;
        if let Ok(path) = std::env::var("PI_FAUX_SCRIPT") {
            if let Ok(text) = std::fs::read_to_string(&path) {
                if let Ok(rs) = serde_json::from_str::<Vec<FauxResponse>>(&text) {
                    self.push_all(rs);
                }
            }
        }
    }

    fn next_response(&self, ctx: &Context) -> FauxResponse {
        self.load_env_script();
        if let Some(r) = self.queue.lock().unwrap().pop_front() {
            return r;
        }
        if let Some(f) = self.responder.lock().unwrap().clone() {
            return f(ctx);
        }
        // Default: echo the last user message.
        let last = ctx.messages.iter().rev().find_map(|m| match m {
            Message::User(u) => Some(u.content.text()),
            _ => None,
        });
        FauxResponse::text(&format!("faux: {}", last.unwrap_or_default()))
    }
}

fn chunks(s: &str, size: usize) -> Vec<String> {
    let chars: Vec<char> = s.chars().collect();
    chars
        .chunks(size.max(1))
        .map(|c| c.iter().collect())
        .collect()
}

/// Rough token estimate used for faux usage numbers (chars / 4).
fn estimate(ctx: &Context) -> u64 {
    let s = serde_json::to_string(&ctx.messages).unwrap_or_default();
    (s.len() / 4) as u64
}

impl ApiProvider for FauxProvider {
    fn api(&self) -> &str {
        FAUX_API
    }

    fn stream(&self, model: &Model, context: &Context, options: &StreamOptions) -> AssistantStream {
        self.requests.lock().unwrap().push(context.clone());
        let response = self.next_response(context);
        let (mut w, stream, options) = AssistantStream::channel_for(model, options);
        let cancel = options.cancel.clone();
        let input_tokens = estimate(context);
        tokio::spawn(async move {
            let delay = response.chunk_delay_ms.unwrap_or(0);
            let pause = || async {
                if delay > 0 {
                    tokio::select! {
                        _=cancel.cancelled()=>{},
                        _=tokio::time::sleep(std::time::Duration::from_millis(delay))=>{},
                    }
                } else {
                    tokio::task::yield_now().await;
                }
            };
            w.start();
            let mut output_chars = 0usize;
            for block in &response.blocks {
                if cancel.is_cancelled() {
                    w.aborted();
                    return;
                }
                match block {
                    FauxBlock::Text { text } => {
                        w.text_start();
                        for c in chunks(text, 4) {
                            pause().await;
                            if cancel.is_cancelled() {
                                w.aborted();
                                return;
                            }
                            output_chars += c.len();
                            w.text_delta(&c);
                        }
                        w.end_block();
                    }
                    FauxBlock::Thinking { thinking } => {
                        w.thinking_start();
                        for c in chunks(thinking, 4) {
                            pause().await;
                            if cancel.is_cancelled() {
                                w.aborted();
                                return;
                            }
                            output_chars += c.len();
                            w.thinking_delta(&c);
                        }
                        w.end_block();
                    }
                    FauxBlock::ToolCall {
                        id,
                        name,
                        arguments,
                    } => {
                        let id = id
                            .clone()
                            .unwrap_or_else(|| format!("tool_{}", uuid::Uuid::new_v4().simple()));
                        w.toolcall_start(&id, name);
                        let json = serde_json::to_string(arguments).unwrap_or_default();
                        for c in chunks(&json, 8) {
                            pause().await;
                            if cancel.is_cancelled() {
                                w.aborted();
                                return;
                            }
                            output_chars += c.len();
                            w.toolcall_delta(&c);
                        }
                        w.end_block();
                    }
                }
            }
            let mut usage = response.usage.clone().unwrap_or_default();
            if response.usage.is_none() {
                usage.input = input_tokens;
                usage.output = (output_chars / 4) as u64;
                usage.total_tokens = usage.input + usage.output;
            }
            w.partial.usage = usage;
            match response.stop_reason {
                Some(StopReason::Error) => w.error(
                    response
                        .error_message
                        .clone()
                        .unwrap_or_else(|| "faux error".into()),
                ),
                Some(StopReason::Aborted) => w.aborted(),
                Some(r) => w.done(r),
                None => w.done(StopReason::Stop),
            }
        });
        stream
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[tokio::test]
    async fn scripted_responses() {
        let p = FauxProvider::new();
        p.push(FauxResponse::tool_call("read", json!({"path": "x"})));
        p.push(FauxResponse::text("done"));
        let m = FauxProvider::model();
        let ctx = Context {
            messages: vec![Message::User(UserMessage::new("hi"))],
        };
        let a = p.stream(&m, &ctx, &StreamOptions::default()).result().await;
        assert_eq!(a.stop_reason, StopReason::ToolUse);
        assert_eq!(a.tool_calls()[0].arguments, json!({"path": "x"}));
        let b = p.stream(&m, &ctx, &StreamOptions::default()).result().await;
        assert_eq!(b.text(), "done");
        let c = p.stream(&m, &ctx, &StreamOptions::default()).result().await;
        assert_eq!(c.text(), "faux: hi");
        assert_eq!(p.requests.lock().unwrap().len(), 3);
    }

    #[test]
    fn script_json_format() {
        let rs: Vec<FauxResponse> = serde_json::from_str(
            r#"[{"blocks":[{"type":"toolCall","name":"bash","arguments":{"command":"ls"}}]},{"blocks":[{"type":"text","text":"ok"}],"stopReason":"stop"}]"#,
        )
        .unwrap();
        assert_eq!(rs.len(), 2);
    }
}
