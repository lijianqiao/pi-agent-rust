//! 文本模式只输出本次最后的回答；JSON 模式逐行输出事件。

use super::json_event::to_json_event;
use super::output::Output;
use crate::session::AgentSession;
use pi_agent::{AgentEvent, AgentMessage};
use pi_ai::{Content, ImageContent, StopReason};
use std::io::Write;
use std::sync::{Arc, Mutex};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrintOutput {
    Text,
    Json,
}

pub struct PrintModeOptions {
    pub mode: PrintOutput,
    pub messages: Vec<String>,
    pub initial_message: Option<String>,
    pub initial_images: Vec<ImageContent>,
    pub header: Option<serde_json::Value>,
}

pub async fn run_print_mode(session: &AgentSession, o: PrintModeOptions) -> i32 {
    let Ok(output) = Output::new(std::io::stdout()) else {
        return 1;
    };
    let last = Arc::new(Mutex::new(None));
    let (agent_id, session_id) = if o.mode == PrintOutput::Json {
        if let Some(header) = &o.header {
            output.json(header);
        }
        let events = output.clone();
        let agent = output.clone();
        (
            session.subscribe(move |e| agent.json(&to_json_event(e))),
            Some(session.events.subscribe(move |e| events.json(e))),
        )
    } else {
        // 每条提示只取本次新增的最后一次助手终态。压缩和重试可能改变历史索引。
        let slot = last.clone();
        (
            session.subscribe(move |event| {
                if let AgentEvent::MessageEnd {
                    message: AgentMessage::Assistant(a),
                } = event
                {
                    *slot.lock().unwrap() = Some(a.clone());
                }
            }),
            None,
        )
    };
    let run = async {
        let prompts = o
            .initial_message
            .map(|m| (m, o.initial_images))
            .into_iter()
            .chain(o.messages.into_iter().map(|m| (m, vec![])));
        let mut prompts = prompts.peekable();
        while let Some((text, images)) = prompts.next() {
            if output.failed() {
                return 1;
            }
            if let Err(e) = session.prompt(&text, images).await {
                let _ = writeln!(std::io::stderr(), "{e}");
                return 1;
            }
            let Some(a) = last.lock().unwrap().take() else {
                continue;
            };
            if matches!(a.stop_reason, StopReason::Error | StopReason::Aborted) {
                let msg = a
                    .error_message
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| format!("请求终止：{}", a.stop_reason.as_str()));
                let _ = writeln!(std::io::stderr(), "{msg}");
                return 1;
            }
            let truncated = a.stop_reason == StopReason::Length;
            if truncated || prompts.peek().is_none() {
                for c in a.content {
                    if let Content::Text(t) = c {
                        output.text(t.text);
                    }
                }
            }
            if truncated {
                let _ = writeln!(std::io::stderr(), "响应已截断：模型达到输出 token 上限。");
                return 1;
            }
        }
        0
    };
    tokio::pin!(run);
    let code = tokio::select! {
        biased;
        _=output.wait()=>{
            session.stop_background_work();
            let _=tokio::time::timeout(std::time::Duration::from_secs(3),&mut run).await;
            1
        },
        code=&mut run=>code,
    };
    session.agent.unsubscribe(agent_id);
    if let Some(id) = session_id {
        session.events.unsubscribe(id);
    }
    if output.finish().await {
        code
    } else {
        1
    }
}
