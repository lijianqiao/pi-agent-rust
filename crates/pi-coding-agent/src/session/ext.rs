//! Session side of extensions: tool lists, custom messages, lifecycle events.

use super::AgentSession;
use crate::extensions::agent_event_for_extensions;
use pi_agent::types::{AgentMessage, ArcTool};
use serde_json::json;
use std::sync::Arc;

impl AgentSession {
    /// Built-in tools (minus those an extension replaces) plus extension tools.
    pub fn all_tools(&self) -> Vec<ArcTool> {
        let ext = self.extensions.tools();
        let mut out: Vec<ArcTool> = self
            .builtin_tools
            .iter()
            .filter(|b| !ext.iter().any(|e| e.name() == b.name()))
            .cloned()
            .collect();
        out.extend(ext);
        out
    }

    /// Names of the active tools.
    pub fn tool_names_active(&self) -> Vec<String> {
        self.agent
            .tools()
            .iter()
            .map(|t| t.name().to_string())
            .collect()
    }

    /// Activate exactly these tools (`pi.setActiveTools`); unknown names are ignored.
    pub fn set_active_tools(&self, names: &[String]) {
        let all = self.all_tools();
        let tools: Vec<ArcTool> = names
            .iter()
            .filter_map(|n| all.iter().find(|t| t.name() == n).cloned())
            .collect();
        self.agent.set_tools(tools);
    }

    /// An extension registered or dropped tools after loading: keep the active built-ins,
    /// take the current extension tools.
    pub fn refresh_extension_tools(&self) {
        let ext = self.extensions.tools();
        let mut tools: Vec<ArcTool> = self
            .agent
            .tools()
            .into_iter()
            .filter(|t| self.builtin_tools.iter().any(|b| b.name() == t.name()))
            .filter(|t| !ext.iter().any(|e| e.name() == t.name()))
            .collect();
        let defs = self.extensions.tool_defs();
        let active = self.tool_names_active();
        tools.extend(ext.into_iter().filter(|t| {
            defs.iter().any(|d| {
                d.name == t.name()
                    && (d.exposure() == "direct" || (d.is_searchable() && active.contains(&d.name)))
            })
        }));
        self.agent.set_tools(tools);
    }

    /// Add a custom message without starting a run (`pi.sendMessage` while idle).
    pub fn append_custom_message(&self, message: AgentMessage) {
        if let AgentMessage::Custom(c) = &message {
            if let Err(e) = self
                .session_manager
                .lock()
                .unwrap()
                .append_custom_message_entry(
                    &c.custom_type,
                    c.content.clone(),
                    c.display,
                    c.details.clone(),
                )
            {
                eprintln!("Warning: failed to write session: {e}");
            }
        }
        self.agent.append_message(message);
    }

    // 同一会话更换 Agent 后沿用原有事件队列，保持顺序且不重复触发 session_start。
    pub(super) fn forward_extension_events(&self) {
        if let Some(tx) = self.run.extension_events.get().cloned() {
            self.subscribe(move |e| {
                if let Some(v) = agent_event_for_extensions(e) {
                    let _ = tx.send(v);
                }
            });
        }
    }

    /// Bind the extensions to this session, forward agent events to them and fire
    /// `session_start` (`reason`: startup, new, resume, fork).
    pub async fn start_extensions(self: &Arc<Self>, reason: &str) {
        let runner = self.extensions.clone();
        runner.bind_session(self);
        if runner.is_empty() {
            return;
        }
        // Agent listeners are synchronous; events go through a channel to one task so
        // extensions see them in order.
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        if self.run.extension_events.set(tx).is_err() {
            return;
        }
        self.forward_extension_events();
        let weak = Arc::downgrade(&runner);
        tokio::spawn(async move {
            while let Some(v) = rx.recv().await {
                match weak.upgrade() {
                    Some(r) => r.emit(v).await,
                    None => break,
                }
            }
        });
        runner
            .emit(json!({"type": "session_start", "reason": reason}))
            .await;
    }
}
