//! Session-level events on top of agent events (part of `AgentSessionEvent` in
//! `core/agent-session.ts`): automatic retries and compactions. The JSON and RPC modes
//! print them next to agent events.

use crate::compaction::CompactionResult;
use pi_agent::types::AgentEvent;
use serde::Serialize;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Why a compaction ran.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum CompactionReason {
    Manual,
    Threshold,
    Overflow,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[allow(
    clippy::large_enum_variant,
    reason = "Keep the public enum payload types stable"
)]
pub enum SessionEvent {
    #[serde(rename_all = "camelCase")]
    CompactionStart {
        reason: CompactionReason,
    },
    #[serde(rename_all = "camelCase")]
    CompactionEnd {
        reason: CompactionReason,
        result: Option<CompactionResult>,
        aborted: bool,
        will_retry: bool,
        #[serde(skip_serializing_if = "Option::is_none")]
        error_message: Option<String>,
    },
    #[serde(rename_all = "camelCase")]
    AutoRetryStart {
        attempt: u32,
        max_attempts: u32,
        delay_ms: u64,
        error_message: String,
    },
    #[serde(rename_all = "camelCase")]
    AutoRetryEnd {
        success: bool,
        attempt: u32,
        #[serde(skip_serializing_if = "Option::is_none")]
        final_error: Option<String>,
    },
    /// A retry of a summary request (compaction or branch summary) was scheduled.
    #[serde(rename_all = "camelCase")]
    SummarizationRetryScheduled {
        attempt: u32,
        max_attempts: u32,
        delay_ms: u64,
        error_message: String,
    },
    SummarizationRetryFinished,
}

/// Either kind of event, for listeners that want everything (JSON/RPC output).
#[derive(Debug, Clone)]
pub enum AnyEvent<'a> {
    Agent(&'a AgentEvent),
    Session(&'a SessionEvent),
}

type Listener = Arc<dyn Fn(&SessionEvent) + Send + Sync>;

#[derive(Default)]
struct SessionEventBusInner {
    next: AtomicU64,
    listeners: Mutex<Vec<(u64, Listener)>>,
}

/// Listener registry for [`SessionEvent`]s.
#[derive(Clone, Default)]
pub struct SessionEventBus {
    inner: Arc<SessionEventBusInner>,
}

impl SessionEventBus {
    pub fn subscribe(&self, f: impl Fn(&SessionEvent) + Send + Sync + 'static) -> u64 {
        let id = self.inner.next.fetch_add(1, Ordering::SeqCst);
        self.inner.listeners.lock().unwrap().push((id, Arc::new(f)));
        id
    }

    pub fn unsubscribe(&self, id: u64) {
        self.inner
            .listeners
            .lock()
            .unwrap()
            .retain(|(i, _)| *i != id);
    }

    pub fn emit(&self, event: SessionEvent) {
        // Clone the list first so a listener can subscribe without deadlocking.
        let ls: Vec<Listener> = self
            .inner
            .listeners
            .lock()
            .unwrap()
            .iter()
            .map(|(_, l)| l.clone())
            .collect();
        for l in ls {
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| l(&event))).is_err() {
                use std::io::Write;
                let _ = writeln!(
                    std::io::stderr(),
                    "会话事件监听器发生异常，已继续通知其他监听器"
                );
            }
        }
    }
}
