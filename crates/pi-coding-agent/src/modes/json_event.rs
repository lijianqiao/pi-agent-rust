//! Agent events as written by the JSON (and later RPC) stdout protocol (port of
//! `modes/json-event.ts`).
//!
//! `message_update` events carry the cumulative assistant message (`partial`) on every delta.
//! On the wire that snapshot is dropped: `message_start` gives the initial message, deltas
//! build it, and `message_end` gives the final one. Usage, tool-call id and name stay because
//! their size is constant.

use pi_agent::types::AgentEvent;
use serde_json::{json, Value};

/// The wire form of one event.
pub fn to_json_event(event: &AgentEvent) -> Value {
    let mut v = serde_json::to_value(event).unwrap_or(Value::Null);
    if v.get("type").and_then(Value::as_str) != Some("message_update") {
        return v;
    }
    let usage = v.pointer("/message/usage").cloned().unwrap_or(Value::Null);
    let mut ame = v
        .get_mut("assistantMessageEvent")
        .map(Value::take)
        .unwrap_or(Value::Null);
    if let Some(obj) = ame.as_object_mut() {
        let partial = obj.remove("partial");
        if obj.get("type").and_then(Value::as_str) == Some("toolcall_start") {
            // The started tool call's id and name come from the snapshot we just removed.
            let idx = obj.get("contentIndex").and_then(Value::as_u64).unwrap_or(0) as usize;
            if let Some(tc) = partial
                .as_ref()
                .and_then(|p| p.get("content"))
                .and_then(|c| c.get(idx))
                .filter(|c| c.get("type").and_then(Value::as_str) == Some("toolCall"))
            {
                obj.insert("id".into(), tc.get("id").cloned().unwrap_or(Value::Null));
                obj.insert(
                    "toolName".into(),
                    tc.get("name").cloned().unwrap_or(Value::Null),
                );
            }
        }
    }
    json!({ "type": "message_update", "usage": usage, "assistantMessageEvent": ame })
}

#[cfg(test)]
mod tests {
    use super::*;
    use pi_ai::{AssistantMessage, AssistantMessageEvent, Content, ToolCall};

    #[test]
    fn strips_partial_and_adds_tool_name() {
        let mut partial = AssistantMessage::default();
        partial.content.push(Content::ToolCall(ToolCall {
            id: "c1".into(),
            name: "read".into(),
            arguments: json!({}),
            thought_signature: None,
            namespace: None,
            arguments_error: None,
        }));
        let ev = AgentEvent::MessageUpdate {
            message: partial.clone().into(),
            assistant_message_event: AssistantMessageEvent::ToolcallStart {
                content_index: 0,
                partial,
            },
        };
        let j = to_json_event(&ev);
        assert_eq!(j["type"], "message_update");
        assert!(j["assistantMessageEvent"].get("partial").is_none());
        assert_eq!(j["assistantMessageEvent"]["id"], "c1");
        assert_eq!(j["assistantMessageEvent"]["toolName"], "read");
        assert!(j.get("usage").is_some());
    }
}
