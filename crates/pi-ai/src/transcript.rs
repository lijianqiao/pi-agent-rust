//! Transcript helpers: system messages carry the prompt and tool declarations.
//!
//! Port of `packages/ai/src/utils/transcript.ts` and `text.ts`.

use crate::types::*;
use indexmap::IndexMap;

/// Leading system message for a prompt and tool set, or `None` if both are empty.
pub fn create_initial_system_message(system_prompt: &str, tools: &[Tool]) -> Option<SystemMessage> {
    if system_prompt.is_empty() && tools.is_empty() {
        return None;
    }
    Some(SystemMessage {
        content: MessageContent::Text(system_prompt.to_string()),
        sections: None,
        tools_added: if tools.is_empty() {
            None
        } else {
            Some(tools.to_vec())
        },
        tools_removed: None,
        timestamp: 0,
    })
}

/// Build a context from a system prompt, tools and non-system messages.
pub fn normalize_context(system_prompt: &str, tools: &[Tool], messages: Vec<Message>) -> Context {
    let mut out = vec![];
    if let Some(sys) = create_initial_system_message(system_prompt, tools) {
        out.push(Message::System(sys));
    }
    out.extend(messages);
    Context { messages: out }
}

/// Render a system message: content followed by its non-null sections, joined by blank lines.
pub fn system_message_text(m: &SystemMessage) -> String {
    let mut parts = vec![m.content.text()];
    if let Some(sections) = &m.sections {
        for v in sections.values().flatten() {
            parts.push(v.clone());
        }
    }
    parts
        .into_iter()
        .filter(|p| !p.is_empty())
        .collect::<Vec<_>>()
        .join("\n\n")
}

/// Tools available after replaying every tool delta in order.
pub fn get_current_tools<'a>(systems: impl IntoIterator<Item = &'a SystemMessage>) -> Vec<Tool> {
    let mut tools: IndexMap<String, Tool> = IndexMap::new();
    for m in systems {
        for t in m.tools_removed.iter().flatten() {
            tools.shift_remove(&t.name);
        }
        for t in m.tools_added.iter().flatten() {
            // A redefinition moves to the end, like a Map delete+set.
            tools.shift_remove(&t.name);
            tools.insert(t.name.clone(), t.clone());
        }
    }
    tools.into_values().collect()
}

/// Replay every system message into one: content appended, sections patched, tools resolved.
pub fn get_current_system_message<'a>(
    systems: impl IntoIterator<Item = &'a SystemMessage> + Clone,
) -> Option<SystemMessage> {
    let mut content: Vec<String> = vec![];
    let mut sections: IndexMap<String, String> = IndexMap::new();
    let mut timestamp: Option<i64> = None;
    for m in systems.clone() {
        timestamp.get_or_insert(m.timestamp);
        let text = m.content.text();
        if !text.is_empty() {
            content.push(text);
        }
        if let Some(s) = &m.sections {
            for (k, v) in s {
                match v {
                    None => {
                        sections.shift_remove(k);
                    }
                    Some(v) => {
                        sections.insert(k.clone(), v.clone());
                    }
                }
            }
        }
    }
    let tools = get_current_tools(systems);
    if timestamp.is_none() && tools.is_empty() {
        return None;
    }
    Some(SystemMessage {
        content: MessageContent::Text(content.join("\n\n")),
        sections: if sections.is_empty() {
            None
        } else {
            Some(sections.into_iter().map(|(k, v)| (k, Some(v))).collect())
        },
        tools_added: if tools.is_empty() { None } else { Some(tools) },
        tools_removed: None,
        timestamp: timestamp.unwrap_or(0),
    })
}

/// Iterate over the system messages of a message list.
pub fn system_messages(messages: &[Message]) -> impl Iterator<Item = &SystemMessage> + Clone {
    messages.iter().filter_map(|m| match m {
        Message::System(s) => Some(s),
        _ => None,
    })
}

/// Current system prompt text after replaying all system messages.
pub fn get_current_system_prompt(messages: &[Message]) -> String {
    get_current_system_message(system_messages(messages))
        .map(|m| system_message_text(&m))
        .unwrap_or_default()
}

/// A transcript split into what most HTTP APIs need.
#[derive(Debug, Clone, Default)]
pub struct Collapsed {
    pub system_prompt: String,
    pub tools: Vec<Tool>,
    /// User / assistant / toolResult messages in order (system messages removed).
    pub messages: Vec<Message>,
}

/// Collapse every system message into a leading prompt + current tool set.
pub fn collapse(context: &Context) -> Collapsed {
    let sys = get_current_system_message(system_messages(&context.messages));
    Collapsed {
        system_prompt: sys.as_ref().map(system_message_text).unwrap_or_default(),
        tools: sys.and_then(|s| s.tools_added).unwrap_or_default(),
        messages: context
            .messages
            .iter()
            .filter(|m| !matches!(m, Message::System(_)))
            .cloned()
            .collect(),
    }
}

/// Declaration-only copy of a tool (round-trips parameters through JSON).
pub fn to_tool_declaration(tool: &Tool) -> Tool {
    Tool {
        constrained_sampling: tool.constrained_sampling.clone(),
        name: tool.name.clone(),
        description: tool.description.clone(),
        parameters: tool.parameters.clone(),
    }
}

fn declarations_equal(a: &Tool, b: &Tool) -> bool {
    a == b
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct ToolStateChanges {
    pub tools_added: Vec<Tool>,
    pub tools_removed: Vec<ToolReference>,
}

impl ToolStateChanges {
    pub fn is_empty(&self) -> bool {
        self.tools_added.is_empty() && self.tools_removed.is_empty()
    }
}

/// Compare two tool states. A changed definition is a removal followed by an addition.
pub fn tool_state_changes(previous: &[Tool], current: &[Tool]) -> ToolStateChanges {
    let added = current
        .iter()
        .filter(|t| match previous.iter().find(|p| p.name == t.name) {
            None => true,
            Some(p) => !declarations_equal(p, t),
        })
        .map(to_tool_declaration)
        .collect();
    let removed = previous
        .iter()
        .filter(|p| match current.iter().find(|c| c.name == p.name) {
            None => true,
            Some(c) => !declarations_equal(p, c),
        })
        .map(|p| ToolReference {
            name: p.name.clone(),
        })
        .collect();
    ToolStateChanges {
        tools_added: added,
        tools_removed: removed,
    }
}

/// Text of a later system message for APIs that accept system messages mid-conversation.
pub fn render_system_message_update(m: &SystemMessage) -> String {
    let mut parts = vec![];
    let text = m.content.text();
    if !text.is_empty() {
        parts.push(text);
    }
    if let Some(s) = &m.sections {
        for (k, v) in s {
            parts.push(match v {
                None => format!("Removed system prompt section \"{k}\"."),
                Some(v) => format!("Updated system prompt section \"{k}\":\n\n{v}"),
            });
        }
    }
    parts.join("\n\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tool(name: &str, desc: &str) -> Tool {
        Tool {
            constrained_sampling: None,
            name: name.into(),
            description: desc.into(),
            parameters: json!({"type":"object"}),
        }
    }

    #[test]
    fn replay_tools_and_sections() {
        let mut s1 =
            create_initial_system_message("base", &[tool("read", "r"), tool("bash", "b")]).unwrap();
        let mut sec = IndexMap::new();
        sec.insert("cwd".to_string(), Some("<cwd>/a</cwd>".to_string()));
        s1.sections = Some(sec);
        let mut sec2 = IndexMap::new();
        sec2.insert("cwd".to_string(), Some("<cwd>/b</cwd>".to_string()));
        let s2 = SystemMessage {
            content: MessageContent::Text(String::new()),
            sections: Some(sec2),
            tools_added: Some(vec![tool("grep", "g")]),
            tools_removed: Some(vec![ToolReference {
                name: "bash".into(),
            }]),
            timestamp: 5,
        };
        let ctx = Context {
            messages: vec![
                Message::System(s1),
                Message::User(UserMessage::new("hi")),
                Message::System(s2),
            ],
        };
        let c = collapse(&ctx);
        assert_eq!(c.system_prompt, "base\n\n<cwd>/b</cwd>");
        assert_eq!(
            c.tools.iter().map(|t| t.name.as_str()).collect::<Vec<_>>(),
            vec!["read", "grep"]
        );
        assert_eq!(c.messages.len(), 1);
    }

    #[test]
    fn changes() {
        let prev = vec![tool("a", "1"), tool("b", "1")];
        let cur = vec![tool("a", "2"), tool("c", "1")];
        let ch = tool_state_changes(&prev, &cur);
        assert_eq!(
            ch.tools_added
                .iter()
                .map(|t| t.name.as_str())
                .collect::<Vec<_>>(),
            vec!["a", "c"]
        );
        assert_eq!(
            ch.tools_removed
                .iter()
                .map(|t| t.name.as_str())
                .collect::<Vec<_>>(),
            vec!["a", "b"]
        );
    }
}
