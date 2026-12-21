//! Names of MCP tools and of their servers' namespaces, and the servers' one-line summaries.

use sha2::{Digest, Sha256};

/// Provider tool names are limited to 64 characters of `[A-Za-z0-9_-]`.
pub const MAX_TOOL_NAME_LENGTH: usize = 64;

fn sanitize(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

/// `mcp__<server>__<tool>`, sanitized and shortened with a hash suffix when too long. Everything but
/// `[A-Za-z0-9_]` becomes `_`, so the name is also an identifier. `is_taken` reports names used by a
/// different MCP tool: sanitizing can map two tools to one name (`a-b` and `a_b`), which then get the
/// hash suffix.
pub fn create_mcp_tool_name(server: &str, tool: &str, is_taken: impl Fn(&str) -> bool) -> String {
    let name = sanitize(&format!("mcp__{server}__{tool}"));
    // Sanitized names are ASCII, so lengths are characters.
    if name.len() <= MAX_TOOL_NAME_LENGTH && !is_taken(&name) {
        return name;
    }
    let mut hasher = Sha256::new();
    hasher.update(server.as_bytes());
    hasher.update([0u8]);
    hasher.update(tool.as_bytes());
    let digest = hasher.finalize();
    let hash: String = digest.iter().take(4).map(|b| format!("{b:02x}")).collect();
    let keep = MAX_TOOL_NAME_LENGTH - hash.len() - 1;
    let prefix = if name.len() > keep {
        &name[..keep]
    } else {
        &name[..]
    };
    format!("{prefix}_{hash}")
}

/// Namespace of a server's tools: `mcp__<server>` with `-` replaced by `_`. Server names that differ
/// only in `-` and `_` share a namespace, so a configuration must not have both.
pub fn mcp_namespace(server: &str) -> String {
    format!("mcp__{}", server.replace('-', "_"))
}

/// Split a tool name made by [`create_mcp_tool_name`] (without a hash suffix) into server and tool.
pub fn parse_mcp_tool_name(name: &str) -> Option<(&str, &str)> {
    let rest = name.strip_prefix("mcp__")?;
    let idx = rest.find("__")?;
    let (server, tool) = (&rest[..idx], &rest[idx + 2..]);
    (!server.is_empty() && !tool.is_empty()).then_some((server, tool))
}

/// A server's one-line summary for the system prompt: the first line of its configured `description`,
/// else of the instructions it sent in `initialize`; empty when it has neither. Heading lines that end
/// in `:` are skipped when a line follows.
pub fn mcp_server_summary(description: Option<&str>, instructions: Option<&str>) -> String {
    let description = description.map(str::trim).filter(|s| !s.is_empty());
    let instructions = instructions.map(str::trim).filter(|s| !s.is_empty());
    let text = description.or(instructions).unwrap_or("");
    let lines: Vec<&str> = text.split('\n').map(str::trim).collect();
    lines
        .iter()
        .find(|l| !l.is_empty() && !l.ends_with(':'))
        .or(lines.first())
        .map(|s| s.to_string())
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_names() {
        assert_eq!(
            create_mcp_tool_name("fs", "read-file", |_| false),
            "mcp__fs__read_file"
        );
        assert_eq!(
            create_mcp_tool_name("my-srv", "a.b", |_| false),
            "mcp__my_srv__a_b"
        );
        let long = create_mcp_tool_name("server", &"x".repeat(80), |_| false);
        assert_eq!(long.len(), 64);
        assert!(long.starts_with("mcp__server__xxx"));
        let taken = create_mcp_tool_name("s", "a-b", |n| n == "mcp__s__a_b");
        assert_ne!(taken, "mcp__s__a_b");
        assert!(taken.starts_with("mcp__s__a_b_"));
        assert_eq!(taken.len(), "mcp__s__a_b_".len() + 8);
        // Stable for the same server and tool.
        assert_eq!(taken, create_mcp_tool_name("s", "a-b", |_| true));
    }

    #[test]
    fn hash_matches_node() {
        // sha256("s\0a-b") first 8 hex chars, as node's createHash computes them.
        let mut h = Sha256::new();
        h.update(b"s\0a-b");
        let hex: String = h
            .finalize()
            .iter()
            .take(4)
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(
            create_mcp_tool_name("s", "a-b", |_| true),
            format!("mcp__s__a_b_{hex}")
        );
    }

    #[test]
    fn namespaces_and_summaries() {
        assert_eq!(mcp_namespace("dev-radius"), "mcp__dev_radius");
        assert_eq!(
            parse_mcp_tool_name("mcp__fs__read_file"),
            Some(("fs", "read_file"))
        );
        assert_eq!(parse_mcp_tool_name("read"), None);
        assert_eq!(mcp_server_summary(Some(" Docs\nmore"), Some("x")), "Docs");
        assert_eq!(
            mcp_server_summary(None, Some("Usage rules:\nUse it well")),
            "Use it well"
        );
        assert_eq!(
            mcp_server_summary(None, Some("Only heading:")),
            "Only heading:"
        );
        assert_eq!(mcp_server_summary(None, None), "");
    }
}
