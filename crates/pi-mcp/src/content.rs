//! Tool results as model-facing content: [`to_llm_content`], [`to_mcp_model_content`], and the
//! output limit [`limit_mcp_content`].

use crate::types::{CallToolResult, ContentBlock, ResourceContents};
use base64::Engine;
use futures::future::BoxFuture;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Tool result content in the shape LLM APIs accept: text and base64 images (matches pi-ai's
/// `TextContent` and `ImageContent`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum LlmContent {
    Text {
        text: String,
    },
    Image {
        data: String,
        #[serde(rename = "mimeType")]
        mime_type: String,
    },
}

impl LlmContent {
    pub fn text(text: impl Into<String>) -> Self {
        LlmContent::Text { text: text.into() }
    }
}

fn block_to_llm_content(block: &ContentBlock) -> LlmContent {
    match block {
        ContentBlock::Text { text, .. } => LlmContent::text(text.clone()),
        ContentBlock::Image {
            data, mime_type, ..
        } => LlmContent::Image {
            data: data.clone(),
            mime_type: mime_type.clone(),
        },
        ContentBlock::Audio { mime_type, .. } => {
            LlmContent::text(format!("[audio {mime_type} omitted]"))
        }
        ContentBlock::ResourceLink { name, uri, .. } => LlmContent::text(format!("{name}: {uri}")),
        ContentBlock::Resource { resource, .. } => match resource {
            ResourceContents::Text { text, .. } => LlmContent::text(text.clone()),
            ResourceContents::Blob {
                uri,
                mime_type,
                blob,
                ..
            } => match mime_type {
                Some(m) if m.starts_with("image/") => LlmContent::Image {
                    data: blob.clone(),
                    mime_type: m.clone(),
                },
                _ => LlmContent::text(format!(
                    "[binary resource {uri} ({}) omitted]",
                    mime_type.as_deref().unwrap_or("unknown type")
                )),
            },
        },
        ContentBlock::Unknown(value) => {
            let kind = value
                .get("type")
                .and_then(|t| t.as_str())
                .unwrap_or("unknown");
            LlmContent::text(format!("[unsupported MCP content {kind}]"))
        }
    }
}

/// Convert a tool result to text and image content for a model. Text and images pass through,
/// embedded text resources become text, embedded image resources become images, and other blocks
/// become a short text placeholder. A result without content blocks but with `structuredContent`
/// becomes its JSON.
pub fn to_llm_content(result: &CallToolResult) -> Vec<LlmContent> {
    let mut content: Vec<LlmContent> = result.content.iter().map(block_to_llm_content).collect();
    if content.is_empty() {
        if let Some(structured) = &result.structured_content {
            content.push(LlmContent::text(
                serde_json::to_string_pretty(structured).unwrap_or_default(),
            ));
        }
    }
    content
}

/// Saves data the model cannot get in full (the full text of a truncated result, a binary resource)
/// and returns where it was saved. The second argument is the extension, with its dot (`.txt`).
pub type McpOutputSaver =
    Arc<dyn Fn(Vec<u8>, String) -> BoxFuture<'static, Result<String, String>> + Send + Sync>;

/// How [`to_mcp_model_content`] handles what the model cannot read inline.
#[derive(Clone, Default)]
pub struct McpModelContentOptions {
    /// Saves binary resources other than images. Without it they become placeholders.
    pub save_output: Option<McpOutputSaver>,
    /// The tool that reads the server's resources, which resource links then name.
    pub read_resource_tool: Option<String>,
}

/// Model-facing content of `server`'s result as pi's coding agent shows it, before the output limit.
pub async fn to_mcp_model_content(
    server: &str,
    result: &CallToolResult,
    options: &McpModelContentOptions,
) -> Vec<LlmContent> {
    if result.content.is_empty() {
        return to_llm_content(result);
    }
    let mut out = Vec::new();
    for block in &result.content {
        out.push(block_to_content(server, block, options).await);
    }
    out
}

async fn block_to_content(
    server: &str,
    block: &ContentBlock,
    options: &McpModelContentOptions,
) -> LlmContent {
    if let ContentBlock::ResourceLink {
        uri,
        name,
        title,
        description,
        mime_type,
        size,
        ..
    } = block
    {
        let mut details = Vec::new();
        if let Some(m) = mime_type.as_ref().filter(|m| !m.is_empty()) {
            details.push(m.clone());
        }
        if let Some(size) = size {
            details.push(format_size(*size));
        }
        let read = options
            .read_resource_tool
            .as_ref()
            .map(|tool| format!(". Read it with {tool} (server \"{server}\")"))
            .unwrap_or_default();
        let description = description
            .as_ref()
            .filter(|d| !d.is_empty())
            .map(|d| format!(": {d}"))
            .unwrap_or_default();
        let details = if details.is_empty() {
            String::new()
        } else {
            format!(" ({})", details.join(", "))
        };
        return LlmContent::text(format!(
            "[Resource {uri} \"{}\"{details}{description}{read}]",
            title.as_deref().unwrap_or(name)
        ));
    }
    if let ContentBlock::Resource {
        resource:
            ResourceContents::Blob {
                uri,
                mime_type,
                blob,
                ..
            },
        ..
    } = block
    {
        if !mime_type
            .as_deref()
            .is_some_and(|m| m.starts_with("image/"))
        {
            let data = base64::engine::general_purpose::STANDARD
                .decode(blob.trim())
                .unwrap_or_default();
            if is_text_mime_type(mime_type.as_deref()) {
                return LlmContent::text(String::from_utf8_lossy(&data).into_owned());
            }
            let Some(save) = &options.save_output else {
                return block_to_llm_content(block);
            };
            let kind = format!(
                "{}, {}",
                mime_type.as_deref().unwrap_or("unknown type"),
                format_size(data.len() as u64)
            );
            return match save(data, extension_of(uri)).await {
                Ok(path) => {
                    LlmContent::text(format!("[Binary resource {uri} ({kind}) saved to {path}]"))
                }
                Err(reason) => LlmContent::text(format!(
                    "[Binary resource {uri} ({kind}) could not be saved: {reason}]"
                )),
            };
        }
    }
    block_to_llm_content(block)
}

/// A byte count as pi's coding agent shows sizes: `512B`, `2.0KB`, `1.5MB`.
pub fn format_size(bytes: u64) -> String {
    if bytes < 1024 {
        format!("{bytes}B")
    } else if bytes < 1024 * 1024 {
        format!("{:.1}KB", bytes as f64 / 1024.0)
    } else {
        format!("{:.1}MB", bytes as f64 / (1024.0 * 1024.0))
    }
}

fn is_text_mime_type(mime_type: Option<&str>) -> bool {
    let Some(m) = mime_type else { return false };
    let t = m
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    t.starts_with("text/") || t == "application/json" || t.ends_with("+json") || t.ends_with("+xml")
}

/// File extension for a saved binary resource: the one its URI's path ends in, else `.bin`.
fn extension_of(uri: &str) -> String {
    let path = url::Url::parse(uri)
        .map(|u| u.path().to_string())
        .unwrap_or_else(|_| uri.to_string());
    if let Some(dot) = path.rfind('.') {
        let ext = &path[dot + 1..];
        if (1..=8).contains(&ext.len()) && ext.bytes().all(|b| b.is_ascii_alphanumeric()) {
            return format!(".{ext}");
        }
    }
    ".bin".into()
}

/// Model-facing text of an MCP result beyond this is cut in the middle.
pub const MCP_OUTPUT_MAX_BYTES: usize = 20 * 1024;

/// Model-facing content within the limit, and where the full text went when it was saved.
#[derive(Debug, Clone, PartialEq)]
pub struct LimitedMcpContent {
    pub content: Vec<LlmContent>,
    pub full_output_path: Option<String>,
}

/// Keep model-facing text within [`MCP_OUTPUT_MAX_BYTES`]. Longer text becomes one text block in
/// Codex's truncation format, followed by the path of the file with the full text when `save_output`
/// is given; images follow it. Content within the limit is returned as it is.
pub async fn limit_mcp_content(
    content: Vec<LlmContent>,
    save_output: Option<&McpOutputSaver>,
) -> LimitedMcpContent {
    let combined = content
        .iter()
        .filter_map(|b| match b {
            LlmContent::Text { text } => Some(text.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n");
    let Some(truncation) = truncate_middle(&combined, MCP_OUTPUT_MAX_BYTES) else {
        return LimitedMcpContent {
            content,
            full_output_path: None,
        };
    };
    let mut full_output_path = None;
    let mut location = String::new();
    if let Some(save) = save_output {
        match save(combined.clone().into_bytes(), ".txt".into()).await {
            Ok(path) => {
                location = format!("\n\n[Full output: {path} (read it with offset/limit)]");
                full_output_path = Some(path);
            }
            Err(e) => location = format!("\n\n[Could not save the full output: {e}]"),
        }
    }
    let tokens = truncation.total_bytes.div_ceil(4);
    let text = format!(
        "Warning: truncated output (original token count: {tokens})\nTotal output lines: {}\n\n{}{location}",
        truncation.total_lines, truncation.content
    );
    let mut out = vec![LlmContent::text(text)];
    out.extend(
        content
            .into_iter()
            .filter(|b| matches!(b, LlmContent::Image { .. })),
    );
    LimitedMcpContent {
        content: out,
        full_output_path,
    }
}

struct MiddleTruncation {
    content: String,
    total_bytes: usize,
    total_lines: usize,
}

fn truncate_middle(text: &str, max_bytes: usize) -> Option<MiddleTruncation> {
    let len = text.len();
    if len <= max_bytes {
        return None;
    }
    let mut head_end = max_bytes / 2;
    while head_end > 0 && !text.is_char_boundary(head_end) {
        head_end -= 1;
    }
    let mut tail_start = len - (max_bytes - max_bytes / 2);
    while tail_start < len && !text.is_char_boundary(tail_start) {
        tail_start += 1;
    }
    let removed = text[head_end..tail_start].chars().count();
    let lines = text.split('\n').count() - usize::from(text.ends_with('\n'));
    Some(MiddleTruncation {
        content: format!(
            "{}…{removed} chars truncated…{}",
            &text[..head_end],
            &text[tail_start..]
        ),
        total_bytes: len,
        total_lines: lines,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn result(v: serde_json::Value) -> CallToolResult {
        serde_json::from_value(v).unwrap()
    }

    #[test]
    fn converts_blocks() {
        let r = result(json!({"content": [
            {"type": "text", "text": "a"},
            {"type": "audio", "data": "x", "mimeType": "audio/wav"},
            {"type": "resource_link", "uri": "u", "name": "n"},
            {"type": "resource", "resource": {"uri": "f", "blob": "AA==", "mimeType": "image/png"}},
            {"type": "resource", "resource": {"uri": "f", "blob": "AA=="}}
        ]}));
        let c = to_llm_content(&r);
        assert_eq!(c[0], LlmContent::text("a"));
        assert_eq!(c[1], LlmContent::text("[audio audio/wav omitted]"));
        assert_eq!(c[2], LlmContent::text("n: u"));
        assert!(matches!(c[3], LlmContent::Image { .. }));
        assert_eq!(
            c[4],
            LlmContent::text("[binary resource f (unknown type) omitted]")
        );
        let s = to_llm_content(&result(json!({"structuredContent": {"a": 1}})));
        assert_eq!(s, vec![LlmContent::text("{\n  \"a\": 1\n}")]);
    }

    #[tokio::test]
    async fn model_content_links_and_text_blobs() {
        let r = result(json!({"content": [
            {"type": "resource_link", "uri": "file:///x.txt", "name": "x", "mimeType": "text/plain", "size": 2048, "description": "d"},
            {"type": "resource", "resource": {"uri": "file:///y.json", "blob": "eyJhIjoxfQ==", "mimeType": "application/json"}}
        ]}));
        let opts = McpModelContentOptions {
            save_output: None,
            read_resource_tool: Some("read_mcp_resource".into()),
        };
        let c = to_mcp_model_content("srv", &r, &opts).await;
        assert_eq!(
            c[0],
            LlmContent::text(
                "[Resource file:///x.txt \"x\" (text/plain, 2.0KB): d. Read it with read_mcp_resource (server \"srv\")]"
            )
        );
        assert_eq!(c[1], LlmContent::text("{\"a\":1}"));
    }

    #[tokio::test]
    async fn saves_binary_blobs() {
        let r = result(json!({"content": [
            {"type": "resource", "resource": {"uri": "file:///a/b.zip", "blob": "AAAA", "mimeType": "application/zip"}}
        ]}));
        let saver: McpOutputSaver = Arc::new(|data, ext| {
            Box::pin(async move { Ok(format!("/tmp/out{ext}:{}", data.len())) })
        });
        let opts = McpModelContentOptions {
            save_output: Some(saver),
            read_resource_tool: None,
        };
        let c = to_mcp_model_content("s", &r, &opts).await;
        assert_eq!(
            c[0],
            LlmContent::text(
                "[Binary resource file:///a/b.zip (application/zip, 3B) saved to /tmp/out.zip:3]"
            )
        );
    }

    #[tokio::test]
    async fn limits_output() {
        let small = vec![LlmContent::text("short")];
        assert_eq!(limit_mcp_content(small.clone(), None).await.content, small);
        let big = "é".repeat(20_000) + "\n";
        let out = limit_mcp_content(vec![LlmContent::text(big)], None).await;
        let LlmContent::Text { text } = &out.content[0] else {
            panic!()
        };
        assert!(text.starts_with(
            "Warning: truncated output (original token count: 10001)\nTotal output lines: 1\n\n"
        ));
        assert!(text.contains("chars truncated…"));
        assert!(text.len() < MCP_OUTPUT_MAX_BYTES + 200);
    }
}
