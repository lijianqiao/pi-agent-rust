//! `read` tool (port of `core/tools/read.ts`): text with head truncation and continuation
//! hints, or supported images as attachments.

use super::mime::detect_supported_image_mime_type_from_file;
use super::path_utils::{find_file, read_candidates};
use super::truncate::{
    format_size, truncate_head, TruncatedBy, TruncationOptions, DEFAULT_MAX_BYTES,
    DEFAULT_MAX_LINES,
};
use async_trait::async_trait;
use base64::Engine;
use pi_agent::{AgentTool, AgentToolResult, ToolUpdateFn};
use pi_ai::{Content, ImageContent};
use serde_json::{json, Value};
use std::path::PathBuf;
use tokio_util::sync::CancellationToken;

pub const READ_SNIPPET: &str = "Read file contents";
pub const READ_GUIDELINES: &[&str] = &["Use read to examine files instead of cat or sed."];

pub struct ReadTool {
    cwd: PathBuf,
    description: String,
    /// Id of the current model when it has no image input (shown to the user only).
    pub auto_resize: bool,
    pub image_unsupported_model: Option<String>,
}

impl ReadTool {
    pub fn new(cwd: impl Into<PathBuf>) -> Self {
        ReadTool {
            cwd: cwd.into(),
            description: format!(
                "Read the contents of a file. Supports text files and images (jpg, png, gif, webp, bmp). Images are sent as attachments. For text files, output is truncated to {DEFAULT_MAX_LINES} lines or {}KB (whichever is hit first). Use offset/limit for large files. When you need the full file, continue with offset until complete.",
                DEFAULT_MAX_BYTES / 1024
            ),
            auto_resize: true,
            image_unsupported_model: None,
        }
    }
}

fn aborted() -> anyhow::Error {
    anyhow::anyhow!("Operation aborted")
}

#[async_trait]
impl AgentTool for ReadTool {
    fn name(&self) -> &str {
        "read"
    }
    fn description(&self) -> &str {
        &self.description
    }
    fn constrained_sampling(&self) -> Option<pi_ai::constrained::ConstrainedSampling> {
        Some(pi_ai::constrained::PREFER_STRICT)
    }
    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Path to the file to read (relative or absolute)" },
                "offset": { "type": "number", "description": "Line number to start reading from (1-indexed)" },
                "limit": { "type": "number", "description": "Maximum number of lines to read" }
            },
            "required": ["path"]
        })
    }

    async fn execute(
        &self,
        _id: &str,
        args: Value,
        cancel: CancellationToken,
        _u: ToolUpdateFn,
    ) -> anyhow::Result<AgentToolResult> {
        if cancel.is_cancelled() {
            return Err(aborted());
        }
        let path = args["path"].as_str().unwrap_or_default().to_string();
        let offset = args.get("offset").and_then(|v| v.as_f64());
        let limit = args.get("limit").and_then(|v| v.as_f64());
        anyhow::ensure!(
            offset.into_iter().chain(limit).all(f64::is_finite),
            "Invalid range"
        );
        let candidate = find_file(&read_candidates(&path, &self.cwd))?;
        let abs = candidate.absolute_path.clone();

        if let Some(mime) = detect_supported_image_mime_type_from_file(&abs)? {
            // Images: base64 attachment. (Resizing is done by the image module when enabled.)
            let bytes = tokio::fs::read(&abs).await?;
            let auto_resize = self.auto_resize;
            let processed = tokio::task::spawn_blocking(move || {
                crate::image::prepare(&bytes, mime, auto_resize)
            })
            .await?;
            let mut details = json!({});
            let content = match processed {
                Err(msg) => vec![Content::text(format!("Read image file [{mime}]\n{msg}"))],
                Ok(img) => {
                    let mut note = format!("Read image file [{}]", img.mime_type);
                    if !img.hints.is_empty() {
                        note.push('\n');
                        note.push_str(&img.hints.join("\n"));
                    }
                    if let Some(m) = &self.image_unsupported_model {
                        details = json!({ "imageUnsupportedByModel": m });
                    }
                    vec![
                        Content::text(note),
                        Content::Image(ImageContent {
                            data: base64::engine::general_purpose::STANDARD.encode(&img.data),
                            mime_type: img.mime_type,
                        }),
                    ]
                }
            };
            if cancel.is_cancelled() {
                return Err(aborted());
            }
            return Ok(AgentToolResult {
                content,
                details,
                ..Default::default()
            });
        }

        let bytes = tokio::fs::read(&abs).await?;
        if cancel.is_cancelled() {
            return Err(aborted());
        }
        // Like Buffer.toString("utf-8"): invalid sequences become U+FFFD; a BOM is kept.
        let text = String::from_utf8_lossy(&bytes);
        let all_lines: Vec<&str> = text.split('\n').collect();
        let total = all_lines.len();
        // offset is 1-indexed; 0/absent means from the start.
        let start_line = match offset {
            Some(o) if o != 0.0 => (o - 1.0).max(0.0) as usize,
            _ => 0,
        };
        let start_display = start_line.saturating_add(1);
        if start_line >= total {
            anyhow::bail!(
                "Offset {} is beyond end of file ({total} lines total)",
                super::bash::fmt_num(offset.unwrap_or(0.0))
            );
        }
        let end_line = match limit {
            Some(l) if l >= 0.0 => start_line.saturating_add(l as usize).min(total),
            Some(l) => total.saturating_sub((-l) as usize).max(start_line), // JS slice with negative end
            None => total,
        };
        let selected = all_lines[start_line..end_line].join("\n");
        let truncation = truncate_head(&selected, TruncationOptions::default());
        let user_limited = limit.map(|_| end_line - start_line);

        let mut details = json!({});
        let output = if truncation.first_line_exceeds_limit {
            let size = format_size(all_lines[start_line].len());
            details = json!({ "truncation": truncation.to_json() });
            format!(
                "[Line {start_display} is {size}, exceeds {} limit. Use bash: sed -n '{start_display}p' {} | head -c {DEFAULT_MAX_BYTES}]",
                format_size(DEFAULT_MAX_BYTES),
                candidate.spelling
            )
        } else if truncation.truncated {
            let end_display = start_display + truncation.output_lines - 1;
            let next = end_display + 1;
            let mut out = truncation.content.clone();
            if truncation.truncated_by == Some(TruncatedBy::Lines) {
                out.push_str(&format!("\n\n[Showing lines {start_display}-{end_display} of {total}. Use offset={next} to continue.]"));
            } else {
                out.push_str(&format!(
                    "\n\n[Showing lines {start_display}-{end_display} of {total} ({} limit). Use offset={next} to continue.]",
                    format_size(DEFAULT_MAX_BYTES)
                ));
            }
            details = json!({ "truncation": truncation.to_json() });
            out
        } else if let Some(n) = user_limited.filter(|n| start_line + n < total) {
            let remaining = total - (start_line + n);
            format!(
                "{}\n\n[{remaining} more lines in file. Use offset={} to continue.]",
                truncation.content,
                start_line + n + 1
            )
        } else {
            truncation.content.clone()
        };
        Ok(AgentToolResult {
            content: vec![Content::text(output)],
            details,
            ..Default::default()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    async fn run(t: &ReadTool, args: Value) -> anyhow::Result<String> {
        let r = t
            .execute("1", args, CancellationToken::new(), Arc::new(|_| {}))
            .await?;
        Ok(match &r.content[0] {
            Content::Text(t) => t.text.clone(),
            _ => unreachable!(),
        })
    }

    #[tokio::test]
    async fn huge_range_is_clamped() {
        let d = tempfile::tempdir().unwrap();
        std::fs::write(d.path().join("a"), "one\ntwo").unwrap();
        let t = ReadTool::new(d.path());
        assert_eq!(
            run(&t, json!({"path":"a","offset":2,"limit":1e20}))
                .await
                .unwrap(),
            "two"
        );
        assert!(run(&t, json!({"path":"a","offset":1e20})).await.is_err());
    }
    #[tokio::test]
    async fn reads_with_offset_limit_and_truncation() {
        let dir = tempfile::tempdir().unwrap();
        let content: String = (1..=10).map(|i| format!("l{i}\n")).collect();
        std::fs::write(dir.path().join("a.txt"), &content).unwrap();
        let t = ReadTool::new(dir.path());
        assert_eq!(run(&t, json!({"path": "a.txt"})).await.unwrap(), content);
        assert_eq!(
            run(&t, json!({"path": "a.txt", "offset": 3, "limit": 2}))
                .await
                .unwrap(),
            "l3\nl4\n\n[7 more lines in file. Use offset=5 to continue.]"
        );
        let e = run(&t, json!({"path": "a.txt", "offset": 50}))
            .await
            .unwrap_err()
            .to_string();
        assert_eq!(e, "Offset 50 is beyond end of file (11 lines total)");
        let big: String = (1..=2500).map(|i| format!("{i}\n")).collect();
        std::fs::write(dir.path().join("big.txt"), big).unwrap();
        let out = run(&t, json!({"path": "big.txt"})).await.unwrap();
        assert!(out.ends_with("\n\n[Showing lines 1-2000 of 2501. Use offset=2001 to continue.]"));
        let e = run(&t, json!({"path": "missing.txt"}))
            .await
            .unwrap_err()
            .to_string();
        assert!(e.starts_with("ENOENT: no such file or directory"));
    }

    #[tokio::test]
    async fn reads_images_as_attachments() {
        let dir = tempfile::tempdir().unwrap();
        image::DynamicImage::new_rgba8(1, 1)
            .save(dir.path().join("x.gif"))
            .unwrap();
        let t = ReadTool::new(dir.path());
        let r = t
            .execute(
                "1",
                json!({"path": "x.gif"}),
                CancellationToken::new(),
                Arc::new(|_| {}),
            )
            .await
            .unwrap();
        assert!(matches!(&r.content[1], Content::Image(i) if i.mime_type == "image/gif"));
    }
}
