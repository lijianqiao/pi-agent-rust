//! `read` tool (port of `core/tools/read.ts`): text with head truncation and continuation
//! hints, or supported images as attachments.

use super::mime::sniff_image;
use super::path_utils::{open_read_file, read_candidates};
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
pub const READ_SEARCH_GUIDELINE: &str =
    "When reading implementation details after a search, merge nearby line ranges and use read with offset and limit instead of reading whole files.";

pub struct ReadTool {
    cwd: PathBuf,
    description: String,
    /// Id of the current model when it has no image input (shown to the user only).
    pub auto_resize: bool,
    pub image_unsupported_model: Option<String>,
    pub(super) current_model: Option<std::sync::Arc<std::sync::Mutex<Option<pi_ai::Model>>>>,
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
            current_model: None,
        }
    }
}

fn aborted() -> anyhow::Error {
    anyhow::anyhow!("Operation aborted")
}

// Like Buffer.toString("utf-8"): invalid sequences become U+FFFD; a BOM is kept.
fn read_window(
    file: std::fs::File,
    start: usize,
    limit: Option<f64>,
    cancel: &CancellationToken,
) -> anyhow::Result<(super::truncate::TruncationResult, usize, usize, usize)> {
    use std::io::{BufRead, BufReader, Read};
    let mut reader = BufReader::new(file);
    let end = if let Some(l) = limit.filter(|l| *l < 0.0) {
        // 先计行再复用普通窗口，不分配整个文件和逐行索引。
        use std::io::Seek;
        let mut total = 1usize;
        loop {
            if cancel.is_cancelled() {
                return Err(aborted());
            }
            let chunk = reader.fill_buf()?;
            if chunk.is_empty() {
                break;
            }
            total += chunk.iter().filter(|&&b| b == b'\n').count();
            let n = chunk.len();
            reader.consume(n);
        }
        reader.rewind()?;
        total.saturating_sub((-l) as usize).max(start)
    } else {
        limit.map_or(usize::MAX, |l| start.saturating_add(l as usize))
    };
    let (mut row, mut size, mut first_size, mut breaks) = (0, 0, 0, 0);
    let mut prefix = String::new();
    let mut buf = Vec::new();
    let mut trailing = false;
    loop {
        if cancel.is_cancelled() {
            return Err(aborted());
        }
        let n = reader.by_ref().take(65536).read_until(b'\n', &mut buf)?;
        let newline = buf.last() == Some(&b'\n');
        if newline {
            buf.pop();
        }
        if (start..end).contains(&row) {
            let mut cut = buf.len();
            if !newline && n > 0 {
                // 留到下一块解码，避免把跨块字符拆成两个替换符。
                let mut i = cut.saturating_sub(3);
                while i < cut && buf[i] & 0xc0 == 0x80 {
                    i += 1;
                }
                if let Err(e) = std::str::from_utf8(&buf[i..]) {
                    if e.error_len().is_none() {
                        cut = i + e.valid_up_to();
                    }
                }
            }
            let text = String::from_utf8_lossy(&buf[..cut]);
            if row == start {
                first_size += text.len();
            }
            size += text.len();
            if !text.is_empty() {
                trailing = false;
            }
            if prefix.len() <= DEFAULT_MAX_BYTES {
                prefix.push_str(&text)
            }
            buf.drain(..cut);
            if newline && row + 1 < end {
                size += 1;
                breaks += 1;
                trailing = true;
                if prefix.len() <= DEFAULT_MAX_BYTES {
                    prefix.push('\n');
                }
            }
        } else {
            buf.clear()
        }
        if n == 0 {
            break;
        }
        if newline {
            row += 1
        }
    }
    let mut result = truncate_head(&prefix, TruncationOptions::default());
    result.total_bytes = size;
    result.total_lines = breaks + usize::from(size > 0 && !trailing);
    Ok((result, row + 1, end.min(row + 1), first_size))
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
        let unsupported = match &self.current_model {
            Some(model) => model
                .lock()
                .unwrap()
                .as_ref()
                .filter(|m| !m.input.iter().any(|i| i == "image"))
                .map(|m| m.id.clone()),
            None => self.image_unsupported_model.clone(),
        };
        let path = args["path"].as_str().unwrap_or_default().to_string();
        let offset = args.get("offset").and_then(|v| v.as_f64());
        let limit = args.get("limit").and_then(|v| v.as_f64());
        anyhow::ensure!(
            offset.into_iter().chain(limit).all(f64::is_finite),
            "Invalid range"
        );
        let cwd = self.cwd.clone();
        let auto_resize = self.auto_resize;
        let token = cancel.clone();
        tokio::select! {
            biased;
            _ = cancel.cancelled() => Err(aborted()),
            result = tokio::task::spawn_blocking(move || {
                read_file(&cwd, &path, offset, limit, auto_resize, unsupported, &token)
            }) => result?,
        }
    }
}

fn read_file(
    cwd: &std::path::Path,
    path: &str,
    offset: Option<f64>,
    limit: Option<f64>,
    auto_resize: bool,
    unsupported: Option<String>,
    cancel: &CancellationToken,
) -> anyhow::Result<AgentToolResult> {
    if cancel.is_cancelled() {
        return Err(aborted());
    }
    let (candidate, mut file) = open_read_file(&read_candidates(path, cwd))?;
    if let Some(mime) = sniff_image(&mut file)? {
        if cancel.is_cancelled() {
            return Err(aborted());
        }
        let bytes = crate::input_limits::read_bytes(file, crate::input_limits::INPUT_BYTES)?;
        let processed = crate::image::prepare(&bytes, mime, auto_resize);
        let mut details = json!({});
        let content = match processed {
            Err(msg) => vec![Content::text(format!("Read image file [{mime}]\n{msg}"))],
            Ok(img) => {
                let mut note = format!("Read image file [{}]", img.mime_type);
                if !img.hints.is_empty() {
                    note.push('\n');
                    note.push_str(&img.hints.join("\n"));
                }
                if let Some(m) = unsupported {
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

    // offset is 1-indexed; 0/absent means from the start.
    let start_line = match offset {
        Some(o) if o != 0.0 => (o - 1.0).max(0.0) as usize,
        _ => 0,
    };
    let start_display = start_line.saturating_add(1);
    let (truncation, total, end_line, first_size) = read_window(file, start_line, limit, cancel)?;
    if start_line >= total {
        anyhow::bail!(
            "Offset {} is beyond end of file ({total} lines total)",
            super::bash::fmt_num(offset.unwrap_or(0.0))
        );
    }
    let user_limited = limit.map(|_| end_line - start_line);

    let mut details = json!({});
    let output = if truncation.first_line_exceeds_limit {
        let size = format_size(first_size);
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
    async fn batch_34_read_rejects_non_regular_input_before_sniffing() {
        let d = tempfile::tempdir().unwrap();
        let tool = ReadTool::new(d.path());
        let err = run(&tool, json!({"path":"."})).await.unwrap_err();
        assert!(err.to_string().contains("普通文件"), "{err}");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn batch_34_fifo_read_does_not_wait_for_writer() {
        use std::os::unix::fs::OpenOptionsExt;
        let d = tempfile::tempdir().unwrap();
        let fifo = d.path().join("pipe");
        assert!(std::process::Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .unwrap()
            .success());
        // 旧实现会两次打开同一路径，给阻塞的读端提供兜底 EOF，避免卡死测试进程。
        let (stop, done) = std::sync::mpsc::channel::<()>();
        let rescue = std::thread::spawn(move || {
            let mut waited = false;
            while let Err(std::sync::mpsc::RecvTimeoutError::Timeout) =
                done.recv_timeout(std::time::Duration::from_millis(400))
            {
                if std::fs::OpenOptions::new()
                    .write(true)
                    .custom_flags(libc::O_NONBLOCK)
                    .open(&fifo)
                    .is_ok()
                {
                    waited = true;
                }
                if !fifo.exists() {
                    break;
                }
            }
            waited
        });
        let result = run(&ReadTool::new(d.path()), json!({"path":"pipe"})).await;
        let _ = stop.send(());
        assert!(!rescue.join().unwrap(), "读取 FIFO 等待了写端");
        assert!(result.unwrap_err().to_string().contains("普通文件"));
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

#[test]
fn window_matches_full_text() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("txt");
    for text in [
        "\na\n\n".to_owned(),
        "x\n".repeat(30000),
        format!("{}\n", "界".repeat(30000)),
        format!("ok\n{}\nend", "x".repeat(90000)),
    ] {
        std::fs::write(&p, &text).unwrap();
        let (got, ..) = read_window(
            std::fs::File::open(&p).unwrap(),
            0,
            None,
            &CancellationToken::new(),
        )
        .unwrap();
        let want = truncate_head(&text, Default::default());
        assert_eq!(got.to_json(), want.to_json());
        assert_eq!(got.content, want.content);
    }
}
