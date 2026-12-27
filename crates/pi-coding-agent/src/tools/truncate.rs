//! Shared truncation of tool output (port of `core/tools/truncate.ts`).
//!
//! Two independent limits, whichever is hit first wins: lines (default 2000) and bytes
//! (default 50KB). Never returns partial lines, except the bash tail edge case.

pub const DEFAULT_MAX_LINES: usize = 2000;
pub const DEFAULT_MAX_BYTES: usize = 50 * 1024;
/// Max characters per grep match line.
pub const GREP_MAX_LINE_LENGTH: usize = 500;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TruncatedBy {
    Lines,
    Bytes,
}

impl TruncatedBy {
    pub fn as_str(&self) -> &'static str {
        match self {
            TruncatedBy::Lines => "lines",
            TruncatedBy::Bytes => "bytes",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct TruncationResult {
    pub content: String,
    pub truncated: bool,
    pub truncated_by: Option<TruncatedBy>,
    pub total_lines: usize,
    pub total_bytes: usize,
    pub output_lines: usize,
    pub output_bytes: usize,
    /// Tail truncation kept only the end of an over-long line.
    pub last_line_partial: bool,
    /// Head truncation: the first line alone exceeded the byte limit.
    pub first_line_exceeds_limit: bool,
    pub max_lines: usize,
    pub max_bytes: usize,
}

impl TruncationResult {
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "content": self.content,
            "truncated": self.truncated,
            "truncatedBy": self.truncated_by.map(|t| t.as_str()),
            "totalLines": self.total_lines,
            "totalBytes": self.total_bytes,
            "outputLines": self.output_lines,
            "outputBytes": self.output_bytes,
            "lastLinePartial": self.last_line_partial,
            "firstLineExceedsLimit": self.first_line_exceeds_limit,
            "maxLines": self.max_lines,
            "maxBytes": self.max_bytes,
        })
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct TruncationOptions {
    pub max_lines: Option<usize>,
    pub max_bytes: Option<usize>,
}

fn split_lines_for_counting(content: &str) -> Vec<&str> {
    if content.is_empty() {
        return vec![];
    }
    let mut lines: Vec<&str> = content.split('\n').collect();
    if content.ends_with('\n') {
        lines.pop();
    }
    lines
}

fn is_blank(line: &str) -> bool {
    line.trim().is_empty()
}

/// Human-readable size: `512B`, `1.5KB`, `2.0MB`.
pub fn format_size(bytes: usize) -> String {
    if bytes < 1024 {
        format!("{bytes}B")
    } else if bytes < 1024 * 1024 {
        format!("{:.1}KB", bytes as f64 / 1024.0)
    } else {
        format!("{:.1}MB", bytes as f64 / (1024.0 * 1024.0))
    }
}

fn untruncated(
    content: &str,
    total_lines: usize,
    max_lines: usize,
    max_bytes: usize,
) -> TruncationResult {
    TruncationResult {
        content: content.to_string(),
        truncated: false,
        truncated_by: None,
        total_lines,
        total_bytes: content.len(),
        output_lines: total_lines,
        output_bytes: content.len(),
        last_line_partial: false,
        first_line_exceeds_limit: false,
        max_lines,
        max_bytes,
    }
}

/// Keep the first lines/bytes (file reads). If the first line alone exceeds the byte limit,
/// returns empty content with `first_line_exceeds_limit`.
pub fn truncate_head(content: &str, options: TruncationOptions) -> TruncationResult {
    let max_lines = options.max_lines.unwrap_or(DEFAULT_MAX_LINES);
    let max_bytes = options.max_bytes.unwrap_or(DEFAULT_MAX_BYTES);
    let total_bytes = content.len();
    let lines = split_lines_for_counting(content);
    let total_lines = lines.len();
    if total_lines <= max_lines && total_bytes <= max_bytes {
        return untruncated(content, total_lines, max_lines, max_bytes);
    }
    if lines.first().map(|l| l.len()).unwrap_or(0) > max_bytes {
        return TruncationResult {
            content: String::new(),
            truncated: true,
            truncated_by: Some(TruncatedBy::Bytes),
            total_lines,
            total_bytes,
            output_lines: 0,
            output_bytes: 0,
            last_line_partial: false,
            first_line_exceeds_limit: true,
            max_lines,
            max_bytes,
        };
    }
    let mut out: Vec<&str> = vec![];
    let mut bytes = 0usize;
    let mut by = TruncatedBy::Lines;
    for (i, line) in lines.iter().enumerate().take(max_lines) {
        let lb = line.len() + usize::from(i > 0);
        if bytes + lb > max_bytes {
            by = TruncatedBy::Bytes;
            break;
        }
        out.push(line);
        bytes += lb;
    }
    if out.len() >= max_lines && bytes <= max_bytes {
        by = TruncatedBy::Lines;
    }
    let content = out.join("\n");
    TruncationResult {
        output_bytes: content.len(),
        output_lines: out.len(),
        content,
        truncated: true,
        truncated_by: Some(by),
        total_lines,
        total_bytes,
        last_line_partial: false,
        first_line_exceeds_limit: false,
        max_lines,
        max_bytes,
    }
}

/// Keep the last lines/bytes (bash output). May return a partial first line when the last
/// line of the content exceeds the byte limit.
pub fn truncate_tail(content: &str, options: TruncationOptions) -> TruncationResult {
    let max_lines = options.max_lines.unwrap_or(DEFAULT_MAX_LINES);
    let max_bytes = options.max_bytes.unwrap_or(DEFAULT_MAX_BYTES);
    let total_bytes = content.len();
    let lines = split_lines_for_counting(content);
    let total_lines = lines.len();
    if total_lines <= max_lines && total_bytes <= max_bytes {
        return untruncated(content, total_lines, max_lines, max_bytes);
    }
    let mut out: Vec<String> = vec![];
    let mut bytes = 0usize;
    let mut by = TruncatedBy::Lines;
    let mut partial = false;
    for line in lines.iter().rev() {
        if out.len() >= max_lines {
            break;
        }
        let sep = usize::from(!out.is_empty());
        let lb = line.len() + sep;
        if bytes + lb > max_bytes {
            by = TruncatedBy::Bytes;
            let remaining = max_bytes.saturating_sub(bytes + sep);
            if out.is_empty()
                || (!is_blank(line) && out.iter().all(|l| is_blank(l)) && remaining > 0)
            {
                let t = truncate_str_to_bytes_from_end(line, remaining);
                bytes += sep + t.len();
                out.push(t);
                partial = true;
            }
            break;
        }
        out.push(line.to_string());
        bytes += lb;
    }
    if out.len() >= max_lines && bytes <= max_bytes {
        by = TruncatedBy::Lines;
    }
    out.reverse();
    let content = out.join("\n");
    TruncationResult {
        output_bytes: content.len(),
        output_lines: out.len(),
        content,
        truncated: true,
        truncated_by: Some(by),
        total_lines,
        total_bytes,
        last_line_partial: partial,
        first_line_exceeds_limit: false,
        max_lines,
        max_bytes,
    }
}

/// The last `max_bytes` bytes of `s`, starting at a character boundary.
pub fn truncate_str_to_bytes_from_end(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    let mut start = s.len() - max_bytes;
    while start < s.len() && !s.is_char_boundary(start) {
        start += 1;
    }
    s[start..].to_string()
}

/// Truncate one line to `max_chars` characters with a `... [truncated]` suffix (grep lines).
pub fn truncate_line(line: &str, max_chars: usize) -> (String, bool) {
    if line.chars().count() <= max_chars {
        return (line.to_string(), false);
    }
    (
        format!("{}... [truncated]", slice_head(line, max_chars)),
        true,
    )
}

/// At most the first `n` characters.
pub fn slice_head(text: &str, n: usize) -> String {
    text.chars().take(n).collect()
}

/// At most the last `n` characters.
pub fn slice_tail(text: &str, n: usize) -> String {
    let count = text.chars().count();
    text.chars().skip(count.saturating_sub(n)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn head_by_lines_and_bytes() {
        let content = (1..=10)
            .map(|i| format!("line{i}"))
            .collect::<Vec<_>>()
            .join("\n");
        let r = truncate_head(
            &content,
            TruncationOptions {
                max_lines: Some(3),
                max_bytes: None,
            },
        );
        assert_eq!(r.content, "line1\nline2\nline3");
        assert_eq!(r.truncated_by, Some(TruncatedBy::Lines));
        assert_eq!(r.total_lines, 10);
        let r = truncate_head(
            &content,
            TruncationOptions {
                max_lines: None,
                max_bytes: Some(12),
            },
        );
        assert_eq!(r.content, "line1\nline2");
        assert_eq!(r.truncated_by, Some(TruncatedBy::Bytes));
        let r = truncate_head(
            &"x".repeat(100),
            TruncationOptions {
                max_lines: None,
                max_bytes: Some(10),
            },
        );
        assert!(r.first_line_exceeds_limit);
        assert_eq!(r.content, "");
    }

    #[test]
    fn tail_keeps_the_end_and_partial_long_line() {
        let content = "a\nb\nc\nd\n";
        let r = truncate_tail(
            content,
            TruncationOptions {
                max_lines: Some(2),
                max_bytes: None,
            },
        );
        assert_eq!(r.content, "c\nd");
        let r = truncate_tail(
            &format!("short\n{}", "y".repeat(50)),
            TruncationOptions {
                max_lines: None,
                max_bytes: Some(10),
            },
        );
        assert_eq!(r.content, "y".repeat(10));
        assert!(r.last_line_partial);
        assert_eq!(truncate_str_to_bytes_from_end("héllo", 4), "llo");
    }

    #[test]
    fn sizes_and_lines() {
        assert_eq!(format_size(512), "512B");
        assert_eq!(format_size(1536), "1.5KB");
        assert_eq!(format_size(50 * 1024), "50.0KB");
        assert_eq!(
            truncate_line("abcdef", 3),
            ("abc... [truncated]".into(), true)
        );
    }
}
