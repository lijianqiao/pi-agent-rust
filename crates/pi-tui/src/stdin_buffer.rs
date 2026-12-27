//! Buffers raw stdin input and splits it into complete key sequences.
//!
//! Port of `packages/tui/src/stdin-buffer.ts`. Input chunks can split escape
//! sequences (`\x1b` / `[<35` / `;20;5m`) or contain several concatenated
//! sequences; this buffer accumulates partial data and emits one [`Key`] per
//! complete sequence. Bracketed pastes are emitted as a single paste [`Key`].
//!
//! Timers are not owned by the buffer: after [`StdinBuffer::process`] the caller
//! asks [`StdinBuffer::pending_timeout`] how long to wait, and calls
//! [`StdinBuffer::on_timeout`] if no more input arrived in that time.

use std::sync::LazyLock;
use std::time::Duration;

use regex::Regex;

use crate::keys::Key;

const ESC: char = '\x1b';
const ESC_S: &str = "\x1b";
/// Default timeout for incomplete sequences.
pub const DEFAULT_SEQUENCE_TIMEOUT: Duration = Duration::from_millis(50);
/// Default timeout after a lone ESC.
pub const DEFAULT_ESCAPE_TIMEOUT: Duration =
    Duration::from_millis(if cfg!(windows) { 25 } else { 10 });
const PASTE_START: &str = "\x1b[200~";
const PASTE_END: &str = "\x1b[201~";

static TERMINAL_REPLY_HEADER: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^\x1b(?:\](?:1[01];|4;\d{1,3};|7501;\?)|P>\||_G(?:[a-z]=\d+,)*[a-z]=\d+;)")
        .unwrap()
});
static SGR_MOUSE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^<\d+;\d+;\d+[Mm]$").unwrap());
static KITTY_PRINTABLE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\x1b\[(\d+)(?::\d*)?(?::\d+)?u$").unwrap());

fn is_control_string(data: &str) -> bool {
    data.starts_with("\x1b]") || data.starts_with("\x1bP") || data.starts_with("\x1b_")
}

#[derive(PartialEq, Eq, Debug, Clone, Copy)]
enum Status {
    Complete,
    Incomplete,
    NotEscape,
}

fn is_complete_sequence(data: &str) -> Status {
    if !data.starts_with(ESC) {
        return Status::NotEscape;
    }
    if data.len() == 1 {
        return Status::Incomplete;
    }
    let after = &data[1..];
    if after.starts_with('[') {
        if after.starts_with("[M") {
            return if data.chars().count() >= 6 {
                Status::Complete
            } else {
                Status::Incomplete
            };
        }
        return is_complete_csi(data);
    }
    if after.starts_with(']') {
        return if data.ends_with("\x1b\\") || data.ends_with('\x07') {
            Status::Complete
        } else {
            Status::Incomplete
        };
    }
    if after.starts_with('P') || after.starts_with('_') {
        return if data.ends_with("\x1b\\") {
            Status::Complete
        } else {
            Status::Incomplete
        };
    }
    if after.starts_with('O') {
        return if after.chars().count() >= 2 {
            Status::Complete
        } else {
            Status::Incomplete
        };
    }
    Status::Complete
}

fn is_complete_csi(data: &str) -> Status {
    if data.chars().count() < 3 {
        return Status::Incomplete;
    }
    let payload = &data[2..];
    let last = match payload.chars().last() {
        Some(c) => c,
        None => return Status::Incomplete,
    };
    let code = last as u32;
    if (0x40..=0x7e).contains(&code) {
        if payload.starts_with('<') {
            if SGR_MOUSE.is_match(payload) {
                return Status::Complete;
            }
            if last == 'M' || last == 'm' {
                let inner = &payload[1..payload.len() - 1];
                let parts: Vec<&str> = inner.split(';').collect();
                if parts.len() == 3
                    && parts
                        .iter()
                        .all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
                {
                    return Status::Complete;
                }
            }
            return Status::Incomplete;
        }
        return Status::Complete;
    }
    Status::Incomplete
}

fn parse_unmodified_kitty_printable(seq: &str) -> Option<u32> {
    let c = KITTY_PRINTABLE.captures(seq)?;
    let cp: u32 = c.get(1)?.as_str().parse().ok()?;
    if cp >= 32 {
        Some(cp)
    } else {
        None
    }
}

/// Split a buffer into complete sequences plus an incomplete remainder.
fn extract_complete_sequences(buffer: &str) -> (Vec<String>, String) {
    let mut sequences = Vec::new();
    let mut pos = 0usize;
    while pos < buffer.len() {
        let remaining = &buffer[pos..];
        if remaining.starts_with(ESC) {
            let terminal_reply =
                is_control_string(remaining) && TERMINAL_REPLY_HEADER.is_match(remaining);
            // Byte offsets of char ends within `remaining`.
            let ends: Vec<usize> = remaining
                .char_indices()
                .map(|(i, c)| i + c.len_utf8())
                .collect();
            let starts: Vec<usize> = remaining.char_indices().map(|(i, _)| i).collect();
            let n = ends.len();
            let mut seq_end = 1usize; // number of chars
            let mut done = false;
            while seq_end <= n {
                let end_byte = ends[seq_end - 1];
                if terminal_reply && seq_end > 2 {
                    let ch = remaining[starts[seq_end - 1]..end_byte]
                        .chars()
                        .next()
                        .unwrap_or('\0');
                    if ch == '\x18' || ch == '\x1a' {
                        pos += end_byte;
                        done = true;
                        break;
                    }
                    if ch == ESC && seq_end < n && !remaining[end_byte..].starts_with('\\') {
                        pos += starts[seq_end - 1];
                        done = true;
                        break;
                    }
                }
                let candidate = &remaining[..end_byte];
                match is_complete_sequence(candidate) {
                    Status::Complete => {
                        if candidate == "\x1b\x1b" {
                            let next = remaining[end_byte..].chars().next();
                            if matches!(
                                next,
                                Some('[') | Some(']') | Some('O') | Some('P') | Some('_')
                            ) {
                                sequences.push(ESC_S.to_string());
                                pos += 1;
                                done = true;
                                break;
                            }
                        }
                        sequences.push(candidate.to_string());
                        pos += end_byte;
                        done = true;
                        break;
                    }
                    Status::Incomplete => seq_end += 1,
                    Status::NotEscape => {
                        sequences.push(candidate.to_string());
                        pos += end_byte;
                        done = true;
                        break;
                    }
                }
            }
            if !done {
                return (sequences, remaining.to_string());
            }
        } else {
            let c = remaining.chars().next().unwrap_or('\0');
            sequences.push(c.to_string());
            pos += c.len_utf8();
        }
    }
    (sequences, String::new())
}

/// Buffers stdin input and yields complete sequences as [`Key`]s.
#[derive(Debug)]
pub struct StdinBuffer {
    buffer: String,
    timeout: Duration,
    escape_timeout: Duration,
    paste_mode: bool,
    paste_buffer: String,
    paste_overflow: bool,
    paste_rejected: bool,
    pending_kitty_printable: Option<u32>,
    /// Incomplete UTF-8 bytes from a previous `process_bytes` call.
    utf8_remainder: Vec<u8>,
}

impl Default for StdinBuffer {
    fn default() -> Self {
        Self::new()
    }
}

impl StdinBuffer {
    pub fn new() -> Self {
        Self::with_timeouts(DEFAULT_SEQUENCE_TIMEOUT, DEFAULT_ESCAPE_TIMEOUT)
    }

    pub fn with_timeouts(timeout: Duration, escape_timeout: Duration) -> Self {
        StdinBuffer {
            buffer: String::new(),
            timeout,
            escape_timeout,
            paste_mode: false,
            paste_buffer: String::new(),
            paste_overflow: false,
            paste_rejected: false,
            pending_kitty_printable: None,
            utf8_remainder: Vec::new(),
        }
    }

    /// Feed raw bytes (as read from stdin). Handles UTF-8 split across reads and
    /// the legacy "single high byte = Meta" convention.
    pub fn process_bytes(&mut self, data: &[u8]) -> Vec<Key> {
        if self.utf8_remainder.is_empty()
            && data.len() == 1
            && data[0] > 127
            && !(0xc2..=0xf4).contains(&data[0])
        {
            let s = format!("\x1b{}", char::from(data[0] - 128));
            return self.process(&s);
        }
        let mut bytes = std::mem::take(&mut self.utf8_remainder);
        bytes.extend_from_slice(data);
        let (text, rest) = match std::str::from_utf8(&bytes) {
            Ok(s) => (s.to_string(), Vec::new()),
            Err(e) => {
                let valid = e.valid_up_to();
                match e.error_len() {
                    None => (
                        String::from_utf8_lossy(&bytes[..valid]).into_owned(),
                        bytes[valid..].to_vec(),
                    ),
                    Some(_) => (String::from_utf8_lossy(&bytes).into_owned(), Vec::new()),
                }
            }
        };
        self.utf8_remainder = rest;
        if text.is_empty() && !self.utf8_remainder.is_empty() {
            return Vec::new();
        }
        self.process(&text)
    }

    /// Feed a chunk of input; returns the complete events found.
    pub fn process(&mut self, data: &str) -> Vec<Key> {
        let mut out = Vec::new();
        self.process_into(data, &mut out);
        out
    }

    fn process_into(&mut self, data: &str, out: &mut Vec<Key>) {
        if data.is_empty() && self.buffer.is_empty() {
            self.emit_data("", out);
            return;
        }
        self.buffer.push_str(data);

        const LIMIT: usize = 16 * 1024 * 1024;
        let input = std::mem::take(&mut self.buffer);
        let mut rest = input.as_str();
        while !rest.is_empty() {
            if self.paste_mode {
                let end = rest.find(PASTE_END);
                let tail = if end.is_none() {
                    tail_of(rest, PASTE_END.len() - 1)
                } else {
                    ""
                };
                let content = &rest[..end.unwrap_or(rest.len() - tail.len())];
                if self.paste_buffer.len().saturating_add(content.len()) > LIMIT {
                    self.paste_overflow = true;
                    self.paste_buffer = String::new();
                }
                if !self.paste_overflow {
                    self.paste_buffer.push_str(content);
                }
                let Some(end) = end else {
                    self.buffer.push_str(tail);
                    return;
                };
                if self.paste_overflow {
                    self.paste_rejected = true;
                } else {
                    out.push(Key::paste(&self.paste_buffer));
                }
                self.paste_mode = false;
                self.paste_overflow = false;
                self.paste_buffer = String::new();
                rest = &rest[end + PASTE_END.len()..];
            } else {
                let start = rest.find(PASTE_START);
                let (seqs, remainder) =
                    extract_complete_sequences(&rest[..start.unwrap_or(rest.len())]);
                for s in seqs {
                    self.emit_data(&s, out);
                }
                let Some(start) = start else {
                    self.buffer = remainder;
                    return;
                };
                self.pending_kitty_printable = None;
                self.paste_mode = true;
                rest = &rest[start + PASTE_START.len()..];
            }
        }
    }

    pub fn take_paste_rejected(&mut self) -> bool {
        std::mem::take(&mut self.paste_rejected)
    }

    fn emit_data(&mut self, seq: &str, out: &mut Vec<Key>) {
        let mut chars = seq.chars();
        let raw_cp = match (chars.next(), chars.next()) {
            (Some(c), None) => Some(c as u32),
            _ => None,
        };
        if raw_cp.is_some() && raw_cp == self.pending_kitty_printable {
            self.pending_kitty_printable = None;
            return;
        }
        self.pending_kitty_printable = parse_unmodified_kitty_printable(seq);
        out.push(Key::new(seq));
    }

    /// How long to wait for more input before calling [`StdinBuffer::on_timeout`].
    /// `None` when nothing is pending (or a terminal reply is waiting for its terminator).
    pub fn pending_timeout(&self) -> Option<Duration> {
        if !self.utf8_remainder.is_empty() {
            return Some(self.timeout);
        }
        if self.paste_mode || self.buffer.is_empty() {
            return None;
        }
        if TERMINAL_REPLY_HEADER.is_match(&self.buffer) {
            return None;
        }
        Some(if self.buffer == ESC_S {
            self.escape_timeout
        } else {
            self.timeout
        })
    }

    /// Called when [`StdinBuffer::pending_timeout`] elapsed without new input: flushes
    /// the pending partial sequence (e.g. a lone ESC becomes the Escape key).
    pub fn on_timeout(&mut self) -> Vec<Key> {
        if self.utf8_remainder.len() == 1 {
            let byte = self.utf8_remainder.remove(0);
            return self.process(&format!("\x1b{}", char::from(byte - 128)));
        }
        self.utf8_remainder.clear();
        let mut out = Vec::new();
        for seq in self.flush() {
            if seq.chars().count() > 2 && is_control_string(&seq) {
                let split = seq
                    .char_indices()
                    .nth(2)
                    .map(|(i, _)| i)
                    .unwrap_or(seq.len());
                self.emit_data(&seq[..split], &mut out);
                let tail = seq[split..].to_string();
                self.process_into(&tail, &mut out);
            } else {
                self.emit_data(&seq, &mut out);
            }
        }
        out
    }

    /// Take the buffered partial input as raw sequences.
    pub fn flush(&mut self) -> Vec<String> {
        if self.buffer.is_empty() {
            return Vec::new();
        }
        self.pending_kitty_printable = None;
        vec![std::mem::take(&mut self.buffer)]
    }

    /// Reset all state.
    pub fn clear(&mut self) {
        self.buffer.clear();
        self.paste_mode = false;
        self.paste_buffer.clear();
        self.paste_overflow = false;
        self.paste_rejected = false;
        self.utf8_remainder.clear();
    }

    /// The buffered partial input.
    pub fn buffer(&self) -> &str {
        &self.buffer
    }
}

/// The last `n` chars (approximately; by chars) of `s`.
fn tail_of(s: &str, n: usize) -> &str {
    match s.char_indices().rev().nth(n - 1) {
        Some((i, _)) => &s[i..],
        None => s,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn raw(keys: &[Key]) -> Vec<String> {
        keys.iter().map(|k| k.raw().to_string()).collect()
    }

    #[test]
    fn splits_concatenated_sequences() {
        let mut b = StdinBuffer::new();
        let keys = b.process("a\x1b[A\x1b[1;5Cb\r");
        assert_eq!(raw(&keys), vec!["a", "\x1b[A", "\x1b[1;5C", "b", "\r"]);
        assert!(b.pending_timeout().is_none());
    }

    #[test]
    fn partial_sequences_are_buffered() {
        let mut b = StdinBuffer::new();
        assert!(b.process("\x1b").is_empty());
        assert_eq!(b.pending_timeout(), Some(DEFAULT_ESCAPE_TIMEOUT));
        assert!(b.process("[<35").is_empty());
        assert_eq!(b.pending_timeout(), Some(DEFAULT_SEQUENCE_TIMEOUT));
        let keys = b.process(";20;5m");
        assert_eq!(raw(&keys), vec!["\x1b[<35;20;5m"]);
    }

    #[test]
    fn lone_escape_flushes_on_timeout() {
        let mut b = StdinBuffer::new();
        assert!(b.process("\x1b").is_empty());
        let keys = b.on_timeout();
        assert_eq!(raw(&keys), vec!["\x1b"]);
        assert!(keys[0].is_escape());
    }

    #[test]
    fn alt_keys_and_double_escape() {
        let mut b = StdinBuffer::new();
        assert_eq!(raw(&b.process("\x1bb")), vec!["\x1bb"]);
        // WezTerm: raw ESC press followed by kitty release
        let keys = b.process("\x1b\x1b[27;1:3u");
        assert_eq!(raw(&keys), vec!["\x1b", "\x1b[27;1:3u"]);
    }

    #[test]
    fn repeated_and_oversize_paste() {
        let mut b = StdinBuffer::new();
        assert_eq!(
            b.process(&format!("{PASTE_START}x{PASTE_END}").repeat(10_000))
                .len(),
            10_000
        );
        b.process(PASTE_START);
        assert!(b.process(&"x".repeat(16 * 1024 * 1024 + 1)).is_empty());
        assert!(b.process("\r\x1b[20").is_empty());
        assert_eq!(raw(&b.process("1~a")), vec!["a"]);
        assert!(b.take_paste_rejected());
    }

    #[test]
    fn bracketed_paste_single_event() {
        let mut b = StdinBuffer::new();
        let keys = b.process("x\x1b[200~hello\nworld\x1b[201~y");
        assert_eq!(keys.len(), 3);
        assert_eq!(keys[0].raw(), "x");
        assert!(keys[1].is_paste());
        assert_eq!(keys[1].paste_text(), Some("hello\nworld"));
        assert_eq!(keys[2].raw(), "y");
    }

    #[test]
    fn paste_split_across_chunks() {
        let mut b = StdinBuffer::new();
        assert!(b.process("\x1b[200~abc").is_empty());
        assert!(b.process("def\x1b[20").is_empty());
        let keys = b.process("1~\r");
        assert_eq!(keys.len(), 2);
        assert_eq!(keys[0].paste_text(), Some("abcdef"));
        assert_eq!(keys[1].raw(), "\r");
    }

    #[test]
    fn kitty_printable_dedupe() {
        let mut b = StdinBuffer::new();
        let keys = b.process("\x1b[97ua");
        assert_eq!(raw(&keys), vec!["\x1b[97u"]);
    }

    #[test]
    fn utf8_split_and_high_byte() {
        let mut b = StdinBuffer::new();
        let bytes = "你".as_bytes();
        assert!(b.process_bytes(&bytes[..1]).is_empty());
        let keys = b.process_bytes(&bytes[1..]);
        assert_eq!(raw(&keys), vec!["你"]);
        assert!(b.process_bytes(&[b'a' + 128]).is_empty());
        let keys = b.on_timeout();
        assert_eq!(raw(&keys), vec!["\x1ba"]);
    }

    #[test]
    fn terminal_reply_waits_for_terminator() {
        let mut b = StdinBuffer::new();
        assert!(b.process("\x1b]11;rgb:0000/0000").is_empty());
        assert!(b.pending_timeout().is_none());
        let keys = b.process("/0000\x07");
        assert_eq!(raw(&keys), vec!["\x1b]11;rgb:0000/0000/0000\x07"]);
    }
}
