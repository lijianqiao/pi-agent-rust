//! Text measurement and layout helpers that understand ANSI escape sequences,
//! East Asian wide characters, emoji and grapheme clusters.
//!
//! Port of `packages/tui/src/utils.ts`.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::LazyLock;

use regex::Regex;
use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthChar;

/// Han, Hiragana, Katakana, Hangul and Bopomofo characters: a line may break between any two of them.
pub static CJK_BREAK_REGEX: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"[\p{Han}\p{Hiragana}\p{Katakana}\p{Hangul}\p{Bopomofo}]").unwrap()
});

/// CJK punctuation that separates prose from completions.
pub static CJK_PUNCTUATION_REGEX: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"[\p{P}&&[\p{Han}\p{Hiragana}\p{Katakana}\p{Hangul}\p{Bopomofo}]]|[，．：；！？（）［］｛｝“”‘’…—、。「」『』【】《》〈〉]")
        .unwrap()
});

/// ASCII punctuation used by word navigation.
pub static PUNCTUATION_REGEX: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"[(){}\[\]<>.,;:'"!?+\-=*/\\|&%^$#@~`]"#).unwrap());

/// Whether a character is whitespace (like JS `/\s/`).
pub fn is_whitespace_char(s: &str) -> bool {
    let mut chars = s.chars();
    match (chars.next(), chars.next()) {
        (Some(c), None) => c.is_whitespace() || c == '\u{feff}',
        _ => !s.is_empty() && s.chars().all(|c| c.is_whitespace()),
    }
}

/// Whether a character is ASCII punctuation.
pub fn is_punctuation_char(s: &str) -> bool {
    PUNCTUATION_REGEX.is_match(s)
}

/// Whether a string is a CJK character a line can break around.
pub fn is_cjk(s: &str) -> bool {
    !s.is_ascii() && CJK_BREAK_REGEX.is_match(s)
}

/// Whether a character separates autocomplete tokens (whitespace or CJK punctuation).
pub fn is_autocomplete_separator(c: char) -> bool {
    if c.is_whitespace() {
        return true;
    }
    if c.is_ascii() {
        return false;
    }
    let mut buf = [0u8; 4];
    CJK_PUNCTUATION_REGEX.is_match(c.encode_utf8(&mut buf))
}

fn is_printable_ascii(s: &str) -> bool {
    s.bytes().all(|b| (0x20..=0x7e).contains(&b))
}

/// Length in bytes of the ANSI/OSC/APC escape sequence starting at byte `pos`, or 0 if there is none.
pub fn ansi_code_length(s: &str, pos: usize) -> usize {
    let bytes = s.as_bytes();
    if pos >= bytes.len() || bytes[pos] != 0x1b {
        return 0;
    }
    let next = bytes.get(pos + 1).copied();
    match next {
        Some(b'[') => {
            // ECMA-48：参数字节在前，中间字节在后，首个终结字节即结束。
            let mut intermediate = false;
            for (j, &c) in bytes.iter().enumerate().skip(pos + 2) {
                match c {
                    0x30..=0x3f if !intermediate => {}
                    0x20..=0x2f => intermediate = true,
                    0x40..=0x7e => return j + 1 - pos,
                    _ => return 0,
                }
            }
            0
        }
        Some(b']') | Some(b'_') => {
            let mut j = pos + 2;
            while j < bytes.len() {
                let c = bytes[j];
                if c == 0x07 {
                    return j + 1 - pos;
                }
                if c == 0x1b && bytes.get(j + 1) == Some(&b'\\') {
                    return j + 2 - pos;
                }
                j += 1;
            }
            0
        }
        _ => 0,
    }
}

/// Extract the escape sequence at byte `pos`, if any.
pub fn extract_ansi_code(s: &str, pos: usize) -> Option<&str> {
    let len = ansi_code_length(s, pos);
    if len > 0 {
        Some(&s[pos..pos + len])
    } else {
        None
    }
}

fn simple_visible_width(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut width = 0;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if (0x20..=0x7e).contains(&b) {
            width += 1;
            i += 1;
        } else if b == b'\t' {
            width += 3;
            i += 1;
        } else if b == 0x1b {
            let len = ansi_code_length(s, i);
            if len == 0 {
                return None;
            }
            i += len;
        } else if b == 0xe2 {
            // U+2500..U+259F box drawing and block elements: E2 94 80 .. E2 96 9F
            let c = s[i..].chars().next()?;
            if ('\u{2500}'..='\u{259f}').contains(&c) {
                width += 1;
                i += c.len_utf8();
            } else {
                return None;
            }
        } else {
            return None;
        }
    }
    Some(width)
}

fn could_be_emoji(segment: &str) -> bool {
    let cp = match segment.chars().next() {
        Some(c) => c as u32,
        None => return false,
    };
    (0x1f000..=0x1fbff).contains(&cp)
        || (0x2300..=0x23ff).contains(&cp)
        || (0x2600..=0x27bf).contains(&cp)
        || (0x2b50..=0x2b55).contains(&cp)
        || segment.contains('\u{fe0f}')
        || segment.chars().count() > 1
}

fn is_emoji_cluster(segment: &str) -> bool {
    let mut chars = segment.chars();
    let first = match chars.next() {
        Some(c) => c,
        None => return false,
    };
    let cp = first as u32;
    if segment.contains('\u{fe0f}') {
        // Emoji presentation sequence (including keycaps such as "1\u{fe0f}\u{20e3}").
        return true;
    }
    let pictographic = (0x1f000..=0x1fbff).contains(&cp)
        || (0x2300..=0x23ff).contains(&cp)
        || (0x2600..=0x27bf).contains(&cp)
        || (0x2b50..=0x2b55).contains(&cp)
        || (0x1f1e6..=0x1f1ff).contains(&cp);
    if !pictographic {
        return false;
    }
    if first.width() == Some(2) {
        return true;
    }
    // ZWJ sequences and skin tone modifiers.
    segment
        .chars()
        .skip(1)
        .any(|c| c == '\u{200d}' || ('\u{1f3fb}'..='\u{1f3ff}').contains(&c))
}

fn is_zero_width_char(c: char) -> bool {
    if c.is_control() {
        return true;
    }
    matches!(c.width(), Some(0) | None)
}

fn east_asian_width(c: char) -> usize {
    if c.width() == Some(2) {
        2
    } else {
        1
    }
}

fn cluster_width(segment: &str) -> usize {
    if segment.chars().all(is_zero_width_char) {
        return 0;
    }
    if could_be_emoji(segment) && is_emoji_cluster(segment) {
        return 2;
    }
    let mut chars = segment.chars().skip_while(|c| is_zero_width_char(*c));
    let base = match chars.next() {
        Some(c) => c,
        None => return 0,
    };
    if ('\u{1f1e6}'..='\u{1f1ff}').contains(&base) {
        return 2;
    }
    let mut width = east_asian_width(base);
    for c in chars {
        let cp = c as u32;
        if (0xff00..=0xffef).contains(&cp) {
            width += east_asian_width(c);
        } else if c == '\u{0e33}' || c == '\u{0eb3}' {
            width += 1;
        } else if !is_zero_width_char(c) {
            width += c.width().unwrap_or(0);
        }
    }
    width
}

/// Terminal width of one grapheme cluster (tabs count as 3).
pub fn grapheme_width(segment: &str) -> usize {
    let bytes = segment.as_bytes();
    if bytes.len() == 1 {
        let b = bytes[0];
        if (0x20..=0x7e).contains(&b) {
            return 1;
        }
        if b == b'\t' {
            return 3;
        }
        return 0;
    }
    cluster_width(segment)
}

/// Iterate over the grapheme clusters of a text without escape sequences.
pub fn graphemes(s: &str) -> impl Iterator<Item = &str> {
    s.graphemes(true)
}

/// Grapheme clusters with their byte offsets.
pub fn grapheme_indices(s: &str) -> impl Iterator<Item = (usize, &str)> {
    s.grapheme_indices(true)
}

const WIDTH_CACHE_SIZE: usize = 4096;

thread_local! {
    static WIDTH_CACHE: RefCell<HashMap<String, usize>> = RefCell::new(HashMap::new());
}

/// Calculate the visible width of a string in terminal columns.
///
/// ANSI CSI styling, OSC (hyperlinks) and APC (cursor markers) sequences are ignored,
/// tabs count as 3 columns, wide CJK characters and emoji as 2.
pub fn visible_width(s: &str) -> usize {
    if s.is_empty() {
        return 0;
    }
    if let Some(w) = simple_visible_width(s) {
        return w;
    }
    if let Some(w) = WIDTH_CACHE.with(|c| c.borrow().get(s).copied()) {
        return w;
    }
    let clean = strip_terminal_sequences(s);
    let mut width = 0;
    for g in clean.graphemes(true) {
        width += grapheme_width(g);
    }
    WIDTH_CACHE.with(|c| {
        let mut c = c.borrow_mut();
        if c.len() >= WIDTH_CACHE_SIZE {
            c.clear();
        }
        c.insert(s.to_string(), width);
    });
    width
}

/// Remove ANSI, OSC and APC control sequences while preserving visible text.
pub fn strip_terminal_sequences(s: &str) -> String {
    if !s.contains('\x1b') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < s.len() {
        let len = ansi_code_length(s, i);
        if len > 0 {
            i += len;
            continue;
        }
        let c = s[i..].chars().next().unwrap();
        out.push(c);
        i += c.len_utf8();
    }
    out
}

/// Remove ANSI codes (alias of [`strip_terminal_sequences`]).
pub fn strip_ansi(s: &str) -> String {
    strip_terminal_sequences(s)
}

fn extract_ansi_codes(s: &str) -> String {
    let mut out = String::new();
    let mut i = 0;
    while let Some(off) = s[i..].find('\x1b') {
        let pos = i + off;
        let len = ansi_code_length(s, pos);
        if len > 0 {
            out.push_str(&s[pos..pos + len]);
            i = pos + len;
        } else {
            i = pos + 1;
        }
    }
    out
}

fn is_whitespace_token(token: &str) -> bool {
    let mut i = 0;
    while i < token.len() {
        let b = token.as_bytes()[i];
        if b == 0x1b {
            let len = ansi_code_length(token, i);
            if len == 0 {
                return false;
            }
            i += len;
            continue;
        }
        let c = token[i..].chars().next().unwrap();
        if !c.is_whitespace() {
            return false;
        }
        i += c.len_utf8();
    }
    true
}

/// Replace each run of C0 and C1 control characters with one space.
pub fn replace_control_characters(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_run = false;
    for c in s.chars() {
        let cp = c as u32;
        if cp <= 0x1f || (0x7f..=0x9f).contains(&cp) {
            if !in_run {
                out.push(' ');
                in_run = true;
            }
        } else {
            out.push(c);
            in_run = false;
        }
    }
    out
}

/// Normalize text for terminal output: decompose Thai/Lao AM vowels and expand visible tabs to 3 spaces.
pub fn normalize_terminal_output(s: &str) -> String {
    let needs_am = s.contains('\u{0e33}') || s.contains('\u{0eb3}');
    let needs_tab = s.contains('\t');
    if !needs_am && !needs_tab {
        return s.to_string();
    }
    let normalized: String = if needs_am {
        s.replace('\u{0e33}', "\u{0e4d}\u{0e32}")
            .replace('\u{0eb3}', "\u{0ecd}\u{0eb2}")
    } else {
        s.to_string()
    };
    if !needs_tab {
        return normalized;
    }
    let mut out = String::with_capacity(normalized.len() + 8);
    let mut i = 0;
    while i < normalized.len() {
        let len = ansi_code_length(&normalized, i);
        if len > 0 {
            out.push_str(&normalized[i..i + len]);
            i += len;
            continue;
        }
        let c = normalized[i..].chars().next().unwrap();
        if c == '\t' {
            out.push_str("   ");
        } else {
            out.push(c);
        }
        i += c.len_utf8();
    }
    out
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ActiveHyperlink {
    params: String,
    url: String,
    terminator: &'static str,
}

/// `Some(Some(link))` for an OSC 8 open, `Some(None)` for a close, `None` for other codes.
fn parse_osc8(code: &str) -> Option<Option<ActiveHyperlink>> {
    let body = code.strip_prefix("\x1b]8;")?;
    let (body, terminator) = if let Some(b) = body.strip_suffix('\x07') {
        (b, "\x07")
    } else {
        let b = body.strip_suffix("\x1b\\")?;
        (b, "\x1b\\")
    };
    let sep = body.find(';')?;
    let params = &body[..sep];
    let url = &body[sep + 1..];
    if url.is_empty() {
        return Some(None);
    }
    Some(Some(ActiveHyperlink {
        params: params.to_string(),
        url: url.to_string(),
        terminator,
    }))
}

fn format_osc8(h: &ActiveHyperlink) -> String {
    format!("\x1b]8;{};{}{}", h.params, h.url, h.terminator)
}

fn format_osc8_close(terminator: &str) -> String {
    format!("\x1b]8;;{terminator}")
}

fn active_osc8_close(prefix: &str) -> String {
    if !prefix.contains("\x1b]8;") {
        return String::new();
    }
    let mut active: Option<ActiveHyperlink> = None;
    let mut i = 0;
    while i < prefix.len() {
        let len = ansi_code_length(prefix, i);
        if len > 0 {
            if let Some(h) = parse_osc8(&prefix[i..i + len]) {
                active = h;
            }
            i += len;
        } else {
            i += prefix[i..]
                .chars()
                .next()
                .map(|c| c.len_utf8())
                .unwrap_or(1);
        }
    }
    active
        .map(|h| format_osc8_close(h.terminator))
        .unwrap_or_default()
}

/// Tracks active SGR attributes so styles can be re-opened after a line break.
#[derive(Default, Clone, Debug)]
pub struct AnsiCodeTracker {
    bold: bool,
    dim: bool,
    italic: bool,
    underline: bool,
    blink: bool,
    inverse: bool,
    hidden: bool,
    strikethrough: bool,
    fg: Option<String>,
    bg: Option<String>,
    hyperlink: Option<ActiveHyperlink>,
}

impl AnsiCodeTracker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed one escape sequence.
    pub fn process(&mut self, code: &str) {
        if let Some(h) = parse_osc8(code) {
            self.hyperlink = h;
            return;
        }
        if !code.ends_with('m') || !code.starts_with("\x1b[") {
            return;
        }
        let params = &code[2..code.len() - 1];
        if !params.bytes().all(|b| b.is_ascii_digit() || b == b';') {
            return;
        }
        if params.is_empty() || params == "0" {
            self.reset();
            return;
        }
        let parts: Vec<&str> = params.split(';').collect();
        let mut i = 0;
        while i < parts.len() {
            let code: i64 = parts[i].parse().unwrap_or(-1);
            if code == 38 || code == 48 {
                if parts.get(i + 1) == Some(&"5") && parts.get(i + 2).is_some() {
                    let color = format!("{};{};{}", parts[i], parts[i + 1], parts[i + 2]);
                    if code == 38 {
                        self.fg = Some(color);
                    } else {
                        self.bg = Some(color);
                    }
                    i += 3;
                    continue;
                } else if parts.get(i + 1) == Some(&"2") && parts.get(i + 4).is_some() {
                    let color = format!(
                        "{};{};{};{};{}",
                        parts[i],
                        parts[i + 1],
                        parts[i + 2],
                        parts[i + 3],
                        parts[i + 4]
                    );
                    if code == 38 {
                        self.fg = Some(color);
                    } else {
                        self.bg = Some(color);
                    }
                    i += 5;
                    continue;
                }
            }
            match code {
                0 => self.reset(),
                1 => self.bold = true,
                2 => self.dim = true,
                3 => self.italic = true,
                4 => self.underline = true,
                5 => self.blink = true,
                7 => self.inverse = true,
                8 => self.hidden = true,
                9 => self.strikethrough = true,
                21 => self.bold = false,
                22 => {
                    self.bold = false;
                    self.dim = false;
                }
                23 => self.italic = false,
                24 => self.underline = false,
                25 => self.blink = false,
                27 => self.inverse = false,
                28 => self.hidden = false,
                29 => self.strikethrough = false,
                39 => self.fg = None,
                49 => self.bg = None,
                c if (30..=37).contains(&c) || (90..=97).contains(&c) => {
                    self.fg = Some(c.to_string())
                }
                c if (40..=47).contains(&c) || (100..=107).contains(&c) => {
                    self.bg = Some(c.to_string())
                }
                _ => {}
            }
            i += 1;
        }
    }

    fn reset(&mut self) {
        let link = self.hyperlink.take();
        *self = AnsiCodeTracker::default();
        self.hyperlink = link;
    }

    /// Clear all state including the hyperlink.
    pub fn clear(&mut self) {
        *self = AnsiCodeTracker::default();
    }

    /// The escape sequences that re-open the active state.
    pub fn active_codes(&self) -> String {
        let mut codes: Vec<&str> = Vec::new();
        if self.bold {
            codes.push("1");
        }
        if self.dim {
            codes.push("2");
        }
        if self.italic {
            codes.push("3");
        }
        if self.underline {
            codes.push("4");
        }
        if self.blink {
            codes.push("5");
        }
        if self.inverse {
            codes.push("7");
        }
        if self.hidden {
            codes.push("8");
        }
        if self.strikethrough {
            codes.push("9");
        }
        if let Some(fg) = &self.fg {
            codes.push(fg);
        }
        if let Some(bg) = &self.bg {
            codes.push(bg);
        }
        let mut result = if codes.is_empty() {
            String::new()
        } else {
            format!("\x1b[{}m", codes.join(";"))
        };
        if let Some(h) = &self.hyperlink {
            result.push_str(&format_osc8(h));
        }
        result
    }

    /// The active background color code, if any.
    pub fn active_background_code(&self) -> String {
        self.bg
            .as_ref()
            .map(|b| format!("\x1b[{b}m"))
            .unwrap_or_default()
    }

    pub fn has_active_codes(&self) -> bool {
        self.bold
            || self.dim
            || self.italic
            || self.underline
            || self.blink
            || self.inverse
            || self.hidden
            || self.strikethrough
            || self.fg.is_some()
            || self.bg.is_some()
            || self.hyperlink.is_some()
    }

    /// Codes that close attributes which would bleed into padding at a line end.
    pub fn line_end_reset(&self) -> String {
        let mut r = String::new();
        if self.underline {
            r.push_str("\x1b[24m");
        }
        if self.strikethrough {
            r.push_str("\x1b[29m");
        }
        if let Some(h) = &self.hyperlink {
            r.push_str(&format_osc8_close(h.terminator));
        }
        r
    }

    /// Feed every escape sequence found in `text`.
    pub fn update_from_text(&mut self, text: &str) {
        let mut i = 0;
        while let Some(off) = text[i..].find('\x1b') {
            let pos = i + off;
            let len = ansi_code_length(text, pos);
            if len > 0 {
                self.process(&text[pos..pos + len]);
                i = pos + len;
            } else {
                i = pos + 1;
            }
        }
    }
}

/// The background color active at the end of an ANSI-styled string.
pub fn get_active_background_ansi(text: &str) -> String {
    let mut t = AnsiCodeTracker::new();
    t.update_from_text(text);
    t.active_background_code()
}

/// Split into word/space tokens, keeping ANSI codes attached to the next visible text.
fn split_into_tokens_with_ansi(text: &str) -> Vec<String> {
    #[derive(PartialEq, Clone, Copy)]
    enum Kind {
        Space,
        Word,
    }
    let mut tokens: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut pending = String::new();
    let mut kind: Option<Kind> = None;
    let mut i = 0;
    while i < text.len() {
        let len = ansi_code_length(text, i);
        if len > 0 {
            pending.push_str(&text[i..i + len]);
            i += len;
            continue;
        }
        // Visible text runs to the next escape sequence.
        let mut end = text.len();
        let mut search = i + 1;
        while let Some(off) = text.get(search..).and_then(|t| t.find('\x1b')) {
            let pos = search + off;
            if ansi_code_length(text, pos) > 0 {
                end = pos;
                break;
            }
            search = pos + 1;
        }
        let chunk = &text[i..end];
        let ascii = is_printable_ascii(chunk);
        for seg in chunk.graphemes(true) {
            let is_space = seg == " ";
            if !ascii && !is_space && CJK_BREAK_REGEX.is_match(seg) {
                if !current.is_empty() {
                    tokens.push(std::mem::take(&mut current));
                    kind = None;
                }
                let mut token = std::mem::take(&mut pending);
                token.push_str(seg);
                tokens.push(token);
                continue;
            }
            let seg_kind = if is_space { Kind::Space } else { Kind::Word };
            if !current.is_empty() && kind != Some(seg_kind) {
                tokens.push(std::mem::take(&mut current));
            }
            if !pending.is_empty() {
                current.push_str(&pending);
                pending.clear();
            }
            kind = Some(seg_kind);
            current.push_str(seg);
        }
        i = end;
    }
    if !pending.is_empty() {
        if !current.is_empty() {
            current.push_str(&pending);
        } else if let Some(last) = tokens.last_mut() {
            last.push_str(&pending);
        } else {
            current = pending;
        }
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    tokens
}

/// Wrap text to `width` columns, keeping active ANSI styles across line breaks.
///
/// Only wraps (no padding, no background). Each returned line is at most `width` visible columns.
pub fn wrap_text_with_ansi(text: &str, width: usize) -> Vec<String> {
    if text.is_empty() {
        return vec![String::new()];
    }
    let mut result: Vec<String> = Vec::new();
    let mut tracker = AnsiCodeTracker::new();
    let normalized = text.replace("\r\n", "\n").replace('\r', "\n");
    for input_line in normalized.split('\n') {
        let prefix = if result.is_empty() {
            String::new()
        } else {
            tracker.active_codes()
        };
        let line = format!("{prefix}{input_line}");
        result.extend(wrap_single_line(&line, width));
        tracker.update_from_text(input_line);
    }
    if result.is_empty() {
        vec![String::new()]
    } else {
        result
    }
}

fn wrap_single_line(line: &str, width: usize) -> Vec<String> {
    if line.is_empty() {
        return vec![String::new()];
    }
    if visible_width(line) <= width {
        return vec![line.to_string()];
    }
    let width = width.max(1);
    let mut wrapped: Vec<String> = Vec::new();
    let mut tracker = AnsiCodeTracker::new();
    let tokens = split_into_tokens_with_ansi(line);
    let mut current = String::new();
    let mut current_len = 0usize;

    for token in tokens {
        let token_len = visible_width(&token);
        let is_ws = is_whitespace_token(&token);

        if token_len > width && !is_ws {
            if !current.is_empty() {
                let mut l = current.trim_end().to_string();
                l.push_str(&tracker.line_end_reset());
                wrapped.push(l);
                current.clear();
                current_len = 0;
            }
            let broken = break_long_word(&token, width, &mut tracker);
            let n = broken.len();
            for (idx, piece) in broken.into_iter().enumerate() {
                if idx + 1 < n {
                    wrapped.push(piece);
                } else {
                    current_len = visible_width(&piece);
                    current = piece;
                }
            }
            continue;
        }

        let total = current_len + token_len;
        if total > width && current_len > 0 {
            let mut to_wrap = current.trim_end().to_string();
            if is_ws {
                to_wrap.push_str(&extract_ansi_codes(&token));
                tracker.update_from_text(&token);
            }
            to_wrap.push_str(&tracker.line_end_reset());
            wrapped.push(to_wrap);
            if is_ws {
                current = tracker.active_codes();
                current_len = 0;
                continue;
            }
            current = tracker.active_codes();
            current.push_str(&token);
            current_len = token_len;
        } else if is_ws && total > width && token.contains('\x1b') {
            current.push_str(&extract_ansi_codes(&token));
        } else {
            current.push_str(&token);
            current_len += token_len;
        }
        tracker.update_from_text(&token);
    }
    if !current.is_empty() {
        wrapped.push(current);
    }
    if wrapped.is_empty() {
        return vec![String::new()];
    }
    wrapped
        .into_iter()
        .map(|l| l.trim_end().to_string())
        .collect()
}

fn break_long_word(word: &str, width: usize, tracker: &mut AnsiCodeTracker) -> Vec<String> {
    let mut lines: Vec<String> = Vec::new();
    let mut current = tracker.active_codes();
    let mut current_width = 0usize;
    let mut i = 0;
    while i < word.len() {
        let len = ansi_code_length(word, i);
        if len > 0 {
            let code = &word[i..i + len];
            current.push_str(code);
            tracker.process(code);
            i += len;
            continue;
        }
        let mut end = i;
        while end < word.len() && ansi_code_length(word, end) == 0 {
            end += word[end..].chars().next().unwrap().len_utf8();
        }
        for g in word[i..end].graphemes(true) {
            let gw = visible_width(g);
            if current_width + gw > width {
                current.push_str(&tracker.line_end_reset());
                lines.push(std::mem::replace(&mut current, tracker.active_codes()));
                current_width = 0;
            }
            current.push_str(g);
            current_width += gw;
        }
        i = end;
    }
    if !current.is_empty() {
        lines.push(current);
    }
    if lines.is_empty() {
        vec![String::new()]
    } else {
        lines
    }
}

/// Pad `line` to `width` and apply a background function to the whole padded line.
pub fn apply_background_to_line(line: &str, width: usize, bg: &dyn Fn(&str) -> String) -> String {
    let pad = width.saturating_sub(visible_width(line));
    let mut padded = String::with_capacity(line.len() + pad);
    padded.push_str(line);
    padded.extend(std::iter::repeat_n(' ', pad));
    bg(&padded)
}

/// Pad a line with spaces up to `width` visible columns.
pub fn pad_to_width(line: &str, width: usize) -> String {
    let pad = width.saturating_sub(visible_width(line));
    let mut s = String::with_capacity(line.len() + pad);
    s.push_str(line);
    s.extend(std::iter::repeat_n(' ', pad));
    s
}

fn truncate_fragment(text: &str, max_width: usize) -> (String, usize) {
    if max_width == 0 || text.is_empty() {
        return (String::new(), 0);
    }
    if is_printable_ascii(text) {
        let clipped = &text[..text.len().min(max_width)];
        return (clipped.to_string(), clipped.len());
    }
    let mut result = String::new();
    let mut width = 0;
    let mut pending = String::new();
    let mut i = 0;
    while i < text.len() {
        let len = ansi_code_length(text, i);
        if len > 0 {
            pending.push_str(&text[i..i + len]);
            i += len;
            continue;
        }
        let mut end = i;
        while end < text.len() && ansi_code_length(text, end) == 0 {
            end += text[end..].chars().next().unwrap().len_utf8();
        }
        for g in text[i..end].graphemes(true) {
            let w = grapheme_width(g);
            if width + w > max_width {
                return (result, width);
            }
            result.push_str(&pending);
            pending.clear();
            result.push_str(g);
            width += w;
        }
        i = end;
    }
    (result, width)
}

fn finalize_truncated(
    prefix: &str,
    prefix_width: usize,
    ellipsis: &str,
    ellipsis_width: usize,
    max_width: usize,
    pad: bool,
) -> String {
    let reset = "\x1b[0m";
    let close = active_osc8_close(prefix);
    let mut result = String::with_capacity(prefix.len() + ellipsis.len() + 16);
    result.push_str(prefix);
    result.push_str(&close);
    result.push_str(reset);
    if !ellipsis.is_empty() {
        result.push_str(ellipsis);
        result.push_str(reset);
    }
    if pad {
        result.extend(std::iter::repeat_n(
            ' ',
            max_width.saturating_sub(prefix_width + ellipsis_width),
        ));
    }
    result
}

/// Truncate text to `max_width` visible columns, appending `ellipsis` when it was cut.
/// With `pad`, the result is padded with spaces to exactly `max_width`.
pub fn truncate_to_width(text: &str, max_width: usize, ellipsis: &str, pad: bool) -> String {
    if max_width == 0 {
        return String::new();
    }
    if text.is_empty() {
        return if pad {
            " ".repeat(max_width)
        } else {
            String::new()
        };
    }
    let ellipsis_width = visible_width(ellipsis);
    if ellipsis_width >= max_width {
        let text_width = visible_width(text);
        if text_width <= max_width {
            return if pad {
                pad_to_width(text, max_width)
            } else {
                text.to_string()
            };
        }
        let (clipped, w) = truncate_fragment(ellipsis, max_width);
        if w == 0 {
            return if pad {
                " ".repeat(max_width)
            } else {
                String::new()
            };
        }
        return finalize_truncated("", 0, &clipped, w, max_width, pad);
    }
    if is_printable_ascii(text) {
        if text.len() <= max_width {
            return if pad {
                pad_to_width(text, max_width)
            } else {
                text.to_string()
            };
        }
        let target = max_width - ellipsis_width;
        return finalize_truncated(
            &text[..target],
            target,
            ellipsis,
            ellipsis_width,
            max_width,
            pad,
        );
    }

    let target = max_width - ellipsis_width;
    let mut result = String::new();
    let mut pending = String::new();
    let mut visible_so_far = 0usize;
    let mut kept = 0usize;
    let mut keep_prefix = true;
    let mut overflowed = false;
    let mut i = 0;
    'outer: while i < text.len() {
        let len = ansi_code_length(text, i);
        if len > 0 {
            pending.push_str(&text[i..i + len]);
            i += len;
            continue;
        }
        let mut end = i;
        while end < text.len() && ansi_code_length(text, end) == 0 {
            end += text[end..].chars().next().unwrap().len_utf8();
        }
        for g in text[i..end].graphemes(true) {
            let w = grapheme_width(g);
            if keep_prefix && kept + w <= target {
                result.push_str(&pending);
                pending.clear();
                result.push_str(g);
                kept += w;
            } else {
                keep_prefix = false;
                pending.clear();
            }
            visible_so_far += w;
            if visible_so_far > max_width {
                overflowed = true;
                break 'outer;
            }
        }
        i = end;
    }
    if !overflowed {
        return if pad {
            let mut s = text.to_string();
            s.extend(std::iter::repeat_n(
                ' ',
                max_width.saturating_sub(visible_so_far),
            ));
            s
        } else {
            text.to_string()
        };
    }
    finalize_truncated(&result, kept, ellipsis, ellipsis_width, max_width, pad)
}

/// Extract a range of visible columns from a line. Handles ANSI codes and wide chars.
/// With `strict`, wide characters that would extend past the range are excluded.
pub fn slice_by_column(line: &str, start_col: usize, length: usize, strict: bool) -> String {
    slice_with_width(line, start_col, length, strict).0
}

/// Like [`slice_by_column`] but also returns the visible width of the result.
pub fn slice_with_width(
    line: &str,
    start_col: usize,
    length: usize,
    strict: bool,
) -> (String, usize) {
    if length == 0 {
        return (String::new(), 0);
    }
    let end_col = start_col + length;
    let mut result = String::new();
    let mut result_width = 0usize;
    let mut col = 0usize;
    let mut pending = String::new();
    let mut i = 0;
    while i < line.len() {
        let len = ansi_code_length(line, i);
        if len > 0 {
            let code = &line[i..i + len];
            if col >= start_col && col < end_col {
                result.push_str(&pending);
                pending.clear();
                result.push_str(code);
            } else if col < start_col && !code.starts_with("\x1b_") {
                pending.push_str(code);
            }
            i += len;
            continue;
        }
        let mut text_end = i;
        while text_end < line.len() && ansi_code_length(line, text_end) == 0 {
            text_end += line[text_end..].chars().next().unwrap().len_utf8();
        }
        let text = &line[i..text_end];
        if is_printable_ascii(text) {
            let from = start_col.saturating_sub(col);
            let to = text.len().min(end_col.saturating_sub(col));
            if to > from {
                result.push_str(&pending);
                pending.clear();
                result.push_str(&text[from..to]);
                result_width += to - from;
            }
            col += text.len();
            i = text_end;
            if col >= end_col {
                break;
            }
            continue;
        }
        for g in text.graphemes(true) {
            let w = grapheme_width(g);
            let in_range = col >= start_col && col < end_col;
            let fits = !strict || col + w <= end_col;
            if in_range && fits {
                result.push_str(&pending);
                pending.clear();
                result.push_str(g);
                result_width += w;
            }
            col += w;
            if col >= end_col {
                break;
            }
        }
        i = text_end;
        if col >= end_col {
            break;
        }
    }
    (result, result_width)
}

/// Result of [`extract_segments`].
#[derive(Debug, Default, Clone)]
pub struct Segments {
    pub before: String,
    pub before_width: usize,
    pub after: String,
    pub after_width: usize,
}

/// Extract the text before column `before_end` and the text in `[after_start, after_start + after_len)`
/// in a single pass. The "after" part inherits styling active before it. Used for overlay compositing.
pub fn extract_segments(
    line: &str,
    before_end: usize,
    after_start: usize,
    after_len: usize,
    strict_after: bool,
) -> Segments {
    let mut seg = Segments::default();
    let mut col = 0usize;
    let mut pending_before = String::new();
    let mut after_started = false;
    let after_end = after_start + after_len;
    let mut tracker = AnsiCodeTracker::new();
    let done = |col: usize| {
        if after_len == 0 {
            col >= before_end
        } else {
            col >= after_end
        }
    };
    let mut i = 0;
    while i < line.len() {
        let len = ansi_code_length(line, i);
        if len > 0 {
            let code = &line[i..i + len];
            tracker.process(code);
            if col < before_end {
                pending_before.push_str(code);
            } else if col >= after_start
                && col < after_end
                && (after_started || code.starts_with("\x1b_"))
            {
                seg.after.push_str(code);
            }
            i += len;
            continue;
        }
        let mut text_end = i;
        while text_end < line.len() && ansi_code_length(line, text_end) == 0 {
            text_end += line[text_end..].chars().next().unwrap().len_utf8();
        }
        for g in line[i..text_end].graphemes(true) {
            let w = grapheme_width(g);
            if col < before_end && col + w <= before_end {
                seg.before.push_str(&pending_before);
                pending_before.clear();
                seg.before.push_str(g);
                seg.before_width += w;
            } else if col >= after_start && col < after_end {
                let fits = !strict_after || col + w <= after_end;
                if fits {
                    if !after_started {
                        seg.after.push_str(&tracker.active_codes());
                        after_started = true;
                    }
                    seg.after.push_str(g);
                    seg.after_width += w;
                }
            }
            col += w;
            if done(col) {
                break;
            }
        }
        i = text_end;
        if done(col) {
            break;
        }
    }
    seg
}

/// Byte offset of the start of the grapheme before `pos` in `s`.
pub fn prev_grapheme_boundary(s: &str, pos: usize) -> usize {
    let before = &s[..pos];
    before
        .grapheme_indices(true)
        .next_back()
        .map(|(i, _)| i)
        .unwrap_or(0)
}

/// Byte offset of the end of the grapheme starting at `pos` in `s`.
pub fn next_grapheme_boundary(s: &str, pos: usize) -> usize {
    let after = &s[pos..];
    after
        .graphemes(true)
        .next()
        .map(|g| pos + g.len())
        .unwrap_or(s.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csi_ends_at_first_final_byte() {
        assert_eq!(ansi_code_length("\x1b[1Aroom", 0), 4);
        assert_eq!(visible_width("\x1b[1Aroom"), 4);
        assert_eq!(ansi_code_length("\x1b[?25l", 0), 6);
        assert_eq!(ansi_code_length("\x1b[2 q", 0), 5);
        for invalid in ["\x1b[1", "\x1b[2 1m", "\x1b[中文m"] {
            assert_eq!(ansi_code_length(invalid, 0), 0);
        }
    }

    #[test]
    fn width_ascii_cjk_emoji_ansi() {
        assert_eq!(visible_width("hello"), 5);
        assert_eq!(visible_width("你好"), 4);
        assert_eq!(visible_width("日本語abc"), 9);
        assert_eq!(visible_width("😀"), 2);
        assert_eq!(visible_width("👍🏽"), 2);
        assert_eq!(visible_width("👨‍👩‍👧"), 2);
        assert_eq!(visible_width("❤\u{fe0f}"), 2);
        assert_eq!(visible_width("\x1b[31mred\x1b[0m"), 3);
        assert_eq!(visible_width("\x1b]8;;http://x\x07link\x1b]8;;\x07"), 4);
        assert_eq!(visible_width("\x1b_pi:c\x07ab"), 2);
        assert_eq!(visible_width("a\tb"), 5);
        assert_eq!(visible_width("e\u{301}"), 1);
        assert_eq!(visible_width("─│┌"), 3);
        assert_eq!(visible_width("\x1b[1m中\x1b[22m"), 2);
        assert_eq!(visible_width("🇺🇸"), 2);
    }

    #[test]
    fn wrap_plain_words() {
        let lines = wrap_text_with_ansi("the quick brown fox jumps", 10);
        assert_eq!(lines, vec!["the quick", "brown fox", "jumps"]);
        for l in &lines {
            assert!(visible_width(l) <= 10);
        }
    }

    #[test]
    fn wrap_preserves_styles_across_lines() {
        let text = "\x1b[31mred words that wrap around\x1b[0m";
        let lines = wrap_text_with_ansi(text, 10);
        assert!(lines.len() >= 3);
        // Every continuation line re-opens the red foreground.
        for line in &lines[1..] {
            assert!(
                line.starts_with("\x1b[31m"),
                "line {line:?} should reopen style"
            );
        }
        for l in &lines {
            assert!(visible_width(l) <= 10);
        }
    }

    #[test]
    fn wrap_underline_closed_at_line_end() {
        let text = "\x1b[4munderlined text here\x1b[24m";
        let lines = wrap_text_with_ansi(text, 12);
        assert!(lines[0].ends_with("\x1b[24m"));
        assert!(lines[1].starts_with("\x1b[4m"));
    }

    #[test]
    fn wrap_newlines_carry_style() {
        let lines = wrap_text_with_ansi("\x1b[1mbold\nstill", 20);
        assert_eq!(lines.len(), 2);
        assert!(lines[1].starts_with("\x1b[1m"));
    }

    #[test]
    fn wrap_long_word_and_cjk() {
        let lines = wrap_text_with_ansi("abcdefghijklmnop", 5);
        assert_eq!(lines, vec!["abcde", "fghij", "klmno", "p"]);
        let lines = wrap_text_with_ansi("你好世界你好世界", 6);
        assert_eq!(lines, vec!["你好世", "界你好", "世界"]);
    }

    #[test]
    fn truncate_basic() {
        assert_eq!(
            truncate_to_width("hello world", 8, "...", false),
            "hello\x1b[0m...\x1b[0m"
        );
        assert_eq!(truncate_to_width("hi", 5, "...", true), "hi   ");
        assert_eq!(truncate_to_width("hello", 5, "...", false), "hello");
        let t = truncate_to_width("你好世界", 5, "…", false);
        assert_eq!(visible_width(&t), 5);
        let t = truncate_to_width("\x1b[31mredredred\x1b[0m", 5, "", false);
        assert_eq!(strip_terminal_sequences(&t), "redre");
    }

    #[test]
    fn slicing() {
        assert_eq!(slice_by_column("hello world", 6, 5, false), "world");
        assert_eq!(slice_by_column("你好世界", 2, 4, true), "好世");
        assert_eq!(slice_by_column("你好世界", 1, 2, true), "");
        assert_eq!(
            slice_by_column("\x1b[31mabc\x1b[0mdef", 2, 3, false),
            "\x1b[31mc\x1b[0mde"
        );
        let seg = extract_segments("\x1b[31mabcdefgh", 2, 5, 3, false);
        assert_eq!(seg.before, "\x1b[31mab");
        assert_eq!(seg.after, "\x1b[31mfgh");
    }

    #[test]
    fn control_chars_and_normalize() {
        assert_eq!(replace_control_characters("a\x1b\x07b\nc"), "a b c");
        assert_eq!(normalize_terminal_output("a\tb"), "a   b");
    }
}
