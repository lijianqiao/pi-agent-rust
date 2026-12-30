//! Multi-line text editor with word wrap, history, kill ring, undo, paste markers and autocomplete.
//! Port of `components/editor.ts`.
//!
//! Cursor columns are byte offsets into the logical line (always on char boundaries).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::LazyLock;

use regex::Regex;

use crate::autocomplete::{AutocompleteItem, AutocompleteProvider, AutocompleteSuggestions};
use crate::components::select_list::{SelectItem, SelectList, SelectListLayout, SelectListTheme};
use crate::keybindings::{get_keybindings, KeybindingsManager};
use crate::keys::{decode_printable_key, matches_key, Key};
use crate::kill_ring::KillRing;
use crate::style::{identity, StyleFn};
use crate::tui::{render_fake_cursor, Component, SizeHandle, CURSOR_MARKER};
use crate::undo_stack::UndoStack;
use crate::utils::{
    grapheme_indices, is_autocomplete_separator, is_whitespace_char, slice_by_column,
    visible_width, CJK_BREAK_REGEX,
};
use crate::word_navigation::{
    find_word_backward, find_word_forward, WordNavigationOptions, WordSegment,
};

use unicode_segmentation::UnicodeSegmentation;

/// Matches paste markers like `[paste #1 +123 lines]` or `[paste #2 1234 chars]`.
static PASTE_MARKER_REGEX: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\[paste #(\d+)( (\+\d+ lines|\d+ chars))?\]").unwrap());
static PASTE_MARKER_SINGLE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\[paste #(\d+)( (\+\d+ lines|\d+ chars))?\]$").unwrap());
static CSI_U_CTRL_REGEX: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\x1b\[(\d+);5u").unwrap());

const DEFAULT_AUTOCOMPLETE_TRIGGER_CHARACTERS: [char; 2] = ['@', '#'];
const TOKEN_WRAPPERS: [char; 5] = ['(', '[', '{', '<', '`'];

/// Whether a segment is a (merged) paste marker.
pub fn is_paste_marker(segment: &str) -> bool {
    segment.len() >= 10 && PASTE_MARKER_SINGLE.is_match(segment)
}

fn marker_spans(text: &str, valid_ids: &BTreeSet<u32>) -> Vec<(usize, usize)> {
    if valid_ids.is_empty() || !text.contains("[paste #") {
        return Vec::new();
    }
    PASTE_MARKER_REGEX
        .captures_iter(text)
        .filter_map(|c| {
            let id: u32 = c.get(1)?.as_str().parse().ok()?;
            let m = c.get(0)?;
            valid_ids.contains(&id).then_some((m.start(), m.end()))
        })
        .collect()
}

fn merge_marker_segments<'a, T>(
    text: &'a str,
    base: Vec<(usize, T)>,
    markers: &[(usize, usize)],
    make: impl Fn(&'a str) -> T,
) -> Vec<(usize, T)> {
    if markers.is_empty() {
        return base;
    }
    let mut result = Vec::with_capacity(base.len());
    let mut mi = 0;
    for (idx, seg) in base {
        while mi < markers.len() && markers[mi].1 <= idx {
            mi += 1;
        }
        match markers.get(mi) {
            Some(&(start, end)) if idx >= start && idx < end => {
                if idx == start {
                    result.push((start, make(&text[start..end])));
                }
            }
            _ => result.push((idx, seg)),
        }
    }
    result
}

/// Graphemes of `text` with valid paste markers merged into single atomic segments.
fn graphemes_with_markers<'a>(text: &'a str, valid_ids: &BTreeSet<u32>) -> Vec<(usize, &'a str)> {
    let base: Vec<(usize, &str)> = grapheme_indices(text).collect();
    let markers = marker_spans(text, valid_ids);
    merge_marker_segments(text, base, &markers, |s| s)
}

/// Word segments of `text` with valid paste markers merged.
fn words_with_markers<'a>(text: &'a str, valid_ids: &BTreeSet<u32>) -> Vec<WordSegment<'a>> {
    let base: Vec<(usize, WordSegment<'a>)> = text
        .split_word_bound_indices()
        .map(|(i, s)| {
            (
                i,
                WordSegment {
                    text: s,
                    is_word_like: s.chars().any(|c| c.is_alphanumeric()),
                },
            )
        })
        .collect();
    let markers = marker_spans(text, valid_ids);
    merge_marker_segments(text, base, &markers, |s| WordSegment {
        text: s,
        is_word_like: false,
    })
    .into_iter()
    .map(|(_, s)| s)
    .collect()
}

/// A chunk of a logical line for word-wrap layout (byte range in the line).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextChunk {
    pub text: String,
    pub start_index: usize,
    pub end_index: usize,
}

/// Split a line into word-wrapped chunks; wraps at word boundaries when possible, falling back to
/// grapheme-level wrapping for words longer than `max_width`.
pub fn word_wrap_line(line: &str, max_width: usize) -> Vec<TextChunk> {
    let segments: Vec<(usize, &str)> = grapheme_indices(line).collect();
    word_wrap_line_segmented(line, max_width, &segments)
}

fn word_wrap_line_segmented(
    line: &str,
    max_width: usize,
    segments: &[(usize, &str)],
) -> Vec<TextChunk> {
    if line.is_empty() || max_width == 0 {
        return vec![TextChunk {
            text: String::new(),
            start_index: 0,
            end_index: 0,
        }];
    }
    if visible_width(line) <= max_width {
        return vec![TextChunk {
            text: line.to_string(),
            start_index: 0,
            end_index: line.len(),
        }];
    }

    let mut chunks = Vec::new();
    let mut current_width = 0usize;
    let mut chunk_start = 0usize;
    let mut wrap_opp_index: Option<usize> = None;
    let mut wrap_opp_width = 0usize;

    for (i, &(char_index, grapheme)) in segments.iter().enumerate() {
        let g_width = visible_width(grapheme);
        let is_ws = !is_paste_marker(grapheme) && is_whitespace_char(grapheme);

        if current_width + g_width > max_width {
            match wrap_opp_index {
                Some(opp) if current_width - wrap_opp_width + g_width <= max_width => {
                    chunks.push(TextChunk {
                        text: line[chunk_start..opp].to_string(),
                        start_index: chunk_start,
                        end_index: opp,
                    });
                    chunk_start = opp;
                    current_width -= wrap_opp_width;
                }
                _ if chunk_start < char_index => {
                    chunks.push(TextChunk {
                        text: line[chunk_start..char_index].to_string(),
                        start_index: chunk_start,
                        end_index: char_index,
                    });
                    chunk_start = char_index;
                    current_width = 0;
                }
                _ => {}
            }
            wrap_opp_index = None;
        }

        if g_width > max_width {
            // 只有合并的粘贴标记可以继续分割。单个宽字素独占一行，保留原文的字节边界。
            if grapheme_indices(grapheme).nth(1).is_none() {
                chunk_start = char_index + grapheme.len();
                chunks.push(TextChunk {
                    text: grapheme.to_owned(),
                    start_index: char_index,
                    end_index: chunk_start,
                });
                current_width = 0;
                continue;
            }
            let sub = word_wrap_line(grapheme, max_width);
            for sc in &sub[..sub.len() - 1] {
                chunks.push(TextChunk {
                    text: sc.text.clone(),
                    start_index: char_index + sc.start_index,
                    end_index: char_index + sc.end_index,
                });
            }
            let last = sub.last().unwrap();
            chunk_start = char_index + last.start_index;
            current_width = visible_width(&last.text);
            wrap_opp_index = None;
            continue;
        }

        current_width += g_width;

        if let Some(&(next_index, next)) = segments.get(i + 1) {
            if is_ws && (is_paste_marker(next) || !is_whitespace_char(next)) {
                wrap_opp_index = Some(next_index);
                wrap_opp_width = current_width;
            } else if !is_ws && !is_whitespace_char(next) {
                let is_cjk = !is_paste_marker(grapheme) && CJK_BREAK_REGEX.is_match(grapheme);
                let next_cjk = !is_paste_marker(next) && CJK_BREAK_REGEX.is_match(next);
                if is_cjk || next_cjk {
                    wrap_opp_index = Some(next_index);
                    wrap_opp_width = current_width;
                }
            }
        }
    }

    if chunk_start < line.len() {
        chunks.push(TextChunk {
            text: line[chunk_start..].to_string(),
            start_index: chunk_start,
            end_index: line.len(),
        });
    }
    chunks
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
struct EditorState {
    lines: Vec<String>,
    cursor_line: usize,
    cursor_col: usize,
}

impl EditorState {
    fn empty() -> Self {
        EditorState {
            lines: vec![String::new()],
            cursor_line: 0,
            cursor_col: 0,
        }
    }
}

#[derive(Debug, Clone)]
struct EditorSnapshot {
    state: EditorState,
    pastes: BTreeMap<u32, String>,
    paste_counter: u32,
}

#[derive(Debug, Clone)]
struct VisualLine {
    logical_line: usize,
    start_col: usize,
    length: usize,
    text: String,
}

#[derive(Debug, Clone)]
struct VisualLayout {
    width: usize,
    lines: Vec<String>,
    paste_ids: BTreeSet<u32>,
    rows: Vec<VisualLine>,
    first_rows: Vec<usize>,
}

struct LayoutLine {
    text: String,
    cursor_pos: Option<usize>,
}

#[derive(Debug, Clone)]
struct RemovedTrigger {
    trigger: String,
    line: usize,
    col: usize,
    before: String,
    inserted: String,
}

#[derive(Debug, Clone)]
struct AutocompleteToken {
    line: usize,
    start: usize,
    before: String,
    text: String,
    prefix: String,
}

struct CompletionView {
    lines: Vec<String>,
    cursor_col: usize,
    trigger: Option<RemovedTrigger>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LastAction {
    Kill,
    Yank,
    TypeWord,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JumpDirection {
    Forward,
    Backward,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AutocompleteMode {
    Regular,
    Force,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ApplyResult {
    Applied,
    Stale,
    None,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConfirmResult {
    None,
    Applied,
    Submit,
}

/// Editor styling.
#[derive(Clone)]
pub struct EditorTheme {
    pub border_color: StyleFn,
    pub select_list: SelectListTheme,
}

impl Default for EditorTheme {
    fn default() -> Self {
        EditorTheme {
            border_color: identity(),
            select_list: SelectListTheme::default(),
        }
    }
}

/// Editor options.
#[derive(Debug, Clone, Copy)]
pub struct EditorOptions {
    pub padding_x: usize,
    pub autocomplete_max_visible: usize,
}

impl Default for EditorOptions {
    fn default() -> Self {
        EditorOptions {
            padding_x: 0,
            autocomplete_max_visible: 5,
        }
    }
}

/// Something that happened in an [`Editor`] (queued when no callback is set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EditorEvent {
    Submit(String),
}

fn create_scroll_border(direction: &str, hidden: usize, width: usize) -> String {
    let label = format!(" {direction} {hidden} more ");
    let label_width = visible_width(&label);
    if label_width + 2 <= width {
        let left = (width - label_width) / 2;
        return format!(
            "{}{}{}",
            "─".repeat(left),
            label,
            "─".repeat(width - left - label_width)
        );
    }
    let indicator = format!("─── {direction} {hidden} more ");
    let iw = visible_width(&indicator);
    if iw <= width {
        return format!("{indicator}{}", "─".repeat(width - iw));
    }
    let ellipsis = &"..."[..width.min(3)];
    let indicator_width = width - ellipsis.len();
    format!(
        "{}{}",
        slice_by_column(&indicator, 0, indicator_width, true),
        ellipsis
    )
}

fn normalize_text(text: &str) -> String {
    text.replace("\r\n", "\n")
        .replace('\r', "\n")
        .replace('\t', "    ")
}

fn floor_boundary(s: &str, mut i: usize) -> usize {
    i = i.min(s.len());
    while !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// Whether `text` (the text before the cursor) continues a symbol-based completion for `triggers`.
fn matches_trigger_context(text: &str, triggers: &[char]) -> bool {
    // Quoted `@"...` token: the last quote opens it, preceded by `@`, wrappers and a token boundary.
    if let Some(q) = text.rfind('"') {
        if q > 0 && text.as_bytes()[q - 1] == b'@' {
            let before = text[..q - 1].trim_end_matches(|c| TOKEN_WRAPPERS.contains(&c));
            if before
                .chars()
                .next_back()
                .is_none_or(is_autocomplete_separator)
            {
                return true;
            }
        }
    }
    // Unquoted token after the last separator.
    let token_start = text
        .char_indices()
        .rfind(|(_, c)| is_autocomplete_separator(*c))
        .map(|(i, c)| i + c.len_utf8())
        .unwrap_or(0);
    let token = &text[token_start..];
    for c in token.chars() {
        if triggers.contains(&c) {
            return true;
        }
        if !TOKEN_WRAPPERS.contains(&c) {
            break;
        }
    }
    false
}

/// The text from a removed trigger to the cursor: an unquoted path or an open quoted one.
fn is_removed_trigger_token(token: &str) -> bool {
    if let Some(rest) = token.strip_prefix('"') {
        if !rest.contains('"') {
            return true;
        }
    }
    !token.chars().any(is_autocomplete_separator)
}

/// Multi-line text editor component.
pub struct Editor {
    state: EditorState,
    focused: bool,
    theme: EditorTheme,
    padding_x: usize,
    last_width: usize,
    layout: Option<VisualLayout>,
    rendered_visible_line_count: usize,
    scroll_offset: usize,
    size: Option<SizeHandle>,
    terminal_rows: usize,
    /// Border color (can be changed dynamically).
    pub border_color: StyleFn,

    provider: Option<Box<dyn AutocompleteProvider>>,
    trigger_characters: Vec<char>,
    autocomplete_list: Option<SelectList>,
    autocomplete_items: Vec<AutocompleteItem>,
    autocomplete_mode: Option<AutocompleteMode>,
    autocomplete_prefix: String,
    autocomplete_token: Option<AutocompleteToken>,
    autocomplete_max_visible: usize,
    removed_trigger: Option<RemovedTrigger>,

    pastes: BTreeMap<u32, String>,
    paste_counter: u32,
    paste_buffer: String,
    is_in_paste: bool,

    history: Vec<String>,
    history_index: isize,
    history_draft: Option<EditorState>,

    kill_ring: KillRing,
    last_action: Option<LastAction>,
    jump_mode: Option<JumpDirection>,
    preferred_visual_col: Option<usize>,
    snapped_from_cursor_col: Option<usize>,
    undo_stack: UndoStack<EditorSnapshot>,

    /// Called with the submitted text (paste markers expanded, trimmed).
    pub on_submit: Option<super::TextCallback>,
    /// Called with the full text after every change.
    pub on_change: Option<super::TextCallback>,
    /// When set, Enter does not submit.
    pub disable_submit: bool,
    events: Vec<EditorEvent>,
    submit_error: Option<&'static str>,
}

impl Default for Editor {
    fn default() -> Self {
        Editor::new(EditorTheme::default(), EditorOptions::default())
    }
}

impl Editor {
    pub fn new(theme: EditorTheme, options: EditorOptions) -> Self {
        Editor {
            state: EditorState::empty(),
            focused: false,
            border_color: theme.border_color.clone(),
            theme,
            padding_x: options.padding_x,
            last_width: 80,
            layout: None,
            rendered_visible_line_count: 1,
            scroll_offset: 0,
            size: None,
            terminal_rows: 24,
            provider: None,
            trigger_characters: DEFAULT_AUTOCOMPLETE_TRIGGER_CHARACTERS.to_vec(),
            autocomplete_list: None,
            autocomplete_items: Vec::new(),
            autocomplete_mode: None,
            autocomplete_prefix: String::new(),
            autocomplete_token: None,
            autocomplete_max_visible: options.autocomplete_max_visible.clamp(3, 20),
            removed_trigger: None,
            pastes: BTreeMap::new(),
            paste_counter: 0,
            paste_buffer: String::new(),
            is_in_paste: false,
            history: Vec::new(),
            history_index: -1,
            history_draft: None,
            kill_ring: KillRing::new(),
            last_action: None,
            jump_mode: None,
            preferred_visual_col: None,
            snapped_from_cursor_col: None,
            undo_stack: UndoStack::new(),
            on_submit: None,
            on_change: None,
            disable_submit: false,
            events: Vec::new(),
            submit_error: None,
        }
    }

    // ---- configuration ------------------------------------------------------------------------------------------

    /// Track the terminal size (from [`crate::Tui::size_handle`]) for the max visible line count and paging.
    pub fn set_size_handle(&mut self, handle: SizeHandle) {
        self.size = Some(handle);
    }

    /// Set the terminal row count used when no size handle is set.
    pub fn set_terminal_rows(&mut self, rows: usize) {
        self.terminal_rows = rows;
    }

    fn rows(&self) -> usize {
        match &self.size {
            Some(h) => h.get().1 as usize,
            None => self.terminal_rows,
        }
    }

    fn max_visible_lines(&self) -> usize {
        (self.rows() * 3 / 10).max(5)
    }

    pub fn padding_x(&self) -> usize {
        self.padding_x
    }

    pub fn set_padding_x(&mut self, padding: usize) {
        self.padding_x = padding;
    }

    pub fn autocomplete_max_visible(&self) -> usize {
        self.autocomplete_max_visible
    }

    pub fn set_autocomplete_max_visible(&mut self, max_visible: usize) {
        self.autocomplete_max_visible = max_visible.clamp(3, 20);
    }

    pub fn theme(&self) -> &EditorTheme {
        &self.theme
    }

    pub fn set_theme(&mut self, theme: EditorTheme) {
        self.border_color = theme.border_color.clone();
        self.theme = theme;
    }

    pub fn set_autocomplete_provider(&mut self, provider: Box<dyn AutocompleteProvider>) {
        self.cancel_autocomplete();
        self.removed_trigger = None;
        let mut next = DEFAULT_AUTOCOMPLETE_TRIGGER_CHARACTERS.to_vec();
        for c in provider.trigger_characters() {
            if c == '/' || c.is_whitespace() || next.contains(&c) {
                continue;
            }
            next.push(c);
        }
        self.trigger_characters = next;
        self.provider = Some(provider);
    }

    pub fn clear_autocomplete_provider(&mut self) {
        self.cancel_autocomplete();
        self.removed_trigger = None;
        self.provider = None;
        self.trigger_characters = DEFAULT_AUTOCOMPLETE_TRIGGER_CHARACTERS.to_vec();
    }

    /// Add a prompt to history (most recent first; duplicates move to the front; max 100).
    pub fn add_to_history(&mut self, text: &str) {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return;
        }
        self.history.retain(|h| h != trimmed);
        self.history.insert(0, trimmed.to_string());
        self.history.truncate(100);
    }

    pub fn history(&self) -> &[String] {
        &self.history
    }

    /// Queued events (submissions) when no `on_submit` callback is set.
    pub fn take_events(&mut self) -> Vec<EditorEvent> {
        std::mem::take(&mut self.events)
    }

    pub fn is_focused(&self) -> bool {
        self.focused
    }

    pub fn is_in_jump_mode(&self) -> bool {
        self.jump_mode.is_some()
    }

    pub fn cancel_jump_mode(&mut self) {
        self.jump_mode = None;
    }

    pub fn is_showing_autocomplete(&self) -> bool {
        self.autocomplete_mode.is_some()
    }

    /// Items of the open autocomplete list.
    pub fn autocomplete_items(&self) -> &[AutocompleteItem] {
        if self.autocomplete_mode.is_some() {
            &self.autocomplete_items
        } else {
            &[]
        }
    }

    // ---- text access ----------------------------------------------------------------------------------------------

    pub fn text(&self) -> String {
        self.state.lines.join("\n")
    }

    /// Text with paste markers expanded to their content.
    pub fn expanded_text(&self) -> String {
        let text = self.text();
        self.expand_paste_markers(&text).unwrap_or(text)
    }

    pub fn lines(&self) -> Vec<String> {
        self.state.lines.clone()
    }

    /// `(line, col)` with col as a byte offset.
    pub fn cursor(&self) -> (usize, usize) {
        (self.state.cursor_line, self.state.cursor_col)
    }

    pub fn set_text(&mut self, text: &str) {
        self.cancel_jump_mode();
        self.cancel_autocomplete();
        self.last_action = None;
        self.exit_history_browsing();
        let normalized = normalize_text(text);
        if self.text() != normalized {
            self.push_undo_snapshot();
        }
        self.pastes.clear();
        self.paste_counter = 0;
        self.set_text_internal(&normalized, false);
    }

    /// Insert text at the cursor as one undo unit.
    pub fn insert_text_at_cursor(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        self.cancel_autocomplete();
        self.push_undo_snapshot();
        self.last_action = None;
        self.exit_history_browsing();
        self.insert_text_at_cursor_internal(text);
    }

    fn emit_change(&mut self) {
        if self.on_change.is_some() {
            let text = self.text();
            if let Some(cb) = self.on_change.as_mut() {
                cb(&text);
            }
        }
    }

    fn valid_paste_ids(&self) -> BTreeSet<u32> {
        self.pastes.keys().copied().collect()
    }

    fn graphemes<'a>(&self, text: &'a str) -> Vec<(usize, &'a str)> {
        graphemes_with_markers(text, &self.valid_paste_ids())
    }

    fn expand_paste_markers(&self, text: &str) -> Result<String, &'static str> {
        // 仅扫描编辑缓冲；粘贴正文中的字面标记、$1 等不再参与解释。
        const LIMIT: usize = 16 * 1024 * 1024;
        let mut out = String::new();
        let mut append = |s: &str| {
            if s.len() > LIMIT - out.len() {
                return Err("展开后的输入超过 16 MiB，请缩短草稿");
            }
            out.push_str(s);
            Ok(())
        };
        let mut pos = 0;
        for caps in PASTE_MARKER_REGEX.captures_iter(text) {
            let m = caps.get(0).unwrap();
            append(&text[pos..m.start()])?;
            let replacement = caps[1]
                .parse::<u32>()
                .ok()
                .filter(|_| !caps[1].starts_with('0'))
                .and_then(|id| self.pastes.get(&id));
            append(replacement.map_or(m.as_str(), String::as_str))?;
            pos = m.end();
        }
        append(&text[pos..])?;
        Ok(out)
    }

    fn current_line(&self) -> &str {
        self.state
            .lines
            .get(self.state.cursor_line)
            .map(String::as_str)
            .unwrap_or("")
    }

    fn set_cursor_col(&mut self, col: usize) {
        self.state.cursor_col = col;
        self.preferred_visual_col = None;
        self.snapped_from_cursor_col = None;
    }

    fn set_text_internal(&mut self, text: &str, cursor_at_start: bool) {
        self.removed_trigger = None;
        self.state.lines = text.split('\n').map(str::to_string).collect();
        if self.state.lines.is_empty() {
            self.state.lines.push(String::new());
        }
        self.state.cursor_line = if cursor_at_start {
            0
        } else {
            self.state.lines.len() - 1
        };
        let col = if cursor_at_start {
            0
        } else {
            self.current_line().len()
        };
        self.set_cursor_col(col);
        self.scroll_offset = 0;
        self.emit_change();
    }

    fn insert_text_at_cursor_internal(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        let normalized = normalize_text(text);
        let inserted: Vec<&str> = normalized.split('\n').collect();
        let line = self.current_line().to_string();
        let col = floor_boundary(&line, self.state.cursor_col);
        let (before, after) = line.split_at(col);
        let cl = self.state.cursor_line;
        if inserted.len() == 1 {
            self.state.lines[cl] = format!("{before}{normalized}{after}");
            self.set_cursor_col(col + normalized.len());
        } else {
            let last = inserted[inserted.len() - 1];
            let mut new_lines: Vec<String> = self.state.lines[..cl].to_vec();
            new_lines.push(format!("{before}{}", inserted[0]));
            new_lines.extend(
                inserted[1..inserted.len() - 1]
                    .iter()
                    .map(|s| s.to_string()),
            );
            new_lines.push(format!("{last}{after}"));
            new_lines.extend(self.state.lines[cl + 1..].iter().cloned());
            self.state.lines = new_lines;
            self.state.cursor_line += inserted.len() - 1;
            self.set_cursor_col(last.len());
        }
        self.emit_change();
    }

    // ---- history ----------------------------------------------------------------------------------------------------

    fn is_editor_empty(&self) -> bool {
        self.state.lines.len() == 1 && self.state.lines[0].is_empty()
    }

    fn is_on_first_visual_line(&mut self) -> bool {
        let w = self.last_width;
        self.ensure_layout(w);
        self.find_current_visual_line() == 0
    }

    fn is_on_last_visual_line(&mut self) -> bool {
        let w = self.last_width;
        self.ensure_layout(w);
        let rows = self.layout.as_ref().map(|l| l.rows.len()).unwrap_or(1);
        self.find_current_visual_line() + 1 == rows
    }

    fn navigate_history(&mut self, direction: isize) {
        self.last_action = None;
        if self.history.is_empty() {
            return;
        }
        let new_index = self.history_index - direction;
        if new_index < -1 || new_index >= self.history.len() as isize {
            return;
        }
        if self.history_index == -1 && new_index >= 0 {
            self.push_undo_snapshot();
            self.history_draft = Some(self.state.clone());
        }
        self.history_index = new_index;
        if self.history_index == -1 {
            match self.history_draft.take() {
                Some(draft) => {
                    self.state = draft;
                    self.preferred_visual_col = None;
                    self.snapped_from_cursor_col = None;
                    self.scroll_offset = 0;
                    self.emit_change();
                }
                None => self.set_text_internal("", false),
            }
        } else {
            let entry = self.history[self.history_index as usize].clone();
            self.set_text_internal(&entry, direction == -1);
        }
    }

    fn exit_history_browsing(&mut self) {
        self.history_index = -1;
        self.history_draft = None;
    }

    // ---- layout -----------------------------------------------------------------------------------------------------

    fn ensure_layout(&mut self, width: usize) {
        let ids = self.valid_paste_ids();
        if let Some(l) = &self.layout {
            if l.width == width && l.paste_ids == ids && l.lines == self.state.lines {
                return;
            }
        }
        let lines: Vec<String> = if self.state.lines.is_empty() {
            vec![String::new()]
        } else {
            self.state.lines.clone()
        };
        let mut rows = Vec::new();
        let mut first_rows = Vec::with_capacity(lines.len());
        let mut cache: BTreeMap<&str, Vec<TextChunk>> = BTreeMap::new();
        for (i, line) in lines.iter().enumerate() {
            let chunks = cache
                .entry(line.as_str())
                .or_insert_with(|| {
                    if visible_width(line) <= width {
                        vec![TextChunk {
                            text: line.clone(),
                            start_index: 0,
                            end_index: line.len(),
                        }]
                    } else {
                        let segs = graphemes_with_markers(line, &ids);
                        word_wrap_line_segmented(line, width, &segs)
                    }
                })
                .clone();
            first_rows.push(rows.len());
            for c in chunks {
                rows.push(VisualLine {
                    logical_line: i,
                    start_col: c.start_index,
                    length: c.end_index - c.start_index,
                    text: c.text,
                });
            }
        }
        self.layout = Some(VisualLayout {
            width,
            lines,
            paste_ids: ids,
            rows,
            first_rows,
        });
    }

    fn layout_rows(&self) -> &[VisualLine] {
        self.layout
            .as_ref()
            .map(|l| l.rows.as_slice())
            .unwrap_or(&[])
    }

    fn find_visual_line_at(&self, line: usize, col: usize) -> usize {
        let Some(layout) = &self.layout else { return 0 };
        let rows = &layout.rows;
        let Some(&first) = layout.first_rows.get(line) else {
            return rows.len().saturating_sub(1);
        };
        let mut row = first;
        while rows
            .get(row + 1)
            .is_some_and(|r| r.logical_line == line && r.start_col <= col)
        {
            row += 1;
        }
        row
    }

    fn find_current_visual_line(&self) -> usize {
        self.find_visual_line_at(self.state.cursor_line, self.state.cursor_col)
    }

    // ---- rendering --------------------------------------------------------------------------------------------------

    fn render_border(&self, direction: &str, width: usize, hidden: usize) -> String {
        let border = if hidden > 0 {
            create_scroll_border(direction, hidden, width)
        } else {
            "─".repeat(width)
        };
        (self.border_color)(&border)
    }

    fn render_editor(&mut self, width: usize) -> Vec<String> {
        let max_padding = width.saturating_sub(1) / 2;
        let padding_x = self.padding_x.min(max_padding);
        let content_width = width.saturating_sub(padding_x * 2).max(1);
        let layout_width = content_width
            .saturating_sub(if padding_x > 0 { 0 } else { 1 })
            .max(1);
        self.last_width = layout_width;
        self.ensure_layout(layout_width);
        let row_count = self.layout_rows().len();
        let max_visible = self.max_visible_lines();
        let cursor_row = self.find_current_visual_line();

        if cursor_row < self.scroll_offset {
            self.scroll_offset = cursor_row;
        } else if cursor_row >= self.scroll_offset + max_visible {
            self.scroll_offset = cursor_row + 1 - max_visible;
        }
        let max_scroll = row_count.saturating_sub(max_visible);
        self.scroll_offset = self.scroll_offset.min(max_scroll);

        let visible: Vec<LayoutLine> = {
            let rows = self.layout_rows();
            let end = (self.scroll_offset + max_visible).min(rows.len());
            (self.scroll_offset..end)
                .map(|index| {
                    let row = &rows[index];
                    if index != cursor_row {
                        LayoutLine {
                            text: row.text.clone(),
                            cursor_pos: None,
                        }
                    } else {
                        let pos = self
                            .state
                            .cursor_col
                            .saturating_sub(row.start_col)
                            .min(row.text.len());
                        LayoutLine {
                            text: row.text.clone(),
                            cursor_pos: Some(floor_boundary(&row.text, pos)),
                        }
                    }
                })
                .collect()
        };
        self.rendered_visible_line_count = visible.len();

        let mut result = Vec::with_capacity(visible.len() + 2);
        let left_padding = " ".repeat(padding_x);
        let right_padding = left_padding.clone();
        result.push(self.render_border("↑", width, self.scroll_offset));

        let marker = if self.focused { CURSOR_MARKER } else { "" };
        for ll in &visible {
            let mut display = ll.text.clone();
            let mut line_width = visible_width(&ll.text);
            let mut cursor_in_padding = false;
            if line_width > content_width {
                // 单列放不下宽字素，只替换显示，不改变编辑内容或光标索引。
                display = if ll.cursor_pos.is_some() {
                    format!("{marker}{}", render_fake_cursor("?"))
                } else {
                    "?".to_owned()
                };
                line_width = 1;
            } else if let Some(pos) = ll.cursor_pos {
                let (before, after) = ll.text.split_at(pos);
                if !after.is_empty() {
                    let first = self.graphemes(after).first().map(|(_, g)| *g).unwrap_or("");
                    let rest = &after[first.len()..];
                    display = format!("{before}{marker}{}{rest}", render_fake_cursor(first));
                } else if padding_x == 0 && line_width == content_width {
                    // 无处追加空格时，光标落在占满窄行的字素上。
                    display = format!("{marker}{}", render_fake_cursor(before));
                } else {
                    display = format!("{before}{marker}{}", render_fake_cursor(" "));
                    line_width += 1;
                    if line_width > content_width && padding_x > 0 {
                        cursor_in_padding = true;
                    }
                }
            }
            let padding = " ".repeat(content_width.saturating_sub(line_width));
            let rp = if cursor_in_padding {
                &right_padding[1..]
            } else {
                right_padding.as_str()
            };
            result.push(format!("{left_padding}{display}{padding}{rp}"));
        }

        let below = row_count.saturating_sub(self.scroll_offset + visible.len());
        result.push(self.render_border("↓", width, below));

        if self.autocomplete_mode.is_some() {
            if let Some(list) = self.autocomplete_list.as_mut() {
                for line in list.render(content_width) {
                    let pad = " ".repeat(content_width.saturating_sub(visible_width(&line)));
                    result.push(format!("{left_padding}{line}{pad}{right_padding}"));
                }
            }
        }
        result
    }

    // ---- input ------------------------------------------------------------------------------------------------------

    fn handle_data(&mut self, data: &str) {
        let kb = get_keybindings();

        if let Some(direction) = self.jump_mode {
            if kb.matches(data, "tui.editor.jumpForward")
                || kb.matches(data, "tui.editor.jumpBackward")
            {
                self.jump_mode = None;
                return;
            }
            let printable = decode_printable_key(data).or_else(|| {
                data.chars()
                    .next()
                    .filter(|c| *c as u32 >= 32)
                    .map(|_| data.to_string())
            });
            if let Some(p) = printable {
                self.jump_mode = None;
                self.jump_to_char(&p, direction);
                return;
            }
            self.jump_mode = None;
        }

        // Bracketed paste.
        let mut data = data.to_string();
        if data.contains("\x1b[200~") {
            self.is_in_paste = true;
            self.paste_buffer.clear();
            data = data.replacen("\x1b[200~", "", 1);
        }
        if self.is_in_paste {
            self.paste_buffer.push_str(&data);
            if let Some(end) = self.paste_buffer.find("\x1b[201~") {
                let content = self.paste_buffer[..end].to_string();
                let remaining = self.paste_buffer[end + 6..].to_string();
                self.paste_buffer.clear();
                self.is_in_paste = false;
                if !content.is_empty() {
                    self.handle_paste(&content);
                }
                if !remaining.is_empty() {
                    self.handle_data(&remaining);
                }
            }
            return;
        }
        let data = data.as_str();

        if kb.matches(data, "tui.input.copy") {
            return;
        }
        if kb.matches(data, "tui.editor.undo") {
            self.undo();
            return;
        }

        if self.autocomplete_mode.is_some() && self.autocomplete_list.is_some() {
            if kb.matches(data, "tui.select.cancel") {
                self.cancel_autocomplete();
                return;
            }
            if kb.matches(data, "tui.select.up")
                || kb.matches(data, "tui.select.down")
                || kb.matches(data, "tui.select.pageUp")
                || kb.matches(data, "tui.select.pageDown")
            {
                if let Some(list) = self.autocomplete_list.as_mut() {
                    list.handle_input(&Key::new(data));
                }
                return;
            }
            if kb.matches(data, "tui.input.tab") {
                if self.apply_selected_completion() == ApplyResult::Applied {
                    self.emit_change();
                }
                return;
            }
            if kb.matches(data, "tui.select.confirm")
                && self.confirm_autocomplete() == ConfirmResult::Applied
            {
                return;
            }
        }

        if kb.matches(data, "tui.input.tab") && self.autocomplete_mode.is_none() {
            self.handle_tab_completion();
            return;
        }

        if kb.matches(data, "tui.editor.deleteToLineEnd") {
            self.delete_to_end_of_line();
            return;
        }
        if kb.matches(data, "tui.editor.deleteToLineStart") {
            self.delete_to_start_of_line();
            return;
        }
        if kb.matches(data, "tui.editor.deleteWordBackward") {
            self.delete_word_backwards();
            return;
        }
        if kb.matches(data, "tui.editor.deleteWordForward") {
            self.delete_word_forward();
            return;
        }
        if kb.matches(data, "tui.editor.deleteCharBackward") {
            self.handle_backspace();
            return;
        }
        if kb.matches(data, "tui.editor.deleteCharForward") {
            self.handle_forward_delete();
            return;
        }
        if kb.matches(data, "tui.editor.yank") {
            self.yank();
            return;
        }
        if kb.matches(data, "tui.editor.yankPop") {
            self.yank_pop();
            return;
        }
        if kb.matches(data, "tui.editor.historyPrevious") {
            self.cancel_autocomplete();
            self.navigate_history(-1);
            return;
        }
        if kb.matches(data, "tui.editor.historyNext") {
            self.cancel_autocomplete();
            self.navigate_history(1);
            return;
        }
        if kb.matches(data, "tui.editor.cursorLineStart") {
            self.move_to_line_start();
            return;
        }
        if kb.matches(data, "tui.editor.cursorLineEnd") {
            self.move_to_line_end();
            return;
        }
        if kb.matches(data, "tui.editor.cursorWordLeft") {
            self.move_word_backwards();
            return;
        }
        if kb.matches(data, "tui.editor.cursorWordRight") {
            self.move_word_forwards();
            return;
        }

        if kb.matches(data, "tui.input.newLine")
            || (data.starts_with('\n') && data.len() > 1)
            || data == "\x1b\r"
            || data == "\x1b[13;2~"
            || (data.len() > 1 && data.contains('\x1b') && data.contains('\r'))
            || data == "\n"
        {
            if self.should_submit_on_backslash_enter(data, &kb) {
                self.handle_backspace();
                self.submit_value();
                return;
            }
            self.add_new_line();
            return;
        }

        if kb.matches(data, "tui.input.submit") {
            if self.disable_submit {
                return;
            }
            if self.state.cursor_col > 0
                && self
                    .current_line()
                    .as_bytes()
                    .get(self.state.cursor_col - 1)
                    == Some(&b'\\')
            {
                self.handle_backspace();
                self.add_new_line();
                return;
            }
            self.submit_value();
            return;
        }

        if kb.matches(data, "tui.editor.cursorUp") {
            let first = self.is_on_first_visual_line();
            if first
                && (self.is_editor_empty() || self.history_index > -1 || self.state.cursor_col == 0)
            {
                self.navigate_history(-1);
            } else if first {
                self.move_to_line_start();
            } else {
                self.move_cursor(-1, 0);
            }
            return;
        }
        if kb.matches(data, "tui.editor.cursorDown") {
            let last = self.is_on_last_visual_line();
            if self.history_index > -1 && last {
                self.navigate_history(1);
            } else if last {
                self.move_to_line_end();
            } else {
                self.move_cursor(1, 0);
            }
            return;
        }
        if kb.matches(data, "tui.editor.cursorRight") {
            self.move_cursor(0, 1);
            return;
        }
        if kb.matches(data, "tui.editor.cursorLeft") {
            self.move_cursor(0, -1);
            return;
        }
        if kb.matches(data, "tui.editor.pageUp") {
            self.page_scroll(-1);
            return;
        }
        if kb.matches(data, "tui.editor.pageDown") {
            self.page_scroll(1);
            return;
        }
        if kb.matches(data, "tui.editor.jumpForward") {
            self.jump_mode = Some(JumpDirection::Forward);
            return;
        }
        if kb.matches(data, "tui.editor.jumpBackward") {
            self.jump_mode = Some(JumpDirection::Backward);
            return;
        }
        if matches_key(data, "shift+space") {
            self.insert_character(" ", false);
            return;
        }
        if let Some(p) = decode_printable_key(data) {
            self.insert_character(&p, false);
            return;
        }
        if data.chars().next().is_some_and(|c| c as u32 >= 32) {
            self.insert_character(data, false);
        }
    }

    fn insert_character(&mut self, ch: &str, skip_undo_coalescing: bool) {
        self.exit_history_browsing();
        if !skip_undo_coalescing {
            if is_whitespace_char(ch) || self.last_action != Some(LastAction::TypeWord) {
                self.push_undo_snapshot();
            }
            self.last_action = Some(LastAction::TypeWord);
        }
        let cl = self.state.cursor_line;
        let col = floor_boundary(&self.state.lines[cl], self.state.cursor_col);
        self.state.lines[cl].insert_str(col, ch);
        self.set_cursor_col(col + ch.len());
        self.emit_change();

        if self.autocomplete_mode.is_none() {
            let first_char = ch.chars().next();
            if ch == "/" && self.is_at_start_of_message() {
                self.try_trigger_autocomplete(false);
            } else if first_char
                .is_some_and(|c| ch.chars().count() == 1 && self.trigger_characters.contains(&c))
            {
                if self.is_in_trigger_context() {
                    self.try_trigger_autocomplete(false);
                }
            } else if ch
                .chars()
                .any(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'))
                || CJK_BREAK_REGEX.is_match(ch)
            {
                let before = self.text_before_cursor();
                if self.is_in_slash_command_context(&before) || self.is_in_trigger_context() {
                    self.try_trigger_autocomplete(false);
                }
            }
        } else {
            self.update_autocomplete();
        }
    }

    fn text_before_cursor(&self) -> String {
        let line = self.current_line();
        line[..floor_boundary(line, self.state.cursor_col)].to_string()
    }

    fn handle_paste(&mut self, pasted: &str) {
        self.cancel_autocomplete();
        self.exit_history_browsing();
        self.last_action = None;
        self.push_undo_snapshot();

        let decoded = CSI_U_CTRL_REGEX.replace_all(pasted, |c: &regex::Captures| {
            let cp: u32 = c[1].parse().unwrap_or(0);
            if (97..=122).contains(&cp) {
                char::from_u32(cp - 96)
                    .map(String::from)
                    .unwrap_or_default()
            } else if (65..=90).contains(&cp) {
                char::from_u32(cp - 64)
                    .map(String::from)
                    .unwrap_or_default()
            } else {
                c[0].to_string()
            }
        });
        let clean = normalize_text(&decoded);
        let mut filtered: String = clean
            .chars()
            .filter(|c| *c == '\n' || *c as u32 >= 32)
            .collect();

        if filtered.starts_with(['/', '~', '.']) {
            let line = self.current_line();
            let col = floor_boundary(line, self.state.cursor_col);
            if let Some(prev) = line[..col].chars().next_back() {
                if prev.is_ascii_alphanumeric() || prev == '_' {
                    filtered.insert(0, ' ');
                }
            }
        }

        let line_count = filtered.split('\n').count();
        let total_chars = filtered.chars().count();
        if line_count > 10 || total_chars > 1000 {
            self.paste_counter += 1;
            let id = self.paste_counter;
            self.pastes.insert(id, filtered);
            let marker = if line_count > 10 {
                format!("[paste #{id} +{line_count} lines]")
            } else {
                format!("[paste #{id} {total_chars} chars]")
            };
            self.insert_text_at_cursor_internal(&marker);
            return;
        }
        self.insert_text_at_cursor_internal(&filtered);
    }

    fn add_new_line(&mut self) {
        self.cancel_autocomplete();
        self.exit_history_browsing();
        self.last_action = None;
        self.push_undo_snapshot();
        let cl = self.state.cursor_line;
        let col = floor_boundary(&self.state.lines[cl], self.state.cursor_col);
        let after = self.state.lines[cl].split_off(col);
        self.state.lines.insert(cl + 1, after);
        self.state.cursor_line += 1;
        self.set_cursor_col(0);
        self.emit_change();
    }

    fn should_submit_on_backslash_enter(&self, data: &str, kb: &KeybindingsManager) -> bool {
        if self.disable_submit || !matches_key(data, "enter") {
            return false;
        }
        let keys = kb.get_keys("tui.input.submit");
        if !keys
            .iter()
            .any(|k| k == "shift+enter" || k == "shift+return")
        {
            return false;
        }
        self.state.cursor_col > 0
            && self
                .current_line()
                .as_bytes()
                .get(self.state.cursor_col - 1)
                == Some(&b'\\')
    }

    /// 展开成功后才清空草稿，保留空白交给调用方按提交或恢复语义处理。
    pub fn take_expanded_text(&mut self) -> Result<String, &'static str> {
        let result = self.expand_paste_markers(&self.text())?;
        self.cancel_autocomplete();
        self.removed_trigger = None;
        self.state = EditorState::empty();
        self.layout = None;
        self.pastes.clear();
        self.paste_counter = 0;
        self.exit_history_browsing();
        self.scroll_offset = 0;
        self.undo_stack.clear();
        self.last_action = None;
        if let Some(cb) = self.on_change.as_mut() {
            cb("");
        }
        Ok(result)
    }

    pub fn take_submit_error(&mut self) -> Option<&'static str> {
        self.submit_error.take()
    }

    fn submit_value(&mut self) {
        let result = match self.take_expanded_text() {
            Ok(s) => s.trim().to_string(),
            Err(error) => {
                self.submit_error = Some(error);
                return;
            }
        };
        match self.on_submit.as_mut() {
            Some(cb) => cb(&result),
            None => self.events.push(EditorEvent::Submit(result)),
        }
    }

    fn retrigger_after_delete(&mut self) {
        if self.autocomplete_mode.is_some() {
            self.update_autocomplete();
        } else {
            let before = self.text_before_cursor();
            if self.is_in_slash_command_context(&before) || self.is_in_trigger_context() {
                self.try_trigger_autocomplete(false);
            }
        }
    }

    fn handle_backspace(&mut self) {
        self.exit_history_browsing();
        self.last_action = None;
        if self.state.cursor_col > 0 {
            self.push_undo_snapshot();
            let line = self.current_line().to_string();
            let col = floor_boundary(&line, self.state.cursor_col);
            let before_cursor = &line[..col];
            let last = self
                .graphemes(before_cursor)
                .last()
                .map(|(_, g)| g.to_string())
                .unwrap_or_default();
            let g_len = if last.is_empty() { 1 } else { last.len() };

            if let Some(caps) = PASTE_MARKER_SINGLE.captures(&last) {
                let target: u32 = caps[1].parse().unwrap_or(0);
                self.pastes.remove(&target);
                self.paste_counter = self.paste_counter.saturating_sub(1);
                let higher: Vec<u32> = self
                    .pastes
                    .keys()
                    .copied()
                    .filter(|id| *id > target)
                    .collect();
                for id in higher {
                    if let Some(v) = self.pastes.remove(&id) {
                        self.pastes.insert(id - 1, v);
                    }
                }
                for l in self.state.lines.iter_mut() {
                    *l = PASTE_MARKER_REGEX
                        .replace_all(l, |c: &regex::Captures| {
                            let x: u32 = c[1].parse().unwrap_or(0);
                            if x <= target {
                                c[0].to_string()
                            } else {
                                format!(
                                    "[paste #{}{}]",
                                    x - 1,
                                    c.get(2).map(|m| m.as_str()).unwrap_or("")
                                )
                            }
                        })
                        .into_owned();
                }
            }

            let cl = self.state.cursor_line;
            let line = self.state.lines[cl].clone();
            let start = floor_boundary(&line, col.saturating_sub(g_len));
            self.state.lines[cl] = format!("{}{}", &line[..start], &line[col.min(line.len())..]);
            self.set_cursor_col(start);
        } else if self.state.cursor_line > 0 {
            self.push_undo_snapshot();
            let cl = self.state.cursor_line;
            let current = self.state.lines.remove(cl);
            let prev_len = self.state.lines[cl - 1].len();
            self.state.lines[cl - 1].push_str(&current);
            self.state.cursor_line -= 1;
            self.set_cursor_col(prev_len);
        }
        self.emit_change();
        self.retrigger_after_delete();
    }

    fn handle_forward_delete(&mut self) {
        self.exit_history_browsing();
        self.last_action = None;
        let line = self.current_line().to_string();
        let col = floor_boundary(&line, self.state.cursor_col);
        let cl = self.state.cursor_line;
        if col < line.len() {
            self.push_undo_snapshot();
            let first_len = self
                .graphemes(&line[col..])
                .first()
                .map(|(_, g)| g.len())
                .unwrap_or(1);
            self.state.lines[cl] = format!("{}{}", &line[..col], &line[col + first_len..]);
        } else if cl + 1 < self.state.lines.len() {
            self.push_undo_snapshot();
            let next = self.state.lines.remove(cl + 1);
            self.state.lines[cl].push_str(&next);
        }
        self.emit_change();
        self.retrigger_after_delete();
    }

    // ---- cursor movement --------------------------------------------------------------------------------------------

    fn move_to_visual_line(&mut self, current_vl: usize, target_vl: usize) {
        let (cur, target, rows_len, is_last_source, is_last_target) = {
            let rows = self.layout_rows();
            let (Some(cur), Some(target)) =
                (rows.get(current_vl).cloned(), rows.get(target_vl).cloned())
            else {
                return;
            };
            let is_last_source = current_vl + 1 == rows.len()
                || rows.get(current_vl + 1).map(|r| r.logical_line) != Some(cur.logical_line);
            let is_last_target = target_vl + 1 == rows.len()
                || rows.get(target_vl + 1).map(|r| r.logical_line) != Some(target.logical_line);
            (cur, target, rows.len(), is_last_source, is_last_target)
        };

        let current_visual_col = match self.snapped_from_cursor_col {
            Some(snapped) => {
                let vl = self.find_visual_line_at(cur.logical_line, snapped);
                snapped.saturating_sub(self.layout_rows()[vl].start_col)
            }
            None => self.state.cursor_col.saturating_sub(cur.start_col),
        };
        let source_max = if is_last_source {
            cur.length
        } else {
            cur.length.saturating_sub(1)
        };
        let target_max = if is_last_target {
            target.length
        } else {
            target.length.saturating_sub(1)
        };
        let move_to = self.compute_vertical_move_column(current_visual_col, source_max, target_max);

        self.state.cursor_line = target.logical_line;
        let logical = self
            .state
            .lines
            .get(target.logical_line)
            .cloned()
            .unwrap_or_default();
        let target_col = (target.start_col + move_to).min(logical.len());
        self.state.cursor_col = floor_boundary(&logical, target_col);

        let segments: Vec<(usize, String)> = self
            .graphemes(&logical)
            .into_iter()
            .map(|(i, s)| (i, s.to_string()))
            .collect();
        for (index, seg) in segments {
            if index > self.state.cursor_col {
                break;
            }
            if seg.chars().count() <= 1 {
                continue;
            }
            if self.state.cursor_col < index + seg.len() {
                let is_continuation = index < target.start_col;
                let moving_down = target_vl > current_vl;
                if is_continuation && moving_down {
                    let seg_end = index + seg.len();
                    let mut next = target_vl + 1;
                    {
                        let rows = self.layout_rows();
                        while next < rows_len
                            && rows[next].logical_line == target.logical_line
                            && rows[next].start_col < seg_end
                        {
                            next += 1;
                        }
                    }
                    if next < rows_len {
                        self.move_to_visual_line(current_vl, next);
                        return;
                    }
                }
                self.snapped_from_cursor_col = Some(self.state.cursor_col);
                self.state.cursor_col = index;
                return;
            }
        }
        self.snapped_from_cursor_col = None;
    }

    fn compute_vertical_move_column(
        &mut self,
        current: usize,
        source_max: usize,
        target_max: usize,
    ) -> usize {
        let cursor_in_middle = current < source_max;
        let target_too_short = target_max < current;
        match self.preferred_visual_col {
            Some(preferred) if !cursor_in_middle => {
                if target_too_short || target_max < preferred {
                    target_max
                } else {
                    self.preferred_visual_col = None;
                    preferred
                }
            }
            _ => {
                if target_too_short {
                    self.preferred_visual_col = Some(current);
                    target_max
                } else {
                    self.preferred_visual_col = None;
                    current
                }
            }
        }
    }

    fn move_to_line_start(&mut self) {
        self.last_action = None;
        self.set_cursor_col(0);
    }

    fn move_to_line_end(&mut self) {
        self.last_action = None;
        let len = self.current_line().len();
        self.set_cursor_col(len);
    }

    fn move_cursor(&mut self, delta_line: isize, delta_col: isize) {
        self.last_action = None;
        let w = self.last_width;
        self.ensure_layout(w);
        let current_vl = self.find_current_visual_line();

        if delta_line != 0 {
            let target = current_vl as isize + delta_line;
            if target >= 0 && (target as usize) < self.layout_rows().len() {
                self.move_to_visual_line(current_vl, target as usize);
            }
        }

        if delta_col != 0 {
            let line = self.current_line().to_string();
            let col = floor_boundary(&line, self.state.cursor_col);
            if delta_col > 0 {
                if col < line.len() {
                    let len = self
                        .graphemes(&line[col..])
                        .first()
                        .map(|(_, g)| g.len())
                        .unwrap_or(1);
                    self.set_cursor_col(col + len);
                } else if self.state.cursor_line + 1 < self.state.lines.len() {
                    self.state.cursor_line += 1;
                    self.set_cursor_col(0);
                } else if let Some(vl) = self.layout_rows().get(current_vl) {
                    self.preferred_visual_col = Some(col.saturating_sub(vl.start_col));
                }
            } else if col > 0 {
                let len = self
                    .graphemes(&line[..col])
                    .last()
                    .map(|(_, g)| g.len())
                    .unwrap_or(1);
                self.set_cursor_col(col - len);
            } else if self.state.cursor_line > 0 {
                self.state.cursor_line -= 1;
                let len = self.current_line().len();
                self.set_cursor_col(len);
            }
        }

        if self.autocomplete_mode.is_some() {
            self.update_autocomplete();
        }
    }

    fn page_scroll(&mut self, direction: isize) {
        self.last_action = None;
        let page = self.max_visible_lines() as isize;
        let w = self.last_width;
        self.ensure_layout(w);
        let current = self.find_current_visual_line();
        let last = self.layout_rows().len().saturating_sub(1) as isize;
        let target = (current as isize + direction * page).clamp(0, last) as usize;
        self.move_to_visual_line(current, target);
    }

    fn word_nav(&self, forward: bool, line: &str, col: usize) -> usize {
        let ids = self.valid_paste_ids();
        let seg_ref: &dyn for<'a> Fn(&'a str) -> Vec<WordSegment<'a>> =
            &|t| words_with_markers(t, &ids);
        let atomic: &dyn Fn(&str) -> bool = &is_paste_marker;
        let opts = WordNavigationOptions {
            segment: Some(seg_ref),
            is_atomic: Some(atomic),
        };
        if forward {
            find_word_forward(line, col, &opts)
        } else {
            find_word_backward(line, col, &opts)
        }
    }

    fn move_word_backwards(&mut self) {
        self.last_action = None;
        if self.state.cursor_col == 0 {
            if self.state.cursor_line > 0 {
                self.state.cursor_line -= 1;
                let len = self.current_line().len();
                self.set_cursor_col(len);
            }
            return;
        }
        let line = self.current_line().to_string();
        let col = floor_boundary(&line, self.state.cursor_col);
        let pos = self.word_nav(false, &line, col);
        self.set_cursor_col(pos);
    }

    fn move_word_forwards(&mut self) {
        self.last_action = None;
        let line = self.current_line().to_string();
        if self.state.cursor_col >= line.len() {
            if self.state.cursor_line + 1 < self.state.lines.len() {
                self.state.cursor_line += 1;
                self.set_cursor_col(0);
            }
            return;
        }
        let col = floor_boundary(&line, self.state.cursor_col);
        let pos = self.word_nav(true, &line, col);
        self.set_cursor_col(pos);
    }

    fn jump_to_char(&mut self, ch: &str, direction: JumpDirection) {
        self.last_action = None;
        let forward = direction == JumpDirection::Forward;
        let n = self.state.lines.len();
        let mut idx = self.state.cursor_line as isize;
        while idx >= 0 && (idx as usize) < n {
            let line = &self.state.lines[idx as usize];
            let is_current = idx as usize == self.state.cursor_line;
            let found = if forward {
                let from = if is_current {
                    let c = self.state.cursor_col.min(line.len());
                    if c < line.len() {
                        floor_boundary(line, c)
                            + line[floor_boundary(line, c)..]
                                .chars()
                                .next()
                                .map_or(1, char::len_utf8)
                    } else {
                        line.len() + 1
                    }
                } else {
                    0
                };
                if from > line.len() {
                    None
                } else {
                    line[from..].find(ch).map(|i| i + from)
                }
            } else if is_current {
                if self.state.cursor_col == 0 {
                    None
                } else {
                    let c = floor_boundary(line, self.state.cursor_col);
                    // lastIndexOf(char, cursorCol - 1): match must start before the cursor.
                    let limit = (c + ch.len() - 1).min(line.len());
                    let limit = floor_boundary(line, limit);
                    line[..limit].rfind(ch).filter(|i| *i < c)
                }
            } else {
                line.rfind(ch)
            };
            if let Some(i) = found {
                self.state.cursor_line = idx as usize;
                self.set_cursor_col(i);
                return;
            }
            idx += if forward { 1 } else { -1 };
        }
    }

    // ---- kill ring --------------------------------------------------------------------------------------------------

    fn delete_to_start_of_line(&mut self) {
        self.exit_history_browsing();
        let line = self.current_line().to_string();
        let cl = self.state.cursor_line;
        let accumulate = self.last_action == Some(LastAction::Kill);
        if self.state.cursor_col > 0 {
            self.push_undo_snapshot();
            let col = floor_boundary(&line, self.state.cursor_col);
            self.kill_ring.push(&line[..col], true, accumulate);
            self.last_action = Some(LastAction::Kill);
            self.state.lines[cl] = line[col..].to_string();
            self.set_cursor_col(0);
        } else if cl > 0 {
            self.push_undo_snapshot();
            self.kill_ring.push("\n", true, accumulate);
            self.last_action = Some(LastAction::Kill);
            self.merge_with_previous_line();
        }
        self.emit_change();
    }

    fn merge_with_previous_line(&mut self) {
        let cl = self.state.cursor_line;
        let current = self.state.lines.remove(cl);
        let prev_len = self.state.lines[cl - 1].len();
        self.state.lines[cl - 1].push_str(&current);
        self.state.cursor_line -= 1;
        self.set_cursor_col(prev_len);
    }

    fn delete_to_end_of_line(&mut self) {
        self.exit_history_browsing();
        let line = self.current_line().to_string();
        let cl = self.state.cursor_line;
        let accumulate = self.last_action == Some(LastAction::Kill);
        let col = floor_boundary(&line, self.state.cursor_col);
        if col < line.len() {
            self.push_undo_snapshot();
            self.kill_ring.push(&line[col..], false, accumulate);
            self.last_action = Some(LastAction::Kill);
            self.state.lines[cl] = line[..col].to_string();
        } else if cl + 1 < self.state.lines.len() {
            self.push_undo_snapshot();
            self.kill_ring.push("\n", false, accumulate);
            self.last_action = Some(LastAction::Kill);
            let next = self.state.lines.remove(cl + 1);
            self.state.lines[cl].push_str(&next);
        }
        self.emit_change();
    }

    fn delete_word_backwards(&mut self) {
        self.exit_history_browsing();
        let line = self.current_line().to_string();
        let cl = self.state.cursor_line;
        if self.state.cursor_col == 0 {
            if cl > 0 {
                self.push_undo_snapshot();
                let accumulate = self.last_action == Some(LastAction::Kill);
                self.kill_ring.push("\n", true, accumulate);
                self.last_action = Some(LastAction::Kill);
                self.merge_with_previous_line();
            }
        } else {
            self.push_undo_snapshot();
            let was_kill = self.last_action == Some(LastAction::Kill);
            let col = floor_boundary(&line, self.state.cursor_col);
            let from = self.word_nav(false, &line, col);
            self.kill_ring.push(&line[from..col], true, was_kill);
            self.last_action = Some(LastAction::Kill);
            self.state.lines[cl] = format!("{}{}", &line[..from], &line[col..]);
            self.set_cursor_col(from);
        }
        self.emit_change();
    }

    fn delete_word_forward(&mut self) {
        self.exit_history_browsing();
        let line = self.current_line().to_string();
        let cl = self.state.cursor_line;
        let col = floor_boundary(&line, self.state.cursor_col);
        if col >= line.len() {
            if cl + 1 < self.state.lines.len() {
                self.push_undo_snapshot();
                let accumulate = self.last_action == Some(LastAction::Kill);
                self.kill_ring.push("\n", false, accumulate);
                self.last_action = Some(LastAction::Kill);
                let next = self.state.lines.remove(cl + 1);
                self.state.lines[cl].push_str(&next);
            }
        } else {
            self.push_undo_snapshot();
            let was_kill = self.last_action == Some(LastAction::Kill);
            let to = self.word_nav(true, &line, col);
            self.kill_ring.push(&line[col..to], false, was_kill);
            self.last_action = Some(LastAction::Kill);
            self.state.lines[cl] = format!("{}{}", &line[..col], &line[to..]);
            self.set_cursor_col(col);
        }
        self.emit_change();
    }

    fn yank(&mut self) {
        let Some(text) = self.kill_ring.peek().map(str::to_string) else {
            return;
        };
        self.push_undo_snapshot();
        self.insert_yanked_text(&text);
        self.last_action = Some(LastAction::Yank);
    }

    fn yank_pop(&mut self) {
        if self.last_action != Some(LastAction::Yank) || self.kill_ring.len() <= 1 {
            return;
        }
        self.push_undo_snapshot();
        self.delete_yanked_text();
        self.kill_ring.rotate();
        let text = self.kill_ring.peek().unwrap_or("").to_string();
        self.insert_yanked_text(&text);
        self.last_action = Some(LastAction::Yank);
    }

    fn insert_yanked_text(&mut self, text: &str) {
        self.exit_history_browsing();
        let parts: Vec<&str> = text.split('\n').collect();
        let cl = self.state.cursor_line;
        let line = self.current_line().to_string();
        let col = floor_boundary(&line, self.state.cursor_col);
        let (before, after) = line.split_at(col);
        if parts.len() == 1 {
            self.state.lines[cl] = format!("{before}{text}{after}");
            self.set_cursor_col(col + text.len());
        } else {
            self.state.lines[cl] = format!("{before}{}", parts[0]);
            for (i, p) in parts[1..parts.len() - 1].iter().enumerate() {
                self.state.lines.insert(cl + 1 + i, p.to_string());
            }
            let last_index = cl + parts.len() - 1;
            let last = parts[parts.len() - 1];
            self.state
                .lines
                .insert(last_index, format!("{last}{after}"));
            self.state.cursor_line = last_index;
            self.set_cursor_col(last.len());
        }
        self.emit_change();
    }

    fn delete_yanked_text(&mut self) {
        let Some(yanked) = self.kill_ring.peek().map(str::to_string) else {
            return;
        };
        if yanked.is_empty() {
            return;
        }
        let parts: Vec<&str> = yanked.split('\n').collect();
        let cl = self.state.cursor_line;
        if parts.len() == 1 {
            let line = self.current_line().to_string();
            let col = floor_boundary(&line, self.state.cursor_col);
            let start = col.saturating_sub(yanked.len());
            self.state.lines[cl] = format!("{}{}", &line[..start], &line[col..]);
            self.set_cursor_col(start);
        } else {
            let start_line = cl + 1 - parts.len();
            let start_col = self.state.lines[start_line]
                .len()
                .saturating_sub(parts[0].len());
            let after = self.state.lines[cl]
                [self.state.cursor_col.min(self.state.lines[cl].len())..]
                .to_string();
            let before = self.state.lines[start_line][..start_col].to_string();
            self.state
                .lines
                .splice(start_line..=cl, [format!("{before}{after}")]);
            self.state.cursor_line = start_line;
            self.set_cursor_col(start_col);
        }
        self.emit_change();
    }

    // ---- undo -------------------------------------------------------------------------------------------------------

    fn push_undo_snapshot(&mut self) {
        let bytes = self
            .state
            .lines
            .iter()
            .chain(self.pastes.values())
            .map(|s| s.len() + std::mem::size_of::<String>())
            .sum();
        self.undo_stack.push_owned(
            EditorSnapshot {
                state: self.state.clone(),
                pastes: self.pastes.clone(),
                paste_counter: self.paste_counter,
            },
            bytes,
        );
    }

    fn undo(&mut self) {
        self.exit_history_browsing();
        let Some(snapshot) = self.undo_stack.pop() else {
            return;
        };
        self.removed_trigger = None;
        self.state = snapshot.state;
        self.pastes = snapshot.pastes;
        self.paste_counter = snapshot.paste_counter;
        self.last_action = None;
        self.preferred_visual_col = None;
        self.emit_change();
    }

    // ---- autocomplete -----------------------------------------------------------------------------------------------

    fn is_slash_menu_allowed(&self) -> bool {
        self.state.cursor_line == 0
    }

    fn is_at_start_of_message(&self) -> bool {
        if !self.is_slash_menu_allowed() {
            return false;
        }
        let before = self.text_before_cursor();
        let t = before.trim();
        t.is_empty() || t == "/"
    }

    fn is_in_slash_command_context(&self, text_before: &str) -> bool {
        self.is_slash_menu_allowed() && text_before.trim_start().starts_with('/')
    }

    fn is_in_slash_command_name_context(&self, text_before: &str) -> bool {
        self.is_in_slash_command_context(text_before) && !text_before.trim_start().contains(' ')
    }

    fn is_in_trigger_context(&mut self) -> bool {
        let text = self.completion_text_before_cursor();
        matches_trigger_context(&text, &self.trigger_characters)
    }

    fn completion_text_before_cursor(&mut self) -> String {
        let view = self.completion_view();
        let line = view
            .lines
            .get(self.state.cursor_line)
            .map(String::as_str)
            .unwrap_or("");
        line[..floor_boundary(line, view.cursor_col)].to_string()
    }

    /// The lines and cursor column the provider sees (with a removed trigger put back while the cursor is in its token).
    fn completion_view(&mut self) -> CompletionView {
        let lines = self.state.lines.clone();
        let cursor_line = self.state.cursor_line;
        let cursor_col = self.state.cursor_col;
        let Some(trigger) = self.removed_trigger.clone() else {
            return CompletionView {
                lines,
                cursor_col,
                trigger: None,
            };
        };
        let line = lines.get(cursor_line).cloned().unwrap_or_default();
        let valid = trigger.line == cursor_line
            && cursor_col >= trigger.col
            && cursor_col <= line.len()
            && line.is_char_boundary(trigger.col)
            && line.is_char_boundary(cursor_col)
            && line.starts_with(&trigger.before)
            && {
                let token = &line[trigger.col..cursor_col];
                token.starts_with(&trigger.inserted) && is_removed_trigger_token(token)
            };
        if !valid {
            self.removed_trigger = None;
            return CompletionView {
                lines,
                cursor_col,
                trigger: None,
            };
        }
        let mut view_lines = lines;
        view_lines[cursor_line] = format!(
            "{}{}{}",
            trigger.before,
            trigger.trigger,
            &line[trigger.col..]
        );
        CompletionView {
            lines: view_lines,
            cursor_col: cursor_col + trigger.trigger.len(),
            trigger: Some(trigger),
        }
    }

    fn try_trigger_autocomplete(&mut self, explicit_tab: bool) {
        self.request_autocomplete(false, explicit_tab);
    }

    fn handle_tab_completion(&mut self) {
        if self.provider.is_none() {
            return;
        }
        let before = self.completion_text_before_cursor();
        if self.is_in_slash_command_name_context(&before) {
            self.request_autocomplete(false, true);
        } else {
            self.request_autocomplete(true, true);
        }
    }

    fn request_autocomplete(&mut self, force: bool, explicit_tab: bool) {
        if self.provider.is_none() {
            return;
        }
        let cursor_line = self.state.cursor_line;
        let view = self.completion_view();
        let provider = self.provider.as_ref().unwrap();
        if force
            && !provider.should_trigger_file_completion(&view.lines, cursor_line, view.cursor_col)
        {
            return;
        }
        let suggestions =
            provider.get_suggestions(&view.lines, cursor_line, view.cursor_col, force);
        let Some(suggestions) = suggestions.filter(|s| !s.items.is_empty()) else {
            self.cancel_autocomplete();
            return;
        };
        if force && explicit_tab && suggestions.items.len() == 1 {
            let item = suggestions.items[0].clone();
            self.insert_completion(&item, &suggestions.prefix);
            self.emit_change();
            return;
        }
        self.apply_autocomplete_suggestions(
            suggestions,
            if force {
                AutocompleteMode::Force
            } else {
                AutocompleteMode::Regular
            },
        );
    }

    fn best_match_index(items: &[AutocompleteItem], prefix: &str) -> Option<usize> {
        if prefix.is_empty() {
            return None;
        }
        let mut first_prefix = None;
        for (i, item) in items.iter().enumerate() {
            if item.value == prefix {
                return Some(i);
            }
            if first_prefix.is_none() && item.value.starts_with(prefix) {
                first_prefix = Some(i);
            }
        }
        first_prefix
    }

    fn apply_autocomplete_suggestions(
        &mut self,
        suggestions: AutocompleteSuggestions,
        mode: AutocompleteMode,
    ) {
        self.autocomplete_prefix = suggestions.prefix.clone();
        let view = self.completion_view();
        let line = view
            .lines
            .get(self.state.cursor_line)
            .cloned()
            .unwrap_or_default();
        let start = view.cursor_col.saturating_sub(suggestions.prefix.len());
        let start = floor_boundary(&line, start);
        let end = floor_boundary(&line, view.cursor_col);
        self.autocomplete_token = Some(AutocompleteToken {
            line: self.state.cursor_line,
            start,
            before: line[..start].to_string(),
            text: line[start..end].to_string(),
            prefix: suggestions.prefix.clone(),
        });
        let select_items: Vec<SelectItem> = suggestions
            .items
            .iter()
            .map(|i| SelectItem {
                value: i.value.clone(),
                label: i.label.clone(),
                description: i.description.clone(),
            })
            .collect();
        let layout = if suggestions.prefix.starts_with('/') {
            SelectListLayout {
                min_primary_column_width: Some(12),
                max_primary_column_width: Some(32),
                ..Default::default()
            }
        } else {
            SelectListLayout::default()
        };
        let mut list = SelectList::with_layout(
            select_items,
            self.autocomplete_max_visible,
            self.theme.select_list.clone(),
            layout,
        );
        if let Some(best) = Self::best_match_index(&suggestions.items, &suggestions.prefix) {
            list.set_selected_index(best);
        }
        self.autocomplete_list = Some(list);
        self.autocomplete_items = suggestions.items;
        self.autocomplete_mode = Some(mode);
    }

    fn insert_completion(&mut self, item: &AutocompleteItem, prefix: &str) {
        if self.provider.is_none() {
            return;
        }
        self.push_undo_snapshot();
        self.last_action = None;
        let view = self.completion_view();
        let cursor_line = self.state.cursor_line;
        let result = self.provider.as_ref().unwrap().apply_completion(
            &view.lines,
            cursor_line,
            view.cursor_col,
            item,
            prefix,
        );
        self.state.lines = result.lines.clone();
        if self.state.lines.is_empty() {
            self.state.lines.push(String::new());
        }
        self.state.cursor_line = result.cursor_line.min(self.state.lines.len() - 1);
        self.set_cursor_col(result.cursor_col);
        self.removed_trigger = None;

        let Some(start) = view.cursor_col.checked_sub(prefix.len()) else {
            return;
        };
        let mut start = start;
        let mut line = result.lines.get(cursor_line).cloned().unwrap_or_default();
        let mut cursor_col = result.cursor_col;
        let view_line = view
            .lines
            .get(cursor_line)
            .map(String::as_str)
            .unwrap_or("");
        if result.cursor_line != cursor_line
            || !view_line.is_char_boundary(start)
            || !line.starts_with(&view_line[..start])
        {
            return;
        }
        if let Some(shown) = &view.trigger {
            if shown.col < start && line.is_char_boundary(shown.col + shown.trigger.len()) {
                line = format!(
                    "{}{}",
                    &line[..shown.col],
                    &line[shown.col + shown.trigger.len()..]
                );
                start -= shown.trigger.len();
                cursor_col = cursor_col.saturating_sub(shown.trigger.len());
            }
        }
        if let Some(trigger) = &item.trigger {
            if !trigger.is_empty()
                && item.value.starts_with(trigger.as_str())
                && line
                    .get(start..)
                    .is_some_and(|rest| rest.starts_with(trigger.as_str()))
                && cursor_col >= start + trigger.len()
            {
                line = format!("{}{}", &line[..start], &line[start + trigger.len()..]);
                cursor_col -= trigger.len();
                let inserted_end = floor_boundary(
                    &line,
                    cursor_col.min(start + item.value.len() - trigger.len()),
                );
                self.removed_trigger = Some(RemovedTrigger {
                    trigger: trigger.clone(),
                    line: cursor_line,
                    col: start,
                    before: line[..start].to_string(),
                    inserted: line[start..inserted_end].to_string(),
                });
            }
        }
        self.state.lines[cursor_line] = line;
        self.set_cursor_col(cursor_col);
    }

    fn clear_autocomplete_ui(&mut self) {
        self.autocomplete_mode = None;
        self.autocomplete_list = None;
        self.autocomplete_items.clear();
        self.autocomplete_prefix.clear();
        self.autocomplete_token = None;
    }

    pub fn cancel_autocomplete(&mut self) {
        self.clear_autocomplete_ui();
    }

    fn current_autocomplete_prefix(&mut self) -> Option<String> {
        let token = self.autocomplete_token.clone()?;
        if self.state.cursor_line != token.line {
            return None;
        }
        let view = self.completion_view();
        let line = view.lines.get(token.line).map(String::as_str).unwrap_or("");
        if view.cursor_col < token.start
            || !line.starts_with(&token.before)
            || !line.is_char_boundary(view.cursor_col)
        {
            return None;
        }
        let text = &line[token.start..view.cursor_col];
        Some(if text == token.text {
            token.prefix
        } else {
            text.to_string()
        })
    }

    fn confirm_autocomplete(&mut self) -> ConfirmResult {
        let before = self.completion_text_before_cursor();
        let submits_command = self.autocomplete_prefix.starts_with('/')
            && self.is_in_slash_command_name_context(&before);
        match self.apply_selected_completion() {
            ApplyResult::None => ConfirmResult::None,
            ApplyResult::Stale => ConfirmResult::Applied,
            ApplyResult::Applied => {
                if submits_command {
                    ConfirmResult::Submit
                } else {
                    self.emit_change();
                    ConfirmResult::Applied
                }
            }
        }
    }

    fn apply_selected_completion(&mut self) -> ApplyResult {
        if self.autocomplete_mode.is_none() || self.provider.is_none() {
            return ApplyResult::None;
        }
        let Some(list) = &self.autocomplete_list else {
            return ApplyResult::None;
        };
        if list.selected_item().is_none() {
            return ApplyResult::None;
        }
        let Some(selected) = self.autocomplete_items.get(list.selected_index()).cloned() else {
            return ApplyResult::None;
        };
        let prefix = self.current_autocomplete_prefix();
        if let Some(p) = &prefix {
            self.insert_completion(&selected, p);
        }
        self.cancel_autocomplete();
        if prefix.is_some() {
            ApplyResult::Applied
        } else {
            ApplyResult::Stale
        }
    }

    fn update_autocomplete(&mut self) {
        let Some(mode) = self.autocomplete_mode else {
            return;
        };
        if self.provider.is_none() {
            return;
        }
        self.request_autocomplete(mode == AutocompleteMode::Force, false);
    }
}

impl Component for Editor {
    fn render(&mut self, width: usize) -> Vec<String> {
        self.render_editor(width)
    }

    fn handle_input(&mut self, key: &Key) -> bool {
        self.handle_data(key.raw());
        true
    }

    fn invalidate(&mut self) {
        self.layout = None;
    }

    fn set_focused(&mut self, focused: bool) {
        self.focused = focused;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autocomplete::{CombinedAutocompleteProvider, SlashCommand};
    use crate::utils::strip_ansi;
    use std::cell::RefCell;
    use std::rc::Rc;

    fn editor() -> Editor {
        let _g = crate::keys::KITTY_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        crate::keys::set_kitty_protocol_active(false);
        Editor::default()
    }

    fn typ(e: &mut Editor, s: &str) {
        for c in s.chars() {
            e.handle_input(&Key::new(c.to_string()));
        }
    }

    fn key(e: &mut Editor, k: &str) {
        e.handle_input(&Key::new(k));
    }

    #[test]
    fn typing_and_cursor_movement() {
        let mut e = editor();
        typ(&mut e, "hello world");
        assert_eq!(e.text(), "hello world");
        assert_eq!(e.cursor(), (0, 11));
        key(&mut e, "\x01"); // ctrl+a
        assert_eq!(e.cursor(), (0, 0));
        key(&mut e, "\x05"); // ctrl+e
        assert_eq!(e.cursor(), (0, 11));
        key(&mut e, "\x1bb"); // alt+b
        assert_eq!(e.cursor(), (0, 6));
        key(&mut e, "\x1b[D"); // left
        assert_eq!(e.cursor(), (0, 5));
        key(&mut e, "\x1bf"); // alt+f
        assert_eq!(e.cursor(), (0, 11));
        key(&mut e, "\x1b[H"); // home
        key(&mut e, "\x1b[C");
        assert_eq!(e.cursor(), (0, 1));
    }

    #[test]
    fn emoji_and_cjk_are_single_graphemes() {
        let mut e = editor();
        typ(&mut e, "a😀中");
        key(&mut e, "\x1b[D");
        assert_eq!(e.cursor(), (0, 5));
        key(&mut e, "\x7f"); // backspace deletes the emoji
        assert_eq!(e.text(), "a中");
        key(&mut e, "\x1b[3~"); // delete forward
        assert_eq!(e.text(), "a");
    }

    #[test]
    fn newline_and_submit() {
        let mut e = editor();
        typ(&mut e, "line1");
        key(&mut e, "\x1b[13;2u"); // shift+enter (kitty)
        typ(&mut e, "line2");
        assert_eq!(e.lines(), vec!["line1", "line2"]);
        key(&mut e, "\n"); // ctrl+j / LF
        assert_eq!(e.lines().len(), 3);
        key(&mut e, "\x7f");
        assert_eq!(e.lines().len(), 2);

        let submitted = Rc::new(RefCell::new(Vec::new()));
        let s = submitted.clone();
        e.on_submit = Some(Box::new(move |t| s.borrow_mut().push(t.to_string())));
        key(&mut e, "\r");
        assert_eq!(submitted.borrow().as_slice(), ["line1\nline2"]);
        assert_eq!(e.text(), "");

        // Backslash + Enter inserts a newline instead of submitting.
        e.on_submit = None;
        typ(&mut e, "a\\");
        key(&mut e, "\r");
        assert_eq!(e.lines(), vec!["a", ""]);
        assert!(e.take_events().is_empty());
        typ(&mut e, "b");
        key(&mut e, "\r");
        assert_eq!(e.take_events(), vec![EditorEvent::Submit("a\nb".into())]);

        e.disable_submit = true;
        typ(&mut e, "x");
        key(&mut e, "\r");
        assert_eq!(e.text(), "x");
    }

    #[test]
    fn kill_ring_and_yank() {
        let mut e = editor();
        typ(&mut e, "one two three");
        key(&mut e, "\x17"); // ctrl+w
        assert_eq!(e.text(), "one two ");
        key(&mut e, "\x17");
        assert_eq!(e.text(), "one ");
        key(&mut e, "\x19"); // ctrl+y yanks accumulated kill
        assert_eq!(e.text(), "one two three");
        key(&mut e, "\x01");
        key(&mut e, "\x0b"); // ctrl+k
        assert_eq!(e.text(), "");
        typ(&mut e, "x ");
        key(&mut e, "\x15"); // ctrl+u
        assert_eq!(e.text(), "");
        key(&mut e, "\x19");
        assert_eq!(e.text(), "x ");
        key(&mut e, "\x1by"); // alt+y cycles
        assert_eq!(e.text(), "one two three");
    }

    #[test]
    fn undo_coalesces_words() {
        let mut e = editor();
        typ(&mut e, "hello world");
        key(&mut e, "\x1f"); // ctrl+- (legacy ctrl+_)
        assert_eq!(e.text(), "hello");
        key(&mut e, "\x1f");
        assert_eq!(e.text(), "");
        typ(&mut e, "abc");
        key(&mut e, "\x7f");
        assert_eq!(e.text(), "ab");
        key(&mut e, "\x1f");
        assert_eq!(e.text(), "abc");
    }

    #[test]
    fn history_navigation() {
        let mut e = editor();
        e.add_to_history("first");
        e.add_to_history("second");
        e.add_to_history("first");
        assert_eq!(e.history(), ["first", "second"]);
        key(&mut e, "\x1b[A");
        assert_eq!(e.text(), "first");
        key(&mut e, "\x1b[A");
        assert_eq!(e.text(), "second");
        key(&mut e, "\x1b[B");
        assert_eq!(e.text(), "first");
        key(&mut e, "\x1b[B");
        assert_eq!(e.text(), "");
    }

    #[test]
    fn batch_41_paste_expansion_does_not_interpret_inserted_content() {
        let mut e = editor();
        let first = format!("{} [paste #2] $1", "x".repeat(1200));
        let second = "y".repeat(1200);
        e.handle_input(&Key::paste(&first));
        e.handle_input(&Key::paste(&second));
        let expected = format!("{first}{second}");
        assert_eq!(e.expanded_text(), expected);
        key(&mut e, "\r");
        assert_eq!(e.take_events(), [EditorEvent::Submit(expected)]);
    }

    #[test]
    fn batch_41_oversized_expansion_keeps_draft_and_emits_no_submission() {
        let mut e = editor();
        e.pastes.insert(1, "x".repeat(1024 * 1024));
        e.insert_text_at_cursor(&"[paste #1]".repeat(17));
        let draft = e.text();
        key(&mut e, "\r");
        assert!(e.take_events().is_empty());
        assert_eq!(e.text(), draft);
    }

    #[test]
    fn large_paste_becomes_marker() {
        let mut e = editor();
        let content: String = (0..20)
            .map(|i| format!("line {i}"))
            .collect::<Vec<_>>()
            .join("\n");
        e.handle_input(&Key::paste(&content));
        assert_eq!(e.text(), "[paste #1 +20 lines]");
        assert_eq!(e.expanded_text(), content);
        // Backspace removes the whole marker.
        key(&mut e, "\x7f");
        assert_eq!(e.text(), "");

        // Small paste is inserted inline with tabs expanded.
        e.handle_input(&Key::paste("a\tb\r\nc"));
        assert_eq!(e.lines(), vec!["a    b", "c"]);

        // Submit expands markers.
        e.set_text("");
        e.handle_input(&Key::paste(&"x".repeat(1200)));
        assert_eq!(e.text(), "[paste #1 1200 chars]");
        key(&mut e, "\r");
        assert_eq!(e.take_events(), vec![EditorEvent::Submit("x".repeat(1200))]);
    }

    #[test]
    fn batch_14_single_column_preserves_graphemes_and_byte_offsets() {
        let line = "中a👩‍💻好e\u{301}🌊";
        let chunks = word_wrap_line(line, 1);
        assert_eq!(chunks.len(), line.graphemes(true).count());
        for (chunk, (offset, g)) in chunks.iter().zip(grapheme_indices(line)) {
            assert_eq!(
                (chunk.start_index, chunk.end_index),
                (offset, offset + g.len())
            );
            assert_eq!(chunk.text, g);
        }
        let line = "中[paste #1 +12 lines]🌊";
        let segs = graphemes_with_markers(line, &BTreeSet::from([1]));
        let chunks = word_wrap_line_segmented(line, 1, &segs);
        assert_eq!(
            chunks.iter().map(|c| c.text.as_str()).collect::<String>(),
            line
        );
        assert!(chunks.iter().all(|c| c.text.graphemes(true).count() == 1));
    }

    #[test]
    fn batch_14_narrow_cursor_and_render_stay_inside_viewport() {
        let mut e = editor();
        e.set_focused(true);
        for line in ["a", "界", "👩‍💻a好", "e\u{301}🌊"] {
            e.set_text(line);
            for width in [1, 2, 3, 1, 12] {
                let lines = e.render(width);
                assert!(
                    lines.iter().all(|l| visible_width(l) <= width),
                    "{width}: {lines:?}"
                );
                assert!(lines.iter().any(|l| l.contains(CURSOR_MARKER)));
                assert_eq!(e.text(), line);
            }
        }
    }

    #[test]
    fn word_wrap_and_render() {
        let mut e = editor();
        e.set_focused(true);
        typ(&mut e, "the quick brown fox jumps");
        let lines = e.render(12);
        let plain: Vec<String> = lines.iter().map(|l| strip_ansi(l)).collect();
        assert_eq!(plain[0], "─".repeat(12));
        assert_eq!(plain[1], "the quick   ");
        assert_eq!(plain[2], "brown fox   ");
        assert_eq!(plain[3], "jumps       ");
        assert_eq!(plain.last().unwrap(), &"─".repeat(12));
        assert!(lines[3].contains(CURSOR_MARKER));
        for l in &lines {
            assert!(visible_width(l) <= 12, "{l:?}");
        }

        // Up moves between visual rows keeping the column.
        key(&mut e, "\x1b[A");
        assert_eq!(e.cursor(), (0, 15));

        let chunks = word_wrap_line("中文字符测试", 5);
        assert_eq!(
            chunks.iter().map(|c| c.text.as_str()).collect::<Vec<_>>(),
            vec!["中文", "字符", "测试"]
        );
    }

    #[test]
    fn scroll_indicators() {
        let mut e = editor();
        e.set_terminal_rows(10); // max visible = 5
        for i in 0..8 {
            if i > 0 {
                key(&mut e, "\n");
            }
            typ(&mut e, &format!("l{i}"));
        }
        let lines: Vec<String> = e.render(20).iter().map(|l| strip_ansi(l)).collect();
        assert_eq!(lines.len(), 7);
        assert!(lines[0].contains("↑ 3 more"), "{:?}", lines[0]);
        assert!(lines[6].starts_with("───"));
        assert_eq!(lines[5].trim_end(), "l7");
    }

    #[test]
    fn jump_to_char() {
        let mut e = editor();
        typ(&mut e, "abcabc");
        key(&mut e, "\x01");
        key(&mut e, "\x1d"); // ctrl+]
        key(&mut e, "c");
        assert_eq!(e.cursor(), (0, 2));
        key(&mut e, "\x1d");
        key(&mut e, "c");
        assert_eq!(e.cursor(), (0, 5));
        assert_eq!(e.text(), "abcabc");
    }

    #[test]
    fn slash_command_autocomplete() {
        let mut e = editor();
        e.set_autocomplete_provider(Box::new(CombinedAutocompleteProvider::new(
            vec![
                SlashCommand::new("model").with_description("pick"),
                SlashCommand::new("help"),
            ],
            ".",
        )));
        typ(&mut e, "/mo");
        assert!(e.is_showing_autocomplete());
        assert_eq!(e.autocomplete_items()[0].value, "model");
        let rendered: Vec<String> = e.render(40).iter().map(|l| strip_ansi(l)).collect();
        assert!(rendered.iter().any(|l| l.contains("model")), "{rendered:?}");
        // Tab applies without submitting.
        key(&mut e, "\t");
        assert_eq!(e.text(), "/model ");
        assert!(!e.is_showing_autocomplete());

        // Enter on a command name applies and submits.
        e.set_text("");
        typ(&mut e, "/he");
        key(&mut e, "\r");
        assert_eq!(e.take_events(), vec![EditorEvent::Submit("/help".into())]);

        // Escape closes the menu.
        typ(&mut e, "/m");
        assert!(e.is_showing_autocomplete());
        key(&mut e, "\x1b");
        assert!(!e.is_showing_autocomplete());
    }

    #[test]
    fn at_file_autocomplete_removes_trigger() {
        let dir = std::env::temp_dir().join(format!("pi-tui-editor-at-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::write(dir.join("src/editor.rs"), "").unwrap();
        let mut e = editor();
        e.set_autocomplete_provider(Box::new(CombinedAutocompleteProvider::new(vec![], &dir)));
        typ(&mut e, "see @edit");
        assert!(e.is_showing_autocomplete());
        key(&mut e, "\t");
        assert_eq!(e.text(), "see src/editor.rs ");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn trigger_context_matching() {
        assert!(matches_trigger_context("@", &['@']));
        assert!(matches_trigger_context("see @sr", &['@']));
        assert!(matches_trigger_context("see (@sr", &['@']));
        assert!(!matches_trigger_context("mail@x", &['@']));
        assert!(matches_trigger_context("see @\"my fi", &['@']));
        assert!(!matches_trigger_context("plain", &['@']));
    }
}
