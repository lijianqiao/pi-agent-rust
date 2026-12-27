//! Single-line text input with horizontal scrolling. Port of `components/input.ts`.

use crate::keybindings::get_keybindings;
use crate::keys::Key;
use crate::kill_ring::KillRing;
use crate::style::{identity, StyleFn};
use crate::tui::{render_fake_cursor, Component, CURSOR_MARKER};
use crate::undo_stack::UndoStack;
use crate::utils::{
    graphemes, is_whitespace_char, next_grapheme_boundary, prev_grapheme_boundary, slice_by_column,
    truncate_to_width, visible_width,
};
use crate::word_navigation::{find_word_backward, find_word_forward, WordNavigationOptions};

#[derive(Debug, Clone, PartialEq, Eq)]
struct InputState {
    value: String,
    cursor: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LastAction {
    Kill,
    Yank,
    TypeWord,
}

/// Options for [`Input`].
#[derive(Clone)]
pub struct InputOptions {
    pub prompt: String,
    pub placeholder: String,
    pub placeholder_style: StyleFn,
}

impl Default for InputOptions {
    fn default() -> Self {
        InputOptions {
            prompt: "> ".into(),
            placeholder: String::new(),
            placeholder_style: identity(),
        }
    }
}

/// Something that happened in an [`Input`] (queued when no callback is set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InputEvent {
    Submit(String),
    Escape,
}

/// Single-line text input.
pub struct Input {
    value: String,
    cursor: usize,
    prompt: String,
    placeholder: String,
    placeholder_style: StyleFn,
    focused: bool,
    kill_ring: KillRing,
    last_action: Option<LastAction>,
    undo: UndoStack<InputState>,
    pub on_submit: Option<super::TextCallback>,
    pub on_escape: Option<Box<dyn FnMut()>>,
    events: Vec<InputEvent>,
}

impl Default for Input {
    fn default() -> Self {
        Input::new(InputOptions::default())
    }
}

impl Input {
    pub fn new(options: InputOptions) -> Self {
        Input {
            value: String::new(),
            cursor: 0,
            prompt: options.prompt,
            placeholder: options.placeholder,
            placeholder_style: options.placeholder_style,
            focused: false,
            kill_ring: KillRing::new(),
            last_action: None,
            undo: UndoStack::new(),
            on_submit: None,
            on_escape: None,
            events: Vec::new(),
        }
    }

    pub fn value(&self) -> &str {
        &self.value
    }

    /// Cursor byte offset.
    pub fn cursor(&self) -> usize {
        self.cursor
    }

    /// Replace the value and put the cursor after it (one undo step).
    pub fn set_value(&mut self, value: impl Into<String>) {
        let value = value.into();
        self.last_action = None;
        if value != self.value {
            self.push_undo();
        }
        self.cursor = value.len();
        self.value = value;
    }

    pub fn is_focused(&self) -> bool {
        self.focused
    }

    /// Take queued events (only queued for actions without a callback).
    pub fn take_events(&mut self) -> Vec<InputEvent> {
        std::mem::take(&mut self.events)
    }

    fn push_undo(&mut self) {
        self.undo.push_owned(
            InputState {
                value: self.value.clone(),
                cursor: self.cursor,
            },
            self.value.len(),
        );
    }

    fn undo(&mut self) {
        if let Some(s) = self.undo.pop() {
            self.value = s.value;
            self.cursor = s.cursor;
            self.last_action = None;
        }
    }

    fn insert(&mut self, text: &str) {
        if is_whitespace_char(text) || self.last_action != Some(LastAction::TypeWord) {
            self.push_undo();
        }
        self.last_action = Some(LastAction::TypeWord);
        self.value.insert_str(self.cursor, text);
        self.cursor += text.len();
    }

    fn backspace(&mut self) {
        self.last_action = None;
        if self.cursor > 0 {
            self.push_undo();
            let start = prev_grapheme_boundary(&self.value, self.cursor);
            self.value.replace_range(start..self.cursor, "");
            self.cursor = start;
        }
    }

    fn forward_delete(&mut self) {
        self.last_action = None;
        if self.cursor < self.value.len() {
            self.push_undo();
            let end = next_grapheme_boundary(&self.value, self.cursor);
            self.value.replace_range(self.cursor..end, "");
        }
    }

    fn delete_to_line_start(&mut self) {
        if self.cursor == 0 {
            return;
        }
        self.push_undo();
        let deleted = self.value[..self.cursor].to_string();
        self.kill_ring
            .push(&deleted, true, self.last_action == Some(LastAction::Kill));
        self.last_action = Some(LastAction::Kill);
        self.value.replace_range(..self.cursor, "");
        self.cursor = 0;
    }

    fn delete_to_line_end(&mut self) {
        if self.cursor >= self.value.len() {
            return;
        }
        self.push_undo();
        let deleted = self.value[self.cursor..].to_string();
        self.kill_ring
            .push(&deleted, false, self.last_action == Some(LastAction::Kill));
        self.last_action = Some(LastAction::Kill);
        self.value.truncate(self.cursor);
    }

    fn delete_word_backward(&mut self) {
        if self.cursor == 0 {
            return;
        }
        let was_kill = self.last_action == Some(LastAction::Kill);
        self.push_undo();
        let from = find_word_backward(&self.value, self.cursor, &WordNavigationOptions::default());
        let deleted = self.value[from..self.cursor].to_string();
        self.kill_ring.push(&deleted, true, was_kill);
        self.last_action = Some(LastAction::Kill);
        self.value.replace_range(from..self.cursor, "");
        self.cursor = from;
    }

    fn delete_word_forward(&mut self) {
        if self.cursor >= self.value.len() {
            return;
        }
        let was_kill = self.last_action == Some(LastAction::Kill);
        self.push_undo();
        let to = find_word_forward(&self.value, self.cursor, &WordNavigationOptions::default());
        let deleted = self.value[self.cursor..to].to_string();
        self.kill_ring.push(&deleted, false, was_kill);
        self.last_action = Some(LastAction::Kill);
        self.value.replace_range(self.cursor..to, "");
    }

    fn yank(&mut self) {
        let Some(text) = self.kill_ring.peek().map(|s| s.to_string()) else {
            return;
        };
        self.push_undo();
        self.value.insert_str(self.cursor, &text);
        self.cursor += text.len();
        self.last_action = Some(LastAction::Yank);
    }

    fn yank_pop(&mut self) {
        if self.last_action != Some(LastAction::Yank) || self.kill_ring.len() <= 1 {
            return;
        }
        self.push_undo();
        let prev = self.kill_ring.peek().unwrap_or("").to_string();
        let start = self.cursor.saturating_sub(prev.len());
        self.value.replace_range(start..self.cursor, "");
        self.cursor = start;
        self.kill_ring.rotate();
        let text = self.kill_ring.peek().unwrap_or("").to_string();
        self.value.insert_str(self.cursor, &text);
        self.cursor += text.len();
        self.last_action = Some(LastAction::Yank);
    }

    fn handle_paste(&mut self, text: &str) {
        self.last_action = None;
        self.push_undo();
        let mut clean = text.replace(['\r', '\n'], "").replace('\t', "    ");
        // 单行搜索框不执行粘贴内容中的终端控制序列。
        clean.retain(|c| !c.is_control());
        self.value.insert_str(self.cursor, &clean);
        self.cursor += clean.len();
    }
}

impl Component for Input {
    fn handle_input(&mut self, key: &Key) -> bool {
        if let Some(p) = key.paste_text() {
            let p = p.to_string();
            self.handle_paste(&p);
            return true;
        }
        let kb = get_keybindings();
        let data = key.raw();
        if kb.matches(data, "tui.select.cancel") {
            match self.on_escape.as_mut() {
                Some(cb) => cb(),
                None => self.events.push(InputEvent::Escape),
            }
        } else if kb.matches(data, "tui.editor.undo") {
            self.undo();
        } else if kb.matches(data, "tui.input.submit") || data == "\n" {
            let v = self.value.clone();
            match self.on_submit.as_mut() {
                Some(cb) => cb(&v),
                None => self.events.push(InputEvent::Submit(v)),
            }
        } else if kb.matches(data, "tui.editor.deleteCharBackward") {
            self.backspace();
        } else if kb.matches(data, "tui.editor.deleteCharForward") {
            self.forward_delete();
        } else if kb.matches(data, "tui.editor.deleteWordBackward") {
            self.delete_word_backward();
        } else if kb.matches(data, "tui.editor.deleteWordForward") {
            self.delete_word_forward();
        } else if kb.matches(data, "tui.editor.deleteToLineStart") {
            self.delete_to_line_start();
        } else if kb.matches(data, "tui.editor.deleteToLineEnd") {
            self.delete_to_line_end();
        } else if kb.matches(data, "tui.editor.yank") {
            self.yank();
        } else if kb.matches(data, "tui.editor.yankPop") {
            self.yank_pop();
        } else if kb.matches(data, "tui.editor.cursorLeft") {
            self.last_action = None;
            self.cursor = prev_grapheme_boundary(&self.value, self.cursor);
        } else if kb.matches(data, "tui.editor.cursorRight") {
            self.last_action = None;
            self.cursor = next_grapheme_boundary(&self.value, self.cursor);
        } else if kb.matches(data, "tui.editor.cursorLineStart") {
            self.last_action = None;
            self.cursor = 0;
        } else if kb.matches(data, "tui.editor.cursorLineEnd") {
            self.last_action = None;
            self.cursor = self.value.len();
        } else if kb.matches(data, "tui.editor.cursorWordLeft") {
            if self.cursor > 0 {
                self.last_action = None;
                self.cursor =
                    find_word_backward(&self.value, self.cursor, &WordNavigationOptions::default());
            }
        } else if kb.matches(data, "tui.editor.cursorWordRight") {
            if self.cursor < self.value.len() {
                self.last_action = None;
                self.cursor =
                    find_word_forward(&self.value, self.cursor, &WordNavigationOptions::default());
            }
        } else if let Some(p) = key.printable() {
            self.insert(&p);
        } else {
            return false;
        }
        true
    }

    fn set_focused(&mut self, focused: bool) {
        self.focused = focused;
    }

    fn render(&mut self, width: usize) -> Vec<String> {
        let prompt_w = visible_width(&self.prompt);
        if width <= prompt_w {
            return vec![truncate_to_width(&self.prompt, width, "", false)];
        }
        let available = width - prompt_w;
        let marker = if self.focused { CURSOR_MARKER } else { "" };

        if self.value.is_empty() && !self.placeholder.is_empty() {
            let ph = truncate_to_width(&self.placeholder, available, "", false);
            let at = graphemes(&ph).next().unwrap_or(" ").to_string();
            let after = if ph.len() >= at.len() && ph.starts_with(&at) {
                &ph[at.len()..]
            } else {
                ""
            };
            let cursor_char = render_fake_cursor(&(self.placeholder_style)(&at));
            let text = format!("{marker}{cursor_char}{}", (self.placeholder_style)(after));
            let pad = available.saturating_sub(visible_width(&text));
            return vec![format!("{}{text}{}", self.prompt, " ".repeat(pad))];
        }

        let total = visible_width(&self.value);
        let (visible, cursor_display) = if total < available {
            (self.value.clone(), self.cursor)
        } else {
            let scroll_width = if self.cursor == self.value.len() {
                available - 1
            } else {
                available
            };
            let cursor_col = visible_width(&self.value[..self.cursor]);
            if scroll_width > 0 {
                let half = scroll_width / 2;
                let start = if cursor_col < half {
                    0
                } else if cursor_col > total.saturating_sub(half) {
                    total.saturating_sub(scroll_width)
                } else {
                    cursor_col.saturating_sub(half)
                };
                let vis = slice_by_column(&self.value, start, scroll_width, true);
                let before =
                    slice_by_column(&self.value, start, cursor_col.saturating_sub(start), true);
                let cd = before.len().min(vis.len());
                (vis, cd)
            } else {
                (String::new(), 0)
            }
        };
        let cursor_display = if visible.is_char_boundary(cursor_display) {
            cursor_display
        } else {
            visible.len()
        };
        let before = &visible[..cursor_display];
        let rest = &visible[cursor_display..];
        let at = graphemes(rest).next().unwrap_or(" ");
        let after = if rest.is_empty() {
            ""
        } else {
            &rest[at.len()..]
        };
        let text = format!("{before}{marker}{}{after}", render_fake_cursor(at));
        let pad = available.saturating_sub(visible_width(&text));
        vec![format!("{}{text}{}", self.prompt, " ".repeat(pad))]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lock() -> std::sync::MutexGuard<'static, ()> {
        let g = crate::keys::KITTY_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        crate::keys::set_kitty_protocol_active(false);
        g
    }

    fn typ(i: &mut Input, s: &str) {
        for c in s.chars() {
            i.handle_input(&Key::new(c.to_string()));
        }
    }

    #[test]
    fn editing_ops() {
        let _g = lock();
        let mut i = Input::default();
        typ(&mut i, "hello world");
        assert_eq!(i.value(), "hello world");
        i.handle_input(&Key::new("\x17")); // ctrl+w
        assert_eq!(i.value(), "hello ");
        i.handle_input(&Key::new("\x01")); // ctrl+a
        i.handle_input(&Key::new("\x0b")); // ctrl+k
        assert_eq!(i.value(), "");
        i.handle_input(&Key::new("\x19")); // ctrl+y
        assert_eq!(i.value(), "hello ");
        i.handle_input(&Key::new("\x1f")); // undo
        assert_eq!(i.value(), "");
        i.handle_input(&Key::paste("a\nb\tc"));
        assert_eq!(i.value(), "ab    c");
        i.handle_input(&Key::new("\x1b[D"));
        i.handle_input(&Key::new("\x7f"));
        assert_eq!(i.value(), "ab   c");
        i.handle_input(&Key::new("\r"));
        assert_eq!(i.take_events(), vec![InputEvent::Submit("ab   c".into())]);
    }

    #[test]
    fn pasted_control_characters_cannot_reach_terminal() {
        let mut input = Input::new(InputOptions::default());
        input.handle_input(&Key::paste("中\x1b[31m文\x07\u{009b}\r\n"));
        assert_eq!(input.value(), "中[31m文");
    }

    #[test]
    fn render_with_cursor_and_scroll() {
        let _g = lock();
        let mut i = Input::default();
        i.set_focused(true);
        typ(&mut i, "abc");
        let line = &i.render(10)[0];
        assert!(line.starts_with("> abc"));
        assert!(line.contains(CURSOR_MARKER));
        assert_eq!(visible_width(line), 10);
        typ(&mut i, "defghijklmnop");
        let line = &i.render(10)[0];
        assert_eq!(visible_width(line), 10);
        assert!(crate::utils::strip_ansi(line).contains("mnop"));
        let mut p = Input::new(InputOptions {
            placeholder: "type here".into(),
            ..Default::default()
        });
        assert!(crate::utils::strip_ansi(&p.render(20)[0]).contains("type here"));
    }
}
