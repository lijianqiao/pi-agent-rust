//! Multi-line text with word wrapping, padding and optional background.
//! Port of `components/text.ts`.

use crate::style::StyleFn;
use crate::tui::Component;
use crate::utils::{apply_background_to_line, visible_width, wrap_text_with_ansi};

/// Displays multi-line text with word wrapping.
pub struct Text {
    text: String,
    padding_x: usize,
    padding_y: usize,
    bg: Option<StyleFn>,
    cache: Option<(usize, Vec<String>)>,
}

impl Default for Text {
    fn default() -> Self {
        Text::new("", 1, 1)
    }
}

impl Text {
    pub fn new(text: impl Into<String>, padding_x: usize, padding_y: usize) -> Self {
        Text {
            text: text.into(),
            padding_x,
            padding_y,
            bg: None,
            cache: None,
        }
    }

    /// Text with a background function applied to every (full-width) line.
    pub fn with_bg(
        text: impl Into<String>,
        padding_x: usize,
        padding_y: usize,
        bg: StyleFn,
    ) -> Self {
        Text {
            text: text.into(),
            padding_x,
            padding_y,
            bg: Some(bg),
            cache: None,
        }
    }

    pub fn text(&self) -> &str {
        &self.text
    }

    pub fn set_text(&mut self, text: impl Into<String>) {
        let text = text.into();
        if text == self.text {
            return;
        }
        self.text = text;
        self.cache = None;
    }

    pub fn set_custom_bg_fn(&mut self, bg: Option<StyleFn>) {
        self.bg = bg;
        self.cache = None;
    }

    pub fn set_padding_x(&mut self, padding_x: usize) {
        self.padding_x = padding_x;
        self.cache = None;
    }

    pub fn set_padding_y(&mut self, padding_y: usize) {
        self.padding_y = padding_y;
        self.cache = None;
    }
}

impl Component for Text {
    fn render(&mut self, width: usize) -> Vec<String> {
        if let Some((w, lines)) = &self.cache {
            if *w == width {
                return lines.clone();
            }
        }
        if self.text.trim().is_empty() {
            self.cache = Some((width, Vec::new()));
            return Vec::new();
        }
        let normalized = self.text.replace('\t', "   ");
        let padding_x = self.padding_x.min(width.saturating_sub(1) / 2);
        let content_width = width.saturating_sub(padding_x * 2).max(1);
        let wrapped = wrap_text_with_ansi(&normalized, content_width);
        let margin = " ".repeat(padding_x);
        let mut content = Vec::with_capacity(wrapped.len());
        for line in wrapped {
            let with_margins = format!("{margin}{line}{margin}");
            match &self.bg {
                Some(bg) => {
                    content.push(apply_background_to_line(&with_margins, width, &|s| bg(s)))
                }
                None => {
                    let pad = width.saturating_sub(visible_width(&with_margins));
                    content.push(format!("{with_margins}{}", " ".repeat(pad)));
                }
            }
        }
        let empty = " ".repeat(width);
        let empty_line = match &self.bg {
            Some(bg) => apply_background_to_line(&empty, width, &|s| bg(s)),
            None => empty,
        };
        let mut result = Vec::with_capacity(content.len() + self.padding_y * 2);
        for _ in 0..self.padding_y {
            result.push(empty_line.clone());
        }
        result.extend(content);
        for _ in 0..self.padding_y {
            result.push(empty_line.clone());
        }
        self.cache = Some((width, result.clone()));
        if result.is_empty() {
            vec![String::new()]
        } else {
            result
        }
    }

    fn invalidate(&mut self) {
        self.cache = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wraps_and_pads() {
        let mut t = Text::new("hello world foo", 1, 1);
        let lines = t.render(10);
        assert_eq!(
            lines,
            vec![
                "          ",
                " hello    ",
                " world    ",
                " foo      ",
                "          "
            ]
        );
        assert!(Text::new("  ", 1, 1).render(10).is_empty());
    }
}
