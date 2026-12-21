//! Single-line text truncated to the viewport width. Port of `components/truncated-text.ts`.

use crate::tui::Component;
use crate::utils::{truncate_to_width, visible_width};

/// Text truncated (with an ellipsis) to fit the width; only the first line is shown.
pub struct TruncatedText {
    text: String,
    padding_x: usize,
    padding_y: usize,
}

impl TruncatedText {
    pub fn new(text: impl Into<String>, padding_x: usize, padding_y: usize) -> Self {
        TruncatedText {
            text: text.into(),
            padding_x,
            padding_y,
        }
    }

    pub fn set_text(&mut self, text: impl Into<String>) {
        self.text = text.into();
    }

    pub fn text(&self) -> &str {
        &self.text
    }
}

impl Component for TruncatedText {
    fn render(&mut self, width: usize) -> Vec<String> {
        let mut result = Vec::new();
        let empty = " ".repeat(width);
        for _ in 0..self.padding_y {
            result.push(empty.clone());
        }
        let available = width.saturating_sub(self.padding_x * 2).max(1);
        let single = self.text.split('\n').next().unwrap_or("");
        let display = truncate_to_width(single, available, "...", false);
        let pad = " ".repeat(self.padding_x);
        let line = format!("{pad}{display}{pad}");
        let needed = width.saturating_sub(visible_width(&line));
        result.push(format!("{line}{}", " ".repeat(needed)));
        for _ in 0..self.padding_y {
            result.push(empty.clone());
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truncates_first_line() {
        let mut t = TruncatedText::new("hello world\nsecond", 0, 0);
        let lines = t.render(8);
        assert_eq!(lines.len(), 1);
        assert_eq!(crate::utils::strip_ansi(&lines[0]), "hello...");
        assert_eq!(t.render(20)[0], format!("hello world{}", " ".repeat(9)));
    }
}
