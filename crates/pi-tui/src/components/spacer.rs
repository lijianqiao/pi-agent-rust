//! Empty lines. Port of `components/spacer.ts`.

use crate::tui::Component;

/// Renders `lines` empty lines.
pub struct Spacer {
    lines: usize,
}

impl Default for Spacer {
    fn default() -> Self {
        Spacer { lines: 1 }
    }
}

impl Spacer {
    pub fn new(lines: usize) -> Self {
        Spacer { lines }
    }

    pub fn set_lines(&mut self, lines: usize) {
        self.lines = lines;
    }
}

impl Component for Spacer {
    fn render(&mut self, _width: usize) -> Vec<String> {
        vec![String::new(); self.lines]
    }
}
