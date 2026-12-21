//! Container with padding and background. Port of `components/box.ts`.

use crate::style::StyleFn;
use crate::tui::{same_component, Component, ComponentRef};
use crate::utils::visible_width;

/// A container that applies padding and a background to all its children.
pub struct BoxComponent {
    children: Vec<ComponentRef>,
    padding_x: usize,
    padding_y: usize,
    bg: Option<StyleFn>,
    cache: Option<(Vec<String>, usize, Vec<String>)>,
}

impl Default for BoxComponent {
    fn default() -> Self {
        BoxComponent::new(1, 1, None)
    }
}

impl BoxComponent {
    pub fn new(padding_x: usize, padding_y: usize, bg: Option<StyleFn>) -> Self {
        BoxComponent {
            children: Vec::new(),
            padding_x,
            padding_y,
            bg,
            cache: None,
        }
    }

    pub fn add_child(&mut self, c: ComponentRef) {
        self.children.push(c);
        self.cache = None;
    }

    pub fn remove_child(&mut self, c: &ComponentRef) {
        if let Some(i) = self.children.iter().position(|x| same_component(x, c)) {
            self.children.remove(i);
            self.cache = None;
        }
    }

    pub fn clear(&mut self) {
        self.children.clear();
        self.cache = None;
    }

    pub fn children(&self) -> &[ComponentRef] {
        &self.children
    }

    pub fn set_bg_fn(&mut self, bg: Option<StyleFn>) {
        self.bg = bg;
        self.cache = None;
    }

    pub fn set_padding_x(&mut self, padding_x: usize) {
        self.padding_x = padding_x;
        self.cache = None;
    }

    fn apply_bg(&self, line: &str, width: usize) -> String {
        let pad = width.saturating_sub(visible_width(line));
        let padded = format!("{line}{}", " ".repeat(pad));
        match &self.bg {
            Some(bg) => bg(&padded),
            None => padded,
        }
    }
}

impl Component for BoxComponent {
    fn render(&mut self, width: usize) -> Vec<String> {
        if self.children.is_empty() {
            return Vec::new();
        }
        let content_width = width.saturating_sub(self.padding_x * 2).max(1);
        let mut child_lines = Vec::new();
        for c in &self.children {
            child_lines.extend(c.borrow_mut().render(content_width));
        }
        if child_lines.is_empty() {
            return Vec::new();
        }
        if let Some((cl, w, lines)) = &self.cache {
            if *cl == child_lines && *w == width {
                return lines.clone();
            }
        }
        let left = " ".repeat(self.padding_x);
        let mut result = Vec::new();
        for _ in 0..self.padding_y {
            result.push(self.apply_bg("", width));
        }
        for line in &child_lines {
            result.push(self.apply_bg(&format!("{left}{line}"), width));
        }
        for _ in 0..self.padding_y {
            result.push(self.apply_bg("", width));
        }
        self.cache = Some((child_lines, width, result.clone()));
        result
    }

    fn invalidate(&mut self) {
        self.cache = None;
        for c in &self.children {
            c.borrow_mut().invalidate();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::components::Text;
    use crate::tui::shared;

    #[test]
    fn pads_children() {
        let mut b = BoxComponent::new(2, 1, None);
        b.add_child(shared(Text::new("hi", 0, 0)));
        let lines = b.render(8);
        assert_eq!(lines, vec!["        ", "  hi    ", "        "]);
    }
}
