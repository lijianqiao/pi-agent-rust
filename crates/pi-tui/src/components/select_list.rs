//! Scrollable, filterable selection list. Port of `components/select-list.ts`.

use crate::keybindings::{get_keybindings, get_select_page_index};
use crate::keys::Key;
use crate::style::{identity, StyleFn};
use crate::tui::Component;
use crate::utils::{truncate_to_width, visible_width};

const DEFAULT_PRIMARY_COLUMN_WIDTH: usize = 32;
const PRIMARY_COLUMN_GAP: usize = 2;
const MIN_DESCRIPTION_WIDTH: usize = 10;

fn normalize_single_line(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut in_break = false;
    for c in text.chars() {
        if c == '\r' || c == '\n' {
            if !in_break {
                out.push(' ');
                in_break = true;
            }
        } else {
            in_break = false;
            out.push(c);
        }
    }
    out.trim().to_string()
}

/// An item in a [`SelectList`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SelectItem {
    pub value: String,
    pub label: String,
    pub description: Option<String>,
}

impl SelectItem {
    pub fn new(value: impl Into<String>, label: impl Into<String>) -> Self {
        SelectItem {
            value: value.into(),
            label: label.into(),
            description: None,
        }
    }

    pub fn with_description(mut self, description: impl Into<String>) -> Self {
        self.description = Some(description.into());
        self
    }
}

/// Styling for a [`SelectList`].
#[derive(Clone)]
pub struct SelectListTheme {
    pub selected_prefix: StyleFn,
    pub selected_text: StyleFn,
    pub description: StyleFn,
    pub scroll_info: StyleFn,
    pub no_match: StyleFn,
}

impl Default for SelectListTheme {
    fn default() -> Self {
        SelectListTheme {
            selected_prefix: identity(),
            selected_text: identity(),
            description: identity(),
            scroll_info: identity(),
            no_match: identity(),
        }
    }
}

/// Context passed to a custom primary-column truncation function.
pub struct TruncatePrimaryContext<'a> {
    pub text: &'a str,
    pub max_width: usize,
    pub column_width: usize,
    pub item: &'a SelectItem,
    pub is_selected: bool,
}

/// Layout options for the primary (label) column.
#[derive(Default)]
pub struct SelectListLayout {
    pub min_primary_column_width: Option<usize>,
    pub max_primary_column_width: Option<usize>,
    pub min_width_for_description: Option<usize>,
    pub min_description_width: Option<usize>,
    #[allow(clippy::type_complexity)]
    pub truncate_primary: Option<Box<dyn Fn(&TruncatePrimaryContext) -> String>>,
}

/// Something that happened in a [`SelectList`] (queued when no callback is set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SelectListEvent {
    Select(SelectItem),
    Cancel,
    SelectionChange(SelectItem),
}

type ItemCallback = Box<dyn FnMut(&SelectItem)>;

/// A list with a highlighted item, keyboard navigation and prefix filtering.
pub struct SelectList {
    items: Vec<SelectItem>,
    filtered: Vec<SelectItem>,
    selected: usize,
    max_visible: usize,
    theme: SelectListTheme,
    layout: SelectListLayout,
    no_match_text: String,
    pub on_select: Option<ItemCallback>,
    pub on_cancel: Option<Box<dyn FnMut()>>,
    pub on_selection_change: Option<ItemCallback>,
    events: Vec<SelectListEvent>,
}

impl SelectList {
    pub fn new(items: Vec<SelectItem>, max_visible: usize, theme: SelectListTheme) -> Self {
        Self::with_layout(items, max_visible, theme, SelectListLayout::default())
    }

    pub fn with_layout(
        items: Vec<SelectItem>,
        max_visible: usize,
        theme: SelectListTheme,
        layout: SelectListLayout,
    ) -> Self {
        SelectList {
            filtered: items.clone(),
            items,
            selected: 0,
            max_visible: max_visible.max(1),
            theme,
            layout,
            no_match_text: "  No matching commands".into(),
            on_select: None,
            on_cancel: None,
            on_selection_change: None,
            events: Vec::new(),
        }
    }

    pub fn with_no_match_text(mut self, text: impl Into<String>) -> Self {
        self.no_match_text = text.into();
        self
    }

    /// Keep items whose value starts with `filter` (case-insensitive) and select the first.
    pub fn set_filter(&mut self, filter: &str) {
        let f = filter.to_lowercase();
        self.filtered = self
            .items
            .iter()
            .filter(|i| i.value.to_lowercase().starts_with(&f))
            .cloned()
            .collect();
        self.selected = 0;
    }

    pub fn set_selected_index(&mut self, index: usize) {
        self.selected = index.min(self.filtered.len().saturating_sub(1));
    }

    pub fn selected_index(&self) -> usize {
        self.selected
    }

    pub fn selected_item(&self) -> Option<&SelectItem> {
        self.filtered.get(self.selected)
    }

    pub fn max_visible(&self) -> usize {
        self.max_visible
    }

    pub fn set_max_visible(&mut self, rows: usize) {
        self.max_visible = rows.max(1);
    }

    pub fn filtered_items(&self) -> &[SelectItem] {
        &self.filtered
    }

    pub fn items(&self) -> &[SelectItem] {
        &self.items
    }

    /// Take queued events (only queued for actions without a callback).
    pub fn take_events(&mut self) -> Vec<SelectListEvent> {
        std::mem::take(&mut self.events)
    }

    fn visible_range(&self) -> (usize, usize) {
        let len = self.filtered.len();
        let half = self.max_visible / 2;
        let start = (self.selected as i64 - half as i64)
            .min(len as i64 - self.max_visible as i64)
            .max(0) as usize;
        (start, (start + self.max_visible).min(len))
    }

    fn display_value(item: &SelectItem) -> &str {
        if item.label.is_empty() {
            &item.value
        } else {
            &item.label
        }
    }

    fn primary_bounds(&self) -> (usize, usize) {
        let raw_min = self
            .layout
            .min_primary_column_width
            .or(self.layout.max_primary_column_width)
            .unwrap_or(DEFAULT_PRIMARY_COLUMN_WIDTH);
        let raw_max = self
            .layout
            .max_primary_column_width
            .or(self.layout.min_primary_column_width)
            .unwrap_or(DEFAULT_PRIMARY_COLUMN_WIDTH);
        (raw_min.min(raw_max).max(1), raw_min.max(raw_max).max(1))
    }

    fn primary_column_width(&self) -> usize {
        let (min, max) = self.primary_bounds();
        let widest = self
            .filtered
            .iter()
            .map(|i| visible_width(Self::display_value(i)) + PRIMARY_COLUMN_GAP)
            .max()
            .unwrap_or(0);
        widest.clamp(min, max)
    }

    fn truncate_primary(
        &self,
        item: &SelectItem,
        selected: bool,
        max_width: usize,
        column_width: usize,
    ) -> String {
        let display = Self::display_value(item);
        let t = match &self.layout.truncate_primary {
            Some(f) => f(&TruncatePrimaryContext {
                text: display,
                max_width,
                column_width,
                item,
                is_selected: selected,
            }),
            None => truncate_to_width(display, max_width, "", false),
        };
        let text = truncate_to_width(&t, max_width, "", false);
        if selected {
            crate::utils::strip_ansi(&text)
        } else {
            text
        }
    }

    fn render_item(
        &self,
        item: &SelectItem,
        selected: bool,
        width: usize,
        desc: Option<&str>,
        primary_w: usize,
    ) -> String {
        let prefix = if selected {
            (self.theme.selected_prefix)("→ ")
        } else {
            "  ".into()
        };
        let prefix_w = visible_width(&prefix);
        if let Some(desc) = desc.filter(|d| !d.is_empty()) {
            if width >= self.layout.min_width_for_description.unwrap_or(41) {
                // 紧凑模式优先为短值预留空间，普通命令补全仍沿用原来的阈值。
                let reserve = self
                    .layout
                    .min_description_width
                    .map_or(2, |min| visible_width(desc).min(8).max(min));
                let eff = primary_w
                    .min(width.saturating_sub(prefix_w + 2).saturating_sub(reserve))
                    .max(1);
                let max_primary = eff.saturating_sub(PRIMARY_COLUMN_GAP).max(1);
                let value = self.truncate_primary(item, selected, max_primary, eff);
                let vw = visible_width(&value);
                let spacing = " ".repeat(eff.saturating_sub(vw).max(1));
                let desc_start = prefix_w + vw + spacing.len();
                let remaining = width.saturating_sub(desc_start + 2);
                if remaining
                    >= self
                        .layout
                        .min_description_width
                        .unwrap_or(MIN_DESCRIPTION_WIDTH + 1)
                {
                    let td = truncate_to_width(desc, remaining, "", false);
                    if selected {
                        let body = (self.theme.selected_text)(&format!("{value}{spacing}{td}"));
                        return format!("{prefix}{body}");
                    }
                    let d = (self.theme.description)(&format!("{spacing}{td}"));
                    return format!("{prefix}{value}{d}");
                }
            }
        }
        let max_w = width.saturating_sub(prefix_w + 2);
        let value = self.truncate_primary(item, selected, max_w, max_w);
        if selected {
            format!("{prefix}{}", (self.theme.selected_text)(&value))
        } else {
            format!("{prefix}{value}")
        }
    }

    fn notify_selection_change(&mut self) {
        if let Some(item) = self.filtered.get(self.selected).cloned() {
            match self.on_selection_change.as_mut() {
                Some(cb) => cb(&item),
                None => self.events.push(SelectListEvent::SelectionChange(item)),
            }
        }
    }
}

impl Component for SelectList {
    fn render(&mut self, width: usize) -> Vec<String> {
        if self.filtered.is_empty() {
            return vec![(self.theme.no_match)(&self.no_match_text)];
        }
        let primary_w = self.primary_column_width();
        let (start, end) = self.visible_range();
        let mut lines = Vec::new();
        for i in start..end {
            let item = &self.filtered[i];
            let desc = item.description.as_deref().map(normalize_single_line);
            lines.push(self.render_item(
                item,
                i == self.selected,
                width,
                desc.as_deref(),
                primary_w,
            ));
        }
        if start > 0 || end < self.filtered.len() {
            let text = format!("  ({}/{})", self.selected + 1, self.filtered.len());
            lines.push((self.theme.scroll_info)(&truncate_to_width(
                &text,
                width.saturating_sub(2),
                "",
                false,
            )));
        }
        lines
    }

    fn handle_input(&mut self, key: &Key) -> bool {
        let kb = get_keybindings();
        let data = key.raw();
        let len = self.filtered.len();
        let page = get_select_page_index(&kb, data, self.selected, len, self.max_visible);
        if kb.matches(data, "tui.select.up") {
            if len > 0 {
                self.selected = if self.selected == 0 {
                    len - 1
                } else {
                    self.selected - 1
                };
                self.notify_selection_change();
            }
        } else if kb.matches(data, "tui.select.down") {
            if len > 0 {
                self.selected = if self.selected + 1 >= len {
                    0
                } else {
                    self.selected + 1
                };
                self.notify_selection_change();
            }
        } else if let Some(p) = page {
            if len == 0 || p == self.selected {
                return true;
            }
            self.selected = p;
            self.notify_selection_change();
        } else if kb.matches(data, "tui.select.confirm") {
            if let Some(item) = self.filtered.get(self.selected).cloned() {
                match self.on_select.as_mut() {
                    Some(cb) => cb(&item),
                    None => self.events.push(SelectListEvent::Select(item)),
                }
            }
        } else if kb.matches(data, "tui.select.cancel") {
            match self.on_cancel.as_mut() {
                Some(cb) => cb(),
                None => self.events.push(SelectListEvent::Cancel),
            }
        } else {
            return false;
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::strip_ansi;

    fn items() -> Vec<SelectItem> {
        [
            "model", "mode", "help", "hotkeys", "quit", "export", "session",
        ]
        .iter()
        .map(|v| SelectItem::new(*v, *v).with_description(format!("{v} description")))
        .collect()
    }

    #[test]
    fn filtering_by_prefix() {
        let mut l = SelectList::new(items(), 5, SelectListTheme::default());
        l.set_filter("MO");
        assert_eq!(l.filtered_items().len(), 2);
        assert_eq!(l.selected_item().unwrap().value, "model");
        l.set_filter("h");
        let vals: Vec<_> = l.filtered_items().iter().map(|i| i.value.clone()).collect();
        assert_eq!(vals, vec!["help", "hotkeys"]);
        l.set_filter("zzz");
        assert_eq!(l.render(60), vec!["  No matching commands"]);
    }

    #[test]
    fn navigation_and_render() {
        let _g = crate::keys::KITTY_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        crate::keys::set_kitty_protocol_active(false);
        let mut l = SelectList::new(items(), 3, SelectListTheme::default());
        let lines = l.render(60);
        assert_eq!(lines.len(), 4);
        assert!(strip_ansi(&lines[0]).starts_with("→ model"));
        assert!(lines[0].contains("model description"));
        assert_eq!(lines[3], "  (1/7)");
        l.handle_input(&Key::new("\x1b[A")); // wraps to last
        assert_eq!(l.selected_item().unwrap().value, "session");
        l.handle_input(&Key::new("\x1b[B")); // wraps to first
        assert_eq!(l.selected_index(), 0);
        l.handle_input(&Key::new("\x1b[6~"));
        assert_eq!(l.selected_index(), 3);
        l.handle_input(&Key::new("\r"));
        l.handle_input(&Key::new("\x1b"));
        let ev = l.take_events();
        assert!(ev.contains(&SelectListEvent::Select(items()[3].clone())));
        assert_eq!(ev.last(), Some(&SelectListEvent::Cancel));
        // Narrow: no description column.
        let lines = l.render(30);
        assert!(!lines.iter().any(|x| x.contains("description")));
    }
}
