//! A bordered selector with type-to-search, used for the model, thinking, session, tree,
//! fork and settings selectors (the shared shape of `*-selector.ts`).
//!
//! The picker takes the editor's place while it is open. Typing filters the list (fuzzy),
//! enter picks, escape cancels. Results are polled with [`Picker::take_result`].

use super::theme::Theme;
use pi_tui::components::{input::InputOptions, select_list::SelectListLayout};
use pi_tui::fuzzy::fuzzy_filter;
use pi_tui::{Component, Input, Key, SelectItem, SelectList};
use std::sync::Arc;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PickerResult {
    /// The `value` of the chosen item.
    Selected(String),
    Cancelled,
}

pub struct Picker {
    theme: Arc<Theme>,
    title: String,
    hint: String,
    items: Vec<SelectItem>,
    search_input: Input,
    searchable: bool,
    searchable_value: bool,
    compact_values: bool,
    space_selects: bool,
    max_visible: usize,
    size: Option<pi_tui::SizeHandle>,
    list: SelectList,
    result: Option<PickerResult>,
}

impl Picker {
    pub fn new(theme: &Arc<Theme>, title: &str, items: Vec<SelectItem>) -> Self {
        let list = SelectList::new(items.clone(), 10, theme.select_list_theme())
            .with_no_match_text("  No matches");
        Picker {
            theme: theme.clone(),
            title: title.to_string(),
            hint: String::new(),
            items,
            search_input: Input::new(InputOptions {
                prompt: format!(" {}", theme.fg("dim", "Search: ")),
                ..Default::default()
            }),
            searchable: true,
            searchable_value: true,
            compact_values: false,
            space_selects: false,
            max_visible: 10,
            size: None,
            list,
            result: None,
        }
    }

    /// A muted line under the title.
    pub fn with_hint(mut self, hint: &str) -> Self {
        self.hint = hint.to_string();
        self
    }

    /// Lists with a few fixed choices don't need a search line.
    pub fn without_search(mut self) -> Self {
        self.searchable = false;
        self
    }

    pub fn with_space_selection(mut self) -> Self {
        self.space_selects = true;
        self
    }

    pub fn without_value_search(mut self) -> Self {
        self.searchable_value = false;
        self.rebuild();
        self
    }

    pub fn with_compact_value_column(mut self) -> Self {
        self.compact_values = true;
        self.rebuild();
        self
    }

    pub fn with_max_visible(mut self, n: usize) -> Self {
        self.max_visible = n.max(1);
        self.rebuild();
        self
    }

    /// Start with the item whose value is `value` highlighted.
    pub fn with_selected(mut self, value: &str) -> Self {
        self.set_selected(value);
        self
    }

    /// 切换勾选项时保留搜索框、编辑光标与焦点。
    pub fn replace_items(&mut self, items: Vec<SelectItem>, selected: &str) {
        self.result = None;
        self.items = items;
        self.rebuild();
        self.set_selected(selected);
    }

    pub fn set_selected(&mut self, value: &str) {
        if let Some(i) = self
            .list
            .filtered_items()
            .iter()
            .position(|it| it.value == value)
        {
            self.list.set_selected_index(i);
        }
    }

    /// Start with a search query (`/model claude`).
    pub fn with_query(mut self, query: &str) -> Self {
        self.search_input.set_value(query);
        self.rebuild();
        self
    }

    pub fn set_size_handle(&mut self, handle: pi_tui::SizeHandle) {
        self.size = Some(handle);
        self.sync_layout();
    }

    fn sync_layout(&mut self) -> (bool, bool) {
        let (hint, spacer, visible) = self.plan_layout();
        self.list.set_max_visible(visible);
        (hint, spacer)
    }

    fn plan_layout(&self) -> (bool, bool, usize) {
        let hint = !self.hint.is_empty();
        let Some(rows) = self
            .size
            .as_ref()
            .map(|s| usize::from(s.get().1))
            .filter(|&r| r > 0)
        else {
            return (hint, true, self.max_visible);
        };
        // 固定占用：页脚两行、上下边框与标题，搜索框可选。至少留一项和滚动提示。
        let space = rows.saturating_sub(2 + 3 + usize::from(self.searchable));
        let show_hint = hint && space >= 3;
        let spacer = space >= 3 + usize::from(hint);
        let budget = space.saturating_sub(usize::from(show_hint) + usize::from(spacer));
        let scroll = self.list.filtered_items().len() > budget.min(self.max_visible);
        let visible = budget
            .saturating_sub(usize::from(scroll))
            .clamp(1, self.max_visible);
        (show_hint, spacer, visible)
    }

    pub fn selected_value(&self) -> Option<String> {
        self.list.selected_item().map(|i| i.value.clone())
    }

    pub fn take_result(&mut self) -> Option<PickerResult> {
        self.result.take()
    }

    fn capture_result(&mut self) {
        for e in self.list.take_events() {
            match e {
                pi_tui::components::select_list::SelectListEvent::Select(i) => {
                    self.result.get_or_insert(PickerResult::Selected(i.value));
                }
                pi_tui::components::select_list::SelectListEvent::Cancel => {
                    self.result.get_or_insert(PickerResult::Cancelled);
                }
                _ => {}
            }
        }
    }

    fn rebuild(&mut self) {
        let filtered = fuzzy_filter(&self.items, self.search_input.value(), |i| {
            let label = pi_tui::utils::strip_ansi(&i.label);
            if self.searchable_value {
                format!("{label} {}", i.value)
            } else {
                label
            }
        });
        let layout = if self.compact_values {
            SelectListLayout {
                min_primary_column_width: Some(12),
                max_primary_column_width: Some(24),
                min_width_for_description: Some(18),
                min_description_width: Some(3),
                ..Default::default()
            }
        } else {
            SelectListLayout::default()
        };
        self.list = SelectList::with_layout(
            filtered,
            self.max_visible,
            self.theme.select_list_theme(),
            layout,
        )
        .with_no_match_text("  No matches");
        self.sync_layout();
    }
}

impl Component for Picker {
    fn render(&mut self, width: usize) -> Vec<String> {
        let (hint, spacer) = self.sync_layout();
        let t = &self.theme;
        let border = t.fg("border", &"─".repeat(width.max(1)));
        let mut out = vec![
            border.clone(),
            format!(" {}", t.bold(&t.fg("accent", &self.title))),
        ];
        if hint {
            out.push(format!(" {}", t.fg("muted", &self.hint)));
        }
        if self.searchable {
            out.extend(self.search_input.render(width));
        }
        if spacer {
            out.push(String::new());
        }
        out.extend(self.list.render(width));
        out.push(border);
        out
    }

    fn handle_input(&mut self, key: &Key) -> bool {
        if self.result.is_some() {
            return true;
        }
        // 同一帧可能先缩放或过滤，再翻页，不能等到渲染时才更新步长。
        self.sync_layout();
        if self.space_selects && key.matches("space") {
            self.result = self.selected_value().map(PickerResult::Selected);
            return true;
        }
        if self.list.handle_input(key) {
            self.capture_result();
            return true;
        }
        if !self.searchable {
            return false;
        }
        let before = self.search_input.value().to_owned();
        let handled = self.search_input.handle_input(key);
        // 搜索框只负责编辑；选择和取消始终由列表处理。
        self.search_input.take_events();
        if self.search_input.value() != before {
            self.rebuild();
        }
        handled
    }

    fn set_focused(&mut self, focused: bool) {
        self.search_input.set_focused(focused && self.searchable);
    }

    fn invalidate(&mut self) {
        self.list.invalidate();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pi_tui::utils::strip_ansi;

    #[test]
    fn first_terminal_result_not_overwritten_by_trailing_cancel() {
        let mut p = Picker::new(
            &Arc::new(Theme::dark()),
            "测试",
            vec![SelectItem::new("a", "A")],
        );
        p.handle_input(&Key::new("\r"));
        p.handle_input(&Key::new("\x1b"));
        assert_eq!(p.take_result(), Some(PickerResult::Selected("a".into())));
        assert_eq!(p.take_result(), None);
    }

    #[test]
    fn confirmation_survives_search_edits_before_poll() {
        for key in ["a", "\x7f"] {
            let mut p = Picker::new(
                &Arc::new(Theme::dark()),
                "测试",
                vec![SelectItem::new("abc", "ABC")],
            );
            p.handle_input(&Key::new("\r"));
            p.handle_input(&Key::new(key));
            assert_eq!(p.take_result(), Some(PickerResult::Selected("abc".into())));
            assert!(p.search_input.value().is_empty());
        }
    }

    #[test]
    fn paging_uses_current_height_before_first_render_and_after_filter_or_resize() {
        let items = (0..20)
            .map(|i| SelectItem::new(i.to_string(), format!("x{i:02}")))
            .collect();
        let mut p = Picker::new(&Arc::new(Theme::dark()), "测试", items)
            .with_hint("提示")
            .with_max_visible(15);
        let size: pi_tui::SizeHandle = std::rc::Rc::new(std::cell::Cell::new((80, 12)));
        p.set_size_handle(size.clone());
        assert_eq!(p.list.max_visible(), 3);
        p.handle_input(&Key::new("\x1b[6~"));
        assert_eq!(p.selected_value().as_deref(), Some("3"));
        p.handle_input(&Key::new("x"));
        p.handle_input(&Key::new("\x1b[6~"));
        assert_eq!(
            p.selected_value(),
            Some(p.list.filtered_items()[3].value.clone())
        );
        size.set((80, 11));
        p.handle_input(&Key::new("\x1b[5~"));
        assert_eq!(
            p.selected_value(),
            Some(p.list.filtered_items()[1].value.clone())
        );
    }

    #[test]
    fn narrow_values_and_tree_search_ignore_style_and_ids() {
        let theme = Arc::new(Theme::dark());
        let mut settings = Picker::new(
            &theme,
            "设置",
            vec![
                SelectItem::new("hide", "Hide thinking blocks").with_description("off"),
                SelectItem::new("theme", "Theme").with_description("dark"),
            ],
        )
        .without_search()
        .with_compact_value_column();
        for width in [20, 36, 40] {
            let text = strip_ansi(&settings.render(width).join("\n"));
            assert!(text.contains("off") && text.contains("dark"), "{text}");
        }
        let mut tree = Picker::new(
            &theme,
            "树",
            vec![SelectItem::new("38-id", "\x1b[38;5;2m标签\x1b[39m node")],
        )
        .without_value_search();
        let lines = tree.render(60);
        let line = lines.iter().find(|s| s.contains("node")).unwrap();
        assert!(line.contains("标签 node"), "{line:?}");
        tree.handle_input(&Key::paste("38"));
        assert!(tree.selected_value().is_none());
        assert!(tree.render(60).join("\n").contains("No matches"));
    }

    #[test]
    fn search_paste_graphemes_focus_and_scroll() {
        let mut p = Picker::new(
            &Arc::new(Theme::dark()),
            "测试",
            vec![SelectItem::new("中文", "中文")],
        );
        p.set_focused(true);
        p.handle_input(&Key::paste("中文e\u{301}"));
        assert!(p.selected_value().is_none());
        p.handle_input(&Key::new("\x1b[127;2u"));
        assert_eq!(p.search_input.value(), "中文");
        assert_eq!(p.selected_value().as_deref(), Some("中文"));
        p.handle_input(&Key::paste("这是较长的搜索内容"));
        let lines = p.render(20);
        let search = lines.iter().find(|line| line.contains("Search:")).unwrap();
        assert!(search.contains(pi_tui::tui::CURSOR_MARKER));
        assert!(pi_tui::visible_width(search) <= 20);
        p.set_focused(false);
        assert!(!p.render(20).join("").contains(pi_tui::tui::CURSOR_MARKER));
    }

    #[test]
    fn filters_and_selects() {
        let t = Arc::new(Theme::dark());
        let items = vec![
            SelectItem::new("anthropic/claude", "claude"),
            SelectItem::new("openai/gpt", "gpt"),
        ];
        let mut p = Picker::new(&t, "Select model", items);
        for c in ["g", "p"] {
            assert!(p.handle_input(&Key::new(c)));
        }
        let text: Vec<String> = p.render(40).iter().map(|l| strip_ansi(l)).collect();
        assert!(text.iter().any(|l| l.contains("Search: gp")));
        assert!(!text.iter().any(|l| l.contains("claude")));
        p.handle_input(&Key::new("\r"));
        assert_eq!(
            p.take_result(),
            Some(PickerResult::Selected("openai/gpt".into()))
        );
        p.handle_input(&Key::new("\x1b"));
        assert_eq!(p.take_result(), Some(PickerResult::Cancelled));
    }
}
