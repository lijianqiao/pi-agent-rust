//! Component model and the differential renderer.
//!
//! Port of `packages/tui/src/tui.ts` (component model, container, overlays, input
//! dispatch) and `tui-main-screen.ts` (main-screen differential rendering into the
//! terminal's normal buffer and scrollback).
//!
//! Components are shared as [`ComponentRef`] (`Rc<RefCell<dyn Component>>`), so the
//! application can keep a typed handle (`Rc<RefCell<Editor>>`) to a component that is
//! also mounted in the tree and/or focused.

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::LazyLock;
use std::time::Duration;

use regex::Regex;

use crate::keys::Key;
use crate::terminal::{Terminal, TerminalEvent};
use crate::utils::{
    extract_segments, normalize_terminal_output, slice_by_column, slice_with_width, visible_width,
};

/// Cursor position marker (zero-width APC). A focused component emits it at the cursor
/// position; the TUI strips it and places the hardware cursor there (for IME).
pub const CURSOR_MARKER: &str = "\x1b_pi:c\x07";
/// Start of text drawn as a fake (reverse-video) cursor.
pub const FAKE_CURSOR_START: &str = "\x1b_pi:fc\x07";
/// End of text drawn as a fake cursor.
pub const FAKE_CURSOR_END: &str = "\x1b_pi:/fc\x07";
/// Written after every text line so styles and hyperlinks never carry into the next line.
pub const SEGMENT_RESET: &str = "\x1b[0m\x1b]8;;\x07";

static OSC133_ZONE_PREFIX: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(?:\x1b\]133;[ABC](?:\x07|\x1b\\))+").unwrap());

/// Wrap text in fake cursor markers.
pub fn render_fake_cursor(text: &str) -> String {
    format!("{FAKE_CURSOR_START}{text}{FAKE_CURSOR_END}")
}

/// A renderable UI element.
pub trait Component {
    /// Render to lines for the given width. Each line must fit in `width` columns.
    fn render(&mut self, width: usize) -> Vec<String>;
    /// Handle keyboard input while focused. Returns whether the input was handled.
    fn handle_input(&mut self, _key: &Key) -> bool {
        false
    }
    /// Drop cached rendering state (theme change etc.).
    fn invalidate(&mut self) {}
    /// Called by the TUI when focus changes. A focused component should emit [`CURSOR_MARKER`].
    fn set_focused(&mut self, _focused: bool) {}
    /// Whether the component wants Kitty key release events (default: filtered out).
    fn wants_key_release(&self) -> bool {
        false
    }
}

/// Shared handle to a component.
pub type ComponentRef = Rc<RefCell<dyn Component>>;

/// Wrap a component in a shared handle. The result coerces to [`ComponentRef`].
pub fn shared<T: Component + 'static>(component: T) -> Rc<RefCell<T>> {
    Rc::new(RefCell::new(component))
}

/// Whether two component handles refer to the same component.
pub fn same_component(a: &ComponentRef, b: &ComponentRef) -> bool {
    std::ptr::eq(Rc::as_ptr(a) as *const (), Rc::as_ptr(b) as *const ())
}

impl<T: Component + ?Sized> Component for Rc<RefCell<T>> {
    fn render(&mut self, width: usize) -> Vec<String> {
        self.borrow_mut().render(width)
    }
    fn handle_input(&mut self, key: &Key) -> bool {
        self.borrow_mut().handle_input(key)
    }
    fn invalidate(&mut self) {
        self.borrow_mut().invalidate()
    }
    fn set_focused(&mut self, focused: bool) {
        self.borrow_mut().set_focused(focused)
    }
    fn wants_key_release(&self) -> bool {
        self.borrow().wants_key_release()
    }
}

impl<T: Component + ?Sized> Component for Box<T> {
    fn render(&mut self, width: usize) -> Vec<String> {
        (**self).render(width)
    }
    fn handle_input(&mut self, key: &Key) -> bool {
        (**self).handle_input(key)
    }
    fn invalidate(&mut self) {
        (**self).invalidate()
    }
    fn set_focused(&mut self, focused: bool) {
        (**self).set_focused(focused)
    }
    fn wants_key_release(&self) -> bool {
        (**self).wants_key_release()
    }
}

/// A component that stacks its children vertically.
#[derive(Default)]
pub struct Container {
    children: Vec<ComponentRef>,
}

impl Container {
    pub fn new() -> Self {
        Container {
            children: Vec::new(),
        }
    }

    pub fn add_child(&mut self, component: ComponentRef) {
        self.children.push(component);
    }

    /// Insert a child at `index` (clamped).
    pub fn insert_child(&mut self, index: usize, component: ComponentRef) {
        let i = index.min(self.children.len());
        self.children.insert(i, component);
    }

    pub fn remove_child(&mut self, component: &ComponentRef) {
        if let Some(i) = self
            .children
            .iter()
            .position(|c| same_component(c, component))
        {
            self.children.remove(i);
        }
    }

    pub fn contains(&self, component: &ComponentRef) -> bool {
        self.children.iter().any(|c| same_component(c, component))
    }

    pub fn clear(&mut self) {
        self.children.clear();
    }

    pub fn children(&self) -> &[ComponentRef] {
        &self.children
    }

    pub fn len(&self) -> usize {
        self.children.len()
    }

    pub fn is_empty(&self) -> bool {
        self.children.is_empty()
    }
}

impl Component for Container {
    fn render(&mut self, width: usize) -> Vec<String> {
        let mut lines = Vec::new();
        for child in &self.children {
            lines.extend(child.borrow_mut().render(width));
        }
        lines
    }

    fn invalidate(&mut self) {
        for child in &self.children {
            child.borrow_mut().invalidate();
        }
    }
}

/// Composite overlay content into a base line at a fixed column.
pub fn composite_line(
    base_line: &str,
    overlay_line: &str,
    start_col: usize,
    overlay_width: usize,
    total_width: usize,
) -> String {
    let after_start = start_col + overlay_width;
    let base = extract_segments(
        base_line,
        start_col,
        after_start,
        total_width.saturating_sub(after_start),
        true,
    );
    let (overlay_text, overlay_w) = slice_with_width(overlay_line, 0, overlay_width, true);
    let before_pad = start_col.saturating_sub(base.before_width);
    let overlay_pad = overlay_width.saturating_sub(overlay_w);
    let actual_before = start_col.max(base.before_width);
    let actual_overlay = overlay_width.max(overlay_w);
    let after_target = total_width.saturating_sub(actual_before + actual_overlay);
    let after_pad = after_target.saturating_sub(base.after_width);
    let mut result = String::with_capacity(base_line.len() + overlay_line.len() + 32);
    result.push_str(&base.before);
    result.push_str(&" ".repeat(before_pad));
    result.push_str(SEGMENT_RESET);
    result.push_str(&overlay_text);
    result.push_str(&" ".repeat(overlay_pad));
    result.push_str(SEGMENT_RESET);
    result.push_str(&base.after);
    result.push_str(&" ".repeat(after_pad));
    if visible_width(&result) <= total_width {
        result
    } else {
        slice_by_column(&result, 0, total_width, true)
    }
}

/// Anchor point for overlay positioning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OverlayAnchor {
    #[default]
    Center,
    TopLeft,
    TopRight,
    BottomLeft,
    BottomRight,
    TopCenter,
    BottomCenter,
    LeftCenter,
    RightCenter,
}

/// An absolute value or a percentage of a reference size.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SizeValue {
    Abs(i64),
    Percent(f64),
}

impl SizeValue {
    fn resolve(self, reference: usize) -> i64 {
        match self {
            SizeValue::Abs(v) => v,
            SizeValue::Percent(p) => ((reference as f64) * p / 100.0).floor() as i64,
        }
    }
}

/// Margins from the terminal edges.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct OverlayMargin {
    pub top: usize,
    pub right: usize,
    pub bottom: usize,
    pub left: usize,
}

impl OverlayMargin {
    pub fn all(v: usize) -> Self {
        OverlayMargin {
            top: v,
            right: v,
            bottom: v,
            left: v,
        }
    }
}

/// Overlay sizing and positioning options.
#[derive(Clone, Default)]
pub struct OverlayOptions {
    pub width: Option<SizeValue>,
    pub min_width: Option<usize>,
    pub max_height: Option<SizeValue>,
    pub anchor: OverlayAnchor,
    pub offset_x: i64,
    pub offset_y: i64,
    pub row: Option<SizeValue>,
    pub col: Option<SizeValue>,
    pub margin: OverlayMargin,
    /// Only render while this returns true for `(columns, rows)`.
    pub visible: Option<Rc<dyn Fn(usize, usize) -> bool>>,
    /// Don't capture keyboard focus when shown.
    pub non_capturing: bool,
}

/// Last rendered overlay rectangle (terminal-relative).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OverlayBounds {
    pub row: usize,
    pub col: usize,
    pub width: usize,
    pub height: usize,
}

/// Identifies a shown overlay.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct OverlayId(pub usize);

struct OverlayEntry {
    id: OverlayId,
    component: ComponentRef,
    options: OverlayOptions,
    pre_focus: Option<ComponentRef>,
    hidden: bool,
    focus_order: usize,
    bounds: Option<OverlayBounds>,
}

struct Layout {
    width: usize,
    row: usize,
    col: usize,
    max_height: Option<usize>,
}

fn resolve_overlay_layout(
    opt: &OverlayOptions,
    overlay_height: usize,
    term_width: usize,
    term_height: usize,
) -> Layout {
    let m = opt.margin;
    let avail_w = term_width.saturating_sub(m.left + m.right).max(1);
    let avail_h = term_height.saturating_sub(m.top + m.bottom).max(1);

    let mut width = opt
        .width
        .map(|w| w.resolve(term_width))
        .unwrap_or(80.min(avail_w) as i64);
    if let Some(min) = opt.min_width {
        width = width.max(min as i64);
    }
    let width = (width.min(avail_w as i64)).max(1) as usize;

    let max_height = opt
        .max_height
        .map(|h| (h.resolve(term_height).min(avail_h as i64)).max(1) as usize);
    let eff_h = max_height
        .map(|mh| overlay_height.min(mh))
        .unwrap_or(overlay_height);

    let anchor_row = |a: OverlayAnchor| -> i64 {
        match a {
            OverlayAnchor::TopLeft | OverlayAnchor::TopCenter | OverlayAnchor::TopRight => {
                m.top as i64
            }
            OverlayAnchor::BottomLeft
            | OverlayAnchor::BottomCenter
            | OverlayAnchor::BottomRight => m.top as i64 + avail_h as i64 - eff_h as i64,
            _ => m.top as i64 + (avail_h as i64 - eff_h as i64).div_euclid(2),
        }
    };
    let anchor_col = |a: OverlayAnchor| -> i64 {
        match a {
            OverlayAnchor::TopLeft | OverlayAnchor::LeftCenter | OverlayAnchor::BottomLeft => {
                m.left as i64
            }
            OverlayAnchor::TopRight | OverlayAnchor::RightCenter | OverlayAnchor::BottomRight => {
                m.left as i64 + avail_w as i64 - width as i64
            }
            _ => m.left as i64 + (avail_w as i64 - width as i64).div_euclid(2),
        }
    };

    let mut row = match opt.row {
        Some(SizeValue::Percent(p)) => {
            let max_row = avail_h.saturating_sub(eff_h) as f64;
            m.top as i64 + (max_row * p / 100.0).floor() as i64
        }
        Some(SizeValue::Abs(v)) => v,
        None => anchor_row(opt.anchor),
    };
    let mut col = match opt.col {
        Some(SizeValue::Percent(p)) => {
            let max_col = avail_w.saturating_sub(width) as f64;
            m.left as i64 + (max_col * p / 100.0).floor() as i64
        }
        Some(SizeValue::Abs(v)) => v,
        None => anchor_col(opt.anchor),
    };
    row += opt.offset_y;
    col += opt.offset_x;
    let row_max = term_height as i64 - m.bottom as i64 - eff_h as i64;
    let col_max = term_width as i64 - m.right as i64 - width as i64;
    let row = row.min(row_max).max(m.top as i64).max(0) as usize;
    let col = col.min(col_max).max(m.left as i64).max(0) as usize;
    Layout {
        width,
        row,
        col,
        max_height,
    }
}

/// Result of an input listener.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InputListenerResult {
    /// Continue with the input unchanged.
    Pass,
    /// Stop processing this input.
    Consume,
    /// Continue with replaced input data.
    Replace(String),
}

type InputListener = Box<dyn FnMut(&Key) -> InputListenerResult>;

/// Shared, always-current terminal size `(columns, rows)`, updated by the TUI on every render
/// and resize. Components that depend on the terminal height (like the editor) can hold a clone.
pub type SizeHandle = Rc<Cell<(u16, u16)>>;

/// The terminal UI: a root container plus overlays, rendered differentially into
/// the terminal's main screen.
pub struct Tui {
    terminal: Box<dyn Terminal>,
    root: Container,
    focused: Option<ComponentRef>,
    overlays: Vec<OverlayEntry>,
    next_overlay_id: usize,
    focus_order_counter: usize,
    input_listeners: Vec<(usize, InputListener)>,
    next_listener_id: usize,
    on_debug: Option<Box<dyn FnMut()>>,
    size: SizeHandle,

    previous_lines: Vec<String>,
    previous_raw_lines: Vec<String>,
    previous_pure_rows: usize,
    previous_width: i64,
    previous_height: i64,
    cursor_row: usize,
    hardware_cursor_row: usize,
    max_lines_rendered: usize,
    previous_viewport_top: usize,
    full_redraw_count: usize,
    show_hardware_cursor: bool,
    clear_on_shrink: bool,
    render_requested: bool,
    stopped: bool,
    started: bool,
}

impl Tui {
    pub fn new(terminal: Box<dyn Terminal>) -> Self {
        let size = terminal.size();
        let show_hw = std::env::var("PI_HARDWARE_CURSOR")
            .map(|v| v == "1")
            .unwrap_or(false);
        let clear_on_shrink = std::env::var("PI_CLEAR_ON_SHRINK")
            .map(|v| v == "1")
            .unwrap_or(false);
        Tui {
            terminal,
            root: Container::new(),
            focused: None,
            overlays: Vec::new(),
            next_overlay_id: 1,
            focus_order_counter: 0,
            input_listeners: Vec::new(),
            next_listener_id: 1,
            on_debug: None,
            size: Rc::new(Cell::new(size)),
            previous_lines: Vec::new(),
            previous_raw_lines: Vec::new(),
            previous_pure_rows: 0,
            previous_width: 0,
            previous_height: 0,
            cursor_row: 0,
            hardware_cursor_row: 0,
            max_lines_rendered: 0,
            previous_viewport_top: 0,
            full_redraw_count: 0,
            show_hardware_cursor: show_hw,
            clear_on_shrink,
            render_requested: false,
            stopped: false,
            started: false,
        }
    }

    // ---- tree -----------------------------------------------------------

    pub fn add_child(&mut self, component: ComponentRef) {
        self.root.add_child(component);
        self.request_render();
    }

    pub fn insert_child(&mut self, index: usize, component: ComponentRef) {
        self.root.insert_child(index, component);
        self.request_render();
    }

    pub fn remove_child(&mut self, component: &ComponentRef) {
        self.root.remove_child(component);
        self.request_render();
    }

    pub fn clear_children(&mut self) {
        self.root.clear();
        self.request_render();
    }

    pub fn root(&self) -> &Container {
        &self.root
    }

    pub fn root_mut(&mut self) -> &mut Container {
        &mut self.root
    }

    pub fn terminal(&self) -> &dyn Terminal {
        self.terminal.as_ref()
    }

    pub fn terminal_mut(&mut self) -> &mut dyn Terminal {
        self.terminal.as_mut()
    }

    /// Shared handle to the current terminal size.
    pub fn size_handle(&self) -> SizeHandle {
        self.size.clone()
    }

    /// Invalidate all components.
    pub fn invalidate(&mut self) {
        self.root.invalidate();
        for o in &self.overlays {
            o.component.borrow_mut().invalidate();
        }
    }

    // ---- settings -------------------------------------------------------

    pub fn full_redraws(&self) -> usize {
        self.full_redraw_count
    }

    pub fn show_hardware_cursor(&self) -> bool {
        self.show_hardware_cursor
    }

    pub fn set_show_hardware_cursor(&mut self, enabled: bool) {
        if enabled != self.show_hardware_cursor {
            self.previous_pure_rows = 0;
        }
        self.show_hardware_cursor = enabled;
        if !enabled {
            self.terminal.hide_cursor();
        }
        self.request_render();
    }

    pub fn clear_on_shrink(&self) -> bool {
        self.clear_on_shrink
    }

    pub fn set_clear_on_shrink(&mut self, enabled: bool) {
        self.clear_on_shrink = enabled;
    }

    /// Callback for the debug key (Shift+Ctrl+D).
    pub fn set_on_debug(&mut self, f: Option<Box<dyn FnMut()>>) {
        self.on_debug = f;
    }

    // ---- focus ----------------------------------------------------------

    pub fn focused(&self) -> Option<ComponentRef> {
        self.focused.clone()
    }

    pub fn is_focused(&self, component: &ComponentRef) -> bool {
        self.focused
            .as_ref()
            .map(|f| same_component(f, component))
            .unwrap_or(false)
    }

    pub fn set_focus(&mut self, component: Option<ComponentRef>) {
        if let Some(prev) = self.focused.take() {
            if let Ok(mut p) = prev.try_borrow_mut() {
                p.set_focused(false);
            }
        }
        if let Some(next) = &component {
            if let Ok(mut n) = next.try_borrow_mut() {
                n.set_focused(true);
            }
        }
        self.focused = component;
        self.request_render();
    }

    // ---- overlays -------------------------------------------------------

    fn is_overlay_visible(&self, e: &OverlayEntry) -> bool {
        if e.hidden {
            return false;
        }
        match &e.options.visible {
            Some(f) => {
                let (c, r) = self.terminal.size();
                f(c as usize, r as usize)
            }
            None => true,
        }
    }

    fn topmost_visible_overlay(&self) -> Option<&OverlayEntry> {
        self.overlays
            .iter()
            .filter(|o| !o.options.non_capturing && self.is_overlay_visible(o))
            .max_by_key(|o| o.focus_order)
    }

    /// Show an overlay; it captures focus unless `non_capturing`.
    pub fn show_overlay(&mut self, component: ComponentRef, options: OverlayOptions) -> OverlayId {
        let id = OverlayId(self.next_overlay_id);
        self.next_overlay_id += 1;
        self.focus_order_counter += 1;
        let entry = OverlayEntry {
            id,
            component: component.clone(),
            options,
            pre_focus: self.focused.clone(),
            hidden: false,
            focus_order: self.focus_order_counter,
            bounds: None,
        };
        let capture = !entry.options.non_capturing && self.is_overlay_visible(&entry);
        self.overlays.push(entry);
        if capture {
            self.set_focus(Some(component));
        }
        if !self.stopped {
            self.terminal.hide_cursor();
        }
        self.request_render();
        id
    }

    fn remove_overlay_at(&mut self, index: usize) {
        let entry = self.overlays.remove(index);
        for o in &mut self.overlays {
            if let Some(pf) = &o.pre_focus {
                if same_component(pf, &entry.component) {
                    o.pre_focus = entry.pre_focus.clone();
                }
            }
        }
        if self.is_focused(&entry.component) {
            let next = self
                .topmost_visible_overlay()
                .map(|o| o.component.clone())
                .or(entry.pre_focus.clone());
            self.set_focus(next);
        }
        if self.overlays.is_empty() && !self.stopped {
            self.terminal.hide_cursor();
        }
        self.request_render();
    }

    /// Permanently remove an overlay.
    pub fn hide_overlay_by_id(&mut self, id: OverlayId) {
        if let Some(i) = self.overlays.iter().position(|o| o.id == id) {
            self.remove_overlay_at(i);
        }
    }

    /// Remove the most recently shown overlay.
    pub fn hide_overlay(&mut self) {
        if !self.overlays.is_empty() {
            let i = self.overlays.len() - 1;
            self.remove_overlay_at(i);
        }
    }

    /// Temporarily hide or show an overlay.
    pub fn set_overlay_hidden(&mut self, id: OverlayId, hidden: bool) {
        let Some(i) = self.overlays.iter().position(|o| o.id == id) else {
            return;
        };
        if self.overlays[i].hidden == hidden {
            return;
        }
        self.overlays[i].hidden = hidden;
        let component = self.overlays[i].component.clone();
        if hidden {
            if self.is_focused(&component) {
                let pre = self.overlays[i].pre_focus.clone();
                let next = self
                    .topmost_visible_overlay()
                    .map(|o| o.component.clone())
                    .or(pre);
                self.set_focus(next);
            }
        } else if !self.overlays[i].options.non_capturing
            && self.is_overlay_visible(&self.overlays[i])
        {
            self.focus_order_counter += 1;
            self.overlays[i].focus_order = self.focus_order_counter;
            self.set_focus(Some(component));
        }
        self.request_render();
    }

    pub fn is_overlay_hidden(&self, id: OverlayId) -> bool {
        self.overlays
            .iter()
            .find(|o| o.id == id)
            .map(|o| o.hidden)
            .unwrap_or(true)
    }

    /// Focus an overlay and bring it to the front.
    pub fn focus_overlay(&mut self, id: OverlayId) {
        let Some(i) = self.overlays.iter().position(|o| o.id == id) else {
            return;
        };
        if !self.is_overlay_visible(&self.overlays[i]) {
            return;
        }
        self.focus_order_counter += 1;
        self.overlays[i].focus_order = self.focus_order_counter;
        let c = self.overlays[i].component.clone();
        self.set_focus(Some(c));
    }

    /// Release an overlay's focus to the next visible overlay or its previous focus target.
    pub fn unfocus_overlay(&mut self, id: OverlayId) {
        let Some(i) = self.overlays.iter().position(|o| o.id == id) else {
            return;
        };
        let component = self.overlays[i].component.clone();
        if !self.is_focused(&component) {
            return;
        }
        let pre = self.overlays[i].pre_focus.clone();
        let top = self
            .topmost_visible_overlay()
            .filter(|o| o.id != id)
            .map(|o| o.component.clone());
        self.set_focus(top.or(pre));
    }

    pub fn is_overlay_focused(&self, id: OverlayId) -> bool {
        self.overlays
            .iter()
            .find(|o| o.id == id)
            .map(|o| self.is_focused(&o.component))
            .unwrap_or(false)
    }

    pub fn overlay_bounds(&self, id: OverlayId) -> Option<OverlayBounds> {
        let o = self.overlays.iter().find(|o| o.id == id)?;
        if !self.is_overlay_visible(o) {
            return None;
        }
        o.bounds
    }

    /// Whether any overlay is visible.
    pub fn has_overlay(&self) -> bool {
        self.overlays.iter().any(|o| self.is_overlay_visible(o))
    }

    // ---- input ----------------------------------------------------------

    /// Add a listener that sees input before the focused component. Returns its id.
    pub fn add_input_listener(
        &mut self,
        listener: impl FnMut(&Key) -> InputListenerResult + 'static,
    ) -> usize {
        let id = self.next_listener_id;
        self.next_listener_id += 1;
        self.input_listeners.push((id, Box::new(listener)));
        id
    }

    pub fn remove_input_listener(&mut self, id: usize) {
        self.input_listeners.retain(|(i, _)| *i != id);
    }

    /// Dispatch one input event: listeners, debug key, then the focused component.
    pub fn handle_input(&mut self, key: &Key) {
        let mut key = key.clone();
        if !self.input_listeners.is_empty() {
            for (_, l) in self.input_listeners.iter_mut() {
                match l(&key) {
                    InputListenerResult::Consume => return,
                    InputListenerResult::Replace(s) => key = Key::new(s),
                    InputListenerResult::Pass => {}
                }
            }
            if key.raw().is_empty() {
                return;
            }
        }
        if key.matches("shift+ctrl+d") {
            if let Some(cb) = self.on_debug.as_mut() {
                cb();
                return;
            }
        }
        // A focused overlay that became invisible hands focus on.
        if let Some(focused) = self.focused.clone() {
            if let Some(o) = self
                .overlays
                .iter()
                .find(|o| same_component(&o.component, &focused))
            {
                if !self.is_overlay_visible(o) {
                    let pre = o.pre_focus.clone();
                    let next = self
                        .topmost_visible_overlay()
                        .map(|t| t.component.clone())
                        .or(pre);
                    self.set_focus(next);
                }
            }
        }
        if let Some(focused) = self.focused.clone() {
            let Ok(mut f) = focused.try_borrow_mut() else {
                return;
            };
            if key.is_release() && !f.wants_key_release() {
                return;
            }
            f.handle_input(&key);
            drop(f);
            self.request_render();
        }
    }

    /// Handle a terminal event (input or resize).
    pub fn handle_event(&mut self, event: TerminalEvent) {
        match event {
            TerminalEvent::Input(k) => self.handle_input(&k),
            TerminalEvent::Resize(c, r) => {
                self.size.set((c, r));
                self.request_render();
            }
        }
    }

    /// 仅派发一个事件，调用方可在下一键到达前更新焦点，帧末再统一渲染。
    pub fn poll_and_handle_one(&mut self, timeout: Option<Duration>) -> bool {
        let Some(event) = self.terminal.poll_event(timeout) else {
            return false;
        };
        self.handle_event(event);
        true
    }

    /// Wait up to `timeout` for terminal events, handle all available ones, then render if
    /// needed. Returns whether any event was handled.
    pub fn tick(&mut self, timeout: Duration) -> bool {
        let handled = self.poll_and_handle_one(Some(timeout));
        if handled {
            while self.poll_and_handle_one(None) {}
        }
        self.render_if_needed();
        handled
    }

    // ---- lifecycle ------------------------------------------------------

    pub fn start(&mut self) -> std::io::Result<()> {
        self.terminal.start()?;
        self.stopped = false;
        self.started = true;
        self.terminal.hide_cursor();
        self.size.set(self.terminal.size());
        self.request_render();
        Ok(())
    }

    /// Stop: move the cursor below the content and restore the terminal.
    pub fn stop(&mut self) {
        self.stop_with(false);
    }

    /// Stop; with `preserve_screen` the output is left untouched for another renderer.
    pub fn stop_with(&mut self, preserve_screen: bool) {
        if self.stopped {
            return;
        }
        self.stopped = true;
        if !preserve_screen && !self.previous_lines.is_empty() {
            let target = self.previous_lines.len() as i64 - 1;
            let diff = target - self.hardware_cursor_row as i64;
            let mut out = String::new();
            if diff > 0 {
                out.push_str(&format!("\x1b[{diff}B"));
            } else if diff < 0 {
                out.push_str(&format!("\x1b[{}A", -diff));
            }
            out.push_str("\r\n");
            self.terminal.write(&out);
        }
        self.terminal.show_cursor();
        self.terminal
            .drain_input(Duration::from_millis(200), Duration::from_millis(20));
        self.terminal.stop();
        self.started = false;
    }

    pub fn is_stopped(&self) -> bool {
        self.stopped
    }

    // ---- rendering ------------------------------------------------------

    /// Mark that a render is needed (performed by [`Tui::render_if_needed`] / [`Tui::tick`]).
    pub fn request_render(&mut self) {
        self.render_requested = true;
    }

    /// Request a full redraw (clears screen and scrollback on the next render).
    pub fn request_full_render(&mut self) {
        self.reset_render_state();
        self.render_requested = true;
    }

    pub fn needs_render(&self) -> bool {
        self.render_requested
    }

    /// Render if requested.
    pub fn render_if_needed(&mut self) {
        if self.render_requested && !self.stopped {
            self.render_requested = false;
            self.do_render();
        }
    }

    /// Render immediately; `force` resets the render state first (full redraw).
    pub fn render_now(&mut self, force: bool) {
        if force {
            self.reset_render_state();
        }
        self.render_requested = false;
        self.do_render();
    }

    fn reset_render_state(&mut self) {
        self.previous_lines.clear();
        self.previous_raw_lines.clear();
        self.previous_pure_rows = 0;
        self.previous_width = -1;
        self.previous_height = -1;
        self.cursor_row = 0;
        self.hardware_cursor_row = 0;
        self.max_lines_rendered = 0;
        self.previous_viewport_top = 0;
    }

    /// Render the component tree (without overlays) to lines.
    pub fn render_lines(&mut self, width: usize) -> Vec<String> {
        self.root.render(width)
    }

    fn resolve_fake_cursor(&self, line: &str) -> String {
        if !line.contains(FAKE_CURSOR_START) {
            return line.to_string();
        }
        let mut s = line.to_string();
        if self.show_hardware_cursor {
            let pat = format!("{CURSOR_MARKER}{FAKE_CURSOR_START}");
            if let Some(p) = s.find(&pat) {
                let inner_start = p + pat.len();
                let rest = &s[inner_start..];
                let (inner, tail) = match rest.find(FAKE_CURSOR_END) {
                    Some(e) => (&rest[..e], &rest[e + FAKE_CURSOR_END.len()..]),
                    None => (rest, ""),
                };
                s = format!("{}{}{}{}", &s[..p], CURSOR_MARKER, inner, tail);
            }
        }
        s.replace(FAKE_CURSOR_START, "\x1b[7m")
            .replace(FAKE_CURSOR_END, "\x1b[27m")
    }

    fn prepare_text_line(line: &str, width: usize) -> String {
        let line = if line.contains(CURSOR_MARKER) {
            line.replace(CURSOR_MARKER, "")
        } else {
            line.to_string()
        };
        let line = normalize_terminal_output(&line);
        // Lines wider than the terminal would wrap and corrupt the diff; truncate them.
        if visible_width(&line) > width {
            slice_by_column(&line, 0, width, true)
        } else {
            line
        }
    }

    fn composite_overlays(
        &mut self,
        lines: Vec<String>,
        term_width: usize,
        term_height: usize,
    ) -> Vec<String> {
        if self.overlays.is_empty() {
            return lines;
        }
        let mut result = lines;
        for o in &mut self.overlays {
            o.bounds = None;
        }
        let mut order: Vec<usize> = (0..self.overlays.len())
            .filter(|&i| self.is_overlay_visible(&self.overlays[i]))
            .collect();
        order.sort_by_key(|&i| self.overlays[i].focus_order);

        let mut rendered: Vec<(Vec<String>, usize, usize, usize)> = Vec::new();
        let mut min_lines = result.len();
        for i in order {
            let opts = self.overlays[i].options.clone();
            let layout = resolve_overlay_layout(&opts, 0, term_width, term_height);
            let raw = self.overlays[i].component.borrow_mut().render(layout.width);
            let mut olines: Vec<String> = raw.iter().map(|l| self.resolve_fake_cursor(l)).collect();
            if let Some(mh) = layout.max_height {
                olines.truncate(mh);
            }
            let final_layout = resolve_overlay_layout(&opts, olines.len(), term_width, term_height);
            self.overlays[i].bounds = Some(OverlayBounds {
                row: final_layout.row,
                col: final_layout.col,
                width: layout.width,
                height: olines.len(),
            });
            min_lines = min_lines.max(final_layout.row + olines.len());
            rendered.push((olines, final_layout.row, final_layout.col, layout.width));
        }
        let working_height = result.len().max(term_height).max(min_lines);
        while result.len() < working_height {
            result.push(String::new());
        }
        let viewport_start = working_height.saturating_sub(term_height);
        for (olines, row, col, w) in rendered {
            for (i, ol) in olines.iter().enumerate() {
                let idx = viewport_start + row + i;
                if idx < result.len() {
                    let truncated = if visible_width(ol) > w {
                        slice_by_column(ol, 0, w, true)
                    } else {
                        ol.clone()
                    };
                    result[idx] = composite_line(&result[idx], &truncated, col, w, term_width);
                }
            }
        }
        result
    }

    fn extract_cursor_position(lines: &mut [String], height: usize) -> Option<(usize, usize)> {
        let top = lines.len().saturating_sub(height);
        for row in (top..lines.len()).rev() {
            if let Some(idx) = lines[row].find(CURSOR_MARKER) {
                let col = visible_width(&lines[row][..idx]);
                lines[row] = lines[row].replace(CURSOR_MARKER, "");
                return Some((row, col));
            }
        }
        None
    }

    fn position_hardware_cursor(&mut self, cursor: Option<(usize, usize)>, total_lines: usize) {
        let Some((row, col)) = cursor.filter(|_| total_lines > 0) else {
            self.terminal.hide_cursor();
            return;
        };
        let target_row = row.min(total_lines - 1);
        let delta = target_row as i64 - self.hardware_cursor_row as i64;
        let mut buf = String::new();
        if delta > 0 {
            buf.push_str(&format!("\x1b[{delta}B"));
        } else if delta < 0 {
            buf.push_str(&format!("\x1b[{}A", -delta));
        }
        buf.push_str(&format!("\x1b[{}G", col + 1));
        self.terminal.write(&buf);
        self.hardware_cursor_row = target_row;
        if self.show_hardware_cursor {
            self.terminal.show_cursor();
        } else {
            self.terminal.hide_cursor();
        }
    }

    fn do_render(&mut self) {
        if self.stopped {
            return;
        }
        let (cols, rows) = self.terminal.size();
        self.size.set((cols, rows));
        let width = cols.max(1) as usize;
        let height = rows.max(1) as usize;
        let width_changed = self.previous_width != 0 && self.previous_width != width as i64;
        let height_changed = self.previous_height != 0 && self.previous_height != height as i64;
        let previous_buffer_length = if self.previous_height > 0 {
            self.previous_viewport_top + self.previous_height as usize
        } else {
            height
        };
        let mut prev_viewport_top = if height_changed {
            previous_buffer_length.saturating_sub(height)
        } else {
            self.previous_viewport_top
        };
        let mut viewport_top = prev_viewport_top;
        let mut hardware_cursor_row = self.hardware_cursor_row;

        // ---- prepare frame ----
        let raw_lines = self.root.render(width);
        let mut pure_rows = raw_lines.len().saturating_sub(height);
        let reuse_end = self.previous_pure_rows.min(pure_rows);
        let mut lines: Vec<String> = Vec::with_capacity(raw_lines.len());
        for (i, raw) in raw_lines.iter().enumerate() {
            if i < reuse_end && self.previous_raw_lines.get(i) == Some(raw) {
                lines.push(self.previous_lines[i].clone());
                continue;
            }
            let stripped = OSC133_ZONE_PREFIX.replace(raw, "");
            let mut l = self.resolve_fake_cursor(&stripped);
            if i < pure_rows {
                l = Self::prepare_text_line(&l, width);
            }
            lines.push(l);
        }
        if !self.overlays.is_empty() {
            let before = lines.clone();
            let composited = self.composite_overlays(lines, width, height);
            for i in 0..pure_rows {
                if composited[i] != before[i] {
                    pure_rows = i;
                    break;
                }
            }
            lines = composited;
        }
        let cursor_pos = Self::extract_cursor_position(&mut lines, height);
        for l in lines.iter_mut().skip(pure_rows) {
            *l = Self::prepare_text_line(l, width);
        }
        let new_lines = lines;

        let line_diff = |target_row: usize, hw: usize, pvt: usize, vt: usize| -> i64 {
            let current_screen_row = hw as i64 - pvt as i64;
            let target_screen_row = target_row as i64 - vt as i64;
            target_screen_row - current_screen_row
        };

        let first_render = self.previous_lines.is_empty() && !width_changed && !height_changed;
        let shrink_clear = self.clear_on_shrink
            && new_lines.len() < self.max_lines_rendered
            && self.overlays.is_empty();
        if first_render || width_changed || height_changed || shrink_clear {
            let clear = !first_render;
            self.full_render(
                raw_lines, new_lines, pure_rows, cursor_pos, width, height, clear,
            );
            return;
        }

        // ---- find changed range ----
        let max_lines = new_lines.len().max(self.previous_lines.len());
        let mut first_changed: Option<usize> = None;
        let mut last_changed = 0usize;
        for i in 0..max_lines {
            if self.previous_lines.get(i) != new_lines.get(i) {
                if first_changed.is_none() {
                    first_changed = Some(i);
                }
                last_changed = i;
            }
        }
        let Some(first_changed) = first_changed else {
            self.position_hardware_cursor(cursor_pos, new_lines.len());
            self.commit(raw_lines, new_lines, pure_rows);
            self.previous_viewport_top = prev_viewport_top;
            self.previous_height = height as i64;
            return;
        };
        let appended = new_lines.len() > self.previous_lines.len();
        let append_start =
            appended && first_changed == self.previous_lines.len() && first_changed > 0;

        // ---- only deletions ----
        if first_changed >= new_lines.len() {
            if self.previous_lines.len() > new_lines.len() {
                let target_row = new_lines.len().saturating_sub(1);
                if target_row < prev_viewport_top {
                    self.full_render(
                        raw_lines, new_lines, pure_rows, cursor_pos, width, height, true,
                    );
                    return;
                }
                let extra = self.previous_lines.len() - new_lines.len();
                if extra > height {
                    self.full_render(
                        raw_lines, new_lines, pure_rows, cursor_pos, width, height, true,
                    );
                    return;
                }
                let mut out = String::from("\x1b[?2026h");
                let d = line_diff(
                    target_row,
                    hardware_cursor_row,
                    prev_viewport_top,
                    viewport_top,
                );
                if d > 0 {
                    out.push_str(&format!("\x1b[{d}B"));
                } else if d < 0 {
                    out.push_str(&format!("\x1b[{}A", -d));
                }
                out.push('\r');
                let clear_start_offset = if new_lines.is_empty() { 0 } else { 1 };
                if extra > 0 && clear_start_offset > 0 {
                    out.push_str(&format!("\x1b[{clear_start_offset}B"));
                }
                for i in 0..extra {
                    out.push_str("\r\x1b[2K");
                    if i + 1 < extra {
                        out.push_str("\x1b[1B");
                    }
                }
                let move_back = (extra + clear_start_offset).saturating_sub(1);
                if move_back > 0 {
                    out.push_str(&format!("\x1b[{move_back}A"));
                }
                out.push_str("\x1b[?2026l");
                self.terminal.write(&out);
                self.cursor_row = target_row;
                self.hardware_cursor_row = target_row;
            }
            self.position_hardware_cursor(cursor_pos, new_lines.len());
            self.commit(raw_lines, new_lines, pure_rows);
            self.previous_width = width as i64;
            self.previous_height = height as i64;
            self.previous_viewport_top = prev_viewport_top;
            return;
        }

        // Changes above the visible viewport can't be reached: full redraw.
        if first_changed < prev_viewport_top {
            self.full_render(
                raw_lines, new_lines, pure_rows, cursor_pos, width, height, true,
            );
            return;
        }

        // ---- differential update ----
        let mut out = String::from("\x1b[?2026h");
        let prev_viewport_bottom = prev_viewport_top + height - 1;
        let move_target_row = if append_start {
            first_changed - 1
        } else {
            first_changed
        };
        if move_target_row > prev_viewport_bottom {
            let current_screen_row =
                (hardware_cursor_row as i64 - prev_viewport_top as i64).clamp(0, height as i64 - 1);
            let move_to_bottom = height as i64 - 1 - current_screen_row;
            if move_to_bottom > 0 {
                out.push_str(&format!("\x1b[{move_to_bottom}B"));
            }
            let scroll = move_target_row - prev_viewport_bottom;
            out.push_str(&"\r\n".repeat(scroll));
            prev_viewport_top += scroll;
            viewport_top += scroll;
            hardware_cursor_row = move_target_row;
        }
        let d = line_diff(
            move_target_row,
            hardware_cursor_row,
            prev_viewport_top,
            viewport_top,
        );
        if d > 0 {
            out.push_str(&format!("\x1b[{d}B"));
        } else if d < 0 {
            out.push_str(&format!("\x1b[{}A", -d));
        }
        out.push_str(if append_start { "\r\n" } else { "\r" });

        let render_end = last_changed.min(new_lines.len() - 1);
        for (i, line) in new_lines
            .iter()
            .enumerate()
            .take(render_end + 1)
            .skip(first_changed)
        {
            if i > first_changed {
                out.push_str("\r\n");
            }
            out.push_str("\x1b[2K");
            out.push_str(line);
            out.push_str(SEGMENT_RESET);
        }
        let mut final_cursor_row = render_end;
        if self.previous_lines.len() > new_lines.len() {
            if render_end < new_lines.len() - 1 {
                let move_down = new_lines.len() - 1 - render_end;
                out.push_str(&format!("\x1b[{move_down}B"));
                final_cursor_row = new_lines.len() - 1;
            }
            let extra = self.previous_lines.len() - new_lines.len();
            for _ in 0..extra {
                out.push_str("\r\n\x1b[2K");
            }
            out.push_str(&format!("\x1b[{extra}A"));
        }
        out.push_str("\x1b[?2026l");
        self.terminal.write(&out);

        self.cursor_row = new_lines.len().saturating_sub(1);
        self.hardware_cursor_row = final_cursor_row;
        self.max_lines_rendered = self.max_lines_rendered.max(new_lines.len());
        self.previous_viewport_top =
            prev_viewport_top.max((final_cursor_row + 1).saturating_sub(height));
        let n = new_lines.len();
        self.position_hardware_cursor(cursor_pos, n);
        self.commit(raw_lines, new_lines, pure_rows);
        self.previous_width = width as i64;
        self.previous_height = height as i64;
    }

    #[allow(clippy::too_many_arguments)]
    fn full_render(
        &mut self,
        raw_lines: Vec<String>,
        new_lines: Vec<String>,
        pure_rows: usize,
        cursor_pos: Option<(usize, usize)>,
        width: usize,
        height: usize,
        clear: bool,
    ) {
        self.full_redraw_count += 1;
        let mut out = String::from("\x1b[?2026h");
        if clear {
            out.push_str("\x1b[2J\x1b[H\x1b[3J");
        }
        for (i, line) in new_lines.iter().enumerate() {
            if i > 0 {
                out.push_str("\r\n");
            }
            out.push_str(line);
            out.push_str(SEGMENT_RESET);
        }
        out.push_str("\x1b[?2026l");
        self.terminal.write(&out);
        self.cursor_row = new_lines.len().saturating_sub(1);
        self.hardware_cursor_row = self.cursor_row;
        if clear {
            self.max_lines_rendered = new_lines.len();
        } else {
            self.max_lines_rendered = self.max_lines_rendered.max(new_lines.len());
        }
        let buffer_length = height.max(new_lines.len());
        self.previous_viewport_top = buffer_length - height;
        let n = new_lines.len();
        self.position_hardware_cursor(cursor_pos, n);
        self.commit(raw_lines, new_lines, pure_rows);
        self.previous_width = width as i64;
        self.previous_height = height as i64;
    }

    fn commit(&mut self, raw_lines: Vec<String>, lines: Vec<String>, pure_rows: usize) {
        self.previous_lines = lines;
        self.previous_raw_lines = raw_lines;
        self.previous_pure_rows = pure_rows;
    }

    /// The lines as last written (without the trailing [`SEGMENT_RESET`]s).
    pub fn previous_lines(&self) -> &[String] {
        &self.previous_lines
    }
}

impl Drop for Tui {
    fn drop(&mut self) {
        if self.started && !self.stopped {
            self.stop();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::terminal::VirtualTerminal;

    struct Lines(Vec<String>);
    impl Component for Lines {
        fn render(&mut self, _w: usize) -> Vec<String> {
            self.0.clone()
        }
    }

    fn lines(v: &[&str]) -> Rc<RefCell<Lines>> {
        shared(Lines(v.iter().map(|s| s.to_string()).collect()))
    }

    fn setup(cols: u16, rows: u16, content: &[&str]) -> (Tui, VirtualTerminal, Rc<RefCell<Lines>>) {
        let vt = VirtualTerminal::new(cols, rows);
        let mut tui = Tui::new(Box::new(vt.clone()));
        tui.set_show_hardware_cursor(false);
        let c = lines(content);
        tui.add_child(c.clone());
        tui.start().unwrap();
        tui.render_if_needed();
        (tui, vt, c)
    }

    #[test]
    fn first_render_writes_all_lines() {
        let (tui, vt, _c) = setup(20, 5, &["one", "two", "three"]);
        assert_eq!(vt.viewport(), vec!["one", "two", "three", "", ""]);
        assert_eq!(tui.full_redraws(), 1);
        let out = vt.output();
        assert!(out.contains("\x1b[?2026h"));
        assert!(out.contains("\x1b[?2026l"));
        assert!(out.contains(SEGMENT_RESET));
    }

    #[test]
    fn only_changed_lines_rewritten() {
        let (mut tui, vt, c) = setup(20, 5, &["one", "two", "three"]);
        vt.clear_writes();
        c.borrow_mut().0[1] = "TWO".into();
        tui.request_render();
        tui.render_if_needed();
        let out = vt.take_output();
        assert!(out.contains("TWO"));
        assert!(!out.contains("one"));
        assert!(!out.contains("three"));
        assert!(!out.contains("\x1b[2J"));
        assert_eq!(vt.viewport(), vec!["one", "TWO", "three", "", ""]);
        assert_eq!(tui.full_redraws(), 1);

        // No change: nothing but cursor bookkeeping.
        tui.request_render();
        tui.render_if_needed();
        let out = vt.take_output();
        assert!(!out.contains("one") && !out.contains("TWO"));
    }

    #[test]
    fn appended_and_removed_lines() {
        let (mut tui, vt, c) = setup(20, 5, &["a", "b"]);
        c.borrow_mut().0.push("c".into());
        tui.request_render();
        tui.render_if_needed();
        assert_eq!(vt.viewport(), vec!["a", "b", "c", "", ""]);
        c.borrow_mut().0.truncate(1);
        tui.request_render();
        tui.render_if_needed();
        assert_eq!(vt.viewport(), vec!["a", "", "", "", ""]);
        c.borrow_mut().0 = vec!["x".into(), "y".into()];
        tui.request_render();
        tui.render_if_needed();
        assert_eq!(vt.viewport(), vec!["x", "y", "", "", ""]);
        assert_eq!(tui.full_redraws(), 1);
    }

    #[test]
    fn width_change_triggers_full_redraw() {
        let (mut tui, vt, _c) = setup(20, 5, &["one", "two"]);
        vt.clear_writes();
        vt.resize(30, 5);
        while let Some(ev) = tui.terminal_mut().poll_event(None) {
            tui.handle_event(ev);
        }
        tui.render_if_needed();
        let out = vt.take_output();
        assert!(out.contains("\x1b[2J\x1b[H\x1b[3J"));
        assert!(out.contains("one") && out.contains("two"));
        assert_eq!(tui.full_redraws(), 2);
        assert_eq!(vt.viewport()[..2], ["one".to_string(), "two".to_string()]);
    }

    #[test]
    fn content_taller_than_screen_scrolls() {
        let content: Vec<String> = (0..8).map(|i| format!("line{i}")).collect();
        let refs: Vec<&str> = content.iter().map(|s| s.as_str()).collect();
        let (mut tui, vt, c) = setup(20, 4, &refs);
        assert_eq!(vt.viewport(), vec!["line4", "line5", "line6", "line7"]);
        // Change the last line: differential, no full redraw.
        c.borrow_mut().0[7] = "LAST".into();
        tui.request_render();
        tui.render_if_needed();
        assert_eq!(vt.viewport(), vec!["line4", "line5", "line6", "LAST"]);
        assert_eq!(tui.full_redraws(), 1);
        // Append lines.
        c.borrow_mut().0.push("new1".into());
        c.borrow_mut().0.push("new2".into());
        tui.request_render();
        tui.render_if_needed();
        assert_eq!(vt.viewport(), vec!["line6", "LAST", "new1", "new2"]);
        assert_eq!(tui.full_redraws(), 1);
        // Change a line in scrollback -> full redraw.
        c.borrow_mut().0[0] = "changed".into();
        tui.request_render();
        tui.render_if_needed();
        assert_eq!(tui.full_redraws(), 2);
        assert_eq!(vt.viewport(), vec!["line6", "LAST", "new1", "new2"]);
    }

    #[test]
    fn overwide_lines_are_truncated() {
        let (_tui, vt, _c) = setup(5, 3, &["abcdefghij"]);
        assert_eq!(vt.viewport()[0], "abcde");
    }

    struct Cursorish {
        focused: bool,
    }
    impl Component for Cursorish {
        fn render(&mut self, _w: usize) -> Vec<String> {
            let m = if self.focused { CURSOR_MARKER } else { "" };
            vec![format!("ab{m}{}", render_fake_cursor("c"))]
        }
        fn set_focused(&mut self, f: bool) {
            self.focused = f;
        }
    }

    #[test]
    fn cursor_marker_positions_hardware_cursor() {
        let vt = VirtualTerminal::new(20, 5);
        let mut tui = Tui::new(Box::new(vt.clone()));
        tui.set_show_hardware_cursor(true);
        let c = shared(Cursorish { focused: false });
        tui.add_child(c.clone());
        tui.set_focus(Some(c.clone()));
        tui.start().unwrap();
        tui.render_if_needed();
        let out = vt.output();
        assert!(!out.contains(CURSOR_MARKER));
        assert!(!out.contains(FAKE_CURSOR_START));
        // Fake cursor dropped because the hardware cursor is shown there.
        assert!(!out.contains("\x1b[7m"));
        assert!(out.contains("\x1b[3G"));
        assert_eq!(vt.cursor(), (2, 0));
        assert!(vt.cursor_visible());

        tui.set_show_hardware_cursor(false);
        tui.render_if_needed();
        assert!(vt.output().contains("\x1b[7mc\x1b[27m"));
    }

    struct Echo {
        got: Rc<RefCell<Vec<String>>>,
    }
    impl Component for Echo {
        fn render(&mut self, _w: usize) -> Vec<String> {
            vec!["echo".into()]
        }
        fn handle_input(&mut self, key: &Key) -> bool {
            self.got.borrow_mut().push(key.raw().to_string());
            true
        }
    }

    #[test]
    fn input_goes_to_focused_and_overlays_take_focus() {
        let vt = VirtualTerminal::new(20, 6);
        let mut tui = Tui::new(Box::new(vt.clone()));
        let got_a = Rc::new(RefCell::new(Vec::new()));
        let got_b = Rc::new(RefCell::new(Vec::new()));
        let a = shared(Echo { got: got_a.clone() });
        let b = shared(Echo { got: got_b.clone() });
        tui.add_child(a.clone());
        tui.set_focus(Some(a.clone()));
        tui.start().unwrap();
        tui.handle_input(&Key::new("x"));
        // Release events are filtered.
        tui.handle_input(&Key::new("\x1b[97;1:3u"));
        assert_eq!(*got_a.borrow(), vec!["x"]);

        let id = tui.show_overlay(
            b.clone(),
            OverlayOptions {
                width: Some(SizeValue::Abs(6)),
                anchor: OverlayAnchor::TopLeft,
                ..Default::default()
            },
        );
        tui.handle_input(&Key::new("y"));
        assert_eq!(*got_b.borrow(), vec!["y"]);
        tui.render_if_needed();
        assert!(vt.viewport()[0].starts_with("echo"));
        assert_eq!(
            tui.overlay_bounds(id),
            Some(OverlayBounds {
                row: 0,
                col: 0,
                width: 6,
                height: 1
            })
        );
        tui.hide_overlay_by_id(id);
        tui.handle_input(&Key::new("z"));
        assert_eq!(*got_a.borrow(), vec!["x", "z"]);

        // Input listener consumes.
        tui.add_input_listener(|k| {
            if k.raw() == "q" {
                InputListenerResult::Consume
            } else {
                InputListenerResult::Pass
            }
        });
        tui.handle_input(&Key::new("q"));
        assert_eq!(*got_a.borrow(), vec!["x", "z"]);
    }

    #[test]
    fn overlay_composited_over_content() {
        let (mut tui, vt, _c) = setup(20, 4, &["0123456789abcdefghij", "line2"]);
        let o = lines(&["XX"]);
        tui.show_overlay(
            o,
            OverlayOptions {
                width: Some(SizeValue::Abs(2)),
                row: Some(SizeValue::Abs(0)),
                col: Some(SizeValue::Abs(5)),
                ..Default::default()
            },
        );
        tui.render_if_needed();
        assert_eq!(vt.viewport()[0], "01234XX789abcdefghij");
        tui.hide_overlay();
        tui.render_if_needed();
        assert_eq!(vt.viewport()[0], "0123456789abcdefghij");
    }

    #[test]
    fn layout_resolution() {
        let opts = OverlayOptions {
            width: Some(SizeValue::Percent(50.0)),
            ..Default::default()
        };
        let l = resolve_overlay_layout(&opts, 4, 80, 24);
        assert_eq!((l.width, l.row, l.col), (40, 10, 20));
        let opts = OverlayOptions {
            anchor: OverlayAnchor::BottomRight,
            margin: OverlayMargin::all(1),
            width: Some(SizeValue::Abs(10)),
            ..Default::default()
        };
        let l = resolve_overlay_layout(&opts, 3, 80, 24);
        assert_eq!((l.width, l.row, l.col), (10, 20, 69));
    }

    #[test]
    fn stop_moves_cursor_below_content() {
        let (mut tui, vt, _c) = setup(20, 5, &["a", "b"]);
        let before = vt.output().len();
        tui.stop();
        assert!(!vt.output()[before..].contains(' '));
        assert!(!vt.is_started());
        assert_eq!(vt.cursor().1, 2);
        assert!(vt.cursor_visible());
    }
}
