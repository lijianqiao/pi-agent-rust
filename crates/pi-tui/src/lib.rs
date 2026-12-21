//! pi-tui: terminal UI framework with differential rendering (Rust port of `@mariozechner/pi-tui`).

pub mod keybindings;
pub mod keys;
pub mod stdin_buffer;
pub mod style;
pub mod terminal;
pub mod tui;
pub mod utils;

pub use autocomplete::{
    AutocompleteItem, AutocompleteProvider, AutocompleteSuggestions, CombinedAutocompleteProvider,
    CompletionResult, SlashCommand,
};
pub use components::{
    BoxComponent, Editor, EditorEvent, EditorOptions, EditorTheme, Input, Loader, Markdown,
    MarkdownTheme, SelectItem, SelectList, SelectListTheme, Spacer, Text, TruncatedText,
};
pub use keybindings::{get_keybindings, set_keybindings, KeybindingsManager};
pub use keys::{matches_key, parse_key, Key};
pub use stdin_buffer::StdinBuffer;
pub use style::{Color, Style, StyleFn};
pub use terminal::{ProcessTerminal, Terminal, TerminalEvent, VirtualTerminal};
pub use tui::{shared, Component, ComponentRef, Container, Tui, CURSOR_MARKER};
pub use tui::{OverlayAnchor, OverlayId, OverlayOptions, SizeHandle};
pub use utils::{truncate_to_width, visible_width, wrap_text_with_ansi};
pub mod autocomplete;
pub mod components;
pub mod fuzzy;
pub mod kill_ring;
pub mod oklab;
pub mod undo_stack;
pub mod word_navigation;
