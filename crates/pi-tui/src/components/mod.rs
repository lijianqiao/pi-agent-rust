//! Built-in components.

pub type TextCallback = Box<dyn FnMut(&str)>;

pub mod box_component;
pub mod input;
pub mod loader;
pub mod select_list;
pub mod spacer;
pub mod text;
pub mod truncated_text;

pub use box_component::BoxComponent;
pub use input::{Input, InputEvent, InputOptions};
pub use loader::{Loader, LoaderIndicator};
pub use select_list::{SelectItem, SelectList, SelectListEvent, SelectListLayout, SelectListTheme};
pub use spacer::Spacer;
pub use text::Text;
pub use truncated_text::TruncatedText;
pub mod editor;
pub mod markdown;
pub use editor::{Editor, EditorEvent, EditorOptions, EditorTheme};
pub use markdown::{Markdown, MarkdownTheme};
