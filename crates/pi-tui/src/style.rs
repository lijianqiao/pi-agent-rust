//! Small ANSI styling helpers so applications can build themes.
//!
//! A [`Style`] collects SGR attributes (foreground/background colors, bold, dim,
//! italic, underline, inverse, strikethrough) and applies them to text with
//! targeted resets, so styled fragments can be nested inside other styles.
//! [`StyleFn`] is the shared function type used by component themes.

use std::fmt::Write as _;
use std::sync::Arc;

/// A function that styles a piece of text (usually by wrapping it in ANSI codes).
pub type StyleFn = Arc<dyn Fn(&str) -> String + Send + Sync>;

/// Build a [`StyleFn`] from a closure.
pub fn style_fn<F>(f: F) -> StyleFn
where
    F: Fn(&str) -> String + Send + Sync + 'static,
{
    Arc::new(f)
}

/// A [`StyleFn`] that returns the text unchanged.
pub fn identity() -> StyleFn {
    Arc::new(|s: &str| s.to_string())
}

/// A terminal color.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Color {
    /// One of the 16 basic colors (0-7 normal, 8-15 bright).
    Basic(u8),
    /// 256-color palette index.
    Indexed(u8),
    /// 24-bit color.
    Rgb(u8, u8, u8),
}

impl Color {
    pub const BLACK: Color = Color::Basic(0);
    pub const RED: Color = Color::Basic(1);
    pub const GREEN: Color = Color::Basic(2);
    pub const YELLOW: Color = Color::Basic(3);
    pub const BLUE: Color = Color::Basic(4);
    pub const MAGENTA: Color = Color::Basic(5);
    pub const CYAN: Color = Color::Basic(6);
    pub const WHITE: Color = Color::Basic(7);
    pub const GRAY: Color = Color::Basic(8);
    pub const BRIGHT_RED: Color = Color::Basic(9);
    pub const BRIGHT_GREEN: Color = Color::Basic(10);
    pub const BRIGHT_YELLOW: Color = Color::Basic(11);
    pub const BRIGHT_BLUE: Color = Color::Basic(12);
    pub const BRIGHT_MAGENTA: Color = Color::Basic(13);
    pub const BRIGHT_CYAN: Color = Color::Basic(14);
    pub const BRIGHT_WHITE: Color = Color::Basic(15);

    /// Parse `#rrggbb`, `rgb(r,g,b)`, a 0-255 index, or a basic color name.
    pub fn parse(value: &str) -> Option<Color> {
        let v = value.trim();
        if let Some(hex) = v.strip_prefix('#') {
            if hex.len() == 6 {
                let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
                let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
                let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
                return Some(Color::Rgb(r, g, b));
            }
            if hex.len() == 3 {
                let expand = |c: &str| u8::from_str_radix(c, 16).ok().map(|n| n * 17);
                return Some(Color::Rgb(
                    expand(&hex[0..1])?,
                    expand(&hex[1..2])?,
                    expand(&hex[2..3])?,
                ));
            }
            return None;
        }
        if let Some(inner) = v.strip_prefix("rgb(").and_then(|s| s.strip_suffix(')')) {
            let parts: Vec<_> = inner.split(',').map(|p| p.trim().parse::<u8>()).collect();
            if parts.len() == 3 {
                if let (Ok(r), Ok(g), Ok(b)) = (&parts[0], &parts[1], &parts[2]) {
                    return Some(Color::Rgb(*r, *g, *b));
                }
            }
            return None;
        }
        if let Ok(n) = v.parse::<u8>() {
            return Some(Color::Indexed(n));
        }
        let basic = match v.to_ascii_lowercase().as_str() {
            "black" => 0,
            "red" => 1,
            "green" => 2,
            "yellow" => 3,
            "blue" => 4,
            "magenta" => 5,
            "cyan" => 6,
            "white" => 7,
            "gray" | "grey" | "brightblack" => 8,
            "brightred" => 9,
            "brightgreen" => 10,
            "brightyellow" => 11,
            "brightblue" => 12,
            "brightmagenta" => 13,
            "brightcyan" => 14,
            "brightwhite" => 15,
            _ => return None,
        };
        Some(Color::Basic(basic))
    }

    /// SGR parameters selecting this color as foreground.
    pub fn fg_params(self) -> String {
        match self {
            Color::Basic(n) if n < 8 => format!("{}", 30 + n as u32),
            Color::Basic(n) => format!("{}", 90 + (n.min(15) - 8) as u32),
            Color::Indexed(n) => format!("38;5;{n}"),
            Color::Rgb(r, g, b) => format!("38;2;{r};{g};{b}"),
        }
    }

    /// SGR parameters selecting this color as background.
    pub fn bg_params(self) -> String {
        match self {
            Color::Basic(n) if n < 8 => format!("{}", 40 + n as u32),
            Color::Basic(n) => format!("{}", 100 + (n.min(15) - 8) as u32),
            Color::Indexed(n) => format!("48;5;{n}"),
            Color::Rgb(r, g, b) => format!("48;2;{r};{g};{b}"),
        }
    }
}

/// Foreground escape sequence for a color.
pub fn fg_ansi(color: Color) -> String {
    format!("\x1b[{}m", color.fg_params())
}

/// Background escape sequence for a color.
pub fn bg_ansi(color: Color) -> String {
    format!("\x1b[{}m", color.bg_params())
}

/// A set of text attributes that can be applied to strings.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct Style {
    pub fg: Option<Color>,
    pub bg: Option<Color>,
    pub bold: bool,
    pub dim: bool,
    pub italic: bool,
    pub underline: bool,
    pub inverse: bool,
    pub strikethrough: bool,
}

impl Style {
    pub const fn new() -> Self {
        Style {
            fg: None,
            bg: None,
            bold: false,
            dim: false,
            italic: false,
            underline: false,
            inverse: false,
            strikethrough: false,
        }
    }
    pub fn fg(mut self, c: Color) -> Self {
        self.fg = Some(c);
        self
    }
    pub fn bg(mut self, c: Color) -> Self {
        self.bg = Some(c);
        self
    }
    pub fn bold(mut self) -> Self {
        self.bold = true;
        self
    }
    pub fn dim(mut self) -> Self {
        self.dim = true;
        self
    }
    pub fn italic(mut self) -> Self {
        self.italic = true;
        self
    }
    pub fn underline(mut self) -> Self {
        self.underline = true;
        self
    }
    pub fn inverse(mut self) -> Self {
        self.inverse = true;
        self
    }
    pub fn strikethrough(mut self) -> Self {
        self.strikethrough = true;
        self
    }

    /// Whether the style changes nothing.
    pub fn is_plain(&self) -> bool {
        *self == Style::new()
    }

    /// The opening escape sequence of this style ("" for a plain style).
    pub fn prefix(&self) -> String {
        let mut params: Vec<String> = Vec::new();
        if self.bold {
            params.push("1".into());
        }
        if self.dim {
            params.push("2".into());
        }
        if self.italic {
            params.push("3".into());
        }
        if self.underline {
            params.push("4".into());
        }
        if self.inverse {
            params.push("7".into());
        }
        if self.strikethrough {
            params.push("9".into());
        }
        if let Some(fg) = self.fg {
            params.push(fg.fg_params());
        }
        if let Some(bg) = self.bg {
            params.push(bg.bg_params());
        }
        if params.is_empty() {
            String::new()
        } else {
            format!("\x1b[{}m", params.join(";"))
        }
    }

    /// The escape sequence that turns this style's attributes off again, without a full reset.
    pub fn suffix(&self) -> String {
        let mut params: Vec<&str> = Vec::new();
        if self.bold || self.dim {
            params.push("22");
        }
        if self.italic {
            params.push("23");
        }
        if self.underline {
            params.push("24");
        }
        if self.inverse {
            params.push("27");
        }
        if self.strikethrough {
            params.push("29");
        }
        if self.fg.is_some() {
            params.push("39");
        }
        if self.bg.is_some() {
            params.push("49");
        }
        if params.is_empty() {
            String::new()
        } else {
            format!("\x1b[{}m", params.join(";"))
        }
    }

    /// Apply the style to text. Nested styles inside `text` keep working because
    /// only this style's own attributes are switched off at the end.
    pub fn apply(&self, text: &str) -> String {
        if self.is_plain() {
            return text.to_string();
        }
        let mut out = String::with_capacity(text.len() + 16);
        out.push_str(&self.prefix());
        out.push_str(text);
        out.push_str(&self.suffix());
        out
    }

    /// Convert into a shareable [`StyleFn`].
    pub fn to_fn(self) -> StyleFn {
        Arc::new(move |s: &str| self.apply(s))
    }
}

/// Wrap text in an OSC 8 hyperlink.
pub fn hyperlink(text: &str, url: &str) -> String {
    let mut s = String::new();
    let _ = write!(s, "\x1b]8;;{url}\x07{text}\x1b]8;;\x07");
    s
}

macro_rules! simple_style {
    ($name:ident, $open:expr, $close:expr) => {
        #[doc = concat!("Apply the `", stringify!($name), "` attribute to text.")]
        pub fn $name(text: &str) -> String {
            format!("\x1b[{}m{}\x1b[{}m", $open, text, $close)
        }
    };
}

simple_style!(bold, 1, 22);
simple_style!(dim, 2, 22);
simple_style!(italic, 3, 23);
simple_style!(underline, 4, 24);
simple_style!(inverse, 7, 27);
simple_style!(strikethrough, 9, 29);

/// Color text with a foreground color.
pub fn fg(color: Color, text: &str) -> String {
    format!("\x1b[{}m{}\x1b[39m", color.fg_params(), text)
}

/// Color text with a background color.
pub fn bg(color: Color, text: &str) -> String {
    format!("\x1b[{}m{}\x1b[49m", color.bg_params(), text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn style_apply_and_parse() {
        let s = Style::new().fg(Color::RED).bold();
        assert_eq!(s.apply("x"), "\x1b[1;31mx\x1b[22;39m");
        assert_eq!(Color::parse("#ff0000"), Some(Color::Rgb(255, 0, 0)));
        assert_eq!(Color::parse("240"), Some(Color::Indexed(240)));
        assert_eq!(Color::parse("cyan"), Some(Color::CYAN));
        assert_eq!(fg(Color::Indexed(240), "a"), "\x1b[38;5;240ma\x1b[39m");
        assert_eq!(bg(Color::Rgb(1, 2, 3), "a"), "\x1b[48;2;1;2;3ma\x1b[49m");
        assert_eq!(Color::BRIGHT_RED.fg_params(), "91");
        assert_eq!(Style::new().apply("plain"), "plain");
    }
}
