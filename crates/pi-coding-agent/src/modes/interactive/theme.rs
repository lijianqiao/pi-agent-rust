//! Themes (port of `modes/interactive/theme/theme.ts`).
//!
//! A theme maps named tokens (`accent`, `toolSuccessBg`, `mdHeading`, ...) to colors. Theme
//! files are JSON: `{"name", "vars": {...}, "colors": {token: value}}`, where a value is a hex
//! color, `okhsl(...)` / `oklch(...)`, a 0-255 palette index, a variable name, or `""` for the
//! terminal default. Built-in themes: `dark` and `light`; custom themes live in
//! `~/.pi/agent/themes/*.json`.

use pi_ai::ThinkingLevel;
use pi_tui::oklab::{rgb_to_ansi256, truecolor_supported};
use pi_tui::style::{style_fn, StyleFn};
use pi_tui::{Color, EditorTheme, MarkdownTheme, SelectListTheme};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::{Arc, RwLock};

const DARK_JSON: &str = include_str!("themes/dark.json");
const LIGHT_JSON: &str = include_str!("themes/light.json");

/// Name of the theme that follows the terminal (light or dark built-in here).
pub const SYSTEM_THEME_NAME: &str = "system";

/// Background tokens; every other token is a foreground color.
const BG_TOKENS: &[&str] = &[
    "selectedBg",
    "searchMatchBg",
    "userMessageBg",
    "customMessageBg",
    "toolPendingBg",
    "toolSuccessBg",
    "toolErrorBg",
];

/// Optional tokens and the token they fall back to.
const FALLBACKS: &[(&str, &str)] = &[
    ("scrollbarTrack", "muted"),
    ("scrollbarThumb", "text"),
    ("searchMatchBg", "selectedBg"),
    ("searchMatchText", "text"),
    ("thinkingMax", "thinkingXhigh"),
];

/// A loaded theme: precomputed escape sequences per token.
#[derive(Debug, Clone)]
pub struct Theme {
    pub name: String,
    pub source_path: Option<String>,
    fg: HashMap<String, String>,
    bg: HashMap<String, String>,
    colors: HashMap<String, Option<Color>>,
    pub export_colors: [Option<String>; 3],
}

fn hex_color(color: Color) -> Option<String> {
    match color {
        Color::Rgb(r, g, b) => Some(format!("#{r:02x}{g:02x}{b:02x}")),
        _ => None,
    }
}

fn color_ansi(c: Color, background: bool, truecolor: bool) -> String {
    let base = if background { 48 } else { 38 };
    match c {
        Color::Rgb(r, g, b) if !truecolor => format!("\x1b[{base};5;{}m", rgb_to_ansi256(r, g, b)),
        _ => format!(
            "\x1b[{}m",
            if background {
                c.bg_params()
            } else {
                c.fg_params()
            }
        ),
    }
}

fn resolve_var(
    value: &Value,
    vars: &serde_json::Map<String, Value>,
    depth: usize,
) -> Result<Value, String> {
    match value {
        Value::Number(_) => Ok(value.clone()),
        Value::String(s) if s.is_empty() || s.starts_with('#') => Ok(value.clone()),
        Value::String(s)
            if s.to_ascii_lowercase().starts_with("okhsl(")
                || s.to_ascii_lowercase().starts_with("oklch(") =>
        {
            Ok(value.clone())
        }
        Value::String(s) => {
            if depth > 32 {
                return Err(format!("Circular variable reference detected: {s}"));
            }
            let v = vars
                .get(s)
                .ok_or_else(|| format!("Variable reference not found: {s}"))?;
            resolve_var(v, vars, depth + 1)
        }
        _ => Err(format!("Invalid color value: {value}")),
    }
}

fn parse_color_value(v: &Value) -> Result<Option<Color>, String> {
    match v {
        Value::Number(n) => {
            let i = n
                .as_u64()
                .filter(|i| *i <= 255)
                .ok_or_else(|| format!("Invalid color value: {n}"))?;
            Ok(Some(Color::Indexed(i as u8)))
        }
        Value::String(s) if s.is_empty() => Ok(None),
        Value::String(s) => Color::parse(s)
            .or_else(|| pi_tui::oklab::parse_ok_color(s).map(|(r, g, b)| Color::Rgb(r, g, b)))
            .map(Some)
            .ok_or_else(|| format!("Invalid color value: {s}")),
        _ => Err(format!("Invalid color value: {v}")),
    }
}

impl Theme {
    /// Build a theme from its JSON.
    pub fn from_json(json: &Value, source_path: Option<String>) -> Result<Theme, String> {
        Self::from_json_with_mode(json, source_path, truecolor_supported())
    }

    pub fn from_json_with_mode(
        json: &Value,
        source_path: Option<String>,
        truecolor: bool,
    ) -> Result<Theme, String> {
        let name = json
            .get("name")
            .and_then(Value::as_str)
            .ok_or("Invalid theme: missing \"name\"")?
            .to_string();
        if name.contains('/') {
            return Err(format!(
                "Invalid theme name \"{name}\": theme names cannot contain \"/\" because it is reserved for automatic light/dark theme settings."
            ));
        }
        let colors = json
            .get("colors")
            .and_then(Value::as_object)
            .ok_or_else(|| {
                format!("Invalid theme \"{name}\": expected an object with a \"colors\" map.")
            })?;
        let empty = serde_json::Map::new();
        let vars = json
            .get("vars")
            .and_then(Value::as_object)
            .unwrap_or(&empty);
        let mut resolved: HashMap<String, Value> = HashMap::new();
        for (k, v) in colors {
            resolved.insert(k.clone(), resolve_var(v, vars, 0)?);
        }
        for (token, fallback) in FALLBACKS {
            if !resolved.contains_key(*token) {
                if let Some(v) = resolved.get(*fallback).cloned() {
                    resolved.insert(token.to_string(), v);
                }
            }
        }
        let mut theme = Theme {
            name,
            source_path,
            fg: HashMap::new(),
            bg: HashMap::new(),
            colors: HashMap::new(),
            export_colors: ["pageBg", "cardBg", "infoBg"].map(|k| {
                parse_color_value(&json["export"][k])
                    .ok()
                    .flatten()
                    .and_then(hex_color)
            }),
        };
        for (token, value) in resolved {
            let color = parse_color_value(&value)?;
            let is_bg = BG_TOKENS.contains(&token.as_str());
            let ansi = match color {
                None if is_bg => "\x1b[49m".to_string(),
                None => "\x1b[39m".to_string(),
                Some(c) => color_ansi(c, is_bg, truecolor),
            };
            if is_bg {
                theme.bg.insert(token.clone(), ansi);
            } else {
                theme.fg.insert(token.clone(), ansi);
            }
            theme.colors.insert(token, color);
        }
        Ok(theme)
    }

    pub fn resolved_hex_colors(&self) -> Vec<(String, String)> {
        let mut out: Vec<_> = self
            .colors
            .iter()
            .filter_map(|(k, c)| Some((k.clone(), hex_color((*c)?)?)))
            .collect();
        out.sort();
        out
    }

    pub fn dark() -> Theme {
        Theme::from_json(&serde_json::from_str(DARK_JSON).unwrap(), None).unwrap()
    }

    pub fn light() -> Theme {
        Theme::from_json(&serde_json::from_str(LIGHT_JSON).unwrap(), None).unwrap()
    }

    /// Color text with a foreground token.
    pub fn fg(&self, token: &str, text: &str) -> String {
        match self.fg.get(token) {
            Some(a) => format!("{a}{text}\x1b[39m"),
            None => text.to_string(),
        }
    }

    /// Color the background of text with a background token.
    pub fn bg(&self, token: &str, text: &str) -> String {
        match self.bg.get(token) {
            Some(a) => format!("{a}{text}\x1b[49m"),
            None => text.to_string(),
        }
    }

    pub fn fg_ansi(&self, token: &str) -> &str {
        self.fg.get(token).map(String::as_str).unwrap_or("")
    }

    pub fn bg_ansi(&self, token: &str) -> &str {
        self.bg.get(token).map(String::as_str).unwrap_or("")
    }

    /// The token's color (`None` = terminal default or unknown).
    pub fn color(&self, token: &str) -> Option<Color> {
        self.colors.get(token).copied().flatten()
    }

    pub fn bold(&self, text: &str) -> String {
        format!("\x1b[1m{text}\x1b[22m")
    }
    pub fn italic(&self, text: &str) -> String {
        format!("\x1b[3m{text}\x1b[23m")
    }
    pub fn underline(&self, text: &str) -> String {
        format!("\x1b[4m{text}\x1b[24m")
    }
    pub fn inverse(&self, text: &str) -> String {
        format!("\x1b[7m{text}\x1b[27m")
    }
    pub fn strikethrough(&self, text: &str) -> String {
        format!("\x1b[9m{text}\x1b[29m")
    }

    /// A reusable style closure for a foreground token.
    pub fn fg_fn(self: &Arc<Self>, token: &'static str) -> StyleFn {
        let t = self.clone();
        style_fn(move |s| t.fg(token, s))
    }

    /// A reusable style closure for a background token.
    pub fn bg_fn(self: &Arc<Self>, token: &'static str) -> StyleFn {
        let t = self.clone();
        style_fn(move |s| t.bg(token, s))
    }

    /// Editor border color for a thinking level.
    pub fn thinking_border_token(level: ThinkingLevel) -> &'static str {
        match level {
            ThinkingLevel::Off => "thinkingOff",
            ThinkingLevel::Minimal => "thinkingMinimal",
            ThinkingLevel::Low => "thinkingLow",
            ThinkingLevel::Medium => "thinkingMedium",
            ThinkingLevel::High => "thinkingHigh",
            ThinkingLevel::Xhigh => "thinkingXhigh",
            #[allow(unreachable_patterns)]
            _ => "thinkingMax",
        }
    }

    pub fn markdown_theme(self: &Arc<Self>) -> MarkdownTheme {
        MarkdownTheme {
            heading: self.fg_fn("mdHeading"),
            link: self.fg_fn("mdLink"),
            link_url: self.fg_fn("mdLinkUrl"),
            code: self.fg_fn("mdCode"),
            code_block: self.fg_fn("mdCodeBlock"),
            code_block_border: self.fg_fn("mdCodeBlockBorder"),
            quote: self.fg_fn("mdQuote"),
            quote_border: self.fg_fn("mdQuoteBorder"),
            hr: self.fg_fn("mdHr"),
            list_bullet: self.fg_fn("mdListBullet"),
            ..MarkdownTheme::default()
        }
    }

    pub fn select_list_theme(self: &Arc<Self>) -> SelectListTheme {
        SelectListTheme {
            selected_prefix: self.fg_fn("accent"),
            selected_text: self.fg_fn("accent"),
            description: self.fg_fn("muted"),
            scroll_info: self.fg_fn("muted"),
            no_match: self.fg_fn("muted"),
        }
    }

    pub fn editor_theme(self: &Arc<Self>) -> EditorTheme {
        EditorTheme {
            border_color: self.fg_fn("borderMuted"),
            select_list: self.select_list_theme(),
        }
    }
}

/// `"light/dark"` settings pick by terminal appearance (`parseAutoThemeSetting`).
pub fn resolve_theme_setting(setting: Option<&str>, terminal_is_light: bool) -> Option<String> {
    let s = setting?;
    if let Some((light, dark)) = s.split_once('/') {
        let (light, dark) = (light.trim(), dark.trim());
        if light.is_empty() || dark.is_empty() || dark.contains('/') {
            return None;
        }
        return Some(if terminal_is_light { light } else { dark }.to_string());
    }
    Some(s.to_string())
}

/// Light or dark from `COLORFGBG` (`fg;bg`), like Vim: 0-6 and 8 are dark.
pub fn terminal_is_light() -> bool {
    let Ok(v) = std::env::var("COLORFGBG") else {
        return false;
    };
    let Some(bg) = v.split(';').next_back().map(str::trim) else {
        return false;
    };
    match bg.parse::<u8>() {
        Ok(i) if i <= 15 => !(i <= 6 || i == 8),
        _ => false,
    }
}

static PACKAGE_THEMES: RwLock<Vec<Theme>> = RwLock::new(Vec::new());

pub fn register_package_themes(paths: Vec<String>) {
    register_package_themes_with_warnings(paths, |message| eprintln!("Warning: {message}"));
}

pub(super) fn register_package_themes_with_warnings(
    paths: Vec<String>,
    mut warn: impl FnMut(String),
) {
    let mut themes = vec![];
    for path in paths {
        let p = std::path::PathBuf::from(path);
        let files = if p.is_dir() {
            std::fs::read_dir(p)
                .into_iter()
                .flatten()
                .flatten()
                .map(|e| e.path())
                .collect()
        } else {
            vec![p]
        };
        for file in files {
            if file.extension().is_some_and(|ext| ext == "json") {
                match load_theme_from_path(&file) {
                    Ok(theme) => themes.push(theme),
                    Err(e) => warn(e),
                }
            }
        }
    }
    *PACKAGE_THEMES.write().unwrap() = themes;
}

/// Names of all available themes (system first, then sorted).
pub fn available_themes() -> Vec<String> {
    let mut names = vec!["dark".to_string(), "light".to_string()];
    let dir = crate::config::get_custom_themes_dir();
    if let Ok(rd) = std::fs::read_dir(&dir) {
        for e in rd.flatten() {
            let p = e.path();
            if p.extension().and_then(|x| x.to_str()) != Some("json") {
                continue;
            }
            if let Ok(t) = load_theme_from_path(&p) {
                if !names.contains(&t.name) {
                    names.push(t.name);
                }
            }
        }
    }
    names.extend(
        PACKAGE_THEMES
            .read()
            .unwrap()
            .iter()
            .map(|t| t.name.clone()),
    );
    names.sort();
    names.dedup();
    names.insert(0, SYSTEM_THEME_NAME.to_string());
    names
}

pub fn load_theme_from_path(path: &std::path::Path) -> Result<Theme, String> {
    let content = std::fs::read_to_string(path)
        .map_err(|e| format!("Failed to read theme {}: {e}", path.display()))?;
    let json: Value = serde_json::from_str(content.trim_start_matches('\u{feff}'))
        .map_err(|e| format!("Failed to parse theme {}: {e}", path.display()))?;
    Theme::from_json(&json, Some(path.display().to_string()))
}

/// Load a theme by name: built-ins, then `~/.pi/agent/themes/<name>.json`.
pub fn load_theme(name: &str) -> Result<Theme, String> {
    match name {
        "dark" => Ok(Theme::dark()),
        "light" => Ok(Theme::light()),
        SYSTEM_THEME_NAME => Ok(if terminal_is_light() {
            Theme::light()
        } else {
            Theme::dark()
        }),
        _ => {
            let p = crate::config::get_custom_themes_dir().join(format!("{name}.json"));
            if !p.exists() {
                return PACKAGE_THEMES
                    .read()
                    .unwrap()
                    .iter()
                    .find(|t| t.name == name)
                    .cloned()
                    .ok_or_else(|| format!("Theme not found: {name}"));
            }
            load_theme_from_path(&p)
        }
    }
}

static CURRENT: once_cell::sync::Lazy<RwLock<Arc<Theme>>> =
    once_cell::sync::Lazy::new(|| RwLock::new(Arc::new(Theme::dark())));

/// The active theme.
pub fn theme() -> Arc<Theme> {
    CURRENT.read().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Make a theme active.
pub fn set_theme_instance(t: Theme) {
    *CURRENT.write().unwrap_or_else(|e| e.into_inner()) = Arc::new(t);
}

/// Load and activate the theme from a setting value (`initTheme`). Falls back to dark with an
/// error message when the theme can't be loaded.
pub fn init_theme(setting: Option<&str>) -> Option<String> {
    let name = resolve_theme_setting(setting, terminal_is_light())
        .unwrap_or_else(|| SYSTEM_THEME_NAME.into());
    match load_theme(&name) {
        Ok(t) => {
            set_theme_instance(t);
            None
        }
        Err(e) => {
            set_theme_instance(Theme::dark());
            Some(e)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_themes_resolve_every_token() {
        for t in [Theme::dark(), Theme::light()] {
            assert!(t.fg_ansi("accent").starts_with("\x1b[38;"));
            assert!(t.bg_ansi("toolSuccessBg").starts_with("\x1b[48;"));
            assert!(!t.fg_ansi("thinkingMax").is_empty());
            assert!(!t.fg_ansi("scrollbarThumb").is_empty());
        }
        let t = Theme::from_json_with_mode(&serde_json::from_str(DARK_JSON).unwrap(), None, true)
            .unwrap();
        // red = okhsl(20 72% 67%) → (234, 127, 129)
        assert_eq!(t.fg_ansi("error"), "\x1b[38;2;234;127;129m");
        let t256 =
            Theme::from_json_with_mode(&serde_json::from_str(DARK_JSON).unwrap(), None, false)
                .unwrap();
        assert!(t256.fg_ansi("error").starts_with("\x1b[38;5;"));
    }

    #[test]
    fn auto_theme_setting_and_errors() {
        assert_eq!(
            resolve_theme_setting(Some("light/dark"), true).as_deref(),
            Some("light")
        );
        assert_eq!(
            resolve_theme_setting(Some("light/dark"), false).as_deref(),
            Some("dark")
        );
        assert_eq!(resolve_theme_setting(Some("a/b/c"), false), None);
        let bad = serde_json::json!({"name": "x", "colors": {"accent": "nope"}});
        assert!(Theme::from_json(&bad, None)
            .unwrap_err()
            .contains("Variable reference not found"));
    }
}
