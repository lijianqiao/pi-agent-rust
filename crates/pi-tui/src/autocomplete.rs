//! Autocomplete providers (port of `autocomplete.ts`).
//!
//! The TypeScript version is asynchronous (it shells out to `fd`); this port is synchronous and walks the
//! filesystem with the `ignore` crate (which respects `.gitignore` like `fd`).  Cursor columns are byte offsets
//! into the line.

use std::cmp::Ordering;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use regex::RegexBuilder;

use crate::fuzzy::fuzzy_filter;
use crate::utils::is_autocomplete_separator;

const PATH_DELIMITERS: [char; 5] = [' ', '\t', '"', '\'', '='];
/// `@` only opens a file search; file items mark it as their trigger so the editor keeps it out of the text.
pub const AT_TRIGGER: &str = "@";

fn path_wrapper_closer(c: char) -> Option<char> {
    match c {
        '(' => Some(')'),
        '[' => Some(']'),
        '{' => Some('}'),
        '<' => Some('>'),
        '`' => Some('`'),
        _ => None,
    }
}

/// A single completion entry.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AutocompleteItem {
    pub value: String,
    pub label: String,
    pub description: Option<String>,
    /// Leading characters of `value` that only opened this completion (the `@` of a file search).
    pub trigger: Option<String>,
}

impl AutocompleteItem {
    pub fn new(value: impl Into<String>, label: impl Into<String>) -> Self {
        Self {
            value: value.into(),
            label: label.into(),
            description: None,
            trigger: None,
        }
    }

    pub fn with_description(mut self, description: impl Into<String>) -> Self {
        self.description = Some(description.into());
        self
    }

    pub fn with_trigger(mut self, trigger: impl Into<String>) -> Self {
        self.trigger = Some(trigger.into());
        self
    }
}

/// Completion callback for slash-command arguments.
pub type ArgumentCompletionsFn = Arc<dyn Fn(&str) -> Option<Vec<AutocompleteItem>> + Send + Sync>;

/// A slash command (`/name`).
#[derive(Clone, Default)]
pub struct SlashCommand {
    pub name: String,
    pub description: Option<String>,
    pub argument_hint: Option<String>,
    pub argument_completions: Option<ArgumentCompletionsFn>,
}

impl std::fmt::Debug for SlashCommand {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SlashCommand")
            .field("name", &self.name)
            .field("description", &self.description)
            .field("argument_hint", &self.argument_hint)
            .field("argument_completions", &self.argument_completions.is_some())
            .finish()
    }
}

impl SlashCommand {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            ..Default::default()
        }
    }

    pub fn with_description(mut self, description: impl Into<String>) -> Self {
        self.description = Some(description.into());
        self
    }

    pub fn with_argument_hint(mut self, hint: impl Into<String>) -> Self {
        self.argument_hint = Some(hint.into());
        self
    }

    pub fn with_argument_completions(
        mut self,
        f: impl Fn(&str) -> Option<Vec<AutocompleteItem>> + Send + Sync + 'static,
    ) -> Self {
        self.argument_completions = Some(Arc::new(f));
        self
    }
}

impl From<AutocompleteItem> for SlashCommand {
    fn from(item: AutocompleteItem) -> Self {
        Self {
            name: item.value,
            description: item.description,
            argument_hint: None,
            argument_completions: None,
        }
    }
}

/// Suggestions returned by a provider.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AutocompleteSuggestions {
    pub items: Vec<AutocompleteItem>,
    /// What we're matching against (e.g. "/" or "src/").
    pub prefix: String,
}

/// Result of applying a completion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompletionResult {
    pub lines: Vec<String>,
    pub cursor_line: usize,
    pub cursor_col: usize,
}

/// Source of completions for the [`crate::components::Editor`].
pub trait AutocompleteProvider {
    /// Characters that should naturally trigger this provider at token boundaries.
    fn trigger_characters(&self) -> Vec<char> {
        Vec::new()
    }

    /// Suggestions for the current text/cursor position (`cursor_col` is a byte offset).
    fn get_suggestions(
        &self,
        lines: &[String],
        cursor_line: usize,
        cursor_col: usize,
        force: bool,
    ) -> Option<AutocompleteSuggestions>;

    /// Apply the selected item; returns the new text and cursor position.
    fn apply_completion(
        &self,
        lines: &[String],
        cursor_line: usize,
        cursor_col: usize,
        item: &AutocompleteItem,
        prefix: &str,
    ) -> CompletionResult;

    /// Whether explicit Tab completion should trigger file completion.
    fn should_trigger_file_completion(
        &self,
        _lines: &[String],
        _cursor_line: usize,
        _cursor_col: usize,
    ) -> bool {
        true
    }
}

// ---------------------------------------------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------------------------------------------

fn to_display_path(value: &str) -> String {
    value.replace('\\', "/")
}

fn is_delimiter(c: char) -> bool {
    PATH_DELIMITERS.contains(&c) || is_autocomplete_separator(c)
}

/// Byte offset just after the last path delimiter, or `None`.
fn find_last_delimiter_end(text: &str) -> Option<usize> {
    let mut last = None;
    for (i, c) in text.char_indices() {
        if is_delimiter(c) {
            last = Some(i + c.len_utf8());
        }
    }
    last
}

fn token_after_last_delimiter(text: &str) -> &str {
    match find_last_delimiter_end(text) {
        Some(i) => &text[i..],
        None => text,
    }
}

/// Strip opening wrappers before a path, e.g. "(~/Dev" -> "~/Dev". Keeps a wrapper whose closer is in the token.
fn strip_leading_wrappers(token: &str) -> &str {
    let mut result = token;
    while let Some(first) = result.chars().next() {
        let Some(closer) = path_wrapper_closer(first) else {
            break;
        };
        if result[first.len_utf8()..].contains(closer) {
            break;
        }
        result = &result[first.len_utf8()..];
    }
    result
}

fn find_unclosed_quote_start(text: &str) -> Option<usize> {
    let mut in_quotes = false;
    let mut start = 0;
    for (i, b) in text.bytes().enumerate() {
        if b == b'"' {
            in_quotes = !in_quotes;
            if in_quotes {
                start = i;
            }
        }
    }
    in_quotes.then_some(start)
}

/// `text` is empty or ends with an autocomplete separator (whitespace / CJK punctuation).
fn ends_at_token_boundary(text: &str) -> bool {
    match text.chars().next_back() {
        None => true,
        Some(c) => is_autocomplete_separator(c),
    }
}

fn is_token_start(text: &str, index: usize) -> bool {
    let mut start = index;
    while start > 0 {
        let prev = text[..start].chars().next_back().unwrap();
        if path_wrapper_closer(prev).is_some() {
            start -= prev.len_utf8();
        } else {
            break;
        }
    }
    let prev = text[..start].chars().next_back();
    if let Some(p) = prev {
        if PATH_DELIMITERS.contains(&p) {
            return true;
        }
    }
    ends_at_token_boundary(&text[..start])
}

fn extract_quoted_prefix(text: &str) -> Option<&str> {
    let quote_start = find_unclosed_quote_start(text)?;
    if quote_start > 0 && text.as_bytes()[quote_start - 1] == b'@' {
        if !is_token_start(text, quote_start - 1) {
            return None;
        }
        return Some(&text[quote_start - 1..]);
    }
    if !is_token_start(text, quote_start) {
        return None;
    }
    Some(&text[quote_start..])
}

struct ParsedPrefix<'a> {
    raw: &'a str,
    is_at: bool,
    is_quoted: bool,
}

fn parse_path_prefix(prefix: &str) -> ParsedPrefix<'_> {
    if let Some(rest) = prefix.strip_prefix("@\"") {
        ParsedPrefix {
            raw: rest,
            is_at: true,
            is_quoted: true,
        }
    } else if let Some(rest) = prefix.strip_prefix('"') {
        ParsedPrefix {
            raw: rest,
            is_at: false,
            is_quoted: true,
        }
    } else if let Some(rest) = prefix.strip_prefix('@') {
        ParsedPrefix {
            raw: rest,
            is_at: true,
            is_quoted: false,
        }
    } else {
        ParsedPrefix {
            raw: prefix,
            is_at: false,
            is_quoted: false,
        }
    }
}

fn is_single_segment_absolute(text: &str) -> bool {
    text.len() > 1 && text.starts_with('/') && !text[1..].contains('/')
}

fn build_completion_value(path: &str, is_at_prefix: bool, is_quoted_prefix: bool) -> String {
    let prefix = if is_at_prefix { "@" } else { "" };
    let text = if is_at_prefix && path.starts_with('!') {
        format!("./{path}")
    } else {
        path.to_string()
    };
    let needs_quotes = is_quoted_prefix
        || text.chars().any(is_autocomplete_separator)
        || (is_at_prefix && is_single_segment_absolute(&text));
    if needs_quotes {
        format!("{prefix}\"{text}\"")
    } else {
        format!("{prefix}{text}")
    }
}

/// Node-style `path.dirname` for '/'-separated display paths.
fn posix_dirname(p: &str) -> String {
    let trimmed = p.trim_end_matches('/');
    if trimmed.is_empty() {
        return if p.starts_with('/') {
            "/".into()
        } else {
            ".".into()
        };
    }
    match trimmed.rfind('/') {
        None => ".".into(),
        Some(0) => "/".into(),
        Some(i) => trimmed[..i]
            .trim_end_matches('/')
            .to_string()
            .chars()
            .collect::<String>()
            .pipe_or_root(),
    }
}

trait PipeOrRoot {
    fn pipe_or_root(self) -> String;
}

impl PipeOrRoot for String {
    fn pipe_or_root(self) -> String {
        if self.is_empty() {
            "/".into()
        } else {
            self
        }
    }
}

/// Node-style `path.basename`.
fn posix_basename(p: &str) -> String {
    let trimmed = p.trim_end_matches('/');
    match trimmed.rfind('/') {
        None => trimmed.to_string(),
        Some(i) => trimmed[i + 1..].to_string(),
    }
}

/// Node-style `path.join` + normalize for relative/absolute '/' paths.
fn posix_join(a: &str, b: &str) -> String {
    let joined = if a.is_empty() {
        b.to_string()
    } else {
        format!("{a}/{b}")
    };
    posix_normalize(&joined)
}

fn posix_normalize(p: &str) -> String {
    if p.is_empty() {
        return ".".into();
    }
    let absolute = p.starts_with('/');
    let trailing = p.ends_with('/');
    let mut parts: Vec<&str> = Vec::new();
    for seg in p.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                if parts.last().is_some_and(|l| *l != "..") {
                    parts.pop();
                } else if !absolute {
                    parts.push("..");
                }
            }
            s => parts.push(s),
        }
    }
    let mut out = parts.join("/");
    if absolute {
        out.insert(0, '/');
    }
    if out.is_empty() {
        out = if absolute { "/".into() } else { ".".into() };
    }
    if trailing && !out.ends_with('/') {
        out.push('/');
    }
    out
}

fn home_dir() -> Option<String> {
    std::env::var("HOME")
        .ok()
        .or_else(|| std::env::var("USERPROFILE").ok())
        .filter(|h| !h.is_empty())
}

fn expand_home_path(path: &str) -> String {
    if let Some(rest) = path.strip_prefix("~/") {
        let Some(home) = home_dir() else {
            return path.to_string();
        };
        let mut expanded = Path::new(&home).join(rest).to_string_lossy().into_owned();
        if path.ends_with('/') && !expanded.ends_with('/') {
            expanded.push('/');
        }
        expanded
    } else if path == "~" {
        home_dir().unwrap_or_else(|| path.to_string())
    } else {
        path.to_string()
    }
}

fn locale_compare(a: &str, b: &str) -> Ordering {
    a.to_lowercase()
        .cmp(&b.to_lowercase())
        .then_with(|| a.cmp(b))
}

/// A file-system entry found by the fuzzy walker. Directory paths end with '/'.
#[derive(Debug, Clone)]
struct WalkEntry {
    path: String,
    is_directory: bool,
}

/// Escape a string for use in a regex.
fn escape_regex(value: &str) -> String {
    regex::escape(value)
}

fn build_path_query(query: &str) -> String {
    let normalized = to_display_path(query);
    if !normalized.contains('/') {
        return escape_regex(&normalized);
    }
    let has_trailing = normalized.ends_with('/');
    let trimmed = normalized.trim_matches('/');
    if trimmed.is_empty() {
        return escape_regex(&normalized);
    }
    let sep = "[\\\\/]";
    let mut pattern = trimmed
        .split('/')
        .filter(|s| !s.is_empty())
        .map(escape_regex)
        .collect::<Vec<_>>()
        .join(sep);
    if has_trailing {
        pattern.push_str(sep);
    }
    pattern
}

/// Walk `base_dir` like `fd --type f --type d --follow --hidden --exclude .git [--max-depth N] [--full-path] PATTERN`.
fn walk_directory(
    base_dir: &Path,
    query: &str,
    max_results: usize,
    max_depth: Option<usize>,
) -> Vec<WalkEntry> {
    const MAX_VISITED: usize = 200_000;
    let full_path = to_display_path(query).contains('/');
    let matcher = if query.is_empty() {
        None
    } else {
        let smart_case_insensitive = !query.chars().any(|c| c.is_uppercase());
        match RegexBuilder::new(&build_path_query(query))
            .case_insensitive(smart_case_insensitive)
            .build()
        {
            Ok(r) => Some(r),
            Err(_) => return Vec::new(),
        }
    };

    let mut builder = ignore::WalkBuilder::new(base_dir);
    builder
        .hidden(false)
        .follow_links(true)
        .max_depth(max_depth)
        .filter_entry(|e| e.file_name() != ".git");
    let mut results = Vec::new();
    for (visited, entry) in builder.build().enumerate() {
        if visited > MAX_VISITED || results.len() >= max_results {
            break;
        }
        let Ok(entry) = entry else { continue };
        if entry.depth() == 0 {
            continue;
        }
        let Some(ft) = entry.file_type() else {
            continue;
        };
        let is_dir = ft.is_dir();
        if !is_dir && !ft.is_file() {
            continue;
        }
        let Ok(rel) = entry.path().strip_prefix(base_dir) else {
            continue;
        };
        let rel = to_display_path(&rel.to_string_lossy());
        if rel == ".git" || rel.starts_with(".git/") || rel.contains("/.git/") {
            continue;
        }
        if let Some(re) = &matcher {
            let haystack = if full_path {
                to_display_path(&entry.path().to_string_lossy())
            } else {
                entry.file_name().to_string_lossy().into_owned()
            };
            if !re.is_match(&haystack) {
                continue;
            }
        }
        let path = if is_dir { format!("{rel}/") } else { rel };
        results.push(WalkEntry {
            path,
            is_directory: is_dir,
        });
    }
    results
}

// ---------------------------------------------------------------------------------------------------------------
// CombinedAutocompleteProvider
// ---------------------------------------------------------------------------------------------------------------

/// Provider that handles slash commands, `@` fuzzy file search and path completion.
#[derive(Debug, Clone)]
pub struct CombinedAutocompleteProvider {
    commands: Vec<SlashCommand>,
    base_path: PathBuf,
    /// Whether `@` fuzzy file search is enabled (the TS version enables it when `fd` is available).
    fuzzy_file_search: bool,
}

impl CombinedAutocompleteProvider {
    pub fn new(commands: Vec<SlashCommand>, base_path: impl Into<PathBuf>) -> Self {
        Self {
            commands,
            base_path: base_path.into(),
            fuzzy_file_search: true,
        }
    }

    /// Enable or disable `@` fuzzy file search.
    pub fn with_fuzzy_file_search(mut self, enabled: bool) -> Self {
        self.fuzzy_file_search = enabled;
        self
    }

    pub fn commands(&self) -> &[SlashCommand] {
        &self.commands
    }

    pub fn set_commands(&mut self, commands: Vec<SlashCommand>) {
        self.commands = commands;
    }

    pub fn base_path(&self) -> &Path {
        &self.base_path
    }

    fn base_path_str(&self) -> String {
        to_display_path(&self.base_path.to_string_lossy())
    }

    fn extract_at_prefix<'a>(&self, text: &'a str) -> Option<&'a str> {
        if let Some(quoted) = extract_quoted_prefix(text) {
            if quoted.starts_with("@\"") {
                return Some(quoted);
            }
        }
        let token = strip_leading_wrappers(token_after_last_delimiter(text));
        token.starts_with('@').then_some(token)
    }

    fn extract_path_prefix<'a>(&self, text: &'a str, force: bool) -> Option<&'a str> {
        if let Some(quoted) = extract_quoted_prefix(text) {
            return Some(quoted);
        }
        let path_prefix = strip_leading_wrappers(token_after_last_delimiter(text));
        if force {
            return Some(path_prefix);
        }
        if path_prefix.contains('/')
            || path_prefix.starts_with('.')
            || path_prefix.starts_with("~/")
        {
            return Some(path_prefix);
        }
        if path_prefix.is_empty() && !text.is_empty() && ends_at_token_boundary(text) {
            return Some(path_prefix);
        }
        None
    }

    fn get_file_suggestions(&self, prefix: &str) -> Vec<AutocompleteItem> {
        let parsed = parse_path_prefix(prefix);
        let raw = parsed.raw;
        let mut expanded = raw.to_string();
        if expanded.starts_with('~') {
            expanded = expand_home_path(&expanded);
        }
        let is_root_prefix = matches!(raw, "" | "./" | "../" | "~" | "~/" | "/");
        let from_home_or_abs = raw.starts_with('~') || expanded.starts_with('/');
        let base = self.base_path_str();

        let (search_dir, search_prefix): (String, String) = if is_root_prefix || raw.ends_with('/')
        {
            let dir = if from_home_or_abs {
                expanded.clone()
            } else {
                posix_join(&base, &expanded)
            };
            (dir, String::new())
        } else {
            let dir = posix_dirname(&expanded);
            let file = posix_basename(&expanded);
            let dir = if from_home_or_abs {
                dir
            } else {
                posix_join(&base, &dir)
            };
            (dir, file)
        };

        let Ok(entries) = std::fs::read_dir(&search_dir) else {
            return Vec::new();
        };
        let lower_search = search_prefix.to_lowercase();
        let mut suggestions = Vec::new();
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if !name.to_lowercase().starts_with(&lower_search) {
                continue;
            }
            let is_directory = match entry.file_type() {
                Ok(ft) if ft.is_dir() => true,
                Ok(ft) if ft.is_symlink() => std::fs::metadata(entry.path())
                    .map(|m| m.is_dir())
                    .unwrap_or(false),
                _ => false,
            };

            let display_prefix = raw;
            let relative_path = if display_prefix.ends_with('/') {
                format!("{display_prefix}{name}")
            } else if display_prefix.contains('/') || display_prefix.contains('\\') {
                if let Some(home_rel) = display_prefix.strip_prefix("~/") {
                    let dir = posix_dirname(home_rel);
                    if dir == "." {
                        format!("~/{name}")
                    } else {
                        format!("~/{}", posix_join(&dir, &name))
                    }
                } else if display_prefix.starts_with('/') {
                    let dir = posix_dirname(display_prefix);
                    if dir == "/" {
                        format!("/{name}")
                    } else {
                        format!("{dir}/{name}")
                    }
                } else {
                    let mut rel = posix_join(&posix_dirname(display_prefix), &name);
                    if display_prefix.starts_with("./") && !rel.starts_with("./") {
                        rel = format!("./{rel}");
                    }
                    rel
                }
            } else if display_prefix.starts_with('~') {
                format!("~/{name}")
            } else {
                name.clone()
            };

            let relative_path = to_display_path(&relative_path);
            let path_value = if is_directory {
                format!("{relative_path}/")
            } else {
                relative_path
            };
            let value = build_completion_value(&path_value, parsed.is_at, parsed.is_quoted);
            let mut item = AutocompleteItem::new(
                value,
                format!("{name}{}", if is_directory { "/" } else { "" }),
            );
            if parsed.is_at {
                item.trigger = Some(AT_TRIGGER.into());
            }
            suggestions.push(item);
        }

        suggestions.sort_by(|a, b| {
            let a_dir = a.label.ends_with('/');
            let b_dir = b.label.ends_with('/');
            match (a_dir, b_dir) {
                (true, false) => Ordering::Less,
                (false, true) => Ordering::Greater,
                _ => locale_compare(&a.label, &b.label),
            }
        });
        suggestions
    }

    fn score_entry(file_path: &str, query: &str, is_directory: bool) -> i32 {
        let file_name = posix_basename(file_path).to_lowercase();
        let lower_query = query.to_lowercase();
        let mut score = if file_name == lower_query {
            100
        } else if file_name.starts_with(&lower_query) {
            80
        } else if file_name.contains(&lower_query) {
            50
        } else if file_path.to_lowercase().contains(&lower_query) {
            30
        } else {
            0
        };
        if is_directory && score > 0 {
            score += 10;
        }
        score
    }

    /// Returns `(base_dir, query, display_base)` for queries like `src/comp` scoped to an existing directory.
    fn resolve_scoped_fuzzy_query(&self, raw_query: &str) -> Option<(PathBuf, String, String)> {
        let normalized = to_display_path(raw_query);
        let slash = normalized.rfind('/')?;
        let display_base = normalized[..=slash].to_string();
        let query = normalized[slash + 1..].to_string();
        let base_dir: PathBuf = if display_base.starts_with("~/") {
            PathBuf::from(expand_home_path(&display_base))
        } else if display_base.starts_with('/') {
            PathBuf::from(&display_base)
        } else {
            self.base_path.join(&display_base)
        };
        if !base_dir.is_dir() {
            return None;
        }
        Some((base_dir, query, display_base))
    }

    fn get_fuzzy_file_suggestions(
        &self,
        query: &str,
        is_quoted_prefix: bool,
    ) -> Vec<AutocompleteItem> {
        if !self.fuzzy_file_search {
            return Vec::new();
        }
        let scoped = self.resolve_scoped_fuzzy_query(query);
        let (base_dir, walk_query) = match &scoped {
            Some((dir, q, _)) => (dir.clone(), q.clone()),
            None => (self.base_path.clone(), query.to_string()),
        };

        let base_entries = walk_directory(&base_dir, &walk_query, 100, Some(1));
        let recursive = walk_directory(&base_dir, &walk_query, 100, None);
        let mut seen: std::collections::HashSet<String> =
            base_entries.iter().map(|e| e.path.clone()).collect();
        let mut entries = base_entries;
        for e in recursive {
            if seen.insert(e.path.clone()) {
                entries.push(e);
            }
        }

        let mut scored: Vec<(WalkEntry, i32)> = entries
            .into_iter()
            .map(|e| {
                let s = if walk_query.is_empty() {
                    1
                } else {
                    Self::score_entry(&e.path, &walk_query, e.is_directory)
                };
                (e, s)
            })
            .filter(|(_, s)| *s > 0)
            .collect();
        scored.sort_by(|(a, sa), (b, sb)| {
            sb.cmp(sa)
                .then_with(|| {
                    let depth = |p: &str| p.split('/').filter(|s| !s.is_empty()).count();
                    depth(&a.path).cmp(&depth(&b.path))
                })
                .then_with(|| a.path.len().cmp(&b.path.len()))
                .then_with(|| locale_compare(&a.path, &b.path))
        });

        scored
            .into_iter()
            .take(20)
            .map(|(entry, _)| {
                let without_slash = if entry.is_directory {
                    entry.path.trim_end_matches('/').to_string()
                } else {
                    entry.path.clone()
                };
                let display_path = match &scoped {
                    Some((_, _, display_base)) => {
                        if display_base == "/" {
                            format!("/{without_slash}")
                        } else {
                            format!("{}{}", to_display_path(display_base), without_slash)
                        }
                    }
                    None => without_slash.clone(),
                };
                let entry_name = posix_basename(&without_slash);
                let completion_path = if entry.is_directory {
                    format!("{display_path}/")
                } else {
                    display_path.clone()
                };
                let value = build_completion_value(&completion_path, true, is_quoted_prefix);
                AutocompleteItem {
                    value,
                    label: format!("{entry_name}{}", if entry.is_directory { "/" } else { "" }),
                    description: Some(display_path),
                    trigger: Some(AT_TRIGGER.into()),
                }
            })
            .collect()
    }

    fn slash_command_suggestions(&self, command_text: &str) -> Option<AutocompleteSuggestions> {
        let Some(space_index) = command_text.find(' ') else {
            let prefix = &command_text[1..];
            #[derive(Clone)]
            struct Cmd {
                name: String,
                description: Option<String>,
            }
            let items: Vec<Cmd> = self
                .commands
                .iter()
                .map(|cmd| {
                    let desc = cmd.description.clone().unwrap_or_default();
                    let full = match cmd.argument_hint.as_deref().filter(|h| !h.is_empty()) {
                        Some(hint) if !desc.is_empty() => format!("{hint} — {desc}"),
                        Some(hint) => hint.to_string(),
                        None => desc,
                    };
                    Cmd {
                        name: cmd.name.clone(),
                        description: (!full.is_empty()).then_some(full),
                    }
                })
                .collect();
            let bare = fuzzy_filter(&items, prefix, |c| {
                c.name.strip_prefix("skill:").unwrap_or(&c.name).to_string()
            });
            let bare_names: std::collections::HashSet<String> =
                bare.iter().map(|c| c.name.clone()).collect();
            let skill_only: Vec<Cmd> = items
                .iter()
                .filter(|c| c.name.starts_with("skill:") && !bare_names.contains(&c.name))
                .cloned()
                .collect();
            let full_only = fuzzy_filter(&skill_only, prefix, |c| c.name.clone());
            let filtered: Vec<AutocompleteItem> = bare
                .into_iter()
                .chain(full_only)
                .map(|c| AutocompleteItem {
                    value: c.name.clone(),
                    label: c.name,
                    description: c.description,
                    trigger: None,
                })
                .collect();
            if filtered.is_empty() {
                return None;
            }
            return Some(AutocompleteSuggestions {
                items: filtered,
                prefix: command_text.to_string(),
            });
        };

        let command_name = &command_text[1..space_index];
        let argument_text = &command_text[space_index + 1..];
        let command = self.commands.iter().find(|c| c.name == command_name)?;
        let completions = command.argument_completions.as_ref()?;
        let items = completions(argument_text)?;
        if items.is_empty() {
            return None;
        }
        Some(AutocompleteSuggestions {
            items,
            prefix: argument_text.to_string(),
        })
    }
}

fn line_at(lines: &[String], i: usize) -> &str {
    lines.get(i).map(String::as_str).unwrap_or("")
}

fn clamp_to_boundary(s: &str, mut i: usize) -> usize {
    i = i.min(s.len());
    while !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

impl AutocompleteProvider for CombinedAutocompleteProvider {
    fn trigger_characters(&self) -> Vec<char> {
        Vec::new()
    }

    fn get_suggestions(
        &self,
        lines: &[String],
        cursor_line: usize,
        cursor_col: usize,
        force: bool,
    ) -> Option<AutocompleteSuggestions> {
        let current_line = line_at(lines, cursor_line);
        let text_before = &current_line[..clamp_to_boundary(current_line, cursor_col)];

        if let Some(at_prefix) = self.extract_at_prefix(text_before) {
            let parsed = parse_path_prefix(at_prefix);
            let suggestions = self.get_fuzzy_file_suggestions(parsed.raw, parsed.is_quoted);
            if suggestions.is_empty() {
                return None;
            }
            return Some(AutocompleteSuggestions {
                items: suggestions,
                prefix: at_prefix.to_string(),
            });
        }

        let command_text = text_before.trim_start();
        if !force && command_text.starts_with('/') {
            return self.slash_command_suggestions(command_text);
        }

        let path_match = self.extract_path_prefix(text_before, force)?;
        let suggestions = self.get_file_suggestions(path_match);
        if suggestions.is_empty() {
            return None;
        }
        Some(AutocompleteSuggestions {
            items: suggestions,
            prefix: path_match.to_string(),
        })
    }

    fn apply_completion(
        &self,
        lines: &[String],
        cursor_line: usize,
        cursor_col: usize,
        item: &AutocompleteItem,
        prefix: &str,
    ) -> CompletionResult {
        apply_completion_default(lines, cursor_line, cursor_col, item, prefix)
    }

    fn should_trigger_file_completion(
        &self,
        lines: &[String],
        cursor_line: usize,
        cursor_col: usize,
    ) -> bool {
        let current_line = line_at(lines, cursor_line);
        let text_before = &current_line[..clamp_to_boundary(current_line, cursor_col)];
        let trimmed = text_before.trim();
        !(trimmed.starts_with('/') && !trimmed.contains(' '))
    }
}

/// The completion-application logic of [`CombinedAutocompleteProvider`], usable by other providers.
pub fn apply_completion_default(
    lines: &[String],
    cursor_line: usize,
    cursor_col: usize,
    item: &AutocompleteItem,
    prefix: &str,
) -> CompletionResult {
    let current_line = line_at(lines, cursor_line);
    let cursor_col = clamp_to_boundary(current_line, cursor_col);
    let prefix_start = clamp_to_boundary(current_line, cursor_col.saturating_sub(prefix.len()));
    let before_prefix = &current_line[..prefix_start];
    let after_cursor = &current_line[cursor_col..];
    let is_quoted_prefix = prefix.starts_with('"') || prefix.starts_with("@\"");
    let has_leading_quote_after = after_cursor.starts_with('"');
    let has_trailing_quote_in_item = item.value.ends_with('"');
    let adjusted_after =
        if is_quoted_prefix && has_trailing_quote_in_item && has_leading_quote_after {
            &after_cursor[1..]
        } else {
            after_cursor
        };

    let make = |new_line: String, col: usize| {
        let mut new_lines = lines.to_vec();
        if cursor_line < new_lines.len() {
            new_lines[cursor_line] = new_line;
        } else {
            new_lines.push(new_line);
        }
        CompletionResult {
            lines: new_lines,
            cursor_line,
            cursor_col: col,
        }
    };

    let is_directory = item.label.ends_with('/');
    let has_trailing_quote = item.value.ends_with('"');
    let cursor_offset = if is_directory && has_trailing_quote {
        item.value.len() - 1
    } else {
        item.value.len()
    };

    // Slash command name completion.
    let is_slash_command =
        prefix.starts_with('/') && before_prefix.trim().is_empty() && !prefix[1..].contains('/');
    if is_slash_command {
        let new_line = format!("{before_prefix}/{} {adjusted_after}", item.value);
        return make(new_line, before_prefix.len() + item.value.len() + 2);
    }

    // File attachment completion: no trailing space after directories.
    if prefix.starts_with('@') {
        let suffix = if is_directory { "" } else { " " };
        let new_line = format!("{before_prefix}{}{suffix}{adjusted_after}", item.value);
        return make(new_line, before_prefix.len() + cursor_offset + suffix.len());
    }

    // Command argument or plain path completion.
    let new_line = format!("{before_prefix}{}{adjusted_after}", item.value);
    make(new_line, before_prefix.len() + cursor_offset)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmpdir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("pi-tui-ac-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("src/components")).unwrap();
        std::fs::write(dir.join("src/main.rs"), "").unwrap();
        std::fs::write(dir.join("src/model.rs"), "").unwrap();
        std::fs::write(dir.join("src/components/editor.rs"), "").unwrap();
        std::fs::write(dir.join("README.md"), "").unwrap();
        std::fs::write(dir.join("my file.txt"), "").unwrap();
        dir
    }

    fn lines(s: &str) -> Vec<String> {
        vec![s.to_string()]
    }

    #[test]
    fn path_helpers() {
        assert_eq!(posix_dirname("src/ma"), "src");
        assert_eq!(posix_dirname("ma"), ".");
        assert_eq!(posix_dirname("/x"), "/");
        assert_eq!(posix_dirname("/a/b"), "/a");
        assert_eq!(posix_basename("a/b/"), "b");
        assert_eq!(posix_join("./src", "main.rs"), "src/main.rs");
        assert_eq!(posix_join("../x", "y"), "../x/y");
        assert_eq!(strip_leading_wrappers("(~/Dev"), "~/Dev");
        assert_eq!(strip_leading_wrappers("(group)/pa"), "(group)/pa");
        assert_eq!(
            build_completion_value("my file.txt", false, false),
            "\"my file.txt\""
        );
        assert_eq!(
            build_completion_value("/export", true, false),
            "@\"/export\""
        );
        assert_eq!(build_completion_value("!date", true, false), "@./!date");
    }

    #[test]
    fn slash_commands_fuzzy() {
        let provider = CombinedAutocompleteProvider::new(
            vec![
                SlashCommand::new("model").with_description("Select model"),
                SlashCommand::new("help"),
                SlashCommand::new("skill:commit").with_argument_hint("<msg>"),
            ],
            ".",
        );
        let s = provider
            .get_suggestions(&lines("/mo"), 0, 3, false)
            .unwrap();
        assert_eq!(s.prefix, "/mo");
        assert_eq!(s.items[0].value, "model");
        assert_eq!(s.items[0].description.as_deref(), Some("Select model"));

        let s = provider
            .get_suggestions(&lines("/com"), 0, 4, false)
            .unwrap();
        assert_eq!(s.items[0].value, "skill:commit");
        assert_eq!(s.items[0].description.as_deref(), Some("<msg>"));

        assert!(provider
            .get_suggestions(&lines("/zzzz"), 0, 5, false)
            .is_none());

        let item = s.items[0].clone();
        let r = provider.apply_completion(&lines("/com"), 0, 4, &item, "/com");
        assert_eq!(r.lines[0], "/skill:commit ");
        assert_eq!(r.cursor_col, 14);
    }

    #[test]
    fn argument_completions() {
        let provider = CombinedAutocompleteProvider::new(
            vec![SlashCommand::new("theme").with_argument_completions(|arg| {
                let all = ["dark", "light"];
                Some(
                    all.iter()
                        .filter(|t| t.starts_with(arg))
                        .map(|t| AutocompleteItem::new(*t, *t))
                        .collect(),
                )
            })],
            ".",
        );
        let s = provider
            .get_suggestions(&lines("/theme d"), 0, 8, false)
            .unwrap();
        assert_eq!(s.prefix, "d");
        assert_eq!(s.items.len(), 1);
        let r = provider.apply_completion(&lines("/theme d"), 0, 8, &s.items[0], &s.prefix);
        assert_eq!(r.lines[0], "/theme dark");
        assert_eq!(r.cursor_col, 11);
    }

    #[test]
    fn path_completion() {
        let dir = tmpdir("path");
        let provider = CombinedAutocompleteProvider::new(vec![], &dir);
        let s = provider
            .get_suggestions(&lines("look at src/m"), 0, 13, false)
            .unwrap();
        assert_eq!(s.prefix, "src/m");
        let values: Vec<_> = s.items.iter().map(|i| i.value.as_str()).collect();
        assert_eq!(values, vec!["src/main.rs", "src/model.rs"]);

        let s = provider
            .get_suggestions(&lines("see ./"), 0, 6, false)
            .unwrap();
        assert_eq!(s.items[0].label, "src/", "directories first");
        assert!(s.items.iter().any(|i| i.value == "\"./my file.txt\""));

        // Natural trigger needs a path-like token; forced (Tab) always completes.
        assert!(provider
            .get_suggestions(&lines("hello"), 0, 5, false)
            .is_none());
        let s = provider.get_suggestions(&lines("REA"), 0, 3, true).unwrap();
        assert_eq!(s.items[0].value, "README.md");
        let r = provider.apply_completion(&lines("REA"), 0, 3, &s.items[0], &s.prefix);
        assert_eq!(r.lines[0], "README.md");
        assert_eq!(r.cursor_col, 9);

        // Quoted prefix.
        let s = provider
            .get_suggestions(&lines("cat \"my"), 0, 7, false)
            .unwrap();
        assert_eq!(s.items[0].value, "\"my file.txt\"");
        let r = provider.apply_completion(&lines("cat \"my\""), 0, 7, &s.items[0], &s.prefix);
        assert_eq!(r.lines[0], "cat \"my file.txt\"");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn at_fuzzy_file_search() {
        let dir = tmpdir("at");
        let provider = CombinedAutocompleteProvider::new(vec![], &dir);
        let s = provider
            .get_suggestions(&lines("fix @edit"), 0, 9, false)
            .unwrap();
        assert_eq!(s.prefix, "@edit");
        assert_eq!(s.items[0].value, "@src/components/editor.rs");
        assert_eq!(s.items[0].label, "editor.rs");
        assert_eq!(s.items[0].trigger.as_deref(), Some("@"));
        let r = provider.apply_completion(&lines("fix @edit"), 0, 9, &s.items[0], &s.prefix);
        assert_eq!(r.lines[0], "fix @src/components/editor.rs ");

        // Directories score higher and get no trailing space.
        let s = provider
            .get_suggestions(&lines("@src"), 0, 4, false)
            .unwrap();
        assert_eq!(s.items[0].value, "@src/");
        let r = provider.apply_completion(&lines("@src"), 0, 4, &s.items[0], &s.prefix);
        assert_eq!(r.lines[0], "@src/");
        assert_eq!(r.cursor_col, 5);

        // Scoped query.
        let s = provider
            .get_suggestions(&lines("@src/mo"), 0, 7, false)
            .unwrap();
        assert_eq!(s.items[0].value, "@src/model.rs");

        // Disabled fuzzy search yields nothing.
        let p2 = provider.clone().with_fuzzy_file_search(false);
        assert!(p2.get_suggestions(&lines("@edit"), 0, 5, false).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn should_trigger_file_completion() {
        let provider = CombinedAutocompleteProvider::new(vec![], ".");
        assert!(!provider.should_trigger_file_completion(&lines("/mod"), 0, 4));
        assert!(provider.should_trigger_file_completion(&lines("/mod x"), 0, 6));
        assert!(provider.should_trigger_file_completion(&lines("abc"), 0, 3));
    }
}
