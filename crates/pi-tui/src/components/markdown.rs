//! Markdown rendering. Port of `components/markdown.ts`.
//!
//! The TypeScript version uses `marked`; here `pulldown-cmark` events are turned
//! into a small block/inline tree that mirrors marked's tokens (headings,
//! paragraphs, code, lists, tables, blockquotes, rules, html, blank-line "space"
//! tokens), which is then rendered with the same rules: styled inline text,
//! fenced code with borders, nested lists, quote borders, box-drawn tables with
//! width-aware wrapping, and links followed by their URL when the terminal can't
//! make them clickable.

use std::collections::HashMap;
use std::ops::Range;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock};

use pulldown_cmark::{CodeBlockKind, Event, Options, Parser, Tag, TagEnd};
use regex::Regex;

use crate::style::{hyperlink, identity, StyleFn};
use crate::tui::Component;
use crate::utils::{
    apply_background_to_line, visible_width, wrap_text_with_ansi, CJK_PUNCTUATION_REGEX,
};

static HYPERLINKS: AtomicBool = AtomicBool::new(false);

/// Whether the terminal supports OSC 8 hyperlinks (links then render clickable without the URL suffix).
pub fn set_hyperlinks_supported(enabled: bool) {
    HYPERLINKS.store(enabled, Ordering::SeqCst);
}

pub fn hyperlinks_supported() -> bool {
    HYPERLINKS.load(Ordering::SeqCst)
}

/// Syntax highlighter: `(code, lang) -> highlighted lines`.
pub type HighlightFn = Arc<dyn Fn(&str, Option<&str>) -> Vec<String> + Send + Sync>;
/// Link resolver: href -> URL a terminal can open, or `None` for plain text.
pub type ResolveLinkFn = Arc<dyn Fn(&str) -> Option<String> + Send + Sync>;
/// Source transform applied before parsing: `(markdown, content_width) -> markdown`.
pub type TransformFn = Arc<dyn Fn(&str, usize) -> String + Send + Sync>;

/// Styling for markdown elements.
#[derive(Clone)]
pub struct MarkdownTheme {
    pub heading: StyleFn,
    pub link: StyleFn,
    pub link_url: StyleFn,
    pub code: StyleFn,
    pub code_block: StyleFn,
    pub code_block_border: StyleFn,
    pub quote: StyleFn,
    pub quote_border: StyleFn,
    pub hr: StyleFn,
    pub list_bullet: StyleFn,
    pub bold: StyleFn,
    pub italic: StyleFn,
    pub strikethrough: StyleFn,
    pub underline: StyleFn,
    pub highlight_code: Option<HighlightFn>,
    /// Prefix of each code block line (default two spaces).
    pub code_block_indent: String,
    pub resolve_link: Option<ResolveLinkFn>,
    /// Show link targets even when links are clickable.
    pub show_link_urls: bool,
}

impl Default for MarkdownTheme {
    /// Plain ANSI attributes (bold, italic, ...) and no colors.
    fn default() -> Self {
        let f = |g: fn(&str) -> String| -> StyleFn { Arc::new(move |s: &str| g(s)) };
        MarkdownTheme {
            heading: identity(),
            link: identity(),
            link_url: f(crate::style::dim),
            code: identity(),
            code_block: identity(),
            code_block_border: f(crate::style::dim),
            quote: identity(),
            quote_border: f(crate::style::dim),
            hr: f(crate::style::dim),
            list_bullet: identity(),
            bold: f(crate::style::bold),
            italic: f(crate::style::italic),
            strikethrough: f(crate::style::strikethrough),
            underline: f(crate::style::underline),
            highlight_code: None,
            code_block_indent: "  ".into(),
            resolve_link: None,
            show_link_urls: false,
        }
    }
}

/// Default style applied to all text.
#[derive(Clone, Default)]
pub struct DefaultTextStyle {
    pub color: Option<StyleFn>,
    /// Background applied to full-width lines.
    pub bg_color: Option<StyleFn>,
    pub bold: bool,
    pub italic: bool,
    pub strikethrough: bool,
    pub underline: bool,
}

/// Rendering options.
#[derive(Clone, Default)]
pub struct MarkdownOptions {
    /// Keep source list markers (`*`, `+`, `3)`) instead of normalizing.
    pub preserve_ordered_list_markers: bool,
    pub transform: Option<TransformFn>,
}

// ---------------------------------------------------------------------------
// Tree
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
enum Inline {
    Text(String),
    Strong(Vec<Inline>),
    Em(Vec<Inline>),
    Del(Vec<Inline>),
    Code(String),
    Link { href: String, children: Vec<Inline> },
    Br,
    Html(String),
}

#[derive(Debug, Clone, PartialEq)]
struct ListItem {
    task: Option<bool>,
    marker: Option<String>,
    blocks: Vec<Block>,
}

#[derive(Debug, Clone, PartialEq)]
enum Block {
    Heading(usize, Vec<Inline>),
    Paragraph(Vec<Inline>),
    Text(Vec<Inline>),
    Code {
        lang: String,
        text: String,
    },
    List {
        ordered: bool,
        start: u64,
        loose: bool,
        items: Vec<ListItem>,
    },
    Table {
        header: Vec<Vec<Inline>>,
        rows: Vec<Vec<Vec<Inline>>>,
        raw: String,
    },
    Quote(Vec<Block>),
    Hr,
    Html(String),
    Space,
}

impl Block {
    fn kind(&self) -> &'static str {
        match self {
            Block::Heading(..) => "heading",
            Block::Paragraph(_) => "paragraph",
            Block::Text(_) => "text",
            Block::Code { .. } => "code",
            Block::List { .. } => "list",
            Block::Table { .. } => "table",
            Block::Quote(_) => "blockquote",
            Block::Hr => "hr",
            Block::Html(_) => "html",
            Block::Space => "space",
        }
    }
}

type Ev<'a> = (Event<'a>, Range<usize>);

struct TreeParser<'a> {
    events: std::iter::Peekable<std::vec::IntoIter<Ev<'a>>>,
    source: &'a str,
}

static URL_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?:https?://|www\.)[^\s<]+").unwrap());
static ORDERED_MARKER_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^ {0,3}(\d{1,9}[.)])[ \t]+").unwrap());
static UNORDERED_MARKER_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^ {0,3}([-+*])(?:[ \t]+|\r?\n|$)").unwrap());
static HTML_COMMENT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)<!--.*?(?:-->|$)").unwrap());

fn strip_html_comments(html: &str) -> String {
    HTML_COMMENT_RE.replace_all(html, "").into_owned()
}

/// Split bare URLs in text into links (GFM autolink literals).
fn autolink(text: &str, out: &mut Vec<Inline>) {
    let mut last = 0;
    for m in URL_RE.find_iter(text) {
        let mut url = m.as_str();
        if let Some(p) = CJK_PUNCTUATION_REGEX.find(url) {
            url = &url[..p.start()];
        }
        // Trim trailing punctuation and unbalanced closing parens.
        loop {
            let trimmed =
                url.trim_end_matches(['?', '!', '.', ',', ':', ';', '*', '_', '\'', '"', '~']);
            let trimmed = if trimmed.ends_with(')')
                && trimmed.matches('(').count() < trimmed.matches(')').count()
            {
                &trimmed[..trimmed.len() - 1]
            } else {
                trimmed
            };
            if trimmed.len() == url.len() {
                break;
            }
            url = trimmed;
        }
        if url.len() <= "www.".len() || url.ends_with("://") {
            continue;
        }
        let start = m.start();
        if start > last {
            out.push(Inline::Text(text[last..start].to_string()));
        }
        let href = if url.starts_with("www.") {
            format!("http://{url}")
        } else {
            url.to_string()
        };
        out.push(Inline::Link {
            href,
            children: vec![Inline::Text(url.to_string())],
        });
        last = start + url.len();
    }
    if last < text.len() {
        out.push(Inline::Text(text[last..].to_string()));
    }
}

fn push_text(out: &mut Vec<Inline>, text: &str, in_link: bool) {
    if in_link {
        out.push(Inline::Text(text.to_string()));
    } else {
        autolink(text, out);
    }
}

fn is_inline_tag(tag: &Tag) -> bool {
    matches!(
        tag,
        Tag::Emphasis | Tag::Strong | Tag::Strikethrough | Tag::Link { .. } | Tag::Image { .. }
    )
}

fn is_inline_event(ev: &Event) -> bool {
    match ev {
        Event::Start(t) => is_inline_tag(t),
        Event::Text(_)
        | Event::Code(_)
        | Event::InlineHtml(_)
        | Event::SoftBreak
        | Event::HardBreak
        | Event::FootnoteReference(_)
        | Event::InlineMath(_)
        | Event::DisplayMath(_) => true,
        _ => false,
    }
}

fn inline_plain_text(inlines: &[Inline]) -> String {
    let mut s = String::new();
    for i in inlines {
        match i {
            Inline::Text(t) | Inline::Code(t) | Inline::Html(t) => s.push_str(t),
            Inline::Strong(c)
            | Inline::Em(c)
            | Inline::Del(c)
            | Inline::Link { children: c, .. } => s.push_str(&inline_plain_text(c)),
            Inline::Br => s.push('\n'),
        }
    }
    s
}

impl<'a> TreeParser<'a> {
    fn new(source: &'a str) -> Self {
        let mut opts = Options::empty();
        opts.insert(Options::ENABLE_TABLES);
        opts.insert(Options::ENABLE_STRIKETHROUGH);
        opts.insert(Options::ENABLE_TASKLISTS);
        let events: Vec<Ev<'a>> = Parser::new_ext(source, opts).into_offset_iter().collect();
        TreeParser {
            events: events.into_iter().peekable(),
            source,
        }
    }

    /// Parse blocks until the matching end (or the end of input). Inserts Space blocks
    /// where the source has a blank line between two blocks.
    fn blocks(&mut self, mut top: Option<&mut Vec<String>>) -> Vec<Block> {
        let mut out: Vec<Block> = Vec::new();
        let mut prev_end: Option<usize> = None;
        while let Some((ev, range)) = self.events.peek().cloned() {
            if let Event::End(_) = ev {
                break;
            }
            let start = range.start;
            let parsed = if is_inline_event(&ev) {
                let inl = self.inlines_until_block(false);
                Some((Block::Text(inl), start..self.last_end(start)))
            } else {
                self.events.next();
                self.block(ev, range)
            };
            let Some((block, brange)) = parsed else {
                continue;
            };
            if let Some(pe) = prev_end {
                if self.has_blank_line(pe, brange.start) {
                    out.push(Block::Space);
                    if let Some(t) = top.as_deref_mut() {
                        t.push(String::new());
                    }
                }
            }
            prev_end = Some(brange.end);
            if let Some(t) = top.as_deref_mut() {
                t.push(self.source.get(brange.clone()).unwrap_or("").to_string());
            }
            out.push(block);
        }
        out
    }

    fn last_end(&mut self, fallback: usize) -> usize {
        self.events
            .peek()
            .map(|(_, r)| r.start)
            .unwrap_or(self.source.len())
            .max(fallback)
    }

    fn has_blank_line(&self, prev_end: usize, next_start: usize) -> bool {
        if self.source[..next_start].ends_with("\n\n") {
            return true;
        }
        if next_start <= prev_end {
            return false;
        }
        let pre_newline = self.source[..prev_end].ends_with('\n') as usize;
        let gap = &self.source[prev_end..next_start];
        let newlines = gap.matches('\n').count() + pre_newline;
        if newlines < 2 {
            return false;
        }
        // The lines between must be blank (not e.g. a list continuation marker).
        let mut lines = gap.split('\n');
        let first = lines.next().unwrap_or("");
        let _ = first;
        gap.split('\n')
            .skip(if pre_newline == 1 { 0 } else { 1 })
            .any(|l| l.trim().is_empty())
    }

    fn skip_to_end(&mut self) -> usize {
        let mut depth = 1;
        let mut end = 0;
        for (ev, r) in self.events.by_ref() {
            match ev {
                Event::Start(_) => depth += 1,
                Event::End(_) => {
                    depth -= 1;
                    if depth == 0 {
                        end = r.end;
                        break;
                    }
                }
                _ => {}
            }
        }
        end
    }

    fn block(&mut self, ev: Event<'a>, range: Range<usize>) -> Option<(Block, Range<usize>)> {
        match ev {
            Event::Start(tag) => {
                let block = match tag {
                    Tag::Paragraph => Block::Paragraph(self.inlines(TagEnd::Paragraph)),
                    Tag::Heading { level, .. } => {
                        let inl = self.inlines(TagEnd::Heading(level));
                        Block::Heading(level as usize, inl)
                    }
                    Tag::BlockQuote(_) => {
                        let inner = self.blocks(None);
                        self.events.next(); // End
                        Block::Quote(inner)
                    }
                    Tag::CodeBlock(kind) => {
                        let lang = match kind {
                            CodeBlockKind::Fenced(info) => info.trim().to_string(),
                            CodeBlockKind::Indented => String::new(),
                        };
                        let mut text = String::new();
                        for (ev, _) in self.events.by_ref() {
                            match ev {
                                Event::Text(t) => text.push_str(&t),
                                Event::End(_) => break,
                                _ => {}
                            }
                        }
                        if text.ends_with('\n') {
                            text.pop();
                        }
                        Block::Code { lang, text }
                    }
                    Tag::HtmlBlock => {
                        let mut html = String::new();
                        for (ev, _) in self.events.by_ref() {
                            match ev {
                                Event::Html(t) | Event::Text(t) => html.push_str(&t),
                                Event::End(_) => break,
                                _ => {}
                            }
                        }
                        if strip_html_comments(&html).trim().is_empty() {
                            return None;
                        }
                        Block::Html(html)
                    }
                    Tag::List(start) => self.list(start),
                    Tag::Table(_) => self.table(range.clone()),
                    _ => {
                        // Footnotes, definition lists, metadata: render contents as blocks.
                        let inner = self.blocks(None);
                        self.events.next();
                        if inner.is_empty() {
                            return None;
                        }
                        Block::Quote(inner)
                    }
                };
                let end = range.end.max(range.start);
                Some((block, range.start..end))
            }
            Event::Rule => Some((Block::Hr, range)),
            Event::Html(t) => {
                if strip_html_comments(&t).trim().is_empty() {
                    None
                } else {
                    Some((Block::Html(t.to_string()), range))
                }
            }
            _ => None,
        }
    }

    fn list(&mut self, start: Option<u64>) -> Block {
        let ordered = start.is_some();
        let mut items = Vec::new();
        let mut loose = false;
        loop {
            match self.events.next() {
                Some((Event::Start(Tag::Item), r)) => {
                    let raw = self.source.get(r.clone()).unwrap_or("");
                    let marker = if ordered {
                        ORDERED_MARKER_RE
                            .captures(raw)
                            .map(|c| format!("{} ", &c[1]))
                    } else {
                        UNORDERED_MARKER_RE
                            .captures(raw)
                            .map(|c| format!("{} ", &c[1]))
                    };
                    let mut task = None;
                    if let Some((Event::TaskListMarker(checked), _)) = self.events.peek() {
                        task = Some(*checked);
                        self.events.next();
                    }
                    let blocks = self.blocks(None);
                    self.events.next(); // End(Item)
                    if blocks.iter().any(|b| matches!(b, Block::Paragraph(_))) {
                        loose = true;
                    }
                    items.push(ListItem {
                        task,
                        marker,
                        blocks,
                    });
                }
                Some((Event::End(_), _)) | None => break,
                Some(_) => {}
            }
        }
        Block::List {
            ordered,
            start: start.unwrap_or(1),
            loose,
            items,
        }
    }

    fn table(&mut self, range: Range<usize>) -> Block {
        let mut header: Vec<Vec<Inline>> = Vec::new();
        let mut rows: Vec<Vec<Vec<Inline>>> = Vec::new();
        let mut in_head = false;
        let mut current: Vec<Vec<Inline>> = Vec::new();
        loop {
            match self.events.next() {
                Some((Event::Start(Tag::TableHead), _)) => {
                    in_head = true;
                    current.clear();
                }
                Some((Event::End(TagEnd::TableHead), _)) => {
                    in_head = false;
                    header = std::mem::take(&mut current);
                }
                Some((Event::Start(Tag::TableRow), _)) => current.clear(),
                Some((Event::End(TagEnd::TableRow), _)) => {
                    if !in_head {
                        rows.push(std::mem::take(&mut current));
                    }
                }
                Some((Event::Start(Tag::TableCell), _)) => {
                    current.push(self.inlines(TagEnd::TableCell))
                }
                Some((Event::End(TagEnd::Table), _)) | None => break,
                Some(_) => {}
            }
        }
        let raw = self.source.get(range).unwrap_or("").trim_end().to_string();
        Block::Table { header, rows, raw }
    }

    /// Inline content of a tight list item: until a block start or an end tag.
    fn inlines_until_block(&mut self, _unused: bool) -> Vec<Inline> {
        let mut out = Vec::new();
        while let Some((ev, _)) = self.events.peek() {
            if !is_inline_event(ev) {
                break;
            }
            let (ev, _) = self.events.next().unwrap_or((Event::SoftBreak, 0..0));
            self.inline_event(ev, &mut out, false);
        }
        out
    }

    fn inlines(&mut self, end: TagEnd) -> Vec<Inline> {
        self.inlines_in(end, false)
    }

    fn inlines_in(&mut self, end: TagEnd, in_link: bool) -> Vec<Inline> {
        let mut out = Vec::new();
        while let Some((ev, _)) = self.events.next() {
            if let Event::End(e) = &ev {
                if *e == end {
                    break;
                }
                // Unexpected end: stop.
                break;
            }
            self.inline_event(ev, &mut out, in_link);
        }
        out
    }

    fn inline_event(&mut self, ev: Event<'a>, out: &mut Vec<Inline>, in_link: bool) {
        match ev {
            Event::Text(t) => push_text(out, &t, in_link),
            Event::Code(t) => out.push(Inline::Code(t.to_string())),
            Event::InlineHtml(t) => out.push(Inline::Html(t.to_string())),
            Event::SoftBreak => out.push(Inline::Text("\n".into())),
            Event::HardBreak => out.push(Inline::Br),
            Event::FootnoteReference(t) => out.push(Inline::Text(format!("[^{t}]"))),
            Event::InlineMath(t) => out.push(Inline::Text(format!("${t}$"))),
            Event::DisplayMath(t) => out.push(Inline::Text(format!("$${t}$$"))),
            Event::Start(tag) => match tag {
                Tag::Emphasis => {
                    let c = self.inlines_in(TagEnd::Emphasis, in_link);
                    out.push(Inline::Em(c));
                }
                Tag::Strong => {
                    let c = self.inlines_in(TagEnd::Strong, in_link);
                    out.push(Inline::Strong(c));
                }
                Tag::Strikethrough => {
                    let c = self.inlines_in(TagEnd::Strikethrough, in_link);
                    out.push(Inline::Del(c));
                }
                Tag::Link { dest_url, .. } => {
                    let c = self.inlines_in(TagEnd::Link, true);
                    out.push(Inline::Link {
                        href: dest_url.to_string(),
                        children: c,
                    });
                }
                Tag::Image { .. } => {
                    // Images render as their alt text.
                    let c = self.inlines_in(TagEnd::Image, true);
                    out.push(Inline::Text(inline_plain_text(&c)));
                }
                _ => {
                    self.skip_to_end();
                }
            },
            _ => {}
        }
    }
}

/// Trim a streamed partial closing fence ("``" while "```" is arriving) from the last code block.
fn trim_partial_closing_fence(blocks: &mut [Block], raw_last: &str) {
    match blocks.last_mut() {
        Some(Block::List { items, .. }) => {
            if let Some(item) = items.last_mut() {
                trim_partial_closing_fence(&mut item.blocks, raw_last);
            }
        }
        Some(Block::Quote(inner)) => trim_partial_closing_fence(inner, raw_last),
        Some(Block::Code { text, .. }) => {
            let last_line = text.rsplit('\n').next().unwrap_or("").to_string();
            let trimmed_raw = raw_last
                .trim_start_matches([' ', '>', '-', '*', '+'])
                .trim_start();
            let marker: String = trimmed_raw
                .chars()
                .take_while(|c| *c == '`' || *c == '~')
                .collect();
            if marker.len() < 3 || last_line.is_empty() || last_line.len() >= marker.len() {
                return;
            }
            let fence_char = marker.chars().next().unwrap_or('`');
            if last_line.chars().all(|c| c == fence_char)
                && raw_last.trim_end().ends_with(&last_line)
            {
                let new_len = text.len() - last_line.len();
                text.truncate(new_len);
                if text.ends_with('\n') {
                    text.pop();
                }
            }
        }
        _ => {}
    }
}

/// Parse markdown into top-level blocks plus each block's raw source (Space blocks have "").
fn parse(source: &str) -> (Vec<Block>, Vec<String>) {
    let mut p = TreeParser::new(source);
    let mut raws = Vec::new();
    let mut blocks = p.blocks(Some(&mut raws));
    if let Some(last) = raws.last().cloned() {
        trim_partial_closing_fence(&mut blocks, &last);
    }
    (blocks, raws)
}

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct StyleCtx {
    apply: Rc<dyn Fn(&str) -> String>,
    prefix: String,
}

fn style_prefix(f: &dyn Fn(&str) -> String) -> String {
    let styled = f("\u{0}");
    match styled.find('\u{0}') {
        Some(i) => styled[..i].to_string(),
        None => String::new(),
    }
}

fn longest_word_width(text: &str, max: usize) -> usize {
    text.split_whitespace()
        .map(visible_width)
        .max()
        .unwrap_or(0)
        .min(max)
}

/// Renders markdown text.
pub struct Markdown {
    text: String,
    padding_x: usize,
    padding_y: usize,
    theme: MarkdownTheme,
    default_style: Option<DefaultTextStyle>,
    options: MarkdownOptions,
    cache: Option<(String, usize, Vec<String>)>,
    block_cache: HashMap<(String, usize, &'static str), Vec<String>>,
}

impl Markdown {
    pub fn new(
        text: impl Into<String>,
        padding_x: usize,
        padding_y: usize,
        theme: MarkdownTheme,
    ) -> Self {
        Markdown {
            text: text.into(),
            padding_x,
            padding_y,
            theme,
            default_style: None,
            options: MarkdownOptions::default(),
            cache: None,
            block_cache: HashMap::new(),
        }
    }

    pub fn with_default_style(mut self, style: DefaultTextStyle) -> Self {
        self.default_style = Some(style);
        self.invalidate();
        self
    }

    pub fn with_options(mut self, options: MarkdownOptions) -> Self {
        self.options = options;
        self.invalidate();
        self
    }

    pub fn text(&self) -> &str {
        &self.text
    }

    pub fn set_text(&mut self, text: impl Into<String>) {
        self.text = text.into();
        self.cache = None;
    }

    pub fn set_theme(&mut self, theme: MarkdownTheme) {
        self.theme = theme;
        self.invalidate();
    }

    fn apply_default_style(&self, text: &str) -> String {
        let Some(ds) = &self.default_style else {
            return text.to_string();
        };
        let mut s = text.to_string();
        if let Some(c) = &ds.color {
            s = c(&s);
        }
        if ds.bold {
            s = (self.theme.bold)(&s);
        }
        if ds.italic {
            s = (self.theme.italic)(&s);
        }
        if ds.strikethrough {
            s = (self.theme.strikethrough)(&s);
        }
        if ds.underline {
            s = (self.theme.underline)(&s);
        }
        s
    }

    fn default_ctx(&self) -> StyleCtx {
        let ds = self.default_style.clone();
        let theme = self.theme.clone();
        let apply: Rc<dyn Fn(&str) -> String> = Rc::new(move |text: &str| {
            let Some(ds) = &ds else {
                return text.to_string();
            };
            let mut s = text.to_string();
            if let Some(c) = &ds.color {
                s = c(&s);
            }
            if ds.bold {
                s = (theme.bold)(&s);
            }
            if ds.italic {
                s = (theme.italic)(&s);
            }
            if ds.strikethrough {
                s = (theme.strikethrough)(&s);
            }
            if ds.underline {
                s = (theme.underline)(&s);
            }
            s
        });
        let prefix = if self.default_style.is_some() {
            style_prefix(&*apply)
        } else {
            String::new()
        };
        StyleCtx { apply, prefix }
    }

    fn block_text_style(&self, text: &str, ctx: Option<&StyleCtx>) -> String {
        match ctx {
            Some(c) => (c.apply)(text),
            None => self.apply_default_style(text),
        }
    }

    fn render_inlines(&self, inlines: &[Inline], ctx: Option<&StyleCtx>) -> String {
        let owned;
        let ctx = match ctx {
            Some(c) => c,
            None => {
                owned = self.default_ctx();
                &owned
            }
        };
        let apply_nl = |t: &str| -> String {
            t.split('\n')
                .map(|s| (ctx.apply)(s))
                .collect::<Vec<_>>()
                .join("\n")
        };
        let mut result = String::new();
        let mut drop_leading_space = false;
        for (i, inl) in inlines.iter().enumerate() {
            let dls = drop_leading_space;
            drop_leading_space = false;
            match inl {
                Inline::Text(t) => {
                    let t = if dls {
                        t.trim_start_matches([' ', '\t'])
                    } else {
                        t.as_str()
                    };
                    result.push_str(&apply_nl(t));
                }
                Inline::Strong(c) => {
                    let inner = self.render_inlines(c, Some(ctx));
                    result.push_str(&(self.theme.bold)(&inner));
                    result.push_str(&ctx.prefix);
                }
                Inline::Em(c) => {
                    let inner = self.render_inlines(c, Some(ctx));
                    result.push_str(&(self.theme.italic)(&inner));
                    result.push_str(&ctx.prefix);
                }
                Inline::Del(c) => {
                    let inner = self.render_inlines(c, Some(ctx));
                    result.push_str(&(self.theme.strikethrough)(&inner));
                    result.push_str(&ctx.prefix);
                }
                Inline::Code(t) => {
                    result.push_str(&(self.theme.code)(t));
                    result.push_str(&ctx.prefix);
                }
                Inline::Link { href, children } => {
                    let link_text = self.render_inlines(children, Some(ctx));
                    let raw_text = inline_plain_text(children);
                    let url = match &self.theme.resolve_link {
                        Some(f) => f(href),
                        None => default_link_url(href),
                    };
                    let clickable = url.is_some() && hyperlinks_supported();
                    let show_target = (!clickable || self.theme.show_link_urls)
                        && raw_text != *href
                        && format!("mailto:{raw_text}") != *href;
                    let target = if show_target {
                        (self.theme.link_url)(&format!(" ({href})"))
                    } else {
                        String::new()
                    };
                    match url {
                        None => {
                            result.push_str(&link_text);
                            result.push_str(&target);
                        }
                        Some(u) => {
                            let styled = (self.theme.link)(&(self.theme.underline)(&link_text));
                            result.push_str(&if clickable {
                                hyperlink(&styled, &u)
                            } else {
                                styled
                            });
                            result.push_str(&target);
                        }
                    }
                    result.push_str(&ctx.prefix);
                }
                Inline::Br => result.push('\n'),
                Inline::Html(raw) => {
                    if raw.starts_with("<!--") {
                        drop_leading_space = i == 0 || ends_with_space(&inlines[i - 1]);
                    } else {
                        result.push_str(&apply_nl(raw));
                    }
                }
            }
        }
        if !ctx.prefix.is_empty() {
            while result.ends_with(&ctx.prefix) {
                result.truncate(result.len() - ctx.prefix.len());
            }
        }
        result
    }

    fn render_block(
        &self,
        block: &Block,
        width: usize,
        next: Option<&str>,
        ctx: Option<&StyleCtx>,
    ) -> Vec<String> {
        let mut lines = Vec::new();
        let spaced = |lines: &mut Vec<String>| {
            if let Some(n) = next {
                if n != "space" {
                    lines.push(String::new());
                }
            }
        };
        match block {
            Block::Heading(level, inl) => {
                let theme = self.theme.clone();
                let lvl = *level;
                let f: Rc<dyn Fn(&str) -> String> = Rc::new(move |t: &str| {
                    if lvl == 1 {
                        (theme.heading)(&(theme.bold)(&(theme.underline)(t)))
                    } else {
                        (theme.heading)(&(theme.bold)(t))
                    }
                });
                let hctx = StyleCtx {
                    prefix: style_prefix(&*f),
                    apply: f.clone(),
                };
                let text = self.render_inlines(inl, Some(&hctx));
                if lvl >= 3 {
                    lines.push(format!("{}{}", f(&format!("{} ", "#".repeat(lvl))), text));
                } else {
                    lines.push(text);
                }
                spaced(&mut lines);
            }
            Block::Paragraph(inl) => {
                lines.push(self.render_inlines(inl, ctx));
                if let Some(n) = next {
                    if n != "list" && n != "space" {
                        lines.push(String::new());
                    }
                }
            }
            Block::Text(inl) => lines.push(self.render_inlines(inl, ctx)),
            Block::Code { lang, text } => {
                let indent = &self.theme.code_block_indent;
                lines.push((self.theme.code_block_border)(&format!("```{lang}")));
                match &self.theme.highlight_code {
                    Some(h) => {
                        let l = if lang.is_empty() {
                            None
                        } else {
                            Some(lang.as_str())
                        };
                        for hl in h(text, l) {
                            lines.push(format!("{indent}{hl}"));
                        }
                    }
                    None => {
                        for cl in text.split('\n') {
                            lines.push(format!("{indent}{}", (self.theme.code_block)(cl)));
                        }
                    }
                }
                lines.push((self.theme.code_block_border)("```"));
                spaced(&mut lines);
            }
            Block::List { .. } => lines.extend(self.render_list(block, 0, width, ctx)),
            Block::Table { .. } => lines.extend(self.render_table(block, width, next, ctx)),
            Block::Quote(inner) => {
                let theme = self.theme.clone();
                let quote_style: Rc<dyn Fn(&str) -> String> =
                    Rc::new(move |t: &str| (theme.quote)(&(theme.italic)(t)));
                let qprefix = style_prefix(&*quote_style);
                if width < 3 {
                    for (i, b) in inner.iter().enumerate() {
                        lines.extend(self.render_block(
                            b,
                            width,
                            inner.get(i + 1).map(|b| b.kind()),
                            ctx,
                        ));
                    }
                    return lines;
                }
                let qwidth = width - 2;
                let qctx = StyleCtx {
                    apply: Rc::new(|t: &str| t.to_string()),
                    prefix: qprefix.clone(),
                };
                let mut rendered = Vec::new();
                for (i, b) in inner.iter().enumerate() {
                    rendered.extend(self.render_block(
                        b,
                        qwidth,
                        inner.get(i + 1).map(|b| b.kind()),
                        Some(&qctx),
                    ));
                }
                while rendered
                    .last()
                    .map(|l: &String| l.is_empty())
                    .unwrap_or(false)
                {
                    rendered.pop();
                }
                for ql in rendered {
                    let styled = if qprefix.is_empty() {
                        quote_style(&ql)
                    } else {
                        quote_style(&ql.replace("\x1b[0m", &format!("\x1b[0m{qprefix}")))
                    };
                    for w in wrap_text_with_ansi(&styled, qwidth) {
                        lines.push(format!("{}{}", (self.theme.quote_border)("│ "), w));
                    }
                }
                spaced(&mut lines);
            }
            Block::Hr => {
                lines.push((self.theme.hr)(&"─".repeat(width.min(80))));
                spaced(&mut lines);
            }
            Block::Html(raw) => {
                lines.push(self.block_text_style(strip_html_comments(raw).trim(), ctx))
            }
            Block::Space => lines.push(String::new()),
        }
        lines
    }

    fn render_list(
        &self,
        block: &Block,
        depth: usize,
        width: usize,
        ctx: Option<&StyleCtx>,
    ) -> Vec<String> {
        let Block::List {
            ordered,
            start,
            loose,
            items,
        } = block
        else {
            return Vec::new();
        };
        let mut lines = Vec::new();
        let indent = "    ".repeat(depth);
        for (i, item) in items.iter().enumerate() {
            let is_last = i + 1 == items.len();
            let bullet = if *ordered {
                match (&item.marker, self.options.preserve_ordered_list_markers) {
                    (Some(m), true) => m.clone(),
                    _ => format!("{}. ", start + i as u64),
                }
            } else {
                match (&item.marker, self.options.preserve_ordered_list_markers) {
                    (Some(m), true) => m.clone(),
                    _ => "- ".to_string(),
                }
            };
            let task = match item.task {
                Some(true) => "[x] ",
                Some(false) => "[ ] ",
                None => "",
            };
            let marker = format!("{bullet}{task}");
            let first_prefix = format!(
                "{indent}{}{}",
                (self.theme.list_bullet)(&marker),
                ctx.map(|c| c.prefix.as_str()).unwrap_or("")
            );
            let cont_prefix = format!("{indent}{}", " ".repeat(visible_width(&marker)));
            let item_width = width.saturating_sub(visible_width(&first_prefix)).max(1);
            let mut any = false;
            for b in &item.blocks {
                if let Block::List { .. } = b {
                    lines.extend(self.render_list(b, depth + 1, width, ctx));
                    any = true;
                    continue;
                }
                for line in self.render_block(b, item_width, None, ctx) {
                    for w in wrap_text_with_ansi(&line, item_width) {
                        let p = if any { &cont_prefix } else { &first_prefix };
                        lines.push(format!("{p}{w}"));
                        any = true;
                    }
                }
            }
            if !any {
                lines.push(first_prefix);
            }
            if *loose && !is_last {
                lines.push(String::new());
            }
        }
        lines
    }

    fn wrap_cell(text: &str, max_width: usize, prefix: &str) -> Vec<String> {
        let lines = wrap_text_with_ansi(text, max_width.max(1));
        let n = lines.len();
        lines
            .into_iter()
            .enumerate()
            .map(|(i, l)| {
                let reset = if i + 1 < n {
                    "\x1b[22;23;24;25;27;28;29;39m"
                } else {
                    ""
                };
                format!("{l}{reset}{prefix}")
            })
            .collect()
    }

    fn render_table(
        &self,
        block: &Block,
        available: usize,
        next: Option<&str>,
        ctx: Option<&StyleCtx>,
    ) -> Vec<String> {
        let Block::Table { header, rows, raw } = block else {
            return Vec::new();
        };
        let mut lines = Vec::new();
        let n = header.len();
        if n == 0 {
            return lines;
        }
        let border_overhead = 3 * n + 1;
        if available < border_overhead + n {
            let mut fb = if raw.is_empty() {
                Vec::new()
            } else {
                wrap_text_with_ansi(raw, available.max(1))
            };
            if next.map(|x| x != "space").unwrap_or(false) {
                fb.push(String::new());
            }
            return fb;
        }
        let avail_cells = available - border_overhead;
        const MAX_UNBROKEN: usize = 30;
        let header_text: Vec<String> = header.iter().map(|c| self.render_inlines(c, ctx)).collect();
        let row_text: Vec<Vec<String>> = rows
            .iter()
            .map(|r| r.iter().map(|c| self.render_inlines(c, ctx)).collect())
            .collect();
        let mut natural = vec![0usize; n];
        let mut min_word = vec![1usize; n];
        for (i, h) in header_text.iter().enumerate() {
            natural[i] = visible_width(h);
            min_word[i] = longest_word_width(h, MAX_UNBROKEN).max(1);
        }
        for r in &row_text {
            for (i, c) in r.iter().enumerate().take(n) {
                natural[i] = natural[i].max(visible_width(c));
                min_word[i] = min_word[i].max(longest_word_width(c, MAX_UNBROKEN));
            }
        }
        let mut min_cols = min_word.clone();
        let mut min_total: usize = min_cols.iter().sum();
        if min_total > avail_cells {
            min_cols = vec![1; n];
            let remaining = avail_cells.saturating_sub(n);
            if remaining > 0 {
                let total_weight: usize = min_word.iter().map(|w| w.saturating_sub(1)).sum();
                let growth: Vec<usize> = min_word
                    .iter()
                    .map(|w| {
                        if total_weight > 0 {
                            ((w.saturating_sub(1)) as f64 / total_weight as f64 * remaining as f64)
                                .floor() as usize
                        } else {
                            0
                        }
                    })
                    .collect();
                for i in 0..n {
                    min_cols[i] += growth[i];
                }
                let allocated: usize = growth.iter().sum();
                let mut leftover = remaining.saturating_sub(allocated);
                let mut i = 0;
                while leftover > 0 && i < n {
                    min_cols[i] += 1;
                    leftover -= 1;
                    i += 1;
                }
            }
            min_total = min_cols.iter().sum();
        }
        let total_natural: usize = natural.iter().sum::<usize>() + border_overhead;
        let widths: Vec<usize> = if total_natural <= available {
            natural
                .iter()
                .zip(&min_cols)
                .map(|(a, b)| *a.max(b))
                .collect()
        } else {
            let grow_potential: usize = natural
                .iter()
                .zip(&min_cols)
                .map(|(a, b)| a.saturating_sub(*b))
                .sum();
            let extra = avail_cells.saturating_sub(min_total);
            let mut w: Vec<usize> = min_cols
                .iter()
                .zip(&natural)
                .map(|(m, nat)| {
                    let delta = nat.saturating_sub(*m);
                    let grow = if grow_potential > 0 {
                        (delta as f64 / grow_potential as f64 * extra as f64).floor() as usize
                    } else {
                        0
                    };
                    m + grow
                })
                .collect();
            let allocated: usize = w.iter().sum();
            let mut remaining = avail_cells.saturating_sub(allocated);
            while remaining > 0 {
                let mut grew = false;
                for i in 0..n {
                    if remaining == 0 {
                        break;
                    }
                    if w[i] < natural[i] {
                        w[i] += 1;
                        remaining -= 1;
                        grew = true;
                    }
                }
                if !grew {
                    break;
                }
            }
            w
        };
        let prefix = ctx.map(|c| c.prefix.clone()).unwrap_or_default();
        let border = |l: &str, m: &str, r: &str| -> String {
            let cells: Vec<String> = widths.iter().map(|w| "─".repeat(*w)).collect();
            format!("{l}─{}─{r}", cells.join(&format!("─{m}─")))
        };
        lines.push(border("┌", "┬", "┐"));
        let header_cells: Vec<Vec<String>> = header_text
            .iter()
            .enumerate()
            .map(|(i, t)| Self::wrap_cell(t, widths[i], &prefix))
            .collect();
        let hcount = header_cells.iter().map(|c| c.len()).max().unwrap_or(1);
        for li in 0..hcount {
            let parts: Vec<String> = header_cells
                .iter()
                .enumerate()
                .map(|(ci, cl)| {
                    let t = cl.get(li).map(|s| s.as_str()).unwrap_or("");
                    let padded = format!(
                        "{t}{}",
                        " ".repeat(widths[ci].saturating_sub(visible_width(t)))
                    );
                    (self.theme.bold)(&padded)
                })
                .collect();
            lines.push(format!("│ {} │", parts.join(" │ ")));
        }
        let sep = border("├", "┼", "┤");
        lines.push(sep.clone());
        for (ri, r) in row_text.iter().enumerate() {
            let cells: Vec<Vec<String>> = (0..n)
                .map(|i| {
                    Self::wrap_cell(
                        r.get(i).map(|s| s.as_str()).unwrap_or(""),
                        widths[i],
                        &prefix,
                    )
                })
                .collect();
            let count = cells.iter().map(|c| c.len()).max().unwrap_or(1);
            for li in 0..count {
                let parts: Vec<String> = cells
                    .iter()
                    .enumerate()
                    .map(|(ci, cl)| {
                        let t = cl.get(li).map(|s| s.as_str()).unwrap_or("");
                        format!(
                            "{t}{}",
                            " ".repeat(widths[ci].saturating_sub(visible_width(t)))
                        )
                    })
                    .collect();
                lines.push(format!("│ {} │", parts.join(" │ ")));
            }
            if ri + 1 < row_text.len() {
                lines.push(sep.clone());
            }
        }
        lines.push(border("└", "┴", "┘"));
        if next.map(|x| x != "space").unwrap_or(false) {
            lines.push(String::new());
        }
        lines
    }

    fn finish_block_lines(
        &self,
        token_lines: Vec<String>,
        width: usize,
        content_width: usize,
    ) -> Vec<String> {
        let margin = " ".repeat(self.padding_x);
        let bg = self.default_style.as_ref().and_then(|d| d.bg_color.clone());
        let mut out = Vec::new();
        for line in token_lines {
            for w in wrap_text_with_ansi(&line, content_width) {
                let lm = format!("{margin}{w}{margin}");
                match &bg {
                    Some(b) => out.push(apply_background_to_line(&lm, width, &|s| b(s))),
                    None => {
                        let pad = width.saturating_sub(visible_width(&lm));
                        out.push(format!("{lm}{}", " ".repeat(pad)));
                    }
                }
            }
        }
        out
    }
}

fn ends_with_space(inl: &Inline) -> bool {
    match inl {
        Inline::Text(t) | Inline::Html(t) => t.ends_with([' ', '\t']),
        _ => false,
    }
}

fn default_link_url(href: &str) -> Option<String> {
    let lower = href.to_ascii_lowercase();
    if lower.starts_with("http:")
        || lower.starts_with("https:")
        || lower.starts_with("mailto:")
        || lower.starts_with("file:")
    {
        Some(href.to_string())
    } else {
        None
    }
}

impl Component for Markdown {
    fn render(&mut self, width: usize) -> Vec<String> {
        if let Some((t, w, lines)) = &self.cache {
            if *t == self.text && *w == width {
                return lines.clone();
            }
        }
        let content_width = width.saturating_sub(self.padding_x * 2).max(1);
        let text = match &self.options.transform {
            Some(f) => f(&self.text, content_width),
            None => self.text.clone(),
        };
        if text.trim().is_empty() {
            self.cache = Some((self.text.clone(), width, Vec::new()));
            self.block_cache.clear();
            return Vec::new();
        }
        let normalized = text.replace('\t', "   ");
        let (blocks, raws) = parse(&normalized);
        let mut new_cache = HashMap::new();
        let mut content = Vec::new();
        let last = blocks.len().saturating_sub(1);
        for (i, block) in blocks.iter().enumerate() {
            let next = blocks.get(i + 1).map(|b| b.kind());
            let raw = raws.get(i).cloned().unwrap_or_default();
            let key = (raw, width, next.unwrap_or(""));
            // The last block may be rewritten by fence trimming; don't reuse it.
            let cached = if i != last && !matches!(block, Block::Space) {
                self.block_cache.get(&key).cloned()
            } else {
                None
            };
            let lines = match cached {
                Some(l) => l,
                None => {
                    let token_lines = self.render_block(block, content_width, next, None);
                    self.finish_block_lines(token_lines, width, content_width)
                }
            };
            if i != last {
                new_cache.insert(key, lines.clone());
            }
            content.extend(lines);
        }
        self.block_cache = new_cache;

        let bg = self.default_style.as_ref().and_then(|d| d.bg_color.clone());
        let empty = " ".repeat(width);
        let empty_line = match &bg {
            Some(b) => apply_background_to_line(&empty, width, &|s| b(s)),
            None => empty,
        };
        let mut result = Vec::new();
        for _ in 0..self.padding_y {
            result.push(empty_line.clone());
        }
        result.extend(content);
        for _ in 0..self.padding_y {
            result.push(empty_line.clone());
        }
        self.cache = Some((self.text.clone(), width, result.clone()));
        if result.is_empty() {
            vec![String::new()]
        } else {
            result
        }
    }

    fn invalidate(&mut self) {
        self.cache = None;
        self.block_cache.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::strip_ansi;

    fn plain(md: &str, width: usize) -> Vec<String> {
        let mut m = Markdown::new(md, 0, 0, MarkdownTheme::default());
        m.render(width)
            .iter()
            .map(|l| strip_ansi(l).trim_end().to_string())
            .collect()
    }

    #[test]
    fn sample_document() {
        let doc = "# Title\n\nSome **bold** and *italic* text with `code`.\n\n## Section\n### Sub\n\n- one\n- two\n  - nested\n- [x] done\n\n1. first\n2. second\n\n> quoted line\n\n```rust\nfn main() {}\n```\n\n---\n\n| A | B |\n|---|---|\n| 1 | two |\n\nSee [docs](https://example.com) and https://x.dev.\n";
        let lines = plain(doc, 40);
        let expected = vec![
            "Title",
            "",
            "Some bold and italic text with code.",
            "",
            "Section",
            "",
            "### Sub",
            "",
            "- one",
            "- two",
            "    - nested",
            "- [x] done",
            "",
            "1. first",
            "2. second",
            "",
            "│ quoted line",
            "",
            "```rust",
            "  fn main() {}",
            "```",
            "",
            "────────────────────────────────────────",
            "",
            "┌───┬─────┐",
            "│ A │ B   │",
            "├───┼─────┤",
            "│ 1 │ two │",
            "└───┴─────┘",
            "",
            "See docs (https://example.com) and",
            "https://x.dev.",
        ];
        assert_eq!(lines, expected);
    }

    #[test]
    fn styles_applied() {
        let mut m = Markdown::new("**b** `c`", 0, 0, MarkdownTheme::default());
        let l = &m.render(20)[0];
        assert!(l.contains("\x1b[1mb\x1b[22m"));
        // headings: H1 bold+underline
        let mut m = Markdown::new("# H", 0, 0, MarkdownTheme::default());
        let l = &m.render(20)[0];
        assert!(l.contains("\x1b[1m") && l.contains("\x1b[4m"));
    }

    #[test]
    fn padding_and_width() {
        let mut m = Markdown::new("hello world", 1, 1, MarkdownTheme::default());
        let lines = m.render(8);
        assert_eq!(lines.len(), 4);
        assert!(lines.iter().all(|l| visible_width(l) == 8));
        assert_eq!(strip_ansi(&lines[1]), " hello  ");
    }

    #[test]
    fn hyperlinks_and_mailto() {
        let lines = plain("<https://a.b/c> and <me@x.org>", 60);
        assert_eq!(lines, vec!["https://a.b/c and me@x.org"]);
        let lines = plain("[rel](./file.md)", 60);
        assert_eq!(lines, vec!["rel (./file.md)"]);
    }

    #[test]
    fn streaming_partial_fence_trimmed() {
        let lines = plain("```\ncode\n``", 20);
        assert_eq!(lines, vec!["```", "  code", "```"]);
    }

    #[test]
    fn soft_breaks_and_wrapping() {
        let lines = plain("line one\nline two", 40);
        assert_eq!(lines, vec!["line one", "line two"]);
        let lines = plain("aaa bbb ccc ddd", 7);
        assert_eq!(lines, vec!["aaa bbb", "ccc ddd"]);
        let lines = plain("a\n\n\n\nb", 10);
        assert_eq!(lines, vec!["a", "", "b"]);
    }

    #[test]
    fn narrow_table_falls_back_and_wraps() {
        let lines = plain("| a | b | c |\n|---|---|---|\n| 1 | 2 | 3 |", 8);
        assert!(lines[0].starts_with("| a"));
        let lines = plain(
            "| name | description |\n|---|---|\n| x | a fairly long description here |",
            24,
        );
        assert!(lines.iter().all(|l| visible_width(l) <= 24));
        assert!(lines[0].starts_with('┌'));
    }

    #[test]
    fn loose_list_and_html_comment() {
        let lines = plain("- a\n\n- b\n\n<!-- hidden -->\n\nafter", 20);
        assert_eq!(lines, vec!["- a", "", "- b", "", "after"]);
    }
}
