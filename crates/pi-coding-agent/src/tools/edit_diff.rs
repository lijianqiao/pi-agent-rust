//! Edit matching and diffs (port of `core/tools/edit-diff.ts`).
//!
//! Offsets here are byte offsets into UTF-8 strings (the original uses UTF-16 indices; all
//! offsets are internal, so behaviour is the same).

use similar::{DiffOp, TextDiff};
use unicode_normalization::UnicodeNormalization;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Edit {
    pub old_text: String,
    pub new_text: String,
}

/// Replacement of `match_length` bytes at `match_index` with `new_text`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextReplacement {
    pub match_index: usize,
    pub match_length: usize,
    pub new_text: String,
}

#[derive(Debug, Clone)]
pub struct AppliedEditsResult {
    pub base_content: String,
    pub new_content: String,
    pub replacements: Vec<TextReplacement>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EditDiff {
    pub diff: String,
    pub patch: String,
    pub first_changed_line: Option<usize>,
}

pub fn split_bom(content: &str) -> (&str, &str) {
    match content.strip_prefix('\u{FEFF}') {
        Some(rest) => ("\u{FEFF}", rest),
        None => ("", content),
    }
}

pub fn normalize_to_lf(text: &str) -> String {
    text.replace("\r\n", "\n").replace('\r', "\n")
}

/// Line ending of the line containing `offset` (see original for the lone-CR rule).
fn line_ending_at(content: &str, offset: usize) -> &'static str {
    let lf = content[offset..]
        .find('\n')
        .map(|i| i + offset)
        .or_else(|| content[..offset.min(content.len())].rfind('\n'));
    match lf {
        None => {
            if content.contains('\r') {
                "\r"
            } else {
                "\n"
            }
        }
        Some(i) => {
            if i > 0 && content.as_bytes()[i - 1] == b'\r' {
                "\r\n"
            } else {
                "\n"
            }
        }
    }
}

/// Apply replacements matched in `normalize_to_lf(original)` to `original` itself, keeping the
/// line endings of untouched text; new line breaks get the ending of the line they start on.
pub fn apply_replacements_to_original(original: &str, replacements: &[TextReplacement]) -> String {
    // Map an offset in the LF-normalized text to the original by counting CRLFs before it.
    let crlfs: Vec<usize> = original.match_indices("\r\n").map(|(i, _)| i).collect();
    let mut crlf_before = 0usize;
    let mut to_original = |offset: usize| -> usize {
        while crlf_before < crlfs.len() && crlfs[crlf_before] - crlf_before < offset {
            crlf_before += 1;
        }
        offset + crlf_before
    };
    let mut parts = String::new();
    let mut ends_with_cr = false;
    let mut push = |parts: &mut String, part: &str| {
        if part.is_empty() {
            return;
        }
        if ends_with_cr && part.starts_with('\n') {
            parts.push('\n');
        }
        parts.push_str(part);
        ends_with_cr = part.ends_with('\r');
    };
    let mut position = 0usize;
    for r in replacements {
        let start = to_original(r.match_index);
        push(&mut parts, &original[position..start]);
        let ending = line_ending_at(original, start);
        let text = if ending == "\n" {
            r.new_text.clone()
        } else {
            r.new_text.replace('\n', ending)
        };
        push(&mut parts, &text);
        position = to_original(r.match_index + r.match_length);
    }
    push(&mut parts, &original[position..]);
    parts
}

/// Normalize text for fuzzy matching: NFKC, trailing whitespace per line, smart quotes,
/// Unicode dashes and special spaces.
pub fn normalize_for_fuzzy_match(text: &str) -> String {
    let nfkc: String = text.nfkc().collect();
    let joined = nfkc
        .split('\n')
        .map(|l| l.trim_end())
        .collect::<Vec<_>>()
        .join("\n");
    joined.chars().map(fuzzy_char).collect()
}

fn fuzzy_char(c: char) -> char {
    match c {
        '\u{2018}' | '\u{2019}' | '\u{201A}' | '\u{201B}' => '\'',
        '\u{201C}' | '\u{201D}' | '\u{201E}' | '\u{201F}' => '"',
        '\u{2010}'..='\u{2015}' | '\u{2212}' => '-',
        '\u{00A0}' | '\u{2002}'..='\u{200A}' | '\u{202F}' | '\u{205F}' | '\u{3000}' => ' ',
        c => c,
    }
}

#[derive(Debug, Clone, Copy)]
struct LineSpan {
    start: usize,
    end: usize,
}

fn line_spans(content: &str) -> Vec<LineSpan> {
    let mut spans = vec![];
    let mut offset = 0;
    for line in content.split_inclusive('\n') {
        spans.push(LineSpan {
            start: offset,
            end: offset + line.len(),
        });
        offset += line.len();
    }
    spans
}

fn replacement_line_range(
    lines: &[LineSpan],
    r: &TextReplacement,
) -> anyhow::Result<(usize, usize)> {
    let rs = r.match_index;
    let re = r.match_index + r.match_length;
    let start_line = lines
        .iter()
        .position(|l| rs >= l.start && rs < l.end)
        .ok_or_else(|| anyhow::anyhow!("Replacement range is outside the base content."))?;
    let mut end_line = start_line;
    while end_line < lines.len() && lines[end_line].end < re {
        end_line += 1;
    }
    if end_line >= lines.len() {
        anyhow::bail!("Replacement range is outside the base content.");
    }
    Ok((start_line, end_line + 1))
}

fn apply_replacements(content: &str, replacements: &[TextReplacement], offset: usize) -> String {
    let mut result = content.to_string();
    for r in replacements.iter().rev() {
        let i = r.match_index - offset;
        result.replace_range(i..i + r.match_length, &r.new_text);
    }
    result
}

/// 将规范化后的字节边界映射回原行。若一个字符被 NFKC 展开，不能只替换其一部分。
fn original_boundary(
    raw: &str,
    normalized: &str,
    offset: usize,
    start: bool,
) -> anyhow::Result<usize> {
    if raw == normalized {
        return Ok(offset);
    }
    if offset == normalized.len() && normalized.ends_with('\n') {
        return Ok(raw.len());
    }
    let text = raw.trim_end();
    let mut cursor = 0;
    for (i, c) in text.char_indices() {
        if cursor == offset {
            return Ok(i);
        }
        for ch in std::iter::once(c).nfkc().map(fuzzy_char) {
            anyhow::ensure!(
                normalized[cursor..].starts_with(ch),
                "无法唯一映射组合字符，请使用精确文本"
            );
            cursor += ch.len_utf8();
        }
        anyhow::ensure!(
            cursor <= offset,
            "匹配边界位于规范化字符内部，请使用精确文本"
        );
    }
    anyhow::ensure!(cursor == offset, "无法唯一映射模糊匹配范围，请使用精确文本");
    Ok(if start {
        raw.strip_suffix('\n').unwrap_or(raw).len()
    } else {
        text.len()
    })
}

fn map_fuzzy_replacements(
    original: &str,
    base: &str,
    replacements: &[TextReplacement],
) -> anyhow::Result<Vec<TextReplacement>> {
    let ol = line_spans(original);
    let bl = line_spans(base);
    if ol.len() != bl.len() {
        anyhow::bail!(
            "Cannot preserve unchanged lines because the base content has a different line count."
        );
    }
    let boundary = |line: usize, offset: usize, start: bool| -> anyhow::Result<usize> {
        let (raw, norm) = (ol[line], bl[line]);
        Ok(raw.start
            + original_boundary(
                &original[raw.start..raw.end],
                &base[norm.start..norm.end],
                offset - norm.start,
                start,
            )?)
    };
    replacements
        .iter()
        .map(|r| {
            anyhow::ensure!(r.match_length > 0, "模糊匹配不能为空，请使用精确文本");
            let (s, e) = replacement_line_range(&bl, r)?;
            let from = boundary(s, r.match_index, true)?;
            let to = boundary(e - 1, r.match_index + r.match_length, false)?;
            anyhow::ensure!(to > from, "无法唯一映射模糊匹配范围，请使用精确文本");
            Ok(TextReplacement {
                match_index: from,
                match_length: to - from,
                new_text: r.new_text.clone(),
            })
        })
        .collect()
}

#[derive(Debug, Clone, PartialEq)]
pub struct FuzzyMatchResult {
    pub found: bool,
    pub index: usize,
    pub match_length: usize,
    pub used_fuzzy_match: bool,
    pub content_for_replacement: String,
}

/// Exact match first, then fuzzy match in normalized space.
pub fn fuzzy_find_text(content: &str, old_text: &str) -> FuzzyMatchResult {
    if let Some(i) = content.find(old_text) {
        return FuzzyMatchResult {
            found: true,
            index: i,
            match_length: old_text.len(),
            used_fuzzy_match: false,
            content_for_replacement: content.into(),
        };
    }
    let fc = normalize_for_fuzzy_match(content);
    let fo = normalize_for_fuzzy_match(old_text);
    match fc.find(&fo) {
        None => FuzzyMatchResult {
            found: false,
            index: 0,
            match_length: 0,
            used_fuzzy_match: false,
            content_for_replacement: content.into(),
        },
        Some(i) => FuzzyMatchResult {
            found: true,
            index: i,
            match_length: fo.len(),
            used_fuzzy_match: true,
            content_for_replacement: fc,
        },
    }
}

/// Apply one or more replacements to LF-normalized content; all edits match the original.
pub fn apply_edits_to_normalized_content(
    normalized: &str,
    edits: &[Edit],
    path: &str,
) -> anyhow::Result<AppliedEditsResult> {
    let n = edits.len();
    let edits: Vec<Edit> = edits
        .iter()
        .map(|e| Edit {
            old_text: normalize_to_lf(&e.old_text),
            new_text: normalize_to_lf(&e.new_text),
        })
        .collect();
    for (i, e) in edits.iter().enumerate() {
        if e.old_text.is_empty() {
            if n == 1 {
                anyhow::bail!("oldText must not be empty in {path}.");
            }
            anyhow::bail!("edits[{i}].oldText must not be empty in {path}.");
        }
    }
    let fuzzy = std::cell::LazyCell::new(|| normalize_for_fuzzy_match(normalized));
    let used_fuzzy = edits.iter().any(|e| {
        !normalized.contains(&e.old_text) && fuzzy.contains(&normalize_for_fuzzy_match(&e.old_text))
    });
    let base = if used_fuzzy {
        fuzzy.as_str()
    } else {
        normalized
    };

    let mut matched: Vec<(usize, TextReplacement)> = vec![];
    for (i, e) in edits.iter().enumerate() {
        let needle = normalize_for_fuzzy_match(&e.old_text);
        let Some((index, len)) = base
            .find(&e.old_text)
            .map(|i| (i, e.old_text.len()))
            .or_else(|| fuzzy.find(&needle).map(|i| (i, needle.len())))
        else {
            if n == 1 {
                anyhow::bail!("Could not find the exact text in {path}. The old text must match exactly including all whitespace and newlines.");
            }
            anyhow::bail!("Could not find edits[{i}] in {path}. The oldText must match exactly including all whitespace and newlines.");
        };
        let occ = if needle.is_empty() {
            0
        } else {
            fuzzy.matches(&needle).count()
        };
        if occ > 1 {
            if n == 1 {
                anyhow::bail!("Found {occ} occurrences of the text in {path}. The text must be unique. Please provide more context to make it unique.");
            }
            anyhow::bail!("Found {occ} occurrences of edits[{i}] in {path}. Each oldText must be unique. Please provide more context to make it unique.");
        }
        matched.push((
            i,
            TextReplacement {
                match_index: index,
                match_length: len,
                new_text: e.new_text.clone(),
            },
        ));
    }
    matched.sort_by_key(|(_, r)| r.match_index);
    for w in matched.windows(2) {
        let (pi, p) = &w[0];
        let (ci, c) = &w[1];
        if p.match_index + p.match_length > c.match_index {
            anyhow::bail!("edits[{pi}] and edits[{ci}] overlap in {path}. Merge them into one edit or target disjoint regions.");
        }
    }
    let reps: Vec<TextReplacement> = matched.into_iter().map(|(_, r)| r).collect();
    let replacements = if used_fuzzy {
        map_fuzzy_replacements(normalized, base, &reps)?
    } else {
        reps
    };
    let new_content = apply_replacements(normalized, &replacements, 0);
    if new_content == normalized {
        if n == 1 {
            anyhow::bail!("No changes made to {path}. The replacement produced identical content. This might indicate an issue with special characters or the text not existing as expected.");
        }
        anyhow::bail!("No changes made to {path}. The replacements produced identical content.");
    }
    Ok(AppliedEditsResult {
        base_content: normalized.to_string(),
        new_content,
        replacements,
    })
}

fn count_lines(text: &str) -> usize {
    text.matches('\n').count() + 1
}

enum Part {
    Equal(Vec<String>),
    Removed(Vec<String>),
    Added(Vec<String>),
}

/// Line diff parts in jsdiff's order (removed before added).
fn diff_parts(old: &str, new: &str) -> Vec<Part> {
    let diff = TextDiff::from_lines(old, new);
    let ol: Vec<&str> = diff.old_slices().to_vec();
    let nl: Vec<&str> = diff.new_slices().to_vec();
    let strip = |s: &str| s.strip_suffix('\n').unwrap_or(s).to_string();
    let mut parts: Vec<Part> = vec![];
    let push = |parts: &mut Vec<Part>, p: Part| {
        // merge adjacent parts of the same kind
        match (parts.last_mut(), p) {
            (Some(Part::Equal(a)), Part::Equal(b)) => a.extend(b),
            (Some(Part::Removed(a)), Part::Removed(b)) => a.extend(b),
            (Some(Part::Added(a)), Part::Added(b)) => a.extend(b),
            (_, p) => parts.push(p),
        }
    };
    for op in diff.ops() {
        match *op {
            DiffOp::Equal { old_index, len, .. } => push(
                &mut parts,
                Part::Equal(
                    ol[old_index..old_index + len]
                        .iter()
                        .map(|s| strip(s))
                        .collect(),
                ),
            ),
            DiffOp::Delete {
                old_index, old_len, ..
            } => push(
                &mut parts,
                Part::Removed(
                    ol[old_index..old_index + old_len]
                        .iter()
                        .map(|s| strip(s))
                        .collect(),
                ),
            ),
            DiffOp::Insert {
                new_index, new_len, ..
            } => push(
                &mut parts,
                Part::Added(
                    nl[new_index..new_index + new_len]
                        .iter()
                        .map(|s| strip(s))
                        .collect(),
                ),
            ),
            DiffOp::Replace {
                old_index,
                old_len,
                new_index,
                new_len,
            } => {
                push(
                    &mut parts,
                    Part::Removed(
                        ol[old_index..old_index + old_len]
                            .iter()
                            .map(|s| strip(s))
                            .collect(),
                    ),
                );
                push(
                    &mut parts,
                    Part::Added(
                        nl[new_index..new_index + new_len]
                            .iter()
                            .map(|s| strip(s))
                            .collect(),
                    ),
                );
            }
        }
    }
    parts
}

/// Display diff with line numbers (`+12 line`, `-3 line`, ` 4 ctx`, `   ...`).
pub fn generate_diff_string(old: &str, new: &str, context_lines: usize) -> (String, Option<usize>) {
    let width = count_lines(old).max(count_lines(new)).to_string().len();
    let parts = diff_parts(old, new);
    let mut out: Vec<String> = vec![];
    let (mut o, mut nn) = (1usize, 1usize);
    let mut last_change = false;
    let mut first: Option<usize> = None;
    let pad = |n: usize| format!("{n:>width$}");
    let skip = format!(" {} ...", " ".repeat(width));
    for (i, part) in parts.iter().enumerate() {
        match part {
            Part::Added(lines) | Part::Removed(lines) => {
                first.get_or_insert(nn);
                for l in lines {
                    if matches!(part, Part::Added(_)) {
                        out.push(format!("+{} {l}", pad(nn)));
                        nn += 1;
                    } else {
                        out.push(format!("-{} {l}", pad(o)));
                        o += 1;
                    }
                }
                last_change = true;
            }
            Part::Equal(raw) => {
                let next_change = i + 1 < parts.len() && !matches!(parts[i + 1], Part::Equal(_));
                let emit = |out: &mut Vec<String>, l: &str, o: &mut usize, nn: &mut usize| {
                    out.push(format!(" {} {l}", pad(*o)));
                    *o += 1;
                    *nn += 1;
                };
                if last_change && next_change {
                    if raw.len() <= context_lines * 2 {
                        for l in raw {
                            emit(&mut out, l, &mut o, &mut nn);
                        }
                    } else {
                        for l in &raw[..context_lines] {
                            emit(&mut out, l, &mut o, &mut nn);
                        }
                        out.push(skip.clone());
                        let skipped = raw.len() - 2 * context_lines;
                        o += skipped;
                        nn += skipped;
                        for l in &raw[raw.len() - context_lines..] {
                            emit(&mut out, l, &mut o, &mut nn);
                        }
                    }
                } else if last_change {
                    let shown = raw.len().min(context_lines);
                    for l in &raw[..shown] {
                        emit(&mut out, l, &mut o, &mut nn);
                    }
                    if raw.len() > shown {
                        out.push(skip.clone());
                        o += raw.len() - shown;
                        nn += raw.len() - shown;
                    }
                } else if next_change {
                    let skipped = raw.len().saturating_sub(context_lines);
                    if skipped > 0 {
                        out.push(skip.clone());
                        o += skipped;
                        nn += skipped;
                    }
                    for l in &raw[skipped..] {
                        emit(&mut out, l, &mut o, &mut nn);
                    }
                } else {
                    o += raw.len();
                    nn += raw.len();
                }
                last_change = false;
            }
        }
    }
    (out.join("\n"), first)
}

/// Standard unified patch with file headers only (`--- path` / `+++ path`).
pub fn generate_unified_patch(path: &str, old: &str, new: &str, context_lines: usize) -> String {
    let diff = TextDiff::from_lines(old, new);
    let mut s = format!("--- {path}\n+++ {path}\n");
    for hunk in diff
        .unified_diff()
        .context_radius(context_lines)
        .iter_hunks()
    {
        s.push_str(&hunk.to_string());
    }
    s
}

/// Display diff and patch of an edit (the edit tool's details).
pub fn generate_edit_diff(path: &str, base: &str, new: &str) -> EditDiff {
    let (diff, first_changed_line) = generate_diff_string(base, new, 4);
    EditDiff {
        diff,
        patch: generate_unified_patch(path, base, new, 4),
        first_changed_line,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn e(o: &str, n: &str) -> Edit {
        Edit {
            old_text: o.into(),
            new_text: n.into(),
        }
    }

    #[test]
    fn exact_multi_edit_and_errors() {
        let c = "a\nb\nc\nd\n";
        let r = apply_edits_to_normalized_content(c, &[e("b", "B"), e("d", "D")], "f").unwrap();
        assert_eq!(r.new_content, "a\nB\nc\nD\n");
        let err = apply_edits_to_normalized_content(c, &[e("x", "y")], "f")
            .unwrap_err()
            .to_string();
        assert!(err.starts_with("Could not find the exact text in f."));
        let err = apply_edits_to_normalized_content("x x", &[e("x", "y")], "f")
            .unwrap_err()
            .to_string();
        assert!(err.starts_with("Found 2 occurrences"));
        let err = apply_edits_to_normalized_content(c, &[e("a\nb", "1"), e("b\nc", "2")], "f")
            .unwrap_err()
            .to_string();
        assert_eq!(err, "edits[0] and edits[1] overlap in f. Merge them into one edit or target disjoint regions.");
        let err = apply_edits_to_normalized_content(c, &[e("a", "a")], "f")
            .unwrap_err()
            .to_string();
        assert!(err.starts_with("No changes made to f."));
    }

    #[test]
    fn fuzzy_keeps_other_lines() {
        let c = "say \u{201C}hi\u{201D}   \nkeep  \u{2014} me  \n";
        let r = apply_edits_to_normalized_content(c, &[e("say \"hi\"", "say bye")], "f").unwrap();
        assert_eq!(r.new_content, "say bye   \nkeep  \u{2014} me  \n");
    }

    #[test]
    fn fuzzy_preserves_unmatched_punctuation_and_rejects_partial_ligatures() {
        let text = "Ａ — “one”\u{a0}and ‘two’  \n";
        let changed =
            apply_edits_to_normalized_content(text, &[e("\"one\"", "1"), e("'two'", "2")], "f")
                .unwrap();
        assert_eq!(changed.new_content, "Ａ — 1\u{a0}and 2  \n");
        assert!(apply_edits_to_normalized_content("ﬁle", &[e("f", "x")], "f").is_err());
    }

    #[test]
    fn crlf_and_bom_roundtrip() {
        let original = "one\r\ntwo\r\nthree\r\n";
        let norm = normalize_to_lf(original);
        let r = apply_edits_to_normalized_content(&norm, &[e("two", "2\nlines")], "f").unwrap();
        assert_eq!(
            apply_replacements_to_original(original, &r.replacements),
            "one\r\n2\r\nlines\r\nthree\r\n"
        );
        assert_eq!(split_bom("\u{FEFF}x"), ("\u{FEFF}", "x"));
    }

    #[test]
    fn display_diff_format() {
        let (d, first) = generate_diff_string("a\nb\nc\n", "a\nB\nc\n", 4);
        assert_eq!(d, " 1 a\n-2 b\n+2 B\n 3 c");
        assert_eq!(first, Some(2));
        let p = generate_unified_patch("f", "a\nb\n", "a\nc\n", 4);
        assert!(p.starts_with("--- f\n+++ f\n@@ -1,2 +1,2 @@\n a\n-b\n+c\n"));
    }
}
