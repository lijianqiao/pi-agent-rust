//! Word-wise cursor movement. Port of `packages/tui/src/word-navigation.ts`.
//!
//! Positions are byte offsets into the text (always on char boundaries).

use unicode_segmentation::UnicodeSegmentation;

use crate::utils::{is_whitespace_char, PUNCTUATION_REGEX};

/// A word-segmentation segment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WordSegment<'a> {
    pub text: &'a str,
    pub is_word_like: bool,
}

/// Default word segmentation (UAX #29 word boundaries).
pub fn segment_words(text: &str) -> Vec<WordSegment<'_>> {
    text.split_word_bounds()
        .map(|s| WordSegment {
            text: s,
            is_word_like: s.chars().any(|c| c.is_alphanumeric()),
        })
        .collect()
}

pub type Segmenter<'f> = dyn for<'a> Fn(&'a str) -> Vec<WordSegment<'a>> + 'f;

/// Options: custom segmentation and atomic segments (e.g. paste markers).
#[derive(Default)]
pub struct WordNavigationOptions<'f> {
    pub segment: Option<&'f Segmenter<'f>>,
    pub is_atomic: Option<&'f dyn Fn(&str) -> bool>,
}

fn segments<'a>(text: &'a str, opts: &WordNavigationOptions) -> Vec<WordSegment<'a>> {
    match opts.segment {
        Some(f) => f(text),
        None => segment_words(text),
    }
}

/// Position of the previous word start before `cursor`.
pub fn find_word_backward(text: &str, cursor: usize, opts: &WordNavigationOptions) -> usize {
    if cursor == 0 {
        return 0;
    }
    let before = &text[..cursor];
    let mut segs = segments(before, opts);
    let atomic = |s: &str| opts.is_atomic.map(|f| f(s)).unwrap_or(false);
    let mut pos = cursor;
    while let Some(last) = segs.last() {
        if !atomic(last.text) && is_whitespace_char(last.text) {
            pos -= last.text.len();
            segs.pop();
        } else {
            break;
        }
    }
    let Some(last) = segs.last() else { return pos };
    if atomic(last.text) {
        pos -= last.text.len();
    } else if last.is_word_like {
        let seg = last.text;
        match PUNCTUATION_REGEX.find_iter(seg).last() {
            None => pos -= seg.len(),
            Some(m) => pos -= seg.len() - m.end(),
        }
    } else {
        while let Some(last) = segs.last() {
            if !atomic(last.text) && !last.is_word_like && !is_whitespace_char(last.text) {
                pos -= last.text.len();
                segs.pop();
            } else {
                break;
            }
        }
    }
    pos
}

/// Position after the next word end from `cursor`.
pub fn find_word_forward(text: &str, cursor: usize, opts: &WordNavigationOptions) -> usize {
    if cursor >= text.len() {
        return text.len();
    }
    let after = &text[cursor..];
    let segs = segments(after, opts);
    let atomic = |s: &str| opts.is_atomic.map(|f| f(s)).unwrap_or(false);
    let mut pos = cursor;
    let mut it = segs.iter().peekable();
    while let Some(s) = it.peek() {
        if !atomic(s.text) && is_whitespace_char(s.text) {
            pos += s.text.len();
            it.next();
        } else {
            break;
        }
    }
    let Some(s) = it.peek() else { return pos };
    if atomic(s.text) {
        pos += s.text.len();
    } else if s.is_word_like {
        pos += PUNCTUATION_REGEX
            .find(s.text)
            .map(|m| m.start())
            .unwrap_or(s.text.len());
    } else {
        while let Some(s) = it.peek() {
            if !atomic(s.text) && !s.is_word_like && !is_whitespace_char(s.text) {
                pos += s.text.len();
                it.next();
            } else {
                break;
            }
        }
    }
    pos
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn word_moves() {
        let o = WordNavigationOptions::default();
        let t = "hello world  foo.bar --x";
        assert_eq!(find_word_forward(t, 0, &o), 5);
        assert_eq!(find_word_forward(t, 5, &o), 11);
        assert_eq!(find_word_forward(t, 11, &o), 16); // stops at "."
        assert_eq!(find_word_backward(t, 11, &o), 6);
        assert_eq!(find_word_backward(t, t.len(), &o), t.len() - 1);
        assert_eq!(find_word_backward(t, 20, &o), 17); // "bar" after "."
        assert_eq!(find_word_backward(t, 6, &o), 0);
        assert_eq!(find_word_backward(t, 0, &o), 0);
        assert_eq!(find_word_forward(t, t.len(), &o), t.len());
    }
}
