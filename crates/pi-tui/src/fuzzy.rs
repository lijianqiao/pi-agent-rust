//! Fuzzy matching. Port of `packages/tui/src/fuzzy.ts`.
//!
//! Characters must appear in order (not necessarily consecutively); lower scores
//! are better matches.

/// Result of a fuzzy match.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FuzzyMatch {
    pub matches: bool,
    pub score: f64,
}

fn is_boundary(c: char) -> bool {
    c.is_whitespace() || matches!(c, '-' | '_' | '.' | '/' | ':')
}

fn score_positions(text: &[char], positions: &[usize]) -> f64 {
    let mut score = 0.0;
    let mut last: Option<usize> = None;
    let mut consecutive = 0.0;
    for &i in positions {
        if last.is_some() && last == i.checked_sub(1) {
            consecutive += 1.0;
            score -= consecutive * 5.0;
        } else {
            consecutive = 0.0;
            if let Some(l) = last {
                score += (i as f64 - l as f64 - 1.0) * 2.0;
            }
        }
        if i == 0 || is_boundary(text[i - 1]) {
            score -= 10.0;
        }
        score += i as f64 * 0.1;
        last = Some(i);
    }
    score
}

fn find_from(text: &[char], needle: char, from: usize) -> Option<usize> {
    text.iter()
        .skip(from)
        .position(|&c| c == needle)
        .map(|p| p + from)
}

fn find_seq(text: &[char], needle: &[char], from: usize) -> Option<usize> {
    if needle.is_empty() || needle.len() > text.len() {
        return None;
    }
    (from..=text.len() - needle.len()).find(|&s| &text[s..s + needle.len()] == needle)
}

fn match_query(query: &[char], text: &[char]) -> FuzzyMatch {
    if query.is_empty() {
        return FuzzyMatch {
            matches: true,
            score: 0.0,
        };
    }
    if query.len() > text.len() {
        return FuzzyMatch {
            matches: false,
            score: 0.0,
        };
    }
    let mut positions = Vec::with_capacity(query.len());
    let mut next = 0usize;
    for &q in query {
        match find_from(text, q, next) {
            Some(i) => {
                positions.push(i);
                next = i + 1;
            }
            None => {
                return FuzzyMatch {
                    matches: false,
                    score: 0.0,
                }
            }
        }
    }
    let mut score = score_positions(text, &positions);
    let mut start = find_seq(text, query, 0);
    while let Some(s) = start {
        for (k, p) in positions.iter_mut().enumerate() {
            *p = s + k;
        }
        score = score.min(score_positions(text, &positions));
        start = find_seq(text, query, s + 1);
    }
    if query == text {
        score -= 100.0;
    }
    FuzzyMatch {
        matches: true,
        score,
    }
}

fn lower_chars(s: &str) -> Vec<char> {
    s.to_lowercase().chars().collect()
}

/// Fuzzy-match `query` against `text` (case-insensitive). Also tries swapping a
/// letters/digits query (`"abc12"` ↔ `"12abc"`), with a small penalty.
pub fn fuzzy_match(query: &str, text: &str) -> FuzzyMatch {
    let q = lower_chars(query);
    let t = lower_chars(text);
    let primary = match_query(&q, &t);
    if primary.matches {
        return primary;
    }
    let split = q.iter().position(|c| !c.is_ascii_lowercase());
    let swapped: Option<Vec<char>> = match split {
        Some(i) if i > 0 && q[i..].iter().all(|c| c.is_ascii_digit()) => {
            Some(q[i..].iter().chain(q[..i].iter()).copied().collect())
        }
        _ => {
            let split = q.iter().position(|c| !c.is_ascii_digit());
            match split {
                Some(i) if i > 0 && q[i..].iter().all(|c| c.is_ascii_lowercase()) => {
                    Some(q[i..].iter().chain(q[..i].iter()).copied().collect())
                }
                _ => None,
            }
        }
    };
    let Some(swapped) = swapped else {
        return primary;
    };
    let m = match_query(&swapped, &t);
    if !m.matches {
        return primary;
    }
    FuzzyMatch {
        matches: true,
        score: m.score + 5.0,
    }
}

/// Filter and sort items by fuzzy match quality (best first). The query is split
/// into whitespace/slash separated tokens; all must match.
pub fn fuzzy_filter<T: Clone>(items: &[T], query: &str, get_text: impl Fn(&T) -> String) -> Vec<T> {
    fuzzy_filter_with_penalty(items, query, get_text, |_| 0.0)
}

/// [`fuzzy_filter`] with an extra per-item score penalty.
pub fn fuzzy_filter_with_penalty<T: Clone>(
    items: &[T],
    query: &str,
    get_text: impl Fn(&T) -> String,
    get_penalty: impl Fn(&T) -> f64,
) -> Vec<T> {
    if query.trim().is_empty() {
        return items.to_vec();
    }
    let tokens: Vec<&str> = query
        .trim()
        .split(|c: char| c.is_whitespace() || c == '/')
        .filter(|t| !t.is_empty())
        .collect();
    if tokens.is_empty() {
        return items.to_vec();
    }
    let mut results: Vec<(usize, f64)> = Vec::new();
    for (idx, item) in items.iter().enumerate() {
        let text = get_text(item);
        let mut total = 0.0;
        let mut all = true;
        for t in &tokens {
            let m = fuzzy_match(t, &text);
            if m.matches {
                total += m.score;
            } else {
                all = false;
                break;
            }
        }
        if all {
            total += get_penalty(item);
            results.push((idx, total));
        }
    }
    results.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    results.into_iter().map(|(i, _)| items[i].clone()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basic_matching() {
        assert!(fuzzy_match("abc", "aXbXc").matches);
        assert!(!fuzzy_match("abc", "acb").matches);
        assert!(fuzzy_match("", "x").matches);
        assert!(fuzzy_match("ABC", "abc").matches);
        // consecutive and boundary matches score better
        assert!(fuzzy_match("mod", "model").score < fuzzy_match("mod", "my_old_dog").score);
        // swapped alnum
        assert!(fuzzy_match("gpt4", "4gpt").matches);
        assert!(fuzzy_match("exact", "exact").score < fuzzy_match("exact", "exactly").score);
    }

    #[test]
    fn filter_sorts_best_first() {
        let items = vec!["src/main.rs", "README.md", "src/model.rs", "docs/mod.md"];
        let out = fuzzy_filter(&items, "mod", |s| s.to_string());
        assert_eq!(out.len(), 2);
        assert_eq!(out, ["src/model.rs", "docs/mod.md"]);
        assert!(!out.contains(&"README.md"));
        let out = fuzzy_filter(&items, "src main", |s| s.to_string());
        assert_eq!(out, vec!["src/main.rs"]);
        assert_eq!(fuzzy_filter(&items, "  ", |s| s.to_string()).len(), 4);
    }
}
