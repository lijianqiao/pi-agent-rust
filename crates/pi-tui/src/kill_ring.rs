//! Emacs-style kill ring. Port of `packages/tui/src/kill-ring.ts`.

/// Ring buffer of killed text; consecutive kills accumulate into one entry.
#[derive(Debug, Clone, Default)]
pub struct KillRing {
    ring: Vec<String>,
}

impl KillRing {
    pub fn new() -> Self {
        KillRing::default()
    }

    /// Add text. With `accumulate`, merge with the most recent entry (prepending for backward kills).
    pub fn push(&mut self, text: &str, prepend: bool, accumulate: bool) {
        if text.is_empty() {
            return;
        }
        if accumulate {
            if let Some(last) = self.ring.pop() {
                self.ring.push(if prepend {
                    format!("{text}{last}")
                } else {
                    format!("{last}{text}")
                });
                return;
            }
        }
        self.ring.push(text.to_string());
    }

    /// The most recent entry.
    pub fn peek(&self) -> Option<&str> {
        self.ring.last().map(|s| s.as_str())
    }

    /// Move the last entry to the front (for yank-pop).
    pub fn rotate(&mut self) {
        if self.ring.len() > 1 {
            if let Some(last) = self.ring.pop() {
                self.ring.insert(0, last);
            }
        }
    }

    pub fn len(&self) -> usize {
        self.ring.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ring.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accumulate_and_rotate() {
        let mut k = KillRing::new();
        k.push("world", false, false);
        k.push("hello ", true, true);
        assert_eq!(k.peek(), Some("hello world"));
        k.push("x", false, false);
        k.rotate();
        assert_eq!(k.peek(), Some("hello world"));
        assert_eq!(k.len(), 2);
    }
}
