//! Bounded undo stack. Port of `packages/tui/src/undo-stack.ts`.

/// Maximum number of snapshots kept.
pub const UNDO_STACK_LIMIT: usize = 1000;

/// Stack of state snapshots, oldest dropped past [`UNDO_STACK_LIMIT`].
#[derive(Debug, Clone)]
pub struct UndoStack<S: Clone> {
    stack: std::collections::VecDeque<(S, usize)>,
    bytes: usize,
}

impl<S: Clone> Default for UndoStack<S> {
    fn default() -> Self {
        UndoStack {
            stack: Default::default(),
            bytes: 0,
        }
    }
}

impl<S: Clone> UndoStack<S> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, state: &S) {
        self.push_owned(state.clone(), std::mem::size_of::<S>());
    }

    pub(crate) fn push_owned(&mut self, state: S, bytes: usize) {
        const LIMIT: usize = 16 * 1024 * 1024;
        if bytes > LIMIT {
            self.clear();
            return;
        }
        while self.stack.len() >= UNDO_STACK_LIMIT || self.bytes + bytes > LIMIT {
            if let Some((_, n)) = self.stack.pop_front() {
                self.bytes -= n;
            }
        }
        self.stack.push_back((state, bytes));
        self.bytes += bytes;
    }

    pub fn pop(&mut self) -> Option<S> {
        let (state, n) = self.stack.pop_back()?;
        self.bytes -= n;
        Some(state)
    }

    pub fn clear(&mut self) {
        self.stack.clear();
        self.bytes = 0;
    }

    pub fn len(&self) -> usize {
        self.stack.len()
    }

    pub fn is_empty(&self) -> bool {
        self.stack.is_empty()
    }
}

#[test]
fn undo_respects_byte_budget() {
    let mut s = UndoStack::new();
    s.push_owned(1, 10_000_000);
    s.push_owned(2, 10_000_000);
    assert_eq!(s.pop(), Some(2));
    assert!(s.is_empty());
    s.push_owned(3, 17_000_000);
    assert!(s.is_empty());
}
