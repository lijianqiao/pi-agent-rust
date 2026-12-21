//! Bounded undo stack. Port of `packages/tui/src/undo-stack.ts`.

/// Maximum number of snapshots kept.
pub const UNDO_STACK_LIMIT: usize = 1000;

/// Stack of state snapshots, oldest dropped past [`UNDO_STACK_LIMIT`].
#[derive(Debug, Clone)]
pub struct UndoStack<S: Clone> {
    stack: Vec<S>,
}

impl<S: Clone> Default for UndoStack<S> {
    fn default() -> Self {
        UndoStack { stack: Vec::new() }
    }
}

impl<S: Clone> UndoStack<S> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, state: &S) {
        if self.stack.len() >= UNDO_STACK_LIMIT {
            self.stack.remove(0);
        }
        self.stack.push(state.clone());
    }

    pub fn pop(&mut self) -> Option<S> {
        self.stack.pop()
    }

    pub fn clear(&mut self) {
        self.stack.clear();
    }

    pub fn len(&self) -> usize {
        self.stack.len()
    }

    pub fn is_empty(&self) -> bool {
        self.stack.is_empty()
    }
}
