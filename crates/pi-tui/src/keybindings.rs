//! Action → key bindings registry. Port of `packages/tui/src/keybindings.ts`.
//!
//! Actions are identified by string ids such as `"tui.editor.cursorUp"`; downstream
//! crates add their own definitions by building a [`KeybindingsManager`] from
//! [`tui_keybindings()`] extended with their own entries.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, LazyLock, RwLock};

use crate::keys::matches_key;

/// A keybinding definition: its default keys and a description.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeybindingDefinition {
    pub id: String,
    pub default_keys: Vec<String>,
    pub description: String,
}

impl KeybindingDefinition {
    pub fn new(id: &str, default_keys: &[&str], description: &str) -> Self {
        KeybindingDefinition {
            id: id.to_string(),
            default_keys: default_keys.iter().map(|s| s.to_string()).collect(),
            description: description.to_string(),
        }
    }
}

/// User overrides: keybinding id → keys (`None` means "use the default").
pub type KeybindingsConfig = BTreeMap<String, Option<Vec<String>>>;

/// A key claimed by more than one keybinding in the user config.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeybindingConflict {
    pub key: String,
    pub keybindings: Vec<String>,
}

const DEFAULTS: &[(&str, &[&str], &str)] = &[
    ("tui.editor.cursorUp", &["up"], "Move cursor up"),
    ("tui.editor.cursorDown", &["down"], "Move cursor down"),
    (
        "tui.editor.historyPrevious",
        &[],
        "Select previous prompt history entry",
    ),
    (
        "tui.editor.historyNext",
        &[],
        "Select next prompt history entry",
    ),
    (
        "tui.editor.cursorLeft",
        &["left", "ctrl+b"],
        "Move cursor left",
    ),
    (
        "tui.editor.cursorRight",
        &["right", "ctrl+f"],
        "Move cursor right",
    ),
    (
        "tui.editor.cursorWordLeft",
        &["alt+left", "ctrl+left", "alt+b"],
        "Move cursor word left",
    ),
    (
        "tui.editor.cursorWordRight",
        &["alt+right", "ctrl+right", "alt+f"],
        "Move cursor word right",
    ),
    (
        "tui.editor.cursorLineStart",
        &["home", "ctrl+a"],
        "Move to line start",
    ),
    (
        "tui.editor.cursorLineEnd",
        &["end", "ctrl+e"],
        "Move to line end",
    ),
    (
        "tui.editor.jumpForward",
        &["ctrl+]"],
        "Jump forward to character",
    ),
    (
        "tui.editor.jumpBackward",
        &["ctrl+alt+]"],
        "Jump backward to character",
    ),
    ("tui.editor.pageUp", &["pageUp", "ctrl+pageUp"], "Page up"),
    (
        "tui.editor.pageDown",
        &["pageDown", "ctrl+pageDown"],
        "Page down",
    ),
    (
        "tui.editor.deleteCharBackward",
        &["backspace", "shift+backspace"],
        "Delete character backward",
    ),
    (
        "tui.editor.deleteCharForward",
        &["delete", "shift+delete", "ctrl+d"],
        "Delete character forward",
    ),
    (
        "tui.editor.deleteWordBackward",
        &["ctrl+w", "alt+backspace", "ctrl+backspace"],
        "Delete word backward",
    ),
    (
        "tui.editor.deleteWordForward",
        &["alt+d", "alt+delete"],
        "Delete word forward",
    ),
    (
        "tui.editor.deleteToLineStart",
        &["ctrl+u"],
        "Delete to line start",
    ),
    (
        "tui.editor.deleteToLineEnd",
        &["ctrl+k"],
        "Delete to line end",
    ),
    ("tui.editor.yank", &["ctrl+y"], "Yank"),
    ("tui.editor.yankPop", &["alt+y"], "Yank pop"),
    ("tui.editor.undo", &["ctrl+-"], "Undo"),
    (
        "tui.input.newLine",
        &["shift+enter", "ctrl+j"],
        "Insert newline",
    ),
    ("tui.input.submit", &["enter"], "Submit input"),
    ("tui.input.tab", &["tab"], "Tab / autocomplete"),
    ("tui.input.copy", &["ctrl+c"], "Copy selection"),
    ("tui.select.up", &["up"], "Move selection up"),
    ("tui.select.down", &["down"], "Move selection down"),
    ("tui.select.pageUp", &["pageUp"], "Selection page up"),
    ("tui.select.pageDown", &["pageDown"], "Selection page down"),
    ("tui.select.confirm", &["enter"], "Confirm selection"),
    (
        "tui.select.cancel",
        &["escape", "ctrl+c"],
        "Cancel selection",
    ),
    (
        "tui.altScreen.pageUp",
        &["pageUp"],
        "Scroll viewport up one page",
    ),
    (
        "tui.altScreen.pageDown",
        &["pageDown"],
        "Scroll viewport down one page",
    ),
    (
        "tui.altScreen.halfPageUp",
        &[],
        "Scroll viewport up half a page",
    ),
    (
        "tui.altScreen.halfPageDown",
        &[],
        "Scroll viewport down half a page",
    ),
    ("tui.altScreen.lineUp", &[], "Scroll viewport up one line"),
    (
        "tui.altScreen.lineDown",
        &[],
        "Scroll viewport down one line",
    ),
    (
        "tui.altScreen.previousPrompt",
        &["ctrl+shift+up", "ctrl+up"],
        "Jump to previous semantic prompt",
    ),
    (
        "tui.altScreen.nextPrompt",
        &["ctrl+shift+down", "ctrl+down"],
        "Jump to next semantic prompt",
    ),
    (
        "tui.altScreen.search",
        &["ctrl+shift+f"],
        "Search the primary scroll view",
    ),
    (
        "tui.altScreen.searchNext",
        &["enter", "ctrl+g"],
        "Select the next search match",
    ),
    (
        "tui.altScreen.searchPrevious",
        &["shift+enter", "ctrl+shift+g"],
        "Select the previous search match",
    ),
    (
        "tui.altScreen.searchClose",
        &["escape"],
        "Close transcript search",
    ),
    (
        "tui.altScreen.top",
        &["ctrl+home"],
        "Scroll viewport to top",
    ),
    (
        "tui.altScreen.bottom",
        &["ctrl+end"],
        "Scroll viewport to bottom",
    ),
];

/// The built-in TUI keybinding definitions (same ids and defaults as the TypeScript package).
pub fn tui_keybindings() -> Vec<KeybindingDefinition> {
    DEFAULTS
        .iter()
        .map(|(id, keys, desc)| KeybindingDefinition::new(id, keys, desc))
        .collect()
}

fn normalize_keys(keys: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for k in keys {
        if !out.contains(k) {
            out.push(k.clone());
        }
    }
    out
}

/// Resolves keybinding ids to keys, applying user overrides.
#[derive(Debug, Clone)]
pub struct KeybindingsManager {
    definitions: Vec<KeybindingDefinition>,
    index: HashMap<String, usize>,
    user_bindings: KeybindingsConfig,
    keys_by_id: HashMap<String, Vec<String>>,
    conflicts: Vec<KeybindingConflict>,
}

impl Default for KeybindingsManager {
    fn default() -> Self {
        Self::new(tui_keybindings(), KeybindingsConfig::new())
    }
}

impl KeybindingsManager {
    pub fn new(definitions: Vec<KeybindingDefinition>, user_bindings: KeybindingsConfig) -> Self {
        let mut index = HashMap::new();
        let mut defs: Vec<KeybindingDefinition> = Vec::new();
        for d in definitions {
            if let Some(&i) = index.get(&d.id) {
                defs[i] = d;
            } else {
                index.insert(d.id.clone(), defs.len());
                defs.push(d);
            }
        }
        let mut m = KeybindingsManager {
            definitions: defs,
            index,
            user_bindings,
            keys_by_id: HashMap::new(),
            conflicts: Vec::new(),
        };
        m.rebuild();
        m
    }

    fn rebuild(&mut self) {
        self.keys_by_id.clear();
        self.conflicts.clear();
        let mut claims: Vec<(String, Vec<String>)> = Vec::new();
        for (id, keys) in &self.user_bindings {
            if !self.index.contains_key(id) {
                continue;
            }
            let keys = keys.as_deref().map(normalize_keys).unwrap_or_default();
            for key in keys {
                match claims.iter_mut().find(|(k, _)| *k == key) {
                    Some((_, ids)) => {
                        if !ids.contains(id) {
                            ids.push(id.clone());
                        }
                    }
                    None => claims.push((key, vec![id.clone()])),
                }
            }
        }
        for (key, ids) in claims {
            if ids.len() > 1 {
                self.conflicts.push(KeybindingConflict {
                    key,
                    keybindings: ids,
                });
            }
        }
        for def in &self.definitions {
            let keys = match self.user_bindings.get(&def.id) {
                Some(Some(user)) => normalize_keys(user),
                _ => normalize_keys(&def.default_keys),
            };
            self.keys_by_id.insert(def.id.clone(), keys);
        }
    }

    /// Whether raw input matches any key bound to `keybinding`.
    pub fn matches(&self, data: &str, keybinding: &str) -> bool {
        self.keys_by_id
            .get(keybinding)
            .map(|keys| keys.iter().any(|k| matches_key(data, k)))
            .unwrap_or(false)
    }

    pub fn get_keys(&self, keybinding: &str) -> Vec<String> {
        self.keys_by_id.get(keybinding).cloned().unwrap_or_default()
    }

    pub fn get_definition(&self, keybinding: &str) -> Option<&KeybindingDefinition> {
        self.index.get(keybinding).map(|&i| &self.definitions[i])
    }

    pub fn definitions(&self) -> &[KeybindingDefinition] {
        &self.definitions
    }

    pub fn get_conflicts(&self) -> Vec<KeybindingConflict> {
        self.conflicts.clone()
    }

    pub fn set_user_bindings(&mut self, user_bindings: KeybindingsConfig) {
        self.user_bindings = user_bindings;
        self.rebuild();
    }

    pub fn get_user_bindings(&self) -> KeybindingsConfig {
        self.user_bindings.clone()
    }

    /// Effective keys for every definition, in definition order.
    pub fn get_resolved_bindings(&self) -> Vec<(String, Vec<String>)> {
        self.definitions
            .iter()
            .map(|d| {
                (
                    d.id.clone(),
                    self.keys_by_id.get(&d.id).cloned().unwrap_or_default(),
                )
            })
            .collect()
    }
}

static GLOBAL: LazyLock<RwLock<Arc<KeybindingsManager>>> =
    LazyLock::new(|| RwLock::new(Arc::new(KeybindingsManager::default())));

/// Replace the global keybindings.
pub fn set_keybindings(manager: KeybindingsManager) {
    let mut g = GLOBAL.write().unwrap_or_else(|e| e.into_inner());
    *g = Arc::new(manager);
}

/// The global keybindings (TUI defaults unless replaced).
pub fn get_keybindings() -> Arc<KeybindingsManager> {
    GLOBAL.read().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Selection index after a `tui.select.pageUp` / `tui.select.pageDown` key, or `None`
/// when `data` is not a page key.
pub fn get_select_page_index(
    keybindings: &KeybindingsManager,
    data: &str,
    selected_index: usize,
    item_count: usize,
    page_size: usize,
) -> Option<usize> {
    let max = item_count.saturating_sub(1);
    if keybindings.matches(data, "tui.select.pageUp") {
        Some(selected_index.saturating_sub(page_size).min(max))
    } else if keybindings.matches(data, "tui.select.pageDown") {
        Some((selected_index + page_size).min(max))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_and_overrides() {
        let _g = crate::keys::KITTY_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        crate::keys::set_kitty_protocol_active(false);
        let m = KeybindingsManager::default();
        assert!(m.matches("\x0b", "tui.editor.deleteToLineEnd"));
        assert!(m.matches("\r", "tui.input.submit"));
        assert!(m.matches("\x1b[13;2u", "tui.input.newLine"));
        assert!(!m.matches("\r", "tui.editor.undo"));

        let mut user = KeybindingsConfig::new();
        user.insert("tui.input.submit".into(), Some(vec!["ctrl+s".into()]));
        user.insert("tui.editor.undo".into(), Some(vec!["ctrl+s".into()]));
        let m = KeybindingsManager::new(tui_keybindings(), user);
        assert!(m.matches("\x13", "tui.input.submit"));
        assert!(!m.matches("\r", "tui.input.submit"));
        assert_eq!(m.get_conflicts().len(), 1);
        assert_eq!(get_select_page_index(&m, "\x1b[6~", 3, 10, 5), Some(8));
        assert_eq!(get_select_page_index(&m, "\x1b[5~", 3, 10, 5), Some(0));
        assert_eq!(get_select_page_index(&m, "x", 3, 10, 5), None);
    }
}
