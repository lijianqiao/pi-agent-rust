//! Keyboard input parsing for legacy terminal sequences, xterm `modifyOtherKeys`
//! and the Kitty keyboard protocol.
//!
//! Port of `packages/tui/src/keys.ts`. Input is kept as the raw sequence the
//! terminal sent (one sequence per [`Key`], as split by
//! [`StdinBuffer`](crate::stdin_buffer::StdinBuffer)) and matched against key
//! identifiers such as `"ctrl+c"`, `"shift+enter"` or `"alt+left"`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::LazyLock;

use regex::Regex;

static KITTY_PROTOCOL_ACTIVE: AtomicBool = AtomicBool::new(false);

/// Set the global Kitty keyboard protocol state (done by the terminal after negotiation).
pub fn set_kitty_protocol_active(active: bool) {
    KITTY_PROTOCOL_ACTIVE.store(active, Ordering::SeqCst);
}

/// Whether the Kitty keyboard protocol is active.
pub fn is_kitty_protocol_active() -> bool {
    KITTY_PROTOCOL_ACTIVE.load(Ordering::SeqCst)
}

/// Start of a bracketed paste.
pub const PASTE_START: &str = "\x1b[200~";
/// End of a bracketed paste.
pub const PASTE_END: &str = "\x1b[201~";

const SYMBOL_KEYS: &str = "`-=[]\\;',./!@#$%^&*()_+|~{}:<>?";
const SHIFTED_SYMBOL_KEYS: &str = "~!@#$%^&*()_+|{}:<>?";

const MOD_SHIFT: u32 = 1;
const MOD_ALT: u32 = 2;
const MOD_CTRL: u32 = 4;
const MOD_SUPER: u32 = 8;
const LOCK_MASK: u32 = 64 + 128;

const CP_ESCAPE: i64 = 27;
const CP_TAB: i64 = 9;
const CP_ENTER: i64 = 13;
const CP_SPACE: i64 = 32;
const CP_BACKSPACE: i64 = 127;
const CP_KP_ENTER: i64 = 57414;

const ARROW_UP: i64 = -1;
const ARROW_DOWN: i64 = -2;
const ARROW_RIGHT: i64 = -3;
const ARROW_LEFT: i64 = -4;

const F_DELETE: i64 = -10;
const F_INSERT: i64 = -11;
const F_PAGE_UP: i64 = -12;
const F_PAGE_DOWN: i64 = -13;
const F_HOME: i64 = -14;
const F_END: i64 = -15;
const F_F1: i64 = -21;
const F_F12: i64 = -32;

const KITTY_PUA_START: i64 = 57344;
const KITTY_PUA_END: i64 = 63743;

fn is_symbol_key(c: char) -> bool {
    SYMBOL_KEYS.contains(c)
}

fn cp_char(cp: i64) -> Option<char> {
    if cp < 0 {
        return None;
    }
    char::from_u32(cp as u32)
}

fn is_symbol_cp(cp: i64) -> bool {
    cp_char(cp).map(is_symbol_key).unwrap_or(false)
}

fn normalize_kitty_functional(cp: i64) -> i64 {
    match cp {
        57399..=57408 => cp - 57399 + 48,
        57409 => 46,
        57410 => 47,
        57411 => 42,
        57412 => 45,
        57413 => 43,
        57415 => 61,
        57416 => 44,
        57417 => ARROW_LEFT,
        57418 => ARROW_RIGHT,
        57419 => ARROW_UP,
        57420 => ARROW_DOWN,
        57421 => F_PAGE_UP,
        57422 => F_PAGE_DOWN,
        57423 => F_HOME,
        57424 => F_END,
        57425 => F_INSERT,
        57426 => F_DELETE,
        _ => cp,
    }
}

fn normalize_shifted_letter(cp: i64, modifier: u32) -> i64 {
    let eff = modifier & !LOCK_MASK;
    if eff & MOD_SHIFT != 0 && (65..=90).contains(&cp) {
        cp + 32
    } else {
        cp
    }
}

fn logical_shifted_symbol(cp: Option<i64>, modifier: u32, allowed: &str) -> Option<(i64, u32)> {
    let cp = cp?;
    if modifier & MOD_SHIFT == 0 {
        return None;
    }
    let n = normalize_kitty_functional(cp);
    let c = cp_char(n)?;
    if !allowed.contains(c) {
        return None;
    }
    Some((n, modifier & !MOD_SHIFT))
}

/// Kitty key event type (requires protocol flag 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyEventType {
    Press,
    Repeat,
    Release,
}

#[derive(Debug, Clone, Copy)]
struct ParsedKitty {
    codepoint: i64,
    shifted_key: Option<i64>,
    base_layout_key: Option<i64>,
    modifier: u32,
    #[allow(dead_code)]
    event_type: KeyEventType,
}

fn parse_event_type(s: Option<&str>) -> KeyEventType {
    match s.and_then(|s| s.parse::<u32>().ok()) {
        Some(2) => KeyEventType::Repeat,
        Some(3) => KeyEventType::Release,
        _ => KeyEventType::Press,
    }
}

static CSI_U_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^\x1b\[(\d+)(?::(\d*))?(?::(\d+))?(?:;(\d*))?(?::(\d+))?u$").unwrap()
});
static ARROW_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\x1b\[1;(\d*)(?::(\d+))?([ABCD])$").unwrap());
static FUNC_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\x1b\[(\d+)(?:;(\d*))?(?::(\d+))?~$").unwrap());
static HOME_END_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\x1b\[1;(\d*)(?::(\d+))?([HF])$").unwrap());
static FKEY_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\x1b\[(?:1;(\d*)(?::(\d+))?)?([PQS])$").unwrap());
static MOK_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^\x1b\[27;(\d+);(\d+)~$").unwrap());

fn parse_num(s: Option<regex::Match<'_>>) -> Option<i64> {
    s.and_then(|m| m.as_str().parse::<i64>().ok())
}

// Kitty 的 :event 允许省略默认修饰符 1，但不接受只有分号的空字段。
fn kitty_modifier(c: &regex::Captures<'_>, index: usize) -> Option<i64> {
    match c.get(index) {
        None => Some(1),
        Some(m) if m.as_str().is_empty() => c.get(index + 1).map(|_| 1),
        field => parse_num(field),
    }
}

fn parse_kitty_sequence(data: &str) -> Option<ParsedKitty> {
    if !data.starts_with("\x1b[") {
        return None;
    }
    if let Some(c) = CSI_U_RE.captures(data) {
        let codepoint = parse_num(c.get(1))?;
        let shifted_key = c
            .get(2)
            .filter(|m| !m.as_str().is_empty())
            .and_then(|m| m.as_str().parse().ok());
        let base_layout_key = parse_num(c.get(3));
        let mod_value = kitty_modifier(&c, 4)?;
        let event_type = parse_event_type(c.get(5).map(|m| m.as_str()));
        return Some(ParsedKitty {
            codepoint,
            shifted_key,
            base_layout_key,
            modifier: (mod_value - 1).max(0) as u32,
            event_type,
        });
    }
    if let Some(c) = ARROW_RE.captures(data) {
        let mod_value = kitty_modifier(&c, 1)?;
        let event_type = parse_event_type(c.get(2).map(|m| m.as_str()));
        let codepoint = match c.get(3)?.as_str() {
            "A" => ARROW_UP,
            "B" => ARROW_DOWN,
            "C" => ARROW_RIGHT,
            _ => ARROW_LEFT,
        };
        return Some(ParsedKitty {
            codepoint,
            shifted_key: None,
            base_layout_key: None,
            modifier: (mod_value - 1).max(0) as u32,
            event_type,
        });
    }
    if let Some(c) = FUNC_RE.captures(data) {
        let key_num = parse_num(c.get(1))?;
        let mod_value = kitty_modifier(&c, 2)?;
        let event_type = parse_event_type(c.get(3).map(|m| m.as_str()));
        let codepoint = match key_num {
            2 => Some(F_INSERT),
            3 => Some(F_DELETE),
            5 => Some(F_PAGE_UP),
            6 => Some(F_PAGE_DOWN),
            7 => Some(F_HOME),
            8 => Some(F_END),
            11 => Some(-21),
            12 => Some(-22),
            13 => Some(-23),
            14 => Some(-24),
            15 => Some(-25),
            17 => Some(-26),
            18 => Some(-27),
            19 => Some(-28),
            20 => Some(-29),
            21 => Some(-30),
            23 => Some(-31),
            24 => Some(-32),
            _ => None,
        };
        if let Some(codepoint) = codepoint {
            return Some(ParsedKitty {
                codepoint,
                shifted_key: None,
                base_layout_key: None,
                modifier: (mod_value - 1).max(0) as u32,
                event_type,
            });
        }
    }
    if let Some(c) = HOME_END_RE.captures(data) {
        let mod_value = kitty_modifier(&c, 1)?;
        let event_type = parse_event_type(c.get(2).map(|m| m.as_str()));
        let codepoint = if c.get(3)?.as_str() == "H" {
            F_HOME
        } else {
            F_END
        };
        return Some(ParsedKitty {
            codepoint,
            shifted_key: None,
            base_layout_key: None,
            modifier: (mod_value - 1).max(0) as u32,
            event_type,
        });
    }
    if let Some(c) = FKEY_RE.captures(data) {
        let mod_value = kitty_modifier(&c, 1)?;
        let event_type = parse_event_type(c.get(2).map(|m| m.as_str()));
        let codepoint = match c.get(3)?.as_str() {
            "P" => -21,
            "Q" => -22,
            _ => -24,
        };
        return Some(ParsedKitty {
            codepoint,
            shifted_key: None,
            base_layout_key: None,
            modifier: (mod_value - 1).max(0) as u32,
            event_type,
        });
    }
    None
}

fn matches_kitty(data: &str, expected_cp: i64, expected_mod: u32) -> bool {
    let parsed = match parse_kitty_sequence(data) {
        Some(p) => p,
        None => return false,
    };
    let actual_mod = parsed.modifier & !LOCK_MASK;
    let expected_mod = expected_mod & !LOCK_MASK;
    let normalized = normalize_shifted_letter(
        normalize_kitty_functional(parsed.codepoint),
        parsed.modifier,
    );
    let normalized_expected =
        normalize_shifted_letter(normalize_kitty_functional(expected_cp), expected_mod);
    if actual_mod == expected_mod && normalized == normalized_expected {
        return true;
    }
    if let Some((cp, m)) = logical_shifted_symbol(parsed.shifted_key, actual_mod, SYMBOL_KEYS) {
        if (m & !LOCK_MASK) == expected_mod && cp == normalize_kitty_functional(expected_cp) {
            return true;
        }
    }
    if actual_mod != expected_mod {
        return false;
    }
    if let Some(base) = parsed.base_layout_key {
        if base == expected_cp {
            let cp = normalized;
            let is_latin = (97..=122).contains(&cp);
            if !is_latin && !is_symbol_cp(cp) {
                return true;
            }
        }
    }
    false
}

fn parse_modify_other_keys(data: &str) -> Option<(i64, u32)> {
    let c = MOK_RE.captures(data)?;
    let mod_value = parse_num(c.get(1))?;
    let cp = parse_num(c.get(2))?;
    Some((cp, (mod_value - 1).max(0) as u32))
}

fn matches_modify_other_keys(data: &str, expected_cp: i64, expected_mod: u32) -> bool {
    match parse_modify_other_keys(data) {
        Some((cp, m)) => cp == expected_cp && m == expected_mod,
        None => false,
    }
}

fn matches_printable_mok(data: &str, expected_cp: i64, expected_mod: u32) -> bool {
    let (cp, m) = match parse_modify_other_keys(data) {
        Some(p) => p,
        None => return false,
    };
    if m == expected_mod
        && normalize_shifted_letter(cp, m) == normalize_shifted_letter(expected_cp, expected_mod)
    {
        return true;
    }
    match logical_shifted_symbol(Some(cp), m, SHIFTED_SYMBOL_KEYS) {
        Some((c, mm)) => mm == expected_mod && c == expected_cp,
        None => false,
    }
}

fn is_windows_terminal_session() -> bool {
    std::env::var_os("WT_SESSION").is_some()
        && std::env::var_os("MSYSTEM").is_none()
        && std::env::var_os("CYGWIN").is_none()
        && !std::env::var("TERM").is_ok_and(|term| term.eq_ignore_ascii_case("cygwin"))
        && std::env::var_os("SSH_CONNECTION").is_none()
        && std::env::var_os("SSH_CLIENT").is_none()
        && std::env::var_os("SSH_TTY").is_none()
}

fn matches_raw_backspace(data: &str, expected_mod: u32) -> bool {
    if data == "\x7f" {
        return expected_mod == 0;
    }
    if data != "\x08" {
        return false;
    }
    if is_windows_terminal_session() {
        expected_mod == MOD_CTRL
    } else {
        expected_mod == 0
    }
}

fn raw_ctrl_char(key: char) -> Option<char> {
    let c = key.to_ascii_lowercase();
    if c.is_ascii_lowercase() || c == '[' || c == '\\' || c == ']' || c == '_' {
        return char::from_u32((c as u32) & 0x1f);
    }
    if c == '-' {
        return Some('\x1f');
    }
    None
}

fn legacy_seqs(key: &str) -> &'static [&'static str] {
    match key {
        "up" => &["\x1b[A", "\x1bOA"],
        "down" => &["\x1b[B", "\x1bOB"],
        "right" => &["\x1b[C", "\x1bOC"],
        "left" => &["\x1b[D", "\x1bOD"],
        "home" => &["\x1b[H", "\x1bOH", "\x1b[1~", "\x1b[7~"],
        "end" => &["\x1b[F", "\x1bOF", "\x1b[4~", "\x1b[8~"],
        "insert" => &["\x1b[2~"],
        "delete" => &["\x1b[3~"],
        "pageup" => &["\x1b[5~", "\x1b[[5~"],
        "pagedown" => &["\x1b[6~", "\x1b[[6~"],
        "clear" => &["\x1b[E", "\x1bOE"],
        "f1" => &["\x1bOP", "\x1b[11~", "\x1b[[A"],
        "f2" => &["\x1bOQ", "\x1b[12~", "\x1b[[B"],
        "f3" => &["\x1bOR", "\x1b[13~", "\x1b[[C"],
        "f4" => &["\x1bOS", "\x1b[14~", "\x1b[[D"],
        "f5" => &["\x1b[15~", "\x1b[[E"],
        "f6" => &["\x1b[17~"],
        "f7" => &["\x1b[18~"],
        "f8" => &["\x1b[19~"],
        "f9" => &["\x1b[20~"],
        "f10" => &["\x1b[21~"],
        "f11" => &["\x1b[23~"],
        "f12" => &["\x1b[24~"],
        _ => &[],
    }
}

fn legacy_shift_seqs(key: &str) -> &'static [&'static str] {
    match key {
        "up" => &["\x1b[a"],
        "down" => &["\x1b[b"],
        "right" => &["\x1b[c"],
        "left" => &["\x1b[d"],
        "clear" => &["\x1b[e"],
        "insert" => &["\x1b[2$"],
        "delete" => &["\x1b[3$"],
        "pageup" => &["\x1b[5$"],
        "pagedown" => &["\x1b[6$"],
        "home" => &["\x1b[7$"],
        "end" => &["\x1b[8$"],
        _ => &[],
    }
}

fn legacy_ctrl_seqs(key: &str) -> &'static [&'static str] {
    match key {
        "up" => &["\x1bOa"],
        "down" => &["\x1bOb"],
        "right" => &["\x1bOc"],
        "left" => &["\x1bOd"],
        "clear" => &["\x1bOe"],
        "insert" => &["\x1b[2^"],
        "delete" => &["\x1b[3^"],
        "pageup" => &["\x1b[5^"],
        "pagedown" => &["\x1b[6^"],
        "home" => &["\x1b[7^"],
        "end" => &["\x1b[8^"],
        _ => &[],
    }
}

fn matches_legacy_modifier(data: &str, key: &str, modifier: u32) -> bool {
    if modifier == MOD_SHIFT {
        return legacy_shift_seqs(key).contains(&data);
    }
    if modifier == MOD_CTRL {
        return legacy_ctrl_seqs(key).contains(&data);
    }
    false
}

fn legacy_sequence_key_id(data: &str) -> Option<&'static str> {
    Some(match data {
        "\x1bOA" => "up",
        "\x1bOB" => "down",
        "\x1bOC" => "right",
        "\x1bOD" => "left",
        "\x1bOH" => "home",
        "\x1bOF" => "end",
        "\x1b[E" | "\x1bOE" => "clear",
        "\x1bOe" => "ctrl+clear",
        "\x1b[e" => "shift+clear",
        "\x1b[2~" => "insert",
        "\x1b[2$" => "shift+insert",
        "\x1b[2^" => "ctrl+insert",
        "\x1b[3$" => "shift+delete",
        "\x1b[3^" => "ctrl+delete",
        "\x1b[[5~" => "pageUp",
        "\x1b[[6~" => "pageDown",
        "\x1b[a" => "shift+up",
        "\x1b[b" => "shift+down",
        "\x1b[c" => "shift+right",
        "\x1b[d" => "shift+left",
        "\x1bOa" => "ctrl+up",
        "\x1bOb" => "ctrl+down",
        "\x1bOc" => "ctrl+right",
        "\x1bOd" => "ctrl+left",
        "\x1b[5$" => "shift+pageUp",
        "\x1b[6$" => "shift+pageDown",
        "\x1b[7$" => "shift+home",
        "\x1b[8$" => "shift+end",
        "\x1b[5^" => "ctrl+pageUp",
        "\x1b[6^" => "ctrl+pageDown",
        "\x1b[7^" => "ctrl+home",
        "\x1b[8^" => "ctrl+end",
        "\x1bOP" | "\x1b[11~" | "\x1b[[A" => "f1",
        "\x1bOQ" | "\x1b[12~" | "\x1b[[B" => "f2",
        "\x1bOR" | "\x1b[13~" | "\x1b[[C" => "f3",
        "\x1bOS" | "\x1b[14~" | "\x1b[[D" => "f4",
        "\x1b[[E" | "\x1b[15~" => "f5",
        "\x1b[17~" => "f6",
        "\x1b[18~" => "f7",
        "\x1b[19~" => "f8",
        "\x1b[20~" => "f9",
        "\x1b[21~" => "f10",
        "\x1b[23~" => "f11",
        "\x1b[24~" => "f12",
        "\x1bb" => "alt+left",
        "\x1bf" => "alt+right",
        "\x1bp" => "alt+up",
        "\x1bn" => "alt+down",
        _ => return None,
    })
}

struct ParsedKeyId {
    key: String,
    modifier: u32,
}

fn parse_key_id(key_id: &str) -> Option<ParsedKeyId> {
    let mut key = key_id.to_ascii_lowercase();
    let mut modifier = 0u32;
    loop {
        let found = [
            ("shift", MOD_SHIFT),
            ("alt", MOD_ALT),
            ("ctrl", MOD_CTRL),
            ("super", MOD_SUPER),
        ]
        .iter()
        .find(|(name, _)| key.starts_with(&format!("{name}+")))
        .copied();
        match found {
            Some((name, bit)) => {
                if modifier & bit != 0 {
                    return None;
                }
                modifier |= bit;
                key = key[name.len() + 1..].to_string();
            }
            None => break,
        }
    }
    if key.is_empty() || (key.contains('+') && key != "+") {
        return None;
    }
    Some(ParsedKeyId { key, modifier })
}

/// Match raw input `data` against a key identifier such as `"ctrl+c"`, `"shift+enter"`,
/// `"alt+backspace"`, `"pageUp"`, `"f5"` or `"ctrl+shift+p"`.
pub fn matches_key(data: &str, key_id: &str) -> bool {
    let parsed = match parse_key_id(key_id) {
        Some(p) => p,
        None => return false,
    };
    let modifier = parsed.modifier;
    let key = parsed.key.as_str();
    let kitty = is_kitty_protocol_active();

    match key {
        "escape" | "esc" => {
            if modifier != 0 {
                return false;
            }
            return data == "\x1b"
                || matches_kitty(data, CP_ESCAPE, 0)
                || matches_modify_other_keys(data, CP_ESCAPE, 0);
        }
        "space" => {
            if !kitty {
                if modifier == MOD_CTRL && data == "\x00" {
                    return true;
                }
                if modifier == MOD_ALT && data == "\x1b " {
                    return true;
                }
            }
            if modifier == 0 {
                return data == " "
                    || matches_kitty(data, CP_SPACE, 0)
                    || matches_modify_other_keys(data, CP_SPACE, 0);
            }
            return matches_kitty(data, CP_SPACE, modifier)
                || matches_modify_other_keys(data, CP_SPACE, modifier);
        }
        "tab" => {
            if modifier == MOD_SHIFT {
                return data == "\x1b[Z"
                    || matches_kitty(data, CP_TAB, MOD_SHIFT)
                    || matches_modify_other_keys(data, CP_TAB, MOD_SHIFT);
            }
            if modifier == 0 {
                return data == "\t" || matches_kitty(data, CP_TAB, 0);
            }
            return matches_kitty(data, CP_TAB, modifier)
                || matches_modify_other_keys(data, CP_TAB, modifier);
        }
        "enter" | "return" => {
            if modifier == MOD_SHIFT {
                if matches_kitty(data, CP_ENTER, MOD_SHIFT)
                    || matches_kitty(data, CP_KP_ENTER, MOD_SHIFT)
                {
                    return true;
                }
                if matches_modify_other_keys(data, CP_ENTER, MOD_SHIFT) {
                    return true;
                }
                if kitty {
                    return data == "\x1b\r" || data == "\n";
                }
                return false;
            }
            if modifier == MOD_ALT {
                if matches_kitty(data, CP_ENTER, MOD_ALT)
                    || matches_kitty(data, CP_KP_ENTER, MOD_ALT)
                {
                    return true;
                }
                if matches_modify_other_keys(data, CP_ENTER, MOD_ALT) {
                    return true;
                }
                if !kitty {
                    return data == "\x1b\r";
                }
                return false;
            }
            if modifier == 0 {
                return data == "\r"
                    || (!kitty && data == "\n")
                    || data == "\x1bOM"
                    || matches_kitty(data, CP_ENTER, 0)
                    || matches_kitty(data, CP_KP_ENTER, 0);
            }
            return matches_kitty(data, CP_ENTER, modifier)
                || matches_kitty(data, CP_KP_ENTER, modifier)
                || matches_modify_other_keys(data, CP_ENTER, modifier);
        }
        "backspace" => {
            if modifier == MOD_ALT {
                if data == "\x1b\x7f" || data == "\x1b\x08" {
                    return true;
                }
                return matches_kitty(data, CP_BACKSPACE, MOD_ALT)
                    || matches_modify_other_keys(data, CP_BACKSPACE, MOD_ALT);
            }
            if modifier == MOD_CTRL {
                if matches_raw_backspace(data, MOD_CTRL) {
                    return true;
                }
                return matches_kitty(data, CP_BACKSPACE, MOD_CTRL)
                    || matches_modify_other_keys(data, CP_BACKSPACE, MOD_CTRL);
            }
            if modifier == 0 {
                return matches_raw_backspace(data, 0)
                    || matches_kitty(data, CP_BACKSPACE, 0)
                    || matches_modify_other_keys(data, CP_BACKSPACE, 0);
            }
            return matches_kitty(data, CP_BACKSPACE, modifier)
                || matches_modify_other_keys(data, CP_BACKSPACE, modifier);
        }
        "insert" | "delete" | "home" | "end" | "pageup" | "pagedown" => {
            let cp = match key {
                "insert" => F_INSERT,
                "delete" => F_DELETE,
                "home" => F_HOME,
                "end" => F_END,
                "pageup" => F_PAGE_UP,
                _ => F_PAGE_DOWN,
            };
            if modifier == 0 {
                return legacy_seqs(key).contains(&data) || matches_kitty(data, cp, 0);
            }
            if matches_legacy_modifier(data, key, modifier) {
                return true;
            }
            return matches_kitty(data, cp, modifier);
        }
        "clear" => {
            if modifier == 0 {
                return legacy_seqs(key).contains(&data);
            }
            return matches_legacy_modifier(data, key, modifier);
        }
        "up" | "down" => {
            let (cp, alt_seq) = if key == "up" {
                (ARROW_UP, "\x1bp")
            } else {
                (ARROW_DOWN, "\x1bn")
            };
            if modifier == MOD_ALT {
                return data == alt_seq || matches_kitty(data, cp, MOD_ALT);
            }
            if modifier == 0 {
                return legacy_seqs(key).contains(&data) || matches_kitty(data, cp, 0);
            }
            if matches_legacy_modifier(data, key, modifier) {
                return true;
            }
            return matches_kitty(data, cp, modifier);
        }
        "left" | "right" => {
            let left = key == "left";
            let cp = if left { ARROW_LEFT } else { ARROW_RIGHT };
            if modifier == MOD_ALT {
                let (csi, upper, lower) = if left {
                    ("\x1b[1;3D", "\x1bB", "\x1bb")
                } else {
                    ("\x1b[1;3C", "\x1bF", "\x1bf")
                };
                return data == csi
                    || (!kitty && data == upper)
                    || data == lower
                    || matches_kitty(data, cp, MOD_ALT);
            }
            if modifier == MOD_CTRL {
                let csi = if left { "\x1b[1;5D" } else { "\x1b[1;5C" };
                return data == csi
                    || matches_legacy_modifier(data, key, MOD_CTRL)
                    || matches_kitty(data, cp, MOD_CTRL);
            }
            if modifier == 0 {
                return legacy_seqs(key).contains(&data) || matches_kitty(data, cp, 0);
            }
            if matches_legacy_modifier(data, key, modifier) {
                return true;
            }
            return matches_kitty(data, cp, modifier);
        }
        "f1" | "f2" | "f3" | "f4" | "f5" | "f6" | "f7" | "f8" | "f9" | "f10" | "f11" | "f12" => {
            let n: i64 = key[1..].parse().unwrap_or(1);
            if modifier == 0 && legacy_seqs(key).contains(&data) {
                return true;
            }
            return matches_kitty(data, F_F1 - (n - 1), modifier);
        }
        _ => {}
    }

    let mut chars = key.chars();
    let (c, rest) = (chars.next(), chars.next());
    let c = match (c, rest) {
        (Some(c), None) => c,
        _ => return false,
    };
    let is_letter = c.is_ascii_lowercase();
    let is_digit = c.is_ascii_digit();
    if !(is_letter || is_digit || is_symbol_key(c)) {
        return false;
    }
    let cp = c as i64;
    let raw_ctrl = raw_ctrl_char(c);

    if modifier == MOD_CTRL + MOD_ALT && !kitty {
        if let Some(rc) = raw_ctrl {
            if data == format!("\x1b{rc}") {
                return true;
            }
        }
    }
    if modifier == MOD_ALT && !kitty && data == format!("\x1b{c}") {
        return true;
    }
    if modifier == MOD_CTRL {
        if let Some(rc) = raw_ctrl {
            let mut buf = [0u8; 4];
            if data == rc.encode_utf8(&mut buf) {
                return true;
            }
        }
        return matches_kitty(data, cp, MOD_CTRL) || matches_printable_mok(data, cp, MOD_CTRL);
    }
    if modifier == MOD_SHIFT + MOD_CTRL {
        return matches_kitty(data, cp, MOD_SHIFT + MOD_CTRL)
            || matches_printable_mok(data, cp, MOD_SHIFT + MOD_CTRL);
    }
    if modifier == MOD_SHIFT {
        if is_letter && data.len() == 1 && data.starts_with(c.to_ascii_uppercase()) {
            return true;
        }
        return matches_kitty(data, cp, MOD_SHIFT) || matches_printable_mok(data, cp, MOD_SHIFT);
    }
    if modifier != 0 {
        return matches_kitty(data, cp, modifier) || matches_printable_mok(data, cp, modifier);
    }
    let mut buf = [0u8; 4];
    data == c.encode_utf8(&mut buf)
        || matches_kitty(data, cp, 0)
        || matches_printable_mok(data, cp, 0)
}

fn format_key_name_with_modifiers(name: &str, modifier: u32) -> Option<String> {
    let eff = modifier & !LOCK_MASK;
    let supported = MOD_SHIFT | MOD_CTRL | MOD_ALT | MOD_SUPER;
    if eff & !supported != 0 {
        return None;
    }
    let mut mods: Vec<&str> = Vec::new();
    if eff & MOD_SHIFT != 0 {
        mods.push("shift");
    }
    if eff & MOD_CTRL != 0 {
        mods.push("ctrl");
    }
    if eff & MOD_ALT != 0 {
        mods.push("alt");
    }
    if eff & MOD_SUPER != 0 {
        mods.push("super");
    }
    if mods.is_empty() {
        Some(name.to_string())
    } else {
        Some(format!("{}+{}", mods.join("+"), name))
    }
}

fn format_parsed_key(
    codepoint: i64,
    modifier: u32,
    base_layout_key: Option<i64>,
) -> Option<String> {
    let normalized = normalize_kitty_functional(codepoint);
    let identity = normalize_shifted_letter(normalized, modifier);
    let is_latin = (97..=122).contains(&identity);
    let is_digit = (48..=57).contains(&identity);
    let effective = if is_latin || is_digit || is_symbol_cp(identity) {
        identity
    } else {
        base_layout_key.unwrap_or(identity)
    };
    let name: String = match effective {
        CP_ESCAPE => "escape".into(),
        CP_TAB => "tab".into(),
        CP_ENTER | CP_KP_ENTER => "enter".into(),
        CP_SPACE => "space".into(),
        CP_BACKSPACE => "backspace".into(),
        F_DELETE => "delete".into(),
        F_INSERT => "insert".into(),
        F_HOME => "home".into(),
        F_END => "end".into(),
        F_PAGE_UP => "pageUp".into(),
        F_PAGE_DOWN => "pageDown".into(),
        e if (F_F12..=F_F1).contains(&e) => format!("f{}", F_F1 - e + 1),
        ARROW_UP => "up".into(),
        ARROW_DOWN => "down".into(),
        ARROW_LEFT => "left".into(),
        ARROW_RIGHT => "right".into(),
        e if (48..=57).contains(&e) || (97..=122).contains(&e) || is_symbol_cp(e) => {
            cp_char(e)?.to_string()
        }
        _ => return None,
    };
    format_key_name_with_modifiers(&name, modifier)
}

/// Parse raw input into a key identifier (e.g. `"ctrl+c"`, `"shift+enter"`, `"a"`).
pub fn parse_key(data: &str) -> Option<String> {
    if let Some(k) = parse_kitty_sequence(data) {
        let logical = logical_shifted_symbol(k.shifted_key, k.modifier, SYMBOL_KEYS);
        let (cp, m) = logical.unwrap_or((k.codepoint, k.modifier));
        return format_parsed_key(cp, m, k.base_layout_key);
    }
    if let Some((cp, m)) = parse_modify_other_keys(data) {
        let logical = logical_shifted_symbol(Some(cp), m, SHIFTED_SYMBOL_KEYS);
        let (cp, m) = logical.unwrap_or((cp, m));
        return format_parsed_key(cp, m, None);
    }
    let kitty = is_kitty_protocol_active();
    if kitty && (data == "\x1b\r" || data == "\n") {
        return Some("shift+enter".into());
    }
    if let Some(id) = legacy_sequence_key_id(data) {
        return Some(id.into());
    }
    let simple = match data {
        "\x1b" => Some("escape"),
        "\x1c" => Some("ctrl+\\"),
        "\x1d" => Some("ctrl+]"),
        "\x1f" => Some("ctrl+-"),
        "\x1b\x1b" => Some("ctrl+alt+["),
        "\x1b\x1c" => Some("ctrl+alt+\\"),
        "\x1b\x1d" => Some("ctrl+alt+]"),
        "\x1b\x1f" => Some("ctrl+alt+-"),
        "\t" => Some("tab"),
        "\r" | "\x1bOM" => Some("enter"),
        "\x00" => Some("ctrl+space"),
        " " => Some("space"),
        "\x7f" => Some("backspace"),
        "\x1b[Z" => Some("shift+tab"),
        "\x1b\x7f" | "\x1b\x08" => Some("alt+backspace"),
        _ => None,
    };
    if let Some(s) = simple {
        return Some(s.into());
    }
    if data == "\n" && !kitty {
        return Some("enter".into());
    }
    if data == "\x08" {
        return Some(
            if is_windows_terminal_session() {
                "ctrl+backspace"
            } else {
                "backspace"
            }
            .into(),
        );
    }
    if !kitty {
        match data {
            "\x1b\r" => return Some("alt+enter".into()),
            "\x1b " => return Some("alt+space".into()),
            "\x1bB" => return Some("alt+left".into()),
            "\x1bF" => return Some("alt+right".into()),
            _ => {}
        }
        let bytes = data.as_bytes();
        if bytes.len() == 2 && bytes[0] == 0x1b {
            let code = bytes[1];
            if (1..=26).contains(&code) {
                return Some(format!("ctrl+alt+{}", (code + 96) as char));
            }
            let c = code as char;
            if c.is_ascii_lowercase() || c.is_ascii_digit() || is_symbol_key(c) {
                return Some(format!("alt+{c}"));
            }
        }
    }
    match data {
        "\x1b[A" => return Some("up".into()),
        "\x1b[B" => return Some("down".into()),
        "\x1b[C" => return Some("right".into()),
        "\x1b[D" => return Some("left".into()),
        "\x1b[H" | "\x1bOH" => return Some("home".into()),
        "\x1b[F" | "\x1bOF" => return Some("end".into()),
        "\x1b[3~" => return Some("delete".into()),
        "\x1b[5~" => return Some("pageUp".into()),
        "\x1b[6~" => return Some("pageDown".into()),
        _ => {}
    }
    let bytes = data.as_bytes();
    if bytes.len() == 1 {
        let code = bytes[0];
        if (1..=26).contains(&code) {
            return Some(format!("ctrl+{}", (code + 96) as char));
        }
        if (32..=126).contains(&code) {
            return Some(data.to_string());
        }
    }
    None
}

fn is_control_cp(cp: i64) -> bool {
    cp < 32 || cp == 0x7f || (0x80..=0x9f).contains(&cp)
}

/// Decode a Kitty CSI-u sequence for a plain or Shift-modified printable key into its character.
pub fn decode_kitty_printable(data: &str) -> Option<String> {
    let c = CSI_U_RE.captures(data)?;
    let codepoint = parse_num(c.get(1))?;
    let shifted = c
        .get(2)
        .filter(|m| !m.as_str().is_empty())
        .and_then(|m| m.as_str().parse::<i64>().ok());
    let mod_value = kitty_modifier(&c, 4)?;
    let modifier = (mod_value - 1).max(0) as u32;
    if modifier & !(MOD_SHIFT | LOCK_MASK) != 0 {
        return None;
    }
    if modifier & (MOD_ALT | MOD_CTRL) != 0 {
        return None;
    }
    let mut effective = codepoint;
    if modifier & MOD_SHIFT != 0 {
        if let Some(s) = shifted {
            effective = s;
        }
    }
    effective = normalize_kitty_functional(effective);
    if is_control_cp(effective) || (KITTY_PUA_START..=KITTY_PUA_END).contains(&effective) {
        return None;
    }
    cp_char(effective).map(|c| c.to_string())
}

fn decode_mok_printable(data: &str) -> Option<String> {
    let (cp, m) = parse_modify_other_keys(data)?;
    let m = m & !LOCK_MASK;
    if m & !MOD_SHIFT != 0 {
        return None;
    }
    if is_control_cp(cp) {
        return None;
    }
    cp_char(cp).map(|c| c.to_string())
}

/// Decode printable text from a Kitty CSI-u or modifyOtherKeys sequence.
pub fn decode_printable_key(data: &str) -> Option<String> {
    decode_kitty_printable(data).or_else(|| decode_mok_printable(data))
}

const RELEASE_MARKERS: [&str; 11] = [
    ":3u", ":3~", ":3A", ":3B", ":3C", ":3D", ":3H", ":3F", ":3P", ":3Q", ":3S",
];
const REPEAT_MARKERS: [&str; 11] = [
    ":2u", ":2~", ":2A", ":2B", ":2C", ":2D", ":2H", ":2F", ":2P", ":2Q", ":2S",
];

/// Whether the input is a Kitty key release event.
pub fn is_key_release(data: &str) -> bool {
    if data.contains(PASTE_START) {
        return false;
    }
    RELEASE_MARKERS.iter().any(|m| data.contains(m))
}

/// Whether the input is a Kitty key repeat event.
pub fn is_key_repeat(data: &str) -> bool {
    if data.contains(PASTE_START) {
        return false;
    }
    REPEAT_MARKERS.iter().any(|m| data.contains(m))
}

/// One input event: the raw sequence the terminal sent for a key, or a bracketed paste
/// (kept wrapped in `\x1b[200~ ... \x1b[201~` like the original implementation).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Key {
    data: String,
}

impl Key {
    /// A key from its raw terminal sequence.
    pub fn new(data: impl Into<String>) -> Key {
        Key { data: data.into() }
    }

    /// A bracketed paste event with the given content.
    pub fn paste(content: &str) -> Key {
        Key {
            data: format!("{PASTE_START}{content}{PASTE_END}"),
        }
    }

    /// The raw sequence.
    pub fn raw(&self) -> &str {
        &self.data
    }

    /// Whether the key matches a key identifier such as `"ctrl+c"`.
    pub fn matches(&self, key_id: &str) -> bool {
        matches_key(&self.data, key_id)
    }

    /// Whether the key matches any of the identifiers.
    pub fn matches_any(&self, key_ids: &[&str]) -> bool {
        key_ids.iter().any(|k| self.matches(k))
    }

    /// The key identifier, if recognized.
    pub fn id(&self) -> Option<String> {
        parse_key(&self.data)
    }

    /// Printable text this key would insert, if any (plain characters, Kitty/modifyOtherKeys printable keys).
    pub fn printable(&self) -> Option<String> {
        if self.is_paste() {
            return None;
        }
        if let Some(p) = decode_printable_key(&self.data) {
            return Some(p);
        }
        if self.data.is_empty() {
            return None;
        }
        let has_control = self.data.chars().any(|c| is_control_cp(c as i64));
        if has_control {
            None
        } else {
            Some(self.data.clone())
        }
    }

    /// Whether this is a bracketed paste.
    pub fn is_paste(&self) -> bool {
        self.data.contains(PASTE_START)
    }

    /// The pasted text, for a paste event.
    pub fn paste_text(&self) -> Option<&str> {
        let start = self.data.find(PASTE_START)? + PASTE_START.len();
        let rest = &self.data[start..];
        let end = rest.find(PASTE_END).unwrap_or(rest.len());
        Some(&rest[..end])
    }

    pub fn is_release(&self) -> bool {
        is_key_release(&self.data)
    }
    pub fn is_repeat(&self) -> bool {
        is_key_repeat(&self.data)
    }
    pub fn is_enter(&self) -> bool {
        self.matches("enter")
    }
    pub fn is_shift_enter(&self) -> bool {
        self.matches("shift+enter")
    }
    pub fn is_alt_enter(&self) -> bool {
        self.matches("alt+enter")
    }
    pub fn is_escape(&self) -> bool {
        self.matches("escape")
    }
    pub fn is_tab(&self) -> bool {
        self.matches("tab")
    }
    pub fn is_backspace(&self) -> bool {
        self.matches("backspace")
    }
    pub fn is_ctrl_c(&self) -> bool {
        self.matches("ctrl+c")
    }
    pub fn is_ctrl_d(&self) -> bool {
        self.matches("ctrl+d")
    }
    pub fn is_up(&self) -> bool {
        self.matches("up")
    }
    pub fn is_down(&self) -> bool {
        self.matches("down")
    }
    pub fn is_left(&self) -> bool {
        self.matches("left")
    }
    pub fn is_right(&self) -> bool {
        self.matches("right")
    }
}

impl From<&str> for Key {
    fn from(s: &str) -> Key {
        Key::new(s)
    }
}

impl From<String> for Key {
    fn from(s: String) -> Key {
        Key::new(s)
    }
}

#[cfg(test)]
pub(crate) static KITTY_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;

    fn lock() -> std::sync::MutexGuard<'static, ()> {
        KITTY_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[test]
    fn arrows_and_legacy() {
        let _g = lock();
        set_kitty_protocol_active(false);
        assert!(matches_key("\x1b[A", "up"));
        assert!(matches_key("\x1bOA", "up"));
        assert!(matches_key("\x1b[D", "left"));
        assert!(matches_key("\x1b[1;5D", "ctrl+left"));
        assert!(matches_key("\x1b[1;3C", "alt+right"));
        assert!(matches_key("\x1bb", "alt+left"));
        assert!(matches_key("\x1b[1;2A", "shift+up"));
        assert!(matches_key("\x1b[H", "home"));
        assert!(matches_key("\x1b[3~", "delete"));
        assert!(matches_key("\x1b[5~", "pageUp"));
        assert!(matches_key("\x1bOP", "f1"));
        assert!(matches_key("\x1b[15~", "f5"));
        assert_eq!(parse_key("\x1b[A").as_deref(), Some("up"));
        assert_eq!(parse_key("\x1b[1;5C").as_deref(), Some("ctrl+right"));
        assert_eq!(parse_key("\x1b[5~").as_deref(), Some("pageUp"));
    }

    #[test]
    fn windows_terminal_backspace_respects_pty_and_ssh() {
        const EXPECT_CTRL: &str = "PI_TEST_WT_BACKSPACE";
        if let Ok(expected) = std::env::var(EXPECT_CTRL) {
            let ctrl = expected == "1";
            assert_eq!(matches_key("\x08", "ctrl+backspace"), ctrl);
            assert_eq!(matches_key("\x08", "backspace"), !ctrl);
            let kb = crate::keybindings::KeybindingsManager::default();
            assert_eq!(kb.matches("\x08", "tui.editor.deleteWordBackward"), ctrl);
            return;
        }
        // 子进程隔离环境变量，避免污染同时运行的按键测试。
        for var in [
            None,
            Some("MSYSTEM"),
            Some("CYGWIN"),
            Some("TERM"),
            Some("SSH_TTY"),
        ] {
            let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
            for key in [
                "MSYSTEM",
                "CYGWIN",
                "TERM",
                "SSH_TTY",
                "SSH_CLIENT",
                "SSH_CONNECTION",
            ] {
                cmd.env_remove(key);
            }
            if let Some(key) = var {
                cmd.env(key, "cygwin");
            }
            let result = cmd
                .args([
                    "--exact",
                    "keys::tests::windows_terminal_backspace_respects_pty_and_ssh",
                ])
                .env("WT_SESSION", "test")
                .env(EXPECT_CTRL, if var.is_none() { "1" } else { "0" })
                .output()
                .unwrap();
            assert!(result.status.success(), "{var:?}: {result:?}");
        }
    }

    #[test]
    fn ctrl_and_alt() {
        let _g = lock();
        set_kitty_protocol_active(false);
        assert!(matches_key("\x03", "ctrl+c"));
        assert!(!matches_key("\x03", "ctrl+d"));
        assert!(matches_key("\x01", "ctrl+a"));
        assert!(matches_key("\x1f", "ctrl+-"));
        assert!(matches_key("\x1d", "ctrl+]"));
        assert!(matches_key("\x1bd", "alt+d"));
        assert!(matches_key("\x1b\x7f", "alt+backspace"));
        assert!(matches_key("\x1b\x1d", "ctrl+alt+]"));
        assert!(matches_key("\x7f", "backspace"));
        assert!(matches_key("\t", "tab"));
        assert!(matches_key("\x1b[Z", "shift+tab"));
        assert!(matches_key("\x1b", "escape"));
        assert!(matches_key("A", "shift+a"));
        assert!(matches_key("a", "a"));
        assert_eq!(parse_key("\x03").as_deref(), Some("ctrl+c"));
        assert_eq!(parse_key("\x1bx").as_deref(), Some("alt+x"));
        assert_eq!(parse_key("\x1b\x01").as_deref(), Some("ctrl+alt+a"));
        assert_eq!(parse_key("q").as_deref(), Some("q"));
    }

    #[test]
    fn enter_variants() {
        let _g = lock();
        set_kitty_protocol_active(false);
        assert!(matches_key("\r", "enter"));
        assert!(matches_key("\n", "enter"));
        assert!(matches_key("\x1b\r", "alt+enter"));
        assert!(!matches_key("\x1b\r", "shift+enter"));
        assert!(matches_key("\x1b[13;2u", "shift+enter"));
        assert!(matches_key("\x1b[27;2;13~", "shift+enter"));
        assert!(matches_key("\x1b[13;3u", "alt+enter"));
        assert_eq!(parse_key("\x1b[13;2u").as_deref(), Some("shift+enter"));
        assert_eq!(parse_key("\x1b\r").as_deref(), Some("alt+enter"));

        set_kitty_protocol_active(true);
        assert!(matches_key("\x1b\r", "shift+enter"));
        assert!(matches_key("\n", "shift+enter"));
        assert!(!matches_key("\n", "enter"));
        assert_eq!(parse_key("\n").as_deref(), Some("shift+enter"));
        set_kitty_protocol_active(false);
    }

    #[test]
    fn kitty_csi_u() {
        let _g = lock();
        set_kitty_protocol_active(true);
        assert!(matches_key("\x1b[99;5u", "ctrl+c"));
        for (seq, key) in [("\x1b[3;:2~", "delete"), ("\x1b[97;:2u", "a")] {
            assert!(matches_key(seq, key), "{key}");
            assert!(is_key_repeat(seq));
        }
        assert!(parse_kitty_sequence("\x1b[97;u").is_none());
        assert!(parse_kitty_sequence("\x1b[3;~").is_none());
        assert!(matches_key("\x1b[97u", "a"));
        assert!(matches_key("\x1b[27u", "escape"));
        assert!(matches_key("\x1b[112;6u", "ctrl+shift+p"));
        assert!(matches_key("\x1b[1;5A", "ctrl+up"));
        for (end, name) in [
            ("A", "up"),
            ("B", "down"),
            ("H", "home"),
            ("F", "end"),
            ("P", "f1"),
        ] {
            let seq = format!("\x1b[1;:2{end}");
            assert!(matches_key(&seq, name), "{name}");
            assert!(is_key_repeat(&seq));
            assert!(parse_kitty_sequence(&format!("\x1b[1;{end}")).is_none());
        }
        assert!(matches_key("\x1b[3;5~", "ctrl+delete"));
        assert!(matches_key("\x1b[99;5:3u", "ctrl+c")); // release still matches
        assert!(is_key_release("\x1b[99;5:3u"));
        assert!(is_key_repeat("\x1b[99;5:2u"));
        assert!(!is_key_release("\x1b[200~90:62:3F\x1b[201~"));
        // Caps lock does not change the identity
        assert!(matches_key("\x1b[99;69u", "ctrl+c"));
        // Logical shifted symbol: "+" reported as shift + "="
        assert!(matches_key("\x1b[61:43;2u", "+"));
        // Cyrillic layout ctrl+c via base layout key
        assert!(matches_key("\x1b[1089::99;5u", "ctrl+c"));
        assert_eq!(parse_key("\x1b[99;5u").as_deref(), Some("ctrl+c"));
        assert_eq!(parse_key("\x1b[57414u").as_deref(), Some("enter"));
        assert_eq!(decode_kitty_printable("\x1b[97u").as_deref(), Some("a"));
        assert_eq!(
            decode_kitty_printable("\x1b[97:65;2u").as_deref(),
            Some("A")
        );
        assert_eq!(decode_kitty_printable("\x1b[97;5u"), None);
        assert_eq!(decode_printable_key("\x1b[27;2;69~").as_deref(), Some("E"));
        set_kitty_protocol_active(false);
    }

    #[test]
    fn key_struct_helpers() {
        let _g = lock();
        set_kitty_protocol_active(false);
        let p = Key::paste("hello\nworld");
        assert!(p.is_paste());
        assert_eq!(p.paste_text(), Some("hello\nworld"));
        assert_eq!(p.printable(), None);
        assert_eq!(Key::new("x").printable().as_deref(), Some("x"));
        assert_eq!(Key::new("你").printable().as_deref(), Some("你"));
        assert_eq!(Key::new("\x03").printable(), None);
        assert!(Key::new("\x03").is_ctrl_c());
        assert!(Key::new("\r").is_enter());
        assert!(Key::new("\x1b[13;2u").is_shift_enter());
    }
}
