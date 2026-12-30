//! Sessions as append-only trees in JSONL files (port of `core/session-manager.ts`, format v3).
//!
//! File layout: the first line is a `session` header, every following line one entry. Each
//! entry has an `id` and a `parentId`; the *leaf* points at the current position. Appending
//! adds a child of the leaf and moves the leaf to it. Branching moves the leaf back to an
//! earlier entry, so new entries start a new branch without rewriting history.
//!
//! The context sent to the model is the path from the root to the leaf, with compaction
//! applied: the newest compaction entry stands for everything before its `firstKeptEntryId`.

use crate::config::{get_agent_dir, get_sessions_dir, APP_NAME};
use crate::tools::path_utils::{normalize_path, resolve_path};
use pi_agent::types::{
    AgentMessage, BranchSummaryMessage, CompactionSummaryMessage, CustomMessage,
};
use pi_ai::{Content, MessageContent, SystemMessage, Usage};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::io::{BufRead, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

mod writer;
use writer::{DiskWrite, Writer};

// 一行还需要尾部换行符。边编码边限制长度，转义膨胀也不能突破读取预算。
struct RecordBuffer<W> {
    inner: W,
    remaining: usize,
}
impl<W: Write> Write for RecordBuffer<W> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        if bytes.len() >= self.remaining {
            return Err(std::io::Error::other(
                "会话记录超过 32 MiB，请缩小输入或附件",
            ));
        }
        let written = self.inner.write(bytes)?;
        self.remaining -= written;
        Ok(written)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

fn encode_entry<W: Write>(entry: &SessionEntry, inner: W) -> Result<W, String> {
    let mut buf = RecordBuffer {
        inner,
        remaining: crate::input_limits::INPUT_BYTES,
    };
    serde_json::to_writer(&mut buf, entry).map_err(|e| e.to_string())?;
    Ok(buf.inner)
}

// 用真实记录结构而非输入字符数预检；为新系统消息或压缩切点预留短父 ID。
pub(crate) fn validate_input(
    message: AgentMessage,
    parent: Option<&str>,
) -> Result<AgentMessage, String> {
    let entry = SessionEntry {
        id: "00000000".into(),
        parent_id: Some(parent.filter(|s| s.len() > 8).unwrap_or("00000000").into()),
        timestamp: now_iso(),
        kind: EntryKind::Message { message },
    };
    encode_entry(&entry, std::io::sink())?;
    match entry.kind {
        EntryKind::Message { message } => Ok(message),
        _ => unreachable!(),
    }
}

pub const CURRENT_SESSION_VERSION: u32 = 3;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionHeader {
    #[serde(rename = "type")]
    pub kind: String, // always "session"
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<u32>,
    pub id: String,
    pub timestamp: String,
    #[serde(default)]
    pub cwd: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_session: Option<String>,
}

/// Replacement content of a context edit: a string or blocks.
pub type EditableContent = MessageContent;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ContextReplacement {
    pub content: EditableContent,
}

/// The kind-specific part of an entry (`type` tag plus its fields).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum EntryKind {
    Message {
        message: AgentMessage,
    },
    ThinkingLevelChange {
        #[serde(rename = "thinkingLevel")]
        thinking_level: String,
    },
    ModelChange {
        provider: String,
        #[serde(rename = "modelId")]
        model_id: String,
    },
    Usage {
        kind: String,
        provider: String,
        model: String,
        usage: Usage,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        note: Option<String>,
    },
    Compaction {
        summary: String,
        #[serde(rename = "firstKeptEntryId")]
        first_kept_entry_id: String,
        #[serde(rename = "tokensBefore", default)]
        tokens_before: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        details: Option<Value>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        usage: Option<Usage>,
        #[serde(rename = "fromHook", default, skip_serializing_if = "Option::is_none")]
        from_hook: Option<bool>,
        #[serde(
            rename = "systemMessage",
            default,
            skip_serializing_if = "Option::is_none"
        )]
        system_message: Option<SystemMessage>,
    },
    BranchSummary {
        #[serde(rename = "fromId")]
        from_id: String,
        summary: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        details: Option<Value>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        usage: Option<Usage>,
        #[serde(rename = "fromHook", default, skip_serializing_if = "Option::is_none")]
        from_hook: Option<bool>,
    },
    Custom {
        #[serde(rename = "customType")]
        custom_type: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        data: Option<Value>,
    },
    CustomMessage {
        #[serde(rename = "customType")]
        custom_type: String,
        #[serde(default)]
        content: MessageContent,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        details: Option<Value>,
        #[serde(default)]
        display: bool,
    },
    ContextEdit {
        #[serde(rename = "targetId")]
        target_id: String,
        replacement: Option<ContextReplacement>,
    },
    Label {
        #[serde(rename = "targetId")]
        target_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        label: Option<String>,
    },
    SessionInfo {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionEntry {
    pub id: String,
    pub parent_id: Option<String>,
    pub timestamp: String,
    #[serde(flatten)]
    pub kind: EntryKind,
}

impl SessionEntry {
    pub fn type_name(&self) -> &'static str {
        match &self.kind {
            EntryKind::Message { .. } => "message",
            EntryKind::ThinkingLevelChange { .. } => "thinking_level_change",
            EntryKind::ModelChange { .. } => "model_change",
            EntryKind::Usage { .. } => "usage",
            EntryKind::Compaction { .. } => "compaction",
            EntryKind::BranchSummary { .. } => "branch_summary",
            EntryKind::Custom { .. } => "custom",
            EntryKind::CustomMessage { .. } => "custom_message",
            EntryKind::ContextEdit { .. } => "context_edit",
            EntryKind::Label { .. } => "label",
            EntryKind::SessionInfo { .. } => "session_info",
        }
    }
    pub fn message(&self) -> Option<&AgentMessage> {
        match &self.kind {
            EntryKind::Message { message } => Some(message),
            _ => None,
        }
    }
    fn is_conversation(&self) -> bool {
        matches!(
            self.message(),
            Some(
                AgentMessage::User(_) | AgentMessage::Assistant(_) | AgentMessage::BashExecution(_)
            )
        )
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelRef {
    pub provider: String,
    pub model_id: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SessionContext {
    pub messages: Vec<AgentMessage>,
    pub thinking_level: String,
    pub model: Option<ModelRef>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionTreeNode {
    pub entry: SessionEntry,
    pub children: Vec<SessionTreeNode>,
    pub label: Option<String>,
    pub label_timestamp: Option<String>,
}

impl Drop for SessionTreeNode {
    fn drop(&mut self) {
        let mut pending = std::mem::take(&mut self.children);
        while let Some(mut node) = pending.pop() {
            pending.append(&mut node.children);
        }
    }
}

#[derive(Debug, Clone)]
pub struct SessionInfo {
    pub path: PathBuf,
    pub id: String,
    pub cwd: String,
    pub name: Option<String>,
    pub parent_session_path: Option<String>,
    pub created: String,
    /// Milliseconds since the epoch of the last user/assistant activity.
    pub modified_ms: i64,
    pub message_count: usize,
    pub first_message: String,
    pub all_messages_text: String,
}

#[derive(Debug, Clone, Default)]
pub struct NewSessionOptions {
    pub id: Option<String>,
    pub parent_session: Option<String>,
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

pub fn now_iso() -> String {
    chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true)
}

fn iso_to_ms(s: &str) -> Option<i64> {
    chrono::DateTime::parse_from_rfc3339(s)
        .ok()
        .map(|d| d.timestamp_millis())
}

fn create_session_id() -> String {
    uuid::Uuid::now_v7().to_string()
}

pub fn assert_valid_session_id(id: &str) -> Result<(), String> {
    let re = regex::Regex::new(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$").unwrap();
    if re.is_match(id) {
        Ok(())
    } else {
        Err("Session id must be non-empty, contain only alphanumeric characters, '-', '_', and '.', and start and end with an alphanumeric character".into())
    }
}

/// Short unique id: 8 hex chars, collision-checked.
fn generate_id(taken: &dyn Fn(&str) -> bool) -> String {
    for _ in 0..100 {
        let id = uuid::Uuid::new_v4().to_string()[..8].to_string();
        if !taken(&id) {
            return id;
        }
    }
    uuid::Uuid::new_v4().to_string()
}

fn file_timestamp(ts: &str) -> String {
    ts.replace([':', '.'], "-")
}

/// v1 → v2 (tree ids) and v2 → v3 (`hookMessage` → `custom`), on raw JSON lines.
/// Returns true when anything changed.
pub fn migrate_session_entries(entries: &mut [Value]) -> Result<bool, String> {
    // 在首次修改之前验证整个输入，避免遗留一半已迁移的数组。
    for (index, row) in entries.iter_mut().enumerate() {
        if row.as_object_mut().is_none() {
            return Err(format!("会话第 {} 行必须是 JSON 对象", index + 1));
        }
    }
    let version = entries
        .iter()
        .find(|e| e["type"] == "session")
        .and_then(|h| h.get("version").and_then(Value::as_u64))
        .unwrap_or(1);
    if version >= CURRENT_SESSION_VERSION as u64 {
        return Ok(false);
    }
    if version < 2 {
        let mut ids: HashSet<String> = HashSet::new();
        let mut prev: Option<String> = None;
        let mut new_ids: Vec<Option<String>> = vec![None; entries.len()];
        for (i, e) in entries.iter_mut().enumerate() {
            if e["type"] == "session" {
                e["version"] = 2.into();
                continue;
            }
            let id = generate_id(&|c| ids.contains(c));
            ids.insert(id.clone());
            e["id"] = id.clone().into();
            e["parentId"] = prev.clone().map(Value::from).unwrap_or(Value::Null);
            prev = Some(id.clone());
            new_ids[i] = Some(id);
        }
        for e in entries.iter_mut() {
            if e["type"] == "compaction" {
                if let Some(idx) = e.get("firstKeptEntryIndex").and_then(Value::as_u64) {
                    if let Some(Some(id)) = usize::try_from(idx).ok().and_then(|i| new_ids.get(i)) {
                        e["firstKeptEntryId"] = id.clone().into();
                    }
                    if let Some(fields) = e.as_object_mut() {
                        fields.remove("firstKeptEntryIndex");
                    }
                }
            }
        }
    }
    if version < 3 {
        for e in entries.iter_mut() {
            if e["type"] == "session" {
                e["version"] = 3.into();
            } else if e["type"] == "message" && e["message"]["role"] == "hookMessage" {
                e["message"]["role"] = "custom".into();
            }
        }
    }
    Ok(true)
}

/// Raw JSON lines of a session file; malformed lines are skipped. Returns `[]` when the
/// first line is not a session header.
pub fn load_raw_entries(path: &Path) -> Vec<Value> {
    read_rows(path).map(|v| v.0).unwrap_or_default()
}

fn validate_links(rows: &[Value]) -> Result<(), String> {
    let mut parents = HashMap::new();
    for row in rows {
        if let Some(id) = row["id"].as_str() {
            if parents.insert(id, row["parentId"].as_str()).is_some() {
                return Err("Duplicate session entry ID".into());
            }
        }
    }
    let mut visited = HashMap::new();
    for &id in parents.keys() {
        let mut current = Some(id);
        while let Some(key) = current {
            if let Some(&origin) = visited.get(key) {
                if origin == id {
                    return Err("Cycle in session entries".into());
                }
                break;
            }
            visited.insert(key, id);
            current = parents.get(key).copied().flatten();
        }
    }
    Ok(())
}

fn strip_bash_output(details: &mut Value) -> bool {
    details
        .get_mut("structuredContent")
        .and_then(Value::as_object_mut)
        .and_then(|fields| fields.remove("output"))
        .is_some()
}

/// 旧会话可能含有额外的 Bash 窗口。仅在投影和重新写出时去除，不修写源文件。
pub(crate) fn strip_bash_window(entry: &mut Value) -> bool {
    if entry["type"] != "message" {
        return false;
    }
    let Some(msg) = entry.get_mut("message") else {
        return false;
    };
    msg["role"] == "toolResult"
        && msg["toolName"] == "bash"
        && msg.get_mut("details").is_some_and(strip_bash_output)
}

fn read_rows(path: &Path) -> Result<(Vec<Value>, usize, bool), String> {
    let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    if file.metadata().map_err(|e| e.to_string())?.len() == 0 {
        return Ok((vec![], 0, false));
    }
    let mut reader = std::io::BufReader::new(file);
    let (header, mut missing) = decode_header(&mut reader).ok_or_else(|| {
        format!(
            "Session file is not a valid {APP_NAME} session: {}",
            path.display()
        )
    })?;
    let mut skipped = 0;
    let mut entries = vec![header];
    let mut row_number = 1;
    let mut line = vec![];
    loop {
        line.clear();
        if reader
            .by_ref()
            .take(crate::input_limits::INPUT_BYTES as u64 + 1)
            .read_until(b'\n', &mut line)
            .map_err(|e| e.to_string())?
            == 0
        {
            break;
        }
        if line.len() > crate::input_limits::INPUT_BYTES {
            return Err("会话记录超过 32 MiB，未修改原文件".into());
        }
        row_number += 1;
        missing = !line.ends_with(b"\n");
        if line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        match serde_json::from_slice::<Value>(&line) {
            Ok(mut v) => {
                if !v.is_object() {
                    return Err(format!("会话第 {row_number} 行必须是 JSON 对象"));
                }
                strip_bash_window(&mut v);
                entries.push(v);
            }
            Err(_) => skipped += 1,
        }
    }
    if entries
        .first()
        .and_then(|h| h["version"].as_u64())
        .unwrap_or(1)
        >= 2
    {
        validate_links(&entries[1..])?;
    }
    Ok((entries, skipped, missing))
}

/// First parsed entry of a file if it is a session header.
pub fn read_session_header(path: &Path) -> Option<SessionHeader> {
    let mut reader = std::io::BufReader::new(std::fs::File::open(path).ok()?);
    serde_json::from_value(decode_header(&mut reader)?.0).ok()
}

// 读取阶段就限制头部为 1 MiB，只剥离文件起始处的 BOM。
fn decode_header(reader: &mut impl BufRead) -> Option<(Value, bool)> {
    let mut limited = reader.take(1024 * 1024 + 2);
    let mut first = true;
    let mut buf = vec![];
    loop {
        buf.clear();
        if limited.read_until(b'\n', &mut buf).ok()? == 0 || limited.limit() == 0 {
            return None;
        }
        let line = if first {
            buf.strip_prefix(b"\xef\xbb\xbf").unwrap_or(&buf)
        } else {
            &buf
        };
        first = false;
        if line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        let v: Value = serde_json::from_slice(line).ok()?;
        if v.get("version")
            .is_some_and(|v| v.as_u64().is_none_or(|n| n == 0))
        {
            return None;
        }
        let header: SessionHeader = serde_json::from_value(v.clone()).ok()?;
        return (header.kind == "session" && !header.id.is_empty())
            .then_some((v, !line.ends_with(b"\n")));
    }
}

fn validate_writable(rows: &[Value], skipped: usize) -> Result<(), String> {
    if skipped != 0 {
        return Err(format!("会话含有 {skipped} 行损坏数据，已取消写入"));
    }
    if rows[0]["version"] != CURRENT_SESSION_VERSION {
        return Err("不支持的会话版本".into());
    }
    validate_links(&rows[1..])?;
    let mut parents = HashMap::new();
    for (i, row) in rows.iter().enumerate().skip(1) {
        let entry = serde_json::from_value::<SessionEntry>(row.clone())
            .map_err(|_| format!("第 {} 条会话记录无效", i + 1))?;
        if entry.id.is_empty() {
            return Err(format!("第 {} 条记录缺少 ID", i + 1));
        }
        parents.insert(entry.id, entry.parent_id);
    }
    for (i, row) in rows.iter().enumerate().skip(1) {
        if let Some(parent) = row["parentId"].as_str() {
            if !parents.contains_key(parent) {
                return Err(format!("第 {} 条记录的父节点不存在: {parent}", i + 1));
            }
        }
        if matches!(row["type"].as_str(), Some("label" | "context_edit")) {
            if let Some(target) = row["targetId"].as_str() {
                if !parents.contains_key(target) {
                    return Err(format!("第 {} 条记录的目标不存在", i + 1));
                }
            }
        }
        if row["type"] == "compaction" {
            let anchor = row["firstKeptEntryId"].as_str();
            let mut cursor = row["id"].as_str();
            while cursor.is_some() && cursor != anchor {
                cursor = cursor
                    .and_then(|id| parents.get(id))
                    .and_then(Option::as_deref);
            }
            if cursor.is_none() {
                return Err(format!("第 {} 条记录的压缩锚点不在当前分支", i + 1));
            }
        }
    }
    Ok(())
}

fn paths_equal(a: &str, b: &str) -> bool {
    let ca = std::fs::canonicalize(a).unwrap_or_else(|_| PathBuf::from(a));
    let cb = std::fs::canonicalize(b).unwrap_or_else(|_| PathBuf::from(b));
    ca == cb
}

fn resolve_abs(p: &str) -> String {
    let cwd = std::env::current_dir().unwrap_or_default();
    resolve_path(&normalize_path(p), &cwd).display().to_string()
}

/// 在会话根目录下按工作目录分组，保留原版的目录命名规则。
pub fn default_session_dir_path(cwd: &str, agent_dir: &Path) -> PathBuf {
    let resolved = resolve_abs(cwd);
    let trimmed = resolved.trim_start_matches(['/', '\\']);
    let safe: String = trimmed
        .chars()
        .map(|c| {
            if matches!(c, '/' | '\\' | ':') {
                '-'
            } else {
                c
            }
        })
        .collect();
    crate::config::sessions_dir_for(agent_dir).join(format!("--{safe}--"))
}

pub fn default_session_dir(cwd: &str) -> PathBuf {
    let d = default_session_dir_path(cwd, &get_agent_dir());
    let _ = std::fs::create_dir_all(&d);
    d
}

fn session_cwd_matches(cwd: &str, resolved_cwd: &str) -> bool {
    !cwd.is_empty() && paths_equal(&resolve_abs(cwd), resolved_cwd)
}

fn jsonl_files(dir: &Path) -> Vec<PathBuf> {
    std::fs::read_dir(dir)
        .map(|rd| {
            rd.filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| p.extension().is_some_and(|x| x == "jsonl"))
                .collect()
        })
        .unwrap_or_default()
}

fn mtime_ms(p: &Path) -> i64 {
    std::fs::metadata(p)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

/// Most recently modified session in `dir` (optionally only for `cwd`).
pub fn find_most_recent_session(dir: &Path, cwd: Option<&str>) -> Option<PathBuf> {
    let resolved = cwd.map(resolve_abs);
    let mut files: Vec<(PathBuf, i64)> = jsonl_files(dir)
        .into_iter()
        .map(|p| {
            let m = mtime_ms(&p);
            (p, m)
        })
        .collect();
    files.sort_by_key(|a| std::cmp::Reverse(a.1));
    files.into_iter().map(|(p, _)| p).find(|p| {
        read_session_header(p).is_some_and(|h| {
            resolved
                .as_deref()
                .is_none_or(|rc| session_cwd_matches(&h.cwd, rc))
        })
    })
}

fn message_text(m: &AgentMessage) -> Option<String> {
    let t = match m {
        AgentMessage::User(u) => match &u.content {
            MessageContent::Text(s) => s.clone(),
            MessageContent::Blocks(b) => text_blocks(b),
        },
        AgentMessage::Assistant(a) => text_blocks(&a.content),
        _ => return None,
    };
    Some(t)
}

fn text_blocks(b: &[Content]) -> String {
    b.iter()
        .filter_map(|c| c.as_text())
        .collect::<Vec<_>>()
        .join(" ")
}

/// Summary of one session file for listings.
pub fn build_session_info(path: &Path) -> Option<SessionInfo> {
    session_info(path, true)
}
fn session_info(path: &Path, full: bool) -> Option<SessionInfo> {
    let mut reader = std::io::BufReader::new(std::fs::File::open(path).ok()?);
    let h: SessionHeader = serde_json::from_value(decode_header(&mut reader)?.0).ok()?;
    let mut name = None;
    let mut count = 0;
    let mut first = String::new();
    let mut all: Vec<String> = vec![];
    let mut last_activity: Option<i64> = None;
    let mut line = Vec::new();
    loop {
        line.clear();
        let n = reader
            .by_ref()
            .take(crate::input_limits::INPUT_BYTES as u64 + 1)
            .read_until(b'\n', &mut line)
            .ok()?;
        if n == 0 {
            break;
        }
        if n > crate::input_limits::INPUT_BYTES {
            return None;
        }
        let Ok(v) = serde_json::from_slice::<Value>(&line) else {
            continue;
        };
        if v["type"] == "session_info" {
            name = v["name"]
                .as_str()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());
        }
        if v["type"] != "message" {
            continue;
        }
        count += 1;
        let Ok(entry) = serde_json::from_value::<SessionEntry>(v) else {
            continue;
        };
        let Some(msg) = entry.message() else { continue };
        if !matches!(msg, AgentMessage::User(_) | AgentMessage::Assistant(_)) {
            continue;
        }
        let t = match msg.timestamp() {
            0 => iso_to_ms(&entry.timestamp),
            t => Some(t),
        };
        if let Some(t) = t {
            last_activity = Some(last_activity.unwrap_or(0).max(t));
        }
        let Some(text) = message_text(msg).filter(|t| !t.is_empty()) else {
            continue;
        };
        if first.is_empty() && matches!(msg, AgentMessage::User(_)) {
            first = text.clone();
        }
        if full {
            all.push(text);
        }
    }
    let modified = last_activity
        .filter(|t| *t > 0)
        .or_else(|| iso_to_ms(&h.timestamp))
        .unwrap_or_else(|| mtime_ms(path));
    Some(SessionInfo {
        path: path.to_path_buf(),
        id: h.id,
        cwd: h.cwd,
        name,
        parent_session_path: h.parent_session,
        created: h.timestamp,
        modified_ms: modified,
        message_count: count,
        first_message: if first.is_empty() {
            "(no messages)".into()
        } else {
            first
        },
        all_messages_text: all.join(" "),
    })
}

// ---------------------------------------------------------------------------
// Context building (pure functions over entries)
// ---------------------------------------------------------------------------

/// Root → leaf path. `leaf_id = Some(None)` means "before any entry" (empty path).
fn build_session_path<'a>(
    entries: &'a [SessionEntry],
    leaf_id: Option<Option<&str>>,
    by_id: &HashMap<&'a str, &'a SessionEntry>,
) -> Vec<&'a SessionEntry> {
    let leaf = match leaf_id {
        Some(None) => return vec![],
        Some(Some(id)) => by_id.get(id).copied().or_else(|| entries.last()),
        None => entries.last(),
    };
    let mut path = vec![];
    let mut cur = leaf;
    let mut visited = HashSet::new();
    while let Some(e) = cur {
        if !visited.insert(&e.id) {
            break; // cycle protection
        }
        path.push(e);
        cur = e.parent_id.as_deref().and_then(|p| by_id.get(p).copied());
    }
    path.reverse();
    path
}

fn index(entries: &[SessionEntry]) -> HashMap<&str, &SessionEntry> {
    entries.iter().map(|e| (e.id.as_str(), e)).collect()
}

/// One entry as context messages.
pub fn session_entry_to_context_messages(entry: &SessionEntry) -> Vec<AgentMessage> {
    let ts = iso_to_ms(&entry.timestamp).unwrap_or(0);
    match &entry.kind {
        EntryKind::Message { message } => vec![message.clone()],
        EntryKind::CustomMessage {
            custom_type,
            content,
            details,
            display,
        } => vec![AgentMessage::Custom(CustomMessage {
            custom_type: custom_type.clone(),
            content: content.clone(),
            display: *display,
            details: details.clone(),
            timestamp: ts,
        })],
        EntryKind::BranchSummary {
            summary, from_id, ..
        } if !summary.is_empty() => vec![AgentMessage::BranchSummary(BranchSummaryMessage {
            summary: summary.clone(),
            from_id: Some(from_id.clone()),
            timestamp: ts,
        })],
        EntryKind::Compaction {
            summary,
            tokens_before,
            system_message,
            ..
        } => {
            let s = AgentMessage::CompactionSummary(CompactionSummaryMessage {
                summary: summary.clone(),
                tokens_before: *tokens_before,
                timestamp: ts,
            });
            match system_message {
                Some(sm) => vec![AgentMessage::System(sm.clone()), s],
                None => vec![s],
            }
        }
        _ => vec![],
    }
}

/// The active, compaction-aware entry list along the leaf path.
pub fn build_context_entries<'a>(
    entries: &'a [SessionEntry],
    leaf_id: Option<Option<&str>>,
) -> Vec<&'a SessionEntry> {
    let by_id = index(entries);
    let path = build_session_path(entries, leaf_id, &by_id);
    compact_path(path)
}

fn compact_path(path: Vec<&SessionEntry>) -> Vec<&SessionEntry> {
    let Some(ci) = path
        .iter()
        .rposition(|e| matches!(e.kind, EntryKind::Compaction { .. }))
    else {
        return path;
    };
    let comp = path[ci];
    let first_kept = match &comp.kind {
        EntryKind::Compaction {
            first_kept_entry_id,
            ..
        } => first_kept_entry_id.as_str(),
        _ => unreachable!(),
    };
    let mut out = vec![comp];
    let mut found = false;
    for e in &path[..ci] {
        if e.id == first_kept {
            found = true;
        }
        if found && !matches!(e.message(), Some(AgentMessage::System(_))) {
            out.push(e);
        }
    }
    out.extend(path[ci + 1..].iter().copied());
    out
}

pub(crate) fn apply_edit(
    messages: Vec<AgentMessage>,
    edit: Option<&Option<ContextReplacement>>,
) -> Vec<AgentMessage> {
    let Some(edit) = edit else { return messages };
    let Some(rep) = edit else { return vec![] };
    messages
        .into_iter()
        .map(|m| {
            let blocks = || rep.content.blocks();
            match m {
                AgentMessage::User(mut u) => {
                    u.content = rep.content.clone();
                    AgentMessage::User(u)
                }
                AgentMessage::Assistant(mut a) => {
                    a.content = blocks();
                    AgentMessage::Assistant(a)
                }
                AgentMessage::ToolResult(mut t) => {
                    t.content = blocks();
                    AgentMessage::ToolResult(t)
                }
                AgentMessage::Custom(mut c) => {
                    c.content = rep.content.clone();
                    AgentMessage::Custom(c)
                }
                other => other,
            }
        })
        .collect()
}

pub struct ProjectedEntry {
    pub source: SessionEntry,
    pub messages: Vec<AgentMessage>,
}

pub struct SessionProjection {
    pub entries: Vec<ProjectedEntry>,
    pub messages: Vec<AgentMessage>,
}

/// Keep the source entry even when a context edit omitted its messages.
pub fn build_session_projection(
    entries: &[SessionEntry],
    leaf_id: Option<Option<&str>>,
) -> SessionProjection {
    project(build_context_entries(entries, leaf_id), true)
}
fn project(ctx_entries: Vec<&SessionEntry>, include_sources: bool) -> SessionProjection {
    let mut edits: HashMap<&str, &Option<ContextReplacement>> = HashMap::new();
    for e in &ctx_entries {
        if let EntryKind::ContextEdit {
            target_id,
            replacement,
        } = &e.kind
        {
            edits.insert(target_id, replacement);
        }
    }
    let mut messages = vec![];
    let mut projected = Vec::new();
    for (i, e) in ctx_entries.into_iter().enumerate() {
        let visible = if i > 0 && matches!(e.kind, EntryKind::Compaction { .. }) {
            vec![]
        } else {
            apply_edit(
                session_entry_to_context_messages(e),
                edits.get(e.id.as_str()).copied(),
            )
        };
        if !include_sources {
            messages.extend(visible);
            continue;
        }
        messages.extend_from_slice(&visible);
        projected.push(ProjectedEntry {
            source: e.clone(),
            messages: visible,
        });
    }
    SessionProjection {
        entries: projected,
        messages,
    }
}

/// What the model sees: messages along the leaf path (compaction and edits applied), plus
/// the thinking level and model in effect at the leaf.
pub fn build_session_context(
    entries: &[SessionEntry],
    leaf_id: Option<Option<&str>>,
) -> SessionContext {
    let by_id = index(entries);
    let path = build_session_path(entries, leaf_id, &by_id);
    let mut thinking = "off".to_string();
    let mut model = None;
    for e in &path {
        match &e.kind {
            EntryKind::ThinkingLevelChange { thinking_level } => thinking = thinking_level.clone(),
            EntryKind::ModelChange { provider, model_id } => {
                model = Some(ModelRef {
                    provider: provider.clone(),
                    model_id: model_id.clone(),
                })
            }
            EntryKind::Message {
                message: AgentMessage::Assistant(a),
            } => {
                model = Some(ModelRef {
                    provider: a.provider.clone(),
                    model_id: a.model.clone(),
                })
            }
            _ => {}
        }
    }
    let messages = project(compact_path(path), false).messages;
    SessionContext {
        messages,
        thinking_level: thinking,
        model,
    }
}

// ---------------------------------------------------------------------------
// SessionManager
// ---------------------------------------------------------------------------

fn has_base_system_prompt(messages: &[AgentMessage]) -> bool {
    messages
        .iter()
        .filter_map(AgentMessage::as_system)
        .any(|s| !s.content.text().is_empty() || s.sections.as_ref().is_some_and(|v| !v.is_empty()))
}

/// Manages one session: its header, entries, leaf, and the JSONL file.
pub struct SessionManager {
    session_id: String,
    session_file: Option<PathBuf>,
    session_dir: PathBuf,
    custom_session_dir: Option<PathBuf>,
    cwd: String,
    persist: bool,
    flushed: bool,
    writer: Writer,
    save_error: Option<String>,
    // 只在重写和导出中恢复上游附加字段，不送入模型上下文。
    wire_fields: HashMap<String, Value>,
    header: SessionHeader,
    entries: Vec<SessionEntry>,
    ids: HashSet<String>,
    labels: HashMap<String, (String, String)>,
    leaf_id: Option<String>,
    // 仅用于补全只有工具增量的分支；不是一条新的 JSONL 记录。
    pub(crate) base_system: Option<SystemMessage>,
}

// 迁移通过 rename 发布新文件，不能把旧文件本身当作跨版本的互斥点。
// 伴随文件不能在解锁时删除：已打开该文件的等待者必须始终使用同一把锁。
fn session_lock_path(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(".lock");
    PathBuf::from(name)
}

fn lock_session_path(path: &Path) -> std::io::Result<std::fs::File> {
    let target = match path.canonicalize() {
        Ok(p) => p,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => path.to_owned(),
        Err(e) => return Err(e),
    };
    let lock = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(session_lock_path(&target))?;
    lock.lock()?;
    Ok(lock)
}

// 比较物理末条而非当前叶：用户主动从历史节点创建分支是合法操作。
fn verify_append(
    file: &mut std::fs::File,
    session_id: &str,
    last: Option<&(String, Option<String>)>,
) -> std::io::Result<u64> {
    #[derive(Deserialize)]
    #[serde(rename_all = "camelCase")]
    struct Tail {
        id: String,
        parent_id: Option<String>,
    }
    let changed =
        || std::io::Error::other("会话文件或末尾记录已变化，请保留未保存内容并重新打开会话");
    let (header, missing) =
        decode_header(&mut std::io::BufReader::new(&mut *file)).ok_or_else(changed)?;
    if missing || header["id"] != session_id || header["version"] != CURRENT_SESSION_VERSION {
        return Err(changed());
    }
    // 正常只读取最后一页；长行逐步扩大窗口，不能把整个会话读入内存。
    let len = file.seek(SeekFrom::End(0))?;
    let mut size = len.min(4096);
    let mut buf = Vec::new();
    loop {
        file.seek(SeekFrom::Start(len - size))?;
        buf.resize(size as usize, 0);
        file.read_exact(&mut buf)?;
        if !buf.ends_with(b"\n") {
            return Err(changed());
        }
        let end = buf.trim_ascii_end();
        if let Some(pos) = end.iter().rposition(|&b| b == b'\n') {
            if last.is_none() && size == len && end[..pos].trim_ascii().is_empty() {
                break;
            }
            let tail = serde_json::from_slice::<Tail>(&end[pos + 1..]).map_err(|_| changed())?;
            if !last.is_some_and(|(id, p)| *id == tail.id && *p == tail.parent_id) {
                return Err(changed());
            }
            break;
        }
        if size == len && last.is_none() {
            break;
        }
        let max = len.min(crate::input_limits::INPUT_BYTES as u64 + 1);
        if size >= max {
            return Err(changed());
        }
        size = (size * 2).min(max);
    }
    Ok(len)
}

fn save_session(path: &Path, data: &str, new: bool) -> std::io::Result<()> {
    let dir = path.parent().unwrap_or(Path::new("."));
    std::fs::create_dir_all(dir)?;
    let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
    tmp.write_all(data.as_bytes())?;
    tmp.as_file().sync_all()?;
    if new {
        tmp.persist_noclobber(path)?;
    } else {
        tmp.persist(path.canonicalize()?)?;
    }
    Ok(())
}

impl SessionManager {
    /// 仅供重载时移交未落盘状态；不创建文件，也不切换当前分支。
    pub(crate) fn reload_snapshot(&self) -> Self {
        Self {
            session_id: self.session_id.clone(),
            session_file: self.session_file.clone(),
            session_dir: self.session_dir.clone(),
            custom_session_dir: self.custom_session_dir.clone(),
            cwd: self.cwd.clone(),
            persist: self.persist,
            flushed: self.flushed,
            writer: Writer::default(),
            save_error: self.save_error.clone(),
            wire_fields: self.wire_fields.clone(),
            header: self.header.clone(),
            entries: self.entries.clone(),
            ids: self.ids.clone(),
            labels: self.labels.clone(),
            leaf_id: self.leaf_id.clone(),
            base_system: self.base_system.clone(),
        }
    }

    fn construct(
        cwd: &str,
        custom_session_dir: Option<&Path>,
        session_file: Option<&Path>,
        persist: bool,
        options: NewSessionOptions,
    ) -> Result<Self, String> {
        let cwd = resolve_abs(cwd);
        let default_dir = default_session_dir_path(&cwd, &get_agent_dir());
        let custom = custom_session_dir
            .map(|d| PathBuf::from(resolve_abs(&d.to_string_lossy())))
            .filter(|d| !paths_equal(&d.to_string_lossy(), &default_dir.to_string_lossy()));
        let session_dir = if persist {
            custom.clone().unwrap_or(default_dir)
        } else {
            PathBuf::new()
        };
        let mut sm = SessionManager {
            session_id: String::new(),
            session_file: None,
            session_dir,
            custom_session_dir: custom,
            cwd: cwd.clone(),
            persist,
            flushed: false,
            writer: Writer::default(),
            save_error: None,
            wire_fields: HashMap::new(),
            header: SessionHeader {
                kind: "session".into(),
                version: Some(CURRENT_SESSION_VERSION),
                id: String::new(),
                timestamp: String::new(),
                cwd,
                parent_session: None,
            },
            entries: vec![],
            ids: HashSet::new(),
            labels: HashMap::new(),
            leaf_id: None,
            base_system: None,
        };
        match session_file {
            Some(f) => sm.set_session_file(f)?,
            None => {
                sm.new_session(options)?;
            }
        }
        Ok(sm)
    }

    /// New persisted session in `session_dir` (default: the cwd's directory).
    pub fn create(
        cwd: &str,
        session_dir: Option<&Path>,
        options: NewSessionOptions,
    ) -> Result<Self, String> {
        Self::construct(cwd, session_dir, None, true, options)
    }

    /// Open a session file (created on first conversation if missing).
    pub fn open(
        path: &Path,
        session_dir: Option<&Path>,
        cwd_override: Option<&str>,
    ) -> Result<Self, String> {
        let resolved = PathBuf::from(resolve_abs(&path.to_string_lossy()));
        let cwd = cwd_override
            .map(String::from)
            .or_else(|| {
                if resolved.exists() {
                    read_session_header(&resolved)
                        .map(|h| h.cwd)
                        .filter(|c| !c.is_empty())
                } else {
                    None
                }
            })
            .unwrap_or_else(|| {
                std::env::current_dir()
                    .unwrap_or_default()
                    .display()
                    .to_string()
            });
        Self::construct(&cwd, session_dir, Some(&resolved), true, Default::default())
    }

    /// 恢复与新建分开：找不到文件或项目时不能悄悄退回进程工作目录。
    pub(crate) fn resume(path: &Path, session_dir: Option<&Path>) -> Result<Self, String> {
        if !path.is_file() {
            return Err("找不到会话文件".into());
        }
        let header = read_session_header(path).ok_or("无效会话头")?;
        let target = Path::new(&header.cwd);
        if !target.is_absolute() || !target.is_dir() {
            return Err("会话工作目录无效".into());
        }
        let sm = Self::open(path, session_dir, Some(&header.cwd))?;
        if sm.header.id != header.id
            || sm.header.cwd != header.cwd
            || !session_cwd_matches(&sm.header.cwd, &sm.cwd)
        {
            return Err("会话或工作目录已发生变化，已取消恢复".into());
        }
        Ok(sm)
    }

    pub(crate) fn set_storage(&mut self, dir: Option<PathBuf>) {
        self.custom_session_dir = dir.map(|p| PathBuf::from(resolve_abs(&p.to_string_lossy())));
        self.session_dir = Self::lookup_dir(&self.cwd, self.custom_session_dir.as_deref());
    }

    /// 只在私有副本上迁移或补换行，调用方在新会话就绪后才发布。
    pub(crate) fn stage_import(
        src: &Path,
        dest: &Path,
        custom: Option<&Path>,
    ) -> Result<(Self, tempfile::TempPath), String> {
        let dir = dest
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .ok_or("未指定会话目录")?;
        if !src.is_file() {
            return Err("只能导入普通会话文件".into());
        }
        if dest.symlink_metadata().is_ok() {
            return Err("同名会话已存在，请更名后再导入".into());
        }
        let copy = || -> std::io::Result<_> {
            std::fs::create_dir_all(dir)?;
            let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
            std::io::copy(&mut std::fs::File::open(src)?, tmp.as_file_mut())?;
            tmp.as_file().sync_all()?;
            Ok(tmp.into_temp_path())
        };
        let tmp = copy().map_err(|e| e.to_string())?;
        // 私有导入临时文件不会有其他等待者，发布后使用目标路径的锁。
        let tmp_lock_path = session_lock_path(&tmp);
        std::fs::File::create_new(&tmp_lock_path).map_err(|e| e.to_string())?;
        let tmp_lock =
            tempfile::TempPath::try_from_path(tmp_lock_path).map_err(|e| e.to_string())?;
        let mut sm = Self::resume(&tmp, custom)?;
        drop(tmp_lock);
        if sm.entries.is_empty() {
            return Err("没有可导入的会话条目".into());
        }
        sm.session_file = Some(dest.to_owned());
        Ok((sm, tmp))
    }

    /// The most recent session of the cwd, or a new one.
    pub fn continue_recent(cwd: &str, session_dir: Option<&Path>) -> Result<Self, String> {
        let dir = Self::lookup_dir(cwd, session_dir);
        match find_most_recent_session(&dir, Some(cwd)) {
            Some(p) => Self::construct(cwd, session_dir, Some(&p), true, Default::default()),
            None => Self::construct(cwd, session_dir, None, true, Default::default()),
        }
    }

    /// A session kept only in memory (`--no-session`).
    pub fn in_memory(cwd: &str, options: NewSessionOptions) -> Self {
        Self::try_in_memory(cwd, options).expect("in-memory session")
    }

    pub fn try_in_memory(cwd: &str, options: NewSessionOptions) -> Result<Self, String> {
        Self::construct(cwd, None, None, false, options)
    }

    fn lookup_dir(cwd: &str, session_dir: Option<&Path>) -> PathBuf {
        session_dir
            .map(|d| PathBuf::from(resolve_abs(&d.to_string_lossy())))
            .unwrap_or_else(|| default_session_dir_path(cwd, &get_agent_dir()))
    }

    /// Copy another session (possibly from another project) into a new session for `target_cwd`.
    pub fn fork_from(
        source: &Path,
        target_cwd: &str,
        session_dir: Option<&Path>,
        options: NewSessionOptions,
    ) -> Result<Self, String> {
        let src = PathBuf::from(resolve_abs(&source.to_string_lossy()));
        let target = resolve_abs(target_cwd);
        let (mut entries, skipped, _) = read_rows(&src)?;
        if entries.is_empty() {
            return Err(format!(
                "Cannot fork: source session file is empty or invalid: {}",
                src.display()
            ));
        }
        migrate_session_entries(&mut entries)?;
        validate_writable(&entries, skipped)?;
        let dir = match session_dir {
            Some(d) => PathBuf::from(resolve_abs(&d.to_string_lossy())),
            None => default_session_dir(&target),
        };
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        if let Some(id) = &options.id {
            assert_valid_session_id(id)?;
        }
        let id = options.id.unwrap_or_else(create_session_id);
        let ts = now_iso();
        let file = dir.join(format!("{}_{id}.jsonl", file_timestamp(&ts)));
        let header = SessionHeader {
            kind: "session".into(),
            version: Some(CURRENT_SESSION_VERSION),
            id,
            timestamp: ts,
            cwd: target.clone(),
            parent_session: Some(src.display().to_string()),
        };
        let mut out = serde_json::to_string(&header).unwrap() + "\n";
        for e in entries.iter().filter(|e| e["type"] != "session") {
            out.push_str(&e.to_string());
            out.push('\n');
        }
        save_session(&file, &out, true).map_err(|e| e.to_string())?;
        Self::construct(&target, session_dir, Some(&file), true, Default::default())
    }

    /// Exact session id lookup in the cwd's session directory.
    pub fn find_by_id(cwd: &str, id: &str, session_dir: Option<&Path>) -> Option<PathBuf> {
        let dir = Self::lookup_dir(cwd, session_dir);
        let rc = resolve_abs(cwd);
        jsonl_files(&dir).into_iter().find(|p| {
            read_session_header(p).is_some_and(|h| h.id == id && session_cwd_matches(&h.cwd, &rc))
        })
    }

    /// Sessions of the cwd, most recently active first.
    pub fn list(cwd: &str, session_dir: Option<&Path>) -> Vec<SessionInfo> {
        Self::list_info(cwd, session_dir, true)
    }
    pub(crate) fn list_info(cwd: &str, session_dir: Option<&Path>, full: bool) -> Vec<SessionInfo> {
        let dir = Self::lookup_dir(cwd, session_dir);
        let rc = resolve_abs(cwd);
        let mut v: Vec<SessionInfo> = jsonl_files(&dir)
            .iter()
            .filter_map(|p| session_info(p, full))
            .filter(|s| session_cwd_matches(&s.cwd, &rc))
            .collect();
        v.sort_by_key(|a| std::cmp::Reverse(a.modified_ms));
        v
    }

    /// Sessions of every project.
    pub fn list_all(session_dir: Option<&Path>) -> Vec<SessionInfo> {
        let files: Vec<PathBuf> = match session_dir {
            Some(d) => jsonl_files(d),
            None => std::fs::read_dir(get_sessions_dir())
                .map(|rd| {
                    rd.filter_map(|e| e.ok())
                        .map(|e| e.path())
                        .filter(|p| p.is_dir())
                        .flat_map(|d| jsonl_files(&d))
                        .collect()
                })
                .unwrap_or_default(),
        };
        let mut v: Vec<SessionInfo> = files.iter().filter_map(|p| build_session_info(p)).collect();
        v.sort_by_key(|a| std::cmp::Reverse(a.modified_ms));
        v
    }

    // 统计不能像导出那样跳过坏行。只在内存中迁移并校验，绝不修补样本。
    pub(crate) fn open_for_metrics(file: &Path) -> Result<Self, String> {
        let (mut rows, skipped, _) = read_rows(file)?;
        if rows.is_empty() || rows.iter().any(|row| !row.is_object()) {
            return Err("无效的会话记录".into());
        }
        migrate_session_entries(&mut rows)?;
        validate_writable(&rows, skipped)?;
        let mut session = Self::try_in_memory(".", Default::default())?;
        session.load_raw(rows);
        Ok(session)
    }

    pub(crate) fn open_readonly(file: &Path) -> Result<Self, String> {
        let (mut rows, skipped, _) = read_rows(file)?;
        if rows.is_empty() {
            return Err("Empty session".into());
        }
        migrate_session_entries(&mut rows)?;
        let n = rows.len() - 1;
        let h: SessionHeader =
            serde_json::from_value(rows[0].clone()).map_err(|e| e.to_string())?;
        let mut sm = Self::in_memory(&h.cwd, Default::default());
        sm.load_raw(rows);
        let skipped = skipped + n - sm.entries.len();
        if skipped > 0 {
            eprintln!("Warning: skipped {skipped} invalid session entries");
        }
        Ok(sm)
    }

    /// Switch to another session file (resume, branching).
    pub fn set_session_file(&mut self, file: &Path) -> Result<(), String> {
        self.check_saved()?;
        let path = PathBuf::from(resolve_abs(&file.to_string_lossy()));
        let mut next = Self::in_memory(&self.cwd, Default::default());
        next.session_dir = self.session_dir.clone();
        next.persist = self.persist;
        next.custom_session_dir = self.custom_session_dir.clone();
        next.session_file = Some(path.clone());
        next.base_system = self.base_system.clone();
        if path.try_exists().map_err(|e| e.to_string())? {
            let _lock = lock_session_path(&path).map_err(|e| e.to_string())?;
            let (mut raw, skipped, missing) = read_rows(&path)?;
            // An empty file becomes a fresh session; a non-empty non-session file is an error.
            if raw.is_empty() {
                if path.metadata().map_err(|e| e.to_string())?.len() != 0 {
                    return Err("Invalid session".into());
                }
                next.rewrite_file(false)?;
            } else {
                let migrated = migrate_session_entries(&mut raw)?;
                let count = raw.len() - 1;
                serde_json::from_value::<SessionHeader>(raw[0].clone())
                    .map_err(|e| e.to_string())?;
                validate_writable(&raw, skipped)?;
                if migrated {
                    let mut tmp = tempfile::NamedTempFile::new_in(path.parent().unwrap())
                        .map_err(|e| e.to_string())?;
                    for row in &raw {
                        writeln!(tmp, "{row}").map_err(|e| e.to_string())?;
                    }
                    tmp.as_file().sync_all().map_err(|e| e.to_string())?;
                    tmp.persist(path.canonicalize().map_err(|e| e.to_string())?)
                        .map_err(|e| e.to_string())?;
                }
                next.load_raw(raw);
                if skipped > 0 || next.entries.len() != count {
                    eprintln!("Warning: skipped invalid session entries");
                }
                // Repair a file whose last line has no newline, so the next append starts a new line.
                if !migrated && missing {
                    std::fs::OpenOptions::new()
                        .append(true)
                        .open(&path)
                        .and_then(|mut f| f.write_all(b"\n"))
                        .map_err(|e| e.to_string())?;
                }
            }
            next.flushed = true;
        }
        *self = next;
        Ok(())
    }

    fn load_raw(&mut self, raw: Vec<Value>) {
        let mut it = raw.into_iter();
        if let Some(h) = it.next().and_then(|h| serde_json::from_value(h).ok()) {
            self.header = h;
        }
        self.session_id = self.header.id.clone();
        self.wire_fields.clear();
        self.entries = it
            .filter_map(|mut row| {
                let mut extra = serde_json::json!({});
                for (key, fields) in [
                    (
                        "message",
                        &[
                            "providerThinkingLevel",
                            "deferred",
                            "endTurn",
                            "nestedCalls",
                        ][..],
                    ),
                    ("usage", &["cacheWrite1h", "imageOutput"][..]),
                ] {
                    let src = if key == "usage" && row["type"] == "message" {
                        &row["message"][key]
                    } else {
                        &row[key]
                    };
                    for field in fields {
                        if let Some(value) = src.get(*field) {
                            extra[key][*field] = value.clone();
                        }
                    }
                    if key == "usage" {
                        if let Some(value) = src["cost"].get("totalFromProvider") {
                            extra[key]["cost"]["totalFromProvider"] = value.clone();
                        }
                    }
                }
                if row["message"]["role"] == "toolResult" && row["message"].get("usage").is_some() {
                    extra["message"]["usage"] = row["message"]["usage"].take();
                    extra.as_object_mut()?.remove("usage");
                }
                let entry: SessionEntry = serde_json::from_value(row).ok()?;
                if !extra.as_object()?.is_empty() {
                    self.wire_fields.insert(entry.id.clone(), extra);
                }
                Some(entry)
            })
            .collect();
        self.build_index();
    }

    fn build_index(&mut self) {
        self.ids.clear();
        self.labels.clear();
        self.leaf_id = None;
        for e in &self.entries {
            self.ids.insert(e.id.clone());
            self.leaf_id = Some(e.id.clone());
            if let EntryKind::Label { target_id, label } = &e.kind {
                match label.as_deref().filter(|l| !l.is_empty()) {
                    Some(l) => {
                        self.labels
                            .insert(target_id.clone(), (l.to_string(), e.timestamp.clone()));
                    }
                    None => {
                        self.labels.remove(target_id);
                    }
                }
            }
        }
    }

    /// Start a new, empty session (new id and file name).
    pub fn new_session(&mut self, options: NewSessionOptions) -> Result<Option<PathBuf>, String> {
        self.check_saved()?;
        if let Some(id) = &options.id {
            assert_valid_session_id(id)?;
        }
        self.session_id = options.id.unwrap_or_else(create_session_id);
        let ts = now_iso();
        self.header = SessionHeader {
            kind: "session".into(),
            version: Some(CURRENT_SESSION_VERSION),
            id: self.session_id.clone(),
            timestamp: ts.clone(),
            cwd: self.cwd.clone(),
            parent_session: options.parent_session,
        };
        self.entries.clear();
        self.wire_fields.clear();
        self.ids.clear();
        self.labels.clear();
        self.leaf_id = None;
        self.flushed = false;
        if self.persist {
            self.session_file = Some(self.session_dir.join(format!(
                "{}_{}.jsonl",
                file_timestamp(&ts),
                self.session_id
            )));
        }
        Ok(self.session_file.clone())
    }

    pub(crate) fn wire_entries(&self) -> impl Iterator<Item = Value> + '_ {
        self.entries.iter().map(|e| {
            let mut row = serde_json::json!(e);
            if let Some(extra) = self.wire_fields.get(&e.id) {
                if let Some(fields) = extra["message"].as_object() {
                    if let Some(message) = row["message"].as_object_mut() {
                        message.extend(fields.clone());
                    }
                }
                if let Some(fields) = extra["usage"].as_object() {
                    let usage = if row["type"] == "message" {
                        &mut row["message"]["usage"]
                    } else {
                        &mut row["usage"]
                    };
                    for (k, v) in fields {
                        if k == "cost" {
                            usage["cost"]["totalFromProvider"] = v["totalFromProvider"].clone();
                        } else {
                            usage[k] = v.clone();
                        }
                    }
                }
            }
            row
        })
    }

    fn file_text(&self) -> String {
        let mut s = serde_json::to_string(&self.header).unwrap() + "\n";
        for e in self.wire_entries() {
            s.push_str(&e.to_string());
            s.push('\n');
        }
        s
    }

    fn rewrite_file(&self, new: bool) -> Result<(), String> {
        let (true, Some(f)) = (self.persist, &self.session_file) else {
            return Ok(());
        };
        save_session(f, &self.file_text(), new).map_err(|e| e.to_string())
    }

    fn has_conversation(&self) -> bool {
        self.entries.iter().any(|e| e.is_conversation())
    }

    fn append_entry(&mut self, kind: EntryKind) -> Result<String, String> {
        self.append_at(self.leaf_id.clone(), kind)
    }

    fn append_at(&mut self, parent_id: Option<String>, kind: EntryKind) -> Result<String, String> {
        let ids = &self.ids;
        let id = generate_id(&|c| ids.contains(c));
        let entry = SessionEntry {
            id: id.clone(),
            parent_id,
            timestamp: now_iso(),
            kind,
        };
        self.commit_entry(entry)
    }
    fn commit_entry(&mut self, entry: SessionEntry) -> Result<String, String> {
        self.check_saved()?;
        self.stage_entry(entry, false)
    }

    fn stage_entry(&mut self, entry: SessionEntry, background: bool) -> Result<String, String> {
        if let (true, Some(path)) = (self.persist, self.session_file.clone()) {
            let encoded = encode_entry(&entry, Vec::new())?;
            let write = if self.flushed {
                Some(DiskWrite::Append {
                    path,
                    session_id: self.session_id.clone(),
                    previous: self
                        .entries
                        .last()
                        .map(|e| (e.id.clone(), e.parent_id.clone())),
                    encoded,
                })
            } else if entry.is_conversation() || self.has_conversation() {
                // 首次对话才创建文件；之前的模型、系统和设置记录也要一并提交。
                let mut data = self.file_text();
                data.push_str(std::str::from_utf8(&encoded).map_err(|e| e.to_string())?);
                data.push('\n');
                Some(DiskWrite::Create { path, data })
            } else {
                None
            };
            if let Some(write) = write {
                if background {
                    self.writer.submit(write)?;
                } else {
                    write.commit().map_err(|e| e.to_string())?;
                }
                self.flushed = true;
            }
        }
        let id = entry.id.clone();
        self.entries.push(entry);
        self.ids.insert(id.clone());
        self.leaf_id = Some(id.clone());
        Ok(id)
    }

    pub fn check_saved(&self) -> Result<(), String> {
        self.save_status()?;
        self.writer.check(true)
    }

    pub(crate) fn save_status(&self) -> Result<(), String> {
        if let Some(error) = &self.save_error {
            return Err(error.clone());
        }
        self.writer.check(false)
    }

    pub(crate) fn save_barrier(
        &mut self,
        retry: bool,
    ) -> impl std::future::Future<Output = Result<bool, String>> + use<> {
        let barrier = self.writer.barrier(retry);
        let rejected = if retry {
            self.save_error.take()
        } else {
            self.save_error.clone()
        };
        async move {
            let recovered = barrier.await?;
            match rejected {
                Some(e) if !retry => Err(e),
                Some(_) => Ok(true),
                None => Ok(recovered),
            }
        }
    }

    pub(crate) fn record_message(&mut self, message: AgentMessage) {
        let entry = SessionEntry {
            id: generate_id(&|id| self.ids.contains(id)),
            parent_id: self.leaf_id.clone(),
            timestamp: now_iso(),
            kind: Self::message_kind(message),
        };
        if let Err(error) = self.stage_entry(entry, true) {
            // 永久编码错误不加入重试队列，下一次运行从有效记录恢复。
            self.save_error.get_or_insert(error);
        }
    }

    fn message_kind(mut message: AgentMessage) -> EntryKind {
        if let AgentMessage::ToolResult(t) = &mut message {
            if t.tool_name == "bash" {
                if let Some(details) = &mut t.details {
                    strip_bash_output(details);
                }
            }
        }
        EntryKind::Message { message }
    }

    pub fn append_message(&mut self, message: AgentMessage) -> Result<String, String> {
        self.append_entry(Self::message_kind(message))
    }

    pub fn append_thinking_level_change(&mut self, level: &str) -> Result<String, String> {
        self.append_entry(EntryKind::ThinkingLevelChange {
            thinking_level: level.into(),
        })
    }

    pub fn append_model_change(
        &mut self,
        provider: &str,
        model_id: &str,
    ) -> Result<String, String> {
        self.append_entry(EntryKind::ModelChange {
            provider: provider.into(),
            model_id: model_id.into(),
        })
    }

    pub fn append_usage(
        &mut self,
        kind: &str,
        provider: &str,
        model: &str,
        usage: Usage,
        note: Option<String>,
    ) -> Result<String, String> {
        self.append_entry(EntryKind::Usage {
            kind: kind.into(),
            provider: provider.into(),
            model: model.into(),
            usage,
            note,
        })
    }

    /// Append a compaction. `first_kept_entry_id = None` keeps nothing before it.
    pub fn append_compaction(
        &mut self,
        summary: &str,
        first_kept_entry_id: Option<&str>,
        tokens_before: u64,
        details: Option<Value>,
        from_hook: Option<bool>,
        usage: Option<Usage>,
    ) -> Result<String, String> {
        // The compaction keeps the complete system prompt and tools in effect at this point.
        let ctx = self.build_session_context();
        let systems: Vec<&SystemMessage> =
            ctx.messages.iter().filter_map(|m| m.as_system()).collect();
        let ts = now_iso();
        let system_message = pi_ai::transcript::get_current_system_message(systems.iter().copied())
            .map(|mut s| {
                s.timestamp = iso_to_ms(&ts).unwrap_or(s.timestamp);
                s
            });
        let ids = &self.ids;
        let id = generate_id(&|c| ids.contains(c));
        let entry = SessionEntry {
            id: id.clone(),
            parent_id: self.leaf_id.clone(),
            timestamp: ts,
            kind: EntryKind::Compaction {
                summary: summary.into(),
                first_kept_entry_id: first_kept_entry_id.map(String::from).unwrap_or(id.clone()),
                tokens_before,
                details,
                usage,
                from_hook,
                system_message,
            },
        };
        self.commit_entry(entry)
    }

    pub fn append_custom_entry(
        &mut self,
        custom_type: &str,
        data: Option<Value>,
    ) -> Result<String, String> {
        self.append_entry(EntryKind::Custom {
            custom_type: custom_type.into(),
            data,
        })
    }

    pub fn append_session_info(&mut self, name: &str) -> Result<String, String> {
        let clean = regex::Regex::new(r"[\r\n]+")
            .unwrap()
            .replace_all(name, " ")
            .trim()
            .to_string();
        self.append_entry(EntryKind::SessionInfo { name: Some(clean) })
    }

    pub fn session_name(&self) -> Option<String> {
        self.entries.iter().rev().find_map(|e| match &e.kind {
            EntryKind::SessionInfo { name } => Some(
                name.as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(String::from),
            ),
            _ => None,
        })?
    }

    pub fn append_custom_message_entry(
        &mut self,
        custom_type: &str,
        content: MessageContent,
        display: bool,
        details: Option<Value>,
    ) -> Result<String, String> {
        self.append_entry(EntryKind::CustomMessage {
            custom_type: custom_type.into(),
            content,
            details,
            display,
        })
    }

    /// Branch-local edit of an earlier entry's model-visible content (`None` omits it).
    pub fn append_context_edit(
        &mut self,
        target_id: &str,
        replacement: Option<ContextReplacement>,
    ) -> Result<String, String> {
        let target = self
            .entry(target_id)
            .ok_or_else(|| format!("Entry {target_id} not found"))?
            .clone();
        if !self.branch(None).iter().any(|e| e.id == target_id) {
            return Err(format!("Entry {target_id} is not on the active branch"));
        }
        let role = match &target.kind {
            EntryKind::CustomMessage { .. } => "custom",
            EntryKind::Message { message } => match message {
                AgentMessage::User(_) => "user",
                AgentMessage::Assistant(_) => "assistant",
                AgentMessage::ToolResult(_) => "toolResult",
                _ => "",
            },
            _ => "",
        };
        if role.is_empty() {
            return Err(format!(
                "Entry {target_id} does not contribute editable model content"
            ));
        }
        let replacement = replacement.map(|r| match (&r.content, role) {
            (MessageContent::Text(t), "assistant" | "toolResult") => ContextReplacement {
                content: MessageContent::Blocks(vec![Content::text(t.clone())]),
            },
            _ => r,
        });
        self.append_entry(EntryKind::ContextEdit {
            target_id: target_id.into(),
            replacement,
        })
    }

    // --- tree traversal ---------------------------------------------------------

    pub fn leaf_id(&self) -> Option<&str> {
        self.leaf_id.as_deref()
    }
    pub fn leaf_entry(&self) -> Option<&SessionEntry> {
        self.leaf_id.as_deref().and_then(|id| self.entry(id))
    }
    pub fn entry(&self, id: &str) -> Option<&SessionEntry> {
        self.entries.iter().find(|e| e.id == id)
    }
    pub fn children(&self, parent_id: &str) -> Vec<&SessionEntry> {
        self.entries
            .iter()
            .filter(|e| e.parent_id.as_deref() == Some(parent_id))
            .collect()
    }
    pub fn label(&self, id: &str) -> Option<&str> {
        self.labels.get(id).map(|(l, _)| l.as_str())
    }

    /// Set (or clear with `None`/empty) a bookmark label on an entry.
    pub fn append_label_change(
        &mut self,
        target_id: &str,
        label: Option<&str>,
    ) -> Result<String, String> {
        if !self.ids.contains(target_id) {
            return Err(format!("Entry {target_id} not found"));
        }
        let id = self.append_entry(EntryKind::Label {
            target_id: target_id.into(),
            label: label.map(String::from),
        })?;
        let ts = self
            .entry(&id)
            .map(|e| e.timestamp.clone())
            .unwrap_or_default();
        match label.filter(|l| !l.is_empty()) {
            Some(l) => {
                self.labels.insert(target_id.into(), (l.into(), ts));
            }
            None => {
                self.labels.remove(target_id);
            }
        }
        Ok(id)
    }

    /// Root → `from_id` (default: leaf), every entry kind.
    pub fn branch(&self, from_id: Option<&str>) -> Vec<&SessionEntry> {
        let by_id = index(&self.entries);
        let start = from_id.or(self.leaf_id.as_deref());
        let mut path = vec![];
        let mut cur = start.and_then(|s| by_id.get(s).copied());
        let mut visited = HashSet::new();
        while let Some(e) = cur {
            if !visited.insert(&e.id) {
                break;
            }
            path.push(e);
            cur = e.parent_id.as_deref().and_then(|p| by_id.get(p).copied());
        }
        path.reverse();
        path
    }

    fn leaf_arg(&self) -> Option<Option<&str>> {
        Some(self.leaf_id.as_deref())
    }

    pub fn build_context_entries(&self) -> Vec<&SessionEntry> {
        build_context_entries(&self.entries, self.leaf_arg())
    }

    pub fn build_session_projection(&self) -> SessionProjection {
        build_session_projection(&self.entries, Some(self.leaf_id()))
    }

    pub fn build_session_context(&self) -> SessionContext {
        let mut ctx = build_session_context(&self.entries, self.leaf_arg());
        // 普通无系统消息的分支仍由 Agent 初始化；纯增量必须先补基线再重放、压缩。
        if ctx.messages.iter().any(|m| m.as_system().is_some())
            && !has_base_system_prompt(&ctx.messages)
        {
            if let Some(base) = &self.base_system {
                ctx.messages.insert(0, AgentMessage::System(base.clone()));
            }
        }
        ctx
    }

    pub fn header(&self) -> &SessionHeader {
        &self.header
    }
    pub fn entries(&self) -> &[SessionEntry] {
        &self.entries
    }
    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }

    /// The session as a tree (children sorted oldest first). Orphans become roots.
    pub fn tree(&self) -> Vec<SessionTreeNode> {
        let mut children: HashMap<&str, Vec<&SessionEntry>> = HashMap::new();
        let mut roots: Vec<&SessionEntry> = vec![];
        for e in &self.entries {
            match e.parent_id.as_deref() {
                Some(p) if p != e.id && self.ids.contains(p) => {
                    children.entry(p).or_default().push(e)
                }
                _ => roots.push(e),
            }
        }
        let mut todo: Vec<_> = roots.into_iter().rev().map(|e| (e, None)).collect();
        let mut built = Vec::new();
        while let Some((e, start)) = todo.pop() {
            if let Some(start) = start {
                let label = self.labels.get(&e.id);
                let kids = built.split_off(start);
                built.push(SessionTreeNode {
                    entry: e.clone(),
                    children: kids,
                    label: label.map(|l| l.0.clone()),
                    label_timestamp: label.map(|l| l.1.clone()),
                });
            } else {
                todo.push((e, Some(built.len())));
                if let Some(mut kids) = children.remove(e.id.as_str()) {
                    kids.sort_by_key(|k| iso_to_ms(&k.timestamp).unwrap_or(0));
                    todo.extend(kids.into_iter().rev().map(|k| (k, None)));
                }
            }
        }
        built
    }

    // RPC 的嵌套 JSON 编码器仍使用调用栈，超深历史请用平铺条目读取。
    pub(crate) fn rpc_tree(&self) -> Result<Vec<SessionTreeNode>, String> {
        let tree = self.tree();
        let mut pending: Vec<_> = tree.iter().map(|n| (n, 1)).collect();
        while let Some((node, depth)) = pending.pop() {
            if depth > 128 {
                return Err("Session tree too deep for nested JSON".into());
            }
            pending.extend(node.children.iter().map(|n| (n, depth + 1)));
        }
        Ok(tree)
    }

    // --- branching ------------------------------------------------------------------

    /// Move the leaf to an earlier entry; the next append starts a new branch there.
    pub fn branch_from(&mut self, id: &str) -> Result<(), String> {
        if !self.ids.contains(id) {
            return Err(format!("Entry {id} not found"));
        }
        self.leaf_id = Some(id.into());
        Ok(())
    }

    /// Leaf before any entry: the next append is a new root.
    pub fn reset_leaf(&mut self) {
        self.leaf_id = None;
    }

    /// Branch and record a summary of the abandoned path.
    pub fn branch_with_summary(
        &mut self,
        branch_from_id: Option<&str>,
        summary: &str,
        details: Option<Value>,
        from_hook: Option<bool>,
        usage: Option<Usage>,
    ) -> Result<String, String> {
        if let Some(b) = branch_from_id {
            if !self.ids.contains(b) {
                return Err(format!("Entry {b} not found"));
            }
        }
        let from_id = self.leaf_id.clone().unwrap_or_else(|| "root".into());
        self.append_at(
            branch_from_id.map(String::from),
            EntryKind::BranchSummary {
                from_id,
                summary: summary.into(),
                details,
                usage,
                from_hook,
            },
        )
    }

    /// Replace the session with a new one holding only root → `leaf_id` (labels re-added).
    pub fn create_branched_session(&mut self, leaf_id: &str) -> Result<Option<PathBuf>, String> {
        self.check_saved()?;
        let previous = self.session_file.clone();
        let path: Vec<SessionEntry> = self.branch(Some(leaf_id)).into_iter().cloned().collect();
        if path.is_empty() {
            return Err(format!("Entry {leaf_id} not found"));
        }
        // Labels are tree entries; drop them and re-chain the rest so nothing is orphaned.
        let mut kept: Vec<SessionEntry> = vec![];
        let mut replacement: HashMap<String, String> = HashMap::new();
        let mut pending: Vec<String> = vec![];
        let mut parent: Option<String> = None;
        for mut e in path {
            if matches!(e.kind, EntryKind::Label { .. }) {
                pending.push(e.id.clone());
                continue;
            }
            for l in pending.drain(..) {
                replacement.insert(l, e.id.clone());
            }
            e.parent_id = parent.clone();
            if let EntryKind::Compaction {
                first_kept_entry_id,
                ..
            } = &mut e.kind
            {
                if *first_kept_entry_id != e.id {
                    if let Some(r) = replacement.get(first_kept_entry_id) {
                        *first_kept_entry_id = r.clone();
                    }
                }
            }
            parent = Some(e.id.clone());
            kept.push(e);
        }
        let new_id = create_session_id();
        let ts = now_iso();
        let header = SessionHeader {
            kind: "session".into(),
            version: Some(CURRENT_SESSION_VERSION),
            id: new_id.clone(),
            timestamp: ts.clone(),
            cwd: self.cwd.clone(),
            parent_session: if self.persist {
                previous.map(|p| p.display().to_string())
            } else {
                None
            },
        };
        let mut taken: HashSet<String> = kept.iter().map(|e| e.id.clone()).collect();
        let mut labels: Vec<(String, String, String)> = self
            .labels
            .iter()
            .filter(|(t, _)| taken.contains(*t))
            .map(|(t, (l, ts))| (t.clone(), l.clone(), ts.clone()))
            .collect();
        labels.sort_by(|a, b| a.2.cmp(&b.2));
        let mut parent = kept.last().map(|e| e.id.clone());
        for (target, label, lts) in labels {
            let id = generate_id(&|c| taken.contains(c));
            taken.insert(id.clone());
            kept.push(SessionEntry {
                id: id.clone(),
                parent_id: parent.clone(),
                timestamp: lts,
                kind: EntryKind::Label {
                    target_id: target,
                    label: Some(label),
                },
            });
            parent = Some(id);
        }
        let mut next = Self::in_memory(&self.cwd, Default::default());
        next.persist = self.persist;
        next.session_dir = self.session_dir.clone();
        next.custom_session_dir = self.custom_session_dir.clone();
        next.header = header;
        next.base_system = self.base_system.clone();
        next.wire_fields = kept
            .iter()
            .filter_map(|e| {
                self.wire_fields
                    .get(&e.id)
                    .map(|v| (e.id.clone(), v.clone()))
            })
            .collect();
        next.entries = kept;
        next.session_id = new_id.clone();
        next.build_index();
        if next.persist {
            let file = self
                .session_dir
                .join(format!("{}_{new_id}.jsonl", file_timestamp(&ts)));
            next.session_file = Some(file.clone());
            if next.has_conversation() {
                next.rewrite_file(true)?;
                next.flushed = true;
            } else {
                next.flushed = false;
            }
            *self = next;
            return Ok(Some(file));
        }
        *self = next;
        Ok(None)
    }

    // --- accessors ------------------------------------------------------------------

    pub fn is_persisted(&self) -> bool {
        self.persist
    }
    pub fn cwd(&self) -> &str {
        &self.cwd
    }
    pub fn session_dir(&self) -> &Path {
        &self.session_dir
    }
    pub fn custom_session_dir(&self) -> Option<&Path> {
        self.custom_session_dir.as_deref()
    }
    pub fn session_id(&self) -> &str {
        &self.session_id
    }
    pub fn session_file(&self) -> Option<&Path> {
        self.session_file.as_deref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pi_ai::{AssistantMessage, StopReason};

    fn assistant(text: &str) -> AgentMessage {
        AgentMessage::Assistant(AssistantMessage {
            content: vec![Content::text(text)],
            provider: "faux".into(),
            model: "faux-1".into(),
            stop_reason: StopReason::Stop,
            ..Default::default()
        })
    }

    fn texts(ctx: &SessionContext) -> Vec<String> {
        ctx.messages
            .iter()
            .map(|m| match m {
                AgentMessage::User(u) => u.content.text(),
                AgentMessage::Assistant(a) => a.text(),
                AgentMessage::CompactionSummary(c) => format!("[summary:{}]", c.summary),
                AgentMessage::BranchSummary(c) => format!("[branch:{}]", c.summary),
                other => other.role().to_string(),
            })
            .collect()
    }

    #[test]
    fn header_bom_and_project_collision() {
        let dir = tempfile::tempdir().unwrap();
        let cwd = dir.path().to_string_lossy();
        let path = dir.path().join("one.jsonl");
        let header = serde_json::json!({"type":"session","version":3,"id":"one","timestamp":"2026-01-01T00:00:00Z","cwd":cwd});
        let data = format!("\u{feff}{header}\r\n");
        std::fs::write(&path, &data).unwrap();
        assert_eq!(read_session_header(&path).unwrap().id, "one");
        assert_eq!(SessionManager::list(&cwd, Some(dir.path())).len(), 1);
        assert_eq!(
            SessionManager::find_by_id(&cwd, "one", Some(dir.path())),
            Some(path.clone())
        );
        assert_eq!(
            SessionManager::continue_recent(&cwd, Some(dir.path()))
                .unwrap()
                .session_id(),
            "one"
        );
        assert_eq!(std::fs::read_to_string(path).unwrap(), data);
        let other = dir.path().join("other");
        let other = other.to_str().unwrap();
        assert!(SessionManager::find_by_id(other, "one", Some(dir.path())).is_none());
        assert!(SessionManager::list(other, Some(dir.path())).is_empty());
        assert_eq!(SessionManager::list_all(Some(dir.path())).len(), 1);
        assert_ne!(
            SessionManager::continue_recent(other, Some(dir.path()))
                .unwrap()
                .session_id(),
            "one"
        );
    }

    #[test]
    fn import_publish_does_not_replace_late_destination() {
        let d = tempfile::tempdir().unwrap();
        let mut source = SessionManager::create(
            d.path().to_str().unwrap(),
            Some(d.path()),
            Default::default(),
        )
        .unwrap();
        source
            .append_message(AgentMessage::user("original"))
            .unwrap();
        let src = source.session_file().unwrap();
        let before = std::fs::read(src).unwrap();
        let dest = d.path().join("late.jsonl");
        let (_, tmp) = SessionManager::stage_import(src, &dest, Some(d.path())).unwrap();
        std::fs::write(&dest, b"late").unwrap();
        assert!(tmp.persist_noclobber(&dest).is_err());
        assert_eq!(std::fs::read(dest).unwrap(), b"late");
        assert_eq!(std::fs::read(src).unwrap(), before);
    }

    #[test]
    fn rejects_invalid_memory_id_and_damaged_writable_sessions() {
        assert!(SessionManager::try_in_memory(
            ".",
            NewSessionOptions {
                id: Some("../bad".into()),
                parent_session: None
            }
        )
        .is_err());
        let d = tempfile::tempdir().unwrap();
        let file = d.path().join("bad.jsonl");
        let header = serde_json::json!({"type":"session","version":3,"id":"one","timestamp":"t","cwd":d.path()});
        for row in [
            serde_json::json!({"type":"session_info","id":"a","name":"a","timestamp":"t","parentId":"missing"}),
            serde_json::json!({"type":"compaction","id":"a","timestamp":"t","summary":"s","firstKeptEntryId":"missing"}),
            serde_json::json!({"type":"unknown","id":"a","timestamp":"t"}),
        ] {
            let data = format!("{header}\n{row}");
            std::fs::write(&file, &data).unwrap();
            assert!(SessionManager::open(&file, Some(d.path()), None).is_err());
            assert!(
                SessionManager::fork_from(&file, ".", Some(d.path()), Default::default()).is_err()
            );
            assert_eq!(std::fs::read_to_string(&file).unwrap(), data);
        }
    }

    #[test]
    fn batch_21_session_drops_only_bash_window() {
        let dir = tempfile::tempdir().unwrap();
        let mut sm = SessionManager::create(".", Some(dir.path()), Default::default()).unwrap();
        sm.append_message(AgentMessage::user("go")).unwrap();
        for tool in ["bash", "other"] {
            let msg = serde_json::json!({"role":"toolResult","toolCallId":"t","toolName":tool,"content":[],"details":{"structuredContent":{"output":format!("{tool}-window"),"exit_code":1,"full_output_path":"out"}}});
            sm.append_message(serde_json::from_value(msg).unwrap())
                .unwrap();
        }
        let raw = std::fs::read_to_string(sm.session_file().unwrap()).unwrap();
        assert!(!raw.contains("bash-window"));
        assert!(raw.contains("other-window"));
        assert_eq!(raw.matches("full_output_path").count(), 2);
    }

    #[test]
    fn branch_preserves_optional_wire_fields() {
        let d = tempfile::tempdir().unwrap();
        let mut sm = SessionManager::create(".", Some(d.path()), Default::default()).unwrap();
        let id = sm.append_message(assistant("hello")).unwrap();
        let src = sm.session_file().unwrap().to_owned();
        let mut rows = load_raw_entries(&src);
        let m = &mut rows[1]["message"];
        m["endTurn"] = false.into();
        m["deferred"] = Value::Null;
        m["providerThinkingLevel"] = "high".into();
        m["usage"]["cacheWrite1h"] = 42.into();
        m["usage"]["imageOutput"] = 3.into();
        m["usage"]["cost"]["totalFromProvider"] = false.into();
        std::fs::write(&src, format!("{}\n{}\n", rows[0], rows[1])).unwrap();
        sm.set_session_file(&src).unwrap();
        let dst = sm.create_branched_session(&id).unwrap().unwrap();
        assert_eq!(load_raw_entries(&dst)[1]["message"], rows[1]["message"]);
    }

    #[test]
    fn batch_12_stale_writer_rejects_changed_disk_tail() {
        let dir = tempfile::tempdir().unwrap();
        let mut sm = SessionManager::create(".", Some(dir.path()), Default::default()).unwrap();
        let first = sm.append_message(AgentMessage::user("first")).unwrap();
        let file = sm.session_file().unwrap().to_owned();
        let mut other = SessionManager::open(&file, Some(dir.path()), None).unwrap();
        other.append_message(AgentMessage::user("second")).unwrap();
        let bytes = std::fs::read(&file).unwrap();
        assert!(sm.append_message(AgentMessage::user("stale")).is_err());
        assert_eq!(sm.leaf_id(), Some(first.as_str()));
        assert_eq!(std::fs::read(&file).unwrap(), bytes);
        other.branch_from(&first).unwrap();
        other.append_message(AgentMessage::user("branch")).unwrap();
        assert_eq!(
            SessionManager::open_readonly(&file).unwrap().entries(),
            other.entries()
        );
    }

    #[test]
    fn batch_12_migration_reads_after_acquiring_path_lock() {
        use std::sync::mpsc;
        use std::time::Duration;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("v1.jsonl");
        let lock = std::fs::File::create(dir.path().join("v1.jsonl.lock")).unwrap();
        lock.lock().unwrap();
        let header =
            r#"{"type":"session","id":"x","timestamp":"2025-01-01T00:00:00.000Z","cwd":"/"}"#;
        std::fs::write(&path, header).unwrap();
        let (tx, rx) = mpsc::channel();
        let (ready, started) = mpsc::channel();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                ready.send(()).unwrap();
                tx.send(SessionManager::open(&path, None, Some("/")))
                    .unwrap();
            });
            started.recv().unwrap();
            let before_release = rx.recv_timeout(Duration::from_millis(200));
            let row = r#"{"type":"message","id":"kept","parentId":null,"timestamp":"2025-01-01T00:00:00.000Z","message":{"role":"user","content":"a","timestamp":0}}"#;
            let upgraded = format!("{}\n{row}\n", header.replace("{", "{\"version\":3,"));
            std::fs::write(&path, &upgraded).unwrap();
            lock.unlock().unwrap();
            assert!(matches!(
                before_release,
                Err(mpsc::RecvTimeoutError::Timeout)
            ));
            let mut sm = rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
            assert_eq!(sm.leaf_id(), Some("kept"));
            assert_eq!(std::fs::read_to_string(&path).unwrap(), upgraded);
            sm.append_message(AgentMessage::user("next")).unwrap();
            assert_eq!(
                sm.entries.last().unwrap().parent_id.as_deref(),
                Some("kept")
            );
        });
    }

    #[test]
    fn batch_12_failed_branch_summary_preserves_leaf() {
        let dir = tempfile::tempdir().unwrap();
        let mut sm = SessionManager::create(".", Some(dir.path()), Default::default()).unwrap();
        let first = sm.append_message(AgentMessage::user("first")).unwrap();
        let last = sm.append_message(assistant("last")).unwrap();
        std::fs::remove_file(sm.session_file().unwrap()).unwrap();
        assert!(sm
            .branch_with_summary(Some(&first), "summary", None, None, None)
            .is_err());
        assert_eq!(sm.leaf_id(), Some(last.as_str()));
    }

    #[test]
    fn persists_lazily_and_reloads() {
        let dir = tempfile::tempdir().unwrap();
        let mut sm = SessionManager::create("/tmp", Some(dir.path()), Default::default()).unwrap();
        sm.append_model_change("faux", "faux-1").unwrap();
        sm.append_thinking_level_change("high").unwrap();
        let file = sm.session_file().unwrap().to_path_buf();
        assert!(
            !file.exists(),
            "no file before the first conversation message"
        );
        sm.append_message(AgentMessage::user("hi")).unwrap();
        sm.append_message(assistant("hello")).unwrap();
        assert!(file.exists());
        let lines = std::fs::read_to_string(&file).unwrap().lines().count();
        assert_eq!(lines, 5);

        let re = SessionManager::open(&file, Some(dir.path()), None).unwrap();
        let ctx = re.build_session_context();
        assert_eq!(texts(&ctx), vec!["hi", "hello"]);
        assert_eq!(ctx.thinking_level, "high");
        assert_eq!(ctx.model.unwrap().model_id, "faux-1");
        assert_eq!(re.session_id(), sm.session_id());
    }

    #[test]
    fn branches_compaction_and_edits() {
        let mut sm = SessionManager::in_memory("/tmp", Default::default());
        let u1 = sm.append_message(AgentMessage::user("q1")).unwrap();
        let a1 = sm.append_message(assistant("a1")).unwrap();
        let u2 = sm.append_message(AgentMessage::user("q2")).unwrap();
        sm.append_message(assistant("a2")).unwrap();
        // Branch back to a1 and continue there.
        sm.branch_with_summary(Some(&a1), "tried q2", None, None, None)
            .unwrap();
        sm.append_message(AgentMessage::user("q3")).unwrap();
        assert_eq!(
            texts(&sm.build_session_context()),
            vec!["q1", "a1", "[branch:tried q2]", "q3"]
        );
        // Compaction keeping from u2 on the old branch does not apply here; keep from u1.
        sm.append_compaction("S", Some(&u1), 100, None, None, None)
            .unwrap();
        sm.append_message(assistant("a3")).unwrap();
        assert_eq!(
            texts(&sm.build_session_context()),
            vec!["[summary:S]", "q1", "a1", "[branch:tried q2]", "q3", "a3"]
        );
        sm.append_context_edit(&u1, None).unwrap();
        assert_eq!(texts(&sm.build_session_context())[1], "a1");
        assert!(
            sm.append_context_edit(&u2, None).is_err(),
            "u2 is off-branch"
        );
        assert_eq!(sm.tree().len(), 1);
    }

    #[test]
    fn batch_23_migration_is_atomic_and_export_safe() {
        let d = tempfile::tempdir().unwrap();
        let path = d.path().join("input.jsonl");
        let data =
            "{\"type\":\"session\",\"id\":\"s\",\"cwd\":\".\",\"timestamp\":\"t\"}\n\nfalse\n";
        std::fs::write(&path, data).unwrap();
        assert!(
            crate::export_html::export_from_file(&path.to_string_lossy(), None, d.path())
                .unwrap_err()
                .contains('3')
        );
        assert_eq!(std::fs::read_to_string(&path).unwrap(), data);
        let mut rows = vec![serde_json::json!({"type":"session"}), Value::Null];
        let original = rows.clone();
        assert!(migrate_session_entries(&mut rows).is_err());
        assert_eq!(rows, original);
    }

    #[test]
    fn batch_23_bad_v1_rows_fail_without_modifying_source() {
        let d = tempfile::tempdir().unwrap();
        let src = d.path().join("broken.jsonl");
        for row in ["3", "[]", "null", "true", "\"text\""] {
            let data = format!(
                "{}\n{row}\n",
                serde_json::json!({"type":"session","id":"x","timestamp":"t","cwd":"."})
            );
            std::fs::write(&src, &data).unwrap();
            let error = SessionManager::open_readonly(&src).err().unwrap();
            assert!(error.contains('2'));
            assert!(SessionManager::open(&src, None, None).is_err());
            assert!(
                SessionManager::fork_from(&src, ".", Some(d.path()), Default::default()).is_err()
            );
            assert_eq!(std::fs::read_to_string(&src).unwrap(), data);
        }
    }

    #[tokio::test]
    async fn batch_23_message_listener_never_waits_for_disk_lock() {
        let dir = tempfile::tempdir().unwrap();
        let mut sm = SessionManager::create(".", Some(dir.path()), Default::default()).unwrap();
        sm.append_message(AgentMessage::user("start")).unwrap();
        let path = sm.session_file().unwrap().to_owned();
        let lock = lock_session_path(&path).unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        let holder = std::thread::spawn(move || {
            let released = rx.recv_timeout(std::time::Duration::from_secs(2)).is_ok();
            drop(lock);
            released
        });
        sm.record_message(AgentMessage::user("one"));
        sm.record_message(AgentMessage::user("two"));
        let barrier = sm.save_barrier(false);
        // 单线程 runtime 在锁仍由另一线程持有时能推进计时器；放弃等待不影响写入。
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(20), barrier)
                .await
                .is_err()
        );
        let _ = tx.send(());
        assert!(holder.join().unwrap(), "MessageEnd 在等待锁");
        assert_eq!(sm.entry_count(), 3);
        sm.save_barrier(false).await.unwrap();
        let saved = SessionManager::open_readonly(&path).unwrap();
        assert_eq!(saved.entries, sm.entries);
    }

    #[test]
    fn migrates_v1() {
        let mut raw = vec![
            serde_json::json!({"type":"session","id":"x","timestamp":"2025-01-01T00:00:00.000Z","cwd":"/"}),
            serde_json::json!({"type":"message","timestamp":"2025-01-01T00:00:00.000Z","message":{"role":"user","content":"a","timestamp":0}}),
            serde_json::json!({"type":"compaction","timestamp":"2025-01-01T00:00:00.000Z","summary":"s","firstKeptEntryIndex":1,"tokensBefore":1}),
        ];
        let d = tempfile::tempdir().unwrap();
        let src = d.path().join("v1.jsonl");
        let data = raw
            .iter()
            .map(Value::to_string)
            .collect::<Vec<_>>()
            .join("\n");
        std::fs::write(&src, &data).unwrap();
        let fork =
            SessionManager::fork_from(&src, ".", Some(d.path()), Default::default()).unwrap();
        assert_eq!(std::fs::read_to_string(src).unwrap(), data);
        assert_eq!(fork.entries.len(), 2);
        assert_eq!(
            fork.entries[1].parent_id.as_ref(),
            Some(&fork.entries[0].id)
        );
        assert!(migrate_session_entries(&mut raw).unwrap());
        assert_eq!(raw[0]["version"], 3);
        assert_eq!(raw[2]["firstKeptEntryId"], raw[1]["id"]);
        assert_eq!(raw[2]["parentId"], raw[1]["id"]);
        let e: SessionEntry = serde_json::from_value(raw[2].clone()).unwrap();
        assert_eq!(e.type_name(), "compaction");
    }
}

#[test]
fn failed_switch_keeps_previous_session() {
    let dir = tempfile::tempdir().unwrap();
    let mut sm = SessionManager::create(".", Some(dir.path()), Default::default()).unwrap();
    let before = sm.session_file().unwrap().to_owned();
    let bad = dir.path().join("bad");
    std::fs::write(&bad, "broken").unwrap();
    assert!(sm.set_session_file(&bad).is_err());
    assert_eq!(sm.session_file().unwrap(), before);
    assert_eq!(std::fs::read(&bad).unwrap(), b"broken");
}

#[test]
fn rejects_invalid_links_and_handles_deep_history() {
    use serde_json::json;
    for rows in [
        json!([{"id":"a"},{"id":"a"}]),
        json!([{"id":"a","parentId":"a"}]),
        json!([{"id":"a","parentId":"b"},{"id":"b","parentId":"a"}]),
    ] {
        assert!(validate_links(rows.as_array().unwrap()).is_err());
    }
    let mut sm = SessionManager::in_memory(".", Default::default());
    for _ in 0..10000 {
        sm.append_thinking_level_change("high").unwrap();
    }
    assert_eq!(sm.branch(None).len(), 10000);
    assert_eq!(sm.tree().len(), 1);
    assert!(sm.rpc_tree().is_err());
}
