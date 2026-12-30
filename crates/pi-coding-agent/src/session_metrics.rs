//! 只读会话统计。实现流程
//! 1. 在内存中校验树，先选分支再截取闭区间。压缩前已发生的调用仍要计费。
//! 2. 逐条配对调用和结果，分开统计实际用量、估算上下文和离线试算。
//! 3. 只返回固定类别的汇总，参数、正文、扩展名和原始解析错误不进入报告。
use crate::compaction::estimate_tokens;
use crate::session_manager::{EntryKind, SessionEntry, SessionManager};
use pi_agent::AgentMessage;
use pi_ai::{Content, StopReason, ToolCall, Usage};
use serde::Serialize;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

#[derive(Default)]
pub struct Options {
    pub leaf: Option<String>,
    pub from: Option<String>,
    pub to: Option<String>,
    pub what_if: bool,
    pub telemetry_dir: Option<std::path::PathBuf>,
}

#[derive(Default, Serialize)]
pub struct ToolStats {
    calls: usize,
    errors: usize,
    chars: usize,
    char_percent: f64,
}

#[derive(Default, Serialize)]
pub struct Report {
    pub users: usize,
    pub diagnostics: usize,
    pub unknown_inputs: usize,
    pub codemode_calls: usize,
    pub codemode_covered: usize,
    pub codemode_coverage_percent: Option<f64>,
    pub inner_calls: Option<usize>,
    pub turns: usize,
    pub single_turns: usize,
    pub single_percent: Option<f64>,
    pub length: usize,
    pub errors: usize,
    pub aborted: usize,
    pub outer_calls: usize,
    pub paired_results: usize,
    pub truncated_calls: usize,
    pub executions: Option<usize>,
    pub search_then_read: usize,
    pub consecutive_read: usize,
    pub same_read_args: usize,
    pub overlapping_reads: usize,
    pub unchanged_reads: usize,
    pub failure_text_with_zero_exit: usize,
    pub tools: BTreeMap<&'static str, ToolStats>,
    pub input: u64,
    pub cache_read: u64,
    pub cache_write: u64,
    pub output: u64,
    pub reasoning: u64,
    pub cache_hit_percent: Option<f64>,
    pub cost_usd: f64,
    pub peak: u64,
    pub estimated_peak: u64,
    pub compactions: usize,
    pub active_ms: u64,
    pub what_if: Option<WhatIf>,
}

#[derive(Default, Serialize)]
pub struct WhatIf {
    bash_bytes: usize,
    with_error: usize,
    first_error_kept: usize,
    read_chars: usize,
    // 每次压缩一个估算值。缺少费用、下轮用量或没有正节省时为 null。
    payback_turns: Vec<Option<f64>>,
}

fn percent(n: u64, total: u64) -> Option<f64> {
    (total > 0).then(|| 100.0 * n as f64 / total as f64)
}

impl Report {
    pub(crate) fn add_usage(&mut self, u: &Usage) -> Result<(), String> {
        let add = |a: u64, b: u64| a.checked_add(b).ok_or("用量超出统计范围");
        self.input = add(self.input, u.input)?;
        self.cache_read = add(self.cache_read, u.cache_read)?;
        self.cache_write = add(self.cache_write, u.cache_write)?;
        self.output = add(self.output, u.output)?;
        self.reasoning = add(self.reasoning, u.reasoning.unwrap_or(0))?;
        self.cost_usd += u.cost.total;
        if !self.cost_usd.is_finite() {
            return Err("费用超出统计范围".into());
        }
        let total = add(add(self.input, self.cache_read)?, self.cache_write)?;
        add(total, self.output)?;
        self.cache_hit_percent = percent(self.cache_read, total);
        Ok(())
    }
}

fn category(name: &str) -> &'static str {
    [
        "read",
        "bash",
        "edit",
        "write",
        "grep",
        "find",
        "ls",
        "codemode",
        "apply_patch",
    ]
    .into_iter()
    .find(|n| *n == name)
    .unwrap_or("other")
}

fn is_search(t: &ToolCall) -> bool {
    t.name == "grep"
        || (t.name == "bash"
            && t.arguments["command"].as_str().is_some_and(|s| {
                s.split(|c: char| !c.is_alphanumeric() && c != '_')
                    .any(|word| matches!(word, "rg" | "grep"))
            }))
}

// 按整行头尾各 100 行、6 KiB 模拟。只比较可见正文，不声称能还原已截断的日志。
fn simulate_bash(text: &str, w: &mut WhatIf) {
    let mut head = 0;
    let mut tail = text.len();
    if text.len() > 12288 || text.lines().count() > 200 {
        for line in text.split_inclusive('\n').take(100) {
            if head + line.len() > 6144 {
                break;
            }
            head += line.len();
        }
        for line in text[head..].split_inclusive('\n').rev().take(100) {
            if text.len() - tail + line.len() > 6144 {
                break;
            }
            tail -= line.len();
        }
        w.bash_bytes += tail - head;
    } else {
        head = tail;
    }
    let mut start = 0;
    for line in text.split_inclusive('\n') {
        let end = start + line.len();
        if ["error[E", "error:", "test result: FAILED", "panicked at"]
            .iter()
            .any(|s| line.contains(s))
        {
            w.with_error += 1;
            w.first_error_kept += usize::from(end <= head || start >= tail);
            break;
        }
        start = end;
    }
}

#[derive(Default)]
struct Reads<'a> {
    visible: HashMap<&'a str, Vec<(u64, u64, &'a str)>>,
    before_compaction: HashSet<(&'a str, u64, u64, &'a str)>,
}

impl<'a> Reads<'a> {
    fn observe(&mut self, call: &'a ToolCall, text: &'a str, r: &mut Report) -> bool {
        let Some(path) = call.arguments["path"].as_str() else {
            return false;
        };
        let start = call.arguments["offset"].as_u64().unwrap_or(1).max(1);
        let limit = call.arguments["limit"].as_u64().unwrap_or(u64::MAX);
        let end = start.saturating_add(limit.min(text.lines().count() as u64));
        let previous = self.visible.entry(path).or_default();
        let mut overlap = false;
        let mut same = false;
        previous.retain(|&(s, l, old)| {
            let old_end = s.saturating_add(l.min(old.lines().count() as u64));
            overlap |= start < old_end && s < end;
            let exact = start == s && l == limit;
            same |= exact && old == text;
            !exact
        });
        r.overlapping_reads += usize::from(overlap);
        if same {
            r.unchanged_reads += 1;
            if let Some(w) = &mut r.what_if {
                w.read_chars += text.chars().count();
            }
        }
        previous.push((start, limit, text));
        self.before_compaction.remove(&(path, start, limit, text))
    }

    fn compact(&mut self) {
        self.before_compaction.clear();
        for (p, spans) in self.visible.drain() {
            self.before_compaction
                .extend(spans.into_iter().map(|(s, l, t)| (p, s, l, t)));
        }
    }
}

// 用压缩后首次有效响应估算重建费用。缺少摘要费用时不能单凭重建开销推算回本点。
struct Compression {
    before: u64,
    summary_cost: Option<f64>,
    rebuild_tokens: u64,
    next: Option<(u64, f64, f64)>,
    reread_tokens: u64,
}
impl Compression {
    fn payback(&self) -> Option<f64> {
        let (after, input_rate, cache_rate) = self.next?;
        let saved = self.before.saturating_sub(after) as f64 * cache_rate;
        if saved <= 0. || input_rate <= 0. {
            return None;
        }
        let overhead = self.summary_cost?
            + (self.rebuild_tokens as f64 + self.reread_tokens as f64) * input_rate;
        Some((overhead / saved).ceil())
    }
}

/// 只统计选中分支的闭区间，省略边界表示从根开始或到叶结束。
pub fn summarize(path: &Path, options: &Options) -> Result<Report, String> {
    let sm = SessionManager::open_for_metrics(path)
        .map_err(|_| "无法读取会话，请检查文件、格式和条目引用")?;
    let branch = sm.branch(options.leaf.as_deref());
    if branch.is_empty() && options.leaf.is_some() {
        return Err("指定分支不存在".into());
    }
    let index = |id: &str| {
        branch
            .iter()
            .position(|e| e.id == id)
            .ok_or("区间端点不在所选分支")
    };
    let from = options.from.as_deref().map(index).transpose()?.unwrap_or(0);
    let to = options
        .to
        .as_deref()
        .map(index)
        .transpose()?
        .map_or(branch.len(), |n| n + 1);
    if from >= to && !branch.is_empty() {
        return Err("区间起点晚于终点".into());
    }
    let evidence = options
        .telemetry_dir
        .as_deref()
        .and_then(|dir| codemode_counts(dir, sm.session_id()))
        .unwrap_or_default();
    analyze(&branch[from..to], options.what_if, &evidence)
}

// 文件名和外层调用必须同时匹配。截断、重复结束或计数不一致的证据不参与推算。
fn codemode_counts(dir: &Path, session: &str) -> Option<HashMap<String, usize>> {
    use std::io::BufRead;
    if session.is_empty()
        || !session
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
    {
        return None;
    }
    let file = std::fs::File::open(dir.join(format!("{session}.jsonl"))).ok()?;
    let mut rows = HashMap::new();
    for line in std::io::BufReader::new(file).lines() {
        let row: serde_json::Value = serde_json::from_str(&line.ok()?).ok()?;
        let kind = row["type"].as_str()?;
        if !matches!(kind, "codemode_inner" | "codemode_end") {
            continue;
        }
        let id = row["outerCallId"].as_str()?;
        let (count, end, invalid) = rows.entry(id.to_owned()).or_insert((0usize, None, false));
        *invalid |= end.is_some() || id.is_empty();
        if kind == "codemode_inner" {
            *count += 1;
            *invalid |= row["isError"].as_bool() != Some(false);
        } else {
            *end = Some(usize::try_from(row["count"].as_u64()?).ok()?);
        }
    }
    Some(
        rows.into_iter()
            .filter_map(|(id, (count, end, invalid))| {
                (!invalid && end == Some(count)).then_some((id, count))
            })
            .collect(),
    )
}

fn analyze(
    entries: &[&SessionEntry],
    what_if: bool,
    evidence: &HashMap<String, usize>,
) -> Result<Report, String> {
    let mut r = Report {
        what_if: what_if.then(WhatIf::default),
        ..Report::default()
    };
    let mut pending = HashMap::new();
    let mut codemode_ids = HashSet::new();
    let mut covered = HashMap::new();
    let mut reads = Reads::default();
    let mut read_requests = HashSet::new();
    let (mut was_read, mut was_search) = (false, false);
    let mut estimate = 0;
    let mut previous_time: Option<i64> = None;
    let mut incomplete = false;
    let mut compactions: Vec<Compression> = Vec::new();
    let mut last_input = 0;
    for e in entries {
        let time = chrono::DateTime::parse_from_rfc3339(&e.timestamp)
            .ok()
            .map(|t| t.timestamp_millis());
        let user = matches!(e.message(), Some(AgentMessage::User(_)));
        if let (Some(a), Some(b)) = (previous_time, time) {
            if !user {
                r.active_ms += b.saturating_sub(a).max(0) as u64;
            }
        }
        previous_time = time;
        match &e.kind {
            EntryKind::Message {
                message: AgentMessage::Assistant(m),
            } => {
                r.turns += 1;
                r.add_usage(&m.usage)?;
                r.length += usize::from(m.stop_reason == StopReason::Length);
                r.errors += usize::from(m.stop_reason == StopReason::Error);
                r.aborted += usize::from(m.stop_reason == StopReason::Aborted);
                estimate = m.usage.context_tokens();
                r.peak = r.peak.max(estimate);
                if let Some(c) = compactions.last_mut() {
                    let u = &m.usage;
                    if c.next.is_none() && estimate > 0 {
                        let price = u.cost.input / u.input.max(1) as f64;
                        let cached = if u.cache_read > 0 {
                            u.cost.cache_read / u.cache_read as f64
                        } else {
                            pi_ai::models::get_model(&m.provider, &m.model)
                                .map_or(0., |model| model.cost.cache_read / 1e6)
                        };
                        c.rebuild_tokens = u.input.saturating_sub(last_input);
                        c.next = Some((estimate, price, cached));
                    }
                }
                last_input = m.usage.input;
                let calls = m.tool_calls();
                let read = !calls.is_empty() && calls.iter().all(|t| t.name == "read");
                r.search_then_read += usize::from(was_search && read);
                r.consecutive_read += usize::from(was_read && read);
                was_search = calls.iter().any(|t| is_search(t));
                was_read = read;
                r.single_turns += usize::from(calls.len() == 1);
                r.outer_calls += calls.len();
                for call in calls {
                    if call.name == "read" {
                        let args = &call.arguments;
                        let key = (
                            args["path"].as_str(),
                            args["offset"].as_u64(),
                            args["limit"].as_u64(),
                        );
                        r.same_read_args += usize::from(!read_requests.insert(key));
                    }
                    r.tools.entry(category(&call.name)).or_default().calls += 1;
                    let truncated = m.stop_reason == StopReason::Length;
                    r.truncated_calls += usize::from(truncated);
                    if !truncated && call.name == "codemode" {
                        r.codemode_calls += 1;
                        if !codemode_ids.insert(&call.id) {
                            incomplete = true;
                            covered.insert(&call.id, None);
                        }
                    }
                    incomplete |= pending
                        .insert(call.id.as_str(), (call, truncated))
                        .is_some();
                }
            }
            EntryKind::Message {
                message: msg @ AgentMessage::ToolResult(t),
            } => {
                estimate = estimate.saturating_add(estimate_tokens(msg));
                let Some((call, truncated)) = pending.remove(t.tool_call_id.as_str()) else {
                    continue;
                };
                if call.name != t.tool_name {
                    incomplete = true;
                    continue;
                }
                r.paired_results += 1;
                let tool = r.tools.entry(category(&call.name)).or_default();
                tool.errors += usize::from(t.is_error);
                for text in t.content.iter().filter_map(Content::as_text) {
                    tool.chars += text.chars().count();
                }
                if truncated {
                    continue;
                }
                incomplete |= t.is_error;
                if call.name == "codemode" && !t.is_error {
                    covered
                        .entry(&call.id)
                        .or_insert_with(|| evidence.get(&call.id).copied());
                }
                let text = t
                    .content
                    .first()
                    .and_then(Content::as_text)
                    .unwrap_or_default();
                match call.name.as_str() {
                    "read" if !t.is_error && t.content.len() == 1 && !text.is_empty() => {
                        if reads.observe(call, text, &mut r) {
                            if let Some(c) = compactions.last_mut() {
                                c.reread_tokens += estimate_tokens(msg);
                            }
                        }
                    }
                    "bash" => {
                        if t.details
                            .as_ref()
                            .and_then(|d| d.pointer("/structuredContent/exit_code"))
                            .and_then(|v| v.as_i64())
                            == Some(0)
                            && text.contains("test result: FAILED")
                        {
                            r.failure_text_with_zero_exit += 1;
                        }
                        if let Some(w) = &mut r.what_if {
                            simulate_bash(text, w);
                        }
                        reads.visible.clear();
                    }
                    "read" | "grep" | "find" | "ls" => {}
                    _ => reads.visible.clear(),
                }
            }
            EntryKind::Message {
                message: AgentMessage::Custom(m),
            } if m.custom_type == "pi-rs:batch-diagnostics" => r.diagnostics += 1,
            EntryKind::CustomMessage { custom_type, .. }
                if custom_type == "pi-rs:batch-diagnostics" =>
            {
                r.diagnostics += 1
            }
            EntryKind::Message {
                message: AgentMessage::User(m),
            } => {
                if m.content.text().starts_with("[Batch diagnostics ") {
                    r.unknown_inputs += 1;
                } else {
                    r.users += 1;
                }
                was_read = false;
                was_search = false;
            }
            EntryKind::Compaction {
                usage,
                tokens_before,
                ..
            } => {
                r.compactions += 1;
                if let Some(u) = usage {
                    r.add_usage(u)?;
                }
                reads.compact();
                if what_if {
                    compactions.push(Compression {
                        before: *tokens_before,
                        summary_cost: usage.as_ref().map(|u| u.cost.total).filter(|v| *v > 0.),
                        rebuild_tokens: 0,
                        next: None,
                        reread_tokens: 0,
                    });
                }
            }
            EntryKind::Usage { usage, .. } => r.add_usage(usage)?,
            EntryKind::BranchSummary { usage, .. } => {
                if let Some(u) = usage {
                    r.add_usage(u)?;
                }
                reads = Reads::default();
            }
            EntryKind::ContextEdit { .. } => reads = Reads::default(),
            _ => {}
        }
        r.estimated_peak = r.estimated_peak.max(estimate);
    }
    r.codemode_covered = covered.values().flatten().count();
    let inner = covered.values().flatten().sum::<usize>();
    r.codemode_coverage_percent = percent(r.codemode_covered as u64, r.codemode_calls as u64);
    if r.codemode_covered == r.codemode_calls {
        r.inner_calls = Some(inner);
        r.executions = (!incomplete && pending.is_empty())
            .then_some(r.outer_calls - r.truncated_calls - r.codemode_calls + inner);
    }
    r.single_percent = percent(r.single_turns as u64, r.turns as u64);
    let total = r.tools.values().map(|t| t.chars).sum::<usize>();
    for t in r.tools.values_mut() {
        t.char_percent = percent(t.chars as u64, total as u64).unwrap_or(0.);
    }
    if let Some(w) = &mut r.what_if {
        w.payback_turns = compactions.iter().map(Compression::payback).collect();
    }
    Ok(r)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::fs;

    fn sample(rows: &[serde_json::Value]) -> tempfile::NamedTempFile {
        let file = tempfile::NamedTempFile::new().unwrap();
        let mut text=String::from("{\"type\":\"session\",\"version\":3,\"id\":\"test\",\"timestamp\":\"2026-01-01T00:00:00Z\"}\n");
        for row in rows {
            let mut row = row.clone();
            row["timestamp"] = json!("2026-01-01T00:00:01Z");
            text.push_str(&row.to_string());
            text.push('\n');
        }
        fs::write(file.path(), text).unwrap();
        file
    }

    fn assistant(id: &str, parent: Option<&str>, tool: &str, reason: &str) -> serde_json::Value {
        json!({"type":"message","id":id,"parentId":parent,"message":{
        "role":"assistant","api":"faux","provider":"faux","model":"demo","stopReason":reason,
        "usage":{"input":10,"cacheRead":90,"output":5,"reasoning":2},
        "content":[{"type":"toolCall","id":id,"name":tool,"arguments":{"path":"BODY_PRIVATE","command":"rg BODY_PRIVATE","limit":3}}]}})
    }

    fn result(id: &str, parent: &str, tool: &str, text: &str) -> serde_json::Value {
        json!({"type":"message","id":id,"parentId":parent,"message":{"role":"toolResult","toolCallId":parent,"toolName":tool,"content":[{"type":"text","text":text}]}})
    }

    #[test]
    fn codemode_requires_matching_complete_evidence_and_separates_diagnostics() {
        let file = sample(&[
            assistant("a", None, "codemode", "toolUse"),
            result("b", "a", "codemode", "ok"),
            json!({"type":"custom_message","id":"c","parentId":"b","customType":"pi-rs:batch-diagnostics","content":"ok"}),
            json!({"type":"message","id":"d","parentId":"c","message":{"role":"user","content":"[Batch diagnostics passed: test]"}}),
            json!({"type":"message","id":"e","parentId":"d","message":{"role":"user","content":"hi"}}),
        ]);
        let dir = tempfile::tempdir().unwrap();
        let o = Options {
            telemetry_dir: Some(dir.path().to_owned()),
            ..Default::default()
        };
        let report = || summarize(file.path(), &o).unwrap();
        let row = json!({"type":"codemode_inner","outerCallId":"a","isError":false});
        let end = json!({"type":"codemode_end","outerCallId":"a","count":2});
        let path = dir.path().join("test.jsonl");
        fs::write(
            dir.path().join("other.jsonl"),
            format!("{row}\n{row}\n{end}"),
        )
        .unwrap();
        assert_eq!(report().inner_calls, None);
        fs::write(&path, format!("{row}\n{end}")).unwrap();
        assert_eq!(report().executions, None);
        fs::write(&path, format!("{row}\n{row}\n{end}")).unwrap();
        let r = report();
        assert_eq!(
            (
                r.outer_calls,
                r.executions,
                r.inner_calls,
                r.codemode_covered
            ),
            (1, Some(2), Some(2), 1)
        );
        assert_eq!((r.users, r.diagnostics, r.unknown_inputs), (1, 1, 1));
        fs::write(&path, format!("{row}\n{row}\n{end}\n{end}")).unwrap();
        assert_eq!(report().executions, None);
    }

    #[test]
    fn interval_counts_raw_branch_once_without_rewriting_history() {
        let file = sample(&[
            assistant("a", None, "read", "toolUse"),
            result("b", "a", "read", "BODY_PRIVATE"),
            assistant("c", Some("b"), "codemode", "toolUse"),
            result("d", "c", "codemode", "BODY_PRIVATE"),
            json!({"type":"compaction","id":"e","parentId":"d","firstKeptEntryId":"c","summary":"BODY_PRIVATE","usage":{"input":30,"output":4}}),
            assistant("f", Some("e"), "BODY_PRIVATE", "length"),
            result("g", "f", "BODY_PRIVATE", "BODY_PRIVATE"),
            assistant("h", Some("b"), "read", "toolUse"),
        ]);
        let original = fs::read(file.path()).unwrap();
        let mut o = Options {
            leaf: Some("g".into()),
            from: Some("c".into()),
            ..Default::default()
        };
        let r = summarize(file.path(), &o).unwrap();
        assert_eq!(
            (r.turns, r.outer_calls, r.paired_results, r.truncated_calls),
            (2, 2, 2, 1)
        );
        assert_eq!(
            (r.input, r.cache_read, r.output, r.reasoning, r.peak),
            (50, 180, 14, 4, 105)
        );
        assert_eq!(r.executions, None);
        assert!(!serde_json::to_string(&r).unwrap().contains("BODY_PRIVATE"));
        o.to = Some("c".into());
        assert_eq!(summarize(file.path(), &o).unwrap().turns, 1);
        o.to = Some("h".into());
        assert!(summarize(file.path(), &o).is_err());
        o.to = Some("a".into());
        assert!(summarize(file.path(), &o).is_err());
        assert_eq!(original, fs::read(file.path()).unwrap());
    }

    #[test]
    fn refuses_missing_corrupt_and_disconnected_rows() {
        let file = sample(&[assistant("a", Some("missing"), "read", "toolUse")]);
        let check = || summarize(file.path(), &Options::default()).is_err();
        assert!(check());
        let header = fs::read_to_string(file.path()).unwrap();
        fs::write(
            file.path(),
            format!("{}\ninvalid\n", header.lines().next().unwrap()),
        )
        .unwrap();
        assert!(check());
        let name = file.path().to_owned();
        drop(file);
        assert!(summarize(&name, &Options::default()).is_err());
        assert!(!name.exists());
    }

    #[test]
    fn empty_read_is_still_a_request_but_not_a_saving() {
        let file = sample(&[
            assistant("a", None, "read", "toolUse"),
            result("b", "a", "read", ""),
            assistant("c", Some("b"), "read", "toolUse"),
            result("d", "c", "read", "变化了"),
        ]);
        let r = summarize(file.path(), &Options::default()).unwrap();
        assert_eq!((r.same_read_args, r.unchanged_reads), (1, 0));
    }

    #[test]
    fn missing_summary_cost_is_not_free_and_other_usage_counts_once() {
        let mut next = assistant("c", Some("b"), "read", "toolUse");
        next["message"]["usage"]["cost"] = json!({"input":0.01,"cacheRead":0.009,"total":0.019});
        let rows = [
            json!({"type":"usage","id":"a","parentId":null,"provider":"faux","model":"demo","kind":"other","usage":{"output":1}}),
            json!({"type":"compaction","id":"b","parentId":"a","firstKeptEntryId":"b","summary":"x","tokensBefore":205}),
            next,
            json!({"type":"branch_summary","id":"d","parentId":"c","fromId":"a","summary":"x","usage":{"output":2}}),
        ];
        let o = Options {
            what_if: true,
            ..Default::default()
        };
        let r = summarize(sample(&rows).path(), &o).unwrap();
        assert_eq!(r.output, 8);
        assert_eq!(r.what_if.unwrap().payback_turns, vec![None]);
        let mut priced = rows;
        priced[1]["usage"] = json!({"input":60,"cost":{"total":0.015}});
        let r = summarize(sample(&priced).path(), &o).unwrap();
        assert_eq!(r.what_if.unwrap().payback_turns, vec![Some(3.)]);
    }

    #[test]
    fn counts_search_and_simulates_only_visible_unchanged_reads() {
        let big = format!("error[E0100]\n{}test result: FAILED", "正文\n".repeat(300));
        let file = sample(&[
            assistant("a", None, "bash", "toolUse"),
            result("b", "a", "bash", &big),
            assistant("c", Some("b"), "read", "toolUse"),
            result("d", "c", "read", "中文"),
            assistant("e", Some("d"), "read", "toolUse"),
            result("f", "e", "read", "中文"),
            assistant("g", Some("f"), "edit", "toolUse"),
            result("h", "g", "edit", "ok"),
            assistant("i", Some("h"), "read", "toolUse"),
            result("j", "i", "read", "中文"),
        ]);
        let r = summarize(
            file.path(),
            &Options {
                what_if: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            (r.search_then_read, r.consecutive_read, r.same_read_args),
            (1, 1, 2)
        );
        let w = r.what_if.unwrap();
        assert_eq!((w.read_chars, w.first_error_kept), (2, 1));
        assert!(w.bash_bytes > 0);
    }
}
