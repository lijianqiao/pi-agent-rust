//! 缓存前缀下降归因、Codemode 内部执行计数与无进展停滞观测。实现流程：
//! 1. `CacheTelemetry` 仅在 `experimental.cacheTelemetry == true` 时启用，在进程内保存系统段/工具指纹，
//!    每次响应后将脱敏计数与缓存下降归因追加写入 `<agent_dir>/telemetry/<session_id>.jsonl`，绝不改动模型上下文。
//! 2. `Codemode` 桥接调用底层工具时，可选记录 `(outerCallId, toolCategory, isError)`，不保存任何参数或正文。
//! 3. `StallTracker` 由 `experimental.stallHints` 独立控制，仅当同一调用和结果在无文件修改推进下连续重复 3 次时给出温和提示，
//!    自动豁免 `read` 递增分页与“失败→修改→重测”的正常修复闭环。

use crate::settings::SharedSettings;
use pi_agent::AgentContext;
use pi_ai::{AssistantMessage, Model, ThinkingLevel};
use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

const LONG_IDLE_GAP_MS: i64 = 5 * 60 * 1000;
const STALL_THRESHOLD: usize = 3;

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheDropReason {
    Compaction,
    ContextEdit,
    LongIdleGap,
    ModelOrThinkingChange,
    SystemSectionChanged,
    ToolListChanged,
    UnexplainedDrop,
}

#[derive(Debug, Clone)]
struct RequestFingerprint {
    system_sections: BTreeMap<String, String>,
    tools_hash: String,
    model_key: String,
    thinking_level: String,
    timestamp_ms: i64,
}

#[derive(Default)]
struct TelemetryState {
    last_request: Option<RequestFingerprint>,
    pending_changes: Vec<CacheDropReason>,
    pending_changed_sections: Vec<String>,
    last_reusable_input: Option<u64>,
    saw_compaction: bool,
    saw_context_edit: bool,
}

pub struct CacheTelemetry {
    settings: Arc<SharedSettings>,
    file_path: PathBuf,
    state: Mutex<TelemetryState>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct TurnTelemetryRow {
    #[serde(rename = "type")]
    kind: &'static str,
    ts: i64,
    input: u64,
    cache_read: u64,
    cache_write: u64,
    output: u64,
    reasoning: u64,
    stop_reason: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_drop_reason: Option<CacheDropReason>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    changed_sections: Vec<String>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct CodemodeInnerRow<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    ts: i64,
    outer_call_id: &'a str,
    tool_category: &'static str,
    is_error: bool,
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

fn tool_category(name: &str) -> &'static str {
    match name {
        "read" => "read",
        "bash" => "bash",
        "edit" => "edit",
        "write" => "write",
        "grep" => "grep",
        "find" => "find",
        "ls" => "ls",
        "codemode" => "codemode",
        "apply_patch" => "apply_patch",
        _ => "other",
    }
}

fn fingerprint_request(
    context: &AgentContext,
    model: &Model,
    thinking: ThinkingLevel,
    now_ms: i64,
) -> RequestFingerprint {
    let mut sections = BTreeMap::new();
    let systems: Vec<&pi_ai::SystemMessage> = context
        .messages
        .iter()
        .filter_map(|m| m.as_system())
        .collect();
    if let Some(current_sys) =
        pi_ai::transcript::get_current_system_message(systems.iter().copied())
    {
        if let Some(map) = &current_sys.sections {
            for (k, v) in map {
                if let Some(text) = v {
                    sections.insert(k.clone(), sha256_hex(text.as_bytes()));
                }
            }
        }
        let content = current_sys.content.text();
        if !content.is_empty() {
            // 正文和名为 content 的段落也必须分别参与比较。
            let mut key = String::from("content");
            while sections.contains_key(&key) {
                key.insert(0, '#');
            }
            sections.insert(key, sha256_hex(content.as_bytes()));
        }
    }
    let tools_json: Vec<_> = context.tools.iter().map(|t| t.to_tool()).collect();
    let tools_bytes = serde_json::to_vec(&tools_json).unwrap_or_default();
    RequestFingerprint {
        system_sections: sections,
        tools_hash: sha256_hex(&tools_bytes),
        model_key: format!("{}/{}", model.provider, model.id),
        thinking_level: thinking.as_str().to_string(),
        timestamp_ms: now_ms,
    }
}

impl CacheTelemetry {
    pub fn new(
        settings: Arc<SharedSettings>,
        agent_dir: &std::path::Path,
        session_id: &str,
    ) -> Self {
        let safe_id: String = session_id
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let file_path = agent_dir.join("telemetry").join(format!("{safe_id}.jsonl"));
        Self {
            settings,
            file_path,
            state: Mutex::new(TelemetryState::default()),
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.settings.read().experimental_cache_telemetry()
    }

    pub fn file_path(&self) -> &std::path::Path {
        &self.file_path
    }

    pub fn note_compaction(&self) {
        if !self.is_enabled() {
            return;
        }
        self.state.lock().unwrap().saw_compaction = true;
    }

    pub fn note_context_edit(&self) {
        if !self.is_enabled() {
            return;
        }
        self.state.lock().unwrap().saw_context_edit = true;
    }

    /// 每次模型请求发出前在进程内记录前缀指纹并比对变化类别；关闭时完全空操作。
    pub fn before_request(&self, context: &AgentContext, model: &Model, thinking: ThinkingLevel) {
        if !self.is_enabled() {
            return;
        }
        let now = chrono::Utc::now().timestamp_millis();
        self.before_request_at(context, model, thinking, now);
    }

    fn before_request_at(
        &self,
        context: &AgentContext,
        model: &Model,
        thinking: ThinkingLevel,
        now_ms: i64,
    ) {
        let fp = fingerprint_request(context, model, thinking, now_ms);
        let mut st = self.state.lock().unwrap();
        st.pending_changes.clear();
        st.pending_changed_sections.clear();
        if st.saw_compaction {
            st.pending_changes.push(CacheDropReason::Compaction);
            st.saw_compaction = false;
        }
        if st.saw_context_edit {
            st.pending_changes.push(CacheDropReason::ContextEdit);
            st.saw_context_edit = false;
        }
        if let Some(prev) = st.last_request.take() {
            if now_ms.saturating_sub(prev.timestamp_ms) >= LONG_IDLE_GAP_MS {
                st.pending_changes.push(CacheDropReason::LongIdleGap);
            }
            if prev.model_key != fp.model_key || prev.thinking_level != fp.thinking_level {
                st.pending_changes
                    .push(CacheDropReason::ModelOrThinkingChange);
            }
            if prev.system_sections != fp.system_sections {
                st.pending_changes
                    .push(CacheDropReason::SystemSectionChanged);
                for key in prev.system_sections.keys().chain(fp.system_sections.keys()) {
                    if prev.system_sections.get(key) != fp.system_sections.get(key)
                        && !st.pending_changed_sections.contains(key)
                    {
                        st.pending_changed_sections.push(key.clone());
                    }
                }
            }
            if prev.tools_hash != fp.tools_hash {
                st.pending_changes.push(CacheDropReason::ToolListChanged);
            }
        }
        st.last_request = Some(fp);
    }

    /// 收到模型回复后对比缓存读与上一轮可复用输入，仅在显式开启时追加脱敏 JSONL 行。
    pub fn after_response(&self, msg: &AssistantMessage) {
        if !self.is_enabled() {
            return;
        }
        let u = &msg.usage;
        let total_input = u.input + u.cache_read + u.cache_write;
        let mut st = self.state.lock().unwrap();
        let mut drop_reason = None;
        let mut changed_sections = Vec::new();
        if let Some(prev_reusable) = st.last_reusable_input {
            // 仅当上一轮前缀足够大（>= 1024 token）且本轮缓存读显著低于可复用输入（< 70%）时归因。
            if prev_reusable >= 1024 && total_input > 0 && u.cache_read * 10 < prev_reusable * 7 {
                drop_reason = st
                    .pending_changes
                    .first()
                    .cloned()
                    .or(Some(CacheDropReason::UnexplainedDrop));
                changed_sections = st.pending_changed_sections.clone();
            }
        }
        if total_input > 0 {
            st.last_reusable_input = Some(u.context_tokens());
        }
        st.pending_changes.clear();
        st.pending_changed_sections.clear();
        drop(st);

        let row = TurnTelemetryRow {
            kind: "turn",
            ts: chrono::Utc::now().timestamp_millis(),
            input: u.input,
            cache_read: u.cache_read,
            cache_write: u.cache_write,
            output: u.output,
            reasoning: u.reasoning.unwrap_or(0),
            stop_reason: format!("{:?}", msg.stop_reason).to_ascii_lowercase(),
            cache_drop_reason: drop_reason,
            changed_sections,
        };
        self.append_line(&row);
    }

    /// 在 Codemode 桥接处按外层调用 ID 关联底层工具类别计数，不采集参数或正文。
    pub fn record_codemode_inner_call(&self, outer_call_id: &str, tool_name: &str, is_error: bool) {
        if !self.is_enabled() {
            return;
        }
        let row = CodemodeInnerRow {
            kind: "codemode_inner",
            ts: chrono::Utc::now().timestamp_millis(),
            outer_call_id,
            tool_category: tool_category(tool_name),
            is_error,
        };
        self.append_line(&row);
    }

    // 仅在外层成功结束时写汇总。没有结束记录时，离线统计不能把缺失当作零。
    pub(crate) fn finish_codemode(&self, outer_id: &str, count: usize) {
        if self.is_enabled() {
            self.append_line(
                &serde_json::json!({"type":"codemode_end","outerCallId":outer_id,"count":count}),
            );
        }
    }

    fn append_line<T: Serialize>(&self, row: &T) {
        let Ok(line) = serde_json::to_string(row) else {
            return;
        };
        if let Some(parent) = self.file_path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if let Ok(mut f) = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.file_path)
        {
            let _ = writeln!(f, "{line}");
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct StallKey {
    tool_name: String,
    args_hash: String,
    is_error: bool,
    outcome_hash: String,
    generation: u64,
}

#[derive(Default)]
struct StallState {
    last: Option<StallKey>,
    streak: usize,
}

/// 无进展停滞观测器（由 `experimental.stallHints` 独立控制，不写任何磁盘日志）。
#[derive(Default)]
pub struct StallTracker {
    state: Mutex<StallState>,
}

impl StallTracker {
    pub fn new() -> Self {
        Self::default()
    }

    /// 观察一次工具调用结果；仅在相同调用、相同结果且无文件改动推进连续出现 3 次时返回温和提示。
    pub fn observe(
        &self,
        tool_name: &str,
        args: &Value,
        outcome_text: &str,
        is_error: bool,
        generation: u64,
    ) -> Option<&'static str> {
        let mut st = self.state.lock().unwrap();

        // 指纹包含完整参数。翻页时 offset 改变，自然中断旧序列并将新页计为第 1 次。

        let key = StallKey {
            tool_name: tool_name.to_string(),
            args_hash: sha256_hex(serde_json::to_string(args).unwrap_or_default().as_bytes()),
            is_error,
            outcome_hash: sha256_hex(outcome_text.as_bytes()),
            generation,
        };
        if st.last.as_ref() == Some(&key) {
            st.streak += 1;
        } else {
            st.last = Some(key);
            st.streak = 1;
        }
        if st.streak >= STALL_THRESHOLD && st.streak.is_multiple_of(STALL_THRESHOLD) {
            Some("[Stall hint: The same tool call and result have repeated 3 times without file changes or diagnostic progress. Stop repeating the same call; inspect the root cause or try a different approach.]")
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::SettingsManager;
    use pi_agent::AgentMessage;
    use pi_ai::{MessageContent, SystemMessage, Usage};
    use serde_json::json;

    fn sys_msg(section_name: &str, body: &str) -> AgentMessage {
        let mut s = SystemMessage {
            content: MessageContent::Text(String::new()),
            sections: Some(
                [(section_name.to_string(), Some(body.to_string()))]
                    .into_iter()
                    .collect(),
            ),
            ..Default::default()
        };
        s.timestamp = 1;
        AgentMessage::System(s)
    }

    #[test]
    fn batch_51_page_starts_a_new_streak() {
        let t = StallTracker::new();
        let read = |offset| {
            t.observe(
                "read",
                &json!({"path":"a","offset":offset}),
                "same",
                false,
                1,
            )
        };
        for i in 1..=6 {
            assert!(read(i).is_none());
        }
        assert!(read(6).is_none());
        assert!(read(6).is_some());
        assert!(read(7).is_none());
    }

    #[test]
    fn batch_51_content_and_named_sections_are_both_fingerprinted() {
        let fingerprint = |body: &str| {
            let mut msg = sys_msg("rules", "unchanged");
            if let AgentMessage::System(s) = &mut msg {
                s.content = MessageContent::Text(body.into());
            }
            fingerprint_request(
                &AgentContext {
                    messages: vec![msg],
                    tools: vec![],
                },
                &Model::new("m", "faux", "faux", ""),
                ThinkingLevel::Low,
                0,
            )
            .system_sections
        };
        assert_ne!(fingerprint("first"), fingerprint("second"));
        assert!(fingerprint("first").contains_key("rules"));
    }

    #[tokio::test]
    async fn batch_51_fingerprint_includes_extension_override() {
        use crate::extensions::{
            tests::{session_with, TestExt},
            ExtensionRunner,
        };
        let runner = ExtensionRunner::new(vec![Arc::new(TestExt::default())]);
        let (s, faux, _dir) = session_with(
            runner,
            vec![pi_ai::providers::faux::FauxResponse::text("ok")],
        );
        *s.settings.write() =
            SettingsManager::in_memory(json!({"experimental":{"cacheTelemetry":true}}));
        s.prompt("test", vec![]).await.unwrap();
        assert!(serde_json::to_string(&faux.requests.lock().unwrap()[0])
            .unwrap()
            .contains("OVERRIDE"));
        let state = s.telemetry.state.lock().unwrap();
        let fp = state.last_request.as_ref().unwrap();
        assert_eq!(
            fp.system_sections.get("content"),
            Some(&sha256_hex(b"OVERRIDE"))
        );
    }

    #[test]
    fn disabled_telemetry_creates_no_directory_or_files() {
        let dir = tempfile::tempdir().unwrap();
        let settings = Arc::new(SharedSettings::new(SettingsManager::in_memory(json!({}))));
        let telemetry = CacheTelemetry::new(settings, dir.path(), "sess-1");
        let ctx = AgentContext {
            messages: vec![sys_msg("rules", "SECRET_PROMPT_BODY")],
            tools: vec![],
        };
        let model = Model::new("m1", "faux", "faux", "");
        telemetry.before_request(&ctx, &model, ThinkingLevel::Low);
        telemetry.after_response(&AssistantMessage::default());
        telemetry.record_codemode_inner_call("c1", "read", false);
        assert!(!dir.path().join("telemetry").exists());
    }

    #[test]
    fn enabled_telemetry_attributes_cache_drops_and_redacts_content() {
        let dir = tempfile::tempdir().unwrap();
        let settings = Arc::new(SharedSettings::new(SettingsManager::in_memory(
            json!({"experimental": {"cacheTelemetry": true}}),
        )));
        let telemetry = CacheTelemetry::new(settings, dir.path(), "sess-2");
        let model = Model::new("m1", "faux", "faux", "");

        let ctx1 = AgentContext {
            messages: vec![sys_msg("rules", "SECRET_BODY_ONE")],
            tools: vec![],
        };
        telemetry.before_request_at(&ctx1, &model, ThinkingLevel::Low, 1_000);
        let r1 = AssistantMessage {
            usage: Usage {
                input: 200,
                cache_read: 5000,
                output: 50,
                ..Default::default()
            },
            ..Default::default()
        };
        telemetry.after_response(&r1);

        // 改动 rules 段并模拟缓存读骤降
        let ctx2 = AgentContext {
            messages: vec![sys_msg("rules", "SECRET_BODY_TWO")],
            tools: vec![],
        };
        telemetry.before_request_at(&ctx2, &model, ThinkingLevel::Low, 2_000);
        let r2 = AssistantMessage {
            usage: Usage {
                input: 5200,
                cache_read: 100,
                output: 40,
                ..Default::default()
            },
            ..Default::default()
        };
        telemetry.after_response(&r2);
        telemetry.record_codemode_inner_call("cm-1", "grep", false);

        let raw = fs::read_to_string(telemetry.file_path()).unwrap();
        assert!(!raw.contains("SECRET_BODY"));
        let lines: Vec<Value> = raw
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(lines.len(), 3);
        assert_eq!(lines[1]["cacheDropReason"], "system_section_changed");
        assert_eq!(lines[1]["changedSections"], json!(["rules"]));
        assert_eq!(lines[2]["type"], "codemode_inner");
        assert_eq!(lines[2]["outerCallId"], "cm-1");
        assert_eq!(lines[2]["toolCategory"], "grep");
    }

    #[test]
    fn stall_tracker_exempts_pagination_and_mutations_but_hints_on_repeats() {
        let tracker = StallTracker::new();
        // 正常分页不触发
        for offset in [1, 101, 201, 301] {
            assert!(tracker
                .observe(
                    "read",
                    &json!({"path": "a.rs", "offset": offset}),
                    "same chunk",
                    false,
                    0
                )
                .is_none());
        }
        // 同一失败调用连续 3 次且无文件修改 -> 触发提示
        let args = json!({"command": "cargo test"});
        assert!(tracker.observe("bash", &args, "FAILED", true, 1).is_none());
        assert!(tracker.observe("bash", &args, "FAILED", true, 1).is_none());
        assert!(tracker.observe("bash", &args, "FAILED", true, 1).is_some());
        // 修改文件后代数推进 -> 重置，不触发
        assert!(tracker.observe("bash", &args, "FAILED", true, 2).is_none());
    }
}
