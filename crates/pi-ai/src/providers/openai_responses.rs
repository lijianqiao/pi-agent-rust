//! `openai-responses` API: OpenAI Responses streaming (also xAI, OpenRouter and other
//! Responses-compatible endpoints).
//!
//! Port of `packages/ai/src/api/openai-responses.ts` and `openai-responses-shared.ts`.

use super::common::*;
use crate::cost::calculate_cost;
use crate::provider::{
    base_url, finalize_payload, ApiProvider, CacheRetention, StreamOptions, ToolChoice,
};
use crate::stream::{AssistantStream, StreamWriter};
use crate::transcript::collapse;
use crate::types::*;
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};

pub const OPENAI_RESPONSES_API: &str = "openai-responses";
const DEFAULT_BASE_URL: &str = "https://api.openai.com/v1";
const OPENAI_TOOL_CALL_PROVIDERS: [&str; 3] = ["openai", "openai-codex", "opencode"];
/// OpenAI Responses rejects max_output_tokens below 16.
const MIN_OUTPUT_TOKENS: u64 = 16;
const CHATGPT_USAGE_URL: &str = "https://chatgpt.com/settings/usage";
const CHATGPT_WORKSPACE_LIMIT_HINT: &str = "You've reached your ChatGPT workspace's usage limit. Ask your workspace admin to increase it at admin.openai.com → Workspace → Usage limits.";
/// Fixed reasoning.effort while configuration_update items carry the thinking level.
const CONFIGURATION_UPDATE_REQUEST_EFFORT: &str = "medium";

struct Compat {
    supports_developer_role: bool,
    session_affinity_format: String,
    prompt_cache_key_mode: String,
    supports_long_cache_retention: bool,
    supports_strict_mode: bool,
    supports_explicit_prompt_cache_mode: bool,
    supports_max_output_tokens: bool,
    supports_mid_convo_effort: bool,
    supports_reasoning_effort: bool,
    supports_grammar_tools: bool,
}

// 内置目录使用长键；用户的短键覆盖（包括 false）优先。
pub(super) fn supports_grammar_tools(model: &Model) -> bool {
    model
        .compat_bool("supportsGrammarTools")
        .or_else(|| model.compat_bool("supportsOpenAIGrammarTools"))
        .unwrap_or(false)
}

fn get_compat(model: &Model) -> Compat {
    let b = |k: &str, d: bool| model.compat_bool(k).unwrap_or(d);
    let s = |k: &str| {
        model
            .compat_value(k)
            .and_then(|v| v.as_str())
            .map(String::from)
    };
    let is_openrouter = model.provider == "openrouter" || model.base_url.contains("openrouter.ai");
    Compat {
        supports_developer_role: b("supportsDeveloperRole", true),
        session_affinity_format: s("sessionAffinityFormat").unwrap_or_else(|| {
            if is_openrouter {
                "openrouter"
            } else {
                "openai"
            }
            .into()
        }),
        prompt_cache_key_mode: s("promptCacheKeyMode").unwrap_or_else(|| "auto".into()),
        supports_long_cache_retention: b("supportsLongCacheRetention", true),
        supports_strict_mode: b("supportsStrictMode", false),
        supports_explicit_prompt_cache_mode: b("supportsExplicitPromptCacheMode", false),
        supports_max_output_tokens: b("supportsMaxOutputTokens", true),
        supports_mid_convo_effort: b("supportsMidConvoEffort", false),
        supports_reasoning_effort: b("supportsReasoningEffort", true),
        supports_grammar_tools: supports_grammar_tools(model),
    }
}

/// A ChatGPT sign-in token sent straight to OpenAI (OpenAI API keys start with `sk-`).
fn is_chatgpt_sign_in(model: &Model, key: Option<&str>) -> bool {
    model.provider == "openai"
        && model.base_url == "https://api.openai.com/v1"
        && key.is_some_and(|k| !k.starts_with("sk-"))
}

fn text_signature(id: &str, phase: Option<&str>) -> Value {
    let mut o = Map::new();
    o.insert("v".into(), json!(1));
    o.insert("id".into(), json!(id));
    if let Some(p) = phase {
        o.insert("phase".into(), json!(p));
    }
    Value::Object(o)
}

fn parse_text_signature(sig: Option<&str>) -> Option<(String, Option<String>)> {
    let sig = sig.filter(|s| !s.is_empty())?;
    if sig.starts_with('{') {
        if let Ok(v) = serde_json::from_str::<Value>(sig) {
            if v.get("v").and_then(|v| v.as_i64()) == Some(1) {
                if let Some(id) = v.get("id").and_then(|i| i.as_str()) {
                    let phase = v
                        .get("phase")
                        .and_then(|p| p.as_str())
                        .filter(|p| *p == "commentary" || *p == "final_answer");
                    return Some((id.to_string(), phase.map(String::from)));
                }
            }
        }
    }
    Some((sig.to_string(), None))
}

fn normalize_id_part(part: &str) -> String {
    take_chars(&sanitize_id(part), 64)
        .trim_end_matches('_')
        .to_string()
}

fn normalize_tool_call_id(
    providers: &[&str],
    model: &Model,
    id: &str,
    source: &AssistantMessage,
) -> String {
    if !providers.contains(&model.provider.as_str()) || !id.contains('|') {
        return normalize_id_part(id);
    }
    let mut parts = id.split('|');
    let call_id = normalize_id_part(parts.next().unwrap_or(""));
    let item_id = parts.next().unwrap_or("");
    let foreign = source.provider != model.provider || source.api != model.api;
    let mut item = if foreign {
        take_chars(&format!("fc_{}", short_hash(item_id)), 64)
    } else {
        normalize_id_part(item_id)
    };
    if !item.starts_with("fc_") {
        item = normalize_id_part(&format!("fc_{item}"));
    }
    format!("{call_id}|{item}")
}

fn tool_result_output(model: &Model, content: &[Content]) -> Value {
    let text = text_of(content);
    let images = images_of(content);
    let has_text = !text.trim().is_empty();
    if images.is_empty() || !model.supports_images() {
        let s = if has_text {
            text
        } else if !images.is_empty() {
            "(see attached image)".into()
        } else {
            "(no tool output)".into()
        };
        return Value::String(s);
    }
    let mut out = vec![];
    if has_text {
        out.push(json!({"type": "input_text", "text": text}));
    }
    for img in images {
        out.push(json!({"type": "input_image", "detail": "auto", "image_url": data_url(img)}));
    }
    Value::Array(out)
}

/// Convert the collapsed transcript to Responses input items.
pub(super) struct InputOptions<'a> {
    pub tool_call_providers: &'a [&'a str],
    pub configuration_update_effort: Option<&'a str>,
    pub effort_baseline_initial: bool,
    /// None 表示不支持语法工具，不能仅凭历史 ctc_ 标识恢复自定义调用。
    /// Some 空映射仍允许回放当前工具列表中已不存在的自定义调用。
    pub grammar_inputs: Option<&'a HashMap<String, String>>,
}

pub(super) fn convert_input_with(
    model: &Model,
    system_prompt: &str,
    messages: &[Message],
    developer_role: bool,
    opts: &InputOptions<'_>,
) -> (Vec<Value>, Option<String>) {
    let mut baseline = None;
    let mut previous = None;
    let configuration_update_effort = opts.configuration_update_effort;
    let normalize = |id: &str, source: &AssistantMessage| {
        normalize_tool_call_id(opts.tool_call_providers, model, id, source)
    };
    let transformed = transform_messages(messages, model, Some(&normalize));
    let instruction_role = if model.reasoning && developer_role {
        "developer"
    } else {
        "system"
    };
    let mut items: Vec<Value> = vec![];
    let mut custom_call_ids: HashSet<String> = HashSet::new();
    if !system_prompt.is_empty() {
        items.push(json!({"role": instruction_role, "content": system_prompt}));
    }
    let mut msg_index = 0usize;
    for msg in &transformed {
        match msg {
            Message::System(_) => {}
            Message::User(u) => {
                let content: Vec<Value> = match &u.content {
                    MessageContent::Text(s) => vec![json!({"type": "input_text", "text": s})],
                    MessageContent::Blocks(b) => b
                        .iter()
                        .filter_map(|c| match c {
                            Content::Text(t) => Some(json!({"type": "input_text", "text": t.text})),
                            Content::Image(i) => Some(json!({"type": "input_image", "detail": "auto", "image_url": data_url(i)})),
                            _ => None,
                        })
                        .collect(),
                };
                if content.is_empty() {
                    continue;
                }
                items.push(json!({"role": "user", "content": content}));
            }
            Message::Assistant(a) => {
                let same_provider_api = a.provider == model.provider && a.api == model.api;
                let same_model = same_provider_api && a.model == model.id;
                let different_model = same_provider_api && a.model != model.id;
                let mut output: Vec<Value> = vec![];
                let mut text_index = 0usize;
                for block in &a.content {
                    match block {
                        Content::Thinking(t) => {
                            if let Some(sig) =
                                t.thinking_signature.as_deref().filter(|s| !s.is_empty())
                            {
                                if let Ok(item) = serde_json::from_str::<Value>(sig) {
                                    if item.is_object() {
                                        output.push(item);
                                    }
                                }
                            }
                        }
                        Content::Text(t) => {
                            let parsed = parse_text_signature(t.text_signature.as_deref());
                            let fallback = if text_index == 0 {
                                format!("msg_pi_{msg_index}")
                            } else {
                                format!("msg_pi_{msg_index}_{text_index}")
                            };
                            text_index += 1;
                            let mut id = parsed
                                .as_ref()
                                .map(|p| p.0.clone())
                                .filter(|s| !s.is_empty())
                                .unwrap_or(fallback);
                            if id.chars().count() > 64 {
                                id = format!("msg_{}", short_hash(&id));
                            }
                            let mut item = json!({
                                "type": "message",
                                "role": "assistant",
                                "content": [{"type": "output_text", "text": t.text, "annotations": []}],
                                "status": "completed",
                                "id": id,
                            });
                            if let Some(phase) = parsed.and_then(|p| p.1) {
                                item["phase"] = json!(phase);
                            }
                            output.push(item);
                        }
                        Content::ToolCall(tc) => {
                            let mut parts = tc.id.split('|');
                            let call_id = parts.next().unwrap_or("").to_string();
                            let raw_item_id = parts.next();
                            let custom_prop =
                                opts.grammar_inputs.and_then(|props| props.get(&tc.name));
                            let is_custom = same_provider_api
                                && opts.grammar_inputs.is_some()
                                && (custom_prop.is_some()
                                    || raw_item_id.is_some_and(|i| i.starts_with("ctc_")));
                            if is_custom {
                                let input_str = custom_prop
                                    .and_then(|p| tc.arguments.get(p).and_then(Value::as_str))
                                    .or_else(|| {
                                        tc.arguments
                                            .as_object()
                                            .filter(|m| m.len() == 1)
                                            .and_then(|m| m.values().next()?.as_str())
                                    });
                                if let Some(raw_input) = input_str {
                                    let item_id = raw_item_id
                                        .filter(|i| !different_model && i.starts_with("ctc_"));
                                    let mut item = Map::new();
                                    item.insert("type".into(), json!("custom_tool_call"));
                                    if let Some(i) = item_id {
                                        item.insert("id".into(), json!(i));
                                    }
                                    item.insert("call_id".into(), json!(call_id));
                                    item.insert("name".into(), json!(tc.name));
                                    item.insert("input".into(), json!(raw_input));
                                    custom_call_ids.insert(call_id);
                                    output.push(Value::Object(item));
                                    continue;
                                }
                            }
                            let item_id =
                                raw_item_id.filter(|i| !different_model && i.starts_with("fc_"));
                            let mut item = Map::new();
                            item.insert("type".into(), json!("function_call"));
                            if let Some(i) = item_id {
                                item.insert("id".into(), json!(i));
                            }
                            item.insert("call_id".into(), json!(call_id));
                            item.insert("name".into(), json!(tc.name));
                            item.insert("status".into(), json!("completed"));
                            if same_model {
                                if let Some(ns) = &tc.namespace {
                                    item.insert("namespace".into(), json!(ns));
                                }
                            }
                            item.insert(
                                "arguments".into(),
                                json!(serde_json::to_string(&tc.arguments)
                                    .unwrap_or_else(|_| "{}".into())),
                            );
                            output.push(Value::Object(item));
                        }
                        Content::Image(_) => {}
                    }
                }
                if output.is_empty() {
                    continue;
                }
                if configuration_update_effort.is_some() && same_model {
                    if let Some(level) = &a.thinking_level {
                        if opts.effort_baseline_initial && baseline.is_none() {
                            baseline = Some(level.clone());
                        } else if previous != Some(level.as_str()) {
                            items.push(json!({"type": "configuration_update", "reasoning": {"effort": level}}));
                        }
                        previous = Some(level.as_str());
                    }
                }
                items.extend(output);
            }
            Message::ToolResult(r) => {
                let call_id = r.tool_call_id.split('|').next().unwrap_or("");
                let ty = if custom_call_ids.contains(call_id) {
                    "custom_tool_call_output"
                } else {
                    "function_call_output"
                };
                items.push(json!({"type": ty, "call_id": call_id, "output": tool_result_output(model, &r.content)}));
            }
        }
        msg_index += 1;
    }
    if let Some(e) = configuration_update_effort.filter(|e| previous != Some(*e)) {
        items.push(json!({"type": "configuration_update", "reasoning": {"effort": e}}));
    }
    (items, baseline)
}

pub(super) fn convert_tools_with(
    tools: &[Tool],
    strict: Option<Value>,
    supports_grammar_tools: bool,
) -> Vec<Value> {
    tools
        .iter()
        .map(|t| {
            if let Ok(Some(g)) = crate::constrained::resolve_grammar(t, supports_grammar_tools) {
                return json!({
                    "type": "custom",
                    "name": t.name,
                    "description": t.description,
                    "format": {
                        "type": "grammar",
                        "syntax": g.format,
                        "definition": g.definition,
                    }
                });
            }
            let mut v = json!({"type": "function", "name": t.name, "description": t.description, "parameters": t.parameters});
            if let Some(strict) = &strict {
                v["strict"] = strict.clone();
            }
            v
        })
        .collect()
}

/// A fully built request.
#[derive(Clone)]
pub struct ResponsesRequest {
    pub url: String,
    pub headers: Vec<(String, String)>,
    pub body: Value,
    /// Effort recorded on the reply (mid-conversation effort models).
    pub provider_thinking_level: Option<String>,
    /// Grammar tool name -> single string property used to wrap custom_tool_call input.
    pub grammar_inputs: HashMap<String, String>,
}

/// Build the request for a model, transcript and options (no network).
pub fn build_request(
    model: &Model,
    context: &Context,
    options: &StreamOptions,
) -> Result<ResponsesRequest, String> {
    let key = api_key(options);
    if key.is_none()
        && !has_header(model, options, "authorization")
        && !has_header(model, options, "cf-aig-authorization")
    {
        return Err(no_api_key_error(model));
    }
    let compat = get_compat(model);
    let collapsed = collapse(context);
    let effort = clamped_reasoning(model, options);
    let chatgpt = is_chatgpt_sign_in(model, key.as_deref());
    let configuration_update_effort =
        if compat.supports_reasoning_effort && compat.supports_mid_convo_effort && !chatgpt {
            effort.map(|e| mapped_level_or_self(model, e))
        } else {
            None
        };
    let retention = options.cache_retention;
    let grammar_inputs = crate::constrained::grammar_input_properties(
        &collapsed.tools,
        compat.supports_grammar_tools,
    );

    let (input, _) = convert_input_with(
        model,
        &collapsed.system_prompt,
        &collapsed.messages,
        compat.supports_developer_role,
        &InputOptions {
            tool_call_providers: &OPENAI_TOOL_CALL_PROVIDERS,
            configuration_update_effort: configuration_update_effort.as_deref(),
            effort_baseline_initial: false,
            grammar_inputs: compat.supports_grammar_tools.then_some(&grammar_inputs),
        },
    );
    let mut body = Map::new();
    body.insert("model".into(), json!(model.id));
    body.insert("input".into(), Value::Array(input));
    body.insert("stream".into(), json!(true));
    if retention != CacheRetention::None && compat.prompt_cache_key_mode != "disabled" {
        if let Some(sid) = &options.session_id {
            body.insert("prompt_cache_key".into(), json!(take_chars(sid, 64)));
        }
    }
    if !chatgpt {
        if retention == CacheRetention::Long
            && compat.supports_long_cache_retention
            && !compat.supports_explicit_prompt_cache_mode
        {
            body.insert("prompt_cache_retention".into(), json!("24h"));
        }
        if compat.supports_explicit_prompt_cache_mode {
            if retention == CacheRetention::None {
                body.insert("prompt_cache_options".into(), json!({"mode": "explicit"}));
            } else if retention == CacheRetention::Long && compat.supports_long_cache_retention {
                body.insert("prompt_cache_options".into(), json!({"ttl": "30m"}));
            }
        }
    }
    body.insert("store".into(), json!(false));
    let max_tokens = base_max_tokens(model, context, options);
    if max_tokens > 0 && compat.supports_max_output_tokens && !chatgpt {
        body.insert(
            "max_output_tokens".into(),
            json!(max_tokens.max(MIN_OUTPUT_TOKENS)),
        );
    }
    if let (Some(t), false) = (options.temperature, chatgpt) {
        body.insert("temperature".into(), json!(t));
    }
    if !collapsed.tools.is_empty() {
        body.insert(
            "tools".into(),
            Value::Array(convert_tools_with(
                &collapsed.tools,
                compat.supports_strict_mode.then(|| json!(false)),
                compat.supports_grammar_tools,
            )),
        );
    }
    if options.tool_choice == ToolChoice::None {
        body.insert("tool_choice".into(), json!("none"));
    }
    if model.reasoning {
        if let Some(e) = effort {
            let requested = mapped_level_or_self(model, e);
            let eff = if configuration_update_effort.is_some() {
                CONFIGURATION_UPDATE_REQUEST_EFFORT.to_string()
            } else {
                requested
            };
            body.insert(
                "reasoning".into(),
                json!({"effort": eff, "summary": "auto"}),
            );
            body.insert("include".into(), json!(["reasoning.encrypted_content"]));
        } else if compat.supports_reasoning_effort
            && model.provider != "github-copilot"
            && !off_is_null(model)
        {
            let off = match level_map_entry(model, "off") {
                Some(Some(v)) => v.to_string(),
                _ => "none".to_string(),
            };
            body.insert("reasoning".into(), json!({"effort": off}));
        }
        if model.provider == "xai" {
            body.insert("include".into(), json!(["reasoning.encrypted_content"]));
        }
    }
    let mut body = Value::Object(body);
    if let Some(sp) = &options.sampling_params {
        merge_object(&mut body, sp);
    }
    // 仅禁用 effort，保留推理摘要等独立字段，采样参数也不得重新带入。
    if !compat.supports_reasoning_effort {
        if let Some(reasoning) = body.get_mut("reasoning").and_then(Value::as_object_mut) {
            reasoning.remove("effort");
        }
    }

    let mut headers: Vec<(String, String)> = vec![];
    if let Some(k) = &key {
        headers.push(("authorization".into(), format!("Bearer {k}")));
    }
    if model.provider == "github-copilot" {
        headers.extend(copilot_headers(&collapsed.messages));
    }
    if retention != CacheRetention::None {
        if let Some(sid) = &options.session_id {
            if compat.session_affinity_format == "openrouter" {
                headers.push(("x-session-id".into(), sid.clone()));
            } else {
                if compat.session_affinity_format == "openai" {
                    headers.push(("session-id".into(), sid.clone()));
                }
                headers.push(("x-client-request-id".into(), sid.clone()));
            }
        }
    }
    Ok(ResponsesRequest {
        url: format!("{}/responses", base_url(model, DEFAULT_BASE_URL)),
        headers,
        body,
        provider_thinking_level: configuration_update_effort,
        grammar_inputs,
    })
}

// ---------------------------------------------------------------------------
// Streaming
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Debug)]
enum SlotKind {
    Thinking,
    Text,
    ToolCall,
}

struct Slot {
    kind: SlotKind,
    content_index: usize,
    /// Raw JSON arguments (function_call) or raw grammar text (custom_tool_call).
    json: String,
    /// Single string property name when this slot is a custom_tool_call.
    custom_input_prop: Option<String>,
}

fn map_status(
    status: Option<&str>,
    incomplete_reason: Option<&str>,
) -> Result<StopReason, Option<String>> {
    match status {
        None | Some("completed") => Ok(StopReason::Stop),
        Some("in_progress" | "queued") => Err(Some("Responses 终帧仍处于排队或生成状态".into())),
        Some("incomplete") => match incomplete_reason {
            Some("max_output_tokens") => Ok(StopReason::Length),
            Some(r) => Err(Some(format!("Response incomplete: {}", public_reason(r)))),
            None => Err(Some("Response incomplete without a provider reason".into())),
        },
        Some("failed") | Some("cancelled") => Err(None),
        Some(_) => Err(Some("Unhandled stop reason".into())),
    }
}

pub(super) struct StreamState<'a> {
    model: &'a Model,
    slots: HashMap<i64, Slot>,
    unfinished_tool_calls: HashSet<usize>,
    /// Reasoning item id → content index.
    reasoning_by_id: HashMap<String, usize>,
    grammar_inputs: HashMap<String, String>,
    terminal: bool,
    stop: Option<Result<StopReason, Option<String>>>,
}

impl StreamState<'_> {
    fn is_open(w: &StreamWriter, slot: &Slot) -> bool {
        w.open_index() == Some(slot.content_index)
    }

    fn create_slot(&mut self, w: &mut StreamWriter, output_index: i64, item: &Value) {
        let mut custom_input_prop = None;
        let kind = match item.get("type").and_then(|t| t.as_str()) {
            Some("reasoning") => {
                w.thinking_start();
                SlotKind::Thinking
            }
            Some("message") => {
                w.text_start();
                SlotKind::Text
            }
            Some("function_call") => {
                let call_id = item.get("call_id").and_then(|v| v.as_str()).unwrap_or("");
                let id = item.get("id").and_then(|v| v.as_str()).unwrap_or("");
                let name = item.get("name").and_then(|v| v.as_str()).unwrap_or("");
                w.toolcall_start(&format!("{call_id}|{id}"), name);
                if let Some(index) = w.open_index() {
                    w.tool_identity(index, None, None, item["namespace"].as_str());
                }
                SlotKind::ToolCall
            }
            Some("custom_tool_call") => {
                let call_id = item.get("call_id").and_then(|v| v.as_str()).unwrap_or("");
                let id = item.get("id").and_then(|v| v.as_str()).unwrap_or("");
                let name = item.get("name").and_then(|v| v.as_str()).unwrap_or("");
                w.toolcall_start(&format!("{call_id}|{id}"), name);
                custom_input_prop = Some(
                    self.grammar_inputs
                        .get(name)
                        .cloned()
                        .unwrap_or_else(|| "input".to_string()),
                );
                SlotKind::ToolCall
            }
            _ => return,
        };
        let Some(content_index) = w.open_index() else {
            return;
        };
        let mut slot = Slot {
            kind,
            content_index,
            json: String::new(),
            custom_input_prop,
        };
        if kind == SlotKind::ToolCall {
            self.unfinished_tool_calls.insert(content_index);
            if let Some(prop) = slot.custom_input_prop.as_deref() {
                w.custom_slot(
                    content_index,
                    &mut slot.json,
                    prop,
                    item["input"].as_str().unwrap_or(""),
                    true,
                );
            } else if let Some(args) = item["arguments"].as_str().filter(|s| !s.is_empty()) {
                w.tool_slot(content_index, &mut slot.json, args, false);
            }
        }
        self.slots.insert(output_index, slot);
    }

    fn thinking_delta(&mut self, w: &mut StreamWriter, output_index: i64, delta: &str) {
        let Some(slot) = self
            .slots
            .get(&output_index)
            .filter(|s| s.kind == SlotKind::Thinking)
        else {
            return;
        };
        if Self::is_open(w, slot) {
            w.thinking_delta(delta);
        } else {
            w.append_closed_text(slot.content_index, delta);
        }
    }

    fn text_delta(&mut self, w: &mut StreamWriter, output_index: i64, delta: &str) {
        let Some(slot) = self
            .slots
            .get(&output_index)
            .filter(|s| s.kind == SlotKind::Text)
        else {
            return;
        };
        if Self::is_open(w, slot) {
            w.text_delta(delta);
        } else {
            w.append_closed_text(slot.content_index, delta);
        }
    }

    /// Append (`replace == false`) or replace with complete (`replace == true`) tool arguments.
    fn tool_args(&mut self, w: &mut StreamWriter, output_index: i64, text: &str, replace: bool) {
        let Some(slot) = self
            .slots
            .get_mut(&output_index)
            .filter(|s| s.kind == SlotKind::ToolCall && s.custom_input_prop.is_none())
        else {
            return;
        };
        w.tool_slot(slot.content_index, &mut slot.json, text, replace);
    }

    fn custom_tool_input(
        &mut self,
        w: &mut StreamWriter,
        output_index: i64,
        text: &str,
        replace: bool,
    ) {
        let Some(slot) = self
            .slots
            .get_mut(&output_index)
            .filter(|s| s.kind == SlotKind::ToolCall && s.custom_input_prop.is_some())
        else {
            return;
        };
        let prop = slot.custom_input_prop.as_deref().unwrap_or("input");
        w.custom_slot(slot.content_index, &mut slot.json, prop, text, replace);
    }

    fn item_done(&mut self, w: &mut StreamWriter, output_index: i64, item: &Value) {
        if !self.slots.contains_key(&output_index) {
            self.create_slot(w, output_index, item);
        }
        let ty = item.get("type").and_then(|t| t.as_str()).unwrap_or("");
        let Some(kind) = self.slots.get(&output_index).map(|s| s.kind) else {
            return;
        };
        match (ty, kind) {
            ("reasoning", SlotKind::Thinking) => {
                let slot = self.slots.remove(&output_index).unwrap();
                let parts = |field: &str| {
                    item[field]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .filter_map(|p| p["text"].as_str())
                        .collect::<Vec<_>>()
                };
                for field in ["summary", "content"] {
                    let parts = parts(field);
                    if parts.len() > 1 || parts.first().is_some_and(|s| !s.is_empty()) {
                        w.replace_text(slot.content_index, &parts, "\n\n");
                        break;
                    }
                }
                w.signature_at(slot.content_index, crate::stream::json_bytes(item), || {
                    item.to_string()
                });
                if w.is_finished() {
                    return;
                }
                if let Some(id) = item.get("id").and_then(|v| v.as_str()) {
                    self.reasoning_by_id
                        .insert(id.to_string(), slot.content_index);
                }
                if Self::is_open(w, &slot) {
                    w.end_block();
                }
            }
            ("message", SlotKind::Text) => {
                let slot = self.slots.remove(&output_index).unwrap();
                let text: Vec<&str> = item
                    .get("content")
                    .and_then(|v| v.as_array())
                    .map(|parts| {
                        parts
                            .iter()
                            .map(|p| {
                                if p["type"] == "output_text" {
                                    p.get("text").and_then(|t| t.as_str()).unwrap_or("")
                                } else {
                                    p.get("refusal").and_then(|t| t.as_str()).unwrap_or("")
                                }
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                let id = item.get("id").and_then(|v| v.as_str()).unwrap_or("");
                let phase = item.get("phase").and_then(|v| v.as_str());
                w.replace_text(slot.content_index, &text, "");
                if !w.is_finished() {
                    let sig = text_signature(id, phase);
                    w.signature_at(slot.content_index, crate::stream::json_bytes(&sig), || {
                        sig.to_string()
                    });
                }
                if Self::is_open(w, &slot) {
                    w.end_block();
                }
            }
            ("function_call", SlotKind::ToolCall) => {
                if let Some(args) = item
                    .get("arguments")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                {
                    self.tool_args(w, output_index, args, true);
                }
                let slot = self.slots.remove(&output_index).unwrap();
                self.unfinished_tool_calls.remove(&slot.content_index);
                w.tool_identity(slot.content_index, None, None, item["namespace"].as_str());
                if Self::is_open(w, &slot) {
                    w.end_block();
                } else {
                    w.finalize_tool_slot(slot.content_index, &slot.json, true);
                }
            }
            ("custom_tool_call", SlotKind::ToolCall) => {
                if let Some(input) = item.get("input").and_then(|v| v.as_str()) {
                    self.custom_tool_input(w, output_index, input, true);
                }
                let slot = self.slots.remove(&output_index).unwrap();
                self.unfinished_tool_calls.remove(&slot.content_index);
                if Self::is_open(w, &slot) {
                    w.end_block();
                }
            }
            _ => {}
        }
    }

    fn finalize(&mut self, w: &mut StreamWriter, event_type: &str, response: &Value) {
        self.terminal = true;
        // Backfill encrypted reasoning that only arrived in the terminal response.
        if let Some(output) = response.get("output").and_then(|o| o.as_array()) {
            for item in output {
                if item["type"] != "reasoning" {
                    continue;
                }
                let Some(enc) = item
                    .get("encrypted_content")
                    .and_then(|e| e.as_str())
                    .filter(|s| !s.is_empty())
                else {
                    continue;
                };
                let Some(id) = item.get("id").and_then(|i| i.as_str()) else {
                    continue;
                };
                let Some(&idx) = self.reasoning_by_id.get(id) else {
                    continue;
                };
                if let Some(Content::Thinking(t)) = w.partial.content.get(idx) {
                    if let Some(Ok(mut stored)) = t
                        .thinking_signature
                        .as_deref()
                        .map(serde_json::from_str::<Value>)
                    {
                        if stored
                            .get("encrypted_content")
                            .and_then(|e| e.as_str())
                            .is_none_or(|s| s.is_empty())
                        {
                            stored["encrypted_content"] = json!(enc);
                            w.signature_at(idx, crate::stream::json_bytes(&stored), || {
                                stored.to_string()
                            });
                        }
                    }
                }
            }
        }
        if let Some(id) = response.get("id").and_then(|v| v.as_str()) {
            w.partial.response_id = Some(id.to_string());
        }
        if let Some(u) = response.get("usage").filter(|u| u.is_object()) {
            let g = |p: &str| u.pointer(p).and_then(|v| v.as_u64()).unwrap_or(0);
            let cached = g("/input_tokens_details/cached_tokens");
            let cache_write = g("/input_tokens_details/cache_write_tokens");
            w.partial.usage = Usage {
                input: g("/input_tokens")
                    .saturating_sub(cached)
                    .saturating_sub(cache_write),
                output: g("/output_tokens"),
                cache_read: cached,
                cache_write,
                reasoning: Some(g("/output_tokens_details/reasoning_tokens")),
                total_tokens: g("/total_tokens"),
                cost: Default::default(),
            };
        }
        calculate_cost(self.model, &mut w.partial.usage);
        let status = match response.get("status") {
            None if event_type == "response.incomplete" => Some("incomplete"),
            None => None,
            Some(value) => Some(value.as_str().unwrap_or("invalid")),
        };
        let incomplete = response
            .pointer("/incomplete_details/reason")
            .and_then(|r| r.as_str());
        w.partial.raw_stop_reason = match (status.map(public_reason), incomplete.map(public_reason))
        {
            (Some(s), Some(r)) => Some(format!("{s}.{r}")),
            (Some(s), None) => Some(s.to_string()),
            _ => None,
        };
        let conflicting = match event_type {
            "response.incomplete" => status != Some("incomplete"),
            "response.completed" => status == Some("incomplete") || incomplete.is_some(),
            _ => false,
        };
        let mut mapped = if conflicting {
            Err(Some("Responses 终帧与响应状态不一致".into()))
        } else {
            map_status(status, incomplete)
        };
        if mapped == Ok(StopReason::Stop)
            && w.partial
                .content
                .iter()
                .any(|c| matches!(c, Content::ToolCall(_)))
        {
            mapped = Ok(StopReason::ToolUse);
        }
        self.stop = Some(mapped);
    }

    pub(super) fn handle(&mut self, w: &mut StreamWriter, event: &Value) -> Result<(), String> {
        let ty = event.get("type").and_then(|t| t.as_str()).unwrap_or("");
        let output_index = event
            .get("output_index")
            .and_then(|v| v.as_i64())
            .unwrap_or(-1);
        let delta = event.get("delta").and_then(|d| d.as_str()).unwrap_or("");
        match ty {
            "response.created" => {
                if let Some(id) = event.pointer("/response/id").and_then(|v| v.as_str()) {
                    w.partial.response_id = Some(id.to_string());
                }
                if let Some(m) = event.pointer("/response/model").and_then(|v| v.as_str()) {
                    if m != self.model.id {
                        w.partial.response_model = Some(m.to_string());
                    }
                }
            }
            "response.output_item.added" => {
                if let Some(item) = event.get("item") {
                    self.create_slot(w, output_index, item);
                }
            }
            "response.reasoning_summary_text.delta" | "response.reasoning_text.delta" => {
                self.thinking_delta(w, output_index, delta)
            }
            "response.reasoning_summary_part.done" => self.thinking_delta(w, output_index, "\n\n"),
            "response.output_text.delta" | "response.refusal.delta" => {
                self.text_delta(w, output_index, delta)
            }
            "response.function_call_arguments.delta" => {
                self.tool_args(w, output_index, delta, false)
            }
            "response.function_call_arguments.done" => {
                if let Some(args) = event.get("arguments").and_then(|a| a.as_str()) {
                    self.tool_args(w, output_index, args, true);
                }
            }
            "response.custom_tool_call_input.delta" => {
                self.custom_tool_input(w, output_index, delta, false)
            }
            "response.custom_tool_call_input.done" => {
                if let Some(input) = event.get("input").and_then(|a| a.as_str()) {
                    self.custom_tool_input(w, output_index, input, true);
                }
            }
            "response.output_item.done" => {
                if let Some(item) = event.get("item") {
                    self.item_done(w, output_index, item);
                }
            }
            "response.completed" | "response.incomplete" => {
                self.finalize(w, ty, &event["response"]);
            }
            "error" => return Err(crate::provider::remote_json_error(event).into()),
            "response.failed" => {
                self.terminal = true;
                w.partial.raw_stop_reason = Some("failed".into());
                return Err(crate::provider::remote_json_error(&event["response"]).into());
            }
            _ => {}
        }
        Ok(())
    }
}

async fn run(
    model: &Model,
    req: ResponsesRequest,
    options: &StreamOptions,
    w: &mut StreamWriter,
) -> Result<StopReason, String> {
    run_responses_sse(
        model,
        &req.url,
        req.headers,
        req.body,
        req.grammar_inputs,
        options,
        w,
        "OpenAI Responses stream ended without a stop reason",
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn run_responses_sse(
    model: &Model,
    url: &str,
    headers: Vec<(String, String)>,
    body: Value,
    grammar_inputs: HashMap<String, String>,
    options: &StreamOptions,
    w: &mut StreamWriter,
    missing_stop: &str,
) -> Result<StopReason, String> {
    let body = finalize_payload(body, options);
    let mut state = StreamState::with_grammar(model, grammar_inputs);
    let mut started = false;
    post_and_stream_sse(url, headers, &body, model, options, |ev| {
        if !started {
            started = true;
            w.start();
        }
        let data = ev.data.trim();
        if data == "[DONE]" {
            return Ok(Flow::Stop);
        }
        if data.is_empty() {
            return Ok(Flow::Continue);
        }
        let event: Value =
            serde_json::from_str(data).map_err(|_| "Could not parse Responses event")?;
        state.handle(w, &event)?;
        Ok(if state.terminal {
            Flow::Stop
        } else {
            Flow::Continue
        })
    })
    .await?;
    state.finish(missing_stop)
}

impl<'a> StreamState<'a> {
    pub(super) fn with_grammar(model: &'a Model, grammar_inputs: HashMap<String, String>) -> Self {
        Self {
            model,
            slots: HashMap::new(),
            unfinished_tool_calls: HashSet::new(),
            reasoning_by_id: HashMap::new(),
            grammar_inputs,
            terminal: false,
            stop: None,
        }
    }

    pub(super) fn finish(mut self, missing_stop: &str) -> Result<StopReason, String> {
        if !self.terminal {
            return Err("OpenAI Responses stream ended before a terminal response event".into());
        }
        let reason = match self.stop.take() {
            None => return Err(missing_stop.into()),
            Some(Err(msg)) => return Err(msg.unwrap_or_else(|| "An unknown error occurred".into())),
            Some(Ok(r)) => r,
        };
        if reason == StopReason::ToolUse && !self.unfinished_tool_calls.is_empty() {
            return Err("OpenAI Responses stream completed with an unfinished tool call".into());
        }
        Ok(reason)
    }
}

pub(super) fn decorate_error(err: String) -> String {
    if err.contains("subscription_sharing_usage_limit_exceeded") {
        format!("{err}\nCheck your ChatGPT usage: {CHATGPT_USAGE_URL}")
    } else if err.contains("subscription_sharing_workplace_individual_usage_limit_exceeded") {
        format!("{err}\n{CHATGPT_WORKSPACE_LIMIT_HINT}")
    } else {
        err
    }
}

/// The `openai-responses` provider.
#[derive(Debug, Clone, Default)]
pub struct OpenAIResponsesProvider;

impl OpenAIResponsesProvider {
    pub fn new() -> Self {
        OpenAIResponsesProvider
    }
}

impl ApiProvider for OpenAIResponsesProvider {
    fn api(&self) -> &str {
        OPENAI_RESPONSES_API
    }

    fn stream(&self, model: &Model, context: &Context, options: &StreamOptions) -> AssistantStream {
        let req = match build_request(model, context, options) {
            Ok(r) => r,
            Err(e) => return AssistantStream::error(model, e),
        };
        let (mut w, stream, options) = AssistantStream::channel_for(model, options);
        w.partial.stop_reason = StopReason::Pending;
        w.partial.thinking_level = req.provider_thinking_level.clone();
        let model = model.clone();
        tokio::spawn(async move {
            let result = run(&model, req, &options, &mut w)
                .await
                .map_err(decorate_error);
            finish(&mut w, &options.cancel, result);
        });
        stream
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::providers::test_server::*;
    use crate::transcript::normalize_context;

    fn model() -> Model {
        let mut m = Model::new(
            "gpt-5",
            OPENAI_RESPONSES_API,
            "openai",
            "https://api.openai.com/v1",
        );
        m.reasoning = true;
        m.input = vec!["text".into(), "image".into()];
        m.cost.input = 1.25;
        m.cost.output = 10.0;
        m.cost.cache_read = 0.125;
        m.max_tokens = 128000;
        m.context_window = 400000;
        m
    }

    fn opts() -> StreamOptions {
        StreamOptions {
            api_key: Some("sk-test".into()),
            ..Default::default()
        }
    }

    fn tool() -> Tool {
        Tool {
            constrained_sampling: None,
            name: "bash".into(),
            description: "Run a command".into(),
            parameters: json!({"type":"object","properties":{"command":{"type":"string"}}}),
        }
    }

    #[test]
    fn request_body_conversion() {
        let m = model();
        let reasoning_item = json!({"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"thought"}],"encrypted_content":"ENC"});
        let prev = AssistantMessage {
            content: vec![
                Content::Thinking(ThinkingContent {
                    thinking: "thought".into(),
                    thinking_signature: Some(reasoning_item.to_string()),
                    redacted: None,
                }),
                Content::Text(TextContent {
                    text: "Running".into(),
                    text_signature: Some(text_signature("msg_1", Some("commentary")).to_string()),
                }),
                Content::ToolCall(ToolCall {
                    id: "call_1|fc_1".into(),
                    name: "bash".into(),
                    arguments: json!({"command":"ls"}),
                    thought_signature: None,
                    namespace: None,
                    arguments_error: None,
                }),
            ],
            api: m.api.clone(),
            provider: m.provider.clone(),
            model: m.id.clone(),
            stop_reason: StopReason::ToolUse,
            ..Default::default()
        };
        let ctx = normalize_context(
            "Be terse.",
            &[tool()],
            vec![
                Message::User(UserMessage::new("list files")),
                Message::Assistant(prev),
                Message::ToolResult(ToolResultMessage {
                    tool_call_id: "call_1|fc_1".into(),
                    tool_name: "bash".into(),
                    content: vec![Content::text("a.txt")],
                    details: None,
                    is_error: false,
                    timestamp: 1,
                    duration_ms: None,
                }),
            ],
        );
        let mut o = opts();
        o.reasoning = Some(ThinkingLevel::Medium);
        o.session_id = Some("sess".into());
        o.max_tokens = Some(8);
        let req = build_request(&m, &ctx, &o).unwrap();
        let b = &req.body;
        assert_eq!(req.url, "https://api.openai.com/v1/responses");
        assert_eq!(b["store"], false);
        assert_eq!(b["stream"], true);
        assert_eq!(b["max_output_tokens"], 16);
        assert_eq!(b["reasoning"], json!({"effort":"medium","summary":"auto"}));
        assert_eq!(b["include"], json!(["reasoning.encrypted_content"]));
        assert_eq!(b["prompt_cache_key"], "sess");
        assert_eq!(
            b["tools"][0],
            json!({"type":"function","name":"bash","description":"Run a command","parameters":{"type":"object","properties":{"command":{"type":"string"}}}})
        );
        let input = b["input"].as_array().unwrap();
        assert_eq!(input[0], json!({"role":"developer","content":"Be terse."}));
        assert_eq!(
            input[1],
            json!({"role":"user","content":[{"type":"input_text","text":"list files"}]})
        );
        assert_eq!(input[2], reasoning_item);
        assert_eq!(input[3]["type"], "message");
        assert_eq!(input[3]["id"], "msg_1");
        assert_eq!(input[3]["phase"], "commentary");
        assert_eq!(input[3]["content"][0]["text"], "Running");
        assert_eq!(
            input[4],
            json!({"type":"function_call","id":"fc_1","call_id":"call_1","name":"bash","status":"completed","arguments":"{\"command\":\"ls\"}"})
        );
        assert_eq!(
            input[5],
            json!({"type":"function_call_output","call_id":"call_1","output":"a.txt"})
        );
        let h: HashMap<_, _> = req.headers.iter().cloned().collect();
        assert_eq!(h["authorization"], "Bearer sk-test");
        assert_eq!(h["session-id"], "sess");

        // Reasoning off on a reasoning model sends effort "none".
        let req = build_request(&m, &ctx, &opts()).unwrap();
        assert_eq!(req.body["reasoning"], json!({"effort":"none"}));
        assert!(req.body.get("include").is_none());
    }

    #[test]
    fn foreign_tool_call_ids_and_mid_convo_effort() {
        let mut m = model();
        m.compat = Some(json!({"supportsMidConvoEffort": true}));
        let foreign = AssistantMessage {
            content: vec![Content::ToolCall(ToolCall {
                id: "toolu_01|weird+item/id".into(),
                name: "bash".into(),
                arguments: json!({}),
                thought_signature: None,
                namespace: None,
                arguments_error: None,
            })],
            api: "anthropic-messages".into(),
            provider: "anthropic".into(),
            model: "claude".into(),
            stop_reason: StopReason::ToolUse,
            ..Default::default()
        };
        let mut own = AssistantMessage {
            content: vec![Content::text("ok")],
            api: m.api.clone(),
            provider: m.provider.clone(),
            model: m.id.clone(),
            ..Default::default()
        };
        own.thinking_level = Some("low".into());
        let ctx = normalize_context(
            "",
            &[],
            vec![
                Message::User(UserMessage::new("a")),
                Message::Assistant(foreign),
                Message::ToolResult(ToolResultMessage {
                    tool_call_id: "toolu_01|weird+item/id".into(),
                    tool_name: "bash".into(),
                    content: vec![],
                    details: None,
                    is_error: false,
                    timestamp: 1,
                    duration_ms: None,
                }),
                Message::Assistant(own),
                Message::User(UserMessage::new("b")),
            ],
        );
        let mut o = opts();
        o.reasoning = Some(ThinkingLevel::High);
        let req = build_request(&m, &ctx, &o).unwrap();
        let input = req.body["input"].as_array().unwrap();
        let expected_item = format!("fc_{}", short_hash("weird+item/id"));
        assert_eq!(input[1]["call_id"], "toolu_01");
        assert_eq!(input[1]["id"], json!(expected_item));
        assert_eq!(
            input[2],
            json!({"type":"function_call_output","call_id":"toolu_01","output":"(no tool output)"})
        );
        assert_eq!(
            input[3],
            json!({"type":"configuration_update","reasoning":{"effort":"low"}})
        );
        assert_eq!(input[4]["id"], "msg_pi_3");
        assert_eq!(
            input.last().unwrap(),
            &json!({"type":"configuration_update","reasoning":{"effort":"high"}})
        );
        assert_eq!(req.body["reasoning"]["effort"], "medium");
        assert_eq!(req.provider_thinking_level.as_deref(), Some("high"));
    }

    fn recorded_sse() -> String {
        let reasoning_done = json!({"type":"reasoning","id":"rs_abc","summary":[{"type":"summary_text","text":"**Planning** the listing."}],"encrypted_content":null});
        sse_body(&[
            (
                "response.created",
                json!({"type":"response.created","sequence_number":0,"response":{"id":"resp_123","object":"response","status":"in_progress","model":"gpt-5-2025-08-07","output":[]}}),
            ),
            (
                "response.in_progress",
                json!({"type":"response.in_progress","sequence_number":1,"response":{"id":"resp_123","status":"in_progress"}}),
            ),
            (
                "response.output_item.added",
                json!({"type":"response.output_item.added","sequence_number":2,"output_index":0,"item":{"type":"reasoning","id":"rs_abc","summary":[]}}),
            ),
            (
                "response.reasoning_summary_part.added",
                json!({"type":"response.reasoning_summary_part.added","output_index":0,"summary_index":0,"part":{"type":"summary_text","text":""}}),
            ),
            (
                "response.reasoning_summary_text.delta",
                json!({"type":"response.reasoning_summary_text.delta","output_index":0,"summary_index":0,"delta":"**Planning** "}),
            ),
            (
                "response.reasoning_summary_text.delta",
                json!({"type":"response.reasoning_summary_text.delta","output_index":0,"summary_index":0,"delta":"the listing."}),
            ),
            (
                "response.reasoning_summary_part.done",
                json!({"type":"response.reasoning_summary_part.done","output_index":0,"summary_index":0}),
            ),
            (
                "response.output_item.done",
                json!({"type":"response.output_item.done","output_index":0,"item":reasoning_done}),
            ),
            (
                "response.output_item.added",
                json!({"type":"response.output_item.added","output_index":1,"item":{"type":"message","id":"msg_789","status":"in_progress","role":"assistant","content":[]}}),
            ),
            (
                "response.content_part.added",
                json!({"type":"response.content_part.added","output_index":1,"content_index":0,"part":{"type":"output_text","text":""}}),
            ),
            (
                "response.output_text.delta",
                json!({"type":"response.output_text.delta","output_index":1,"content_index":0,"delta":"Listing "}),
            ),
            (
                "response.output_text.delta",
                json!({"type":"response.output_text.delta","output_index":1,"content_index":0,"delta":"files."}),
            ),
            (
                "response.output_item.done",
                json!({"type":"response.output_item.done","output_index":1,"item":{"type":"message","id":"msg_789","status":"completed","role":"assistant","phase":"commentary","content":[{"type":"output_text","text":"Listing files.","annotations":[]}]}}),
            ),
            (
                "response.output_item.added",
                json!({"type":"response.output_item.added","output_index":2,"item":{"type":"function_call","id":"fc_456","call_id":"call_XYZ","name":"bash","arguments":"","status":"in_progress"}}),
            ),
            (
                "response.function_call_arguments.delta",
                json!({"type":"response.function_call_arguments.delta","output_index":2,"item_id":"fc_456","delta":"{\"command\":"}),
            ),
            (
                "response.function_call_arguments.delta",
                json!({"type":"response.function_call_arguments.delta","output_index":2,"item_id":"fc_456","delta":"\"ls -la\"}"}),
            ),
            (
                "response.function_call_arguments.done",
                json!({"type":"response.function_call_arguments.done","output_index":2,"item_id":"fc_456","arguments":"{\"command\":\"ls -la\"}"}),
            ),
            (
                "response.output_item.done",
                json!({"type":"response.output_item.done","output_index":2,"item":{"type":"function_call","id":"fc_456","call_id":"call_XYZ","name":"bash","arguments":"{\"command\":\"ls -la\"}","status":"completed"}}),
            ),
            (
                "response.completed",
                json!({"type":"response.completed","response":{"id":"resp_123","status":"completed","output":[{"type":"reasoning","id":"rs_abc","summary":[],"encrypted_content":"gAAAAB-encrypted"}],"usage":{"input_tokens":5000,"input_tokens_details":{"cached_tokens":4000},"output_tokens":250,"output_tokens_details":{"reasoning_tokens":120},"total_tokens":5250}}}),
            ),
        ])
    }

    #[tokio::test]
    async fn batch_11_item_done_replaces_closed_slot_and_parse_status() {
        let item = |i: i64, args: &str| {
            json!({"type":"function_call", "id":format!("fc_{i}"),
            "call_id":format!("call_{i}"), "name":"bash", "arguments":args})
        };
        let mut events = Vec::new();
        for (i, args) in [(0, "{"), (1, "{}"), (2, "{}")] {
            events.push((
                "",
                json!({"type":"response.output_item.added","output_index":i,"item":item(i, "")}),
            ));
            events.push(("", json!({"type":"response.function_call_arguments.delta","output_index":i,"delta":args})));
        }
        for (i, args) in [(0, r#"{"command":"test"}"#), (1, "[1]"), (2, "{}")] {
            events.push((
                "",
                json!({"type":"response.output_item.done","output_index":i,"item":item(i, args)}),
            ));
        }
        events.push((
            "",
            json!({"type":"response.completed","response":{"status":"completed"}}),
        ));
        let server = serve(Canned::sse(sse_body(&events))).await;
        let mut m = model();
        m.base_url = server.base_url.clone();
        let ctx = normalize_context("", &[tool()], vec![Message::User(UserMessage::new("go"))]);
        let msg = OpenAIResponsesProvider
            .stream(&m, &ctx, &opts())
            .result()
            .await;
        let calls = msg.tool_calls();
        assert_eq!(calls[0].arguments, json!({"command":"test"}));
        assert!(calls[0].arguments_error.is_none());
        assert!(calls[1].arguments_error.is_some());
    }

    #[tokio::test]
    async fn streams_recorded_response() {
        let server = serve(Canned::sse(recorded_sse())).await;
        let mut m = model();
        m.base_url = server.base_url.clone();
        let ctx = normalize_context(
            "sys",
            &[tool()],
            vec![Message::User(UserMessage::new("ls"))],
        );
        let mut o = opts();
        o.reasoning = Some(ThinkingLevel::Low);
        let (types, msg) = collect(OpenAIResponsesProvider.stream(&m, &ctx, &o)).await;
        assert_eq!(
            types,
            vec![
                "start",
                "thinking_start",
                "thinking_delta",
                "thinking_delta",
                "thinking_delta",
                "thinking_end",
                "text_start",
                "text_delta",
                "text_delta",
                "text_end",
                "toolcall_start",
                "toolcall_delta",
                "toolcall_delta",
                "toolcall_end",
                "done"
            ]
        );
        assert_eq!(msg.stop_reason, StopReason::ToolUse);
        assert_eq!(msg.raw_stop_reason.as_deref(), Some("completed"));
        assert_eq!(msg.response_id.as_deref(), Some("resp_123"));
        assert_eq!(msg.response_model.as_deref(), Some("gpt-5-2025-08-07"));
        match &msg.content[0] {
            Content::Thinking(t) => {
                assert_eq!(t.thinking, "**Planning** the listing.");
                let sig: Value =
                    serde_json::from_str(t.thinking_signature.as_deref().unwrap()).unwrap();
                assert_eq!(sig["id"], "rs_abc");
                assert_eq!(
                    sig["encrypted_content"], "gAAAAB-encrypted",
                    "backfilled from response.completed"
                );
            }
            other => panic!("{other:?}"),
        }
        match &msg.content[1] {
            Content::Text(t) => {
                assert_eq!(t.text, "Listing files.");
                assert_eq!(
                    t.text_signature.as_deref(),
                    Some(r#"{"v":1,"id":"msg_789","phase":"commentary"}"#)
                );
            }
            other => panic!("{other:?}"),
        }
        let tc = msg.tool_calls()[0];
        assert_eq!(tc.id, "call_XYZ|fc_456");
        assert_eq!(tc.arguments, json!({"command":"ls -la"}));
        assert_eq!(msg.usage.input, 1000);
        assert_eq!(msg.usage.cache_read, 4000);
        assert_eq!(msg.usage.output, 250);
        assert_eq!(msg.usage.reasoning, Some(120));
        assert_eq!(msg.usage.total_tokens, 5250);
        let expected = (1000.0 * 1.25 + 250.0 * 10.0 + 4000.0 * 0.125) / 1e6;
        assert!((msg.usage.cost.total - expected).abs() < 1e-12);
        let req = server.last();
        assert_eq!(req.path, "/responses");
        assert_eq!(req.body["reasoning"]["effort"], "low");
    }

    #[tokio::test]
    async fn errors_incomplete_and_failed() {
        let ctx = normalize_context("", &[], vec![Message::User(UserMessage::new("hi"))]);
        let mut m = model();

        let server = serve(Canned::json(401, r#"{"error":{"message":"Incorrect API key provided","type":"invalid_request_error","code":"invalid_api_key"}}"#)).await;
        m.base_url = server.base_url.clone();
        let msg = OpenAIResponsesProvider
            .stream(&m, &ctx, &opts())
            .result()
            .await;
        assert_eq!(msg.stop_reason, StopReason::Error);
        assert_eq!(
            msg.error_message.as_deref(),
            Some("HTTP 401: authentication failed")
        );

        let body = sse_body(&[
            (
                "response.output_item.added",
                json!({"type":"response.output_item.added","output_index":0,"item":{"type":"message","id":"m1","content":[]}}),
            ),
            (
                "response.output_text.delta",
                json!({"type":"response.output_text.delta","output_index":0,"delta":"cut"}),
            ),
            (
                "response.incomplete",
                json!({"type":"response.incomplete","response":{"id":"r","status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"usage":{"input_tokens":10,"output_tokens":5,"total_tokens":15}}}),
            ),
        ]);
        let server = serve(Canned::sse(body)).await;
        m.base_url = server.base_url.clone();
        let msg = OpenAIResponsesProvider
            .stream(&m, &ctx, &opts())
            .result()
            .await;
        assert_eq!(msg.stop_reason, StopReason::Length);
        assert_eq!(
            msg.raw_stop_reason.as_deref(),
            Some("incomplete.max_output_tokens")
        );
        assert_eq!(msg.text(), "cut");

        let body = sse_body(&[(
            "response.failed",
            json!({"type":"response.failed","response":{"id":"r","status":"failed","error":{"code":"server_error","message":"The server had an error"}}}),
        )]);
        let server = serve(Canned::sse(body)).await;
        m.base_url = server.base_url.clone();
        let msg = OpenAIResponsesProvider
            .stream(&m, &ctx, &opts())
            .result()
            .await;
        assert_eq!(msg.stop_reason, StopReason::Error);
        assert_eq!(msg.error_message.as_deref(), Some("server_error"));

        let body = sse_body(&[(
            "response.created",
            json!({"type":"response.created","response":{"id":"r"}}),
        )]);
        let server = serve(Canned::sse(body)).await;
        m.base_url = server.base_url.clone();
        let msg = OpenAIResponsesProvider
            .stream(&m, &ctx, &opts())
            .result()
            .await;
        assert_eq!(
            msg.error_message.as_deref(),
            Some("OpenAI Responses stream ended before a terminal response event")
        );
    }

    #[test]
    fn batch_31_tool_replacement_charges_only_growth() {
        let m = model();
        let (mut w, _s) = AssistantStream::channel(&m);
        let mut state = StreamState::with_grammar(&m, Default::default());
        state.create_slot(&mut w, 0, &json!({"type":"function_call"}));
        w.test_remaining(2);
        state.tool_args(&mut w, 0, "{", false);
        state.tool_args(&mut w, 0, "{}", true);
        state.tool_args(&mut w, 0, "{}", true);
        assert!(!w.is_finished());
        state.tool_args(&mut w, 0, "{} ", true);
        assert!(w.is_finished());
        assert_eq!(state.slots[&0].json, "{}");
    }

    #[test]
    fn batch_31_terminal_requires_consistent_status() {
        let m = model();
        for (ty, status, reason, expected) in [
            (
                "response.incomplete",
                None,
                Some("max_output_tokens"),
                Some(StopReason::Length),
            ),
            ("response.incomplete", None, None, None),
            ("response.incomplete", Some("completed"), None, None),
            ("response.completed", Some("in_progress"), None, None),
            ("response.completed", Some("queued"), None, None),
            ("response.completed", None, None, Some(StopReason::ToolUse)),
        ] {
            let (mut w, _stream) = AssistantStream::channel(&m);
            let mut state = StreamState::with_grammar(&m, Default::default());
            state.item_done(
                &mut w,
                0,
                &json!({"type":"function_call","name":"read","id":"x","arguments":"{}"}),
            );
            let mut response = json!({});
            if let Some(s) = status {
                response["status"] = json!(s);
            }
            if let Some(r) = reason {
                response["incomplete_details"] = json!({"reason":r});
            }
            state
                .handle(&mut w, &json!({"type":ty,"response":response}))
                .unwrap();
            assert_eq!(state.finish("missing").ok(), expected, "{ty} {status:?}");
        }
    }

    #[tokio::test]
    async fn batch_31_responses_terminal_does_not_wait_for_eof() {
        let ctx = normalize_context("", &[], vec![Message::User(UserMessage::new("hi"))]);
        for (body, expected) in [
            (recorded_sse(), StopReason::ToolUse),
            ("data: [DONE]\n\n".into(), StopReason::Error),
        ] {
            let server = serve(Canned::sse(body).hanging()).await;
            let mut m = model();
            m.base_url = server.base_url.clone();
            let stream = OpenAIResponsesProvider.stream(&m, &ctx, &opts());
            let result = tokio::time::timeout(std::time::Duration::from_secs(2), stream.result())
                .await
                .unwrap();
            assert_eq!(result.stop_reason, expected);
        }
    }

    #[tokio::test]
    async fn batch_31_consumer_drop_and_queue_limit_stop_network() {
        let ctx = normalize_context("", &[], vec![Message::User(UserMessage::new("hi"))]);
        for drop_early in [true, false] {
            let mut body = sse_body(&[(
                "response.output_item.added",
                json!({"type":"response.output_item.added","output_index":0,"item":{"type":"message"}}),
            )]);
            if !drop_early {
                body.push_str(
                    &sse_body(&[(
                        "response.output_text.delta",
                        json!({"type":"response.output_text.delta","output_index":0,"delta":"x"}),
                    )])
                    .repeat(1100),
                );
            }
            let server = serve(Canned::sse(body).hanging()).await;
            let mut m = model();
            m.base_url = server.base_url.clone();
            let o = opts();
            let mut stream = OpenAIResponsesProvider.stream(&m, &ctx, &o);
            assert_eq!(stream.next().await.unwrap().type_name(), "start");
            let mut stream = Some(stream);
            if drop_early {
                drop(stream.take());
            }
            tokio::time::timeout(
                std::time::Duration::from_secs(2),
                server.disconnected.notified(),
            )
            .await
            .unwrap();
            if let Some(s) = stream {
                let msg = s.result().await;
                assert!(msg.error_message.unwrap().contains("队列"));
            }
            assert!(!o.cancel.is_cancelled());
        }
    }

    #[test]
    fn batch_31_closed_slots_and_replacements_cannot_exceed_budget() {
        let m = model();
        for kind in [
            "message",
            "reasoning",
            "function_call",
            "custom_tool_call",
            "replace",
            "signature",
        ] {
            let (mut w, _stream) = AssistantStream::channel(&m);
            let mut state = StreamState::with_grammar(&m, Default::default());
            let ty = if kind == "replace" {
                "message"
            } else if kind == "signature" {
                "reasoning"
            } else {
                kind
            };
            state.create_slot(&mut w, 0, &json!({"type":ty}));
            state.create_slot(&mut w, 1, &json!({"type":"message"}));
            w.test_remaining(2);
            match kind {
                "message" => state.text_delta(&mut w, 0, "abc"),
                "reasoning" => state.thinking_delta(&mut w, 0, "abc"),
                "function_call" => state.tool_args(&mut w, 0, "abc", false),
                "custom_tool_call" => state.custom_tool_input(&mut w, 0, "abc", true),
                "replace" => state.item_done(
                    &mut w,
                    0,
                    &json!({"type":"message","content":[{"type":"output_text","text":"abc"}]}),
                ),
                _ => state.item_done(
                    &mut w,
                    0,
                    &json!({"type":"reasoning","encrypted_content":"abc"}),
                ),
            }
            assert!(w.is_finished(), "{kind}");
            assert!(!serde_json::to_string(&w.partial.content)
                .unwrap()
                .contains("abc"));
            assert!(state.slots.get(&0).is_none_or(|s| s.json.is_empty()));
        }
    }

    #[tokio::test]
    async fn cancellation_aborts() {
        let body = sse_body(&[
            (
                "response.output_item.added",
                json!({"type":"response.output_item.added","output_index":0,"item":{"type":"message","id":"m1","content":[]}}),
            ),
            (
                "response.output_text.delta",
                json!({"type":"response.output_text.delta","output_index":0,"delta":"partial"}),
            ),
        ]);
        let server = serve(Canned::sse(body).hanging()).await;
        let mut m = model();
        m.base_url = server.base_url.clone();
        let ctx = normalize_context("", &[], vec![Message::User(UserMessage::new("hi"))]);
        let o = opts();
        let mut s = OpenAIResponsesProvider.stream(&m, &ctx, &o);
        while let Some(ev) = s.next().await {
            if ev.type_name() == "text_delta" {
                break;
            }
        }
        o.cancel.cancel();
        let msg = s.result().await;
        assert_eq!(msg.stop_reason, StopReason::Aborted);
        assert_eq!(msg.text(), "partial");
    }

    fn grammar_patch_tool() -> Tool {
        Tool {
            name: "apply_patch".into(),
            description: "Apply patch".into(),
            parameters: json!({
                "type": "object",
                "properties": {"patch": {"type": "string"}},
                "required": ["patch"]
            }),
            constrained_sampling: Some(crate::constrained::ConstrainedSampling::Grammar {
                variants: crate::constrained::GrammarVariants {
                    openai_lark: Some("start: /.+/".into()),
                    openai_regex: None,
                },
            }),
        }
    }

    fn catalog_grammar_case(provider: &str, id: &str, enabled: bool) {
        for call_id in ["call_1", "call_1|ctc_1"] {
            check_grammar_replay(provider, id, enabled, call_id);
        }
    }

    fn check_grammar_replay(provider: &str, id: &str, enabled: bool, call_id: &str) {
        use crate::providers::{azure_openai_responses as azure, openai_codex_responses as codex};
        let mut m = crate::models::get_model(provider, id).unwrap();
        assert_eq!(m.compat_bool("supportsOpenAIGrammarTools"), Some(true));
        assert_eq!(m.compat_bool("supportsGrammarTools"), None);
        let tool = grammar_patch_tool();
        let call = Message::Assistant(AssistantMessage {
            provider: m.provider.clone(),
            api: m.api.clone(),
            model: m.id.clone(),
            stop_reason: StopReason::ToolUse,
            content: vec![Content::ToolCall(ToolCall {
                id: call_id.into(),
                name: "apply_patch".into(),
                arguments: json!({"patch":"patch-text"}),
                namespace: None,
                thought_signature: None,
                arguments_error: None,
            })],
            ..Default::default()
        });
        let result = Message::ToolResult(ToolResultMessage {
            tool_call_id: call_id.into(),
            tool_name: "apply_patch".into(),
            content: vec![Content::text("ok")],
            details: None,
            is_error: false,
            timestamp: 1,
            duration_ms: None,
        });
        let ctx = normalize_context(
            "",
            &[tool],
            vec![Message::User(UserMessage::new("patch")), call, result],
        );
        for custom in [enabled, false] {
            let mut o = opts();
            let b = match provider {
                "openai-codex" => {
                    o.api_key = Some(codex::tests::fake_token("grammar"));
                    codex::build_request(&m, &ctx, &o).unwrap().body
                }
                "azure" => {
                    azure::build_request_with_env(&m, &ctx, &o, &|key| {
                        (key == "AZURE_OPENAI_BASE_URL")
                            .then(|| "https://r.openai.azure.com".to_owned())
                    })
                    .unwrap()
                    .body
                }
                _ => build_request(&m, &ctx, &o).unwrap().body,
            };
            assert_eq!(
                b["tools"][0]["type"],
                if custom { "custom" } else { "function" },
                "{provider}"
            );
            let items = b["input"].as_array().unwrap();
            let kinds: Vec<_> = items
                .iter()
                .filter(|item| item["call_id"] == "call_1")
                .map(|item| item["type"].as_str().unwrap())
                .collect();
            if custom {
                assert_eq!(b["tools"][0]["format"]["syntax"], "lark");
                assert_eq!(kinds, ["custom_tool_call", "custom_tool_call_output"]);
                assert!(items.iter().any(|i| i["input"] == "patch-text"));
            } else {
                assert_eq!(
                    kinds,
                    ["function_call", "function_call_output"],
                    "{provider} {call_id}"
                );
                let call = items.iter().find(|i| i["type"] == "function_call").unwrap();
                assert_eq!(call["arguments"], r#"{"patch":"patch-text"}"#);
                assert!(call.get("id").is_none());
            }
            m.compat.as_mut().unwrap()["supportsGrammarTools"] = json!(false);
        }
    }

    #[test]
    fn batch_52_catalog_openai_grammar() {
        catalog_grammar_case("openai", "gpt-5", true);
    }
    #[test]
    fn batch_52_catalog_codex_grammar() {
        catalog_grammar_case("openai-codex", "gpt-5.6-luna", true);
    }
    #[test]
    fn batch_52_catalog_azure_uses_function() {
        catalog_grammar_case("azure", "gpt-5", false);
    }

    #[test]
    fn batch_52_catalog_effort_disabled_even_with_configuration_updates() {
        let mut m = crate::models::get_model("opencode", "grok-build-0.1").unwrap();
        assert_eq!(m.compat_bool("supportsReasoningEffort"), Some(false));
        let ctx = normalize_context("", &[], vec![Message::User(UserMessage::new("test"))]);
        let mut o = opts();
        for mid in [false, true] {
            if mid {
                m.compat.as_mut().unwrap()["supportsMidConvoEffort"] = json!(true);
            }
            for level in [Some(ThinkingLevel::High), Some(ThinkingLevel::Off), None] {
                o.reasoning = level;
                let req = build_request(&m, &ctx, &o).unwrap();
                assert!(
                    req.body.pointer("/reasoning/effort").is_none(),
                    "{}",
                    req.body["reasoning"]
                );
                assert!(req.provider_thinking_level.is_none());
                assert!(!req.body["input"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|item| item["type"] == "configuration_update"));
            }
        }
    }

    #[tokio::test]
    async fn grammar_custom_tool_declares_streams_replays_and_falls_back() {
        let patch_tool = grammar_patch_tool();

        // 1. 不支持 Grammar 时自动回退普通 JSON function 工具
        let m_plain = model();
        let ctx = normalize_context(
            "",
            std::slice::from_ref(&patch_tool),
            vec![Message::User(UserMessage::new("patch"))],
        );
        let req_plain = build_request(&m_plain, &ctx, &opts()).unwrap();
        assert_eq!(req_plain.body["tools"][0]["type"], "function");

        // 2. 支持 Grammar 时声明 type="custom" + lark 语法，并流式解析 custom_tool_call
        let mut m_grammar = model();
        m_grammar.compat = Some(json!({"supportsGrammarTools": true}));
        let req_grammar = build_request(&m_grammar, &ctx, &opts()).unwrap();
        assert_eq!(req_grammar.body["tools"][0]["type"], "custom");
        assert_eq!(req_grammar.body["tools"][0]["format"]["syntax"], "lark");

        let body = sse_body(&[
            (
                "response.output_item.added",
                json!({"type":"response.output_item.added","output_index":0,"item":{"type":"custom_tool_call","id":"ctc_1","call_id":"call_1","name":"apply_patch","input":""}}),
            ),
            (
                "response.custom_tool_call_input.delta",
                json!({"type":"response.custom_tool_call_input.delta","output_index":0,"delta":"*** Begin Patch\n"}),
            ),
            (
                "response.custom_tool_call_input.done",
                json!({"type":"response.custom_tool_call_input.done","output_index":0,"input":"*** Begin Patch\n*** End Patch\n"}),
            ),
            (
                "response.output_item.done",
                json!({"type":"response.output_item.done","output_index":0,"item":{"type":"custom_tool_call","id":"ctc_1","call_id":"call_1","name":"apply_patch","input":"*** Begin Patch\n*** End Patch\n"}}),
            ),
            (
                "response.completed",
                json!({"type":"response.completed","response":{"id":"resp_1","status":"completed"}}),
            ),
        ]);
        let server = serve(Canned::sse(body)).await;
        m_grammar.base_url = server.base_url.clone();
        let msg = OpenAIResponsesProvider
            .stream(&m_grammar, &ctx, &opts())
            .result()
            .await;
        assert_eq!(msg.stop_reason, StopReason::ToolUse);
        let calls = msg.tool_calls();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "call_1|ctc_1");
        assert_eq!(
            calls[0].arguments,
            json!({"patch": "*** Begin Patch\n*** End Patch\n"})
        );

        // 3. 历史回放：同协议回放为 custom_tool_call + custom_tool_call_output
        let replay_ctx = normalize_context(
            "",
            &[patch_tool],
            vec![
                Message::User(UserMessage::new("patch")),
                Message::Assistant(msg),
                Message::ToolResult(ToolResultMessage {
                    tool_call_id: "call_1|ctc_1".into(),
                    tool_name: "apply_patch".into(),
                    content: vec![Content::text("ok")],
                    details: None,
                    is_error: false,
                    timestamp: 0,
                    duration_ms: None,
                }),
            ],
        );
        let replay_req = build_request(&m_grammar, &replay_ctx, &opts()).unwrap();
        let input_items = replay_req.body["input"].as_array().unwrap();
        assert!(input_items
            .iter()
            .any(|i| i["type"] == "custom_tool_call" && i["call_id"] == "call_1"));
        assert!(input_items
            .iter()
            .any(|i| i["type"] == "custom_tool_call_output" && i["call_id"] == "call_1"));
    }
}
