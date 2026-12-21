//! Google 目录标志优先；只为旧目录和自定义模型保留 ID 推断。
use crate::types::Model;
use once_cell::sync::Lazy;
use regex::Regex;

static GEMINI_MAJOR: Lazy<Regex> = Lazy::new(|| Regex::new(r"gemini(?:-live)?-(\d+)").unwrap());
static GEMINI_3_PRO_FLASH: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"gemini-3(?:\.\d+)?-(?:pro|flash)").unwrap());
static GEMMA_4: Lazy<Regex> = Lazy::new(|| Regex::new(r"gemma-?4").unwrap());

pub(crate) fn gemini_major_version(model_id: &str) -> Option<u64> {
    GEMINI_MAJOR
        .captures(&model_id.to_lowercase())?
        .get(1)?
        .as_str()
        .parse()
        .ok()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GoogleThinkingConfigMode {
    Level,
    Budget,
}

pub fn parse_thinking_config_mode(model: &Model) -> Option<GoogleThinkingConfigMode> {
    match model.compat_str("thinkingConfig")? {
        "level" => Some(GoogleThinkingConfigMode::Level),
        "budget" => Some(GoogleThinkingConfigMode::Budget),
        _ => None,
    }
}

pub fn uses_google_thinking_level(model: &Model) -> bool {
    match parse_thinking_config_mode(model) {
        Some(mode) => mode == GoogleThinkingConfigMode::Level,
        None => uses_google_thinking_level_by_id(&model.id),
    }
}

pub fn uses_google_thinking_level_by_id(model_id: &str) -> bool {
    let id = model_id.to_lowercase();
    GEMINI_3_PRO_FLASH.is_match(&id)
        || gemini_major_version(&id).unwrap_or(0) >= 4
        || id == "gemini-flash-latest"
        || id == "gemini-flash-lite-latest"
        || GEMMA_4.is_match(&id)
}

pub fn requires_tool_call_id(model: &Model) -> bool {
    model
        .compat_bool("requiresToolCallId")
        .unwrap_or_else(|| requires_tool_call_id_by_id(&model.id))
}

pub fn requires_tool_call_id_by_id(model_id: &str) -> bool {
    model_id.starts_with("claude-")
        || model_id.starts_with("gpt-oss-")
        || gemini_major_version(model_id).is_some_and(|v| v >= 3)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn reads_compat_flags_before_id_regex() {
        let mut m = Model::new("custom", "google-generative-ai", "google", "");
        m.compat = Some(json!({"thinkingConfig":"level","requiresToolCallId":true}));
        assert!(uses_google_thinking_level(&m) && requires_tool_call_id(&m));
        m.id = "gemini-3-pro-preview".into();
        m.compat = Some(json!({"thinkingConfig":"budget","requiresToolCallId":false}));
        assert!(!uses_google_thinking_level(&m) && !requires_tool_call_id(&m));
        for flags in [
            None,
            Some(json!({"thinkingConfig":"unknown","requiresToolCallId":"false"})),
        ] {
            m.compat = flags;
            assert!(uses_google_thinking_level(&m) && requires_tool_call_id(&m));
        }
    }

    #[test]
    fn google_compat_has_no_runtime_imports() {
        let source = include_str!("google_compat.rs")
            .split("#[cfg(test)]")
            .next()
            .unwrap();
        for dependency in ["reqwest", "tokio", "crate::providers", "crate::stream"] {
            assert!(
                !source.contains(dependency),
                "目录逻辑不应依赖 {dependency}"
            );
        }
    }
}
