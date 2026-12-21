//! Recognize context-window overflow (port of `utils/overflow.ts`).
//!
//! The Rust `regex` crate has no look-around, so `(?<![a-z0-9_])x(?![a-z0-9_])` is written as
//! `(?:^|[^a-z0-9_])x(?:$|[^a-z0-9_])`, which matches the same strings.

use crate::types::{AssistantMessage, StopReason};
use once_cell::sync::Lazy;
use regex::Regex;

fn compile(ps: &[&str]) -> Vec<Regex> {
    ps.iter()
        .map(|p| Regex::new(&format!("(?i){p}")).expect("overflow pattern"))
        .collect()
}

static OVERFLOW_PATTERNS: Lazy<Vec<Regex>> = Lazy::new(|| {
    compile(&[
        r"prompt (?:is )?too long",                           // Anthropic, z.ai
        r"prompt exceeds max length",                         // z.ai CN
        r"(?:^|[^a-z0-9_])request_too_large(?:$|[^a-z0-9_])", // Anthropic byte-size code
        r"decoded body exceeds \d+ bytes",                    // OpenCode Go
        r"input is too long for requested model",             // Amazon Bedrock
        r"exceeds the context window",                        // OpenAI
        r"exceeds (?:the )?(?:model'?s )?maximum context length(?: of [\d,]+ tokens?|\s*\([\d,]+\))", // LiteLLM
        r"context window exceeded", // LiteLLM pre-call check
        r"input token count.*exceeds the maximum", // Google Gemini
        r"maximum prompt length is \d+", // xAI
        r"reduce the length of the messages", // Groq
        r"maximum context length is \d+ tokens", // OpenRouter
        r"exceeds (?:the )?maximum allowed input length of [\d,]+ tokens?", // OpenRouter/Poolside
        r"input \(\d+ tokens\) is longer than the model'?s context length \(\d+ tokens\)", // Together
        r"exceeds the limit of \d+",           // GitHub Copilot
        r"exceeds the available context size", // llama.cpp
        r"greater than the context length",    // LM Studio
        r"context window exceeds limit",       // MiniMax
        r"exceeded model token limit",         // Kimi
        r"too large for model with \d+ maximum context length", // Mistral
        r"prompt has [\d,]+ tokens?, but the configured context size is [\d,]+ tokens?", // DS4
        r"model_context_window_exceeded",      // z.ai finish_reason
        r"prompt too long; exceeded (?:max )?context length", // Ollama
        r"range of input length should be",    // DashScope / Qwen
        r"context[_ ]length[_ ]exceeded",      // generic
        r"too many tokens",                    // generic
        r"token limit exceeded",               // generic
        r"^(?:[\w -]+ API error \(413\):|413(?:\s|:|$))",
    ])
});

static CEREBRAS_BODYLESS: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?i)^4(?:00|13)\s*(?:status code)?\s*\(no body\)").unwrap());

static NON_OVERFLOW_PATTERNS: Lazy<Vec<Regex>> = Lazy::new(|| {
    compile(&[
        r"^(Throttling error|Service unavailable):",
        r"rate limit",
        r"too many requests",
    ])
});

/// True if an error text looks like a context-window overflow.
pub fn is_context_overflow_error(error: &str) -> bool {
    !NON_OVERFLOW_PATTERNS.iter().any(|p| p.is_match(error))
        && OVERFLOW_PATTERNS.iter().any(|p| p.is_match(error))
}

/// Kept for older callers: same as [`is_context_overflow_error`].
pub fn is_context_overflow(error: &str) -> bool {
    is_context_overflow_error(error)
}

/// Whether an assistant response failed (or silently degraded) because the context was too
/// large. `context_window` enables the usage-based checks.
pub fn is_context_overflow_message(message: &AssistantMessage, context_window: u64) -> bool {
    // Case 1: error text.
    if message.stop_reason == StopReason::Error {
        if let Some(e) = &message.error_message {
            if !NON_OVERFLOW_PATTERNS.iter().any(|p| p.is_match(e)) {
                if OVERFLOW_PATTERNS.iter().any(|p| p.is_match(e)) {
                    return true;
                }
                if message.provider == "cerebras" && CEREBRAS_BODYLESS.is_match(e) {
                    return true;
                }
            }
        }
    }
    let input = message.usage.input + message.usage.cache_read;
    // Case 2: silent overflow (z.ai) — success, but usage exceeds the window.
    if context_window > 0 && message.stop_reason == StopReason::Stop && input > context_window {
        return true;
    }
    // Case 3: length stop with no output and a full window (Xiaomi MiMo).
    if context_window > 0
        && message.stop_reason == StopReason::Length
        && message.usage.output == 0
        && input as f64 >= context_window as f64 * 0.99
    {
        return true;
    }
    false
}

/// A length stop below the model's intended output limit: the context squeezed the output.
pub fn is_recoverable_length(message: &AssistantMessage, desired_max_output: u64) -> bool {
    message.stop_reason == StopReason::Length
        && desired_max_output > 0
        && message.usage.output < desired_max_output
}

/// Kept for older callers: transient-error classification of an error text.
pub fn is_retryable_error(error: &str) -> bool {
    crate::retry::is_retryable_error_text(error)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects() {
        assert!(is_context_overflow(
            "prompt is too long: 213462 tokens > 200000 maximum"
        ));
        assert!(is_context_overflow(
            "This model's maximum context length is 128000 tokens"
        ));
        assert!(is_context_overflow("Error: request_too_large"));
        assert!(!is_context_overflow("my_request_too_large_x"));
        assert!(!is_context_overflow("invalid api key"));
        assert!(!is_context_overflow(
            "rate limit: too many tokens per minute"
        ));
        let mut m = AssistantMessage {
            stop_reason: StopReason::Stop,
            ..Default::default()
        };
        m.usage.input = 300;
        assert!(is_context_overflow_message(&m, 200));
        assert!(!is_context_overflow_message(&m, 0));
        m.stop_reason = StopReason::Length;
        m.usage.output = 10;
        assert!(is_recoverable_length(&m, 100));
    }
}
