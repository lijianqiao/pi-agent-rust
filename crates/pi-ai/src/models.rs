//! Built-in model catalog.
//!
//! The data files are copied from the published `@earendil-works/pi-ai@1.10.0` npm
//! package (dist/providers/data/*.json, MIT licensed) and embedded at compile time.
//! Anthropic 目录同步至 1.11.0。

use crate::types::Model;
use once_cell::sync::Lazy;

macro_rules! data {
    ($($name:literal),* $(,)?) => {
        &[$(($name, include_str!(concat!("../data/", $name, ".json")))),*]
    };
}

static DATA: &[(&str, &str)] = data!(
    "amazon-bedrock",
    "ant-ling",
    "anthropic",
    "azure",
    "baseten",
    "cerebras",
    "cloudflare-ai-gateway",
    "cloudflare-workers-ai",
    "deepseek",
    "fireworks",
    "github-copilot",
    "google-ai-ultra",
    "google-vertex",
    "google",
    "groq",
    "huggingface",
    "kimi-coding",
    "meta",
    "minimax-cn",
    "minimax",
    "mistral",
    "moonshotai-cn",
    "moonshotai",
    "nvidia",
    "openai-codex",
    "openai",
    "opencode-go",
    "opencode",
    "openrouter",
    "qwen-token-plan-cn",
    "qwen-token-plan-individual-cn",
    "qwen-token-plan-individual",
    "qwen-token-plan",
    "radius",
    "together",
    "typesafe",
    "vercel-ai-gateway",
    "xai",
    "xiaomi-token-plan-ams",
    "xiaomi-token-plan-cn",
    "xiaomi-token-plan-sgp",
    "xiaomi",
    "zai-coding-cn",
    "zai",
);

static MODELS: Lazy<Vec<Model>> = Lazy::new(|| {
    let mut out = vec![];
    for (provider, json) in DATA {
        let Ok(serde_json::Value::Object(apis)) = serde_json::from_str::<serde_json::Value>(json)
        else {
            continue;
        };
        for (_api, models) in apis {
            let serde_json::Value::Object(models) = models else {
                continue;
            };
            for (key, m) in models {
                // Only chat models; image/classifier models are not used by the agent.
                if !key.starts_with("chat:") {
                    continue;
                }
                if m.get("enabled").and_then(|e| e.as_bool()) == Some(false) {
                    continue;
                }
                if let Ok(mut model) = serde_json::from_value::<Model>(m) {
                    if model.provider.is_empty() {
                        model.provider = provider.to_string();
                    }
                    out.push(model);
                }
            }
        }
    }
    out
});

/// Every built-in chat model.
pub fn builtin_models() -> &'static [Model] {
    &MODELS
}

/// Built-in providers, sorted.
pub fn builtin_providers() -> Vec<String> {
    let mut v: Vec<String> = MODELS.iter().map(|m| m.provider.clone()).collect();
    v.sort();
    v.dedup();
    v
}

pub fn get_model(provider: &str, id: &str) -> Option<Model> {
    MODELS
        .iter()
        .find(|m| m.provider == provider && m.id == id)
        .cloned()
}

pub fn models_for_provider(provider: &str) -> Vec<Model> {
    MODELS
        .iter()
        .filter(|m| m.provider == provider)
        .cloned()
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn m7_catalog_models_have_adapters() {
        for provider in [
            "azure",
            "amazon-bedrock",
            "google-vertex",
            "openai-codex",
            "mistral",
        ] {
            let models = models_for_provider(provider);
            assert!(!models.is_empty(), "{provider} missing from catalog");
            for model in models {
                assert!(
                    crate::provider::get_provider(&model.api).is_some(),
                    "{provider}: {}",
                    model.api
                );
            }
        }
    }

    #[test]
    fn google_ai_ultra_contains_helium_and_clean_display_names() {
        use crate::types::ThinkingLevel::*;
        let m = get_model("google-ai-ultra", "gemini-helium").unwrap();
        assert_eq!(
            m.supported_thinking_levels(),
            [Minimal, Low, Medium, High, Xhigh]
        );
        for id in ["gemini-4-hydrogen", "gemini-4-carbon", "gemini-4-neon"] {
            assert!(!get_model("google-ai-ultra", id)
                .unwrap()
                .name
                .contains("4 "));
        }
        for m in builtin_models()
            .iter()
            .filter(|m| m.api.starts_with("google-"))
        {
            assert!(
                matches!(m.compat_str("thinkingConfig"), Some("budget" | "level")),
                "{}",
                m.id
            );
            assert!(m.compat_bool("requiresToolCallId").is_some(), "{}", m.id);
        }
    }

    #[test]
    fn catalog_loads() {
        assert!(
            builtin_models().len() > 100,
            "only {} models",
            builtin_models().len()
        );
        let providers = builtin_providers();
        for p in ["anthropic", "openai", "google", "openrouter", "groq", "xai"] {
            assert!(providers.iter().any(|x| x == p), "missing {p}");
        }
        let any_anthropic = models_for_provider("anthropic");
        assert!(any_anthropic.iter().all(|m| m.api == "anthropic-messages"));
    }

    #[test]
    fn copilot_removes_retired_grok_4_5_and_keeps_grok_4_7_and_other_providers() {
        assert!(
            get_model("github-copilot", "grok-4.5").is_none(),
            "github-copilot/grok-4.5 should be removed from built-in catalog"
        );
        let grok47 = get_model("github-copilot", "grok-4.7")
            .expect("github-copilot/grok-4.7 should remain in built-in catalog");
        assert_eq!(grok47.api, "openai-responses");
        assert_eq!(builtin_models().len(), 1695);
        for (provider, id) in [
            ("xai", "grok-4.5"),
            ("opencode", "grok-4.5"),
            ("openrouter", "x-ai/grok-4.5"),
            ("vercel-ai-gateway", "spacexai/grok-4.5"),
        ] {
            assert!(
                get_model(provider, id).is_some(),
                "{provider}/{id} must be preserved"
            );
        }
    }
}
