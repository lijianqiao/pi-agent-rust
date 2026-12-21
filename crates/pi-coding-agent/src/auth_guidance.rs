//! Messages shown when no model or API key is available (port of `core/auth-guidance.ts`).

use crate::config::get_docs_path;

fn docs(name: &str) -> String {
    get_docs_path().join(name).display().to_string()
}

fn auth_help() -> String {
    format!(
        "Use /login to log into a provider via OAuth or API key. See:\n  {}\n  {}",
        docs("providers.md"),
        docs("models.md")
    )
}

pub fn format_no_models_available_message() -> String {
    format!("No models available. {}", auth_help())
}

pub fn format_no_model_selected_message() -> String {
    format!(
        "No model selected.\n\n{}\n\nThen use /model to select a model.",
        auth_help()
    )
}

pub fn format_no_api_key_found_message(provider: Option<&str>) -> String {
    let who = provider.unwrap_or("the selected model");
    format!("No API key found for {who}.\n\n{}", auth_help())
}
