//! API implementations.

pub mod anthropic;
pub mod azure_openai_responses;
pub mod bedrock;
pub mod google_interactions;
pub mod google_vertex;
pub mod mistral;
pub mod openai_codex_responses;
pub mod pi_messages;

pub mod common;
pub mod faux;
pub mod google;
pub mod openai_completions;
pub mod openai_responses;
#[cfg(test)]
pub(crate) mod test_server;

use crate::provider::ApiProvider;
use once_cell::sync::Lazy;
use std::sync::Arc;

static FAUX: Lazy<faux::FauxProvider> = Lazy::new(faux::FauxProvider::new);

/// The globally registered faux provider (clones share its response queue).
pub fn global_faux() -> faux::FauxProvider {
    FAUX.clone()
}

/// Providers registered at startup.
pub fn builtin() -> Vec<Arc<dyn ApiProvider>> {
    vec![
        Arc::new(global_faux()),
        Arc::new(anthropic::AnthropicProvider::new()),
        Arc::new(openai_completions::OpenAICompletionsProvider::new()),
        Arc::new(openai_responses::OpenAIResponsesProvider::new()),
        Arc::new(google::GoogleProvider::new()),
        Arc::new(azure_openai_responses::AzureOpenAIResponsesProvider::new()),
        Arc::new(bedrock::BedrockProvider::new()),
        Arc::new(google_vertex::GoogleVertexProvider::new()),
        Arc::new(openai_codex_responses::OpenAICodexResponsesProvider::new()),
        Arc::new(mistral::MistralProvider::new()),
        Arc::new(google_interactions::GoogleInteractionsProvider::new()),
        Arc::new(pi_messages::PiMessagesProvider::new()),
    ]
}
