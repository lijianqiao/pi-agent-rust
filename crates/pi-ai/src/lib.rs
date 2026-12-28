//! pi-ai: unified LLM API for pi-agent-rust.
//!
//! Rust port of `@earendil-works/pi-ai` (MIT, Earendil Inc.).

pub mod constrained;
pub mod cost;
pub mod env_keys;
pub mod google_compat;
pub mod json_parse;
pub mod models;
pub mod overflow;
pub mod preferred;
pub mod provider;
pub mod provider_defaults;
pub use provider_defaults::ProviderDefaultModel;
pub mod providers;
pub mod sse;
pub mod stream;
pub mod transcript;
pub mod types;

pub use provider::{
    complete_simple, get_provider, register_provider, stream_simple, supports_codex_ws,
    supports_codex_zstd, ApiProvider, CacheRetention, StreamOptions, ToolChoice, Transport,
};
pub use stream::{AssistantMessageEvent, AssistantStream, StreamWriter};
pub use tokio_util::sync::CancellationToken;
pub use types::*;
pub mod retry;
pub mod validation;
