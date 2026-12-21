//! Context compaction and branch summaries (port of `core/compaction/`).
//!
//! Long sessions outgrow the model's context window. Compaction asks the model to summarize
//! the older part of the conversation and records a `compaction` entry; the session context
//! then starts with that summary followed by the recent messages that were kept.

pub mod branch_summarization;
pub mod core;
pub mod utils;

pub use self::core::*;
pub use branch_summarization::*;
pub use utils::*;
