//! Built-in coding tools (port of `core/tools/`).
//!
//! | tool  | file      | notes |
//! |-------|-----------|-------|
//! | read  | read.rs   | head truncation 2000 lines / 50KB, images as attachments |
//! | bash  | bash.rs   | tail truncation, full output to temp file, timeout, abort |
//! | edit  | edit.rs   | exact → fuzzy match, multi-edit, CRLF/BOM preserved |
//! | write | write.rs  | creates parent dirs |
//! | grep  | grep.rs   | native ripgrep-compatible search |
//! | find  | find.rs   | native fd-compatible glob search |
//! | ls    | ls.rs     | sorted, `/` suffix for dirs |

pub mod apply_patch;
pub mod bash;
pub mod edit;
pub mod edit_diff;
pub mod find;
pub mod grep;
pub mod ls;
pub mod mime;
pub mod mutation_queue;
pub mod output;
pub mod path_utils;
pub mod read;
pub mod shell;
mod staged_write;
pub(crate) use staged_write::replace as replace_file;
pub mod truncate;
pub mod write;

use pi_agent::ArcTool;
use std::path::Path;
use std::sync::Arc;

pub use apply_patch::ApplyPatchTool;
pub use bash::{BashTool, BashToolOptions};
pub use edit::EditTool;
pub use find::FindTool;
pub use grep::GrepTool;
pub use ls::LsTool;
pub use read::ReadTool;
pub use write::WriteTool;

/// Names of the built-in tools. `powershell` exists only on Windows in the original.
pub const ALL_TOOL_NAMES: &[&str] = &[
    "read",
    "bash",
    "edit",
    "write",
    "grep",
    "find",
    "ls",
    "apply_patch",
];
/// Tools active by default.
pub const DEFAULT_TOOL_NAMES: &[&str] = &["read", "bash", "edit", "write"];
pub const READ_ONLY_TOOL_NAMES: &[&str] = &["read", "grep", "find", "ls"];

/// System prompt contribution of a tool: one-line snippet and guidelines.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PromptContribution {
    pub snippet: String,
    pub guidelines: Vec<String>,
}

/// Built-in prompt contribution for `name` (bash guidelines only when session env is exposed).
pub fn builtin_prompt_contribution(
    name: &str,
    expose_session_env: bool,
) -> Option<PromptContribution> {
    let (snippet, guidelines): (&str, &[&str]) = match name {
        "read" => (read::READ_SNIPPET, read::READ_GUIDELINES),
        "bash" => (
            bash::BASH_SNIPPET,
            if expose_session_env {
                bash::BASH_GUIDELINES
            } else {
                &[]
            },
        ),
        "edit" => (edit::EDIT_SNIPPET, edit::EDIT_GUIDELINES),
        "write" => (write::WRITE_SNIPPET, write::WRITE_GUIDELINES),
        "grep" => (grep::GREP_SNIPPET, &[]),
        "find" => (find::FIND_SNIPPET, &[]),
        "ls" => (ls::LS_SNIPPET, &[]),
        "apply_patch" => (apply_patch::APPLY_PATCH_SNIPPET, &[]),
        _ => return None,
    };
    Some(PromptContribution {
        snippet: snippet.into(),
        guidelines: guidelines.iter().map(|s| s.to_string()).collect(),
    })
}

#[derive(Default, Clone)]
pub struct ToolsOptions {
    pub bash: BashToolOptions,
    /// Model id to mention when images are read but the model has no image input.
    pub disable_image_resize: bool,
    pub image_unsupported_model: Option<String>,
    pub current_model: Option<Arc<std::sync::Mutex<Option<pi_ai::Model>>>>,
}

/// Create one built-in tool by name.
pub fn create_tool(name: &str, cwd: &Path, options: &ToolsOptions) -> anyhow::Result<ArcTool> {
    Ok(match name {
        "read" => {
            let mut t = ReadTool::new(cwd);
            t.auto_resize = !options.disable_image_resize;
            t.image_unsupported_model = options.image_unsupported_model.clone();
            t.current_model = options.current_model.clone();
            Arc::new(t)
        }
        "bash" => Arc::new(BashTool::new(cwd, options.bash.clone())),
        "edit" => Arc::new(EditTool::new(cwd)),
        "write" => Arc::new(WriteTool::new(cwd)),
        "grep" => Arc::new(GrepTool::new(cwd)),
        "find" => Arc::new(FindTool::new(cwd)),
        "ls" => Arc::new(LsTool::new(cwd)),
        "apply_patch" => Arc::new(ApplyPatchTool::new(cwd)),
        "powershell" => anyhow::bail!("The powershell tool is only available on Windows."),
        other => anyhow::bail!("Unknown tool name: {other}"),
    })
}

/// read, bash, edit, write.
pub fn create_coding_tools(cwd: &Path, options: &ToolsOptions) -> Vec<ArcTool> {
    DEFAULT_TOOL_NAMES
        .iter()
        .map(|n| create_tool(n, cwd, options).unwrap())
        .collect()
}

/// read, grep, find, ls.
pub fn create_read_only_tools(cwd: &Path, options: &ToolsOptions) -> Vec<ArcTool> {
    READ_ONLY_TOOL_NAMES
        .iter()
        .map(|n| create_tool(n, cwd, options).unwrap())
        .collect()
}

/// Every built-in tool.
pub fn create_all_tools(cwd: &Path, options: &ToolsOptions) -> Vec<ArcTool> {
    ALL_TOOL_NAMES
        .iter()
        .map(|n| create_tool(n, cwd, options).unwrap())
        .collect()
}
