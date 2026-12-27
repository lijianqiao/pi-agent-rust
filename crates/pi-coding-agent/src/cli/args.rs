use clap::{Parser, ValueEnum};
use pi_ai::ThinkingLevel;
use std::path::PathBuf;

#[derive(Clone, Copy, ValueEnum)]
pub enum Mode {
    Text,
    Json,
    Rpc,
}

fn thinking(value: &str) -> Result<ThinkingLevel, String> {
    ThinkingLevel::parse(value).ok_or_else(|| format!("Invalid thinking level: {value}"))
}

#[derive(Parser)]
#[command(
    name = "pi-rs",
    version,
    about = "Terminal coding agent",
    after_help = "Packages: pi-rs install|remove|update|list [-l] [source]\nLogin: pi-rs login <provider>\nUninstall: pi-rs uninstall\nSelf-update: pi-rs self-update [--check] [--tag <tag>] [--force]"
)]
pub struct Args {
    /// Manage packages in the project .pi directory
    #[arg(short = 'l', long)]
    pub local: bool,
    #[arg(long)]
    pub agent_dir: Option<PathBuf>,
    #[arg(long)]
    pub provider: Option<String>,
    #[arg(long)]
    pub model: Option<String>,
    #[arg(long, value_delimiter = ',')]
    pub models: Option<Vec<String>>,
    #[arg(long)]
    pub api_key: Option<String>,
    #[arg(long, value_parser=thinking)]
    pub thinking: Option<ThinkingLevel>,
    #[arg(long, value_enum)]
    pub mode: Option<Mode>,
    #[arg(short, long)]
    pub print: bool,
    #[arg(long, num_args=0..=1, default_missing_value="")]
    pub list_models: Option<String>,
    /// Export a saved JSONL session to HTML, optionally specifying an output file
    #[arg(long)]
    pub export: Option<String>,
    /// Select built-ins or modify defaults, e.g. --tools +codemode
    #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
    pub tools: Option<Vec<String>>,
    #[arg(long, value_delimiter = ',')]
    pub exclude_tools: Option<Vec<String>>,
    #[arg(long)]
    pub no_tools: bool,
    #[arg(long)]
    pub no_builtin_tools: bool,
    #[arg(long)]
    pub system_prompt: Option<String>,
    #[arg(long)]
    pub append_system_prompt: Vec<String>,
    #[arg(long)]
    pub no_context_files: bool,
    #[arg(long)]
    pub no_skills: bool,
    #[arg(long = "skill")]
    pub skills: Vec<String>,
    #[arg(long = "prompt-template")]
    pub prompts: Vec<String>,
    #[arg(long)]
    pub no_prompt_templates: bool,
    #[arg(short = 'e', long = "extension")]
    pub extensions: Vec<String>,
    #[arg(short = '!', long)]
    pub no_extensions: bool,
    #[arg(long)]
    pub no_mcp: bool,
    /// Trust project settings and executable resources for this invocation
    #[arg(short = 'a', long, conflicts_with = "no_project")]
    pub approve: bool,
    /// Skip project settings, context files and resources even if trusted
    #[arg(long, visible_alias = "no-approve")]
    pub no_project: bool,
    #[arg(long)]
    pub session_dir: Option<PathBuf>,
    #[arg(long, group = "source")]
    pub no_session: bool,
    #[arg(long, group = "source")]
    pub session: Option<String>,
    #[arg(long, group = "source")]
    pub fork: Option<String>,
    #[arg(short = 'c', long = "continue", group = "source")]
    pub continue_session: bool,
    /// Pick a session (interactive only). Use --continue or --session in scripts.
    #[arg(short = 'r', long, group = "source")]
    pub resume: bool,
    #[arg(value_name = "MESSAGE|@FILE")]
    pub messages: Vec<String>,
}

/// `pi-rs self-update` 子命令参数（禁用内置 `--version` 以免与自更新帮助/语义冲突）。
#[derive(Parser)]
#[command(
    name = "pi-rs self-update",
    about = "Check for or install a newer release of pi-rs",
    disable_version_flag = true
)]
pub struct SelfUpdateArgs {
    /// Check for updates without installing
    #[arg(long)]
    pub check: bool,
    /// Install a specific release tag (for example: v0.1.2)
    #[arg(long, value_name = "TAG")]
    pub tag: Option<String>,
    /// 允许重装或降级。v0.1.3 之前的版本使用 ~/.pi/agent 且不支持自更新
    #[arg(long)]
    pub force: bool,
    #[arg(long)]
    pub agent_dir: Option<PathBuf>,
}
