//! System prompt construction (port of `core/system-prompt.ts`).
//!
//! The prompt is a set of ordered, independently replaceable *sections*. `preamble` is
//! untagged; every other section is wrapped in `<name>…</name>` so the model can match a
//! later update (a `SystemMessage.sections` patch) to the section it replaces.

use crate::config::{get_docs_path, get_examples_path, get_readme_path};
use crate::skills::{format_skills_for_prompt, Skill};
use indexmap::IndexMap;
use std::collections::{HashMap, HashSet};

pub type SystemPromptSections = IndexMap<String, String>;

#[derive(Debug, Clone, PartialEq)]
pub struct SystemPromptModel {
    pub id: String,
    pub name: String,
    pub provider: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ContextFile {
    pub path: String,
    pub content: String,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PromptExperimentFlags {
    pub parallel_prompt_rules: bool,
    pub search_prompt_rules: bool,
    pub codemode_inline_signatures: bool,
}

#[derive(Debug, Clone)]
pub struct BuildSystemPromptOptions {
    /// Replaces the default preamble (and drops tools/rules/docs).
    pub custom_prompt: Option<String>,
    /// Exact full prompt; no sections.
    pub force_system_prompt: Option<String>,
    pub selected_tools: Vec<String>,
    /// Selected tools whose declarations requests leave out.
    pub hidden_tools: Vec<String>,
    pub tool_snippets: HashMap<String, String>,
    pub tool_guidelines: HashMap<String, Vec<String>>,
    pub prompt_guidelines: Vec<String>,
    pub append_system_prompt: String,
    /// Extra XML-wrapped sections, in insertion order.
    pub sections: IndexMap<String, String>,
    pub model: Option<SystemPromptModel>,
    pub cwd: String,
    pub context_files: Vec<ContextFile>,
    pub skills: Vec<Skill>,
    pub experimental: PromptExperimentFlags,
}

impl BuildSystemPromptOptions {
    pub fn new(cwd: impl Into<String>) -> Self {
        BuildSystemPromptOptions {
            custom_prompt: None,
            force_system_prompt: None,
            selected_tools: ["read", "bash", "edit", "write"].map(String::from).to_vec(),
            hidden_tools: vec![],
            tool_snippets: HashMap::new(),
            tool_guidelines: HashMap::new(),
            prompt_guidelines: vec![],
            append_system_prompt: String::new(),
            sections: IndexMap::new(),
            model: None,
            cwd: cwd.into(),
            context_files: vec![],
            skills: vec![],
            experimental: PromptExperimentFlags::default(),
        }
    }

    /// Fill snippets/guidelines from the built-in tool contributions for the selected tools.
    pub fn with_builtin_tool_contributions(mut self, expose_session_env: bool) -> Self {
        for name in self.selected_tools.clone() {
            if name == "codemode" && self.experimental.codemode_inline_signatures {
                if !self.tool_snippets.contains_key(&name) {
                    self.tool_snippets
                        .insert(name.clone(), crate::codemode::CODEMODE_SNIPPET.to_string());
                }
                self.tool_guidelines
                    .entry(name)
                    .or_insert_with(|| vec![crate::codemode::CODEMODE_GUIDELINE.to_string()]);
                continue;
            }
            if let Some(c) = crate::tools::builtin_prompt_contribution(&name, expose_session_env) {
                if !self.tool_snippets.contains_key(&name) {
                    self.tool_snippets
                        .insert(name.clone(), c.snippet.to_string());
                }
                self.tool_guidelines
                    .entry(name)
                    .or_insert_with(|| c.guidelines.iter().map(|s| s.to_string()).collect());
            }
        }
        self
    }
}

fn render_project_context(files: &[ContextFile]) -> String {
    let mut parts = vec!["Project-specific instructions and guidelines:".to_string()];
    for f in files {
        parts.push(format!(
            "<project_instructions path=\"{}\">\n{}\n</project_instructions>",
            f.path, f.content
        ));
    }
    parts.join("\n\n")
}

fn build_rules(
    selected: &[String],
    guidelines: &HashMap<String, Vec<String>>,
    prompt_guidelines: &[String],
    experimental: PromptExperimentFlags,
) -> String {
    let mut rules: Vec<String> = vec![];
    let mut seen = HashSet::new();
    let mut add = |r: &str| {
        let n = r.trim();
        if !n.is_empty() && seen.insert(n.to_string()) {
            rules.push(n.to_string());
        }
    };
    let has = |n: &str| selected.iter().any(|s| s == n);
    let (bash, ps) = (has("bash"), has("powershell"));
    if (bash || ps) && !has("grep") && !has("find") && !has("ls") {
        if bash && ps {
            add("Use bash or PowerShell for file operations like listing, searching, and finding files");
        } else if ps {
            add("Use PowerShell for file operations like listing, searching, and finding files");
        } else {
            add("Use bash for file operations like ls, rg, find");
        }
    }
    if experimental.parallel_prompt_rules {
        if ["read", "grep", "find", "ls"].iter().any(|t| has(t)) {
            add("Issue independent read-only calls in the same turn; wait for results before issuing dependent follow-up calls, and avoid speculative bulk reads.");
        }
        if has("edit") {
            add(crate::tools::edit::EDIT_PARALLEL_GUIDELINE);
        }
    }
    if experimental.search_prompt_rules {
        if has("grep") {
            add(crate::tools::grep::GREP_SEARCH_GUIDELINE);
        }
        if has("read") {
            add(crate::tools::read::READ_SEARCH_GUIDELINE);
        }
    }
    for name in selected {
        for r in guidelines.get(name).into_iter().flatten() {
            add(r);
        }
    }
    for r in prompt_guidelines {
        add(r);
    }
    add("Be concise in your responses");
    add("Show file paths clearly when working with files");
    rules
        .iter()
        .map(|r| format!("- {r}"))
        .collect::<Vec<_>>()
        .join("\n")
}

impl From<&pi_ai::Model> for SystemPromptModel {
    fn from(m: &pi_ai::Model) -> Self {
        Self {
            id: m.id.clone(),
            name: m.name.clone(),
            provider: m.provider.clone(),
        }
    }
}

// 旧会话的模型段在纯文本里，新会话也可能来自带命名段的上游压缩快照。
// 只更新模型身份，保留扩展的附加文本、其他命名段和完整工具增量。
pub(crate) fn model_update(model: &pi_ai::Model) -> impl FnMut(&mut pi_ai::SystemMessage) {
    let mut section = Some(format!(
        "<model>\n{}\n</model>",
        render_model(&model.into())
    ));
    move |message| {
        if let pi_ai::MessageContent::Text(text) = &mut message.content {
            if let Some(range) = legacy_model_range(text) {
                text.replace_range(range, section.take().as_deref().unwrap_or(""));
            }
        }
        if let Some(value) = section.take() {
            message
                .sections
                .get_or_insert_with(Default::default)
                .insert("model".into(), Some(value));
        } else if let Some(sections) = &mut message.sections {
            sections.shift_remove("model");
        }
    }
}

fn legacy_model_range(text: &str) -> Option<std::ops::Range<usize>> {
    let start = text.rfind("<model>\nYou are powered by the model ")?;
    let (line, rest) = text[start + "<model>\n".len()..].split_once("\n</model>")?;
    (!line.contains('\n') && line.ends_with(").") && line.contains("provider: "))
        .then_some(start..text.len() - rest.len())
}

fn render_model(m: &SystemPromptModel) -> String {
    let details = if m.name == m.id {
        format!("provider: {}", m.provider)
    } else {
        format!("id: {}, provider: {}", m.id, m.provider)
    };
    format!("You are powered by the model {} ({details}).", m.name)
}

fn valid_section_name(name: &str) -> bool {
    let mut cs = name.chars();
    matches!(cs.next(), Some(c) if c.is_ascii_lowercase())
        && cs.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '-')
}

fn docs_text() -> String {
    format!(
        "Pi documentation (read only when the user asks about the harness itself, its SDK, extensions, themes, skills, or TUI):
- Main documentation: {}
- Additional docs: {}
- Examples: {} (extensions, custom tools, SDK)
- When reading pi docs or examples, resolve docs/... under Additional docs and examples/... under Examples, not the current working directory
- When asked about: extensions (docs/extensions.md, examples/extensions/), themes (docs/themes.md), skills (docs/skills.md), prompt templates (docs/prompt-templates.md), TUI components (docs/tui.md), keybindings (docs/keybindings.md), SDK integrations (docs/sdk.md), custom providers (docs/custom-provider.md), adding models (docs/models.md), packages (docs/packages.md), environment variables (docs/environment-variables.md), MCP servers (docs/mcp.md), codemode scripts and non-LLM models such as classifiers and image models (docs/codemode.md)
- Before implementing harness changes, read the relevant docs and examples in full, following related cross-references.",
        get_readme_path().display(),
        get_docs_path().display(),
        get_examples_path().display()
    )
}

/// Build the ordered sections of the structured system prompt.
pub fn build_system_prompt_sections(
    o: &BuildSystemPromptOptions,
) -> anyhow::Result<SystemPromptSections> {
    for name in o.sections.keys() {
        if !valid_section_name(name) || name == "preamble" {
            anyhow::bail!("Invalid system prompt section name: {name}");
        }
    }
    let declared: Vec<String> = o
        .selected_tools
        .iter()
        .filter(|n| !o.hidden_tools.contains(n))
        .cloned()
        .collect();
    let mut raw: IndexMap<String, String> = IndexMap::new();
    match o.custom_prompt.as_deref().filter(|s| !s.is_empty()) {
        Some(custom) => {
            raw.insert("preamble".into(), custom.to_string());
        }
        None => {
            raw.insert(
                "preamble".into(),
                "You are a coding assistant running inside pi, a coding agent harness. Help users inspect files, run commands, and modify code.".into(),
            );
            let visible: Vec<String> = declared
                .iter()
                .filter_map(|n| {
                    o.tool_snippets
                        .get(n)
                        .filter(|s| !s.is_empty())
                        .map(|s| format!("- {n}: {s}"))
                })
                .collect();
            let tools = if visible.is_empty() {
                "(none)".to_string()
            } else {
                visible.join("\n")
            };
            raw.insert(
                "tools".into(),
                format!("{tools}\n\nAdditional tools may be available."),
            );
            raw.insert(
                "rules".into(),
                build_rules(
                    &declared,
                    &o.tool_guidelines,
                    &o.prompt_guidelines,
                    o.experimental,
                ),
            );
            raw.insert("docs".into(), docs_text());
        }
    }
    if !o.append_system_prompt.is_empty() {
        raw.insert("addendum".into(), o.append_system_prompt.clone());
    }
    if !o.context_files.is_empty() {
        raw.insert(
            "project_context".into(),
            render_project_context(&o.context_files),
        );
    }
    // A hidden reader is still reachable through another tool: skills stay, the hint names no tool.
    let reader = ["read", "bash"]
        .into_iter()
        .find(|t| declared.iter().any(|d| d == t))
        .or_else(|| {
            if ["read", "bash"]
                .iter()
                .any(|t| o.selected_tools.iter().any(|s| s == t))
            {
                Some("indirect")
            } else {
                None
            }
        });
    if let Some(reader) = reader {
        if !o.skills.is_empty() {
            let p = format_skills_for_prompt(&o.skills, reader);
            let p = p.trim();
            if !p.is_empty() {
                raw.insert("skills".into(), p.to_string());
            }
        }
    }
    if let Some(m) = &o.model {
        raw.insert("model".into(), render_model(m));
    }
    raw.insert("cwd".into(), o.cwd.replace('\\', "/"));
    for (name, content) in &o.sections {
        if !content.is_empty() {
            raw.insert(name.clone(), content.clone());
        }
    }
    let mut out = SystemPromptSections::new();
    out.insert("preamble".into(), raw["preamble"].clone());
    for (name, content) in raw {
        if name != "preamble" {
            out.insert(name.clone(), format!("<{name}>\n{content}\n</{name}>"));
        }
    }
    Ok(out)
}

/// The full prompt state: a forced prompt is opaque `content` with no sections.
pub fn build_system_prompt_state(
    o: &BuildSystemPromptOptions,
) -> anyhow::Result<(String, Option<SystemPromptSections>)> {
    if let Some(f) = &o.force_system_prompt {
        return Ok((f.clone(), None));
    }
    Ok((String::new(), Some(build_system_prompt_sections(o)?)))
}

/// A `SystemMessage` carrying the prompt, as the transcript stores it.
pub fn build_system_message(o: &BuildSystemPromptOptions) -> anyhow::Result<pi_ai::SystemMessage> {
    let (content, sections) = build_system_prompt_state(o)?;
    let mut msg: pi_ai::SystemMessage = serde_json::from_value(
        serde_json::json!({"role": "system", "content": content, "timestamp": 0}),
    )?;
    msg.sections = sections.map(|s| s.into_iter().map(|(k, v)| (k, Some(v))).collect());
    Ok(msg)
}

/// The prompt text exactly as the transcript's system message replays it.
pub fn build_system_prompt(o: &BuildSystemPromptOptions) -> anyhow::Result<String> {
    Ok(pi_ai::transcript::system_message_text(
        &build_system_message(o)?,
    ))
}

/// Patch from the sections the model has to the desired ones; `None` when unchanged.
pub fn diff_system_prompt_sections(
    previous: &IndexMap<String, String>,
    current: &SystemPromptSections,
) -> Option<IndexMap<String, Option<String>>> {
    let mut patch = IndexMap::new();
    for (name, text) in current {
        if previous.get(name) != Some(text) {
            patch.insert(name.clone(), Some(text.clone()));
        }
    }
    for name in previous.keys() {
        if !current.contains_key(name) {
            patch.insert(name.clone(), None);
        }
    }
    (!patch.is_empty()).then_some(patch)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_sections_and_order() {
        let mut o = BuildSystemPromptOptions::new("/work").with_builtin_tool_contributions(false);
        o.model = Some(SystemPromptModel {
            id: "m1".into(),
            name: "M One".into(),
            provider: "faux".into(),
        });
        o.context_files = vec![ContextFile {
            path: "/work/AGENTS.md".into(),
            content: "be nice".into(),
        }];
        let s = build_system_prompt_sections(&o).unwrap();
        let keys: Vec<_> = s.keys().map(|k| k.as_str()).collect();
        assert_eq!(
            keys,
            [
                "preamble",
                "tools",
                "rules",
                "docs",
                "project_context",
                "model",
                "cwd"
            ]
        );
        assert!(s["tools"].starts_with("<tools>\n- read: "));
        assert!(s["rules"].contains("- Use bash for file operations like ls, rg, find"));
        assert_eq!(
            s["model"],
            "<model>\nYou are powered by the model M One (id: m1, provider: faux).\n</model>"
        );
        assert_eq!(s["cwd"], "<cwd>\n/work\n</cwd>");
        let text = build_system_prompt(&o).unwrap();
        assert!(text.starts_with("You are a coding assistant running inside pi"));
        assert!(text.contains("\n\n<cwd>\n/work\n</cwd>"));
    }

    #[test]
    fn custom_force_and_diff() {
        let mut o = BuildSystemPromptOptions::new("C:\\x");
        o.custom_prompt = Some("Custom".into());
        o.sections.insert("bad name".into(), "x".into());
        assert!(build_system_prompt_sections(&o).is_err());
        o.sections.clear();
        let s = build_system_prompt_sections(&o).unwrap();
        assert_eq!(s.keys().collect::<Vec<_>>(), ["preamble", "cwd"]);
        assert_eq!(s["cwd"], "<cwd>\nC:/x\n</cwd>");
        o.force_system_prompt = Some("forced".into());
        assert_eq!(build_system_prompt(&o).unwrap(), "forced");

        let prev: IndexMap<String, String> = [
            ("preamble".to_string(), "Custom".to_string()),
            ("old".into(), "x".into()),
        ]
        .into_iter()
        .collect();
        let patch = diff_system_prompt_sections(&prev, &s).unwrap();
        assert_eq!(patch.get("old"), Some(&None));
        assert!(patch.contains_key("cwd") && !patch.contains_key("preamble"));
        let same: IndexMap<String, String> = s.clone();
        assert!(diff_system_prompt_sections(&same, &s).is_none());
    }

    #[test]
    fn experimental_prompt_rules_gate_independently_by_enabled_tools() {
        let mut base = BuildSystemPromptOptions::new("/work");
        base.selected_tools = ["read", "grep", "edit", "codemode"]
            .map(String::from)
            .to_vec();
        let base_prompt =
            build_system_prompt(&base.clone().with_builtin_tool_contributions(false)).unwrap();
        assert!(!base_prompt.contains("Issue independent read-only calls"));
        assert!(!base_prompt.contains(crate::tools::grep::GREP_SEARCH_GUIDELINE));
        assert!(!base_prompt.contains(crate::codemode::CODEMODE_SNIPPET));

        // 仅开启 parallelPromptRules
        let mut p = base.clone();
        p.experimental.parallel_prompt_rules = true;
        let p_text = build_system_prompt(&p.with_builtin_tool_contributions(false)).unwrap();
        assert!(p_text.contains("Issue independent read-only calls"));
        assert!(p_text.contains(crate::tools::edit::EDIT_PARALLEL_GUIDELINE));
        assert!(!p_text.contains(crate::tools::grep::GREP_SEARCH_GUIDELINE));

        // 仅开启 searchPromptRules，且仅启用 read（未启用 grep）时不描述 grep
        let mut s = BuildSystemPromptOptions::new("/work");
        s.selected_tools = vec!["read".into()];
        s.experimental.search_prompt_rules = true;
        let s_text = build_system_prompt(&s.with_builtin_tool_contributions(false)).unwrap();
        assert!(!s_text.contains(crate::tools::grep::GREP_SEARCH_GUIDELINE));
        assert!(s_text.contains(crate::tools::read::READ_SEARCH_GUIDELINE));

        // 仅开启 codemodeInlineSignatures
        let mut c = base.clone();
        c.experimental.codemode_inline_signatures = true;
        let c_text = build_system_prompt(&c.with_builtin_tool_contributions(false)).unwrap();
        assert!(c_text.contains(crate::codemode::CODEMODE_SNIPPET));
        assert!(c_text.contains(crate::codemode::CODEMODE_GUIDELINE));
        assert!(!c_text.contains("Issue independent read-only calls"));
    }
}
