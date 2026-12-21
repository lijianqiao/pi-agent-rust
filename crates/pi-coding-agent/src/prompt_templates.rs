//! Prompt templates (port of `core/prompt-templates.ts`).
//!
//! A template is a Markdown file; `/name args` in the editor is replaced by its body with
//! `$1`, `$@`, `${2:-default}`, `${@:2}` ... substituted. Templates come from
//! `~/.pi/agent/prompts/`, `<cwd>/.pi/prompts/` and explicit paths.

use crate::config::CONFIG_DIR_NAME;
use crate::frontmatter::parse_frontmatter;
use crate::skills::ResourceDiagnostic;
use crate::tools::path_utils::resolve_path;
use once_cell::sync::Lazy;
use regex::Regex;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq)]
pub struct PromptTemplate {
    pub name: String,
    pub description: String,
    pub argument_hint: Option<String>,
    pub content: String,
    /// "user", "project" or "path".
    pub source: String,
    pub file_path: PathBuf,
}

/// Split arguments bash-style: whitespace separates, quotes group (only at the start of an
/// argument), `\"` inside a quote is a literal quote, an unclosed quote is literal text.
pub fn parse_command_args(s: &str) -> Vec<String> {
    let chars: Vec<char> = s.chars().collect();
    let mut args = Vec::new();
    let mut current = String::new();
    let mut has_token = false;
    let mut in_quote: Option<char> = None;
    let mut quote_start = 0;
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if let Some(q) = in_quote {
            if c == '\\' && chars.get(i + 1) == Some(&q) {
                current.push(q);
                i += 1;
            } else if c == q {
                in_quote = None;
            } else {
                current.push(c);
            }
        } else if (c == '"' || c == '\'') && !has_token {
            in_quote = Some(c);
            quote_start = i;
            has_token = true;
        } else if c.is_whitespace() {
            if has_token {
                args.push(std::mem::take(&mut current));
                has_token = false;
            }
        } else {
            current.push(c);
            has_token = true;
        }
        if in_quote.is_some() && i == chars.len() - 1 {
            // Unclosed quote: re-read from the quote with the quote as plain text.
            in_quote = None;
            current = chars[quote_start].to_string();
            i = quote_start;
        }
        i += 1;
    }
    if has_token {
        args.push(current);
    }
    args
}

static ARG_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"\$\{(\d+|ARGUMENTS|@):-([^}]*)\}|\$\{@:(\d+)(?::(\d+))?\}|\$(ARGUMENTS|@|\d+)")
        .unwrap()
});

/// Replace argument placeholders. Values are not substituted again.
pub fn substitute_args(content: &str, args: &[String]) -> String {
    let all = args.join(" ");
    let nth = |n: &str| -> String {
        n.parse::<usize>()
            .ok()
            .and_then(|i| i.checked_sub(1))
            .and_then(|i| args.get(i).cloned())
            .unwrap_or_default()
    };
    ARG_RE
        .replace_all(content, |c: &regex::Captures| {
            if let Some(target) = c.get(1) {
                let v = match target.as_str() {
                    "@" | "ARGUMENTS" => all.clone(),
                    n => nth(n),
                };
                return if v.is_empty() { c[2].to_string() } else { v };
            }
            if let Some(start) = c.get(3) {
                let start = start
                    .as_str()
                    .parse::<usize>()
                    .unwrap_or(1)
                    .saturating_sub(1);
                let start = start.min(args.len());
                return match c.get(4) {
                    Some(len) => {
                        let len = len.as_str().parse::<usize>().unwrap_or(0);
                        args[start..(start + len).min(args.len())].join(" ")
                    }
                    None => args[start..].join(" "),
                };
            }
            match &c[5] {
                "ARGUMENTS" | "@" => all.clone(),
                n => nth(n),
            }
        })
        .into_owned()
}

fn load_template_file(
    path: &Path,
    source: &str,
) -> (Option<PromptTemplate>, Vec<ResourceDiagnostic>) {
    let raw = match std::fs::read_to_string(path) {
        Ok(r) => r,
        Err(e) => return (None, vec![ResourceDiagnostic::warning(e.to_string(), path)]),
    };
    let parsed = match parse_frontmatter(&raw) {
        Ok(p) => p,
        Err(e) => return (None, vec![ResourceDiagnostic::warning(e.to_string(), path)]),
    };
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().trim_end_matches(".md").to_string())
        .unwrap_or_default();
    let mut description = parsed
        .frontmatter
        .get("description")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    if description.is_empty() {
        // First non-empty body line, cut at 60 characters.
        if let Some(first) = parsed.body.lines().find(|l| !l.trim().is_empty()) {
            description = first.chars().take(60).collect();
            if first.chars().count() > 60 {
                description.push_str("...");
            }
        }
    }
    let argument_hint = parsed
        .frontmatter
        .get("argument-hint")
        .and_then(|v| v.as_str())
        .map(String::from);
    (
        Some(PromptTemplate {
            name,
            description,
            argument_hint,
            content: parsed.body,
            source: source.into(),
            file_path: path.to_path_buf(),
        }),
        vec![],
    )
}

/// `.md` files directly in `dir` (symlinks followed, not recursive).
fn load_dir(dir: &Path, source: &str, out: &mut LoadPromptTemplatesResult) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    paths.sort();
    for p in paths {
        if p.is_file() && p.to_string_lossy().ends_with(".md") {
            let (t, d) = load_template_file(&p, source);
            out.templates.extend(t);
            out.diagnostics.extend(d);
        }
    }
}

pub struct LoadPromptTemplatesOptions {
    pub cwd: PathBuf,
    pub agent_dir: PathBuf,
    pub prompt_paths: Vec<String>,
    pub include_defaults: bool,
    pub project_trusted: bool,
}

#[derive(Debug, Default, Clone)]
pub struct LoadPromptTemplatesResult {
    pub templates: Vec<PromptTemplate>,
    pub diagnostics: Vec<ResourceDiagnostic>,
}

/// Global dir, project dir, then explicit paths (files or directories).
pub fn load_prompt_templates(o: &LoadPromptTemplatesOptions) -> LoadPromptTemplatesResult {
    let mut out = LoadPromptTemplatesResult::default();
    let global = o.agent_dir.join("prompts");
    let project = o.cwd.join(CONFIG_DIR_NAME).join("prompts");
    let source_of = |p: &Path| {
        if p.starts_with(&global) {
            "user"
        } else if p.starts_with(&project) {
            "project"
        } else {
            "path"
        }
    };
    if o.include_defaults {
        load_dir(&global, "user", &mut out);
        if o.project_trusted {
            load_dir(&project, "project", &mut out);
        }
    }
    for raw in &o.prompt_paths {
        let p = resolve_path(raw.trim(), &o.cwd);
        if p.is_dir() {
            load_dir(&p, source_of(&p), &mut out);
        } else if p.is_file() && p.to_string_lossy().ends_with(".md") {
            let (t, d) = load_template_file(&p, source_of(&p));
            out.templates.extend(t);
            out.diagnostics.extend(d);
        }
    }
    out
}

/// `/name args` → the template body with arguments; anything else is returned unchanged.
pub fn expand_prompt_template(text: &str, templates: &[PromptTemplate]) -> String {
    let Some(rest) = text.strip_prefix('/') else {
        return text.to_string();
    };
    let (name, args) = match rest.find(char::is_whitespace) {
        Some(i) => (&rest[..i], rest[i..].trim_start()),
        None => (rest, ""),
    };
    if name.is_empty() {
        return text.to_string();
    }
    match templates.iter().find(|t| t.name == name) {
        Some(t) => substitute_args(&t.content, &parse_command_args(args)),
        None => text.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(a: &[&str]) -> Vec<String> {
        a.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn parses_args_like_bash() {
        assert_eq!(parse_command_args("a b  c"), v(&["a", "b", "c"]));
        assert_eq!(
            parse_command_args(r#""hello world" x"#),
            v(&["hello world", "x"])
        );
        assert_eq!(parse_command_args(r#"'' x"#), v(&["", "x"]));
        assert_eq!(parse_command_args(r#""say \"hi\"""#), v(&[r#"say "hi""#]));
        assert_eq!(parse_command_args("don't stop"), v(&["don't", "stop"]));
        assert_eq!(
            parse_command_args(r#""unclosed a"#),
            v(&["\"unclosed", "a"])
        );
    }

    #[test]
    fn substitutes_placeholders() {
        let a = v(&["one", "two", "three"]);
        assert_eq!(substitute_args("$1-$2-$4", &a), "one-two-");
        assert_eq!(
            substitute_args("all: $@ / $ARGUMENTS", &a),
            "all: one two three / one two three"
        );
        assert_eq!(substitute_args("${4:-dflt} ${1:-x}", &a), "dflt one");
        assert_eq!(substitute_args("${@:2}", &a), "two three");
        assert_eq!(substitute_args("${@:2:1}", &a), "two");
        assert_eq!(substitute_args("${@:0}", &a), "one two three");
        assert_eq!(substitute_args("${@:-none}", &[]), "none");
        // Values are not expanded again.
        assert_eq!(substitute_args("$1", &v(&["$2"])), "$2");
    }

    #[test]
    fn loads_and_expands() {
        let dir = tempfile::tempdir().unwrap();
        let pdir = dir.path().join(".pi/prompts");
        std::fs::create_dir_all(&pdir).unwrap();
        std::fs::write(
            pdir.join("review.md"),
            "---\ndescription: Review a file\nargument-hint: <file>\n---\nReview $1 carefully. ${2:-Be brief.}",
        )
        .unwrap();
        std::fs::write(pdir.join("plain.md"), "\n\nFirst line here\nmore").unwrap();
        let r = load_prompt_templates(&LoadPromptTemplatesOptions {
            cwd: dir.path().to_path_buf(),
            agent_dir: dir.path().join("agent"),
            prompt_paths: vec![],
            include_defaults: true,
            project_trusted: true,
        });
        assert_eq!(r.templates.len(), 2);
        let review = r.templates.iter().find(|t| t.name == "review").unwrap();
        assert_eq!(review.description, "Review a file");
        assert_eq!(review.argument_hint.as_deref(), Some("<file>"));
        assert_eq!(review.source, "project");
        let plain = r.templates.iter().find(|t| t.name == "plain").unwrap();
        assert_eq!(plain.description, "First line here");
        assert_eq!(
            expand_prompt_template("/review src/main.rs", &r.templates),
            "Review src/main.rs carefully. Be brief."
        );
        assert_eq!(
            expand_prompt_template("/unknown x", &r.templates),
            "/unknown x"
        );
        assert_eq!(expand_prompt_template("hello", &r.templates), "hello");
    }
}
