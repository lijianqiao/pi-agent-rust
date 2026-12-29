//! Skills: SKILL.md discovery and the system prompt listing (port of `core/skills.ts`).

use crate::config::{get_agent_dir, CONFIG_DIR_NAME};
use crate::frontmatter::parse_frontmatter;
use crate::tools::path_utils::resolve_path;
use std::collections::HashSet;
use std::path::{Path, PathBuf};

const MAX_NAME_LENGTH: usize = 64;
const MAX_DESCRIPTION_LENGTH: usize = 1024;
const IGNORE_FILE_NAMES: &[&str] = &[".gitignore", ".ignore", ".fdignore"];

#[derive(Debug, Clone, PartialEq)]
pub struct Skill {
    pub name: String,
    pub description: String,
    pub file_path: PathBuf,
    pub base_dir: PathBuf,
    /// "user", "project", "path" or a package source.
    pub source: String,
    pub disable_model_invocation: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ResourceDiagnostic {
    /// "warning" | "error" | "collision"
    pub kind: String,
    pub message: String,
    pub path: Option<PathBuf>,
}

impl ResourceDiagnostic {
    pub fn warning(message: impl Into<String>, path: &Path) -> Self {
        ResourceDiagnostic {
            kind: "warning".into(),
            message: message.into(),
            path: Some(path.to_path_buf()),
        }
    }
}

#[derive(Debug, Default, Clone)]
pub struct LoadSkillsResult {
    pub skills: Vec<Skill>,
    pub diagnostics: Vec<ResourceDiagnostic>,
}

fn validate_name(name: &str) -> Vec<String> {
    let mut e = vec![];
    if name.chars().count() > MAX_NAME_LENGTH {
        e.push(format!(
            "name exceeds {MAX_NAME_LENGTH} characters ({})",
            name.chars().count()
        ));
    }
    if name.is_empty()
        || !name
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
    {
        e.push(
            "name contains invalid characters (must be lowercase a-z, 0-9, hyphens only)".into(),
        );
    }
    if name.starts_with('-') || name.ends_with('-') {
        e.push("name must not start or end with a hyphen".into());
    }
    if name.contains("--") {
        e.push("name must not contain consecutive hyphens".into());
    }
    e
}

fn validate_description(d: Option<&str>) -> Vec<String> {
    match d {
        None => vec!["description is required".into()],
        Some(s) if s.trim().is_empty() => vec!["description is required".into()],
        Some(s) if s.chars().count() > MAX_DESCRIPTION_LENGTH => vec![format!(
            "description exceeds {MAX_DESCRIPTION_LENGTH} characters ({})",
            s.chars().count()
        )],
        _ => vec![],
    }
}

/// Load one skill file. Non-SKILL.md files without a description are silently skipped.
pub fn load_skill_from_file(path: &Path, source: &str) -> (Option<Skill>, Vec<ResourceDiagnostic>) {
    let mut diags = vec![];
    let declared = path.file_name().map(|n| n == "SKILL.md").unwrap_or(false);
    let raw = match std::fs::read_to_string(path) {
        Ok(r) => r,
        Err(e) => {
            diags.push(ResourceDiagnostic::warning(e.to_string(), path));
            return (None, diags);
        }
    };
    let fm = match parse_frontmatter(&raw) {
        Ok(p) => p.frontmatter,
        Err(e) => {
            if declared {
                diags.push(ResourceDiagnostic::warning(e.to_string(), path));
            }
            return (None, diags);
        }
    };
    let description = fm.get("description").and_then(|v| v.as_str());
    let has_description = description.map(|d| !d.trim().is_empty()).unwrap_or(false);
    if !declared && !has_description {
        return (None, diags);
    }
    let dir = path.parent().unwrap_or(Path::new(".")).to_path_buf();
    let parent_name = dir
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    for e in validate_description(description) {
        diags.push(ResourceDiagnostic::warning(e, path));
    }
    let name = fm
        .get("name")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(String::from)
        .unwrap_or(parent_name);
    for e in validate_name(&name) {
        diags.push(ResourceDiagnostic::warning(e, path));
    }
    if !has_description {
        return (None, diags);
    }
    (
        Some(Skill {
            name,
            description: description.unwrap().to_string(),
            file_path: path.to_path_buf(),
            base_dir: dir,
            source: source.into(),
            disable_model_invocation: fm.get("disable-model-invocation").and_then(|v| v.as_bool())
                == Some(true),
        }),
        diags,
    )
}

fn ignore_matcher(root: &Path, dir: &Path, builder: &mut ignore::gitignore::GitignoreBuilder) {
    let _ = root;
    for f in IGNORE_FILE_NAMES {
        let p = dir.join(f);
        if p.is_file() {
            let _ = builder.add(p);
        }
    }
}

fn load_dir_internal(
    dir: &Path,
    source: &str,
    agents: bool,
    visited: &mut HashSet<PathBuf>,
    root: &Path,
    rules: &mut Vec<PathBuf>,
) -> LoadSkillsResult {
    let mut res = LoadSkillsResult::default();
    if !dir.canonicalize().is_ok_and(|path| visited.insert(path)) {
        return res;
    }
    rules.push(dir.to_path_buf());
    let mut gb = ignore::gitignore::GitignoreBuilder::new(root);
    for d in rules.iter() {
        ignore_matcher(root, d, &mut gb);
    }
    let gi = gb
        .build()
        .unwrap_or_else(|_| ignore::gitignore::Gitignore::empty());
    let Ok(rd) = std::fs::read_dir(dir) else {
        rules.pop();
        return res;
    };
    let mut entries: Vec<_> = rd.filter_map(|e| e.ok()).collect();
    entries.sort_by_key(|e| e.file_name());
    // A directory with SKILL.md is a skill: load it and stop.
    if let Some(e) = entries.iter().find(|e| e.file_name() == "SKILL.md") {
        let p = e.path();
        if p.is_file() && !gi.matched(&p, false).is_ignore() {
            let (s, d) = load_skill_from_file(&p, source);
            res.skills.extend(s);
            res.diagnostics.extend(d);
            rules.pop();
            return res;
        }
    }
    for e in entries {
        let name = e.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') || name == "node_modules" {
            continue;
        }
        let p = e.path();
        let Ok(meta) = std::fs::metadata(&p) else {
            continue;
        };
        if gi.matched(&p, meta.is_dir()).is_ignore() {
            continue;
        }
        if meta.is_dir() {
            let sub = load_dir_internal(&p, source, agents, visited, root, rules);
            res.skills.extend(sub.skills);
            res.diagnostics.extend(sub.diagnostics);
            continue;
        }
        if !meta.is_file() || (agents == (dir == root)) || !name.ends_with(".md") {
            continue;
        }
        let (s, d) = load_skill_from_file(&p, source);
        res.skills.extend(s);
        res.diagnostics.extend(d);
    }
    rules.pop();
    res
}

/// Load skills from a directory: `SKILL.md` in subdirectories, plus root `.md` files with a description.
pub fn load_skills_from_dir(dir: &Path, source: &str) -> LoadSkillsResult {
    load_dir_internal(dir, source, false, &mut HashSet::new(), dir, &mut vec![])
}

pub struct LoadSkillsOptions {
    pub cwd: PathBuf,
    pub agent_dir: Option<PathBuf>,
    pub skill_paths: Vec<String>,
    pub include_defaults: bool,
    pub project_trusted: bool,
}

/// 信任检查与加载共用同一范围。此处只定位目录，不读取尚未受信任的技能。
pub(crate) fn project_skill_dirs(cwd: &Path, home: &Path) -> Vec<PathBuf> {
    let user = home.join(".agents/skills");
    let mut dirs = vec![cwd.join(".pi-rs/skills")];
    for ancestor in cwd.ancestors() {
        let path = ancestor.join(".agents/skills");
        if path != user && path.is_dir() && !same_file::is_same_file(&user, &path).unwrap_or(false)
        {
            dirs.push(path);
        }
        if ancestor.join(".git").exists() {
            break;
        }
    }
    dirs
}

pub fn load_skills(opts: &LoadSkillsOptions) -> LoadSkillsResult {
    load_configured_skills(opts, &crate::tools::path_utils::home_dir(), &[], &[])
}

pub(crate) fn load_configured_skills(
    opts: &LoadSkillsOptions,
    home: &Path,
    user_rules: &[serde_json::Value],
    project_rules: &[serde_json::Value],
) -> LoadSkillsResult {
    let cwd = resolve_path(&opts.cwd.to_string_lossy(), Path::new("/"));
    let agent_dir = opts.agent_dir.clone().unwrap_or_else(get_agent_dir);
    let mut out = LoadSkillsResult::default();
    let mut collisions = vec![];
    let mut seen_real: HashSet<PathBuf> = HashSet::new();
    let mut add = |r: LoadSkillsResult, out: &mut LoadSkillsResult| {
        out.diagnostics.extend(r.diagnostics);
        for s in r.skills {
            let real = std::fs::canonicalize(&s.file_path).unwrap_or(s.file_path.clone());
            if seen_real.contains(&real) {
                continue;
            }
            if let Some(existing) = out.skills.iter().find(|x| x.name == s.name) {
                collisions.push(ResourceDiagnostic {
                    kind: "collision".into(),
                    message: format!(
                        "name \"{}\" collision (winner: {})",
                        s.name,
                        existing.file_path.display()
                    ),
                    path: Some(s.file_path.clone()),
                });
            } else {
                seen_real.insert(real);
                out.skills.push(s);
            }
        }
    };
    let user_dir = agent_dir.join("skills");
    let project_dir = cwd.join(CONFIG_DIR_NAME).join("skills");
    if opts.include_defaults {
        add(load_skills_from_dir(&user_dir, "user"), &mut out);
        if opts.project_trusted {
            add(load_skills_from_dir(&project_dir, "project"), &mut out);
        }
    }
    for raw in &opts.skill_paths {
        let p = resolve_path(raw.trim(), &cwd);
        if !p.exists() {
            out.diagnostics
                .push(ResourceDiagnostic::warning("skill path does not exist", &p));
            continue;
        }
        let source = if !opts.include_defaults && p.starts_with(&user_dir) {
            "user"
        } else if !opts.include_defaults && p.starts_with(&project_dir) {
            "project"
        } else {
            "path"
        };
        if p.is_dir() {
            add(load_skills_from_dir(&p, source), &mut out);
        } else if p.is_file() && p.to_string_lossy().ends_with(".md") {
            let (s, d) = load_skill_from_file(&p, source);
            match s {
                Some(s) => add(
                    LoadSkillsResult {
                        skills: vec![s],
                        diagnostics: d,
                    },
                    &mut out,
                ),
                None => out.diagnostics.extend(d),
            }
        } else {
            out.diagnostics.push(ResourceDiagnostic::warning(
                "skill path is not a markdown file",
                &p,
            ));
        }
    }
    // 已有来源先确定同名胜者，新增目录只能补充。
    if opts.include_defaults {
        let mut discover =
            |dir: &Path, source: &str, agents: bool, filters: &[serde_json::Value]| {
                let Some(base) = dir.parent() else { return };
                let mut loaded =
                    load_dir_internal(dir, source, agents, &mut HashSet::new(), dir, &mut vec![]);
                if !filters.is_empty() {
                    let paths = loaded.skills.iter().map(|s| s.file_path.clone()).collect();
                    let allowed = crate::resource_loader::filter_auto_skills(base, filters, paths);
                    loaded.skills.retain(|s| allowed.contains(&s.file_path));
                }
                add(loaded, &mut out);
            };
        if opts.project_trusted {
            for dir in project_skill_dirs(&cwd, home) {
                let agents = dir.ends_with(".agents/skills");
                discover(&dir, "project", agents, project_rules);
            }
        }
        discover(&home.join(".agents/skills"), "user", true, user_rules);
    }
    out.diagnostics.extend(collisions);
    out
}

pub fn escape_xml(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

/// The `<available_skills>` block for the system prompt. `file_read_tool`: "read" | "bash" | "indirect".
pub fn format_skills_for_prompt(skills: &[Skill], file_read_tool: &str) -> String {
    let visible: Vec<&Skill> = skills
        .iter()
        .filter(|s| !s.disable_model_invocation)
        .collect();
    if visible.is_empty() {
        return String::new();
    }
    let how = match file_read_tool {
        "read" => "Use the read tool to load a skill's file when the task matches its description.",
        "bash" => "Use bash to load a skill's file when the task matches its description.",
        _ => "Load a skill's file when the task matches its description.",
    };
    let mut lines = vec![
        "\n\nThe following skills provide specialized instructions for specific tasks.".to_string(),
        how.to_string(),
        "Resolve relative paths against the skill's directory (parent of SKILL.md). Use absolute paths in tool calls.".into(),
        String::new(),
        "<available_skills>".into(),
    ];
    for s in visible {
        lines.push("  <skill>".into());
        lines.push(format!("    <name>{}</name>", escape_xml(&s.name)));
        lines.push(format!(
            "    <description>{}</description>",
            escape_xml(&s.description)
        ));
        lines.push(format!(
            "    <location>{}</location>",
            escape_xml(&s.file_path.to_string_lossy())
        ));
        lines.push("  </skill>".into());
    }
    lines.push("</available_skills>".into());
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn loads_skill_dirs_and_formats() {
        let d = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(d.path().join("pdf-tools")).unwrap();
        std::fs::write(
            d.path().join("pdf-tools/SKILL.md"),
            "---\ndescription: Work with PDFs\n---\nbody",
        )
        .unwrap();
        std::fs::write(d.path().join("notes.md"), "no frontmatter").unwrap();
        std::fs::create_dir_all(d.path().join("bad")).unwrap();
        std::fs::write(d.path().join("bad/SKILL.md"), "---\nname: Bad_Name\n---\n").unwrap();
        let r = load_skills_from_dir(d.path(), "user");
        assert_eq!(r.skills.len(), 1);
        assert_eq!(r.skills[0].name, "pdf-tools");
        assert!(r
            .diagnostics
            .iter()
            .any(|x| x.message == "description is required"));
        let p = format_skills_for_prompt(&r.skills, "read");
        assert!(p.contains("<name>pdf-tools</name>") && p.contains("Use the read tool"));
    }

    #[test]
    fn shared_skills_respect_scope_precedence_and_visibility() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let repo = home.join("outside/repo");
        let cwd = repo.join("pkg");
        let agent = home.join("agent");
        let make = |root: &Path, name: &str, description: &str| {
            let d = root.join(name);
            std::fs::create_dir_all(&d).unwrap();
            std::fs::write(d.join("SKILL.md"),format!("---\nname: {name}\ndescription: {description}\ndisable-model-invocation: {}\n---\nSENTINEL-BODY",name=="hidden")).unwrap();
        };
        make(&home.join(".agents/skills"), "shared", "global");
        make(&home.join(".agents/skills"), "hidden", "manual");
        make(&agent.join("skills"), "legacy", "user");
        make(&cwd.join(".pi/skills"), "original", "project");
        make(&cwd.join(".pi-rs/skills"), "original", "shadowed");
        make(&cwd.join(".pi-rs/skills"), "private", "private");
        make(&repo.join(".pi-rs/skills"), "parent", "ignored");
        make(&home.join("outside/.agents/skills"), "outside", "ignored");
        make(&repo.join(".agents/skills"), "near", "far");
        make(&repo.join(".agents/skills"), "ancestor", "repo");
        make(&cwd.join(".agents/skills"), "near", "nearby");
        std::fs::write(repo.join(".git"), "gitdir: worktree").unwrap();
        std::fs::write(
            home.join(".agents/skills/README.md"),
            "---\nname: notes\ndescription: ignore\n---\n",
        )
        .unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(cwd.join(".agents/skills"), cwd.join(".agents/skills/loop"))
            .unwrap();
        let mut opts = LoadSkillsOptions {
            cwd: cwd.clone(),
            agent_dir: Some(agent),
            project_trusted: false,
            include_defaults: true,
            skill_paths: vec![],
        };
        let load = |opts: &LoadSkillsOptions| load_configured_skills(opts, home, &[], &[]);
        let names =
            |r: &LoadSkillsResult| r.skills.iter().map(|s| s.name.clone()).collect::<Vec<_>>();
        assert_eq!(names(&load(&opts)), ["legacy", "hidden", "shared"]);
        opts.project_trusted = true;
        let loaded = load(&opts);
        assert_eq!(
            names(&loaded),
            ["legacy", "original", "private", "near", "ancestor", "hidden", "shared"]
        );
        assert_eq!(loaded.skills[1].description, "project");
        assert_eq!(loaded.skills[3].description, "nearby");
        assert_eq!(
            loaded
                .diagnostics
                .iter()
                .filter(|d| d.kind == "collision")
                .count(),
            2
        );
        let visible = format_skills_for_prompt(&loaded.skills, "read");
        assert!(!visible.contains("SENTINEL-BODY") && !visible.contains("hidden"));
        let filtered = load_configured_skills(
            &opts,
            home,
            &[serde_json::json!("!skills/shared")],
            &[serde_json::json!("-skills/private")],
        );
        assert!(!names(&filtered)
            .iter()
            .any(|n| n == "shared" || n == "private"));
        opts.skill_paths
            .push(home.join(".agents/skills/shared").display().to_string());
        assert_eq!(load(&opts).skills.len(), loaded.skills.len());
        opts.include_defaults = false;
        assert_eq!(names(&load(&opts)), ["shared"]);
        assert!(!project_skill_dirs(home, home).contains(&home.join(".agents/skills")));
        std::fs::remove_file(repo.join(".git")).unwrap();
        assert!(project_skill_dirs(&cwd, home).contains(&home.join("outside/.agents/skills")));
    }
}
