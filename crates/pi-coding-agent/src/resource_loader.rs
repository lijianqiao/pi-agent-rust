//! Context files (AGENTS.md / CLAUDE.md) and prompt inputs (port of parts of `core/resource-loader.ts`).

use crate::frontmatter::strip_bom;
use crate::system_prompt::ContextFile;
use crate::tools::path_utils::resolve_path;
use std::collections::HashSet;
use std::path::{Path, PathBuf};

/// 每个配置层独立筛选。过滤表达式不是文件名，尤其不能把它当作可执行扩展。
pub(crate) fn local_resources(
    base: &Path,
    kind: &str,
    entries: &[serde_json::Value],
    discover_extensions: bool,
) -> Vec<PathBuf> {
    filter_resources(base, kind, entries, discover_extensions, None)
}

/// 自动发现的技能使用所在层的排除规则，不将配置路径再次作为发现根。
pub(crate) fn filter_auto_skills(
    base: &Path,
    entries: &[serde_json::Value],
    paths: Vec<PathBuf>,
) -> HashSet<PathBuf> {
    filter_resources(base, "skills", entries, false, Some(paths))
        .into_iter()
        .collect()
}

fn filter_resources(
    base: &Path,
    kind: &str,
    entries: &[serde_json::Value],
    discover_extensions: bool,
    auto_paths: Option<Vec<PathBuf>>,
) -> Vec<PathBuf> {
    use crate::extensions::loader;
    let mut plain = vec![];
    let (mut include, mut exclude) = (vec![], vec![]);
    let (mut force, mut deny) = (HashSet::new(), HashSet::new());
    for value in entries
        .iter()
        .filter_map(|v| v.as_str())
        .filter(|v| !v.is_empty())
    {
        if let Some(s) = value.strip_prefix('+') {
            force.insert(resolve_path(s, base));
            continue;
        }
        if let Some(s) = value.strip_prefix('-') {
            deny.insert(resolve_path(s, base));
            continue;
        }
        let (patterns, pattern) = if let Some(s) = value.strip_prefix('!') {
            (&mut exclude, s)
        } else if value.contains(['*', '?']) {
            (&mut include, value)
        } else {
            plain.push(resolve_path(value, base));
            continue;
        };
        let Ok(glob) = globset::GlobBuilder::new(&pattern.replace('\\', "/"))
            .literal_separator(true)
            .build()
        else {
            eprintln!("资源过滤表达式无效，已跳过该层 {kind}");
            return vec![];
        };
        patterns.push(glob.compile_matcher());
    }
    let filtered =
        !include.is_empty() || !exclude.is_empty() || !force.is_empty() || !deny.is_empty();
    let auto = auto_paths.is_some();
    if auto {
        plain.clear();
    }
    let mut files = auto_paths.unwrap_or_default();
    for path in plain {
        if !filtered || !path.is_dir() {
            files.push(path);
            continue;
        }
        match kind {
            "extensions" => files.extend(
                loader::resolve_extension_entries(&path)
                    .unwrap_or_else(|| loader::discover_extensions_in_dir(&path)),
            ),
            "skills" => files.extend(
                crate::skills::load_skills_from_dir(&path, "path")
                    .skills
                    .into_iter()
                    .map(|s| s.file_path),
            ),
            _ => {
                let ext = if kind == "themes" { "json" } else { "md" };
                files.extend(
                    std::fs::read_dir(path)
                        .into_iter()
                        .flatten()
                        .flatten()
                        .map(|e| e.path())
                        .filter(|p| p.is_file() && p.extension().is_some_and(|s| s == ext)),
                );
            }
        }
    }
    let enabled = |path: &Path, auto: bool| {
        let parent = path.parent().filter(|_| path.ends_with("SKILL.md"));
        let exact =
            |set: &HashSet<PathBuf>| set.contains(path) || parent.is_some_and(|p| set.contains(p));
        let matches = |patterns: &[globset::GlobMatcher]| {
            std::iter::once(path).chain(parent).any(|p| {
                patterns.iter().any(|g| {
                    g.is_match(p)
                        || p.strip_prefix(base).is_ok_and(|rel| g.is_match(rel))
                        || p.file_name().is_some_and(|name| g.is_match(name))
                })
            })
        };
        !exact(&deny)
            && (exact(&force)
                || ((auto || include.is_empty() || matches(&include)) && !matches(&exclude)))
    };
    files.retain(|p| enabled(p, auto));
    if discover_extensions {
        files.extend(
            loader::discover_extensions_in_dir(&base.join("extensions"))
                .into_iter()
                .filter(|p| enabled(p, true)),
        );
    }
    files
}

const CONTEXT_CANDIDATES: &[&str] = &[
    "AGENTS.override.md",
    "AGENTS.md",
    "AGENTS.MD",
    "CLAUDE.md",
    "CLAUDE.MD",
];

/// A prompt given as a path is read from the file; anything else is the literal text.
pub fn resolve_prompt_input(input: Option<&str>, description: &str) -> Option<String> {
    let input = input.filter(|s| !s.is_empty())?;
    let p = Path::new(input);
    if p.exists() {
        return match std::fs::read_to_string(p) {
            Ok(s) => Some(strip_bom(&s).to_string()),
            Err(e) => {
                eprintln!("Warning: Could not read {description} file {input}: {e}");
                Some(input.to_string())
            }
        };
    }
    Some(input.to_string())
}

pub(crate) fn load_context_file_from_dir(dir: &Path) -> Option<ContextFile> {
    for name in CONTEXT_CANDIDATES {
        let p = dir.join(name);
        match std::fs::metadata(&p) {
            Ok(m) if m.is_file() => match std::fs::read_to_string(&p) {
                Ok(s) => {
                    return Some(ContextFile {
                        path: p.to_string_lossy().into_owned(),
                        content: strip_bom(&s).to_string(),
                    })
                }
                Err(e) => eprintln!("Warning: Could not read {}: {e}", p.display()),
            },
            _ => continue,
        }
    }
    None
}

pub struct GitPaths {
    pub repo_dir: PathBuf,
    pub common_git_dir: PathBuf,
    pub head_path: PathBuf,
}

/// Walk up from `cwd` to the nearest `.git` (directory or `gitdir:` file).
pub fn find_git_paths(cwd: &Path) -> Option<GitPaths> {
    let mut dir = cwd.to_path_buf();
    loop {
        let git = dir.join(".git");
        if let Ok(m) = std::fs::metadata(&git) {
            if m.is_file() {
                let content = std::fs::read_to_string(&git).ok()?;
                if let Some(rest) = content.trim().strip_prefix("gitdir: ") {
                    let git_dir = resolve_path(rest.trim(), &dir);
                    let head = git_dir.join("HEAD");
                    if !head.exists() {
                        return None;
                    }
                    let common = match std::fs::read_to_string(git_dir.join("commondir")) {
                        Ok(c) => resolve_path(c.trim(), &git_dir),
                        Err(_) => git_dir.clone(),
                    };
                    return Some(GitPaths {
                        repo_dir: dir,
                        common_git_dir: common,
                        head_path: head,
                    });
                }
            } else if m.is_dir() {
                let head = git.join("HEAD");
                if !head.exists() {
                    return None;
                }
                return Some(GitPaths {
                    repo_dir: dir,
                    common_git_dir: git,
                    head_path: head,
                });
            }
        }
        if !dir.pop() {
            return None;
        }
    }
}

fn canon(p: &Path) -> PathBuf {
    std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf())
}

/// The main repo's context file that a nested linked worktree's own copy shadows.
fn find_shadowed_context_file(cwd: &Path) -> Option<PathBuf> {
    let g = find_git_paths(cwd)?;
    let common = canon(&g.common_git_dir);
    let worktree_root = canon(&g.repo_dir);
    let main_root = common.parent()?.to_path_buf();
    if !worktree_root.starts_with(&main_root) || worktree_root == main_root {
        return None;
    }
    if canon(&main_root.join(".git")) != common {
        return None;
    }
    let f = load_context_file_from_dir(&worktree_root)?;
    Some(main_root.join(Path::new(&f.path).file_name()?))
}

/// Global context (agent dir) first, then ancestors from the filesystem root down to `cwd`.
pub fn load_project_context_files(cwd: &Path, agent_dir: &Path) -> Vec<ContextFile> {
    let cwd = resolve_path(&cwd.to_string_lossy(), Path::new("/"));
    let agent_dir = resolve_path(&agent_dir.to_string_lossy(), Path::new("/"));
    let mut out = vec![];
    let mut seen: HashSet<PathBuf> = HashSet::new();
    if let Some(g) = load_context_file_from_dir(&agent_dir) {
        seen.insert(canon(Path::new(&g.path)));
        out.push(g);
    }
    let shadowed = find_shadowed_context_file(&cwd);
    let mut ancestors: Vec<ContextFile> = vec![];
    let mut dir = cwd.clone();
    loop {
        if let Some(f) = load_context_file_from_dir(&dir) {
            let is_shadowed = shadowed
                .as_ref()
                .map(|s| canon(&dir).join(Path::new(&f.path).file_name().unwrap()) == *s)
                .unwrap_or(false);
            if !is_shadowed && seen.insert(canon(Path::new(&f.path))) {
                ancestors.insert(0, f);
            }
        }
        if !dir.pop() {
            break;
        }
    }
    out.extend(ancestors);
    out
}

/// 项目信任时优先加载项目级 SYSTEM.md，否则使用全局配置。
pub fn discover_system_prompt_file(
    cwd: &Path,
    agent_dir: &Path,
    project_trusted: bool,
) -> Option<String> {
    discover_prompt_file(cwd, agent_dir, project_trusted, "SYSTEM.md")
}

/// APPEND_SYSTEM.md 与 SYSTEM.md 使用相同的查找顺序。
pub fn discover_append_system_prompt_file(
    cwd: &Path,
    agent_dir: &Path,
    project_trusted: bool,
) -> Option<String> {
    discover_prompt_file(cwd, agent_dir, project_trusted, "APPEND_SYSTEM.md")
}

fn discover_prompt_file(cwd: &Path, agent_dir: &Path, trusted: bool, name: &str) -> Option<String> {
    let project = cwd.join(crate::config::CONFIG_DIR_NAME).join(name);
    if trusted && project.exists() {
        return Some(project.display().to_string());
    }
    let global = agent_dir.join(name);
    global.exists().then(|| global.display().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ancestors_root_to_cwd_with_global_first() {
        let d = tempfile::tempdir().unwrap();
        let root = d.path();
        let agent = root.join("agent");
        let proj = root.join("proj/sub");
        std::fs::create_dir_all(&agent).unwrap();
        std::fs::create_dir_all(&proj).unwrap();
        std::fs::write(agent.join("AGENTS.md"), "\u{FEFF}global").unwrap();
        std::fs::write(root.join("proj/CLAUDE.md"), "proj").unwrap();
        std::fs::write(proj.join("AGENTS.md"), "sub").unwrap();
        std::fs::write(proj.join("CLAUDE.md"), "ignored").unwrap();
        let files = load_project_context_files(&proj, &agent);
        // 临时目录也可能位于含 AGENTS.md 的工作树内，只比较本用例创建的层。
        assert_eq!(files.first().unwrap().content, "global");
        let contents: Vec<_> = files
            .iter()
            .filter(|f| Path::new(&f.path).starts_with(root))
            .map(|f| f.content.as_str())
            .collect();
        assert_eq!(&contents[..], &["global", "proj", "sub"][..]);
        assert_eq!(
            resolve_prompt_input(Some("literal text"), "x").unwrap(),
            "literal text"
        );
    }
}
