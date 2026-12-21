//! Context files (AGENTS.md / CLAUDE.md) and prompt inputs (port of parts of `core/resource-loader.ts`).

use crate::frontmatter::strip_bom;
use crate::system_prompt::ContextFile;
use crate::tools::path_utils::resolve_path;
use std::collections::HashSet;
use std::path::{Path, PathBuf};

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
        let contents: Vec<_> = files.iter().map(|f| f.content.as_str()).collect();
        assert_eq!(&contents[..], &["global", "proj", "sub"][..]);
        assert_eq!(
            resolve_prompt_input(Some("literal text"), "x").unwrap(),
            "literal text"
        );
    }
}
