//! Finding and loading extensions (port of `discoverAndLoadExtensions` in `loader.ts`).
//!
//! Order: `<cwd>/.pi/extensions/` (trusted projects only), `<agentDir>/extensions/`, then
//! the configured paths (settings `extensions`, then `-e`). In a directory: `*.ts`/`*.js`
//! files, and subdirectories with `package.json` `pi.extensions` or an `index.ts`/`index.js`.
//! `.ts`/`.js`/`.mjs` files run in the Node host; any other configured file is started as a
//! process extension.

use super::{node, process, Extension};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn is_extension_file(name: &str) -> bool {
    name.ends_with(".ts") || name.ends_with(".js")
}

fn is_script(p: &Path) -> bool {
    matches!(
        p.extension().and_then(|e| e.to_str()),
        Some("ts" | "js" | "mjs" | "mts")
    )
}

/// Entry points of a package directory: `package.json` `pi.extensions`, else `index.ts|js`.
pub fn resolve_extension_entries(dir: &Path) -> Option<Vec<PathBuf>> {
    let pkg = dir.join("package.json");
    if let Ok(text) = std::fs::read_to_string(&pkg) {
        if let Ok(v) = serde_json::from_str::<Value>(&text) {
            if let Some(list) = v["pi"]["extensions"].as_array() {
                let entries: Vec<PathBuf> = list
                    .iter()
                    .filter_map(|e| e.as_str())
                    .map(|e| dir.join(e))
                    .filter(|p| p.exists())
                    .collect();
                if !entries.is_empty() {
                    return Some(entries);
                }
            }
        }
    }
    ["index.ts", "index.js"]
        .iter()
        .map(|n| dir.join(n))
        .find(|p| p.exists())
        .map(|p| vec![p])
}

/// Extensions directly in `dir` (one level deep).
pub fn discover_extensions_in_dir(dir: &Path) -> Vec<PathBuf> {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return vec![];
    };
    let mut entries: Vec<_> = rd.flatten().collect();
    entries.sort_by_key(|e| e.file_name());
    let mut out = vec![];
    for e in entries {
        let p = e.path();
        let name = e.file_name().to_string_lossy().into_owned();
        if p.is_file() && is_extension_file(&name) {
            out.push(p);
        } else if p.is_dir() {
            if let Some(list) = resolve_extension_entries(&p) {
                out.extend(list);
            }
        }
    }
    out
}

pub struct DiscoverOptions<'a> {
    pub cwd: &'a Path,
    pub agent_dir: &'a Path,
    /// Settings `extensions` then `-e`, as given (relative to `cwd`, `~` allowed).
    pub configured: Vec<String>,
    /// `false` with `--no-extensions`: only configured paths load.
    pub discover: bool,
    pub project_trusted: bool,
}

/// Every extension path to load, without duplicates, in load order.
pub fn discover_extension_paths(o: &DiscoverOptions) -> Vec<PathBuf> {
    let mut seen = HashSet::new();
    let mut out = vec![];
    let mut add = |paths: Vec<PathBuf>| {
        for p in paths {
            let key = std::fs::canonicalize(&p).unwrap_or_else(|_| p.clone());
            if seen.insert(key) {
                out.push(p);
            }
        }
    };
    if o.discover {
        if o.project_trusted {
            add(discover_extensions_in_dir(
                &o.cwd.join(".pi").join("extensions"),
            ));
        }
        add(discover_extensions_in_dir(&o.agent_dir.join("extensions")));
    }
    for c in &o.configured {
        let p = crate::tools::path_utils::resolve_path(c, o.cwd);
        if p.is_dir() {
            match resolve_extension_entries(&p) {
                Some(list) => add(list),
                None => add(discover_extensions_in_dir(&p)),
            }
        } else {
            add(vec![p]);
        }
    }
    out
}

/// Load one extension by its kind.
pub async fn load_extension(
    path: &Path,
    cwd: &Path,
    init: Value,
) -> anyhow::Result<Arc<dyn Extension>> {
    if !path.exists() {
        anyhow::bail!("Extension not found: {}", path.display());
    }
    if is_script(path) {
        node::load_node_extension(path, cwd, init).await
    } else {
        process::load_process_extension(path, cwd, init).await
    }
}

/// Load every path; failures are returned as messages and the rest still load.
pub async fn load_extensions(
    paths: &[PathBuf],
    cwd: &Path,
    flags: &HashMap<String, Value>,
    has_ui: bool,
    mode: &str,
) -> (Vec<Arc<dyn Extension>>, Vec<String>) {
    let mut exts = vec![];
    let mut errors = vec![];
    for p in paths {
        let init = json!({
            "cwd": cwd.to_string_lossy(),
            "flags": flags,
            "hasUI": has_ui,
            "mode": mode,
            "extensionPath": p.to_string_lossy(),
        });
        match load_extension(p, cwd, init).await {
            Ok(e) => exts.push(e),
            Err(e) => errors.push(e.to_string()),
        }
    }
    (exts, errors)
}
