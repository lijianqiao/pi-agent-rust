//! TypeScript/JavaScript extensions written for the original pi run in a Node host
//! (`assets/extension-host/host.mjs`): it implements `ExtensionAPI` and the packages
//! extensions import (`@earendil-works/pi-coding-agent`, `typebox`, ...), and speaks the
//! process-extension protocol. Needs Node.js 22.7+ (type stripping); `PI_NODE` picks the
//! binary.

use super::process::{ProcessExtension, ProcessSpec};
use super::Extension;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const HOST_JS: &str = include_str!("../../assets/extension-host/host.mjs");

/// Write the host script once per content version and return its path.
fn host_script() -> std::io::Result<PathBuf> {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    HOST_JS.hash(&mut h);
    let path = std::env::temp_dir().join(format!("pi-agent-rust-ext-host-{:016x}.mjs", h.finish()));
    if !path.exists() {
        // Write to a temp name first so a concurrent start never sees half a file.
        let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
        std::fs::write(&tmp, HOST_JS)?;
        std::fs::rename(&tmp, &path)?;
    }
    Ok(path)
}

pub fn node_binary() -> String {
    std::env::var("PI_NODE").unwrap_or_else(|_| "node".into())
}

/// Start the Node host for the extension at `path`.
pub async fn load_node_extension(
    path: &Path,
    cwd: &Path,
    init: Value,
) -> anyhow::Result<Arc<dyn Extension>> {
    let script = host_script()?;
    let node = node_binary();
    let spec = ProcessSpec {
        path: path.to_string_lossy().into_owned(),
        program: node.clone(),
        args: vec![
            "--experimental-transform-types".into(),
            "--no-warnings".into(),
            script.to_string_lossy().into_owned(),
            path.to_string_lossy().into_owned(),
        ],
        cwd: cwd.to_path_buf(),
        env: vec![],
    };
    ProcessExtension::spawn(spec, init)
        .await
        .map(|e| e as Arc<dyn Extension>)
        .map_err(|e| {
            if e.to_string().contains("Failed to start") {
                anyhow::anyhow!(
                    "{e}. TypeScript/JavaScript extensions need Node.js 22.7 or newer on PATH (or set PI_NODE)."
                )
            } else {
                e
            }
        })
}
