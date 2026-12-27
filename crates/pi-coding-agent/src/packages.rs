//! Local packages are references. Remote packages are installed explicitly, never on startup.
use crate::cli_feedback::Progress;
use crate::settings::{Scope, SettingsManager};
use crate::tools::path_utils::resolve_path;
use anyhow::{bail, ensure, Context, Result};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
};
use tokio::process::Command;

fn source(entry: &Value) -> Option<&str> {
    entry.as_str().or_else(|| entry.get("source")?.as_str())
}

fn entries(settings: &SettingsManager, scope: Scope) -> &[Value] {
    let doc = match scope {
        Scope::Global => settings.global_settings(),
        Scope::Project => settings.project_settings(),
    };
    doc.get("packages")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or_default()
}

fn remote(src: &str) -> bool {
    src.starts_with("git:") || src.starts_with("npm:")
}

fn cache(base: &Path, src: &str) -> PathBuf {
    base.join("packages")
        .join(format!("{:x}", Sha256::digest(src.as_bytes())))
}

fn npm_name(spec: &str) -> Result<&str> {
    let re =
        regex::Regex::new(r"^((?:@[a-zA-Z0-9_-][\w.-]*/)?[a-zA-Z0-9_][\w.-]*)(?:@[\w.~^+-]+)?$")?;
    let captures = re
        .captures(spec)
        .context("Expected npm:[@scope/]name[@version]")?;
    Ok(captures.get(1).unwrap().as_str())
}

fn root(src: &str, base: &Path) -> Result<PathBuf> {
    if let Some(spec) = src.strip_prefix("npm:") {
        Ok(cache(base, src).join("node_modules").join(npm_name(spec)?))
    } else if src.starts_with("git:") {
        Ok(cache(base, src).join("repo"))
    } else {
        Ok(resolve_path(src, base))
    }
}

async fn run(cmd: &mut Command, label: &str) -> Result<()> {
    let progress = Progress::new(label);
    run_with_io(
        cmd,
        Progress::enabled(),
        move || drop(progress),
        &mut tokio::io::stdout(),
        &mut tokio::io::stderr(),
    )
    .await
}

async fn run_with_io(
    cmd: &mut Command,
    capture: bool,
    on_first_output: impl FnOnce(),
    out: &mut (impl tokio::io::AsyncWrite + Unpin),
    err: &mut (impl tokio::io::AsyncWrite + Unpin),
) -> Result<()> {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let program = cmd.as_std().get_program().to_owned();
    #[cfg(unix)]
    cmd.process_group(0);
    if capture {
        cmd.stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());
    }
    let mut child = cmd
        .kill_on_drop(true)
        .spawn()
        .with_context(|| format!("Failed to start {program:?}"))?;
    let mut stdout = child.stdout.take();
    let mut stderr = child.stderr.take();
    let mut first = Some(on_first_output);
    let mut out_buf = [0; 4096];
    let mut err_buf = [0; 4096];
    let mut status = None;
    let mut deadline = tokio::time::Instant::now();
    // 子进程可能在管道可读前退出。继续经同一路径清除提示并排空，避免后代持有管道导致挂起。
    let status = loop {
        if let Some(exit) = status {
            if stdout.is_none() && stderr.is_none() {
                break exit;
            }
        }
        tokio::select! {
            _ = tokio::signal::ctrl_c(), if status.is_none() => {
                drop(first.take());
                if let Some(pid) = child.id() {
                    tokio::task::spawn_blocking(move || crate::tools::shell::kill_process_tree(pid)).await?;
                }
                let _ = child.kill().await;
                bail!("Package operation cancelled")
            }
            read = async { stdout.as_mut().unwrap().read(&mut out_buf).await }, if stdout.is_some() => {
                let n = read?;
                if n == 0 { stdout = None; continue; }
                if let Some(clear) = first.take() { clear(); }
                out.write_all(&out_buf[..n]).await?;
            }
            read = async { stderr.as_mut().unwrap().read(&mut err_buf).await }, if stderr.is_some() => {
                let n = read?;
                if n == 0 { stderr = None; continue; }
                if let Some(clear) = first.take() { clear(); }
                err.write_all(&err_buf[..n]).await?;
            }
            exited = child.wait(), if status.is_none() => {
                status = Some(exited?);
                deadline = tokio::time::Instant::now() + std::time::Duration::from_millis(500);
            }
            _ = tokio::time::sleep_until(deadline), if status.is_some() => break status.unwrap(),
        }
    };
    ensure!(status.success(), "{program:?} exited with {status}");
    Ok(())
}

pub(crate) fn is_managed_cache(root: &Path, dir: &Path) -> bool {
    let marker = dir.join(".pi-source");
    marker
        .symlink_metadata()
        .is_ok_and(|m| m.is_file() && m.len() < 16384)
        && fs::read_to_string(marker).is_ok_and(|s| remote(&s) && cache(root, &s) == dir)
}

fn managed(dir: &Path, src: &str) -> Result<()> {
    ensure!(
        !dir.is_symlink() && fs::read_to_string(dir.join(".pi-source"))? == src,
        "Unrecognized package directory {}",
        dir.display()
    );
    Ok(())
}

async fn install(src: &str, base: &Path, label: &str) -> Result<Option<tempfile::TempDir>> {
    if !remote(src) {
        Resources::default().collect(&root(src, base)?)?;
        return Ok(None);
    }
    let dest = cache(base, src);
    let parent = dest.parent().unwrap();
    fs::create_dir_all(parent)?;
    let temp = tempfile::tempdir_in(parent)?;
    let stage = temp.path().join("stage");
    fs::create_dir(&stage)?;
    let pkg = if let Some(spec) = src.strip_prefix("npm:") {
        let name = npm_name(spec)?;
        let npm = if cfg!(windows) { "npm.cmd" } else { "npm" };
        run(
            Command::new(npm).current_dir(&stage).args([
                "install",
                "--prefix",
                ".",
                "--no-save",
                "--ignore-scripts",
                "--no-audit",
                "--no-fund",
                "--",
                spec,
            ]),
            label,
        )
        .await?;
        stage.join("node_modules").join(name)
    } else {
        let spec = src.trim_start_matches("git:");
        let (url, branch) = match spec.rsplit_once('@') {
            Some((url, branch)) if url.contains('/') => (url, Some(branch)),
            _ => (spec, None),
        };
        let url = if url.contains("://") || url.starts_with("git@") {
            url.to_owned()
        } else {
            format!("https://{url}")
        };
        ensure!(
            ["https://", "ssh://", "git@", "file://"]
                .iter()
                .any(|p| url.starts_with(p)),
            "Unsupported git URL"
        );
        let mut git = Command::new("git");
        git.current_dir(&stage).args(["clone", "--depth", "1"]);
        if let Some(branch) = branch {
            git.args(["--branch", branch]);
        }
        run(git.args(["--", &url, "repo"]), label).await?;
        stage.join("repo")
    };
    Resources::default().collect(&pkg)?;
    fs::write(stage.join(".pi-source"), src)?;
    let previous = temp.path().join("previous");
    if dest.exists() {
        managed(&dest, src)?;
        fs::rename(&dest, &previous)?;
    }
    if let Err(err) = fs::rename(&stage, &dest) {
        if previous.exists() {
            if let Err(e) = fs::rename(&previous, &dest) {
                let keep = temp.keep();
                bail!("Rollback failed: {e}. Backup kept at {}", keep.display())
            }
        }
        return Err(err.into());
    }
    Ok(Some(temp))
}

pub async fn command(
    args: &[String],
    local: bool,
    cwd: &Path,
    agent: &Path,
    settings: &mut SettingsManager,
) -> Result<()> {
    let project = cwd.join(".pi");
    let (scope, base) = if local {
        (Scope::Project, project.as_path())
    } else {
        (Scope::Global, agent)
    };
    let mut items = entries(settings, scope).to_vec();
    let cmd = args[0].as_str();
    ensure!(args.len() <= 2, "Expected at most one package source");
    ensure!(
        settings.errors.is_empty(),
        "Cannot manage packages with invalid settings"
    );
    let requested = args.get(1).map(|s| {
        if remote(s) {
            s.clone()
        } else {
            resolve_path(s, cwd).display().to_string()
        }
    });
    let matches = |v: &Value| {
        source(v).is_some_and(|s| {
            requested
                .as_ref()
                .is_none_or(|r| s == r || (!remote(s) && resolve_path(s, base) == Path::new(r)))
        })
    };
    if matches!(cmd, "list" | "update") {
        let mut found = false;
        let total = items.iter().filter(|v| matches(v)).count();
        for (i, item) in items.iter().filter(|v| matches(v)).enumerate() {
            let src = source(item).unwrap();
            if cmd == "update" {
                install(src, base, &format!("Updating packages… {}/{total}", i + 1))
                    .await
                    .map_err(|e| anyhow::anyhow!("Updated {i} of {total} packages. {e:#}"))?;
            }
            println!("{src}");
            found = true;
        }
        ensure!(found || requested.is_none(), "Package not found");
        return Ok(());
    }
    let src = requested.as_deref().context("Expected package source")?;
    let mut pending = None;
    match cmd {
        "install" => {
            pending = install(src, base, "Installing package…").await?;
            if !items.iter().any(matches) {
                items.push(json!(src));
            }
        }
        "remove" => {
            ensure!(items.iter().any(matches), "Package not found");
            let dir = cache(base, src);
            if remote(src) && dir.try_exists()? {
                managed(&dir, src)?;
            }
            items.retain(|v| !matches(v));
        }
        _ => bail!("Unknown package command"),
    }
    settings.set(scope, "packages", None, Value::Array(items));
    if let Some(e) = settings.errors.last() {
        if let Some(tmp) = pending {
            let keep = tmp.keep();
            let dest = cache(base, src);
            let prev = keep.join("previous");
            managed(&dest, src)?;
            fs::rename(&dest, keep.join("stage"))
                .with_context(|| format!("Backup kept at {}", keep.display()))?;
            if prev.exists() {
                fs::rename(&prev, &dest).with_context(|| format!("Restore {}", prev.display()))?;
            }
            fs::remove_dir_all(keep)?;
        }
        bail!("{e}");
    }
    if cmd == "remove" && remote(src) {
        let dir = cache(base, src);
        if dir.exists() {
            managed(&dir, src)?;
            fs::remove_dir_all(dir)?;
        }
    }
    println!("{cmd}: {src}");
    Ok(())
}

#[derive(Default)]
pub struct Resources {
    pub extensions: Vec<String>,
    pub skills: Vec<String>,
    pub prompts: Vec<String>,
    pub themes: Vec<String>,
}

impl Resources {
    pub fn load(settings: &SettingsManager, agent: &Path, cwd: &Path, project: bool) -> Self {
        Self::load_with_warnings(settings, agent, cwd, project, |message| {
            eprintln!("Warning: {message}")
        })
    }

    pub(crate) fn load_with_warnings(
        settings: &SettingsManager,
        agent: &Path,
        cwd: &Path,
        project: bool,
        mut warn: impl FnMut(String),
    ) -> Self {
        let mut out = Self::default();
        for (scope, base) in [
            (Scope::Global, agent.to_owned()),
            (Scope::Project, cwd.join(".pi")),
        ] {
            if scope == Scope::Project && !project {
                continue;
            }
            for item in entries(settings, scope) {
                let Some(src) = source(item) else { continue };
                if item.get("autoload") == Some(&Value::Bool(false)) {
                    continue;
                }
                let mut package = Self::default();
                let result = root(src, &base).and_then(|p| {
                    package.collect(&p)?;
                    package.filter(&p, item)
                });
                if let Err(e) = result {
                    warn(format!("无法加载包 {src}：{e}"));
                    continue;
                }
                out.extensions.extend(package.extensions);
                out.skills.extend(package.skills);
                out.prompts.extend(package.prompts);
                out.themes.extend(package.themes);
            }
        }
        out
    }

    fn filter(&mut self, dir: &Path, item: &Value) -> Result<()> {
        for (kind, paths) in [
            ("extensions", &mut self.extensions),
            ("skills", &mut self.skills),
            ("prompts", &mut self.prompts),
            ("themes", &mut self.themes),
        ] {
            let Some(filter) = item.get(kind) else {
                continue;
            };
            let patterns: Vec<String> = serde_json::from_value(filter.clone())?;
            if patterns.is_empty() {
                paths.clear();
                continue;
            }
            let mut include = vec![];
            let mut exclude = vec![];
            for pattern in &patterns {
                let (out, glob) = match pattern.as_bytes().first() {
                    Some(b'!' | b'-') => (&mut exclude, &pattern[1..]),
                    Some(b'+') => (&mut include, &pattern[1..]),
                    _ => (&mut include, pattern.as_str()),
                };
                out.push(
                    globset::GlobBuilder::new(glob)
                        .literal_separator(true)
                        .build()?
                        .compile_matcher(),
                );
            }
            let mut files = vec![];
            for path in paths.drain(..).map(PathBuf::from) {
                if path.is_file() {
                    files.push(path);
                } else if kind == "extensions" {
                    use crate::extensions::loader;
                    files.extend(
                        loader::resolve_extension_entries(&path)
                            .unwrap_or_else(|| loader::discover_extensions_in_dir(&path)),
                    );
                } else {
                    let ext = if kind == "themes" { "json" } else { "md" };
                    files.extend(
                        ignore::WalkBuilder::new(&path)
                            .build()
                            .flatten()
                            .map(|e| e.into_path())
                            .filter(|p| p.is_file() && p.extension().is_some_and(|e| e == ext)),
                    );
                }
            }
            for file in files {
                let rel = file.strip_prefix(dir)?;
                if (include.is_empty() || include.iter().any(|g| g.is_match(rel)))
                    && !exclude.iter().any(|g| g.is_match(rel))
                {
                    paths.push(file.display().to_string());
                }
            }
        }
        Ok(())
    }

    fn collect(&mut self, dir: &Path) -> Result<()> {
        if dir.is_file() {
            self.extensions.push(dir.display().to_string());
            return Ok(());
        }
        ensure!(dir.is_dir(), "Package not found at {}", dir.display());
        let file = dir.join("package.json");
        let manifest: Value = if file.is_file() {
            serde_json::from_slice(&fs::read(file)?)?
        } else {
            Value::Null
        };
        let pi = manifest.get("pi").and_then(Value::as_object);
        for (kind, out) in [
            ("extensions", &mut self.extensions),
            ("skills", &mut self.skills),
            ("prompts", &mut self.prompts),
            ("themes", &mut self.themes),
        ] {
            let Some(value) = pi.and_then(|m| m.get(kind)) else {
                if pi.is_none() && dir.join(kind).is_dir() {
                    out.push(dir.join(kind).display().to_string());
                }
                continue;
            };
            let paths: Vec<String> = serde_json::from_value(value.clone())
                .with_context(|| format!("Invalid pi.{kind}"))?;
            for path in paths {
                let p = dir.join(&path);
                ensure!(
                    p.exists() && p.canonicalize()?.starts_with(dir.canonicalize()?),
                    "Invalid pi.{kind} path {path}"
                );
                out.push(p.display().to_string());
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[tokio::test]
    async fn captured_package_output_preserves_both_streams() {
        for (script, expected_out, expected_err) in [
            ("printf ok", "ok".to_owned(), String::new()),
            ("printf error >&2", String::new(), "error".to_owned()),
            (
                "printf '%131072s' x; printf '%131072s' y >&2",
                " ".repeat(131071) + "x",
                " ".repeat(131071) + "y",
            ),
            ("exit 0", String::new(), String::new()),
        ] {
            let mut cmd = Command::new(crate::tools::shell::get_shell_config(None).unwrap().shell);
            cmd.args(["-c", script]);
            let (mut out, mut err) = (Vec::new(), Vec::new());
            let mut cleared = 0;
            run_with_io(&mut cmd, true, || cleared += 1, &mut out, &mut err)
                .await
                .unwrap();
            assert_eq!(out, expected_out.as_bytes());
            assert_eq!(err, expected_err.as_bytes());
            assert_eq!(cleared, usize::from(script != "exit 0"));
        }
    }

    #[test]
    fn filters_narrow_resources_and_can_disable_extensions() {
        let d = tempfile::tempdir().unwrap();
        for path in ["extensions", "prompts"] {
            fs::create_dir(d.path().join(path)).unwrap();
        }
        for name in ["one", "two"] {
            fs::write(d.path().join(format!("prompts/{name}.md")), "test").unwrap();
        }
        let mut r = Resources::default();
        r.collect(d.path()).unwrap();
        r.filter(
            d.path(),
            &json!({"extensions":[],"prompts":["prompts/*.md","!prompts/two.md"]}),
        )
        .unwrap();
        assert!(r.extensions.is_empty());
        assert_eq!(r.prompts.len(), 1);
        assert_eq!(Path::new(&r.prompts[0]), d.path().join("prompts/one.md"));
    }

    #[test]
    fn npm_specs_are_package_names() {
        assert_eq!(npm_name("@org/tools@1.0.0").unwrap(), "@org/tools");
        assert_eq!(npm_name("tools@latest").unwrap(), "tools");
        for invalid in ["--global", "../path", "name & cmd", "https://example.org"] {
            assert!(npm_name(invalid).is_err());
        }
    }
}
