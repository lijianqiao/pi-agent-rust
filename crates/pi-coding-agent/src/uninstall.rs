//! 先选择范围，再只读核对归属。完整清理须再次确认，不递归清空用户目录。
use anyhow::{ensure, Context, Result};
use pi_tui::{ProcessTerminal, Terminal, TerminalEvent};
use same_file::Handle;
use std::{
    fs,
    path::{Path, PathBuf},
    time::Duration,
};

pub(crate) fn installation_lock(exe: &Path, exclusive: bool) -> Result<fs::File> {
    let f = fs::File::open(exe)?;
    if exclusive {
        f.try_lock()
    } else {
        f.try_lock_shared()
    }
    .context("Installation in use. Close other pi-rs windows and try again.")?;
    Ok(f)
}

fn linked(meta: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if meta.file_attributes() & 0x400 != 0 {
            return true;
        }
    }
    meta.is_symlink()
}

fn check_path(path: &Path) -> Result<()> {
    for p in path.ancestors() {
        ensure!(
            !linked(&p.symlink_metadata()?),
            "Linked location kept: {}",
            p.display()
        );
    }
    Ok(())
}

// 仅保留文件身份与元数据，复核整份清单时不占用每个文件的句柄。
#[derive(PartialEq)]
struct FileStamp {
    id: (u64, u64),
    len: u64,
    modified: std::time::SystemTime,
    created: Option<std::time::SystemTime>,
}

impl FileStamp {
    fn capture(path: &Path, meta: &fs::Metadata) -> Result<Self> {
        ensure!(
            meta.is_file() && !linked(meta),
            "File changed. Kept {}",
            path.display()
        );
        #[cfg(unix)]
        let id = {
            use std::os::unix::fs::MetadataExt;
            (meta.dev(), meta.ino())
        };
        #[cfg(windows)]
        let id = {
            use std::os::windows::fs::OpenOptionsExt;
            // 打开重解析点本身，元数据与文件索引取自同一临时句柄。
            const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
            let file = fs::OpenOptions::new()
                .access_mode(0)
                .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
                .open(path)?;
            let current = file.metadata()?;
            ensure!(
                !linked(&current)
                    && current.is_file()
                    && current.len() == meta.len()
                    && current.modified()? == meta.modified()?,
                "File changed. Kept {}",
                path.display()
            );
            let handle = winapi_util::Handle::from_file(file);
            let info = winapi_util::file::information(&handle)?;
            (info.volume_serial_number(), info.file_index())
        };
        #[cfg(not(any(unix, windows)))]
        let id = anyhow::bail!("Cannot verify file identity on this platform");
        Ok(Self {
            id,
            len: meta.len(),
            modified: meta.modified()?,
            created: meta.created().ok(),
        })
    }
}

#[derive(Default, PartialEq)]
struct Plan {
    files: Vec<(PathBuf, FileStamp)>,
    dirs: Vec<PathBuf>,
    kept: Vec<PathBuf>,
    managed_caches: Vec<PathBuf>,
}
impl Plan {
    fn record(&mut self, path: &Path, meta: &fs::Metadata) -> Result<()> {
        self.files
            .push((path.to_owned(), FileStamp::capture(path, meta)?));
        Ok(())
    }

    fn scan(&mut self, root: &Path, dir: &Path, package: bool) -> Result<()> {
        check_path(dir)?;
        if dir.strip_prefix(root)?.components().count() > 128 {
            self.kept.push(dir.to_owned());
            return Ok(());
        }
        let mut children = fs::read_dir(dir)?
            .map(|e| e.map(|e| e.path()))
            .collect::<std::io::Result<Vec<_>>>()?;
        children.sort();
        for path in children {
            let meta = path.symlink_metadata()?;
            let name = path.file_name().unwrap_or_default().to_string_lossy();
            let rel = dir.strip_prefix(root)?;
            if linked(&meta) {
                self.kept.push(path);
                continue;
            }
            if meta.is_file()
                && (package
                    || (dir == root
                        && matches!(
                            name.as_ref(),
                            "settings.json"
                                | "auth.json"
                                | "models.json"
                                | "trust.json"
                                | "keybindings.json"
                                | "update-check.json"
                                | "pi-rs-debug.log"
                        ))
                    || (rel.starts_with("sessions")
                        && name.ends_with(".jsonl")
                        && crate::session_manager::read_session_header(&path).is_some()))
            {
                self.record(&path, &meta)?;
            } else if meta.is_dir()
                && (package
                    || (dir == root && matches!(name.as_ref(), "sessions" | "packages"))
                    || (rel == Path::new("sessions")
                        && name.starts_with("--")
                        && name.ends_with("--")))
            {
                self.scan(root, &path, package)?;
            } else if rel == Path::new("packages")
                && meta.is_dir()
                && crate::packages::is_managed_cache(root, &path)
            {
                self.managed_caches.push(path.clone());
                self.scan(root, &path, true)?;
            } else {
                self.kept.push(path);
            }
        }
        self.dirs.push(dir.to_owned());
        Ok(())
    }

    fn collect(root: &Path, exe: &Path) -> Result<Self> {
        let mut plan = Self::default();
        if root.try_exists()? {
            let cwd = std::env::current_dir()?.canonicalize()?;
            ensure!(
                !cwd.starts_with(root.canonicalize()?),
                "Leave the data directory before cleanup."
            );
            plan.scan(root, root, false)?;
            if let Some(parent) = root.parent() {
                plan.dirs.push(parent.to_owned());
            }
        }
        #[cfg(windows)]
        {
            let mut markers = crate::self_update::backup_markers(exe);
            markers.sort();
            for marker in markers {
                let old = marker.with_extension("old");
                if old.try_exists()? {
                    let meta = old.symlink_metadata()?;
                    if !meta.is_file() || linked(&meta) {
                        continue;
                    }
                    plan.record(&old, &meta)?;
                }
                plan.record(&marker, &marker.symlink_metadata()?)?;
            }
        }
        let program = FileStamp::capture(exe, &exe.symlink_metadata()?)?;
        ensure!(
            plan.files.iter().all(|(_, stamp)| stamp.id != program.id),
            "Program overlaps data directory"
        );
        Ok(plan)
    }

    fn remove(self) -> Result<()> {
        let total = self.files.len();
        for (completed, (path, stamp)) in self.files.into_iter().enumerate() {
            check_path(&path).with_context(|| {
                format!("Removed {completed}/{total}. Check {}", path.display())
            })?;
            let meta = path.symlink_metadata()?;
            ensure!(
                stamp == FileStamp::capture(&path, &meta)?,
                "File changed. Kept {}",
                path.display()
            );
            fs::remove_file(&path).with_context(|| {
                format!(
                    "Removed {completed}/{total}. Could not remove {}",
                    path.display()
                )
            })?;
        }
        for dir in self.dirs {
            check_path(&dir)?;
            if let Err(e) = fs::remove_dir(&dir) {
                if e.kind() != std::io::ErrorKind::DirectoryNotEmpty {
                    return Err(e).with_context(|| format!("Could not remove {}", dir.display()));
                }
            }
        }
        Ok(())
    }
}

fn choose(term: &mut impl Terminal, confirm: bool) -> Option<bool> {
    let mut all = false;
    let mut answer = String::new();
    loop {
        if !confirm {
            let mark = if all {
                "  1. Remove pi-rs and keep settings, credentials, and sessions\r\n> 2. Remove pi-rs and delete its local data and caches"
            } else {
                "> 1. Remove pi-rs and keep settings, credentials, and sessions\r\n  2. Remove pi-rs and delete its local data and caches"
            };
            term.write(&format!("\x1b[H\x1b[2JUninstall pi-rs?\r\n\r\n{mark}\r\n\r\nUp/Down or 1/2 to choose · Enter to continue · Esc to cancel\r\n"));
        }
        let Some(TerminalEvent::Input(key)) = term.poll_event(Some(Duration::from_secs(120)))
        else {
            return None;
        };
        if key.is_paste() || key.matches_any(&["escape", "ctrl+c", "ctrl+d"]) {
            return None;
        }
        if key.matches("enter") {
            return if confirm {
                matches!(answer.as_str(), "y" | "yes").then_some(true)
            } else {
                Some(all)
            };
        }
        if confirm {
            if key.matches("backspace") {
                if answer.pop().is_some() {
                    term.write("\x08 \x08");
                }
                continue;
            }
            let text = key.raw().to_ascii_lowercase();
            if !matches!(text.as_str(), "y" | "e" | "s") || answer.len() >= 3 {
                return None;
            }
            answer.push_str(&text);
            term.write(&text);
        } else if key.matches_any(&["up", "1"]) {
            all = false
        } else if key.matches_any(&["down", "2"]) {
            all = true
        }
    }
}

fn prompt(term: &mut impl Terminal, exe: &Path) -> Result<Option<Option<Plan>>> {
    let Some(all) = choose(term, false) else {
        return Ok(None);
    };
    if !all {
        return Ok(Some(None));
    }
    if term.poll_event(None).is_some() {
        return Ok(None);
    }
    let home = dirs::home_dir()
        .filter(|p| p.is_absolute() && p.parent().is_some())
        .context("Cannot verify home directory")?;
    ensure!(
        home.canonicalize()? == crate::tools::path_utils::home_dir().canonicalize()?,
        "Home override detected. Local data kept."
    );
    confirm_cleanup(term, exe, home.join(".pi-rs/agent"))
}

fn confirm_cleanup(
    term: &mut impl Terminal,
    exe: &Path,
    root: PathBuf,
) -> Result<Option<Option<Plan>>> {
    let plan = Plan::collect(&root, exe)?;
    term.write(&format!("\x1b[H\x1b[2JRemove pi-rs and permanently delete its local data?\r\nProgram  {}\r\nData     {}\r\nIncludes {} managed files\r\n",exe.display(),root.display(),plan.files.len()));
    let mut groups = std::collections::BTreeSet::new();
    for (path, ..) in &plan.files {
        let label = path
            .strip_prefix(&root)
            .ok()
            .and_then(|p| p.iter().next())
            .and_then(|s| s.to_str())
            .unwrap_or("update backups");
        groups.insert(match label {
            "auth.json" => "credentials (auth.json)",
            "sessions" => "session history",
            x => x,
        });
    }
    for label in groups {
        term.write(&format!("  - {label}\r\n"))
    }
    for cache in &plan.managed_caches {
        term.write(&format!(
            "  - 整树清理受管缓存（含手工添加或修改的文件）：{cache:?}\r\n"
        ));
    }
    term.write("Kept     Project files, shared and custom locations\r\n");
    for name in [
        "PI_RS_AGENT_DIR",
        "PI_CODING_AGENT_DIR",
        "PI_RS_SESSION_DIR",
        "PI_CODING_AGENT_SESSION_DIR",
    ] {
        if let Some(path) = std::env::var_os(name).filter(|v| !v.is_empty()) {
            term.write(&format!("  - {name} (external files only) {path:?}\r\n"))
        }
    }
    for p in plan.kept.iter().take(6) {
        term.write(&format!("  - {p:?}\r\n"))
    }
    if plan.kept.len() > 6 {
        term.write(&format!("  + {} more kept\r\n", plan.kept.len() - 6))
    }
    if term.poll_event(None).is_some() {
        return Ok(None);
    }
    term.write("This cannot be undone. Continue? [y/N] ");
    if choose(term, true).is_none() {
        return Ok(None);
    }
    ensure!(
        plan == Plan::collect(&root, exe)?,
        "Data changed. Nothing was removed."
    );
    Ok(Some(Some(plan)))
}

fn execute() -> Result<()> {
    let exe = std::env::current_exe()?;
    check_path(&exe)?;
    let path = exe.to_string_lossy().to_lowercase().replace('\\', "/");
    ensure!(!path.contains("/cellar/") && !path.contains("/scoop/") && !path.contains("/.cargo/bin/") && !exe.parent().and_then(Path::parent).is_some_and(|p|p.join(".crates.toml").exists()),"Managed installation. Use the original package manager (cargo uninstall pi-coding-agent, brew or scoop).");
    let id = Handle::from_path(&exe)?;
    #[cfg(windows)]
    let digest = {
        use sha2::{Digest, Sha256};
        format!("{:X}", Sha256::digest(fs::read(&exe)?))
    };
    let _guard = installation_lock(&exe, true)?;
    let mut term = ProcessTerminal::new();
    term.start()?;
    term.write("\x1b[?1049h");
    let selection = prompt(&mut term, &exe);
    term.write("\x1b[?1049l");
    term.stop();
    let Some(plan) = selection? else {
        println!("Uninstall cancelled.");
        return Ok(());
    };
    check_path(&exe)?;
    ensure!(
        id == Handle::from_path(&exe)?,
        "Program changed. Nothing was removed."
    );
    let all = plan.is_some();
    if let Some(data) = plan {
        let _progress = crate::cli_feedback::Progress::new("Removing local data…");
        data.remove()
            .context("Cleanup incomplete. Program kept. Check remaining files before retrying.")?
    }
    drop(id);
    let _progress = crate::cli_feedback::Progress::new("Removing pi-rs…");
    #[cfg(windows)]
    remove_program(&exe, &digest)?;
    #[cfg(not(windows))]
    remove_program(&exe)?;
    if all {
        println!("Local pi-rs data removed. Unrecognized files kept.")
    } else {
        println!("Settings, credentials, and sessions kept.")
    }
    Ok(())
}

#[cfg(not(windows))]
fn remove_program(exe: &Path) -> Result<()> {
    fs::remove_file(exe)?;
    println!("pi-rs removed.");
    Ok(())
}

#[cfg(windows)]
fn remove_program(exe: &Path, digest: &str) -> Result<()> {
    use std::os::windows::process::CommandExt;
    use std::process::{Command, Stdio};
    // 子进程仅处理随机命名的单个文件，路径不拼入命令，父进程退出后才尝试删除。
    let pending = exe.with_extension(format!("{}.uninstall", uuid::Uuid::new_v4()));
    let shell =
        PathBuf::from(std::env::var_os("SystemRoot").context("Missing Windows system directory")?)
            .join("System32/WindowsPowerShell/v1.0/powershell.exe");
    fs::rename(exe, &pending)?;
    let child=Command::new(shell).creation_flags(0x08000000)
        .args(["-NoProfile","-NonInteractive","-Command",r#"$p=$env:PI_PENDING_FILE; Wait-Process -Id $env:PI_PARENT_PID -Timeout 30 -ErrorAction SilentlyContinue; if ((Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash -eq $env:PI_PENDING_HASH) { Remove-Item -LiteralPath $p -ErrorAction Stop }"#])
        .env("PI_PENDING_HASH",digest)
        .env("PI_PENDING_FILE",&pending).env("PI_PARENT_PID",std::process::id().to_string())
        .stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn();
    if let Err(e) = child {
        ensure!(
            !exe.try_exists()?,
            "Program path changed. Backup kept at {}",
            pending.display()
        );
        fs::rename(&pending, exe)?;
        anyhow::bail!("Could not schedule removal: {e}")
    }
    println!(
        "Removal pending. Close all pi-rs windows to finish.\nIf still present, remove {}",
        pending.display()
    );
    Ok(())
}

pub(crate) fn run(args: &[String], env: &crate::app::Env) -> i32 {
    if matches!(args,[flag] if flag=="--help" || flag=="-h") {
        println!("Usage: pi-rs uninstall\nInteractively remove pi-rs and optionally delete its local data.");
        return 0;
    }
    if !args.is_empty() {
        eprintln!("Usage: pi-rs uninstall");
        return 1;
    }
    if !env.stdin_is_tty || !env.stdout_is_tty {
        eprintln!("Uninstall requires an interactive terminal.");
        return 1;
    }
    match execute() {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("Uninstall failed: {e:#}");
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn confirmation_is_explicit() {
        for (input, second, expect) in [
            ("\r", false, Some(false)),
            ("2\r", false, Some(true)),
            ("\x1b[B\r", false, Some(true)),
            ("\r", true, None),
            ("\x03", true, None),
            ("yes\r", true, Some(true)),
        ] {
            let mut term = pi_tui::VirtualTerminal::new(100, 20);
            term.send_input(input);
            assert_eq!(choose(&mut term, second), expect);
        }
    }
    #[test]
    fn cleanup_requires_fresh_consent_and_keeps_external_data() {
        struct Confirm(pi_tui::VirtualTerminal, &'static str);
        impl Terminal for Confirm {
            fn start(&mut self) -> std::io::Result<()> {
                Ok(())
            }
            fn stop(&mut self) {}
            fn columns(&self) -> u16 {
                100
            }
            fn rows(&self) -> u16 {
                24
            }
            fn write(&mut self, text: &str) {
                if text.contains("[y/N]") {
                    self.0.send_input(self.1);
                }
            }
            fn poll_event(&mut self, timeout: Option<Duration>) -> Option<TerminalEvent> {
                self.0.poll_event(timeout)
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path().canonicalize().unwrap();
        let root = home.join(".pi-rs/agent");
        let exe = home.join("pi-rs");
        fs::write(&exe, "binary").unwrap();
        let keep = [
            ".pi/agent/settings.json",
            "project/.pi/settings.json",
            "external/settings.json",
            ".pi-rs/agent/skills/test.md",
            "pi-rs.old",
        ];
        for f in keep {
            let p = home.join(f);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, "keep").unwrap();
        }
        #[cfg(unix)]
        std::os::unix::fs::symlink(home.join("external"), root.join("sessions")).unwrap();
        fs::write(root.join("auth.json"), "{}").unwrap();
        fs::write(root.join("settings.json"), "{}").unwrap();
        let mut term = Confirm(pi_tui::VirtualTerminal::new(100, 24), "yes\r");
        term.0.send_input("yes\r");
        assert!(confirm_cleanup(&mut term, &exe, root.clone())
            .unwrap()
            .is_none());
        for answer in [
            "\r",
            "\x03",
            "\x1b",
            "n\r",
            "\x1b[200~yes\r\x1b[201~",
            "yes\r",
        ] {
            let mut term = Confirm(pi_tui::VirtualTerminal::new(100, 24), answer);
            let result = confirm_cleanup(&mut term, &exe, root.clone()).unwrap();
            assert!(root.join("auth.json").exists());
            if answer == "yes\r" {
                result.unwrap().unwrap().remove().unwrap();
            } else {
                assert!(result.is_none());
            }
        }
        assert!(!root.join("settings.json").exists() && !root.join("auth.json").exists());
        for f in keep {
            assert_eq!(fs::read(home.join(f)).unwrap(), b"keep");
        }
    }

    #[test]
    fn large_managed_cache_can_be_rechecked_without_pinning_files() {
        use sha2::{Digest, Sha256};
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path().canonicalize().unwrap();
        let root = home.join(".pi-rs/agent");
        let exe = home.join("pi-rs");
        fs::write(&exe, "binary").unwrap();
        let source = "npm:example";
        let package = root
            .join("packages")
            .join(format!("{:x}", Sha256::digest(source.as_bytes())));
        fs::create_dir_all(&package).unwrap();
        fs::write(package.join(".pi-source"), source).unwrap();
        for i in 0..600 {
            fs::write(package.join(i.to_string()), "data").unwrap();
        }
        let plan = Plan::collect(&root, &exe).unwrap();
        assert_eq!(plan.files.len(), 601);
        assert_eq!(plan.managed_caches, vec![package]);
        assert!(plan == Plan::collect(&root, &exe).unwrap());
        plan.remove().unwrap();
        assert!(!root.exists() && exe.exists());
    }

    #[test]
    fn changed_data_and_program_aliases_are_kept() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path().canonicalize().unwrap();
        let root = home.join(".pi-rs/agent");
        let exe = home.join("pi-rs");
        fs::create_dir_all(&root).unwrap();
        fs::write(&exe, "binary").unwrap();
        let path = root.join("settings.json");
        fs::write(&path, "old").unwrap();
        let plan = Plan::collect(&root, &exe).unwrap();
        fs::write(&path, "changed").unwrap();
        assert!(plan
            .remove()
            .unwrap_err()
            .to_string()
            .contains("File changed"));
        let plan = Plan::collect(&root, &exe).unwrap();
        fs::rename(&path, home.join("backup")).unwrap();
        fs::write(&path, "replace").unwrap();
        assert!(plan.remove().is_err());
        assert_eq!(fs::read(&path).unwrap(), b"replace");
        fs::hard_link(&exe, root.join("models.json")).unwrap();
        assert!(Plan::collect(&root, &exe).is_err());
        assert!(exe.exists());
    }

    #[test]
    fn keeps_unmanaged_data() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().canonicalize().unwrap().join(".pi-rs/agent");
        fs::create_dir_all(root.join("sessions")).unwrap();
        fs::write(root.join("sessions/notes.txt"), "mine").unwrap();
        fs::write(root.join("settings.json"), "{}").unwrap();
        fs::write(root.join("manual.txt"), "mine").unwrap();
        let exe = temp.path().join("pi-rs");
        fs::write(&exe, "binary").unwrap();
        let plan = Plan::collect(&root, &exe).unwrap();
        assert_eq!(plan.files.len(), 1);
        plan.remove().unwrap();
        assert!(!root.join("settings.json").exists());
        assert!(root.join("manual.txt").exists() && root.join("sessions/notes.txt").exists());
    }
}
