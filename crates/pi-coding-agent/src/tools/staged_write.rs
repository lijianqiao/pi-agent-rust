//! 普通文件写入先在同目录完成，提交前再次核对读取版本；不拆分硬链接。
use anyhow::{ensure, Result};
use std::fs::{File, OpenOptions};
use std::io::{Seek, Write};
use std::path::{Path, PathBuf};
use tokio_util::sync::CancellationToken;

#[cfg(any(target_os = "linux", target_os = "macos"))]
mod acl;

const STAGED_RETRY_LIMIT: usize = 8;
const STAGED_RETRY_DELAY: std::time::Duration = std::time::Duration::from_millis(20);

#[cfg(windows)]
const WIN_ERROR_SHARING_VIOLATION: i32 = 32;
#[cfg(windows)]
const WIN_ERROR_ACCESS_DENIED: i32 = 5;
#[cfg(windows)]
const WIN_ERROR_UNABLE_TO_REMOVE_REPLACED: i32 = 1175;

fn is_transient_sharing_error(err: &std::io::Error) -> bool {
    #[cfg(windows)]
    {
        matches!(
            err.raw_os_error(),
            Some(WIN_ERROR_SHARING_VIOLATION | WIN_ERROR_UNABLE_TO_REMOVE_REPLACED)
        )
    }
    #[cfg(not(windows))]
    {
        let _ = err;
        false
    }
}

fn is_transient_cleanup_error(err: &std::io::Error) -> bool {
    #[cfg(windows)]
    {
        matches!(
            err.raw_os_error(),
            Some(WIN_ERROR_SHARING_VIOLATION | WIN_ERROR_ACCESS_DENIED)
        )
    }
    #[cfg(not(windows))]
    {
        let _ = err;
        false
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FileId {
    dev: u64,
    ino: u64,
}

impl FileId {
    fn from_file(file: &File) -> std::io::Result<Self> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let meta = file.metadata()?;
            Ok(Self {
                dev: meta.dev(),
                ino: meta.ino(),
            })
        }
        #[cfg(windows)]
        {
            let info = winapi_util::file::information(file)?;
            Ok(Self {
                dev: info.volume_serial_number(),
                ino: info.file_index(),
            })
        }
    }

    fn from_path(path: &Path) -> std::io::Result<Self> {
        let file = File::open(path)?;
        Self::from_file(&file)
    }
}

/// 仅清理本次持有且身份核对一致的暂存文件，绝不按文件名模式扫描删除。
fn cleanup_owned_temp_path(mut temp: tempfile::TempPath, temp_identity: FileId) {
    // keep() 在 Windows 会修改路径属性，且失败后仍可能触发析构删除。
    temp.disable_cleanup(true);
    for attempt in 0..=STAGED_RETRY_LIMIT {
        let result = match FileId::from_path(&temp) {
            Ok(current) if current == temp_identity => std::fs::remove_file(&temp),
            Ok(_) => return,
            Err(err) => Err(err),
        };
        match result {
            Err(err) if is_transient_cleanup_error(&err) && attempt < STAGED_RETRY_LIMIT => {
                std::thread::sleep(STAGED_RETRY_DELAY);
            }
            _ => return,
        }
    }
}

fn cleanup_owned_temp(temp: tempfile::NamedTempFile, temp_identity: FileId) {
    // 先关闭本次写句柄，再做身份核对与清理。
    let path = temp.into_temp_path();
    cleanup_owned_temp_path(path, temp_identity);
}

#[cfg(test)]
type ReplaceInjectorFn =
    std::sync::Arc<dyn Fn(&Path, &Path) -> Option<std::io::Result<()>> + Send + Sync>;

#[cfg(test)]
static REPLACE_INJECTORS: once_cell::sync::Lazy<
    std::sync::Mutex<std::collections::HashMap<PathBuf, ReplaceInjectorFn>>,
> = once_cell::sync::Lazy::new(Default::default);

#[cfg(test)]
struct ReplaceInjectorGuard {
    key: PathBuf,
}

#[cfg(test)]
impl Drop for ReplaceInjectorGuard {
    fn drop(&mut self) {
        if let Ok(mut map) = REPLACE_INJECTORS.lock() {
            map.remove(&self.key);
        }
    }
}

#[cfg(test)]
fn install_replace_injector(
    target: &Path,
    f: impl Fn(&Path, &Path) -> Option<std::io::Result<()>> + Send + Sync + 'static,
) -> ReplaceInjectorGuard {
    let key = target
        .canonicalize()
        .unwrap_or_else(|_| target.to_path_buf());
    REPLACE_INJECTORS
        .lock()
        .unwrap()
        .insert(key.clone(), std::sync::Arc::new(f));
    ReplaceInjectorGuard { key }
}

#[cfg(test)]
fn maybe_inject_replace(temp: &Path, target: &Path) -> Option<std::io::Result<()>> {
    let hook = REPLACE_INJECTORS
        .lock()
        .ok()
        .and_then(|map| map.get(target).cloned());
    hook.and_then(|f| f(temp, target))
}

#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CommitHookPoint {
    #[cfg(windows)]
    AfterRetryWait,
    AfterFirstChunk,
    BeforePublish,
    AfterPublish,
}

#[cfg(test)]
type CommitHookFn = std::sync::Arc<dyn Fn(CommitHookPoint) + Send + Sync>;

#[cfg(test)]
static COMMIT_HOOKS: once_cell::sync::Lazy<
    std::sync::Mutex<std::collections::HashMap<PathBuf, CommitHookFn>>,
> = once_cell::sync::Lazy::new(Default::default);

#[cfg(test)]
pub(super) struct CommitHookGuard {
    key: PathBuf,
}

#[cfg(test)]
impl Drop for CommitHookGuard {
    fn drop(&mut self) {
        if let Ok(mut map) = COMMIT_HOOKS.lock() {
            map.remove(&self.key);
        }
    }
}

#[cfg(test)]
pub(super) fn install_commit_hook(
    path: &Path,
    hook: impl Fn(CommitHookPoint) + Send + Sync + 'static,
) -> CommitHookGuard {
    let key = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    COMMIT_HOOKS
        .lock()
        .unwrap()
        .insert(key.clone(), std::sync::Arc::new(hook));
    CommitHookGuard { key }
}

#[cfg(test)]
fn fire_commit_hook(target: &Path, point: CommitHookPoint) {
    let hook = COMMIT_HOOKS
        .lock()
        .ok()
        .and_then(|map| map.get(target).cloned());
    if let Some(hook) = hook {
        hook(point);
    }
}

pub(super) struct Snapshot {
    path: PathBuf,
    target: PathBuf,
    file: Option<File>,
    pub bytes: Vec<u8>,
}

fn check_file(file: &File) -> Result<()> {
    let meta = file.metadata()?;
    ensure!(
        meta.is_file() && !meta.permissions().readonly(),
        "只能写入可写普通文件"
    );
    #[cfg(unix)]
    let links = std::os::unix::fs::MetadataExt::nlink(&meta);
    #[cfg(windows)]
    let links = winapi_util::file::information(file)?.number_of_links();
    #[cfg(any(unix, windows))]
    ensure!(links == 1, "文件存在硬链接，拒绝替换以免拆分链接");
    Ok(())
}

impl Snapshot {
    pub fn open(path: &Path, create: bool) -> Result<Self> {
        Self::open_bounded(path, create, crate::input_limits::INPUT_BYTES)
    }

    pub(super) fn open_bounded(path: &Path, create: bool, remaining: usize) -> Result<Self> {
        let target = match path.symlink_metadata() {
            Ok(_) => path.canonicalize()?,
            Err(e) if create && e.kind() == std::io::ErrorKind::NotFound => {
                let parent = path
                    .parent()
                    .ok_or_else(|| anyhow::anyhow!("无效文件路径"))?
                    .canonicalize()?;
                let target = parent.join(
                    path.file_name()
                        .ok_or_else(|| anyhow::anyhow!("无效文件名"))?,
                );
                return Ok(Self {
                    path: path.to_owned(),
                    target,
                    file: None,
                    bytes: vec![],
                });
            }
            Err(e) => return Err(e.into()),
        };
        ensure!(target.is_file(), "只能写入普通文件");
        let file = OpenOptions::new().read(true).write(true).open(&target)?;
        check_file(&file)?;
        let limit = remaining.min(crate::input_limits::INPUT_BYTES);
        ensure!(
            file.metadata()?.len() <= limit as u64,
            "输入超出剩余预算（{limit} 字节）"
        );
        let bytes = crate::input_limits::read_bytes(&file, limit)?;
        Ok(Self {
            path: path.to_owned(),
            target,
            file: Some(file),
            bytes,
        })
    }

    fn check_delete_path(path: &Path) -> Result<()> {
        ensure!(!path.symlink_metadata()?.is_symlink(), "拒绝删除符号链接");
        Ok(())
    }

    pub(super) fn for_delete(path: &Path, remaining: usize) -> Result<Self> {
        Self::check_delete_path(path)?;
        Self::open_bounded(path, false, remaining)
    }

    /// 新增操作不能在预检后悄悄转换成替换已有文件。
    pub(super) fn new_exclusive(path: &Path) -> Result<Self> {
        let snapshot = Self::open(path, true)?;
        ensure!(snapshot.file.is_none(), "文件已存在，拒绝覆盖");
        Ok(snapshot)
    }

    pub fn commit(self, data: &[u8], cancel: &CancellationToken) -> Result<()> {
        ensure!(!cancel.is_cancelled(), "Operation aborted");
        let dir = self
            .target
            .parent()
            .ok_or_else(|| anyhow::anyhow!("无效目标目录"))?;
        let mut temp = tempfile::NamedTempFile::new_in(dir)?;
        let temp_identity = FileId::from_file(temp.as_file())?;
        let write_result: Result<()> = (|| {
            #[cfg(test)]
            let mut first_chunk = true;
            for chunk in data.chunks(65536) {
                ensure!(!cancel.is_cancelled(), "Operation aborted");
                temp.write_all(chunk)?;
                #[cfg(test)]
                if first_chunk {
                    first_chunk = false;
                    fire_commit_hook(&self.target, CommitHookPoint::AfterFirstChunk);
                }
            }
            Ok(())
        })();
        if let Err(err) = write_result {
            cleanup_owned_temp(temp, temp_identity);
            return Err(err);
        }
        if let Some(mut file) = self.file {
            let prep_result: Result<FileId> = (|| {
                file.try_lock()
                    .map_err(|_| anyhow::anyhow!("文件正在由其他进程修改，请重新读取"))?;
                check_file(&file)?;
                let identity = FileId::from_file(&file)?;
                file.rewind()?;
                ensure!(
                    crate::input_limits::read_bytes(&file, self.bytes.len())? == self.bytes,
                    "文件内容已变化，请重新读取"
                );
                temp.as_file()
                    .set_permissions(file.metadata()?.permissions())?;
                #[cfg(any(target_os = "linux", target_os = "macos"))]
                acl::preserve(&file, temp.as_file())?;
                temp.as_file().sync_all()?;
                ensure!(
                    self.path.canonicalize()? == self.target
                        && identity == FileId::from_path(&self.target)?,
                    "文件已被替换，请重新读取"
                );
                #[cfg(test)]
                fire_commit_hook(&self.target, CommitHookPoint::BeforePublish);
                ensure!(!cancel.is_cancelled(), "Operation aborted");
                Ok(identity)
            })();
            let identity = match prep_result {
                Ok(id) => id,
                Err(err) => {
                    cleanup_owned_temp(temp, temp_identity);
                    return Err(err);
                }
            };
            // 关闭暂存写句柄，原文件的句柄与锁保留到替换完成。
            replace_existing(
                temp.into_temp_path(),
                temp_identity,
                &self.target,
                identity,
                || {
                    ensure!(
                        self.path.canonicalize()? == self.target,
                        "文件路径已变化，请重新读取"
                    );
                    ensure!(!cancel.is_cancelled(), "Operation aborted");
                    Ok(())
                },
            )?;
            #[cfg(test)]
            fire_commit_hook(&self.target, CommitHookPoint::AfterPublish);
        } else {
            let prep_result: Result<()> = (|| {
                temp.as_file().sync_all()?;
                #[cfg(test)]
                fire_commit_hook(&self.target, CommitHookPoint::BeforePublish);
                ensure!(!cancel.is_cancelled(), "Operation aborted");
                Ok(())
            })();
            if let Err(err) = prep_result {
                cleanup_owned_temp(temp, temp_identity);
                return Err(err);
            }
            match temp.persist_noclobber(&self.target) {
                Ok(_) => {
                    #[cfg(test)]
                    fire_commit_hook(&self.target, CommitHookPoint::AfterPublish);
                }
                Err(persist_err) => {
                    cleanup_owned_temp(persist_err.file, temp_identity);
                    return Err(persist_err.error.into());
                }
            }
        }
        Ok(())
    }

    /// 删除前复核文件身份与内容未变化，避免删掉外部并发更新的文件。
    pub fn remove(self, cancel: &CancellationToken) -> Result<()> {
        ensure!(!cancel.is_cancelled(), "Operation aborted");
        let mut file = self
            .file
            .ok_or_else(|| anyhow::anyhow!("文件不存在，无法删除"))?;
        file.try_lock()
            .map_err(|_| anyhow::anyhow!("文件正在由其他进程修改，请重新读取"))?;
        check_file(&file)?;
        let identity = same_file::Handle::from_file(file.try_clone()?)?;
        file.rewind()?;
        ensure!(
            crate::input_limits::read_bytes(&file, self.bytes.len())? == self.bytes,
            "文件内容已变化，请重新读取"
        );
        ensure!(
            self.path.canonicalize()? == self.target
                && identity == same_file::Handle::from_path(&self.target)?,
            "文件已被替换，请重新读取"
        );
        Self::check_delete_path(&self.path)?;
        ensure!(!cancel.is_cancelled(), "Operation aborted");
        // 只移除用户指定的目录项，不使用解引用后的路径执行删除。
        std::fs::remove_file(&self.path)?;
        Ok(())
    }
}

#[cfg(not(windows))]
fn replace_temp_path(temp: &tempfile::TempPath, target: &Path) -> std::io::Result<()> {
    #[cfg(test)]
    if let Some(res) = maybe_inject_replace(temp, target) {
        return res;
    }
    std::fs::rename(temp, target)
}

#[cfg(windows)]
fn replace_temp_path(temp: &tempfile::TempPath, target: &Path) -> std::io::Result<()> {
    #[cfg(test)]
    if let Some(res) = maybe_inject_replace(temp, target) {
        return res;
    }
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    extern "system" {
        fn ReplaceFileW(
            old: *const u16,
            new: *const u16,
            backup: *const u16,
            flags: u32,
            exclude: *mut std::ffi::c_void,
            reserved: *mut std::ffi::c_void,
        ) -> i32;
    }
    let wide = |p: &Path| {
        p.as_os_str()
            .encode_wide()
            .chain(Some(0))
            .collect::<Vec<_>>()
    };
    let (old, new) = (wide(target), wide(temp));
    // SAFETY: 两个 UTF-16 路径均以 NUL 结尾且在调用期间有效；不用备份，保留位为空。
    // 不使用 IGNORE_ACL_ERRORS，无法合并原有 ACL 时必须报告失败。
    if unsafe {
        ReplaceFileW(
            old.as_ptr(),
            new.as_ptr(),
            std::ptr::null(),
            0,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    } == 0
    {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(not(windows))]
pub(crate) fn replace(file: tempfile::NamedTempFile, target: &Path) -> Result<()> {
    file.persist(target)?;
    Ok(())
}

#[cfg(windows)]
pub(crate) fn replace(file: tempfile::NamedTempFile, target: &Path) -> Result<()> {
    let temp_identity = FileId::from_file(file.as_file())?;
    let target_identity = FileId::from_path(target)?;
    replace_existing(
        file.into_temp_path(),
        temp_identity,
        target,
        target_identity,
        || Ok(()),
    )
}

/// 普通写入与认证文件共用替换边界，失败时只清理身份仍匹配的暂存路径。
fn replace_existing(
    mut temp: tempfile::TempPath,
    temp_identity: FileId,
    target: &Path,
    target_identity: FileId,
    check_commit: impl Fn() -> Result<()>,
) -> Result<()> {
    temp.disable_cleanup(true);
    let result = (|| -> Result<()> {
        let mut attempt = 0;
        loop {
            ensure!(
                FileId::from_path(target)? == target_identity
                    && FileId::from_path(&temp)? == temp_identity,
                "文件已被替换，请重新读取"
            );
            check_commit()?;
            let Err(err) = replace_temp_path(&temp, target) else {
                return Ok(());
            };
            // 替换可能已生效，不能因随后收到取消而误报失败或再次提交。
            let current = FileId::from_path(target).ok();
            if current == Some(temp_identity) {
                return Ok(());
            }
            if !is_transient_sharing_error(&err)
                || attempt >= STAGED_RETRY_LIMIT
                || current != Some(target_identity)
                || FileId::from_path(&temp).ok() != Some(temp_identity)
            {
                return Err(err.into());
            }
            check_commit()?;
            attempt += 1;
            std::thread::sleep(STAGED_RETRY_DELAY);
            #[cfg(all(test, windows))]
            fire_commit_hook(target, CommitHookPoint::AfterRetryWait);
            // 回到循环开头，在等待后重新核对两条路径和取消状态。
        }
    })();
    if result.is_err() {
        cleanup_owned_temp_path(temp, temp_identity);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_os = "linux")]
    #[test]
    fn batch_34_replacement_preserves_named_access_acl() {
        use std::os::fd::AsRawFd;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("acl");
        std::fs::write(&path, b"before").unwrap();
        let file = File::open(&path).unwrap();
        let key = c"system.posix_acl_access";
        // Linux POSIX ACL v2：属主、指定用户、属组、掩码、其他用户。
        let mut acl = 2_u32.to_le_bytes().to_vec();
        for (tag, perm, id) in [
            (1u16, 6u16, u32::MAX),
            (2, 4, 12345),
            (4, 0, u32::MAX),
            (16, 4, u32::MAX),
            (32, 0, u32::MAX),
        ] {
            acl.extend(tag.to_le_bytes());
            acl.extend(perm.to_le_bytes());
            acl.extend(id.to_le_bytes());
        }
        // SAFETY: 句柄有效，键以 NUL 结尾，缓冲区在调用期间可读且长度匹配。
        let ret = unsafe {
            libc::fsetxattr(
                file.as_raw_fd(),
                key.as_ptr(),
                acl.as_ptr().cast(),
                acl.len(),
                0,
            )
        };
        if ret != 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::ENOTSUP) {
            eprintln!("临时目录不支持 ACL，跳过");
            return;
        }
        assert_eq!(ret, 0, "{}", std::io::Error::last_os_error());
        Snapshot::open(&path, false)
            .unwrap()
            .commit(b"after", &CancellationToken::new())
            .unwrap();
        let replaced = File::open(&path).unwrap();
        let mut actual = vec![0u8; acl.len()];
        // SAFETY: 读取新文件句柄的属性，目标缓冲区可写且长度匹配。
        let size = unsafe {
            libc::fgetxattr(
                replaced.as_raw_fd(),
                key.as_ptr(),
                actual.as_mut_ptr().cast(),
                actual.len(),
            )
        };
        assert_eq!(size, acl.len() as isize);
        assert_eq!(actual, acl);
    }

    /// 严格核对目录内容：任何可打开的额外文件（真实暂存泄漏）立即失败；
    /// 仅在 Windows 下对 ReplaceFileW 刚触发的不可打开 delete-pending 幽灵目录项做短有界复核，
    /// 并要求最终目录项集合与 expected 完全一致。
    fn assert_dir_contains_only(dir: &Path, expected: &[&str]) {
        let mut expected_sorted: Vec<String> = expected.iter().map(|s| (*s).to_owned()).collect();
        expected_sorted.sort();
        let read_names = || {
            let mut names = Vec::new();
            let mut extra_paths = Vec::new();
            for entry in std::fs::read_dir(dir).unwrap() {
                let entry = entry.unwrap();
                let name = entry.file_name().to_string_lossy().into_owned();
                if !expected_sorted.iter().any(|e| e == &name) {
                    extra_paths.push((name.clone(), entry.path()));
                }
                names.push(name);
            }
            names.sort();
            (names, extra_paths)
        };
        #[cfg(windows)]
        {
            for attempt in 0..=30 {
                let (names, extra_paths) = read_names();
                if names == expected_sorted {
                    return;
                }
                let all_delete_pending = !extra_paths.is_empty()
                    && extra_paths.iter().all(|(_, p)| match File::open(p) {
                        Ok(_) => false,
                        Err(e) => matches!(
                            e.raw_os_error(),
                            Some(2 | WIN_ERROR_ACCESS_DENIED | WIN_ERROR_SHARING_VIOLATION)
                        ),
                    });
                if all_delete_pending && attempt < 30 {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                    continue;
                }
                panic!(
                    "unexpected directory entries: got={names:?}, expected={expected_sorted:?}, extra={extra_paths:?}"
                );
            }
        }
        #[cfg(not(windows))]
        {
            let (names, extra_paths) = read_names();
            assert_eq!(
                names, expected_sorted,
                "unexpected directory entries: got={names:?}, expected={expected_sorted:?}, extra={extra_paths:?}"
            );
        }
    }

    #[test]
    fn stale_cancelled_and_racing_writes_preserve_bytes() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("data");
        let cancel = CancellationToken::new();
        let new = Snapshot::open(&p, true).unwrap();
        std::fs::write(&p, b"one").unwrap();
        assert!(new.commit(b"two", &cancel).is_err());
        let old = Snapshot::open(&p, false).unwrap();
        std::fs::write(&p, b"two").unwrap();
        assert!(old.commit(b"bad", &cancel).is_err());
        let old = Snapshot::open(&p, false).unwrap();
        cancel.cancel();
        assert!(old.commit(b"bad", &cancel).is_err());
        assert_eq!(std::fs::read(&p).unwrap(), b"two");
        assert_dir_contains_only(d.path(), &["data"]);
    }

    #[cfg(windows)]
    #[test]
    fn review_cleanup_leaves_reused_temp_path_untouched() {
        let dir = tempfile::tempdir().unwrap();
        let tmp = tempfile::NamedTempFile::new_in(dir.path()).unwrap();
        let identity = FileId::from_file(tmp.as_file()).unwrap();
        let temp = tmp.into_temp_path();
        let name = temp.to_path_buf();
        std::fs::rename(&name, dir.path().join("owned")).unwrap();
        std::fs::write(&name, b"other").unwrap();
        let mut permissions = name.metadata().unwrap().permissions();
        permissions.set_readonly(true);
        std::fs::set_permissions(&name, permissions).unwrap();
        cleanup_owned_temp_path(temp, identity);
        assert_eq!(std::fs::read(&name).unwrap(), b"other");
        assert!(name.metadata().unwrap().permissions().readonly());
    }

    #[cfg(windows)]
    #[test]
    fn review_retry_rechecks_paths_after_wait() {
        for direct in [false, true] {
            for swap_temp in [false, true] {
                let dir = tempfile::tempdir().unwrap();
                let target = dir.path().join("target");
                std::fs::write(&target, b"old").unwrap();
                let target = target.canonicalize().unwrap();
                let staged = std::sync::Arc::new(std::sync::OnceLock::new());
                let captured = staged.clone();
                let _inject = install_replace_injector(&target, move |path, _| {
                    captured
                        .set(path.to_path_buf())
                        .expect("路径变化后不应再次替换");
                    Some(Err(std::io::Error::from_raw_os_error(
                        WIN_ERROR_SHARING_VIOLATION,
                    )))
                });
                let dest = target.clone();
                let path = staged.clone();
                let _hook = install_commit_hook(&target, move |point| {
                    if point == CommitHookPoint::AfterRetryWait {
                        let changed = if swap_temp {
                            path.get().unwrap()
                        } else {
                            &dest
                        };
                        std::fs::rename(changed, changed.with_extension("original")).unwrap();
                        std::fs::write(changed, b"other").unwrap();
                    }
                });
                let result = if direct {
                    let mut tmp = tempfile::NamedTempFile::new_in(dir.path()).unwrap();
                    tmp.write_all(b"new").unwrap();
                    replace(tmp, &target)
                } else {
                    Snapshot::open(&target, false)
                        .unwrap()
                        .commit(b"new", &CancellationToken::new())
                };
                assert!(result.is_err());
                if swap_temp {
                    assert_eq!(std::fs::read(staged.get().unwrap()).unwrap(), b"other");
                    assert_eq!(std::fs::read(&target).unwrap(), b"old");
                } else {
                    assert_eq!(std::fs::read(&target).unwrap(), b"other");
                    assert!(!staged.get().unwrap().exists());
                }
            }
        }
    }

    #[test]
    fn s01_fault_injection_verifies_cleanup_cancel_permission_and_identity_on_replace() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        // 1) 非共享冲突错误（权限拒绝）：第 1 次立即失败，不重试，且清理本次持有的暂存文件
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("perm.txt");
        std::fs::write(&p, b"before").unwrap();
        let calls = std::sync::Arc::new(AtomicUsize::new(0));
        let calls_ref = calls.clone();
        let _guard = install_replace_injector(&p, move |_, _| {
            calls_ref.fetch_add(1, Ordering::SeqCst);
            Some(Err(std::io::Error::from(
                std::io::ErrorKind::PermissionDenied,
            )))
        });
        let snap = Snapshot::open(&p, false).unwrap();
        let err = snap
            .commit(b"after", &CancellationToken::new())
            .unwrap_err();
        assert!(
            err.to_string().to_lowercase().contains("permission"),
            "{err}"
        );
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(std::fs::read(&p).unwrap(), b"before");
        assert_dir_contains_only(d.path(), &["perm.txt"]);
        drop(_guard);

        // 2) Windows 瞬时 ReplaceFileW 冲突（ERROR_SHARING_VIOLATION=32 与 ERROR_UNABLE_TO_REMOVE_REPLACED=1175）：
        // 持锁复核后有界重试并成功
        #[cfg(windows)]
        {
            let p2 = d.path().join("retry.txt");
            std::fs::write(&p2, b"v1").unwrap();
            let calls2 = std::sync::Arc::new(AtomicUsize::new(0));
            let calls2_ref = calls2.clone();
            let _g2 = install_replace_injector(&p2, move |_, _| {
                match calls2_ref.fetch_add(1, Ordering::SeqCst) {
                    0 => Some(Err(std::io::Error::from_raw_os_error(
                        WIN_ERROR_SHARING_VIOLATION,
                    ))),
                    1 => Some(Err(std::io::Error::from_raw_os_error(
                        WIN_ERROR_UNABLE_TO_REMOVE_REPLACED,
                    ))),
                    _ => None,
                }
            });
            Snapshot::open(&p2, false)
                .unwrap()
                .commit(b"v2", &CancellationToken::new())
                .unwrap();
            assert_eq!(calls2.load(Ordering::SeqCst), 3);
            assert_eq!(std::fs::read(&p2).unwrap(), b"v2");
            assert_dir_contains_only(d.path(), &["perm.txt", "retry.txt"]);
            drop(_g2);

            // 3) 重试窗口内收到取消：立刻中止、保留原文件并清理本次暂存
            let p3 = d.path().join("cancel_retry.txt");
            std::fs::write(&p3, b"keep").unwrap();
            let cancel = CancellationToken::new();
            let c_hook = cancel.clone();
            let _g3 = install_replace_injector(&p3, move |_, _| {
                c_hook.cancel();
                Some(Err(std::io::Error::from_raw_os_error(
                    WIN_ERROR_SHARING_VIOLATION,
                )))
            });
            let err = Snapshot::open(&p3, false)
                .unwrap()
                .commit(b"drop", &cancel)
                .unwrap_err();
            assert_eq!(err.to_string(), "Operation aborted");
            assert_eq!(std::fs::read(&p3).unwrap(), b"keep");
            assert_dir_contains_only(d.path(), &["perm.txt", "retry.txt", "cancel_retry.txt"]);
            drop(_g3);

            // 4) 真实 Windows 非删除共享句柄短暂占用目标文件：ReplaceFileW 遇真实共享冲突后重试成功
            use std::os::windows::fs::OpenOptionsExt;
            let p4 = d.path().join("win_share.txt");
            std::fs::write(&p4, b"old").unwrap();
            let snap4 = Snapshot::open(&p4, false).unwrap();
            // FILE_SHARE_READ | FILE_SHARE_WRITE (0x3)，不含 FILE_SHARE_DELETE (0x4)
            let blocker = OpenOptions::new()
                .read(true)
                .share_mode(0x3)
                .open(&p4)
                .unwrap();
            let releaser = std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(30));
                drop(blocker);
            });
            snap4.commit(b"new", &CancellationToken::new()).unwrap();
            releaser.join().unwrap();
            assert_eq!(std::fs::read(&p4).unwrap(), b"new");
            assert_dir_contains_only(
                d.path(),
                &["perm.txt", "retry.txt", "cancel_retry.txt", "win_share.txt"],
            );
        }
    }
}
