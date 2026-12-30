//! Credential storage backed by `auth.json` (port of `core/auth-storage.ts`).
//!
//! Shape: `{ "<provider>": {"type":"api_key","key":"…","env":{…}} | {"type":"oauth","access":…,"refresh":…,"expires":…} }`.
//! Writes are serialized with a lock directory (`auth.json.lock`, like proper-lockfile) and the
//! file is created with mode 0600.

use crate::config::get_auth_path;
use crate::frontmatter::strip_bom;
use crate::resolve_config::{clear_config_value_cache_entry, resolve_config_value};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum Credential {
    #[serde(rename = "api_key")]
    ApiKey {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        key: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        env: Option<HashMap<String, String>>,
    },
    #[serde(rename = "oauth")]
    OAuth {
        refresh: String,
        access: String,
        expires: i64,
        #[serde(flatten)]
        extra: Map<String, Value>,
    },
}

impl Credential {
    pub fn type_name(&self) -> &'static str {
        match self {
            Credential::ApiKey { .. } => "api_key",
            Credential::OAuth { .. } => "oauth",
        }
    }
    pub fn api_key(key: impl Into<String>) -> Self {
        Credential::ApiKey {
            key: Some(key.into()),
            env: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CredentialInfo {
    pub provider_id: String,
    pub r#type: &'static str,
}

type Data = Map<String, Value>;

enum Backend {
    File(PathBuf),
    Memory(Mutex<String>),
}

#[derive(Clone)]
pub struct AuthStorage {
    backend: Arc<Backend>,
    refresh: Arc<Mutex<HashMap<String, Arc<tokio::sync::Mutex<()>>>>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StorageError {
    Busy,
    Invalid,
    Permission,
    Io,
}
impl std::fmt::Display for StorageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Busy => "auth.json 已被锁定，请重试；若持续锁定，请确认所有主机上的写入进程均已退出，再将 auth.json.lock 目录改名备查",
            Self::Invalid => "auth.json 格式或凭据无效",
            Self::Permission => "没有读取 auth.json 的权限",
            Self::Io => "无法读取 auth.json",
        })
    }
}
impl std::error::Error for StorageError {}
impl From<std::io::Error> for StorageError {
    fn from(e: std::io::Error) -> Self {
        match e.kind() {
            std::io::ErrorKind::PermissionDenied => Self::Permission,
            std::io::ErrorKind::AlreadyExists => Self::Busy,
            _ => Self::Io,
        }
    }
}

pub(crate) struct AuthSnapshot(Data);
impl AuthSnapshot {
    pub fn credential(&self, provider: &str) -> Result<Option<Credential>, StorageError> {
        self.0
            .get(provider)
            .map(|v| serde_json::from_value(v.clone()).map_err(|_| StorageError::Invalid))
            .transpose()
    }
}

pub(crate) struct RefreshGuard {
    _local: tokio::sync::OwnedMutexGuard<()>,
    _file: Option<std::fs::File>,
}

const STALE: Duration = Duration::from_secs(30);
const READ_BUSY_MAX_WAIT: Duration = Duration::from_secs(2);
const READ_BUSY_POLL_INTERVAL: Duration = Duration::from_millis(15);

#[derive(Serialize, Deserialize)]
struct LockOwner {
    host: String,
    pid: u32,
    created: u64,
}

fn local_host() -> Option<String> {
    #[cfg(unix)]
    {
        let mut buf = [0u8; 256];
        // SAFETY: buf 可写，长度与传给 gethostname 的缓冲区长度一致。
        if unsafe { libc::gethostname(buf.as_mut_ptr().cast(), buf.len()) } != 0 {
            return None;
        }
        let end = buf.iter().position(|&b| b == 0)?;
        std::str::from_utf8(&buf[..end])
            .ok()
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
    }
    #[cfg(not(unix))]
    {
        std::env::var("COMPUTERNAME").ok().filter(|s| !s.is_empty())
    }
}

fn lock_path(real: &Path) -> PathBuf {
    let mut name = real.as_os_str().to_owned();
    name.push(".lock");
    PathBuf::from(name)
}

#[cfg(windows)]
const WIN_ERROR_ACCESS_DENIED: i32 = 5;
#[cfg(windows)]
const WIN_ERROR_SHARING_VIOLATION: i32 = 32;
#[cfg(windows)]
const WIN_ERROR_DIR_NOT_EMPTY: i32 = 145;
#[cfg(windows)]
const WIN_LOCK_CLEANUP_RETRIES: usize = 50;
#[cfg(windows)]
const WIN_LOCK_CLEANUP_DELAY: Duration = Duration::from_millis(10);

#[cfg(windows)]
fn dir_identity(path: &Path) -> Option<(u64, u64)> {
    use std::os::windows::fs::OpenOptionsExt;
    const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
    if !path.symlink_metadata().is_ok_and(|m| m.is_dir()) {
        return None;
    }
    let file = std::fs::OpenOptions::new()
        .access_mode(0)
        .share_mode(0x7)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
        .open(path)
        .ok()?;
    let info = winapi_util::file::information(&file).ok()?;
    Some((info.volume_serial_number(), info.file_index()))
}

fn remove_owner_file(path: &Path) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        for attempt in 0..=10 {
            match std::fs::remove_file(path) {
                Ok(()) => return Ok(()),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
                Err(e)
                    if matches!(
                        e.raw_os_error(),
                        Some(WIN_ERROR_SHARING_VIOLATION | WIN_ERROR_ACCESS_DENIED)
                    ) && attempt < 10 =>
                {
                    std::thread::sleep(WIN_LOCK_CLEANUP_DELAY);
                }
                Err(e) => return Err(e),
            }
        }
        unreachable!()
    }
    #[cfg(not(windows))]
    {
        match std::fs::remove_file(path) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(e),
        }
    }
}

#[cfg(windows)]
fn remove_lock_dir(dir: &Path, expected_id: Option<(u64, u64)>) -> bool {
    for attempt in 0..=WIN_LOCK_CLEANUP_RETRIES {
        match std::fs::remove_dir(dir) {
            Ok(()) => return true,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return true,
            Err(e)
                if matches!(
                    e.raw_os_error(),
                    Some(
                        WIN_ERROR_DIR_NOT_EMPTY
                            | WIN_ERROR_SHARING_VIOLATION
                            | WIN_ERROR_ACCESS_DENIED
                    )
                ) && attempt < WIN_LOCK_CLEANUP_RETRIES =>
            {
                // 仅在目录仍为本次持有的同一实目录时等待 delete-pending 结束，绝不误删他方重建的锁目录。
                if let Some(expected) = expected_id {
                    if dir_identity(dir) != Some(expected) {
                        return false;
                    }
                } else if !dir.symlink_metadata().is_ok_and(|m| m.is_dir()) {
                    return false;
                }
                std::thread::sleep(WIN_LOCK_CLEANUP_DELAY);
            }
            Err(_) => return false,
        }
    }
    false
}

struct DirLock {
    dir: PathBuf,
    #[cfg(windows)]
    dir_id: Option<(u64, u64)>,
    owner: Option<std::fs::File>,
}

impl DirLock {
    fn create(dir: PathBuf) -> anyhow::Result<Self> {
        use std::io::Write;
        #[cfg(windows)]
        let dir_id = dir_identity(&dir);
        let mut guard = Self {
            dir,
            #[cfg(windows)]
            dir_id,
            owner: None,
        };
        // 元数据完整且租约生效后才发布。空目录和旧版锁绝不自动抢占。
        let mut temp = tempfile::NamedTempFile::new_in(&guard.dir)?;
        let owner = LockOwner {
            host: local_host().unwrap_or_default(),
            pid: std::process::id(),
            created: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_secs(),
        };
        serde_json::to_writer(&mut temp, &owner)?;
        temp.flush()?;
        temp.as_file()
            .try_lock_shared()
            .map_err(std::io::Error::from)?;
        guard.owner = Some(temp.persist_noclobber(guard.dir.join("owner.json"))?);
        Ok(guard)
    }
}

impl Drop for DirLock {
    fn drop(&mut self) {
        if let Some(file) = self.owner.take() {
            let _ = remove_owner_file(&self.dir.join("owner.json"));
            drop(file);
        }
        #[cfg(windows)]
        {
            let _ = remove_lock_dir(&self.dir, self.dir_id);
        }
        #[cfg(not(windows))]
        {
            let _ = std::fs::remove_dir(&self.dir);
        }
    }
}

// 不靠目录年龄或可复用的 PID 判断。仅回收本机、租约已释放且目录项身份不变的锁。
fn recover_abandoned_lock(dir: &Path) -> bool {
    if !dir.symlink_metadata().is_ok_and(|m| m.is_dir()) {
        return false;
    }
    #[cfg(windows)]
    let expected_dir_id = dir_identity(dir);
    let path = dir.join("owner.json");
    if !path
        .symlink_metadata()
        .is_ok_and(|m| m.is_file() && m.len() <= 4096)
    {
        return false;
    }
    let Ok(mut file) = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&path)
    else {
        return false;
    };
    if file.try_lock().is_err() {
        return false;
    }
    let Ok(data) = crate::input_limits::read_bytes(&mut file, 4096) else {
        return false;
    };
    let Ok(owner) = serde_json::from_slice::<LockOwner>(&data) else {
        return false;
    };
    if local_host().as_ref() != Some(&owner.host) || owner.pid == 0 || owner.created == 0 {
        return false;
    }
    let Ok(identity) = same_file::Handle::from_file(file) else {
        return false;
    };
    if !same_file::Handle::from_path(&path).is_ok_and(|current| identity == current) {
        return false;
    }
    if remove_owner_file(&path).is_err() {
        return false;
    }
    drop(identity);
    #[cfg(windows)]
    {
        remove_lock_dir(dir, expected_dir_id)
    }
    #[cfg(not(windows))]
    {
        std::fs::remove_dir(dir).is_ok()
    }
}

fn acquire_lock(path: &Path) -> anyhow::Result<DirLock> {
    let real = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let lock = lock_path(&real);
    let deadline = std::time::Instant::now() + STALE;
    #[cfg(windows)]
    let mut delete_pending_retries = 0usize;
    loop {
        match std::fs::create_dir(&lock) {
            Ok(()) => return DirLock::create(lock),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                if std::time::Instant::now() > deadline {
                    return Err(StorageError::Busy.into());
                }
                if recover_abandoned_lock(&lock) {
                    continue;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            #[cfg(windows)]
            Err(e)
                if e.raw_os_error() == Some(WIN_ERROR_ACCESS_DENIED)
                    && delete_pending_retries < 25
                    && lock.parent().is_some_and(|p| std::fs::metadata(p).is_ok()) =>
            {
                // Windows NTFS 上并发 remove_dir 刚释放锁目录时，CreateDirectoryW 会短暂返回
                // STATUS_DELETE_PENDING（映射为 ERROR_ACCESS_DENIED）；短有界重试避免误报权限错误。
                delete_pending_retries += 1;
                std::thread::sleep(WIN_LOCK_CLEANUP_DELAY);
            }
            Err(e) => return Err(e.into()),
        }
    }
}

fn parse_data(content: Option<&str>) -> anyhow::Result<Data> {
    match content {
        None => Ok(Data::new()),
        Some(c) => Ok(serde_json::from_str::<Value>(strip_bom(c))?
            .as_object()
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("Expected an object in auth.json"))?),
    }
}

impl AuthStorage {
    pub fn create(auth_path: Option<PathBuf>) -> Self {
        AuthStorage {
            backend: Arc::new(Backend::File(auth_path.unwrap_or_else(get_auth_path))),
            refresh: Default::default(),
        }
    }

    pub fn in_memory(data: HashMap<String, Credential>) -> Self {
        let json = serde_json::to_string_pretty(&data).unwrap_or_else(|_| "{}".into());
        AuthStorage {
            backend: Arc::new(Backend::Memory(Mutex::new(json))),
            refresh: Default::default(),
        }
    }

    /// Read-modify-write under the lock. `f` returns `(result, Some(new_content))` to write.
    fn with_lock<T>(
        &self,
        f: impl FnOnce(Option<&str>) -> anyhow::Result<(T, Option<String>)>,
    ) -> anyhow::Result<T> {
        match self.backend.as_ref() {
            Backend::Memory(m) => {
                let mut g = m.lock().unwrap();
                let (r, next) = f(Some(&g))?;
                if let Some(n) = next {
                    *g = n;
                }
                Ok(r)
            }
            Backend::File(path) => {
                if let Some(dir) = path.parent() {
                    if !dir.exists() {
                        let mut builder = std::fs::DirBuilder::new();
                        #[cfg(unix)]
                        {
                            use std::os::unix::fs::DirBuilderExt;
                            builder.mode(0o700);
                        }
                        builder.recursive(true).create(dir)?;
                    }
                }
                let _lock = acquire_lock(path)?;
                let current = match std::fs::read_to_string(path) {
                    Ok(text) => Some(text),
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
                    Err(e) => return Err(e.into()),
                };
                let (r, next) = f(current.as_deref())?;
                if let Some(n) = next {
                    write_private(path, &n)?;
                }
                Ok(r)
            }
        }
    }

    /// 列表复用一次快照。读者遇到写锁直接报告忙，不在 UI 线程等待。
    pub(crate) fn snapshot(&self) -> Result<AuthSnapshot, StorageError> {
        let text = match self.backend.as_ref() {
            Backend::Memory(m) => m.lock().map_err(|_| StorageError::Io)?.clone(),
            Backend::File(path) => {
                let real = match path.canonicalize() {
                    Ok(p) => p,
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => path.clone(),
                    Err(e) => return Err(e.into()),
                };
                let lock = lock_path(&real);
                // 写方以同目录原子替换发布，多个读者无需互斥。
                match std::fs::symlink_metadata(&lock) {
                    Ok(_) => {
                        if !recover_abandoned_lock(&lock) {
                            return Err(StorageError::Busy);
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    #[cfg(windows)]
                    Err(e)
                        if matches!(
                            e.raw_os_error(),
                            Some(WIN_ERROR_ACCESS_DENIED | WIN_ERROR_SHARING_VIOLATION)
                        ) =>
                    {
                        // Windows 并发释放 auth.json.lock 瞬间可能处于 delete-pending（映射为
                        // ERROR_ACCESS_DENIED）；只要父目录可读即归类为瞬态忙，交由异步读重试。
                        if lock.parent().is_some_and(|p| std::fs::metadata(p).is_ok()) {
                            return Err(StorageError::Busy);
                        }
                        return Err(StorageError::Permission);
                    }
                    Err(e) => return Err(e.into()),
                }
                match std::fs::read_to_string(path) {
                    Ok(text) => text,
                    Err(e)
                        if e.kind() == std::io::ErrorKind::NotFound
                            && path.symlink_metadata().is_err() =>
                    {
                        return Ok(AuthSnapshot(Data::new()))
                    }
                    #[cfg(windows)]
                    Err(e) if e.raw_os_error() == Some(WIN_ERROR_SHARING_VIOLATION) => {
                        return Err(StorageError::Busy);
                    }
                    Err(e) => return Err(e.into()),
                }
            }
        };
        if text.trim().is_empty() {
            return Err(StorageError::Invalid);
        }
        parse_data(Some(&text))
            .map(AuthSnapshot)
            .map_err(|_| StorageError::Invalid)
    }

    pub fn try_read_raw(&self, provider: &str) -> Result<Option<Credential>, StorageError> {
        self.snapshot()?.credential(provider)
    }

    pub(crate) async fn read_async(&self, provider: &str) -> anyhow::Result<Option<Credential>> {
        self.read_async_with_budget(
            provider,
            READ_BUSY_MAX_WAIT,
            &tokio_util::sync::CancellationToken::new(),
        )
        .await
    }

    /// 异步读取凭据：仅对瞬时 `StorageError::Busy` 做有界退避重试（总预算不超过 2 秒），
    /// 同步 UI `snapshot()` 快速路径仍保持遇锁立即返回 `Busy`，非锁错误立即向上传播。
    pub(crate) async fn read_async_with_budget(
        &self,
        provider: &str,
        max_wait: Duration,
        cancel: &tokio_util::sync::CancellationToken,
    ) -> anyhow::Result<Option<Credential>> {
        let budget = max_wait.min(READ_BUSY_MAX_WAIT);
        let deadline = tokio::time::Instant::now() + budget;
        loop {
            if cancel.is_cancelled() {
                anyhow::bail!("凭据读取已取消");
            }
            let storage = self.clone();
            let provider_owned = provider.to_owned();
            let res =
                tokio::task::spawn_blocking(move || storage.try_read_raw(&provider_owned)).await?;
            match res {
                Ok(cred) => return Ok(cred),
                Err(StorageError::Busy) => {
                    let now = tokio::time::Instant::now();
                    if now >= deadline {
                        return Err(StorageError::Busy.into());
                    }
                    let wait = (deadline - now).min(READ_BUSY_POLL_INTERVAL);
                    tokio::select! {
                        biased;
                        _ = cancel.cancelled() => anyhow::bail!("凭据读取已取消"),
                        _ = tokio::time::sleep(wait) => {}
                    }
                }
                Err(other) => return Err(other.into()),
            }
        }
    }

    /// 使用系统文件锁，进程退出时自动释放。网络请求期间不持有 auth.json 写锁。
    pub(crate) async fn refresh_guard(&self, provider: &str) -> anyhow::Result<RefreshGuard> {
        use sha2::{Digest, Sha256};
        let mutex = self
            .refresh
            .lock()
            .unwrap()
            .entry(provider.to_owned())
            .or_default()
            .clone();
        let local = mutex.lock_owned().await;
        let file = if let Backend::File(path) = self.backend.as_ref() {
            let path = path.clone();
            let key = format!("{:x}", Sha256::digest(provider.as_bytes()));
            Some(
                tokio::task::spawn_blocking(move || -> std::io::Result<_> {
                    let mut name = path.canonicalize()?.into_os_string();
                    name.push(format!(".refresh-{key}.lock"));
                    let file = std::fs::OpenOptions::new()
                        .read(true)
                        .write(true)
                        .create(true)
                        .truncate(false)
                        .open(name)?;
                    let start = std::time::Instant::now();
                    loop {
                        match file.try_lock() {
                            Ok(()) => return Ok(file),
                            Err(std::fs::TryLockError::WouldBlock) if start.elapsed() < STALE => {
                                std::thread::sleep(Duration::from_millis(20))
                            }
                            Err(e) => return Err(e.into()),
                        }
                    }
                })
                .await??,
            )
        } else {
            None
        };
        Ok(RefreshGuard {
            _local: local,
            _file: file,
        })
    }

    fn data(&self) -> Data {
        self.snapshot().map(|s| s.0).unwrap_or_default()
    }

    /// The stored credential, with an api-key `key` resolved (`!cmd`, `$VAR`).
    pub fn read(&self, provider: &str) -> Option<Credential> {
        let cred = self.try_read_raw(provider).ok()??;
        match cred {
            Credential::ApiKey { key: Some(k), env } => {
                let resolved = resolve_config_value(&k, env.as_ref());
                Some(Credential::ApiKey { key: resolved, env })
            }
            other => Some(other),
        }
    }

    /// The stored credential without resolving configured key values.
    pub fn read_raw(&self, provider: &str) -> Option<Credential> {
        self.try_read_raw(provider).ok().flatten()
    }

    /// Serialized read-modify-write of one provider's credential. `None` from `f` keeps it.
    pub fn modify(
        &self,
        provider: &str,
        f: impl FnOnce(Option<Credential>) -> Option<Credential>,
    ) -> anyhow::Result<Option<Credential>> {
        let mut written_key: Option<String> = None;
        let r = self.with_lock(|content| {
            let mut data = parse_data(content)?;
            let cur = data
                .get(provider)
                .and_then(|v| serde_json::from_value(v.clone()).ok());
            match f(cur.clone()) {
                None => Ok((cur, None)),
                Some(next) => {
                    if let Credential::ApiKey { key: Some(k), .. } = &next {
                        written_key = Some(k.clone());
                    }
                    data.insert(provider.to_string(), serde_json::to_value(&next)?);
                    Ok((Some(next), Some(serde_json::to_string_pretty(&data)?)))
                }
            }
        })?;
        // Saving a `!command` key again re-runs it next time.
        if let Some(k) = written_key {
            clear_config_value_cache_entry(&k);
        }
        Ok(r)
    }

    pub fn set(&self, provider: &str, cred: Credential) -> anyhow::Result<()> {
        self.modify(provider, |_| Some(cred)).map(|_| ())
    }

    pub fn delete(&self, provider: &str) -> anyhow::Result<()> {
        self.with_lock(|content| {
            let mut data = parse_data(content)?;
            data.remove(provider);
            Ok(((), Some(serde_json::to_string_pretty(&data)?)))
        })
    }

    pub fn list(&self) -> Vec<CredentialInfo> {
        self.data()
            .iter()
            .filter_map(|(k, v)| {
                let c: Credential = serde_json::from_value(v.clone()).ok()?;
                Some(CredentialInfo {
                    provider_id: k.clone(),
                    r#type: c.type_name(),
                })
            })
            .collect()
    }

    pub fn has(&self, provider: &str) -> bool {
        self.data().contains_key(provider)
    }
}

#[cfg(windows)]
fn private_temp(dir: &Path) -> std::io::Result<tempfile::NamedTempFile> {
    use std::ffi::c_void;
    use std::os::windows::{ffi::OsStrExt, io::FromRawHandle};

    #[repr(C)]
    struct SecurityAttributes {
        length: u32,
        descriptor: *mut c_void,
        inherit_handle: i32,
    }
    #[link(name = "advapi32")]
    extern "system" {
        fn ConvertStringSecurityDescriptorToSecurityDescriptorW(
            text: *const u16,
            revision: u32,
            descriptor: *mut *mut c_void,
            size: *mut u32,
        ) -> i32;
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn CreateFileW(
            path: *const u16,
            access: u32,
            share: u32,
            security: *mut SecurityAttributes,
            disposition: u32,
            flags: u32,
            template: *mut c_void,
        ) -> *mut c_void;
        fn LocalFree(ptr: *mut c_void) -> *mut c_void;
    }

    // 创建时就禁用目录继承，仅所有者和 SYSTEM 可访问，临时文件也不例外。
    let sddl: Vec<u16> = "D:P(A;;FA;;;OW)(A;;FA;;;SY)\0".encode_utf16().collect();
    let mut attr = SecurityAttributes {
        length: std::mem::size_of::<SecurityAttributes>() as u32,
        descriptor: std::ptr::null_mut(),
        inherit_handle: 0,
    };
    // SAFETY: UTF-16 串以 NUL 终止，输出指针有效。成功后描述符由 LocalFree 释放。
    if unsafe {
        ConvertStringSecurityDescriptorToSecurityDescriptorW(
            sddl.as_ptr(),
            1,
            &mut attr.descriptor,
            std::ptr::null_mut(),
        )
    } == 0
    {
        return Err(std::io::Error::last_os_error());
    }
    let result = tempfile::Builder::new().make_in(dir, |p| {
        let path: Vec<_> = p.as_os_str().encode_wide().chain([0]).collect();
        // SAFETY: 路径与 SECURITY_ATTRIBUTES 在调用期间有效。读写、共享删除、
        // CREATE_NEW，绝不打开已有文件。成功时仅向 File 转移一次句柄所有权。
        let handle = unsafe {
            CreateFileW(
                path.as_ptr(),
                0xc000_0000,
                4,
                &mut attr,
                1,
                0x80,
                std::ptr::null_mut(),
            )
        };
        if handle as isize == -1 {
            return Err(std::io::Error::last_os_error());
        }
        // SAFETY: CreateFileW 返回的新句柄有效且由调用者独占所有权。
        Ok(unsafe { std::fs::File::from_raw_handle(handle) })
    });
    // SAFETY: 创建调用已结束，返回的文件句柄不再引用描述符。
    unsafe { LocalFree(attr.descriptor) };
    result
}

fn write_private(path: &Path, content: &str) -> anyhow::Result<()> {
    use std::io::Write;
    let target = match path.symlink_metadata() {
        Ok(_) => path.canonicalize()?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => path.to_owned(),
        Err(e) => return Err(e.into()),
    };
    let dir = target.parent().unwrap_or(Path::new("."));
    #[cfg(windows)]
    let mut tmp = private_temp(dir)?;
    #[cfg(not(windows))]
    let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        tmp.as_file()
            .set_permissions(std::fs::Permissions::from_mode(0o600))?;
    }
    tmp.write_all(content.as_bytes())?;
    tmp.as_file().sync_all()?;
    if target.try_exists()? {
        crate::tools::replace_file(tmp, &target)?;
    } else {
        tmp.into_temp_path().persist_noclobber(target)?;
    }
    Ok(())
}

/// One-off read of a stored credential without resolving key values.
pub fn read_stored_credential(provider: &str, auth_path: Option<&Path>) -> Option<Credential> {
    let p = auth_path
        .map(Path::to_path_buf)
        .unwrap_or_else(get_auth_path);
    let data: Data = serde_json::from_str::<Value>(strip_bom(&std::fs::read_to_string(p).ok()?))
        .ok()?
        .as_object()?
        .clone();
    serde_json::from_value(data.get(provider)?.clone()).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(windows)]
    #[test]
    fn replacement_keeps_explicit_acl() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("auth.json");
        let store = AuthStorage::create(Some(file.clone()));
        store.set("test", Credential::api_key("dummy")).unwrap();
        let acl = |init: bool| {
            let script = r#"
$ErrorActionPreference='Stop'
$p=$env:PI_ACL_FIXTURE
$a=[IO.File]::GetAccessControl($p)
if (!$a.AreAccessRulesProtected) { throw 'Unexpected inheritance' }
if ($env:PI_INIT -eq '1') {
    $sid=[Security.Principal.WindowsIdentity]::GetCurrent().User
    $rule=[Security.AccessControl.FileSystemAccessRule]::new($sid,'FullControl','Allow')
    $a.AddAccessRule($rule)
    [IO.File]::SetAccessControl($p,$a)
}
[IO.File]::GetAccessControl($p).GetSecurityDescriptorSddlForm('Access')
"#;
            let out = std::process::Command::new("powershell.exe")
                .args(["-NoProfile", "-NonInteractive", "-Command", script])
                .env("PI_ACL_FIXTURE", &file)
                .env("PI_INIT", if init { "1" } else { "0" })
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "{}",
                String::from_utf8_lossy(&out.stderr)
            );
            out.stdout
        };
        let before = acl(true);
        assert!(!before.is_empty());
        store.set("test", Credential::api_key("rotated")).unwrap();
        assert_eq!(acl(false), before);
    }

    #[test]
    fn batch_21_auth_locks_have_owner_and_do_not_steal_active_lock() {
        let d = tempfile::tempdir().unwrap();
        let path = d.path().join("auth.json");
        let storage = AuthStorage::create(Some(path.clone()));
        let lock = acquire_lock(&path).unwrap();
        let owner_path = d.path().join("auth.json.lock/owner.json");
        let owner: Value = serde_json::from_slice(&std::fs::read(&owner_path).unwrap()).unwrap();
        assert_eq!(owner["pid"], std::process::id());
        assert!(owner["host"].as_str().is_some_and(|s| !s.is_empty()));
        assert!(owner["created"].is_u64());
        assert!(matches!(storage.snapshot(), Err(StorageError::Busy)));
        drop(lock);
        assert!(!owner_path.exists());
        // 模拟退出后留下的目录和未持锁元信息。
        std::fs::create_dir(owner_path.parent().unwrap()).unwrap();
        std::fs::write(&owner_path, owner.to_string()).unwrap();
        assert!(storage.snapshot().is_ok());
        assert!(!owner_path.exists());
        std::fs::create_dir(owner_path.parent().unwrap()).unwrap();
        assert!(matches!(storage.snapshot(), Err(StorageError::Busy)));
        assert!(StorageError::Busy.to_string().contains("auth.json.lock"));
    }

    #[test]
    fn malformed_auth_is_not_overwritten() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("auth.json");
        let s = AuthStorage::create(Some(p.clone()));
        for bad in ["", "  ", "[]", "null", "{"] {
            std::fs::write(&p, bad).unwrap();
            assert!(s.delete("x").is_err());
            assert_eq!(std::fs::read_to_string(&p).unwrap(), bad);
        }
    }
    #[test]
    fn file_roundtrip_and_resolution() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("sub/auth.json");
        let s = AuthStorage::create(Some(p.clone()));
        s.set("anthropic", Credential::api_key("!echo sk-from-cmd"))
            .unwrap();
        s.set(
            "openai-codex",
            Credential::OAuth {
                refresh: "r".into(),
                access: "a".into(),
                expires: 1,
                extra: [("accountId".to_string(), Value::from("acc"))]
                    .into_iter()
                    .collect(),
            },
        )
        .unwrap();
        assert_eq!(
            s.read("anthropic"),
            Some(Credential::api_key("sk-from-cmd"))
        );
        assert_eq!(
            read_stored_credential("anthropic", Some(&p)),
            Some(Credential::api_key("!echo sk-from-cmd"))
        );
        let raw: Value = serde_json::from_str(&std::fs::read_to_string(&p).unwrap()).unwrap();
        assert_eq!(raw["openai-codex"]["accountId"], "acc");
        assert_eq!(raw["openai-codex"]["type"], "oauth");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                std::fs::metadata(p.parent().unwrap())
                    .unwrap()
                    .permissions()
                    .mode()
                    & 0o777,
                0o700
            );
            assert_eq!(
                std::fs::metadata(&p).unwrap().permissions().mode() & 0o777,
                0o600
            );
        }
        assert_eq!(s.list().len(), 2);
        s.delete("anthropic").unwrap();
        assert!(!s.has("anthropic"));
        assert!(!p.with_extension("json.lock").exists());
    }

    #[tokio::test]
    async fn s01_read_async_retries_transient_busy_without_changing_sync_snapshot() {
        let d = tempfile::tempdir().unwrap();
        let path = d.path().join("auth.json");
        let storage = AuthStorage::create(Some(path.clone()));
        storage.set("test", Credential::api_key("initial")).unwrap();

        // 1) 写锁短暂占用 60ms 后写入新值并释放：异步读取等待后读到新值，同步 snapshot 仍立即报 Busy
        let lock = acquire_lock(&path).unwrap();
        assert!(matches!(storage.snapshot(), Err(StorageError::Busy)));
        let path_writer = path.clone();
        let writer = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(60));
            write_private(
                &path_writer,
                &serde_json::to_string_pretty(
                    &serde_json::json!({"test": Credential::api_key("updated")}),
                )
                .unwrap(),
            )
            .unwrap();
            drop(lock);
        });
        let got = storage.read_async("test").await.unwrap();
        writer.join().unwrap();
        assert_eq!(got, Some(Credential::api_key("updated")));

        // 2) 未知残留锁（无 owner.json）：超过调用方预算返回 Busy，不按年龄抢锁
        let lock_dir = lock_path(&path.canonicalize().unwrap());
        std::fs::create_dir(&lock_dir).unwrap();
        let cancel = tokio_util::sync::CancellationToken::new();
        let err = storage
            .read_async_with_budget("test", Duration::from_millis(60), &cancel)
            .await
            .unwrap_err();
        assert!(matches!(
            err.downcast_ref::<StorageError>(),
            Some(StorageError::Busy)
        ));
        assert!(lock_dir.exists());

        // 3) 等待 Busy 期间收到取消信号立即返回，不等满 2 秒预算
        let cancel2 = tokio_util::sync::CancellationToken::new();
        let c_trigger = cancel2.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(30)).await;
            c_trigger.cancel();
        });
        let start = tokio::time::Instant::now();
        let err = storage
            .read_async_with_budget("test", Duration::from_secs(2), &cancel2)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("取消"), "{err}");
        assert!(start.elapsed() < Duration::from_millis(500));
        std::fs::remove_dir(&lock_dir).unwrap();

        // 4) 非锁错误（JSON 损坏）立即返回，不等待重试预算
        std::fs::write(&path, "{").unwrap();
        let start = tokio::time::Instant::now();
        let err = storage
            .read_async_with_budget("test", Duration::from_secs(2), &cancel)
            .await
            .unwrap_err();
        assert!(matches!(
            err.downcast_ref::<StorageError>(),
            Some(StorageError::Invalid)
        ));
        assert!(start.elapsed() < Duration::from_millis(200));
    }

    #[cfg(windows)]
    #[test]
    fn s01_dir_lock_release_cleans_up_even_when_owner_delete_is_delayed() {
        use std::os::windows::fs::OpenOptionsExt;

        // 复现 Windows AV/筛选驱动短暂持有 owner.json 读句柄导致 delete-pending 的场景：
        // 若 DirLock::drop 不等待瞬时 ERROR_DIR_NOT_EMPTY，会遗留空 auth.json.lock 导致后续永久 Busy。
        let d = tempfile::tempdir().unwrap();
        let path = d.path().join("auth.json");
        let storage = AuthStorage::create(Some(path.clone()));
        let lock = acquire_lock(&path).unwrap();
        let lock_dir = lock_path(&path);
        let owner_path = lock_dir.join("owner.json");
        let scanner_handle = std::fs::OpenOptions::new()
            .read(true)
            .share_mode(0x7)
            .open(&owner_path)
            .unwrap();
        let releaser = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(40));
            drop(scanner_handle);
        });
        drop(lock);
        releaser.join().unwrap();
        assert!(
            !lock_dir.exists(),
            "lock dir leaked after delayed owner.json unlink"
        );
        // 后续写入无需等待，应立即成功。
        storage.set("test", Credential::api_key("ok")).unwrap();
    }
}
