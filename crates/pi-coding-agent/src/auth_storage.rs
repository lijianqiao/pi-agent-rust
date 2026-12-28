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
            Self::Busy => "auth.json 已被锁定，请稍后重试",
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

struct DirLock(PathBuf);
impl Drop for DirLock {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir(&self.0);
    }
}

fn acquire_lock(path: &Path) -> anyhow::Result<DirLock> {
    let real = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let lock = PathBuf::from(format!("{}.lock", real.display()));
    let deadline = std::time::Instant::now() + STALE;
    loop {
        match std::fs::create_dir(&lock) {
            Ok(()) => return Ok(DirLock(lock)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                // A lock older than the stale window belongs to a dead process.
                // 旧策略只按时间判断；无法确认所有者时不能抢锁。
                if std::time::Instant::now() > deadline {
                    anyhow::bail!("Lock file is already being held");
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(e) => return Err(e.into()),
        }
    }
}

fn parse_data(content: Option<&str>) -> anyhow::Result<Data> {
    match content {
        None => Ok(Data::new()),
        Some(c) if c.trim().is_empty() => Ok(Data::new()),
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
                let lock = PathBuf::from(format!("{}.lock", real.display()));
                // 写方以同目录原子替换发布，多个读者无需互斥。
                if lock.try_exists()? {
                    return Err(StorageError::Busy);
                }
                match std::fs::read_to_string(path) {
                    Ok(text) => text,
                    Err(e)
                        if e.kind() == std::io::ErrorKind::NotFound
                            && path.symlink_metadata().is_err() =>
                    {
                        return Ok(AuthSnapshot(Data::new()))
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
        let storage = self.clone();
        let provider = provider.to_owned();
        Ok(tokio::task::spawn_blocking(move || storage.try_read_raw(&provider)).await??)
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

fn write_private(path: &Path, content: &str) -> std::io::Result<()> {
    use std::io::Write;
    let target = match path.symlink_metadata() {
        Ok(_) => path.canonicalize()?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => path.to_owned(),
        Err(e) => return Err(e),
    };
    let mut tmp = tempfile::NamedTempFile::new_in(target.parent().unwrap_or(Path::new(".")))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        tmp.as_file()
            .set_permissions(std::fs::Permissions::from_mode(0o600))?;
    }
    tmp.write_all(content.as_bytes())?;
    tmp.as_file().sync_all()?;
    tmp.persist(target)?;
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
    #[test]
    fn malformed_auth_is_not_overwritten() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("auth.json");
        let s = AuthStorage::create(Some(p.clone()));
        for bad in ["[]", "null", "{"] {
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
                std::fs::metadata(&p).unwrap().permissions().mode() & 0o777,
                0o600
            );
        }
        assert_eq!(s.list().len(), 2);
        s.delete("anthropic").unwrap();
        assert!(!s.has("anthropic"));
        assert!(!p.with_extension("json.lock").exists());
    }
}
