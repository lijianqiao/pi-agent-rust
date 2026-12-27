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
use std::sync::Mutex;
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

pub struct AuthStorage {
    backend: Backend,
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
            backend: Backend::File(auth_path.unwrap_or_else(get_auth_path)),
        }
    }

    pub fn in_memory(data: HashMap<String, Credential>) -> Self {
        let json = serde_json::to_string_pretty(&data).unwrap_or_else(|_| "{}".into());
        AuthStorage {
            backend: Backend::Memory(Mutex::new(json)),
        }
    }

    /// Read-modify-write under the lock. `f` returns `(result, Some(new_content))` to write.
    fn with_lock<T>(
        &self,
        f: impl FnOnce(Option<&str>) -> anyhow::Result<(T, Option<String>)>,
    ) -> anyhow::Result<T> {
        match &self.backend {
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
                        std::fs::create_dir_all(dir)?;
                        #[cfg(unix)]
                        {
                            use std::os::unix::fs::PermissionsExt;
                            let _ = std::fs::set_permissions(
                                dir,
                                std::fs::Permissions::from_mode(0o700),
                            );
                        }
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

    fn data(&self) -> Data {
        self.with_lock(|c| Ok((parse_data(c)?, None)))
            .unwrap_or_default()
    }

    /// The stored credential, with an api-key `key` resolved (`!cmd`, `$VAR`).
    pub fn read(&self, provider: &str) -> Option<Credential> {
        let cred: Credential = serde_json::from_value(self.data().get(provider)?.clone()).ok()?;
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
        serde_json::from_value(self.data().get(provider)?.clone()).ok()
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
