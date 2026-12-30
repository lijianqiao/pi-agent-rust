//! Model registry: built-in catalog + `models.json` custom providers/overrides + credentials
//! (port of the parts of `core/model-registry.ts`, `model-config.ts` and `model-runtime.ts`
//! that the CLI needs).
//!
//! Credential order for a provider (first wins):
//! 1. a runtime key (`--api-key`)
//! 2. `auth.json` (api key, resolved like config values; or an OAuth access token)
//! 3. `models.json` provider `apiKey` (literal, `$ENV`, `!command`)
//! 4. the provider's environment variable (e.g. `ANTHROPIC_API_KEY`)

use crate::auth_storage::{AuthSnapshot, AuthStorage, Credential, StorageError};
use crate::config::get_models_path;
use crate::frontmatter::strip_bom;
use crate::resolve_config::{
    is_config_value_configured, resolve_config_value, resolve_config_value_or_throw,
    resolve_headers,
};
use pi_ai::Model;
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

/// One provider block of models.json.
#[derive(Debug, Clone, Default)]
pub struct ProviderConfig {
    pub name: Option<String>,
    pub base_url: Option<String>,
    pub api_key: Option<String>,
    pub api: Option<String>,
    pub headers: Option<HashMap<String, String>>,
    pub compat: Option<Value>,
    pub auth_header: bool,
    pub models: Vec<Value>,
    pub model_overrides: Map<String, Value>,
}

/// Strip `//` and `/* */` comments outside strings (models.json allows them).
pub fn strip_json_comments(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let cs: Vec<char> = s.chars().collect();
    let (mut i, mut in_str) = (0, false);
    while i < cs.len() {
        let c = cs[i];
        if in_str {
            out.push(c);
            if c == '\\' && i + 1 < cs.len() {
                out.push(cs[i + 1]);
                i += 2;
                continue;
            }
            if c == '"' {
                in_str = false;
            }
            i += 1;
        } else if c == '"' {
            in_str = true;
            out.push(c);
            i += 1;
        } else if c == '/' && cs.get(i + 1) == Some(&'/') {
            while i < cs.len() && cs[i] != '\n' {
                i += 1;
            }
        } else if c == '/' && cs.get(i + 1) == Some(&'*') {
            i += 2;
            while i + 1 < cs.len() && !(cs[i] == '*' && cs[i + 1] == '/') {
                i += 1;
            }
            i += 2;
        } else {
            out.push(c);
            i += 1;
        }
    }
    out
}

/// Load models.json. Missing file = empty config; parse problems are returned as an error message.
pub fn load_models_config(path: &Path) -> (Vec<(String, ProviderConfig)>, Option<String>) {
    let content = match std::fs::read_to_string(path) {
        Ok(c) => c,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return (vec![], None),
        Err(e) => {
            return (
                vec![],
                Some(format!(
                    "Failed to load models.json: {e}\n\nFile: {}",
                    path.display()
                )),
            )
        }
    };
    let v: Value = match serde_json::from_str(&strip_json_comments(strip_bom(&content))) {
        Ok(v) => v,
        Err(e) => {
            return (
                vec![],
                Some(format!(
                    "Failed to parse models.json: {e}\n\nFile: {}",
                    path.display()
                )),
            )
        }
    };
    let Some(providers) = v.get("providers").and_then(|p| p.as_object()) else {
        return (
            vec![],
            Some(format!(
                "Invalid models.json schema:\n  - providers: Expected object\n\nFile: {}",
                path.display()
            )),
        );
    };
    let mut out = vec![];
    let mut errors = vec![];
    for (id, p) in providers {
        let s = |k: &str| p.get(k).and_then(|x| x.as_str()).map(String::from);
        let models: Vec<Value> = p
            .get("models")
            .and_then(|m| m.as_array())
            .cloned()
            .unwrap_or_default();
        for (i, m) in models.iter().enumerate() {
            if m.get("id")
                .and_then(|x| x.as_str())
                .map(|s| s.is_empty())
                .unwrap_or(true)
            {
                errors.push(format!("  - providers.{id}.models.{i}.id: Expected string"));
            }
        }
        out.push((
            id.clone(),
            ProviderConfig {
                name: s("name"),
                base_url: s("baseUrl"),
                api_key: s("apiKey"),
                api: s("api"),
                headers: p
                    .get("headers")
                    .and_then(|h| serde_json::from_value(h.clone()).ok()),
                compat: p.get("compat").cloned(),
                auth_header: p
                    .get("authHeader")
                    .and_then(|b| b.as_bool())
                    .unwrap_or(false),
                models,
                model_overrides: p
                    .get("modelOverrides")
                    .and_then(|o| o.as_object())
                    .cloned()
                    .unwrap_or_default(),
            },
        ));
    }
    if !errors.is_empty() {
        return (
            vec![],
            Some(format!(
                "Invalid models.json schema:\n{}\n\nFile: {}",
                errors.join("\n"),
                path.display()
            )),
        );
    }
    (out, None)
}

fn merge_json(base: &mut Value, over: &Value) {
    if let (Some(b), Some(o)) = (base.as_object_mut(), over.as_object()) {
        for (k, v) in o {
            match b.get_mut(k) {
                Some(bv) if bv.is_object() && v.is_object() && k != "thinkingLevelMap" => {
                    merge_json(bv, v)
                }
                _ => {
                    b.insert(k.clone(), v.clone());
                }
            }
        }
    }
}

// 不输出 serde 的错误文本：类型错误可能携带完整配置值。只在失败路径上
// 用最小有效模型逐字段探测，保留字段路径以及其他配置正确的模型。
fn decode_model(
    value: &Value,
    provider: &str,
    id: &str,
    source: &str,
    errors: &mut Vec<String>,
) -> Option<Model> {
    if let Ok(model) = <Model as serde::Deserialize>::deserialize(value) {
        return Some(model);
    }
    let mut fields = Vec::new();
    if let Some(obj) = value.as_object() {
        for (key, field) in obj {
            let mut probe = serde_json::json!({"id":"","api":""});
            probe[key] = field.clone();
            if serde_json::from_value::<Model>(probe).is_err() {
                fields.push(format!("{source}.{key}"));
            }
        }
    }
    if fields.is_empty() {
        fields.push(source.to_owned());
    }
    errors.push(format!(
        "{provider}/{id}：模型配置字段无效：{}",
        fields.join("、")
    ));
    None
}

struct Inner {
    models: Vec<Model>,
    providers: HashMap<String, ProviderConfig>,
    runtime_keys: HashMap<String, String>,
    recommended_overrides: HashMap<String, Arc<dyn pi_ai::ProviderDefaultModel>>,
    error: Option<String>,
}

#[derive(Clone)]
pub struct ModelRegistry {
    inner: Arc<RwLock<Inner>>,
    auth: Arc<AuthStorage>,
    catalog_lock: Arc<std::sync::Mutex<()>>,
    models_path: Option<PathBuf>,
}

pub enum RequestAuth {
    Ok {
        api_key: Option<String>,
        headers: HashMap<String, String>,
        base_url: Option<String>,
    },
    Err(String),
}

impl ModelRegistry {
    pub fn new(auth: Arc<AuthStorage>, models_path: Option<PathBuf>) -> Self {
        let r = ModelRegistry {
            inner: Arc::new(RwLock::new(Inner {
                models: vec![],
                providers: HashMap::new(),
                runtime_keys: HashMap::new(),
                recommended_overrides: HashMap::new(),
                error: None,
            })),
            auth,
            catalog_lock: Default::default(),
            models_path,
        };
        r.refresh();
        r
    }

    /// Default: `~/.pi/agent/models.json`.
    pub fn create(auth: Arc<AuthStorage>) -> Self {
        Self::new(auth, Some(get_models_path()))
    }

    pub fn set_provider_default_override(&self, provider: Arc<dyn pi_ai::ProviderDefaultModel>) {
        let Ok(id) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            provider.provider_id().to_owned()
        })) else {
            return;
        };
        let _old = self
            .inner
            .write()
            .unwrap()
            .recommended_overrides
            .insert(id, provider);
    }

    pub fn clear_provider_default_override(&self, provider_id: &str) {
        let _old = self
            .inner
            .write()
            .unwrap()
            .recommended_overrides
            .remove(provider_id);
    }

    /// 不持锁调用扩展，避免回调重入造成死锁。
    pub fn recommended_default_model_id(&self, provider: &str) -> Option<String> {
        let source = self
            .inner
            .read()
            .unwrap()
            .recommended_overrides
            .get(provider)
            .cloned();
        source
            .as_deref()
            .and_then(pi_ai::provider_defaults::read_recommendation)
            .or_else(|| pi_ai::provider_defaults::recommended_default_model_id(provider))
    }

    pub fn auth_storage(&self) -> &Arc<AuthStorage> {
        &self.auth
    }

    /// Rebuild the model list from the built-in catalog and models.json.
    pub fn refresh(&self) {
        // 登录后台刷新和前台重载串行提交，避免旧配置覆盖新结果。独立于 OAuth 令牌锁。
        let _guard = self.catalog_lock.lock().unwrap_or_else(|e| e.into_inner());
        let (configs, error) = match &self.models_path {
            Some(p) => load_models_config(p),
            None => (vec![], None),
        };
        let mut errors: Vec<String> = error.into_iter().collect();
        let mut models: Vec<Model> = pi_ai::models::builtin_models().to_vec();
        // The scripted faux provider: available whenever a script is configured (tests, demos).
        if std::env::var("PI_FAUX_SCRIPT")
            .map(|s| !s.is_empty())
            .unwrap_or(false)
        {
            models.push(pi_ai::providers::faux::FauxProvider::model());
        }
        let mut providers = HashMap::new();
        for (pid, cfg) in configs {
            // Provider-level settings apply to its built-in models too.
            for m in models.iter_mut().filter(|m| m.provider == pid) {
                if let Some(b) = &cfg.base_url {
                    m.base_url = b.clone();
                }
                if let Some(a) = &cfg.api {
                    m.api = a.clone();
                }
                if let Some(c) = &cfg.compat {
                    match m.compat.as_mut() {
                        Some(existing) if existing.is_object() && c.is_object() => {
                            merge_json(existing, c)
                        }
                        _ => m.compat = Some(c.clone()),
                    }
                }
            }
            // Custom models replace built-ins with the same id.
            for def in &cfg.models {
                let mut v = serde_json::json!({
                    "provider": pid,
                    "api": cfg.api.clone().unwrap_or_else(|| "openai-completions".into()),
                    "baseUrl": cfg.base_url.clone().unwrap_or_default(),
                    "input": ["text"],
                    "contextWindow": 128000,
                    "maxTokens": 16384,
                });
                if let Some(c) = &cfg.compat {
                    v["compat"] = c.clone();
                }
                merge_json(&mut v, def);
                if v.get("name").is_none() {
                    v["name"] = v["id"].clone();
                }
                if v.get("type")
                    .and_then(|t| t.as_str())
                    .map(|t| t != "chat")
                    .unwrap_or(false)
                {
                    continue; // image/classifier models are not chat models
                }
                let id = def["id"].as_str().unwrap_or("?");
                if let Some(m) = decode_model(&v, &pid, id, "models", &mut errors) {
                    models.retain(|x| !(x.provider == m.provider && x.id == m.id));
                    models.push(m);
                }
            }
            for (mid, ov) in &cfg.model_overrides {
                if let Some(m) = models
                    .iter_mut()
                    .find(|m| m.provider == pid && &m.id == mid)
                {
                    if !ov.is_object() {
                        errors.push(format!("{pid}/{mid}：modelOverrides 必须是对象"));
                        continue;
                    }
                    let mut v = serde_json::to_value(&*m).unwrap();
                    merge_json(&mut v, ov);
                    if let Some(nm) = decode_model(&v, &pid, mid, "modelOverrides", &mut errors) {
                        *m = nm;
                    }
                }
            }
            providers.insert(pid, cfg);
        }
        let mut g = self.inner.write().unwrap();
        g.models = models;
        g.providers = providers;
        g.error = (!errors.is_empty()).then(|| errors.join("\n"));
    }

    pub fn error(&self) -> Option<String> {
        self.inner.read().unwrap().error.clone()
    }

    pub fn all(&self) -> Vec<Model> {
        self.inner.read().unwrap().models.clone()
    }

    pub fn find(&self, provider: &str, id: &str) -> Option<Model> {
        self.inner
            .read()
            .unwrap()
            .models
            .iter()
            .find(|m| m.provider == provider && m.id == id)
            .cloned()
    }

    pub fn provider_ids(&self) -> Vec<String> {
        let mut v: Vec<String> = self
            .inner
            .read()
            .unwrap()
            .models
            .iter()
            .map(|m| m.provider.clone())
            .collect();
        v.sort();
        v.dedup();
        v
    }

    pub fn provider_display_name(&self, provider: &str) -> String {
        self.inner
            .read()
            .unwrap()
            .providers
            .get(provider)
            .and_then(|p| p.name.clone())
            .unwrap_or_else(|| provider.to_string())
    }

    /// A key for this process only (`--api-key`).
    pub fn set_runtime_api_key(&self, provider: &str, key: &str) {
        self.inner
            .write()
            .unwrap()
            .runtime_keys
            .insert(provider.to_string(), key.to_string());
    }

    /// Whether some credential source is configured (without running commands).
    pub fn has_configured_auth(&self, provider: &str) -> bool {
        self.try_configured_auth(provider).unwrap_or(false)
    }

    pub(crate) fn try_configured_auth(&self, provider: &str) -> Result<bool, StorageError> {
        self.configured(provider, self.auth.snapshot().as_ref().map_err(|e| *e))
    }

    fn configured(
        &self,
        provider: &str,
        snapshot: Result<&AuthSnapshot, StorageError>,
    ) -> Result<bool, StorageError> {
        let g = self.inner.read().unwrap();
        if provider == "faux" || g.runtime_keys.contains_key(provider) {
            return Ok(true);
        }
        match snapshot?.credential(provider)? {
            Some(Credential::ApiKey { key: Some(k), env }) => {
                Ok(!k.is_empty() && is_config_value_configured(&k, env.as_ref()))
            }
            Some(Credential::ApiKey { key: None, .. }) => Err(StorageError::Invalid),
            Some(Credential::OAuth { .. }) => Ok(true),
            None => Ok(
                if let Some(k) = g.providers.get(provider).and_then(|p| p.api_key.as_ref()) {
                    is_config_value_configured(k, None)
                } else {
                    pi_ai::env_keys::get_env_api_key(provider).is_some()
                        || (provider == "anthropic"
                            && pi_ai::env_keys::anthropic_auth_token().is_some())
                },
            ),
        }
    }

    /// Models whose provider has credentials.
    pub fn available(&self) -> Vec<Model> {
        let mut configured = HashMap::new();
        let snapshot = self.auth.snapshot();
        self.all()
            .into_iter()
            .filter(|m| {
                *configured.entry(m.provider.clone()).or_insert_with(|| {
                    self.configured(&m.provider, snapshot.as_ref().map_err(|e| *e))
                        .unwrap_or(false)
                })
            })
            .collect()
    }

    pub async fn ensure_fresh(&self, provider: &str) -> Result<(), String> {
        if self
            .inner
            .read()
            .unwrap()
            .runtime_keys
            .contains_key(provider)
        {
            return Ok(());
        }
        if provider == "faux" {
            return Ok(());
        }
        crate::oauth::refresh_if_needed(&self.auth, provider)
            .await
            .map_err(|e| e.to_string())
    }

    pub fn is_using_oauth(&self, provider: &str) -> bool {
        matches!(self.auth.read_raw(provider), Some(Credential::OAuth { .. }))
    }

    /// The API key to send for `provider`, resolving the sources in order.
    pub fn api_key_for_provider(&self, provider: &str) -> Option<String> {
        self.resolve_api_key(provider, None).ok()?.0
    }

    fn resolve_api_key(
        &self,
        provider: &str,
        target: Option<&Model>,
    ) -> Result<(Option<String>, Option<Credential>), String> {
        let configured = {
            let g = self.inner.read().unwrap();
            if let Some(k) = g.runtime_keys.get(provider) {
                return Ok((Some(k.clone()), None));
            }
            g.providers.get(provider).and_then(|p| p.api_key.clone())
        };
        if provider == "faux" {
            return Ok((None, None));
        }
        let stored = self
            .auth
            .try_read_raw(provider)
            .map_err(|e| e.to_string())?;
        match &stored {
            Some(Credential::ApiKey { key: Some(k), env }) => {
                let key = resolve_config_value(k, env.as_ref())
                    .filter(|v| !v.is_empty())
                    .ok_or("无法解析已存储的 API 凭据")?;
                return Ok((Some(key), stored));
            }
            Some(Credential::ApiKey { key: None, .. }) => {
                return Err(StorageError::Invalid.to_string())
            }
            Some(Credential::OAuth { access, extra, .. }) => {
                // 校验实际使用的这份凭据，避免登录刷新期间再次读取到另一网关的令牌。
                if provider == "radius" {
                    let foreign = extra
                        .get("gateway")
                        .is_some_and(|v| v != crate::oauth::RADIUS);
                    if foreign
                        || target.is_some_and(|m| {
                            m.api != "pi-messages"
                                || !reqwest::Url::parse(&m.base_url).is_ok_and(|u| {
                                    u.origin().ascii_serialization() == crate::oauth::RADIUS
                                })
                        })
                    {
                        return Err("Radius 凭据与网关不匹配".into());
                    }
                }
                return Ok((Some(access.clone()), stored));
            }
            None => {}
        }
        if let Some(k) = configured {
            let key = resolve_config_value_or_throw(
                &k,
                &format!("API key for provider \"{provider}\""),
                None,
            )
            .map_err(|e| e.to_string())?;
            return Ok((Some(key), None));
        }
        Ok((pi_ai::env_keys::get_env_api_key(provider), None))
    }

    pub(crate) async fn request_auth_async(&self, model: &Model) -> RequestAuth {
        let registry = self.clone();
        let model = model.clone();
        tokio::task::spawn_blocking(move || registry.request_auth(&model))
            .await
            .unwrap_or_else(|_| RequestAuth::Err("凭据解析任务失败".into()))
    }

    /// Key and headers for one request.
    pub fn request_auth(&self, model: &Model) -> RequestAuth {
        let cfg = self
            .inner
            .read()
            .unwrap()
            .providers
            .get(&model.provider)
            .cloned();
        let (mut api_key, stored) = match self.resolve_api_key(&model.provider, Some(model)) {
            Ok(result) => result,
            Err(e) => return RequestAuth::Err(e),
        };
        let mut headers = resolve_headers(cfg.as_ref().and_then(|c| c.headers.as_ref()), None)
            .unwrap_or_default();
        if let Some(mh) = &model.headers {
            headers.extend(resolve_headers(Some(mh), None).unwrap_or_default());
        }
        if cfg.as_ref().map(|c| c.auth_header).unwrap_or(false) {
            match &api_key {
                Some(k) => {
                    headers.insert("Authorization".into(), format!("Bearer {k}"));
                }
                None => {
                    return RequestAuth::Err(format!("No API key found for \"{}\"", model.provider))
                }
            }
        }
        if model.provider == "anthropic"
            && api_key.is_none()
            && !headers
                .keys()
                .any(|k| k.eq_ignore_ascii_case("authorization"))
        {
            if let Some(token) = pi_ai::env_keys::anthropic_auth_token() {
                headers.insert("Authorization".into(), format!("Bearer {token}"));
            }
        }
        let base_url = if model.provider == "github-copilot"
            && matches!(stored, Some(Credential::OAuth { .. }))
        {
            api_key.as_deref().and_then(crate::oauth::copilot_url)
        } else if matches!(
            model.provider.as_str(),
            "cloudflare-workers-ai" | "cloudflare-ai-gateway"
        ) {
            let mut url = model.base_url.clone();
            let env = match &stored {
                Some(Credential::ApiKey { env, .. }) => env.as_ref(),
                _ => None,
            };
            for name in ["CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_GATEWAY_ID"] {
                let placeholder = format!("{{{name}}}");
                if !url.contains(&placeholder) {
                    continue;
                }
                let value = env
                    .and_then(|m| m.get(name).cloned())
                    .or_else(|| std::env::var(name).ok());
                let Some(value) = value.filter(|s| {
                    !s.is_empty()
                        && s.bytes()
                            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
                }) else {
                    return RequestAuth::Err(format!("缺少或无效的 {name}"));
                };
                url = url.replace(&placeholder, &value);
            }
            if model.provider == "cloudflare-ai-gateway" {
                if let Some(key) = api_key.take() {
                    headers.insert("cf-aig-authorization".into(), format!("Bearer {key}"));
                }
            }
            Some(url)
        } else {
            None
        };
        RequestAuth::Ok {
            api_key,
            headers,
            base_url,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn override_takes_precedence_and_falls_back_on_none_or_panic() {
        struct Source(Option<&'static str>);
        impl pi_ai::ProviderDefaultModel for Source {
            fn provider_id(&self) -> &str {
                "test-override"
            }
            fn default_model_id(&self) -> Option<String> {
                assert_ne!(self.0, Some("panic"));
                self.0.map(String::from)
            }
        }
        let r = ModelRegistry::new(Arc::new(AuthStorage::in_memory(Default::default())), None);
        pi_ai::provider_defaults::register_provider_default(Arc::new(Source(Some("base"))));
        for (id, expected) in [
            (Some(" ext "), "ext"),
            (None, "base"),
            (Some("panic"), "base"),
        ] {
            r.set_provider_default_override(Arc::new(Source(id)));
            assert_eq!(
                r.recommended_default_model_id("test-override").as_deref(),
                Some(expected)
            );
        }
        r.clear_provider_default_override("test-override");
        assert_eq!(
            r.recommended_default_model_id("test-override").as_deref(),
            Some("base")
        );
    }

    #[test]
    fn provider_compat_merges_without_wiping_builtin_flags() {
        let d = tempfile::tempdir().unwrap();
        let path = d.path().join("models.json");
        std::fs::write(
            &path,
            r#"{"providers":{"google":{"compat":{"supportsStrictMode":false}},"openai":{"compat":{"testFlag":true}}}}"#,
        )
        .unwrap();
        let registry = ModelRegistry::new(
            Arc::new(AuthStorage::in_memory(Default::default())),
            Some(path),
        );
        assert!(registry
            .all()
            .iter()
            .any(|m| m.provider == "openai" && m.compat_bool("testFlag") == Some(true)));
        let model = registry.find("google", "gemini-pro-latest").unwrap();
        assert_eq!(model.compat_str("thinkingConfig"), Some("level"));
        assert_eq!(model.compat_bool("requiresToolCallId"), Some(true));
        assert_eq!(model.compat_bool("supportsStrictMode"), Some(false));
    }

    #[test]
    fn cloudflare_credential_fields_are_bound_to_request() {
        let storage = Arc::new(AuthStorage::in_memory(Default::default()));
        let registry = ModelRegistry::new(storage.clone(), None);
        for provider in ["cloudflare-workers-ai", "cloudflare-ai-gateway"] {
            let model = registry
                .all()
                .into_iter()
                .find(|m| m.provider == provider)
                .unwrap();
            let set = |account: &str| {
                storage
                    .set(
                        provider,
                        Credential::ApiKey {
                            key: Some("dummy".into()),
                            env: Some(
                                [
                                    ("CLOUDFLARE_ACCOUNT_ID".into(), account.into()),
                                    ("CLOUDFLARE_GATEWAY_ID".into(), "gateway".into()),
                                ]
                                .into(),
                            ),
                        },
                    )
                    .unwrap()
            };
            set("account");
            let RequestAuth::Ok {
                api_key,
                headers,
                base_url: Some(url),
            } = registry.request_auth(&model)
            else {
                panic!()
            };
            assert!(url.contains("/account/") && !url.contains('{'));
            if provider.ends_with("gateway") {
                assert!(
                    api_key.is_none()
                        && headers.contains_key("cf-aig-authorization")
                        && url.contains("/gateway/")
                );
            }
            set("../wrong");
            assert!(matches!(registry.request_auth(&model), RequestAuth::Err(_)));
        }
    }

    #[test]
    fn damaged_credentials_do_not_fall_back_to_config() {
        let d = tempfile::tempdir().unwrap();
        let path = d.path().join("auth.json");
        let models = d.path().join("models.json");
        std::fs::write(&models,r#"{"providers":{"local":{"baseUrl":"http://localhost","api":"openai-completions","apiKey":"dummy","models":[{"id":"example"}]}}}"#).unwrap();
        let r = ModelRegistry::new(
            Arc::new(AuthStorage::create(Some(path.clone()))),
            Some(models),
        );
        let m = r.find("local", "example").unwrap();
        assert!(matches!(r.request_auth(&m), RequestAuth::Ok { .. }));
        let lock = d.path().join("auth.json.lock");
        std::fs::create_dir(&lock).unwrap();
        assert!(matches!(r.request_auth(&m), RequestAuth::Err(_)));
        assert_eq!(r.try_configured_auth("local"), Err(StorageError::Busy));
        std::fs::remove_dir(lock).unwrap();
        for bytes in ["{", r#"{"local":{"type":"bad"}}"#] {
            std::fs::write(&path, bytes).unwrap();
            assert!(matches!(r.request_auth(&m), RequestAuth::Err(_)));
            assert!(!r.available().iter().any(|m| m.provider == "local"));
            assert_eq!(std::fs::read_to_string(&path).unwrap(), bytes);
        }
    }

    #[test]
    fn batch_32_registry_reports_field_paths_not_values() {
        let d = tempfile::tempdir().unwrap();
        let path = d.path().join("models.json");
        std::fs::write(&path,serde_json::json!({"providers":{"local":{
            "models":[{"id":"ok","contextWindow":4096},{"id":"bad","contextWindow":"secret-marker"},{"id":"ok","maxTokens":"secret-marker"}],
            "modelOverrides":{"ok":{"reasoning":"secret-marker"}}
        }}}).to_string()).unwrap();
        let r = ModelRegistry::new(
            Arc::new(AuthStorage::in_memory(Default::default())),
            Some(path),
        );
        let e = r.error().expect("未报告字段错误");
        for piece in [
            "local/bad",
            "contextWindow",
            "local/ok",
            "maxTokens",
            "modelOverrides",
            "reasoning",
        ] {
            assert!(e.contains(piece), "{piece}");
        }
        assert!(!e.contains("secret-marker"));
        assert!(r.find("local", "bad").is_none());
        assert_eq!(r.find("local", "ok").unwrap().context_window, 4096);
    }

    #[test]
    fn models_json_custom_provider_and_auth_order() {
        let d = tempfile::tempdir().unwrap();
        let mp = d.path().join("models.json");
        std::fs::write(
            &mp,
            r#"{
  // local llama
  "providers": {
    "local": {"baseUrl": "http://localhost:8080/v1", "apiKey": "$PI_TEST_LOCAL_KEY_X", "api": "openai-completions",
      "models": [{"id": "llama-3", "contextWindow": 8192}]},
    "anthropic": {"modelOverrides": {}}
  }
}"#,
        )
        .unwrap();
        let auth = Arc::new(AuthStorage::in_memory(Default::default()));
        let r = ModelRegistry::new(auth.clone(), Some(mp));
        assert!(r.error().is_none());
        let m = r.find("local", "llama-3").unwrap();
        assert_eq!(m.context_window, 8192);
        assert_eq!(m.name, "llama-3");
        assert_eq!(m.base_url, "http://localhost:8080/v1");
        assert!(!r.has_configured_auth("local"));
        match r.request_auth(&m) {
            RequestAuth::Err(e) => assert_eq!(e, "Failed to resolve API key for provider \"local\" from environment variable: PI_TEST_LOCAL_KEY_X"),
            _ => panic!(),
        }
        auth.set("local", Credential::api_key("stored")).unwrap();
        assert_eq!(r.api_key_for_provider("local").as_deref(), Some("stored"));
        r.set_runtime_api_key("local", "runtime");
        assert_eq!(r.api_key_for_provider("local").as_deref(), Some("runtime"));
        assert!(r.available().iter().any(|m| m.id == "llama-3"));
    }

    #[test]
    fn comments_stripped_outside_strings() {
        assert_eq!(
            strip_json_comments("{\"a\": \"//x\" /* c */} // t"),
            "{\"a\": \"//x\" } "
        );
    }
}
