//! Subscription credentials. Client IDs and endpoints follow pi-ai 1.10.0.
use crate::auth_storage::{AuthStorage, Credential};
use anyhow::{bail, ensure, Context, Result};
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
use reqwest::{Client, Url};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpListener;
use tokio::time::{sleep, timeout};

pub const PROVIDERS: &str = "radius, anthropic, openai-codex, github-copilot";
pub(crate) const RADIUS: &str = "https://radius.pi.dev";
const RADIUS_TOKEN: &str = "https://radius.pi.dev/v1/oauth/token";
const RADIUS_ID: &str = "pi-gateway";
const DEVICE_GRANT: &str = "urn:ietf:params:oauth:grant-type:device_code";
const GITHUB_ID: &str = "Iv1.b507a08c87ecfe98";
const COPILOT_TOKEN: &str = "https://api.github.com/copilot_internal/v2/token";

struct BrowserFlow {
    client_id: &'static str,
    authorize: &'static str,
    token: &'static str,
    redirect: &'static str,
    scope: &'static str,
}

fn flow(provider: &str) -> Result<BrowserFlow> {
    Ok(match provider {
        "anthropic" => BrowserFlow {
            client_id: "9d1c250a-e61b-44d9-88ed-5944d1962f5e",
            authorize: "https://claude.ai/oauth/authorize",
            token: "https://platform.claude.com/v1/oauth/token",
            redirect: "http://localhost:53692/callback",
            scope: "org:create_api_key user:profile user:inference user:sessions:claude_code user:mcp_servers user:file_upload",
        },
        "openai-codex" => BrowserFlow {
            client_id: "app_EMoamEEZ73f0CkXaXp7hrann",
            authorize: "https://auth.openai.com/oauth/authorize",
            token: "https://auth.openai.com/oauth/token",
            redirect: "http://localhost:1455/auth/callback",
            scope: "openid profile email offline_access",
        },
        _ => bail!("Supported OAuth providers: {PROVIDERS}"),
    })
}

fn client() -> Result<Client> {
    let builder = Client::builder();
    #[cfg(test)]
    let builder = builder.no_proxy();
    Ok(builder
        .user_agent("GitHubCopilotChat/0.35.0")
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(30))
        .build()?)
}

fn field<'a>(data: &'a Value, key: &str) -> Result<&'a str> {
    data[key]
        .as_str()
        .filter(|s| !s.is_empty())
        .with_context(|| format!("Missing OAuth {key}"))
}

async fn request(req: reqwest::RequestBuilder) -> Result<Value> {
    let response = req.header("Accept", "application/json").send().await?;
    ensure!(
        response.status().is_success(),
        "OAuth endpoint returned {}",
        response.status()
    );
    Ok(response.json().await?)
}

async fn exchange(provider: &str, endpoint: &str, params: Value) -> Result<Credential> {
    let req = client()?
        .post(endpoint)
        .header("User-Agent", pi_ai::provider::user_agent(endpoint));
    let data = request(if provider == "anthropic" {
        req.json(&params)
    } else {
        req.form(&params)
    })
    .await?;
    token_credential(provider, &data, &params)
}

fn token_credential(provider: &str, data: &Value, params: &Value) -> Result<Credential> {
    let access = field(data, "access_token")?.to_string();
    let refresh = field(data, "refresh_token")
        .or_else(|_| field(params, "refresh_token"))?
        .to_string();
    let ttl = data["expires_in"]
        .as_i64()
        .filter(|n| *n > 0)
        .context("Invalid OAuth lifetime")?;
    let expires = chrono::Utc::now()
        .timestamp_millis()
        .saturating_add(ttl.saturating_mul(1000));
    let mut extra = Map::new();
    if provider == "radius" {
        extra.insert("gateway".into(), json!(RADIUS));
        if let Some(scope) = data["scope"].as_str() {
            extra.insert("scope".into(), json!(scope));
        }
    }
    if provider == "openai-codex" {
        let account = pi_ai::providers::openai_codex_responses::extract_account_id(&access)
            .map_err(anyhow::Error::msg)?;
        extra.insert("accountId".into(), json!(account));
    }
    Ok(Credential::OAuth {
        access,
        refresh,
        expires,
        extra,
    })
}

async fn callback(listener: TcpListener, path: &str, state: &str) -> Result<String> {
    loop {
        let (mut socket, _) = listener.accept().await?;
        let mut line = String::new();
        let mut reader = BufReader::new((&mut socket).take(8192));
        let Ok(Ok(_)) = timeout(Duration::from_secs(3), reader.read_line(&mut line)).await else {
            continue;
        };
        let code = line
            .strip_prefix("GET ")
            .and_then(|s| s.split_whitespace().next())
            .and_then(|target| Url::parse(&format!("http://localhost{target}")).ok())
            .filter(|url| {
                url.path() == path && url.query_pairs().any(|(k, v)| k == "state" && v == state)
            })
            .and_then(|url| {
                url.query_pairs()
                    .find(|(k, v)| k == "code" && !v.is_empty())
                    .map(|(_, v)| v.into_owned())
            });
        let response = if code.is_some() {
            "200 OK\r\n\r\nAuthorization received. Return to pi."
        } else {
            "400 Bad Request\r\n\r\nInvalid OAuth callback."
        };
        let _ = socket
            .write_all(format!("HTTP/1.1 {response}").as_bytes())
            .await;
        if let Some(code) = code {
            return Ok(code);
        }
    }
}

async fn browser(provider: &str, notify: impl Fn(AuthEvent)) -> Result<Credential> {
    let f = flow(provider)?;
    let redirect = Url::parse(f.redirect)?;
    let listener = TcpListener::bind((
        "127.0.0.1",
        redirect.port().context("Missing callback port")?,
    ))
    .await?;
    let verifier = format!(
        "{}{}",
        uuid::Uuid::new_v4().simple(),
        uuid::Uuid::new_v4().simple()
    );
    let challenge = URL_SAFE_NO_PAD.encode(Sha256::digest(verifier.as_bytes()));
    let state = uuid::Uuid::new_v4().simple().to_string();
    let mut url = Url::parse(f.authorize)?;
    url.query_pairs_mut().extend_pairs([
        ("response_type", "code"),
        ("client_id", f.client_id),
        ("redirect_uri", f.redirect),
        ("scope", f.scope),
        ("state", &state),
        ("code_challenge", &challenge),
        ("code_challenge_method", "S256"),
    ]);
    if provider == "openai-codex" {
        url.query_pairs_mut().extend_pairs([
            ("codex_cli_simplified_flow", "true"),
            ("id_token_add_organizations", "true"),
            ("originator", "pi"),
        ]);
    } else {
        url.query_pairs_mut().append_pair("code", "true");
    }
    notify(AuthEvent::AuthUrl { url: url.into() });
    let code = callback(listener, redirect.path(), &state).await?;
    let mut params = json!({"grant_type":"authorization_code", "client_id":f.client_id, "redirect_uri":f.redirect, "code":code, "code_verifier":verifier});
    if provider == "anthropic" {
        params["state"] = json!(state);
    }
    exchange(provider, f.token, params).await
}

/// Copilot access tokens carry the API endpoint for the account tier.
pub fn copilot_url(token: &str) -> Option<String> {
    let host = token
        .split(';')
        .find_map(|p| p.strip_prefix("proxy-ep=proxy."))?;
    if host.ends_with(".githubcopilot.com")
        && host
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.'))
    {
        Some(format!("https://api.{host}"))
    } else {
        None
    }
}

async fn copilot(refresh: &str) -> Result<Credential> {
    let data = request(
        client()?
            .get(COPILOT_TOKEN)
            .bearer_auth(refresh)
            .header("Editor-Version", "vscode/1.107.0")
            .header("Editor-Plugin-Version", "copilot-chat/0.35.0")
            .header("Copilot-Integration-Id", "vscode-chat"),
    )
    .await?;
    Ok(Credential::OAuth {
        refresh: refresh.into(),
        access: field(&data, "token")?.into(),
        expires: data["expires_at"]
            .as_i64()
            .context("Missing Copilot expiry")?
            .saturating_mul(1000),
        extra: Map::new(),
    })
}

#[derive(serde::Serialize)]
#[serde(
    tag = "type",
    rename_all = "snake_case",
    rename_all_fields = "camelCase"
)]
pub enum AuthEvent {
    AuthUrl { url: String },
    DeviceCode(DeviceCode),
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DeviceCode {
    pub user_code: String,
    pub verification_uri: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verification_uri_complete: Option<String>,
    pub interval_seconds: u64,
    pub expires_in_seconds: u64,
}

impl std::fmt::Display for AuthEvent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::AuthUrl { url } => write!(f, "请打开以下链接登录：\n{url}"),
            Self::DeviceCode(DeviceCode {
                user_code,
                verification_uri,
                verification_uri_complete,
                ..
            }) => {
                if let Some(url) = verification_uri_complete {
                    writeln!(f, "打开预填链接登录：{url}")?;
                    write!(f, "也可在 {verification_uri} 输入验证码 {user_code}")
                } else {
                    write!(f, "请在 {verification_uri} 输入验证码 {user_code}")
                }
            }
        }
    }
}

fn trusted_http_url(value: &Value) -> Option<Url> {
    let url = Url::parse(value.as_str()?).ok()?;
    (matches!(url.scheme(), "http" | "https")
        && url.has_host()
        && url.username().is_empty()
        && url.password().is_none())
    .then_some(url)
}

fn device_event(data: &Value, radius: bool) -> Result<DeviceCode> {
    let user_code = field(data, "user_code")?;
    ensure!(!user_code.chars().any(char::is_control), "设备验证码无效");
    let uri = if radius {
        trusted_http_url(&data["verification_uri"]).context("设备验证地址不可信")?
    } else {
        Url::parse("https://github.com/login/device")?
    };
    let complete =
        trusted_http_url(&data["verification_uri_complete"]).filter(|u| u.origin() == uri.origin());
    let expires = data["expires_in"]
        .as_u64()
        .unwrap_or(if radius { 0 } else { 900 });
    ensure!(expires > 0, "设备验证码有效期无效");
    Ok(DeviceCode {
        user_code: user_code.into(),
        verification_uri: uri.into(),
        verification_uri_complete: complete.map(Into::into),
        interval_seconds: data["interval"].as_u64().unwrap_or(5).clamp(1, 900),
        expires_in_seconds: expires,
    })
}

async fn device(
    endpoint: &str,
    token_endpoint: &str,
    id: &str,
    notify: impl Fn(AuthEvent),
) -> Result<Credential> {
    let http = client()?;
    let radius = id == RADIUS_ID;
    let scope = if radius {
        "gateway offline_access"
    } else {
        "read:user"
    };
    let post = |url: &str| {
        let req = http.post(url);
        if radius {
            req.header("User-Agent", pi_ai::provider::user_agent(url))
        } else {
            req
        }
    };
    let data = request(post(endpoint).form(&[("client_id", id), ("scope", scope)])).await?;
    let code = field(&data, "device_code")?;
    let event = device_event(&data, radius)?;
    let mut interval = event.interval_seconds;
    let expires_in = Duration::from_secs(event.expires_in_seconds.min(900));
    notify(AuthEvent::DeviceCode(event));
    timeout(expires_in, async {
        loop {
            sleep(Duration::from_secs(interval)).await;
            let resp = post(token_endpoint)
                .header("Accept", "application/json")
                .form(&[
                    ("client_id", id),
                    ("device_code", code),
                    ("grant_type", DEVICE_GRANT),
                ])
                .send()
                .await?;
            let status = resp.status();
            ensure!(
                status.is_success() || status.as_u16() == 400,
                "设备授权请求失败（{status}）"
            );
            let token: Value = resp.json().await?;
            match token["error"].as_str() {
                Some("authorization_pending") => continue,
                Some("slow_down") => interval = interval.saturating_add(5),
                None if status.is_success() && radius => {
                    return token_credential("radius", &token, &Value::Null)
                }
                None if status.is_success() => {
                    return copilot(field(&token, "access_token")?).await
                }
                _ => bail!("设备授权失败或验证码已过期"),
            }
        }
    })
    .await
    .context("设备验证码已过期")?
}

pub async fn login(
    storage: &AuthStorage,
    provider: &str,
    notify: impl Fn(AuthEvent),
) -> Result<()> {
    let cred = timeout(Duration::from_secs(900), async {
        match provider {
            "radius" => {
                device(
                    "https://radius.pi.dev/v1/oauth/device",
                    RADIUS_TOKEN,
                    RADIUS_ID,
                    notify,
                )
                .await
            }
            "github-copilot" => {
                device(
                    "https://github.com/login/device/code",
                    "https://github.com/login/oauth/access_token",
                    GITHUB_ID,
                    notify,
                )
                .await
            }
            _ => browser(provider, notify).await,
        }
    })
    .await
    .context("OAuth login timed out")??;
    let storage = storage.clone();
    let provider = provider.to_owned();
    tokio::task::spawn_blocking(move || storage.set(&provider, cred)).await?
}

pub async fn refresh_if_needed(storage: &AuthStorage, provider: &str) -> Result<()> {
    refresh_with(storage,provider,|token| async move {
        let refresh = token.as_str();
        if provider == "github-copilot" {
            copilot(refresh).await
        } else if provider == "radius" {
            exchange(provider,RADIUS_TOKEN,json!({"grant_type":"refresh_token","client_id":RADIUS_ID,"refresh_token":refresh})).await
        } else {
            let f = flow(provider)?;
            exchange(provider,f.token,json!({"grant_type":"refresh_token","client_id":f.client_id,"refresh_token":refresh})).await
        }
    }).await
}

async fn refresh_with<F: std::future::Future<Output = Result<Credential>>>(
    storage: &AuthStorage,
    provider: &str,
    fetch: impl FnOnce(String) -> F,
) -> Result<()> {
    let Some(old) = storage.read_async(provider).await? else {
        return Ok(());
    };
    let _guard;
    let old = if matches!(&old,Credential::OAuth{expires,..} if *expires <= chrono::Utc::now().timestamp_millis()+60_000)
    {
        _guard = storage.refresh_guard(provider).await?;
        let Some(current) = storage.read_async(provider).await? else {
            anyhow::bail!("刷新期间凭据已注销")
        };
        current
    } else {
        old
    };
    let Credential::OAuth {
        refresh,
        expires,
        extra,
        ..
    } = &old
    else {
        return Ok(());
    };
    if provider == "radius" {
        ensure!(
            extra.get("gateway").is_none_or(|v| v == RADIUS),
            "Radius 凭据与网关不匹配"
        );
    }
    if *expires > chrono::Utc::now().timestamp_millis() + 60_000 {
        return Ok(());
    }
    let mut next = tokio::time::timeout(std::time::Duration::from_secs(25), fetch(refresh.clone()))
        .await
        .context("OAuth 刷新超时")??;
    if let (Credential::OAuth { extra, .. }, Credential::OAuth { extra: new, .. }) =
        (&old, &mut next)
    {
        for (k, v) in extra {
            new.entry(k).or_insert_with(|| v.clone());
        }
    }
    let storage = storage.clone();
    let provider = provider.to_owned();
    let written = tokio::task::spawn_blocking(move || {
        storage.modify(&provider, |current| {
            (current.as_ref() == Some(&old)).then_some(next)
        })
    })
    .await??;
    ensure!(written.is_some(), "刷新期间凭据已注销");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn independent_clients_share_one_refresh() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let d = tempfile::tempdir().unwrap();
        let open = || AuthStorage::create(Some(d.path().join("auth.json")));
        let (a, b) = (open(), open());
        let credential = |expires| Credential::OAuth {
            refresh: "dummy".into(),
            access: "dummy".into(),
            expires,
            extra: Default::default(),
        };
        a.set("test", credential(0)).unwrap();
        let count = AtomicUsize::new(0);
        let fetch = |_: String| async {
            count.fetch_add(1, Ordering::SeqCst);
            tokio::time::sleep(std::time::Duration::from_millis(75)).await;
            Ok(credential(i64::MAX))
        };
        let (x, y) = tokio::join!(
            refresh_with(&a, "test", fetch),
            refresh_with(&b, "test", fetch)
        );
        x.unwrap();
        y.unwrap();
        assert_eq!(count.load(Ordering::SeqCst), 1);
        assert_eq!(a.read_raw("test"), Some(credential(i64::MAX)));
        a.set("test", credential(0)).unwrap();
        assert!(refresh_with(&a, "test", |_| async {
            b.delete("test")?;
            Ok(credential(i64::MAX))
        })
        .await
        .is_err());
        assert!(a.read_raw("test").is_none());
    }

    #[tokio::test]
    async fn s01_refresh_tolerates_transient_auth_write_lock() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let d = tempfile::tempdir().unwrap();
        let path = d.path().join("auth.json");
        let storage = AuthStorage::create(Some(path.clone()));
        let credential = |expires| Credential::OAuth {
            refresh: "dummy".into(),
            access: "dummy".into(),
            expires,
            extra: Default::default(),
        };
        storage.set("test", credential(0)).unwrap();

        // 在并发写者持有 auth.json.lock 更新其他提供商的短暂窗口内启动 refresh_with
        let lock_dir = path.canonicalize().unwrap().with_extension("json.lock");
        std::fs::create_dir(&lock_dir).unwrap();
        let lock_holder = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(60));
            let _ = std::fs::remove_dir(&lock_dir);
        });
        let count = AtomicUsize::new(0);
        refresh_with(&storage, "test", |_| async {
            count.fetch_add(1, Ordering::SeqCst);
            Ok(credential(i64::MAX))
        })
        .await
        .unwrap();
        lock_holder.join().unwrap();
        assert_eq!(count.load(Ordering::SeqCst), 1);
        assert_eq!(storage.read_raw("test"), Some(credential(i64::MAX)));
    }

    #[test]
    fn invalid_prefilled_link_is_omitted_without_losing_manual_login() {
        let mut data = json!({"user_code":"ABCD", "verification_uri":"https://example.org/pair", "expires_in":60});
        for url in [
            "",
            "bad",
            "javascript:alert(0)",
            "file:///x",
            "https://example.org.fake/pair",
            "https://user@example.org/pair",
        ] {
            data["verification_uri_complete"] = json!(url);
            let event = AuthEvent::DeviceCode(device_event(&data, true).unwrap());
            let fields = serde_json::to_value(&event).unwrap();
            assert!(fields.get("verificationUriComplete").is_none());
            assert_eq!(fields["verificationUri"], "https://example.org/pair");
            assert!(event.to_string().contains("ABCD"));
        }
        data["verification_uri"] = json!("file:///x");
        assert!(device_event(&data, true).is_err());
        let github = device_event(&data, false).unwrap();
        assert_eq!(github.verification_uri, "https://github.com/login/device");
    }

    #[tokio::test]
    async fn radius_device_login_reports_safe_link_and_polls_until_authorized() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            for (path, status, data) in [
                (
                    "/device",
                    "200 OK",
                    json!({"user_code":"ABCD", "device_code":"internal", "expires_in":60,
                  "interval":1, "verification_uri":"https://example.org/pair", "verification_uri_complete":"https://example.org/pair?code=ABCD"}),
                ),
                (
                    "/token",
                    "400 Bad Request",
                    json!({"error":"authorization_pending"}),
                ),
                (
                    "/token",
                    "200 OK",
                    json!({"access_token":"test", "refresh_token":"test", "expires_in":600}),
                ),
            ] {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut reader = BufReader::new(&mut socket);
                let mut line = String::new();
                reader.read_line(&mut line).await.unwrap();
                assert!(line.starts_with(&format!("POST {path} ")));
                let mut len = 0;
                loop {
                    line.clear();
                    assert!(reader.read_line(&mut line).await.unwrap() > 0);
                    if line == "\r\n" {
                        break;
                    }
                    if let Some(s) = line.to_lowercase().strip_prefix("content-length:") {
                        len = s.trim().parse().unwrap();
                    }
                }
                let mut body = vec![0; len];
                reader.read_exact(&mut body).await.unwrap();
                assert!(String::from_utf8_lossy(&body).contains("client_id=pi-gateway"));
                socket.write_all(format!("HTTP/1.1 {status}\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{data}", data.to_string().len()).as_bytes()).await.unwrap();
            }
        });
        let credential = device(
            &format!("{base}/device"),
            &format!("{base}/token"),
            RADIUS_ID,
            |event| {
                let fields = serde_json::to_value(event).unwrap();
                assert_eq!(fields["type"], "device_code");
                assert_eq!(
                    fields["verificationUriComplete"],
                    "https://example.org/pair?code=ABCD"
                );
                assert_eq!(fields["userCode"], "ABCD");
                assert_eq!(fields["intervalSeconds"], 1);
                assert!(!fields.to_string().contains("internal"));
            },
        )
        .await
        .unwrap();
        server.await.unwrap();
        let storage = std::sync::Arc::new(AuthStorage::in_memory(Default::default()));
        storage.set("radius", credential).unwrap();
        let registry = crate::model_registry::ModelRegistry::new(storage, None);
        let mut model = pi_ai::Model::new("test", "pi-messages", "radius", RADIUS);
        assert!(matches!(
            registry.request_auth(&model),
            crate::model_registry::RequestAuth::Ok {
                api_key: Some(_),
                ..
            }
        ));
        model.base_url = "https://other.example".into();
        assert!(matches!(
            registry.request_auth(&model),
            crate::model_registry::RequestAuth::Err(_)
        ));
    }

    #[tokio::test]
    async fn radius_rejects_foreign_gateway_before_refresh_or_use() {
        let storage = std::sync::Arc::new(AuthStorage::in_memory(Default::default()));
        storage
            .set(
                "radius",
                Credential::OAuth {
                    access: "test".into(),
                    refresh: "test".into(),
                    expires: 0,
                    extra: Map::from_iter([("gateway".into(), json!("https://other.example"))]),
                },
            )
            .unwrap();
        assert!(refresh_if_needed(&storage, "radius").await.is_err());
        let registry = crate::model_registry::ModelRegistry::new(storage, None);
        assert!(registry.api_key_for_provider("radius").is_none());
    }

    #[tokio::test]
    async fn valid_credentials_do_not_trigger_a_refresh() {
        let storage = AuthStorage::in_memory(Default::default());
        let cred = Credential::OAuth {
            refresh: "test".into(),
            access: "test".into(),
            expires: i64::MAX,
            extra: Map::new(),
        };
        storage.set("offline-test", cred.clone()).unwrap();
        refresh_if_needed(&storage, "offline-test").await.unwrap();
        assert!(storage.read_raw("offline-test") == Some(cred));
    }

    #[test]
    fn copilot_endpoint_is_restricted_to_the_service() {
        assert_eq!(
            copilot_url("v=1;proxy-ep=proxy.business.githubcopilot.com;").as_deref(),
            Some("https://api.business.githubcopilot.com")
        );
        assert!(copilot_url("proxy-ep=proxy.other.example").is_none());
        assert!(copilot_url("proxy-ep=proxy.other.example/path.githubcopilot.com").is_none());
    }

    #[tokio::test]
    async fn callback_rejects_foreign_state_then_accepts_valid_code() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!(
            "http://{}/callback?code=abc&state=",
            listener.local_addr().unwrap()
        );
        let task = tokio::spawn(callback(listener, "/callback", "expected"));
        let http = Client::builder().no_proxy().build().unwrap();
        for (state, status) in [("wrong", 400), ("expected", 200)] {
            assert_eq!(
                http.get(format!("{url}{state}"))
                    .send()
                    .await
                    .unwrap()
                    .status(),
                status
            );
        }
        assert_eq!(task.await.unwrap().unwrap(), "abc");
    }

    #[tokio::test]
    async fn token_exchange_preserves_non_rotated_refresh_token() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move {
            let (mut s, _) = listener.accept().await.unwrap();
            let mut buf = [0; 4096];
            let _ = s.read(&mut buf).await.unwrap();
            s.write_all(b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n{\"access_token\":\"new\",\"expires_in\":3600}")
                .await
                .unwrap();
        });
        let cred = exchange("anthropic", &url, json!({"refresh_token":"old"}))
            .await
            .unwrap();
        assert!(
            matches!(cred, Credential::OAuth {access,refresh,..} if access=="new" && refresh=="old")
        );
    }
}
