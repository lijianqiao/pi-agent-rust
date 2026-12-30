//! Google Application Default Credentials (ADC) for Vertex AI.
//!
//! The original uses `google-auth-library`. This is the subset pi needs:
//!
//! 1. `GOOGLE_APPLICATION_CREDENTIALS`, else `~/.config/gcloud/application_default_credentials.json`
//!    (`%APPDATA%\gcloud\...` on Windows), holding either
//!    - `authorized_user` (from `gcloud auth application-default login`): refresh-token grant, or
//!    - `service_account`: an RS256-signed JWT exchanged for an access token.
//! 2. Otherwise the GCE/Cloud Run metadata server.
//!
//! Tokens are cached per credentials source until shortly before they expire.

use base64::engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD};
use base64::Engine;
use once_cell::sync::Lazy;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::provider::{http_client, ABORTED};
use crate::CancellationToken;
use std::io::Read;

const SCOPE: &str = "https://www.googleapis.com/auth/cloud-platform";
const DEFAULT_TOKEN_URI: &str = "https://oauth2.googleapis.com/token";
const DEFAULT_METADATA_HOST: &str = "metadata.google.internal";
/// Refresh this long before the token's stated expiry.
const EXPIRY_MARGIN: Duration = Duration::from_secs(60);

#[derive(Clone)]
struct CachedToken {
    token: String,
    expires_at: SystemTime,
}

static CACHE: Lazy<Mutex<HashMap<String, CachedToken>>> = Lazy::new(|| Mutex::new(HashMap::new()));

fn env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.trim().is_empty())
}

/// Where ADC looks for a credentials file, if one exists.
pub fn credentials_path() -> Option<PathBuf> {
    if let Some(p) = env("GOOGLE_APPLICATION_CREDENTIALS") {
        return Some(match p.strip_prefix("~/") {
            Some(rest) => std::env::home_dir()?.join(rest),
            None => PathBuf::from(p),
        });
    }
    let base = if cfg!(windows) {
        PathBuf::from(env("APPDATA")?)
    } else {
        std::env::home_dir()?.join(".config")
    };
    let p = base
        .join("gcloud")
        .join("application_default_credentials.json");
    p.exists().then_some(p)
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Return a cached or fresh OAuth access token for the cloud-platform scope.
pub async fn access_token() -> Result<String, String> {
    access_token_with(&CancellationToken::new(), None).await
}

pub(super) async fn access_token_with(
    cancel: &CancellationToken,
    timeout: Option<Duration>,
) -> Result<String, String> {
    // 限期覆盖定位凭据、读盘、令牌交换和读响应，不在各阶段重新计时。
    let deadline = timeout.unwrap_or(Duration::from_secs(120));
    tokio::select! {
        biased;
        _ = cancel.cancelled() => Err(ABORTED.into()),
        result = tokio::time::timeout(deadline, load_token(cancel)) => {
            result.map_err(|_| "Vertex ADC 获取令牌超时".to_owned())?
        }
    }
}

fn read_credentials(path: PathBuf) -> Result<Value, String> {
    const MAX: u64 = 1024 * 1024;
    let error = |_| "无法读取 Google 凭据文件".to_string();
    let meta = std::fs::metadata(&path).map_err(error)?;
    if !meta.is_file() {
        return Err("Google 凭据必须是普通文件".into());
    }
    if meta.len() > MAX {
        return Err("Google 凭据文件过大".into());
    }
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .map_err(error)?
        .take(MAX + 1)
        .read_to_end(&mut bytes)
        .map_err(error)?;
    if bytes.len() as u64 > MAX {
        return Err("Google 凭据文件过大".into());
    }
    serde_json::from_slice(&bytes).map_err(|_| "Google 凭据文件格式无效".into())
}

async fn load_token(cancel: &CancellationToken) -> Result<String, String> {
    let path = tokio::task::spawn_blocking(credentials_path)
        .await
        .map_err(|_| "无法定位 Google 凭据文件")?;
    let key = path
        .as_ref()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| "metadata".into());
    if let Some(c) = CACHE.lock().unwrap().get(&key) {
        if c.expires_at
            .duration_since(SystemTime::now())
            .is_ok_and(|left| left > EXPIRY_MARGIN)
        {
            return Ok(c.token.clone());
        }
    }
    let (token, expires_in) = match path {
        Some(p) => {
            let creds = tokio::task::spawn_blocking(move || read_credentials(p))
                .await
                .map_err(|_| "无法读取 Google 凭据文件")??;
            from_credentials(&creds, cancel).await?
        }
        None => from_metadata_server(cancel).await?,
    };
    if cancel.is_cancelled() {
        return Err(ABORTED.into());
    }
    // 最长只缓存一小时；不可信寿命的计算必须在获取全局锁之前完成。
    let expires_at = SystemTime::now()
        .checked_add(Duration::from_secs(expires_in.min(3600)))
        .ok_or("Google 令牌有效期无效")?;
    CACHE.lock().unwrap().insert(
        key,
        CachedToken {
            token: token.clone(),
            expires_at,
        },
    );
    Ok(token)
}

/// Drop cached tokens (tests, or after a 401).
pub fn clear_cache() {
    CACHE.lock().unwrap().clear();
}

fn str_field<'a>(v: &'a Value, k: &str) -> Result<&'a str, String> {
    v.get(k)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("Google credentials are missing \"{k}\""))
}

async fn from_credentials(
    creds: &Value,
    cancel: &CancellationToken,
) -> Result<(String, u64), String> {
    match creds.get("type").and_then(Value::as_str) {
        Some("authorized_user") => {
            let uri = creds.get("token_uri").and_then(Value::as_str).unwrap_or(DEFAULT_TOKEN_URI);
            let form = [
                ("grant_type", "refresh_token"),
                ("client_id", str_field(creds, "client_id")?),
                ("client_secret", str_field(creds, "client_secret")?),
                ("refresh_token", str_field(creds, "refresh_token")?),
            ];
            token_request(uri, &form,cancel).await
        }
        Some("service_account") => {
            let uri = creds.get("token_uri").and_then(Value::as_str).unwrap_or(DEFAULT_TOKEN_URI);
            let assertion = service_account_jwt(
                str_field(creds, "client_email")?,
                str_field(creds, "private_key")?,
                creds.get("private_key_id").and_then(Value::as_str),
                uri,
                now_secs(),
            )?;
            let form = [
                ("grant_type", "urn:ietf:params:oauth:grant-type:jwt-bearer"),
                ("assertion", assertion.as_str()),
            ];
            token_request(uri, &form,cancel).await
        }
        Some(_) => Err("Google credential type not supported; use `gcloud auth application-default login` or a service account key".into()),
        None => Err("Google credentials file has no \"type\"".into()),
    }
}

/// Build the signed JWT a service account exchanges for an access token
/// (RFC 7523, RS256).
pub fn service_account_jwt(
    email: &str,
    private_key_pem: &str,
    key_id: Option<&str>,
    audience: &str,
    now: u64,
) -> Result<String, String> {
    let mut header = json!({"alg": "RS256", "typ": "JWT"});
    if let Some(kid) = key_id {
        header["kid"] = json!(kid);
    }
    let claims = json!({
        "iss": email,
        "scope": SCOPE,
        "aud": audience,
        "iat": now,
        "exp": now + 3600,
    });
    let signing_input = format!(
        "{}.{}",
        URL_SAFE_NO_PAD.encode(header.to_string()),
        URL_SAFE_NO_PAD.encode(claims.to_string())
    );
    let der = pem_to_der(private_key_pem)?;
    let key = ring::signature::RsaKeyPair::from_pkcs8(&der)
        .map_err(|_| "Invalid service account private key")?;
    let mut sig = vec![0u8; key.public().modulus_len()];
    key.sign(
        &ring::signature::RSA_PKCS1_SHA256,
        &ring::rand::SystemRandom::new(),
        signing_input.as_bytes(),
        &mut sig,
    )
    .map_err(|_| "Could not sign the service account JWT".to_string())?;
    Ok(format!("{signing_input}.{}", URL_SAFE_NO_PAD.encode(sig)))
}

fn pem_to_der(pem: &str) -> Result<Vec<u8>, String> {
    let b64: String = pem
        .lines()
        .map(str::trim)
        .filter(|l| !l.starts_with("-----"))
        .collect();
    STANDARD
        .decode(b64)
        .map_err(|_| "Invalid service account private key".to_string())
}

async fn token_request(
    uri: &str,
    form: &[(&str, &str)],
    cancel: &CancellationToken,
) -> Result<(String, u64), String> {
    let body = url::form_urlencoded::Serializer::new(String::new())
        .extend_pairs(form)
        .finish();
    let resp = http_client()
        .post(uri)
        .header("content-type", "application/x-www-form-urlencoded")
        .body(body)
        .send()
        .await
        .map_err(crate::provider::transport_error)?;
    parse_token_response(resp, cancel).await
}

async fn parse_token_response(
    resp: reqwest::Response,
    cancel: &CancellationToken,
) -> Result<(String, u64), String> {
    let status = resp.status();
    let text = crate::provider::bounded_body(resp, cancel).await?;
    if !status.is_success() {
        return Err(format!(
            "Google token request failed (HTTP {})",
            status.as_u16()
        ));
    }
    let v: Value = serde_json::from_str(&text).map_err(|_| "Invalid Google token response")?;
    let token = str_field(&v, "access_token")?.to_string();
    let expires_in = v.get("expires_in").and_then(Value::as_u64).unwrap_or(3600);
    Ok((token, expires_in))
}

#[tokio::test]
async fn batch_21_vertex_token_failure_is_safe() {
    use crate::providers::test_server::{serve, Canned};
    let server = serve(Canned::json(400, "remote-marker")).await;
    let error = token_request(&server.base_url, &[], &CancellationToken::new())
        .await
        .unwrap_err();
    assert_eq!(error, "Google token request failed (HTTP 400)");
    let error = token_request("not-a-url?query-marker", &[], &CancellationToken::new())
        .await
        .unwrap_err();
    assert!(!error.contains("query-marker"));
}

async fn from_metadata_server(cancel: &CancellationToken) -> Result<(String, u64), String> {
    let host = env("GCE_METADATA_HOST").unwrap_or_else(|| DEFAULT_METADATA_HOST.into());
    let base = if host.starts_with("http://") || host.starts_with("https://") {
        host
    } else {
        format!("http://{host}")
    };
    let url = format!("{base}/computeMetadata/v1/instance/service-accounts/default/token");
    let resp = http_client()
        .get(&url)
        .header("Metadata-Flavor", "Google")
        .timeout(Duration::from_secs(3))
        .send()
        .await
        .map_err(|_| {
            "Could not load Google Application Default Credentials. Run `gcloud auth application-default login`, set GOOGLE_APPLICATION_CREDENTIALS, or use a Vertex API key.".to_string()
        })?;
    parse_token_response(resp, cancel).await
}
