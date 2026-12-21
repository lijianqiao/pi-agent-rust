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

pub const PROVIDERS: &str = "anthropic, openai-codex, github-copilot";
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
    let req = client()?.post(endpoint);
    let data = request(if provider == "anthropic" {
        req.json(&params)
    } else {
        req.form(&params)
    })
    .await?;
    let access = field(&data, "access_token")?.to_string();
    let refresh = field(&data, "refresh_token")
        .or_else(|_| field(&params, "refresh_token"))?
        .to_string();
    let ttl = data["expires_in"]
        .as_i64()
        .filter(|n| *n > 0)
        .context("Invalid OAuth lifetime")?;
    let expires = chrono::Utc::now()
        .timestamp_millis()
        .saturating_add(ttl.saturating_mul(1000));
    let mut extra = Map::new();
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

async fn browser(provider: &str, notify: impl Fn(String)) -> Result<Credential> {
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
    notify(format!("Open this link to sign in:\n{url}"));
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

async fn device(notify: impl Fn(String)) -> Result<Credential> {
    let http = client()?;
    let data = request(
        http.post("https://github.com/login/device/code")
            .form(&[("client_id", GITHUB_ID), ("scope", "read:user")]),
    )
    .await?;
    let code = field(&data, "device_code")?;
    notify(format!(
        "Open https://github.com/login/device and enter {}",
        field(&data, "user_code")?
    ));
    let mut interval = data["interval"].as_u64().unwrap_or(5).max(1);
    loop {
        sleep(Duration::from_secs(interval)).await;
        let token = request(
            http.post("https://github.com/login/oauth/access_token")
                .form(&[
                    ("client_id", GITHUB_ID),
                    ("device_code", code),
                    ("grant_type", "urn:ietf:params:oauth:grant-type:device_code"),
                ]),
        )
        .await?;
        match token["error"].as_str() {
            Some("authorization_pending") => continue,
            Some("slow_down") => interval = interval.saturating_add(5),
            Some(_) => bail!("GitHub device authorization failed or expired"),
            None => return copilot(field(&token, "access_token")?).await,
        }
    }
}

pub async fn login(storage: &AuthStorage, provider: &str, notify: impl Fn(String)) -> Result<()> {
    let cred = timeout(Duration::from_secs(900), async {
        if provider == "github-copilot" {
            device(notify).await
        } else {
            browser(provider, notify).await
        }
    })
    .await
    .context("OAuth login timed out")??;
    storage.set(provider, cred)
}

pub async fn refresh_if_needed(storage: &AuthStorage, provider: &str) -> Result<()> {
    let Some(old) = storage.read_raw(provider) else {
        return Ok(());
    };
    let Credential::OAuth {
        refresh, expires, ..
    } = &old
    else {
        return Ok(());
    };
    if *expires > chrono::Utc::now().timestamp_millis() + 60_000 {
        return Ok(());
    }
    let mut next = if provider == "github-copilot" {
        copilot(refresh).await?
    } else {
        let f = flow(provider)?;
        exchange(
            provider,
            f.token,
            json!({"grant_type":"refresh_token","client_id":f.client_id,"refresh_token":refresh}),
        )
        .await?
    };
    if let (Credential::OAuth { extra, .. }, Credential::OAuth { extra: new, .. }) =
        (&old, &mut next)
    {
        for (k, v) in extra {
            new.entry(k).or_insert_with(|| v.clone());
        }
    }
    storage.modify(provider, |current| {
        (current.as_ref() == Some(&old)).then_some(next)
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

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
