use super::auth::{clear_cache, service_account_jwt};
use super::*;
use crate::providers::test_server::*;
use crate::transcript::normalize_context;
use base64::engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD};
use base64::Engine;
use ring::signature::KeyPair;
use serde_json::{json, Value};
use std::sync::OnceLock;
use tokio::sync::Mutex;

/// 运行时通过系统 OpenSSL 在内存中生成一次临时 RSA 2048 测试私钥（不落盘、不打印）。
fn test_private_key() -> &'static str {
    static KEY: OnceLock<String> = OnceLock::new();
    KEY.get_or_init(|| {
        let output = std::process::Command::new("openssl")
            .args([
                "genpkey",
                "-algorithm",
                "RSA",
                "-pkeyopt",
                "rsa_keygen_bits:2048",
            ])
            .output()
            .expect(
                "运行 google_vertex 测试需要系统 OpenSSL CLI（`openssl`）：请安装 OpenSSL 并将其加入 PATH",
            );
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            panic!(
                "openssl genpkey 生成测试密钥失败（退出码 {}）：{}",
                output.status,
                stderr.trim()
            );
        }
        String::from_utf8(output.stdout)
            .expect("openssl genpkey 输出了非 UTF-8 的 PEM 内容")
    })
}

/// The tests below change process-wide env vars.
static ENV: Mutex<()> = Mutex::const_new(());

const VARS: [&str; 8] = [
    "GOOGLE_CLOUD_API_KEY",
    "GOOGLE_APPLICATION_CREDENTIALS",
    "GOOGLE_CLOUD_PROJECT",
    "GCLOUD_PROJECT",
    "GOOGLE_CLOUD_LOCATION",
    "GCE_METADATA_HOST",
    "HOME",
    "APPDATA",
];

struct EnvGuard {
    saved: Vec<(&'static str, Option<String>)>,
}

impl EnvGuard {
    fn new(set: &[(&'static str, &str)]) -> Self {
        let saved = VARS.iter().map(|k| (*k, std::env::var(k).ok())).collect();
        for k in VARS {
            if k != "HOME" {
                std::env::remove_var(k);
            }
        }
        for (k, v) in set {
            std::env::set_var(k, v);
        }
        clear_cache();
        EnvGuard { saved }
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        for (k, v) in &self.saved {
            match v {
                Some(v) => std::env::set_var(k, v),
                None => std::env::remove_var(k),
            }
        }
        clear_cache();
    }
}

fn model(base: &str) -> Model {
    let mut m = Model::new("gemini-2.5-pro", GOOGLE_VERTEX_API, "google-vertex", base);
    m.reasoning = true;
    m
}

fn context() -> Context {
    normalize_context(
        "Be brief.",
        &[],
        vec![Message::User(UserMessage::new("hi"))],
    )
}

fn reply() -> String {
    sse_body(&[(
        "",
        json!({
            "responseId": "r1",
            "candidates": [{"content": {"parts": [{"text": "Hello"}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 2, "totalTokenCount": 12}
        }),
    )])
}

#[test]
fn endpoints_follow_the_sdk() {
    let catalog = model("https://{location}-aiplatform.googleapis.com");
    let adc = |l: &str| VertexAuth::Adc {
        project: "p1".into(),
        location: l.into(),
    };
    assert_eq!(
        endpoint(&catalog, &adc("us-central1")),
        "https://us-central1-aiplatform.googleapis.com/v1/projects/p1/locations/us-central1/publishers/google/models/gemini-2.5-pro:streamGenerateContent?alt=sse"
    );
    assert_eq!(
        endpoint(&catalog, &adc("global")),
        "https://aiplatform.googleapis.com/v1/projects/p1/locations/global/publishers/google/models/gemini-2.5-pro:streamGenerateContent?alt=sse"
    );
    assert_eq!(
        endpoint(&catalog, &VertexAuth::ApiKey("k".into())),
        "https://aiplatform.googleapis.com/v1/publishers/google/models/gemini-2.5-pro:streamGenerateContent?alt=sse"
    );
    let custom = model("https://proxy.example.com/vertex/v1beta1/");
    assert_eq!(
        endpoint(&custom, &adc("x")),
        "https://proxy.example.com/vertex/v1beta1/publishers/google/models/gemini-2.5-pro:streamGenerateContent?alt=sse"
    );
    assert!(includes_api_version("https://x/v1"));
    assert!(!includes_api_version("https://x/vertex"));
}

#[test]
fn markers_and_placeholders_mean_adc() {
    let _g = ENV.blocking_lock();
    let _e = EnvGuard::new(&[]);
    for key in ["gcp-vertex-credentials", "<authenticated>", "  "] {
        let opts = StreamOptions {
            api_key: Some(key.into()),
            ..Default::default()
        };
        assert!(resolve_auth(&opts)
            .unwrap_err()
            .contains("requires a project ID"));
    }
    std::env::set_var("GCLOUD_PROJECT", "p");
    assert!(resolve_auth(&StreamOptions::default())
        .unwrap_err()
        .contains("requires a location"));
    std::env::set_var("GOOGLE_CLOUD_LOCATION", "eu");
    assert_eq!(
        resolve_auth(&StreamOptions::default()).unwrap(),
        VertexAuth::Adc {
            project: "p".into(),
            location: "eu".into()
        }
    );
    let opts = StreamOptions {
        api_key: Some("real".into()),
        ..Default::default()
    };
    assert_eq!(
        resolve_auth(&opts).unwrap(),
        VertexAuth::ApiKey("real".into())
    );
}

#[test]
fn service_account_jwt_is_signed_with_the_key() {
    let pem = test_private_key();
    let jwt = service_account_jwt(
        "sa@p.iam.gserviceaccount.com",
        pem,
        Some("kid1"),
        "https://t/token",
        1000,
    )
    .unwrap();
    let parts: Vec<&str> = jwt.split('.').collect();
    assert_eq!(parts.len(), 3);
    let header: Value = serde_json::from_slice(&URL_SAFE_NO_PAD.decode(parts[0]).unwrap()).unwrap();
    let claims: Value = serde_json::from_slice(&URL_SAFE_NO_PAD.decode(parts[1]).unwrap()).unwrap();
    assert_eq!(header, json!({"alg": "RS256", "typ": "JWT", "kid": "kid1"}));
    assert_eq!(claims["aud"], "https://t/token");
    assert_eq!(claims["exp"], 4600);
    assert_eq!(
        claims["scope"],
        "https://www.googleapis.com/auth/cloud-platform"
    );
    let b64: String = pem
        .lines()
        .map(str::trim)
        .filter(|l| !l.starts_with("-----"))
        .collect();
    let der = STANDARD.decode(b64).unwrap();
    let key_pair = ring::signature::RsaKeyPair::from_pkcs8(&der).unwrap();
    let key = ring::signature::UnparsedPublicKey::new(
        &ring::signature::RSA_PKCS1_2048_8192_SHA256,
        key_pair.public_key().as_ref(),
    );
    let sig = URL_SAFE_NO_PAD.decode(parts[2]).unwrap();
    key.verify(format!("{}.{}", parts[0], parts[1]).as_bytes(), &sig)
        .unwrap();
}

#[tokio::test]
async fn api_key_requests_use_the_key_header() {
    let _g = ENV.lock().await;
    let _e = EnvGuard::new(&[]);
    let server = serve(Canned::sse(reply())).await;
    let opts = StreamOptions {
        api_key: Some("vertex-key".into()),
        ..Default::default()
    };
    let (_, msg) =
        collect(GoogleVertexProvider::new().stream(&model(&server.base_url), &context(), &opts))
            .await;
    assert_eq!(msg.stop_reason, StopReason::Stop, "{:?}", msg.error_message);
    assert!(matches!(&msg.content[0], Content::Text(t) if t.text == "Hello"));
    let req = server.last();
    assert_eq!(
        req.path,
        "/v1/publishers/google/models/gemini-2.5-pro:streamGenerateContent?alt=sse"
    );
    assert_eq!(req.headers["x-goog-api-key"], "vertex-key");
    assert_eq!(
        req.body["systemInstruction"]["parts"][0]["text"],
        "Be brief."
    );
}

#[tokio::test]
async fn service_account_and_user_credentials_get_bearer_tokens() {
    let _g = ENV.lock().await;
    let token_server = serve_fn(|r: &Recorded| {
        let token = if r.raw_body.contains("jwt-bearer") {
            "sa-token"
        } else {
            "user-token"
        };
        Canned::json(
            200,
            json!({"access_token": token, "expires_in": 3600}).to_string(),
        )
    })
    .await;
    let server = serve(Canned::sse(reply())).await;
    let dir = std::env::temp_dir().join(format!("pi-vertex-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let token_uri = format!("{}/token", token_server.base_url);

    let sa = dir.join("sa.json");
    std::fs::write(
        &sa,
        json!({"type": "service_account", "client_email": "sa@p.iam", "private_key": test_private_key(), "token_uri": token_uri})
            .to_string(),
    )
    .unwrap();
    let _e = EnvGuard::new(&[
        ("GOOGLE_APPLICATION_CREDENTIALS", sa.to_str().unwrap()),
        ("GOOGLE_CLOUD_PROJECT", "proj"),
        ("GOOGLE_CLOUD_LOCATION", "us-east5"),
    ]);
    let (_, msg) = collect(GoogleVertexProvider::new().stream(
        &model(&server.base_url),
        &context(),
        &StreamOptions::default(),
    ))
    .await;
    assert_eq!(msg.stop_reason, StopReason::Stop, "{:?}", msg.error_message);
    assert!(server.last().headers["authorization"] == "Bearer sa-token");
    assert!(token_server
        .last()
        .raw_body
        .contains("grant_type=urn%3Aietf%3Aparams%3Aoauth%3Agrant-type%3Ajwt-bearer"));
    // The token is cached: a second request makes no new token call.
    let _ = collect(GoogleVertexProvider::new().stream(
        &model(&server.base_url),
        &context(),
        &StreamOptions::default(),
    ))
    .await;
    assert_eq!(token_server.requests.lock().unwrap().len(), 1);

    let user = dir.join("user.json");
    std::fs::write(
        &user,
        json!({"type": "authorized_user", "client_id": "c", "client_secret": "s", "refresh_token": "r", "token_uri": token_uri})
            .to_string(),
    )
    .unwrap();
    std::env::set_var("GOOGLE_APPLICATION_CREDENTIALS", &user);
    let (_, msg) = collect(GoogleVertexProvider::new().stream(
        &model(&server.base_url),
        &context(),
        &StreamOptions::default(),
    ))
    .await;
    assert_eq!(msg.stop_reason, StopReason::Stop, "{:?}", msg.error_message);
    assert!(server.last().headers["authorization"] == "Bearer user-token");
    assert!(token_server.last().raw_body.contains("refresh_token=r"));

    // Failures surface as stream errors with the service named.
    std::fs::write(&user, r#"{"type": "external_account"}"#).unwrap();
    clear_cache();
    let (_, msg) = collect(GoogleVertexProvider::new().stream(
        &model(&server.base_url),
        &context(),
        &StreamOptions::default(),
    ))
    .await;
    assert_eq!(msg.stop_reason, StopReason::Error);
    assert!(msg
        .error_message
        .unwrap()
        .contains("Google credential type not supported"));
    let _ = std::fs::remove_dir_all(dir);
}

#[tokio::test]
async fn batch_32_vertex_adc_cancellation_and_deadline() {
    let _g = ENV.lock().await;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("adc.json");
    let adc = serve(Canned::json(200, "{}").hanging()).await;
    let endpoint = serve(Canned::sse(reply())).await;
    std::fs::write(&path,json!({"type":"authorized_user","client_id":"","client_secret":"","refresh_token":"","token_uri":adc.base_url}).to_string()).unwrap();
    let _e = EnvGuard::new(&[
        ("GOOGLE_APPLICATION_CREDENTIALS", path.to_str().unwrap()),
        ("GOOGLE_CLOUD_PROJECT", "proj"),
        ("GOOGLE_CLOUD_LOCATION", "global"),
    ]);
    let m = model(&endpoint.base_url);
    for cancel in [true, false] {
        let opts = StreamOptions {
            timeout: Some(std::time::Duration::from_millis(if cancel {
                5000
            } else {
                200
            })),
            ..Default::default()
        };
        let stream = GoogleVertexProvider::new().stream(&m, &context(), &opts);
        if cancel {
            tokio::time::timeout(std::time::Duration::from_secs(1), async {
                while adc.requests.lock().unwrap().is_empty() {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .unwrap();
            opts.cancel.cancel();
        }
        let msg = tokio::time::timeout(std::time::Duration::from_secs(2), stream.result())
            .await
            .unwrap();
        assert_eq!(
            msg.stop_reason,
            if cancel {
                StopReason::Aborted
            } else {
                StopReason::Error
            }
        );
        if !cancel {
            assert!(msg.error_message.unwrap().contains("超时"));
        }
    }
    assert!(endpoint.requests.lock().unwrap().is_empty());
    std::fs::write(path, vec![b' '; 2 * 1024 * 1024]).unwrap();
    let msg = GoogleVertexProvider::new()
        .stream(&m, &context(), &Default::default())
        .result()
        .await;
    assert!(msg.error_message.unwrap().contains("过大"));
}

#[tokio::test]
async fn batch_32_vertex_extreme_expiry_keeps_cache_usable() {
    let _g = ENV.lock().await;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("adc.json");
    let adc = serve(Canned::json(
        200,
        json!({"access_token":"","expires_in":u64::MAX}).to_string(),
    ))
    .await;
    let endpoint = serve(Canned::sse(reply())).await;
    std::fs::write(&path,json!({"type":"authorized_user","client_id":"","client_secret":"","refresh_token":"","token_uri":adc.base_url}).to_string()).unwrap();
    let env = EnvGuard::new(&[
        ("GOOGLE_APPLICATION_CREDENTIALS", path.to_str().unwrap()),
        ("GOOGLE_CLOUD_PROJECT", "proj"),
        ("GOOGLE_CLOUD_LOCATION", "global"),
    ]);
    let mut results = vec![];
    for _ in 0..2 {
        results.push(
            GoogleVertexProvider::new()
                .stream(&model(&endpoint.base_url), &context(), &Default::default())
                .result()
                .await
                .stop_reason,
        );
    }
    let cancel = crate::CancellationToken::new();
    cancel.cancel();
    assert_eq!(
        auth::access_token_with(&cancel, None).await.unwrap_err(),
        crate::provider::ABORTED
    );
    drop(env);
    assert_eq!(results, [StopReason::Stop, StopReason::Stop]);
    assert_eq!(adc.requests.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn metadata_server_is_the_last_resort() {
    let _g = ENV.lock().await;
    let md = serve(Canned::json(
        200,
        r#"{"access_token":"md-token","expires_in":100}"#,
    ))
    .await;
    let server = serve(Canned::sse(reply())).await;
    let sandbox = tempfile::tempdir().unwrap();
    let home = sandbox.path();
    let _e = EnvGuard::new(&[
        ("HOME", home.to_str().unwrap()),
        ("APPDATA", home.to_str().unwrap()),
        ("GCE_METADATA_HOST", md.base_url.as_str()),
        ("GOOGLE_CLOUD_PROJECT", "proj"),
        ("GOOGLE_CLOUD_LOCATION", "global"),
    ]);
    let (_, msg) = collect(GoogleVertexProvider::new().stream(
        &model(&server.base_url),
        &context(),
        &StreamOptions::default(),
    ))
    .await;
    assert_eq!(msg.stop_reason, StopReason::Stop, "{:?}", msg.error_message);
    assert!(server.last().headers["authorization"] == "Bearer md-token");
    let req = md.last();
    assert_eq!(
        req.path,
        "/computeMetadata/v1/instance/service-accounts/default/token"
    );
    assert_eq!(req.headers["metadata-flavor"], "Google");
    let base = if cfg!(windows) {
        home.to_owned()
    } else {
        home.join(".config")
    };
    let dir = base.join("gcloud");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("application_default_credentials.json"), "{}").unwrap();
    assert!(
        crate::env_keys::get_env_api_key("google-vertex").as_deref() == Some("<authenticated>")
    );
}
