//! `google-vertex` API: Gemini on Vertex AI.
//!
//! Port of `packages/ai/src/api/google-vertex.ts`. The request body and the stream are the same
//! as the Gemini API (see [`super::google`]); only the endpoint and auth differ:
//!
//! - with a Vertex API key: `https://aiplatform.googleapis.com/v1/publishers/google/models/{id}`
//!   and an `x-goog-api-key` header;
//! - otherwise Application Default Credentials ([`auth`]) plus `GOOGLE_CLOUD_PROJECT` /
//!   `GCLOUD_PROJECT` and `GOOGLE_CLOUD_LOCATION`:
//!   `https://{location}-aiplatform.googleapis.com/v1/projects/{p}/locations/{l}/publishers/google/models/{id}`
//!   with a bearer token (`global` uses the host without a region prefix).
//!
//! A model `baseUrl` without `{location}` is a custom endpoint; it replaces everything before
//! `publishers/` (and `v1/` is added unless the URL already names an API version).

pub mod auth;

use super::common::*;
use super::google::{build_body, run, GoogleRequest};
use crate::provider::{ApiProvider, StreamOptions};
use crate::stream::AssistantStream;
use crate::types::*;

pub const GOOGLE_VERTEX_API: &str = "google-vertex";
const API_VERSION: &str = "v1";
/// Stored-credential marker meaning "use ADC", not a real key.
const CREDENTIALS_MARKER: &str = "gcp-vertex-credentials";

fn env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.trim().is_empty())
}

/// The explicit Vertex API key, ignoring markers and `<placeholder>` values.
fn resolve_api_key(options: &StreamOptions) -> Option<String> {
    let key = options.api_key.as_deref()?.trim();
    let placeholder = key.starts_with('<') && key.ends_with('>') && key.len() > 2;
    if key.is_empty() || key == CREDENTIALS_MARKER || placeholder {
        return None;
    }
    Some(key.to_string())
}

fn resolve_project() -> Result<String, String> {
    env("GOOGLE_CLOUD_PROJECT").or_else(|| env("GCLOUD_PROJECT")).ok_or_else(|| {
        "Vertex AI requires a project ID. Set GOOGLE_CLOUD_PROJECT/GCLOUD_PROJECT or pass project in options."
            .to_string()
    })
}

fn resolve_location() -> Result<String, String> {
    env("GOOGLE_CLOUD_LOCATION")
        .filter(|v| crate::provider::valid_host_label(v))
        .ok_or_else(|| {
            "Vertex AI requires a location. Set GOOGLE_CLOUD_LOCATION or pass location in options."
                .to_string()
        })
}

/// A user-configured endpoint, or `None` for the catalog's `{location}` template.
fn custom_base_url(base: &str) -> Option<String> {
    let t = base.trim();
    (!t.is_empty() && !t.contains("{location}")).then(|| t.trim_end_matches('/').to_string())
}

/// Whether a URL path already has an API version segment such as `v1` or `v1beta1`.
pub fn includes_api_version(base: &str) -> bool {
    let path = url::Url::parse(base)
        .map(|u| u.path().to_string())
        .unwrap_or_else(|_| base.to_string());
    path.split('/').any(|part| {
        let Some(rest) = part.strip_prefix('v') else {
            return false;
        };
        let digits = rest.chars().take_while(|c| c.is_ascii_digit()).count();
        if digits == 0 {
            return false;
        }
        let tail = &rest[digits..];
        tail.is_empty()
            || tail
                .strip_prefix("beta")
                .is_some_and(|d| d.chars().all(|c| c.is_ascii_digit()))
    })
}

/// How the request authenticates.
#[derive(Debug, Clone, PartialEq)]
pub enum VertexAuth {
    ApiKey(String),
    Adc { project: String, location: String },
}

pub fn resolve_auth(options: &StreamOptions) -> Result<VertexAuth, String> {
    match resolve_api_key(options) {
        Some(key) => Ok(VertexAuth::ApiKey(key)),
        None => Ok(VertexAuth::Adc {
            project: resolve_project()?,
            location: resolve_location()?,
        }),
    }
}

/// The `...:streamGenerateContent?alt=sse` URL for a model and auth mode.
pub fn endpoint(model: &Model, auth: &VertexAuth) -> String {
    let resource = format!(
        "publishers/google/models/{}:streamGenerateContent?alt=sse",
        model.id
    );
    if let Some(base) = custom_base_url(&model.base_url) {
        let version = if includes_api_version(&base) {
            String::new()
        } else {
            format!("{API_VERSION}/")
        };
        return format!("{base}/{version}{resource}");
    }
    match auth {
        VertexAuth::ApiKey(_) => {
            format!("https://aiplatform.googleapis.com/{API_VERSION}/{resource}")
        }
        VertexAuth::Adc { project, location } => {
            let host = if location == "global" {
                "aiplatform.googleapis.com".to_string()
            } else {
                format!("{location}-aiplatform.googleapis.com")
            };
            format!(
                "https://{host}/{API_VERSION}/projects/{project}/locations/{location}/{resource}"
            )
        }
    }
}

async fn build_request(
    model: &Model,
    context: &Context,
    options: &StreamOptions,
) -> Result<GoogleRequest, String> {
    if options.cancel.is_cancelled() {
        return Err(crate::provider::ABORTED.into());
    }
    let started = std::time::Instant::now();
    let auth = resolve_auth(options)?;
    let body = build_body(model, context, options)?;
    let url = endpoint(model, &auth);
    let header = match &auth {
        VertexAuth::ApiKey(key) => ("x-goog-api-key".to_string(), key.clone()),
        VertexAuth::Adc { .. } => (
            "authorization".to_string(),
            format!(
                "Bearer {}",
                auth::access_token_with(
                    &options.cancel,
                    options.timeout.map(|t| t.saturating_sub(started.elapsed()))
                )
                .await?
            ),
        ),
    };
    Ok(GoogleRequest {
        url,
        headers: vec![header],
        body,
    })
}

/// The `google-vertex` provider.
#[derive(Debug, Clone, Default)]
pub struct GoogleVertexProvider;

impl GoogleVertexProvider {
    pub fn new() -> Self {
        GoogleVertexProvider
    }
}

impl ApiProvider for GoogleVertexProvider {
    fn api(&self) -> &str {
        GOOGLE_VERTEX_API
    }

    fn stream(&self, model: &Model, context: &Context, options: &StreamOptions) -> AssistantStream {
        let (mut w, stream, options) = AssistantStream::channel_for(model, options);
        w.partial.stop_reason = StopReason::Pending;
        let model = model.clone();
        let context = context.clone();
        tokio::spawn(async move {
            let mut options = options;
            let start = std::time::Instant::now();
            let result = match build_request(&model, &context, &options).await {
                Ok(_) if options.cancel.is_cancelled() => Err(crate::provider::ABORTED.into()),
                Ok(req) => {
                    options.timeout = options.timeout.map(|t| t.saturating_sub(start.elapsed()));
                    run(&model, req, &options, &mut w).await
                }
                Err(e) => Err(e),
            };
            finish(&mut w, &options.cancel, result);
        });
        stream
    }
}

#[cfg(test)]
mod tests;
