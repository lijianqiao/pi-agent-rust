//! `azure-openai-responses` API: OpenAI Responses on Azure OpenAI / Azure AI Foundry.
//!
//! Port of `packages/ai/src/api/azure-openai-responses.ts` and `azure-openai-config.ts`.
//! The input conversion and SSE processing are shared with [`super::openai_responses`].

use super::common::*;
use super::openai_responses::{
    convert_input_with, convert_tools_with, decorate_error, run_responses_sse, InputOptions,
};
use crate::provider::{ApiProvider, StreamOptions, ToolChoice};
use crate::stream::{AssistantStream, StreamWriter};
use crate::transcript::collapse;
use crate::types::*;
use serde_json::{json, Map, Value};

pub const AZURE_OPENAI_RESPONSES_API: &str = "azure-openai-responses";
const DEFAULT_AZURE_API_VERSION: &str = "v1";
const AZURE_TOOL_CALL_PROVIDERS: [&str; 4] = ["openai", "openai-codex", "opencode", "azure"];
/// OpenAI Responses rejects max_output_tokens below 16.
const MIN_OUTPUT_TOKENS: u64 = 16;

/// Environment lookup (injectable for tests).
pub type EnvLookup<'a> = &'a dyn Fn(&str) -> Option<String>;

fn process_env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.trim().is_empty())
}

/// Resolved Azure endpoint.
#[derive(Debug, Clone, PartialEq)]
pub struct AzureConfig {
    /// Base URL ending in `/openai/v1` for Azure hosts (no trailing slash).
    pub base_url: String,
    pub api_version: String,
    pub deployment: String,
}

fn parse_deployment_map(value: Option<String>) -> Vec<(String, String)> {
    let mut out = vec![];
    for entry in value.unwrap_or_default().split(',') {
        let entry = entry.trim();
        if entry.is_empty() {
            continue;
        }
        let mut parts = entry.splitn(2, '=');
        let (Some(id), Some(dep)) = (parts.next(), parts.next()) else {
            continue;
        };
        if id.trim().is_empty() || dep.trim().is_empty() {
            continue;
        }
        out.push((id.trim().to_string(), dep.trim().to_string()));
    }
    out
}

/// Deployment name: `AZURE_OPENAI_DEPLOYMENT_NAME_MAP` (`model=deployment,...`) or the model id.
pub fn resolve_deployment_name(model: &Model, env: EnvLookup) -> String {
    parse_deployment_map(env("AZURE_OPENAI_DEPLOYMENT_NAME_MAP"))
        .into_iter()
        .find(|(id, _)| *id == model.id)
        .map(|(_, d)| d)
        .unwrap_or_else(|| model.id.clone())
}

fn normalize_azure_base_url(base: &str) -> Result<String, String> {
    let trimmed = base.trim().trim_end_matches('/');
    let mut url = url::Url::parse(trimmed).map_err(|_| "Invalid Azure OpenAI base URL")?;
    let host = url.host_str().unwrap_or("").to_ascii_lowercase();
    let is_azure = host.ends_with(".openai.azure.com")
        || host.ends_with(".cognitiveservices.azure.com")
        || host.ends_with(".ai.azure.com");
    let path = url.path().trim_end_matches('/').to_string();
    if is_azure && matches!(path.as_str(), "" | "/" | "/openai" | "/openai/v1/responses") {
        url.set_path("/openai/v1");
        url.set_query(None);
    }
    Ok(url.to_string().trim_end_matches('/').to_string())
}

/// Resolve base URL, API version and deployment from the environment and the model.
///
/// Base URL precedence: `AZURE_OPENAI_BASE_URL` (alias `AZURE_OPENAI_ENDPOINT`), then
/// `https://{AZURE_OPENAI_RESOURCE_NAME}.openai.azure.com/openai/v1`, then `model.base_url`.
pub fn resolve_azure_config(model: &Model, env: EnvLookup) -> Result<AzureConfig, String> {
    let base = env("AZURE_OPENAI_BASE_URL")
        .or_else(|| env("AZURE_OPENAI_ENDPOINT"))
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            env("AZURE_OPENAI_RESOURCE_NAME")
                .filter(|r|crate::provider::valid_host_label(r.trim()))
                .map(|r| format!("https://{}.openai.azure.com/openai/v1", r.trim()))
        })
        .or_else(|| Some(model.base_url.clone()).filter(|b| !b.trim().is_empty()))
        .ok_or_else(|| {
            "Azure OpenAI base URL is required. Set AZURE_OPENAI_BASE_URL or AZURE_OPENAI_RESOURCE_NAME, or pass azureBaseUrl, azureResourceName, or model.baseUrl.".to_string()
        })?;
    Ok(AzureConfig {
        base_url: normalize_azure_base_url(&base)?,
        api_version: env("AZURE_OPENAI_API_VERSION")
            .unwrap_or_else(|| DEFAULT_AZURE_API_VERSION.to_string()),
        deployment: resolve_deployment_name(model, env),
    })
}

/// A fully built request.
#[derive(Clone)]
pub struct AzureRequest {
    pub url: String,
    pub headers: Vec<(String, String)>,
    pub body: Value,
}

/// Build the request using the process environment for endpoint resolution.
pub fn build_request(
    model: &Model,
    context: &Context,
    options: &StreamOptions,
) -> Result<AzureRequest, String> {
    build_request_with_env(model, context, options, &process_env)
}

/// Build the request with an explicit environment lookup (no network).
pub fn build_request_with_env(
    model: &Model,
    context: &Context,
    options: &StreamOptions,
    env: EnvLookup,
) -> Result<AzureRequest, String> {
    let Some(key) = api_key(options) else {
        return Err(no_api_key_error(model));
    };
    let config = resolve_azure_config(model, env)?;
    let collapsed = collapse(context);
    let supports_developer_role = model.compat_bool("supportsDeveloperRole").unwrap_or(true);
    let empty_grammar = std::collections::HashMap::new();
    let (input, _) = convert_input_with(
        model,
        &collapsed.system_prompt,
        &collapsed.messages,
        supports_developer_role,
        &InputOptions {
            tool_call_providers: &AZURE_TOOL_CALL_PROVIDERS,
            configuration_update_effort: None,
            effort_baseline_initial: false,
            grammar_inputs: &empty_grammar,
        },
    );
    let mut body = Map::new();
    body.insert("model".into(), json!(config.deployment));
    body.insert("input".into(), Value::Array(input));
    body.insert("stream".into(), json!(true));
    let cache_key_mode = model
        .compat_value("promptCacheKeyMode")
        .and_then(|v| v.as_str())
        .unwrap_or("auto");
    if cache_key_mode != "disabled" {
        if let Some(sid) = &options.session_id {
            body.insert("prompt_cache_key".into(), json!(take_chars(sid, 64)));
        }
    }
    body.insert("store".into(), json!(false));
    let max_tokens = base_max_tokens(model, context, options);
    if max_tokens > 0 {
        body.insert(
            "max_output_tokens".into(),
            json!(max_tokens.max(MIN_OUTPUT_TOKENS)),
        );
    }
    if let Some(t) = options.temperature {
        body.insert("temperature".into(), json!(t));
    }
    if !collapsed.tools.is_empty() {
        let strict = model.compat_bool("supportsStrictMode").unwrap_or(true);
        body.insert(
            "tools".into(),
            Value::Array(convert_tools_with(
                &collapsed.tools,
                strict.then(|| json!(false)),
                false,
            )),
        );
    }
    if options.tool_choice == ToolChoice::None {
        body.insert("tool_choice".into(), json!("none"));
    }
    if model.reasoning {
        if let Some(level) = clamped_reasoning(model, options) {
            body.insert(
                "reasoning".into(),
                json!({"effort": mapped_level_or_self(model, level), "summary": "auto"}),
            );
            body.insert("include".into(), json!(["reasoning.encrypted_content"]));
        } else if !off_is_null(model) {
            let off = match level_map_entry(model, "off") {
                Some(Some(v)) => v.to_string(),
                _ => "none".to_string(),
            };
            body.insert("reasoning".into(), json!({"effort": off}));
        }
    }
    let mut body = Value::Object(body);
    if let Some(sp) = &options.sampling_params {
        merge_object(&mut body, sp);
    }
    let sep = if config.base_url.contains('?') {
        '&'
    } else {
        '?'
    };
    Ok(AzureRequest {
        url: format!(
            "{}/responses{sep}api-version={}",
            config.base_url, config.api_version
        ),
        headers: vec![("api-key".into(), key)],
        body,
    })
}

async fn run(
    model: &Model,
    req: AzureRequest,
    options: &StreamOptions,
    w: &mut StreamWriter,
) -> Result<StopReason, String> {
    run_responses_sse(
        model,
        &req.url,
        req.headers,
        req.body,
        Default::default(),
        options,
        w,
        "Azure OpenAI Responses stream ended without a stop reason",
    )
    .await
}

/// The `azure-openai-responses` provider.
#[derive(Debug, Clone, Default)]
pub struct AzureOpenAIResponsesProvider;

impl AzureOpenAIResponsesProvider {
    pub fn new() -> Self {
        AzureOpenAIResponsesProvider
    }
}

impl ApiProvider for AzureOpenAIResponsesProvider {
    fn api(&self) -> &str {
        AZURE_OPENAI_RESPONSES_API
    }

    fn stream(&self, model: &Model, context: &Context, options: &StreamOptions) -> AssistantStream {
        let req = match build_request(model, context, options) {
            Ok(r) => r,
            Err(e) => return AssistantStream::error(model, e),
        };
        let (mut w, stream, options) = AssistantStream::channel_for(model, options);
        w.partial.stop_reason = StopReason::Pending;
        let model = model.clone();
        tokio::spawn(async move {
            let result = run(&model, req, &options, &mut w)
                .await
                .map_err(decorate_error);
            finish(&mut w, &options.cancel, result);
        });
        stream
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::providers::test_server::*;
    use crate::transcript::normalize_context;
    use std::collections::HashMap;

    fn model(base: &str) -> Model {
        let mut m = Model::new("gpt-5", AZURE_OPENAI_RESPONSES_API, "azure", base);
        m.reasoning = true;
        m.max_tokens = 128000;
        m.context_window = 400000;
        m
    }

    fn env_of(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let map: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        move |k: &str| map.get(k).cloned()
    }

    fn opts() -> StreamOptions {
        StreamOptions {
            api_key: Some("azure-key".into()),
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn batch_31_azure_incomplete_before_eof() {
        let ctx = normalize_context("", &[], vec![Message::User(UserMessage::new("hi"))]);
        let server=serve(Canned::sse(sse_body(&[("response.incomplete",json!({"type":"response.incomplete","response":{"incomplete_details":{"reason":"max_output_tokens"}}}))])).hanging()).await;
        let stream = AzureOpenAIResponsesProvider.stream(&model(&server.base_url), &ctx, &opts());
        let msg = tokio::time::timeout(std::time::Duration::from_secs(2), stream.result())
            .await
            .unwrap();
        assert_eq!(msg.stop_reason, StopReason::Length);
    }

    #[test]
    fn config_resolution() {
        let m = model("");
        let env = env_of(&[("AZURE_OPENAI_RESOURCE_NAME", "myres")]);
        let c = resolve_azure_config(&m, &env).unwrap();
        assert_eq!(c.base_url, "https://myres.openai.azure.com/openai/v1");
        assert_eq!(c.api_version, "v1");
        assert_eq!(c.deployment, "gpt-5");

        let env = env_of(&[
            (
                "AZURE_OPENAI_BASE_URL",
                "https://foo.cognitiveservices.azure.com/",
            ),
            ("AZURE_OPENAI_RESOURCE_NAME", "ignored"),
            ("AZURE_OPENAI_API_VERSION", "2025-04-01-preview"),
            (
                "AZURE_OPENAI_DEPLOYMENT_NAME_MAP",
                "gpt-4o=x, gpt-5 = my-gpt5 ,bad",
            ),
        ]);
        let c = resolve_azure_config(&m, &env).unwrap();
        assert_eq!(
            c.base_url,
            "https://foo.cognitiveservices.azure.com/openai/v1"
        );
        assert_eq!(c.api_version, "2025-04-01-preview");
        assert_eq!(c.deployment, "my-gpt5");

        // Non-Azure hosts (proxies) are kept as given.
        let c =
            resolve_azure_config(&model("https://proxy.example.com/azure/"), &env_of(&[])).unwrap();
        assert_eq!(c.base_url, "https://proxy.example.com/azure");
        // Full responses URL on an Azure host is normalized.
        let env = env_of(&[(
            "AZURE_OPENAI_ENDPOINT",
            "https://r.openai.azure.com/openai/v1/responses?api-version=x",
        )]);
        assert_eq!(
            resolve_azure_config(&m, &env).unwrap().base_url,
            "https://r.openai.azure.com/openai/v1"
        );

        assert!(resolve_azure_config(&m, &env_of(&[]))
            .unwrap_err()
            .contains("Azure OpenAI base URL is required"));
        assert!(
            resolve_azure_config(&m, &env_of(&[("AZURE_OPENAI_BASE_URL", "not a url")]))
                .unwrap_err()
                .starts_with("Invalid Azure OpenAI base URL")
        );
    }

    #[test]
    fn request_body() {
        let m = model("https://r.openai.azure.com");
        let tool = Tool {
            constrained_sampling: None,
            name: "bash".into(),
            description: "Run".into(),
            parameters: json!({"type":"object"}),
        };
        let foreign = AssistantMessage {
            content: vec![Content::ToolCall(ToolCall {
                id: "call_1|fc_1".into(),
                name: "bash".into(),
                arguments: json!({}),
                thought_signature: None,
                namespace: None,
                arguments_error: None,
            })],
            api: AZURE_OPENAI_RESPONSES_API.into(),
            provider: "azure".into(),
            model: "gpt-5".into(),
            stop_reason: StopReason::ToolUse,
            ..Default::default()
        };
        let ctx = normalize_context(
            "sys",
            &[tool],
            vec![
                Message::User(UserMessage::new("hi")),
                Message::Assistant(foreign),
                Message::ToolResult(ToolResultMessage {
                    tool_call_id: "call_1|fc_1".into(),
                    tool_name: "bash".into(),
                    content: vec![Content::text("ok")],
                    details: None,
                    is_error: false,
                    timestamp: 1,
                    duration_ms: None,
                }),
            ],
        );
        let mut o = opts();
        o.session_id = Some("s".repeat(80));
        o.reasoning = Some(ThinkingLevel::High);
        let req = build_request_with_env(&m, &ctx, &o, &env_of(&[])).unwrap();
        assert_eq!(
            req.url,
            "https://r.openai.azure.com/openai/v1/responses?api-version=v1"
        );
        assert_eq!(
            req.headers,
            vec![("api-key".to_string(), "azure-key".to_string())]
        );
        let b = &req.body;
        assert_eq!(b["model"], "gpt-5");
        assert_eq!(b["prompt_cache_key"].as_str().unwrap().len(), 64);
        assert_eq!(b["store"], false);
        assert_eq!(b["tools"][0]["strict"], false);
        assert_eq!(b["reasoning"], json!({"effort":"high","summary":"auto"}));
        assert_eq!(b["input"][0], json!({"role":"developer","content":"sys"}));
        // Azure keeps call_id|item_id pairs for its own tool calls.
        assert_eq!(b["input"][2]["id"], "fc_1");
        assert_eq!(b["input"][3]["call_id"], "call_1");

        let req = build_request_with_env(&m, &ctx, &opts(), &env_of(&[])).unwrap();
        assert_eq!(req.body["reasoning"], json!({"effort":"none"}));
        assert!(req.body.get("prompt_cache_key").is_none());

        let result = build_request_with_env(&m, &ctx, &StreamOptions::default(), &env_of(&[]));
        assert_eq!(
            result.err().as_deref(),
            Some("No API key for provider: azure")
        );
    }

    #[tokio::test]
    async fn streams_via_shared_responses_processing() {
        let body = sse_body(&[
            (
                "response.output_item.added",
                json!({"type":"response.output_item.added","output_index":0,"item":{"type":"message","id":"m1","content":[]}}),
            ),
            (
                "response.output_text.delta",
                json!({"type":"response.output_text.delta","output_index":0,"delta":"Hello"}),
            ),
            (
                "response.output_item.done",
                json!({"type":"response.output_item.done","output_index":0,"item":{"type":"message","id":"m1","content":[{"type":"output_text","text":"Hello"}]}}),
            ),
            (
                "response.completed",
                json!({"type":"response.completed","response":{"id":"r1","status":"completed","usage":{"input_tokens":10,"output_tokens":2,"total_tokens":12}}}),
            ),
        ]);
        let server = serve(Canned::sse(body)).await;
        let m = model(&server.base_url);
        let ctx = normalize_context("", &[], vec![Message::User(UserMessage::new("hi"))]);
        let (types, msg) = collect(AzureOpenAIResponsesProvider.stream(&m, &ctx, &opts())).await;
        assert_eq!(
            types,
            vec!["start", "text_start", "text_delta", "text_end", "done"]
        );
        assert_eq!(msg.text(), "Hello");
        assert_eq!(msg.usage.total_tokens, 12);
        let req = server.last();
        assert_eq!(req.path, "/responses?api-version=v1");
        assert_eq!(req.headers["api-key"], "azure-key");
        assert!(!req.headers.contains_key("authorization"));

        let server = serve(Canned::json(
            401,
            r#"{"error":{"code":"401","message":"Access denied due to invalid subscription key"}}"#,
        ))
        .await;
        let m = model(&server.base_url);
        let msg = AzureOpenAIResponsesProvider
            .stream(&m, &ctx, &opts())
            .result()
            .await;
        assert_eq!(msg.stop_reason, StopReason::Error);
        assert_eq!(
            msg.error_message.as_deref(),
            Some("HTTP 401: authentication failed")
        );
    }
}
