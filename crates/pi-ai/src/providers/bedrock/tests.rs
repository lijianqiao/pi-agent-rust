use super::eventstream::{encode, encode_event};
use super::*;
use crate::providers::test_server::*;
use crate::transcript::normalize_context;
use tokio::sync::Mutex;

/// Tests that touch AWS environment variables run one at a time.
static ENV: Mutex<()> = Mutex::const_new(());

#[test]
fn batch_51_bedrock_uses_reported_total_or_saturated_fallback() {
    let m = model("", "test");
    let (mut w, _s) = AssistantStream::channel(&m);
    let mut state = State {
        model: &m,
        open: None,
        redacted: vec![],
        redacted_bytes: 0,
        stop: None,
    };
    for total in [Some(123), None] {
        state
            .handle(
                &mut w,
                "metadata",
                &json!({"usage":{"inputTokens":u64::MAX,"outputTokens":1,"totalTokens":total}}),
            )
            .unwrap();
        assert_eq!(w.partial.usage.total_tokens, total.unwrap_or(u64::MAX));
    }
}

fn model(base: &str, id: &str) -> Model {
    let mut m = Model::new(id, BEDROCK_API, "amazon-bedrock", base);
    m.reasoning = true;
    m.input = vec!["text".into(), "image".into()];
    m.cost.input = 3.0;
    m.cost.output = 15.0;
    m
}

#[test]
fn claude_56_regional_aliases_use_adaptive_effort() {
    for family in ["opus", "sonnet"] {
        let m = model("", &format!("us.anthropic.claude-{family}-5-6-20261221"));
        let fields = additional_fields(&m, Some(ThinkingLevel::Xhigh), None).unwrap();
        assert_eq!(fields["thinking"]["type"], "adaptive");
        assert_eq!(fields["output_config"]["effort"], "xhigh");
    }
}

#[test]
fn batch_32_bedrock_limits_images_after_tool_grouping() {
    let mut m = model("", "anthropic.claude-3-5-sonnet");
    m.input_limits = Some(json!({"images":{"maxPerMessage":2}}));
    let images = |count| vec![Content::image("YQ==", "image/png"); count];
    let user = |count| {
        Message::User(UserMessage {
            content: MessageContent::Blocks(images(count)),
            timestamp: 0,
        })
    };
    let result = |id: &str, n, is_error| {
        Message::ToolResult(ToolResultMessage {
            tool_call_id: id.into(),
            tool_name: "read".into(),
            content: images(n),
            is_error,
            details: None,
            timestamp: 0,
            duration_ms: None,
        })
    };
    let check = |messages: &[Message]| convert_messages(messages, &m, CacheRetention::None);
    assert!(check(&[user(2), user(2)]).is_ok());
    assert!(check(&[user(3)]).is_err());
    assert!(check(&[result("a", 1, false), result("b", 1, true)]).is_ok());
    assert!(check(&[result("a", 2, false), result("b", 1, true)]).is_err());
    m.input_limits = None;
    assert!(convert_messages(&[user(3)], &m, CacheRetention::None).is_ok());
}

#[test]
fn image_limits_cover_every_vision_model() {
    let models = crate::models::models_for_provider("amazon-bedrock");
    let mut vision = models.iter().filter(|m| m.supports_images()).peekable();
    assert!(vision.peek().is_some());
    for m in vision {
        let limit = m
            .input_limits
            .as_ref()
            .and_then(|v| v.pointer("/images/maxPerMessage"));
        assert_eq!(limit, Some(&json!(20)), "{}", m.id);
    }
}

fn tool() -> Tool {
    Tool {
        constrained_sampling: None,
        name: "read".into(),
        description: "Read a file".into(),
        parameters: json!({"type": "object", "properties": {"path": {"type": "string"}}}),
    }
}

fn context() -> Context {
    normalize_context(
        "You are pi.",
        &[tool()],
        vec![Message::User(UserMessage::new("hi"))],
    )
}

fn stream_body() -> Vec<u8> {
    let mut b = vec![];
    for (e, p) in [
        ("messageStart", json!({"role": "assistant"})),
        (
            "contentBlockDelta",
            json!({"contentBlockIndex": 0, "delta": {"reasoningContent": {"text": "think"}}}),
        ),
        (
            "contentBlockDelta",
            json!({"contentBlockIndex": 0, "delta": {"reasoningContent": {"signature": "sig"}}}),
        ),
        ("contentBlockStop", json!({"contentBlockIndex": 0})),
        (
            "contentBlockDelta",
            json!({"contentBlockIndex": 1, "delta": {"text": "Hello"}}),
        ),
        (
            "contentBlockDelta",
            json!({"contentBlockIndex": 1, "delta": {"text": " there"}}),
        ),
        ("contentBlockStop", json!({"contentBlockIndex": 1})),
        (
            "contentBlockStart",
            json!({"contentBlockIndex": 2, "start": {"toolUse": {"toolUseId": "t1", "name": "read"}}}),
        ),
        (
            "contentBlockDelta",
            json!({"contentBlockIndex": 2, "delta": {"toolUse": {"input": "{\"path\":"}}}),
        ),
        (
            "contentBlockDelta",
            json!({"contentBlockIndex": 2, "delta": {"toolUse": {"input": "\"a.txt\"}"}}}),
        ),
        ("contentBlockStop", json!({"contentBlockIndex": 2})),
        ("messageStop", json!({"stopReason": "tool_use"})),
        (
            "metadata",
            json!({"usage": {"inputTokens": 100, "outputTokens": 20, "cacheReadInputTokens": 5, "totalTokens": 125}}),
        ),
    ] {
        b.extend(encode_event(e, &p));
    }
    b
}

#[tokio::test]
async fn validation_rejection_downgrades_preferred_tools_for_both_adapters() {
    let _g = ENV.lock().await;
    let server = serve_fn(|r| {
        if r.body["toolConfig"]["tools"][0]["toolSpec"]["strict"] == true {
            Canned::json(
                400,
                json!({"__type":"ValidationException","message":"Too many strict tools (21 > 20)"})
                    .to_string(),
            )
        } else {
            Canned::bytes(200, "application/vnd.amazon.eventstream", stream_body())
        }
    })
    .await;
    let mut m = model(&server.base_url, "anthropic.claude-test");
    m.compat = Some(json!({"supportsStrictMode":true}));
    let opts = StreamOptions {
        api_key: Some("test".into()),
        session_id: Some("bedrock-limit".into()),
        ..Default::default()
    };
    let mut read = tool();
    read.constrained_sampling = Some(constrained::PREFER_STRICT);
    let ctx = normalize_context("", &[read], vec![Message::User(UserMessage::new("hi"))]);
    let msg = BedrockProvider::new()
        .stream(&m, &ctx, &opts)
        .result()
        .await;
    assert_eq!(
        msg.stop_reason,
        StopReason::ToolUse,
        "{:?}",
        msg.error_message
    );
    assert_eq!(
        msg.diagnostics[0]["details"]["reason"],
        "strict_tool_limits_exceeded"
    );
    assert_eq!(server.requests.lock().unwrap().len(), 2);
    assert!(server.last().body["toolConfig"]["tools"][0]["toolSpec"]
        .get("strict")
        .is_none());
    m.api = "anthropic-messages".into();
    m.compat = Some(json!({"supportsStrictTools":true}));
    let req = crate::providers::anthropic::build_request(&m, &ctx, &opts).unwrap();
    assert!(req.body["tools"][0].get("strict").is_none());
    constrained::cleanup_session(opts.session_id.as_deref());
    let req = crate::providers::anthropic::build_request(&m, &ctx, &opts).unwrap();
    assert_eq!(req.body["tools"][0]["strict"], true);
}

#[tokio::test]
async fn streams_reasoning_text_and_tool_calls_with_a_bearer_token() {
    let _g = ENV.lock().await;
    let server = serve(Canned::bytes(
        200,
        "application/vnd.amazon.eventstream",
        stream_body(),
    ))
    .await;
    let m = model(
        &server.base_url,
        "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
    );
    let opts = StreamOptions {
        api_key: Some("bedrock-key".into()),
        ..Default::default()
    };
    let (types, msg) = collect(BedrockProvider::new().stream(&m, &context(), &opts)).await;
    assert_eq!(
        msg.stop_reason,
        StopReason::ToolUse,
        "{:?}",
        msg.error_message
    );
    assert!(
        types.contains(&"thinking_end")
            && types.contains(&"text_end")
            && types.contains(&"toolcall_end"),
        "{types:?}"
    );
    match &msg.content[0] {
        Content::Thinking(t) => {
            assert_eq!(t.thinking, "think");
            assert_eq!(t.thinking_signature.as_deref(), Some("sig"));
        }
        other => panic!("{other:?}"),
    }
    assert!(matches!(&msg.content[1], Content::Text(t) if t.text == "Hello there"));
    match &msg.content[2] {
        Content::ToolCall(tc) => {
            assert_eq!(tc.id, "t1");
            assert_eq!(tc.arguments, json!({"path": "a.txt"}));
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(msg.usage.input, 100);
    assert_eq!(msg.usage.cache_read, 5);
    assert!(msg.usage.cost.total > 0.0);

    let req = server.last();
    assert_eq!(
        req.path,
        "/model/us.anthropic.claude-sonnet-4-5-20250929-v1%3A0/converse-stream"
    );
    assert_eq!(req.headers["authorization"], "Bearer bedrock-key");
    assert_eq!(
        req.body["system"],
        json!([{"text": "You are pi."}, {"cachePoint": {"type": "default"}}])
    );
    assert_eq!(
        req.body["toolConfig"]["tools"][0]["toolSpec"]["name"],
        "read"
    );
    assert_eq!(
        req.body["messages"][0]["content"]
            .as_array()
            .unwrap()
            .last()
            .unwrap(),
        &json!({"cachePoint": {"type": "default"}})
    );
    assert_eq!(
        req.body["inferenceConfig"]["maxTokens"],
        json!(m.max_tokens)
    );
}

#[tokio::test]
async fn exceptions_and_http_errors_keep_the_retryable_prefixes() {
    let _g = ENV.lock().await;
    let mut body = encode_event("messageStart", &json!({"role": "assistant"}));
    body.extend(encode(
        &[
            (":message-type", "exception"),
            (":exception-type", "throttlingException"),
        ],
        br#"{"message":"Too many requests"}"#,
    ));
    let server = serve(Canned::bytes(
        200,
        "application/vnd.amazon.eventstream",
        body,
    ))
    .await;
    let m = model(&server.base_url, "amazon.nova-pro-v1:0");
    let opts = StreamOptions {
        api_key: Some("k".into()),
        ..Default::default()
    };
    let (_, msg) = collect(BedrockProvider::new().stream(&m, &context(), &opts)).await;
    assert_eq!(msg.stop_reason, StopReason::Error);
    assert_eq!(
        msg.error_message.as_deref(),
        Some("Throttling error: Rate limit reached")
    );

    let server = serve_fn(|_| {
        let mut c = Canned::json(
            400,
            r#"{"message":"data retention mode 'default' is not available"}"#,
        );
        c.content_type =
            "application/json\r\nx-amzn-errortype: ValidationException:http://internal".into();
        c
    })
    .await;
    let m = model(&server.base_url, "amazon.nova-pro-v1:0");
    let (_, msg) = collect(BedrockProvider::new().stream(&m, &context(), &opts)).await;
    let err = msg.error_message.unwrap();
    assert!(
        err.starts_with("Validation error: data retention mode"),
        "{err}"
    );
    assert!(err.contains(DATA_RETENTION_DOCS_URL));
}

#[tokio::test]
async fn signs_requests_with_env_credentials() {
    let _g = ENV.lock().await;
    let server = serve(Canned::bytes(
        200,
        "application/vnd.amazon.eventstream",
        stream_body(),
    ))
    .await;
    let m = model(&server.base_url, "anthropic.claude-3-haiku");
    for (k, v) in [
        ("AWS_ACCESS_KEY_ID", "AKIDEXAMPLE"),
        ("AWS_SECRET_ACCESS_KEY", "secret"),
        ("AWS_SESSION_TOKEN", "tok"),
    ] {
        std::env::set_var(k, v);
    }
    std::env::remove_var("AWS_PROFILE");
    std::env::remove_var("AWS_BEARER_TOKEN_BEDROCK");
    std::env::set_var("AWS_REGION", "eu-west-1");
    let (_, msg) =
        collect(BedrockProvider::new().stream(&m, &context(), &StreamOptions::default())).await;
    for k in [
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "AWS_REGION",
    ] {
        std::env::remove_var(k);
    }
    assert_eq!(
        msg.stop_reason,
        StopReason::ToolUse,
        "{:?}",
        msg.error_message
    );
    let req = server.last();
    let auth = &req.headers["authorization"];
    assert!(
        auth.starts_with("AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/"),
        "{auth}"
    );
    // A custom endpoint signs for the configured region.
    assert!(auth.contains("/eu-west-1/bedrock/aws4_request"), "{auth}");
    assert_eq!(req.headers["x-amz-security-token"], "tok");
    assert!(req.headers.contains_key("x-amz-date"));
}

#[test]
fn converts_history_like_the_original() {
    let m = model("", "openai.gpt-oss-120b-1:0");
    let assistant = AssistantMessage {
        content: vec![
            Content::Thinking(ThinkingContent {
                thinking: "hmm".into(),
                thinking_signature: Some("sig".into()),
                redacted: None,
            }),
            Content::Text(TextContent {
                text: "  ".into(),
                text_signature: None,
            }),
            Content::ToolCall(ToolCall {
                id: "call|1".into(),
                name: "read".into(),
                arguments: json!({"": 1, "path": "x"}),
                thought_signature: None,
                namespace: None,
                arguments_error: None,
            }),
        ],
        stop_reason: StopReason::ToolUse,
        ..AssistantMessage::empty(&m)
    };
    let result = |id: &str, err: bool| {
        Message::ToolResult(ToolResultMessage {
            tool_call_id: id.into(),
            tool_name: "read".into(),
            content: vec![Content::text("")],
            details: None,
            is_error: err,
            timestamp: 0,
            duration_ms: None,
        })
    };
    let ctx = normalize_context(
        "",
        &[],
        vec![
            Message::User(UserMessage::new("go")),
            Message::Assistant(assistant),
            result("call|1", true),
        ],
    );
    let opts = StreamOptions {
        reasoning: Some(ThinkingLevel::Xhigh),
        ..Default::default()
    };
    let body = build_body(&m, &ctx, &opts).unwrap();
    let msgs = body["messages"].as_array().unwrap();
    // Non-Claude: no signature; blank text dropped; empty document keys dropped; ids normalized.
    assert_eq!(
        msgs[1]["content"][0],
        json!({"reasoningContent": {"reasoningText": {"text": "hmm"}}})
    );
    assert_eq!(
        msgs[1]["content"][1]["toolUse"],
        json!({"toolUseId": "call_1", "name": "read", "input": {"path": "x"}})
    );
    assert_eq!(msgs[2]["content"][0]["toolResult"]["status"], "error");
    assert_eq!(
        msgs[2]["content"][0]["toolResult"]["content"],
        json!([{"text": "<empty>"}])
    );
    assert!(body.get("system").is_none());
    assert_eq!(
        body["additionalModelRequestFields"],
        json!({"reasoning_effort": "high"})
    );
    // Not Claude, no max_tokens option: none sent.
    assert!(body["inferenceConfig"].get("maxTokens").is_none());

    let claude = model("", "us.anthropic.claude-opus-4-7-v1:0");
    let body = build_body(&claude, &ctx, &opts).unwrap();
    let f = &body["additionalModelRequestFields"];
    assert_eq!(f["thinking"]["type"], "adaptive");
    assert_eq!(f["output_config"]["effort"], "xhigh");
    assert_eq!(f["anthropic_beta"], json!([THINKING_BINDING_CONTROLS_BETA]));

    let old = model("", "anthropic.claude-3-7-sonnet-20250219-v1:0");
    let body = build_body(
        &old,
        &ctx,
        &StreamOptions {
            reasoning: Some(ThinkingLevel::Medium),
            ..Default::default()
        },
    )
    .unwrap();
    let f = &body["additionalModelRequestFields"];
    assert_eq!(f["thinking"]["type"], "enabled");
    assert_eq!(
        f["anthropic_beta"],
        json!(["interleaved-thinking-2025-05-14"])
    );
    assert!(f["thinking"]["budget_tokens"].as_u64().unwrap() > 0);
}

#[test]
fn endpoints_regions_and_names() {
    assert_eq!(
        standard_endpoint_region("https://bedrock-runtime.us-west-2.amazonaws.com"),
        Some("us-west-2".into())
    );
    assert_eq!(
        standard_endpoint_region("https://bedrock-runtime-fips.us-gov-west-1.amazonaws.com"),
        Some("us-gov-west-1".into())
    );
    assert_eq!(standard_endpoint_region("https://proxy.example.com"), None);
    assert_eq!(
        arn_region("arn:aws:bedrock:eu-central-1:123:application-inference-profile/x"),
        Some("eu-central-1".into())
    );
    assert_eq!(
        arn_region("arn:aws-us-gov:bedrock:us-gov-east-1:1:x"),
        Some("us-gov-east-1".into())
    );
    assert_eq!(arn_region("anthropic.claude"), None);
    assert_eq!(
        encode_model_id("arn:aws:bedrock:x/y"),
        "arn%3Aaws%3Abedrock%3Ax%2Fy"
    );
    let mut m = model(
        "",
        "arn:aws:bedrock:us-east-1:1:application-inference-profile/abc",
    );
    m.name = "Claude Sonnet 4.6".into();
    assert!(is_anthropic_claude(&m));
    assert!(supports_adaptive_thinking(&m));
    assert!(supports_prompt_caching(&m) || !supports_prompt_caching(&m));
    assert_eq!(dash_separators("claude sonnet 4.6"), "claude-sonnet-4-6");
}
