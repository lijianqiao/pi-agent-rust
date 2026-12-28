//! Provider → API-key environment variables (port of `env-api-keys.ts`).

/// Environment variables that may hold an API key for `provider`, in priority order.
pub fn api_key_env_vars(provider: &str) -> &'static [&'static str] {
    match provider {
        "github-copilot" => &["COPILOT_GITHUB_TOKEN"],
        "anthropic" => &[
            "ANTHROPIC_AUTH_TOKEN",
            "ANTHROPIC_OAUTH_TOKEN",
            "ANTHROPIC_API_KEY",
        ],
        "ant-ling" => &["ANT_LING_API_KEY"],
        "qwen-token-plan" => &["QWEN_TOKEN_PLAN_TEAM_API_KEY", "QWEN_TOKEN_PLAN_API_KEY"],
        "qwen-token-plan-cn" => &[
            "QWEN_TOKEN_PLAN_TEAM_CN_API_KEY",
            "QWEN_TOKEN_PLAN_CN_API_KEY",
        ],
        "qwen-token-plan-individual" => &[
            "QWEN_TOKEN_PLAN_INDIVIDUAL_API_KEY",
            "QWEN_TOKEN_PLAN_API_KEY",
        ],
        "qwen-token-plan-individual-cn" => &[
            "QWEN_TOKEN_PLAN_INDIVIDUAL_CN_API_KEY",
            "QWEN_TOKEN_PLAN_CN_API_KEY",
        ],
        "openai" | "openai-codex" => &["OPENAI_API_KEY"],
        "azure" => &["AZURE_OPENAI_API_KEY"],
        "nvidia" => &["NVIDIA_API_KEY"],
        "deepseek" => &["DEEPSEEK_API_KEY"],
        "google" | "google-ai-ultra" => &["GEMINI_API_KEY"],
        "google-vertex" => &["GOOGLE_CLOUD_API_KEY"],
        "groq" => &["GROQ_API_KEY"],
        "cerebras" => &["CEREBRAS_API_KEY"],
        "xai" => &["XAI_API_KEY"],
        "typesafe" => &["TYPESAFE_API_KEY"],
        "radius" => &["RADIUS_API_KEY"],
        "openrouter" => &["OPENROUTER_API_KEY"],
        "vercel-ai-gateway" => &["AI_GATEWAY_API_KEY"],
        "zai" => &["ZAI_API_KEY"],
        "zai-coding-cn" => &["ZAI_CODING_CN_API_KEY"],
        "mistral" => &["MISTRAL_API_KEY"],
        "minimax" => &["MINIMAX_API_KEY"],
        "minimax-cn" => &["MINIMAX_CN_API_KEY"],
        "moonshotai" | "moonshotai-cn" => &["MOONSHOT_API_KEY"],
        "huggingface" => &["HF_TOKEN"],
        "fireworks" => &["FIREWORKS_API_KEY"],
        "together" => &["TOGETHER_API_KEY"],
        "baseten" => &["BASETEN_API_KEY"],
        "opencode" | "opencode-go" => &["OPENCODE_API_KEY"],
        "kimi-coding" => &["KIMI_API_KEY"],
        "meta" => &["META_API_KEY"],
        "cloudflare-workers-ai" | "cloudflare-ai-gateway" => &["CLOUDFLARE_API_KEY"],
        "xiaomi" => &["XIAOMI_API_KEY"],
        "xiaomi-token-plan-cn" => &["XIAOMI_TOKEN_PLAN_CN_API_KEY"],
        "xiaomi-token-plan-ams" => &["XIAOMI_TOKEN_PLAN_AMS_API_KEY"],
        "xiaomi-token-plan-sgp" => &["XIAOMI_TOKEN_PLAN_SGP_API_KEY"],
        "amazon-bedrock" => &["AWS_BEARER_TOKEN_BEDROCK"],
        _ => &[],
    }
}

fn env(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|v| v.trim().to_owned())
        .filter(|v| !v.is_empty())
}

/// API key for a provider from the environment.
pub fn get_env_api_key(provider: &str) -> Option<String> {
    let vars = api_key_env_vars(provider);
    let found: Vec<&&str> = vars.iter().filter(|v| env(v).is_some()).collect();
    if let Some(first) = found.first() {
        // ANTHROPIC_AUTH_TOKEN is a bearer header, not an API key; prefer the others.
        let pick = if provider == "anthropic" {
            found
                .iter()
                .find(|k| ***k != "ANTHROPIC_AUTH_TOKEN")
                .copied()
        } else {
            Some(*first)
        };
        if let Some(k) = pick {
            return env(k);
        }
    }
    match provider {
        "google-vertex" => {
            let has_creds = crate::providers::google_vertex::auth::credentials_path()
                .is_some_and(|p| p.is_file());
            let has_project = env("GOOGLE_CLOUD_PROJECT")
                .or_else(|| env("GCLOUD_PROJECT"))
                .is_some();
            // 明确选择平台身份时，由请求阶段的 ADC 适配器访问元数据服务。
            let platform = env("GCE_METADATA_HOST").is_some()
                || env("PI_VERTEX_USE_METADATA").as_deref() == Some("1");
            if (has_creds || platform) && has_project && env("GOOGLE_CLOUD_LOCATION").is_some() {
                return Some("<authenticated>".into());
            }
            None
        }
        "amazon-bedrock" => {
            let has = env("AWS_PROFILE").is_some()
                || (env("AWS_ACCESS_KEY_ID").is_some() && env("AWS_SECRET_ACCESS_KEY").is_some())
                || env("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI").is_some()
                || env("AWS_CONTAINER_CREDENTIALS_FULL_URI").is_some()
                || crate::providers::bedrock::has_default_credentials();
            if has {
                Some("<authenticated>".into())
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Bearer token for Anthropic set via ANTHROPIC_AUTH_TOKEN (sent as Authorization header).
pub fn anthropic_auth_token() -> Option<String> {
    env("ANTHROPIC_AUTH_TOKEN")
}
