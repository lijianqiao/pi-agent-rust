//! Model reference resolution, `--models` scoping and initial model selection
//! (port of `core/model-resolver.ts`).

use crate::model_registry::ModelRegistry;
use pi_ai::{Model, ThinkingLevel};
use std::collections::BTreeSet;

pub const DEFAULT_THINKING_LEVEL: ThinkingLevel = ThinkingLevel::Medium;

/// Default chat model per provider (ordered: earlier providers win in `find_initial_model`).
pub const DEFAULT_MODEL_PER_PROVIDER: &[(&str, &str)] = &[
    ("amazon-bedrock", "us.anthropic.claude-opus-5-5"),
    ("ant-ling", "Ling-3.1-flash"),
    ("anthropic", "claude-opus-5-5"),
    ("openai", "gpt-6.2-sol"),
    ("azure", "gpt-6.2-sol"),
    ("openai-codex", "gpt-6.2-sol"),
    ("radius", "deepseek-v4.1-flash"),
    ("nvidia", "nvidia/nemotron-3.5-super-vl-120b-a12b"),
    ("deepseek", "deepseek-v4-pro"),
    ("google", "gemini-4-argon"),
    ("google-vertex", "gemini-4-argon"),
    ("google-ai-ultra", "gemini-helium"),
    ("github-copilot", "gpt-6.1-sol"),
    ("openrouter", "moonshotai/kimi-k2.7-code"),
    ("vercel-ai-gateway", "zai/glm-5.3"),
    ("xai", "grok-4.7"),
    ("groq", "openai/gpt-oss-120b"),
    ("cerebras", "gpt-oss-120b"),
    ("zai", "glm-5.3"),
    ("zai-coding-cn", "glm-5.3"),
    ("mistral", "mistral-medium-latest"),
    ("minimax", "MiniMax-M3"),
    ("minimax-cn", "MiniMax-M3"),
    ("moonshotai", "kimi-k2.7-code"),
    ("moonshotai-cn", "kimi-k2.7-code"),
    ("huggingface", "moonshotai/Kimi-K2.7-Code"),
    ("fireworks", "accounts/fireworks/models/kimi-k3"),
    ("together", "moonshotai/Kimi-K3"),
    ("baseten", "zai-org/GLM-5.3"),
    ("opencode", "kimi-k3.1-pro"),
    ("opencode-go", "kimi-k3.1-pro"),
    ("kimi-coding", "kimi-for-coding"),
    ("meta", "muse-spark-1.3"),
    ("cloudflare-workers-ai", "@cf/zai-org/glm-5.3"),
    ("cloudflare-ai-gateway", "workers-ai/@cf/zai-org/glm-5.3"),
    ("qwen-token-plan", "qwen3.8-max"),
    ("qwen-token-plan-cn", "qwen3.8-max"),
    ("qwen-token-plan-individual", "qwen3.8-max"),
    ("qwen-token-plan-individual-cn", "qwen3.8-max"),
    ("xiaomi", "mimo-v2.6-pro"),
    ("xiaomi-token-plan-cn", "mimo-v2.6-pro"),
    ("xiaomi-token-plan-ams", "mimo-v2.6-pro"),
    ("xiaomi-token-plan-sgp", "mimo-v2.6-pro"),
];

pub fn default_model_for(provider: &str) -> Option<&'static str> {
    DEFAULT_MODEL_PER_PROVIDER
        .iter()
        .find(|(p, _)| *p == provider)
        .map(|(_, m)| *m)
}

#[derive(Debug, Clone, PartialEq)]
pub struct ScopedModel {
    pub model: Model,
    pub thinking_level: Option<ThinkingLevel>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ThinkingSuffix {
    None,
    Strict,
    Lenient,
}

pub struct ModelReferenceRequest<'a> {
    pub text: &'a str,
    pub provider: Option<&'a str>,
    pub thinking_suffix: ThinkingSuffix,
    pub fuzzy: bool,
}

#[derive(Debug, Clone)]
pub struct ModelReferenceTarget {
    pub provider: String,
    pub provider_models: Vec<Model>,
    pub model_text: String,
    pub model_id: String,
    pub thinking_level: Option<ThinkingLevel>,
}

#[derive(Debug, Clone)]
#[allow(
    clippy::large_enum_variant,
    reason = "Keep the public enum payload types stable"
)]
pub enum ModelReferenceResult {
    Resolved {
        model: Model,
        thinking_level: Option<ThinkingLevel>,
        warning: Option<String>,
    },
    Ambiguous {
        candidates: Vec<Model>,
        usable_count: usize,
        thinking_level: Option<ThinkingLevel>,
        warning: Option<String>,
    },
    NotFound {
        target: Option<ModelReferenceTarget>,
    },
}

use ModelReferenceResult as R;

fn split_thinking_suffix(text: &str) -> Option<(String, ThinkingLevel)> {
    let i = text.rfind(':')?;
    let level = ThinkingLevel::ALL
        .iter()
        .copied()
        .find(|l| l.as_str() == &text[i + 1..])?;
    Some((text[..i].to_string(), level))
}

fn split_provider_prefix(text: &str, models: &[Model]) -> Option<(String, String)> {
    let lower = text.to_lowercase();
    let mut best: Option<(String, String)> = None;
    for m in models {
        let prefix = m.provider.trim().to_lowercase();
        if prefix.is_empty()
            || best
                .as_ref()
                .map(|(p, _)| p.len() >= m.provider.len())
                .unwrap_or(false)
        {
            continue;
        }
        let Some(rel) = lower.get(prefix.len()..).and_then(|s| s.find('/')) else {
            continue;
        };
        let slash = prefix.len() + rel;
        if lower[..slash].trim() != prefix {
            continue;
        }
        let model_text = text[slash + 1..].trim();
        if !model_text.is_empty() {
            best = Some((m.provider.clone(), model_text.to_string()));
        }
    }
    best
}

fn provider_set(ms: &[Model]) -> BTreeSet<String> {
    ms.iter().map(|m| m.provider.clone()).collect()
}

fn fuzzy_matches(text: &str, models: &[Model]) -> Vec<Model> {
    let l = text.to_lowercase();
    models
        .iter()
        .filter(|m| m.id.to_lowercase().contains(&l) || m.name.to_lowercase().contains(&l))
        .cloned()
        .collect()
}

fn is_alias(id: &str) -> bool {
    if id.ends_with("-latest") {
        return true;
    }
    // Not ending in -YYYYMMDD.
    let b = id.as_bytes();
    !(b.len() >= 9 && b[b.len() - 9] == b'-' && b[b.len() - 8..].iter().all(|c| c.is_ascii_digit()))
}

/// Prefer aliases over dated ids, then the lexicographically greatest id.
fn best_fuzzy_match(matches: &[Model]) -> Option<Model> {
    let aliases: Vec<&Model> = matches.iter().filter(|m| is_alias(&m.id)).collect();
    let pool: Vec<&Model> = if aliases.is_empty() {
        matches.iter().collect()
    } else {
        aliases
    };
    pool.into_iter().max_by(|a, b| a.id.cmp(&b.id)).cloned()
}

fn select_fuzzy(
    matches: Vec<Model>,
    usable: &dyn Fn(&str) -> bool,
) -> Option<ModelReferenceResult> {
    if matches.is_empty() {
        return None;
    }
    let multi = provider_set(&matches).len() > 1;
    let usable_matches: Vec<Model> = if multi {
        matches
            .iter()
            .filter(|m| usable(&m.provider))
            .cloned()
            .collect()
    } else {
        vec![]
    };
    let pool = if usable_matches.is_empty() {
        matches
    } else {
        usable_matches.clone()
    };
    let best = best_fuzzy_match(&pool)?;
    let tied: Vec<Model> = pool.iter().filter(|m| m.id == best.id).cloned().collect();
    if provider_set(&tied).len() == 1 {
        return Some(R::Resolved {
            model: best,
            thinking_level: None,
            warning: None,
        });
    }
    let usable_count = if usable_matches.is_empty() {
        0
    } else {
        tied.len()
    };
    Some(R::Ambiguous {
        candidates: tied,
        usable_count,
        thinking_level: None,
        warning: None,
    })
}

fn select_reference(
    text: &str,
    pool: &[Model],
    fuzzy: bool,
    usable: &dyn Fn(&str) -> bool,
) -> Option<ModelReferenceResult> {
    let lower = text.to_lowercase();
    let raw: Vec<Model> = pool
        .iter()
        .filter(|m| m.id.to_lowercase() == lower)
        .cloned()
        .collect();
    let mut named: Option<Model> = None;
    if let Some((prov, mt)) = split_provider_prefix(text, pool) {
        let pm: Vec<Model> = pool
            .iter()
            .filter(|m| m.provider == prov)
            .cloned()
            .collect();
        let lmt = mt.to_lowercase();
        named = pm
            .iter()
            .find(|m| m.id.to_lowercase() == lmt)
            .cloned()
            .or_else(|| raw.iter().find(|m| m.provider == prov).cloned())
            .or_else(|| {
                if fuzzy {
                    best_fuzzy_match(&fuzzy_matches(&mt, &pm))
                } else {
                    None
                }
            });
    }
    let others: Vec<Model> = raw
        .iter()
        .filter(|m| Some(*m) != named.as_ref())
        .cloned()
        .collect();
    let mut candidates = vec![];
    if let Some(n) = &named {
        candidates.push(n.clone());
    }
    candidates.extend(others.iter().cloned());
    if candidates.is_empty() {
        return None;
    }
    if provider_set(&candidates).len() == 1 {
        return Some(R::Resolved {
            model: candidates[0].clone(),
            thinking_level: None,
            warning: None,
        });
    }
    if let Some(n) = &named {
        if usable(&n.provider) {
            return Some(R::Resolved {
                model: n.clone(),
                thinking_level: None,
                warning: None,
            });
        }
    }
    let usable_others: Vec<Model> = others
        .iter()
        .filter(|m| usable(&m.provider))
        .cloned()
        .collect();
    if usable_others.len() == 1 {
        return Some(R::Resolved {
            model: usable_others[0].clone(),
            thinking_level: None,
            warning: None,
        });
    }
    if usable_others.is_empty() {
        if let Some(n) = named {
            return Some(R::Resolved {
                model: n,
                thinking_level: None,
                warning: None,
            });
        }
    }
    Some(R::Ambiguous {
        candidates,
        usable_count: usable_others.len(),
        thinking_level: None,
        warning: None,
    })
}

fn with_thinking(
    r: ModelReferenceResult,
    level: Option<ThinkingLevel>,
    warning: Option<String>,
) -> ModelReferenceResult {
    match r {
        R::Resolved { model, .. } => R::Resolved {
            model,
            thinking_level: level,
            warning,
        },
        R::Ambiguous {
            candidates,
            usable_count,
            ..
        } => R::Ambiguous {
            candidates,
            usable_count,
            thinking_level: level,
            warning,
        },
        nf => nf,
    }
}

fn warning_of(r: &ModelReferenceResult) -> Option<&String> {
    match r {
        R::Resolved { warning, .. } | R::Ambiguous { warning, .. } => warning.as_ref(),
        _ => None,
    }
}

fn resolve_text(
    text: &str,
    req: &ModelReferenceRequest,
    pool: &[Model],
    usable: &dyn Fn(&str) -> bool,
) -> ModelReferenceResult {
    if let Some(r) = select_reference(text, pool, req.fuzzy, usable) {
        return r;
    }
    if req.fuzzy {
        if let Some(r) = select_fuzzy(fuzzy_matches(text, pool), usable) {
            return r;
        }
    }
    if req.thinking_suffix == ThinkingSuffix::None {
        return R::NotFound { target: None };
    }
    if let Some((base, level)) = split_thinking_suffix(text) {
        let inner = resolve_text(&base, req, pool, usable);
        if matches!(inner, R::NotFound { .. }) {
            return inner;
        }
        let has_warning = warning_of(&inner).is_some();
        let w = warning_of(&inner).cloned();
        return with_thinking(inner, if has_warning { None } else { Some(level) }, w);
    }
    if req.thinking_suffix == ThinkingSuffix::Strict {
        return R::NotFound { target: None };
    }
    let Some(colon) = text.rfind(':') else {
        return R::NotFound { target: None };
    };
    let suffix = &text[colon + 1..];
    let inner = resolve_text(&text[..colon], req, pool, usable);
    if matches!(inner, R::NotFound { .. }) {
        return inner;
    }
    with_thinking(
        inner,
        None,
        Some(format!(
            "Invalid thinking level \"{suffix}\" in pattern \"{text}\". Using default instead."
        )),
    )
}

/// Resolve `text` (`id`, `provider/id`, optional `:thinking`) against `models`.
pub fn resolve_model_reference(
    req: &ModelReferenceRequest,
    models: &[Model],
    usable: &dyn Fn(&str) -> bool,
) -> ModelReferenceResult {
    let text = req.text.trim();
    if text.is_empty() {
        return R::NotFound { target: None };
    }
    let constraint = req.provider.map(|p| p.to_lowercase());
    let pool: Vec<Model> = match &constraint {
        Some(c) => models
            .iter()
            .filter(|m| m.provider.to_lowercase() == *c)
            .cloned()
            .collect(),
        None => models.to_vec(),
    };
    let result = resolve_text(text, req, &pool, usable);
    if !matches!(result, R::NotFound { .. }) {
        return result;
    }
    let split = split_provider_prefix(text, &pool);
    let anchor = if constraint.is_some() {
        pool.first().cloned()
    } else {
        split
            .as_ref()
            .and_then(|(p, _)| pool.iter().find(|m| &m.provider == p).cloned())
    };
    let Some(anchor) = anchor else { return result };
    let model_text = split.map(|(_, t)| t).unwrap_or_else(|| text.to_string());
    let suffix = if req.thinking_suffix == ThinkingSuffix::None {
        None
    } else {
        split_thinking_suffix(&model_text)
    };
    let mut provider_models = vec![anchor.clone()];
    provider_models.extend(
        pool.iter()
            .filter(|m| m.provider == anchor.provider && **m != anchor)
            .cloned(),
    );
    R::NotFound {
        target: Some(ModelReferenceTarget {
            provider: anchor.provider.clone(),
            provider_models,
            model_id: suffix
                .as_ref()
                .map(|(b, _)| b.clone())
                .unwrap_or_else(|| model_text.clone()),
            thinking_level: suffix.map(|(_, l)| l),
            model_text,
        }),
    }
}

/// Exact `provider/id` or bare id lookup.
pub fn find_exact_model_reference_match(reference: &str, models: &[Model]) -> Option<Model> {
    match resolve_model_reference(
        &ModelReferenceRequest {
            text: reference,
            provider: None,
            thinking_suffix: ThinkingSuffix::None,
            fuzzy: false,
        },
        models,
        &|_| true,
    ) {
        R::Resolved { model, .. } => Some(model),
        _ => None,
    }
}

fn build_fallback_model(provider_models: &[Model], model_id: &str) -> Model {
    let base = default_model_for(&provider_models[0].provider)
        .and_then(|d| provider_models.iter().find(|m| m.id == d))
        .unwrap_or(&provider_models[0]);
    let mut m = base.clone();
    m.id = model_id.to_string();
    m.name = model_id.to_string();
    m
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelScopeDiagnostic {
    /// "no-match" | "invalid-thinking-level" | "ambiguous"
    pub code: &'static str,
    pub message: String,
    pub pattern: String,
}

/// Resolve `--models` / `enabledModels` patterns (globs allowed) to models.
pub fn resolve_model_scope(
    patterns: &[String],
    models: &[Model],
) -> (Vec<ScopedModel>, Vec<ModelScopeDiagnostic>) {
    let mut scoped: Vec<ScopedModel> = vec![];
    let mut diags = vec![];
    let add = |m: &Model, t: Option<ThinkingLevel>, scoped: &mut Vec<ScopedModel>| {
        if !scoped
            .iter()
            .any(|s| s.model.provider == m.provider && s.model.id == m.id)
        {
            scoped.push(ScopedModel {
                model: m.clone(),
                thinking_level: t,
            });
        }
    };
    let ambiguous = |p: &str, c: &[Model]| ModelScopeDiagnostic {
        code: "ambiguous",
        message: format!(
            "Pattern \"{p}\" matches several providers: {}. Use provider/id to choose one.",
            provider_set(c).into_iter().collect::<Vec<_>>().join(", ")
        ),
        pattern: p.to_string(),
    };
    let no_match = |p: &str| ModelScopeDiagnostic {
        code: "no-match",
        message: format!("No models match pattern \"{p}\""),
        pattern: p.to_string(),
    };
    for pattern in patterns {
        if pattern.contains('*') || pattern.contains('?') || pattern.contains('[') {
            let (glob, level) = match split_thinking_suffix(pattern) {
                Some((b, l)) => (b, Some(l)),
                None => (pattern.clone(), None),
            };
            let exact = resolve_model_reference(
                &ModelReferenceRequest {
                    text: &glob,
                    provider: None,
                    thinking_suffix: ThinkingSuffix::None,
                    fuzzy: false,
                },
                models,
                &|_| true,
            );
            let matches: Vec<Model> = match exact {
                R::Resolved { model, .. } => vec![model],
                R::Ambiguous { candidates, .. } => {
                    diags.push(ambiguous(pattern, &candidates));
                    candidates
                }
                R::NotFound { .. } => {
                    let g = globset::GlobBuilder::new(&glob)
                        .case_insensitive(true)
                        .build()
                        .map(|g| g.compile_matcher());
                    match g {
                        Ok(g) => models
                            .iter()
                            .filter(|m| {
                                g.is_match(format!("{}/{}", m.provider, m.id))
                                    || (!glob.split_once('/').is_some_and(|(p, _)| {
                                        models.iter().any(|model| model.provider == p)
                                    }) && g.is_match(&m.id))
                            })
                            .cloned()
                            .collect(),
                        Err(_) => vec![],
                    }
                }
            };
            if matches.is_empty() {
                diags.push(no_match(pattern));
            }
            for m in &matches {
                add(m, level, &mut scoped);
            }
            continue;
        }
        match resolve_model_reference(
            &ModelReferenceRequest {
                text: pattern,
                provider: None,
                thinking_suffix: ThinkingSuffix::Lenient,
                fuzzy: true,
            },
            models,
            &|_| true,
        ) {
            R::NotFound { .. } => diags.push(no_match(pattern)),
            R::Resolved {
                model,
                thinking_level,
                warning,
            } => {
                if let Some(w) = warning {
                    diags.push(ModelScopeDiagnostic {
                        code: "invalid-thinking-level",
                        message: w,
                        pattern: pattern.clone(),
                    });
                }
                add(&model, thinking_level, &mut scoped);
            }
            R::Ambiguous {
                candidates,
                thinking_level,
                warning,
                ..
            } => {
                if let Some(w) = warning {
                    diags.push(ModelScopeDiagnostic {
                        code: "invalid-thinking-level",
                        message: w,
                        pattern: pattern.clone(),
                    });
                }
                diags.push(ambiguous(pattern, &candidates));
                for m in &candidates {
                    add(m, thinking_level, &mut scoped);
                }
            }
        }
    }
    (scoped, diags)
}

#[derive(Debug, Clone, Default)]
pub struct ResolveCliModelResult {
    pub model: Option<Model>,
    pub thinking_level: Option<ThinkingLevel>,
    pub warning: Option<String>,
    pub error: Option<String>,
}

/// Resolve `--provider` / `--model` (fuzzy; unknown ids on a known provider become custom ids).
pub fn resolve_cli_model(
    cli_provider: Option<&str>,
    cli_model: Option<&str>,
    cli_thinking: Option<ThinkingLevel>,
    inline_api_key: bool,
    registry: &ModelRegistry,
) -> ResolveCliModelResult {
    let Some(cli_model) = cli_model else {
        return Default::default();
    };
    let err = |e: String| ResolveCliModelResult {
        error: Some(e),
        ..Default::default()
    };
    let models = registry.all();
    if models.is_empty() {
        return err(
            "No models available. Check your installation or add models to models.json.".into(),
        );
    }
    let provider = match cli_provider {
        Some(p) => match models
            .iter()
            .find(|m| m.provider.to_lowercase() == p.to_lowercase())
        {
            Some(m) => Some(m.provider.clone()),
            None => {
                return err(format!(
                    "Unknown provider \"{p}\". Use --list-models to see available providers/models."
                ));
            }
        },
        None => None,
    };
    let usable = |p: &str| {
        if inline_api_key {
            false
        } else {
            registry.has_configured_auth(p)
        }
    };
    let r = resolve_model_reference(
        &ModelReferenceRequest {
            text: cli_model,
            provider: provider.as_deref(),
            thinking_suffix: ThinkingSuffix::Strict,
            fuzzy: true,
        },
        &models,
        &usable,
    );
    match r {
        R::Resolved {
            model,
            thinking_level,
            warning,
        } => ResolveCliModelResult {
            model: Some(model),
            thinking_level,
            warning,
            error: None,
        },
        R::Ambiguous {
            candidates,
            usable_count,
            ..
        } => {
            let mut names: Vec<String> = candidates
                .iter()
                .map(|m| format!("{}/{}", m.provider, m.id))
                .collect();
            names.sort();
            let hint = if inline_api_key {
                "--api-key does not choose a provider."
            } else if usable_count == 0 {
                "No matching provider is authenticated."
            } else {
                "More than one matching provider is authenticated."
            };
            err(format!("Model \"{cli_model}\" is ambiguous across providers: {}. {hint} Use --provider or provider/model.", names.join(", ")))
        }
        R::NotFound { target: None } => err(format!(
            "Model \"{cli_model}\" not found. Use --list-models to see available models."
        )),
        R::NotFound { target: Some(t) } => {
            let model_id = if cli_thinking.is_some() {
                t.model_text.clone()
            } else {
                t.model_id.clone()
            };
            let fallback_thinking = if cli_thinking.is_some() {
                None
            } else {
                t.thinking_level
            };
            let mut m = build_fallback_model(&t.provider_models, &model_id);
            if cli_thinking
                .or(fallback_thinking)
                .map(|l| l != ThinkingLevel::Off)
                .unwrap_or(false)
            {
                m.reasoning = true;
            }
            ResolveCliModelResult {
                model: Some(m),
                thinking_level: fallback_thinking,
                warning: Some(format!(
                    "Model \"{model_id}\" not found for provider \"{}\". Using custom model id.",
                    t.provider
                )),
                error: None,
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct InitialModelResult {
    pub model: Option<Model>,
    pub thinking_level: ThinkingLevel,
}

/// 只在本次可用快照内选择，按提供商顺序逐个尝试推荐和静态默认。
fn provider_pick<'a>(
    available: &[&'a Model],
    registry: &ModelRegistry,
    allow_static: bool,
) -> Option<&'a Model> {
    let mut seen = BTreeSet::new();
    let providers = DEFAULT_MODEL_PER_PROVIDER
        .iter()
        .map(|(p, _)| *p)
        .chain(available.iter().map(|m| m.provider.as_str()));
    for provider in providers {
        if !seen.insert(provider) || !available.iter().any(|m| m.provider == provider) {
            continue;
        }
        let find = |id: &str| {
            available
                .iter()
                .copied()
                .find(|m| m.provider == provider && m.id == id)
        };
        if let Some(m) = registry
            .recommended_default_model_id(provider)
            .as_deref()
            .and_then(find)
        {
            return Some(m);
        }
        if allow_static {
            if let Some(m) = default_model_for(provider).and_then(find) {
                return Some(m);
            }
        }
    }
    None
}

/// 保留作用域的顺序和思考等级，推荐不能引入作用域外的模型。
pub(crate) fn pick_scoped_model<'a>(
    scoped: &'a [ScopedModel],
    provider: Option<&str>,
    id: Option<&str>,
    registry: &ModelRegistry,
    inline_key: bool,
) -> Option<&'a ScopedModel> {
    let first = scoped.first()?;
    let saved = scoped
        .iter()
        .find(|s| Some(s.model.provider.as_str()) == provider && Some(s.model.id.as_str()) == id);
    // 临时密钥沿用原来的目标（作用域内偏好，否则首项），推荐不得把密钥转交其他提供商。
    let target = inline_key.then(|| saved.unwrap_or(first).model.provider.as_str());
    let snapshot = if inline_key {
        vec![]
    } else {
        registry.available()
    };
    let available: BTreeSet<_> = snapshot.iter().map(|m| (&m.provider, &m.id)).collect();
    let eligible = |m: &Model| match target {
        Some(p) => m.provider == p,
        None => available.contains(&(&m.provider, &m.id)),
    };
    if let Some(s) = saved.filter(|s| eligible(&s.model)) {
        return Some(s);
    }
    let candidates: Vec<_> = scoped
        .iter()
        .map(|s| &s.model)
        .filter(|m| eligible(m))
        .collect();
    provider_pick(&candidates, registry, false)
        .and_then(|m| {
            scoped
                .iter()
                .find(|s| s.model.provider == m.provider && s.model.id == m.id)
        })
        .or_else(|| scoped.iter().find(|s| eligible(&s.model)))
        .or(Some(first))
}

/// 显式指定和恢复的模型由启动入口优先处理，此处不写入用户设置。
pub fn find_initial_model(
    scoped: &[ScopedModel],
    is_continuing: bool,
    default_provider: Option<&str>,
    default_model: Option<&str>,
    default_thinking: Option<ThinkingLevel>,
    per_model_thinking: &dyn Fn(&str, &str) -> Option<ThinkingLevel>,
    registry: &ModelRegistry,
) -> InitialModelResult {
    if let Some(s) = (!is_continuing)
        .then(|| pick_scoped_model(scoped, default_provider, default_model, registry, false))
        .flatten()
    {
        let t = s
            .thinking_level
            .or_else(|| per_model_thinking(&s.model.provider, &s.model.id))
            .or(default_thinking)
            .unwrap_or(DEFAULT_THINKING_LEVEL);
        return InitialModelResult {
            model: Some(s.model.clone()),
            thinking_level: t,
        };
    }
    let available = registry.available();
    let saved = available.iter().find(|m| {
        Some(m.provider.as_str()) == default_provider && Some(m.id.as_str()) == default_model
    });
    let model = saved
        .or_else(|| provider_pick(&available.iter().collect::<Vec<_>>(), registry, true))
        .or_else(|| available.first());
    let thinking_level = model
        .and_then(|m| per_model_thinking(&m.provider, &m.id))
        .or(default_thinking)
        .unwrap_or(DEFAULT_THINKING_LEVEL);
    InitialModelResult {
        model: model.cloned(),
        thinking_level,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recommended_default_precedence_and_no_persistence() {
        use crate::auth_storage::AuthStorage;
        use std::sync::Arc;
        struct Source(&'static str, &'static str);
        impl pi_ai::ProviderDefaultModel for Source {
            fn provider_id(&self) -> &str {
                self.0
            }
            fn default_model_id(&self) -> Option<String> {
                Some(self.1.into())
            }
        }
        let d = tempfile::tempdir().unwrap();
        let path = d.path().join("models.json");
        std::fs::write(&path, r#"{"providers":{"local-test":{"api":"openai-completions","baseUrl":"http://localhost","models":[{"id":"first"},{"id":"second"}]}}}"#).unwrap();
        let r = ModelRegistry::new(
            Arc::new(AuthStorage::in_memory(Default::default())),
            Some(path),
        );
        let p = "local-test";
        let scoped = ["first", "second"].map(|id| ScopedModel {
            model: r.find(p, id).unwrap(),
            thinking_level: Some(ThinkingLevel::High),
        });
        let pick = |saved| {
            find_initial_model(&scoped, false, Some(p), saved, None, &|_, _| None, &r)
                .model
                .unwrap()
                .id
        };
        r.set_provider_default_override(Arc::new(Source(p, "second")));
        let inline = pick_scoped_model(&scoped, None, None, &r, true).unwrap();
        assert_eq!(inline.model.id, "second");
        assert!(!r.has_configured_auth(p));
        assert_eq!(pick(Some("second")), "first");
        r.set_runtime_api_key(p, "test");
        let mut missing = scoped[0].clone();
        missing.model.provider = "missing-auth".into();
        let mixed = [missing, scoped[1].clone()];
        let choose = |inline| {
            pick_scoped_model(&mixed, Some("missing-auth"), Some("first"), &r, inline).unwrap()
        };
        assert_eq!(choose(false).model.provider, p);
        assert_eq!(choose(true).model.provider, "missing-auth");
        assert_eq!(pick(None), "second");
        assert_eq!(pick(Some("first")), "first");
        assert_eq!(
            pick_scoped_model(&scoped[..1], None, None, &r, false)
                .unwrap()
                .model
                .id,
            "first"
        );
        r.set_provider_default_override(Arc::new(Source(p, "unknown")));
        assert_eq!(pick(None), "first");
        let a = m("anthropic", default_model_for("anthropic").unwrap());
        let b = m("anthropic", "recommended");
        let c = m("radius", "later");
        r.set_provider_default_override(Arc::new(Source("radius", "later")));
        assert_eq!(provider_pick(&[&c, &a], &r, true), Some(&a));
        r.set_provider_default_override(Arc::new(Source("anthropic", "recommended")));
        assert_eq!(provider_pick(&[&a, &b], &r, true), Some(&b));
        assert_eq!(provider_pick(&[&a], &r, true), Some(&a));
        assert!(!d.path().join("settings.json").exists());
    }

    #[test]
    fn google_ai_ultra_defaults_to_helium() {
        assert_eq!(default_model_for("google-ai-ultra"), Some("gemini-helium"));
    }

    fn m(p: &str, id: &str) -> Model {
        let mut m = Model::new(id, "openai-completions", p, "http://x");
        m.name = id.into();
        m
    }

    #[test]
    fn references() {
        let models = vec![
            m("anthropic", "claude-sonnet-4-5"),
            m("anthropic", "claude-sonnet-4-5-20250929"),
            m("openrouter", "anthropic/claude-sonnet-4-5"),
            m("openai", "gpt-5"),
            m("azure", "gpt-5"),
        ];
        let req = |t| ModelReferenceRequest {
            text: t,
            provider: None,
            thinking_suffix: ThinkingSuffix::Strict,
            fuzzy: true,
        };
        match resolve_model_reference(&req("sonnet:high"), &models, &|_| true) {
            R::Resolved {
                model,
                thinking_level,
                ..
            } => {
                assert_eq!(model.id, "claude-sonnet-4-5");
                assert_eq!(thinking_level, Some(ThinkingLevel::High));
            }
            r => panic!("{r:?}"),
        }
        // Same id on two providers: credentials break the tie.
        assert!(matches!(
            resolve_model_reference(&req("gpt-5"), &models, &|_| true),
            R::Ambiguous { .. }
        ));
        match resolve_model_reference(&req("gpt-5"), &models, &|p| p == "azure") {
            R::Resolved { model, .. } => assert_eq!(model.provider, "azure"),
            r => panic!("{r:?}"),
        }
        match resolve_model_reference(&req("openai/my-custom"), &models, &|_| true) {
            R::NotFound { target: Some(t) } => assert_eq!(
                (t.provider.as_str(), t.model_id.as_str()),
                ("openai", "my-custom")
            ),
            r => panic!("{r:?}"),
        }
        let (scoped, diags) =
            resolve_model_scope(&["anthropic/*:low".into(), "nope-zzz".into()], &models);
        assert_eq!(scoped.len(), 2);
        assert_eq!(scoped[0].thinking_level, Some(ThinkingLevel::Low));
        assert_eq!(diags[0].message, "No models match pattern \"nope-zzz\"");
    }
}
