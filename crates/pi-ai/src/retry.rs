//! Transient-error classification and the bounded retry loop (port of `utils/retry.ts`).
//!
//! `regex` has no look-around: `(?<![a-z0-9])(?:429|…)(?![a-z0-9])` becomes
//! `(?:^|[^a-z0-9])(?:429|…)(?:$|[^a-z0-9])`.

use crate::types::{AssistantMessage, StopReason};
use once_cell::sync::Lazy;
use regex::Regex;
use std::future::Future;
use std::time::Duration;
use tokio_util::sync::CancellationToken;

fn one(ps: &[&str]) -> Regex {
    Regex::new(&format!("(?i){}", ps.join("|"))).expect("retry pattern")
}

static NON_RETRYABLE: Lazy<Regex> = Lazy::new(|| {
    one(&[
        "GoUsageLimitError",
        "FreeUsageLimitError",
        "Monthly usage limit reached",
        "available balance",
        "insufficient_quota",
        "out of budget",
        "quota exceeded",
        "billing",
        "subscription_sharing_usage_limit_exceeded",
        "subscription_sharing_workplace_individual_usage_limit_exceeded",
        r#""code"\s*:\s*"?1308(?:$|[^0-9])"#,
        r"reached (?:your monthly|today's) .*?(?:allowance|limit)",
        "Monthly Google AI Ultra allowance reached",
        "is not available on the Google AI Ultra plan",
    ])
});

static RETRYABLE: Lazy<Regex> = Lazy::new(|| {
    one(&[
        "overloaded",
        "server_busy",
        "servers are currently busy",
        "currently experiencing high demand",
        "model is at capacity",
        "admission ceiling",
        "rate.?limit",
        "too many requests",
        "^throttling error:",
        "rate increased too quickly",
        "(?:^|[^a-z0-9])(?:429|500|502|503|504|520|524|525)(?:$|[^a-z0-9])",
        "service.?(?:is.?)?(?:temporarily.?)?unavailable",
        "provider.?(?:is.?)?temporarily.?unavailable",
        "server.?error",
        "internal.?error",
        "provider.?returned.?(?:an.?)?error",
        r#""type"\s*:\s*"api_error""#,
        "exceeded request buffer limit while retrying upstream",
        "unable to forward upstream",
        "upstream.?request.?failed",
        "upstream_stream_read_error",
        // 兼容早期会话保存的脱敏连接和读取诊断。
        "^connection failed$",
        "^(?:stream read failed: )?SSE 响应读取失败$",
        "^failed to read response body$",
        "^websocket error: stream read failed$",
        "stream was interrupted",
        "http/?2 stream failed",
        "upstream.?sse.?stream.?failed",
        "network.?error",
        "connection.?error",
        "connection.?refused",
        "connection.?lost",
        "connection.?closed",
        "other side closed",
        "fetch failed",
        r"request to \S+ failed, reason:",
        "getaddrinfo",
        "(?:^|[^a-z0-9_])(?:ECONNRESET|ECONNABORTED|ECONNREFUSED|ETIMEDOUT|EPIPE)(?:$|[^a-z0-9_])",
        "connection reset by peer",
        "ENOTFOUND",
        "EAI_AGAIN",
        "upstream.?connect",
        "reset before headers",
        "socket hang up",
        "socket connection was closed",
        "timed? out",
        "timeout",
        "terminated",
        "schema_enforcement_failed",
        "websocket.?closed",
        "websocket.?error",
        "websocket.?connection.?limit.?reached",
        "ended without",
        "stream ended before message_stop",
        "stream ended before a terminal response event",
        "http2 request did not get a response",
        "provider finish_reason: error",
        "provider stopped with: error",
        "provider stopped with: malformed_response",
        "returned an empty response",
        "stopped before completing the response",
        "stream disconnected before completion",
        "cut short after the reply had begun",
        "ended the response before it was complete",
        "connection to the provider was reset",
        "reported a failure while generating the response",
        "pending stream has been canceled",
        "retry delay",
        "you can retry your request",
        "try your request again",
        "please retry your request",
        "repeat the request later",
        "ResourceExhausted",
        "subscription_sharing_usage_unavailable",
        "subscription_sharing_user_unavailable",
        // reqwest's own wording for transport failures.
        "error sending request",
        "error decoding response body",
    ])
});

/// 脱敏前复用同一份永久配额错误规则，避免 429 被误判成临时限流。
pub(crate) fn is_quota_error(error: &str) -> bool {
    NON_RETRYABLE.is_match(error)
}

/// Whether an error text describes a transient failure worth retrying.
pub fn is_retryable_error_text(error: &str) -> bool {
    !is_quota_error(error)
        && RETRYABLE.is_match(error)
        && !crate::overflow::is_context_overflow_error(error)
}

/// Whether a failed assistant message looks transient. Context overflow is the caller's
/// business (compaction), so check that first.
pub fn is_retryable_assistant_error(message: &AssistantMessage) -> bool {
    message.stop_reason == StopReason::Error
        && message
            .error_message
            .as_deref()
            .is_some_and(|e| !e.is_empty() && is_retryable_error_text(e))
}

pub const DEFAULT_MAX_AGENT_RETRY_DELAY_MS: u64 = 60_000;

/// Bounded attempts with exponential backoff (`base_delay_ms * 2^(attempt-1)`).
#[derive(Debug, Clone, PartialEq)]
pub struct RetryPolicy {
    pub enabled: bool,
    pub max_retries: u32,
    pub base_delay_ms: u64,
    pub max_agent_delay_ms: Option<u64>,
}

impl Default for RetryPolicy {
    fn default() -> Self {
        RetryPolicy {
            enabled: true,
            max_retries: 3,
            base_delay_ms: 2000,
            max_agent_delay_ms: None,
        }
    }
}

/// Delay before retry `attempt` (1-based), capped by `max_agent_delay_ms` (default 60 s).
pub fn retry_delay_ms(policy: &RetryPolicy, attempt: u32) -> u64 {
    let exp = attempt.saturating_sub(1).min(62);
    let delay = policy.base_delay_ms.saturating_mul(1u64 << exp);
    delay.min(
        policy
            .max_agent_delay_ms
            .unwrap_or(DEFAULT_MAX_AGENT_RETRY_DELAY_MS),
    )
}

pub type RetryScheduled<'a> = Box<dyn Fn(u32, u32, u64, &str) + Send + Sync + 'a>;
pub type RetryFinished<'a> = Box<dyn Fn(bool, u32, Option<&str>) + Send + Sync + 'a>;

/// Callbacks around each retry of [`retry_assistant_call`].
#[derive(Default)]
pub struct RetryCallbacks<'a> {
    /// `(attempt, max_attempts, delay_ms, error_message)` before the backoff sleep.
    pub on_retry_scheduled: Option<RetryScheduled<'a>>,
    /// After the sleep, right before the retried call.
    pub on_retry_attempt_start: Option<Box<dyn Fn() + Send + Sync + 'a>>,
    /// Once at the end, if any retry was scheduled: `(success, attempt, final_error)`.
    pub on_retry_finished: Option<RetryFinished<'a>>,
}

/// Run one assistant-producing call, retrying transient errors with backoff.
/// Aborts are never retried; an abort during the sleep returns an aborted message.
pub async fn retry_assistant_call<F, Fut>(
    mut produce: F,
    policy: Option<&RetryPolicy>,
    cancel: Option<&CancellationToken>,
    callbacks: &RetryCallbacks<'_>,
) -> AssistantMessage
where
    F: FnMut() -> Fut,
    Fut: Future<Output = AssistantMessage>,
{
    let max_attempts = policy.filter(|p| p.enabled).map_or(0, |p| p.max_retries);
    let finished = |ok: bool, attempt: u32, err: Option<&str>| {
        if let Some(f) = &callbacks.on_retry_finished {
            f(ok, attempt, err);
        }
    };
    let mut attempt = 0u32;
    let mut last: Option<(u32, String)> = None;
    loop {
        let response = produce().await;
        if response.stop_reason == StopReason::Aborted {
            if let Some((a, _)) = &last {
                finished(false, *a, None);
            }
            return response;
        }
        if response.stop_reason != StopReason::Error {
            if let Some((a, _)) = &last {
                finished(true, *a, None);
            }
            return response;
        }
        if attempt >= max_attempts || !is_retryable_assistant_error(&response) {
            if let Some((a, _)) = &last {
                finished(false, *a, response.error_message.as_deref());
            }
            return response;
        }
        attempt += 1;
        let err = response
            .error_message
            .clone()
            .unwrap_or_else(|| "Unknown error".into());
        let delay = retry_delay_ms(policy.unwrap(), attempt);
        if let Some(f) = &callbacks.on_retry_scheduled {
            f(attempt, max_attempts, delay, &err);
        }
        last = Some((attempt, err.clone()));
        let sleep = tokio::time::sleep(Duration::from_millis(delay));
        let aborted = match cancel {
            Some(c) => tokio::select! {
                _ = sleep => false,
                _ = c.cancelled() => true,
            },
            None => {
                sleep.await;
                false
            }
        };
        if aborted {
            finished(false, attempt, Some(&err));
            let mut r = response;
            r.error_message = None;
            r.stop_reason = StopReason::Aborted;
            return r;
        }
        if let Some(f) = &callbacks.on_retry_attempt_start {
            f();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};

    fn err(e: &str) -> AssistantMessage {
        AssistantMessage {
            stop_reason: StopReason::Error,
            error_message: Some(e.into()),
            ..Default::default()
        }
    }

    #[test]
    fn classifies() {
        assert!(is_retryable_error_text("HTTP 529: overloaded_error"));
        assert!(is_retryable_error_text("429 Too Many Requests"));
        assert!(is_retryable_error_text("read ECONNRESET"));
        assert!(!is_retryable_error_text("request id 14290"));
        assert!(!is_retryable_error_text("HTTP 401: invalid x-api-key"));
        assert!(!is_retryable_error_text("429 insufficient_quota"));
        assert_eq!(retry_delay_ms(&RetryPolicy::default(), 1), 2000);
        assert_eq!(retry_delay_ms(&RetryPolicy::default(), 3), 8000);
        assert_eq!(retry_delay_ms(&RetryPolicy::default(), 10), 60_000);
    }

    #[tokio::test]
    async fn retries_then_succeeds() {
        let calls = AtomicU32::new(0);
        let policy = RetryPolicy {
            base_delay_ms: 1,
            ..Default::default()
        };
        let scheduled = AtomicU32::new(0);
        let cb = RetryCallbacks {
            on_retry_scheduled: Some(Box::new(|_, _, _, _| {
                scheduled.fetch_add(1, Ordering::SeqCst);
            })),
            ..Default::default()
        };
        let r = retry_assistant_call(
            || {
                let n = calls.fetch_add(1, Ordering::SeqCst);
                async move {
                    if n < 2 {
                        err("503 service unavailable")
                    } else {
                        AssistantMessage::default()
                    }
                }
            },
            Some(&policy),
            None,
            &cb,
        )
        .await;
        assert_ne!(r.stop_reason, StopReason::Error);
        assert_eq!(calls.load(Ordering::SeqCst), 3);
        assert_eq!(scheduled.load(Ordering::SeqCst), 2);
        // Non-retryable errors return at once.
        let r = retry_assistant_call(|| async { err("401") }, Some(&policy), None, &cb).await;
        assert_eq!(r.error_message.as_deref(), Some("401"));
    }
}
