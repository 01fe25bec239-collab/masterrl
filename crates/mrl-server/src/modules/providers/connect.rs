//! Calling a provider's API from the core: the connection test and one-shot answers. The
//! request shapes are the providers' own (OpenAI chat completions, Anthropic messages,
//! Gemini generateContent); local servers and MasterRL model versions speak the OpenAI shape.
//!
//! Every call goes through `mirror::guard` (the host is resolved once and pinned, no
//! redirects; private addresses only on a Solo core). Errors say which step failed in plain
//! words and never repeat the provider's answer text or the key.

use crate::modules::mirror::guard;
use crate::seams::Secret;
use serde::Serialize;
use serde_json::{json, Value};
use std::time::{Duration, Instant};
use utoipa::ToSchema;

/// Where and how to call.
#[derive(Clone)]
pub struct Target {
    /// Provider kind.
    pub kind: String,
    /// The API address.
    pub base_url: String,
    /// The model.
    pub model: String,
    /// The API key, when the provider has one.
    pub key: Option<Secret>,
    /// Seconds one request may take.
    pub timeout: Duration,
    /// Allow private and loopback addresses (Solo cores).
    pub allow_private: bool,
}

impl std::fmt::Debug for Target {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Target")
            .field("kind", &self.kind)
            .field("base_url", &self.base_url)
            .field("model", &self.model)
            .field("key", &self.key.as_ref().map(|_| "***"))
            .finish_non_exhaustive()
    }
}

/// Why a call failed, in plain words (never the provider's own text or the key).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CallError {
    /// The address can't be called (bad URL, private address on a team core, DNS).
    #[error("{0}")]
    Address(String),
    /// No connection, or no answer in time.
    #[error("{0}")]
    Network(String),
    /// The provider answered with an error status.
    #[error("{message}")]
    Status {
        /// HTTP status.
        status: u16,
        /// What it means.
        message: String,
    },
    /// The answer isn't in the provider's format.
    #[error("{0}")]
    Format(String),
    /// A request or spending limit stopped the call.
    #[error("{0}")]
    Limit(String),
    /// A custom command failed.
    #[error("{0}")]
    Command(String),
    /// Custom commands can't run here (no isolating sandbox).
    #[error("{0}")]
    Sandbox(String),
}

impl CallError {
    /// The catalog code for this failure.
    pub fn code(&self) -> mrl_domain::errors::ErrorCode {
        match self {
            Self::Limit(_) => super::codes::PROVIDER_LIMIT,
            Self::Status { status: 429, .. } => super::codes::PROVIDER_LIMIT,
            Self::Sandbox(_) => super::codes::COMMAND_NEEDS_SANDBOX,
            _ => super::codes::PROVIDER_UNREACHABLE,
        }
    }
}

/// One answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Answer {
    /// The text.
    pub text: String,
    /// Input tokens, when the provider reports them.
    pub tokens_in: Option<u64>,
    /// Output tokens, when the provider reports them.
    pub tokens_out: Option<u64>,
}

fn status_message(status: u16) -> String {
    match status {
        400 => "The provider couldn't read the request (status 400). Check the model name.".into(),
        401 | 403 => format!(
            "The provider refused the key (status {status}). Check the secret's value and that the key may use this model."
        ),
        404 => "The provider has no such address or model (status 404). Check the address and the model name.".into(),
        408 | 504 => format!("The provider took too long (status {status})."),
        429 => "The provider's rate limit was reached (status 429). Wait a minute or lower the requests per minute.".into(),
        s if s >= 500 => format!("The provider had a problem on its side (status {s}). Try again later."),
        s => format!("The provider answered with status {s}."),
    }
}

fn network_message(e: &reqwest::Error) -> String {
    if e.is_timeout() {
        "The provider didn't answer in time. Raise the timeout or check the address.".into()
    } else if e.is_connect() {
        "Nothing answered at this address. Check that the server is running and the port is right."
            .into()
    } else {
        "The connection to the provider failed. Check the address and your network.".into()
    }
}

fn join(base: &str, path: &str) -> String {
    format!(
        "{}/{}",
        base.trim_end_matches('/'),
        path.trim_start_matches('/')
    )
}

/// The request for one prompt, as (method, url, headers, body).
fn request(
    t: &Target,
    prompt: &str,
    max_tokens: u32,
) -> (String, Vec<(&'static str, String)>, Value) {
    let key = t.key.as_ref().map(|k| k.expose().to_owned());
    match t.kind.as_str() {
        "anthropic" => (
            join(&t.base_url, "v1/messages"),
            [
                ("anthropic-version", "2023-06-01".to_owned()),
                ("x-api-key", key.unwrap_or_default()),
            ]
            .into(),
            json!({"model": t.model, "max_tokens": max_tokens, "temperature": 0,
                   "messages": [{"role": "user", "content": prompt}]}),
        ),
        "gemini" => (
            join(
                &t.base_url,
                &format!("v1beta/models/{}:generateContent", t.model),
            ),
            [("x-goog-api-key", key.unwrap_or_default())].into(),
            json!({"contents": [{"role": "user", "parts": [{"text": prompt}]}],
                   "generationConfig": {"maxOutputTokens": max_tokens, "temperature": 0}}),
        ),
        _ => (
            join(&t.base_url, "chat/completions"),
            key.map(|k| ("authorization", format!("Bearer {k}")))
                .into_iter()
                .collect(),
            json!({"model": t.model, "max_tokens": max_tokens, "temperature": 0,
                   "messages": [{"role": "user", "content": prompt}]}),
        ),
    }
}

/// Reads the answer text and token counts from a provider's JSON.
pub fn parse_answer(kind: &str, v: &Value) -> Option<Answer> {
    let n = |v: &Value| v.as_u64();
    match kind {
        "anthropic" => {
            let text: String = v["content"]
                .as_array()?
                .iter()
                .filter(|b| b["type"] == "text")
                .filter_map(|b| b["text"].as_str())
                .collect();
            Some(Answer {
                text,
                tokens_in: n(&v["usage"]["input_tokens"]),
                tokens_out: n(&v["usage"]["output_tokens"]),
            })
        }
        "gemini" => {
            let text: String = v["candidates"][0]["content"]["parts"]
                .as_array()?
                .iter()
                .filter_map(|p| p["text"].as_str())
                .collect();
            Some(Answer {
                text,
                tokens_in: n(&v["usageMetadata"]["promptTokenCount"]),
                tokens_out: n(&v["usageMetadata"]["candidatesTokenCount"]),
            })
        }
        _ => Some(Answer {
            text: v["choices"][0]["message"]["content"].as_str()?.to_owned(),
            tokens_in: n(&v["usage"]["prompt_tokens"]),
            tokens_out: n(&v["usage"]["completion_tokens"]),
        }),
    }
}

/// Most answer bytes read from a provider.
const MAX_BODY: usize = 4 << 20;

async fn send(
    client: &reqwest::Client,
    url: &str,
    headers: &[(&'static str, String)],
    body: Option<&Value>,
    timeout: Duration,
) -> Result<Value, CallError> {
    let mut req = match body {
        Some(b) => client.post(url).json(b),
        None => client.get(url),
    };
    for (k, v) in headers {
        req = req.header(*k, v);
    }
    let res = req
        .timeout(timeout)
        .send()
        .await
        .map_err(|e| CallError::Network(network_message(&e)))?;
    let status = res.status().as_u16();
    if !(200..300).contains(&status) {
        return Err(CallError::Status {
            status,
            message: status_message(status),
        });
    }
    let bytes = res
        .bytes()
        .await
        .map_err(|e| CallError::Network(network_message(&e)))?;
    if bytes.len() > MAX_BODY {
        return Err(CallError::Format(
            "The provider's answer was larger than 4 MiB.".into(),
        ));
    }
    serde_json::from_slice(&bytes).map_err(|_| {
        CallError::Format(
            "The provider's answer isn't JSON. Check that the address is the API address.".into(),
        )
    })
}

async fn client(t: &Target) -> Result<reqwest::Client, CallError> {
    guard::client(&t.base_url, t.allow_private)
        .await
        .map_err(|e| match e {
            guard::GuardError::Private(ip) => CallError::Address(format!(
                "The address points to {ip}, a private or local address, which a team server can't call."
            )),
            guard::GuardError::Resolve(_) => {
                CallError::Address("The provider's host name could not be found.".into())
            }
            other => CallError::Address(format!("The address can't be used: {other}.")),
        })
}

/// One answer to `prompt` (at most `max_tokens` tokens).
pub async fn answer(t: &Target, prompt: &str, max_tokens: u32) -> Result<Answer, CallError> {
    let c = client(t).await?;
    let (url, headers, body) = request(t, prompt, max_tokens);
    let v = send(&c, &url, &headers, Some(&body), t.timeout).await?;
    parse_answer(&t.kind, &v).ok_or_else(|| {
        CallError::Format(
            "The provider's answer has no text where this kind of provider puts it.".into(),
        )
    })
}

/// The model names the provider lists, or `None` when it has no list.
async fn models(t: &Target, c: &reqwest::Client) -> Result<Option<Vec<String>>, CallError> {
    let key = t.key.as_ref().map(|k| k.expose().to_owned());
    let (url, headers): (String, Vec<(&'static str, String)>) = match t.kind.as_str() {
        "anthropic" => (
            join(&t.base_url, "v1/models"),
            vec![
                ("anthropic-version", "2023-06-01".to_owned()),
                ("x-api-key", key.unwrap_or_default()),
            ],
        ),
        "gemini" => (
            join(&t.base_url, "v1beta/models"),
            vec![("x-goog-api-key", key.unwrap_or_default())],
        ),
        _ => (
            join(&t.base_url, "models"),
            key.map(|k| ("authorization", format!("Bearer {k}")))
                .into_iter()
                .collect(),
        ),
    };
    let v = match send(c, &url, &headers, None, t.timeout).await {
        Ok(v) => v,
        // Some servers have no list: the answer step still tells.
        Err(CallError::Status { status: 404, .. }) => return Ok(None),
        Err(e) => return Err(e),
    };
    let list = v["data"].as_array().or_else(|| v["models"].as_array());
    Ok(list.map(|items| {
        items
            .iter()
            .filter_map(|m| m["id"].as_str().or_else(|| m["name"].as_str()))
            .map(|s| s.trim_start_matches("models/").to_owned())
            .collect()
    }))
}

/// One step of a connection test.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, ToSchema)]
#[schema(as = ProviderTestStep)]
pub struct Step {
    /// `address`, `models`, `sandbox` or `answer`.
    pub step: String,
    /// It worked.
    pub ok: bool,
    /// What happened, in plain words.
    pub detail: String,
}

/// A connection test's result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, ToSchema)]
#[schema(as = ProviderTestResult)]
pub struct Report {
    /// Every step worked.
    pub ok: bool,
    /// The steps, in order; the first failed one ends the test.
    pub steps: Vec<Step>,
    /// The failure's code, like `MRL-LINK-390`.
    pub code: Option<String>,
    /// How long the answer took, milliseconds.
    pub latency_ms: Option<u64>,
    /// The start of the answer (at most 200 characters).
    pub sample: Option<String>,
}

impl Report {
    /// A report that stops at a failed step.
    pub fn failed(mut steps: Vec<Step>, step: &str, e: &CallError) -> Self {
        steps.push(Step {
            step: step.into(),
            ok: false,
            detail: e.to_string(),
        });
        Self {
            ok: false,
            steps,
            code: Some(e.code().to_string()),
            latency_ms: None,
            sample: None,
        }
    }

    /// A report whose last step gave `answer` after `took`.
    pub fn answered(mut steps: Vec<Step>, answer: &str, took: Duration) -> Self {
        steps.push(Step {
            step: "answer".into(),
            ok: true,
            detail: "The provider answered.".into(),
        });
        Self {
            ok: true,
            steps,
            code: None,
            latency_ms: Some(u64::try_from(took.as_millis()).unwrap_or(u64::MAX)),
            sample: Some(answer.chars().take(200).collect()),
        }
    }
}

/// The prompt every connection test sends.
pub const TEST_PROMPT: &str = "Reply with the single word OK.";

/// Tests an API provider: the address, its model list (when it has one), then one short
/// answer.
pub async fn test(t: &Target) -> Report {
    let mut steps = Vec::new();
    let c = match client(t).await {
        Ok(c) => c,
        Err(e) => return Report::failed(steps, "address", &e),
    };
    steps.push(Step {
        step: "address".into(),
        ok: true,
        detail: "The address can be used.".into(),
    });
    match models(t, &c).await {
        Ok(Some(list)) if !list.iter().any(|m| m == &t.model) => {
            let some: Vec<&str> = list.iter().take(5).map(String::as_str).collect();
            return Report::failed(
                steps,
                "models",
                &CallError::Format(format!(
                    "The provider doesn't list the model {:?}. It lists, for example: {}.",
                    t.model,
                    if some.is_empty() {
                        "nothing".into()
                    } else {
                        some.join(", ")
                    }
                )),
            );
        }
        Ok(Some(_)) => steps.push(Step {
            step: "models".into(),
            ok: true,
            detail: "The provider lists the model.".into(),
        }),
        Ok(None) => steps.push(Step {
            step: "models".into(),
            ok: true,
            detail: "The provider has no model list; the answer step checks the model.".into(),
        }),
        Err(e) => return Report::failed(steps, "models", &e),
    }
    let started = Instant::now();
    match answer(t, TEST_PROMPT, 8).await {
        Ok(a) => Report::answered(steps, &a.text, started.elapsed()),
        Err(e) => Report::failed(steps, "answer", &e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn answers_are_read_from_each_providers_shape() {
        let openai = json!({"choices": [{"message": {"content": "OK"}}],
                            "usage": {"prompt_tokens": 7, "completion_tokens": 1}});
        assert_eq!(
            parse_answer("openai_compatible", &openai),
            Some(Answer {
                text: "OK".into(),
                tokens_in: Some(7),
                tokens_out: Some(1)
            })
        );
        let anthropic = json!({"content": [{"type": "text", "text": "O"}, {"type": "text", "text": "K"}],
                               "usage": {"input_tokens": 3, "output_tokens": 2}});
        assert_eq!(parse_answer("anthropic", &anthropic).unwrap().text, "OK");
        let gemini = json!({"candidates": [{"content": {"parts": [{"text": "OK"}]}}],
                            "usageMetadata": {"promptTokenCount": 4, "candidatesTokenCount": 1}});
        assert_eq!(parse_answer("gemini", &gemini).unwrap().tokens_in, Some(4));
        assert_eq!(parse_answer("openai_compatible", &json!({"x": 1})), None);
    }

    #[test]
    fn keys_go_in_headers_never_in_the_address_and_debug_hides_them() {
        let t = Target {
            kind: "gemini".into(),
            base_url: "https://g.example".into(),
            model: "m".into(),
            key: Some(Secret::new("sk-secret-value")),
            timeout: Duration::from_secs(1),
            allow_private: false,
        };
        let (url, headers, body) = request(&t, "hi", 4);
        assert!(!url.contains("sk-secret"));
        assert!(!body.to_string().contains("sk-secret"));
        assert!(headers
            .iter()
            .any(|(k, v)| *k == "x-goog-api-key" && v == "sk-secret-value"));
        assert!(!format!("{t:?}").contains("sk-secret"));
        for kind in ["anthropic", "openai_compatible"] {
            let t = Target {
                kind: kind.into(),
                ..t.clone()
            };
            let (url, _, body) = request(&t, "hi", 4);
            assert!(!url.contains("sk-secret") && !body.to_string().contains("sk-secret"));
        }
    }

    #[test]
    fn statuses_read_plainly() {
        assert!(status_message(401).contains("refused the key"));
        assert!(status_message(429).contains("rate limit"));
        assert!(status_message(503).contains("its side"));
        let e = CallError::Status {
            status: 429,
            message: status_message(429),
        };
        assert_eq!(e.code().to_string(), "MRL-QUOTA-390");
        assert_eq!(
            CallError::Network("x".into()).code().to_string(),
            "MRL-LINK-390"
        );
    }

    /// A local OpenAI-style server that wants `Bearer sk-canary` and echoes the key back in
    /// its error bodies (as some servers do).
    async fn mock() -> String {
        use axum::http::HeaderMap;
        use axum::http::StatusCode as S;
        use axum::routing::{get, post};
        fn authed(h: &HeaderMap) -> bool {
            h.get("authorization").and_then(|v| v.to_str().ok()) == Some("Bearer sk-canary")
        }
        let app = axum::Router::new()
            .route(
                "/v1/models",
                get(|h: HeaderMap| async move {
                    if authed(&h) {
                        (S::OK, axum::Json(json!({"data": [{"id": "tiny"}]})))
                    } else {
                        (S::UNAUTHORIZED, axum::Json(json!({"error": format!("bad key {:?}", h.get("authorization"))})))
                    }
                }),
            )
            .route(
                "/v1/chat/completions",
                post(|h: HeaderMap, axum::Json(b): axum::Json<Value>| async move {
                    if !authed(&h) {
                        return (S::UNAUTHORIZED, axum::Json(json!({"error": "sk-canary is wrong"})));
                    }
                    let model = b["model"].as_str().unwrap_or_default().to_owned();
                    (S::OK, axum::Json(json!({"choices": [{"message": {"content": format!("OK from {model}")}}],
                        "usage": {"prompt_tokens": 5, "completion_tokens": 2}})))
                }),
            );
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(l, app).await });
        format!("http://{addr}/v1")
    }

    #[tokio::test]
    async fn a_full_test_against_a_local_server_and_no_key_in_any_report() {
        let base_url = mock().await;
        let t = Target {
            kind: "openai_compatible".into(),
            base_url,
            model: "tiny".into(),
            key: Some(Secret::new("sk-canary")),
            timeout: Duration::from_secs(5),
            allow_private: true,
        };
        let r = test(&t).await;
        assert!(r.ok, "{r:?}");
        assert_eq!(r.sample.as_deref(), Some("OK from tiny"));
        let steps: Vec<&str> = r.steps.iter().map(|s| s.step.as_str()).collect();
        assert_eq!(steps, ["address", "models", "answer"]);
        // A model the server doesn't list is named plainly.
        let r = test(&Target {
            model: "huge".into(),
            ..t.clone()
        })
        .await;
        assert_eq!((r.ok, r.steps[1].step.as_str()), (false, "models"));
        assert!(r.steps[1].detail.contains("tiny"), "{r:?}");
        // A refused key: a plain message, never the server's body (which repeats the key).
        let r = test(&Target {
            key: Some(Secret::new("sk-wrong-canary")),
            ..t.clone()
        })
        .await;
        let text = serde_json::to_string(&r).unwrap();
        assert!(!r.ok && !text.contains("canary"), "{text}");
        assert_eq!(r.code.as_deref(), Some("MRL-LINK-390"));
        // A team core never calls a private address.
        let r = test(&Target {
            allow_private: false,
            ..t
        })
        .await;
        assert_eq!((r.ok, r.steps[0].step.as_str()), (false, "address"));
    }
}
