//! Downloads and uploads by transfer ticket ([`mrl_storage::TransferTicket`]).
//!
//! - Download: into `<dest>.part`, resumed with an HTTP `Range` request after a dropped
//!   connection or an agent restart, checked against the expected sha256, then renamed.
//! - Upload: one `PUT` of the whole file (a PUT ticket covers one object), retried from the
//!   start after a failure. Sends `x-mrl-content-sha256` so the receiving side can check it,
//!   and fails if the file changes during the upload.
//! - Ticket headers are sent exactly as given; the ticket's size limit and expiry are checked
//!   on this side too. Relative ticket URLs (the server-proxied endpoint) use
//!   `transfer.server_url`, read again from the settings file before every try
//!   ([`crate::config::live`]), as is the Solo launch secret file.
//! - One node-wide speed limit (`transfer.bandwidth_bytes_per_sec`) is shared by every
//!   transfer of a client.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use futures::StreamExt;
use mrl_storage::{StorageError, TicketMethod, TransferTicket};
use tokio::io::AsyncWriteExt;
use tokio::time::Instant;

use crate::config::TransferConfig;
use crate::{AgentError, Result};

/// Exercises both directions with the exact transfer client used by jobs.
pub(crate) async fn probe(
    ctx: &crate::AgentContext,
    request: &mrl_proto::agent::v1::TransferProbe,
) -> std::result::Result<(), crate::attempts::AttemptError> {
    use crate::attempts::AttemptError;
    let invalid = || AttemptError::Spec("The transfer test received invalid tickets.".into());
    let get: TransferTicket =
        serde_json::from_slice(&request.download_ticket_json).map_err(|_| invalid())?;
    let put: TransferTicket =
        serde_json::from_slice(&request.upload_ticket_json).map_err(|_| invalid())?;
    if get.method != TicketMethod::Get
        || put.method != TicketMethod::Put
        || get.max_size != put.max_size
        || get.max_size > 17 << 20
        || !crate::attempts::spec::is_sha256(&request.sha256)
    {
        return Err(invalid());
    }
    let scratch = tempfile::tempdir_in(ctx.state.root())
        .map_err(|e| AgentError::state(ctx.state.root(), e))?;
    let path = scratch.path().join("transfer-test.bin");
    tokio::time::timeout(Duration::from_secs(90), async {
        let read = ctx
            .transfer
            .download(&get, &path, Some(&request.sha256))
            .await?;
        if read.bytes != get.max_size {
            return Err(invalid());
        }
        ctx.transfer.upload(&put, &path).await?;
        Ok(())
    })
    .await
    .map_err(|_| AttemptError::Spec("The file transfer test timed out.".into()))?
}

/// Header that carries the upload's sha256 (lowercase hex).
pub const SHA256_HEADER: &str = "x-mrl-content-sha256";

/// What a finished transfer did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransferReport {
    /// Bytes in the object.
    pub bytes: u64,
    /// sha256 of the content (lowercase hex).
    pub sha256: String,
    /// Bytes that were already on disk from an earlier try (downloads).
    pub resumed_from: u64,
    /// Requests made.
    pub attempts: u32,
}

/// A shared speed limit: each chunk books the next free time slot.
#[derive(Debug)]
struct Throttle {
    bytes_per_sec: u64,
    next: tokio::sync::Mutex<Instant>,
}

impl Throttle {
    async fn take(&self, n: usize) {
        let start = {
            let mut next = self.next.lock().await;
            let start = (*next).max(Instant::now());
            *next = start + Duration::from_secs_f64(n as f64 / self.bytes_per_sec as f64);
            start
        };
        tokio::time::sleep_until(start).await;
    }
}

/// The transfer client. Cheap to clone; clones share the speed limit.
#[derive(Debug, Clone)]
pub struct TransferClient {
    http: reqwest::Client,
    /// Sends requests that carry the launch secret: it never follows a redirect.
    private: reqwest::Client,
    /// `server_url` and the launch secret file, re-read from the settings file before each
    /// request (the desktop app changes both at every launch).
    live: Arc<crate::config::live::LiveSettings>,
    launch_secret: Arc<LaunchSecret>,
    retries: u32,
    throttle: Option<Arc<Throttle>>,
}

enum Step {
    Done,
    Retry(String),
}

fn backoff(attempt: u32) -> Duration {
    Duration::from_millis(500u64.saturating_mul(1 << attempt.min(6))).min(Duration::from_secs(30))
}

fn retryable(status: u16) -> bool {
    status == 429 || status >= 500
}

/// The Solo launch secret. The desktop app writes a new one at every launch, so each request
/// reads the file again (keeping the last good value of the same file if it can't).
#[derive(Debug, Default)]
struct LaunchSecret {
    last: std::sync::Mutex<Option<(PathBuf, reqwest::header::HeaderValue)>>,
}

impl LaunchSecret {
    fn current(&self, file: &Path) -> Result<reqwest::header::HeaderValue> {
        let mut last = self
            .last
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match read_launch_secret(file) {
            Ok(now) => {
                *last = Some((file.to_path_buf(), now.clone()));
                Ok(now)
            }
            Err(e) => match &*last {
                Some((f, v)) if f == file => Ok(v.clone()),
                _ => Err(e),
            },
        }
    }
}

/// Checks a base URL the launch secret may be sent to: plain HTTP(S), no credentials, query or
/// fragment.
fn solo_base(url: Option<&str>, secret_file: &Path) -> Result<()> {
    let invalid = |reason: &str| AgentError::Config {
        path: secret_file.to_path_buf(),
        reason: reason.to_owned(),
    };
    let server = url
        .and_then(|u| reqwest::Url::parse(u).ok())
        .ok_or_else(|| invalid("configure transfer.server_url for the Solo launch secret"))?;
    if !matches!(server.scheme(), "http" | "https")
        || server.host_str().is_none()
        || server.query().is_some()
        || server.fragment().is_some()
        || !server.username().is_empty()
        || server.password().is_some()
    {
        return Err(invalid("configure an HTTP or HTTPS Solo transfer base URL"));
    }
    Ok(())
}

fn read_launch_secret(path: &Path) -> Result<reqwest::header::HeaderValue> {
    let invalid = |reason: &str| AgentError::Config {
        path: path.to_path_buf(),
        reason: reason.to_owned(),
    };
    let value = std::fs::read_to_string(path)
        .map_err(|_| invalid("the Solo launch secret file could not be read"))?;
    let mut value = reqwest::header::HeaderValue::from_str(value.trim_end_matches(['\r', '\n']))
        .map_err(|_| invalid("the Solo launch secret is not a valid header value"))?;
    if value.is_empty() {
        return Err(invalid("the Solo launch secret file is empty"));
    }
    value.set_sensitive(true);
    Ok(value)
}

#[derive(PartialEq, Eq)]
struct TransferEndpoint {
    url: String,
    secret: Option<reqwest::header::HeaderValue>,
}

impl TransferClient {
    /// A client with these settings. With `config.settings_file` set, `server_url` and
    /// `server_launch_secret_file` are read from that file again before each request.
    pub fn new(config: &TransferConfig) -> Result<Self> {
        // The values at start must work, as before; later changes are checked per request.
        if let Some(path) = &config.server_launch_secret_file {
            read_launch_secret(path)?;
            solo_base(config.server_url.as_deref(), path)?;
        }
        let initial = crate::config::live::LinkSettings {
            server_url: config.server_url.clone(),
            server_launch_secret_file: config.server_launch_secret_file.clone(),
            gateway_server: None,
            gateway_transport: crate::transports::TransportKind::default(),
        };
        let builder = || {
            reqwest::Client::builder()
                .connect_timeout(Duration::from_secs(config.connect_timeout_secs.max(1)))
                .read_timeout(Duration::from_secs(60))
        };
        let built = |b: reqwest::ClientBuilder| {
            b.build().map_err(|e| AgentError::Config {
                path: PathBuf::from("<transfer settings>"),
                reason: format!("the HTTP client could not start ({e})"),
            })
        };
        Ok(Self {
            http: built(builder())?,
            // The private header must never follow redirects to another handler or host.
            private: built(builder().redirect(reqwest::redirect::Policy::none()))?,
            live: Arc::new(crate::config::live::LiveSettings::new(
                config.settings_file.clone(),
                initial,
            )),
            launch_secret: Arc::new(LaunchSecret::default()),
            retries: config.retries,
            throttle: config.bandwidth_bytes_per_sec.map(|rate| {
                Arc::new(Throttle {
                    bytes_per_sec: rate,
                    next: tokio::sync::Mutex::new(Instant::now()),
                })
            }),
        })
    }

    fn endpoint(&self, t: &TransferTicket) -> Result<TransferEndpoint> {
        if t.url.starts_with("http://") || t.url.starts_with("https://") {
            return Ok(TransferEndpoint {
                url: t.url.clone(),
                secret: None,
            });
        }
        let now = self.live.current();
        let base = now
            .server_url
            .as_deref()
            .ok_or_else(|| AgentError::Transfer {
                key: t.key.clone(),
                reason: "the ticket points at the server, but transfer.server_url is not set"
                    .into(),
            })?;
        let mut secret = None;
        if let Some(file) = &now.server_launch_secret_file {
            solo_base(Some(base), file)?;
            if t.url
                .strip_prefix("/api/v1/transfer/")
                .is_some_and(|token| {
                    !token.is_empty()
                        && token
                            .bytes()
                            .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
                })
            {
                secret = Some(self.launch_secret.current(file)?);
            }
        }
        Ok(TransferEndpoint {
            url: format!("{}{}", base.trim_end_matches('/'), t.url),
            secret,
        })
    }

    /// Only this fixed transfer endpoint may receive the agent's Solo header. A
    /// separate HTTPS origin supplied by the core receives only the attempt grant.
    pub(crate) async fn provider_permit(
        &self,
        origin: Option<&str>,
        key: &str,
        request: serde_json::Value,
    ) -> u16 {
        const PATH: &str = "/api/v1/transfer/provider-permit";
        let now = self.live.current();
        let Some(base) = origin.or(now.server_url.as_deref()) else {
            return 503;
        };
        let Ok(url) = reqwest::Url::parse(base) else {
            return 503;
        };
        if url.scheme() != "https"
            && !(url.scheme() == "http"
                && matches!(url.host_str(), Some("127.0.0.1" | "[::1]" | "localhost")))
        {
            return 503;
        }
        let Ok(mut grant) = reqwest::header::HeaderValue::from_str(key) else {
            return 403;
        };
        grant.set_sensitive(true);
        let mut req = self
            .private
            .post(format!("{}{PATH}", base.trim_end_matches('/')))
            .header("x-mrl-provider-admission", grant)
            .header("content-type", "application/json")
            .body(request.to_string());
        if origin.is_none() {
            if let Some(file) = &now.server_launch_secret_file {
                if solo_base(Some(base), file).is_err() {
                    return 503;
                }
                let Ok(secret) = self.launch_secret.current(file) else {
                    return 503;
                };
                req = req.header("x-mrl-launch-secret", secret);
            }
        }
        req.send()
            .await
            .map_or(503, |response| response.status().as_u16())
    }

    fn moved(&self, t: &TransferTicket, used: &TransferEndpoint) -> bool {
        if used.secret.is_none() {
            return false;
        }
        self.live.refresh();
        self.endpoint(t).is_ok_and(|current| current != *used)
    }

    fn check(t: &TransferTicket, method: TicketMethod) -> Result<()> {
        if t.method != method {
            return Err(StorageError::TicketScope(format!(
                "it allows {:?}, not {method:?}",
                t.method
            ))
            .into());
        }
        if time::OffsetDateTime::now_utc() >= t.expires_at {
            return Err(StorageError::TicketExpired.into());
        }
        Ok(())
    }

    /// Builds a request from the endpoint and secret selected together for this try.
    fn request(
        &self,
        method: reqwest::Method,
        endpoint: &TransferEndpoint,
        t: &TransferTicket,
    ) -> reqwest::RequestBuilder {
        let client = if endpoint.secret.is_some() {
            &self.private
        } else {
            &self.http
        };
        let mut req = client.request(method, &endpoint.url);
        for (k, v) in &t.headers {
            req = req.header(k, v);
        }
        if let Some(secret) = &endpoint.secret {
            req = req.header("x-mrl-launch-secret", secret.clone());
        }
        req
    }

    async fn throttle(&self, n: usize) {
        if let Some(t) = &self.throttle {
            t.take(n).await;
        }
    }

    /// Downloads the ticket's object to `dest`, resuming a `<dest>.part` left by an earlier
    /// try. With `expected_sha256`, a mismatch deletes the partial file and fails.
    pub async fn download(
        &self,
        ticket: &TransferTicket,
        dest: &Path,
        expected_sha256: Option<&str>,
    ) -> Result<TransferReport> {
        let mut part = dest.as_os_str().to_owned();
        part.push(".part");
        let part = PathBuf::from(part);
        let resumed_from = tokio::fs::metadata(&part).await.map_or(0, |m| m.len());
        let mut attempts = 0;
        loop {
            Self::check(ticket, TicketMethod::Get)?;
            attempts += 1;
            match self.download_once(ticket, &part).await? {
                Step::Done => break,
                Step::Retry(reason) if attempts > self.retries => {
                    return Err(AgentError::Transfer {
                        key: ticket.key.clone(),
                        reason: format!("{reason} (after {attempts} tries)"),
                    })
                }
                Step::Retry(_) => tokio::time::sleep(backoff(attempts - 1)).await,
            }
        }
        let (bytes, sha256) = mrl_storage::sha256_file(&part).await?;
        if let Some(expected) = expected_sha256 {
            if !expected.eq_ignore_ascii_case(&sha256) {
                let _ = tokio::fs::remove_file(&part).await;
                return Err(StorageError::ChecksumMismatch {
                    key: ticket.key.clone(),
                    expected: expected.to_owned(),
                    actual: sha256,
                }
                .into());
            }
        }
        tokio::fs::rename(&part, dest)
            .await
            .map_err(|e| AgentError::state(dest, e))?;
        Ok(TransferReport {
            bytes,
            sha256,
            resumed_from,
            attempts,
        })
    }

    async fn download_once(&self, t: &TransferTicket, part: &Path) -> Result<Step> {
        let io = |e| AgentError::state(part, e);
        let mut offset = tokio::fs::metadata(part).await.map_or(0, |m| m.len());
        if offset > t.max_size {
            offset = 0;
        }
        let endpoint = self.endpoint(t)?;
        let mut req = self.request(reqwest::Method::GET, &endpoint, t);
        if offset > 0 {
            req = req.header("range", format!("bytes={offset}-"));
        }
        let resp = match req.send().await {
            Ok(r) => r,
            Err(e) => return Ok(Step::Retry(e.without_url().to_string())),
        };
        let status = resp.status().as_u16();
        match status {
            200 => offset = 0,
            206 => {
                // `content-range: bytes START-END/TOTAL` must start where the file ends.
                let start = resp
                    .headers()
                    .get("content-range")
                    .and_then(|v| v.to_str().ok())
                    .and_then(|v| v.strip_prefix("bytes "))
                    .and_then(|v| v.split('-').next())
                    .and_then(|v| v.parse::<u64>().ok());
                if start != Some(offset) {
                    let _ = tokio::fs::remove_file(part).await;
                    return Ok(Step::Retry("the server resumed at the wrong place".into()));
                }
            }
            // The partial file already holds the whole object; the hash check decides.
            416 if offset > 0 => return Ok(Step::Done),
            401 | 403 if self.moved(t, &endpoint) => {
                return Ok(Step::Retry("the app restarted".into()))
            }
            401 | 403 => {
                return Err(AgentError::TicketRefused {
                    key: t.key.clone(),
                    status,
                })
            }
            404 => return Err(StorageError::NotFound { key: t.key.clone() }.into()),
            412 => {
                let _ = tokio::fs::remove_file(part).await;
                return Err(AgentError::Transfer {
                    key: t.key.clone(),
                    reason: "the object changed after the ticket was issued".into(),
                });
            }
            s if retryable(s) => return Ok(Step::Retry(format!("HTTP {s}"))),
            s => {
                return Err(AgentError::Transfer {
                    key: t.key.clone(),
                    reason: format!("unexpected HTTP {s}"),
                })
            }
        }
        if let Some(len) = resp.content_length() {
            check_len(t, offset.saturating_add(len))?;
        }
        let mut file = tokio::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(offset == 0)
            .append(offset > 0)
            .open(part)
            .await
            .map_err(io)?;
        let mut total = offset;
        let mut body = resp.bytes_stream();
        while let Some(chunk) = body.next().await {
            let chunk = match chunk {
                Ok(c) => c,
                Err(e) => {
                    file.flush().await.map_err(io)?;
                    return Ok(Step::Retry(e.without_url().to_string()));
                }
            };
            total += chunk.len() as u64;
            check_len(t, total)?;
            self.throttle(chunk.len()).await;
            file.write_all(&chunk).await.map_err(io)?;
        }
        file.flush().await.map_err(io)?;
        file.sync_all().await.map_err(io)?;
        Ok(Step::Done)
    }

    /// Uploads `src` with the ticket. Fails with [`StorageError::SourceChanged`] if the file
    /// changes while it is sent.
    pub async fn upload(&self, ticket: &TransferTicket, src: &Path) -> Result<TransferReport> {
        let stamp = |m: std::fs::Metadata| (m.len(), m.modified().ok());
        let before = stamp(
            tokio::fs::metadata(src)
                .await
                .map_err(|e| AgentError::state(src, e))?,
        );
        check_len(ticket, before.0)?;
        let (bytes, sha256) = mrl_storage::sha256_file(src).await?;
        let mut attempts = 0;
        loop {
            Self::check(ticket, TicketMethod::Put)?;
            attempts += 1;
            match self.upload_once(ticket, src, bytes, &sha256).await? {
                Step::Done => break,
                Step::Retry(reason) if attempts > self.retries => {
                    return Err(AgentError::Transfer {
                        key: ticket.key.clone(),
                        reason: format!("{reason} (after {attempts} tries)"),
                    })
                }
                Step::Retry(_) => tokio::time::sleep(backoff(attempts - 1)).await,
            }
        }
        let after = stamp(
            tokio::fs::metadata(src)
                .await
                .map_err(|e| AgentError::state(src, e))?,
        );
        if after != before {
            return Err(StorageError::SourceChanged(src.to_path_buf()).into());
        }
        Ok(TransferReport {
            bytes,
            sha256,
            resumed_from: 0,
            attempts,
        })
    }

    async fn upload_once(
        &self,
        t: &TransferTicket,
        src: &Path,
        len: u64,
        sha256: &str,
    ) -> Result<Step> {
        let file = tokio::fs::File::open(src)
            .await
            .map_err(|e| AgentError::state(src, e))?;
        let me = self.clone();
        let stream = tokio_util::io::ReaderStream::new(file).then(move |chunk| {
            let me = me.clone();
            async move {
                if let Ok(c) = &chunk {
                    me.throttle(c.len()).await;
                }
                chunk
            }
        });
        let endpoint = self.endpoint(t)?;
        let resp = self
            .request(reqwest::Method::PUT, &endpoint, t)
            .header("content-length", len)
            .header(SHA256_HEADER, sha256)
            .body(reqwest::Body::wrap_stream(stream))
            .send()
            .await;
        let resp = match resp {
            Ok(r) => r,
            Err(e) => return Ok(Step::Retry(e.without_url().to_string())),
        };
        match resp.status().as_u16() {
            200..=299 => Ok(Step::Done),
            401 | 403 if self.moved(t, &endpoint) => Ok(Step::Retry("the app restarted".into())),
            s @ (401 | 403) => Err(AgentError::TicketRefused {
                key: t.key.clone(),
                status: s,
            }),
            413 => Err(StorageError::TicketScope(format!(
                "the server refused {len} bytes as too large"
            ))
            .into()),
            s if retryable(s) => Ok(Step::Retry(format!("HTTP {s}"))),
            s => Err(AgentError::Transfer {
                key: t.key.clone(),
                reason: format!("unexpected HTTP {s}"),
            }),
        }
    }
}

/// Fails when `n` bytes is more than the ticket allows.
fn check_len(t: &TransferTicket, n: u64) -> Result<()> {
    if n > t.max_size {
        return Err(StorageError::TicketScope(format!(
            "{n} bytes is more than the {} bytes this ticket allows",
            t.max_size
        ))
        .into());
    }
    Ok(())
}

#[cfg(test)]
mod tests;

/// The agent following a rewritten settings file (`[transfer] server_url` and the launch
/// secret file) without a restart.
#[cfg(test)]
mod reload_tests {
    use axum::http::HeaderMap;
    use axum::routing::get;

    use super::*;

    fn ticket() -> TransferTicket {
        TransferTicket {
            method: TicketMethod::Get,
            key: "orgs/o1/runs/r/obj".into(),
            max_size: 100,
            expires_at: time::OffsetDateTime::now_utc() + Duration::from_secs(600),
            url: "/api/v1/transfer/v1.fixture".to_owned(),
            presigned: true,
            headers: Default::default(),
        }
    }

    async fn serve(name: &'static str) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let app = axum::Router::new().route(
            "/api/v1/transfer/{token}",
            get(move |headers: HeaderMap| async move {
                let secret = headers
                    .get("x-mrl-launch-secret")
                    .map(|v| v.to_str().unwrap().to_owned())
                    .unwrap_or_default();
                format!("{name}:{secret}")
            }),
        );
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        base
    }

    /// The desktop app moves the core's HTTP port and launch secret at every launch and
    /// rewrites the agent's settings file; a running agent's next request follows it.
    #[tokio::test]
    async fn a_rewritten_settings_file_moves_the_next_request() {
        let (first, second) = (serve("first").await, serve("second").await);
        let dir = tempfile::tempdir().unwrap();
        let settings = dir.path().join("agent.toml");
        let secret = dir.path().join("launch-secret");
        let write = |base: &str, value: &str| {
            std::fs::write(&secret, format!("{value}\n")).unwrap();
            let text = format!(
                "state_dir = {:?}\n[transfer]\nserver_url = {base:?}\nserver_launch_secret_file = {:?}\n",
                dir.path().join("state").to_string_lossy(),
                secret.to_string_lossy()
            );
            let tmp = settings.with_extension("tmp");
            std::fs::write(&tmp, text).unwrap();
            std::fs::rename(&tmp, &settings).unwrap();
        };
        write(&first, "one");
        let (cfg, _) = crate::config::AgentConfig::load(Some(&settings)).unwrap();
        let client = TransferClient::new(&cfg.transfer).unwrap();
        let t = ticket();
        let dest = dir.path().join("a.txt");
        client.download(&t, &dest, None).await.unwrap();
        assert_eq!(std::fs::read_to_string(&dest).unwrap(), "first:one");

        write(&second, "two");
        tokio::time::sleep(Duration::from_millis(300)).await;
        let dest = dir.path().join("b.txt");
        client.download(&t, &dest, None).await.unwrap();
        assert_eq!(std::fs::read_to_string(&dest).unwrap(), "second:two");

        // A broken rewrite keeps the last good address.
        std::fs::write(&settings, "[transfer\n").unwrap();
        tokio::time::sleep(Duration::from_millis(300)).await;
        let dest = dir.path().join("c.txt");
        client.download(&t, &dest, None).await.unwrap();
        assert_eq!(std::fs::read_to_string(&dest).unwrap(), "second:two");
    }
}
