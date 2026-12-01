//! One SSH session for the installer: sign in with the user's own keys (SSH agent,
//! `~/.ssh/config` `IdentityFile`s, `~/.ssh/id_*`) or a password typed for this install only,
//! run commands, and stream a file to a command's standard input.
//!
//! Host keys are checked against the core's own `known_hosts`, the same file the SSH transport
//! uses: an unknown host stops with its fingerprint (MRL-LINK-185) until the user confirms it,
//! a changed key stops as a possible attack (MRL-LINK-186). Nothing here is stored: a password
//! lives only in this session's memory.

use crate::transports::ssh::{fingerprint, SshTarget};
use crate::transports::{codes as link_codes, split_host_port, tcp_connect, CONNECT_TIMEOUT};
use russh::client::{AuthResult, Handle, Handler};
use russh::keys::{HashAlg, PrivateKeyWithHashAlg, PublicKey, PublicKeyOrCertificate};
use russh::ChannelMsg;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use super::{codes, InstallError};

/// Output kept per stream of one command (more is cut).
const MAX_OUTPUT: usize = 256 << 10;

/// What one remote command did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Output {
    /// Exit status (`None`: the command ended without one, like after a signal).
    pub status: Option<u32>,
    /// Standard output, as text.
    pub stdout: String,
    /// Standard error, as text.
    pub stderr: String,
}

impl Output {
    /// True when the command exited with status 0.
    pub fn ok(&self) -> bool {
        self.status == Some(0)
    }

    /// The last non-empty line of standard error (or output), for messages.
    pub fn last_line(&self) -> String {
        let pick = |s: &str| {
            s.lines()
                .rev()
                .map(str::trim)
                .find(|l| !l.is_empty())
                .map(|l| l.chars().take(300).collect::<String>())
        };
        pick(&self.stderr)
            .or_else(|| pick(&self.stdout))
            .unwrap_or_else(|| "no output".to_owned())
    }
}

#[derive(Debug, Clone)]
enum HostKey {
    Known,
    Unknown(PublicKey),
    Changed(usize),
    Unreadable(String),
}

struct Checker {
    known_hosts: PathBuf,
    host: String,
    port: u16,
    seen: Arc<Mutex<Option<HostKey>>>,
}

impl Handler for Checker {
    type Error = russh::Error;

    async fn check_server_key(
        &mut self,
        key: &PublicKeyOrCertificate,
    ) -> Result<bool, Self::Error> {
        let key = match key {
            PublicKeyOrCertificate::PublicKey { key, .. } => key.clone(),
            PublicKeyOrCertificate::Certificate(c) => PublicKey::new(c.public_key().clone(), ""),
        };
        let verdict = match russh::keys::check_known_hosts_path(
            &self.host,
            self.port,
            &key,
            &self.known_hosts,
        ) {
            Ok(true) => HostKey::Known,
            Ok(false) => HostKey::Unknown(key),
            Err(russh::keys::Error::KeyChanged { line }) => HostKey::Changed(line),
            Err(e) => HostKey::Unreadable(e.to_string()),
        };
        let ok = matches!(verdict, HostKey::Known);
        if let Ok(mut s) = self.seen.lock() {
            *s = Some(verdict);
        }
        Ok(ok)
    }
}

/// How to sign in.
#[derive(Clone, Default)]
pub struct Credentials {
    /// A password typed for this install only (never stored or logged).
    pub password: Option<String>,
}

impl std::fmt::Debug for Credentials {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Credentials")
            .field("password", &self.password.as_ref().map(|_| "<hidden>"))
            .finish()
    }
}

/// An open, signed-in SSH session.
pub struct Session {
    handle: Handle<Checker>,
    /// Where it is connected.
    pub target: SshTarget,
    /// True when the password signed in (no key did).
    pub by_password: bool,
}

fn host_port(t: &SshTarget) -> String {
    if t.hostname.contains(':') && !t.hostname.starts_with('[') {
        format!("[{}]:{}", t.hostname, t.port)
    } else {
        format!("{}:{}", t.hostname, t.port)
    }
}

async fn rsa_hash(handle: &Handle<Checker>, key: &russh::keys::PrivateKey) -> Option<HashAlg> {
    if !key.algorithm().is_rsa() {
        return None;
    }
    handle
        .best_supported_rsa_hash()
        .await
        .ok()
        .flatten()
        .flatten()
}

impl Session {
    /// Connects to `target`, checks its host key and signs in.
    pub async fn open(
        target: &SshTarget,
        known_hosts: &std::path::Path,
        creds: &Credentials,
    ) -> Result<Self, InstallError> {
        let address = host_port(target);
        if split_host_port(&address).is_none() {
            return Err(InstallError::new(
                link_codes::UNREACHABLE,
                format!("{address:?} is not a host the app can reach"),
            ));
        }
        let tcp = tcp_connect(&address)
            .await
            .map_err(|e| InstallError::new(e.code(), e.to_string()))?;
        let seen = Arc::new(Mutex::new(None));
        let config = Arc::new(russh::client::Config {
            inactivity_timeout: Some(Duration::from_secs(600)),
            keepalive_interval: Some(Duration::from_secs(20)),
            ..Default::default()
        });
        let checker = Checker {
            known_hosts: known_hosts.to_path_buf(),
            host: target.hostname.clone(),
            port: target.port,
            seen: seen.clone(),
        };
        let connect = russh::client::connect_stream(config, tcp, checker);
        let result = tokio::time::timeout(CONNECT_TIMEOUT, connect).await;
        let verdict = seen.lock().ok().and_then(|s| s.clone());
        match verdict {
            Some(HostKey::Unknown(k)) => {
                return Err(InstallError::new(
                    link_codes::HOST_KEY_UNKNOWN,
                    format!(
                        "this is the first SSH connection to {address}; confirm that its key fingerprint is {} (on that machine: `ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub`)",
                        fingerprint(&k)
                    ),
                )
                .with_fingerprint(fingerprint(&k)))
            }
            Some(HostKey::Changed(line)) => {
                return Err(InstallError::new(
                    link_codes::HOST_KEY_CHANGED,
                    format!(
                        "the SSH key of {address} changed since you confirmed it (known_hosts line {line}); someone may be intercepting the connection"
                    ),
                ))
            }
            Some(HostKey::Unreadable(e)) => {
                return Err(InstallError::new(
                    link_codes::UNREACHABLE,
                    format!("could not read {}: {e}", known_hosts.display()),
                ))
            }
            Some(HostKey::Known) | None => {}
        }
        let mut handle = match result {
            Ok(Ok(h)) => h,
            Ok(Err(e)) => {
                return Err(InstallError::new(
                    link_codes::UNREACHABLE,
                    format!("the SSH handshake with {address} failed: {e}"),
                ))
            }
            Err(_) => {
                return Err(InstallError::new(
                    link_codes::UNREACHABLE,
                    format!(
                        "{address} accepted the connection but did not finish the SSH handshake"
                    ),
                ))
            }
        };
        let by_password = sign_in(&mut handle, target, creds).await?;
        Ok(Self {
            handle,
            target: target.clone(),
            by_password,
        })
    }

    /// Runs `command` (in the remote login shell) with `stdin` as its input, at most `limit`.
    pub async fn run_with_input(
        &self,
        command: &str,
        stdin: Option<&[u8]>,
        limit: Duration,
    ) -> Result<Output, InstallError> {
        let lost = |e: russh::Error| {
            InstallError::new(
                link_codes::UNREACHABLE,
                format!(
                    "the SSH connection to {} dropped ({e})",
                    host_port(&self.target)
                ),
            )
        };
        let run = async {
            let channel = self.handle.channel_open_session().await.map_err(lost)?;
            channel.exec(true, command).await.map_err(lost)?;
            // Read while sending: a command that stops early (a failed step) closes the
            // channel, and its output and exit status still come back instead of the input
            // waiting forever for room the other side will never give.
            let (mut read, write) = channel.split();
            let send = async {
                if let Some(bytes) = stdin {
                    for chunk in bytes.chunks(256 << 10) {
                        write.data_bytes(chunk.to_vec()).await?;
                    }
                }
                write.eof().await
            };
            tokio::pin!(send);
            let (mut out, mut err, mut status) = (Vec::new(), Vec::new(), None);
            let (mut sent, mut send_error) = (false, None);
            loop {
                tokio::select! {
                    r = &mut send, if !sent => {
                        sent = true;
                        send_error = r.err();
                    }
                    msg = read.wait() => match msg {
                        None => break,
                        Some(ChannelMsg::Data { data }) if out.len() < MAX_OUTPUT => {
                            out.extend_from_slice(&data);
                        }
                        Some(ChannelMsg::ExtendedData { data, .. }) if err.len() < MAX_OUTPUT => {
                            err.extend_from_slice(&data);
                        }
                        Some(ChannelMsg::ExitStatus { exit_status }) => status = Some(exit_status),
                        Some(_) => {}
                    },
                }
            }
            if let (None, Some(e)) = (status, send_error) {
                return Err(lost(e));
            }
            Ok(Output {
                status,
                stdout: String::from_utf8_lossy(&out).into_owned(),
                stderr: String::from_utf8_lossy(&err).into_owned(),
            })
        };
        tokio::time::timeout(limit, run).await.unwrap_or_else(|_| {
            Err(InstallError::new(
                codes::COMMAND_FAILED,
                format!(
                    "a command on {} did not finish within {} s",
                    self.target.alias,
                    limit.as_secs()
                ),
            ))
        })
    }

    /// Runs `command` without input, at most `limit`.
    pub async fn run(&self, command: &str, limit: Duration) -> Result<Output, InstallError> {
        self.run_with_input(command, None, limit).await
    }

    /// Ends the session.
    pub async fn close(self) {
        let _ = self
            .handle
            .disconnect(russh::Disconnect::ByApplication, "", "en")
            .await;
    }
}

/// Tries the SSH agent, then the key files, then the password. True: the password worked.
async fn sign_in(
    handle: &mut Handle<Checker>,
    target: &SshTarget,
    creds: &Credentials,
) -> Result<bool, InstallError> {
    let user = target.user.clone();
    if agent_sign_in(handle, &user).await {
        return Ok(false);
    }
    for path in &target.identity_files {
        let Ok(k) = russh::keys::load_secret_key(path, None) else {
            continue;
        };
        let hash = rsa_hash(handle, &k).await;
        let key = PrivateKeyWithHashAlg::new(Arc::new(k), hash);
        if matches!(
            handle.authenticate_publickey(&user, key).await,
            Ok(AuthResult::Success)
        ) {
            return Ok(false);
        }
    }
    if let Some(password) = &creds.password {
        if matches!(
            handle.authenticate_password(&user, password.clone()).await,
            Ok(AuthResult::Success)
        ) {
            return Ok(true);
        }
        return Err(InstallError::new(
            codes::SIGN_IN_REFUSED,
            format!(
                "{} refused the password and every SSH key the app tried for user {user}; check the user name and password",
                host_port(target)
            ),
        ));
    }
    Err(InstallError::new(
        codes::SIGN_IN_REFUSED,
        format!(
            "{} refused every SSH key the app tried for user {user}; add your public key there with `ssh-copy-id {user}@{}`, or type the password once",
            host_port(target),
            target.alias
        ),
    ))
}

async fn agent_sign_in(handle: &mut Handle<Checker>, user: &str) -> bool {
    #[cfg(unix)]
    let agent = russh::keys::agent::client::AgentClient::connect_env().await;
    #[cfg(windows)]
    let agent =
        russh::keys::agent::client::AgentClient::connect_named_pipe(r"\\.\pipe\openssh-ssh-agent")
            .await;
    let Ok(mut agent) = agent else {
        return false;
    };
    let Ok(ids) = agent.request_identities().await else {
        return false;
    };
    for id in ids {
        let key = id.public_key().into_owned();
        let hash = if key.algorithm().is_rsa() {
            handle
                .best_supported_rsa_hash()
                .await
                .ok()
                .flatten()
                .flatten()
        } else {
            None
        };
        if matches!(
            handle
                .authenticate_publickey_with(user, key, hash, &mut agent)
                .await,
            Ok(AuthResult::Success)
        ) {
            return true;
        }
    }
    false
}

/// The public key the app signs in with later (the SSH agent's first key, else the first
/// `~/.ssh/id_*.pub` that has a private key next to it), as an `authorized_keys` line.
pub async fn own_public_key(target: &SshTarget) -> Option<String> {
    #[cfg(unix)]
    {
        if let Ok(mut agent) = russh::keys::agent::client::AgentClient::connect_env().await {
            if let Ok(ids) = agent.request_identities().await {
                if let Some(k) = ids.first().and_then(|id| id.public_key().to_openssh().ok()) {
                    return Some(k);
                }
            }
        }
    }
    target.identity_files.iter().find_map(|private| {
        if !private.is_file() {
            return None;
        }
        let mut public = private.as_os_str().to_owned();
        public.push(".pub");
        let text = std::fs::read_to_string(PathBuf::from(public)).ok()?;
        let line = text.lines().next()?.trim().to_owned();
        (line.starts_with("ssh-") || line.starts_with("ecdsa-")).then_some(line)
    })
}
