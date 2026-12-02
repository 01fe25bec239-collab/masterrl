//! The add-machine wizard's endpoints: which transport, can the app sign in over SSH, confirm
//! a host key, the hosts in `~/.ssh/config`, and the connection test of an agent that waits.

use super::{authorize_any, Machines};
use crate::app::AppState;
use crate::error::{ApiError, ErrorCode, FieldError};
use crate::modules::jobs::JobsError;
use crate::modules::ssh_install::session::{Credentials, Session};
use crate::modules::ssh_install::{parse_uname, Platform};
use crate::seams::RequestContext;
use crate::transports::ssh::{Ssh, SshTarget};
use crate::transports::{Check, ConnectionReport, Endpoint, TransportKind};
use axum::extract::State;
use axum::{Extension, Json};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::Duration;

/// What the person says about the machine.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields, default)]
pub struct MachinesTransportAnswers {
    /// It is in the same home or office network as this computer.
    pub same_network: bool,
    /// You can already sign in to it with SSH.
    pub ssh: bool,
    /// It can only make outgoing connections (no VPN allowed, nothing reaches it).
    pub outbound_only: bool,
}

/// One way to connect, with when to use it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, utoipa::ToSchema)]
pub struct MachinesTransportOption {
    /// `direct`, `ssh`, `tailscale` or `cloudflare_tunnel`.
    pub transport: TransportKind,
    /// Plain name.
    pub label: String,
    /// When to use it.
    pub when: String,
    /// True for the recommended one.
    pub recommended: bool,
}

/// The recommendation and every option.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, utoipa::ToSchema)]
pub struct MachinesTransportAdvice {
    /// The recommended transport.
    pub recommended: TransportKind,
    /// Why, in one sentence.
    pub reason: String,
    /// Every transport, the recommended one first.
    pub options: Vec<MachinesTransportOption>,
}

const OPTIONS: [(TransportKind, &str, &str); 4] = [
    (
        TransportKind::Direct,
        "Local network",
        "The machine is in the same home or office network.",
    ),
    (
        TransportKind::Ssh,
        "SSH",
        "You can already sign in to the machine with SSH. The app installs the agent for you.",
    ),
    (
        TransportKind::Tailscale,
        "Tailscale",
        "The machine is somewhere else. Tailscale makes a private network between your machines.",
    ),
    (
        TransportKind::CloudflareTunnel,
        "Cloudflare Tunnel",
        "The machine can only make outgoing connections and no VPN is allowed.",
    ),
];

/// The transport to recommend: outbound only → Cloudflare Tunnel; SSH works → SSH (one-click
/// install, nothing opened); same network → local network; else → Tailscale.
pub fn recommend(a: MachinesTransportAnswers) -> MachinesTransportAdvice {
    let (recommended, reason) = if a.outbound_only {
        (
            TransportKind::CloudflareTunnel,
            "The machine only makes outgoing connections, so a Cloudflare Tunnel lets the app reach it.",
        )
    } else if a.ssh {
        (
            TransportKind::Ssh,
            "You can sign in with SSH, so the app installs the agent in one click and opens no port.",
        )
    } else if a.same_network {
        (
            TransportKind::Direct,
            "The machine is in your network, so the app connects to it directly.",
        )
    } else {
        (
            TransportKind::Tailscale,
            "The machine is somewhere else, so Tailscale gives both a private network.",
        )
    };
    let mut options: Vec<MachinesTransportOption> = OPTIONS
        .iter()
        .map(|(t, label, when)| MachinesTransportOption {
            transport: *t,
            label: (*label).to_owned(),
            when: (*when).to_owned(),
            recommended: *t == recommended,
        })
        .collect();
    options.sort_by_key(|o| !o.recommended);
    MachinesTransportAdvice {
        recommended,
        reason: reason.to_owned(),
        options,
    }
}

#[utoipa::path(post, path = "/machines/transport-advice", tag = "machines", operation_id = "machines_transport_advice",
    request_body = MachinesTransportAnswers,
    responses((status = 200, body = MachinesTransportAdvice)))]
/// Which way to connect a machine, from three plain questions.
pub async fn transport_advice(
    State(state): State<AppState>,
    ctx: RequestContext,
    Json(answers): Json<MachinesTransportAnswers>,
) -> Result<Json<MachinesTransportAdvice>, JobsError> {
    authorize_any(&state, &ctx, "compute.read").await?;
    Ok(Json(recommend(answers)))
}

/// `POST /machines/ssh-check`: can the app sign in, and what system is it.
#[derive(Clone, Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub struct MachinesSshCheck {
    /// Host name, address or `~/.ssh/config` alias.
    pub host: String,
    /// SSH port (default: from `~/.ssh/config`, else 22).
    #[serde(default)]
    pub port: Option<u16>,
    /// SSH user (default: from `~/.ssh/config`, else this account's name).
    #[serde(default)]
    pub user: Option<String>,
    /// A password, used for this check only and never stored. Keys are tried first.
    #[serde(default)]
    pub password: Option<String>,
}

impl std::fmt::Debug for MachinesSshCheck {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MachinesSshCheck")
            .field("host", &self.host)
            .field("port", &self.port)
            .field("user", &self.user)
            .finish_non_exhaustive()
    }
}

/// What the SSH check found.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, utoipa::ToSchema)]
pub struct MachinesSshCheckResult {
    /// True when the app signed in and the system can run the agent.
    pub ok: bool,
    /// Steps in order; the first failing one is last.
    pub steps: Vec<Check>,
    /// The failing step's code (its guidance has the fix).
    pub code: Option<String>,
    /// First connection: the host key fingerprint to confirm.
    pub fingerprint: Option<String>,
    /// The machine's system, when found.
    pub platform: Option<Platform>,
    /// True when only the password worked (the install then adds your SSH key).
    pub password_used: bool,
}

/// Checks an SSH host value (an alias, name or address, no options or spaces).
pub fn check_host(host: &str) -> Result<(), ApiError> {
    let ok = !host.is_empty()
        && host.len() <= 255
        && !host.starts_with('-')
        && host
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_.:[]%".contains(&b));
    if ok {
        Ok(())
    } else {
        Err(ApiError::validation(vec![FieldError::new(
            "/host",
            ErrorCode::FieldValue,
            "This is not a host name, address or SSH alias.",
            "Use a name like gpu-box, an address like 192.168.1.20, or a Host from ~/.ssh/config.",
        )]))
    }
}

/// Checks an SSH user value.
pub fn check_user(user: Option<&str>) -> Result<(), ApiError> {
    match user {
        Some(u)
            if u.is_empty()
                || u.len() > 64
                || u.starts_with('-')
                || !u
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b)) =>
        {
            Err(ApiError::validation(vec![FieldError::new(
                "/user",
                ErrorCode::FieldValue,
                "This is not a user name.",
                "Use the name you sign in with, like ubuntu.",
            )]))
        }
        _ => Ok(()),
    }
}

#[utoipa::path(post, path = "/machines/ssh-check", tag = "machines", operation_id = "machines_ssh_check",
    request_body = MachinesSshCheck,
    responses((status = 200, body = MachinesSshCheckResult),
        (status = 422, description = "The host or user can't be used", body = crate::error::Problem)))]
/// Signs in over SSH and finds the machine's system: the wizard's step before the install.
pub async fn ssh_check(
    State(state): State<AppState>,
    Extension(m): Extension<Arc<Machines>>,
    ctx: RequestContext,
    Json(body): Json<MachinesSshCheck>,
) -> Result<Json<MachinesSshCheckResult>, JobsError> {
    authorize_any(&state, &ctx, "compute.manage").await?;
    check_host(&body.host)?;
    check_user(body.user.as_deref())?;
    let target = SshTarget::resolve(
        &body.host,
        body.port,
        body.user.as_deref(),
        m.installer.ssh_config.as_deref(),
    );
    let mut out = MachinesSshCheckResult {
        ok: false,
        steps: Vec::new(),
        code: None,
        fingerprint: None,
        platform: None,
        password_used: false,
    };
    let creds = Credentials {
        password: body.password.clone(),
    };
    let session = match Session::open(&target, &m.installer.known_hosts, &creds).await {
        Ok(s) => s,
        Err(e) => {
            out.steps.push(Check {
                name: "connect".into(),
                ok: false,
                detail: e.detail,
            });
            out.code = Some(e.code);
            out.fingerprint = e.fingerprint;
            return Ok(Json(out));
        }
    };
    out.password_used = session.by_password;
    out.steps.push(Check {
        name: "connect".into(),
        ok: true,
        detail: format!("signed in to {} as {}", target.hostname, target.user),
    });
    let limit = Duration::from_secs(20);
    let uname = session.run("uname -s -m", limit).await;
    let found = match uname {
        Ok(o) if o.ok() => parse_uname(&o.stdout).map(|(os, arch)| Platform {
            os,
            arch,
            wsl: false,
        }),
        _ => None,
    };
    let found = match found {
        Some(p) => Some(p),
        None => match session.run("wsl.exe -e uname -s -m", limit).await {
            Ok(o) if o.ok() => parse_uname(&o.stdout).map(|(os, arch)| Platform {
                os,
                arch,
                wsl: true,
            }),
            _ => None,
        },
    };
    session.close().await;
    match found {
        Some(p) => {
            out.steps.push(Check {
                name: "detect".into(),
                ok: true,
                detail: p.label(),
            });
            out.platform = Some(p);
            out.ok = true;
        }
        None => {
            out.steps.push(Check {
                name: "detect".into(),
                ok: false,
                detail: "the agent runs on Linux, macOS and Windows with WSL2; this machine is none of these (on Windows, run `wsl --install` first)".into(),
            });
            out.code = Some(crate::modules::ssh_install::codes::UNSUPPORTED.to_owned());
        }
    }
    Ok(Json(out))
}

/// `POST /machines/ssh-trust`: the person confirmed the host key.
#[derive(Debug, Clone, Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub struct MachinesTrustHostKey {
    /// Host name, address or `~/.ssh/config` alias.
    pub host: String,
    /// SSH port.
    #[serde(default)]
    pub port: Option<u16>,
    /// The fingerprint shown (`SHA256:…`), as the person compared it.
    pub fingerprint: String,
}

#[utoipa::path(post, path = "/machines/ssh-trust", tag = "machines", operation_id = "machines_trust_host_key",
    request_body = MachinesTrustHostKey,
    responses((status = 204, description = "Saved; the app trusts this key for this host."),
        (status = 422, description = "The host now shows another key, or the values can't be used", body = crate::error::Problem)))]
/// Trusts a host's SSH key after the person compared its fingerprint. The key compared is the
/// key saved (one handshake), so a host that shows another key is never trusted.
pub async fn trust_host_key(
    State(state): State<AppState>,
    Extension(m): Extension<Arc<Machines>>,
    ctx: RequestContext,
    Json(body): Json<MachinesTrustHostKey>,
) -> Result<axum::http::StatusCode, JobsError> {
    authorize_any(&state, &ctx, "compute.manage").await?;
    check_host(&body.host)?;
    if !body.fingerprint.starts_with("SHA256:") || body.fingerprint.len() > 100 {
        return Err(ApiError::validation(vec![FieldError::new(
            "/fingerprint",
            ErrorCode::FieldValue,
            "This is not an SSH key fingerprint.",
            "Copy the SHA256:… value the check showed.",
        )])
        .into());
    }
    let target = SshTarget::resolve(
        &body.host,
        body.port,
        None,
        m.installer.ssh_config.as_deref(),
    );
    let target_label = format!("{} {}", body.host, body.fingerprint);
    let mut tx = m.db.begin().await?;
    super::audit(
        &mut tx,
        &state,
        &ctx,
        "machines.trust_host_key_requested",
        &target_label,
    )
    .await?;
    tx.commit().await.map_err(crate::db::DbError::from)?;
    let env = m.gateway.transport_env();
    let ssh = Ssh::new(target, 1, None, env.known_hosts, env.secrets);
    let trusted = ssh.trust_host_key(&body.fingerprint).await;
    let outcome = if trusted.is_ok() {
        crate::seams::AuditOutcome::Success
    } else {
        crate::seams::AuditOutcome::Failed
    };
    let mut tx = m.db.begin().await?;
    super::audit_outcome(
        &mut tx,
        &state,
        &ctx,
        "machines.trust_host_key",
        &target_label,
        outcome,
    )
    .await?;
    tx.commit().await.map_err(crate::db::DbError::from)?;
    trusted.map_err(|e| {
        JobsError::from(ApiError::validation(vec![FieldError::new(
            "/fingerprint",
            ErrorCode::FieldValue,
            e.to_string(),
            "Run the check again and compare the fingerprint it shows.",
        )]))
    })?;
    Ok(axum::http::StatusCode::NO_CONTENT)
}

/// A host from `~/.ssh/config`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, utoipa::ToSchema)]
pub struct MachinesSshHost {
    /// The alias (`Host` line).
    pub alias: String,
    /// Where it goes (`HostName`).
    pub hostname: String,
    /// User.
    pub user: String,
    /// Port.
    pub port: u16,
}

/// The plain aliases (no `*`, `?` or `!`) of an SSH client config, in file order.
pub fn aliases(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        let Some((key, rest)) = line.split_once(|c: char| c.is_whitespace() || c == '=') else {
            continue;
        };
        if !key.eq_ignore_ascii_case("host") {
            continue;
        }
        for alias in rest.trim_start_matches('=').split_whitespace() {
            if !alias.contains(['*', '?', '!'])
                && check_host(alias).is_ok()
                && !out.iter().any(|a| a == alias)
            {
                out.push(alias.to_owned());
            }
        }
    }
    out
}

#[utoipa::path(get, path = "/machines/ssh-hosts", tag = "machines", operation_id = "machines_ssh_hosts",
    responses((status = 200, body = Vec<MachinesSshHost>)))]
/// The hosts in this computer's `~/.ssh/config`, to pick from.
pub async fn ssh_hosts(
    State(state): State<AppState>,
    Extension(m): Extension<Arc<Machines>>,
    ctx: RequestContext,
) -> Result<Json<Vec<MachinesSshHost>>, JobsError> {
    authorize_any(&state, &ctx, "compute.manage").await?;
    let path = m.installer.ssh_config.clone();
    let text = match &path {
        Some(p) => tokio::fs::read_to_string(p).await.unwrap_or_default(),
        None => String::new(),
    };
    let hosts = aliases(&text)
        .into_iter()
        .take(500)
        .map(|alias| {
            let t = crate::transports::ssh::parse_config(&text, &alias);
            MachinesSshHost {
                alias,
                hostname: t.hostname,
                user: t.user,
                port: t.port,
            }
        })
        .collect();
    Ok(Json(hosts))
}

/// `POST /machines/connection-test`.
#[derive(Debug, Clone, Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub struct MachinesConnectionTest {
    /// How the core reaches the machine's agent.
    pub endpoint: Endpoint,
}

#[utoipa::path(post, path = "/machines/connection-test", tag = "machines", operation_id = "machines_connection_test",
    request_body = MachinesConnectionTest,
    responses((status = 200, body = ConnectionReport),
        (status = 422, description = "The endpoint can't be used", body = crate::error::Problem)))]
/// Tries to reach a machine's agent the way the core would, step by step, with plain fixes.
pub async fn connection_test(
    State(state): State<AppState>,
    Extension(m): Extension<Arc<Machines>>,
    ctx: RequestContext,
    Json(body): Json<MachinesConnectionTest>,
) -> Result<Json<ConnectionReport>, JobsError> {
    authorize_any(&state, &ctx, "compute.manage").await?;
    if let Some(p) = body.endpoint.problems().into_iter().next() {
        return Err(ApiError::validation(vec![FieldError::new(
            "/endpoint",
            ErrorCode::FieldValue,
            p.clone(),
            p,
        )])
        .into());
    }
    if let Endpoint::Ssh { host, user, .. } = &body.endpoint {
        check_host(host)?;
        check_user(user.as_deref())?;
    }
    // Secret-store keys are for operators' saved endpoints, not for this test.
    if matches!(
        &body.endpoint,
        Endpoint::Ssh {
            key_secret: Some(_),
            ..
        }
    ) {
        return Err(ApiError::validation(vec![FieldError::new(
            "/endpoint/key_secret",
            ErrorCode::FieldValue,
            "The connection test signs in with your own SSH keys.",
            "Leave key_secret out.",
        )])
        .into());
    }
    let transport = body.endpoint.transport(&m.gateway.transport_env());
    Ok(Json(transport.connection_test().await))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn advice(same_network: bool, ssh: bool, outbound_only: bool) -> TransportKind {
        recommend(MachinesTransportAnswers {
            same_network,
            ssh,
            outbound_only,
        })
        .recommended
    }

    #[test]
    fn each_case_gets_its_transport() {
        assert_eq!(advice(true, false, false), TransportKind::Direct);
        assert_eq!(advice(true, true, false), TransportKind::Ssh);
        assert_eq!(advice(false, true, false), TransportKind::Ssh);
        assert_eq!(advice(false, false, false), TransportKind::Tailscale);
        assert_eq!(advice(false, false, true), TransportKind::CloudflareTunnel);
        assert_eq!(advice(true, true, true), TransportKind::CloudflareTunnel);
        let a = recommend(MachinesTransportAnswers::default());
        assert_eq!(a.options.len(), 4);
        assert!(a.options[0].recommended);
        assert_eq!(a.options.iter().filter(|o| o.recommended).count(), 1);
    }

    #[test]
    fn host_and_user_values_are_checked() {
        for ok in [
            "gpu-box",
            "192.168.1.20",
            "[fd7a::5]",
            "lab.example.org",
            "gpu_1",
        ] {
            assert!(check_host(ok).is_ok(), "{ok}");
        }
        for bad in [
            "",
            "-oProxyCommand=x",
            "a b",
            "a;b",
            "a$(x)",
            &"h".repeat(300),
        ] {
            assert!(check_host(bad).is_err(), "{bad}");
        }
        assert!(check_user(None).is_ok() && check_user(Some("ubuntu")).is_ok());
        assert!(check_user(Some("-l")).is_err() && check_user(Some("a b")).is_err());
    }

    #[test]
    fn plain_aliases_come_from_the_config() {
        let text =
            "Host gpu-1 gpu-2\n  HostName 10.0.0.5\nHost *\n  User me\nHost !old lab=\nhost=box\n";
        assert_eq!(aliases(text), ["gpu-1", "gpu-2", "box"]);
    }
}
