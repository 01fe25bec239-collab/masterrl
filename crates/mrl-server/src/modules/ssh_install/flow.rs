//! The install steps (see the module docs). Every step is recorded as it ends; the first
//! failing one ends the install with its code.

use super::session::{own_public_key, Credentials, Output, Session};
use super::store::{self, InstallRow, Step};
use super::{
    codes, parse_uname, sh_word, this_computer, Builds, InstallError, LocalShell, Os, Platform,
    Shell, SshShell, Wrap,
};
use crate::app::AppState;
use crate::db::Db;
use crate::modules::machines::Machines;
use crate::modules::nodes::store::Lifecycle;
use crate::seams::{AuditEvent, AuditOutcome, AuditSink, RequestContext};
use crate::transports::ssh::SshTarget;
use crate::transports::Endpoint;
use std::path::PathBuf;
use std::time::Duration;
use time::OffsetDateTime;
use uuid::Uuid;

/// The `target` of an install on the computer running the core.
pub const THIS_COMPUTER: &str = "this_computer";

/// Where the agent goes on every machine.
const BIN: &str = "$HOME/.local/bin/mrl-agent";
const RESTART_PENDING: &str = "$HOME/.local/bin/.mrl-agent.restart-pending";

/// What an install needs from the core.
#[derive(Clone)]
pub struct Installer {
    /// The app database.
    pub db: Db,
    /// The core's own `known_hosts` (the SSH transport's).
    pub known_hosts: PathBuf,
    /// SSH client config for host aliases.
    pub ssh_config: Option<PathBuf>,
    /// Where agent builds are.
    pub builds: Builds,
    /// The loopback port SSH-installed agents wait on.
    pub agent_port: u16,
    /// The core's gRPC port (this computer's agent dials it).
    pub grpc_port: u16,
    /// This computer's agent settings file (`[desktop] agent_config`), passed with `--config`.
    pub local_agent_config: Option<PathBuf>,
    /// Longest one command may take.
    pub command_limit: Duration,
    /// Longest the enrollment and the wait for ONLINE may take.
    pub verify_limit: Duration,
}

/// Where to install.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Target {
    /// The computer running the core.
    ThisComputer,
    /// Another machine over SSH.
    Ssh {
        /// Host, address or `~/.ssh/config` alias.
        host: String,
        /// Port (else from the config, else 22).
        port: Option<u16>,
        /// User (else from the config, else this account).
        user: Option<String>,
    },
}

impl Target {
    /// The target of a stored install.
    pub fn of(row: &InstallRow) -> Self {
        if row.target == THIS_COMPUTER {
            Self::ThisComputer
        } else {
            Self::Ssh {
                host: row.target.clone(),
                port: row.ssh_port.and_then(|p| u16::try_from(p).ok()),
                user: row.ssh_user.clone(),
            }
        }
    }
}

struct Run<'a> {
    inst: &'a Installer,
    row: &'a InstallRow,
    audit: &'a dyn AuditSink,
    trace_id: &'a str,
    transfer: Option<(&'a AppState, &'a Machines, &'a RequestContext)>,
}

impl Run<'_> {
    async fn pass(&self, name: &str, detail: impl Into<String>) {
        self.record(name, true, detail.into()).await;
    }

    async fn record(&self, name: &str, ok: bool, detail: String) {
        let step = Step {
            name: name.to_owned(),
            ok,
            detail,
        };
        if let Err(e) = store::step(&self.inst.db, self.row.id, &step).await {
            tracing::warn!(error = %e, install = %self.row.id, "install step not saved");
        }
    }

    /// Runs `f` as step `name`: recorded as passed with its text, or failed with the error.
    async fn step<T>(
        &self,
        name: &str,
        f: impl std::future::Future<Output = Result<(T, String), InstallError>>,
    ) -> Result<T, InstallError> {
        match f.await {
            Ok((v, detail)) => {
                self.pass(name, detail).await;
                Ok(v)
            }
            Err(e) => {
                self.record(name, false, e.detail.clone()).await;
                Err(e)
            }
        }
    }
}

/// Fails with the command's last line unless it exited 0.
fn ok(out: Output, what: &str) -> Result<Output, InstallError> {
    if out.ok() {
        Ok(out)
    } else {
        Err(InstallError::new(
            codes::COMMAND_FAILED,
            format!("{what} failed on the machine: {}", out.last_line()),
        ))
    }
}

fn state_dir(p: &Platform) -> &'static str {
    match p.os {
        Os::Macos => r"$HOME/Library/Application\ Support/MasterRL/agent",
        Os::Linux => "${XDG_STATE_HOME:-$HOME/.local/state}/masterrl/agent",
    }
}

/// Prints `file`'s SHA-256. Grouped with braces, not a subshell: `$(` + `(` would read as
/// arithmetic `$((` where the caller captures it.
fn sha256_cmd(file: &str) -> String {
    format!("{{ sha256sum {file} 2>/dev/null || shasum -a 256 {file}; }} | cut -d' ' -f1")
}

/// Prints the installed agent's SHA-256, if there is one.
fn have_script() -> String {
    format!("f={BIN}; if [ -f $f ]; then {}; fi", sha256_cmd("$f"))
}

/// Reads the agent from standard input, checks it is `sha`, and puts it in place.
fn upload_script(sha: &str) -> String {
    let part = "$HOME/.local/bin/.mrl-agent.part";
    format!(
        "set -e; umask 022; mkdir -p $HOME/.local/bin; cat > {part}; s=$({}); if [ x$s != x{sha} ]; then rm -f {part}; echo the uploaded file was damaged on the way >&2; exit 4; fi; chmod 755 {part}; touch {RESTART_PENDING}; mv -f {part} {BIN}",
        sha256_cmd(part)
    )
}

/// The `node_…` id in an identity file or the enroll command's output.
fn node_in(text: &str) -> Option<String> {
    text.match_indices("node_").find_map(|(start, _)| {
        let id: String = text[start..]
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        id.parse::<mrl_domain::ids::NodeId>().ok().map(|_| id)
    })
}

/// A new join token (`mrlj_` + 256 random bits + `_` + the CA fingerprint), as P18 makes them.
fn new_token(ca: &str) -> Result<String, InstallError> {
    let mut secret = [0u8; 32];
    getrandom::fill(&mut secret).map_err(|e| {
        InstallError::new(
            codes::COMMAND_FAILED,
            format!("no random numbers for a join token: {e}"),
        )
    })?;
    let hex: String = secret.iter().map(|b| format!("{b:02x}")).collect();
    Ok(format!("mrlj_{hex}_{ca}"))
}

/// Runs the install of `row` and records its outcome. Never fails: problems are in the row.
pub(crate) async fn install(
    machines: &Machines,
    row: &InstallRow,
    creds: Credentials,
    state: &AppState,
    ctx: &RequestContext,
) {
    let inst = &machines.installer;
    // Keeps `alive_at` moving while a long step runs, so other replicas see it running.
    let beat = {
        let (db, id) = (inst.db.clone(), row.id);
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_secs(10)).await;
                if store::alive(&db, id).await.is_err() {
                    continue;
                }
            }
        })
    };
    let run = Run {
        inst,
        row,
        audit: state.seams.audit.as_ref(),
        trace_id: &ctx.trace_id,
        transfer: state
            .config
            .server
            .solo_transfer
            .is_some()
            .then_some((state, machines, ctx)),
    };
    let result = match Target::of(row) {
        Target::ThisComputer => install_here(&run).await,
        Target::Ssh { host, port, user } => {
            install_over_ssh(&run, &host, port, user.as_deref(), &creds).await
        }
    };
    beat.abort();
    if let Err(e) = store::finish(&inst.db, row.id, result.as_ref().err()).await {
        tracing::error!(error = %e, install = %row.id, "install outcome not saved");
    }
}

/// Runs the steps after `detect` (upload, enroll, service, verify, doctor) for `row` through
/// `shell` on a machine already found to be `platform`, and records the outcome. The SSH and
/// this-computer installs end here; tests drive it with a scripted machine.
pub async fn install_on(
    inst: &Installer,
    row: &InstallRow,
    shell: &dyn Shell,
    platform: &Platform,
    endpoint: Option<Endpoint>,
) -> Result<(), InstallError> {
    let audit = crate::modules::audit::PgAuditSink::new(inst.db.clone());
    let trace_id = row.id.simple().to_string();
    let run = Run {
        inst,
        row,
        audit: &audit,
        trace_id: &trace_id,
        transfer: None,
    };
    let result = finish_install(&run, shell, platform, "", endpoint).await;
    if let Err(e) = store::finish(&inst.db, row.id, result.as_ref().err()).await {
        tracing::error!(error = %e, install = %row.id, "install outcome not saved");
    }
    result
}

async fn install_here(run: &Run<'_>) -> Result<(), InstallError> {
    let wrap = if cfg!(windows) {
        Wrap::Wsl
    } else {
        Wrap::Posix
    };
    let shell = LocalShell::new(wrap);
    let platform = run
        .step("detect", async {
            let p = if wrap == Wrap::Wsl {
                detect_wsl(&shell, run.inst.command_limit).await?
            } else {
                this_computer().ok_or_else(|| {
                    InstallError::new(
                        codes::UNSUPPORTED,
                        "the agent doesn't run on this computer's system",
                    )
                })?
            };
            let label = p.label();
            Ok((p, format!("this computer: {label}")))
        })
        .await?;
    // Inside WSL2 the agent uses its own default settings (a Windows path means nothing there).
    let config = match (&run.inst.local_agent_config, wrap) {
        (Some(c), Wrap::Posix) => format!("--config {} ", sh_word(&c.to_string_lossy())),
        _ => String::new(),
    };
    finish_install(run, &shell, &platform, &config, None).await
}

async fn install_over_ssh(
    run: &Run<'_>,
    host: &str,
    port: Option<u16>,
    user: Option<&str>,
    creds: &Credentials,
) -> Result<(), InstallError> {
    let target = SshTarget::resolve(host, port, user, run.inst.ssh_config.as_deref());
    let session = run
        .step("connect", async {
            let s = Session::open(&target, &run.inst.known_hosts, creds).await?;
            let how = if s.by_password {
                "with the password"
            } else {
                "with your SSH key"
            };
            Ok((
                s,
                format!("signed in to {} as {} {how}", target.hostname, target.user),
            ))
        })
        .await?;
    let result = over_session(run, &session, &target, host, port, user).await;
    session.close().await;
    result
}

async fn over_session(
    run: &Run<'_>,
    session: &Session,
    target: &SshTarget,
    host: &str,
    port: Option<u16>,
    user: Option<&str>,
) -> Result<(), InstallError> {
    let limit = run.inst.command_limit;
    let platform = run
        .step("detect", async {
            let uname = session.run("uname -s -m", limit).await?;
            let p = match parse_uname(&uname.stdout).filter(|_| uname.ok()) {
                Some((os, arch)) => Platform {
                    os,
                    arch,
                    wsl: false,
                },
                None => {
                    let ver = session.run("cmd /c ver", limit).await?;
                    if !ver.stdout.contains("Windows") {
                        return Err(InstallError::new(
                            codes::UNSUPPORTED,
                            format!(
                                "the agent runs on Linux, macOS and Windows with WSL2; {} answered {:?}",
                                target.alias,
                                uname.last_line()
                            ),
                        ));
                    }
                    detect_wsl(
                        &SshShell {
                            session,
                            wrap: Wrap::Posix,
                        },
                        limit,
                    )
                    .await?
                }
            };
            let label = p.label();
            Ok((p, format!("{}: {label}", target.alias)))
        })
        .await?;
    let shell = SshShell {
        session,
        wrap: if platform.wsl { Wrap::Wsl } else { Wrap::Posix },
    };
    if session.by_password {
        existing_identity(run, &shell, state_dir(&platform)).await?;
        run.step("authorize_key", async {
            if platform.wsl {
                return Err(InstallError::new(
                    codes::SIGN_IN_REFUSED,
                    "Windows keeps SSH keys outside WSL2; add your public key to C:\\Users\\<you>\\.ssh\\authorized_keys on that machine (or administrators_authorized_keys for an admin), then run the install again without a password",
                ));
            }
            let key = own_public_key(target).await.ok_or_else(|| {
                InstallError::new(
                    codes::SIGN_IN_REFUSED,
                    "the app keeps the link with an SSH key, and this computer has none: create one with `ssh-keygen -t ed25519`, then run the install again",
                )
            })?;
            let line = sh_word(&key);
            let script = format!(
                "umask 077; mkdir -p $HOME/.ssh; touch $HOME/.ssh/authorized_keys; grep -qxF {line} $HOME/.ssh/authorized_keys || echo {line} >> $HOME/.ssh/authorized_keys"
            );
            ok(shell.run(&script, None, limit).await?, "adding your SSH key")?;
            Ok(((), "added your SSH key, so the app can reconnect without the password".to_owned()))
        })
        .await?;
    }
    let endpoint = Endpoint::Ssh {
        host: host.to_owned(),
        port,
        user: user.map(str::to_owned),
        agent_port: run.inst.agent_port,
        key_secret: None,
    };
    finish_install(run, &shell, &platform, "", Some(endpoint)).await
}

/// Windows: the agent goes inside WSL2 (`wsl.exe -e uname -s -m`).
async fn detect_wsl(shell: &dyn Shell, limit: Duration) -> Result<Platform, InstallError> {
    let missing = || {
        InstallError::new(
            codes::UNSUPPORTED,
            "this Windows machine has no WSL2, where training runs; open PowerShell as administrator, run `wsl --install`, restart, then run the install again",
        )
    };
    // Run without the WSL wrapper: this is the check that it exists.
    let out = shell
        .run_raw("wsl.exe -e uname -s -m", limit)
        .await
        .map_err(|_| missing())?;
    match parse_uname(&out.stdout).filter(|_| out.ok()) {
        Some((Os::Linux, arch)) => Ok(Platform {
            os: Os::Linux,
            arch,
            wsl: true,
        }),
        _ => Err(missing()),
    }
}

/// Upload, enroll, service, verify and doctor: the same on every target.
async fn finish_install(
    run: &Run<'_>,
    shell: &dyn Shell,
    platform: &Platform,
    config: &str,
    endpoint: Option<Endpoint>,
) -> Result<(), InstallError> {
    let limit = run.inst.command_limit;
    let db = &run.inst.db;
    let _ = store::found(
        db,
        run.row.id,
        serde_json::to_value(platform).ok().as_ref(),
        None,
    )
    .await;
    let state = state_dir(platform);
    let existing = existing_identity(run, shell, state).await?;
    let build = match run.inst.builds.find(platform) {
        Ok(b) => b,
        Err(e) => {
            run.record("upload", false, e.detail.clone()).await;
            return Err(e);
        }
    };
    let changed = run
        .step("upload", async {
            let bytes = tokio::fs::read(&build).await.map_err(|e| {
                InstallError::new(
                    codes::NO_BUILD,
                    format!("could not read {}: {e}", build.display()),
                )
            })?;
            let sha = mrl_storage::sha256_hex(&bytes);
            let have = shell.run(&have_script(), None, limit).await?;
            if have.ok() && have.stdout.trim() == sha {
                let pending = shell
                    .run(&format!("test -f {RESTART_PENDING}"), None, limit)
                    .await?;
                return match pending.status {
                    Some(0 | 1) => Ok((
                        pending.ok(),
                        "the agent file is already this version".to_owned(),
                    )),
                    _ => Err(InstallError::new(
                        codes::COMMAND_FAILED,
                        "could not check whether the agent needs a restart",
                    )),
                };
            }
            let script = upload_script(&sha);
            ok(
                shell
                    .run(&script, Some(&bytes), limit.max(Duration::from_secs(300)))
                    .await?,
                "copying the agent",
            )?;
            Ok((
                true,
                format!(
                    "copied {} ({} MB, SHA-256 checked)",
                    build
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_default(),
                    bytes.len() / 1_000_000
                ),
            ))
        })
        .await?;
    let known = run
        .step("enroll", async {
            enroll(run, shell, config, existing, endpoint.as_ref()).await
        })
        .await?;
    let _ = store::found(db, run.row.id, None, Some(known.node)).await;
    let verify_since: OffsetDateTime = sqlx::query_scalar("SELECT clock_timestamp()")
        .fetch_one(db.pool())
        .await
        .map_err(|e| InstallError::new(codes::NOT_ONLINE, format!("the database: {e}")))?;
    run.step("service", async {
        service(shell, platform, config, state, changed || known.new, limit).await
    })
    .await?;
    run.step("verify", async {
        let verified = wait_online(db, known.node, verify_since, run.inst.verify_limit).await?;
        if changed {
            ok(
                shell
                    .run(&format!("rm -f {RESTART_PENDING}"), None, limit)
                    .await?,
                "clearing the restart marker",
            )?;
        }
        Ok(verified)
    })
    .await?;
    if endpoint.is_some() {
        if let Some((state, machines, ctx)) = run.transfer {
            run.step("transfer", async {
                crate::modules::machines::transfer::verify(
                    state,
                    machines,
                    ctx,
                    known.node,
                    run.row.org_id,
                )
                .await
                .map_err(|e| InstallError::new(codes::COMMAND_FAILED, e.to_string()))?;
                Ok((
                    (),
                    "Verified both directions with a 17 MiB file.".to_owned(),
                ))
            })
            .await?;
        }
    }
    // The doctor is a report, not a gate: a failure is recorded, the install still worked.
    let doctor = shell
        .run(&format!("{BIN} {config}doctor --json"), None, limit)
        .await;
    let saved = match doctor {
        Ok(out) => match serde_json::from_str::<serde_json::Value>(&out.stdout)
            .ok()
            .as_ref()
            .and_then(crate::modules::doctor::report::from_agent_json)
        {
            Some(report) => {
                let source = if endpoint.is_some() { "ssh" } else { "local" };
                async {
                    let mut tx = db.begin().await.map_err(|e| e.to_string())?;
                    crate::modules::doctor::report::save(&mut tx, known.node, &report, source)
                        .await
                        .map_err(|e| e.to_string())?;
                    tx.commit().await.map_err(|e| e.to_string())?;
                    Ok(format!(
                        "{} checks; platform {}",
                        report.checks.len(),
                        report.platform
                    ))
                }
                .await
                .map_err(|e: String| format!("the report could not be saved ({e})"))
            }
            None => Err(format!("the report could not be read: {}", out.last_line())),
        },
        Err(e) => Err(e.detail),
    };
    match saved {
        Ok(d) => run.pass("doctor", d).await,
        Err(d) => run.record("doctor", false, d).await,
    }
    Ok(())
}

struct Enrolled {
    node: Uuid,
    new: bool,
}

async fn existing_identity(
    run: &Run<'_>,
    shell: &dyn Shell,
    state: &str,
) -> Result<Option<Uuid>, InstallError> {
    let file = format!("{state}/identity/identity.json");
    let out = ok(
        shell
            .run(
                &format!("if [ -e {file} ]; then cat {file}; else echo absent; fi"),
                None,
                run.inst.command_limit,
            )
            .await?,
        "reading the agent identity",
    )?;
    if out.stdout.trim() == "absent" && run.row.node_id.is_none() {
        return Ok(None);
    }
    let node = serde_json::from_str::<serde_json::Value>(&out.stdout)
        .ok()
        .and_then(|doc| {
            doc["link"]["node_id"]
                .as_str()?
                .parse::<mrl_domain::ids::NodeId>()
                .ok()
        })
        .map(|id| id.as_uuid())
        .ok_or_else(|| {
            InstallError::new(
                codes::COMMAND_FAILED,
                "the machine's enrolled identity could not be read",
            )
        })?;
    let belongs: bool = sqlx::query_scalar(
        "SELECT EXISTS (SELECT 1 FROM compute_nodes WHERE id = $1 AND pool_id = $2 AND status <> 'DECOMMISSIONED')",
    )
    .bind(node)
    .bind(run.row.pool_id)
    .fetch_one(run.inst.db.pool())
    .await
    .map_err(|e| InstallError::new(codes::COMMAND_FAILED, format!("the database: {e}")))?;
    if !belongs || run.row.node_id.is_some_and(|expected| node != expected) {
        return Err(InstallError::new(
            codes::COMMAND_FAILED,
            "this machine is already enrolled elsewhere or has been removed. Move it explicitly before running this install.",
        ));
    }
    Ok(Some(node))
}

async fn enroll(
    run: &Run<'_>,
    shell: &dyn Shell,
    config: &str,
    existing: Option<Uuid>,
    endpoint: Option<&Endpoint>,
) -> Result<(Enrolled, String), InstallError> {
    if let Some(node) = existing {
        let id = mrl_domain::ids::NodeId::from_uuid(node);
        return Ok((
            Enrolled { node, new: false },
            format!("already joined as {id}; kept"),
        ));
    }
    let db = &run.inst.db;
    let ca: Option<String> = sqlx::query_scalar("SELECT fingerprint FROM gateway_ca WHERE id = 1")
        .fetch_optional(db.pool())
        .await
        .map_err(|e| InstallError::new(codes::COMMAND_FAILED, format!("the database: {e}")))?;
    let ca = ca.ok_or_else(|| {
        InstallError::new(
            codes::COMMAND_FAILED,
            "the app's certificate authority is not set up yet; start the core with the machines module and try again",
        )
    })?;
    let token = new_token(&ca)?;
    let ttl = run.inst.verify_limit + Duration::from_secs(300);
    let error = |detail: String| InstallError::new(codes::COMMAND_FAILED, detail);
    let mut tx = db.begin().await.map_err(|e| error(e.to_string()))?;
    let token_id = crate::modules::nodes::store::create_token_in(
        &mut tx,
        run.row.pool_id,
        &token,
        &serde_json::json!({}),
        Lifecycle::Static,
        OffsetDateTime::now_utc() + ttl,
        endpoint,
        &run.row.created_by,
    )
    .await
    .map_err(|e| error(format!("no join token: {e}")))?;
    run.audit
        .record_in(
            &mut tx,
            AuditEvent {
                at: OffsetDateTime::now_utc(),
                actor: run.row.created_by.clone(),
                org: run
                    .row
                    .org_id
                    .and_then(crate::modules::jobs::scope::org_text),
                project: None,
                action: "machines.enrollment_token".to_owned(),
                target: token_id.to_string(),
                outcome: AuditOutcome::Success,
                trace_id: run.trace_id.to_owned(),
            },
        )
        .await
        .map_err(|e| error(format!("could not audit the join token: {e}")))?;
    tx.commit()
        .await
        .map_err(|e| error(format!("could not save the join token: {e}")))?;
    let how = match endpoint {
        // The core's dialer finishes the enrollment through SSH, to the agent's loopback port.
        Some(_) => format!("--listen 127.0.0.1:{}", run.inst.agent_port),
        None => format!("--server 127.0.0.1:{}", run.inst.grpc_port),
    };
    let out = shell
        .run(
            &format!("{BIN} {config}enroll {how} --token {}", sh_word(&token)),
            None,
            run.inst.verify_limit,
        )
        .await?;
    let out = ok(out, "joining the app")?;
    let id = node_in(&out.stdout).ok_or_else(|| {
        InstallError::new(
            codes::COMMAND_FAILED,
            format!(
                "the agent joined but did not say as what: {}",
                out.last_line()
            ),
        )
    })?;
    let node = id
        .parse::<mrl_domain::ids::NodeId>()
        .map(|n| n.as_uuid())
        .map_err(|_| InstallError::new(codes::COMMAND_FAILED, "unreadable machine id"))?;
    Ok((Enrolled { node, new: true }, format!("joined as {id}")))
}

async fn service(
    shell: &dyn Shell,
    platform: &Platform,
    config: &str,
    state: &str,
    restart: bool,
    limit: Duration,
) -> Result<((), String), InstallError> {
    let installed = shell
        .run(&format!("{BIN} {config}service install"), None, limit)
        .await?;
    if installed.ok() {
        let again = match (platform.os, platform.wsl) {
            // The sign-in task starts at the next sign-in; start the agent now.
            (_, true) => Some(format!(
                "p=$(cat {state}/agent.pid 2>/dev/null || true); if [ ${{#p}} -gt 0 ] && kill -0 $p 2>/dev/null; then {}; fi; schtasks.exe /Run /TN MasterRL\\ Agent >/dev/null",
                if restart { "kill $p; sleep 2" } else { "exit 0" }
            )),
            // `service install` restarts the launchd agent.
            (Os::Macos, false) => None,
            (Os::Linux, false) if restart => {
                Some("systemctl --user restart mrl-agent.service".to_owned())
            }
            (Os::Linux, false) => None,
        };
        if let Some(cmd) = again {
            ok(shell.run(&cmd, None, limit).await?, "starting the agent")?;
        }
        return Ok((
            (),
            "the agent runs as a service and starts with the machine".to_owned(),
        ));
    }
    // No service manager (like a container): run it in the background.
    let script = format!(
        "p=$(cat {state}/agent.pid 2>/dev/null || true); if [ ${{#p}} -gt 0 ] && kill -0 $p 2>/dev/null; then {}; fi; nohup {BIN} {config}run > /tmp/mrl-agent-$(id -u).log 2>&1 < /dev/null &",
        if restart { "kill $p; sleep 2" } else { "exit 0" }
    );
    ok(shell.run(&script, None, limit).await?, "starting the agent")?;
    Ok((
        (),
        format!(
            "started the agent in the background; it won't start again after a restart ({})",
            installed.last_line()
        ),
    ))
}

async fn wait_online(
    db: &Db,
    node: Uuid,
    since: OffsetDateTime,
    limit: Duration,
) -> Result<((), String), InstallError> {
    let deadline = tokio::time::Instant::now() + limit;
    loop {
        let row: Option<(String, Option<OffsetDateTime>)> =
            sqlx::query_as("SELECT status, last_heartbeat_at FROM compute_nodes WHERE id = $1")
                .bind(node)
                .fetch_optional(db.pool())
                .await
                .map_err(|e| InstallError::new(codes::NOT_ONLINE, format!("the database: {e}")))?;
        if let Some((status, beat)) = &row {
            if ["ONLINE", "DEGRADED"].contains(&status.as_str()) && beat.is_some_and(|b| b >= since)
            {
                return Ok(((), format!("the machine is {} here", status.to_lowercase())));
            }
        }
        if tokio::time::Instant::now() >= deadline {
            return Err(InstallError::new(
                codes::NOT_ONLINE,
                format!(
                    "the agent was installed but did not come online within {} s (now {}); run the connection test to see where the link stops",
                    limit.as_secs(),
                    row.map_or("unknown".to_owned(), |r| r.0.to_lowercase())
                ),
            ));
        }
        tokio::time::sleep(Duration::from_secs(1)).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn machine_ids_are_found_in_output_and_identity_files() {
        let id = mrl_domain::ids::NodeId::new().to_string();
        assert_eq!(
            node_in(&format!(
                "This machine joined the app as {id}. Start the agent"
            )),
            Some(id.clone())
        );
        assert_eq!(
            node_in(&format!("{{\"link\":{{\"node_id\":\"{id}\"}}}}")),
            Some(id)
        );
        assert_eq!(node_in("node_notanid"), None);
        assert_eq!(node_in(""), None);
    }

    #[test]
    fn tokens_look_like_p18_tokens() {
        let t = new_token(&"ab".repeat(32)).unwrap();
        let (secret, pin) = t.strip_prefix("mrlj_").unwrap().split_once('_').unwrap();
        assert_eq!((secret.len(), pin), (64, "ab".repeat(32).as_str()));
    }

    /// The upload and the version check run in a real `sh`: the file lands, a damaged copy
    /// is refused, and a second check sees the same hash.
    #[cfg(unix)]
    #[test]
    fn the_upload_scripts_run_in_a_real_shell() {
        use std::io::Write as _;
        let home = tempfile::tempdir().unwrap();
        // dash (Debian and Ubuntu's sh, and on macOS) is the strict one: bash forgives a
        // script dash refuses.
        let program = ["/bin/dash", "/usr/bin/dash"]
            .into_iter()
            .find(|p| std::path::Path::new(p).exists())
            .unwrap_or("sh");
        let sh = |script: &str, input: &[u8]| {
            let mut child = std::process::Command::new(program)
                .arg("-c")
                .arg(script)
                .env("HOME", home.path())
                .stdin(std::process::Stdio::piped())
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped())
                .spawn()
                .unwrap();
            child.stdin.take().unwrap().write_all(input).unwrap();
            child.wait_with_output().unwrap()
        };
        let agent = b"#!/bin/sh\necho agent\n".to_vec();
        let sha = mrl_storage::sha256_hex(&agent);
        assert_eq!(String::from_utf8_lossy(&sh(&have_script(), b"").stdout), "");
        let damaged = sh(&upload_script(&"00".repeat(32)), &agent);
        assert_eq!(
            damaged.status.code(),
            Some(4),
            "{}",
            String::from_utf8_lossy(&damaged.stderr)
        );
        let put = sh(&upload_script(&sha), &agent);
        assert!(
            put.status.success(),
            "{}",
            String::from_utf8_lossy(&put.stderr)
        );
        let bin = home.path().join(".local/bin/mrl-agent");
        assert_eq!(std::fs::read(&bin).unwrap(), agent);
        assert!(!home.path().join(".local/bin/.mrl-agent.part").exists());
        let have = sh(&have_script(), b"");
        assert_eq!(String::from_utf8_lossy(&have.stdout).trim(), sha);
    }

    #[test]
    fn every_script_survives_both_wrappers() {
        for p in [
            Platform {
                os: Os::Linux,
                arch: "x86_64".into(),
                wsl: true,
            },
            Platform {
                os: Os::Macos,
                arch: "aarch64".into(),
                wsl: false,
            },
        ] {
            let s = state_dir(&p);
            for script in [
                have_script(),
                upload_script(&"ab".repeat(32)),
                format!("cat {s}/identity/identity.json 2>/dev/null || true"),
            ] {
                assert!(Wrap::Posix.command(&script).is_ok(), "{script}");
                assert!(Wrap::Wsl.command(&script).is_ok(), "{script}");
            }
        }
    }
}
