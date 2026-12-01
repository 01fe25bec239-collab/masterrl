//! WSL2 networking for the Link Doctor: turn on mirrored networking and let the check's ports
//! in, on a Windows machine the app reaches over SSH, after the person confirms.
//!
//! `POST /machines/{node}/wsl-networking` with `confirm: false` shows what would change; with
//! `confirm: true` it runs one PowerShell script over SSH (sent encoded, so nothing in it is
//! read by the remote shell): it adds `networkingMode=mirrored` under `[wsl2]` in the user's
//! `.wslconfig` (keeping a backup and the other settings), adds a Windows firewall rule and a
//! Hyper-V firewall rule for the ports. With `restart: true` it then restarts WSL2 and starts
//! the agent again (refused while the machine runs work). Each part reports on its own: the
//! firewall rules need an administrator, and the steps say so when they couldn't be added.

use super::api::{reach, Reach};
use super::link;
use crate::app::AppState;
use crate::modules::jobs::JobsError;
use crate::modules::machines::{audit, authorize_node, codes, node_id, Machines};
use crate::modules::ssh_install::session::{Credentials, Session};
use crate::modules::ssh_install::{Shell, SshShell, Wrap};
use crate::seams::RequestContext;
use crate::transports::ssh::SshTarget;
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::{Extension, Json};
use base64::Engine as _;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::Duration;

/// The firewall rules' name.
pub const RULE: &str = "MasterRL link";
/// The Windows task that starts the agent inside WSL2 (made by the SSH install).
pub const AGENT_TASK: &str = "MasterRL Agent";
/// The Hyper-V firewall's id for WSL.
pub const WSL_VM_CREATOR: &str = "{40E0AC32-46A5-438A-A0B2-2B479E8F2E90}";

/// What to do.
#[derive(Debug, Clone, Default, Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields, default)]
pub struct WslNetworkingRequest {
    /// Make the changes (false: only show them).
    pub confirm: bool,
    /// Also restart WSL2 so they take effect, then start the agent again.
    pub restart: bool,
}

/// One part of the change.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, utoipa::ToSchema)]
pub struct WslNetworkingStep {
    /// `wslconfig`, `firewall`, `hyperv_firewall`, `restart`.
    pub name: String,
    /// It worked (or was already so).
    pub ok: bool,
    /// What happened, in plain words.
    pub detail: String,
}

/// The plan, and what happened when confirmed.
#[derive(Debug, Clone, PartialEq, Serialize, utoipa::ToSchema)]
pub struct WslNetworkingResult {
    /// `node_…`.
    pub node_id: String,
    /// What will change (or changed) on the machine.
    pub changes: Vec<String>,
    /// True once the changes ran.
    pub applied: bool,
    /// Each part's outcome (empty until applied).
    pub steps: Vec<WslNetworkingStep>,
    /// True when WSL2 still has to restart for the change to work.
    pub restart_needed: bool,
}

/// The ports the rules open.
fn ports(m: &Machines) -> (u16, u16) {
    link::ports(m.config.link_check_port)
}

/// What the change does, for the person to confirm.
pub fn changes(lo: u16, hi: u16) -> Vec<String> {
    vec![
        format!(
            "Add `{}` to `.wslconfig` in your Windows user folder (a backup is kept as `.wslconfig.masterrl-backup`).",
            link::WSLCONFIG.trim_end().replace('\n', " / ")
        ),
        format!("Add a Windows firewall rule `{RULE}` for incoming TCP ports {lo}–{hi}."),
        format!("Add a Hyper-V firewall rule `{RULE}` so WSL2 takes those ports."),
        "Restart WSL2 when you choose to (running work there stops), then start the agent again."
            .to_owned(),
    ]
}

/// The PowerShell script. It prints `wslconfig=changed|kept`, `firewall=ok|admin` and
/// `hyperv=ok|admin` lines.
pub fn script(lo: u16, hi: u16) -> String {
    format!(
        r#"$ErrorActionPreference = 'Stop'
$p = Join-Path $env:USERPROFILE '.wslconfig'
$t = ''
if (Test-Path $p) {{ $t = [IO.File]::ReadAllText($p) }}
$section = [regex]::new('(?im)^([ \t]*\[wsl2\][^\r\n]*\r?\n?)(.*?(?=^[ \t]*\[|\z))', 'Singleline')
$next = $section.Replace($t, {{
  param($m)
  $body = [regex]::Replace($m.Groups[2].Value, '(?im)^[ \t]*networkingMode[ \t]*=[^\r\n]*\r?\n?', '')
  $m.Groups[1].Value.TrimEnd("`r", "`n") + "`r`nnetworkingMode=mirrored`r`n" + $body
}}, 1)
if (-not $section.IsMatch($t)) {{ $next = $t.TrimEnd() + "`r`n[wsl2]`r`nnetworkingMode=mirrored`r`n" }}
if ($next -eq $t) {{ 'wslconfig=kept' }} else {{
  $tmp = $p + '.masterrl-new.' + $PID
  try {{
    [IO.File]::WriteAllText($tmp, $next)
    if (Test-Path $p) {{ [IO.File]::Replace($tmp, $p, ($p + '.masterrl-backup')) }}
    else {{ [IO.File]::Move($tmp, $p) }}
  }} finally {{ if (Test-Path $tmp) {{ Remove-Item $tmp }} }}
  'wslconfig=changed'
}}
try {{
  $name = 'MasterRL-link-{lo}-{hi}'
  if (-not (Get-NetFirewallRule -Name $name -ErrorAction SilentlyContinue)) {{
    New-NetFirewallRule -Name $name -DisplayName '{RULE}' -Direction Inbound -Protocol TCP -LocalPort {lo}-{hi} -Action Allow | Out-Null
  }} else {{
    Set-NetFirewallRule -Name $name -Enabled True -Direction Inbound -Protocol TCP -LocalPort {lo}-{hi} -Action Allow | Out-Null
  }}
  Get-NetFirewallRule -Name 'MasterRL-link-*' | Where-Object Name -ne $name | Remove-NetFirewallRule
  'firewall=ok'
}} catch {{ 'firewall=admin' }}
try {{
  $name = 'MasterRL-link-{lo}-{hi}'
  if (-not (Get-NetFirewallHyperVRule -Name $name -ErrorAction SilentlyContinue)) {{
    New-NetFirewallHyperVRule -Name $name -DisplayName '{RULE}' -Direction Inbound -VMCreatorId '{WSL_VM_CREATOR}' -Protocol TCP -LocalPorts {lo}-{hi} -Action Allow | Out-Null
  }} else {{
    Set-NetFirewallHyperVRule -Name $name -Direction Inbound -VMCreatorId '{WSL_VM_CREATOR}' -Protocol TCP -LocalPorts {lo}-{hi} -Action Allow -Enabled True | Out-Null
  }}
  Get-NetFirewallHyperVRule | Where-Object {{ ($_.Name -eq 'MasterRL-link' -or $_.Name -like 'MasterRL-link-*') -and $_.Name -ne $name }} | ForEach-Object {{ Remove-NetFirewallHyperVRule -Name $_.Name }}
  'hyperv=ok'
}} catch {{ 'hyperv=admin' }}
"#
    )
}

/// `powershell … -EncodedCommand <base64 of UTF-16LE>`: no quoting reaches the remote shell.
pub fn command(script: &str) -> String {
    let utf16: Vec<u8> = script.encode_utf16().flat_map(u16::to_le_bytes).collect();
    format!(
        "powershell -NoProfile -NonInteractive -EncodedCommand {}",
        base64::engine::general_purpose::STANDARD.encode(utf16)
    )
}

/// The steps the script's output reports.
pub fn parse(stdout: &str, lo: u16, hi: u16) -> Vec<WslNetworkingStep> {
    let has = |l: &str| stdout.lines().any(|x| x.trim() == l);
    let step = |name: &str, ok: bool, detail: String| WslNetworkingStep {
        name: name.to_owned(),
        ok,
        detail,
    };
    let admin = |what: &str, cmd: String| {
        format!("Adding the {what} needs an administrator. In PowerShell as administrator, run `{cmd}`.")
    };
    vec![
        if has("wslconfig=changed") {
            step(
                "wslconfig",
                true,
                "Mirrored networking is on in `.wslconfig`.".into(),
            )
        } else if has("wslconfig=kept") {
            step(
                "wslconfig",
                true,
                "Mirrored networking was already on.".into(),
            )
        } else {
            step(
                "wslconfig",
                false,
                "`.wslconfig` couldn't be changed.".into(),
            )
        },
        if has("firewall=ok") {
            step(
                "firewall",
                true,
                format!("Windows lets TCP ports {lo}–{hi} in."),
            )
        } else {
            step(
                "firewall",
                false,
                admin(
                    "firewall rule",
                    format!("New-NetFirewallRule -DisplayName '{RULE}' -Direction Inbound -Protocol TCP -LocalPort {lo}-{hi} -Action Allow"),
                ),
            )
        },
        if has("hyperv=ok") {
            step(
                "hyperv_firewall",
                true,
                format!("WSL2 takes TCP ports {lo}–{hi}."),
            )
        } else {
            step(
                "hyperv_firewall",
                false,
                admin("Hyper-V firewall rule", link::hyperv_rule(lo, hi)),
            )
        },
    ]
}

/// Runs the change on a machine's Windows shell; restarts WSL2 when asked.
pub async fn apply(
    shell: &dyn Shell,
    lo: u16,
    hi: u16,
    restart: bool,
    limit: Duration,
) -> Vec<WslNetworkingStep> {
    let mut steps = match shell.run_raw(&command(&script(lo, hi)), limit).await {
        Ok(out) => parse(&out.stdout, lo, hi),
        Err(e) => vec![WslNetworkingStep {
            name: "wslconfig".into(),
            ok: false,
            detail: format!("PowerShell didn't run: {} ({}).", e.detail, e.code),
        }],
    };
    if restart && steps.first().is_some_and(|s| s.ok) {
        let stopped = shell.run_raw("wsl.exe --shutdown", limit).await;
        let started = shell
            .run_raw(&format!("schtasks /Run /TN \"{AGENT_TASK}\""), limit)
            .await;
        let ok = matches!((&stopped, &started), (Ok(a), Ok(b)) if a.ok() && b.ok());
        steps.push(WslNetworkingStep {
            name: "restart".into(),
            ok,
            detail: if ok {
                "WSL2 restarted and the agent is starting again.".into()
            } else {
                "WSL2 didn't restart. Run `wsl --shutdown`, then open WSL2 again.".into()
            },
        });
    }
    steps
}

fn conflict(code: mrl_domain::errors::ErrorCode, detail: &str) -> JobsError {
    JobsError::domain(code, StatusCode::CONFLICT, detail)
}

#[utoipa::path(post, path = "/machines/{node}/wsl-networking", tag = "machines", operation_id = "machines_wsl_networking",
    params(("node" = String, Path, description = "`node_…`")),
    request_body = WslNetworkingRequest,
    responses((status = 200, body = WslNetworkingResult),
        (status = 404, description = "No such machine", body = crate::error::Problem),
        (status = 409, description = "Not a Windows machine the app reaches over SSH, or it runs work", body = crate::error::Problem),
        (status = 503, description = "The machine didn't answer over SSH", body = crate::error::Problem)))]
/// Turns on WSL2 mirrored networking and opens the Link Doctor's ports on a Windows machine
/// the app reaches over SSH. Without `confirm` it only shows the change.
pub async fn wsl_networking(
    State(state): State<AppState>,
    Extension(m): Extension<Arc<Machines>>,
    ctx: RequestContext,
    Path(node): Path<String>,
    Json(req): Json<WslNetworkingRequest>,
) -> Result<Json<WslNetworkingResult>, JobsError> {
    let node = node_id(&node)?;
    authorize_node(&state, &m.db, &ctx, "compute.manage", node).await?;
    let (lo, hi) = ports(&m);
    let mut result = WslNetworkingResult {
        node_id: mrl_domain::ids::NodeId::from_uuid(node).to_string(),
        changes: changes(lo, hi),
        applied: false,
        steps: Vec::new(),
        restart_needed: true,
    };
    let (host, port, user) = match reach(&m, node).await? {
        Reach::Ssh {
            host,
            port,
            user,
            wsl: Some(true),
        } => (host, port, user),
        _ => {
            return Err(conflict(
                codes::NO_SSH_LINK,
                "The app reaches this machine without SSH into Windows. Make these changes on the machine: see the Link Doctor's steps.",
            ))
        }
    };
    if !req.confirm {
        return Ok(Json(result));
    }
    if req.restart {
        let mut tx = m.db.begin().await.map_err(|e| unavailable(&e))?;
        let status: String =
            sqlx::query_scalar("SELECT status FROM compute_nodes WHERE id = $1 FOR UPDATE")
                .bind(node)
                .fetch_one(&mut *tx)
                .await
                .map_err(|e| unavailable(&e))?;
        if status != "DRAINING"
            || crate::modules::nodes::store::decommission_blocker(&mut tx, node)
                .await
                .map_err(|e| unavailable(&e))?
                .is_some()
        {
            return Err(conflict(codes::MACHINE_BUSY,
                "Stop new work on this machine and wait for the drain to finish before restarting WSL2. You can apply the settings without restarting."));
        }
        tx.commit().await.map_err(|e| unavailable(&e))?;
    }
    let target = SshTarget::resolve(
        &host,
        port,
        user.as_deref(),
        m.installer.ssh_config.as_deref(),
    );
    let session = Session::open(&target, &m.installer.known_hosts, &Credentials::default())
        .await
        .map_err(|e| {
            JobsError::domain(
                codes::DOCTOR_UNREACHABLE,
                StatusCode::SERVICE_UNAVAILABLE,
                format!("{} ({})", e.detail, e.code),
            )
        })?;
    let shell = SshShell {
        session: &session,
        wrap: Wrap::Wsl,
    };
    let mut tx = m.db.begin().await.map_err(|e| unavailable(&e))?;
    audit(
        &mut tx,
        &state,
        &ctx,
        "machines.wsl_networking_requested",
        &result.node_id,
    )
    .await?;
    tx.commit().await.map_err(|e| unavailable(&e))?;
    result.steps = apply(&shell, lo, hi, req.restart, m.installer.command_limit).await;
    session.close().await;
    result.applied = result.steps.iter().any(|s| s.ok);
    result.restart_needed = !result.steps.iter().any(|s| s.name == "restart" && s.ok);
    let outcome = if result.steps.iter().all(|s| s.ok) {
        crate::seams::AuditOutcome::Success
    } else {
        crate::seams::AuditOutcome::Failed
    };
    let mut tx = m.db.begin().await.map_err(|e| unavailable(&e))?;
    crate::modules::machines::audit_outcome(
        &mut tx,
        &state,
        &ctx,
        "machines.wsl_networking",
        &result.node_id,
        outcome,
    )
    .await?;
    tx.commit().await.map_err(|e| unavailable(&e))?;
    Ok(Json(result))
}

fn unavailable(e: &dyn std::fmt::Display) -> JobsError {
    tracing::error!(error = %e, "wsl networking request failed");
    crate::error::ApiError::new(
        crate::error::ErrorCode::Unavailable,
        "The database did not answer.",
    )
    .into()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modules::ssh_install::session::Output;
    use crate::modules::ssh_install::InstallError;
    use std::sync::Mutex;

    struct Windows {
        said: Mutex<Vec<String>>,
        answer: &'static str,
    }

    #[async_trait::async_trait]
    impl Shell for Windows {
        async fn run(
            &self,
            _script: &str,
            _stdin: Option<&[u8]>,
            _limit: Duration,
        ) -> Result<Output, InstallError> {
            unreachable!("the WSL change runs in Windows, not in WSL2")
        }

        async fn run_raw(&self, command: &str, _limit: Duration) -> Result<Output, InstallError> {
            self.said.lock().unwrap().push(command.to_owned());
            Ok(Output {
                status: Some(0),
                stdout: if command.starts_with("powershell") {
                    self.answer.to_owned()
                } else {
                    String::new()
                },
                stderr: String::new(),
            })
        }
    }

    #[test]
    fn the_script_travels_encoded_and_names_the_ports() {
        let s = script(29500, 29502);
        assert!(s.contains("-LocalPort 29500-29502") && s.contains("-LocalPorts 29500-29502"));
        assert!(s.contains("networkingMode=mirrored") && s.contains(".masterrl-backup"));
        let c = command(&s);
        let b64 = c
            .strip_prefix("powershell -NoProfile -NonInteractive -EncodedCommand ")
            .unwrap();
        assert!(b64
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"+/=".contains(&b)));
        let raw = base64::engine::general_purpose::STANDARD
            .decode(b64)
            .unwrap();
        let back: Vec<u16> = raw
            .chunks(2)
            .map(|p| u16::from_le_bytes([p[0], p[1]]))
            .collect();
        assert_eq!(String::from_utf16(&back).unwrap(), s);
    }

    #[tokio::test]
    async fn each_part_reports_and_a_missing_admin_says_how() {
        let w = Windows {
            said: Mutex::default(),
            answer: "wslconfig=changed\r\nfirewall=admin\r\nhyperv=ok\r\n",
        };
        let steps = apply(&w, 29500, 29502, true, Duration::from_secs(5)).await;
        let got: Vec<(&str, bool)> = steps.iter().map(|s| (s.name.as_str(), s.ok)).collect();
        assert_eq!(
            got,
            [
                ("wslconfig", true),
                ("firewall", false),
                ("hyperv_firewall", true),
                ("restart", true)
            ]
        );
        assert!(
            steps[1].detail.contains("as administrator") && steps[1].detail.contains("29500-29502")
        );
        let said = w.said.lock().unwrap().clone();
        assert_eq!(
            said[1..],
            [
                "wsl.exe --shutdown".to_owned(),
                format!("schtasks /Run /TN \"{AGENT_TASK}\"")
            ]
        );
        // A broken run never restarts WSL2.
        let w = Windows {
            said: Mutex::default(),
            answer: "",
        };
        let steps = apply(&w, 29500, 29502, true, Duration::from_secs(5)).await;
        assert!(!steps[0].ok && steps.len() == 3);
        assert_eq!(w.said.lock().unwrap().len(), 1);
    }
}
