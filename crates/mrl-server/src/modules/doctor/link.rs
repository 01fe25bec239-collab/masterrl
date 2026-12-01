//! The Link Doctor (P33): whether two machines can share one training job, and how well.
//!
//! A check runs in two halves:
//!
//! - **Before any job**, from what the machines reported ([`evaluate_machines`]): the same kind
//!   of accelerator (else the check is REFUSED with alternatives, MRL-LINK-001), matching
//!   driver, CUDA and agent versions (MRL-LINK-002), WSL2 mirrored networking (MRL-ENV-008),
//!   free disk (MRL-LINK-006).
//! - **Measured**, by one built-in `link_check` job per machine (kind [`KIND`], pinned with
//!   `node_id`): machine A listens, machine B dials A at the check's address. Each job writes
//!   `link.json`; [`LinkCheckVerifier`] stores each side as its job finishes, and once both
//!   are in, [`evaluate`] turns them into a rating (good / usable / poor) and findings:
//!   a firewall block with the fix for that machine's system (MRL-LINK-004), a slow link or
//!   Wi-Fi with a cable recommendation (MRL-LINK-003), clocks apart (MRL-LINK-005), or a link
//!   that couldn't be measured (MRL-LINK-331).
//!
//! TCP provides directional speeds and latency. An opted-in NVIDIA pair can also measure
//! NCCL all-reduce throughput using one scheduled GPU on each machine.
//!
//! [`passed`] tells later parts (multi-machine placement) whether a pair passed recently.

use crate::db::{Db, Tx};
use crate::modules::jobs::chains::{
    CompletionVerifier, CompletionWrite, PreparedVerification, Verification,
};
use crate::modules::jobs::JobRow;
use crate::seams::SeamError;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::sync::Arc;
use time::OffsetDateTime;
use uuid::Uuid;

/// The job kind of a Link Doctor job (mrl-builtin.yaml).
pub const KIND: &str = "LINK_CHECK";
/// The built-in task.
pub const TASK: &str = "link_check";
/// The file each job writes.
pub const REPORT: &str = "link.json";
/// What each side sends the other, each way.
pub const BYTES: u64 = 64 << 20;
/// The ports past the check's port that multi-machine jobs also use; B tries each.
pub const EXTRA_PORTS: u16 = 2;
/// Free disk under which a machine gets MRL-LINK-006.
pub const MIN_DISK_BYTES: u64 = 10 << 30;
/// Clock difference over which the machines can't share a job (MRL-LINK-005).
pub const MAX_CLOCK_MS: f64 = 1000.0;
const MAX_REPORT_BYTES: u64 = 1 << 20;
const MAX_TEXT: usize = 300;

/// What a machine reported, as the Link Doctor reads it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MachineFacts {
    /// Its name.
    pub name: String,
    /// `PLATFORM_LINUX`, `PLATFORM_MACOS`, `PLATFORM_WINDOWS` or `PLATFORM_WSL2`.
    pub platform: String,
    /// `nvidia`, `amd`, `apple` or `cpu`.
    pub family: String,
    /// GPU driver versions.
    pub drivers: BTreeSet<String>,
    /// CUDA runtime (empty: none).
    pub cuda: String,
    /// Agent version.
    pub agent: Option<String>,
    /// Engine versions last probed successfully on this machine.
    pub engines: BTreeSet<String>,
    /// Free disk.
    pub disk_free_bytes: Option<u64>,
    /// WSL2 with mirrored networking on.
    pub wsl_mirrored: bool,
    /// Its clock against the core's, from heartbeats.
    pub clock_skew_ms: Option<i64>,
}

impl MachineFacts {
    /// From a `compute_nodes` row's hostname, inventory, agent version and clock skew.
    pub fn from_row(
        name: &str,
        inventory: Option<&Value>,
        agent: Option<String>,
        skew: Option<i64>,
    ) -> Self {
        let inv = inventory.cloned().unwrap_or(Value::Null);
        let gpus = inv["gpus"].as_array().cloned().unwrap_or_default();
        let vendors: BTreeSet<String> = gpus
            .iter()
            .filter_map(|g| g["vendor"].as_str())
            .map(str::to_ascii_lowercase)
            .collect();
        let family = if let Some(v) = vendors.iter().next() {
            v.clone()
        } else if inv["apple_silicon"].as_bool() == Some(true) {
            "apple".to_owned()
        } else {
            "cpu".to_owned()
        };
        Self {
            name: name.to_owned(),
            platform: inv["platform"].as_str().unwrap_or_default().to_owned(),
            family,
            drivers: gpus
                .iter()
                .filter_map(|g| g["driver_version"].as_str())
                .filter(|d| !d.is_empty())
                .map(str::to_owned)
                .collect(),
            cuda: inv["cuda_runtime"].as_str().unwrap_or_default().to_owned(),
            agent,
            engines: BTreeSet::new(),
            disk_free_bytes: inv["disk_free_bytes"].as_u64(),
            wsl_mirrored: inv["wsl2_mirrored_networking"].as_bool() == Some(true),
            clock_skew_ms: skew,
        }
    }

    fn wsl(&self) -> bool {
        self.platform == "PLATFORM_WSL2"
    }
}

/// One thing the Link Doctor found.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, utoipa::ToSchema)]
pub struct LinkFinding {
    /// Catalog code, like `MRL-LINK-004`.
    pub code: String,
    /// True when the machines can't share a job until it is fixed.
    pub blocking: bool,
    /// The machine it is about, if one.
    pub machine: Option<String>,
    /// What was found, in plain words.
    pub detail: String,
    /// What to do on that machine, step by step (its system's steps).
    pub fix: Vec<String>,
}

/// One side's measurement (`link.json`, format `mrl-link-check/1`). Unknown fields are
/// ignored; text is cut short.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, utoipa::ToSchema)]
#[serde(default)]
pub struct LinkSide {
    /// `listen` (A) or `connect` (B).
    pub role: String,
    /// The two machines met.
    pub connected: bool,
    /// Source IP observed by the authenticated listener.
    pub peer: Option<String>,
    /// The listener's actual interface address, measured on the same socket.
    pub local_ip: Option<String>,
    /// `refused`, `timeout`, `unreachable`, `unknown_host`, `closed`, `no_peer`,
    /// `port_in_use` or `cancelled`.
    pub error: Option<String>,
    /// What went wrong, in plain words.
    pub problem: Option<String>,
    /// Round trip, median and lowest (ms).
    pub rtt_ms: Option<LinkRtt>,
    /// The listener's clock minus the dialer's (ms), as this side saw it.
    pub clock_offset_ms: Option<f64>,
    /// This machine to the other (Mbit/s).
    pub send_mbps: Option<f64>,
    /// The other machine to this one (Mbit/s).
    pub receive_mbps: Option<f64>,
    /// NVIDIA collective throughput, when the local rank completed successfully.
    pub nccl_mbps: Option<f64>,
    /// The extra ports tried.
    pub ports: Vec<LinkPort>,
    /// The network interface used.
    pub interface: Option<String>,
    /// True on Wi-Fi; unknown on some systems (WSL2).
    pub wifi: Option<bool>,
    /// Free disk where the job ran.
    pub disk_free_bytes: Option<u64>,
    /// Effective WSL networking mode as reported by the worker.
    pub wsl_mirrored: Option<bool>,
}

/// A round trip.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, utoipa::ToSchema)]
#[serde(default)]
pub struct LinkRtt {
    /// Median (ms).
    pub median: f64,
    /// Lowest (ms).
    pub min: f64,
}

/// One extra port.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, utoipa::ToSchema)]
#[serde(default)]
pub struct LinkPort {
    /// The port.
    pub port: u16,
    /// B reached it.
    pub open: Option<bool>,
    /// A could listen on it.
    pub listening: Option<bool>,
    /// Another program holds it on A.
    pub in_use: Option<bool>,
}

impl LinkSide {
    /// Reads `link.json`; `None` when it isn't one.
    pub fn parse(bytes: &[u8]) -> Option<Self> {
        let doc: Value = serde_json::from_slice(bytes).ok()?;
        if doc["format"] != "mrl-link-check/1" {
            return None;
        }
        let mut side: Self = serde_json::from_value(doc).ok()?;
        let cut = |s: &mut Option<String>| {
            if let Some(t) = s {
                *t = t
                    .chars()
                    .filter(|c| !c.is_control())
                    .take(MAX_TEXT)
                    .collect();
            }
        };
        cut(&mut side.error);
        cut(&mut side.problem);
        cut(&mut side.interface);
        if !matches!(side.role.as_str(), "listen" | "connect") {
            return None;
        }
        side.peer = side.peer.filter(|p| p.parse::<std::net::IpAddr>().is_ok());
        side.local_ip = side
            .local_ip
            .filter(|p| p.parse::<std::net::IpAddr>().is_ok());
        side.ports.truncate(16);
        Some(side)
    }
}

/// The verdict on a pair.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, utoipa::ToSchema)]
#[serde(default)]
pub struct LinkResult {
    /// `good`, `usable` or `poor`; none when it couldn't be measured.
    pub rating: Option<String>,
    /// True when nothing blocks the two machines from sharing a job.
    pub ready: bool,
    /// A to B (Mbit/s).
    pub a_to_b_mbps: Option<f64>,
    /// B to A (Mbit/s).
    pub b_to_a_mbps: Option<f64>,
    /// Median round trip (ms).
    pub rtt_ms: Option<f64>,
    /// A's clock minus B's (ms).
    pub clock_offset_ms: Option<f64>,
    /// Machines on Wi-Fi.
    pub wifi: Vec<String>,
    /// How it was measured: `tcp` or `nccl` (in addition to the directional TCP figures).
    pub method: Option<String>,
    /// Slower of the two ranks' all-reduce throughput measurements in Mbit/s.
    pub nccl_mbps: Option<f64>,
    /// What was found, blocking first.
    pub findings: Vec<LinkFinding>,
    /// What to do instead when they can't share a job.
    pub alternatives: Vec<String>,
}

fn finding(code: &str, blocking: bool, machine: Option<&str>, detail: String) -> LinkFinding {
    LinkFinding {
        code: code.to_owned(),
        blocking,
        machine: machine.map(str::to_owned),
        detail,
        fix: Vec::new(),
    }
}

/// The ports a firewall must let in on the listening machine.
pub fn ports(port: u16) -> (u16, u16) {
    (port, port.saturating_add(EXTRA_PORTS))
}

/// The steps that open `lo`–`hi` on a machine with this system.
pub fn firewall_fix(platform: &str, lo: u16, hi: u16) -> Vec<String> {
    match platform {
        "PLATFORM_LINUX" => vec![format!(
            "Run `sudo ufw allow {lo}:{hi}/tcp` (or open TCP ports {lo}–{hi} in your firewall)."
        )],
        "PLATFORM_MACOS" => vec![
            "Open System Settings > Network > Firewall > Options.".to_owned(),
            "Allow incoming connections for mrl-agent.".to_owned(),
        ],
        "PLATFORM_WINDOWS" | "PLATFORM_WSL2" => {
            let mut steps = vec![format!(
                "In PowerShell as administrator, run `New-NetFirewallRule -DisplayName 'MasterRL link' -Direction Inbound -Protocol TCP -LocalPort {lo}-{hi} -Action Allow`."
            )];
            if platform == "PLATFORM_WSL2" {
                steps.push(format!(
                    "Then let WSL2 take them: `{}`.",
                    hyperv_rule(lo, hi)
                ));
            }
            steps
        }
        _ => vec![format!(
            "Allow incoming TCP ports {lo}–{hi} in this machine's firewall."
        )],
    }
}

/// The Hyper-V firewall rule that lets WSL2 (mirrored networking) take `lo`–`hi`.
pub fn hyperv_rule(lo: u16, hi: u16) -> String {
    format!(
        "New-NetFirewallHyperVRule -Name 'MasterRL-link' -DisplayName 'MasterRL link' -Direction Inbound -VMCreatorId '{}' -Protocol TCP -LocalPorts {lo}-{hi}",
        super::wsl::WSL_VM_CREATOR
    )
}

/// The `.wslconfig` lines that turn on mirrored networking.
pub const WSLCONFIG: &str = "[wsl2]\nnetworkingMode=mirrored\n";

/// The other choices when two machines can't share a job.
pub fn alternatives(a: &MachineFacts, b: &MachineFacts) -> Vec<String> {
    vec![
        format!("Train on {} alone.", a.name),
        format!("Train on {} alone.", b.name),
        "Use the other machine for its own runs or the Playground.".to_owned(),
    ]
}

/// What the machines' reports already tell, before anything is measured. A blocking
/// MRL-LINK-001 finding means the check is refused.
pub fn evaluate_machines(a: &MachineFacts, b: &MachineFacts, port: u16) -> Vec<LinkFinding> {
    let mut out = Vec::new();
    if a.family != b.family {
        out.push(finding(
            "MRL-LINK-001",
            true,
            None,
            format!(
                "{} has {} and {} has {}: one training job needs one kind.",
                a.name,
                family_words(&a.family),
                b.name,
                family_words(&b.family)
            ),
        ));
        return out;
    }
    let mut differ = Vec::new();
    if a.drivers != b.drivers && !a.drivers.is_empty() && !b.drivers.is_empty() {
        differ.push(format!(
            "GPU driver {} on {}, {} on {}",
            joined(&a.drivers),
            a.name,
            joined(&b.drivers),
            b.name
        ));
    }
    if a.cuda != b.cuda && !(a.cuda.is_empty() && b.cuda.is_empty()) {
        differ.push(format!(
            "CUDA {} on {}, {} on {}",
            or_none(&a.cuda),
            a.name,
            or_none(&b.cuda),
            b.name
        ));
    }
    if a.agent != b.agent {
        differ.push(format!(
            "agent {} on {}, {} on {}",
            a.agent.as_deref().unwrap_or("unknown"),
            a.name,
            b.agent.as_deref().unwrap_or("unknown"),
            b.name
        ));
    }
    if a.engines != b.engines && !a.engines.is_empty() && !b.engines.is_empty() {
        differ.push(format!(
            "engines {} on {}, {} on {}",
            joined(&a.engines),
            a.name,
            joined(&b.engines),
            b.name
        ));
    }
    if !differ.is_empty() {
        out.push(finding(
            "MRL-LINK-002",
            false,
            None,
            format!("Versions differ: {}.", differ.join("; ")),
        ));
    }
    let (lo, hi) = ports(port);
    for m in [a, b] {
        if m.wsl() && !m.wsl_mirrored {
            let mut f = finding(
                "MRL-ENV-008",
                true,
                Some(&m.name),
                format!("{} runs WSL2 without mirrored networking, so the other machine can't reach it.", m.name),
            );
            f.fix = vec![
                format!("Add these lines to `.wslconfig` in your Windows user folder: `{}`.", WSLCONFIG.trim_end().replace('\n', " / ")),
                format!("In PowerShell as administrator, run `New-NetFirewallRule -DisplayName 'MasterRL link' -Direction Inbound -Protocol TCP -LocalPort {lo}-{hi} -Action Allow` and `{}`.", hyperv_rule(lo, hi)),
                "Run `wsl --shutdown`, open WSL2 again, then run the Link Doctor again.".to_owned(),
            ];
            out.push(f);
        }
        if m.disk_free_bytes.is_some_and(|d| d < MIN_DISK_BYTES) {
            out.push(finding(
                "MRL-LINK-006",
                false,
                Some(&m.name),
                format!(
                    "{} has {} free; keep at least {} free for model files and checkpoints.",
                    m.name,
                    gib(m.disk_free_bytes.unwrap_or_default()),
                    gib(MIN_DISK_BYTES)
                ),
            ));
        }
    }
    out
}

fn family_words(f: &str) -> &'static str {
    match f {
        "nvidia" => "an NVIDIA GPU",
        "amd" => "an AMD GPU",
        "apple" => "Apple silicon",
        "cpu" => "no GPU",
        _ => "another kind of chip",
    }
}

fn joined(s: &BTreeSet<String>) -> String {
    s.iter().cloned().collect::<Vec<_>>().join(", ")
}

fn or_none(s: &str) -> &str {
    if s.is_empty() {
        "none"
    } else {
        s
    }
}

fn gib(bytes: u64) -> String {
    format!("{:.0} GB", bytes as f64 / f64::from(1u32 << 30))
}

/// Rating thresholds: the slower direction and the median round trip.
fn rate(mbps: f64, rtt_ms: f64) -> &'static str {
    if mbps >= 900.0 && rtt_ms <= 2.0 {
        "good"
    } else if mbps >= 200.0 && rtt_ms <= 10.0 {
        "usable"
    } else {
        "poor"
    }
}

/// The full verdict: the machines' findings plus both measurements. `address` is how B
/// reached A.
pub fn evaluate(
    a: &MachineFacts,
    b: &MachineFacts,
    side_a: &LinkSide,
    side_b: &LinkSide,
    address: &str,
    port: u16,
) -> LinkResult {
    let (mut a, mut b) = (a.clone(), b.clone());
    a.disk_free_bytes = side_a.disk_free_bytes.or(a.disk_free_bytes);
    b.disk_free_bytes = side_b.disk_free_bytes.or(b.disk_free_bytes);
    if a.wsl() {
        a.wsl_mirrored = side_a.wsl_mirrored.unwrap_or(false);
    }
    if b.wsl() {
        b.wsl_mirrored = side_b.wsl_mirrored.unwrap_or(false);
    }
    let (a, b) = (&a, &b);
    let mut r = LinkResult {
        findings: evaluate_machines(a, b, port),
        method: Some("tcp".to_owned()),
        ..LinkResult::default()
    };
    if let (Some(a), Some(b)) = (side_a.nccl_mbps, side_b.nccl_mbps) {
        if a.is_finite() && b.is_finite() && a > 0.0 && b > 0.0 {
            r.nccl_mbps = Some(a.min(b));
            r.method = Some("nccl".to_owned());
        }
    }
    let (lo, hi) = ports(port);
    if side_a.connected
        && side_b.connected
        && side_a.error.is_none()
        && side_b.error.is_none()
        && side_a.role == "listen"
        && side_b.role == "connect"
    {
        r.b_to_a_mbps = side_a.receive_mbps.filter(|v| v.is_finite() && *v > 0.0);
        r.a_to_b_mbps = side_b.receive_mbps.filter(|v| v.is_finite() && *v > 0.0);
        r.rtt_ms = side_b
            .rtt_ms
            .as_ref()
            .map(|t| t.median)
            .filter(|v| v.is_finite() && *v >= 0.0);
        r.clock_offset_ms = side_b.clock_offset_ms.filter(|v| v.is_finite());
        if let (Some(x), Some(y), Some(rtt)) = (r.a_to_b_mbps, r.b_to_a_mbps, r.rtt_ms) {
            let slower = x.min(y);
            let mut rating = rate(slower, rtt);
            for (m, s) in [(a, side_a), (b, side_b)] {
                if s.wifi == Some(true) {
                    r.wifi.push(m.name.clone());
                }
            }
            if !r.wifi.is_empty() {
                if rating == "good" {
                    rating = "usable";
                }
                r.findings.push(finding(
                    "MRL-LINK-003",
                    false,
                    None,
                    format!(
                        "{} on Wi-Fi ({slower:.0} Mbit/s, {rtt:.1} ms). Connect them with network cables for steadier, faster training.",
                        r.wifi.join(" and ")
                    ),
                ));
            } else if rating == "poor" {
                r.findings.push(finding(
                    "MRL-LINK-003",
                    false,
                    None,
                    format!("The link carries {slower:.0} Mbit/s with {rtt:.1} ms round trips: training across these machines can be slower than on one."),
                ));
            }
            r.rating = Some(rating.to_owned());
        }
        if let Some(off) = r.clock_offset_ms.filter(|o| o.abs() > MAX_CLOCK_MS) {
            let (ahead, behind) = if off > 0.0 { (a, b) } else { (b, a) };
            r.findings.push(finding(
                "MRL-LINK-005",
                true,
                Some(&behind.name),
                format!(
                    "{}'s clock is {:.1} s ahead of {}'s; the limit is {:.0} s.",
                    ahead.name,
                    off.abs() / 1000.0,
                    behind.name,
                    MAX_CLOCK_MS / 1000.0
                ),
            ));
        }
        let closed: Vec<u16> = side_b
            .ports
            .iter()
            .filter(|p| p.open == Some(false))
            .map(|p| p.port)
            .collect();
        let taken: Vec<u16> = side_a
            .ports
            .iter()
            .filter(|p| p.in_use == Some(true))
            .map(|p| p.port)
            .collect();
        if !closed.is_empty() {
            let mut f = finding(
                "MRL-LINK-004",
                true,
                Some(&a.name),
                format!(
                    "{} reached {} on port {port} but not on {}.",
                    b.name,
                    a.name,
                    list(&closed)
                ),
            );
            f.fix = firewall_fix(&a.platform, lo, hi);
            r.findings.push(f);
        }
        if !taken.is_empty() {
            r.findings.push(finding(
                "MRL-LINK-331",
                true,
                Some(&a.name),
                format!(
                    "Another program on {} holds port {}; a multi-machine job there needs it free.",
                    a.name,
                    list(&taken)
                ),
            ));
        }
        if !r.findings.iter().any(|f| f.blocking)
            && (r.rating.is_none()
                || r.clock_offset_ms.is_none()
                || (lo + 1..=hi).any(|port| {
                    !side_a
                        .ports
                        .iter()
                        .any(|p| p.port == port && p.listening == Some(true))
                        || !side_b
                            .ports
                            .iter()
                            .any(|p| p.port == port && p.open == Some(true))
                }))
        {
            r.findings.push(finding("MRL-LINK-331", true, None,
                "The two machines did not finish all required measurements. Run the Link Doctor again.".into()));
        }
    } else {
        r.findings
            .push(not_connected(a, b, side_a, side_b, address, port));
        r.alternatives = alternatives(a, b);
    }
    r.findings.sort_by_key(|f| !f.blocking);
    r.ready = r.rating.is_some() && !r.findings.iter().any(|f| f.blocking);
    if !r.ready && r.alternatives.is_empty() {
        r.alternatives = alternatives(a, b);
    }
    r
}

fn list(ports: &[u16]) -> String {
    ports
        .iter()
        .map(u16::to_string)
        .collect::<Vec<_>>()
        .join(", ")
}

fn not_connected(
    a: &MachineFacts,
    b: &MachineFacts,
    side_a: &LinkSide,
    side_b: &LinkSide,
    address: &str,
    port: u16,
) -> LinkFinding {
    let (lo, hi) = ports(port);
    if side_a.error.as_deref() == Some("port_in_use") {
        return finding(
            "MRL-LINK-331",
            true,
            Some(&a.name),
            format!("Port {port} is already in use on {}. Stop the program using it, or pick another port in the settings (`machines.link_check_port`).", a.name),
        );
    }
    match side_b.error.as_deref() {
        Some("refused") | Some("timeout") => {
            let how = if side_b.error.as_deref() == Some("refused") {
                "turned the connection away"
            } else {
                "didn't answer"
            };
            let mut f = finding(
                "MRL-LINK-004",
                true,
                Some(&a.name),
                format!(
                    "{} {how} on port {port} when {} connected to {address}.",
                    a.name, b.name
                ),
            );
            f.fix = firewall_fix(&a.platform, lo, hi);
            if a.wsl() && !a.wsl_mirrored {
                f.fix.insert(
                    0,
                    "Turn on WSL2 mirrored networking first (see MRL-ENV-008).".to_owned(),
                );
            }
            f
        }
        Some("unknown_host") | Some("unreachable") => finding(
            "MRL-LINK-331",
            true,
            Some(&b.name),
            format!(
                "{} can't reach {} at {address}. Check the address under Advanced, or put both machines on the same network or on Tailscale.",
                b.name, a.name
            ),
        ),
        _ => finding(
            "MRL-LINK-331",
            true,
            None,
            side_b
                .problem
                .clone()
                .or_else(|| side_a.problem.clone())
                .unwrap_or_else(|| "The two machines didn't finish the check.".to_owned()),
        ),
    }
}

// ---- storage ----

/// One `link_checks` row.
#[derive(Debug, Clone, PartialEq, sqlx::FromRow)]
pub struct LinkCheckRow {
    /// Id.
    pub id: Uuid,
    /// The machines' org.
    pub org_id: Option<Uuid>,
    /// The project its jobs belong to.
    pub project_id: Uuid,
    /// Listens.
    pub node_a: Uuid,
    /// Dials A.
    pub node_b: Uuid,
    /// How B reaches A.
    pub address: String,
    /// The port.
    pub port: i32,
    /// `RUNNING`, `DONE`, `REFUSED` or `FAILED`.
    pub state: String,
    /// A's job.
    pub job_a: Option<Uuid>,
    /// B's job.
    pub job_b: Option<Uuid>,
    /// A's measurement.
    pub side_a: Option<Value>,
    /// B's measurement.
    pub side_b: Option<Value>,
    /// The verdict.
    pub result: Value,
    /// Who started it.
    pub created_by: String,
    /// Started.
    pub created_at: OffsetDateTime,
    /// Finished.
    pub finished_at: Option<OffsetDateTime>,
}

const COLS: &str = "id, org_id, project_id, node_a, node_b, address, port, state, job_a, job_b, \
                    side_a, side_b, result, created_by, created_at, finished_at";

/// `hostname, inventory, agent_version, clock_skew_ms, engines`.
type NodeFactsRow = (
    String,
    Option<Value>,
    Option<String>,
    Option<i64>,
    Vec<String>,
);

/// A machine's facts (`None`: no such machine).
pub async fn facts(
    conn: &mut sqlx::PgConnection,
    node: Uuid,
) -> Result<Option<MachineFacts>, sqlx::Error> {
    let row: Option<NodeFactsRow> = sqlx::query_as(
        "SELECT hostname, inventory, agent_version, clock_skew_ms, ARRAY(
             SELECT name || ' ' || version FROM (
               SELECT DISTINCT ON (e.engine_version_id) te.name, ev.version, e.result
                 FROM capability_evidence e
                 JOIN engine_versions ev ON ev.id = e.engine_version_id
                 JOIN training_engines te ON te.id = ev.engine_id
                WHERE e.node_id = $1 AND e.source = 'probe' AND e.result <> 'PENDING'
                ORDER BY e.engine_version_id, e.decided_at DESC NULLS LAST, e.at DESC
             ) evidence WHERE result = 'PASSED'
           ) FROM compute_nodes WHERE id = $1",
    )
    .bind(node)
    .fetch_optional(conn)
    .await?;
    Ok(row.map(|(name, inv, agent, skew, engines)| {
        let mut facts = MachineFacts::from_row(&name, inv.as_ref(), agent, skew);
        facts.engines = engines.into_iter().collect();
        facts
    }))
}

/// The check.
pub async fn get(db: &Db, id: Uuid) -> Result<Option<LinkCheckRow>, sqlx::Error> {
    sqlx::query_as(sqlx::AssertSqlSafe(format!(
        "SELECT {COLS} FROM link_checks WHERE id = $1"
    )))
    .bind(id)
    .fetch_optional(db.pool())
    .await
}

/// The latest checks involving `node` (any node when `None`), newest first.
pub async fn recent(
    db: &Db,
    node: Option<Uuid>,
    limit: i64,
) -> Result<Vec<LinkCheckRow>, sqlx::Error> {
    sqlx::query_as(sqlx::AssertSqlSafe(format!(
        "SELECT {COLS} FROM link_checks WHERE $1::uuid IS NULL OR node_a = $1 OR node_b = $1
          ORDER BY created_at DESC LIMIT $2"
    )))
    .bind(node)
    .bind(limit)
    .fetch_all(db.pool())
    .await
}

/// Checks involving either machine that are unsettled or still hold a live job.
pub async fn running_with(tx: &mut Tx, a: Uuid, b: Uuid) -> Result<Vec<Uuid>, sqlx::Error> {
    sqlx::query_scalar(
        "SELECT c.id FROM link_checks c WHERE (node_a IN ($1, $2) OR node_b IN ($1, $2))
            AND (state = 'RUNNING' OR EXISTS (
                SELECT 1 FROM jobs WHERE id IN (c.job_a, c.job_b)
                AND state NOT IN ('COMPLETED', 'FAILED', 'CANCELLED', 'REJECTED')))",
    )
    .bind(a)
    .bind(b)
    .fetch_all(&mut **tx)
    .await
}

/// Whether either job can still do work for the given check.
pub async fn has_live_jobs(tx: &mut Tx, id: Uuid) -> Result<bool, sqlx::Error> {
    sqlx::query_scalar(
        "SELECT EXISTS (SELECT 1 FROM link_checks c JOIN jobs j ON j.id IN (c.job_a, c.job_b)
          WHERE c.id = $1 AND j.state NOT IN ('COMPLETED', 'FAILED', 'CANCELLED', 'REJECTED'))",
    )
    .bind(id)
    .fetch_one(&mut **tx)
    .await
}

/// Cancels expired work and settles checks whose jobs stopped without a report.
pub async fn settle_checks(db: &Db) -> Result<(), crate::modules::jobs::JobsError> {
    use crate::modules::jobs::JobTransitions;
    const ACTIVE: &[&str] = &[
        "QUEUED",
        "ALLOCATING",
        "PREPARING",
        "RUNNING",
        "PAUSING",
        "PAUSED",
        "RESUMING",
        "RETRY_WAIT",
        "FINALIZING",
    ];
    let jobs: Vec<(Uuid, Uuid, String)> = sqlx::query_as(
        "SELECT j.id, j.org_id, c.created_by FROM link_checks c JOIN jobs j ON j.id IN (c.job_a, c.job_b)
          WHERE c.created_at < now() - interval '15 minutes' AND j.state = ANY($1)
          ORDER BY c.created_at LIMIT 50",
    )
    .bind(ACTIVE)
    .fetch_all(db.pool())
    .await?;
    for (job, org, actor) in jobs {
        let mut tx = db.begin().await?;
        if let Some(row) = JobTransitions::lock(&mut tx, org, job).await? {
            if ACTIVE.contains(&row.state.as_str()) {
                JobTransitions::request_cancel(&mut tx, &row, &actor).await?;
            }
        }
        tx.commit().await.map_err(crate::db::DbError::from)?;
    }
    let stopped: Vec<Uuid> = sqlx::query_scalar(
        "SELECT c.id FROM link_checks c
          WHERE c.state = 'RUNNING' AND EXISTS (
              SELECT 1 FROM jobs j WHERE j.state IN ('COMPLETED', 'FAILED', 'CANCELLED', 'REJECTED')
                AND ((j.id = c.job_a AND c.side_a IS NULL) OR (j.id = c.job_b AND c.side_b IS NULL))
          ) ORDER BY c.created_at LIMIT 50",
    )
    .fetch_all(db.pool())
    .await?;
    for check in stopped {
        let mut tx = db.begin().await?;
        reconcile(&mut tx, check).await?;
        tx.commit().await.map_err(crate::db::DbError::from)?;
    }
    Ok(())
}

/// A new check row.
#[derive(Debug, Clone)]
pub struct NewLinkCheck {
    /// Id.
    pub id: Uuid,
    /// The machines' org.
    pub org_id: Option<Uuid>,
    /// The project.
    pub project_id: Uuid,
    /// Listens.
    pub node_a: Uuid,
    /// Dials.
    pub node_b: Uuid,
    /// How B reaches A.
    pub address: String,
    /// The port.
    pub port: u16,
    /// `RUNNING` or `REFUSED`.
    pub state: &'static str,
    /// The jobs, when running.
    pub jobs: Option<(Uuid, Uuid)>,
    /// The verdict so far (for a refusal, the final one).
    pub result: LinkResult,
    /// Who.
    pub created_by: String,
}

/// Inserts `c` in `tx`.
pub async fn insert(tx: &mut Tx, c: &NewLinkCheck) -> Result<(), sqlx::Error> {
    sqlx::query(
        "INSERT INTO link_checks (id, org_id, project_id, node_a, node_b, address, port, state,
            job_a, job_b, result, created_by, finished_at)
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12,
                 CASE WHEN $8 = 'RUNNING' THEN NULL ELSE now() END)",
    )
    .bind(c.id)
    .bind(c.org_id)
    .bind(c.project_id)
    .bind(c.node_a)
    .bind(c.node_b)
    .bind(&c.address)
    .bind(i32::from(c.port))
    .bind(c.state)
    .bind(c.jobs.map(|j| j.0))
    .bind(c.jobs.map(|j| j.1))
    .bind(sqlx::types::Json(&c.result))
    .bind(&c.created_by)
    .execute(&mut **tx)
    .await?;
    Ok(())
}

fn side_of(v: Option<&Value>) -> Option<LinkSide> {
    v.and_then(|v| serde_json::from_value(v.clone()).ok())
}

/// Brings a RUNNING check up to date in `tx`: both sides in → DONE with the verdict; a job
/// that stopped without its side → FAILED with why. Returns the row as it now is.
pub async fn reconcile(tx: &mut Tx, id: Uuid) -> Result<Option<LinkCheckRow>, sqlx::Error> {
    let Some(row): Option<LinkCheckRow> = sqlx::query_as(sqlx::AssertSqlSafe(format!(
        "SELECT {COLS} FROM link_checks WHERE id = $1 FOR UPDATE"
    )))
    .bind(id)
    .fetch_optional(&mut **tx)
    .await?
    else {
        return Ok(None);
    };
    if row.state != "RUNNING" {
        return Ok(Some(row));
    }
    let a = facts(tx, row.node_a).await?.unwrap_or_default();
    let b = facts(tx, row.node_b).await?.unwrap_or_default();
    let port = u16::try_from(row.port).unwrap_or(29500);
    let (state, result) = match (side_of(row.side_a.as_ref()), side_of(row.side_b.as_ref())) {
        (Some(sa), Some(sb)) => ("DONE", evaluate(&a, &b, &sa, &sb, &row.address, port)),
        (sa, sb) => {
            let mut stopped = None;
            for (job, side, m) in [(row.job_a, &sa, &a), (row.job_b, &sb, &b)] {
                let Some(job) = job.filter(|_| side.is_none()) else {
                    continue;
                };
                let st: Option<(String, Option<Value>)> =
                    sqlx::query_as("SELECT state, state_reason FROM jobs WHERE id = $1")
                        .bind(job)
                        .fetch_optional(&mut **tx)
                        .await?;
                if let Some((s, why)) = st.filter(|(s, _)| {
                    matches!(
                        s.as_str(),
                        "COMPLETED" | "FAILED" | "CANCELLED" | "REJECTED"
                    )
                }) {
                    let reason = why
                        .as_ref()
                        .and_then(|w| w["message"].as_str())
                        .map(|t| t.chars().take(MAX_TEXT).collect::<String>())
                        .unwrap_or_else(|| format!("its job ended {}", s.to_lowercase()));
                    stopped = Some((m.name.clone(), reason));
                    break;
                }
            }
            let Some((name, reason)) = stopped else {
                return Ok(Some(row));
            };
            let mut r = LinkResult {
                findings: evaluate_machines(&a, &b, port),
                alternatives: alternatives(&a, &b),
                ..LinkResult::default()
            };
            r.findings.insert(
                0,
                finding(
                    "MRL-LINK-331",
                    true,
                    Some(&name),
                    format!("The check couldn't run on {name}: {reason}"),
                ),
            );
            ("FAILED", r)
        }
    };
    sqlx::query_as(sqlx::AssertSqlSafe(format!(
        "UPDATE link_checks SET state = $2, result = $3, finished_at = now() WHERE id = $1
         RETURNING {COLS}"
    )))
    .bind(id)
    .bind(state)
    .bind(sqlx::types::Json(&result))
    .fetch_optional(&mut **tx)
    .await
}

/// The path observed by the latest successful Link Doctor measurement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MeasuredLink {
    /// Machine that ran the listener.
    pub listener: Uuid,
    /// Machine that made the connection.
    pub dialer: Uuid,
    /// When both sides finished measurement.
    pub measured_at: OffsetDateTime,
    /// Actor that started the check.
    pub measured_by: String,
    /// Address the dialer used to reach it.
    pub address: String,
    /// The listener's port.
    pub port: u16,
    /// Numeric source IP observed by the listener.
    pub peer_ip: std::net::IpAddr,
    /// The numeric listener address when the checking agent reported it.
    pub listener_ip: Option<std::net::IpAddr>,
}

/// Reads the latest finished check for this pair in either order. A newer failed or
/// refused check supersedes a pass, and the age is measured from completion.
pub async fn passed(
    db: &Db,
    org: Option<Uuid>,
    a: Uuid,
    b: Uuid,
    max_age: std::time::Duration,
) -> Result<Option<MeasuredLink>, sqlx::Error> {
    let row: Option<LinkCheckRow> = sqlx::query_as(sqlx::AssertSqlSafe(format!(
        "SELECT {COLS} FROM link_checks
          WHERE org_id IS NOT DISTINCT FROM $1 AND state IN ('DONE', 'REFUSED', 'FAILED')
            AND ((node_a = $2 AND node_b = $3) OR (node_a = $3 AND node_b = $2))
            AND finished_at >= now() - make_interval(secs => $4)
          ORDER BY finished_at DESC, id DESC LIMIT 1"
    )))
    .bind(org)
    .bind(a)
    .bind(b)
    .bind(max_age.as_secs_f64())
    .fetch_optional(db.pool())
    .await?;
    Ok(row.and_then(|row| {
        if row.state != "DONE"
            || row.result["ready"] != true
            || !matches!(row.result["method"].as_str(), Some("tcp" | "nccl"))
        {
            return None;
        }
        let side = side_of(row.side_a.as_ref())?;
        if side.role != "listen" {
            return None;
        }
        Some(MeasuredLink {
            listener: row.node_a,
            dialer: row.node_b,
            measured_at: row.finished_at?,
            measured_by: row.created_by,
            address: row.address,
            port: row.port.try_into().ok()?,
            peer_ip: side.peer?.parse().ok()?,
            listener_ip: side.local_ip.and_then(|ip| ip.parse().ok()),
        })
    }))
}

// ---- the completion verifier ----

/// Completion chain: a finished LINK_CHECK job's `link.json` becomes its side of the check
/// (in the transaction that completes the job), and the check's verdict once both are in.
/// Network trouble is a result, so a readable report always verifies.
pub struct LinkCheckVerifier {
    db: Db,
    store: Option<Arc<crate::modules::artifacts::ArtifactStore>>,
}

impl LinkCheckVerifier {
    /// Reads outputs from the artifact store `config` names.
    pub fn new(db: Db, config: &crate::Config) -> Self {
        let store = crate::modules::artifacts::ArtifactsModule::new(db.clone(), config).store();
        Self {
            db,
            store: Some(store),
        }
    }

    /// With an explicit store (tests).
    pub fn with_store(db: Db, store: Arc<crate::modules::artifacts::ArtifactStore>) -> Self {
        Self {
            db,
            store: Some(store),
        }
    }

    async fn report(&self, job: &JobRow) -> Result<Option<Result<LinkSide, String>>, SeamError> {
        let seam = |e: &dyn std::fmt::Display| SeamError::new("link_check", e.to_string());
        let Some(out) = crate::modules::builtin::outputs(&self.db, job.org_id, job.id)
            .await
            .map_err(|e| seam(&e))?
        else {
            return Ok(None);
        };
        let store = self
            .store
            .clone()
            .ok_or_else(|| seam(&"no artifact store"))?;
        let org = crate::modules::jobs::scope::org_text(job.org_id)
            .unwrap_or_else(|| crate::modules::artifacts::LOCAL_ORG.to_owned());
        let Some(artifact) = store
            .get(&org, out.artifact_id)
            .await
            .map_err(|e| seam(&e))?
        else {
            return Ok(Some(Err("the check's results are missing".to_owned())));
        };
        let listed = artifact.manifest["files"]
            .as_array()
            .cloned()
            .unwrap_or_default();
        let Some(entry) = listed.iter().find(|f| f["path"] == REPORT) else {
            return Ok(Some(Err("the check sent no link.json".to_owned())));
        };
        if entry["size"].as_u64().is_none_or(|n| n > MAX_REPORT_BYTES) {
            return Ok(Some(Err("link.json is larger than 1 MiB".to_owned())));
        }
        let (key, file) = store
            .download_source(&org, &artifact, REPORT)
            .await
            .map_err(|e| seam(&e))?;
        let bytes = store
            .org_store(&org)
            .await
            .map_err(|e| seam(&e))?
            .get(&key)
            .await
            .map_err(|e| seam(&e))?;
        if mrl_storage::sha256_hex(&bytes) != file.sha256 {
            return Ok(Some(Err(
                "link.json changed in storage after it was saved".to_owned()
            )));
        }
        Ok(Some(LinkSide::parse(&bytes).ok_or_else(|| {
            "link.json isn't a link check report".to_owned()
        })))
    }
}

/// Stores one side and brings the check up to date.
#[derive(Debug)]
struct SaveSide {
    job_id: Uuid,
    side: LinkSide,
}

#[async_trait::async_trait]
impl CompletionWrite for SaveSide {
    async fn commit(&self, tx: &mut Tx) -> Result<(), SeamError> {
        let seam = |e: sqlx::Error| SeamError::new("link_check", e.to_string());
        let id: Option<Uuid> = sqlx::query_scalar(
            "UPDATE link_checks
                SET side_a = CASE WHEN job_a = $1 THEN $2 ELSE side_a END,
                    side_b = CASE WHEN job_b = $1 THEN $2 ELSE side_b END
              WHERE (job_a = $1 OR job_b = $1) AND state = 'RUNNING' RETURNING id",
        )
        .bind(self.job_id)
        .bind(sqlx::types::Json(&self.side))
        .fetch_optional(&mut **tx)
        .await
        .map_err(seam)?;
        if let Some(id) = id {
            reconcile(tx, id).await.map_err(seam)?;
        }
        Ok(())
    }
}

#[async_trait::async_trait]
impl CompletionVerifier for LinkCheckVerifier {
    fn name(&self) -> &'static str {
        "link_check"
    }

    async fn verify(&self, job: &JobRow) -> Result<Verification, SeamError> {
        Ok(self.prepare(job).await?.0)
    }

    async fn prepare(&self, job: &JobRow) -> Result<PreparedVerification, SeamError> {
        if job.kind != KIND {
            return Ok((Verification::Abstain, None));
        }
        match self.report(job).await? {
            // INT-6's verifier fails a job whose outputs can't be registered; until then wait.
            None => Err(SeamError::new(
                "link_check",
                "The link check's results are still being saved.",
            )),
            Some(Err(why)) => Ok((
                Verification::Failed(crate::modules::jobs::model::Rejection::failure(
                    mrl_domain::failure::FailureCode::class_only(
                        mrl_domain::failure::FailureClass::VerificationFailed,
                    ),
                    format!("The link check's results can't be read: {why}."),
                )),
                None,
            )),
            Some(Ok(side)) => Ok((
                Verification::Verified,
                Some(Arc::new(SaveSide {
                    job_id: job.id,
                    side,
                })),
            )),
        }
    }
}

/// The two jobs' inputs: A listens, B dials A at `address`.
pub fn inputs(session: &str, address: &str, port: u16, seconds: u64) -> (Value, Value) {
    let extra: Vec<u16> = (1..=EXTRA_PORTS).map(|i| port.saturating_add(i)).collect();
    (
        json!({"role": "listen", "session": session, "port": port, "ports": extra,
               "seconds": seconds, "bytes": BYTES}),
        json!({"role": "connect", "session": session, "port": port, "peer": address, "ports": extra,
               "seconds": seconds, "bytes": BYTES}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nvidia(name: &str, platform: &str) -> MachineFacts {
        MachineFacts::from_row(
            name,
            Some(
                &json!({"platform": platform, "disk_free_bytes": 100u64 << 30,
                "cuda_runtime": "12.4", "wsl2_mirrored_networking": true,
                "gpus": [{"vendor": "nvidia", "driver_version": "550.1"}]}),
            ),
            Some("0.7.0".into()),
            Some(5),
        )
    }

    fn side(role: &str, connected: bool) -> LinkSide {
        LinkSide {
            role: role.into(),
            connected,
            rtt_ms: Some(LinkRtt {
                median: 0.6,
                min: 0.4,
            }),
            clock_offset_ms: Some(3.0),
            send_mbps: Some(940.0),
            receive_mbps: Some(940.0),
            wifi: Some(false),
            ports: (29501..=29502)
                .map(|port| LinkPort {
                    port,
                    open: Some(true),
                    listening: Some(true),
                    in_use: None,
                })
                .collect(),
            ..LinkSide::default()
        }
    }

    #[test]
    fn a_cabled_pair_is_good_and_ready() {
        let (a, b) = (nvidia("a", "PLATFORM_LINUX"), nvidia("b", "PLATFORM_LINUX"));
        let r = evaluate(
            &a,
            &b,
            &side("listen", true),
            &side("connect", true),
            "10.0.0.1",
            29500,
        );
        assert_eq!(r.rating.as_deref(), Some("good"));
        assert!(
            r.ready && r.findings.is_empty() && r.alternatives.is_empty(),
            "{r:?}"
        );
        assert_eq!(
            (r.a_to_b_mbps, r.b_to_a_mbps, r.rtt_ms),
            (Some(940.0), Some(940.0), Some(0.6))
        );
    }

    #[test]
    fn wifi_caps_the_rating_and_recommends_a_cable() {
        let (a, b) = (nvidia("a", "PLATFORM_LINUX"), nvidia("b", "PLATFORM_LINUX"));
        let mut sb = side("connect", true);
        sb.wifi = Some(true);
        let r = evaluate(&a, &b, &side("listen", true), &sb, "a.local", 29500);
        assert_eq!(r.rating.as_deref(), Some("usable"));
        assert_eq!(r.wifi, vec!["b".to_owned()]);
        assert_eq!(r.findings[0].code, "MRL-LINK-003");
        assert!(r.findings[0].detail.contains("cables"));
        assert!(r.ready, "Wi-Fi slows a job; it doesn't block it");
        let mut slow = side("listen", true);
        slow.receive_mbps = Some(50.0);
        let r = evaluate(&a, &b, &slow, &side("connect", true), "a.local", 29500);
        assert_eq!(
            (r.rating.as_deref(), r.findings[0].code.as_str()),
            (Some("poor"), "MRL-LINK-003")
        );
    }

    #[test]
    fn a_blocked_port_names_the_machine_and_its_firewall_fix() {
        let (a, b) = (
            nvidia("laptop-a", "PLATFORM_WSL2"),
            nvidia("laptop-b", "PLATFORM_LINUX"),
        );
        let sa = LinkSide {
            error: Some("no_peer".into()),
            wsl_mirrored: Some(true),
            ..LinkSide::default()
        };
        let sb = LinkSide {
            error: Some("timeout".into()),
            ..LinkSide::default()
        };
        let r = evaluate(&a, &b, &sa, &sb, "192.168.1.20", 29500);
        assert!(!r.ready && r.rating.is_none());
        let f = &r.findings[0];
        assert_eq!(
            (f.code.as_str(), f.machine.as_deref()),
            ("MRL-LINK-004", Some("laptop-a"))
        );
        assert!(f.detail.contains("port 29500") && f.detail.contains("192.168.1.20"));
        assert!(f.fix[0].contains("-LocalPort 29500-29502"), "{:?}", f.fix);
        assert!(f.fix[1].contains("New-NetFirewallHyperVRule") && f.fix[1].contains("29500-29502"));
        assert_eq!(r.alternatives.len(), 3);
        assert!(firewall_fix("PLATFORM_LINUX", 29500, 29502)[0]
            .contains("sudo ufw allow 29500:29502/tcp"));
        // A closed extra port after a good connection.
        let mut sb = side("connect", true);
        sb.ports = vec![LinkPort {
            port: 29501,
            open: Some(false),
            ..LinkPort::default()
        }];
        let sa = LinkSide {
            wsl_mirrored: Some(true),
            ..side("listen", true)
        };
        let r = evaluate(&a, &b, &sa, &sb, "192.168.1.20", 29500);
        assert_eq!(r.findings[0].code, "MRL-LINK-004");
        assert!(r.findings[0].detail.contains("not on 29501"));
        assert!(!r.ready);
    }

    #[test]
    fn an_interrupted_check_or_missing_port_cannot_pass() {
        let (a, b) = (nvidia("a", "PLATFORM_LINUX"), nvidia("b", "PLATFORM_LINUX"));
        let listen = side("listen", true);
        let mut connect = side("connect", true);
        connect.error = Some("closed".into());
        assert!(!evaluate(&a, &b, &listen, &connect, "a", 29500).ready);
        connect.error = None;
        connect.ports.pop();
        assert!(!evaluate(&a, &b, &listen, &connect, "a", 29500).ready);
    }

    #[test]
    fn different_chips_are_refused_with_alternatives() {
        let a = nvidia("pc", "PLATFORM_LINUX");
        let mac = MachineFacts::from_row(
            "mac",
            Some(&json!({"platform": "PLATFORM_MACOS", "apple_silicon": true})),
            None,
            None,
        );
        let f = evaluate_machines(&a, &mac, 29500);
        assert_eq!(f.len(), 1);
        assert!(f[0].blocking && f[0].code == "MRL-LINK-001");
        assert!(f[0].detail.contains("an NVIDIA GPU") && f[0].detail.contains("Apple silicon"));
    }

    #[test]
    fn versions_wsl_disk_and_clocks_are_found() {
        let a = nvidia("a", "PLATFORM_WSL2");
        let mut b = MachineFacts::from_row(
            "b",
            Some(
                &json!({"platform": "PLATFORM_WSL2", "disk_free_bytes": 2u64 << 30,
                "cuda_runtime": "12.1", "wsl2_mirrored_networking": false,
                "gpus": [{"vendor": "nvidia", "driver_version": "535.0"}]}),
            ),
            Some("0.6.0".into()),
            None,
        );
        let f = evaluate_machines(&a, &b, 29500);
        let codes: Vec<&str> = f.iter().map(|f| f.code.as_str()).collect();
        assert_eq!(codes, ["MRL-LINK-002", "MRL-ENV-008", "MRL-LINK-006"]);
        assert!(
            f[0].detail.contains("550.1")
                && f[0].detail.contains("CUDA 12.4")
                && f[0].detail.contains("agent 0.7.0 on a, 0.6.0 on b")
        );
        assert!(f[1].fix[0].contains("networkingMode=mirrored"));
        b.wsl_mirrored = true;
        b.disk_free_bytes = Some(100 << 30);
        let mut sb = side("connect", true);
        sb.clock_offset_ms = Some(-4200.0);
        let r = evaluate(&a, &b, &side("listen", true), &sb, "a", 29500);
        let clock = r
            .findings
            .iter()
            .find(|f| f.code == "MRL-LINK-005")
            .unwrap();
        assert!(clock.blocking && clock.detail.contains("b's clock is 4.2 s ahead of a's"));
        assert_eq!(clock.machine.as_deref(), Some("a"));
    }

    #[test]
    fn reports_are_read_carefully() {
        assert!(LinkSide::parse(b"{}").is_none());
        assert!(LinkSide::parse(b"not json").is_none());
        let long = "x".repeat(5000);
        let s = LinkSide::parse(
            json!({"format": "mrl-link-check/1", "role": "connect", "problem": long,
                   "connected": true, "unknown": 1, "ports": vec![json!({"port": 1}); 40]})
            .to_string()
            .as_bytes(),
        )
        .unwrap();
        assert_eq!(s.problem.unwrap().len(), MAX_TEXT);
        assert_eq!(s.ports.len(), 16);
    }

    #[test]
    fn inputs_pin_the_roles_and_ports() {
        let (a, b) = inputs("ab", "10.0.0.1", 29500, 60);
        assert_eq!(
            (a["role"].clone(), b["role"].clone()),
            (json!("listen"), json!("connect"))
        );
        assert_eq!(a["ports"], json!([29501, 29502]));
        assert_eq!(b["peer"], "10.0.0.1");
        assert!(a.get("peer").is_none());
    }
}
