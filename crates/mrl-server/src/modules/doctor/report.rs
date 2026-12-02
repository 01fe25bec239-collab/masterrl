//! The Environment Doctor report of one machine, as stored and shown.
//!
//! Reports come from the agent's own doctor (`mrl-agent doctor --json`, P20): run over SSH for
//! a machine the core reaches by SSH, over the agent connection, or on this computer. All give the same
//! JSON, read by [`from_agent_json`]; anything it can't read is dropped, never guessed.

use crate::db::Db;
use serde::Serialize;
use serde_json::Value;
use time::OffsetDateTime;
use uuid::Uuid;

/// One check, like "NVIDIA driver".
#[derive(Debug, Clone, PartialEq, Serialize, utoipa::ToSchema)]
pub struct MachineDoctorCheck {
    /// Check name, like `nvidia_driver`.
    pub check: String,
    /// `ok`, `warn`, `fail` or `not_applicable`.
    pub outcome: String,
    /// One plain line.
    pub summary: String,
    /// Guidance code with the fix for a warning or failure (steps per OS).
    pub code: Option<String>,
}

/// A task the machine can or can't do.
#[derive(Debug, Clone, PartialEq, Serialize, utoipa::ToSchema)]
pub struct MachineDoctorTask {
    /// Task id, like `sft-lora`.
    pub task: String,
    /// Plain name.
    pub name: String,
    /// A note from the catalog.
    pub note: Option<String>,
    /// What stops it here ("can't" only).
    pub blocked_by: Option<String>,
    /// Download still needed first, low estimate in GB ("can" only).
    pub download_first_gb_low: Option<f64>,
    /// Download still needed first, high estimate in GB ("can" only).
    pub download_first_gb_high: Option<f64>,
}

/// Something to install to unlock more.
#[derive(Debug, Clone, PartialEq, Serialize, utoipa::ToSchema)]
pub struct MachineDoctorInstall {
    /// Component id, like `pytorch`.
    pub id: String,
    /// Plain name.
    pub name: String,
    /// What it does.
    pub summary: String,
    /// Download size, low estimate in GB.
    pub download_gb_low: f64,
    /// Download size, high estimate in GB.
    pub download_gb_high: f64,
    /// True for system parts the person installs (driver, CUDA, WSL2, Python); false for
    /// packages the app downloads into its own environments when a task needs them.
    pub system: bool,
}

/// A machine's Environment Doctor report.
#[derive(Debug, Clone, PartialEq, Serialize, utoipa::ToSchema)]
pub struct MachineDoctorReport {
    /// Platform id, like `macos-apple-silicon`.
    pub platform: String,
    /// Matching hardware profile, like `nvidia-24gb`.
    pub hardware_profile: Option<String>,
    /// What models fit here, in plain words.
    pub fits: Option<String>,
    /// Check results.
    pub checks: Vec<MachineDoctorCheck>,
    /// "This machine can".
    pub can: Vec<MachineDoctorTask>,
    /// "It can't".
    pub cannot: Vec<MachineDoctorTask>,
    /// "To unlock more, install".
    pub to_install: Vec<MachineDoctorInstall>,
}

/// A saved report.
#[derive(Debug, Clone, PartialEq, Serialize, utoipa::ToSchema)]
pub struct MachineDoctorView {
    /// `node_…`.
    pub node_id: String,
    /// `ssh`, `agent` (the agent connection), or `local` (this computer).
    pub source: String,
    /// When it was taken.
    #[serde(with = "time::serde::rfc3339")]
    #[schema(value_type = String, format = DateTime)]
    pub taken_at: OffsetDateTime,
    /// The report.
    pub report: MachineDoctorReport,
}

/// Parts the person installs; everything else the app installs on demand (P20's split).
const SYSTEM: [&str; 4] = ["nvidia-driver", "cuda", "wsl2", "python-env"];

/// Longest text kept per field (a machine's output is not trusted).
const TEXT: usize = 500;

fn text(v: &Value, key: &str) -> Option<String> {
    v.get(key)?
        .as_str()
        .map(|s| s.chars().filter(|c| !c.is_control()).take(TEXT).collect())
}

fn range(v: &Value, key: &str) -> Option<(f64, f64)> {
    let a = v.get(key)?.as_array()?;
    let lo = a.first()?.as_f64()?;
    let hi = a.get(1)?.as_f64()?;
    (lo.is_finite() && hi.is_finite() && lo >= 0.0 && hi >= lo && hi < 1e6).then_some((lo, hi))
}

fn tasks(v: Option<&Value>) -> Vec<MachineDoctorTask> {
    let Some(items) = v.and_then(Value::as_array) else {
        return Vec::new();
    };
    items
        .iter()
        .take(200)
        .filter_map(|t| {
            let gb = range(t, "download_first_gb");
            Some(MachineDoctorTask {
                task: text(t, "task")?,
                name: text(t, "name")?,
                note: text(t, "note"),
                blocked_by: text(t, "blocked_by"),
                download_first_gb_low: gb.map(|g| g.0),
                download_first_gb_high: gb.map(|g| g.1),
            })
        })
        .collect()
}

/// Reads `mrl-agent doctor --json` output (a `DoctorReport`). `None`: not a report.
pub fn from_agent_json(v: &Value) -> Option<MachineDoctorReport> {
    let caps = v.get("capabilities")?;
    let checks = v
        .get("checks")?
        .as_array()?
        .iter()
        .take(100)
        .filter_map(|c| {
            let outcome = text(c, "outcome")?;
            ["ok", "warn", "fail", "not_applicable"]
                .contains(&outcome.as_str())
                .then_some(())?;
            Some(MachineDoctorCheck {
                check: text(c, "check")?,
                outcome,
                summary: text(c, "summary").unwrap_or_default(),
                code: text(c, "code").filter(|code| {
                    code.len() < 40
                        && code
                            .bytes()
                            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'-')
                }),
            })
        })
        .collect();
    let to_install = caps
        .get("to_install")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .take(100)
                .filter_map(|c| {
                    let id = text(c, "id")?;
                    let gb = range(c, "download_gb").unwrap_or((0.0, 0.0));
                    Some(MachineDoctorInstall {
                        system: SYSTEM.contains(&id.as_str()),
                        name: text(c, "name").unwrap_or_else(|| id.clone()),
                        summary: text(c, "summary").unwrap_or_default(),
                        download_gb_low: gb.0,
                        download_gb_high: gb.1,
                        id,
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    Some(MachineDoctorReport {
        platform: text(caps, "platform")?,
        hardware_profile: text(caps, "hardware_profile"),
        fits: text(caps, "fits"),
        checks,
        can: tasks(caps.get("can")),
        cannot: tasks(caps.get("cannot")),
        to_install,
    })
}

/// Stores the latest report of `node` (one per machine; a newer one replaces it).
pub async fn save(
    tx: &mut crate::db::Tx,
    node: Uuid,
    report: &MachineDoctorReport,
    source: &str,
) -> Result<(), sqlx::Error> {
    let json = serde_json::to_value(report).map_err(|e| sqlx::Error::Protocol(e.to_string()))?;
    sqlx::query(
        "INSERT INTO machine_doctor_reports (node_id, report, source, taken_at)
         VALUES ($1, $2, $3, now())
         ON CONFLICT (node_id) DO UPDATE
           SET report = EXCLUDED.report, source = EXCLUDED.source, taken_at = EXCLUDED.taken_at
           WHERE machine_doctor_reports.taken_at <= EXCLUDED.taken_at",
    )
    .bind(node)
    .bind(json)
    .bind(source)
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// The latest report of `node`, if any.
pub async fn latest(db: &Db, node: Uuid) -> Result<Option<MachineDoctorView>, sqlx::Error> {
    let row: Option<(Value, String, OffsetDateTime)> = sqlx::query_as(
        "SELECT report, source, taken_at FROM machine_doctor_reports WHERE node_id = $1",
    )
    .bind(node)
    .fetch_optional(db.pool())
    .await?;
    Ok(row.and_then(|(report, source, at)| view(node, &source, at, &report)))
}

pub(super) fn view(
    node: Uuid,
    source: &str,
    at: OffsetDateTime,
    json: &Value,
) -> Option<MachineDoctorView> {
    Some(MachineDoctorView {
        node_id: mrl_domain::ids::NodeId::from_uuid(node).to_string(),
        source: source.to_owned(),
        taken_at: at,
        report: stored(json)?,
    })
}

/// Reads a stored report (the shape [`save`] writes).
fn stored(v: &Value) -> Option<MachineDoctorReport> {
    let s = |v: &Value, k: &str| v.get(k).and_then(Value::as_str).map(str::to_owned);
    let f = |v: &Value, k: &str| v.get(k).and_then(Value::as_f64);
    let tasks = |k: &str| -> Vec<MachineDoctorTask> {
        v.get(k)
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|t| {
                        Some(MachineDoctorTask {
                            task: s(t, "task")?,
                            name: s(t, "name")?,
                            note: s(t, "note"),
                            blocked_by: s(t, "blocked_by"),
                            download_first_gb_low: f(t, "download_first_gb_low"),
                            download_first_gb_high: f(t, "download_first_gb_high"),
                        })
                    })
                    .collect()
            })
            .unwrap_or_default()
    };
    Some(MachineDoctorReport {
        platform: s(v, "platform")?,
        hardware_profile: s(v, "hardware_profile"),
        fits: s(v, "fits"),
        checks: v
            .get("checks")?
            .as_array()?
            .iter()
            .filter_map(|c| {
                Some(MachineDoctorCheck {
                    check: s(c, "check")?,
                    outcome: s(c, "outcome")?,
                    summary: s(c, "summary").unwrap_or_default(),
                    code: s(c, "code"),
                })
            })
            .collect(),
        can: tasks("can"),
        cannot: tasks("cannot"),
        to_install: v
            .get("to_install")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|c| {
                        Some(MachineDoctorInstall {
                            id: s(c, "id")?,
                            name: s(c, "name")?,
                            summary: s(c, "summary").unwrap_or_default(),
                            download_gb_low: f(c, "download_gb_low").unwrap_or(0.0),
                            download_gb_high: f(c, "download_gb_high").unwrap_or(0.0),
                            system: c.get("system").and_then(Value::as_bool).unwrap_or(false),
                        })
                    })
                    .collect()
            })
            .unwrap_or_default(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[tokio::test]
    async fn the_agents_own_report_reads_back_the_same() {
        let hw: Arc<dyn mrl_agent::hw::HwBackend> = Arc::new(
            mrl_agent::hw::fake::FakeHw::with_gpus(1, "NVIDIA RTX 4090", 24 << 30),
        );
        let dir = tempfile::tempdir().unwrap();
        let facts = mrl_agent::doctor::Facts::gather_from(vec![hw], dir.path(), Vec::new()).await;
        let agent = mrl_agent::doctor::run(&facts);
        let json = serde_json::to_value(&agent).unwrap();
        let r = from_agent_json(&json).unwrap();
        assert_eq!(r.checks.len(), agent.checks.len());
        assert_eq!(r.platform, agent.capabilities.platform);
        assert_eq!(
            r.can.len() + r.cannot.len(),
            agent.capabilities.can.len() + agent.capabilities.cannot.len()
        );
        assert_eq!(
            stored(&serde_json::to_value(&r).unwrap()).as_ref(),
            Some(&r)
        );
    }

    #[test]
    fn hostile_output_is_cut_and_filtered() {
        let long = "x".repeat(10_000);
        let v = serde_json::json!({
            "checks": [
                {"check": "os", "outcome": "ok", "summary": long, "code": "MRL-ENV-001"},
                {"check": "gpu", "outcome": "exploded", "summary": "?"},
                {"check": "disk", "outcome": "warn", "summary": "a\u{1b}[31mb", "code": "<script>"}
            ],
            "capabilities": {"platform": "cpu", "can": [{"task": "t", "name": "T",
                "download_first_gb": [5.0, 1.0]}], "cannot": "nope", "to_install": [
                {"id": "pytorch", "name": "PyTorch", "download_gb": [1.0, 2.5]},
                {"id": "cuda", "download_gb": [-1.0, 2.0]}]}
        });
        let r = from_agent_json(&v).unwrap();
        assert_eq!(r.checks.len(), 2, "an unknown outcome is dropped");
        assert_eq!(r.checks[0].summary.len(), TEXT);
        assert_eq!(r.checks[1].summary, "a[31mb");
        assert_eq!(r.checks[1].code, None);
        assert_eq!(
            r.can[0].download_first_gb_low, None,
            "a bad range is dropped"
        );
        assert!(r.cannot.is_empty());
        assert!(!r.to_install[0].system && r.to_install[1].system);
        assert_eq!(r.to_install[1].download_gb_low, 0.0);
        assert!(from_agent_json(&serde_json::json!({"checks": []})).is_none());
    }
}
