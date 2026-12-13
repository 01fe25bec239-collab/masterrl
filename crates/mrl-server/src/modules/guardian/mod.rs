//! Guardian settings and the durable control-lane receiver for machine pressure reports.

use crate::app::{AppState, ServerModule};
use crate::db::{Db, Tx};
use crate::error::{ApiError, ErrorCode};
use crate::modules::alerts::{AlertScope, AlertSink, NewAlert, Severity};
use crate::modules::events::{ConsumerError, Event, EventConsumer, NewEvent, OutboxWriter};
use crate::modules::jobs::{
    transitions::{JobChange, JobTransitions},
    AttemptRow, JobRow, JobsError,
};
use crate::modules::machines;
use crate::modules::nodes::lanes::{LaneItem, LaneKind, LaneRouter, LaneSink, SinkError};
use crate::modules::scheduler::pipeline::{
    LaunchContributor, LaunchError, LaunchPlan, Placement, Resume,
};
use crate::seams::{AuditEvent, AuditOutcome, AuditSink, RequestContext, Seams};
use axum::extract::{Path, State};
use axum::routing::get;
use axum::{Extension, Json, Router};
use mrl_domain::failure::FailureClass;
use mrl_domain::ids::{AttemptId, JobId, NodeId, ProjectId, RunId};
use mrl_domain::state::{JobEvent, JobState, Owner};
use mrl_proto::agent::v1::{
    agent_message::Body, GuardAction, GuardLevel, GuardSettings, GuardSignal,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::sync::Arc;
use utoipa::{OpenApi, ToSchema};
use uuid::Uuid;

/// Machine limits for future training attempts.
#[derive(Debug, Clone, Serialize, Deserialize, sqlx::FromRow, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct GuardianSettings {
    /// Fraction of memory to keep available (0.04 through 0.35).
    pub memory_headroom: f64,
    /// Allow automatic recovery after an interruption.
    pub auto_resume: bool,
    /// Charge below which training pauses on battery (15 through 90).
    pub battery_pause_percent: i32,
}

impl Default for GuardianSettings {
    fn default() -> Self {
        Self {
            memory_headroom: 0.08,
            auto_resume: true,
            battery_pause_percent: 15,
        }
    }
}

async fn settings(db: &Db, node: Uuid) -> Result<Option<GuardianSettings>, sqlx::Error> {
    sqlx::query_as(
        "SELECT memory_headroom, auto_resume, battery_pause_percent
           FROM guardian_settings WHERE node_id = $1",
    )
    .bind(node)
    .fetch_optional(db.pool())
    .await
}

#[utoipa::path(get, path = "/machines/{node}/guardian", operation_id = "get_guardian_settings",
    params(("node" = String, Path, description = "Machine id")),
    responses((status = 200, body = GuardianSettings), (status = 403), (status = 404)))]
async fn get_settings(
    State(state): State<AppState>,
    Extension(db): Extension<Db>,
    ctx: RequestContext,
    Path(node): Path<String>,
) -> Result<Json<GuardianSettings>, JobsError> {
    let id = machines::node_id(&node)?;
    machines::authorize_node(&state, &db, &ctx, "compute.read", id).await?;
    Ok(Json(settings(&db, id).await?.unwrap_or_default()))
}

#[utoipa::path(put, path = "/machines/{node}/guardian", operation_id = "put_guardian_settings",
    params(("node" = String, Path, description = "Machine id")), request_body = GuardianSettings,
    responses((status = 200, body = GuardianSettings), (status = 403), (status = 404), (status = 422)))]
async fn put_settings(
    State(state): State<AppState>,
    Extension(db): Extension<Db>,
    ctx: RequestContext,
    Path(node): Path<String>,
    Json(body): Json<GuardianSettings>,
) -> Result<Json<GuardianSettings>, JobsError> {
    let id = machines::node_id(&node)?;
    machines::authorize_node(&state, &db, &ctx, "compute.manage", id).await?;
    if !(0.04..=0.35).contains(&body.memory_headroom)
        || !(15..=90).contains(&body.battery_pause_percent)
    {
        return Err(ApiError::new(
            ErrorCode::FieldValue,
            "Keep 4–35% memory free and set the battery pause between 15% and 90%.",
        )
        .into());
    }
    let mut tx = db.begin().await?;
    // Serialize with recovery even when this is the first settings row.
    sqlx::query("SELECT id FROM compute_nodes WHERE id=$1 FOR NO KEY UPDATE")
        .bind(id)
        .execute(&mut *tx)
        .await?;
    sqlx::query(
        "INSERT INTO guardian_settings (node_id, memory_headroom, auto_resume, battery_pause_percent)
         VALUES ($1, $2, $3, $4) ON CONFLICT (node_id) DO UPDATE
         SET memory_headroom = EXCLUDED.memory_headroom, auto_resume = EXCLUDED.auto_resume,
             battery_pause_percent = EXCLUDED.battery_pause_percent",
    ).bind(id).bind(body.memory_headroom).bind(body.auto_resume).bind(body.battery_pause_percent)
        .execute(&mut *tx).await?;
    machines::audit(&mut tx, &state, &ctx, "guardian.settings", &node).await?;
    tx.commit().await?;
    Ok(Json(body))
}

/// Guardian routes and control-lane handler.
pub struct GuardianModule(Db);

impl GuardianModule {
    /// Builds the Guardian module. The report receiver starts with the configured audit sink.
    pub fn new(db: Db) -> Self {
        Self(db)
    }

    /// Registers a receiver using the given router and audit sink.
    pub fn with_router(db: Db, router: &LaneRouter, audit: Arc<dyn AuditSink>) -> Self {
        router.register(Arc::new(Reports(db.clone(), audit)));
        Self(db)
    }
}

#[derive(OpenApi)]
#[openapi(
    paths(get_settings, put_settings),
    components(schemas(GuardianSettings))
)]
struct Doc;

impl ServerModule for GuardianModule {
    fn name(&self) -> &'static str {
        "guardian"
    }
    fn routes(&self) -> Router<AppState> {
        Router::new()
            .route(
                "/machines/{node}/guardian",
                get(get_settings).put(put_settings),
            )
            .route_layer(axum::middleware::from_fn(
                crate::modules::jobs::error::render,
            ))
            .layer(Extension(self.0.clone()))
    }

    fn openapi(&self) -> utoipa::openapi::OpenApi {
        Doc::openapi()
    }

    fn background_tasks_with_seams(&self, seams: &Seams) -> Vec<crate::app::Task> {
        LaneRouter::global().register(Arc::new(Reports(self.0.clone(), seams.audit.clone())));
        Vec::new()
    }
}

/// Carries the selected machine's thresholds on each training launch.
pub struct GuardianLaunch(pub Db, pub Arc<dyn AuditSink>, pub u32);

#[async_trait::async_trait]
impl LaunchContributor for GuardianLaunch {
    fn name(&self) -> &'static str {
        "guardian"
    }

    async fn before_recovery(
        &self,
        tx: &mut Tx,
        job: &JobRow,
        attempt: &crate::modules::jobs::AttemptRow,
        failure: mrl_domain::failure::FailureCode,
        checkpoint: Resume,
    ) -> Result<Option<&'static str>, JobsError> {
        let Some(run) = job.run_id else {
            return Ok(None);
        };
        let (nodes, disabled) = recovery_nodes(tx, attempt.id).await?;
        if nodes.is_empty() {
            return Ok(None);
        }
        let used = job.retries_used["NODE_LOST"].as_u64().unwrap_or(0);
        let Some(why) = recovery_reason(disabled, used, checkpoint) else {
            return Ok(None);
        };
        let checkpoint = match checkpoint {
            Resume::Ready(id) => id,
            Resume::Pending => None,
        };
        let detail = json!({"attempt_id": AttemptId::from_uuid(attempt.id).to_string(),
            "epoch":attempt.epoch, "failure":failure.to_string(), "retries_used":used,
            "node_ids":nodes.iter().map(|id|NodeId::from_uuid(*id).to_string()).collect::<Vec<_>>()});
        self.record_review(tx, job, run, attempt.id, checkpoint, why, detail)
            .await?;
        Ok(Some(why))
    }

    async fn before_launch(
        &self,
        tx: &mut Tx,
        job: &JobRow,
        attempt: &AttemptRow,
        checkpoint: Resume,
    ) -> Result<Option<&'static str>, JobsError> {
        let Some(run) = job.run_id else {
            return Ok(None);
        };
        let Some((interrupted, why)) = recovery_hold(tx, job, attempt, checkpoint).await? else {
            return Ok(None);
        };
        let pin = match checkpoint {
            Resume::Ready(id) => id,
            Resume::Pending => None,
        };
        self.record_review(tx, job, run, interrupted, pin, why, json!({}))
            .await?;
        Ok(Some(why))
    }

    async fn contribute(
        &self,
        job: &JobRow,
        attempt: &crate::modules::jobs::AttemptRow,
        placement: &Placement,
        plan: &mut LaunchPlan,
    ) -> Result<(), LaunchError> {
        if job.kind != "TRAIN" {
            return Ok(());
        }
        self.check_recovery(job, attempt).await?;
        let cfg = settings(&self.0, placement.node_id)
            .await
            .map_err(|e| LaunchError::Transient(e.to_string()))?;
        let run_settings = match job.run_id {
            Some(run) => super::safety::guard_overrides(&self.0, run)
                .await
                .map_err(|e| LaunchError::Transient(e.to_string()))?,
            None => Value::Null,
        };
        let mut spec =
            serde_json::from_str::<serde_json::Map<String, Value>>(&plan.launch.job_spec_json)
                .map_err(|e| LaunchError::Transient(e.to_string()))?;
        let resume_bytes = plan
            .inputs
            .iter()
            .filter(|file| file.name == crate::modules::checkpoints::resume::RESUME_INPUT)
            .fold(0u64, |size, file| size.saturating_add(file.size));
        // Match the TRL save dtype and the upper optimizer costs from
        // mrl_runtime.estimate.memory. A fresh adapter has no staged weights.
        // The agent refines this fallback from the actual tensor headers.
        let common = spec.get("common").unwrap_or(&Value::Null);
        let adapter = matches!(
            common["update"]["strategy"].as_str(),
            Some("lora" | "qlora")
        );
        let weight =
            if adapter || matches!(common["precision"].as_str(), Some("fp16" | "fp32" | "auto")) {
                4u64
            } else {
                2
            };
        let optimizer = match spec.get("engine").and_then(|e| e["optim"].as_str()) {
            Some("adamw_8bit" | "paged_adamw_8bit") => 2,
            Some("sgd") => 4,
            Some("adafactor") => 1,
            _ => 8,
        };
        let per_param = weight + optimizer;
        let input = if adapter { "model_adapter" } else { "model" };
        let first_bytes = plan
            .inputs
            .iter()
            .filter(|f| f.name == input && !f.local_path.ends_with(".json"))
            .fold(0u64, |size, file| size.saturating_add(file.size))
            .div_ceil(2)
            .saturating_mul(per_param);
        // A placement holds the sum for this node. Each worker has its own
        // cgroup, so colocated roles must not each receive that entire sum.
        let mut role_limits = serde_json::Map::new();
        if let Some(demand) =
            crate::modules::scheduler::pipeline::Demand::from_request(&job.resource_request)
        {
            for role in demand.roles {
                if placement.roles.iter().any(|(id, _)| id == &role.role) {
                    role_limits.insert(
                        role.role,
                        json!({"cpu_millis":role.cpu_millis, "mem_bytes":role.mem_bytes}),
                    );
                }
            }
        }
        // The attempt record keeps the launch JSON, including on re-adoption.
        // shortcut: use the launch JSON until AttemptSpec persists LaunchAttempt.guard.
        spec.insert(
            "mrl_guard".into(),
            json!({
                "cpu_millis": placement.cpu_millis,
                "mem_bytes": placement.mem_bytes,
                "roles": role_limits,
                "memory_headroom": cfg.as_ref().map(|s| s.memory_headroom),
                "battery_pause_percent": cfg.as_ref().map(|s| s.battery_pause_percent),
                "run_memory_headroom": run_settings["memory_headroom"],
                "run_battery_pause_percent": run_settings["battery_pause_percent"],
                "resume_checkpoint_bytes": resume_bytes,
                "first_checkpoint_bytes": first_bytes,
                "bytes_per_trainable_parameter": per_param,
                "emergency_deadline_seconds": self.2,
            }),
        );
        plan.launch.job_spec_json = Value::Object(spec).to_string();
        if let Some(cfg) = cfg {
            let hard = 1.0 - cfg.memory_headroom;
            plan.launch.guard = Some(GuardSettings {
                gpu_memory_soft: hard - 0.10,
                gpu_memory_hard: hard,
                host_memory_soft: hard - 0.10,
                host_memory_hard: hard,
                battery_pause_percent: cfg.battery_pause_percent as u32,
                ..GuardSettings::default()
            });
        }
        Ok(())
    }
}

impl GuardianLaunch {
    async fn check_recovery(
        &self,
        job: &JobRow,
        attempt: &crate::modules::jobs::AttemptRow,
    ) -> Result<(), LaunchError> {
        if attempt.attempt_no < 2 || job.run_id.is_none() {
            return Ok(());
        }
        let transient = |e: JobsError| LaunchError::Transient(e.to_string());
        let mut tx = self.0.begin().await.map_err(|e| transient(e.into()))?;
        let Some(current) = JobTransitions::lock(&mut tx, job.org_id, job.id)
            .await
            .map_err(transient)?
        else {
            return Ok(());
        };
        if current.current_attempt_id != Some(attempt.id) || current.epoch != attempt.epoch {
            return Ok(());
        }
        let Some(why) = self
            .before_launch(
                &mut tx,
                job,
                attempt,
                Resume::Ready(attempt.resume_from_checkpoint_id),
            )
            .await
            .map_err(transient)?
        else {
            return Ok(());
        };
        tx.commit().await.map_err(|e| transient(e.into()))?;
        Err(LaunchError::Fail(FailureClass::SafetyHalt, why.into()))
    }

    #[allow(clippy::too_many_arguments)]
    async fn record_review(
        &self,
        tx: &mut Tx,
        job: &JobRow,
        run: Uuid,
        interrupted: Uuid,
        checkpoint: Option<Uuid>,
        why: &str,
        mut detail: Value,
    ) -> Result<(), JobsError> {
        detail["action"] = json!("review_resume");
        detail["message"] = json!(why);
        detail["resume_checkpoint_id"] =
            json!(checkpoint.map(|id| mrl_domain::ids::CheckpointId::from_uuid(id).to_string()));
        if sqlx::query("INSERT INTO guardian_recovery_holds VALUES ($1) ON CONFLICT DO NOTHING")
            .bind(interrupted)
            .execute(&mut **tx)
            .await?
            .rows_affected()
            == 1
        {
            notify(
                tx,
                job,
                run,
                Notice {
                    source: "node",
                    code: "MRL-NODE-371",
                    title: "Training needs your help to recover.",
                    severity: Severity::Warning,
                    detail,
                },
            )
            .await?;
            audit(self.1.as_ref(), tx, job, "guardian.recovery_held").await?;
        }
        Ok(())
    }
}

// Read settings after taking the locks, so a concurrent first insert is visible.
async fn recovery_nodes(tx: &mut Tx, attempt: Uuid) -> Result<(Vec<Uuid>, bool), sqlx::Error> {
    let nodes: Vec<Uuid> = sqlx::query_scalar(
        "SELECT n.id FROM attempt_placements p JOIN compute_nodes n ON n.id=p.node_id
         WHERE p.attempt_id=$1 ORDER BY n.id FOR SHARE OF n",
    )
    .bind(attempt)
    .fetch_all(&mut **tx)
    .await?;
    let disabled = sqlx::query_scalar(
        "SELECT EXISTS (SELECT FROM guardian_settings WHERE node_id=ANY($1) AND NOT auto_resume)",
    )
    .bind(&nodes)
    .fetch_one(&mut **tx)
    .await?;
    Ok((nodes, disabled))
}

// Only a real start consumes the requirement to resume. A placement can be
// killed before launch, including after a failed proof or staging attempt.
pub(crate) async fn recovery_hold(
    tx: &mut Tx,
    job: &JobRow,
    attempt: &AttemptRow,
    checkpoint: Resume,
) -> Result<Option<(Uuid, &'static str)>, sqlx::Error> {
    if job.kind != "TRAIN" || job.run_id.is_none() || attempt.attempt_no < 2 {
        return Ok(None);
    }
    let interrupted: Option<Uuid> = sqlx::query_scalar(
        "SELECT id FROM job_attempts
         WHERE job_id=$1 AND org_id=$2 AND attempt_no < $3
           AND split_part(failure_class, '/', 1)='NODE_LOST'
           AND attempt_no >= COALESCE((SELECT max(attempt_no) FROM job_attempts
             WHERE job_id=$1 AND org_id=$2 AND attempt_no < $3 AND started_at IS NOT NULL), 1)
         ORDER BY attempt_no LIMIT 1",
    )
    .bind(job.id)
    .bind(job.org_id)
    .bind(attempt.attempt_no)
    .fetch_optional(&mut **tx)
    .await?;
    let Some(interrupted) = interrupted else {
        return Ok(None);
    };
    let (_, disabled) = recovery_nodes(tx, interrupted).await?;
    let used = job.retries_used["NODE_LOST"].as_u64().unwrap_or(0);
    Ok(recovery_reason(disabled, used.saturating_sub(1), checkpoint).map(|why| (interrupted, why)))
}

fn recovery_reason(disabled: bool, used: u64, checkpoint: Resume) -> Option<&'static str> {
    if disabled {
        Some("Automatic recovery is off for the machine that stopped.")
    } else if used >= 2 {
        Some("Training has already tried to recover twice.")
    } else if matches!(checkpoint, Resume::Ready(None)) {
        Some("Training has no committed checkpoint to recover from.")
    } else {
        None
    }
}

struct Reports(Db, Arc<dyn AuditSink>);

#[async_trait::async_trait]
impl LaneSink for Reports {
    fn name(&self) -> &'static str {
        "guardian"
    }
    fn lanes(&self) -> &'static [LaneKind] {
        &[LaneKind::Control]
    }
    fn control_kinds(&self) -> &'static [&'static str] {
        &["guard"]
    }

    async fn deliver(&self, item: LaneItem) -> Result<(), SinkError> {
        self.record(item).await.map_err(|e| SinkError {
            sink: self.name(),
            detail: e.to_string(),
        })
    }
}

impl Reports {
    async fn record(&self, item: LaneItem) -> Result<(), JobsError> {
        let Some(Body::Guard(report)) = item.message.body else {
            return Ok(());
        };
        let Some(reference) = report.attempt else {
            return Ok(());
        };
        let (Ok(attempt), Ok(job_id), Ok(epoch), Ok(seq), Ok(signal), Ok(level), Ok(action)) = (
            reference.attempt_id.parse::<AttemptId>(),
            reference.job_id.parse::<JobId>(),
            i64::try_from(reference.fencing_epoch),
            i64::try_from(item.seq),
            GuardSignal::try_from(report.signal),
            GuardLevel::try_from(report.level),
            GuardAction::try_from(report.action),
        ) else {
            return Ok(());
        };
        let Some((code, title)) = message(signal) else {
            return Ok(());
        };
        if !report.value.is_finite()
            || !report.threshold.is_finite()
            || !matches!(
                (level, action),
                (
                    GuardLevel::Soft,
                    GuardAction::Warn | GuardAction::EmergencyCheckpoint
                ) | (GuardLevel::Hard, GuardAction::Pause)
                    | (GuardLevel::Soft, GuardAction::BlockSleep)
            )
        {
            return Ok(());
        }
        let mut tx = self.0.begin().await?;
        let tenant: Option<Uuid> = sqlx::query_scalar(
            "SELECT a.org_id FROM job_attempts a JOIN attempt_placements p ON p.attempt_id = a.id
             WHERE a.id = $1 AND a.job_id = $2 AND a.epoch = $3 AND p.node_id = $4",
        )
        .bind(attempt.as_uuid())
        .bind(job_id.as_uuid())
        .bind(epoch)
        .bind(item.node_id)
        .fetch_optional(&mut *tx)
        .await?;
        let Some(org) = tenant else { return Ok(()) };
        let Some(job) = JobTransitions::lock(&mut tx, org, job_id.as_uuid()).await? else {
            return Ok(());
        };
        let Some(run) = job.run_id else { return Ok(()) };
        if job.kind != "TRAIN"
            || job.epoch != epoch
            || job.current_attempt_id != Some(attempt.as_uuid())
        {
            return Ok(());
        }
        let fresh = sqlx::query(
            "INSERT INTO guardian_reports (node_id, seq) VALUES ($1, $2) ON CONFLICT DO NOTHING",
        )
        .bind(item.node_id)
        .bind(seq)
        .execute(&mut *tx)
        .await?
        .rows_affected()
            == 1;
        if !fresh {
            return Ok(());
        }
        let hard = level == GuardLevel::Hard;
        let state = job.job_state()?;
        let should_stop = hard
            && (current_reading(report.time.as_ref(), time::OffsetDateTime::now_utc())
                || matches!(
                    report.message.as_str(),
                    "guard_stop_intent" | "guard_stop_accepted"
                ))
            && (state == JobState::Running
                || (state == JobState::Pausing
                    && signal == GuardSignal::DiskFree
                    && stop_source(&job) != "SAFETY"));
        let smaller_batch: Option<(Uuid, i64)> = if should_stop && signal == GuardSignal::GpuMemory
        {
            sqlx::query_as(concat!(
                "SELECT c.id, (rc.resolved #>> '{engine,per_device_train_batch_size}')::bigint / 2
                 FROM checkpoints c JOIN run_configs rc ON rc.run_id = c.run_id
                 WHERE c.run_id = $1 AND c.org_id = $2 AND ",
                crate::modules::checkpoints::service::resumable!(),
                " AND CASE WHEN (rc.resolved #>> '{engine,per_device_train_batch_size}') ~ '^[0-9]{1,9}$'
                     THEN (rc.resolved #>> '{engine,per_device_train_batch_size}')::bigint > 1 ELSE false END
                 ORDER BY c.global_step DESC, c.id DESC LIMIT 1",
            )).bind(run).bind(job.org_id).fetch_optional(&mut *tx).await?
        } else {
            None
        };
        let eta: Option<f64> = if signal == GuardSignal::GpuTemperature {
            sqlx::query_scalar(
                "SELECT eta_seconds FROM run_progress
                WHERE run_id = $1 AND attempt_id = $2 AND org_id = $3 AND eta_seconds > 0",
            )
            .bind(run)
            .bind(attempt.as_uuid())
            .bind(job.org_id)
            .fetch_optional(&mut *tx)
            .await?
        } else {
            None
        };
        // Disk exhaustion must keep the last committed save without another write.
        let paused = if should_stop {
            Some(
                stop(
                    &mut tx,
                    &job,
                    (attempt.as_uuid(), epoch),
                    "GUARD",
                    code,
                    title,
                    signal != GuardSignal::DiskFree,
                )
                .await?,
            )
        } else {
            None
        };
        let detail = json!({
            "node_id": NodeId::from_uuid(item.node_id).to_string(),
            "attempt_id": attempt.to_string(),
            "action": if should_stop && signal == GuardSignal::DiskFree { "stop_without_checkpoint" }
                else if should_stop { "pause" } else if hard { "threshold_crossed" } else if action == GuardAction::EmergencyCheckpoint { "checkpoint" }
                else if action == GuardAction::BlockSleep { "block_sleep" }
                else if signal == GuardSignal::Battery { "review_battery" }
                else if signal == GuardSignal::GpuTemperature { "thermal_warning" } else { "warning" },
            "message": paused.as_ref().and_then(pause_message),
            "resume_checkpoint_id": smaller_batch.map(|(id, _)| mrl_domain::ids::CheckpointId::from_uuid(id).to_string()),
            "resume_batch_size": smaller_batch.map(|(_, batch)| batch),
            "eta_seconds": eta,
            "signal": signal.as_str_name(),
            "local_stop_requested": hard && report.message == "guard_stop_intent",
            "local_stop_accepted": hard && report.message == "guard_stop_accepted",
            "reading": report.value,
            "threshold": report.threshold,
        });
        notify(
            &mut tx,
            &job,
            run,
            Notice {
                source: "node",
                code,
                title,
                severity: if hard {
                    Severity::Critical
                } else if action == GuardAction::BlockSleep {
                    Severity::Info
                } else {
                    Severity::Warning
                },
                detail,
            },
        )
        .await?;
        audit(self.1.as_ref(), &mut tx, &job, "guardian.report").await?;
        tx.commit().await?;
        Ok(())
    }
}

fn current_reading(time: Option<&prost_types::Timestamp>, now: time::OffsetDateTime) -> bool {
    let Some(time) = time else { return false };
    if !(0..1_000_000_000).contains(&time.nanos) {
        return false;
    }
    let nanos = i128::from(time.seconds) * 1_000_000_000 + i128::from(time.nanos);
    let Ok(taken) = time::OffsetDateTime::from_unix_timestamp_nanos(nanos) else {
        return false;
    };
    let age = now - taken;
    (time::Duration::seconds(-5)..=time::Duration::seconds(15)).contains(&age)
}

/// Shows the existing attempt watchdog's terminal stall in the alert centre.
pub struct StalledWorker(pub Db, pub Arc<dyn AuditSink>);

#[async_trait::async_trait]
impl EventConsumer for StalledWorker {
    fn name(&self) -> &'static str {
        "guardian-stalled-worker"
    }

    fn accepts(&self, event_type: &str) -> bool {
        event_type == "attempt.errored"
    }

    async fn handle(&self, tx: &mut Tx, event: &Event) -> Result<(), ConsumerError> {
        let Some(failure) = event.payload["failure_class"].as_str() else {
            return Ok(());
        };
        if failure.split('/').next() != Some("STALLED") {
            return Ok(());
        }
        let (Some(org), Some(job_id), Some((code, title))) = (
            event.org_id,
            event.payload["job_id"]
                .as_str()
                .and_then(|s| s.parse::<JobId>().ok()),
            message(GuardSignal::WorkerUnresponsive),
        ) else {
            return Ok(());
        };
        let Some(job) = JobTransitions::lock(tx, org, job_id.as_uuid()).await? else {
            return Ok(());
        };
        let Some(run) = job.run_id.filter(|_| job.kind == "TRAIN") else {
            return Ok(());
        };
        let Some(reason) = sqlx::query_scalar::<_, Option<String>>(
            "SELECT NULLIF(exit_report #>> '{failure,message}', '') FROM job_attempts
             WHERE id = $1 AND org_id = $2 AND job_id = $3",
        )
        .bind(event.aggregate_id)
        .bind(org)
        .bind(job.id)
        .fetch_optional(&mut **tx)
        .await?
        else {
            return Ok(());
        };
        notify(
            tx,
            &job,
            run,
            Notice {
                source: "node",
                code,
                title,
                severity: Severity::Error,
                detail: json!({"action": "worker_stalled",
                "message": reason,
                "attempt_id": AttemptId::from_uuid(event.aggregate_id).to_string()}),
            },
        )
        .await?;
        audit(self.1.as_ref(), tx, &job, "guardian.worker_stalled").await?;
        Ok(())
    }
}

fn message(signal: GuardSignal) -> Option<(&'static str, &'static str)> {
    Some(match signal {
        GuardSignal::GpuMemory => ("MRL-ENV-370", "Training is using most of the GPU memory."),
        GuardSignal::HostMemory => (
            "MRL-ENV-371",
            "Training is using most of the computer’s memory.",
        ),
        GuardSignal::DiskFree => (
            "MRL-ENV-372",
            "There is very little room to save a checkpoint.",
        ),
        GuardSignal::GpuTemperature => ("MRL-ENV-373", "A GPU is getting too hot."),
        GuardSignal::Battery => ("MRL-ENV-374", "The training machine is running on battery."),
        GuardSignal::SystemSleep => ("MRL-ENV-375", "The machine is staying awake for training."),
        GuardSignal::WorkerUnresponsive => {
            ("MRL-NODE-370", "The training worker stopped answering.")
        }
        GuardSignal::Unspecified => return None,
    })
}

pub(crate) struct Notice {
    pub source: &'static str,
    pub code: &'static str,
    pub title: &'static str,
    pub severity: Severity,
    pub detail: Value,
}

pub(crate) async fn notify(
    tx: &mut Tx,
    job: &JobRow,
    run: Uuid,
    notice: Notice,
) -> Result<(), JobsError> {
    let Notice {
        source,
        code,
        title,
        severity,
        detail,
    } = notice;
    let dedup_key = if source == "node" {
        let action = detail["action"].as_str().unwrap_or("warning");
        format!("{source}:{run}:{code}:{action}")
    } else {
        format!("{source}:{run}:{code}")
    };
    let id = AlertSink::fire(
        tx,
        &NewAlert {
            org: job.org_id,
            project: Some(job.project_id),
            scope: AlertScope::Run(run),
            source,
            code: code.into(),
            severity,
            title: title.into(),
            details: detail.clone(),
            dedup_key,
        },
    )
    .await?;
    alert_event(
        tx,
        job,
        run,
        id,
        if source == "safety" {
            "safety.alert.raised"
        } else {
            "guardian.alert.raised"
        },
        code,
        title,
        detail,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn alert_event(
    tx: &mut Tx,
    job: &JobRow,
    run: Uuid,
    id: Uuid,
    kind: &str,
    code: &str,
    title: &str,
    detail: Value,
) -> Result<(), JobsError> {
    let seq: i64 = sqlx::query_scalar("SELECT version FROM alerts WHERE id = $1")
        .bind(id)
        .fetch_one(&mut **tx)
        .await?;
    let event = NewEvent::new(
        kind, "alert", id, seq,
        json!({"run_id": RunId::from_uuid(run).to_string(), "code": code, "title": title, "details": detail}),
    ).map_err(|_| ApiError::new(ErrorCode::Internal, "The alert could not be recorded."))?;
    OutboxWriter::write(tx, &event.org(job.org_id)).await?;
    Ok(())
}

/// The caller holds the job lock. Refuse stale or unplaced attempts even on replay.
pub(crate) async fn stop(
    tx: &mut Tx,
    job: &JobRow,
    (attempt, epoch): (Uuid, i64),
    source: &str,
    code: &str,
    title: &str,
    save: bool,
) -> Result<JobRow, JobsError> {
    if job.current_attempt_id != Some(attempt) || job.epoch != epoch || !sqlx::query_scalar::<_,bool>(
        "SELECT EXISTS(SELECT FROM job_attempts a JOIN attempt_placements p ON p.attempt_id = a.id
          WHERE a.id=$1 AND a.org_id=$2 AND a.job_id=$3 AND a.epoch=$4 AND a.state='RUNNING')"
    ).bind(attempt).bind(job.org_id).bind(job.id).bind(epoch).fetch_one(&mut **tx).await? {
        return Err(JobsError::changed("training attempt"));
    }
    let reason = json!({"code": code, "source":source, "message": title,
        "attempt_id":AttemptId::from_uuid(attempt).to_string(), "epoch":epoch,
        "checkpoint":if save {"save"} else {"keep"}});
    if !save {
        return JobTransitions::safety_stop(tx, job, reason).await;
    }
    JobTransitions::apply(
        tx,
        job,
        JobEvent::RequestPause,
        Owner::Jobs,
        JobChange {
            reason: Some(reason),
            failure: None,
        },
    )
    .await
}

pub(crate) fn stop_source(job: &JobRow) -> &'static str {
    match job
        .state_reason
        .as_ref()
        .and_then(|r| r["source"].as_str().or_else(|| r["code"].as_str()))
    {
        Some("GUARD") => "GUARD",
        Some("SAFETY") => "SAFETY",
        _ => "USER",
    }
}

// Only a local hard stop can race the worker's own pause/cancel exit.
pub(crate) fn hard_guard_pause(job: &JobRow) -> bool {
    stop_source(job) == "GUARD"
        && job.state_reason.as_ref().is_some_and(|r| {
            r["checkpoint"] == "save"
                && job
                    .current_attempt_id
                    .is_some_and(|id| r["attempt_id"] == AttemptId::from_uuid(id).to_string())
        })
}

pub(crate) fn pause_message(job: &JobRow) -> Option<&str> {
    job.state_reason.as_ref()?.get("message")?.as_str()
}

pub(crate) async fn audit(
    sink: &dyn AuditSink,
    tx: &mut Tx,
    job: &JobRow,
    action: &str,
) -> Result<(), JobsError> {
    sink.record_in(
        tx,
        AuditEvent {
            at: time::OffsetDateTime::now_utc(),
            actor: "system:guardian".into(),
            org: crate::modules::jobs::scope::org_text(job.org_id),
            project: Some(ProjectId::from_uuid(job.project_id).to_string()),
            action: action.into(),
            target: JobId::from_uuid(job.id).to_string(),
            outcome: AuditOutcome::Success,
            trace_id: Uuid::new_v4().simple().to_string(),
        },
    )
    .await?;
    Ok(())
}
