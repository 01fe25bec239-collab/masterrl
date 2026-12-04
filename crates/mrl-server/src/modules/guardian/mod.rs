//! Guardian settings and the durable control-lane receiver for machine pressure reports.

use crate::app::{AppState, ServerModule};
use crate::db::{Db, Tx};
use crate::error::{ApiError, ErrorCode};
use crate::modules::alerts::{AlertScope, AlertSink, NewAlert, Severity};
use crate::modules::events::{NewEvent, OutboxWriter};
use crate::modules::jobs::{
    transitions::{JobChange, JobTransitions},
    JobRow, JobsError,
};
use crate::modules::machines;
use crate::modules::nodes::lanes::{LaneItem, LaneKind, LaneRouter, LaneSink, SinkError};
use crate::modules::scheduler::pipeline::{LaunchContributor, LaunchError, LaunchPlan, Placement};
use crate::seams::{AuditEvent, AuditOutcome, AuditSink, RequestContext};
use axum::extract::{Path, State};
use axum::routing::get;
use axum::{Extension, Json, Router};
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
    /// Registers a machine guard receiver on the gateway.
    pub fn new(db: Db) -> Self {
        LaneRouter::global().register(Arc::new(Reports(db.clone())));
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
}

/// Carries the selected machine's thresholds on each training launch.
pub struct GuardianLaunch(pub Db);

#[async_trait::async_trait]
impl LaunchContributor for GuardianLaunch {
    fn name(&self) -> &'static str {
        "guardian"
    }

    async fn contribute(
        &self,
        job: &JobRow,
        _: &crate::modules::jobs::AttemptRow,
        placement: &Placement,
        plan: &mut LaunchPlan,
    ) -> Result<(), LaunchError> {
        if job.kind != "TRAIN" {
            return Ok(());
        }
        if let Some(cfg) = settings(&self.0, placement.node_id)
            .await
            .map_err(|e| LaunchError::Transient(e.to_string()))?
        {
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

struct Reports(Db);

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
        let detail = json!({
            "node_id": NodeId::from_uuid(item.node_id).to_string(),
            "attempt_id": attempt.to_string(),
            "action": if hard { "pause" } else if action == GuardAction::EmergencyCheckpoint { "checkpoint" } else { "warning" },
            "signal": signal.as_str_name(),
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
                } else {
                    Severity::Warning
                },
                detail,
            },
        )
        .await?;
        if hard {
            pause(&mut tx, &job, "GUARD", title).await?;
        }
        audit(&self.0, &mut tx, &job, "guardian.report").await?;
        tx.commit().await?;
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
        GuardSignal::SystemSleep => ("MRL-ENV-375", "The training machine is about to sleep."),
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
            dedup_key: format!("{source}:{run}:{code}"),
        },
    )
    .await?;
    let seq: i64 = sqlx::query_scalar("SELECT version FROM alerts WHERE id = $1")
        .bind(id)
        .fetch_one(&mut **tx)
        .await?;
    let event = NewEvent::new(
        if source == "safety" { "safety.alert.raised" } else { "guardian.alert.raised" },
        "alert", id, seq,
        json!({"run_id": RunId::from_uuid(run).to_string(), "code": code, "title": title, "details": detail}),
    ).map_err(|_| ApiError::new(ErrorCode::Internal, "The alert could not be recorded."))?;
    OutboxWriter::write(tx, &event.org(job.org_id)).await?;
    Ok(())
}

pub(crate) async fn pause(
    tx: &mut Tx,
    job: &JobRow,
    code: &str,
    title: &str,
) -> Result<(), JobsError> {
    if job.job_state()? == JobState::Running {
        JobTransitions::apply(
            tx,
            job,
            JobEvent::RequestPause,
            Owner::Jobs,
            JobChange {
                reason: Some(json!({"code": code, "message": title})),
                ..JobChange::default()
            },
        )
        .await?;
    }
    Ok(())
}

pub(crate) async fn audit(
    db: &Db,
    tx: &mut Tx,
    job: &JobRow,
    action: &str,
) -> Result<(), JobsError> {
    crate::modules::audit::PgAuditSink::new(db.clone())
        .record_in(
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
