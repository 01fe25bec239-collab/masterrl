//! Training-quality monitors over stored, attempt-fenced metrics.

mod api;
mod detectors;
#[path = "detectors.registry.rs"]
mod registry;

use crate::app::{AppState, ServerModule, Task};
use crate::config::Role;
use crate::db::{Db, Tx};
use crate::error::FieldError;
use crate::modules::alerts::{AlertSink, Severity};
use crate::modules::guardian::{self, Notice};
use crate::modules::jobs::{
    chains::{ResolveError, SubmissionResolver, SubmitScope},
    transitions::JobTransitions,
    JobRow, JobsError,
};
use crate::modules::scheduler::pipeline::{LaunchContributor, LaunchError, LaunchPlan, Placement};
use crate::modules::telemetry::{IngestedBatch, MetricObserver, MetricObservers};
use detectors::{Finding, History, Level};
use mrl_domain::errors::{ErrorCode, ErrorFamily};
use mrl_domain::failure::FailureClass;
use mrl_domain::ids::CheckpointId;
use mrl_domain::state::JobState;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::Duration;
use utoipa::ToSchema;
use uuid::Uuid;

/// A checkpoint was saved after training became unstable.
pub const SUSPECT: ErrorCode = match ErrorCode::new(ErrorFamily::Model, 377) {
    Some(code) => code,
    None => panic!("invalid catalog code"),
};

/// Blocks promotion of a checkpoint held for review.
pub async fn check_checkpoint(db: &Db, id: Uuid) -> Result<(), JobsError> {
    let suspect: bool = sqlx::query_scalar(
        "SELECT EXISTS(SELECT FROM checkpoints WHERE id = $1 AND safety_status = 'SUSPECT')",
    )
    .bind(id)
    .fetch_one(db.pool())
    .await?;
    if suspect {
        return Err(JobsError::Domain(crate::modules::jobs::DomainProblem {
            status: axum::http::StatusCode::CONFLICT,
            code: SUSPECT,
            detail: "Choose an earlier committed checkpoint.".into(),
        }));
    }
    Ok(())
}

/// Run-wide action preference. The default uses each detector's recommended action.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum SafetyAction {
    /// Use the action selected for each detection.
    #[default]
    Default,
    /// Report findings without pausing or holding the run.
    Alert,
    /// Pause on warnings as well as critical findings.
    Pause,
}

impl SafetyAction {
    fn as_str(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Alert => "alert",
            Self::Pause => "pause",
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Settings {
    action: SafetyAction,
}

/// Takes monitor settings out of the engine config and records them with the run.
pub struct MonitorSettings;

#[async_trait::async_trait]
impl SubmissionResolver for MonitorSettings {
    fn name(&self) -> &'static str {
        "safety"
    }

    async fn resolve(
        &self,
        scope: &mut SubmitScope,
        _: &Value,
        mut resolved: Value,
    ) -> Result<Value, ResolveError> {
        if let Some(settings) = resolved.as_object_mut().and_then(|v| v.remove("safety")) {
            let parsed: Settings = serde_json::from_value(settings).map_err(|_| {
                ResolveError::Invalid(vec![FieldError::new(
                    "/config/safety",
                    crate::error::ErrorCode::FieldValue,
                    "Choose an action for training safety checks.",
                    "Use default, alert, or pause.",
                )])
            })?;
            scope.notes.insert(self.name().into(), json!(parsed.action));
        }
        Ok(resolved)
    }

    async fn record(
        &self,
        tx: &mut Tx,
        run_id: Uuid,
        scope: &SubmitScope,
    ) -> Result<(), ResolveError> {
        if let Some(action) = scope.notes.get(self.name()).and_then(Value::as_str) {
            sqlx::query("INSERT INTO safety_run_settings (run_id, action) VALUES ($1, $2)")
                .bind(run_id)
                .bind(action)
                .execute(&mut **tx)
                .await
                .map_err(|e| crate::seams::SeamError::new("safety", e.to_string()))?;
        }
        Ok(())
    }
}

/// Refuses a launch that would start from a suspect checkpoint.
pub struct SafeResume(pub Db);

#[async_trait::async_trait]
impl LaunchContributor for SafeResume {
    fn name(&self) -> &'static str {
        "safety_resume"
    }
    async fn contribute(
        &self,
        _: &JobRow,
        attempt: &crate::modules::jobs::AttemptRow,
        _: &Placement,
        _: &mut LaunchPlan,
    ) -> Result<(), LaunchError> {
        if let Some(id) = attempt.resume_from_checkpoint_id {
            check_checkpoint(&self.0, id).await.map_err(|e| match e {
                JobsError::Domain(_) => LaunchError::Fail(FailureClass::SafetyHalt,
                    "This checkpoint was saved after training became unstable. Choose an earlier checkpoint.".into()),
                _ => LaunchError::Transient(e.to_string()),
            })?;
        }
        Ok(())
    }
}

/// Serves monitor information and watches newly stored telemetry batches.
pub struct SafetyModule(Db);

impl SafetyModule {
    /// Registers the live watcher. The background pass closes gaps after a restart.
    pub fn new(db: Db) -> Self {
        Self::with_observers(db, &MetricObservers::global())
    }

    /// Builds a module for a specific telemetry observer registry.
    pub fn with_observers(db: Db, observers: &MetricObservers) -> Self {
        if tokio::runtime::Handle::try_current().is_ok() {
            observers.register(Arc::new(Watch(db.clone())));
        }
        Self(db)
    }
}

impl ServerModule for SafetyModule {
    fn name(&self) -> &'static str {
        "safety"
    }
    fn routes(&self) -> axum::Router<AppState> {
        api::routes(self.0.clone())
    }
    fn openapi(&self) -> utoipa::openapi::OpenApi {
        api::doc()
    }

    fn background_tasks(&self) -> Vec<Task> {
        let watch = Watch(self.0.clone());
        vec![Task::new(
            "safety",
            Role::Background,
            move |stop| async move {
                let mut tick = tokio::time::interval(Duration::from_secs(5));
                tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
                loop {
                    tokio::select! {
                        () = stop.cancelled() => return Ok(()),
                        _ = tick.tick() => {
                            if let Err(err) = watch.reconcile().await {
                                tracing::warn!(%err, "could not reconcile training safety checks");
                            }
                        }
                    }
                }
            },
        )]
    }
}

struct Watch(Db);

#[async_trait::async_trait]
impl MetricObserver for Watch {
    fn name(&self) -> &'static str {
        "safety"
    }

    async fn observe(&self, batch: Arc<IngestedBatch>) {
        if let Err(err) = self.evaluate(batch.batch_id).await {
            tracing::warn!(%err, batch_id = batch.batch_id, "could not check training safety");
        }
    }
}

#[derive(sqlx::FromRow)]
struct Batch {
    run_id: Uuid,
    org_id: Uuid,
    attempt_id: Uuid,
    job_id: Uuid,
    max_step: i64,
    action: String,
    resolved: Value,
}

impl Watch {
    async fn reconcile(&self) -> Result<(), JobsError> {
        let pending: Vec<i64> = sqlx::query_scalar(
            "SELECT b.id FROM jobs j JOIN metric_batches b ON b.attempt_id = j.current_attempt_id
             WHERE j.kind = 'TRAIN' AND j.state IN ('RUNNING', 'PAUSING') AND b.max_step IS NOT NULL
               AND NOT EXISTS (SELECT FROM safety_metric_receipts r WHERE r.batch_id = b.id)
             ORDER BY b.id LIMIT 128",
        )
        .fetch_all(self.0.pool())
        .await?;
        for id in pending {
            self.evaluate(id).await?;
        }
        Ok(())
    }

    async fn evaluate(&self, id: i64) -> Result<(), JobsError> {
        let mut tx = self.0.begin().await?;
        let Some(batch) = sqlx::query_as::<_, Batch>(
            "SELECT b.run_id, j.org_id, b.attempt_id, j.id AS job_id, b.max_step,
                    COALESCE(s.action, 'default') AS action, c.resolved
             FROM metric_batches b
             JOIN jobs j ON j.current_attempt_id = b.attempt_id AND j.run_id = b.run_id
             JOIN run_configs c ON c.run_id = j.run_id
             LEFT JOIN safety_run_settings s ON s.run_id = j.run_id
             WHERE b.id = $1 AND b.max_step IS NOT NULL AND j.kind = 'TRAIN'
               AND NOT EXISTS(SELECT FROM safety_metric_receipts WHERE batch_id = b.id)",
        )
        .bind(id)
        .fetch_optional(&mut *tx)
        .await?
        else {
            return Ok(());
        };
        let Some(job) = JobTransitions::lock(&mut tx, batch.org_id, batch.job_id).await? else {
            return Ok(());
        };
        if job.current_attempt_id != Some(batch.attempt_id)
            || !matches!(job.job_state()?, JobState::Running | JobState::Pausing)
        {
            return Ok(());
        }
        if sqlx::query("INSERT INTO safety_metric_receipts VALUES ($1) ON CONFLICT DO NOTHING")
            .bind(id)
            .execute(&mut *tx)
            .await?
            .rows_affected()
            == 0
        {
            return Ok(());
        }
        let names: Vec<&str> = registry::DETECTORS
            .iter()
            .flat_map(|d| d.inputs.iter().copied())
            .collect();
        let rows: Vec<(String, i64, f64)> = sqlx::query_as(
            "SELECT DISTINCT ON (s.name, p.step) s.name, p.step, p.value
             FROM metric_series s JOIN metric_points p ON p.series_id = s.id
             WHERE s.run_id = $1 AND s.declared AND s.rank IS NULL AND s.split IN ('', 'train')
               AND s.name = ANY($2) AND p.step <= $3
               AND ((p.attempt_id = $4 AND p.step >= $3 - 300) OR p.step BETWEEN 10 AND 50)
             ORDER BY s.name, p.step, p.attempt_no DESC, (s.split = 'train') DESC, p.ts DESC, p.batch_id DESC",
        ).bind(batch.run_id).bind(&names).bind(batch.max_step).bind(batch.attempt_id)
            .fetch_all(&mut *tx).await?;
        let mut history = History {
            max_grad_norm: batch
                .resolved
                .pointer("/engine/max_grad_norm")
                .and_then(Value::as_f64),
            max_policy_lag: batch
                .resolved
                .pointer("/params/max_policy_lag")
                .and_then(Value::as_f64),
            ..History::default()
        };
        for (name, step, value) in rows {
            history.series.entry(name).or_default().insert(step, value);
        }
        let mut next_job = job;
        for detector in registry::DETECTORS {
            if let Some(finding) = (detector.test)(&history) {
                next_job = self
                    .apply(&mut tx, &batch, next_job, detector, finding)
                    .await?;
            }
        }
        tx.commit().await?;
        Ok(())
    }

    async fn apply(
        &self,
        tx: &mut Tx,
        batch: &Batch,
        mut job: JobRow,
        detector: &detectors::Detector,
        finding: Finding,
    ) -> Result<JobRow, JobsError> {
        let prev: Option<(Uuid, i64, i16, i32)> = sqlx::query_as(
            "SELECT attempt_id, step, severity, clear_count FROM safety_monitors
             WHERE run_id = $1 AND detector = $2",
        )
        .bind(batch.run_id)
        .bind(detector.id)
        .fetch_optional(&mut **tx)
        .await?;
        let prev = prev.filter(|p| p.0 == batch.attempt_id);
        if prev.is_some_and(|p| p.1 >= finding.step) {
            return Ok(job);
        }
        let old_level = prev.map_or(0, |p| p.2);
        let new_level = finding.level as i16;
        let clears = if new_level == 0 && old_level > 0 {
            prev.map_or(1, |p| p.3 + 1)
        } else {
            0
        };
        let held_level = if clears > 0 && clears < 40 {
            old_level
        } else {
            new_level
        };
        sqlx::query(
            "INSERT INTO safety_monitors (run_id, detector, attempt_id, step, severity, clear_count)
             VALUES ($1, $2, $3, $4, $5, $6) ON CONFLICT (run_id, detector) DO UPDATE SET
                 attempt_id = EXCLUDED.attempt_id, step = EXCLUDED.step, severity = EXCLUDED.severity,
                 clear_count = EXCLUDED.clear_count",
        ).bind(batch.run_id).bind(detector.id).bind(batch.attempt_id).bind(finding.step)
            .bind(held_level).bind(if held_level == 0 { 0 } else { clears }).execute(&mut **tx).await?;
        if held_level == 0 {
            AlertSink::resolve(
                tx,
                job.org_id,
                &format!("safety:{}:{}", batch.run_id, detector.code),
                "system:safety",
            )
            .await?;
        }
        if new_level <= old_level {
            return Ok(job);
        }
        let watch_only = batch.action == SafetyAction::Alert.as_str();
        let hold = finding.level == Level::Hold && !watch_only;
        let stop = !watch_only
            && (finding.level == Level::Pause || batch.action == SafetyAction::Pause.as_str());
        let resume = if hold || (stop && detector.id == "D-RH-02") {
            Self::flag_checkpoints(tx, batch, finding.onset).await?
        } else {
            None
        };
        let action = if hold {
            job = JobTransitions::request_cancel(tx, &job, "system:safety").await?;
            "hold"
        } else if stop {
            guardian::pause(tx, &job, "SAFETY", detector.title).await?;
            if let Some(current) = JobTransitions::lock(tx, job.org_id, job.id).await? {
                job = current;
            }
            "pause"
        } else {
            "warning"
        };
        guardian::notify(
            tx,
            &job,
            batch.run_id,
            Notice {
                source: "safety",
                code: detector.code,
                title: detector.title,
                severity: if finding.level >= Level::Pause {
                    Severity::Critical
                } else {
                    Severity::Warning
                },
                detail: json!({"detector": detector.id, "step": finding.step,
                "action": action, "resume_checkpoint_id": resume}),
            },
        )
        .await?;
        guardian::audit(&self.0, tx, &job, "safety.detection").await?;
        Ok(job)
    }

    async fn flag_checkpoints(
        tx: &mut Tx,
        batch: &Batch,
        onset: i64,
    ) -> Result<Option<String>, JobsError> {
        let first: i64 = sqlx::query_scalar(
            "INSERT INTO safety_holds (run_id, attempt_id, first_suspect_step)
             VALUES ($1, $2, $3) ON CONFLICT (run_id, attempt_id) DO UPDATE SET
               first_suspect_step = LEAST(safety_holds.first_suspect_step, EXCLUDED.first_suspect_step)
             RETURNING first_suspect_step",
        ).bind(batch.run_id).bind(batch.attempt_id).bind(onset).fetch_one(&mut **tx).await?;
        sqlx::query(
            "UPDATE checkpoints SET safety_status = 'SUSPECT'
             WHERE run_id = $1 AND attempt_id = $2 AND global_step >= $3 AND safety_status <> 'SUSPECT'",
        ).bind(batch.run_id).bind(batch.attempt_id).bind(first).execute(&mut **tx).await?;
        let resume = sqlx::query_scalar::<_, Uuid>(
            "SELECT id FROM checkpoints WHERE run_id = $1 AND state = 'COMMITTED'
               AND safety_status <> 'SUSPECT' AND kind <> 'weights_only' AND global_step < $2
             ORDER BY global_step DESC, id DESC LIMIT 1",
        )
        .bind(batch.run_id)
        .bind(first)
        .fetch_optional(&mut **tx)
        .await?;
        Ok(resume.map(|id| CheckpointId::from_uuid(id).to_string()))
    }
}
