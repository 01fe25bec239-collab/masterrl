//! Training-quality monitors over stored, attempt-fenced metrics.

mod api;
mod components;
mod detectors;
#[path = "detectors.registry.rs"]
mod registry;
mod rollback;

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
use crate::seams::AuditSink;
use detectors::{Finding, History, Level};
use mrl_domain::errors::{ErrorCode, ErrorFamily};
use mrl_domain::failure::FailureClass;
use mrl_domain::ids::CheckpointId;
use mrl_domain::state::JobState;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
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
    check_checkpoint_in(db.pool(), id).await
}

pub(crate) async fn check_checkpoint_in<'e>(
    executor: impl sqlx::PgExecutor<'e>,
    id: Uuid,
) -> Result<(), JobsError> {
    let suspect: bool = sqlx::query_scalar(
        "SELECT EXISTS(SELECT FROM checkpoints WHERE id = $1 AND safety_status = 'SUSPECT')",
    )
    .bind(id)
    .fetch_one(executor)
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

#[derive(Serialize, Deserialize)]
#[serde(tag = "policy", rename_all = "snake_case", deny_unknown_fields)]
enum Rollback {
    Hold,
    AutoResume { mitigation: Mitigation },
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Mitigation {
    HalveLearningRate,
}

pub(crate) fn auto_rollback_enabled(options: &Value) -> bool {
    matches!(
        serde_json::from_value(options["rollback"].clone()),
        Ok(Rollback::AutoResume {
            mitigation: Mitigation::HalveLearningRate
        })
    )
}

#[derive(Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Settings {
    action: SafetyAction,
    // Omit the default so settings recorded before rollback opt-in still replay exactly.
    #[serde(skip_serializing_if = "Option::is_none")]
    rollback: Option<Rollback>,
    detectors: HashMap<String, Option<SafetyAction>>,
    memory_headroom: Option<f64>,
    battery_pause_percent: Option<u32>,
}

impl Settings {
    fn valid(&self) -> bool {
        self.detectors
            .keys()
            .all(|id| registry::DETECTORS.iter().any(|detector| detector.id == id))
            && self
                .memory_headroom
                .is_none_or(|v| (0.04..=0.35).contains(&v))
            && self
                .battery_pause_percent
                .is_none_or(|v| (15..=90).contains(&v))
    }
}

/// Run-wide Guardian overrides are applied in addition to the machine policy.
pub(super) async fn guard_overrides(db: &Db, run: Uuid) -> Result<Value, sqlx::Error> {
    Ok(
        sqlx::query_scalar("SELECT options FROM safety_run_settings WHERE run_id = $1")
            .bind(run)
            .fetch_optional(db.pool())
            .await?
            .unwrap_or(Value::Null),
    )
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
            let invalid = || {
                ResolveError::Invalid(vec![FieldError::new(
                    "/config/safety",
                    crate::error::ErrorCode::FieldValue,
                    "Choose a known detector and valid safety settings.",
                    "Use default, alert, or pause, 4–35% memory headroom and 15–90% battery charge. Automatic recovery requires halving the learning rate.",
                )])
            };
            let parsed: Settings = serde_json::from_value(settings).map_err(|_| invalid())?;
            if !parsed.valid() {
                return Err(invalid());
            }
            scope.notes.insert(self.name().into(), json!(parsed));
        }
        Ok(resolved)
    }

    async fn record(
        &self,
        tx: &mut Tx,
        run_id: Uuid,
        scope: &SubmitScope,
    ) -> Result<(), ResolveError> {
        if let Some(options) = scope.notes.get(self.name()) {
            let action = options["action"].as_str().unwrap_or("default");
            let db_error = |e: sqlx::Error| crate::seams::SeamError::new("safety", e.to_string());
            let inserted = sqlx::query(
                "INSERT INTO safety_run_settings (run_id, action, options) VALUES ($1, $2, $3)
                 ON CONFLICT (run_id) DO NOTHING",
            )
            .bind(run_id)
            .bind(action)
            .bind(options)
            .execute(&mut **tx)
            .await
            .map_err(db_error)?;
            if inserted.rows_affected() == 0 && !sqlx::query_scalar::<_, bool>(
                "SELECT action = $2 AND options = $3 FROM safety_run_settings WHERE run_id = $1 FOR SHARE",
            )
            .bind(run_id)
            .bind(action)
            .bind(options)
            .fetch_one(&mut **tx)
            .await
            .map_err(db_error)? {
                return Err(ResolveError::Invalid(vec![FieldError::new(
                    "/config/safety",
                    crate::error::ErrorCode::FieldValue,
                    "The run's recorded safety settings differ.",
                    "Branch from the checkpoint to change safety settings.",
                )]));
            }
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
    /// Builds a module whose watcher starts with the server's configured audit sink.
    pub fn new(db: Db) -> Self {
        Self(db)
    }

    /// Registers a watcher using the supplied observer registry and audit sink.
    pub fn with_observers(db: Db, observers: &MetricObservers, audit: Arc<dyn AuditSink>) -> Self {
        observers.register(Arc::new(Watch(db.clone(), audit)));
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

    fn background_tasks_with_state(&self, state: &AppState) -> Vec<Task> {
        let state = state.clone();
        let watch = Arc::new(Watch(self.0.clone(), state.seams.audit.clone()));
        MetricObservers::global().register(watch.clone());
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
                            if let Err(err) = rollback::reconcile(&watch.0, &state).await {
                                tracing::warn!(%err, "could not reconcile safety rollbacks");
                            }
                        }
                    }
                }
            },
        )]
    }
}

struct Watch(Db, Arc<dyn AuditSink>);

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
    attempt_no: i32,
    epoch: i64,
    job_id: Uuid,
    action: String,
    options: Value,
    resolved: Value,
    synchronous_trl: bool,
    reward_policy: Option<Value>,
}

impl Batch {
    fn policy_lag_limit(&self) -> Option<f64> {
        let sync = self.resolved.pointer("/rollout/sync");
        if self.synchronous_trl || sync.is_some_and(|s| s["mode"] == "synchronous") {
            return Some(0.0);
        }
        sync.and_then(|s| s.get("max_policy_lag"))
            .or_else(|| self.resolved.pointer("/params/max_policy_lag"))
            .and_then(Value::as_u64)
            .map(|n| n as f64)
    }
}

#[derive(sqlx::FromRow)]
struct Reading {
    name: String,
    step: i64,
    value: f64,
    baseline: Option<i64>,
    snapshot: Option<i64>,
}

struct Inputs {
    names: Vec<String>,
    policy: components::Policy,
}

enum Evidence {
    Delivery(Vec<(String, i64)>, Option<i64>),
    LateBaseline(i64),
}

fn baseline_step(step: &i64) -> bool {
    *step == 0 || (10..=50).contains(step)
}

impl Watch {
    async fn reconcile(&self) -> Result<(), JobsError> {
        let pending: Vec<i64> = sqlx::query_scalar(
            "SELECT b.id FROM metric_batches b
             JOIN job_attempts a ON a.id = b.attempt_id
             JOIN jobs j ON j.id = a.job_id AND j.run_id = b.run_id
             WHERE j.kind = 'TRAIN' AND b.max_step IS NOT NULL
               AND (j.current_attempt_id IS DISTINCT FROM a.id OR a.epoch <> j.epoch
                    OR j.state NOT IN ('ALLOCATING', 'PREPARING'))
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
            "SELECT b.run_id, j.org_id, b.attempt_id, a.attempt_no, a.epoch, j.id AS job_id,
                    COALESCE(s.action, 'default') AS action, COALESCE(s.options, '{}') AS options, c.resolved,
                    v.policy AS reward_policy,
                    EXISTS (SELECT FROM engine_versions e
                            JOIN training_engines t ON t.id = e.engine_id
                            WHERE e.id = r.engine_version_id AND t.name = 'trl' AND t.origin = 'first_party'
                              AND r.algorithm_id IN ('grpo','dr_grpo','dapo','gspo','rloo','reinforce_pp'))
                        AS synchronous_trl
             FROM metric_batches b
             JOIN job_attempts a ON a.id = b.attempt_id AND a.org_id = b.org_id
             JOIN jobs j ON j.id = a.job_id AND j.run_id = b.run_id AND j.org_id = b.org_id
             JOIN run_configs c ON c.run_id = j.run_id
             JOIN runs r ON r.id = j.run_id AND r.org_id = j.org_id AND r.project_id = j.project_id
             LEFT JOIN reward_versions v ON v.id = r.reward_version_id
                 AND v.org_id = r.org_id AND v.project_id = r.project_id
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
        // METRICS may overtake the CONTROL start report. Leave the batch pending
        // until the current attempt can act, or a later transition fences it out.
        let was_current =
            job.current_attempt_id == Some(batch.attempt_id) && job.epoch == batch.epoch;
        let starting = matches!(job.job_state()?, JobState::Allocating | JobState::Preparing);
        if was_current && starting {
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
        let policy = batch
            .reward_policy
            .as_ref()
            .and_then(components::Policy::pinned)
            .unwrap_or_default();
        let inputs = Inputs {
            names: policy.names(),
            policy,
        };
        let changed = sqlx::query_as::<_, (i64,bool)>(
            "SELECT p.step, bool_or(s.name=$4) FROM metric_points p JOIN metric_series s ON s.id = p.series_id
             WHERE p.batch_id = $1 AND s.run_id = $2 AND COALESCE(p.declared, s.declared) AND s.rank IS NULL
               AND s.split IN ('', 'train') AND s.name = ANY($3) GROUP BY p.step ORDER BY p.step",
        )
        .bind(id)
        .bind(batch.run_id)
        .bind(&inputs.names)
        .bind(crate::modules::rh04::INPUT)
        .fetch_all(&mut *tx)
        .await?;
        let first_audit = changed
            .iter()
            .find_map(|&(step, audit)| audit.then_some(step));
        let mut steps: Vec<_> = changed.into_iter().map(|(step, _)| step).collect();
        let baseline_changed = steps.iter().any(baseline_step);
        let nonfinite: Vec<(String, i64)> =
            sqlx::query_as("SELECT metric, step FROM safety_nonfinite WHERE batch_id=$1")
                .bind(id)
                .fetch_all(&mut *tx)
                .await?;
        if !nonfinite.is_empty() {
            steps.extend(nonfinite.iter().map(|(_, step)| *step));
            steps.sort_unstable();
            steps.dedup();
        }
        if steps.is_empty() {
            tx.commit().await?;
            return Ok(());
        }
        let mut job = self
            .evaluate_attempt(
                &mut tx,
                &batch,
                job,
                &inputs,
                &steps,
                Evidence::Delivery(nonfinite, first_audit),
            )
            .await?;
        // A finished retry can still have checkpoints to hold. Replay in order
        // under the same lock and receipt, before choosing any live rollback.
        if !was_current && baseline_changed {
            let retries: Vec<(Uuid, i32, i64)> = sqlx::query_as(
                "SELECT id, attempt_no, epoch FROM job_attempts
                 WHERE job_id=$1 AND org_id=$2 AND attempt_no > $3 ORDER BY attempt_no",
            )
            .bind(job.id)
            .bind(job.org_id)
            .bind(batch.attempt_no)
            .fetch_all(&mut *tx)
            .await?;
            let mut retry = batch;
            for (attempt_id, attempt_no, epoch) in retries {
                if starting && job.current_attempt_id == Some(attempt_id) && job.epoch == epoch {
                    continue;
                }
                retry.attempt_id = attempt_id;
                retry.attempt_no = attempt_no;
                retry.epoch = epoch;
                job = self
                    .evaluate_attempt(
                        &mut tx,
                        &retry,
                        job,
                        &inputs,
                        &steps,
                        Evidence::LateBaseline(id),
                    )
                    .await?;
            }
        }
        tx.commit().await?;
        Ok(())
    }

    async fn evaluate_attempt(
        &self,
        tx: &mut Tx,
        batch: &Batch,
        mut job: JobRow,
        inputs: &Inputs,
        steps: &[i64],
        evidence: Evidence,
    ) -> Result<JobRow, JobsError> {
        let was_current =
            job.current_attempt_id == Some(batch.attempt_id) && job.epoch == batch.epoch;
        // A late input can change later evaluations that already used its window.
        let baseline_changed = steps.iter().any(baseline_step);
        // On retry the audit immediately before this batch can belong to an
        // earlier attempt. Use the same winner as the full replay for that step.
        let first_audit = match &evidence {
            Evidence::Delivery(_, first) => *first,
            Evidence::LateBaseline(_) => None,
        };
        let rows = sqlx::query_as::<_, Reading>(
            "WITH current_points AS (
               SELECT DISTINCT ON (s.name, p.step) s.name, p.step, p.value,
                      CASE WHEN $6 AND p.declared AND s.split = 'train' AND
                           count(*) OVER (PARTITION BY s.id, p.step, p.batch_id) = 1
                           THEN p.batch_id END AS snapshot
               FROM metric_series s JOIN metric_points p ON p.series_id = s.id
               WHERE s.run_id = $1 AND COALESCE(p.declared, s.declared) AND s.rank IS NULL AND s.split IN ('', 'train')
                 AND s.name = ANY($2) AND p.attempt_id = $3 AND ($5 OR EXISTS (
                   SELECT 1 FROM unnest($4::bigint[]) AS changed(step)
                   WHERE p.step BETWEEN changed.step - 300 AND changed.step + 300))
               ORDER BY s.name, p.step, (s.split = 'train') DESC, p.ts DESC, p.batch_id DESC
             ), baseline_points AS (
               SELECT DISTINCT ON (s.name, p.step) s.name, p.step, p.value, p.batch_id
               FROM metric_series s JOIN metric_points p ON p.series_id = s.id
               JOIN job_attempts a ON a.id = $3 AND p.attempt_no <= a.attempt_no
               JOIN job_attempts source ON source.id = p.attempt_id AND source.job_id = a.job_id
                 AND source.attempt_no = p.attempt_no
               WHERE s.run_id = $1 AND COALESCE(p.declared, s.declared) AND s.rank IS NULL AND s.split IN ('', 'train')
                 AND ((p.step BETWEEN 10 AND 50 AND s.name IN
                      ('train/loss', 'rl/entropy', 'rl/reward/mean', 'rl/completion/mean_tokens')) OR
                     (s.name = 'rl/sampling/probe_logp_diff_mean_v0' AND p.step = 0 AND p.declared
                      AND EXISTS (SELECT FROM rollout_attempt_policy r
                                  WHERE r.attempt_id = p.attempt_id AND r.run_id = $1 AND r.base = 0)))
               ORDER BY s.name, p.step, p.attempt_no DESC, (s.split = 'train') DESC, p.ts DESC, p.batch_id DESC
             )
             SELECT name, step, value, NULL AS baseline, snapshot FROM current_points
             UNION ALL SELECT name, step, value, batch_id, NULL FROM baseline_points
             UNION ALL (
               SELECT s.name,p.step,p.value,NULL,NULL FROM metric_series s JOIN metric_points p ON p.series_id=s.id
               JOIN job_attempts a ON a.id=$3 AND p.attempt_no <= a.attempt_no
               JOIN job_attempts source ON source.id=p.attempt_id AND source.job_id=a.job_id
                 AND source.attempt_no=p.attempt_no
               WHERE s.run_id=$1 AND s.name=$7 AND s.rank IS NULL AND s.split IN ('','train')
                 AND COALESCE(p.declared,s.declared) AND p.step < $8
               ORDER BY p.step DESC,p.attempt_no DESC,(s.split='train') DESC,p.ts DESC,p.batch_id DESC
               LIMIT 1
             )",
        ).bind(batch.run_id).bind(&inputs.names).bind(batch.attempt_id).bind(steps).bind(baseline_changed).bind(inputs.policy.enabled()).bind(crate::modules::rh04::INPUT).bind(first_audit)
            .fetch_all(&mut **tx).await?;
        let mut history = History {
            max_grad_norm: batch
                .resolved
                .pointer("/engine/max_grad_norm")
                .and_then(Value::as_f64),
            max_policy_lag: batch.policy_lag_limit(),
            ..History::default()
        };
        let mut affected = std::collections::HashSet::new();
        let mut batches: HashMap<i64, HashMap<String, i64>> = HashMap::new();
        for Reading {
            name,
            step,
            value,
            baseline,
            snapshot,
        } in rows
        {
            if let Some(id) = snapshot.filter(|_| name.starts_with("rl/reward/")) {
                batches.entry(step).or_default().insert(name.clone(), id);
            }
            let series = if let Some(source) = baseline {
                // Only the winning reading can change this attempt's baseline.
                if matches!(evidence, Evidence::LateBaseline(id) if id == source) {
                    affected.insert(name.clone());
                }
                &mut history.baselines
            } else {
                &mut history.series
            };
            series.entry(name).or_default().insert(step, value);
        }
        inputs.policy.populate(&mut history, &batches);
        let nonfinite = match evidence {
            Evidence::Delivery(points, _) => points,
            Evidence::LateBaseline(_) if affected.is_empty() => return Ok(job),
            Evidence::LateBaseline(_) => Vec::new(),
        };
        for (name, step) in nonfinite {
            history
                .series
                .entry(name)
                .or_default()
                .insert(step, f64::NAN);
        }
        let evaluation_steps: std::collections::BTreeSet<_> = history
            .series
            .values()
            .flat_map(|series| series.keys().copied())
            .filter(|step| {
                let before = steps.partition_point(|s| s <= step);
                before > 0 && (baseline_changed || step - steps[before - 1] <= 300)
            })
            .collect();
        let mut monitors = if was_current {
            sqlx::query_as::<_, (String, i64, i16, i32, i32)>(
                "SELECT detector, step, severity, clear_count, clear_after FROM safety_monitors
                 WHERE run_id = $1 AND attempt_id = $2",
            )
            .bind(batch.run_id)
            .bind(batch.attempt_id)
            .fetch_all(&mut **tx)
            .await?
            .into_iter()
            .map(|(id, step, level, clears, clear_after)| {
                (
                    id,
                    Monitor {
                        step,
                        level,
                        clears,
                        clear_after,
                    },
                )
            })
            .collect()
        } else {
            HashMap::new()
        };
        let detectors: Vec<_> = registry::DETECTORS
            .iter()
            .filter(|d| affected.is_empty() || d.inputs.iter().any(|name| affected.contains(*name)))
            .collect();
        // Only the current attempt can reconcile a run's live audit alert.
        let replay = was_current
            && first_audit
                .is_some_and(|first| monitors.get("D-RH-04").is_none_or(|m| first <= m.step))
            && matches!(job.job_state()?, JobState::Running | JobState::Pausing);
        if replay {
            if let Some(detector) = detectors.iter().find(|d| d.id == "D-RH-04") {
                job = self
                    .replay_audits(tx, batch, job, detector, &mut monitors)
                    .await?;
            }
        }
        for step in evaluation_steps {
            let window = history.at(step);
            for detector in &detectors {
                if detector.id == "D-RH-04" && (first_audit.is_none() || replay) {
                    continue;
                }
                if let Some(finding) = (detector.test)(&window).filter(|f| f.step == step) {
                    job = self
                        .apply(tx, batch, job, detector, finding, &mut monitors)
                        .await?;
                }
            }
        }
        if was_current {
            for (id, monitor) in monitors {
                sqlx::query(
                    "INSERT INTO safety_monitors (run_id, detector, attempt_id, step, severity, clear_count, clear_after)
                     VALUES ($1, $2, $3, $4, $5, $6, $7) ON CONFLICT (run_id, detector) DO UPDATE SET
                         attempt_id = EXCLUDED.attempt_id, severity = EXCLUDED.severity,
                         step = CASE WHEN safety_monitors.attempt_id = EXCLUDED.attempt_id
                             THEN GREATEST(safety_monitors.step, EXCLUDED.step) ELSE EXCLUDED.step END,
                         clear_count = EXCLUDED.clear_count, clear_after = EXCLUDED.clear_after",
                ).bind(batch.run_id).bind(id).bind(batch.attempt_id).bind(monitor.step)
                    .bind(monitor.level).bind(monitor.clears).bind(monitor.clear_after)
                    .execute(&mut **tx).await?;
            }
        }
        Ok(job)
    }

    async fn apply(
        &self,
        tx: &mut Tx,
        batch: &Batch,
        mut job: JobRow,
        detector: &detectors::Detector,
        finding: Finding,
        monitors: &mut HashMap<String, Monitor>,
    ) -> Result<JobRow, JobsError> {
        let current = job.current_attempt_id == Some(batch.attempt_id) && job.epoch == batch.epoch;
        let state = job.job_state()?;
        let live = current && matches!(state, JobState::Running | JobState::Pausing);
        let action = batch.options["detectors"][detector.id]
            .as_str()
            .unwrap_or(&batch.action);
        let watch_only = action == SafetyAction::Alert.as_str();
        let hold = finding.level == Level::Hold;
        let stop = should_pause(action, finding.level);
        let classification = if hold || (stop && detector.id == "D-RH-02") {
            Self::flag_checkpoints(tx, batch, finding.onset).await?
        } else {
            None
        };
        let classified = classification.is_some();
        let resume = classification.flatten();
        let raised = if live {
            let fresh = Self::record_finding(tx, batch.attempt_id, detector, finding).await?;
            let (raised, resolved) = update_monitor(monitors, detector.id, finding, fresh);
            if resolved {
                self.resolve_alert(tx, &job, batch, detector).await?;
            }
            raised
        } else {
            false
        };
        if !raised && !classified {
            return Ok(job);
        }
        let (action, message) = if live && hold && !watch_only {
            job = guardian::stop(
                tx,
                &job,
                (batch.attempt_id, batch.epoch),
                "SAFETY",
                detector.code,
                detector.title,
                false,
            )
            .await?;
            let queued = match resume {
                Some(id) if action == "default" && detector.id == "D-DV-01" => {
                    rollback::queue(tx, batch, id).await?
                }
                _ => false,
            };
            let decision = if resume.is_some() && !queued {
                "review_resume"
            } else {
                "hold"
            };
            (decision, guardian::pause_message(&job))
        } else if current && state == JobState::Running && stop {
            job = guardian::stop(
                tx,
                &job,
                (batch.attempt_id, batch.epoch),
                "SAFETY",
                detector.code,
                detector.title,
                true,
            )
            .await?;
            ("pause", guardian::pause_message(&job))
        } else if classified {
            ("checkpoint_suspect", None)
        } else {
            ("warning", None)
        };
        self.notify(
            tx,
            &job,
            batch,
            detector,
            finding,
            (action, message, resume),
        )
        .await?;
        Ok(job)
    }

    async fn record_finding(
        tx: &mut Tx,
        attempt: Uuid,
        detector: &detectors::Detector,
        finding: Finding,
    ) -> Result<bool, JobsError> {
        Ok(finding.level != Level::Clear && sqlx::query(
                "INSERT INTO safety_findings (attempt_id, detector, step, severity)
                 VALUES ($1, $2, $3, $4) ON CONFLICT (attempt_id, detector, step) DO UPDATE
                 SET severity = EXCLUDED.severity WHERE safety_findings.severity < EXCLUDED.severity",
            )
            .bind(attempt)
            .bind(detector.id)
            .bind(finding.step)
            .bind(finding.level as i16)
            .execute(&mut **tx)
            .await?
            .rows_affected() > 0)
    }

    async fn resolve_alert(
        &self,
        tx: &mut Tx,
        job: &JobRow,
        batch: &Batch,
        detector: &detectors::Detector,
    ) -> Result<(), JobsError> {
        if let Some(id) = AlertSink::resolve(
            tx,
            job.org_id,
            &format!("safety:{}:{}", batch.run_id, detector.code),
            "system:safety",
        )
        .await?
        {
            guardian::alert_event(
                tx,
                job,
                batch.run_id,
                id,
                "safety.alert.resolved",
                detector.code,
                detector.title,
                json!({"action": "resolved"}),
            )
            .await?;
            guardian::audit(self.1.as_ref(), tx, job, "safety.alert_resolved").await?;
        }
        Ok(())
    }

    async fn notify(
        &self,
        tx: &mut Tx,
        job: &JobRow,
        batch: &Batch,
        detector: &detectors::Detector,
        finding: Finding,
        (action, message, resume): (&str, Option<&str>, Option<Uuid>),
    ) -> Result<(), JobsError> {
        let mut detail = json!({
            "detector": detector.id,
            "step": finding.step,
            "action": action,
            "message": message,
            "resume_checkpoint_id": resume.map(|id| CheckpointId::from_uuid(id).to_string()),
        });
        if detector.id == "D-RH-04" && action == "pause" {
            detail["onset"] = json!(finding.onset);
        }
        guardian::notify(
            tx,
            job,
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
                detail,
            },
        )
        .await?;
        guardian::audit(self.1.as_ref(), tx, job, "safety.detection").await?;
        Ok(())
    }

    /// Rebuild from the winning reading at every step. Findings are evidence,
    /// not proof that a pause was requested or that the alert is still open.
    async fn replay_audits(
        &self,
        tx: &mut Tx,
        batch: &Batch,
        mut job: JobRow,
        detector: &detectors::Detector,
        monitors: &mut HashMap<String, Monitor>,
    ) -> Result<JobRow, JobsError> {
        let rows = sqlx::query_as::<_, (i64, f64, Uuid)>(
            "SELECT DISTINCT ON (p.step) p.step,p.value,p.attempt_id
             FROM metric_series s JOIN metric_points p ON p.series_id=s.id
             JOIN job_attempts a ON a.id=p.attempt_id AND a.attempt_no=p.attempt_no
             WHERE s.run_id=$1 AND a.job_id=$2 AND a.attempt_no <= $3 AND s.name=$4
               AND s.rank IS NULL AND s.split IN ('','train') AND COALESCE(p.declared,s.declared)
             ORDER BY p.step,p.attempt_no DESC,(s.split='train') DESC,p.ts DESC,p.batch_id DESC",
        )
        .bind(batch.run_id)
        .bind(job.id)
        .bind(batch.attempt_no)
        .bind(crate::modules::rh04::INPUT)
        .fetch_all(&mut **tx)
        .await?;
        // P37 retains committed pause events even after outbox cleanup. A
        // newly inserted reading can move the first failing pair in a streak.
        let requested = sqlx::query_as::<_, (i64, Option<i64>)>(
            "SELECT (payload #>> '{details,step}')::bigint, (payload #>> '{details,onset}')::bigint
             FROM safety_action_events
             WHERE run_id=$1 AND payload->>'code'=$2 AND payload #>> '{details,action}'='pause'",
        )
        .bind(batch.run_id)
        .bind(detector.code)
        .fetch_all(&mut **tx)
        .await?;
        let action = batch.options["detectors"][detector.id]
            .as_str()
            .unwrap_or(&batch.action);
        let mut history = History::default();
        let mut active = None;
        let mut missing = None;
        let mut pause = None;
        let mut covered = false;
        let mut streak = None;
        monitors.remove(detector.id);
        for (step, value, attempt) in rows {
            history
                .series
                .entry(crate::modules::rh04::INPUT.into())
                .or_default()
                .insert(step, value);
            let Some(finding) = (detector.test)(&history.at(step)) else {
                continue;
            };
            Self::record_finding(tx, attempt, detector, finding).await?;
            let (raised, resolved) = update_monitor(monitors, detector.id, finding, true);
            // Both steps of a committed pause must still belong to this
            // failing streak. A retry can replace either reading with a clear.
            if finding.level == Level::Clear {
                streak = None;
            } else {
                let start = *streak.get_or_insert(step);
                covered |= requested
                    .iter()
                    .any(|&(end, onset)| end == step && onset.is_some_and(|first| first >= start));
            }
            if raised {
                active = Some(finding);
                if should_pause(action, finding.level) {
                    pause.get_or_insert(finding);
                }
            }
            if resolved {
                if !covered {
                    missing = missing.or(pause);
                }
                active = None;
                pause = None;
                covered = false;
            }
        }
        if !covered {
            missing = missing.or(pause);
        }
        // The job lock and receipt make the transition and its action event atomic.
        if let Some(finding) = missing.filter(|_| job.state == "RUNNING") {
            job = guardian::stop(
                tx,
                &job,
                (batch.attempt_id, batch.epoch),
                "SAFETY",
                detector.code,
                detector.title,
                true,
            )
            .await?;
            self.notify(
                tx,
                &job,
                batch,
                detector,
                finding,
                ("pause", guardian::pause_message(&job), None),
            )
            .await?;
        }
        if let Some(finding) = active {
            let severity = if finding.level == Level::Pause {
                "critical"
            } else {
                "warning"
            };
            let matches: bool = sqlx::query_scalar(
                "SELECT EXISTS(SELECT FROM alerts WHERE org_id=$1 AND dedup_key=$2
                 AND state<>'RESOLVED' AND severity=$3 AND details->>'step'=$4)",
            )
            .bind(job.org_id)
            .bind(format!("safety:{}:{}", batch.run_id, detector.code))
            .bind(severity)
            .bind(finding.step.to_string())
            .fetch_one(&mut **tx)
            .await?;
            if !matches {
                self.notify(tx, &job, batch, detector, finding, ("warning", None, None))
                    .await?;
            }
        } else {
            self.resolve_alert(tx, &job, batch, detector).await?;
        }
        Ok(job)
    }

    async fn flag_checkpoints(
        tx: &mut Tx,
        batch: &Batch,
        onset: i64,
    ) -> Result<Option<Option<Uuid>>, JobsError> {
        let first: Option<i64> = sqlx::query_scalar(
            "INSERT INTO safety_holds (run_id, attempt_id, first_suspect_step)
             VALUES ($1, $2, $3) ON CONFLICT (run_id, attempt_id) DO UPDATE SET
               first_suspect_step = EXCLUDED.first_suspect_step
               WHERE safety_holds.first_suspect_step > EXCLUDED.first_suspect_step
             RETURNING first_suspect_step",
        )
        .bind(batch.run_id)
        .bind(batch.attempt_id)
        .bind(onset)
        .fetch_optional(&mut **tx)
        .await?;
        let Some(first) = first else { return Ok(None) };
        sqlx::query(
            "UPDATE checkpoints SET safety_status = 'SUSPECT'
             WHERE run_id = $1 AND attempt_id = $2 AND global_step >= $3 AND safety_status <> 'SUSPECT'",
        ).bind(batch.run_id).bind(batch.attempt_id).bind(first).execute(&mut **tx).await?;
        let resume = sqlx::query_scalar::<_, Uuid>(concat!(
            "SELECT c.id FROM checkpoints c WHERE c.run_id = $1 AND c.global_step < $2 AND ",
            crate::modules::checkpoints::service::resumable!(),
            " ORDER BY c.global_step DESC, c.id DESC LIMIT 1",
        ))
        .bind(batch.run_id)
        .bind(first)
        .fetch_optional(&mut **tx)
        .await?;
        Ok(Some(resume))
    }
}

#[derive(Default)]
struct Monitor {
    step: i64,
    level: i16,
    clears: i32,
    clear_after: i32,
}

fn should_pause(action: &str, level: Level) -> bool {
    action != SafetyAction::Alert.as_str()
        && (level == Level::Pause
            || (level == Level::Warn && action == SafetyAction::Pause.as_str()))
}

fn update_monitor(
    monitors: &mut HashMap<String, Monitor>,
    id: &str,
    finding: Finding,
    fresh: bool,
) -> (bool, bool) {
    let level = finding.level as i16;
    let m = monitors.entry(id.to_owned()).or_insert_with(|| Monitor {
        step: -1,
        ..Monitor::default()
    });
    // Reopen only a newly discovered escalation, then replay later clears
    // in step order. Re-reading an old window cannot re-raise a resolved alert.
    if finding.step <= m.step && !(fresh && level > m.level) {
        return (false, false);
    }
    m.step = finding.step;
    if level == 0 && m.level > 0 {
        m.clears += 1;
        if m.clears >= m.clear_after {
            m.level = 0;
            m.clears = 0;
            return (false, true);
        }
    } else {
        m.clears = 0;
        if level >= m.level {
            let raised = level > m.level;
            m.level = level;
            m.clear_after = finding.clear_after;
            return (raised && fresh, false);
        }
    }
    (false, false)
}
