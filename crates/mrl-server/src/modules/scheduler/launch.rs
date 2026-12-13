//! Launching a placed attempt: build the `LaunchAttempt` (launch chain), send it, and settle
//! launches that never took.
//!
//! The attempt (PENDING) and its ACTIVE reservation are committed first; the commands go
//! out after. [`ensure_launched`] is the one path for both the first send and recovery after
//! a crash in between: it sends only when no launch exists for the attempt's epoch, and ends
//! the attempt when its launch failed, expired, or was accepted but never reported.

use super::control::end_unstarted;
use super::pipeline::{LaunchContributor, LaunchError, LaunchPlan, Placement, Resume};
use super::reservations::ReservationRow;
use super::{Core, SchedError};
use crate::db::Db;
use crate::modules::artifacts::ArtifactStore;
use crate::modules::compute::GpuSlot;
use crate::modules::jobs::{AttemptRow, JobRow, JobTransitions};
use crate::modules::nodes::commands::{CommandRef, NewCommand};
use crate::modules::secrets::SecretResolver;
use crate::seams::{Principal, PrincipalKind, RequestContext, Seams, SecretStore};
use mrl_domain::failure::FailureClass;
use mrl_domain::ids::{
    AttemptId, CheckpointId, DatasetVersionId, JobId, ModelVersionId, NodeId, RewardVersionId,
    RunId,
};
use mrl_proto::agent::v1::command::Kind;
use mrl_proto::agent::v1::{
    Credential, LaunchAttempt, RoleLaunch, StageArtifacts, StageItem, StartAttempt,
    UpdateCredentials,
};
use mrl_proto::common::v1::AttemptRef;
use prost::Message;
use serde_json::{json, Map, Value};
use sqlx::Row;
use std::sync::Arc;
use std::time::Duration;
use uuid::Uuid;

/// What launch uses from P19: download tickets for [`LaunchPlan::inputs`] and the run's
/// granted secrets.
pub struct Transfer {
    store: Arc<ArtifactStore>,
    resolver: SecretResolver,
    secrets: SecretSource,
    seams: tokio::sync::OnceCell<Seams>,
}

enum SecretSource {
    Given(Arc<dyn SecretStore>),
    Keychain {
        service: String,
        dir: Result<std::path::PathBuf, String>,
        backend: crate::modules::keychain::KeychainBackend,
    },
}

impl Transfer {
    /// Storage from `[object_store]` and the keychain `main` opens for the server's seams.
    // ponytail: a second handle on the server's keychain (P23 has one too), because modules
    // can't reach the seams; a module hook that hands modules `AppState` would replace both.
    pub fn from_config(db: &Db, config: &crate::Config) -> Self {
        let artifacts = crate::modules::artifacts::ArtifactsModule::new(db.clone(), config);
        Self {
            store: artifacts.store(),
            resolver: artifacts.secrets(),
            secrets: SecretSource::Keychain {
                service: config.auth.keychain_service.clone(),
                dir: crate::pgbundle::data_dir(&config.pgbundle)
                    .map(|d| d.join("secrets"))
                    .map_err(|e| e.to_string()),
                backend: config.keychain.backend,
            },
            seams: tokio::sync::OnceCell::new(),
        }
    }

    /// Explicit parts (tests, other builds). `secrets` must be the store that holds the
    /// ticket signing key of the server that serves `/transfer`.
    pub fn new(
        store: Arc<ArtifactStore>,
        resolver: SecretResolver,
        secrets: Arc<dyn SecretStore>,
    ) -> Self {
        Self {
            store,
            resolver,
            secrets: SecretSource::Given(secrets),
            seams: tokio::sync::OnceCell::new(),
        }
    }

    /// The seams for tickets and secrets (built once; built-in outputs use them too).
    pub(crate) async fn seams(&self, db: &Db) -> Result<&Seams, LaunchError> {
        self.seams
            .get_or_try_init(|| async {
                let secrets: Arc<dyn SecretStore> = match &self.secrets {
                    SecretSource::Given(s) => s.clone(),
                    SecretSource::Keychain {
                        service,
                        dir,
                        backend,
                    } => {
                        let dir = dir.as_ref().map_err(|e| {
                            LaunchError::Transient(format!("The secret store can't be opened: {e}"))
                        })?;
                        Arc::new(
                            crate::modules::keychain::KeychainStore::open(service, dir, *backend)
                                .await,
                        )
                    }
                };
                // Solo checks need no identity provider; only `secrets` and `audit` are used.
                Seams::production(crate::config::Mode::Solo, "")
                    .secrets_arc(secrets)
                    .audit(crate::modules::audit::PgAuditSink::new(db.clone()))
                    .build(crate::config::Mode::Solo)
                    .map_err(|e| {
                        LaunchError::Transient(format!("The secret store can't be used: {e}"))
                    })
            })
            .await
    }

    /// Turns `plan.inputs` into staged items with download tickets and adds the run's
    /// granted secrets to `plan.credentials`. `staged` / `credited`: the agent already took
    /// them for this epoch, so nothing is issued again.
    async fn fill(
        &self,
        db: &Db,
        job: &JobRow,
        attempt: &AttemptRow,
        plan: &mut LaunchPlan,
        (staged, credited): (bool, bool),
    ) -> Result<(), LaunchError> {
        if staged {
            plan.inputs.clear();
        }
        let secrets = job.run_id.filter(|_| !credited);
        // A built-in job's secrets (INT-6), each checked against the use it names.
        let builtin = if credited || job.run_id.is_some() {
            Vec::new()
        } else {
            crate::modules::builtin::grants(db, job.id)
                .await
                .map_err(|e| LaunchError::Transient(format!("the database did not answer: {e}")))?
        };
        if plan.inputs.is_empty() && secrets.is_none() && builtin.is_empty() {
            return Ok(());
        }
        let seams = self.seams(db).await?;
        let org = crate::modules::jobs::scope::org_text(job.org_id)
            .unwrap_or_else(|| crate::modules::artifacts::LOCAL_ORG.to_owned());
        let ctx = RequestContext {
            principal: Principal {
                id: "system:scheduler".into(),
                kind: PrincipalKind::Service,
                org: Some(org.clone()),
            },
            org: Some(org.clone()),
            project: Some(mrl_domain::ids::ProjectId::from_uuid(job.project_id).to_string()),
            trace_id: attempt.id.simple().to_string(),
            request_id: Uuid::now_v7().to_string(),
        };
        for f in std::mem::take(&mut plan.inputs) {
            let t = self
                .store
                .agent_ticket(seams, &ctx, &f.key, mrl_storage::TicketMethod::Get, f.size)
                .await
                .map_err(p19)?;
            plan.stage.push(StageItem {
                name: f.name,
                url: t.url,
                sha256: f.sha256,
                size: f.size,
                local_path: f.local_path,
                expires_at: Some(prost_types::Timestamp {
                    seconds: t.expires_at.unix_timestamp(),
                    nanos: 0,
                }),
                headers: t.headers.into_iter().collect(),
            });
        }
        if let Some(run) = secrets {
            let granted = self
                .resolver
                .resolve_for_run(seams.secrets.as_ref(), &org, RunId::from_uuid(run))
                .await
                .map_err(p19)?;
            for secret in granted {
                if secret.mount != "env" {
                    return Err(LaunchError::Fail(
                        FailureClass::UserConfig,
                        "Run credentials must use an environment mount on this agent.".into(),
                    ));
                }
                plan.credentials.push(Credential {
                    name: secret.name,
                    value: secret.value.expose().as_bytes().to_vec(),
                    expires_at: None,
                });
            }
        }
        for g in builtin {
            let value = self
                .resolver
                .resolve(
                    seams.secrets.as_ref(),
                    g.storage_org.as_deref().unwrap_or(&org),
                    g.secret,
                    &g.allowed_use,
                )
                .await
                .map_err(p19)?;
            plan.credentials.push(Credential {
                name: g.name,
                value: value.expose().as_bytes().to_vec(),
                expires_at: None,
            });
        }
        let mut names = std::collections::HashSet::new();
        if plan
            .credentials
            .iter()
            .any(|credential| !names.insert(mrl_proto::credential_env(&credential.name)))
        {
            return Err(LaunchError::Fail(
                FailureClass::UserConfig,
                "Two run credentials use the same worker environment variable.".into(),
            ));
        }
        Ok(())
    }
}

/// A storage or secret failure: the server's own trouble retries, anything else is the
/// job's settings (a missing file, a secret with no value or not allowed for runs).
fn p19(e: crate::modules::artifacts::Error) -> LaunchError {
    if e.status().is_server_error() {
        LaunchError::Transient(format!("Storage or the secret store did not answer: {e}"))
    } else {
        LaunchError::Fail(
            FailureClass::UserConfig,
            format!("An input or secret of this job can't be used: {e}"),
        )
    }
}

/// GPU indices per role, as stored on the reservation: `{"trainer": [0, 1]}`.
pub fn role_gpus(p: &Placement) -> Value {
    Value::Object(
        p.roles
            .iter()
            .map(|(r, g)| {
                (
                    r.clone(),
                    json!(g.iter().map(|g| g.index).collect::<Vec<_>>()),
                )
            })
            .collect(),
    )
}

/// The attempt as the agent names it.
pub fn attempt_ref(attempt: &AttemptRow) -> AttemptRef {
    AttemptRef {
        job_id: JobId::from_uuid(attempt.job_id).to_string(),
        attempt_id: AttemptId::from_uuid(attempt.id).to_string(),
        fencing_epoch: u64::try_from(attempt.epoch).unwrap_or(0),
    }
}

/// The default launch contributor: the job spec from the run (or the job's subject) and its
/// run config, and the run config's pinned runtime for every role.
pub struct RunConfigSpec {
    db: Db,
}

impl RunConfigSpec {
    /// Reads runs and run configs from `db`.
    pub fn new(db: Db) -> Self {
        Self { db }
    }
}

/// Removes fields supplied only by trusted contributors, including for old stored configs.
pub(crate) fn strip_launch_fields(spec: &mut Map<String, Value>) {
    for key in [
        "reward",
        "target_device",
        "policy_version_base",
        "policy_version_limit",
        "parent_policy_version",
        "rollout_archive_allowed",
    ] {
        spec.remove(key);
    }
}

#[async_trait::async_trait]
impl LaunchContributor for RunConfigSpec {
    fn name(&self) -> &'static str {
        "run_config_spec"
    }

    async fn contribute(
        &self,
        job: &JobRow,
        attempt: &AttemptRow,
        _placement: &Placement,
        plan: &mut LaunchPlan,
    ) -> Result<(), LaunchError> {
        let transient =
            |e: sqlx::Error| LaunchError::Transient(format!("the database did not answer: {e}"));
        let mut spec = Map::new();
        let mut runtime = None;
        if let Some(run) = job.run_id {
            let row = sqlx::query(
                "SELECT r.algorithm_id, r.base_model_version_id, r.reward_version_id, rc.resolved,
                        rc.runtime_ref, rc.seeds, rc.dataset_version_ids, rc.launch_inputs
                 FROM runs r JOIN run_configs rc ON rc.run_id = r.id
                 WHERE r.id = $1 AND r.org_id = $2",
            )
            .bind(run)
            .bind(job.org_id)
            .fetch_optional(self.db.pool())
            .await
            .map_err(transient)?
            .ok_or_else(|| {
                LaunchError::Fail(
                    FailureClass::HarnessError,
                    "The run's settings are missing.".into(),
                )
            })?;
            let get = |c: &str| -> Result<Value, LaunchError> {
                row.try_get::<Value, _>(c).map_err(transient)
            };
            if let Value::Object(m) = get("resolved")? {
                spec = m;
                strip_launch_fields(&mut spec);
            }
            plan.inputs.extend(
                row.try_get::<sqlx::types::Json<Vec<super::pipeline::InputFile>>, _>(
                    "launch_inputs",
                )
                .map_err(transient)?
                .0,
            );
            let mv: Uuid = row.try_get("base_model_version_id").map_err(transient)?;
            let rwd: Option<Uuid> = row.try_get("reward_version_id").map_err(transient)?;
            let dsv: Vec<Uuid> = row.try_get("dataset_version_ids").map_err(transient)?;
            runtime = row
                .try_get::<Option<String>, _>("runtime_ref")
                .map_err(transient)?;
            spec.insert("run_id".into(), json!(RunId::from_uuid(run).to_string()));
            spec.insert(
                "algorithm".into(),
                json!(row
                    .try_get::<String, _>("algorithm_id")
                    .map_err(transient)?),
            );
            spec.insert(
                "base_model_version_id".into(),
                json!(ModelVersionId::from_uuid(mv).to_string()),
            );
            spec.insert(
                "dataset_version_ids".into(),
                json!(dsv
                    .into_iter()
                    .map(|d| DatasetVersionId::from_uuid(d).to_string())
                    .collect::<Vec<_>>()),
            );
            spec.insert(
                "reward_version_id".into(),
                json!(rwd.map(|r| RewardVersionId::from_uuid(r).to_string())),
            );
            spec.insert("seeds".into(), get("seeds")?);
            if job.kind == "TRAIN" {
                let policy: Option<(i64, Option<i64>, Option<i64>)> = sqlx::query_as(
                    "SELECT base, parent, reserved_through FROM rollout_attempt_policy WHERE attempt_id=$1",
                )
                .bind(attempt.id)
                .fetch_optional(self.db.pool())
                .await
                .map_err(transient)?;
                if let Some((base, parent, last)) = policy {
                    spec.insert("policy_version_base".into(), json!(base));
                    if let Some(last) = last {
                        spec.insert("policy_version_limit".into(), json!(last));
                    }
                    spec.insert("parent_policy_version".into(), json!(parent));
                }
            }
        } else {
            // A job without a run may carry its spec in `subject_ref.launch_spec` (P28's
            // dry-run probe: model and dataset ids), so every later contributor sees it,
            // whatever its order. The keys set below always win.
            if let Some(Value::Object(launch)) =
                job.subject_ref.as_ref().and_then(|s| s.get("launch_spec"))
            {
                spec.extend(launch.clone());
            }
            spec.insert(
                "subject".into(),
                job.subject_ref.clone().unwrap_or(Value::Null),
            );
        }
        spec.insert("job_id".into(), json!(JobId::from_uuid(job.id).to_string()));
        // The agent's sandbox profile. Never taken from the user's config: a built-in job's
        // contributor later sets its job kind's profile (INT-6).
        spec.insert("sandbox".into(), json!("worker"));
        spec.insert("job_kind".into(), json!(job.kind));
        spec.insert(
            "resume_from_checkpoint_id".into(),
            json!(attempt
                .resume_from_checkpoint_id
                .map(|c| CheckpointId::from_uuid(c).to_string())),
        );
        plan.launch.job_spec_json = Value::Object(spec).to_string();
        if let Some(rt) = runtime {
            for r in &mut plan.launch.roles {
                if r.runtime_ref.is_empty() {
                    r.runtime_ref = rt.clone();
                }
            }
        }
        Ok(())
    }
}

/// The reservation's placement back as a [`Placement`] (roles in stored order).
async fn placement_of(db: &Db, res: &ReservationRow) -> Result<Placement, SchedError> {
    let rows = sqlx::query(
        "SELECT g.id, g.index_on_node, g.vendor, g.model, g.arch, g.vram_total_bytes, g.nvlink_peers
         FROM reservation_devices d JOIN gpu_devices g ON g.id = d.gpu_device_id
         WHERE d.reservation_id = $1",
    )
    .bind(res.id)
    .fetch_all(db.pool())
    .await?;
    let mut slots = Vec::with_capacity(rows.len());
    for r in rows {
        let peers: Vec<i32> = r.try_get("nvlink_peers")?;
        slots.push(GpuSlot {
            id: r.try_get("id")?,
            index: u32::try_from(r.try_get::<i32, _>("index_on_node")?).unwrap_or(0),
            vendor: r.try_get("vendor")?,
            model: r.try_get("model")?,
            arch: r.try_get("arch")?,
            vram_bytes: u64::try_from(r.try_get::<i64, _>("vram_total_bytes")?).unwrap_or(0),
            nvlink_peers: peers
                .into_iter()
                .filter_map(|p| u32::try_from(p).ok())
                .collect(),
            free: false,
        });
    }
    let roles = match &res.placement {
        Value::Object(m) => m
            .iter()
            .map(|(role, idx)| {
                let idx: Vec<u32> = serde_json::from_value(idx.clone()).unwrap_or_default();
                let gpus = slots
                    .iter()
                    .filter(|g| idx.contains(&g.index))
                    .cloned()
                    .collect();
                (role.clone(), gpus)
            })
            .collect(),
        _ => Vec::new(),
    };
    Ok(Placement {
        node_id: res.node_id,
        roles,
        cpu_millis: u64::try_from(res.cpu_millis).unwrap_or(0),
        mem_bytes: u64::try_from(res.mem_bytes).unwrap_or(0),
    })
}

/// Builds the launch for `attempt` on `res` through the launch chain.
pub(crate) async fn plan(
    core: &Core,
    job: &JobRow,
    attempt: &AttemptRow,
    res: &ReservationRow,
    lease: Duration,
) -> Result<Result<LaunchPlan, LaunchError>, SchedError> {
    let placement = placement_of(&core.db, res).await?;
    let mut all: Vec<u32> = placement.gpu_indices();
    all.dedup();
    // Older agents use allocation.gpu_indices when a role has no list. Every GPU
    // role already has its explicit indices; leave the fallback empty for CPU roles.
    if placement.roles.iter().any(|(_, gpus)| gpus.is_empty()) {
        all.clear();
    }
    let primary = placement
        .roles
        .iter()
        .position(|(r, _)| r == "trainer")
        .unwrap_or(0);
    let mut plan = LaunchPlan {
        launch: LaunchAttempt {
            attempt: Some(attempt_ref(attempt)),
            roles: placement
                .roles
                .iter()
                .enumerate()
                .map(|(i, (role, gpus))| RoleLaunch {
                    role_id: role.clone(),
                    kind: role.clone(),
                    primary: i == primary,
                    count: 1,
                    gpu_indices: gpus.iter().map(|g| g.index).collect(),
                    runtime_ref: String::new(),
                })
                .collect(),
            allocation: Some(mrl_proto::worker::v1::Allocation {
                gpu_indices: all,
                world_size: 1,
                node_rank: 0,
                role_endpoints: Default::default(),
            }),
            lease_duration_s: u32::try_from(lease.as_secs()).unwrap_or(u32::MAX).max(1),
            ..LaunchAttempt::default()
        },
        ..LaunchPlan::default()
    };
    let link: Option<(String, String)> =
        sqlx::query_as("SELECT endpoint, peer_ip FROM rollout_attempt_links WHERE attempt_id=$1")
            .bind(attempt.id)
            .fetch_optional(core.db.pool())
            .await?;
    if let Some((endpoint, peer_ip)) = link {
        plan.launch.barrier = true;
        if let Some(allocation) = &mut plan.launch.allocation {
            allocation.role_endpoints.insert("rollout".into(), endpoint);
            allocation
                .role_endpoints
                .insert("rollout_peer_ip".into(), peer_ip);
        }
    }
    for c in &core.pipeline.launch {
        if let Err(e) = c.contribute(job, attempt, &placement, &mut plan).await {
            tracing::info!(contributor = c.name(), error = %e, "a launch could not be built");
            return Ok(Err(e));
        }
    }
    if plan.launch.engine_name.is_empty()
        || plan.launch.roles.is_empty()
        || plan.launch.roles.iter().any(|r| r.runtime_ref.is_empty())
    {
        return Ok(Err(LaunchError::Fail(
            FailureClass::DependencyEnv,
            "No training engine or environment is chosen for this job yet, so it can't start. Submit it again once its method has an installed engine.".into(),
        )));
    }
    if let Some(run) = job.run_id.filter(|_| {
        (plan.launch.barrier && plan.launch.engine_name != "trl-distributed")
            || plan
                .launch
                .roles
                .iter()
                .any(|r| matches!(r.kind.as_str(), "rollout" | "rollout_server"))
    }) {
        let allowed: bool = sqlx::query_scalar("SELECT rollout_archive_allowed($1, $2)")
            .bind(job.org_id)
            .bind(run)
            .fetch_one(core.db.pool())
            .await?;
        let Ok(mut spec) = serde_json::from_str::<Map<String, Value>>(&plan.launch.job_spec_json)
        else {
            return Ok(Err(LaunchError::Fail(
                FailureClass::UserConfig,
                "The rollout launch settings could not be read.".into(),
            )));
        };
        spec.insert("rollout_archive_allowed".into(), Value::Bool(allowed));
        plan.launch.job_spec_json = Value::Object(spec).to_string();
    }
    // The rollout companion only serves the model. It never needs run credentials.
    let needs_credentials = plan
        .launch
        .roles
        .iter()
        .any(|role| !matches!(role.kind.as_str(), "rollout" | "rollout_server"));
    let done = (
        latest_command(&core.db, "StageArtifacts", attempt, res.node_id)
            .await?
            .is_some(),
        !needs_credentials
            || latest_command(&core.db, "UpdateCredentials", attempt, res.node_id)
                .await?
                .is_some(),
    );
    if let Err(e) = core
        .transfer
        .fill(&core.db, job, attempt, &mut plan, done)
        .await
    {
        tracing::info!(error = %e, "the launch inputs could not be prepared");
        return Ok(Err(e));
    }
    Ok(Ok(plan))
}

// A placement can outlive an upgrade, or a safety decision can change while the
// plan is being built. Keep the exact pin locked through command publication.
async fn lock_launch(
    core: &Core,
    job: &JobRow,
    attempt: &AttemptRow,
) -> Result<Option<(crate::Tx, JobRow, AttemptRow)>, SchedError> {
    let mut tx = core.db.begin().await?;
    // Attempt before job, the order `end_unstarted` locks them in.
    let Some(a) = JobTransitions::lock_attempt(&mut tx, attempt.org_id, attempt.id).await? else {
        return Ok(None);
    };
    let Some(j) = JobTransitions::lock(&mut tx, job.org_id, job.id).await? else {
        return Ok(None);
    };
    if j.state != "PREPARING"
        || j.current_attempt_id != Some(a.id)
        || j.epoch != a.epoch
        || a.state != "PENDING"
        || a.epoch != attempt.epoch
        || a.resume_from_checkpoint_id != attempt.resume_from_checkpoint_id
    {
        return Ok(None);
    }
    // A disabled recovery must release its reservation even if proof never arrives.
    for member in &core.pipeline.launch {
        if let Some(why) = member
            .before_launch(&mut tx, &j, &a, Resume::Ready(a.resume_from_checkpoint_id))
            .await?
        {
            super::control::end_pending_locked(
                core,
                tx,
                a,
                FailureClass::SafetyHalt,
                why.into(),
                None,
            )
            .await?;
            return Ok(None);
        }
    }
    let (class, why) = match pin_status(&mut tx, &j, &a).await? {
        Pin::Ready => return Ok(Some((tx, j, a))),
        Pin::Pending => return Ok(None),
        Pin::Suspect => (FailureClass::SafetyHalt,
            "This checkpoint was saved after training became unstable. Choose an earlier checkpoint."),
        Pin::Invalid => (FailureClass::InfraTransient,
            "The checkpoint this attempt resumes from is no longer available."),
    };
    super::control::end_pending_locked(core, tx, a, class, why.into(), None).await?;
    Ok(None)
}

enum Pin {
    Ready,
    Pending,
    Suspect,
    Invalid,
}

// Publication and delivery must prove the exact same pin. Never substitute
// another checkpoint into a command whose inputs have already been prepared.
async fn pin_status(tx: &mut crate::Tx, j: &JobRow, a: &AttemptRow) -> Result<Pin, sqlx::Error> {
    let Some(pin) = a.resume_from_checkpoint_id else {
        return Ok(Pin::Ready);
    };
    let status: Option<(bool, bool, bool)> = sqlx::query_as(concat!(
        "SELECT c.safety_status='SUSPECT', ",
        crate::modules::checkpoints::service::unchecked!(),
        ", ",
        crate::modules::checkpoints::service::resumable!(),
        " FROM checkpoints c JOIN runs r ON c.run_id=r.id OR c.id=r.parent_checkpoint_id
              WHERE r.id=$1 AND r.org_id=$2 AND c.org_id=r.org_id AND c.id=$3 FOR SHARE OF c",
    ))
    .bind(j.run_id)
    .bind(j.org_id)
    .bind(pin)
    .fetch_optional(&mut **tx)
    .await?;
    Ok(match status {
        Some((true, _, _)) => Pin::Suspect,
        Some((_, true, _)) => Pin::Pending,
        Some((_, _, true)) => Pin::Ready,
        _ => Pin::Invalid,
    })
}

// Lock job, attempt and proof before the gateway locks the node and claims
// the command. Standalone commands without a scheduler row have no pin.
pub(crate) async fn can_dispatch(
    tx: &mut crate::Tx,
    attempt: Uuid,
    epoch: i64,
) -> Result<bool, sqlx::Error> {
    use crate::modules::jobs::transitions::{attempt_cols, job_cols};
    let Some(j) = sqlx::query_as::<_, JobRow>(concat!(
        "SELECT ",
        job_cols!(),
        " FROM jobs WHERE id=(SELECT job_id FROM job_attempts WHERE id=$1) FOR SHARE",
    ))
    .bind(attempt)
    .fetch_optional(&mut **tx)
    .await?
    else {
        return Ok(true);
    };
    let a = sqlx::query_as::<_, AttemptRow>(concat!(
        "SELECT ",
        attempt_cols!(),
        " FROM job_attempts WHERE id=$1 AND org_id=$2 FOR SHARE",
    ))
    .bind(attempt)
    .bind(j.org_id)
    .fetch_one(&mut **tx)
    .await?;
    if j.current_attempt_id != Some(a.id)
        || j.epoch != epoch
        || a.epoch != epoch
        || !matches!(a.state.as_str(), "PENDING" | "LAUNCHING" | "RUNNING")
        || !matches!(j.state.as_str(), "PREPARING" | "RUNNING")
    {
        return Ok(false);
    }
    Ok(crate::modules::guardian::recovery_hold(
        tx,
        &j,
        &a,
        Resume::Ready(a.resume_from_checkpoint_id),
    )
    .await?
    .is_none()
        && matches!(pin_status(tx, &j, &a).await?, Pin::Ready))
}

/// Writes `cmd` in one transaction with the check that `attempt` is still its job's current
/// PENDING attempt at this epoch (INT-2), so no command reaches a machine for an attempt that
/// ended or was replaced meanwhile. `audit` is recorded with a newly written command, in the same
/// transaction. `None`: not current any more, nothing written.
async fn send_current(
    core: &Core,
    node: NodeId,
    job: &JobRow,
    attempt: &AttemptRow,
    cmd: NewCommand,
    audit: Option<&'static str>,
) -> Result<Option<CommandRef>, SchedError> {
    let Some((mut tx, j, a)) = lock_launch(core, job, attempt).await? else {
        return Ok(None);
    };
    let sent = core.sender.send_in(&mut tx, node, cmd).await?;
    if sent.new {
        if let Some(action) = audit {
            let target = AttemptId::from_uuid(a.id).to_string();
            core.audit(&mut tx, j.org_id, Some(j.project_id), action, target)
                .await?;
        }
    }
    super::failpoint("launch.before_commit", j.org_id)?;
    tx.commit().await?;
    Ok(Some(sent))
}

/// Sends a prerequisite and waits for its saved result before moving to the next command.
async fn prerequisite(
    core: &Core,
    node: NodeId,
    job: &JobRow,
    attempt: &AttemptRow,
    kind: &str,
    command: NewCommand,
    audit: Option<&'static str>,
) -> Result<bool, SchedError> {
    match latest_command(&core.db, kind, attempt, node.as_uuid()).await? {
        None => {
            send_current(core, node, job, attempt, command, audit).await?;
            Ok(false)
        }
        Some(row) if row.in_flight() && !row.past_deadline => Ok(false),
        Some(row) if row.accepted() => Ok(true),
        Some(row) => {
            end_unstarted(core, attempt, row.failure_class(), row.failure_message()).await?;
            Ok(false)
        }
    }
}

async fn send(
    core: &Core,
    node: Uuid,
    job: &JobRow,
    attempt: &AttemptRow,
    plan: LaunchPlan,
) -> Result<(), SchedError> {
    let node = NodeId::from_uuid(node);
    let id = AttemptId::from_uuid(attempt.id);
    let epoch = u64::try_from(attempt.epoch).unwrap_or(0);
    let deadline = Duration::from_secs(core.cfg.launch_deadline_seconds);
    let expiry = latest_command(&core.db, "StageArtifacts", attempt, node.as_uuid())
        .await?
        .and_then(|row| row.staging_expiry())
        .or_else(|| earliest_ticket_expiry(&plan.stage));
    if expiry.is_some_and(|at| at <= time::OffsetDateTime::now_utc()) {
        return end_unstarted(
            core,
            attempt,
            FailureClass::InfraTransient,
            "The input links expired before the machine could start. A retry gets fresh links."
                .into(),
        )
        .await;
    }
    let command = |kind| {
        NewCommand::new(kind)
            .attempt(id, epoch)
            .deadline(deadline)
            .not_after(expiry)
    };
    let r = plan.launch.attempt.clone();
    if !plan.stage.is_empty() {
        let k = Kind::StageArtifacts(StageArtifacts {
            attempt: r.clone(),
            items: plan.stage,
        });
        if !prerequisite(core, node, job, attempt, "StageArtifacts", command(k), None).await? {
            return Ok(());
        }
    }
    if !plan.credentials.is_empty() {
        let k = Kind::UpdateCredentials(UpdateCredentials {
            attempt: r,
            credentials: plan.credentials,
        });
        let sent = prerequisite(
            core,
            node,
            job,
            attempt,
            "UpdateCredentials",
            command(k),
            Some("scheduler.credentials_sent"),
        )
        .await?;
        if !sent {
            return Ok(());
        }
    }
    let k = Kind::LaunchAttempt(plan.launch);
    send_current(core, node, job, attempt, command(k).superseding(), None).await?;
    Ok(())
}

/// The earliest link expiry among `items` (a second early). Items without an expiry don't
/// count: the agent refuses them at launch with its own plain reason.
fn earliest_ticket_expiry(items: &[StageItem]) -> Option<time::OffsetDateTime> {
    items
        .iter()
        .filter_map(|item| {
            let at = item.expires_at.as_ref()?;
            time::OffsetDateTime::from_unix_timestamp(at.seconds).ok()
        })
        .map(|at| at - time::Duration::SECOND)
        .min()
}

#[derive(sqlx::FromRow)]
pub(crate) struct CommandStatus {
    pub state: String,
    pub age: f64,
    pub sent: bool,
    pub past_deadline: bool,
    not_after: Option<time::OffsetDateTime>,
    result: Option<Value>,
    payload: Vec<u8>,
}

impl CommandStatus {
    pub fn in_flight(&self) -> bool {
        matches!(self.state.as_str(), "PENDING" | "SENT" | "RECEIVED")
    }

    pub fn accepted(&self) -> bool {
        self.state == "COMPLETED"
            && self.result.as_ref().and_then(|r| r["accepted"].as_bool()) == Some(true)
    }

    pub fn failure_class(&self) -> FailureClass {
        self.result
            .as_ref()
            .and_then(|r| r["failure"]["class"].as_str())
            .and_then(|c| c.strip_prefix("FAILURE_CLASS_").unwrap_or(c).parse().ok())
            .unwrap_or(FailureClass::InfraTransient)
    }

    pub fn failure_message(&self) -> String {
        self.result
            .as_ref()
            .and_then(|r| r["failure"]["message"].as_str())
            .map(super::control::clean)
            .unwrap_or_else(|| {
                format!(
                    "The machine did not take the command ({}).",
                    self.state.to_lowercase()
                )
            })
    }

    fn staging_expiry(&self) -> Option<time::OffsetDateTime> {
        self.not_after.or_else(|| {
            // Older staged commands carry their expiry only in the command payload.
            match mrl_proto::agent::v1::Command::decode(self.payload.as_slice())
                .ok()?
                .kind?
            {
                Kind::StageArtifacts(stage) => earliest_ticket_expiry(&stage.items),
                _ => None,
            }
        })
    }

    pub fn is_pause_request(&self, request_id: &str) -> bool {
        matches!(
            mrl_proto::agent::v1::Command::decode(self.payload.as_slice()).map(|c| c.kind),
            Ok(Some(Kind::PauseAttempt(cmd))) if cmd.request_id == request_id
        )
    }
}

/// The newest command of this kind for the attempt's epoch on one node.
pub(crate) async fn latest_command(
    db: &Db,
    kind: &str,
    attempt: &AttemptRow,
    node: Uuid,
) -> Result<Option<CommandStatus>, SchedError> {
    Ok(sqlx::query_as(
        "SELECT state, result, extract(epoch from now() - updated_at)::float8 AS age,
                sent_at IS NOT NULL AS sent, deadline_at <= now() AS past_deadline, not_after,
                CASE WHEN kind IN ('PauseAttempt','StageArtifacts') THEN payload ELSE ''::bytea END AS payload
         FROM agent_commands
         WHERE kind = $1 AND attempt_id = $2 AND epoch = $3 AND node_id = $4
         ORDER BY seq DESC LIMIT 1",
    )
    .bind(kind)
    .bind(attempt.id)
    .bind(attempt.epoch)
    .bind(node)
    .fetch_optional(db.pool())
    .await?)
}

/// Sends the launch of `job`'s PENDING current attempt if none exists yet, or ends the
/// attempt when its launch can't succeed any more. `leader_for`: how long this replica has
/// led (an accepted launch is given up only after a full lease of leadership).
pub(crate) async fn ensure_launched(
    core: &Core,
    job: &JobRow,
    attempt: &AttemptRow,
    leader_for: Duration,
) -> Result<(), SchedError> {
    // Check before the in-flight command shortcuts too. A saved launch or
    // barrier release can outlive the proof or recovery policy it was built with.
    if attempt.resume_from_checkpoint_id.is_some() || attempt.attempt_no > 1 {
        let Some((tx, _, _)) = lock_launch(core, job, attempt).await? else {
            return Ok(());
        };
        tx.rollback().await?;
    }
    let mut tx = core.db.begin().await?;
    let holds: Vec<_> = super::reservations::live_for_job(&mut tx, job.id)
        .await?
        .into_iter()
        .filter(|r| r.attempt_id == Some(attempt.id))
        .collect();
    tx.rollback().await?;
    if holds.is_empty() {
        let why = "The machine held for this attempt is no longer held.";
        return end_unstarted(core, attempt, FailureClass::InfraTransient, why.into()).await;
    }
    let group: Option<(Uuid, Uuid)> =
        sqlx::query_as("SELECT trainer, rollout FROM rollout_attempt_links WHERE attempt_id=$1")
            .bind(attempt.id)
            .fetch_optional(core.db.pool())
            .await?;
    if let Some((trainer, rollout)) = group {
        if ![trainer, rollout].iter().all(|id| {
            holds
                .iter()
                .any(|r| r.node_id == *id && r.state == "ACTIVE")
        }) {
            let why = "A machine held for the rollout is no longer available.";
            return end_unstarted(core, attempt, FailureClass::NodeLost, why.into()).await;
        }
    }
    let gang = crate::modules::gang::requested(&job.resource_request);
    if gang {
        let valid: bool = sqlx::query_scalar(
            "SELECT EXISTS(SELECT FROM trainer_gangs g WHERE g.attempt_id=$1 AND g.deadline>now()
               AND jsonb_array_length(g.members)=$2
               AND (SELECT count(DISTINCT p.node_id) FROM attempt_placements p
                    WHERE p.attempt_id=g.attempt_id AND p.node_id=ANY($3) AND p.role='trainer')=$2)",
        )
        .bind(attempt.id)
        .bind(holds.len() as i32)
        .bind(holds.iter().filter(|h| h.state == "ACTIVE" && h.epoch == attempt.epoch)
            .map(|h| h.node_id).collect::<Vec<_>>())
        .fetch_one(core.db.pool()).await?;
        if !valid {
            let why = "A trainer lost its reservation or the group did not start in time.";
            return end_unstarted(core, attempt, FailureClass::InfraTransient, why.into()).await;
        }
    }
    for res in &holds {
        ensure_node_launched(core, job, attempt, res, leader_for).await?;
    }
    if gang {
        let Some((mut tx, _, a)) = lock_launch(core, job, attempt).await? else {
            return Ok(());
        };
        let audit = crate::modules::audit::PgAuditSink::new(core.db.clone());
        if let crate::modules::gang::Barrier::Failed(why) =
            crate::modules::gang::barrier(&mut tx, &core.sender, &audit, &a).await?
        {
            return super::control::end_pending_locked(
                core,
                tx,
                a,
                FailureClass::InfraTransient,
                why.into(),
                None,
            )
            .await;
        }
        tx.commit().await?;
    } else if let Some((trainer, rollout)) = group {
        start_group(core, job, attempt, [rollout, trainer]).await?;
    }
    Ok(())
}

async fn start_group(
    core: &Core,
    job: &JobRow,
    attempt: &AttemptRow,
    nodes: [Uuid; 2],
) -> Result<(), SchedError> {
    for node in nodes {
        if let Some(status) = latest_command(&core.db, "StartAttempt", attempt, node).await? {
            if !status.accepted() && (!status.in_flight() || status.past_deadline) {
                return end_unstarted(
                    core,
                    attempt,
                    status.failure_class(),
                    status.failure_message(),
                )
                .await;
            }
            if !status.accepted() {
                return Ok(());
            }
        } else {
            break;
        }
    }
    let Some((mut tx, _, a)) = lock_launch(core, job, attempt).await? else {
        return Ok(());
    };
    let count: i64 = sqlx::query_scalar(
        "SELECT count(*) FROM scheduler_attempt_reports
         WHERE attempt_id=$1 AND node_id=ANY($2) AND prepared",
    )
    .bind(a.id)
    .bind(&nodes[..])
    .fetch_one(&mut *tx)
    .await?;
    if count != 2 {
        return Ok(());
    }
    for node in nodes {
        let accepted: Option<bool> = sqlx::query_scalar(
            "SELECT COALESCE(state='COMPLETED' AND result->>'accepted'='true',false)
             FROM agent_commands WHERE attempt_id=$1 AND epoch=$2 AND node_id=$3 AND kind='StartAttempt'
             ORDER BY seq DESC LIMIT 1",
        )
        .bind(a.id)
        .bind(a.epoch)
        .bind(node)
        .fetch_optional(&mut *tx)
        .await?;
        if accepted == Some(false) {
            break;
        }
        if accepted.is_none() {
            let cmd = NewCommand::new(Kind::StartAttempt(StartAttempt {
                attempt: Some(attempt_ref(&a)),
            }))
            .attempt(
                AttemptId::from_uuid(a.id),
                u64::try_from(a.epoch).unwrap_or(0),
            )
            .deadline(Duration::from_secs(core.cfg.launch_deadline_seconds));
            core.sender
                .send_in(&mut tx, NodeId::from_uuid(node), cmd)
                .await?;
            break;
        }
    }
    tx.commit().await?;
    Ok(())
}

async fn ensure_node_launched(
    core: &Core,
    job: &JobRow,
    attempt: &AttemptRow,
    res: &ReservationRow,
    leader_for: Duration,
) -> Result<(), SchedError> {
    let pool = super::pool_info(&core.db, res.pool_id).await?;
    let lease = pool.map_or(Duration::from_secs(90), |p| p.lease_ttl);
    match latest_command(&core.db, "LaunchAttempt", attempt, res.node_id).await? {
        None => {
            // A prerequisite sent earlier for this epoch: wait for its result (or end the
            // attempt when it failed), so tickets and secrets go out once.
            for kind in ["StageArtifacts", "UpdateCredentials"] {
                match latest_command(&core.db, kind, attempt, res.node_id).await? {
                    Some(row) if row.in_flight() && !row.past_deadline => return Ok(()),
                    Some(row) if !row.accepted() => {
                        let (class, why) = (row.failure_class(), row.failure_message());
                        return end_unstarted(core, attempt, class, why).await;
                    }
                    _ => {}
                }
            }
            launch_new(core, job, attempt, res, lease).await
        }
        Some(row) if row.in_flight() && !row.past_deadline => Ok(()),
        // The persisted group deadline bounds preparation across scheduler restarts.
        Some(row) if row.accepted() && crate::modules::gang::requested(&job.resource_request) => {
            Ok(())
        }
        Some(row) if row.accepted() => {
            let wait = lease + Duration::from_secs(core.cfg.lease_grace_seconds);
            if row.age > wait.as_secs_f64() && leader_for > wait {
                let why = "The machine took the launch but never reported the attempt starting.";
                end_unstarted(core, attempt, FailureClass::NodeLost, why.into()).await
            } else {
                Ok(())
            }
        }
        Some(row) => end_unstarted(core, attempt, row.failure_class(), row.failure_message()).await,
    }
}

/// Plans and sends the launch of a PENDING attempt that has none yet.
async fn launch_new(
    core: &Core,
    job: &JobRow,
    attempt: &AttemptRow,
    res: &ReservationRow,
    lease: Duration,
) -> Result<(), SchedError> {
    match plan(core, job, attempt, res, lease).await? {
        Ok(p) => {
            let Some((current_job, current_attempt)) = current(core, job.org_id, job.id).await?
            else {
                return Ok(());
            };
            if current_job.state != "PREPARING"
                || current_attempt.id != attempt.id
                || current_attempt.state != "PENDING"
            {
                return Ok(());
            }
            if let Err(e) = send(core, res.node_id, job, attempt, p).await {
                // A refused command (machine draining or removed) can't be sent again.
                if matches!(
                    e,
                    SchedError::Nodes(crate::modules::nodes::NodesError::CommandRefused(_))
                ) {
                    let why = format!("The machine did not take the launch: {e}");
                    return end_unstarted(core, attempt, FailureClass::InfraTransient, why).await;
                }
                return Err(e);
            }
            Ok(())
        }
        Err(LaunchError::Transient(why)) => {
            end_unstarted(core, attempt, FailureClass::InfraTransient, why).await
        }
        Err(LaunchError::Fail(class, why)) => end_unstarted(core, attempt, class, why).await,
    }
}

/// Reads the job and its current attempt (no lock), for passes that act outside a write tx.
pub(crate) async fn current(
    core: &Core,
    org: Uuid,
    job: Uuid,
) -> Result<Option<(JobRow, AttemptRow)>, SchedError> {
    let mut tx = core.db.begin().await?;
    let Some(row) = JobTransitions::lock(&mut tx, org, job).await? else {
        return Ok(None);
    };
    let Some(a) = row.current_attempt_id else {
        return Ok(None);
    };
    let attempt = JobTransitions::lock_attempt(&mut tx, org, a).await?;
    tx.rollback().await?;
    Ok(attempt.map(|a| (row, a)))
}
