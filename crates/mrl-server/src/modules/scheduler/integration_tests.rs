//! P21 end-to-end tests: a real server (gateway + scheduler) on a test database and in-process
//! agents with fake GPUs whose attempts are scripted (no Python), over the real protocol.
//! Compiled by mrl-testkit under its P21 marker; they need PostgreSQL (`just test-integration`).

use crate::agent::gateway::{fast_config, server_config, TestAgent};
use crate::pg::TestDb;
use crate::seams::InMemorySecretStore;
use crate::server::{TestResponse, TestServer, TEST_SECRET};
use axum::body::Body;
use axum::http::Method;
use mrl_agent::session::{CommandHandler, Link};
use mrl_domain::ids::{AttemptId, JobId, PoolId};
use mrl_domain::resources::ReservationOwner;
use mrl_domain::state::{JobEvent, Owner};
use mrl_proto::agent::v1::agent_message::Body as Msg;
use mrl_proto::agent::v1::command::Kind;
use mrl_proto::agent::v1::{AttemptPhase, AttemptStatus, Command, ReconcileReport};
use mrl_proto::common::v1::{AttemptRef, Failure, FailureClass};
use mrl_proto::worker::v1::ExitKind;
use mrl_server::config::Mode;
use mrl_server::db::Db;
use mrl_server::modules::artifacts::{ArtifactStore, ArtifactsModule};
use mrl_server::modules::compute::LocalAgentPool;
use mrl_server::modules::jobs::{
    Chains, CompletionVerifier, JobChange, JobRow, JobTransitions, NewJob, Verification,
};
use mrl_server::modules::nodes::lanes::LaneRouter;
use mrl_server::modules::nodes::{Gateway, NodesModule};
use mrl_server::modules::scheduler::admission::{MaxQueuedPerProject, PoolFlags, PoolMembership};
use mrl_server::modules::scheduler::launch::{RunConfigSpec, Transfer};
use mrl_server::modules::scheduler::pipeline::{
    Demand, LaunchContributor, LaunchError, LaunchPlan, PauseSupport, Pipeline, Placement,
};
use mrl_server::modules::scheduler::placement::SingleNodePacking;
use mrl_server::modules::scheduler::{
    invariants, ReservationRequest, Reserved, SchedError, Scheduler, SchedulerConfig,
    SchedulerModule,
};
use mrl_server::seams::{SecretStore, LAUNCH_SECRET_HEADER};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::str::FromStr;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use uuid::Uuid;

const WAIT: Duration = Duration::from_secs(60);
const RUNTIME: &str = "uv:sha256:0000000000000000000000000000000000000000000000000000000000000000";

/// Names the fake engine and its runtime, so launches can be built.
struct FakeEngine;

#[async_trait::async_trait]
impl LaunchContributor for FakeEngine {
    fn name(&self) -> &'static str {
        "fake_engine"
    }
    async fn contribute(
        &self,
        job: &JobRow,
        _attempt: &mrl_server::modules::jobs::AttemptRow,
        _placement: &Placement,
        plan: &mut LaunchPlan,
    ) -> Result<(), LaunchError> {
        if job.resource_request["stage_without_expiry"] == true {
            plan.stage.push(mrl_proto::agent::v1::StageItem {
                name: "fixture".into(),
                ..Default::default()
            });
        }
        if job.resource_request["stage_fixture"] == true {
            plan.stage.push(mrl_proto::agent::v1::StageItem {
                name: "fixture".into(),
                expires_at: Some(prost_types::Timestamp {
                    seconds: time::OffsetDateTime::now_utc().unix_timestamp() + 600,
                    nanos: 0,
                }),
                ..Default::default()
            });
        }
        plan.launch.engine_name = "fake".into();
        let runtime = if let Some(runtime) = job.resource_request["runtime_fixture"].as_str() {
            plan.launch.job_spec_json = json!({
                "run_id": "run_t", "job_kind": "TRAIN", "algorithm": "x-fake.steps",
                "common": {"seed": 7}, "engine": {"steps": 300, "step_seconds": 0.2},
                "switch": {}, "base_model_sha256": "0".repeat(64)
            })
            .to_string();
            runtime
        } else {
            RUNTIME
        };
        for r in &mut plan.launch.roles {
            r.runtime_ref = runtime.into();
        }
        Ok(())
    }
}

struct CanPause(bool);

#[async_trait::async_trait]
impl PauseSupport for CanPause {
    fn name(&self) -> &'static str {
        "test_pause"
    }
    async fn can_pause(&self, _job: &JobRow) -> Result<Option<bool>, SchedError> {
        Ok(Some(self.0))
    }
}

#[async_trait::async_trait]
impl mrl_server::modules::jobs::JobValidator for FakeEngine {
    fn name(&self) -> &'static str {
        "fake_engine"
    }

    async fn validate(
        &self,
        _: &mrl_server::modules::jobs::JobSpec,
    ) -> Result<mrl_server::modules::jobs::Verdict, mrl_server::seams::SeamError> {
        Ok(mrl_server::modules::jobs::Verdict::Accept)
    }
}

struct VerifyAll;

#[async_trait::async_trait]
impl CompletionVerifier for VerifyAll {
    fn name(&self) -> &'static str {
        "verify_all"
    }
    async fn verify(&self, _job: &JobRow) -> Result<Verification, mrl_server::seams::SeamError> {
        Ok(Verification::Verified)
    }
}

fn sched_config() -> SchedulerConfig {
    SchedulerConfig {
        tick_seconds: 1,
        lease_grace_seconds: 1,
        outage_threshold_seconds: 5,
        launch_deadline_seconds: 60,
        max_jobs_per_tick: 1,
        ..SchedulerConfig::default()
    }
}

fn pipeline(db: &Db, pause: bool) -> Pipeline {
    Pipeline::new(
        vec![
            Arc::new(PoolMembership),
            Arc::new(PoolFlags),
            Arc::new(MaxQueuedPerProject { max: 100 }),
            Arc::new(mrl_server::modules::policy::MemberLimits::new(
                db.clone(),
                &mrl_server::Config::default(),
            )),
        ],
        vec![Arc::new(SingleNodePacking)],
        vec![
            Arc::new(RunConfigSpec::new(db.clone())),
            Arc::new(FakeEngine),
            Arc::new(mrl_server::modules::guardian::GuardianLaunch(
                db.clone(),
                Arc::new(mrl_server::modules::audit::PgAuditSink::new(db.clone())),
                37,
            )),
        ],
        vec![Arc::new(CanPause(pause))],
        vec![Arc::new(LocalAgentPool::new(db.clone()))],
    )
}

const HIDDEN_PROJECT: Uuid = Uuid::from_u128(910);

struct QueueViewer;

#[async_trait::async_trait]
impl mrl_server::seams::Authorizer for QueueViewer {
    async fn authorize(
        &self,
        _: &mrl_server::seams::RequestContext,
        _: &str,
        resource: &mrl_server::seams::Resource,
    ) -> Result<mrl_server::seams::Decision, mrl_server::seams::SeamError> {
        use mrl_domain::ids::ProjectId;
        use mrl_server::seams::Decision;
        let hidden = ProjectId::from_uuid(HIDDEN_PROJECT).to_string();
        Ok(if resource.project.as_deref() == Some(hidden.as_str()) {
            Decision::Hide
        } else {
            Decision::Allow
        })
    }
}

/// A server with the gateway and the scheduler on one test database.
struct World {
    server: Option<TestServer>,
    gw: Arc<Gateway>,
    sched: Scheduler,
    db: TestDb,
    secrets: Arc<dyn SecretStore>,
    objects: tempfile::TempDir,
    store: Arc<ArtifactStore>,
    pool: Uuid,
    pause: bool,
    org: Uuid,
    project: Uuid,
}

async fn boot(
    db: &TestDb,
    secrets: Arc<dyn SecretStore>,
    objects: &std::path::Path,
    port: u16,
    pause: bool,
) -> (TestServer, Arc<Gateway>, Scheduler, Arc<ArtifactStore>) {
    let mut cfg = server_config(fast_config(), Mode::Solo, port);
    cfg.object_store.url = Some(
        reqwest::Url::from_directory_path(objects.join("objects"))
            .unwrap()
            .into(),
    );

    // A fresh router per boot: a restarted server never delivers to the old module's sink.
    let lanes = LaneRouter::new();
    let artifacts = ArtifactsModule::with_backend(
        db.db().clone(),
        mrl_storage::BackendConfig::Local {
            root: objects.join("objects"),
        },
        Mode::Solo,
        objects.join("scratch"),
    );
    let store = artifacts.store();
    let transfer = Transfer::new(store.clone(), artifacts.secrets(), secrets.clone());
    let nodes = NodesModule::new(db.db().clone(), &cfg, secrets.clone(), lanes.clone());
    let gw = nodes.gateway();
    mrl_server::modules::guardian::GuardianModule::with_router(
        db.db().clone(),
        &lanes,
        Arc::new(mrl_server::modules::audit::PgAuditSink::new(
            db.db().clone(),
        )),
    );
    let chains = Chains::new(
        vec![Arc::new(FakeEngine)],
        vec![Arc::new(VerifyAll)],
        vec![],
    );
    let module = SchedulerModule::with_parts(
        db.db().clone(),
        sched_config(),
        &gw,
        &lanes,
        chains.clone(),
        pipeline(db.db(), pause),
        transfer,
    );
    let sched = module.scheduler();
    let seams = crate::seams::build(
        crate::seams::solo(TEST_SECRET)
            .authorizer(QueueViewer)
            .secrets_arc(secrets),
        Mode::Solo,
    );
    let modules: Vec<Box<dyn mrl_server::app::ServerModule>> = vec![
        Box::new(nodes),
        Box::new(artifacts),
        Box::new(module),
        Box::new(mrl_server::modules::runs::RunsModule::with_chains(
            db.db().clone(),
            chains,
        )),
    ];
    match TestServer::start(cfg, seams, modules).await {
        Ok(s) => (s, gw, sched, store),
        Err(e) => panic!("server did not start: {}", e.explain()),
    }
}

impl World {
    async fn start(pause: bool) -> Self {
        Self::start_for_org(pause, Uuid::now_v7()).await
    }

    async fn start_for_org(pause: bool, org: Uuid) -> Self {
        let db = TestDb::new().await;
        let secrets: Arc<dyn SecretStore> = Arc::new(InMemorySecretStore::default());
        let objects = tempfile::tempdir().unwrap();
        let (server, gw, sched, store) = boot(&db, secrets.clone(), objects.path(), 0, pause).await;
        let mut w = Self {
            server: Some(server),
            gw,
            sched,
            db,
            secrets,
            objects,
            store,
            pool: Uuid::nil(),
            pause,
            org,
            project: Uuid::now_v7(),
        };
        let r = w
            .post(
                "/api/v1/pools",
                json!({"name": "gpus", "attempt_lease_ttl_seconds": 10}),
            )
            .await;
        assert_eq!(r.status, 201, "pool: {}", r.text());
        let id = r.json()["id"].as_str().unwrap_or_default().to_owned();
        w.pool = PoolId::from_str(&id).unwrap().as_uuid();
        w
    }

    fn server(&self) -> &TestServer {
        self.server.as_ref().unwrap()
    }

    async fn post(&self, path: &str, body: Value) -> TestResponse {
        self.server()
            .request(
                Method::POST,
                path,
                &[
                    (LAUNCH_SECRET_HEADER, TEST_SECRET),
                    ("content-type", "application/json"),
                ],
                Body::from(body.to_string()),
            )
            .await
    }

    async fn get(&self, path: &str) -> TestResponse {
        self.server()
            .request(
                Method::GET,
                path,
                &[(LAUNCH_SECRET_HEADER, TEST_SECRET)],
                Body::empty(),
            )
            .await
    }

    /// Stops the server and starts a new one on the same database, CA and gRPC port.
    async fn restart(&mut self) {
        let port = self.gw.addr().unwrap().port();
        if let Some(s) = self.server.take() {
            s.shutdown()
                .await
                .unwrap_or_else(|e| panic!("shutdown: {}", e.explain()));
        }
        let (server, gw, sched, store) = boot(
            &self.db,
            self.secrets.clone(),
            self.objects.path(),
            port,
            self.pause,
        )
        .await;
        self.server = Some(server);
        self.gw = gw;
        self.sched = sched;
        self.store = store;
    }

    /// An enrolled agent with `gpus` fake GPUs and a scripted attempt runtime.
    async fn agent(&self, gpus: u32) -> Machine {
        let agent = TestAgent::new(gpus, |_| {});
        let r = self
            .post(
                &format!(
                    "/api/v1/pools/{}/enrollment-tokens",
                    PoolId::from_uuid(self.pool)
                ),
                json!({}),
            )
            .await;
        assert_eq!(r.status, 201, "token: {}", r.text());
        let token = r.json()["token"].as_str().unwrap_or_default().to_owned();
        let node = mrl_agent::enroll::enroll_dial(
            &agent.ctx,
            &self.gw.addr().unwrap().to_string(),
            &token,
            mrl_agent::transports::TransportKind::Direct,
            false,
        )
        .await
        .unwrap_or_else(|e| panic!("enroll: {}", e.explain()))
        .link
        .node_id;
        let node = mrl_domain::ids::NodeId::from_str(&node).unwrap().as_uuid();
        let script = Script::new(&agent);
        let m = Machine {
            running: Some(agent.run()),
            agent,
            node,
            script,
        };
        self.until("the machine is online with its GPUs", || async {
            let n: i64 = sqlx::query_scalar(
                "SELECT count(*) FROM compute_nodes n JOIN gpu_devices g ON g.node_id = n.id
                 WHERE n.id = $1 AND n.status = 'ONLINE'",
            )
            .bind(m.node)
            .fetch_one(self.db.pool())
            .await
            .unwrap();
            n == i64::from(gpus)
        })
        .await;
        m
    }

    async fn until<F, Fut>(&self, what: &str, f: F)
    where
        F: Fn() -> Fut,
        Fut: std::future::Future<Output = bool>,
    {
        let deadline = tokio::time::Instant::now() + WAIT;
        while !f().await {
            assert!(
                tokio::time::Instant::now() < deadline,
                "timed out waiting for {what}"
            );
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }

    async fn job(&self, id: Uuid) -> JobRow {
        sqlx::query_as(
            "SELECT id, org_id, project_id, kind, run_id, subject_ref, state, state_version, version, \
             state_reason, failure_class, epoch, priority, pool_id, resource_request, retry_policy, \
             retries_used, current_attempt_id, queued_at, started_at, finished_at, next_eligible_at, \
             max_runtime_seconds, created_by, created_at, updated_at FROM jobs WHERE id = $1",
        )
        .bind(id)
        .fetch_one(self.db.pool())
        .await
        .unwrap()
    }

    async fn wait_state(&self, job: Uuid, state: &str) -> JobRow {
        self.until(&format!("job state {state}"), || async {
            self.job(job).await.state == state
        })
        .await;
        self.job(job).await
    }

    async fn attempt_state(&self, attempt: Uuid) -> String {
        sqlx::query_scalar("SELECT state FROM job_attempts WHERE id = $1")
            .bind(attempt)
            .fetch_one(self.db.pool())
            .await
            .unwrap()
    }

    async fn wait_attempt(&self, attempt: Uuid, state: &str) {
        self.until(&format!("attempt state {state}"), || async {
            self.attempt_state(attempt).await == state
        })
        .await;
    }

    /// A queued job (no run) asking for `gpus` GPUs on one machine.
    async fn queue(&self, gpus: u32) -> Uuid {
        self.queue_with(
            json!({"roles": [{"role": "trainer", "replicas": 1, "gpu_count": gpus,
            "cpu_millis": 100, "mem_bytes": 1 << 20}]}),
            None,
        )
        .await
    }

    async fn queue_with(&self, resources: Value, run: Option<Uuid>) -> Uuid {
        self.queue_subject(resources, run, None).await
    }

    async fn queue_subject(
        &self,
        resources: Value,
        run: Option<Uuid>,
        subject_ref: Option<Value>,
    ) -> Uuid {
        let db = self.db.db();
        let mut tx = db.begin().await.unwrap();
        let job = NewJob {
            id: Uuid::now_v7(),
            org_id: self.org,
            project_id: self.project,
            kind: if run.is_some() { "TRAIN" } else { "DATA_PREP" }.into(),
            run_id: run,
            subject_ref,
            priority: 0,
            resource_request: resources,
            retry_policy: json!({}),
            max_runtime_seconds: None,
            created_by: "test".into(),
        };
        let row = JobTransitions::create(&mut tx, &job).await.unwrap();
        let row = JobTransitions::apply(
            &mut tx,
            &row,
            JobEvent::Submit,
            Owner::Jobs,
            JobChange::default(),
        )
        .await
        .unwrap();
        let row = JobTransitions::apply(
            &mut tx,
            &row,
            JobEvent::Accept,
            Owner::Jobs,
            JobChange::default(),
        )
        .await
        .unwrap();
        tx.commit().await.unwrap();
        row.id
    }

    /// A run (experiment, run, config) for a TRAIN job.
    async fn run(&self) -> Uuid {
        let (exp, run) = (Uuid::now_v7(), Uuid::now_v7());
        sqlx::query(
            "INSERT INTO experiments (id, org_id, project_id, name, created_by) VALUES ($1, $2, $3, $1::text, 't')",
        )
        .bind(exp)
        .bind(self.org)
        .bind(self.project)
        .execute(self.db.pool())
        .await
        .unwrap();
        sqlx::query(
            "INSERT INTO runs (id, org_id, project_id, experiment_id, name, kind, algorithm_id,
               base_model_version_id, submit_key, submit_fingerprint, created_by)
             VALUES ($1, $2, $3, $4, 'r', 'TRAIN', 'sft', $5, $6, '\\x00', 't')",
        )
        .bind(run)
        .bind(self.org)
        .bind(self.project)
        .bind(exp)
        .bind(Uuid::now_v7())
        .bind(run.to_string())
        .execute(self.db.pool())
        .await
        .unwrap();
        sqlx::query(
            "INSERT INTO run_configs (run_id, org_id, submitted, resolved, resolved_sha256,
               dataset_version_ids, seeds)
             VALUES ($1, $2, '{}', '{\"engine\": {\"steps\": 5}}', decode(repeat('00', 32), 'hex'), '{}', '{\"global\": 1}')",
        )
        .bind(run)
        .bind(self.org)
        .execute(self.db.pool())
        .await
        .unwrap();
        run
    }

    /// Waits until the job's current attempt is RUNNING; returns it.
    async fn running(&self, job: Uuid) -> Uuid {
        let row = self.wait_state(job, "RUNNING").await;
        let a = row.current_attempt_id.unwrap();
        self.wait_attempt(a, "RUNNING").await;
        a
    }

    async fn invariants(&self) {
        let broken = invariants::check(self.db.db()).await.unwrap();
        assert!(broken.is_empty(), "invariants broken: {broken:?}");
    }

    async fn events(&self, aggregate: Uuid) -> Vec<String> {
        sqlx::query_scalar("SELECT type FROM outbox_events WHERE aggregate_id = $1 ORDER BY id")
            .bind(aggregate)
            .fetch_all(self.db.pool())
            .await
            .unwrap()
    }

    async fn reservations(&self, job: Uuid) -> Vec<(String, Uuid)> {
        sqlx::query_as("SELECT state, node_id FROM resource_reservations WHERE job_id = $1 ORDER BY created_at")
            .bind(job)
            .fetch_all(self.db.pool())
            .await
            .unwrap()
    }

    async fn commands(&self, attempt: Uuid, kind: &str) -> Vec<(String, Vec<u8>)> {
        sqlx::query_as("SELECT state, payload FROM agent_commands WHERE attempt_id = $1 AND kind = $2 ORDER BY seq")
            .bind(attempt)
            .bind(kind)
            .fetch_all(self.db.pool())
            .await
            .unwrap()
    }

    /// Makes a waiting retry due now.
    async fn retry_now(&self, job: Uuid) {
        self.wait_state(job, "RETRY_WAIT").await;
        sqlx::query("UPDATE jobs SET next_eligible_at = now() WHERE id = $1")
            .bind(job)
            .execute(self.db.pool())
            .await
            .unwrap();
    }
}

/// The scripted attempt runtime of one agent: launches start at once, cancels and pauses end
/// the attempt, and the test ends attempts with [`Script::exit`].
struct Script {
    link: Arc<Link>,
    running: Mutex<BTreeMap<String, AttemptRef>>,
    seen: Mutex<Vec<Command>>,
    refuse_unknown: bool,
    /// Takes launches without starting them (an agent that died before the worker started).
    silent: std::sync::atomic::AtomicBool,
}

struct Handler(Arc<Script>);

fn status(
    r: &AttemptRef,
    phase: AttemptPhase,
    exit: ExitKind,
    failure: Option<FailureClass>,
) -> AttemptStatus {
    AttemptStatus {
        attempt: Some(r.clone()),
        phase: phase as i32,
        exit_kind: exit as i32,
        failure: failure.map(|c| Failure {
            class: c as i32,
            message: "scripted failure".into(),
            ..Failure::default()
        }),
        time: Some(prost_types::Timestamp::default()),
        ..AttemptStatus::default()
    }
}

impl Script {
    fn new(agent: &TestAgent) -> Arc<Self> {
        let link = Link::of(&agent.ctx).unwrap_or_else(|e| panic!("link: {}", e.explain()));
        let s = Arc::new(Self {
            link: link.clone(),
            running: Mutex::default(),
            seen: Mutex::default(),
            refuse_unknown: true,
            silent: std::sync::atomic::AtomicBool::new(false),
        });
        for kind in [
            "LaunchAttempt",
            "StartAttempt",
            "CancelAttempt",
            "PauseAttempt",
            "StageArtifacts",
            "UpdateCredentials",
        ] {
            link.register(kind, Arc::new(Handler(s.clone())));
        }
        s
    }

    fn publish(&self) {
        let refs = self.running.lock().unwrap().values().cloned().collect();
        self.link.set_running(refs);
    }

    fn send(&self, s: AttemptStatus) {
        self.link.send_control(Msg::AttemptStatus(s)).unwrap();
    }

    /// Ends a running attempt as the worker would.
    fn exit(&self, attempt: Uuid, kind: ExitKind, failure: Option<FailureClass>) {
        let id = AttemptId::from_uuid(attempt).to_string();
        let r = self
            .running
            .lock()
            .unwrap()
            .remove(&id)
            .unwrap_or_else(|| panic!("{id} is not running"));
        self.publish();
        self.send(status(&r, AttemptPhase::Exited, kind, failure));
    }

    /// The reconcile report an agent sends when it starts.
    fn report(&self) {
        let attempts = self
            .running
            .lock()
            .unwrap()
            .values()
            .map(|r| status(r, AttemptPhase::Running, ExitKind::Unspecified, None))
            .collect();
        self.link
            .send_control(Msg::Reconcile(ReconcileReport {
                attempts,
                deployments: vec![],
                commands_through: self.link.commands_through(),
            }))
            .unwrap();
    }

    fn launches(&self) -> Vec<mrl_proto::agent::v1::LaunchAttempt> {
        self.seen
            .lock()
            .unwrap()
            .iter()
            .filter_map(|c| match &c.kind {
                Some(Kind::LaunchAttempt(l)) => Some(l.clone()),
                _ => None,
            })
            .collect()
    }

    fn cancels(&self) -> Vec<mrl_proto::agent::v1::CancelAttempt> {
        self.seen
            .lock()
            .unwrap()
            .iter()
            .filter_map(|c| match &c.kind {
                Some(Kind::CancelAttempt(l)) => Some(l.clone()),
                _ => None,
            })
            .collect()
    }
}

#[async_trait::async_trait]
impl CommandHandler for Handler {
    async fn handle(&self, c: Command) -> Result<(), Failure> {
        let s = &self.0;
        s.seen.lock().unwrap().push(c.clone());
        let unknown = || Failure {
            message: "no such attempt here".into(),
            ..Failure::default()
        };
        match c.kind {
            Some(Kind::LaunchAttempt(_)) if s.silent.load(std::sync::atomic::Ordering::SeqCst) => {
                Ok(())
            }
            Some(Kind::LaunchAttempt(l)) => {
                let r = l.attempt.unwrap_or_default();
                s.running
                    .lock()
                    .unwrap()
                    .insert(r.attempt_id.clone(), r.clone());
                s.publish();
                s.send(status(
                    &r,
                    AttemptPhase::Staging,
                    ExitKind::Unspecified,
                    None,
                ));
                if !l.barrier {
                    s.send(status(
                        &r,
                        AttemptPhase::Running,
                        ExitKind::Unspecified,
                        None,
                    ));
                }
                Ok(())
            }
            Some(Kind::StartAttempt(x)) => {
                let r = x.attempt.unwrap_or_default();
                s.send(status(
                    &r,
                    AttemptPhase::Running,
                    ExitKind::Unspecified,
                    None,
                ));
                Ok(())
            }
            Some(Kind::CancelAttempt(x)) => {
                let r = x.attempt.unwrap_or_default();
                let known = s.running.lock().unwrap().remove(&r.attempt_id);
                match known {
                    Some(r) => {
                        s.publish();
                        s.send(status(&r, AttemptPhase::Exited, ExitKind::Cancelled, None));
                        Ok(())
                    }
                    None if s.refuse_unknown => Err(unknown()),
                    None => Ok(()),
                }
            }
            Some(Kind::PauseAttempt(x)) => {
                let r = x.attempt.unwrap_or_default();
                let known = s.running.lock().unwrap().remove(&r.attempt_id);
                match known {
                    Some(r) => {
                        s.publish();
                        s.send(status(&r, AttemptPhase::Exited, ExitKind::Paused, None));
                        Ok(())
                    }
                    None => Err(unknown()),
                }
            }
            _ => Ok(()),
        }
    }
}

/// One agent and its script.
struct Machine {
    agent: TestAgent,
    running: Option<crate::agent::gateway::Running>,
    node: Uuid,
    script: Arc<Script>,
}

impl Machine {
    /// Cuts the network (the agent process lives on, with its attempts).
    async fn disconnect(&mut self) {
        if let Some(r) = self.running.take() {
            r.stop().await;
        }
    }

    /// Reconnects after a network cut (no reconcile report: the agent did not restart).
    fn reconnect(&mut self) {
        self.running = Some(self.agent.run());
    }

    /// Restarts the agent: it reconnects and reports what it still runs.
    async fn restart(&mut self) {
        self.disconnect().await;
        self.script.report();
        self.reconnect();
    }
}

// ---------------------------------------------------------------------------------------

/// Queued → placed → launched → RUNNING → completed; the GPU is held while it runs and given
/// back after; the launch carries the placement, lease and job spec.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn a_queued_job_is_placed_launched_and_completed() {
    let w = World::start(false).await;
    let m = w.agent(2).await;
    let run = w.run().await;
    let job = w
        .queue_with(
            json!({"roles": [{"role": "trainer", "replicas": 1, "gpu_count": 2,
            "cpu_millis": 100, "mem_bytes": 1 << 20}]}),
            Some(run),
        )
        .await;
    let attempt = w.running(job).await;
    let row = w.job(job).await;
    assert_eq!(row.pool_id, Some(w.pool));
    assert_eq!(row.epoch, 1);
    assert_eq!(
        w.reservations(job).await,
        vec![("ACTIVE".to_owned(), m.node)]
    );
    let l = m.script.launches();
    assert_eq!(l.len(), 1);
    let l = &l[0];
    assert_eq!(l.attempt.as_ref().unwrap().fencing_epoch, 1);
    assert_eq!(l.allocation.as_ref().unwrap().gpu_indices, vec![0, 1]);
    assert_eq!(l.lease_duration_s, 10);
    assert_eq!(l.roles[0].runtime_ref, RUNTIME);
    let spec: Value = serde_json::from_str(&l.job_spec_json).unwrap();
    assert_eq!(spec["engine"]["steps"], 5);
    assert_eq!(spec["job_id"], JobId::from_uuid(job).to_string());
    assert_eq!(spec["algorithm"], "sft");
    w.invariants().await;

    m.script.exit(attempt, ExitKind::Completed, None);
    w.wait_state(job, "COMPLETED").await;
    w.until("the hold is released", || async {
        w.reservations(job)
            .await
            .iter()
            .all(|(s, _)| s == "RELEASED")
    })
    .await;
    assert_eq!(w.attempt_state(attempt).await, "EXITED_OK");
    w.invariants().await;
}

/// Kill the worker: the attempt errors, the job waits to retry, a new attempt (next epoch)
/// starts from the run's latest committed checkpoint.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn a_killed_worker_retries_from_the_latest_checkpoint() {
    let w = World::start(false).await;
    let m = w.agent(1).await;
    let run = w.run().await;
    let job = w
        .queue_with(
            json!({"roles": [{"role": "trainer", "replicas": 1, "gpu_count": 1,
            "cpu_millis": 100, "mem_bytes": 1 << 20}]}),
            Some(run),
        )
        .await;
    let first = w.running(job).await;
    // A COMMITTED checkpoint of the first attempt (P23's table) is the run's latest.
    let ckpt = Uuid::now_v7();
    sqlx::query(
        "INSERT INTO checkpoints (id, org_id, storage_org, run_id, job_id, attempt_id,
           attempt_epoch, global_step, kind, layout, state)
         VALUES ($1, $2, $3, $4, $5, $6, 1, 1, 'full_resume', 'fake-v1', 'COMMITTED')",
    )
    .bind(ckpt)
    .bind(w.org)
    .bind(mrl_domain::ids::OrgId::from_uuid(w.org).to_string())
    .bind(run)
    .bind(job)
    .bind(first)
    .execute(w.db.pool())
    .await
    .unwrap();
    sqlx::query("UPDATE runs SET latest_committed_checkpoint_id = $2 WHERE id = $1")
        .bind(run)
        .bind(ckpt)
        .execute(w.db.pool())
        .await
        .unwrap();
    m.script
        .exit(first, ExitKind::Failed, Some(FailureClass::EngineError));
    w.retry_now(job).await;
    assert_eq!(w.attempt_state(first).await, "EXITED_ERROR");
    w.invariants().await;
    let second = w.running(job).await;
    assert_ne!(first, second);
    let row = w.job(job).await;
    assert_eq!(row.epoch, 2);
    let resume: Option<Uuid> =
        sqlx::query_scalar("SELECT resume_from_checkpoint_id FROM job_attempts WHERE id = $1")
            .bind(second)
            .fetch_one(w.db.pool())
            .await
            .unwrap();
    assert_eq!(resume, Some(ckpt));
    let l = m.script.launches();
    let spec: Value = serde_json::from_str(&l.last().unwrap().job_spec_json).unwrap();
    assert_eq!(
        spec["resume_from_checkpoint_id"],
        mrl_domain::ids::CheckpointId::from_uuid(ckpt).to_string()
    );
    assert_eq!(row.retries_used["ENGINE_ERROR"], 1);
    // ENGINE_ERROR allows one retry: the next failure fails the job.
    m.script
        .exit(second, ExitKind::Failed, Some(FailureClass::EngineError));
    let row = w.wait_state(job, "FAILED").await;
    assert_eq!(row.failure_class.as_deref(), Some("ENGINE_ERROR"));
    w.invariants().await;
}

/// Seeds a checkpoint of `run` from `attempt` (epoch 1) at `step` in `state`.
async fn checkpoint(
    w: &World,
    run: Uuid,
    job: Uuid,
    attempt: Uuid,
    step: i64,
    state: &str,
    is_final: bool,
) -> Uuid {
    let id = Uuid::now_v7();
    sqlx::query(
        "INSERT INTO checkpoints (id, org_id, storage_org, run_id, job_id, attempt_id,
           attempt_epoch, global_step, kind, layout, state, is_final)
         VALUES ($1, $2, $3, $4, $5, $6, 1, $7, 'full_resume', 'fake-v1', $8, $9)",
    )
    .bind(id)
    .bind(w.org)
    .bind(mrl_domain::ids::OrgId::from_uuid(w.org).to_string())
    .bind(run)
    .bind(job)
    .bind(attempt)
    .bind(step)
    .bind(state)
    .bind(is_final)
    .execute(w.db.pool())
    .await
    .unwrap();
    id
}

/// INT-5: a retry pins a COMMITTED checkpoint in the attempt it creates, never one that is
/// no longer COMMITTED even if the run still points at it.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn a_retry_pins_a_committed_checkpoint_never_a_corrupt_one() {
    let w = World::start(false).await;
    let m = w.agent(1).await;
    let run = w.run().await;
    let job = w
        .queue_with(
            json!({"roles": [{"role": "trainer", "replicas": 1, "gpu_count": 1,
            "cpu_millis": 100, "mem_bytes": 1 << 20}]}),
            Some(run),
        )
        .await;
    let first = w.running(job).await;
    let good = checkpoint(&w, run, job, first, 1, "COMMITTED", false).await;
    let bad = checkpoint(&w, run, job, first, 2, "CORRUPT", false).await;
    // A newer stripped adapter or weights-only save cannot replace a training state.
    let weights = checkpoint(&w, run, job, first, 3, "COMMITTED", false).await;
    let adapter = checkpoint(&w, run, job, first, 4, "COMMITTED", false).await;
    let incomplete = checkpoint(&w, run, job, first, 5, "COMMITTED", false).await;
    w.db.seed(&format!(
        "UPDATE checkpoints SET kind='weights_only' WHERE id='{weights}';
         UPDATE checkpoints SET kind='adapter_only' WHERE id='{adapter}';
         UPDATE checkpoints SET layout='hf-trainer-v1', hf_resume_files='{{}}' WHERE id='{incomplete}';
         INSERT INTO checkpoint_files (checkpoint_id,org_id,path,role,object_key,sha256,size_bytes)
         SELECT '{incomplete}', org_id, path, role, path, decode(repeat('00',32),'hex'), 1
         FROM checkpoints CROSS JOIN (VALUES ('model.safetensors.index.json','weights'),
             ('optimizer.pt','optimizer'), ('scheduler.pt','scheduler'), ('rng_state.pth','rng'),
             ('trainer_state.json','trainer_state')) f(path,role) WHERE id='{incomplete}';"
    ))
    .await;
    sqlx::query("UPDATE runs SET latest_committed_checkpoint_id = $2 WHERE id = $1")
        .bind(run)
        .bind(bad)
        .execute(w.db.pool())
        .await
        .unwrap();
    m.script
        .exit(first, ExitKind::Failed, Some(FailureClass::EngineError));
    w.retry_now(job).await;
    let second = w.running(job).await;
    let resume: Option<Uuid> =
        sqlx::query_scalar("SELECT resume_from_checkpoint_id FROM job_attempts WHERE id = $1")
            .bind(second)
            .fetch_one(w.db.pool())
            .await
            .unwrap();
    assert_eq!(resume, Some(good));
    w.invariants().await;
}

/// P31 review #4: a checkpoint an attempt couldn't stage (MRL-STORE-010) is skipped by the
/// retry until it is verified again; then it is the resume point again.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn a_retry_skips_a_checkpoint_that_failed_to_stage_until_it_is_verified() {
    let w = World::start(false).await;
    let m = w.agent(1).await;
    let run = w.run().await;
    let job = w
        .queue_with(
            json!({"roles": [{"role": "trainer", "replicas": 1, "gpu_count": 1,
            "cpu_millis": 100, "mem_bytes": 1 << 20}]}),
            Some(run),
        )
        .await;
    let first = w.running(job).await;
    let older = checkpoint(&w, run, job, first, 1, "COMMITTED", false).await;
    let latest = checkpoint(&w, run, job, first, 2, "COMMITTED", false).await;
    sqlx::query("UPDATE runs SET latest_committed_checkpoint_id = $2 WHERE id = $1")
        .bind(run)
        .bind(latest)
        .execute(w.db.pool())
        .await
        .unwrap();
    let staged_badly = |attempt: Uuid| {
        sqlx::query(
            "UPDATE job_attempts SET resume_from_checkpoint_id = $2, ended_at = now(),
               exit_report = '{\"failure\": {\"sub_code\": \"MRL-STORE-010\"}}' WHERE id = $1",
        )
        .bind(attempt)
        .bind(latest)
        .execute(w.db.pool())
    };
    let pinned = |attempt: Uuid| {
        sqlx::query_scalar::<_, Option<Uuid>>(
            "SELECT resume_from_checkpoint_id FROM job_attempts WHERE id = $1",
        )
        .bind(attempt)
        .fetch_one(w.db.pool())
    };
    m.script
        .exit(first, ExitKind::Failed, Some(FailureClass::InfraTransient));
    w.wait_attempt(first, "EXITED_ERROR").await;
    staged_badly(first).await.unwrap();
    w.retry_now(job).await;
    let second = w.running(job).await;
    assert_eq!(
        pinned(second).await.unwrap(),
        Some(older),
        "the suspect is skipped"
    );
    // Verified again since (the checkpoints pass found its bytes intact): usable again.
    sqlx::query("UPDATE checkpoints SET verified_at = now() WHERE id = $1")
        .bind(latest)
        .execute(w.db.pool())
        .await
        .unwrap();
    m.script
        .exit(second, ExitKind::Failed, Some(FailureClass::InfraTransient));
    w.wait_attempt(second, "EXITED_ERROR").await;
    w.retry_now(job).await;
    let third = w.running(job).await;
    assert_eq!(pinned(third).await.unwrap(), Some(latest));
    w.invariants().await;
}

/// A run branched from another run's checkpoint starts its first attempt from it; once it has
/// a checkpoint of its own, a retry resumes from that instead.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn a_branched_run_starts_from_its_parent_checkpoint() {
    let w = World::start(false).await;
    let m = w.agent(2).await;
    let one_gpu = json!({"roles": [{"role": "trainer", "replicas": 1, "gpu_count": 1,
        "cpu_millis": 100, "mem_bytes": 1 << 20}]});
    let parent_run = w.run().await;
    let parent_job = w.queue_with(one_gpu.clone(), Some(parent_run)).await;
    let parent_attempt = w.running(parent_job).await;
    let parent = checkpoint(
        &w,
        parent_run,
        parent_job,
        parent_attempt,
        7,
        "COMMITTED",
        false,
    )
    .await;
    let run = w.run().await;
    sqlx::query("UPDATE runs SET parent_run_id = $2, parent_checkpoint_id = $3 WHERE id = $1")
        .bind(run)
        .bind(parent_run)
        .bind(parent)
        .execute(w.db.pool())
        .await
        .unwrap();
    let job = w.queue_with(one_gpu, Some(run)).await;
    let first = w.running(job).await;
    let pool = w.db.pool().clone();
    let resume = |a: Uuid| {
        let pool = pool.clone();
        async move {
            sqlx::query_scalar::<_, Option<Uuid>>(
                "SELECT resume_from_checkpoint_id FROM job_attempts WHERE id = $1",
            )
            .bind(a)
            .fetch_one(&pool)
            .await
            .unwrap()
        }
    };
    assert_eq!(resume(first).await, Some(parent));
    let own = checkpoint(&w, run, job, first, 1, "COMMITTED", false).await;
    m.script
        .exit(first, ExitKind::Failed, Some(FailureClass::EngineError));
    w.retry_now(job).await;
    let second = w.running(job).await;
    assert_eq!(resume(second).await, Some(own));
    w.invariants().await;
}

/// A job without a run takes its spec keys from `subject_ref.launch_spec`; the scheduler's
/// own keys (job id, sandbox, kind) can't be overridden from there.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn a_runless_job_launches_with_its_subject_spec() {
    let w = World::start(false).await;
    let m = w.agent(1).await;
    let job = w
        .queue_subject(
            json!({"roles": [{"role": "trainer", "replicas": 1, "gpu_count": 0,
                "cpu_millis": 100, "mem_bytes": 1 << 20}]}),
            None,
            Some(json!({"kind": "probe-test", "launch_spec": {
                "base_model_version_id": "mv_1", "dataset_version_ids": ["dv_1"],
                "sandbox": "none", "job_id": "job_forged"}})),
        )
        .await;
    w.running(job).await;
    let l = m.script.launches();
    let spec: Value = serde_json::from_str(&l.last().unwrap().job_spec_json).unwrap();
    assert_eq!(spec["base_model_version_id"], "mv_1");
    assert_eq!(spec["dataset_version_ids"], json!(["dv_1"]));
    assert_eq!(spec["sandbox"], "worker");
    assert_eq!(spec["job_id"], JobId::from_uuid(job).to_string());
    assert_eq!(spec["subject"]["kind"], "probe-test");
    w.invariants().await;
}

/// Internal dry-run jobs (P28's probes) are scheduled like any job but stay out of the
/// public jobs routes: the list skips them and a direct read, change or cancel is a 404.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn probe_jobs_run_but_stay_out_of_the_jobs_routes() {
    let w = World::start(false).await;
    let _m = w.agent(1).await;
    let cpu = json!({"roles": [{"role": "trainer", "replicas": 1, "gpu_count": 0,
        "cpu_millis": 100, "mem_bytes": 1 << 20}]});
    let probe = w
        .queue_subject(cpu.clone(), None, Some(json!({"kind": "run_probe"})))
        .await;
    let visible = w.queue_with(cpu, None).await;
    w.running(probe).await;
    let id = JobId::from_uuid(probe).to_string();
    let listed = w.get("/api/v1/jobs").await;
    assert_eq!(listed.status, 200, "{}", listed.text());
    let ids: Vec<String> = listed.json()["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|j| j["id"].as_str().unwrap().to_owned())
        .collect();
    assert!(
        ids.contains(&JobId::from_uuid(visible).to_string()),
        "{ids:?}"
    );
    assert!(!ids.contains(&id), "{ids:?}");
    assert_eq!(w.get(&format!("/api/v1/jobs/{id}")).await.status, 404);
    assert_eq!(
        w.post(&format!("/api/v1/jobs/{id}:cancel"), json!({}))
            .await
            .status,
        404
    );
    assert_eq!(w.job(probe).await.state, "RUNNING");
    w.invariants().await;
}

/// A sandbox kill fails the job as SANDBOX_VIOLATION (never retried) and is audited.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn a_sandbox_violation_fails_the_job_and_is_audited() {
    let w = World::start(false).await;
    let m = w.agent(1).await;
    let job = w
        .queue_with(
            json!({"roles": [{"role": "trainer", "replicas": 1, "gpu_count": 0,
                "cpu_millis": 100, "mem_bytes": 1 << 20}]}),
            None,
        )
        .await;
    let attempt = w.running(job).await;
    m.script.exit(
        attempt,
        ExitKind::Failed,
        Some(FailureClass::SandboxViolation),
    );
    let row = w.wait_state(job, "FAILED").await;
    assert_eq!(row.failure_class.as_deref(), Some("SANDBOX_VIOLATION"));
    let audited: i64 = sqlx::query_scalar(
        "SELECT count(*) FROM audit_events WHERE action = 'scheduler.sandbox_violation'",
    )
    .fetch_one(w.db.pool())
    .await
    .unwrap();
    assert_eq!(audited, 1);
    w.invariants().await;
}

/// INT-5: the scheduler's finalize uses P23's guards: a final checkpoint still being saved
/// keeps the job FINALIZING; once it is COMMITTED the job completes.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn the_scheduler_waits_for_a_final_checkpoint_still_being_saved() {
    let w = World::start(false).await;
    let m = w.agent(1).await;
    let run = w.run().await;
    let job = w
        .queue_with(
            json!({"roles": [{"role": "trainer", "replicas": 1, "gpu_count": 1,
            "cpu_millis": 100, "mem_bytes": 1 << 20}]}),
            Some(run),
        )
        .await;
    let attempt = w.running(job).await;
    let fin = checkpoint(&w, run, job, attempt, 5, "WRITING", true).await;
    m.script.exit(attempt, ExitKind::Completed, None);
    w.wait_state(job, "FINALIZING").await;
    tokio::time::sleep(Duration::from_secs(3)).await;
    assert_eq!(
        w.job(job).await.state,
        "FINALIZING",
        "the final is still being saved"
    );
    sqlx::query("UPDATE checkpoints SET state = 'COMMITTED' WHERE id = $1")
        .bind(fin)
        .execute(w.db.pool())
        .await
        .unwrap();
    w.wait_state(job, "COMPLETED").await;
    w.invariants().await;
}

/// The same terminal status sent again (new seq), an older status after it and a reconcile
/// listing the ended attempt change nothing (A1 ruling: idempotent by content).
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn repeated_and_stale_reports_make_no_second_transition() {
    let w = World::start(false).await;
    let m = w.agent(1).await;
    let job = w.queue(1).await;
    let attempt = w.running(job).await;
    let r = AttemptRef {
        job_id: JobId::from_uuid(job).to_string(),
        attempt_id: AttemptId::from_uuid(attempt).to_string(),
        fencing_epoch: 1,
    };
    m.script
        .exit(attempt, ExitKind::Failed, Some(FailureClass::EngineError));
    w.wait_state(job, "RETRY_WAIT").await;
    // Re-sent facts: the exit again, an older RUNNING, and a reconcile listing it ended.
    m.script.send(status(
        &r,
        AttemptPhase::Exited,
        ExitKind::Failed,
        Some(FailureClass::EngineError),
    ));
    m.script.send(status(
        &r,
        AttemptPhase::Running,
        ExitKind::Unspecified,
        None,
    ));
    m.script
        .link
        .send_control(Msg::Reconcile(ReconcileReport {
            attempts: vec![status(
                &r,
                AttemptPhase::Exited,
                ExitKind::Failed,
                Some(FailureClass::EngineError),
            )],
            deployments: vec![],
            commands_through: 0,
        }))
        .unwrap();
    // The RUNNING one is a live claim for an ended attempt: the machine is told to stop it.
    w.until("a fenced cancel for the ended attempt", || async {
        !w.commands(attempt, "CancelAttempt").await.is_empty()
    })
    .await;
    w.until("the reconcile report was applied", || async {
        sqlx::query_scalar::<_, bool>(
            "SELECT EXISTS (SELECT 1 FROM scheduler_node_reconciles WHERE node_id = $1)",
        )
        .bind(m.node)
        .fetch_one(w.db.pool())
        .await
        .unwrap()
    })
    .await;
    let events = w.events(attempt).await;
    assert_eq!(
        events.iter().filter(|e| *e == "attempt.errored").count(),
        1,
        "{events:?}"
    );
    let row = w.job(job).await;
    assert_eq!(row.state, "RETRY_WAIT");
    assert_eq!(row.retries_used["ENGINE_ERROR"], 1);
    w.invariants().await;
}

/// A machine that stopped an attempt itself (lease ran out on its side) and sent no failure:
/// the attempt still shows `NODE_LOST/LEASE_EXPIRED` with a sub-code and a plain message
/// (chaos `link_drop` found them empty).
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn a_self_fenced_attempt_without_a_report_shows_why() {
    let w = World::start(false).await;
    let a = w.agent(1).await;
    let job = w.queue(1).await;
    let attempt = w.running(job).await;
    let reference = a.script.launches()[0].attempt.clone().unwrap();
    a.script.send(status(
        &reference,
        AttemptPhase::SelfFenced,
        ExitKind::Unspecified,
        None,
    ));
    w.wait_attempt(attempt, "LOST").await;
    let (class, report): (Option<String>, Option<serde_json::Value>) =
        sqlx::query_as("SELECT failure_class, exit_report FROM job_attempts WHERE id = $1")
            .bind(attempt)
            .fetch_one(w.db.pool())
            .await
            .unwrap();
    assert_eq!(class.as_deref(), Some("NODE_LOST/LEASE_EXPIRED"));
    let failure = &report.expect("an exit report")["failure"];
    assert_eq!(failure["sub_code"], "LEASE_EXPIRED");
    assert_eq!(failure["class"], "FAILURE_CLASS_NODE_LOST");
    assert!(
        failure["message"].as_str().is_some_and(|m| !m.is_empty()),
        "{failure}"
    );
    w.invariants().await;
}

/// Partition an agent past its lease: LOST, epoch bumped, GPU quarantined, job rescheduled on
/// the other machine; on reconnect the stale attempt is cancelled (FENCED) and the GPU freed.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn a_partitioned_agent_is_fenced_and_its_job_rescheduled() {
    let w = World::start(false).await;
    let mut a = w.agent(1).await;
    let job = w.queue(1).await;
    let first = w.running(job).await;
    let b = w.agent(1).await;
    assert_eq!(w.reservations(job).await[0].1, a.node);

    a.disconnect().await;
    w.wait_attempt(first, "LOST").await;
    let row = w.job(job).await;
    assert_eq!(row.epoch, 2, "a lost lease moves the epoch on");
    assert_eq!(
        row.failure_class.as_deref(),
        Some("NODE_LOST/LEASE_EXPIRED")
    );
    // P31 review #8: the attempt shows the scheduler's sub-code (no worker report).
    let lost = sqlx::query_as::<_, mrl_server::modules::jobs::AttemptRow>(
        "SELECT id, org_id, job_id, attempt_no, epoch, state, state_version, \
           resume_from_checkpoint_id, lease_expires_at, exit_report, failure_class, last_step, \
           started_at, ended_at, created_at FROM job_attempts WHERE id = $1",
    )
    .bind(first)
    .fetch_one(w.db.pool())
    .await
    .unwrap()
    .view();
    assert_eq!(
        lost.failure_class.as_deref(),
        Some("NODE_LOST/LEASE_EXPIRED")
    );
    assert_eq!(lost.failure_sub_code.as_deref(), Some("LEASE_EXPIRED"));
    assert_eq!(w.reservations(job).await[0].0, "QUARANTINED");
    w.invariants().await;

    w.retry_now(job).await;
    let second = w.running(job).await;
    let holds = w.reservations(job).await;
    assert_eq!(holds.len(), 2);
    assert_eq!(
        holds[1],
        ("ACTIVE".to_owned(), b.node),
        "rescheduled on the other machine"
    );
    assert_eq!(w.job(job).await.epoch, 3);

    // Back online without a restart: the queued fenced cancel stops the stale attempt.
    a.reconnect();
    w.until("the stale attempt is cancelled", || async {
        a.script.cancels().iter().any(|c| {
            c.reason == "FENCED"
                && c.attempt
                    .as_ref()
                    .is_some_and(|r| r.attempt_id == AttemptId::from_uuid(first).to_string())
        })
    })
    .await;
    w.until("the quarantined GPU is released", || async {
        w.reservations(job).await[0].0 == "RELEASED"
    })
    .await;
    assert_eq!(w.attempt_state(first).await, "LOST");
    assert_eq!(w.attempt_state(second).await, "RUNNING");
    w.invariants().await;
}

/// Restart the server mid-run: the attempt keeps running at the same epoch and completes.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn a_server_restart_mid_run_changes_nothing() {
    let mut w = World::start(false).await;
    let m = w.agent(1).await;
    let job = w.queue(1).await;
    let attempt = w.running(job).await;
    w.restart().await;
    // Longer than a lease: the agent reconnected and its heartbeats keep the lease.
    tokio::time::sleep(Duration::from_secs(13)).await;
    assert_eq!(w.attempt_state(attempt).await, "RUNNING");
    let row = w.job(job).await;
    assert_eq!((row.state.as_str(), row.epoch), ("RUNNING", 1));
    m.script.exit(attempt, ExitKind::Completed, None);
    w.wait_state(job, "COMPLETED").await;
    let events = w.events(job).await;
    assert!(
        !events.iter().any(|e| e == "job.retry_scheduled"),
        "{events:?}"
    );
    w.invariants().await;
}

/// Restart the agent within its lease: its reconcile report lists the attempt running, which
/// is re-adopted (same attempt, same epoch, no retry).
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn an_agent_restarted_within_its_lease_keeps_the_attempt() {
    let w = World::start(false).await;
    let mut m = w.agent(1).await;
    let job = w.queue(1).await;
    let attempt = w.running(job).await;
    m.restart().await;
    w.until("the reconcile report is applied", || async {
        let n: i64 =
            sqlx::query_scalar("SELECT count(*) FROM scheduler_node_reconciles WHERE node_id = $1")
                .bind(m.node)
                .fetch_one(w.db.pool())
                .await
                .unwrap();
        n == 1
    })
    .await;
    tokio::time::sleep(Duration::from_secs(12)).await;
    assert_eq!(w.attempt_state(attempt).await, "RUNNING");
    let row = w.job(job).await;
    assert_eq!(
        (row.state.as_str(), row.epoch, row.current_attempt_id),
        ("RUNNING", 1, Some(attempt))
    );
    assert!(m.script.cancels().is_empty());
    w.invariants().await;
}

/// An agent restarted without the attempt (its state was lost): LOST at once, no lease wait.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn an_agent_that_forgot_its_attempt_loses_it_at_once() {
    let w = World::start(false).await;
    let mut m = w.agent(1).await;
    let job = w.queue(1).await;
    let attempt = w.running(job).await;
    m.disconnect().await;
    m.script.running.lock().unwrap().clear();
    m.script.publish();
    m.script.report();
    m.reconnect();
    w.wait_attempt(attempt, "LOST").await;
    // The machine said nothing runs there: the GPU is free at once.
    assert_eq!(w.reservations(job).await[0].0, "RELEASED");
    w.wait_state(job, "RETRY_WAIT").await;
    w.invariants().await;
}

/// D-04-09: after a control-plane gap every live lease is extended first; the attempt is not
/// lost for the outage, only once its extended lease runs out with no agent.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn a_control_plane_gap_extends_leases_first() {
    let mut w = World::start(false).await;
    let mut m = w.agent(1).await;
    let job = w.queue(1).await;
    let attempt = w.running(job).await;
    w.server.take().unwrap().shutdown().await.unwrap();
    m.disconnect().await;
    // Seed the outage while the scheduler is stopped so the first tick sees it
    // before checking leases.
    let outage_end: time::OffsetDateTime = sqlx::query_scalar(
        "WITH t AS (UPDATE scheduler_ticks SET last_tick_at = now() - interval '1 hour'),
              g AS (UPDATE agent_commands SET updated_at = now() - interval '1 minute'
                    WHERE attempt_id = $1 AND kind = 'LaunchAttempt')
         UPDATE job_attempts SET lease_expires_at = now() - interval '1 minute'
         WHERE id = $1 AND state = 'RUNNING' RETURNING now()",
    )
    .bind(attempt)
    .fetch_one(w.db.pool())
    .await
    .unwrap();
    w.restart().await;
    w.wait_attempt(attempt, "LOST").await;

    let (lease, ended): (time::OffsetDateTime, time::OffsetDateTime) =
        sqlx::query_as("SELECT lease_expires_at, ended_at FROM job_attempts WHERE id = $1")
            .bind(attempt)
            .fetch_one(w.db.pool())
            .await
            .unwrap();
    assert!(
        lease >= outage_end + time::Duration::seconds(10),
        "the gap should grant a full lease, got {lease} after outage at {outage_end}"
    );
    assert!(
        ended >= lease,
        "the attempt ended at {ended} before the extended lease expired at {lease}"
    );
    w.invariants().await;
}

/// Cancel: CancelAttempt with grace, the attempt ends, the job is CANCELLED, the GPU free.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn a_cancel_reaches_the_attempt_and_frees_the_gpu() {
    let w = World::start(false).await;
    let m = w.agent(1).await;
    let job = w.queue(1).await;
    let attempt = w.running(job).await;
    let mut tx = w.db.db().begin().await.unwrap();
    let row = JobTransitions::lock(&mut tx, w.org, job)
        .await
        .unwrap()
        .unwrap();
    JobTransitions::request_cancel(&mut tx, &row, "tester")
        .await
        .unwrap();
    tx.commit().await.unwrap();
    w.wait_state(job, "CANCELLED").await;
    let c = m.script.cancels();
    assert_eq!(c.len(), 1);
    assert_eq!((c[0].reason.as_str(), c[0].grace_s), ("USER", 30));
    assert_eq!(w.attempt_state(attempt).await, "KILLED");
    w.until("released", || async {
        w.reservations(job).await[0].0 == "RELEASED"
    })
    .await;
    w.invariants().await;
}

/// INT-2: a core killed at a launch write boundary (after the placement commits, or inside
/// the launch transaction) sends exactly one launch for the attempt once it runs again.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn a_core_killed_at_a_launch_write_boundary_sends_one_launch() {
    use mrl_server::modules::scheduler::failpoints;
    for point in ["launch.after_placement", "launch.before_commit"] {
        let w = World::start(false).await;
        failpoints::arm(point, w.org);
        let m = w.agent(1).await;
        let job = w.queue(1).await;
        let attempt = w.running(job).await;
        assert!(!failpoints::take(point, w.org), "{point} was reached");
        assert_eq!(m.script.launches().len(), 1, "{point}");
        assert_eq!(
            w.commands(attempt, "LaunchAttempt").await.len(),
            1,
            "{point}"
        );
        assert_eq!(w.job(job).await.epoch, 1, "{point}");
        w.invariants().await;
    }
}

/// INT-2: a core killed before a cancel commits leaves no command; the next pass sends one.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn a_core_killed_before_a_cancel_commits_sends_it_once() {
    use mrl_server::modules::scheduler::failpoints;
    let w = World::start(false).await;
    let m = w.agent(1).await;
    let job = w.queue(1).await;
    let attempt = w.running(job).await;
    failpoints::arm("cancel.before_commit", w.org);
    let mut tx = w.db.db().begin().await.unwrap();
    let row = JobTransitions::lock(&mut tx, w.org, job)
        .await
        .unwrap()
        .unwrap();
    JobTransitions::request_cancel(&mut tx, &row, "tester")
        .await
        .unwrap();
    tx.commit().await.unwrap();
    w.wait_state(job, "CANCELLED").await;
    assert!(!failpoints::take("cancel.before_commit", w.org), "reached");
    assert_eq!(m.script.cancels().len(), 1);
    assert_eq!(w.commands(attempt, "CancelAttempt").await.len(), 1);
    w.invariants().await;
}

/// INT-4: a launch the machine took but never started ends at once on a reconcile that covers
/// it, and its GPU is freed (no terminal report will ever come).
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn a_reconcile_covering_a_launch_that_never_started_frees_the_gpu() {
    let w = World::start(false).await;
    let mut m = w.agent(1).await;
    m.script
        .silent
        .store(true, std::sync::atomic::Ordering::SeqCst);
    let job = w.queue(1).await;
    w.until("an attempt is placed", || async {
        w.job(job).await.current_attempt_id.is_some()
    })
    .await;
    let attempt = w.job(job).await.current_attempt_id.unwrap();
    w.until("the launch is taken", || async {
        w.commands(attempt, "LaunchAttempt")
            .await
            .iter()
            .any(|(state, _)| state == "COMPLETED")
    })
    .await;
    assert_eq!(w.attempt_state(attempt).await, "PENDING");
    m.restart().await;
    w.wait_attempt(attempt, "KILLED").await;
    w.until("released", || async {
        w.reservations(job).await[0].0 == "RELEASED"
    })
    .await;
    assert!(
        w.events(job).await.iter().all(|e| e != "job.failed"),
        "the job retries"
    );
    w.invariants().await;
}

/// INT-4: a pause that expired while the machine was away is sent again when it is back.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn a_pause_that_expired_while_the_machine_was_away_is_sent_again() {
    let w = World::start(true).await;
    let mut m = w.agent(1).await;
    let job = w.queue(1).await;
    let attempt = w.running(job).await;
    m.disconnect().await;
    let mut tx = w.db.db().begin().await.unwrap();
    let row = JobTransitions::lock(&mut tx, w.org, job)
        .await
        .unwrap()
        .unwrap();
    JobTransitions::apply(
        &mut tx,
        &row,
        JobEvent::RequestPause,
        Owner::Jobs,
        JobChange::default(),
    )
    .await
    .unwrap();
    tx.commit().await.unwrap();
    w.until("the pause is written", || async {
        !w.commands(attempt, "PauseAttempt").await.is_empty()
    })
    .await;
    sqlx::query("UPDATE agent_commands SET state = 'EXPIRED' WHERE attempt_id = $1 AND kind = 'PauseAttempt'")
        .bind(attempt)
        .execute(w.db.pool())
        .await
        .unwrap();
    m.reconnect();
    w.wait_state(job, "PAUSED").await;
    let states: Vec<String> = w
        .commands(attempt, "PauseAttempt")
        .await
        .into_iter()
        .map(|(s, _)| s)
        .collect();
    assert_eq!(states.len(), 2, "{states:?}");
    w.invariants().await;
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL"]
async fn p37_guard_restart_reconciles_disk_stop_before_cancelled_exit() {
    use mrl_proto::agent::v1::{GuardAction, GuardEvent, GuardLevel, GuardSignal};
    let w = World::start(true).await;
    let mut m = w.agent(1).await;
    let job = w
        .queue_with(
            json!({"roles":[{"role":"trainer","replicas":1,"gpu_count":1,"cpu_millis":100,"mem_bytes":1048576}]}),
            Some(w.run().await),
        )
        .await;
    let attempt = w.running(job).await;
    m.disconnect().await;
    let reference = m.script.launches()[0].attempt.clone().unwrap();
    m.script
        .link
        .send_control(Msg::Guard(GuardEvent {
            attempt: Some(reference.clone()),
            signal: GuardSignal::DiskFree as i32,
            level: GuardLevel::Hard as i32,
            action: GuardAction::Pause as i32,
            message: "guard_stop_intent".into(),
            ..Default::default()
        }))
        .unwrap();
    // Only the startup snapshot survives the local cancellation.
    m.script.running.lock().unwrap().clear();
    m.script.publish();
    for _ in 0..2 {
        m.script
            .link
            .send_control(Msg::Reconcile(ReconcileReport {
                attempts: vec![status(
                    &reference,
                    AttemptPhase::Exited,
                    ExitKind::Cancelled,
                    None,
                )],
                commands_through: m.script.link.commands_through(),
                ..Default::default()
            }))
            .unwrap();
    }
    m.reconnect();
    let row = w.wait_state(job, "CANCELLED").await;
    assert_eq!(row.failure_class.as_deref(), Some("SAFETY_HALT"));
    let reason = row.state_reason.unwrap();
    assert_eq!(reason["source"], "GUARD");
    assert_eq!(reason["code"], "MRL-ENV-372");
    assert_eq!(reason["epoch"], reference.fencing_epoch);
    assert_eq!(reason["attempt_id"], reference.attempt_id);
    assert_eq!(w.attempt_state(attempt).await, "KILLED");
    assert_eq!(w.reservations(job).await[0].0, "RELEASED");
    w.invariants().await;
}

async fn safety_pause(w: &World, job: Uuid, attempt: Uuid) -> Value {
    let mut tx = w.db.db().begin().await.unwrap();
    let row = JobTransitions::lock(&mut tx, w.org, job)
        .await
        .unwrap()
        .unwrap();
    let reason = json!({"source":"SAFETY", "code":"MRL-ENV-373", "message":"Detector fired",
        "attempt_id":AttemptId::from_uuid(attempt).to_string(), "epoch":row.epoch, "checkpoint":"save"});
    JobTransitions::apply(
        &mut tx,
        &row,
        JobEvent::RequestPause,
        Owner::Jobs,
        JobChange {
            reason: Some(reason.clone()),
            failure: None,
        },
    )
    .await
    .unwrap();
    tx.commit().await.unwrap();
    reason
}

struct RefuseSafetyPause;

#[async_trait::async_trait]
impl CommandHandler for RefuseSafetyPause {
    async fn handle(&self, _: Command) -> Result<(), Failure> {
        Err(Failure {
            message: "Cannot pause here".into(),
            ..Default::default()
        })
    }
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL"]
async fn p37_safety_pause_unsupported_or_refused_requests_one_save_then_halts() {
    for supported in [false, true] {
        let w = World::start(supported).await;
        let m = w.agent(1).await;
        let job = w
            .queue_with(
                json!({"roles":[{"role":"trainer","replicas":1,"gpu_count":1,"cpu_millis":100,"mem_bytes":1048576}]}),
                Some(w.run().await),
            )
            .await;
        let attempt = w.running(job).await;
        m.script
            .link
            .register("PauseAttempt", Arc::new(RefuseSafetyPause));
        m.script
            .link
            .register("CheckpointAttempt", Arc::new(RefuseSafetyPause));
        let reason = safety_pause(&w, job, attempt).await;
        let row = w.wait_state(job, "FAILED").await;
        assert_eq!(row.failure_class.as_deref(), Some("SAFETY_HALT"));
        let saved = row.state_reason.unwrap();
        for (key, value) in reason.as_object().unwrap() {
            assert_eq!(&saved[key], value);
        }
        assert_eq!(
            w.commands(attempt, "PauseAttempt").await.len(),
            usize::from(supported)
        );
        assert_eq!(w.commands(attempt, "CheckpointAttempt").await.len(), 1);
        assert_eq!(m.script.cancels()[0].reason, "SAFETY");
        assert_eq!(w.reservations(job).await[0].0, "RELEASED");
        assert!(w
            .events(job)
            .await
            .iter()
            .all(|e| e != "job.pause_refused" && e != "job.interrupted"));
        w.invariants().await;
    }
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL"]
async fn p37_safety_pause_lease_expiry_keeps_the_original_attempt_and_never_retries() {
    let w = World::start(true).await;
    let mut m = w.agent(1).await;
    let job = w.queue(1).await;
    let attempt = w.running(job).await;
    m.disconnect().await;
    let reason = safety_pause(&w, job, attempt).await;
    let row = w.wait_state(job, "FAILED").await;
    assert_eq!(row.failure_class.as_deref(), Some("SAFETY_HALT"));
    assert_eq!(row.state_reason, Some(reason));
    assert_eq!(row.epoch, 2);
    assert_eq!(w.attempt_state(attempt).await, "LOST");
    assert_eq!(w.reservations(job).await[0].0, "QUARANTINED");
    w.invariants().await;
}

/// Pause: sent only when the engine says it can pause; otherwise refused at once.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn a_pause_is_delivered_only_when_the_engine_can_pause() {
    for can in [true, false] {
        let w = World::start(can).await;
        let m = w.agent(1).await;
        let job = w.queue(1).await;
        let attempt = w.running(job).await;
        let mut tx = w.db.db().begin().await.unwrap();
        let row = JobTransitions::lock(&mut tx, w.org, job)
            .await
            .unwrap()
            .unwrap();
        JobTransitions::apply(
            &mut tx,
            &row,
            JobEvent::RequestPause,
            Owner::Jobs,
            JobChange::default(),
        )
        .await
        .unwrap();
        tx.commit().await.unwrap();
        if can {
            w.wait_state(job, "PAUSED").await;
            assert_eq!(w.attempt_state(attempt).await, "EXITED_OK");
            assert_eq!(w.reservations(job).await[0].0, "RELEASED");
        } else {
            let row = w.wait_state(job, "RUNNING").await;
            let events = w.events(job).await;
            assert!(
                events.contains(&"job.pause_refused".to_owned()),
                "{events:?}"
            );
            assert!(row.state_reason.unwrap()["message"]
                .as_str()
                .unwrap()
                .contains("can't pause"));
            assert!(w.commands(attempt, "PauseAttempt").await.is_empty());
        }
        let _ = &m;
        w.invariants().await;
    }
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn pause_reaches_each_placed_machine() {
    control_reaches_each_placed_machine("PauseAttempt").await;
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn cancel_reaches_each_placed_machine() {
    control_reaches_each_placed_machine("CancelAttempt").await;
}

async fn control_reaches_each_placed_machine(kind: &str) {
    let w = World::start(true).await;
    let mut trainer = w.agent(1).await;
    let job = w.queue(1).await;
    let attempt = w.running(job).await;
    let mut rollout = w.agent(1).await;
    trainer.disconnect().await;
    rollout.disconnect().await;
    let mut tx = w.db.db().begin().await.unwrap();
    sqlx::query(
        "INSERT INTO attempt_placements (attempt_id, node_id, org_id, node_rank, rank_lo, rank_hi, role)
         VALUES ($1, $2, $3, 1, 1, 1, 'rollout')",
    )
    .bind(attempt)
    .bind(rollout.node)
    .bind(w.org)
    .execute(&mut *tx)
    .await
    .unwrap();
    let row = JobTransitions::lock(&mut tx, w.org, job)
        .await
        .unwrap()
        .unwrap();
    if kind == "CancelAttempt" {
        JobTransitions::request_cancel(&mut tx, &row, "tester")
            .await
            .unwrap();
    } else {
        JobTransitions::apply(
            &mut tx,
            &row,
            JobEvent::RequestPause,
            Owner::Jobs,
            JobChange::default(),
        )
        .await
        .unwrap();
    }
    tx.commit().await.unwrap();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(4);
    let actual = loop {
        let nodes: Vec<Uuid> = sqlx::query_scalar(
            "SELECT DISTINCT node_id FROM agent_commands
             WHERE attempt_id = $1 AND kind = $2 ORDER BY node_id",
        )
        .bind(attempt)
        .bind(kind)
        .fetch_all(w.db.pool())
        .await
        .unwrap();
        if nodes.len() == 2 || tokio::time::Instant::now() >= deadline {
            break nodes;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    };
    let mut expected = [trainer.node, rollout.node];
    expected.sort_unstable();
    assert_eq!(actual, expected, "{kind}");
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn a_machine_exit_keeps_its_peers_hold_until_that_peer_stops() {
    let w = World::start(false).await;
    let trainer = w.agent(1).await;
    let job = w.queue(1).await;
    let attempt = w.running(job).await;
    let rollout = w.agent(1).await;
    let reference = trainer.script.launches()[0].attempt.clone().unwrap();
    add_peer_hold(&w, attempt, rollout.node).await;

    trainer.script.exit(
        attempt,
        ExitKind::Failed,
        Some(FailureClass::InfraTransient),
    );
    w.wait_attempt(attempt, "EXITED_ERROR").await;
    assert_eq!(
        w.reservations(job).await,
        [
            ("RELEASED".into(), trainer.node),
            ("QUARANTINED".into(), rollout.node)
        ]
    );
    rollout.script.send(status(
        &reference,
        AttemptPhase::Exited,
        ExitKind::Cancelled,
        None,
    ));
    w.until("the second machine's reservation is released", || async {
        w.reservations(job).await[1].0 == "RELEASED"
    })
    .await;
    let reports: i64 =
        sqlx::query_scalar("SELECT count(*) FROM scheduler_attempt_reports WHERE attempt_id = $1")
            .bind(attempt)
            .fetch_one(w.db.pool())
            .await
            .unwrap();
    assert_eq!(reports, 2, "each machine sequences its own reports");
    w.invariants().await;
}

async fn add_peer_hold(w: &World, attempt: Uuid, node: Uuid) {
    sqlx::query(
        "INSERT INTO attempt_placements (attempt_id, node_id, org_id, node_rank, rank_lo, rank_hi, role)
         VALUES ($1, $2, $3, 1, 1, 1, 'rollout')",
    )
    .bind(attempt)
    .bind(node)
    .bind(w.org)
    .execute(w.db.pool())
    .await
    .unwrap();
    sqlx::query(
        "INSERT INTO resource_reservations
           (id, org_id, owner_kind, job_id, pool_id, node_id, attempt_id, state, epoch, lease_expires_at)
         SELECT $1, org_id, 'job', job_id, pool_id, $2, attempt_id, 'ACTIVE', epoch, lease_expires_at
           FROM resource_reservations WHERE attempt_id = $3",
    )
    .bind(Uuid::now_v7())
    .bind(node)
    .bind(attempt)
    .execute(w.db.pool())
    .await
    .unwrap();
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn a_live_machine_cannot_renew_its_peers_lease() {
    let w = World::start(false).await;
    let _trainer = w.agent(1).await;
    let job = w.queue(1).await;
    let attempt = w.running(job).await;
    let rollout = w.agent(1).await;
    add_peer_hold(&w, attempt, rollout.node).await;
    sqlx::query(
        "UPDATE resource_reservations SET lease_expires_at = now() - interval '1 minute'
         WHERE attempt_id = $1 AND node_id = $2",
    )
    .bind(attempt)
    .bind(rollout.node)
    .execute(w.db.pool())
    .await
    .unwrap();
    tokio::time::timeout(Duration::from_secs(8), w.wait_attempt(attempt, "LOST"))
        .await
        .expect("the connected trainer should not extend the rollout node's expired hold");
    assert_eq!(w.reservations(job).await[1].0, "QUARANTINED");
    w.invariants().await;
}

/// P35 (A1): two roles share one GPU only when the request opts in (held once, each role
/// gets its own device list); roles pinned to different machines wait for the Link Doctor.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn roles_share_a_gpu_only_when_asked_and_cross_machine_roles_need_the_link_doctor() {
    let w = World::start(false).await;
    let m = w.agent(1).await;
    let other = w.agent(1).await;
    let role = |name: &str, shared: bool, node: Option<Uuid>| {
        let mut r = json!({"role": name, "replicas": 1, "gpu_count": 1,
            "gpu": {"shared": shared}, "cpu_millis": 100, "mem_bytes": 1 << 20});
        if let Some(n) = node {
            r["node_ids"] = json!([mrl_domain::ids::NodeId::from_uuid(n).to_string()]);
        }
        r
    };
    let pinned = |shared| json!({"roles": [role("trainer", shared, Some(m.node)), role("rollout", shared, Some(m.node))]});
    let job = w.queue_with(pinned(true), Some(w.run().await)).await;
    w.running(job).await;
    let devices: i64 = sqlx::query_scalar(
        "SELECT count(*) FROM reservation_devices d JOIN resource_reservations r ON r.id = d.reservation_id
         WHERE r.job_id = $1 AND d.active",
    )
    .bind(job)
    .fetch_one(w.db.pool())
    .await
    .unwrap();
    assert_eq!(devices, 1, "the shared GPU is held once");
    let l = m.script.launches();
    let l = l.last().unwrap();
    let mut masks: Vec<(String, Vec<u32>)> = l
        .roles
        .iter()
        .map(|r| (r.role_id.clone(), r.gpu_indices.clone()))
        .collect();
    masks.sort();
    assert_eq!(
        masks,
        [
            ("rollout".to_owned(), vec![0]),
            ("trainer".to_owned(), vec![0])
        ]
    );
    assert_eq!(l.allocation.as_ref().unwrap().gpu_indices, vec![0]);
    w.invariants().await;

    // Unshared, both on the 1-GPU machine: never fits.
    let apart = w.queue_with(pinned(false), Some(w.run().await)).await;
    w.until("a reason", || async {
        w.job(apart).await.state_reason.is_some()
    })
    .await;
    assert_eq!(
        w.job(apart).await.state_reason.unwrap()["code"],
        "MRL-CAP-210"
    );

    let across = w
        .queue_with(
            json!({"roles": [role("trainer", false, Some(m.node)), role("rollout", false, Some(other.node))]}),
            Some(w.run().await),
        )
        .await;
    w.until("a reason", || async {
        w.job(across).await.state_reason.is_some()
    })
    .await;
    let r = w.job(across).await.state_reason.unwrap();
    assert!(
        r["message"].as_str().unwrap().contains("Link Doctor"),
        "{r}"
    );
    assert!(other.script.launches().is_empty());
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn trusted_link_launches_each_machine_and_waits_for_both_to_prepare() {
    let w = World::start(false).await;
    let trainer = w.agent(1).await;
    let rollout = w.agent(1).await;
    let delayed = Arc::new(DelayedCommand {
        entered: tokio::sync::Notify::new(),
        resume: tokio::sync::Notify::new(),
        handler: Handler(rollout.script.clone()),
    });
    rollout
        .script
        .link
        .register("StartAttempt", delayed.clone());
    let run = w.run().await;
    seed_grant(&w, run, "hf_hub", "env").await;
    let role = |name, node| {
        json!({
            "role": name, "replicas": 1, "gpu_count": 1, "cpu_millis": 100,
            "mem_bytes": 1 << 20, "node_ids": [mrl_domain::ids::NodeId::from_uuid(node)]
        })
    };
    let job = w
        .queue_with(
            json!({"roles":[role("trainer",trainer.node), role("rollout",rollout.node)]}),
            Some(run),
        )
        .await;
    w.until("waiting for a Link Doctor result", || async {
        w.job(job).await.state_reason.as_ref().is_some_and(|r| {
            r["message"]
                .as_str()
                .is_some_and(|message| message.contains("Link Doctor"))
        })
    })
    .await;
    sqlx::query(
        r#"INSERT INTO link_checks
          (id,org_id,project_id,node_a,node_b,address,port,state,job_a,side_a,result,created_by,finished_at)
         SELECT $1,org_id,$2,$3,$4,'192.0.2.10',8000,'DONE',$5,
                '{"role":"listen","connected":true,"peer":"192.0.2.11"}',
                '{"ready":true,"method":"tcp"}','test',now()
           FROM compute_pools WHERE id=$6"#,
    )
    .bind(Uuid::now_v7()).bind(w.project).bind(rollout.node).bind(trainer.node).bind(job).bind(w.pool)
    .execute(w.db.pool()).await.unwrap();
    w.until("each machine receives its launch", || async {
        !trainer.script.launches().is_empty() && !rollout.script.launches().is_empty()
    })
    .await;
    let trainer_launch = trainer.script.launches().remove(0);
    let rollout_launch = rollout.script.launches().remove(0);
    assert_eq!(trainer_launch.attempt, rollout_launch.attempt);
    let reference = trainer_launch.attempt.clone().unwrap();
    for (launch, expected) in [(&trainer_launch, "trainer"), (&rollout_launch, "rollout")] {
        assert!(launch.barrier);
        assert_eq!(launch.roles.len(), 1);
        assert_eq!(launch.roles[0].role_id, expected);
        let allocation = launch.allocation.as_ref().unwrap();
        assert_eq!(allocation.role_endpoints["rollout"], "192.0.2.10:8000");
        assert_eq!(allocation.role_endpoints["rollout_peer_ip"], "192.0.2.11");
    }
    assert_eq!(w.reservations(job).await.len(), 2);
    let attempt = AttemptId::from_str(&reference.attempt_id)
        .unwrap()
        .as_uuid();
    let credential_nodes: Vec<Uuid> = sqlx::query_scalar(
        "SELECT node_id FROM agent_commands WHERE attempt_id=$1 AND kind='UpdateCredentials'",
    )
    .bind(attempt)
    .fetch_all(w.db.pool())
    .await
    .unwrap();
    assert_eq!(credential_nodes, [trainer.node]);
    let prepared = || async {
        sqlx::query_scalar::<_, i64>(
            "SELECT count(*) FROM scheduler_attempt_reports WHERE attempt_id=$1 AND prepared",
        )
        .bind(attempt)
        .fetch_one(w.db.pool())
        .await
        .unwrap()
    };
    trainer.script.send(status(
        &reference,
        AttemptPhase::Prepared,
        ExitKind::Unspecified,
        None,
    ));
    w.until("trainer is prepared", || async { prepared().await == 1 })
        .await;
    assert_eq!(w.job(job).await.state, "PREPARING");
    let start_count = || async {
        sqlx::query_scalar::<_, i64>(
            "SELECT count(*) FROM agent_commands WHERE attempt_id=$1 AND kind='StartAttempt'",
        )
        .bind(attempt)
        .fetch_one(w.db.pool())
        .await
        .unwrap()
    };
    assert_eq!(start_count().await, 0);
    rollout.script.send(status(
        &reference,
        AttemptPhase::Prepared,
        ExitKind::Unspecified,
        None,
    ));
    tokio::time::timeout(WAIT, delayed.entered.notified())
        .await
        .unwrap();
    assert_eq!(
        start_count().await,
        1,
        "trainer release waits for rollout acceptance"
    );
    assert_eq!(w.job(job).await.state, "PREPARING");
    delayed.resume.notify_one();
    assert_eq!(w.running(job).await, attempt);
    assert_eq!(start_count().await, 2);
    rollout.script.send(status(
        &reference,
        AttemptPhase::Exited,
        ExitKind::Completed,
        None,
    ));
    w.wait_attempt(attempt, "LOST").await;
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL"]
async fn exhausted_policy_versions_end_the_attempt_before_launch() {
    let w = World::start(false).await;
    let _machine = w.agent(2).await;
    let resources = json!({"roles": [{"role":"trainer","replicas":1,"gpu_count":1,
        "cpu_millis":100,"mem_bytes":1 << 20}]});
    let parent = w.run().await;
    let parent_job = w.queue_with(resources.clone(), Some(parent)).await;
    let parent_attempt = w.running(parent_job).await;
    let checkpoint = Uuid::now_v7();
    sqlx::query("INSERT INTO checkpoints
        (id,org_id,storage_org,run_id,job_id,attempt_id,attempt_epoch,global_step,policy_version,kind,layout,state)
        VALUES ($1,$2,'local',$3,$4,$5,1,10,$6,'full_resume','hf-trainer-v1','COMMITTED')")
        .bind(checkpoint).bind(w.org).bind(parent).bind(parent_job).bind(parent_attempt)
        .bind(i64::MAX - 1).execute(w.db.pool()).await.unwrap();
    w.db.seed(&format!(
        "UPDATE checkpoints SET hf_resume_files=ARRAY['model.safetensors'] WHERE id='{checkpoint}';
         INSERT INTO checkpoint_files (checkpoint_id,org_id,path,role,object_key,sha256,size_bytes)
         SELECT '{checkpoint}', '{}', path, role, path, decode(repeat('00',32),'hex'), 1
         FROM (VALUES ('model.safetensors','weights'), ('optimizer.pt','optimizer'),
           ('scheduler.pt','scheduler'), ('rng_state.pth','rng'),
           ('trainer_state.json','trainer_state')) f(path,role);",
        w.org
    ))
    .await;
    let run = w.run().await;
    sqlx::query("UPDATE runs SET parent_checkpoint_id=$2 WHERE id=$1")
        .bind(run)
        .bind(checkpoint)
        .execute(w.db.pool())
        .await
        .unwrap();

    let job = w.queue_with(resources, Some(run)).await;
    let failed = w.wait_state(job, "FAILED").await;
    assert_eq!(failed.failure_class.as_deref(), Some("USER_CONFIG"));
    let attempt: Uuid = sqlx::query_scalar("SELECT id FROM job_attempts WHERE job_id=$1")
        .bind(job)
        .fetch_one(w.db.pool())
        .await
        .unwrap();
    assert!(w.commands(attempt, "LaunchAttempt").await.is_empty());
    assert_eq!(w.reservations(job).await[0].0, "RELEASED");
}

/// A job no machine can run stays QUEUED with a plain reason; GET /queue shows its position.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn unsatisfiable_jobs_wait_with_a_reason_and_the_queue_shows_them() {
    let w = World::start(false).await;
    let _m = w.agent(1).await;
    let busy = w.queue(1).await;
    w.running(busy).await;
    let waits = w.queue(1).await;
    let never = w.queue(9).await;
    w.until("both reasons", || async {
        w.job(waits).await.state_reason.is_some() && w.job(never).await.state_reason.is_some()
    })
    .await;
    let r = w.job(waits).await.state_reason.unwrap();
    assert_eq!(r["code"], "MRL-QUOTA-210", "{r}");
    let r = w.job(never).await.state_reason.unwrap();
    assert_eq!(r["code"], "MRL-CAP-210", "{r}");
    assert!(r["message"].as_str().unwrap().contains("9 GPU(s)"), "{r}");

    let q = w
        .get(&format!("/api/v1/queue?pool={}", PoolId::from_uuid(w.pool)))
        .await;
    assert_eq!(q.status, 200, "{}", q.text());
    let q = q.json();
    assert_eq!(q["total"], 2);
    assert_eq!(q["jobs"][0]["job_id"], JobId::from_uuid(waits).to_string());
    assert_eq!(q["jobs"][0]["position"], 1);
    assert_eq!(q["jobs"][1]["reason_code"], "MRL-CAP-210");
    let missing = w
        .get(&format!("/api/v1/queue?pool={}", PoolId::new()))
        .await;
    assert_eq!(missing.status, 404);
    let bad = w.get("/api/v1/queue?pool=nope").await;
    assert_eq!(bad.status, 422);
    w.invariants().await;
}

/// `one_holder_per_gpu` refuses a forced second holder of a GPU.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn one_holder_per_gpu_refuses_a_forced_double_allocation() {
    let w = World::start(false).await;
    let _m = w.agent(1).await;
    let job = w.queue(1).await;
    w.running(job).await;
    let r = sqlx::query(
        "WITH g AS (SELECT gpu_device_id FROM reservation_devices WHERE active LIMIT 1),
              r AS (INSERT INTO resource_reservations (id, org_id, owner_kind, deployment_revision_id,
                      pool_id, node_id, state, epoch, lease_expires_at)
                    SELECT $1, $2, 'deployment', $3, pool_id, node_id, 'HELD', 0, now() + interval '1 hour'
                    FROM resource_reservations WHERE job_id = $4 RETURNING id)
         INSERT INTO reservation_devices (reservation_id, gpu_device_id) SELECT r.id, g.gpu_device_id FROM r, g",
    )
    .bind(Uuid::now_v7())
    .bind(w.org)
    .bind(Uuid::now_v7())
    .bind(job)
    .execute(w.db.pool())
    .await;
    let e = r.expect_err("a second live holder of one GPU");
    assert!(e.to_string().contains("one_holder_per_gpu"), "{e}");
    w.invariants().await;
}

/// A cross-machine attempt can hold both machines, with one usable hold per node.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn a_job_can_hold_a_reservation_per_machine() {
    let w = World::start(false).await;
    let trainer = w.agent(1).await;
    let job = w.queue(1).await;
    let attempt = w.running(job).await;
    let rollout = w.agent(1).await;
    let insert = |node| {
        sqlx::query(
            "INSERT INTO resource_reservations
               (id, org_id, owner_kind, job_id, pool_id, node_id, state, epoch, lease_expires_at)
             SELECT $1, org_id, 'job', job_id, pool_id, $2, 'HELD', epoch, lease_expires_at
               FROM resource_reservations WHERE attempt_id = $3",
        )
        .bind(Uuid::now_v7())
        .bind(node)
        .bind(attempt)
    };
    assert_eq!(
        insert(rollout.node)
            .execute(w.db.pool())
            .await
            .unwrap()
            .rows_affected(),
        1
    );
    let error = insert(trainer.node).execute(w.db.pool()).await.unwrap_err();
    assert_eq!(
        error.as_database_error().and_then(|e| e.constraint()),
        Some("one_usable_reservation_per_job")
    );
}

/// The generic reserve/release, for a deployment owner: holds GPUs and CPU/memory counters,
/// is fenced by its epoch, and gives everything back.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn a_deployment_reserves_and_releases_through_the_scheduler() {
    let w = World::start(false).await;
    let m = w.agent(2).await;
    let demand = Demand::from_request(
        &json!({"roles": [{"role": "service", "replicas": 1, "gpu_count": 2,
        "cpu_millis": 500, "mem_bytes": 1 << 20}]}),
    )
    .unwrap();
    let req = ReservationRequest {
        request_id: Uuid::now_v7(),
        owner: ReservationOwner::Deployment(mrl_domain::ids::DeploymentId::new()),
        org_id: w.org,
        pool_id: w.pool,
        demand: demand.clone(),
        epoch: 7,
        lease: Some(Duration::from_secs(600)),
    };
    let held = match w.sched.reserve(&req).await.unwrap() {
        Reserved::Held(r) => r,
        other => panic!("{other:?}"),
    };
    assert_eq!(
        (held.state.as_str(), held.node_id, held.cpu_millis),
        ("HELD", m.node, 500)
    );
    assert_eq!(
        w.sched.reserve(&req).await.unwrap(),
        Reserved::Held(held.clone())
    );
    let other = ReservationRequest {
        request_id: Uuid::now_v7(),
        ..req.clone()
    };
    assert!(matches!(
        w.sched.reserve(&other).await.unwrap(),
        Reserved::Busy(_)
    ));
    let mut changed = req.clone();
    changed.demand.roles[0].gpu_count = 1;
    assert!(w.sched.reserve(&changed).await.is_err());
    let job = w.queue(1).await;
    w.until("the job waits", || async {
        w.job(job).await.state_reason.is_some()
    })
    .await;
    assert_eq!(w.job(job).await.state, "QUEUED");
    w.invariants().await;
    assert!(w
        .sched
        .release(Uuid::now_v7(), held.id, 7, "wrong org")
        .await
        .is_err());
    assert!(w
        .sched
        .renew(Uuid::now_v7(), held.id, 7, Duration::from_secs(60))
        .await
        .is_err());
    // An older epoch can't touch it.
    let stale = w
        .sched
        .release(w.org, held.id, 6, "test")
        .await
        .unwrap_err();
    assert!(stale.to_string().contains("MRL-CONFLICT-210"), "{stale}");
    w.sched
        .renew(w.org, held.id, 7, Duration::from_secs(60))
        .await
        .unwrap();
    let gone = w.sched.release(w.org, held.id, 7, "done").await.unwrap();
    assert_eq!(
        w.sched.reserve(&req).await.unwrap(),
        Reserved::Ended(Box::new(gone.clone()))
    );
    assert_eq!(gone.state, "EXPIRED", "a hold never activated expires");
    let active: i64 = sqlx::query_scalar(
        "SELECT count(*) FROM reservation_devices WHERE reservation_id = $1 AND active",
    )
    .bind(held.id)
    .fetch_one(w.db.pool())
    .await
    .unwrap();
    assert_eq!(active, 0);
    w.running(job).await;
    w.invariants().await;
}

// An impossible first page cannot hide a later fitting job. The agent's actual
// wire decoder must keep the helper's GPU list empty.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn queue_backfills_a_mixed_cpu_gpu_job() {
    let w = World::start(false).await;
    let m = w.agent(1).await;
    let first = w.queue(2).await;
    let mixed = w.queue_with(
        json!({"roles": [
            {"role": "trainer", "replicas": 1, "gpu_count": 1, "cpu_millis": 100, "mem_bytes": 1024},
            {"role": "service", "replicas": 1, "gpu_count": 0, "cpu_millis": 100, "mem_bytes": 1024}
        ]}),
        None,
    ).await;
    w.running(mixed).await;
    assert_eq!(w.job(first).await.state, "QUEUED");
    let launches = m.script.launches();
    let dir = tempfile::tempdir().unwrap();
    let spec =
        mrl_agent::attempts::spec::AttemptSpec::from_launch(&launches[0], &[], dir.path()).unwrap();
    assert_eq!(
        spec.roles
            .iter()
            .find(|r| r.kind == "trainer")
            .unwrap()
            .gpus,
        [0]
    );
    assert!(spec
        .roles
        .iter()
        .find(|r| r.kind == "service")
        .unwrap()
        .gpus
        .is_empty());
    let audits: i64 = sqlx::query_scalar(
        "SELECT count(*) FROM audit_events WHERE actor = 'system:scheduler'
           AND target = $1 AND action IN ('scheduler.place','scheduler.attempt_status')",
    )
    .bind(JobId::from_uuid(mixed).to_string())
    .fetch_one(w.db.pool())
    .await
    .unwrap();
    assert!(audits >= 2);
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn queue_does_not_count_hidden_jobs() {
    let mut w = World::start(false).await;
    let visible_project = w.project;
    w.project = HIDDEN_PROJECT;
    let hidden = w.queue(9).await;
    w.project = visible_project;
    let visible = w.queue(9).await;
    assert_ne!(hidden, visible);
    let q = w
        .get(&format!(
            "/api/v1/queue?pool={}&limit=1",
            PoolId::from_uuid(w.pool)
        ))
        .await;
    assert_eq!(q.status, 200, "{}", q.text());
    let q = q.json();
    assert_eq!(q["total"], 1);
    assert_eq!(
        q["jobs"][0]["job_id"],
        JobId::from_uuid(visible).to_string()
    );
    assert_eq!(q["jobs"][0]["position"], 1);
}

struct DelayedCommand {
    entered: tokio::sync::Notify,
    resume: tokio::sync::Notify,
    handler: Handler,
}

#[async_trait::async_trait]
impl CommandHandler for DelayedCommand {
    async fn handle(&self, command: Command) -> Result<(), Failure> {
        self.entered.notify_one();
        self.resume.notified().await;
        self.handler.handle(command).await
    }
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn delayed_launch_keeps_its_gpu_after_a_cancel_refusal() {
    let w = World::start(false).await;
    let m = w.agent(1).await;
    let launch = Arc::new(DelayedCommand {
        entered: tokio::sync::Notify::new(),
        resume: tokio::sync::Notify::new(),
        handler: Handler(m.script.clone()),
    });
    m.script.link.register("LaunchAttempt", launch.clone());
    let job = w.queue(1).await;
    tokio::time::timeout(WAIT, launch.entered.notified())
        .await
        .unwrap();
    let attempt = w.job(job).await.current_attempt_id.unwrap();
    w.until("the launch has reached the agent", || async {
        w.commands(attempt, "LaunchAttempt").await[0].0 == "RECEIVED"
    })
    .await;
    let mut tx = w.db.db().begin().await.unwrap();
    let row = JobTransitions::lock(&mut tx, w.org, job)
        .await
        .unwrap()
        .unwrap();
    JobTransitions::request_cancel(&mut tx, &row, "tester")
        .await
        .unwrap();
    tx.commit().await.unwrap();
    w.until("the first cancel was refused", || async {
        w.commands(attempt, "CancelAttempt")
            .await
            .iter()
            .any(|c| c.0 == "FAILED")
    })
    .await;
    let next = w.queue(1).await;
    w.until("the second job waits for the held GPU", || async {
        w.job(next).await.state_reason.is_some()
    })
    .await;
    assert_eq!(w.job(job).await.state, "CANCELLING");
    assert_eq!(w.job(next).await.state, "QUEUED");
    assert_eq!(w.reservations(job).await[0].0, "RELEASING");
    m.script
        .link
        .register("LaunchAttempt", Arc::new(Handler(m.script.clone())));
    launch.resume.notify_one();
    w.wait_state(job, "CANCELLED").await;
    w.running(next).await;
    w.invariants().await;
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn launch_waits_for_the_staging_result() {
    let w = World::start(false).await;
    let m = w.agent(1).await;
    let stage = Arc::new(DelayedCommand {
        entered: tokio::sync::Notify::new(),
        resume: tokio::sync::Notify::new(),
        handler: Handler(m.script.clone()),
    });
    m.script.link.register("StageArtifacts", stage.clone());
    let job = w.queue_with(json!({
        "stage_fixture": true,
        "roles": [{"role": "trainer", "replicas": 1, "gpu_count": 1, "cpu_millis": 100, "mem_bytes": 1024}]
    }), None).await;
    tokio::time::timeout(WAIT, stage.entered.notified())
        .await
        .unwrap();
    let attempt = w.job(job).await.current_attempt_id.unwrap();
    tokio::time::sleep(Duration::from_millis(1500)).await;
    assert!(w.commands(attempt, "LaunchAttempt").await.is_empty());
    stage.resume.notify_one();
    w.running(job).await;
    assert_eq!(w.commands(attempt, "LaunchAttempt").await.len(), 1);
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn a_completed_stage_past_its_deadline_cannot_launch() {
    let w = World::start(false).await;
    let m = w.agent(1).await;
    let stage = Arc::new(DelayedCommand {
        entered: tokio::sync::Notify::new(),
        resume: tokio::sync::Notify::new(),
        handler: Handler(m.script.clone()),
    });
    m.script.link.register("StageArtifacts", stage.clone());
    let job = w.queue_with(json!({
        "stage_fixture": true,
        "roles": [{"role": "trainer", "replicas": 1, "gpu_count": 1, "cpu_millis": 100, "mem_bytes": 1024}]
    }), None).await;
    tokio::time::timeout(WAIT, stage.entered.notified())
        .await
        .unwrap();
    let attempt = w.job(job).await.current_attempt_id.unwrap();
    sqlx::query("UPDATE agent_commands SET state = 'COMPLETED', result = jsonb_build_object('accepted', true), deadline_at = now() - interval '1 second', not_after = now() - interval '1 second' WHERE attempt_id = $1 AND kind = 'StageArtifacts'")
        .bind(attempt).execute(w.db.pool()).await.unwrap();
    w.wait_attempt(attempt, "KILLED").await;
    assert!(w.commands(attempt, "LaunchAttempt").await.is_empty());
    stage.resume.notify_one();
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn reconcile_frees_a_lost_cancelling_attempt() {
    let w = World::start(false).await;
    let mut m = w.agent(1).await;
    let job = w.queue(1).await;
    let attempt = w.running(job).await;
    m.disconnect().await;
    let mut tx = w.db.db().begin().await.unwrap();
    let row = JobTransitions::lock(&mut tx, w.org, job)
        .await
        .unwrap()
        .unwrap();
    JobTransitions::request_cancel(&mut tx, &row, "tester")
        .await
        .unwrap();
    tx.commit().await.unwrap();
    w.until("the reservation begins releasing", || async {
        w.reservations(job).await[0].0 == "RELEASING"
    })
    .await;
    w.wait_attempt(attempt, "LOST").await;
    m.script.running.lock().unwrap().clear();
    m.script.publish();
    m.script.report();
    m.reconnect();
    w.until("the reconciled reservation was released", || async {
        w.reservations(job).await[0].0 == "RELEASED"
    })
    .await;
    w.wait_state(job, "CANCELLED").await;
    w.invariants().await;
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL and uv (just test-integration)"]
async fn real_worker_survives_readoption_and_a_kill_retries() {
    use mrl_agent::attempts::record::{AttemptRecord, ProcIdentity};
    use mrl_agent::attempts::service::AttemptsService;
    use mrl_agent::registry::AgentService;
    use tokio_util::sync::CancellationToken;

    if mrl_agent::envs::which("uv").is_none() {
        assert!(
            std::env::var_os("MRL_TEST_ATTEMPTS_REQUIRED").is_none(),
            "uv is required"
        );
        return;
    }
    let w = World::start(false).await;
    let m = w.agent(0).await;
    let ctx = &m.agent.ctx;
    let repo = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap();
    let hash = mrl_storage::sha256_hex(&std::fs::read(repo.join("uv.lock")).unwrap());
    let runtimes = ctx.state.root().join("runtimes");
    std::fs::create_dir_all(&runtimes).unwrap();
    std::os::unix::fs::symlink(&repo, runtimes.join(format!("uv-sha256-{hash}"))).unwrap();

    let start_service = || {
        let stop = CancellationToken::new();
        let task = tokio::spawn({
            let ctx = ctx.clone();
            let stop = stop.clone();
            async move { AttemptsService::new().run(ctx, stop).await }
        });
        (stop, task)
    };
    let reconcile_seq = || async {
        sqlx::query_scalar::<_, i64>("SELECT seq FROM scheduler_node_reconciles WHERE node_id = $1")
            .bind(m.node)
            .fetch_optional(w.db.pool())
            .await
            .unwrap()
            .unwrap_or(0)
    };
    let (stop, service) = start_service();
    w.until("the real attempt runtime is ready", || async {
        reconcile_seq().await > 0
    })
    .await;
    let job = w.queue_with(json!({
        "runtime_fixture": format!("uv:sha256:{hash}"),
        "roles": [{"role": "trainer", "replicas": 1, "gpu_count": 0, "cpu_millis": 100, "mem_bytes": 1024}]
    }), None).await;
    let first = w.running(job).await;
    let dir = ctx.state.job_dir(&AttemptId::from_uuid(first).to_string());
    let worker = || {
        AttemptRecord::load(&dir).unwrap().unwrap().workers[0]
            .identity
            .clone()
    };
    let identity = worker();
    stop.cancel();
    service.await.unwrap().unwrap();

    let before = reconcile_seq().await;
    let (stop, service) = start_service();
    w.until("the restarted attempt runtime reconciled", || async {
        reconcile_seq().await > before
    })
    .await;
    assert_eq!(worker(), identity);
    assert_eq!(w.job(job).await.current_attempt_id, Some(first));
    assert_eq!(w.attempt_state(first).await, "RUNNING");
    let ProcIdentity::Pid { pid, .. } = identity else {
        panic!("expected a process worker")
    };
    assert!(std::process::Command::new("kill")
        .args(["-KILL", &pid.to_string()])
        .status()
        .unwrap()
        .success());
    w.until("a fresh attempt runs after the worker kill", || async {
        let row = w.job(job).await;
        row.state == "RUNNING" && row.current_attempt_id != Some(first)
    })
    .await;
    let row = w.job(job).await;
    assert_eq!(row.epoch, 2);
    assert_eq!(row.retries_used["HARNESS_ERROR"], 1);
    assert_eq!(w.attempt_state(first).await, "EXITED_ERROR");

    let mut tx = w.db.db().begin().await.unwrap();
    let row = JobTransitions::lock(&mut tx, w.org, job)
        .await
        .unwrap()
        .unwrap();
    JobTransitions::request_cancel(&mut tx, &row, "tester")
        .await
        .unwrap();
    tx.commit().await.unwrap();
    w.wait_state(job, "CANCELLED").await;
    stop.cancel();
    service.await.unwrap().unwrap();
    w.invariants().await;
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn the_reaper_keeps_a_hold_renewed_while_it_waits_for_the_lock() {
    let w = World::start(false).await;
    let _m = w.agent(1).await;
    let req = ReservationRequest {
        request_id: Uuid::now_v7(),
        owner: ReservationOwner::Deployment(mrl_domain::ids::DeploymentId::new()),
        org_id: w.org,
        pool_id: w.pool,
        demand: Demand::from_request(&json!({"roles": [{
            "role": "service", "replicas": 1, "gpu_count": 1, "cpu_millis": 100, "mem_bytes": 1024
        }]}))
        .unwrap(),
        epoch: 1,
        lease: Some(Duration::from_secs(600)),
    };
    assert!(matches!(
        w.sched.reserve(&req).await.unwrap(),
        Reserved::Held(_)
    ));
    sqlx::query("UPDATE resource_reservations SET lease_expires_at = clock_timestamp() + interval '2 seconds' WHERE id = $1")
        .bind(req.request_id).execute(w.db.pool()).await.unwrap();
    let mut tx = w.db.db().begin().await.unwrap();
    sqlx::query("SELECT id FROM resource_reservations WHERE id = $1 FOR UPDATE")
        .bind(req.request_id)
        .execute(&mut *tx)
        .await
        .unwrap();
    let reaper_waiting = || async {
        sqlx::query_scalar::<_, bool>(
            "SELECT EXISTS (SELECT 1 FROM pg_stat_activity
             WHERE datname = current_database() AND wait_event_type = 'Lock'
               AND query LIKE '%resource_reservations WHERE id = $1%' AND query LIKE '%FOR UPDATE%')",
        )
        .fetch_one(w.db.pool()).await.unwrap()
    };
    w.until("the reaper sees the expired hold and waits", reaper_waiting)
        .await;
    sqlx::query("UPDATE resource_reservations SET lease_expires_at = clock_timestamp() + interval '5 minutes' WHERE id = $1")
        .bind(req.request_id).execute(&mut *tx).await.unwrap();
    tx.commit().await.unwrap();
    w.until("the reaper releases the row lock", || async {
        !reaper_waiting().await
    })
    .await;
    assert!(matches!(w.sched.reserve(&req).await.unwrap(), Reserved::Held(r) if r.state == "HELD"));
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn launch_carries_download_tickets_and_granted_secrets() {
    use mrl_proto::agent::v1::{StageArtifacts, UpdateCredentials};
    use prost::Message;
    let w = World::start_for_org(false, Uuid::nil()).await;
    let m = w.agent(1).await;
    let bytes = b"fake weights";
    let sha = sha256_hex(bytes);
    let upload = w
        .post(
            "/api/v1/uploads",
            json!({
                "filename": "weights.bin", "sha256": sha, "size": bytes.len()
            }),
        )
        .await;
    assert_eq!(upload.status, 201, "{}", upload.text());
    let up = upload.json()["id"].as_str().unwrap().to_owned();
    let headers = [
        (LAUNCH_SECRET_HEADER, TEST_SECRET),
        ("content-type", "application/json"),
    ];
    let part = w
        .server()
        .request(
            Method::PUT,
            &format!("/api/v1/uploads/{up}/parts/0"),
            &headers,
            Body::from(bytes.as_slice()),
        )
        .await;
    assert_eq!(part.status, 200, "{}", part.text());
    let complete = w
        .post(&format!("/api/v1/uploads/{up}:complete"), json!({}))
        .await;
    assert_eq!(complete.status, 200, "{}", complete.text());
    let artifact = w.post("/api/v1/artifacts", json!({
        "name": "launch-model",
        "manifest": {"schema_version": "artifact-manifest/v1", "kind": "model",
            "created_at": "2026-11-16T00:00:00Z",
            "files": [{"path": "weights.bin", "size": bytes.len(), "sha256": sha, "role": "weights"}]},
        "uploads": {"weights.bin": up},
    })).await;
    assert_eq!(artifact.status, 201, "{}", artifact.text());
    let artifact = artifact.json()["id"].as_str().unwrap().to_owned();
    let secret = w
        .post(
            "/api/v1/secrets",
            json!({
                "name": "hf_hub", "kind": "hf_token", "allowed_uses": ["run"]
            }),
        )
        .await;
    assert_eq!(secret.status, 201, "{}", secret.text());
    let secret = secret.json()["id"].as_str().unwrap().to_owned();
    let value = w
        .server()
        .request(
            Method::PUT,
            &format!("/api/v1/secrets/{secret}/value"),
            &headers,
            Body::from(r#"{"value":"canary-7f3a"}"#),
        )
        .await;
    assert!(matches!(value.status, 200 | 204), "{}", value.text());
    let project = mrl_domain::ids::ProjectId::from_uuid(w.project);
    let body = json!({
        "name": "with-inputs", "algorithm_id": "sft",
        "base_model_version_id": mrl_domain::ids::ModelVersionId::new().to_string(),
        "artifact_inputs": [{"artifact_id": artifact, "path": "weights.bin", "name": "model.bin"}],
        "secret_ids": [secret],
        "resources": {"roles": [{"role": "trainer", "replicas": 1, "gpu_count": 1,
            "cpu_millis": 100, "mem_bytes": 1024}]},
    });
    let run = w
        .server()
        .request(
            Method::POST,
            &format!("/api/v1/projects/{project}/runs"),
            &[
                (LAUNCH_SECRET_HEADER, TEST_SECRET),
                ("content-type", "application/json"),
                ("idempotency-key", "submitted-with-artifact-and-grant"),
            ],
            Body::from(body.to_string()),
        )
        .await;
    assert_eq!(run.status, 201, "{}", run.text());
    let job = JobId::from_str(run.json()["job_id"].as_str().unwrap())
        .unwrap()
        .as_uuid();
    let attempt = w.running(job).await;

    // The staged input carries a ticket the transfer endpoint honours.
    let stage = m
        .script
        .seen
        .lock()
        .unwrap()
        .iter()
        .find_map(|c| match &c.kind {
            Some(Kind::StageArtifacts(s)) => Some(s.clone()),
            _ => None,
        })
        .unwrap_or_else(StageArtifacts::default);
    let item = &stage.items[0];
    assert_eq!(
        (
            item.name.as_str(),
            item.sha256.as_str(),
            item.size,
            item.local_path.as_str()
        ),
        ("model.bin", sha.as_str(), bytes.len() as u64, "model.bin")
    );
    let dir = tempfile::tempdir().unwrap();
    let secret_file = dir.path().join("launch-secret");
    std::fs::write(&secret_file, TEST_SECRET).unwrap();
    let agent_input = mrl_agent::attempts::spec::AttemptSpec::from_launch(
        &m.script.launches()[0],
        &stage.items,
        dir.path(),
    )
    .unwrap();
    let ticket = agent_input.inputs[0].ticket().unwrap();
    let client = mrl_agent::transfer::TransferClient::new(&mrl_agent::config::TransferConfig {
        server_url: Some(format!("http://{}", w.server().api())),
        server_launch_secret_file: Some(secret_file),
        ..Default::default()
    })
    .unwrap();
    let dest = dir.path().join("downloaded-model.bin");
    client.download(&ticket, &dest, Some(&sha)).await.unwrap();
    assert_eq!(std::fs::read(dest).unwrap(), bytes);

    // The granted secret reached the agent, before the launch.
    let seen = m.script.seen.lock().unwrap().clone();
    let creds = seen
        .iter()
        .position(|c| matches!(c.kind, Some(Kind::UpdateCredentials(_))))
        .unwrap();
    let launch = seen
        .iter()
        .position(|c| matches!(c.kind, Some(Kind::LaunchAttempt(_))))
        .unwrap();
    assert!(creds < launch);
    let Some(Kind::UpdateCredentials(UpdateCredentials { credentials, .. })) =
        seen[creds].kind.clone()
    else {
        unreachable!()
    };
    assert_eq!(credentials.len(), 1);
    assert_eq!(credentials[0].name, "hf_hub");
    assert_eq!(credentials[0].value, b"canary-7f3a");

    // Once delivered, the value is gone from the database.
    w.until("the delivered credentials are scrubbed", || async {
        w.commands(attempt, "UpdateCredentials")
            .await
            .iter()
            .all(|(state, payload)| state == "COMPLETED" && payload.is_empty())
    })
    .await;
    let leaked: i64 = sqlx::query_scalar(
        "SELECT count(*) FROM agent_commands WHERE position('canary-7f3a'::bytea IN payload) > 0",
    )
    .fetch_one(w.db.pool())
    .await
    .unwrap();
    assert_eq!(leaked, 0);
    assert!(mrl_proto::agent::v1::Command::decode(&[][..]).is_ok());

    let audited: Vec<String> = sqlx::query_scalar(
        "SELECT action FROM audit_events
         WHERE action IN ('transfer.ticket_issued', 'scheduler.credentials_sent') ORDER BY action",
    )
    .fetch_all(w.db.pool())
    .await
    .unwrap();
    assert_eq!(
        audited,
        ["scheduler.credentials_sent", "transfer.ticket_issued"]
    );
    w.invariants().await;
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn a_missing_secret_value_fails_the_launch_as_user_config() {
    let w = World::start(false).await;
    let _m = w.agent(1).await;
    let run = w.run().await;
    let secret = Uuid::now_v7();
    let org = mrl_domain::ids::OrgId::from_uuid(w.org).to_string();
    sqlx::query(
        "INSERT INTO secrets_metadata (id, org_id, name, backend, ref, kind, allowed_uses, created_by)
         VALUES ($1, $2, 'hf_hub', 'secret_store', 'mrl.secret.unset', 'hf_token', '{run}', 't')",
    )
    .bind(secret)
    .bind(&org)
    .execute(w.db.pool())
    .await
    .unwrap();
    sqlx::query("INSERT INTO run_secret_grants (run_id, secret_id, mount) VALUES ($1, $2, 'env')")
        .bind(run)
        .bind(secret)
        .execute(w.db.pool())
        .await
        .unwrap();
    let job = w
        .queue_with(
            json!({"roles": [{"role": "trainer", "replicas": 1, "gpu_count": 1, "cpu_millis": 100, "mem_bytes": 1024}]}),
            Some(run),
        )
        .await;
    let row = w.wait_state(job, "FAILED").await;
    assert_eq!(row.failure_class.as_deref(), Some("USER_CONFIG"));
    let attempt = row.current_attempt_id.unwrap();
    assert!(w.commands(attempt, "LaunchAttempt").await.is_empty());
    assert!(w.commands(attempt, "UpdateCredentials").await.is_empty());
    assert!(w.reservations(job).await.iter().all(|r| r.0 == "RELEASED"));
    w.invariants().await;
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn queue_hides_a_foreign_pool() {
    use crate::supabase::core::{Auth, CoreServer};
    use crate::supabase::{MockSupabase, MockUser};
    use mrl_domain::ids::{OrgId, UserId};
    use mrl_domain::rbac::Role;
    use mrl_server::modules::tenancy::{self, Scope};

    let sb = MockSupabase::start().await;
    let core = CoreServer::start(Mode::Team, &sb, TestDb::new().await, Arc::default()).await;
    let org = OrgId::new();
    sqlx::query(
        "INSERT INTO organizations (id, slug, name, kind) VALUES ($1, 'home', 'Home', 'team')",
    )
    .bind(org.as_uuid())
    .execute(core.db.pool())
    .await
    .unwrap();
    let user = MockUser::new("queue@example.com", "Queue");
    let auth = Auth::Bearer(sb.access_token(&user, 600));
    let me = core.call(Method::GET, "/api/v1/auth/me", &auth, None).await;
    assert_eq!(me.status, 200, "{}", me.text());
    let user_id: Uuid = sqlx::query_scalar("SELECT id FROM users WHERE supabase_user_id = $1")
        .bind(user.id)
        .fetch_one(core.db.pool())
        .await
        .unwrap();
    let mut tx = core.db.db().begin().await.unwrap();
    tenancy::bind_role(
        &mut tx,
        org,
        UserId::from_uuid(user_id),
        Role::Owner,
        Scope::Org,
    )
    .await
    .unwrap();
    tx.commit().await.unwrap();
    let pool = mrl_server::modules::nodes::store::create_pool(
        core.db.db(),
        Some(OrgId::new().as_uuid()),
        "foreign-queue",
        "agent",
        90,
        &[],
    )
    .await
    .unwrap()
    .unwrap();
    let response = core
        .call(
            Method::GET,
            &format!("/api/v1/queue?pool={}", pool.id),
            &auth,
            None,
        )
        .await;
    assert_eq!(response.status, 404, "{}", response.text());
    core.stop().await;
}

async fn seed_grant(w: &World, run: Uuid, name: &str, mount: &str) {
    let org = mrl_domain::ids::OrgId::from_uuid(w.org).to_string();
    let secret = Uuid::now_v7();
    let reference = format!("mrl.secret.{secret}");
    sqlx::query(
        "INSERT INTO secrets_metadata (id, org_id, name, backend, ref, kind, allowed_uses, created_by)
         VALUES ($1, $2, $3, 'secret_store', $4, 'hf_token', '{run}', 't')",
    )
    .bind(secret).bind(&org).bind(name).bind(&reference)
    .execute(w.db.pool()).await.unwrap();
    sqlx::query("INSERT INTO run_secret_grants (run_id, secret_id, mount) VALUES ($1, $2, $3)")
        .bind(run)
        .bind(secret)
        .bind(mount)
        .execute(w.db.pool())
        .await
        .unwrap();
    w.secrets
        .set(
            &reference,
            mrl_server::seams::Secret::new("canary-value".to_owned()),
        )
        .await
        .unwrap();
}

async fn queue_granted_run(w: &World, run: Uuid) -> Uuid {
    w.queue_with(
        json!({"roles": [{
            "role": "trainer", "replicas": 1, "gpu_count": 1, "cpu_millis": 100, "mem_bytes": 1024
        }]}),
        Some(run),
    )
    .await
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn received_credentials_are_scrubbed_without_a_result() {
    let w = World::start(false).await;
    let m = w.agent(1).await;
    let delayed = Arc::new(DelayedCommand {
        entered: tokio::sync::Notify::new(),
        resume: tokio::sync::Notify::new(),
        handler: Handler(m.script.clone()),
    });
    m.script.link.register("UpdateCredentials", delayed.clone());
    let run = w.run().await;
    seed_grant(&w, run, "hf_hub", "env").await;
    let job = queue_granted_run(&w, run).await;
    tokio::time::timeout(WAIT, delayed.entered.notified())
        .await
        .unwrap();
    let attempt = w.job(job).await.current_attempt_id.unwrap();
    w.until("the received credential payload is scrubbed", || async {
        w.commands(attempt, "UpdateCredentials").await == vec![("RECEIVED".to_owned(), Vec::new())]
    })
    .await;
    assert!(w.commands(attempt, "LaunchAttempt").await.is_empty());
    delayed.resume.notify_one();
}

struct LoseCredentialsOnce(Handler, std::sync::atomic::AtomicBool);

#[async_trait::async_trait]
impl CommandHandler for LoseCredentialsOnce {
    async fn handle(&self, command: Command) -> Result<(), Failure> {
        if !self.1.swap(true, std::sync::atomic::Ordering::SeqCst) {
            return Err(mrl_agent::attempts::AttemptError::CredentialsLost.to_failure());
        }
        self.0.handle(command).await
    }
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn lost_credentials_retry_without_quarantining_the_gpu() {
    let w = World::start(false).await;
    let m = w.agent(1).await;
    m.script.link.register(
        "LaunchAttempt",
        Arc::new(LoseCredentialsOnce(
            Handler(m.script.clone()),
            std::sync::atomic::AtomicBool::new(false),
        )),
    );
    let run = w.run().await;
    seed_grant(&w, run, "hf_hub", "env").await;
    let job = queue_granted_run(&w, run).await;
    let next = w.running(job).await;
    assert_eq!(w.job(job).await.epoch, 2);
    assert_eq!(w.commands(next, "LaunchAttempt").await.len(), 1);
    assert_eq!(w.commands(next, "UpdateCredentials").await.len(), 1);
    let reservations = w.reservations(job).await;
    assert_eq!(reservations.len(), 2);
    assert!(reservations.iter().any(|row| row.0 == "RELEASED"));
    w.invariants().await;
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn unsupported_and_aliased_credentials_never_reach_the_agent() {
    for grants in [
        vec![("file-token", "file")],
        vec![("hf-token", "env"), ("hf_token", "env")],
    ] {
        let w = World::start(false).await;
        let _m = w.agent(1).await;
        let run = w.run().await;
        for (name, mount) in grants {
            seed_grant(&w, run, name, mount).await;
        }
        let job = queue_granted_run(&w, run).await;
        let row = w.wait_state(job, "FAILED").await;
        assert_eq!(row.failure_class.as_deref(), Some("USER_CONFIG"));
        let attempt = row.current_attempt_id.unwrap();
        assert!(w.commands(attempt, "UpdateCredentials").await.is_empty());
        assert!(w.commands(attempt, "LaunchAttempt").await.is_empty());
    }
}

fn sha256_hex(b: &[u8]) -> String {
    use sha2::Digest;
    sha2::Sha256::digest(b)
        .iter()
        .map(|x| format!("{x:02x}"))
        .collect()
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn a_high_priority_job_queued_mid_scan_does_not_wait_for_the_scan_to_wrap() {
    let w = World::start(false).await;
    let _m = w.agent(1).await;
    // 30 jobs that never fit (2 GPUs on a 1-GPU machine); one job is looked at per tick.
    let never = json!({"roles": [{"role": "trainer", "replicas": 1, "gpu_count": 2,
        "cpu_millis": 100, "mem_bytes": 1024}]});
    let mut low = Vec::new();
    for _ in 0..30 {
        low.push(w.queue_with(never.clone(), None).await);
    }
    w.until("the scan is past the first queued jobs", || async {
        w.job(low[2]).await.state_reason.is_some()
    })
    .await;
    let high = w.queue(1).await;
    sqlx::query("UPDATE jobs SET priority = 10 WHERE id = $1")
        .bind(high)
        .execute(w.db.pool())
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(10), w.running(high))
        .await
        .expect("the new high-priority job waited for the whole queue scan");
    assert!(
        w.job(low[29]).await.state_reason.is_none(),
        "the scan wrapped first"
    );
    w.invariants().await;
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn a_staged_item_without_an_expiry_is_not_treated_as_expired() {
    let w = World::start(false).await;
    let _m = w.agent(1).await;
    // The scripted agent takes it; a real agent refuses the launch with its own reason.
    let job = w
        .queue_with(
            json!({"stage_without_expiry": true, "roles": [{"role": "trainer", "replicas": 1,
                "gpu_count": 1, "cpu_millis": 100, "mem_bytes": 1024}]}),
            None,
        )
        .await;
    let attempt = w.running(job).await;
    assert_eq!(w.commands(attempt, "StageArtifacts").await.len(), 1);
    assert_eq!(w.commands(attempt, "LaunchAttempt").await.len(), 1);
    w.invariants().await;
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL"]
async fn unrequested_exits_on_reconcile_show_the_preemption_reason() {
    for kind in [ExitKind::Cancelled, ExitKind::Paused] {
        let w = World::start(false).await;
        let a = w.agent(1).await;
        let job = w.queue(1).await;
        let attempt = w.running(job).await;
        let r = a.script.launches()[0].attempt.clone().unwrap();
        a.script
            .link
            .send_control(Msg::Reconcile(ReconcileReport {
                attempts: vec![status(&r, AttemptPhase::Exited, kind, None)],
                deployments: vec![],
                commands_through: 0,
            }))
            .unwrap();
        w.wait_attempt(attempt, "EXITED_ERROR").await;
        let row = sqlx::query_as::<_, mrl_server::modules::jobs::AttemptRow>(
            "SELECT * FROM job_attempts WHERE id = $1",
        )
        .bind(attempt)
        .fetch_one(w.db.pool())
        .await
        .unwrap();
        let view = row.view();
        assert_eq!(view.failure_class.as_deref(), Some("PREEMPTED"));
        assert_eq!(view.failure_sub_code.as_deref(), Some(kind.as_str_name()));
        let report = row.exit_report.unwrap();
        assert_eq!(report["exit_kind"], kind.as_str_name());
        assert_eq!(report["failure"]["class"], "FAILURE_CLASS_PREEMPTED");
        assert!(report["failure"]["message"]
            .as_str()
            .is_some_and(|msg| !msg.is_empty()));
        w.invariants().await;
    }
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL"]
async fn p37_restart_rechecks_the_exact_pin_before_publishing_launch() {
    use mrl_server::modules::scheduler::failpoints;

    for result in [
        "invalid",
        "valid",
        "suspect",
        "disabled",
        "disabled_claimed",
        "disabled_claimed_expired",
        "disabled_claimed_draining",
        "missing",
        "lost_fallback",
    ] {
        let mut w = World::start(false).await;
        let mut m = w.agent(1).await;
        let run = w.run().await;
        let job = w
            .queue_with(
                json!({"roles":[{"role":"trainer","replicas":1,
            "gpu_count":1,"cpu_millis":100,"mem_bytes":1<<20}]}),
                Some(run),
            )
            .await;
        let first = w.running(job).await;
        let prior = checkpoint(&w, run, job, first, 1, "COMMITTED", false).await;
        let pin = checkpoint(&w, run, job, first, 2, "COMMITTED", false).await;
        m.script
            .exit(first, ExitKind::Failed, Some(FailureClass::NodeLost));
        w.wait_state(job, "RETRY_WAIT").await;
        // Place under the previous proof schema and block extra scheduler
        // wakeups between the crash point and shutdown.
        w.db.seed("ALTER TABLE checkpoints DROP COLUMN hf_last_check, DROP COLUMN hf_resume_files")
            .await;
        w.db.seed(include_str!(
            "../../../migrations/37007_checkpoint_resume_files.sql"
        ))
        .await;
        w.db.seed(&format!(
            "UPDATE checkpoints SET layout='hf-trainer-v1', hf_resume_files=ARRAY['model.safetensors']
               WHERE id='{pin}';
             INSERT INTO checkpoint_files (checkpoint_id,org_id,path,role,object_key,sha256,size_bytes)
             SELECT id,org_id,path,role,path,decode(repeat('00',32),'hex'),1 FROM checkpoints
             CROSS JOIN (VALUES ('model.safetensors','weights'),('optimizer.pt','optimizer'),
               ('scheduler.pt','scheduler'),('rng_state.pth','rng'),('trainer_state.json','trainer_state'))
               f(path,role) WHERE id='{pin}';
             ALTER TABLE agent_commands ADD CONSTRAINT stopped CHECK (kind <> 'LaunchAttempt' OR epoch = 1) NOT VALID"
        )).await;
        failpoints::arm("launch.after_placement", w.org);
        w.retry_now(job).await;
        let pending = w
            .wait_state(job, "PREPARING")
            .await
            .current_attempt_id
            .unwrap();
        w.server.take().unwrap().shutdown().await.unwrap();
        assert!(!failpoints::take("launch.after_placement", w.org));
        // 37008 clears old proofs. Even though a different checkpoint is now
        // preferred, changing the pin of an existing attempt is never safe.
        w.db.seed(include_str!(
            "../../../migrations/37008_checkpoint_recheck.sql"
        ))
        .await;
        w.db.seed(include_str!(
            "../../../migrations/37009_mlx_checkpoint_recheck.sql"
        ))
        .await;
        w.db.seed(&format!(
            "ALTER TABLE agent_commands DROP CONSTRAINT stopped;
             UPDATE runs SET latest_committed_checkpoint_id='{prior}' WHERE id='{run}'"
        ))
        .await;
        let pool = w.db.pool().clone();
        let pinned = |id| {
            sqlx::query_scalar::<_, Uuid>(
                "SELECT resume_from_checkpoint_id FROM job_attempts WHERE id=$1",
            )
            .bind(id)
            .fetch_one(&pool)
        };
        assert_eq!(pinned(pending).await.unwrap(), pin);
        w.restart().await;
        for _ in 0..2 {
            let now: time::OffsetDateTime = sqlx::query_scalar("SELECT now()")
                .fetch_one(w.db.pool())
                .await
                .unwrap();
            w.until("a scheduler pass", || async {
                sqlx::query_scalar("SELECT last_tick_at > $1 FROM scheduler_ticks")
                    .bind(now)
                    .fetch_one(w.db.pool())
                    .await
                    .unwrap()
            })
            .await;
        }
        assert!(w.commands(pending, "LaunchAttempt").await.is_empty());
        assert_eq!(w.attempt_state(pending).await, "PENDING");
        let claimed = result.starts_with("disabled_claimed");
        let disabled = claimed || result == "disabled";
        let peer = if claimed {
            let peer = w.agent(1).await;
            add_peer_hold(&w, pending, peer.node).await;
            m.disconnect().await;
            // Stop the core between committing SENT and sending to the trainer.
            w.db.seed(&format!(
                "UPDATE compute_nodes SET command_seq=101 WHERE id='{node}';
                 INSERT INTO agent_commands
                   (id,node_id,seq,kind,payload,attempt_id,epoch,state,sent_at,deadline_at)
                 SELECT gen_random_uuid(),'{node}',101,'LaunchAttempt','',id,epoch,
                        'SENT',now(),now()+interval '1 hour'
                 FROM job_attempts WHERE id='{pending}'",
                node = m.node
            ))
            .await;
            Some(peer)
        } else {
            None
        };
        if disabled {
            w.db.seed(&format!(
                "UPDATE jobs SET retry_policy='{{\"budgets\":{{\"SAFETY_HALT\":1}}}}' WHERE id='{job}';
                 INSERT INTO guardian_settings VALUES ('{}',0.1,false,20)",
                m.node
            ))
            .await;
        }
        if result == "missing" {
            w.db.seed(&format!(
                "UPDATE checkpoints SET safety_status='SUSPECT' WHERE id='{prior}'"
            ))
            .await;
        }
        let proof = match result {
            _ if disabled => "hf_resume_files=NULL",
            "invalid" | "missing" | "lost_fallback" => "hf_resume_files='{}'",
            "valid" => "hf_resume_files=ARRAY['model.safetensors']",
            _ => "safety_status='SUSPECT'",
        };
        w.db.seed(&format!("UPDATE checkpoints SET {proof} WHERE id='{pin}'"))
            .await;
        match result {
            "valid" => {
                assert_eq!(w.running(job).await, pending);
                assert_eq!(w.commands(pending, "LaunchAttempt").await.len(), 1);
                assert_eq!(pinned(pending).await.unwrap(), pin);
            }
            "invalid" => {
                w.retry_now(job).await;
                assert_eq!(pinned(w.running(job).await).await.unwrap(), prior);
                assert!(w.commands(pending, "LaunchAttempt").await.is_empty());
            }
            _ => {
                if result == "lost_fallback" {
                    w.wait_state(job, "RETRY_WAIT").await;
                    w.db.seed(&format!(
                        "UPDATE checkpoints SET safety_status='SUSPECT' WHERE id='{prior}'"
                    ))
                    .await;
                    w.retry_now(job).await;
                }
                assert_eq!(
                    w.wait_state(job, "FAILED").await.failure_class.as_deref(),
                    Some("SAFETY_HALT")
                );
                if let Some(peer) = peer {
                    let holds = w.reservations(job).await;
                    assert!(holds.contains(&("RELEASED".into(), peer.node)));
                    assert!(holds.contains(&("QUARANTINED".into(), m.node)));
                    w.until("a fence follows the possibly sent launch", || async {
                        !w.commands(pending, "CancelAttempt").await.is_empty()
                    })
                    .await;
                    let final_state = match result {
                        "disabled_claimed_expired" => {
                            w.db.seed(&format!(
                                "UPDATE agent_commands SET deadline_at = now() - interval '1 second'
                                 WHERE attempt_id='{pending}' AND kind='LaunchAttempt'"
                            ))
                            .await;
                            "EXPIRED"
                        }
                        "disabled_claimed_draining" => {
                            w.db.seed(&format!(
                                "UPDATE compute_nodes SET status='DRAINING' WHERE id='{}'",
                                m.node
                            ))
                            .await;
                            "FAILED"
                        }
                        _ => "SUPERSEDED",
                    };
                    m.reconnect();
                    w.until(
                        "the agent handles the fence without replaying the launch",
                        || async { m.script.link.commands_through() > 101 },
                    )
                    .await;
                    let commands = w.commands(pending, "LaunchAttempt").await;
                    assert_eq!(commands.len(), 1);
                    assert_eq!(commands[0].0, final_state);
                    assert!(w
                        .reservations(job)
                        .await
                        .contains(&("QUARANTINED".into(), m.node)));
                    m.script
                        .link
                        .send_control(Msg::Reconcile(ReconcileReport {
                            commands_through: m.script.link.commands_through(),
                            ..Default::default()
                        }))
                        .unwrap();
                    w.until(
                        "covering reconcile frees the withdrawn trainer hold",
                        || async {
                            w.reservations(job)
                                .await
                                .iter()
                                .all(|(s, _)| s == "RELEASED")
                        },
                    )
                    .await;
                } else {
                    assert!(w.commands(pending, "LaunchAttempt").await.is_empty());
                }
                assert_eq!(m.script.launches().len(), 1);
                assert!(w
                    .reservations(job)
                    .await
                    .iter()
                    .all(|(s, _)| s == "RELEASED"));
                if result != "suspect" {
                    assert_eq!(
                        w.db.count(&format!(
                            "guardian_recovery_holds WHERE attempt_id='{first}'"
                        ))
                        .await,
                        1
                    );
                }
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL"]
async fn p37_gateway_rechecks_saved_launch_and_barrier_before_send_and_replay() {
    use mrl_server::modules::nodes::store::{claim_commands, commands_received, Claim};

    let mut w = World::start(false).await;
    let m = w.agent(1).await;
    let run = w.run().await;
    let job = w.queue_with(
        json!({"roles":[{"role":"trainer","replicas":1,"gpu_count":1,"cpu_millis":100,"mem_bytes":1<<20}]}),
        Some(run),
    ).await;
    let first = w.running(job).await;
    let pin = checkpoint(&w, run, job, first, 1, "COMMITTED", false).await;
    m.script
        .exit(first, ExitKind::Failed, Some(FailureClass::NodeLost));
    w.wait_state(job, "RETRY_WAIT").await;
    w.server.take().unwrap().shutdown().await.unwrap();
    // Recover the durable queue before the first scheduler pass. The session
    // journal is behind both commands, including on the repeated claim.
    let node = m.node;
    let pending = Uuid::now_v7();
    w.db.seed(&format!(
        "UPDATE compute_nodes SET session_epoch=99, session_holder='test' WHERE id='{node}';
         INSERT INTO job_attempts (id,org_id,job_id,attempt_no,epoch,state,resume_from_checkpoint_id)
            SELECT '{pending}',org_id,id,2,2,'PENDING','{pin}' FROM jobs WHERE id='{job}';
         UPDATE jobs SET current_attempt_id='{pending}',state='PREPARING',epoch=2 WHERE id='{job}';
         INSERT INTO agent_commands (id,node_id,seq,kind,payload,attempt_id,epoch,state,deadline_at)
           SELECT gen_random_uuid(),'{node}',seq,kind,'','{pending}',2,'PENDING',now()+interval '1 hour'
           FROM (VALUES (101,'LaunchAttempt'),(102,'StartAttempt')) x(seq,kind);
         UPDATE checkpoints SET layout='hf-trainer-v1',hf_resume_files=NULL WHERE id='{pin}'"
    )).await;
    let claim = || async {
        let Claim::Send(rows) = claim_commands(w.db.db(), node, 99, 100).await.unwrap() else {
            panic!("stale session")
        };
        rows.into_iter().map(|(_, seq, _)| seq).collect::<Vec<_>>()
    };
    for state in ["PENDING", "SENT"] {
        for proof in [
            "hf_resume_files=NULL",
            "hf_resume_files='{}'",
            "safety_status='SUSPECT'",
        ] {
            w.db.seed(&format!(
                "UPDATE checkpoints SET layout='hf-trainer-v1',{proof} WHERE id='{pin}'"
            ))
            .await;
            assert!(claim().await.is_empty(), "{state} {proof}");
        }
        w.db.seed(&format!(
            "UPDATE checkpoints SET layout='fake-v1',safety_status='CLEAN' WHERE id='{pin}';
             INSERT INTO guardian_settings VALUES ('{node}',0.1,false,20)"
        ))
        .await;
        assert!(claim().await.is_empty());
        assert_eq!(
            w.db.count(&format!(
                "agent_commands WHERE attempt_id='{pending}' AND state='{state}'"
            ))
            .await,
            2
        );
        w.db.seed(&format!(
            "DELETE FROM guardian_settings WHERE node_id='{node}'"
        ))
        .await;
        assert_eq!(claim().await, [101, 102]);
    }
    w.db.seed(&format!(
        "UPDATE checkpoints SET layout='hf-trainer-v1',hf_resume_files=NULL WHERE id='{pin}';
         INSERT INTO agent_commands (id,node_id,seq,kind,payload,attempt_id,epoch,state,deadline_at)
           SELECT gen_random_uuid(),'{node}',seq,kind,'','{pending}',2,'PENDING',now()+interval '1 hour'
           FROM (VALUES (103,'CancelAttempt'),(104,'StopDeployment')) x(seq,kind)"
    )).await;
    assert_eq!(claim().await, [103, 104]);
    assert!(commands_received(w.db.db(), node, 99, 104).await.unwrap());
    assert_eq!(w.db.count(&format!("agent_commands WHERE attempt_id='{pending}' AND state='SUPERSEDED' AND sent_at IS NOT NULL")).await,2);
}

#[path = "../team/scheduler_tests.rs"]
mod p43_team;
