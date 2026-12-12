//! P23 integration tests: the checkpoint commit through the real gateway and a real agent link.
//!
//! Compiled by `mrl-testkit` (see its `lib.rs`, P23 marker), not by this crate: they need
//! `TestServer`, `TestDb` and `TestAgent`. `#[ignore]`d; run them with
//! `just dev && just test-integration`.
//!
//! The "fake engine" plays the worker and the agent's upload side: it stages files, relays
//! `CheckpointStaged` / `CheckpointCommitRequest` on the agent's CONTROL link (exactly what the
//! agent relays for a worker), and answers `UploadArtifacts` by PUTting each file with its
//! ticket. Faults (skip a file, cut one short) are switched per test.

use crate::agent::gateway::{fast_config, server_config, Running, TestAgent};
use crate::pg::TestDb;
use crate::seams::{self as ts, InMemorySecretStore};
use crate::server::{TestResponse, TestServer, TEST_SECRET};
use async_trait::async_trait;
use axum::body::Body;
use axum::http::Method;
use mrl_agent::session::{CommandHandler, Link};
use mrl_domain::ids::{AttemptId, CheckpointId, JobId, NodeId, ProjectId, RunId};
use mrl_domain::state::{JobAttemptEvent, JobEvent, Owner};
use mrl_proto::agent::v1::{agent_message, command, Command, WorkerRelay};
use mrl_proto::common::v1::{AttemptRef, Failure};
use mrl_proto::worker::v1::{
    worker_message, CheckpointCommitRequest, CheckpointKind, CheckpointStaged, CommitState,
    FileEntry, WorkerMessage,
};
use mrl_server::app::ServerModule;
use mrl_server::config::Mode;
use mrl_server::modules::artifacts::{ArtifactStore, ArtifactsModule};
use mrl_server::modules::checkpoints::{
    cleanup, CheckpointService, CheckpointsConfig, CheckpointsModule, EmergencyOutcome,
    FinalCheckpointVerifier,
};
use mrl_server::modules::jobs::{
    AttemptChange, Chains, JobChange, JobRow, JobSpec, JobTransitions, JobValidator, Verdict,
};
use mrl_server::modules::nodes::commands::{CommandKind, CommandSender, NewCommand};
use mrl_server::modules::nodes::lanes::LaneRouter;
use mrl_server::modules::nodes::{Gateway, NodesModule};
use mrl_server::modules::runs::RunsModule;
use mrl_server::seams::{AuditEvent, AuditSink, SeamError, SecretStore, LAUNCH_SECRET_HEADER};
use mrl_storage::{sha256_hex, BackendConfig};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use uuid::Uuid;

struct AcceptAll;
#[async_trait]
impl JobValidator for AcceptAll {
    fn name(&self) -> &'static str {
        "accept-all"
    }
    async fn validate(&self, _: &JobSpec) -> Result<Verdict, SeamError> {
        Ok(Verdict::Accept)
    }
}

/// How the fake engine uploads.
#[derive(Clone, Default)]
enum Fault {
    #[default]
    None,
    /// Never uploads files whose path ends with this.
    Skip(&'static str),
    /// Uploads only the first byte of files whose path ends with this.
    Cut(&'static str),
    /// Changes one byte without changing the size.
    Flip(&'static str),
    /// Accepts the checkpoint request without producing a save.
    NoCheckpoint,
    /// Never answers uploads (the agent is still uploading).
    Hold,
}

/// The worker and the agent's upload side, in Rust.
struct FakeEngine {
    staging: PathBuf,
    api: std::net::SocketAddr,
    fault: Mutex<Fault>,
    attempt: Mutex<Option<AttemptRef>>,
    run: Mutex<Option<Uuid>>,
    link: Mutex<Option<Arc<Link>>>,
    next_step: Mutex<u64>,
    /// Request ids the next staged checkpoint answers.
    requests: Mutex<Vec<String>>,
    /// The core's decisions received (`CheckpointDecision`): checkpoint id and state.
    decisions: Mutex<Vec<(String, i32)>>,
}

struct Save<'a> {
    engine: &'a str,
    format: &'a str,
    adapter: Option<Value>,
    files: Vec<(&'a str, &'a str, Vec<u8>)>,
}

impl FakeEngine {
    fn set(&self, f: Fault) {
        *self.fault.lock().unwrap() = f;
    }

    fn relay(&self, body: worker_message::Body) {
        let link = self.link.lock().unwrap().clone().unwrap();
        let attempt = self.attempt.lock().unwrap().clone();
        link.send_control(agent_message::Body::Worker(WorkerRelay {
            attempt,
            role_id: "trainer".into(),
            message: Some(WorkerMessage {
                body: Some(body),
                ..Default::default()
            }),
        }))
        .unwrap();
    }

    /// Stages a checkpoint (weights + optimizer + manifest) and sends CheckpointStaged.
    fn stage(&self, step: u64, is_final: bool, metrics: &[(&str, f64)]) -> (Uuid, String) {
        self.stage_ordered(step, is_final, metrics, false)
    }

    fn stage_ordered(
        &self,
        step: u64,
        is_final: bool,
        metrics: &[(&str, f64)],
        commit_first: bool,
    ) -> (Uuid, String) {
        self.stage_files(
            step,
            is_final,
            metrics,
            commit_first,
            Save {
                engine: "fake",
                format: "fake-v1",
                adapter: None,
                files: vec![
                    (
                        "weights.bin",
                        "weights",
                        format!("weights-{step}").into_bytes(),
                    ),
                    (
                        "optimizer.pt",
                        "optimizer",
                        format!("adam-{step}").into_bytes(),
                    ),
                ],
            },
        )
    }

    fn stage_files(
        &self,
        step: u64,
        is_final: bool,
        metrics: &[(&str, f64)],
        commit_first: bool,
        save: Save<'_>,
    ) -> (Uuid, String) {
        let id = CheckpointId::new();
        let dir = format!("checkpoints/{id}");
        std::fs::create_dir_all(self.staging.join(&dir)).unwrap();
        let mut files = Vec::new();
        for (name, role, bytes) in save.files {
            let path = format!("{dir}/{name}");
            std::fs::write(self.staging.join(&path), &bytes).unwrap();
            files.push(FileEntry {
                path,
                size: bytes.len() as u64,
                sha256: sha256_hex(&bytes),
                role: role.into(),
            });
        }
        let run = RunId::from_uuid(self.run.lock().unwrap().unwrap()).to_string();
        let attempt = self
            .attempt
            .lock()
            .unwrap()
            .as_ref()
            .unwrap()
            .attempt_id
            .clone();
        // The MLX test bundle below is a renamed copy of TRL.
        let engine = if save.engine == "mlx" {
            "trl"
        } else {
            save.engine
        };
        let version = mrl_server::modules::engines::embedded_bundles()
            .unwrap()
            .into_iter()
            .find(|bundle| bundle.name == engine)
            .unwrap()
            .version;
        let mut manifest = json!({
            "schema_version": "checkpoint-manifest/v1", "checkpoint_id": id.to_string(),
            "run_id": run, "attempt_id": attempt, "step": step, "kind": if save.adapter.is_some() { "adapter_only" } else { "full_resume" },
            "format": save.format, "engine": {"name": save.engine, "adapter_version": version},
            "base_model_sha256": sha256_hex(b"model"), "created_at": "2026-11-22T00:00:00Z",
            "is_final": is_final,
            "files": files.iter().map(|f| json!({"path": f.path.strip_prefix(&format!("{dir}/")).unwrap(), "size": f.size, "sha256": f.sha256, "role": f.role})).collect::<Vec<_>>(),
        });
        if let Some(adapter) = &save.adapter {
            manifest["adapter"] = adapter.clone();
        }
        let manifest = manifest.to_string().into_bytes();
        let mpath = format!("{dir}/checkpoint-manifest.json");
        std::fs::write(self.staging.join(&mpath), &manifest).unwrap();
        let msha = sha256_hex(&manifest);
        files.push(FileEntry {
            path: mpath,
            size: manifest.len() as u64,
            sha256: msha.clone(),
            role: "manifest".into(),
        });
        if commit_first {
            self.commit(id.as_uuid(), &msha);
        }
        self.relay(worker_message::Body::CheckpointStaged(CheckpointStaged {
            checkpoint_id: id.to_string(),
            step,
            format: save.format.into(),
            kind: if save.adapter.is_some() {
                CheckpointKind::AdapterOnly
            } else {
                CheckpointKind::FullResume
            } as i32,
            is_final,
            files,
            manifest_sha256: msha.clone(),
            metrics_at_step: metrics.iter().map(|(k, v)| ((*k).to_owned(), *v)).collect(),
            policy_version: 0,
            policy_version_present: false,
            request_ids: std::mem::take(&mut *self.requests.lock().unwrap()),
        }));
        (id.as_uuid(), msha)
    }

    fn commit(&self, id: Uuid, manifest_sha256: &str) {
        self.relay(worker_message::Body::CheckpointCommit(
            CheckpointCommitRequest {
                checkpoint_id: CheckpointId::from_uuid(id).to_string(),
                manifest_sha256: manifest_sha256.to_owned(),
            },
        ));
    }

    fn checkpoint(&self, step: u64, is_final: bool, metrics: &[(&str, f64)]) -> Uuid {
        let (id, sha) = self.stage(step, is_final, metrics);
        self.commit(id, &sha);
        id
    }

    async fn upload(&self, u: &mrl_proto::agent::v1::UploadArtifacts) -> Result<(), Failure> {
        let fault = self.fault.lock().unwrap().clone();
        if matches!(fault, Fault::Hold) {
            return Ok(());
        }
        for item in &u.items {
            let mut bytes = std::fs::read(self.staging.join(&item.local_path)).unwrap();
            match fault {
                Fault::Skip(end) if item.local_path.ends_with(end) => continue,
                Fault::Cut(end) if item.local_path.ends_with(end) => bytes.truncate(1),
                Fault::Flip(end) if item.local_path.ends_with(end) => bytes[0] ^= 1,
                _ => {}
            }
            let r = TestServer::request_to(
                self.api,
                Method::PUT,
                &item.url,
                &[
                    (LAUNCH_SECRET_HEADER, TEST_SECRET),
                    ("content-type", "application/octet-stream"),
                ],
                bytes,
            )
            .await;
            assert!(r.status < 300, "ticket PUT {}: {}", r.status, r.text());
        }
        Ok(())
    }
}

#[async_trait]
impl CommandHandler for FakeEngine {
    async fn handle(&self, c: Command) -> Result<(), Failure> {
        match c.kind {
            Some(command::Kind::UploadArtifacts(u)) => self.upload(&u).await,
            Some(command::Kind::CheckpointDecision(d)) => {
                self.decisions
                    .lock()
                    .unwrap()
                    .push((d.checkpoint_id, d.state));
                Ok(())
            }
            Some(command::Kind::CheckpointAttempt(c)) => {
                if matches!(*self.fault.lock().unwrap(), Fault::NoCheckpoint) {
                    return Ok(());
                }
                self.requests.lock().unwrap().push(c.request_id);
                let step = {
                    let mut n = self.next_step.lock().unwrap();
                    *n += 1;
                    *n
                };
                self.checkpoint(step, false, &[]);
                Ok(())
            }
            _ => Ok(()),
        }
    }
}

#[derive(Default)]
struct TestAudit {
    reject_verify: AtomicBool,
}

#[async_trait]
impl AuditSink for TestAudit {
    async fn record(&self, _: AuditEvent) -> Result<(), SeamError> {
        Ok(())
    }

    async fn record_in(
        &self,
        _: &mut mrl_server::db::Tx,
        event: AuditEvent,
    ) -> Result<(), SeamError> {
        if self.reject_verify.load(Ordering::Relaxed) && event.action == "checkpoints.verify" {
            return Err(SeamError::new("audit", "audit unavailable for the test"));
        }
        Ok(())
    }
}

struct Env {
    server: TestServer,
    db: TestDb,
    gw: Arc<Gateway>,
    service: Arc<CheckpointService>,
    store: Arc<ArtifactStore>,
    chains: Chains,
    engine: Arc<FakeEngine>,
    node: Uuid,
    running: Option<Running>,
    agent: TestAgent,
    audit: Arc<TestAudit>,
    _dirs: tempfile::TempDir,
}

fn fast_checkpoints() -> CheckpointsConfig {
    CheckpointsConfig {
        tick_seconds: 1,
        // Background passes are driven by hand (`tick`, `cleanup::*`), so tests decide when.
        cleanup_seconds: 3600,
        staging_ttl_seconds: 3,
        keep_last_n: 2,
        ..CheckpointsConfig::default()
    }
}

impl Env {
    async fn start() -> Self {
        Self::with_scheduler(false).await
    }

    async fn with_scheduler(recovery: bool) -> Self {
        let db = TestDb::new().await;
        let dirs = tempfile::tempdir().unwrap();
        let secrets: Arc<dyn SecretStore> = Arc::new(InMemorySecretStore::default());
        let lanes = LaneRouter::new();
        let cfg = server_config(fast_config(), Mode::Solo, 0);
        let nodes = NodesModule::new(db.db().clone(), &cfg, secrets.clone(), lanes.clone());
        let gw = nodes.gateway();
        let artifacts = ArtifactsModule::with_backend(
            db.db().clone(),
            BackendConfig::Local {
                root: dirs.path().join("objects"),
            },
            Mode::Solo,
            dirs.path().join("scratch"),
        );
        let store = artifacts.store();
        let chains = Chains::new(
            vec![Arc::new(AcceptAll)],
            vec![Arc::new(FinalCheckpointVerifier::new(db.db().clone()))],
            vec![],
        );
        let module = CheckpointsModule::with_parts(
            db.db().clone(),
            store.clone(),
            secrets.clone(),
            &gw,
            &lanes,
            fast_checkpoints(),
            chains.clone(),
        );
        let service = module.service();
        let runs = RunsModule::with_chains(db.db().clone(), chains.clone());
        let audit = Arc::new(TestAudit::default());
        let seams = ts::build(
            ts::solo(TEST_SECRET)
                .secrets_arc(secrets.clone())
                .audit_arc(audit.clone()),
            Mode::Solo,
        );
        let mut modules: Vec<Box<dyn ServerModule>> = vec![];
        if recovery {
            use mrl_server::modules::scheduler::{launch::Transfer, registry, SchedulerModule};
            modules.push(Box::new(SchedulerModule::with_parts(
                db.db().clone(),
                cfg.scheduler.clone(),
                &gw,
                &lanes,
                chains.clone(),
                registry::pipeline(db.db(), &cfg, audit.clone()),
                Transfer::new(store.clone(), artifacts.secrets(), secrets.clone()),
            )));
        }
        modules.push(Box::new(nodes));
        modules.push(Box::new(artifacts));
        modules.push(Box::new(runs));
        // Keep checkpoint passes manual so backfill can lag the scheduler.
        modules.push(Box::new(RoutesOnly(module)));
        let server = TestServer::start(cfg, seams, modules)
            .await
            .unwrap_or_else(|e| panic!("server: {}", e.explain()));
        let engine = Arc::new(FakeEngine {
            staging: dirs.path().join("staging"),
            api: server.api(),
            fault: Mutex::default(),
            attempt: Mutex::default(),
            run: Mutex::default(),
            link: Mutex::default(),
            next_step: Mutex::new(100),
            requests: Mutex::default(),
            decisions: Mutex::default(),
        });
        let agent = TestAgent::new(1, |_| {});
        let mut env = Self {
            server,
            db,
            gw,
            service,
            store,
            chains,
            engine,
            node: Uuid::nil(),
            running: None,
            agent,
            audit,
            _dirs: dirs,
        };
        let pool = env.post("/api/v1/pools", json!({"name": "test"})).await;
        let pool = pool.json()["id"].as_str().unwrap().to_owned();
        let token = env
            .post(
                &format!("/api/v1/pools/{pool}/enrollment-tokens"),
                json!({}),
            )
            .await;
        assert_eq!(token.status, 201, "token: {}", token.text());
        let token = token.json()["token"]
            .as_str()
            .unwrap_or_default()
            .to_owned();
        let node = mrl_agent::enroll::enroll_dial(
            &env.agent.ctx,
            &env.gw.addr().unwrap().to_string(),
            &token,
            mrl_agent::transports::TransportKind::Direct,
            false,
        )
        .await
        .unwrap()
        .link
        .node_id;
        env.node = NodeId::from_str(&node).unwrap().as_uuid();
        let link = Link::of(&env.agent.ctx).unwrap();
        for kind in [
            "LaunchAttempt",
            "UploadArtifacts",
            "CheckpointAttempt",
            "CheckpointDecision",
        ] {
            link.register(kind, env.engine.clone());
        }
        *env.engine.link.lock().unwrap() = Some(link);
        env.running = Some(env.agent.run());
        for _ in 0..200 {
            let n = env.get(&format!("/api/v1/nodes/{node}")).await.json();
            if n["status"] == "ONLINE" {
                break;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        env
    }

    async fn post(&self, path: &str, body: Value) -> TestResponse {
        self.send(Method::POST, path, Some(body)).await
    }

    async fn get(&self, path: &str) -> TestResponse {
        self.send(Method::GET, path, None).await
    }

    async fn send(&self, m: Method, path: &str, body: Option<Value>) -> TestResponse {
        let key = Uuid::new_v4().to_string();
        let body = body.map_or_else(Body::empty, |b| Body::from(b.to_string()));
        let mut headers = vec![
            (LAUNCH_SECRET_HEADER, TEST_SECRET),
            ("content-type", "application/json"),
        ];
        if path.ends_with("/runs") {
            headers.push(("idempotency-key", &key));
        }
        self.server.request(m, path, &headers, body).await
    }

    /// A TRAIN run whose job is RUNNING with attempt 1 launched on the agent.
    async fn running_run(&self, config: Value) -> (Uuid, Uuid) {
        let r = self
            .post(
                &format!("/api/v1/projects/{}/runs", ProjectId::new()),
                json!({
                    "name": "p23", "algorithm_id": "sft",
                    "base_model_version_id": mrl_domain::ids::ModelVersionId::new().to_string(),
                    "dataset_version_ids": [mrl_domain::ids::DatasetVersionId::new().to_string()],
                    "config": config,
                }),
            )
            .await;
        assert_eq!(r.status, 201, "{}", r.text());
        let run = RunId::from_str(r.json()["id"].as_str().unwrap())
            .unwrap()
            .as_uuid();
        let job = JobId::from_str(r.json()["job_id"].as_str().unwrap())
            .unwrap()
            .as_uuid();
        self.start_attempt(job, None).await;
        *self.engine.run.lock().unwrap() = Some(run);
        (run, job)
    }

    async fn start_attempt(&self, job: Uuid, resume: Option<Uuid>) {
        let mut tx = self.db.db().begin().await.unwrap();
        let row = self.lock(&mut tx, job).await;
        let row = if row.state == "RETRY_WAIT" {
            JobTransitions::apply(
                &mut tx,
                &row,
                JobEvent::Retry,
                Owner::Scheduler,
                JobChange::default(),
            )
            .await
            .unwrap()
        } else {
            row
        };
        let row = JobTransitions::apply(
            &mut tx,
            &row,
            JobEvent::Place,
            Owner::Scheduler,
            JobChange::default(),
        )
        .await
        .unwrap();
        let (row, attempt) = JobTransitions::launch(&mut tx, &row, resume).await.unwrap();
        let attempt = JobTransitions::apply_attempt(
            &mut tx,
            &attempt,
            JobAttemptEvent::Acknowledge,
            AttemptChange::default(),
        )
        .await
        .unwrap();
        JobTransitions::apply_attempt(
            &mut tx,
            &attempt,
            JobAttemptEvent::Start,
            AttemptChange::default(),
        )
        .await
        .unwrap();
        let row = self.lock(&mut tx, row.id).await;
        JobTransitions::apply(
            &mut tx,
            &row,
            JobEvent::Start,
            Owner::Jobs,
            JobChange::default(),
        )
        .await
        .unwrap();
        tx.commit().await.unwrap();
        self.give_attempt(job, attempt.id, attempt.epoch).await;
    }

    /// Sends the LaunchAttempt for `attempt` to the agent (the node now runs it) and points
    /// the fake engine at it.
    async fn give_attempt(&self, job: Uuid, attempt: Uuid, epoch: i64) {
        let sent = CommandSender::new(&self.gw, &[CommandKind::LaunchAttempt])
            .send(
                NodeId::from_uuid(self.node),
                NewCommand::new(command::Kind::LaunchAttempt(Default::default()))
                    .attempt(AttemptId::from_uuid(attempt), epoch as u64),
            )
            .await
            .unwrap();
        self.until("launch completed", || async {
            let s: String = sqlx::query_scalar("SELECT state FROM agent_commands WHERE id = $1")
                .bind(sent.id)
                .fetch_one(self.db.pool())
                .await
                .unwrap();
            s == "COMPLETED"
        })
        .await;
        *self.engine.attempt.lock().unwrap() = Some(AttemptRef {
            job_id: JobId::from_uuid(job).to_string(),
            attempt_id: AttemptId::from_uuid(attempt).to_string(),
            fencing_epoch: epoch as u64,
        });
    }

    async fn lock(&self, tx: &mut mrl_server::db::Tx, job: Uuid) -> JobRow {
        JobTransitions::lock(tx, Uuid::nil(), job)
            .await
            .unwrap()
            .unwrap()
    }

    async fn until<F, Fut>(&self, what: &str, ok: F)
    where
        F: Fn() -> Fut,
        Fut: std::future::Future<Output = bool>,
    {
        for _ in 0..300 {
            if ok().await {
                return;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        panic!("timed out waiting for {what}");
    }

    async fn state(&self, ckpt: Uuid) -> String {
        sqlx::query_scalar("SELECT state FROM checkpoints WHERE id = $1")
            .bind(ckpt)
            .fetch_optional(self.db.pool())
            .await
            .unwrap()
            .unwrap_or_default()
    }

    async fn wait_state(&self, ckpt: Uuid, want: &str) {
        self.until(&format!("checkpoint {want}"), || async {
            self.service.tick(&self.chains).await;
            self.state(ckpt).await == want
        })
        .await;
    }

    async fn latest(&self, run: Uuid) -> Option<Uuid> {
        sqlx::query_scalar("SELECT latest_committed_checkpoint_id FROM runs WHERE id = $1")
            .bind(run)
            .fetch_one(self.db.pool())
            .await
            .unwrap()
    }

    /// Waits (≤ 20 s) until the agent got the core's decision `state` for checkpoint `id`.
    async fn wait_decision(&self, id: Uuid, state: CommitState) {
        let want = (CheckpointId::from_uuid(id).to_string(), state as i32);
        for _ in 0..200 {
            if self.engine.decisions.lock().unwrap().contains(&want) {
                return;
            }
            self.service.tick(&self.chains).await;
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        panic!("no {state:?} decision for {id}");
    }

    async fn job_state(&self, job: Uuid) -> (String, Option<String>) {
        sqlx::query_as("SELECT state, failure_class FROM jobs WHERE id = $1")
            .bind(job)
            .fetch_one(self.db.pool())
            .await
            .unwrap()
    }

    /// Ends the attempt OK and moves the job to FINALIZING.
    async fn finish(&self, job: Uuid) {
        let step: Option<i64> =
            sqlx::query_scalar("SELECT max(global_step) FROM checkpoints WHERE job_id = $1")
                .bind(job)
                .fetch_one(self.db.pool())
                .await
                .unwrap();
        self.finish_at(job, step.unwrap_or(0)).await;
    }

    async fn finish_at(&self, job: Uuid, step: i64) {
        let mut tx = self.db.db().begin().await.unwrap();
        let row = self.lock(&mut tx, job).await;
        let attempt =
            JobTransitions::lock_attempt(&mut tx, Uuid::nil(), row.current_attempt_id.unwrap())
                .await
                .unwrap()
                .unwrap();
        JobTransitions::apply_attempt(
            &mut tx,
            &attempt,
            JobAttemptEvent::ExitOk,
            AttemptChange {
                last_step: Some(step),
                ..AttemptChange::default()
            },
        )
        .await
        .unwrap();
        let row = self.lock(&mut tx, job).await;
        JobTransitions::apply(
            &mut tx,
            &row,
            JobEvent::Finish,
            Owner::Jobs,
            JobChange::default(),
        )
        .await
        .unwrap();
        tx.commit().await.unwrap();
    }

    async fn object(&self, ckpt: Uuid, role: &str) -> String {
        sqlx::query_scalar(
            "SELECT object_key FROM checkpoint_files WHERE checkpoint_id = $1 AND role = $2",
        )
        .bind(ckpt)
        .bind(role)
        .fetch_one(self.db.pool())
        .await
        .unwrap()
    }

    async fn stop(mut self) {
        if let Some(r) = self.running.take() {
            r.stop().await;
        }
    }
}

/// The checkpoints module without its background task: tests drive the passes.
struct RoutesOnly(CheckpointsModule);
impl ServerModule for RoutesOnly {
    fn name(&self) -> &'static str {
        "checkpoints"
    }
    fn routes(&self) -> axum::Router<mrl_server::app::AppState> {
        self.0.routes()
    }
    fn openapi(&self) -> utoipa::openapi::OpenApi {
        self.0.openapi()
    }
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn happy_path_commits_lists_verifies_and_completes_the_job() {
    let env = Env::start().await;
    let (run, job) = env
        .running_run(json!({"metrics": {"required": ["train/loss"]}, "common": {"max_steps": 20}}))
        .await;
    let first = env.engine.checkpoint(10, false, &[("train/loss", 1.0)]);
    env.wait_state(first, "COMMITTED").await;
    assert_eq!(env.latest(run).await, Some(first));
    // INT-1: the agent hears COMMITTED from the core, after its decision.
    env.wait_decision(first, CommitState::Committed).await;
    let last = env.engine.checkpoint(20, true, &[("train/loss", 0.5)]);
    env.wait_state(last, "COMMITTED").await;
    assert_eq!(env.latest(run).await, Some(last));
    let fin: Option<Uuid> =
        sqlx::query_scalar("SELECT final_checkpoint_id FROM runs WHERE id = $1")
            .bind(run)
            .fetch_one(env.db.pool())
            .await
            .unwrap();
    assert_eq!(fin, Some(last));
    // Every step has its event, in order.
    let events: Vec<String> = sqlx::query_scalar(
        "SELECT type FROM outbox_events WHERE aggregate_id = $1 ORDER BY aggregate_seq",
    )
    .bind(last)
    .fetch_all(env.db.pool())
    .await
    .unwrap();
    assert_eq!(
        events,
        [
            "checkpoint.staged",
            "checkpoint.uploaded",
            "checkpoint.commit_requested",
            "checkpoint.committed"
        ]
    );

    let r = env
        .get(&format!(
            "/api/v1/runs/{}/checkpoints",
            RunId::from_uuid(run)
        ))
        .await;
    assert_eq!(r.status, 200, "{}", r.text());
    let items = r.json()["items"].as_array().unwrap().clone();
    assert_eq!(items.len(), 2);
    assert_eq!(items[0]["step"], 20);
    assert_eq!(items[0]["verification_level"], "manifest_head");
    let id = CheckpointId::from_uuid(last).to_string();
    let r = env.get(&format!("/api/v1/checkpoints/{id}")).await;
    assert_eq!(r.json()["files"].as_array().unwrap().len(), 3);
    let r = env
        .post(&format!("/api/v1/checkpoints/{id}:verify"), json!({}))
        .await;
    assert_eq!(r.status, 200, "{}", r.text());
    assert_eq!(r.json()["verification_level"], "full_rehash");
    env.service.require_full_verification(last).await.unwrap();

    env.finish(job).await;
    env.service.tick(&env.chains).await;
    assert_eq!(env.job_state(job).await.0, "COMPLETED");
    // Optimizer state goes after completion; the files are deleted after their rows.
    cleanup::strip_completed(&env.service).await.unwrap();
    let ckpt = env.service.find(last).await.unwrap().unwrap();
    assert_eq!(ckpt.kind, "weights_only");
    assert_eq!(env.service.files(last).await.unwrap().len(), 2);
    assert!(cleanup::delete_queued(&env.service).await.unwrap() >= 1);
    let row = env.service.rehash(last).await.unwrap();
    let manifest: Value = serde_json::from_slice(
        &env.store
            .org_store("local")
            .await
            .unwrap()
            .get(row.manifest_key.as_deref().unwrap())
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(manifest["kind"], "weights_only");
    assert_eq!(manifest["files"].as_array().unwrap().len(), 1);
    assert_eq!(manifest["files"][0]["path"], "weights.bin");
    env.stop().await;
}

/// A retry's launch stages its pinned COMMITTED checkpoint as the `resume_from` folder (one
/// input per file); a pin that is no longer COMMITTED fails the launch.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn a_retry_stages_its_resume_checkpoint_as_a_folder() {
    use mrl_server::modules::checkpoints::resume::{ResumeInputs, RESUME_INPUT};
    use mrl_server::modules::jobs::AttemptRow;
    use mrl_server::modules::scheduler::pipeline::{
        LaunchContributor, LaunchError, LaunchPlan, Placement,
    };
    let env = Env::start().await;
    let (_run, job) = env.running_run(json!({"common": {"max_steps": 20}})).await;
    let first = env.engine.checkpoint(10, false, &[("train/loss", 1.0)]);
    env.wait_state(first, "COMMITTED").await;
    let job_row: JobRow = sqlx::query_as("SELECT * FROM jobs WHERE id = $1")
        .bind(job)
        .fetch_one(env.db.pool())
        .await
        .unwrap();
    let mut attempt: AttemptRow =
        sqlx::query_as("SELECT * FROM job_attempts WHERE job_id = $1 ORDER BY attempt_no DESC")
            .bind(job)
            .fetch_one(env.db.pool())
            .await
            .unwrap();
    attempt.resume_from_checkpoint_id = Some(first);
    let placement = Placement {
        node_id: Uuid::nil(),
        roles: vec![],
        cpu_millis: 0,
        mem_bytes: 0,
    };
    let resume = ResumeInputs::new(env.db.db().clone());
    let mut plan = LaunchPlan::default();
    resume
        .contribute(&job_row, &attempt, &placement, &mut plan)
        .await
        .unwrap();
    let files = env.service.files(first).await.unwrap();
    assert_eq!(plan.inputs.len(), files.len());
    for input in &plan.inputs {
        assert_eq!(input.name, RESUME_INPUT);
        let path = input.local_path.strip_prefix("resume_from/").unwrap();
        assert!(files.iter().any(|f| f.path == path), "{path}");
        assert_eq!(input.sha256.len(), 64);
    }
    // No pin, no inputs; a pin no longer COMMITTED fails the launch (the next retry re-picks).
    attempt.resume_from_checkpoint_id = None;
    let mut none = LaunchPlan::default();
    resume
        .contribute(&job_row, &attempt, &placement, &mut none)
        .await
        .unwrap();
    assert!(none.inputs.is_empty());
    sqlx::query("UPDATE checkpoints SET state = 'CORRUPT' WHERE id = $1")
        .bind(first)
        .execute(env.db.pool())
        .await
        .unwrap();
    attempt.resume_from_checkpoint_id = Some(first);
    let gone = resume
        .contribute(&job_row, &attempt, &placement, &mut LaunchPlan::default())
        .await;
    assert!(matches!(gone, Err(LaunchError::Fail(..))), "{gone:?}");
    // A branched run with no pin: its parent checkpoint became unusable (the scheduler pins
    // it while COMMITTED), so the launch fails instead of training from scratch.
    sqlx::query("UPDATE runs SET parent_checkpoint_id = $2 WHERE id = $1")
        .bind(job_row.run_id.unwrap())
        .bind(first)
        .execute(env.db.pool())
        .await
        .unwrap();
    attempt.resume_from_checkpoint_id = None;
    let orphan = resume
        .contribute(&job_row, &attempt, &placement, &mut LaunchPlan::default())
        .await;
    assert!(
        matches!(
            orphan,
            Err(LaunchError::Fail(
                mrl_domain::failure::FailureClass::UserConfig,
                _
            ))
        ),
        "{orphan:?}"
    );
    env.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn reorder_replay_and_final_replacement_keep_published_bytes_immutable() {
    let env = Env::start().await;
    let (run, _) = env.running_run(json!({})).await;
    let (first, _) = env.engine.stage_ordered(10, true, &[], true);
    env.wait_state(first, "COMMITTED").await;
    let weight = env
        .service
        .files(first)
        .await
        .unwrap()
        .into_iter()
        .find(|f| f.role == "weights")
        .unwrap();
    let store = env.store.org_store("local").await.unwrap();
    let staged = weight.staging_key.as_deref().unwrap();
    let published = store.get(&weight.object_key).await.unwrap();
    assert_ne!(staged, weight.object_key);
    let mut changed = published.to_vec();
    changed[0] ^= 1;
    store.put(staged, changed.into()).await.unwrap();
    env.engine.commit(first, &"0".repeat(64));
    let last = env.engine.checkpoint(20, true, &[]);
    env.wait_state(last, "COMMITTED").await;
    let late = env.engine.checkpoint(15, true, &[]);
    env.wait_state(late, "COMMITTED").await;
    assert!(!env.service.find(late).await.unwrap().unwrap().is_final);
    assert!(env.service.find(last).await.unwrap().unwrap().is_final);
    let first_row = env.service.find(first).await.unwrap().unwrap();
    assert_eq!(first_row.state, "COMMITTED");
    assert!(!first_row.is_final);
    assert_eq!(store.get(&weight.object_key).await.unwrap(), published);
    assert_eq!(env.latest(run).await, Some(last));
    env.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn bad_bytes_fail_commit_and_audit_failure_rolls_back_verification() {
    let env = Env::start().await;
    let (run, _) = env.running_run(json!({})).await;
    env.engine.set(Fault::Flip("weights.bin"));
    let bad = env.engine.checkpoint(5, false, &[]);
    env.wait_state(bad, "CORRUPT").await;
    assert_eq!(env.latest(run).await, None);

    let malformed = env.engine.checkpoint(6, false, &[("bad\0name", 1.0)]);
    env.wait_state(malformed, "CORRUPT").await;

    env.engine.set(Fault::None);
    let good = env.engine.checkpoint(10, false, &[]);
    env.wait_state(good, "COMMITTED").await;
    env.audit.reject_verify.store(true, Ordering::Relaxed);
    let verify = format!(
        "/api/v1/checkpoints/{}:verify",
        CheckpointId::from_uuid(good)
    );
    assert_eq!(env.post(&verify, json!({})).await.status, 503);
    let row = env.service.find(good).await.unwrap().unwrap();
    assert_eq!(row.verification_level.as_deref(), Some("manifest_head"));
    let store = env.store.org_store("local").await.unwrap();
    store
        .put(&env.object(good, "weights").await, b"bad".to_vec().into())
        .await
        .unwrap();
    assert_eq!(env.post(&verify, json!({})).await.status, 503);
    assert_eq!(env.state(good).await, "COMMITTED");
    assert_eq!(env.latest(run).await, Some(good));
    env.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn a_pending_final_waits_and_completes_only_at_the_reported_step() {
    let env = Env::start().await;
    let (_, job) = env.running_run(json!({"common": {"max_steps": 20}})).await;
    env.engine.set(Fault::Hold);
    let id = env.engine.checkpoint(20, true, &[]);
    env.until("commit waiting for upload", || async {
        env.service
            .find(id)
            .await
            .unwrap()
            .is_some_and(|row| row.commit_requested_at.is_some())
    })
    .await;
    env.finish_at(job, 21).await;
    env.service.tick(&env.chains).await;
    assert_eq!(env.job_state(job).await.0, "FINALIZING");
    let store = env.store.org_store("local").await.unwrap();
    for f in env.service.files(id).await.unwrap() {
        let path = env.engine.staging.join(format!(
            "checkpoints/{}/{}",
            CheckpointId::from_uuid(id),
            f.path
        ));
        store
            .put(&f.object_key, std::fs::read(path).unwrap().into())
            .await
            .unwrap();
    }
    env.wait_state(id, "COMMITTED").await;
    assert_eq!(
        env.job_state(job).await,
        ("FAILED".into(), Some("VERIFICATION_FAILED".into()))
    );
    env.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn retention_and_gc_preserve_a_checkpoint_referenced_by_an_ended_attempt() {
    let env = Env::start().await;
    let (_, job) = env
        .running_run(json!({"checkpoint": {"retention": {"keep_last_n": 1}}}))
        .await;
    let used = env.engine.checkpoint(10, false, &[]);
    env.wait_state(used, "COMMITTED").await;
    let last = env.engine.checkpoint(20, true, &[]);
    env.wait_state(last, "COMMITTED").await;
    env.finish(job).await;
    env.service.tick(&env.chains).await;
    assert_eq!(env.job_state(job).await.0, "COMPLETED");
    sqlx::query("UPDATE job_attempts SET resume_from_checkpoint_id = $1 WHERE job_id = $2")
        .bind(used)
        .bind(job)
        .execute(env.db.pool())
        .await
        .unwrap();

    cleanup::retention(&env.service).await.unwrap();
    cleanup::strip_completed(&env.service).await.unwrap();
    let row = env.service.find(used).await.unwrap().unwrap();
    assert_eq!(row.state, "COMMITTED");
    assert_eq!(row.kind, "full_resume");
    let store = env.store.org_store("local").await.unwrap();
    let optimizer = env.object(used, "optimizer").await;
    assert!(store.head(&optimizer).await.is_ok());

    env.service.corrupt(used, "test corruption").await.unwrap();
    sqlx::query("UPDATE checkpoints SET verified_at = now() - interval '1 hour' WHERE id = $1")
        .bind(used)
        .execute(env.db.pool())
        .await
        .unwrap();
    cleanup::staging_gc(&env.service).await.unwrap();
    cleanup::delete_queued(&env.service).await.unwrap();
    assert_eq!(env.state(used).await, "CORRUPT");
    assert!(store.head(&optimizer).await.is_ok());
    let path = format!("/api/v1/checkpoints/{}", CheckpointId::from_uuid(used));
    assert_eq!(env.send(Method::DELETE, &path, None).await.status, 409);
    env.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn active_evaluations_prevent_checkpoint_retention_and_deletion() {
    let env = Env::start().await;
    let (run, job) = env
        .running_run(json!({"checkpoint": {"retention": {"keep_last_n": 1}}}))
        .await;
    let used = env.engine.checkpoint(10, false, &[]);
    env.wait_state(used, "COMMITTED").await;
    let last = env.engine.checkpoint(20, true, &[]);
    env.wait_state(last, "COMMITTED").await;
    env.finish(job).await;
    env.service.tick(&env.chains).await;
    assert_eq!(env.job_state(job).await.0, "COMPLETED");

    let eval = Uuid::now_v7();
    let eval_job = Uuid::now_v7();
    sqlx::query(
        "WITH r AS (
           INSERT INTO runs (id, org_id, project_id, experiment_id, name, kind, algorithm_id,
                             base_model_version_id, status_summary, submit_key, submit_fingerprint, created_by)
           SELECT $2, org_id, project_id, experiment_id, 'fixture evaluation', 'EVAL', 'eval',
                  base_model_version_id, 'QUEUED', 'checkpoint-fixture', submit_fingerprint, created_by
           FROM runs WHERE id = $1 RETURNING *
         ), j AS (
           INSERT INTO jobs (id, org_id, project_id, kind, run_id, state, resource_request,
                             retry_policy, created_by)
           SELECT $5, org_id, project_id, 'EVAL', id, 'QUEUED', '{}', '{}', created_by FROM r
         ), s AS (
           INSERT INTO eval_suites (id, org_id, project_id, name, created_by)
           SELECT $3, org_id, project_id, 'retention-test', created_by FROM r RETURNING *
         ), v AS (
           INSERT INTO eval_suite_versions (id, suite_id, org_id, project_id, seq, spec,
                                            spec_sha256, dataset_version_ids, created_by)
           SELECT $3, s.id, s.org_id, s.project_id, 1, '{}', repeat('a', 64), ARRAY[]::uuid[],
                  s.created_by FROM s RETURNING id
         )
         INSERT INTO evaluations (id, org_id, project_id, run_id, suite_version_id, subject_kind,
                                  model_version_id, checkpoint_id, created_by)
         SELECT $3, r.org_id, r.project_id, r.id, v.id, 'checkpoint', r.base_model_version_id,
                $4, r.created_by FROM r CROSS JOIN v",
    )
    .bind(run)
    .bind(Uuid::now_v7())
    .bind(eval)
    .bind(used)
    .bind(eval_job)
    .execute(env.db.pool())
    .await
    .unwrap();
    let path = format!("/api/v1/checkpoints/{}", CheckpointId::from_uuid(used));
    for (job_state, eval_state) in [
        ("QUEUED", "PENDING"),
        ("RUNNING", "PENDING"),
        ("RETRY_WAIT", "PENDING"),
        ("COMPLETED", "SCORING"),
    ] {
        sqlx::query("UPDATE jobs SET state=$1 WHERE id=$2")
            .bind(job_state)
            .bind(eval_job)
            .execute(env.db.pool())
            .await
            .unwrap();
        sqlx::query(
            "UPDATE evaluations SET state=$1, results_checkpoint_id=$3, scoring_job_id=$4
               WHERE id=$2",
        )
        .bind(eval_state)
        .bind(eval)
        .bind((eval_state == "SCORING").then_some(last))
        .bind((eval_state == "SCORING").then_some(eval_job))
        .execute(env.db.pool())
        .await
        .unwrap();
        assert_eq!(
            env.send(Method::DELETE, &path, None).await.status,
            409,
            "{job_state}"
        );
        cleanup::retention(&env.service).await.unwrap();
        assert_eq!(env.state(used).await, "COMMITTED", "{job_state}");
    }

    sqlx::query(
        "UPDATE evaluations SET state = 'FAILED', results_checkpoint_id = NULL WHERE id = $1",
    )
    .bind(eval)
    .execute(env.db.pool())
    .await
    .unwrap();
    assert_eq!(env.send(Method::DELETE, &path, None).await.status, 204);
    env.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn missing_short_and_changed_files_make_checkpoints_corrupt_and_resume_falls_back() {
    let env = Env::start().await;
    let (run, _) = env.running_run(json!({})).await;
    let good = env.engine.checkpoint(10, false, &[]);
    env.wait_state(good, "COMMITTED").await;

    env.engine.set(Fault::Cut("weights.bin"));
    let short = env.engine.checkpoint(20, false, &[]);
    env.wait_state(short, "CORRUPT").await;
    env.wait_decision(short, CommitState::Corrupt).await;
    let reason = env
        .service
        .find(short)
        .await
        .unwrap()
        .unwrap()
        .corrupt_reason
        .unwrap();
    assert!(reason.contains("bytes in storage"), "{reason}");

    env.engine.set(Fault::Skip("optimizer.pt"));
    let missing = env.engine.checkpoint(30, false, &[]);
    // Open until the staging TTL (3 s), then CORRUPT.
    tokio::time::sleep(Duration::from_millis(500)).await;
    env.service.tick(&env.chains).await;
    assert_eq!(env.state(missing).await, "WRITING");
    env.wait_state(missing, "CORRUPT").await;
    assert_eq!(env.latest(run).await, Some(good));

    env.engine.set(Fault::None);
    let newer = env.engine.checkpoint(40, false, &[]);
    env.wait_state(newer, "COMMITTED").await;
    assert_eq!(env.service.resume_point(run).await.unwrap(), Some(newer));
    sqlx::query("UPDATE checkpoints SET safety_status = 'SUSPECT' WHERE id = $1")
        .bind(newer)
        .execute(env.service.db().pool())
        .await
        .unwrap();
    assert_eq!(env.latest(run).await, Some(newer));
    assert_eq!(env.service.resume_point(run).await.unwrap(), Some(good));
    sqlx::query("UPDATE checkpoints SET safety_status = 'UNKNOWN' WHERE id = $1")
        .bind(newer)
        .execute(env.service.db().pool())
        .await
        .unwrap();
    // A byte flipped in storage: the rehash finds it, the run falls back to `good`.
    let store = env.store.org_store("local").await.unwrap();
    let key = env.object(newer, "weights").await;
    let mut bytes = store.get(&key).await.unwrap().to_vec();
    bytes[0] ^= 1;
    store.put(&key, bytes.into()).await.unwrap();
    let r = env
        .post(
            &format!(
                "/api/v1/checkpoints/{}:verify",
                CheckpointId::from_uuid(newer)
            ),
            json!({}),
        )
        .await;
    assert_eq!(r.status, 200, "{}", r.text());
    assert_eq!(r.json()["state"], "CORRUPT");
    assert_eq!(env.latest(run).await, Some(good));
    assert_eq!(env.service.resume_point(run).await.unwrap(), Some(good));
    // Changed after commit, found at load (no rehash): CORRUPT, nothing left to resume from.
    let key = env.object(good, "optimizer").await;
    store.put(&key, b"x".to_vec().into()).await.unwrap();
    assert_eq!(env.service.resume_point(run).await.unwrap(), None);
    assert_eq!(env.state(good).await, "CORRUPT");
    env.stop().await;
}

/// P31 review #3: the agent restarted while it ran a `CheckpointDecision` and reported the
/// command FAILED `interrupted` (never run again). The core sends the decision again, so the
/// worker hears COMMITTED; another failure is not retried.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn an_interrupted_decision_is_sent_again() {
    let env = Env::start().await;
    env.running_run(json!({})).await;
    let ckpt = env.engine.checkpoint(150, false, &[]);
    env.wait_state(ckpt, "COMMITTED").await;
    env.wait_decision(ckpt, CommitState::Committed).await;
    let first: Uuid =
        sqlx::query_scalar("SELECT decision_command_id FROM checkpoints WHERE id = $1")
            .bind(ckpt)
            .fetch_one(env.db.pool())
            .await
            .unwrap();
    let fail = |id: Uuid, sub: &'static str| {
        sqlx::query(
            "UPDATE agent_commands SET state = 'FAILED',
               result = jsonb_build_object('accepted', false, 'failure', jsonb_build_object('sub_code', $2::text))
             WHERE id = $1",
        )
        .bind(id)
        .bind(sub)
        .execute(env.db.pool())
    };
    // The crash window: journaled, never applied, reported interrupted after the restart.
    fail(first, "interrupted").await.unwrap();
    env.engine.decisions.lock().unwrap().clear();
    env.wait_decision(ckpt, CommitState::Committed).await;
    let again: Uuid =
        sqlx::query_scalar("SELECT decision_command_id FROM checkpoints WHERE id = $1")
            .bind(ckpt)
            .fetch_one(env.db.pool())
            .await
            .unwrap();
    assert_ne!(again, first, "a new command carried it");
    // A decision the agent ran and refused is not sent again.
    fail(again, "attempt_unknown").await.unwrap();
    env.service.tick(&env.chains).await;
    let still: Uuid =
        sqlx::query_scalar("SELECT decision_command_id FROM checkpoints WHERE id = $1")
            .bind(ckpt)
            .fetch_one(env.db.pool())
            .await
            .unwrap();
    assert_eq!(still, again);
    env.stop().await;
}

/// P31 review #4: a checkpoint an attempt failed to stage (MRL-STORE-010) is re-hashed by
/// the core: intact, it is verified again; changed, it is CORRUPT and the run falls back.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn a_checkpoint_that_failed_to_stage_is_rehashed_by_the_core() {
    let env = Env::start().await;
    let (run, job) = env.running_run(json!({})).await;
    let older = env.engine.checkpoint(10, false, &[]);
    env.wait_state(older, "COMMITTED").await;
    let newer = env.engine.checkpoint(20, false, &[]);
    env.wait_state(newer, "COMMITTED").await;
    let staged_badly = |ckpt: Uuid| {
        sqlx::query(
            "UPDATE job_attempts SET resume_from_checkpoint_id = $2, ended_at = now(),
               exit_report = '{\"failure\": {\"sub_code\": \"MRL-STORE-010\"}}'
             WHERE id = (SELECT current_attempt_id FROM jobs WHERE id = $1)",
        )
        .bind(job)
        .bind(ckpt)
        .execute(env.db.pool())
    };
    // Intact bytes (the agent was wrong): verified again, still COMMITTED.
    staged_badly(older).await.unwrap();
    env.service.tick(&env.chains).await;
    let row = env.service.find(older).await.unwrap().unwrap();
    assert_eq!(row.state, "COMMITTED");
    assert_eq!(row.verification_level.as_deref(), Some("full_rehash"));
    // Changed in storage: CORRUPT, the run falls back to the older one.
    let store = env.store.org_store("local").await.unwrap();
    let key = env.object(newer, "weights").await;
    let mut bytes = store.get(&key).await.unwrap().to_vec();
    bytes[0] ^= 1;
    store.put(&key, bytes.into()).await.unwrap();
    staged_badly(newer).await.unwrap();
    env.service.tick(&env.chains).await;
    assert_eq!(env.state(newer).await, "CORRUPT");
    assert_eq!(env.latest(run).await, Some(older));
    env.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn stale_epochs_and_cancelled_jobs_never_commit() {
    let env = Env::start().await;
    let (run, job) = env.running_run(json!({})).await;
    // The attempt's lease is lost after staging: the commit is refused.
    env.engine.set(Fault::Hold);
    let (stale, sha) = env.engine.stage(10, false, &[]);
    env.until("staged", || async { env.state(stale).await == "WRITING" })
        .await;
    let mut tx = env.db.db().begin().await.unwrap();
    let row = env.lock(&mut tx, job).await;
    let attempt =
        JobTransitions::lock_attempt(&mut tx, Uuid::nil(), row.current_attempt_id.unwrap())
            .await
            .unwrap()
            .unwrap();
    JobTransitions::apply_attempt(
        &mut tx,
        &attempt,
        JobAttemptEvent::LoseLease,
        AttemptChange::default(),
    )
    .await
    .unwrap();
    tx.commit().await.unwrap();
    env.engine.set(Fault::None);
    env.engine.commit(stale, &sha);
    // The upload itself is never sent again by the core for a fenced attempt, so the commit
    // is decided by hand once the files are there.
    let files = env.service.files(stale).await.unwrap();
    let store = env.store.org_store("local").await.unwrap();
    for f in &files {
        let path = env.engine.staging.join(format!(
            "checkpoints/{}/{}",
            CheckpointId::from_uuid(stale),
            f.path
        ));
        store
            .put(&f.object_key, std::fs::read(path).unwrap().into())
            .await
            .unwrap();
    }
    env.wait_state(stale, "CORRUPT").await;
    let reason = env
        .service
        .find(stale)
        .await
        .unwrap()
        .unwrap()
        .corrupt_reason
        .unwrap();
    assert!(reason.contains("replaced attempt"), "{reason}");
    // A checkpoint staged with the old epoch afterwards is CORRUPT at once.
    let old = env.engine.checkpoint(20, false, &[]);
    env.until("old epoch refused", || async {
        env.state(old).await == "CORRUPT"
    })
    .await;
    assert_eq!(env.latest(run).await, None);

    // Cancel while uploading: the job is CANCELLING when the commit comes; never COMMITTED.
    let (run2, job2) = env.running_run(json!({})).await;
    env.engine.set(Fault::Hold);
    let (late, sha) = env.engine.stage(5, false, &[]);
    env.until("staged", || async { env.state(late).await == "WRITING" })
        .await;
    let mut tx = env.db.db().begin().await.unwrap();
    let row = env.lock(&mut tx, job2).await;
    JobTransitions::request_cancel(&mut tx, &row, "u")
        .await
        .unwrap();
    tx.commit().await.unwrap();
    for f in env.service.files(late).await.unwrap() {
        let path = env.engine.staging.join(format!(
            "checkpoints/{}/{}",
            CheckpointId::from_uuid(late),
            f.path
        ));
        store
            .put(&f.object_key, std::fs::read(path).unwrap().into())
            .await
            .unwrap();
    }
    env.engine.commit(late, &sha);
    env.wait_state(late, "CORRUPT").await;
    let reason = env
        .service
        .find(late)
        .await
        .unwrap()
        .unwrap()
        .corrupt_reason
        .unwrap();
    assert!(reason.contains("CANCELLING"), "{reason}");
    assert_eq!(env.latest(run2).await, None);
    env.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn concurrent_commits_serialize_and_latest_is_the_highest_step() {
    let env = Env::start().await;
    let (run, _) = env.running_run(json!({})).await;
    env.engine.set(Fault::Hold);
    let staged: Vec<(Uuid, String)> = (1..=4)
        .map(|s| env.engine.stage(s * 10, false, &[]))
        .collect();
    for (id, _) in &staged {
        env.until("staged", || async { env.state(*id).await == "WRITING" })
            .await;
        let store = env.store.org_store("local").await.unwrap();
        for f in env.service.files(*id).await.unwrap() {
            let path = env.engine.staging.join(format!(
                "checkpoints/{}/{}",
                CheckpointId::from_uuid(*id),
                f.path
            ));
            let bytes = std::fs::read(path).unwrap();
            store.put(&f.object_key, bytes.into()).await.unwrap();
        }
        sqlx::query("UPDATE checkpoints SET commit_requested_at = now() WHERE id = $1")
            .bind(id)
            .execute(env.db.pool())
            .await
            .unwrap();
    }
    // Every checkpoint committed by several callers at once, newest first.
    let mut tasks = Vec::new();
    for (id, _) in staged.iter().rev() {
        for _ in 0..3 {
            let (svc, id) = (env.service.clone(), *id);
            tasks.push(tokio::spawn(async move { svc.try_commit(id).await }));
        }
    }
    for t in tasks {
        t.await.unwrap().unwrap();
    }
    for (id, _) in &staged {
        assert_eq!(env.state(*id).await, "COMMITTED");
        let committed: i64 = sqlx::query_scalar(
            "SELECT count(*) FROM outbox_events WHERE aggregate_id = $1 AND type = 'checkpoint.committed'",
        )
        .bind(id)
        .fetch_one(env.db.pool())
        .await
        .unwrap();
        assert_eq!(committed, 1);
    }
    assert_eq!(env.latest(run).await, Some(staged[3].0));
    let list = format!("/api/v1/runs/{}/checkpoints", RunId::from_uuid(run));
    let r = env.get(&format!("{list}?limit=3")).await;
    let steps: Vec<i64> = r.json()["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| i["step"].as_i64().unwrap())
        .collect();
    assert_eq!(steps, [40, 30, 20]);
    let next = r.json()["next_cursor"].as_str().unwrap().to_owned();
    let r = env.get(&format!("{list}?limit=3&cursor={next}")).await;
    assert_eq!(r.json()["items"][0]["step"], 10, "{}", r.text());
    assert!(r.json()["next_cursor"].is_null());

    // Retention keeps the newest two (and refuses to delete what is in use).
    cleanup::retention(&env.service).await.unwrap();
    assert_eq!(env.state(staged[0].0).await, "TOMBSTONED");
    assert_eq!(env.state(staged[1].0).await, "TOMBSTONED");
    assert_eq!(env.state(staged[2].0).await, "COMMITTED");
    let latest = CheckpointId::from_uuid(staged[3].0);
    let r = env
        .send(
            Method::DELETE,
            &format!("/api/v1/checkpoints/{latest}"),
            None,
        )
        .await;
    assert_eq!(r.status, 409, "{}", r.text());
    assert_eq!(r.json()["code"], "MRL-CONFLICT-230");
    let other = CheckpointId::from_uuid(staged[2].0);
    let r = env
        .send(
            Method::DELETE,
            &format!("/api/v1/checkpoints/{other}"),
            None,
        )
        .await;
    assert_eq!(r.status, 204, "{}", r.text());
    let r = env
        .send(
            Method::DELETE,
            &format!("/api/v1/checkpoints/{other}"),
            None,
        )
        .await;
    assert_eq!(r.status, 204);
    let r = env
        .post(&format!("/api/v1/checkpoints/{other}:verify"), json!({}))
        .await;
    assert_eq!(r.json()["code"], "MRL-STATE-230");
    let key = env.object(staged[0].0, "weights").await;
    assert!(cleanup::delete_queued(&env.service).await.unwrap() >= 9);
    let store = env.store.org_store("local").await.unwrap();
    assert!(
        store.head(&key).await.is_err(),
        "tombstoned objects are deleted"
    );
    let r = env.get(&list).await;
    assert_eq!(
        r.json()["items"].as_array().unwrap().len(),
        1,
        "{}",
        r.text()
    );
    env.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn resume_at_budget_adopts_only_the_reported_committed_resume_checkpoint() {
    use mrl_domain::failure::{FailureClass, FailureCode};

    let env = Env::start().await;
    for (step, report_resume, expected) in [
        (9, true, "FAILED"),
        (10, false, "FAILED"),
        (10, true, "COMPLETED"),
        (11, true, "COMPLETED"),
    ] {
        let (run, job) = env
            .running_run(json!({"common": {"max_steps": 10}, "metrics": {"required": ["loss"]}}))
            .await;
        let checkpoint = env.engine.checkpoint(step, false, &[("loss", 0.5)]);
        env.wait_state(checkpoint, "COMMITTED").await;

        let mut tx = env.db.db().begin().await.unwrap();
        let row = env.lock(&mut tx, job).await;
        let first =
            JobTransitions::lock_attempt(&mut tx, Uuid::nil(), row.current_attempt_id.unwrap())
                .await
                .unwrap()
                .unwrap();
        JobTransitions::apply_attempt(
            &mut tx,
            &first,
            JobAttemptEvent::Kill,
            AttemptChange::default(),
        )
        .await
        .unwrap();
        let mut row = JobTransitions::fail_or_retry(
            &mut tx,
            &row,
            FailureCode::class_only(FailureClass::NodeLost),
            "node gone",
        )
        .await
        .unwrap();
        for event in [JobEvent::Retry, JobEvent::Place] {
            row =
                JobTransitions::apply(&mut tx, &row, event, Owner::Scheduler, JobChange::default())
                    .await
                    .unwrap();
        }
        let (row, mut resumed) = JobTransitions::launch(&mut tx, &row, Some(checkpoint))
            .await
            .unwrap();
        for event in [JobAttemptEvent::Acknowledge, JobAttemptEvent::Start] {
            resumed =
                JobTransitions::apply_attempt(&mut tx, &resumed, event, AttemptChange::default())
                    .await
                    .unwrap();
        }
        let row = JobTransitions::apply(
            &mut tx,
            &row,
            JobEvent::Start,
            Owner::Jobs,
            JobChange::default(),
        )
        .await
        .unwrap();
        let reported = if report_resume {
            CheckpointId::from_uuid(checkpoint)
        } else {
            CheckpointId::new()
        };
        JobTransitions::apply_attempt(
            &mut tx,
            &resumed,
            JobAttemptEvent::ExitOk,
            AttemptChange {
                exit_report: Some(json!({
                    "last_committed_checkpoint_id": reported.to_string(),
                    "final_metrics": {},
                })),
                ..AttemptChange::default()
            },
        )
        .await
        .unwrap();
        JobTransitions::apply(
            &mut tx,
            &row,
            JobEvent::Finish,
            Owner::Jobs,
            JobChange::default(),
        )
        .await
        .unwrap();
        tx.commit().await.unwrap();

        env.service.tick(&env.chains).await;
        let (state, failure) = env.job_state(job).await;
        assert_eq!(
            state, expected,
            "step {step}, reported resume {report_resume}"
        );
        if expected == "FAILED" {
            assert_eq!(failure.as_deref(), Some("VERIFICATION_FAILED"));
        }
        let final_id: Option<Uuid> =
            sqlx::query_scalar("SELECT final_checkpoint_id FROM runs WHERE id = $1")
                .bind(run)
                .fetch_one(env.db.pool())
                .await
                .unwrap();
        assert_eq!(final_id, (expected == "COMPLETED").then_some(checkpoint));
        let saved = env.service.find(checkpoint).await.unwrap().unwrap();
        assert_eq!(saved.is_final, expected == "COMPLETED");
        assert_eq!(saved.attempt_id, first.id);
    }
    env.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn a_finished_job_without_a_final_checkpoint_fails_verification() {
    let env = Env::start().await;
    let (_, job) = env.running_run(json!({})).await;
    let some = env.engine.checkpoint(10, false, &[]);
    env.wait_state(some, "COMMITTED").await;
    env.finish(job).await;
    env.service.tick(&env.chains).await;
    assert_eq!(
        env.job_state(job).await,
        ("FAILED".to_owned(), Some("VERIFICATION_FAILED".to_owned()))
    );

    // A final checkpoint that misses a required metric fails too.
    let (_, job) = env
        .running_run(json!({"metrics": {"required": ["train/loss"]}}))
        .await;
    let last = env.engine.checkpoint(10, true, &[]);
    env.wait_state(last, "COMMITTED").await;
    env.finish(job).await;
    env.service.tick(&env.chains).await;
    let (state, class) = env.job_state(job).await;
    assert_eq!(
        (state.as_str(), class.as_deref()),
        ("FAILED", Some("VERIFICATION_FAILED"))
    );
    let reason: Value = sqlx::query_scalar("SELECT state_reason FROM jobs WHERE id = $1")
        .bind(job)
        .fetch_one(env.db.pool())
        .await
        .unwrap();
    assert!(reason.to_string().contains("train/loss"), "{reason}");

    // A required metric the run streamed (P22's stored series) counts without the report.
    let (run, job) = env
        .running_run(json!({"metrics": {"required": ["train/loss"]}}))
        .await;
    mrl_server::modules::telemetry::rollup::ensure_partitions(
        env.db.db(),
        time::OffsetDateTime::now_utc(),
    )
    .await
    .unwrap();
    env.db
        .seed(&format!(
            "WITH s AS (INSERT INTO metric_series (org_id, run_id, name, freshness, declared)
               SELECT org_id, id, 'train/loss', 'live', true FROM runs WHERE id = '{run}' RETURNING id)
             INSERT INTO metric_points (series_id, attempt_id, attempt_no, batch_id, step, ts, value)
               SELECT s.id, '{run}', 1, 1, 10, now(), 0.5 FROM s"
        ))
        .await;
    let last = env.engine.checkpoint(10, true, &[]);
    env.wait_state(last, "COMMITTED").await;
    env.finish(job).await;
    env.service.tick(&env.chains).await;
    assert_eq!(env.job_state(job).await, ("COMPLETED".to_owned(), None));
    env.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn emergency_and_time_based_checkpoints_reach_the_worker() {
    let env = Env::start().await;
    let (_, job) = env
        .running_run(json!({"checkpoint": {"time_based": 1}}))
        .await;
    // The background tick commits once the upload is in.
    let (svc, chains) = (env.service.clone(), env.chains.clone());
    let ticker = tokio::spawn(async move {
        loop {
            svc.tick(&chains).await;
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    });
    let out = env
        .service
        .emergency_checkpoint(job, "guard_soft_threshold", Duration::from_secs(20))
        .await
        .unwrap();
    let EmergencyOutcome::Committed(id) = out else {
        panic!("expected a committed checkpoint, got {out:?}");
    };
    assert_eq!(env.state(id).await, "COMMITTED");
    // It is the checkpoint that answers this request (its id came back with it, INT-1).
    let answers: Vec<String> =
        sqlx::query_scalar("SELECT request_ids FROM checkpoints WHERE id = $1")
            .bind(id)
            .fetch_one(env.db.pool())
            .await
            .unwrap();
    assert_eq!(answers.len(), 1, "{answers:?}");
    ticker.abort();
    let _ = ticker.await;
    // Nothing for a minute: the cadence asks for a checkpoint (once per period).
    env.db
        .seed(
            "UPDATE job_attempts SET started_at = now() - interval '1 hour', created_at = now() - interval '1 hour'; \
             UPDATE checkpoints SET created_at = now() - interval '1 hour'; \
             UPDATE agent_commands SET created_at = now() - interval '1 hour';",
        )
        .await;
    env.service.tick(&env.chains).await;
    env.service.tick(&env.chains).await;
    let asked: Vec<Vec<u8>> = sqlx::query_scalar(
        "SELECT payload FROM agent_commands WHERE kind = 'CheckpointAttempt' AND created_at > now() - interval '1 minute'",
    )
    .fetch_all(env.db.pool())
    .await
    .unwrap();
    assert_eq!(asked.len(), 1);
    let cmd = <Command as prost::Message>::decode(asked[0].as_slice()).unwrap();
    let Some(command::Kind::CheckpointAttempt(c)) = cmd.kind else {
        panic!("not a checkpoint request");
    };
    assert_eq!(c.reason, "time_based");
    env.engine.set(Fault::NoCheckpoint);
    assert_eq!(
        env.service
            .emergency_checkpoint(job, "guard", Duration::from_millis(450))
            .await
            .unwrap(),
        EmergencyOutcome::TimedOut,
    );
    // A job with no running attempt: refused at once.
    let mut tx = env.db.db().begin().await.unwrap();
    let row = env.lock(&mut tx, job).await;
    JobTransitions::request_cancel(&mut tx, &row, "u")
        .await
        .unwrap();
    tx.commit().await.unwrap();
    let out = env
        .service
        .emergency_checkpoint(job, "guard", Duration::from_secs(1))
        .await
        .unwrap();
    assert!(matches!(out, EmergencyOutcome::Refused(_)), "{out:?}");
    env.stop().await;
}

#[tokio::test]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn team_checkpoint_routes_and_cursors_respect_project_and_org_scope() {
    use crate::supabase::{
        core::{Auth, CoreServer},
        MockSupabase, MockUser,
    };
    use mrl_domain::{
        ids::{OrgId, UserId, WorkspaceId},
        rbac::Role,
    };
    use mrl_server::{
        http::pagination::encode_cursor,
        modules::tenancy::{bind_role, Scope},
    };

    let sb = MockSupabase::start().await;
    let core = CoreServer::start(Mode::Team, &sb, TestDb::new().await, Arc::default()).await;
    let (org, other) = (OrgId::new(), OrgId::new());
    for o in [org, other] {
        let w = WorkspaceId::new().as_uuid();
        let o = o.as_uuid();
        core.db
            .seed(&format!(
            "INSERT INTO organizations (id, slug, name, kind) VALUES ('{o}', '{o}', 'Team', 'team');
             INSERT INTO workspaces (id, org_id, slug, name) VALUES ('{w}', '{o}', 'main', 'Main');"
        ))
            .await;
    }
    let auth_user = MockUser::new("checkpoint@example.com", "Viewer");
    let auth = Auth::Bearer(sb.access_token(&auth_user, 600));
    assert_eq!(
        core.call(Method::GET, "/api/v1/auth/me", &auth, None)
            .await
            .status,
        200
    );
    let uid: Uuid = sqlx::query_scalar("SELECT id FROM users WHERE supabase_user_id = $1")
        .bind(auth_user.id)
        .fetch_one(core.db.pool())
        .await
        .unwrap();
    let visible = ProjectId::new();
    let cases = [
        (org, visible, 1),
        (org, ProjectId::new(), 100),
        (other, ProjectId::new(), 100),
    ];
    let mut records = Vec::new();
    for (o, project, step) in cases {
        let (p, o) = (project.as_uuid(), o.as_uuid());
        let (e, r, j, a, c) = (
            Uuid::now_v7(),
            Uuid::now_v7(),
            Uuid::now_v7(),
            Uuid::now_v7(),
            Uuid::now_v7(),
        );
        core.db.seed(&format!(
            "INSERT INTO projects (id, org_id, workspace_id, slug, name)
               SELECT '{p}', '{o}', id, '{p}', 'Project' FROM workspaces WHERE org_id = '{o}';
             INSERT INTO experiments (id, org_id, project_id, name, created_by)
               VALUES ('{e}', '{o}', '{p}', 'Experiment', 'seed');
             INSERT INTO runs (id, org_id, project_id, experiment_id, name, kind, algorithm_id,
                 base_model_version_id, submit_key, submit_fingerprint, created_by)
               VALUES ('{r}', '{o}', '{p}', '{e}', 'Run', 'TRAIN', 'sft', '{a}', '{r}', '', 'seed');
             INSERT INTO jobs (id, org_id, project_id, kind, run_id, state, resource_request, retry_policy, created_by)
               VALUES ('{j}', '{o}', '{p}', 'TRAIN', '{r}', 'FAILED', '{{}}', '{{}}', 'seed');
             INSERT INTO job_attempts (id, org_id, job_id, attempt_no, epoch, state)
               VALUES ('{a}', '{o}', '{j}', 1, 1, 'EXITED_ERROR');
             INSERT INTO checkpoints (id, org_id, storage_org, run_id, job_id, attempt_id, attempt_epoch,
                 global_step, kind, layout, state)
               VALUES ('{c}', '{o}', '{o}', '{r}', '{j}', '{a}', 1, {step}, 'weights_only', 'fake-v1', 'COMMITTED');"
        )).await;
        records.push((RunId::from_uuid(r), CheckpointId::from_uuid(c)));
    }
    let mut tx = core.db.db().begin().await.unwrap();
    bind_role(
        &mut tx,
        org,
        UserId::from_uuid(uid),
        Role::Viewer,
        Scope::Project(visible),
    )
    .await
    .unwrap();
    tx.commit().await.unwrap();

    let (run, ckpt) = records[0];
    let list = format!("/api/v1/runs/{run}/checkpoints");
    let detail = format!("/api/v1/checkpoints/{ckpt}");
    assert_eq!(
        core.call(Method::GET, &list, &auth, None).await.json()["items"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    assert_eq!(
        core.call(Method::GET, &detail, &auth, None).await.status,
        200
    );
    assert_eq!(
        core.call(Method::POST, &format!("{detail}:verify"), &auth, None)
            .await
            .status,
        403
    );
    assert_eq!(
        core.call(Method::DELETE, &detail, &auth, None).await.status,
        403
    );

    for (hidden_run, hidden) in &records[1..] {
        let path = format!("/api/v1/checkpoints/{hidden}");
        for (method, path) in [
            (
                Method::GET,
                format!("/api/v1/runs/{hidden_run}/checkpoints"),
            ),
            (Method::GET, path.clone()),
            (Method::POST, format!("{path}:verify")),
            (Method::DELETE, path),
        ] {
            assert_eq!(core.call(method, &path, &auth, None).await.status, 404);
        }
        let cursor = encode_cursor(&hidden.to_string());
        let page = core
            .call(Method::GET, &format!("{list}?cursor={cursor}"), &auth, None)
            .await;
        assert_eq!(page.json()["items"], json!([]));
    }
    sqlx::query("UPDATE projects SET deleted_at = now() WHERE id = $1")
        .bind(visible.as_uuid())
        .execute(core.db.pool())
        .await
        .unwrap();
    assert_eq!(
        core.call(Method::GET, &detail, &auth, None).await.status,
        404
    );
    assert_eq!(core.call(Method::GET, &list, &auth, None).await.status, 404);
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL"]
async fn p37_retention_preserves_the_latest_usable_training_state() {
    let env = Env::start().await;
    let (run, _) = env
        .running_run(json!({"checkpoint": {"retention": {"keep_last_n": 1}}}))
        .await;
    let full = env.engine.checkpoint(10, false, &[]);
    env.wait_state(full, "COMMITTED").await;
    let latest = env.engine.checkpoint(20, false, &[]);
    env.wait_state(latest, "COMMITTED").await;
    sqlx::query("UPDATE checkpoints SET kind='weights_only' WHERE id=$1")
        .bind(latest)
        .execute(env.db.pool())
        .await
        .unwrap();
    cleanup::retention(&env.service).await.unwrap();
    assert_eq!(env.state(full).await, "COMMITTED");
    assert_eq!(env.service.resume_point(run).await.unwrap(), Some(full));
    // A non-Trainer adapter can supply the four state roles under different names.
    env.db.seed(&format!(
        "UPDATE checkpoints SET kind='adapter_only', layout='generic-adapter-v1' WHERE id='{latest}';
         UPDATE checkpoint_files SET role='adapter' WHERE checkpoint_id='{latest}' AND role='weights';"
    )).await;
    assert_eq!(env.service.resume_point(run).await.unwrap(), Some(full));
    env.db.seed(&format!(
        "INSERT INTO checkpoint_files (checkpoint_id,org_id,path,role,object_key,sha256,size_bytes)
         SELECT checkpoint_id,org_id,state_role,state_role,object_key,sha256,size_bytes
         FROM checkpoint_files CROSS JOIN unnest(ARRAY['scheduler','rng','trainer_state']) AS state_role
         WHERE checkpoint_id='{latest}' AND role='optimizer';"
    )).await;
    assert_eq!(env.service.resume_point(run).await.unwrap(), Some(latest));
    env.db
        .seed(&format!(
            "UPDATE checkpoints SET kind='weights_only' WHERE id='{latest}'"
        ))
        .await;
    let path = format!("/api/v1/checkpoints/{}", CheckpointId::from_uuid(full));
    assert_eq!(env.send(Method::DELETE, &path, None).await.status, 409);
    env.stop().await;
}

fn tensors(names: &[&str]) -> Vec<u8> {
    let mut header = json!({"__metadata__":{"format":"pt"}});
    for (i, name) in names.iter().enumerate() {
        header[name] = json!({"dtype":"F32","shape":[1,1],"data_offsets":[4*i,4*i+4]});
    }
    let header = header.to_string();
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header.as_bytes());
    bytes.resize(bytes.len() + 4 * names.len(), 0);
    bytes
}

impl Env {
    async fn trl_run(&self, strategy: &str) -> Uuid {
        use mrl_server::modules::engines;
        let (run, _) = self
            .running_run(json!({
                "common":{"update":{"strategy":strategy}},
                "checkpoint":{"retention":{"keep_last_n":1}}
            }))
            .await;
        let bundles = engines::embedded_bundles().unwrap();
        let trl = bundles.iter().find(|b| b.name == "trl").unwrap();
        engines::store::register(self.db.db(), &[trl], false)
            .await
            .unwrap();
        self.db
            .seed(&format!(
                "UPDATE runs SET engine_version_id=(SELECT ev.id FROM engine_versions ev
              JOIN training_engines te ON te.id=ev.engine_id WHERE te.name='trl') WHERE id='{run}'"
            ))
            .await;
        run
    }

    async fn trainer_save(
        &self,
        step: u64,
        adapter: bool,
        mut files: Vec<(&str, &str, Vec<u8>)>,
    ) -> Uuid {
        if !files.iter().any(|f| f.0 == "trainer_state.json") {
            files.push((
                "trainer_state.json",
                "trainer_state",
                json!({"global_step":step}).to_string().into_bytes(),
            ));
        }
        files.extend([
            ("optimizer.pt", "optimizer", vec![1]),
            ("scheduler.pt", "scheduler", vec![1]),
            ("rng_state.pth", "rng", vec![1]),
            ("training_args.bin", "weights", vec![1]),
        ]);
        let (id, sha) = self.engine.stage_files(
            step,
            false,
            &[],
            false,
            Save {
                engine: "trl",
                format: "hf-trainer-v1",
                adapter: adapter.then(
                    || json!({"method":"lora","rank":1,"alpha":2,"target_modules":["q_proj"]}),
                ),
                files,
            },
        );
        self.engine.commit(id, &sha);
        self.wait_state(id, "COMMITTED").await;
        id
    }

    async fn kept(&self, run: Uuid, good: Uuid) {
        cleanup::retention(&self.service).await.unwrap();
        assert_eq!(self.state(good).await, "COMMITTED");
        assert_eq!(self.service.resume_point(run).await.unwrap(), Some(good));
    }
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL"]
async fn p37_incomplete_trainer_saves_cannot_displace_the_resume_point() {
    let env = Env::start().await;
    let run = env.trl_run("full").await;
    let prior = env
        .trainer_save(
            1,
            false,
            vec![("model.safetensors", "weights", tensors(&["x"]))],
        )
        .await;
    let a = "model-00001-of-00002.safetensors";
    let b = "model-00002-of-00002.safetensors";
    let index = (
        "model.safetensors.index.json",
        "weights",
        json!({"weight_map":{"x":a,"y":b}}).to_string().into_bytes(),
    );
    let first = (a, "weights", tensors(&["x"]));
    let second = (b, "weights", tensors(&["y"]));
    let mut truncated = tensors(&["y"]);
    truncated.pop();
    let lora_a = "base_model.model.q_proj.lora_A.weight";
    let lora_b = "base_model.model.q_proj.lora_B.weight";
    for (i, files) in [
        vec![("model.safetensors", "weights", tensors(&[lora_a, lora_b]))],
        vec![
            (
                index.0,
                "weights",
                json!({"weight_map":{(lora_a):a,(lora_b):b}})
                    .to_string()
                    .into_bytes(),
            ),
            (a, "weights", tensors(&[lora_a])),
            (b, "weights", tensors(&[lora_b])),
        ],
        vec![index.clone()],
        vec![index.clone(), first.clone()],
        vec![index.clone(), first.clone(), (b, "weights", vec![])],
        vec![
            index.clone(),
            first.clone(),
            (b, "weights", b"garbage".to_vec()),
        ],
        vec![index.clone(), first.clone(), (b, "weights", truncated)],
        vec![index.clone(), first.clone(), (b, "other", tensors(&["y"]))],
        vec![
            index.clone(),
            first.clone(),
            (b, "weights", tensors(&["unrelated"])),
        ],
        vec![
            index.clone(),
            first.clone(),
            ("other.safetensors", "weights", tensors(&["y"])),
        ],
        vec![
            (index.0, "weights", b"{}".to_vec()),
            first.clone(),
            second.clone(),
        ],
        vec![("model.safetensors", "weights", b"bad".to_vec())],
    ]
    .into_iter()
    .enumerate()
    {
        env.trainer_save(i as u64 + 2, false, files).await;
        env.kept(run, prior).await;
    }
    let latest = env
        .trainer_save(20, false, vec![index, first, second])
        .await;
    for path in [
        "optimizer.pt",
        "scheduler.pt",
        "rng_state.pth",
        "trainer_state.json",
        a,
        b,
        "model.safetensors.index.json",
    ] {
        assert_eq!(env.service.resume_point(run).await.unwrap(), Some(latest));
        env.db.seed(&format!(
            "UPDATE checkpoint_files SET path='nested/{path}' WHERE checkpoint_id='{latest}' AND path='{path}'"
        )).await;
        env.kept(run, prior).await;
        env.db.seed(&format!(
            "UPDATE checkpoint_files SET path='{path}' WHERE checkpoint_id='{latest}' AND path='nested/{path}'"
        )).await;
    }
    // On upgrade neither old save is eligible until the server reads its objects.
    env.db
        .seed(&format!(
            "UPDATE checkpoints SET hf_resume_files=NULL WHERE run_id='{run}'"
        ))
        .await;
    cleanup::retention(&env.service).await.unwrap();
    assert_eq!(env.state(prior).await, "COMMITTED");
    assert_eq!(env.service.resume_point(run).await.unwrap(), None);
    env.service.tick(&env.chains).await;
    env.kept(run, latest).await;
    assert_eq!(env.state(prior).await, "TOMBSTONED");
    for (engine, format) in [("trl", "fake-v1"), ("fake", "hf-trainer-v1")] {
        let (spoof, sha) = env.engine.stage_files(
            21,
            false,
            &[],
            false,
            Save {
                engine,
                format,
                adapter: None,
                files: vec![("model.safetensors", "weights", tensors(&["x"]))],
            },
        );
        env.engine.commit(spoof, &sha);
        env.wait_state(spoof, "CORRUPT").await;
        assert_eq!(env.latest(run).await, Some(latest));
    }
    env.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL"]
async fn p37_trainer_requires_the_runs_adapter_and_valid_lora_weights() {
    let env = Env::start().await;
    let run = env.trl_run("lora").await;
    let config = (
        "adapter_config.json",
        "adapter",
        br#"{"peft_type":"LORA","r":1,"lora_alpha":2,"target_modules":["q_proj"]}"#.to_vec(),
    );
    let weights = (
        "adapter_model.safetensors",
        "adapter",
        tensors(&["q_proj.lora_A.weight", "q_proj.lora_B.weight"]),
    );
    let prior = env
        .trainer_save(1, true, vec![config.clone(), weights.clone()])
        .await;
    for (i, files) in [
        vec![config.clone(), (weights.0, "adapter", b"bad".to_vec())],
        vec![
            config.clone(),
            (weights.0, "adapter", tensors(&["q_proj.lora_A.weight"])),
        ],
        vec![(config.0, "adapter", b"{}".to_vec()), weights.clone()],
        vec![config.clone(), (weights.0, "weights", weights.2.clone())],
        vec![weights.clone()],
        vec![config],
    ]
    .into_iter()
    .enumerate()
    {
        env.trainer_save(i as u64 + 2, true, files).await;
        env.kept(run, prior).await;
    }
    let wrong = env
        .trainer_save(
            20,
            false,
            vec![("model.safetensors", "weights", tensors(&["x"]))],
        )
        .await;
    env.kept(run, prior).await;
    env.db
        .seed(&format!(
            "UPDATE checkpoints SET layout='fake-v1' WHERE id='{wrong}'"
        ))
        .await;
    env.kept(run, prior).await;
    env.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL"]
async fn p37_trainer_step_must_match_on_commit_and_backfill() {
    let env = Env::start().await;
    let run = env.trl_run("full").await;
    let model = ("model.safetensors", "weights", tensors(&["x"]));
    let prior = env.trainer_save(1, false, vec![model.clone()]).await;
    for (i, state) in [
        "not json",
        "{}",
        r#"{"global_step":1}"#,
        r#"{"global_step":"5"}"#,
        r#"{"global_step":6.0}"#,
    ]
    .into_iter()
    .enumerate()
    {
        let bad = env
            .trainer_save(
                i as u64 + 2,
                false,
                vec![
                    model.clone(),
                    (
                        "trainer_state.json",
                        "trainer_state",
                        state.as_bytes().to_vec(),
                    ),
                ],
            )
            .await;
        env.kept(run, prior).await;
        env.db
            .seed(&format!(
                "UPDATE checkpoints SET hf_resume_files=NULL WHERE id IN ('{prior}', '{bad}')"
            ))
            .await;
        env.service.tick(&env.chains).await;
        env.kept(run, prior).await;
    }
    env.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL"]
async fn p37_node_loss_waits_for_legacy_verification_then_rechecks_recovery() {
    let env = Env::with_scheduler(true).await;
    // The test creates the running attempt itself. Only recovery should run.
    env.db
        .seed("UPDATE compute_pools SET flags = '{paused}'")
        .await;
    for valid in [true, false] {
        let run = env.trl_run("full").await;
        let mut files = vec![("model.safetensors", "weights", tensors(&["x"]))];
        if !valid {
            files.push(("trainer_state.json", "trainer_state", b"{}".to_vec()));
        }
        let save = env.trainer_save(10, false, files).await;
        let job: Uuid = sqlx::query_scalar("SELECT job_id FROM checkpoints WHERE id=$1")
            .bind(save)
            .fetch_one(env.db.pool())
            .await
            .unwrap();
        env.db.seed(&format!(
            "INSERT INTO attempt_placements (attempt_id, node_id, org_id, node_rank, rank_lo, rank_hi)
               SELECT attempt_id, '{}', org_id, 0, 0, 0 FROM checkpoints WHERE id='{save}';
             UPDATE checkpoints SET hf_resume_files=NULL WHERE id='{save}'", env.node
        )).await;
        env.self_fence();
        env.until("the original attempt to be fenced", || async {
            env.db
                .count(&format!(
                    "job_attempts WHERE job_id='{job}' AND state='LOST'"
                ))
                .await
                == 1
        })
        .await;
        assert_eq!(env.job_state(job).await.0, "RUNNING");
        assert_eq!(env.db.count("guardian_recovery_holds").await, 0);
        env.service.tick(&env.chains).await;
        let expected = if valid { "RETRY_WAIT" } else { "FAILED" };
        env.until("the scheduler to retry its decision", || async {
            env.job_state(job).await.0 == expected
        })
        .await;
        if valid {
            assert_eq!(env.service.resume_point(run).await.unwrap(), Some(save));
            assert_eq!(env.db.count("guardian_recovery_holds").await, 0);
        } else {
            assert_eq!(env.job_state(job).await.1.as_deref(), Some("SAFETY_HALT"));
            assert_eq!(env.db.count("guardian_recovery_holds").await, 1);
        }
    }
    env.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL"]
async fn p37_backfill_storage_errors_do_not_starve_other_saves() {
    let env = Env::start().await;
    let run = env.trl_run("full").await;
    let model = ("model.safetensors", "weights", tensors(&["x"]));
    let first = env.trainer_save(1, false, vec![model.clone()]).await;
    for step in 2..=10 {
        env.trainer_save(step, false, vec![model.clone()]).await;
    }
    let good = env.trainer_save(11, false, vec![model.clone()]).await;
    env.trainer_save(12, false, vec![model]).await;
    // A bad storage scope fails before the good row in the same batch.
    // The ten failed rows must also let the oldest save through next tick.
    env.db
        .seed(&format!(
            "UPDATE checkpoints SET hf_resume_files=NULL,
           storage_org=CASE WHEN global_step NOT IN (1,11) THEN 'bad/scope' ELSE storage_org END
         WHERE run_id='{run}'"
        ))
        .await;
    env.service.tick(&env.chains).await;
    assert_eq!(env.service.resume_point(run).await.unwrap(), Some(good));
    env.service.tick(&env.chains).await;
    assert_eq!(
        env.db
            .count(&format!(
                "checkpoints WHERE id='{first}' AND hf_resume_files IS NOT NULL"
            ))
            .await,
        1
    );
    assert_eq!(
        env.db
            .count("checkpoints WHERE hf_resume_files IS NULL")
            .await,
        10
    );
    env.db
        .seed("UPDATE checkpoints SET storage_org='local'")
        .await;
    env.service.tick(&env.chains).await;
    assert_eq!(
        env.service.resume_point(run).await.unwrap(),
        env.latest(run).await
    );
    env.stop().await;
}

impl Env {
    fn self_fence(&self) {
        use mrl_proto::agent::v1::{AttemptPhase, AttemptStatus};
        let reference = self.engine.attempt.lock().unwrap().clone();
        self.engine
            .link
            .lock()
            .unwrap()
            .as_ref()
            .unwrap()
            .send_control(agent_message::Body::AttemptStatus(AttemptStatus {
                attempt: reference,
                phase: AttemptPhase::SelfFenced as i32,
                time: Some(prost_types::Timestamp::default()),
                ..Default::default()
            }))
            .unwrap();
    }
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL"]
async fn p37_disabled_and_third_loss_hold_even_when_storage_cannot_check_a_save() {
    let env = Env::with_scheduler(true).await;
    env.db
        .seed("UPDATE compute_pools SET flags='{paused}'")
        .await;
    for disabled in [false, true] {
        let run = env.trl_run("full").await;
        let save = env
            .trainer_save(
                1,
                false,
                vec![("model.safetensors", "weights", tensors(&["x"]))],
            )
            .await;
        let job: Uuid = sqlx::query_scalar("SELECT job_id FROM checkpoints WHERE id=$1")
            .bind(save)
            .fetch_one(env.db.pool())
            .await
            .unwrap();
        if disabled {
            env.db
                .seed(&format!(
                    "INSERT INTO guardian_settings VALUES ('{}',0.1,false,20)",
                    env.node
                ))
                .await;
        }
        let losses = if disabled { 1 } else { 3 };
        for loss in 1..=losses {
            if loss > 1 {
                env.start_attempt(job, Some(save)).await;
            }
            env.db.seed(&format!(
                "INSERT INTO attempt_placements (attempt_id,node_id,org_id,node_rank,rank_lo,rank_hi)
                 SELECT current_attempt_id,'{}',org_id,0,0,0 FROM jobs WHERE id='{job}'",env.node
            )).await;
            if loss == losses {
                env.db.seed(&format!("UPDATE checkpoints SET hf_resume_files=NULL,storage_org='bad/scope' WHERE id='{save}'")).await;
                env.service.tick(&env.chains).await;
                assert_eq!(env.service.resume_point(run).await.unwrap(), None);
            }
            env.self_fence();
            env.until("lost attempt", || async {
                env.db
                    .count(&format!(
                        "job_attempts WHERE job_id='{job}' AND state='LOST'"
                    ))
                    .await
                    == loss
            })
            .await;
            if loss < losses {
                assert_eq!(env.job_state(job).await.0, "RETRY_WAIT");
            }
        }
        assert_eq!(
            env.job_state(job).await,
            ("FAILED".into(), Some("SAFETY_HALT".into()))
        );
        let reason = if disabled {
            "Automatic recovery is off%"
        } else {
            "%recover twice."
        };
        assert_eq!(
            env.db
                .count(&format!(
                    "guardian_recovery_holds h JOIN jobs j ON h.attempt_id=j.current_attempt_id
             JOIN alerts a ON a.scope_id=j.run_id AND a.code='MRL-NODE-371'
             WHERE j.id='{job}' AND j.state_reason->>'code'=a.code AND a.fire_count=1
               AND a.details->>'message' LIKE '{reason}' AND a.details->>'action'='review_resume'"
                ))
                .await,
            1
        );
        assert_eq!(
            env.db
                .count(&format!(
                    "checkpoints WHERE id='{save}' AND hf_resume_files IS NULL"
                ))
                .await,
            1
        );
    }
    env.stop().await;
}

type MlxFile = (&'static str, &'static str, Vec<u8>);
type Tensor = (String, Vec<usize>);

// A one-block Llama with grouped-query attention and tied embeddings.
fn mlx_config() -> Vec<u8> {
    json!({"model_type":"llama", "hidden_size":64, "num_hidden_layers":1,
        "intermediate_size":128, "num_attention_heads":4, "num_key_value_heads":2,
        "rms_norm_eps":1e-5, "vocab_size":128, "tie_word_embeddings":true})
    .to_string()
    .into_bytes()
}

const PROJECTIONS: [(&str, usize, usize); 7] = [
    ("self_attn.q_proj", 64, 64),
    ("self_attn.k_proj", 32, 64),
    ("self_attn.v_proj", 32, 64),
    ("self_attn.o_proj", 64, 64),
    ("mlp.up_proj", 128, 64),
    ("mlp.gate_proj", 128, 64),
    ("mlp.down_proj", 64, 128),
];

fn mlx_layout(strategy: &str) -> (Vec<Tensor>, Vec<Tensor>) {
    if strategy == "full" {
        let mut model = vec![
            ("model.embed_tokens.weight".to_owned(), vec![128, 64]),
            ("model.norm.weight".to_owned(), vec![64]),
            ("model.layers.0.input_layernorm.weight".to_owned(), vec![64]),
            (
                "model.layers.0.post_attention_layernorm.weight".to_owned(),
                vec![64],
            ),
        ];
        for (path, out, input) in PROJECTIONS {
            model.push((format!("model.layers.0.{path}.weight"), vec![out, input]));
        }
        let optimizer = model
            .iter()
            .map(|(k, s)| (format!("{k}.v"), s.clone()))
            .collect();
        return (model, optimizer);
    }
    let mut adapter = vec![];
    let mut optimizer = vec![];
    for (path, out, input) in PROJECTIONS {
        let module = format!("model.layers.0.{path}");
        adapter.push((
            format!("base_model.model.{module}.lora_A.weight"),
            vec![16, input],
        ));
        adapter.push((
            format!("base_model.model.{module}.lora_B.weight"),
            vec![out, 16],
        ));
        optimizer.push((format!("{module}.lora_a.v"), vec![input, 16]));
        optimizer.push((format!("{module}.lora_b.v"), vec![16, out]));
    }
    (adapter, optimizer)
}

fn mlx_tensors(tensors: &[Tensor], step: Option<u64>) -> Vec<u8> {
    let mut payload = vec![];
    let mut header = if let Some(step) = step {
        payload.extend(step.to_le_bytes());
        payload.extend(0.001f32.to_le_bytes());
        json!({"__metadata__":null,"step":{"dtype":"U64","shape":[],"data_offsets":[0,8]},
            "learning_rate":{"dtype":"F32","shape":[],"data_offsets":[8,12]}})
    } else {
        json!({"__metadata__":{"format":"pt"}})
    };
    for (name, shape) in tensors {
        let start = payload.len();
        payload.resize(start + 4 * shape.iter().product::<usize>(), 0);
        header[name] = json!({"dtype":"F32","shape":shape,"data_offsets":[start,payload.len()]});
    }
    let mut header = header.to_string().into_bytes();
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header);
    bytes.extend(payload);
    bytes
}

const MLX_TARGETS: [&str; 7] = [
    "down_proj",
    "gate_proj",
    "k_proj",
    "o_proj",
    "q_proj",
    "up_proj",
    "v_proj",
];

pub(super) fn mlx_files(strategy: &str, step: u64) -> Vec<MlxFile> {
    let adapter = strategy != "full";
    let state = json!({
        "format":"mlx-sft-v1","step":step,"total_steps":100,"epoch":step,"num_tokens":10*step,
        "strategy":strategy,"optimizer":"sgd","precision":"fp32",
        "lora":adapter.then(||json!({"r":16,"alpha":32.0,"dropout":0.05,"target_modules":"all-linear"})),
        "quantization":(strategy=="qlora").then(||json!({"bits":4,"group_size":64})),
        "plan":{"examples":3,"batch_size":4,"accumulation":1,"seed":0,"epoch_bounded":true}
    });
    let (weights, optimizer) = mlx_layout(strategy);
    let mut files = vec![
        (
            "trainer_state.json",
            "trainer_state",
            state.to_string().into_bytes(),
        ),
        (
            "optimizer.safetensors",
            "optimizer",
            mlx_tensors(&optimizer, Some(step)),
        ),
    ];
    if adapter {
        files.push((
            "adapter_model.safetensors",
            "adapter",
            mlx_tensors(&weights, None),
        ));
        files.push((
            "adapter_config.json",
            "adapter",
            json!({"peft_type":"LORA","task_type":"CAUSAL_LM","base_model_name_or_path":"model",
                "r":16,"lora_alpha":32.0,"lora_dropout":0.05,"target_modules":MLX_TARGETS,
                "bias":"none","fan_in_fan_out":false,"use_dora":false,"use_rslora":false,
                "inference_mode":true,"modules_to_save":null})
            .to_string()
            .into_bytes(),
        ));
    } else {
        files.push(("model.safetensors", "weights", mlx_tensors(&weights, None)));
        files.push(("config.json", "config", mlx_config()));
    }
    files
}

pub(super) async fn seed_mlx_model(db: &TestDb, store: &ArtifactStore, mv: Uuid) {
    let store = store.org_store("local").await.unwrap();
    for (name, role, fmt, contents) in [
        ("config.json", "config", "json", mlx_config()),
        (
            "model.safetensors",
            "weights",
            "safetensors",
            mlx_tensors(&mlx_layout("full").0, None),
        ),
    ] {
        let hash = sha256_hex(&contents);
        let key = store.keys().blob(&hash).unwrap();
        let size = contents.len();
        store.put(&key, contents.into()).await.unwrap();
        db.seed(&format!("INSERT INTO model_files (model_version_id,org_id,path,role,object_key,sha256,size_bytes,format)
            SELECT id,org_id,'{name}','{role}','{key}',decode('{hash}','hex'),{size},'{fmt}'
            FROM model_versions WHERE id='{mv}'")).await;
    }
}

impl Env {
    async fn mlx_run(&self, strategy: &str) -> Uuid {
        let (run, _) = self
            .running_run(json!({"common":{"update":{"strategy":strategy}},
            "engine":{"optim":"sgd"},"checkpoint":{"retention":{"keep_last_n":1}}}))
            .await;
        let mut bundle: Value =
            serde_json::from_str(include_str!("../../../engines/first_party/trl.json")).unwrap();
        bundle["manifest"]["metadata"]["name"] = json!("mlx");
        bundle["manifest"]["spec"]["checkpoint"]["format"] = json!("mlx-sft-v1");
        let bundle = mrl_domain::capability::manifest::Bundle::parse(&bundle.to_string()).unwrap();
        mrl_server::modules::engines::store::register(self.db.db(), &[&bundle], false)
            .await
            .unwrap();
        self.db
            .seed(&format!(
                "UPDATE runs SET engine_version_id=(SELECT ev.id FROM engine_versions ev
            JOIN training_engines te ON te.id=ev.engine_id WHERE te.name='mlx') WHERE id='{run}';
            INSERT INTO models (id,org_id,project_id,name,created_by)
            SELECT base_model_version_id,org_id,project_id,'tiny','seed' FROM runs WHERE id='{run}';
            INSERT INTO model_versions (id,org_id,project_id,model_id,seq,kind,source_kind,source_ref,
                state,model_type,weights_sha256,created_by)
            SELECT base_model_version_id,org_id,project_id,base_model_version_id,1,'full_weights','upload',
                '{{}}','READY','llama',decode('{}','hex'),'seed' FROM runs WHERE id='{run}'",sha256_hex(b"model")
            ))
            .await;
        let mv = sqlx::query_scalar("SELECT base_model_version_id FROM runs WHERE id=$1")
            .bind(run)
            .fetch_one(self.db.pool())
            .await
            .unwrap();
        seed_mlx_model(&self.db, &self.store, mv).await;
        run
    }

    async fn mlx_save(&self, step: u64, strategy: &str, files: Vec<MlxFile>) -> Uuid {
        let (id, sha) = self.engine.stage_files(
            step,
            false,
            &[],
            false,
            Save {
                engine: "mlx",
                format: "mlx-sft-v1",
                adapter: (strategy != "full").then(
                    || json!({"method":strategy,"rank":16,"alpha":32,"target_modules":MLX_TARGETS}),
                ),
                files,
            },
        );
        self.engine.commit(id, &sha);
        self.wait_state(id, "COMMITTED").await;
        id
    }

    async fn kept_after_backfill(&self, run: Uuid, good: Uuid, bad: Uuid) {
        self.kept(run, good).await;
        self.db
            .seed(&format!(
                "UPDATE checkpoints SET hf_resume_files=NULL WHERE id IN ('{good}','{bad}')"
            ))
            .await;
        cleanup::retention(&self.service).await.unwrap();
        assert_eq!(self.state(good).await, "COMMITTED");
        assert_eq!(self.service.resume_point(run).await.unwrap(), None);
        self.service.tick(&self.chains).await;
        self.kept(run, good).await;
    }
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL"]
async fn p37_mlx_upgrade_rechecks_both_old_verdicts() {
    let env = Env::start().await;
    let run = env.mlx_run("full").await;
    let good = env.mlx_save(1, "full", mlx_files("full", 1)).await;
    let mut partial = mlx_files("full", 2);
    partial[1].2 = mlx_tensors(
        &[("step".into(), vec![]), ("learning_rate".into(), vec![])],
        Some(2),
    );
    let bad = env.mlx_save(2, "full", partial).await;
    // The old verifier rejected native optimizer metadata and accepted an incomplete optimizer.
    env.db
        .seed(&format!(
            "UPDATE checkpoints SET hf_resume_files='{{}}', hf_last_check=now() WHERE id='{good}';
         UPDATE checkpoints SET hf_resume_files=ARRAY['model.safetensors','optimizer.safetensors'],
           hf_last_check=now() WHERE id='{bad}'"
        ))
        .await;
    env.db
        .seed(include_str!(
            "../../../migrations/37010_mlx_tensor_recheck.sql"
        ))
        .await;
    assert_eq!(env.service.resume_point(run).await.unwrap(), None);
    cleanup::retention(&env.service).await.unwrap();
    assert_eq!(env.state(good).await, "COMMITTED");
    env.service.tick(&env.chains).await;
    env.kept(run, good).await;
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL"]
async fn p37_mlx_preserves_valid_state_on_commit_and_backfill() {
    let env = Env::start().await;
    let run = env.mlx_run("full").await;
    let good = env.mlx_save(1, "full", mlx_files("full", 1)).await;
    for (i, (key, value)) in [
        ("format", json!("hf-trainer-v1")),
        ("step", json!(1)),
        ("step", json!(4.0)),
        ("optimizer", json!("adamw")),
        ("precision", json!("bf16")),
        ("strategy", json!("lora")),
        ("plan", json!({})),
        (
            "plan",
            json!({"examples":3,"seed":0,"batch_size":2,"accumulation":1}),
        ),
        ("quantization", json!({"bits":4,"group_size":64})),
        ("lora", json!({})),
    ]
    .into_iter()
    .enumerate()
    {
        let step = i as u64 + 2;
        let mut files = mlx_files("full", step);
        let mut state: Value = serde_json::from_slice(&files[0].2).unwrap();
        state[key] = value;
        files[0].2 = state.to_string().into_bytes();
        let bad = env.mlx_save(step, "full", files).await;
        env.kept_after_backfill(run, good, bad).await;
    }
    for i in 0..3 {
        let step = 12 + i as u64;
        let mut files = mlx_files("full", step);
        files[i].2 = b"bad".to_vec();
        let bad = env.mlx_save(step, "full", files).await;
        env.kept_after_backfill(run, good, bad).await;
    }
    let a = "model-00001-of-00002.safetensors";
    let b = "model-00002-of-00002.safetensors";
    let shards = |step| {
        let mut files = mlx_files("full", step);
        files.remove(2);
        let weights = mlx_layout("full").0;
        let mut map = json!({});
        for (i, (key, _)) in weights.iter().enumerate() {
            map[key] = json!(if i == 0 { a } else { b });
        }
        files.extend([
            (
                "model.safetensors.index.json",
                "weights",
                json!({"weight_map":map}).to_string().into_bytes(),
            ),
            (a, "weights", mlx_tensors(&weights[..1], None)),
            (b, "weights", mlx_tensors(&weights[1..], None)),
        ]);
        files
    };
    for step in 15..=19 {
        let mut files = shards(step);
        match step {
            15 => {
                files.pop();
            }
            16 => files.last_mut().unwrap().2 = tensors(&["wrong"]),
            17 => files.push(("model-extra.safetensors", "weights", tensors(&["x"]))),
            18 => {
                files.last_mut().unwrap().0 = "shadow.safetensors";
                files[3].2 = String::from_utf8(files[3].2.clone())
                    .unwrap()
                    .replace(b, "shadow.safetensors")
                    .into_bytes();
            }
            _ => {
                files.pop();
                files[3].2 = json!({"weight_map":{"model.embed_tokens.weight":a}})
                    .to_string()
                    .into_bytes();
            }
        }
        let bad = env.mlx_save(step, "full", files).await;
        env.kept_after_backfill(run, good, bad).await;
    }
    let latest = env.mlx_save(20, "full", shards(20)).await;
    assert_eq!(env.service.resume_point(run).await.unwrap(), Some(latest));
    env.db
        .seed(&format!(
            "UPDATE checkpoints SET hf_resume_files=NULL WHERE id='{latest}'"
        ))
        .await;
    env.service.tick(&env.chains).await;
    assert_eq!(env.service.resume_point(run).await.unwrap(), Some(latest));
    env.db
        .seed(&format!(
            "DELETE FROM checkpoint_files WHERE checkpoint_id='{latest}' AND path='{a}'"
        ))
        .await;
    env.kept(run, good).await;
    env.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL"]
async fn p37_mlx_preserves_valid_adapters_on_commit_and_backfill() {
    let env = Env::start().await;
    for strategy in ["lora", "qlora"] {
        let run = env.mlx_run(strategy).await;
        let good = env.mlx_save(1, strategy, mlx_files(strategy, 1)).await;
        for step in 2..=6 {
            let mut files = mlx_files(strategy, step);
            let mut state: Value = serde_json::from_slice(&files[0].2).unwrap();
            match step {
                2 => files[2].2 = b"bad".to_vec(),
                3 => files[3].2 = b"{}".to_vec(),
                4 => state["lora"]["alpha"] = json!(4),
                5 => state["quantization"] = json!({"bits":8,"group_size":64}),
                _ => {
                    state.as_object_mut().unwrap().remove("plan");
                }
            }
            files[0].2 = state.to_string().into_bytes();
            let bad = env.mlx_save(step, strategy, files).await;
            env.kept_after_backfill(run, good, bad).await;
        }
    }
    env.stop().await;
}

// Keep offsets, lengths, PEFT pairs and ranks valid. Only the pinned model
// and the optimizer's per-parameter layout can disprove these saves.
fn corrupt_mlx(files: &mut [MlxFile], case: usize) {
    let state: Value = serde_json::from_slice(&files[0].2).unwrap();
    let (mut weights, mut optimizer) = mlx_layout(state["strategy"].as_str().unwrap());
    match case {
        0 => optimizer.clear(),
        1 => optimizer[0].0.push_str(".extra"),
        2 => optimizer[0].1.reverse(),
        3 => optimizer.push(("other.v".into(), vec![1])),
        4 => {
            for (key, _) in &mut weights {
                *key = key.replace("layers.0.", "layers.9.");
            }
        }
        _ => weights[0].1[1] += 1,
    }
    files[1].2 = mlx_tensors(&optimizer, state["step"].as_u64());
    files[2].2 = mlx_tensors(&weights, None);
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL"]
async fn p37_mlx_wrong_tensor_keys_and_shapes_cannot_displace_a_verified_save() {
    let env = Env::start().await;
    for strategy in ["full", "lora", "qlora"] {
        let run = env.mlx_run(strategy).await;
        let good = env.mlx_save(1, strategy, mlx_files(strategy, 1)).await;
        for case in 0..6 {
            let step = case as u64 + 2;
            let mut files = mlx_files(strategy, step);
            corrupt_mlx(&mut files, case);
            let bad = env.mlx_save(step, strategy, files).await;
            env.kept_after_backfill(run, good, bad).await;
        }
    }
    env.stop().await;
}
