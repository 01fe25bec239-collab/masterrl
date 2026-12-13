//! Signed Hello installation with a real node, Doctor, and runtime.

use crate::agent::gateway::{fast_config, server_config, TestAgent};
use crate::pg::TestDb;
use crate::seams::InMemorySecretStore;
use crate::server::{TestResponse, TestServer, TEST_SECRET};
use axum::http::Method;
use base64::Engine;
use jsonwebtoken::{Algorithm, EncodingKey};
use mrl_server::config::Mode;
use mrl_server::modules::{
    engine_install::Installs,
    machines::MachinesModule,
    nodes::{lanes::LaneRouter, NodesModule},
};
use mrl_server::seams::LAUNCH_SECRET_HEADER;
use serde_json::{json, Value};
use std::{path::Path, sync::Arc, time::Duration};
use tokio_util::sync::CancellationToken;

const HELLO: &str =
    include_str!("../../../../../../examples/adapter-hello/src/adapter_hello/mrl-engine.yaml");

fn signed(key: &rcgen::KeyPair, manifest: Value) -> Value {
    let code =
        include_str!("../../../../../../examples/adapter-hello/src/adapter_hello/__init__.py");
    let files = json!([
        ["__init__.py", mrl_storage::sha256_hex(code.as_bytes())],
        ["mrl-engine.yaml", mrl_storage::sha256_hex(HELLO.as_bytes())]
    ]);
    let source = format!(
        "sha256:{}",
        mrl_storage::sha256_hex(files.to_string().as_bytes())
    );
    let mut doc =
        json!({"kind":"engine","source":source,"dev_only":false,"schemas":{},"manifest":manifest});
    doc.sort_all_objects();
    let bundle = doc.to_string();
    let signature = jsonwebtoken::crypto::sign(
        bundle.as_bytes(),
        &EncodingKey::from_ed_der(&key.serialize_der()),
        Algorithm::EdDSA,
    )
    .unwrap();
    json!({"bundle":bundle,"signature":signature,"digest":mrl_storage::sha256_hex(bundle.as_bytes())})
}

async fn start(
    db: &TestDb,
    key: &rcgen::KeyPair,
    secrets: Arc<InMemorySecretStore>,
) -> (TestServer, Installs) {
    let mut config = fast_config();
    config.min_disk_free_bytes = 0;
    let mut cfg = server_config(config, Mode::Solo, 0);
    cfg.engine_install.publisher_key =
        base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(key.public_key_raw());
    let nodes = NodesModule::new(db.db().clone(), &cfg, secrets, LaneRouter::new());
    let machines = MachinesModule::with_parts(
        db.db().clone(),
        &cfg,
        nodes.gateway(),
        Arc::new(mrl_server::modules::desktop::doctor::LocalDoctor::new(None)),
    );
    let service = Installs::new(db.db().clone(), &cfg);
    let seams = crate::seams::build(crate::seams::solo(TEST_SECRET), Mode::Solo);
    let server = TestServer::start(
        cfg,
        seams,
        vec![
            Box::new(nodes),
            Box::new(machines),
            Box::new(service.clone()),
        ],
    )
    .await
    .unwrap();
    (server, service)
}

async fn post(server: &TestServer, path: &str, body: &Value) -> TestResponse {
    server
        .request(
            Method::POST,
            &format!("/api/v1/{path}"),
            &[
                (LAUNCH_SECRET_HEADER, TEST_SECRET),
                ("content-type", "application/json"),
            ],
            body.to_string(),
        )
        .await
}

async fn pending(db: &TestDb, key: &rcgen::KeyPair, secrets: Arc<InMemorySecretStore>) -> String {
    let (server, service) = start(db, key, secrets).await;
    let manifest: Value = serde_json::from_str(HELLO).unwrap();
    let valid = signed(key, manifest.clone());
    for field in ["digest", "signature"] {
        let mut bad = valid.clone();
        bad[field] = json!("bad");
        let result = post(&server, "engines", &bad).await;
        assert_eq!(result.status, 422, "{}", result.text());
    }
    let mut bad = manifest;
    bad["spec"]["adapter"]["workerProtocol"] = json!(">=2");
    assert_eq!(
        post(&server, "engines", &signed(key, bad)).await.status,
        422
    );
    let (a, b) = tokio::join!(
        post(&server, "engines", &valid),
        post(&server, "engines", &valid)
    );
    assert_eq!(a.status, 200, "{}", a.text());
    assert_eq!(a.json(), b.json());
    assert_eq!(a.json()["status"], "PENDING_APPROVAL");
    service.tick().await.unwrap();
    assert_eq!(db.count("engine_versions").await, 0);
    assert_eq!(db.count("engine_install_probes").await, 0);
    let id = a.json()["id"].as_str().unwrap().to_owned();
    server.shutdown().await.unwrap();
    id
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "needs PostgreSQL"]
async fn signature_approval_restart_and_disable() {
    let db = TestDb::new().await;
    let key = rcgen::KeyPair::generate_for(&rcgen::PKCS_ED25519).unwrap();
    let secrets = Arc::new(InMemorySecretStore::default());
    let id = pending(&db, &key, secrets.clone()).await;
    let (server, service) = start(&db, &key, secrets).await;
    let approve = format!("engine-installs/{id}/approve");
    for _ in 0..2 {
        let result = post(&server, &approve, &Value::Null).await;
        assert_eq!(result.status, 200, "{}", result.text());
        assert_eq!(result.json()["status"], "PROBING");
    }
    service.tick().await.unwrap();
    assert_eq!(db.count("engine_versions").await, 0);
    let result = post(
        &server,
        &format!("engine-installs/{id}/disable"),
        &Value::Null,
    )
    .await;
    assert_eq!(result.json()["status"], "DISABLED");
    assert_eq!(post(&server, &approve, &Value::Null).await.status, 409);
    let result = post(
        &server,
        &format!("engine-installs/{id}/disable"),
        &Value::Null,
    )
    .await;
    assert_eq!(result.json()["status"], "DISABLED");
    assert!(
        mrl_server::modules::engines::store::candidates(db.db(), Some("x-ext-hello.unigram"))
            .await
            .unwrap()
            .is_empty()
    );
    server.shutdown().await.unwrap();
}

fn copy_project(src: &Path, dst: &Path) {
    std::fs::create_dir_all(dst).unwrap();
    for entry in std::fs::read_dir(src).unwrap() {
        let file = entry.unwrap();
        let name = file.file_name();
        if name == "__pycache__" || name == ".venv" || name == "tests" || name == ".pytest_cache" {
            continue;
        }
        let to = dst.join(name);
        if file.file_type().unwrap().is_dir() {
            copy_project(&file.path(), &to);
        } else if file.file_type().unwrap().is_file() {
            std::fs::copy(file.path(), to).unwrap();
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 3)]
#[ignore = "needs PostgreSQL, uv and Python 3.12"]
async fn hello_installs_probes_and_runs() {
    if std::env::var_os("MRL_P47_LIVE").is_none() {
        return;
    }
    let db = TestDb::new().await;
    let key = rcgen::KeyPair::generate_for(&rcgen::PKCS_ED25519).unwrap();
    let secrets = Arc::new(InMemorySecretStore::default());
    let id = pending(&db, &key, secrets.clone()).await;
    let (server, service) = start(&db, &key, secrets).await;
    let pool = post(&server, "pools", &json!({"name":"hello"}))
        .await
        .json();
    let pool = pool["id"].as_str().unwrap();
    let token = post(
        &server,
        &format!("pools/{pool}/enrollment-tokens"),
        &json!({}),
    )
    .await
    .json();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let hello = root.join("examples/adapter-hello");
    let hash = mrl_storage::sha256_hex(&std::fs::read(hello.join("uv.lock")).unwrap());
    let digest = signed(&key, serde_json::from_str(HELLO).unwrap())["digest"]
        .as_str()
        .unwrap()
        .to_owned();
    let mut next: Value = serde_json::from_str(HELLO).unwrap();
    next["metadata"]["version"] = json!("0.2.0");
    let stale = signed(&key, next);
    let agent = TestAgent::new(0, |c| {
        for binding in [digest.as_str(), stale["digest"].as_str().unwrap()] {
            c.task_environments.insert(
                mrl_agent::probe::task(binding),
                mrl_agent::config::TaskEnvironment {
                    runtime_ref: format!("uv:sha256:{hash}"),
                    python: Some(mrl_agent::probe::interpreter(&c.state_dir, &hash)),
                    package: Some("mrl-adapter-hello".into()),
                },
            );
        }
    });
    let state = agent.ctx.state.root();
    let project = state.join("runtimes").join(format!("uv-sha256-{hash}"));
    copy_project(&hello, &project);
    for package in ["python/mrl-runtime", "python/mrl-rewards"] {
        copy_project(&root.join(package), &state.join(package));
    }
    mrl_agent::enroll::enroll_dial(
        &agent.ctx,
        &server.running().grpc_addr().unwrap().to_string(),
        token["token"].as_str().unwrap(),
        mrl_agent::transports::TransportKind::Direct,
        false,
    )
    .await
    .unwrap();
    let cancel = CancellationToken::new();
    let task = tokio::spawn(mrl_agent::run_agent(
        agent.ctx.clone(),
        vec![
            Box::new(mrl_agent::session::GatewayService::new()),
            Box::new(mrl_agent::attempts::service::AttemptsService::new()),
            Box::new(mrl_agent::probe::AdapterProfiles),
        ],
        cancel.clone(),
    ));
    let answer = post(
        &server,
        &format!("engine-installs/{id}/approve"),
        &Value::Null,
    )
    .await;
    assert_eq!(answer.status, 200, "{}", answer.text());
    for _ in 0..240 {
        service.tick().await.unwrap();
        if db.count("engine_versions").await == 1 {
            break;
        }
        let fail: Option<Value> = sqlx::query_scalar(
            "SELECT result FROM machine_environment_requests WHERE result->>'phase'='failed'",
        )
        .fetch_optional(db.pool())
        .await
        .unwrap();
        assert!(fail.is_none(), "{fail:?}");
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
    // A new signature and version with the same lock cannot reuse the old installation.
    let newer = post(&server, "engines", &stale).await.json();
    let approve = format!("engine-installs/{}/approve", newer["id"].as_str().unwrap());
    assert_eq!(post(&server, &approve, &Value::Null).await.status, 200);
    tokio::time::timeout(Duration::from_secs(60), async {
        loop {
            service.tick().await.unwrap();
            let failed: bool = sqlx::query_scalar(
                "SELECT EXISTS(SELECT 1 FROM engine_install_probes p
                JOIN machine_environment_requests r ON p.request_id=r.request_id
                WHERE p.state='FAILED' AND r.operation='check' AND r.result->>'phase'='failed')",
            )
            .fetch_one(db.pool())
            .await
            .unwrap();
            if failed {
                break;
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    })
    .await
    .unwrap();
    cancel.cancel();
    task.await.unwrap().unwrap();
    assert_eq!(db.count("engine_versions").await, 1);
    assert_eq!(db.count("capability_evidence").await, 1);
    assert_eq!(db.count("machine_environment_requests").await, 2);
    let candidates =
        mrl_server::modules::engines::store::candidates(db.db(), Some("x-ext-hello.unigram"))
            .await
            .unwrap();
    assert_eq!(candidates.len(), 1);
    let node = sqlx::query_scalar("SELECT node_id FROM engine_install_probes WHERE state='PASSED'")
        .fetch_one(db.pool())
        .await
        .unwrap();
    assert_machine_gate(&candidates[0], node);
    let env = mrl_agent::envs::installed_in(&state.join("envs"))
        .pop()
        .unwrap();
    let python = env.dir.join(if cfg!(windows) {
        "Scripts/python.exe"
    } else {
        "bin/python"
    });
    assert!(std::process::Command::new(python)
        .arg("-I")
        .arg(hello.join("smoke.py"))
        .status()
        .unwrap()
        .success());
    let result = post(
        &server,
        &format!("engine-installs/{id}/disable"),
        &Value::Null,
    )
    .await;
    assert_eq!(result.json()["status"], "DISABLED");
    assert!(
        mrl_server::modules::engines::store::candidates(db.db(), Some("x-ext-hello.unigram"))
            .await
            .unwrap()
            .is_empty()
    );
    server.shutdown().await.unwrap();
}

fn assert_machine_gate(
    candidate: &mrl_server::modules::engines::store::Candidate,
    node: uuid::Uuid,
) {
    use mrl_domain::capability::matcher::{
        self, Engine, HardwareRequest, Lookup, Machine, Request, Wanted,
    };
    use mrl_domain::ids::NodeId;
    use mrl_domain::resources::Platform;
    let mut linux = candidate.manifest.clone();
    linux.spec.hardware.as_mut().unwrap().os = Some(vec!["linux".into()]);
    let engine = Engine {
        manifest: &linux,
        schemas: &candidate.schemas,
        enabled: &candidate.enabled,
    };
    let check = |id, mixed| {
        let machine = Machine {
            node_id: id,
            platform: Some(Platform::Linux),
            arch: "x86_64".into(),
            devices: vec![],
        };
        matcher::check(
            engine,
            &Request {
                algorithm: "x-ext-hello.unigram".into(),
                config: None,
                model: Lookup::NotGiven,
                datasets: vec![],
                reward_attached: true,
                reward_policy: None,
                hardware: HardwareRequest {
                    wanted: Wanted::Any,
                    gpus: 0,
                    nodes: 1,
                    gpu_mem_gib: None,
                },
                available: candidate.enabled.clone(),
                machines: Some(if mixed {
                    vec![
                        machine,
                        Machine {
                            node_id: NodeId::from_uuid(node),
                            platform: Some(Platform::AppleSilicon),
                            arch: "arm64".into(),
                            devices: vec![],
                        },
                    ]
                } else {
                    vec![machine]
                }),
                resources: None,
                model_signals: Default::default(),
                rollout: false,
            },
        )
    };
    assert_eq!(check(NodeId::from_uuid(node), false), vec![]);
    assert!(!check(NodeId::new(), false).is_empty());
    assert!(!check(NodeId::new(), true).is_empty());
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn finite_critic_failure_triggers_a_real_hold() {
    use crate::p22_telemetry::{points, send_metrics, World};
    use mrl_server::modules::{audit::PgAuditSink, safety::SafetyModule};
    let w = World::solo().await;
    let s = crate::p37_guardian::running(&w.db).await;
    SafetyModule::with_observers(
        w.db.db().clone(),
        &w.observers,
        Arc::new(PgAuditSink::new(w.db.db().clone())),
    );
    send_metrics(&w, &s, 1, points("rl/critic_nonfinite", 3..4, |_| 1.0)).await;
    tokio::time::timeout(Duration::from_secs(10), async {
        while w.db.count("safety_metric_receipts").await == 0 {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .unwrap();
    assert_eq!(w.db.count("safety_holds").await, 1);
    let detector: String =
        sqlx::query_scalar("SELECT detector FROM safety_findings WHERE attempt_id=$1")
            .bind(s.attempt)
            .fetch_one(w.db.pool())
            .await
            .unwrap();
    assert_eq!(detector, "D-VL-01");
    w.srv.shutdown().await.unwrap();
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn team_authority_and_terminal_commands() {
    use mrl_domain::ids::OrgId;
    let db = TestDb::new().await;
    let key = rcgen::KeyPair::generate_for(&rcgen::PKCS_ED25519).unwrap();
    let org = OrgId::new();
    let mut cfg = server_config(fast_config(), Mode::Team, 0);
    cfg.engine_install.publisher_key =
        base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(key.public_key_raw());
    cfg.engine_install.authority_org = Some(org.to_string());
    let service = Installs::new(db.db().clone(), &cfg);
    let req = signed(&key, serde_json::from_str(HELLO).unwrap());
    let hash = serde_json::from_str::<Value>(HELLO).unwrap()["spec"]["runtime"]["environments"][0]
        ["lockSha256"]
        .clone();
    sqlx::query("INSERT INTO engine_installs (id,name,version,digest,document,signature,lock_hash,org,status,approved_by)
      VALUES(gen_random_uuid(),'ext-hello','0.1.0',$1,$2,$3,$4,$5,'PROBING','owner')")
      .bind(req["digest"].as_str()).bind(req["bundle"].as_str()).bind(req["signature"].as_str()).bind(hash.as_str()).bind(org.to_string()).execute(db.pool()).await.unwrap();
    for tenant in [org, OrgId::new()] {
        db.seed(&format!("INSERT INTO compute_pools(id,org_id,name) VALUES(gen_random_uuid(),'{0}','Shared machines');
        INSERT INTO compute_nodes(id,pool_id,hostname,lifecycle,status) SELECT gen_random_uuid(),id,'team','STATIC','ONLINE' FROM compute_pools WHERE org_id='{0}';",tenant.as_uuid())).await;
    }
    service.tick().await.unwrap();
    assert_eq!(db.count("engine_install_probes").await, 1);
    let tenant: uuid::Uuid = sqlx::query_scalar("SELECT pool.org_id FROM engine_install_probes p JOIN compute_nodes n ON n.id=p.node_id JOIN compute_pools pool ON pool.id=n.pool_id").fetch_one(db.pool()).await.unwrap();
    assert_eq!(tenant, org.as_uuid());
    for state in ["EXPIRED", "FAILED", "SUPERSEDED"] {
        let old: uuid::Uuid = sqlx::query_scalar("SELECT request_id FROM engine_install_probes")
            .fetch_one(db.pool())
            .await
            .unwrap();
        sqlx::query("UPDATE agent_commands SET state=$1 WHERE id IN (SELECT command_id FROM machine_environment_requests)").bind(state).execute(db.pool()).await.unwrap();
        service.tick().await.unwrap();
        let new: uuid::Uuid = sqlx::query_scalar("SELECT request_id FROM engine_install_probes")
            .fetch_one(db.pool())
            .await
            .unwrap();
        assert_ne!(old, new, "{state}");
    }
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn verl_resolution_and_rollback_use_the_training_budget_and_rate() {
    use crate::p22_telemetry::{points, send_metrics, World};
    use crate::p37_guardian::{checkpoint, opt_in_to_rollback};
    use mrl_server::modules::{
        audit::PgAuditSink, engines, safety::SafetyModule, submission::resolve,
    };
    for (common, engine, steps, rate) in [
        (
            json!({"max_steps":50,"learning_rate":0.002}),
            json!({}),
            50,
            0.002,
        ),
        (
            json!({"max_steps":50,"learning_rate":0.002}),
            json!({"max_steps":2,"learning_rate":0.001}),
            2,
            0.001,
        ),
        (json!({}), json!({}), 10, 0.00001),
    ] {
        let w = World::solo().await;
        let db = &w.db;
        let bundles = engines::embedded_bundles().unwrap();
        engines::store::register(db.db(), &bundles.iter().collect::<Vec<_>>(), false)
            .await
            .unwrap();
        for (name, method) in [("trl", "sft"), ("trl", "grpo"), ("verl", "grpo")] {
            let mut input = json!({"common":common,"engine":engine});
            input["common"]["engine"] = json!(name);
            let resolved = resolve::resolve(db.db(), Some(method), &input, None, None)
                .await
                .unwrap();
            let picked = resolved.method.unwrap();
            if name == "trl" {
                let mut original = resolve::layer(&input, None, picked.schema.as_ref());
                original["common"]["engine"] = json!(picked.engine_ref());
                assert_eq!(resolved.config, original);
                continue;
            }
            let cfg = resolved.config;
            verify_budget(db, cfg.clone(), steps).await;
            for block in ["common", "engine"] {
                assert_eq!(cfg[block]["max_steps"], steps);
                assert_eq!(cfg[block]["learning_rate"], rate);
            }
            let s = crate::p22_telemetry::seed_run(db, uuid::Uuid::nil(), cfg).await;
            sqlx::query("UPDATE jobs SET current_attempt_id=$1 WHERE id=$2")
                .bind(s.attempt)
                .bind(s.job)
                .execute(db.pool())
                .await
                .unwrap();
            opt_in_to_rollback(db, s.run).await;
            let clean = checkpoint(db, &s, 1).await;
            SafetyModule::with_observers(
                db.db().clone(),
                &w.observers,
                Arc::new(PgAuditSink::new(db.db().clone())),
            );
            send_metrics(
                &w,
                &s,
                1,
                points("train/grad_norm", 2..3, |_| f64::INFINITY),
            )
            .await;
            wait_for_safety(db, 1).await;
            let rollback: (uuid::Uuid, f64) =
                sqlx::query_as("SELECT checkpoint_id,learning_rate FROM safety_rollbacks")
                    .fetch_one(db.pool())
                    .await
                    .unwrap();
            assert_eq!(rollback, (clean, rate / 2.0));
        }
        w.srv.shutdown().await.unwrap();
    }
}

async fn wait_for_safety(db: &TestDb, count: i64) {
    tokio::time::timeout(Duration::from_secs(10), async {
        while db.count("safety_metric_receipts").await < count {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn launch_locks_approval_until_enqueue_for_runs_and_probes() {
    use mrl_server::modules::{
        engine_install::Launch,
        engines,
        jobs::JobTransitions,
        scheduler::pipeline::{LaunchContributor, Resume},
    };
    let db = TestDb::new().await;
    let bundles = engines::embedded_bundles().unwrap();
    engines::store::register(db.db(), &bundles.iter().collect::<Vec<_>>(), false)
        .await
        .unwrap();
    let id: uuid::Uuid = sqlx::query_scalar("SELECT id FROM engine_versions LIMIT 1")
        .fetch_one(db.pool())
        .await
        .unwrap();
    let s = crate::p37_guardian::running(&db).await;
    let estimate = uuid::Uuid::now_v7();
    db.seed(&format!("INSERT INTO engine_installs(id,name,version,digest,document,signature,lock_hash,approved_by,status)
        VALUES('{id}','ext-hello','1','d','doc','sig','lock','owner','ENABLED');
        UPDATE engine_versions SET status='ENABLED' WHERE id='{id}';
        UPDATE runs SET engine_version_id='{id}' WHERE id='{run}';
        INSERT INTO resource_estimates(id,org_id,project_id,job_id,inputs_sha256,engine_version_id,algorithm_id,calibration_key,estimator_version,probe_spec,state,deadline)
        VALUES('{estimate}','{org}','{project}','{job}',decode(repeat('00',32),'hex'),'{id}','x-ext-hello.unigram','key','1','{{}}','PENDING',now()+interval '1 minute')",
        run=s.run,org=s.org,project=s.project,job=s.job)).await;
    let contributor = Launch(db.db().clone());
    for probe in [false, true] {
        db.seed(&format!(
            "UPDATE engine_installs SET status='ENABLED' WHERE id='{id}'"
        ))
        .await;
        let mut tx = db.db().begin().await.unwrap();
        let attempt = JobTransitions::lock_attempt(&mut tx, s.org, s.attempt)
            .await
            .unwrap()
            .unwrap();
        let mut job = JobTransitions::lock(&mut tx, s.org, s.job)
            .await
            .unwrap()
            .unwrap();
        if probe {
            job.run_id = None;
            job.subject_ref = Some(json!({"kind":"run_probe","estimate_id":estimate.to_string()}));
        }
        assert!(contributor
            .before_launch(&mut tx, &job, &attempt, Resume::Ready(None))
            .await
            .unwrap()
            .is_none());
        let locked: Option<uuid::Uuid> =
            sqlx::query_scalar("SELECT id FROM engine_installs WHERE id=$1 FOR UPDATE SKIP LOCKED")
                .bind(id)
                .fetch_optional(db.pool())
                .await
                .unwrap();
        assert_eq!(locked, None);
        tx.commit().await.unwrap();
        db.seed(&format!(
            "UPDATE engine_installs SET status='DISABLED' WHERE id='{id}'"
        ))
        .await;
        let mut tx = db.db().begin().await.unwrap();
        assert!(contributor
            .before_launch(&mut tx, &job, &attempt, Resume::Ready(None))
            .await
            .unwrap()
            .is_some());
    }
}

async fn verify_budget(db: &TestDb, config: Value, steps: i64) {
    use mrl_server::modules::{
        checkpoints::FinalCheckpointVerifier,
        jobs::{
            chains::{CompletionVerifier, Verification},
            JobTransitions,
        },
    };
    let s = crate::p22_telemetry::seed_run(db, uuid::Uuid::nil(), config).await;
    let saved = crate::p37_guardian::checkpoint(db, &s, steps).await;
    db.seed(&format!("UPDATE checkpoints SET is_final=true WHERE id='{saved}';
        UPDATE runs SET final_checkpoint_id='{saved}' WHERE id='{run}';
        UPDATE job_attempts SET state='EXITED_OK',last_step={steps},ended_at=now() WHERE id='{attempt}';
        UPDATE jobs SET current_attempt_id='{attempt}',state='FINALIZING' WHERE id='{job}'",
        run=s.run,attempt=s.attempt,job=s.job)).await;
    let mut tx = db.db().begin().await.unwrap();
    let job = JobTransitions::lock(&mut tx, s.org, s.job)
        .await
        .unwrap()
        .unwrap();
    tx.commit().await.unwrap();
    assert_eq!(
        FinalCheckpointVerifier::new(db.db().clone())
            .verify(&job)
            .await
            .unwrap(),
        Verification::Verified
    );
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn reward_detector_inputs_reach_both_monitors() {
    use crate::p22_telemetry::{points, send_metrics, World};
    use mrl_server::modules::{audit::PgAuditSink, safety::SafetyModule};
    let w = World::solo().await;
    let s = crate::p37_guardian::running(&w.db).await;
    let policy = json!({"spec":{
        "components":[{"id":"correct","weight":9,"primary":true},{"id":"format","weight":1}],
        "aggregation":{"method":"weighted_sum","where":"platform"}}});
    sqlx::query("WITH d AS (
        INSERT INTO reward_definitions(id,org_id,project_id,name,created_by)
        VALUES(gen_random_uuid(),$1,$2,'weighted','test') RETURNING id
    ), v AS (
        INSERT INTO reward_versions(id,org_id,project_id,reward_id,version_no,state,policy,content_sha256,hash_inputs,sandbox_tier,created_by)
        SELECT gen_random_uuid(),$1,$2,d.id,1,'PUBLISHED',$3,repeat('a',64),'{}','standard','test' FROM d RETURNING id
    ) UPDATE runs SET algorithm_id='grpo',reward_version_id=v.id FROM v WHERE runs.id=$4")
        .bind(s.org).bind(s.project).bind(policy).bind(s.run).execute(w.db.pool()).await.unwrap();
    SafetyModule::with_observers(
        w.db.db().clone(),
        &w.observers,
        Arc::new(PgAuditSink::new(w.db.db().clone())),
    );
    // D-RH-03 accepts component shares, means and raw/normalized totals only
    // when they are in the same declared train batch for the pinned policy.
    for (seq, step, gain) in [(1, 51, 0.0), (2, 251, 1.0)] {
        let mut batch = Vec::new();
        for (name, value) in [
            ("mean", gain),
            ("normalized_mean", gain / 10.0),
            ("component/correct/mean", 0.0),
            ("component/correct/weight_share", 0.9),
            ("component/correct/primary", 1.0),
            ("component/format/mean", gain),
            ("component/format/weight_share", 0.1),
            ("component/format/primary", 0.0),
        ] {
            batch.extend(points(&format!("rl/reward/{name}"), step..step + 1, |_| {
                value
            }));
        }
        send_metrics(&w, &s, seq, batch).await;
        wait_for_safety(&w.db, seq as i64).await;
    }
    send_metrics(
        &w,
        &s,
        3,
        points("rl/reward/frac_zero_std_groups", 252..272, |_| 1.0),
    )
    .await;
    wait_for_safety(&w.db, 3).await;
    let detectors: Vec<String> =
        sqlx::query_scalar("SELECT DISTINCT detector FROM safety_findings ORDER BY detector")
            .fetch_all(w.db.pool())
            .await
            .unwrap();
    assert_eq!(detectors, ["D-RC-01", "D-RH-03"]);
    w.srv.shutdown().await.unwrap();
}
