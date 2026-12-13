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
    let bundle = json!({"kind":"engine","source":"adapter-hello","dev_only":false,"schemas":{},"manifest":manifest}).to_string();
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
    let agent = TestAgent::new(0, |c| {
        c.task_environments.insert(
            mrl_agent::probe::task(&hash),
            mrl_agent::config::TaskEnvironment {
                runtime_ref: format!("uv:sha256:{hash}"),
                python: Some(mrl_agent::probe::interpreter(&c.state_dir, &hash)),
                package: Some("mrl-adapter-hello".into()),
            },
        );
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
    let engine = Engine {
        manifest: &candidate.manifest,
        schemas: &candidate.schemas,
        enabled: &candidate.enabled,
    };
    let check = |id| {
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
                machines: Some(vec![machine]),
                resources: None,
                model_signals: Default::default(),
                rollout: false,
            },
        )
    };
    assert_eq!(check(NodeId::from_uuid(node)), vec![]);
    assert!(!check(NodeId::new()).is_empty());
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
