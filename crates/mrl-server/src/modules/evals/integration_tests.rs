//! P32 evaluation tests against a real core and PostgreSQL (compiled by mrl-testkit as
//! `p32_evals`; run with `cargo test -p mrl-testkit --lib -- --ignored p32_`).
//!
//! The `lmeval` engine itself runs in python/adapters/mrl-adapter-lmeval/tests and
//! tests/e2e/evals; here its final checkpoint is placed in storage the way the commit
//! protocol leaves it, and the server's side is checked: suites, starting an evaluation
//! through the run submit, recording results with intervals, comparisons, sealed suites and
//! other orgs.
//!
//! The benchmark and scoring jobs (`benchmark_import`, `eval_score`) run in
//! python/mrl-runtime/tests/evals; here their outputs are registered the way INT-6 leaves them
//! and the server's side is checked: versions, contamination, dry runs, scores added after the
//! run, promotion gates and approvals.

use crate::pg::TestDb;
use crate::supabase::core::{Auth, CoreServer};
use crate::supabase::{MockSupabase, MockUser};
use axum::http::Method;
use mrl_domain::ids::{
    DatasetId, DatasetVersionId, EvaluationId, ModelId, ModelVersionId, OrgId, ProjectId, RunId,
    UserId, WorkspaceId,
};
use mrl_domain::rbac::Role;
use mrl_server::config::Mode;
use mrl_server::modules::evals::benchmarks::verifier::{BenchmarkEnded, BenchmarkSteps};
use mrl_server::modules::evals::verifier::{EvalResults, EvalScored};
use mrl_server::modules::jobs::{CompletionVerifier, JobRow, JobTransitions, Verification};
use mrl_server::modules::tenancy::{bind_role, Scope};
use serde_json::{json, Value};
use std::str::FromStr;
use std::sync::Arc;
use uuid::Uuid;

struct Env {
    sb: MockSupabase,
    core: CoreServer,
    org: OrgId,
    prj: ProjectId,
    owner: Auth,
    model: ModelVersionId,
    data: DatasetVersionId,
}

async fn person(env: &Env, name: &str, org: OrgId, role: Role) -> Auth {
    let user = MockUser::new(&format!("{name}@example.com"), name);
    let auth = Auth::Bearer(env.sb.access_token(&user, 600));
    let me = env
        .core
        .call(Method::GET, "/api/v1/auth/me", &auth, None)
        .await;
    assert_eq!(me.status, 200, "{}", me.text());
    let id: Uuid = sqlx::query_scalar("SELECT id FROM users WHERE supabase_user_id = $1")
        .bind(user.id)
        .fetch_one(env.core.db.pool())
        .await
        .unwrap();
    let mut tx = env.core.db.db().begin().await.unwrap();
    bind_role(&mut tx, org, UserId::from_uuid(id), role, Scope::Org)
        .await
        .unwrap();
    tx.commit().await.unwrap();
    auth
}

/// An org with a project, a READY model version and a READY eval.v1 dataset version.
async fn seed_org(
    core: &CoreServer,
    org: OrgId,
    prj: ProjectId,
) -> (ModelVersionId, DatasetVersionId) {
    let (o, w, p) = (org.as_uuid(), WorkspaceId::new().as_uuid(), prj.as_uuid());
    let (m, mv) = (ModelId::new().as_uuid(), ModelVersionId::new());
    let (d, dv) = (DatasetId::new().as_uuid(), DatasetVersionId::new());
    core.db
        .seed(&format!(
            "INSERT INTO organizations (id, slug, name, kind) VALUES ('{o}', 'o{n}', 'Lab', 'team');
             INSERT INTO workspaces (id, org_id, slug, name) VALUES ('{w}', '{o}', 'main', 'Main');
             INSERT INTO projects (id, org_id, workspace_id, slug, name)
             VALUES ('{p}', '{o}', '{w}', 'evals', 'Evals');
             INSERT INTO models (id, org_id, project_id, name, created_by)
             VALUES ('{m}', '{o}', '{p}', 'tiny', 'seed');
             INSERT INTO model_versions (id, org_id, project_id, model_id, seq, kind, source_kind,
               source_ref, state, license_kind, license_sha256, weights_sha256, created_by)
             VALUES ('{v}', '{o}', '{p}', '{m}', 1, 'full_weights', 'upload', '{{}}', 'READY', 'spdx',
               decode(repeat('ab', 32), 'hex'), decode(repeat('cd', 32), 'hex'), 'seed');
             INSERT INTO datasets (id, org_id, project_id, name, eval_set, created_by)
             VALUES ('{d}', '{o}', '{p}', 'repeat-eval', true, 'seed');
             INSERT INTO dataset_versions (id, org_id, dataset_id, seq, schema_id, state, source_kind,
               content_sha256, ready_at, row_count, created_by)
             VALUES ('{dv}', '{o}', '{d}', 1, 'eval.v1', 'READY', 'upload',
               decode(repeat('11', 32), 'hex'), now(), 3, 'seed');",
            n = o.simple(),
            v = mv.as_uuid(),
            dv = dv.as_uuid(),
        ))
        .await;
    (mv, dv)
}

async fn env() -> Env {
    env_with_db(TestDb::new().await).await
}

async fn env_with_db(db: TestDb) -> Env {
    let sb = MockSupabase::start().await;
    let config = crate::supabase::core::config(Mode::Team, &sb);
    let core = CoreServer::try_start(config, db, Arc::default())
        .await
        .unwrap();
    let (org, prj) = (OrgId::new(), ProjectId::new());
    let (model, data) = seed_org(&core, org, prj).await;
    let mut env = Env {
        sb,
        core,
        org,
        prj,
        owner: Auth::None,
        model,
        data,
    };
    env.owner = person(&env, "owner", org, Role::Owner).await;
    env
}

fn spec(data: DatasetVersionId) -> Value {
    json!({"tasks": [{"id": "repeat", "provider": "custom", "dataset_version_id": data,
        "metrics": [{"name": "loss"}, {"name": "exact_match"}], "primary_metric": "loss"}],
        "min_paired": 3})
}

impl Env {
    async fn call(&self, m: Method, path: &str, auth: &Auth, body: Option<Value>) -> (u16, Value) {
        let r = self.core.call(m, path, auth, body).await;
        let v = if r.text().is_empty() {
            Value::Null
        } else {
            r.json()
        };
        (r.status, v)
    }

    async fn suite(&self, name: &str, sealed: bool) -> Value {
        let (s, v) = self
            .call(
                Method::POST,
                &format!("/api/v1/projects/{}/eval-suites", self.prj),
                &self.owner,
                Some(json!({"name": name, "sealed": sealed, "spec": spec(self.data)})),
            )
            .await;
        assert_eq!(s, 201, "{v}");
        v
    }

    async fn start(&self, version: &str, key: &str) -> (u16, Value) {
        let r = self
            .core
            .call_with(
                Method::POST,
                &format!("/api/v1/projects/{}/evaluations", self.prj),
                &self.owner,
                Some(json!({"suite_version_id": version, "model_version_id": self.model, "use_gpu": false})),
                &[("idempotency-key", key)],
            )
            .await;
        (r.status, r.json())
    }

    /// Waits until the evaluation's job ended (no engine is registered, so it is REJECTED)
    /// and the consumer marked it FAILED; then puts it back to FINALIZING / PENDING, as a run
    /// whose engine finished would be.
    async fn finishing(&self, evr: &str) -> Uuid {
        let id = EvaluationId::from_str(evr).unwrap().as_uuid();
        let state: String = sqlx::query_scalar(
            "SELECT j.state FROM jobs j JOIN evaluations e ON e.run_id = j.run_id WHERE e.id = $1",
        )
        .bind(id)
        .fetch_one(self.core.db.pool())
        .await
        .unwrap();
        assert_eq!(state, "REJECTED");
        // The consumer, as the dispatcher runs it (a second delivery changes nothing).
        self.deliver_rejected(id).await;
        self.deliver_rejected(id).await;
        let (state, reason): (String, Option<Value>) =
            sqlx::query_as("SELECT state, state_reason FROM evaluations WHERE id = $1")
                .bind(id)
                .fetch_one(self.core.db.pool())
                .await
                .unwrap();
        assert_eq!(
            state, "FAILED",
            "the rejected run's evaluation fails with it"
        );
        assert!(
            reason.is_some_and(|r| r["code"].is_string()),
            "with the job's reason"
        );
        self.core
            .db
            .seed(&format!(
                "UPDATE evaluations SET state = 'PENDING', state_reason = NULL, finished_at = NULL
                  WHERE id = '{id}';
                 UPDATE jobs SET state = 'FINALIZING' WHERE run_id = (SELECT run_id FROM evaluations WHERE id = '{id}');"
            ))
            .await;
        id
    }

    /// Hands the evaluation job's `job.rejected` event to the consumer, as the dispatcher does.
    async fn deliver_rejected(&self, evaluation: Uuid) {
        use mrl_server::modules::events::{Event, EventConsumer};
        let job: Uuid = sqlx::query_scalar(
            "SELECT j.id FROM jobs j JOIN evaluations e ON e.run_id = j.run_id WHERE e.id = $1",
        )
        .bind(evaluation)
        .fetch_one(self.core.db.pool())
        .await
        .unwrap();
        let mut tx = self.core.db.db().begin().await.unwrap();
        let event = Event {
            id: 0,
            event_id: Uuid::now_v7(),
            org_id: Some(self.org.as_uuid()),
            aggregate_kind: "job".into(),
            aggregate_id: job,
            aggregate_seq: 3,
            event_type: "job.rejected".into(),
            schema_version: 1,
            payload: json!({}),
            trace_context: None,
            created_at: time::OffsetDateTime::now_utc(),
            xid: 0,
        };
        mrl_server::modules::evals::verifier::EvalEnded
            .handle(&mut tx, &event)
            .await
            .unwrap();
        tx.commit().await.unwrap();
    }

    /// Commits a final checkpoint of the evaluation's run holding `samples`.
    async fn final_checkpoint(&self, evaluation: Uuid, samples: &str) -> Uuid {
        let (run, job): (Uuid, Uuid) = sqlx::query_as(
            "SELECT e.run_id, j.id FROM evaluations e JOIN jobs j ON j.run_id = e.run_id WHERE e.id = $1",
        )
        .bind(evaluation)
        .fetch_one(self.core.db.pool())
        .await
        .unwrap();
        let (o, store_org, a, c) = (
            self.org.as_uuid(),
            self.org.to_string(),
            Uuid::now_v7(),
            Uuid::now_v7(),
        );
        let key = format!(
            "orgs/{store_org}/runs/{}/checkpoints/{c}/samples.jsonl",
            RunId::from_uuid(run)
        );
        let store = mrl_server::modules::artifacts::ArtifactsModule::new(
            self.core.db.db().clone(),
            &self.core.config,
        )
        .store();
        let st = store.org_store(&store_org).await.unwrap();
        st.put(&key, samples.as_bytes().to_vec().into())
            .await
            .unwrap();
        let sha = mrl_storage::sha256_hex(samples.as_bytes());
        self.core
            .db
            .seed(&format!(
                "INSERT INTO job_attempts (id, org_id, job_id, attempt_no, epoch, state)
                 VALUES ('{a}', '{o}', '{job}', 1, 0, 'EXITED_OK');
                 INSERT INTO checkpoints (id, org_id, storage_org, run_id, job_id, attempt_id,
                   attempt_epoch, global_step, kind, layout, state, is_final)
                 VALUES ('{c}', '{o}', '{store_org}', '{run}', '{job}', '{a}', 0, 3, 'weights_only',
                   'mrl-eval-progress-v1', 'COMMITTED', true);
                 INSERT INTO checkpoint_files (checkpoint_id, org_id, path, role, object_key, sha256, size_bytes)
                 VALUES ('{c}', '{o}', 'samples.jsonl', 'other', '{key}', decode('{sha}', 'hex'), {len});",
                len = samples.len()
            ))
            .await;
        c
    }

    /// Runs the verifier on the evaluation's job and applies its write, as the finalize pass does.
    async fn verify(&self, evaluation: Uuid) -> Verification {
        let job: Uuid = sqlx::query_scalar(
            "SELECT j.id FROM evaluations e JOIN jobs j ON j.run_id = e.run_id WHERE e.id = $1",
        )
        .bind(evaluation)
        .fetch_one(self.core.db.pool())
        .await
        .unwrap();
        let mut tx = self.core.db.db().begin().await.unwrap();
        let row = JobTransitions::lock(&mut tx, self.org.as_uuid(), job)
            .await
            .unwrap()
            .unwrap();
        drop(tx);
        let (verdict, write) = EvalResults::new(self.core.db.db().clone())
            .prepare(&row)
            .await
            .unwrap();
        let mut tx = self.core.db.db().begin().await.unwrap();
        if let Some(w) = write {
            w.commit(&mut tx).await.unwrap();
        }
        tx.commit().await.unwrap();
        verdict
    }
}

fn lines(values: &[(f64, f64)]) -> String {
    values
        .iter()
        .enumerate()
        .map(|(i, (loss, em))| {
            json!({"task": "repeat", "sample_id": format!("s{i}"), "position": i, "input": format!("Repeat: {i}"),
                   "reference": "x", "prediction": "y", "scores": {"loss": loss, "exact_match": em}})
            .to_string()
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p32_suites_are_versioned_immutable_and_checked() {
    let env = env().await;
    let suite = env.suite("domain-qa", false).await;
    let evs = suite["id"].as_str().unwrap();
    assert_eq!(suite["versions"][0]["seq"], 1);
    assert_eq!(
        suite["versions"][0]["spec"]["generation"]["temperature"], 0.0,
        "greedy by default"
    );
    // The name is taken.
    let (s, v) = env
        .call(
            Method::POST,
            &format!("/api/v1/projects/{}/eval-suites", env.prj),
            &env.owner,
            Some(json!({"name": "domain-qa", "spec": spec(env.data)})),
        )
        .await;
    assert_eq!(
        (s, v["code"].as_str()),
        (409, Some("MRL-CONFLICT-320")),
        "{v}"
    );
    // Every problem at once, with paths.
    let mut bad = spec(DatasetVersionId::new());
    bad["tasks"][0]["metrics"] = json!([{"name": "acc"}, {"name": "regex"}]);
    let (s, v) = env
        .call(
            Method::POST,
            &format!("/api/v1/eval-suites/{evs}/versions"),
            &env.owner,
            Some(json!({"spec": bad})),
        )
        .await;
    assert_eq!((s, v["code"].as_str()), (422, Some("MRL-VAL-320")), "{v}");
    let paths: Vec<&str> = v["errors"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["path"].as_str().unwrap())
        .collect();
    assert!(
        paths.contains(&"/spec/tasks/0/metrics/0/name")
            && paths.contains(&"/spec/tasks/0/metrics/1/params/pattern"),
        "{paths:?}"
    );
    // A dataset of another project (here: missing) is refused once the spec itself is fine.
    let (s, v) = env
        .call(
            Method::POST,
            &format!("/api/v1/eval-suites/{evs}/versions"),
            &env.owner,
            Some(json!({"spec": spec(DatasetVersionId::new())})),
        )
        .await;
    assert_eq!(s, 422, "{v}");
    assert_eq!(v["errors"][0]["path"], "/spec/tasks/0/dataset_version_id");
    // The same spec gives the same version; a changed one a new version.
    let (s, same) = env
        .call(
            Method::POST,
            &format!("/api/v1/eval-suites/{evs}/versions"),
            &env.owner,
            Some(json!({"spec": spec(env.data)})),
        )
        .await;
    assert_eq!((s, &same["id"]), (200, &suite["versions"][0]["id"]));
    let mut next = spec(env.data);
    next["limits"] = json!({"max_samples": 100});
    let (s, v2) = env
        .call(
            Method::POST,
            &format!("/api/v1/eval-suites/{evs}/versions"),
            &env.owner,
            Some(json!({"spec": next})),
        )
        .await;
    assert_eq!((s, v2["seq"].as_i64()), (201, Some(2)), "{v2}");
    // Versions can't be changed or removed, even by SQL.
    let id = mrl_server::modules::evals::ids::parse("evsv", v2["id"].as_str().unwrap()).unwrap();
    for sql in [
        "UPDATE eval_suite_versions SET spec = '{}' WHERE id = $1",
        "DELETE FROM eval_suite_versions WHERE id = $1",
    ] {
        assert!(
            sqlx::query(sql)
                .bind(id)
                .execute(env.core.db.pool())
                .await
                .is_err(),
            "{sql}"
        );
    }
    let (s, list) = env
        .call(
            Method::GET,
            &format!("/api/v1/projects/{}/eval-suites", env.prj),
            &env.owner,
            None,
        )
        .await;
    assert_eq!((s, list["items"].as_array().unwrap().len()), (200, 1));

    let path = format!("/api/v1/eval-suites/{evs}");
    let (s, renamed) = env
        .call(
            Method::PATCH,
            &path,
            &env.owner,
            Some(json!({"name": "domain-qa-new"})),
        )
        .await;
    assert_eq!((s, renamed["name"].as_str()), (200, Some("domain-qa-new")));
    for _ in 0..2 {
        assert_eq!(
            env.call(Method::DELETE, &path, &env.owner, None).await.0,
            204
        );
    }
    let (s, archived) = env.call(Method::GET, &path, &env.owner, None).await;
    assert_eq!((s, archived["archived"].as_bool()), (200, Some(true)));
    assert_eq!(archived["versions"].as_array().unwrap().len(), 2);
    let (s, _) = env
        .call(
            Method::POST,
            &format!("{path}/versions"),
            &env.owner,
            Some(json!({"spec": spec(env.data)})),
        )
        .await;
    assert_eq!(s, 409, "archived suites cannot gain versions");
    let (s, list) = env
        .call(
            Method::GET,
            &format!("/api/v1/projects/{}/eval-suites", env.prj),
            &env.owner,
            None,
        )
        .await;
    assert_eq!((s, list["items"].as_array().unwrap().len()), (200, 0));
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p32_evaluations_use_the_embedded_lmeval_after_an_upgrade() {
    use mrl_server::modules::engines;

    // The previous core registered 0.1.0 first. Startup must keep it for pinned runs.
    let db = TestDb::new().await;
    let current = engines::embedded_bundles()
        .unwrap()
        .into_iter()
        .find(|b| b.name == "lmeval")
        .unwrap();
    let mut old = current.clone();
    old.version = "0.1.0".into();
    old.raw["metadata"]["version"] = json!(old.version);
    engines::store::register(db.db(), &[&old], false)
        .await
        .unwrap();
    let env = env_with_db(db).await;
    env.core.db.seed(r#"
        UPDATE engine_versions SET status = 'ENABLED', probe_results = '{"cpu":{"status":"ENABLED"}}'
          WHERE engine_id = (SELECT id FROM training_engines WHERE name = 'lmeval');
        UPDATE model_versions SET family = 'decoder';
        INSERT INTO license_acknowledgements (org_id, project_id, model_id, user_id, license_text_sha256)
          SELECT org_id, project_id, model_id, 'seed', license_sha256 FROM model_versions;
        INSERT INTO compute_pools (id, name) VALUES (gen_random_uuid(), 'eval');
        INSERT INTO compute_nodes (id, pool_id, hostname, lifecycle, status, inventory)
          SELECT gen_random_uuid(), id, 'cpu', 'STATIC', 'ONLINE', '{"platform":"PLATFORM_LINUX","arch":"x86_64"}'
          FROM compute_pools WHERE name = 'eval';
    "#).await;

    let suite = env.suite("upgrade", false).await;
    let version = suite["versions"][0]["id"].as_str().unwrap();
    let (status, evaluation) = env.start(version, "upgrade").await;
    assert_eq!(status, 201, "{evaluation}");
    let check = async |run: &Value, expected: &str| {
        let id: RunId = run.as_str().unwrap().parse().unwrap();
        let (engine, selected, reason): (String, Option<String>, Option<Value>) = sqlx::query_as(
            "SELECT c.resolved #>> '{common,engine}', ev.version, j.state_reason FROM runs r
               JOIN jobs j ON j.run_id = r.id
               JOIN run_configs c ON c.run_id = r.id
               LEFT JOIN engine_versions ev ON ev.id = r.engine_version_id
              WHERE r.id = $1",
        )
        .bind(id.as_uuid())
        .fetch_one(env.core.db.pool())
        .await
        .unwrap();
        assert_eq!(selected.as_deref(), Some(expected), "{engine}: {reason:?}");
        assert_eq!(engine, format!("lmeval@{expected}"));
    };
    check(&evaluation["run_id"], &current.version).await;

    for (key, common, expected) in [
        ("lmeval", json!({"engine": "lmeval"}), &current.version),
        (
            "lmeval@0.1.0",
            json!({"engine": "lmeval@0.1.0"}),
            &old.version,
        ),
        ("null-common", Value::Null, &current.version),
    ] {
        let run = env
            .core
            .call_with(
                Method::POST,
                &format!("/api/v1/projects/{}/runs", env.prj),
                &env.owner,
                Some(json!({
                    "name": "eval", "kind": "EVAL", "algorithm_id": "eval",
                    "base_model_version_id": env.model,
                    "config": {"eval": {"suite_version_id": version}, "common": common},
                    "resources": {"roles": [{"role": "trainer", "replicas": 1, "gpu_count": 0,
                        "cpu_millis": 2000, "mem_bytes": 8u64 << 30}]},
                })),
                &[("idempotency-key", key)],
            )
            .await;
        assert_eq!(run.status, 201, "{}", run.text());
        check(&run.json()["id"], expected).await;
    }
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p32_an_evaluation_is_an_eval_run_saved_with_its_results() {
    let env = env().await;
    let suite = env.suite("domain-qa", false).await;
    let evsv = suite["versions"][0]["id"].as_str().unwrap().to_owned();
    let (s, a) = env.start(&evsv, "eval-a").await;
    assert_eq!(s, 201, "{a}");
    assert_eq!(a["subject"]["kind"], "model_version");
    assert_eq!(a["state"], "PENDING");
    // The run is an EVAL run of method `eval` whose config holds the resolved suite.
    let run = RunId::from_str(a["run_id"].as_str().unwrap()).unwrap();
    let (kind, algorithm, resolved, datasets): (String, String, Value, Vec<Uuid>) = sqlx::query_as(
        "SELECT r.kind, r.algorithm_id, c.resolved, c.dataset_version_ids FROM runs r
           JOIN run_configs c ON c.run_id = r.id WHERE r.id = $1",
    )
    .bind(run.as_uuid())
    .fetch_one(env.core.db.pool())
    .await
    .unwrap();
    assert_eq!((kind.as_str(), algorithm.as_str()), ("EVAL", "eval"));
    assert_eq!(resolved["engine"]["evaluation_id"], a["id"]);
    assert_eq!(
        resolved["engine"]["suite"]["tasks"][0]["input"],
        "dataset_0"
    );
    assert_eq!(datasets, vec![env.data.as_uuid()]);
    // A replay with the same key answers the same evaluation.
    let (_, again) = env.start(&evsv, "eval-a").await;
    assert_eq!(again["id"], a["id"]);
    // No engine is registered here, so the run is rejected and the evaluation fails with it.
    let id = env.finishing(a["id"].as_str().unwrap()).await;
    // A late delivery of the job's old `job.rejected` changes nothing now that the job is
    // finishing.
    env.deliver_rejected(id).await;
    let state: String = sqlx::query_scalar("SELECT state FROM evaluations WHERE id = $1")
        .bind(id)
        .fetch_one(env.core.db.pool())
        .await
        .unwrap();
    assert_eq!(state, "PENDING");
    // The engine's final checkpoint: three items.
    env.final_checkpoint(id, &lines(&[(2.0, 1.0), (1.0, 0.0), (3.0, 1.0)]))
        .await;
    assert_eq!(env.verify(id).await, Verification::Verified);
    let (_, got) = env
        .call(
            Method::GET,
            &format!("/api/v1/evaluations/{}", a["id"].as_str().unwrap()),
            &env.owner,
            None,
        )
        .await;
    assert_eq!(got["state"], "READY", "{got}");
    let loss = got["results"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["metric"] == "loss")
        .unwrap();
    assert_eq!(
        (
            loss["value"].as_f64(),
            loss["n"].as_i64(),
            loss["primary"].as_bool()
        ),
        (Some(2.0), Some(3), Some(true))
    );
    assert!(loss["ci_lo"].as_f64().unwrap() <= 2.0 && loss["ci_hi"].as_f64().unwrap() >= 2.0);
    assert_eq!(loss["higher_is_better"], false);
    // A replayed verification changes nothing.
    assert_eq!(env.verify(id).await, Verification::Verified);
    let (_, page) = env
        .call(
            Method::GET,
            &format!(
                "/api/v1/evaluations/{}/samples?limit=2",
                a["id"].as_str().unwrap()
            ),
            &env.owner,
            None,
        )
        .await;
    assert_eq!(page["items"].as_array().unwrap().len(), 2);
    let next = page["next_cursor"].as_str().unwrap();
    let (_, rest) = env
        .call(
            Method::GET,
            &format!(
                "/api/v1/evaluations/{}/samples?cursor={next}",
                a["id"].as_str().unwrap()
            ),
            &env.owner,
            None,
        )
        .await;
    assert_eq!(rest["items"][0]["sample_id"], "s2");

    // A second evaluation with clearly lower loss compares as better (lower is better).
    let (_, b) = env.start(&evsv, "eval-b").await;
    let idb = env.finishing(b["id"].as_str().unwrap()).await;
    env.final_checkpoint(idb, &lines(&[(0.5, 1.0), (0.4, 1.0), (0.6, 1.0)]))
        .await;
    env.verify(idb).await;
    let (s, cmp) = env
        .call(
            Method::POST,
            "/api/v1/evaluations:compare",
            &env.owner,
            Some(json!({"candidate_evaluation_id": b["id"], "baseline_evaluation_id": a["id"]})),
        )
        .await;
    assert_eq!(s, 200, "{cmp}");
    let row = cmp["rows"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["metric"] == "loss")
        .unwrap();
    assert_eq!(
        (row["verdict"].as_str(), row["n_paired"].as_u64()),
        (Some("better"), Some(3)),
        "{row}"
    );
    assert!(row["delta_ci_hi"].as_f64().unwrap() < 0.0);
    // A broken results file fails the job and the evaluation.
    let (_, c) = env.start(&evsv, "eval-c").await;
    let idc = env.finishing(c["id"].as_str().unwrap()).await;
    env.final_checkpoint(idc, "{\"task\": \"other\"}").await;
    assert!(matches!(env.verify(idc).await, Verification::Failed(_)));
    let (_, got) = env
        .call(
            Method::GET,
            &format!("/api/v1/evaluations/{}", c["id"].as_str().unwrap()),
            &env.owner,
            None,
        )
        .await;
    assert_eq!(
        (got["state"].as_str(), got["state_reason"]["code"].as_str()),
        (Some("FAILED"), Some("MRL-DATA-320"))
    );
    // Comparing with it is refused: it has no results.
    let (s, v) = env
        .call(
            Method::POST,
            "/api/v1/evaluations:compare",
            &env.owner,
            Some(json!({"candidate_evaluation_id": c["id"], "baseline_evaluation_id": a["id"]})),
        )
        .await;
    assert_eq!((s, v["code"].as_str()), (409, Some("MRL-STATE-321")), "{v}");
    // A job without a final checkpoint: the evaluation finished without results.
    let (_, d) = env.start(&evsv, "eval-d").await;
    let idd = env.finishing(d["id"].as_str().unwrap()).await;
    assert!(matches!(env.verify(idd).await, Verification::Failed(_)));
    let (s, list) = env
        .call(
            Method::GET,
            &format!(
                "/api/v1/projects/{}/evaluations?suite={}",
                env.prj,
                suite["id"].as_str().unwrap()
            ),
            &env.owner,
            None,
        )
        .await;
    assert_eq!((s, list["items"].as_array().unwrap().len()), (200, 4));
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p32_sealed_suites_hide_items_and_other_orgs_see_nothing() {
    let env = env().await;
    let suite = env.suite("sealed", true).await;
    let evsv = suite["versions"][0]["id"].as_str().unwrap().to_owned();
    let (_, a) = env.start(&evsv, "sealed-a").await;
    let evr = a["id"].as_str().unwrap().to_owned();
    let researcher = person(&env, "researcher", env.org, Role::Researcher).await;
    let maintainer = person(&env, "maintainer", env.org, Role::Maintainer).await;
    let samples = format!("/api/v1/evaluations/{evr}/samples");
    let (s, v) = env.call(Method::GET, &samples, &researcher, None).await;
    assert_eq!((s, v["code"].as_str()), (403, Some("MRL-PERM-320")), "{v}");
    assert_eq!(
        env.call(Method::GET, &samples, &maintainer, None).await.0,
        200
    );
    assert_eq!(
        env.call(
            Method::GET,
            &format!("/api/v1/evaluations/{evr}"),
            &researcher,
            None
        )
        .await
        .0,
        200,
        "aggregates stay visible"
    );
    // Another org's owner meets 404 everywhere, also when starting on this org's suite.
    let (other, other_prj) = (OrgId::new(), ProjectId::new());
    seed_org(&env.core, other, other_prj).await;
    let stranger = person(&env, "stranger", other, Role::Owner).await;
    for path in [
        format!("/api/v1/evaluations/{evr}"),
        samples.clone(),
        format!("/api/v1/eval-suites/{}", suite["id"].as_str().unwrap()),
        format!("/api/v1/eval-suite-versions/{evsv}"),
        format!("/api/v1/projects/{}/evaluations", env.prj),
    ] {
        assert_eq!(
            env.call(Method::GET, &path, &stranger, None).await.0,
            404,
            "{path}"
        );
    }
    let r = env
        .core
        .call_with(
            Method::POST,
            &format!("/api/v1/projects/{other_prj}/evaluations"),
            &stranger,
            Some(json!({"suite_version_id": evsv, "model_version_id": env.model})),
            &[("idempotency-key", "x")],
        )
        .await;
    assert_eq!(r.status, 404, "{}", r.text());
    let (s, _) = env
        .call(
            Method::POST,
            "/api/v1/evaluations:compare",
            &stranger,
            Some(json!({"candidate_evaluation_id": evr, "baseline_evaluation_id": evr})),
        )
        .await;
    assert_eq!(s, 404);
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p32_record_rechecks_a_checkpoint_after_resolution() {
    use mrl_domain::resources::ResourceRequest;
    use mrl_server::modules::evals::submission::EvalSuites;
    use mrl_server::modules::jobs::{ResolveError, SubmissionResolver, SubmitScope};

    let env = env().await;
    let suite = env.suite("checkpoint-race", false).await;
    let version = suite["versions"][0]["id"].as_str().unwrap();
    let (status, source) = env.start(version, "checkpoint-source").await;
    assert_eq!(status, 201, "{source}");
    let source_eval = env.finishing(source["id"].as_str().unwrap()).await;
    let checkpoint = env.final_checkpoint(source_eval, "sample").await;
    let source_run: RunId = source["run_id"].as_str().unwrap().parse().unwrap();

    let resolver = EvalSuites::new(env.core.db.db().clone());
    let mut scope = SubmitScope {
        org_id: env.org.as_uuid(),
        project_id: env.prj.as_uuid(),
        kind: "EVAL".into(),
        algorithm_id: "eval".into(),
        base_model_version_id: env.model.as_uuid(),
        dataset_version_ids: Vec::new(),
        reward_version_id: None,
        parent_checkpoint_id: None,
        resources: ResourceRequest { roles: Vec::new() },
        estimate_id: None,
        notes: Default::default(),
    };
    let config = json!({"eval": {"suite_version_id": version,
        "checkpoint_id": mrl_domain::ids::CheckpointId::from_uuid(checkpoint)}});
    resolver
        .resolve(&mut scope, &config, config.clone())
        .await
        .unwrap();
    sqlx::query("UPDATE checkpoints SET state='TOMBSTONED' WHERE id=$1")
        .bind(checkpoint)
        .execute(env.core.db.pool())
        .await
        .unwrap();

    let mut tx = env.core.db.db().begin().await.unwrap();
    let outcome = resolver.record(&mut tx, source_run.as_uuid(), &scope).await;
    assert!(
        matches!(outcome, Err(ResolveError::Invalid(_))),
        "{outcome:?}"
    );
    tx.rollback().await.unwrap();
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p32_scoped_tokens_are_checked_before_submitting_or_replaying_evaluations() {
    use mrl_domain::ids::{CheckpointId, TokenId};

    let env = env().await;
    let suite = env.suite("checkpoint-permissions", false).await;
    let version = suite["versions"][0]["id"].as_str().unwrap();
    let (status, source) = env.start(version, "checkpoint-source").await;
    assert_eq!(status, 201, "{source}");
    let eval = env.finishing(source["id"].as_str().unwrap()).await;
    let checkpoint = CheckpointId::from_uuid(env.final_checkpoint(eval, "sample").await);
    let (status, token) = env
        .call(
            Method::POST,
            "/api/v1/auth/tokens",
            &env.owner,
            Some(json!({
                "name": "scoped evaluation",
                "project_id": env.prj,
                "scopes": ["runs:write", "evaluations:write", "checkpoints:read"]
            })),
        )
        .await;
    assert_eq!(status, 201, "{token}");
    let auth = Auth::Bearer(token["token"].as_str().unwrap().to_string());
    let token: TokenId = token["id"].as_str().unwrap().parse().unwrap();
    let (status, baseline) = env
        .call(
            Method::POST,
            &format!("/api/v1/projects/{}/evaluations", env.prj),
            &env.owner,
            Some(json!({"suite_version_id":version, "checkpoint_id":checkpoint})),
        )
        .await;
    assert_eq!(status, 201, "{baseline}");
    let requests = [
        (
            "runs",
            "checkpoint-run",
            json!({"name":"eval", "kind":"EVAL", "algorithm_id":"eval",
            "base_model_version_id":env.model, "config":{"eval":{
                "suite_version_id":version, "checkpoint_id":checkpoint}}}),
        ),
        (
            "evaluations",
            "checkpoint-evaluation",
            json!({"suite_version_id":version, "checkpoint_id":checkpoint}),
        ),
        (
            "runs",
            "baseline-run",
            json!({"name":"eval", "kind":"EVAL", "algorithm_id":"eval",
            "base_model_version_id":env.model, "config":{"eval":{
                "suite_version_id":version, "baseline_evaluation_id":baseline["id"]}}}),
        ),
        (
            "evaluations",
            "baseline-evaluation",
            json!({"suite_version_id":version,
            "model_version_id":env.model, "baseline_evaluation_id":baseline["id"]}),
        ),
    ];
    for (route, saved_key, body) in &requests {
        let path = format!("/api/v1/projects/{}/{route}", env.prj);
        let first = env
            .core
            .call_with(
                Method::POST,
                &path,
                &auth,
                Some(body.clone()),
                &[("idempotency-key", saved_key)],
            )
            .await;
        assert!((200..300).contains(&first.status), "{}", first.text());
        let again = env
            .core
            .call_with(
                Method::POST,
                &path,
                &auth,
                Some(body.clone()),
                &[("idempotency-key", saved_key)],
            )
            .await;
        assert_eq!(again.json()["id"], first.json()["id"]);
    }
    // The same in-flight claim must block both paths before either can create work.
    let mut lock = env.core.db.db().dedicated().await.unwrap();
    let contested = "cross-route-key";
    sqlx::query("SELECT pg_advisory_lock(hashtextextended($1, 32004))")
        .bind(json!([env.org.as_uuid().to_string(), token.to_string(), contested]).to_string())
        .execute(&mut lock)
        .await
        .unwrap();
    for (route, _, body) in &requests {
        let result = env
            .core
            .call_with(
                Method::POST,
                &format!("/api/v1/projects/{}/{route}", env.prj),
                &auth,
                Some(body.clone()),
                &[("idempotency-key", contested)],
            )
            .await;
        assert_eq!(result.status, 409, "{route}: {}", result.text());
    }
    drop(lock);
    for scopes in [
        vec!["runs:write", "evaluations:write"],
        vec!["runs:write", "checkpoints:read"],
    ] {
        sqlx::query("UPDATE api_tokens SET scopes=$1 WHERE id=$2")
            .bind(scopes)
            .bind(token.as_uuid())
            .execute(env.core.db.pool())
            .await
            .unwrap();
        for (route, saved_key, body) in &requests {
            let path = format!("/api/v1/projects/{}/{route}", env.prj);
            for key in [*saved_key, "new-evaluation"] {
                let r = env
                    .core
                    .call_with(
                        Method::POST,
                        &path,
                        &auth,
                        Some(body.clone()),
                        &[("idempotency-key", key)],
                    )
                    .await;
                assert_eq!(r.status, 403, "{route} {key}: {}", r.text());
            }
        }
    }
    env.core.stop().await;
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p32_start_schedules_and_reuses_a_model_baseline() {
    let env = env().await;
    let suite = env.suite("with-baseline", false).await;
    let version = suite["versions"][0]["id"].as_str().unwrap();
    let (_, candidate) = env.trained_model(env.data).await;
    let path = format!("/api/v1/projects/{}/evaluations", env.prj);
    let body = json!({
        "suite_version_id": version,
        "model_version_id": candidate,
        "baseline_model_version_id": env.model,
    });
    let (status, first) = env
        .call(Method::POST, &path, &env.owner, Some(body.clone()))
        .await;
    assert_eq!(status, 201, "{first}");
    let baseline = first["baseline_evaluation_id"].as_str().unwrap();
    let (status, view) = env
        .call(
            Method::GET,
            &format!("/api/v1/evaluations/{baseline}"),
            &env.owner,
            None,
        )
        .await;
    assert_eq!(status, 200, "{view}");
    assert_eq!(view["subject"]["model_version_id"], env.model.to_string());
    assert_eq!(view["suite_version_id"], version);

    let (status, second) = env.call(Method::POST, &path, &env.owner, Some(body)).await;
    assert_eq!(status, 201, "{second}");
    assert_ne!(second["id"], first["id"]);
    assert_eq!(second["baseline_evaluation_id"], baseline);
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p32_replay_precedes_baseline_side_effects_and_suite_archival() {
    let env = env().await;
    let suite = env.suite("replay-archive", false).await;
    let version = suite["versions"][0]["id"].as_str().unwrap();
    let (_, candidate) = env.trained_model(env.data).await;
    let path = format!("/api/v1/projects/{}/evaluations", env.prj);
    let body = json!({"suite_version_id": version, "model_version_id": candidate});
    let call = |body| {
        env.core.call_with(
            Method::POST,
            &path,
            &env.owner,
            Some(body),
            &[("idempotency-key", "baseline-replay")],
        )
    };
    let first = call(body.clone()).await;
    assert_eq!(first.status, 201, "{}", first.text());
    let mut changed = body.clone();
    changed["baseline_model_version_id"] = json!(env.model);
    let mismatch = call(changed).await;
    assert_eq!(mismatch.status, 422, "{}", mismatch.text());
    let count: i64 = sqlx::query_scalar("SELECT count(*) FROM evaluations")
        .fetch_one(env.core.db.pool())
        .await
        .unwrap();
    assert_eq!(count, 1);
    let suite_path = format!("/api/v1/eval-suites/{}", suite["id"].as_str().unwrap());
    assert_eq!(
        env.call(Method::DELETE, &suite_path, &env.owner, None)
            .await
            .0,
        204
    );
    let replay = call(body).await;
    assert_eq!(replay.status, 201, "{}", replay.text());
    assert_eq!(replay.json()["id"], first.json()["id"]);
}

// ---- M2: benchmarks, sandboxed scoring, promotion ----

impl Env {
    async fn start_for(&self, version: &str, model: ModelVersionId, key: &str) -> (u16, Value) {
        let r = self
            .core
            .call_with(
                Method::POST,
                &format!("/api/v1/projects/{}/evaluations", self.prj),
                &self.owner,
                Some(json!({"suite_version_id": version, "model_version_id": model, "use_gpu": false})),
                &[("idempotency-key", key)],
            )
            .await;
        (r.status, r.json())
    }

    /// A READY evaluation of `model` on suite version `evsv` holding `samples`.
    async fn ready_eval(
        &self,
        evsv: &str,
        model: ModelVersionId,
        key: &str,
        samples: &str,
    ) -> (String, Uuid) {
        let (s, e) = self.start_for(evsv, model, key).await;
        assert_eq!(s, 201, "{e}");
        let evr = e["id"].as_str().unwrap().to_owned();
        let id = self.finishing(&evr).await;
        self.final_checkpoint(id, samples).await;
        assert_eq!(self.verify(id).await, Verification::Verified);
        (evr, id)
    }

    /// A COMMITTED artifact of the project holding `files`, as P19 leaves them.
    async fn artifact(&self, name: &str, files: &[(&str, Vec<u8>)]) -> Uuid {
        let org = mrl_server::modules::jobs::scope::org_text(self.org.as_uuid()).unwrap();
        let store = mrl_server::modules::artifacts::ArtifactsModule::new(
            self.core.db.db().clone(),
            &self.core.config,
        )
        .store();
        let st = store.org_store(&org).await.unwrap();
        let mut listed = Vec::new();
        let mut total = 0;
        for (path, bytes) in files {
            let sha = mrl_storage::sha256_hex(bytes);
            let key = st.keys().blob(&sha).unwrap();
            st.put(&key, bytes.clone().into()).await.unwrap();
            listed.push(json!({"path": path, "size": bytes.len(), "sha256": sha, "role": "data"}));
            total += bytes.len();
        }
        let manifest = json!({"schema_version": "artifact-manifest/v1", "kind": "eval",
            "created_at": "2026-11-30T00:00:00Z", "files": listed});
        let id = Uuid::now_v7();
        sqlx::query(
            "INSERT INTO artifacts (id, org_id, project_id, name, kind, prefix, manifest, size_bytes,
                state, created_by, committed_at, files_checked)
             VALUES ($1, $2, $3, $4, 'eval', $5, $6, $7, 'COMMITTED', 'test', now(), true)",
        )
        .bind(id)
        .bind(&org)
        .bind(self.prj.to_string())
        .bind(name)
        .bind(format!("test/{id}/"))
        .bind(&manifest)
        .bind(total as i64)
        .execute(self.core.db.pool())
        .await
        .unwrap();
        id
    }

    /// What INT-6 records once a built-in job's outputs are uploaded.
    async fn outputs(&self, job: Uuid, files: &[(&str, Vec<u8>)]) {
        let art = self.artifact(&format!("outputs-{job}"), files).await;
        sqlx::query("UPDATE builtin_jobs SET artifact_id = $2 WHERE job_id = $1")
            .bind(job)
            .bind(art)
            .execute(self.core.db.pool())
            .await
            .unwrap();
    }

    async fn job(&self, id: Uuid) -> JobRow {
        sqlx::query_as::<_, JobRow>("SELECT * FROM jobs WHERE id = $1")
            .bind(id)
            .fetch_one(self.core.db.pool())
            .await
            .unwrap()
    }

    /// Runs `verifier` on job `id` and applies its write, as the finalize pass does.
    async fn settle(&self, verifier: &dyn CompletionVerifier, id: Uuid) -> Verification {
        let row = self.job(id).await;
        let (verdict, write) = verifier.prepare(&row).await.unwrap();
        let mut tx = self.core.db.db().begin().await.unwrap();
        if let Some(w) = write {
            w.commit(&mut tx).await.unwrap();
        }
        tx.commit().await.unwrap();
        verdict
    }

    /// `(task, inputs)` of a built-in job.
    async fn builtin(&self, job: Uuid) -> (String, Value) {
        sqlx::query_as("SELECT task, inputs FROM builtin_jobs WHERE job_id = $1")
            .bind(job)
            .fetch_one(self.core.db.pool())
            .await
            .unwrap()
    }

    /// `(state, state_reason, import_job_id, check_job_id)` of a benchmark version.
    async fn bench_row(&self, bmv: &str) -> (String, Option<Value>, Uuid, Option<Uuid>) {
        let id = mrl_server::modules::evals::ids::parse("bmv", bmv).unwrap();
        sqlx::query_as(
            "SELECT state, state_reason, import_job_id, check_job_id FROM benchmark_versions WHERE id = $1",
        )
        .bind(id)
        .fetch_one(self.core.db.pool())
        .await
        .unwrap()
    }

    /// A READY training dataset version (not an eval set) with P27's leakage hashes.
    async fn training_set(&self) -> DatasetVersionId {
        let (o, p) = (self.org.as_uuid(), self.prj.as_uuid());
        let (d, v) = (DatasetId::new().as_uuid(), DatasetVersionId::new());
        self.core
            .db
            .seed(&format!(
                "INSERT INTO datasets (id, org_id, project_id, name, eval_set, created_by)
                 VALUES ('{d}', '{o}', '{p}', 'train-{n}', false, 'seed');
                 INSERT INTO dataset_versions (id, org_id, dataset_id, seq, schema_id, state, source_kind,
                   content_sha256, ready_at, row_count, created_by)
                 VALUES ('{dv}', '{o}', '{d}', 1, 'sft.v1', 'READY', 'upload',
                   decode(repeat('33', 32), 'hex'), now(), 10, 'seed');
                 INSERT INTO dataset_files (dataset_version_id, org_id, path, role, object_key, sha256, size_bytes)
                 VALUES ('{dv}', '{o}', 'content_hashes.txt', 'derived', 'test/hashes', decode(repeat('44', 32), 'hex'), 65);",
                n = d.simple(),
                dv = v.as_uuid(),
            ))
            .await;
        v
    }

    /// A published reward version, and a READY model version promoted from a run trained
    /// with it on `data`.
    async fn trained_model(&self, data: DatasetVersionId) -> (String, ModelVersionId) {
        let (o, p) = (self.org.as_uuid(), self.prj.as_uuid());
        let (rd, rv) = (Uuid::now_v7(), mrl_domain::ids::RewardVersionId::new());
        let (e, r) = (Uuid::now_v7(), RunId::new());
        let (job, attempt, checkpoint) = (
            Uuid::now_v7(),
            Uuid::now_v7(),
            mrl_domain::ids::CheckpointId::new(),
        );
        let (m, mv) = (ModelId::new().as_uuid(), ModelVersionId::new());
        self.core
            .db
            .seed(&format!(
                "INSERT INTO reward_definitions (id, org_id, project_id, name, created_by)
                 VALUES ('{rd}', '{o}', '{p}', 'helpful', 'seed');
                 INSERT INTO reward_versions (id, org_id, project_id, reward_id, version_no, state, policy,
                   content_sha256, hash_inputs, sandbox_tier, created_by, published_at)
                 VALUES ('{rvu}', '{o}', '{p}', '{rd}', 1, 'PUBLISHED', '{{}}', repeat('a', 64), '{{}}',
                   'standard', 'seed', now());
                 INSERT INTO experiments (id, org_id, project_id, name, created_by)
                 VALUES ('{e}', '{o}', '{p}', 'Train', 'seed');
                 INSERT INTO runs (id, org_id, project_id, experiment_id, name, kind, algorithm_id,
                   base_model_version_id, reward_version_id, submit_key, submit_fingerprint, created_by)
                 VALUES ('{ru}', '{o}', '{p}', '{e}', 'Train', 'TRAIN', 'sft', '{base}', '{rvu}', '{ru}', '', 'seed');
                 INSERT INTO run_configs (run_id, org_id, submitted, resolved, resolved_sha256,
                   dataset_version_ids, seeds)
                 VALUES ('{ru}', '{o}', '{{}}', '{{}}', decode(repeat('00', 32), 'hex'), ARRAY['{dv}']::uuid[], '{{}}');
                 INSERT INTO jobs (id,org_id,project_id,kind,run_id,state,resource_request,retry_policy,created_by)
                 VALUES ('{job}','{o}','{p}','TRAIN','{ru}','COMPLETED','{{}}','{{}}','seed');
                 INSERT INTO job_attempts (id,org_id,job_id,attempt_no,epoch,state)
                 VALUES ('{attempt}','{o}','{job}',1,1,'EXITED_OK');
                 INSERT INTO checkpoints (id,org_id,storage_org,run_id,job_id,attempt_id,attempt_epoch,global_step,kind,layout,state)
                 VALUES ('{ckpt}','{o}','{o}','{ru}','{job}','{attempt}',1,10,'weights_only','hf-trainer-v1','COMMITTED');
                 INSERT INTO models (id, org_id, project_id, name, created_by)
                 VALUES ('{m}', '{o}', '{p}', 'trained', 'seed');
                 INSERT INTO model_versions (id, org_id, project_id, model_id, seq, kind, source_kind,
                   source_ref, state, license_kind, license_sha256, weights_sha256, created_by)
                 VALUES ('{mvu}', '{o}', '{p}', '{m}', 1, 'full_weights', 'checkpoint', '{{\"run_id\": \"{r}\", \"checkpoint_id\": \"{checkpoint}\"}}',
                   'READY', 'spdx', decode(repeat('ab', 32), 'hex'), decode(repeat('cd', 32), 'hex'), 'seed');",
                ckpt = checkpoint.as_uuid(),
                rvu = rv.as_uuid(),
                ru = r.as_uuid(),
                base = self.model.as_uuid(),
                dv = data.as_uuid(),
                mvu = mv.as_uuid(),
            ))
            .await;
        (rv.to_string(), mv)
    }

    /// A benchmark version settled through its import and dry run (`dry_run`: the scoring
    /// report). Returns the version id.
    async fn benchmark(&self, bm: &str, revision: &str, dry_run: Value) -> String {
        let (s, v) = self
            .call(
                Method::POST,
                &format!("/api/v1/benchmarks/{bm}/versions"),
                &self.owner,
                Some(hf(revision)),
            )
            .await;
        assert_eq!(s, 201, "{v}");
        let bmv = v["id"].as_str().unwrap().to_owned();
        let (_, _, import, _) = self.bench_row(&bmv).await;
        self.outputs(import, &import_outputs(None)).await;
        let steps = BenchmarkSteps::new(self.core.db.db().clone());
        assert_eq!(self.settle(&steps, import).await, Verification::Verified);
        let (state, _, _, check) = self.bench_row(&bmv).await;
        assert_eq!(state, "CHECKING");
        let check = check.unwrap();
        self.outputs(
            check,
            &[("score-report.json", dry_run.to_string().into_bytes())],
        )
        .await;
        assert_eq!(self.settle(&steps, check).await, Verification::Verified);
        bmv
    }
}

fn hf(revision: &str) -> Value {
    json!({"source": {"kind": "hf", "repo": "org/arith", "revision": revision},
           "mapping": {"input": "q", "reference": "a"}})
}

const SCRIPT: &str =
    "def score(prediction, reference, item):\n    return float(prediction == reference)\n";

/// What `benchmark_import` saves: the report (`contamination` against `against_0`), the
/// eval.v1 folder, its hashes and the scoring script.
fn import_outputs(contaminated: Option<u64>) -> Vec<(&'static str, Vec<u8>)> {
    let contamination = match contaminated {
        Some(n) => json!({"against_0": {"overlapping": n, "ratio": n as f64 / 3.0}}),
        None => json!({}),
    };
    let report = json!({"format": "mrl-benchmark-report/1", "passed": true, "code": null,
        "rows": 3, "problems": [], "contamination": contamination,
        "resolved": {"mapping": {"input": "q", "reference": "a"}, "output": "generate",
                     "scoring": {"metrics": [{"name": "script"}, {"name": "exact_match"}], "script": "score.py"}},
        "preview": (0..12).map(|i| json!({"id": format!("{i}"), "input": format!("{i}+{i}?")})).collect::<Vec<_>>()});
    vec![
        ("benchmark-report.json", report.to_string().into_bytes()),
        ("dataset.json", br#"{"schema_id": "eval.v1"}"#.to_vec()),
        ("shards/test-00000.parquet", b"PAR1-test".to_vec()),
        ("content_hashes.txt", b"ab\ncd\nef\n".to_vec()),
        ("score.py", SCRIPT.as_bytes().to_vec()),
    ]
}

fn scored_all() -> Value {
    json!({"format": "mrl-eval-scores/1", "passed": true,
           "metrics": [{"task": "benchmark", "metric": "script", "scored": 3, "failed": 0},
                       {"task": "benchmark", "metric": "exact_match", "scored": 3, "failed": 0}]})
}

async fn deliver(
    env: &Env,
    consumer: &dyn mrl_server::modules::events::EventConsumer,
    job: Uuid,
    kind: &str,
) {
    let mut tx = env.core.db.db().begin().await.unwrap();
    let event = mrl_server::modules::events::Event {
        id: 0,
        event_id: Uuid::now_v7(),
        org_id: Some(env.org.as_uuid()),
        aggregate_kind: "job".into(),
        aggregate_id: job,
        aggregate_seq: 3,
        event_type: kind.into(),
        schema_version: 1,
        payload: json!({}),
        trace_context: None,
        created_at: time::OffsetDateTime::now_utc(),
        xid: 0,
    };
    consumer.handle(&mut tx, &event).await.unwrap();
    tx.commit().await.unwrap();
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p32_benchmark_versions_are_imported_checked_and_flagged() {
    let env = env().await;
    let train = env.training_set().await;
    let bench_url = format!("/api/v1/projects/{}/benchmarks", env.prj);
    let (s, bm) = env
        .call(
            Method::POST,
            &bench_url,
            &env.owner,
            Some(json!({"name": "arith", "description": "Sums."})),
        )
        .await;
    assert_eq!(s, 201, "{bm}");
    let bm_id = bm["id"].as_str().unwrap().to_owned();
    let (s, v) = env
        .call(
            Method::POST,
            &bench_url,
            &env.owner,
            Some(json!({"name": "arith"})),
        )
        .await;
    assert_eq!(
        (s, v["code"].as_str()),
        (409, Some("MRL-CONFLICT-321")),
        "{v}"
    );
    // Judge metrics are refused until model providers exist; a branch isn't a pinned commit.
    let versions = format!("/api/v1/benchmarks/{bm_id}/versions");
    let mut judged = hf(&"ab".repeat(20));
    judged["scoring"] = json!({"metrics": [{"name": "judge"}]});
    let (s, v) = env
        .call(Method::POST, &versions, &env.owner, Some(judged))
        .await;
    assert_eq!(s, 422, "{v}");
    assert!(v.to_string().contains("MRL-VAL-321"), "{v}");
    let (s, v) = env
        .call(Method::POST, &versions, &env.owner, Some(hf("main")))
        .await;
    assert_eq!((s, v["code"].as_str()), (422, Some("MRL-VAL-322")), "{v}");

    // A version: the import is staged with the training set's leakage hashes.
    let (s, v1) = env
        .call(
            Method::POST,
            &versions,
            &env.owner,
            Some(hf(&"ab".repeat(20))),
        )
        .await;
    assert_eq!(
        (s, v1["state"].as_str(), v1["seq"].as_i64()),
        (201, Some("IMPORTING"), Some(1)),
        "{v1}"
    );
    let bmv = v1["id"].as_str().unwrap().to_owned();
    let (s, again) = env
        .call(
            Method::POST,
            &versions,
            &env.owner,
            Some(hf(&"ab".repeat(20))),
        )
        .await;
    assert_eq!(
        (s, &again["id"]),
        (200, &v1["id"]),
        "the same request is the same version"
    );
    let (_, _, import, _) = env.bench_row(&bmv).await;
    let (task, inputs) = env.builtin(import).await;
    assert_eq!(task, "benchmark_import");
    assert_eq!(
        (
            inputs["mode"].as_str(),
            inputs["against"]["against_0"].as_str()
        ),
        (Some("import"), Some(train.to_string().as_str())),
        "{inputs}"
    );
    let steps = BenchmarkSteps::new(env.core.db.db().clone());
    assert!(
        steps.prepare(&env.job(import).await).await.is_err(),
        "outputs not saved yet: retried"
    );

    // The import passed: CHECKING with the contamination found and the dry run started.
    env.outputs(import, &import_outputs(Some(2))).await;
    assert_eq!(env.settle(&steps, import).await, Verification::Verified);
    let (s, got) = env
        .call(
            Method::GET,
            &format!("/api/v1/benchmark-versions/{bmv}"),
            &env.owner,
            None,
        )
        .await;
    assert_eq!((s, got["state"].as_str()), (200, Some("CHECKING")), "{got}");
    assert_eq!(
        (got["has_script"].as_bool(), got["row_count"].as_i64()),
        (Some(true), Some(3))
    );
    assert_eq!(
        got["preview"].as_array().unwrap().len(),
        10,
        "ten preview rows"
    );
    assert_eq!(
        got["contamination"][0]["training_dataset_version_id"],
        json!(train.to_string())
    );
    assert_eq!(got["contamination"][0]["overlapping_rows"], 2);
    assert_eq!(got["resolved"]["scoring"]["metrics"][0]["name"], "script");
    let (_, _, _, check) = env.bench_row(&bmv).await;
    let check = check.unwrap();
    let (task, inputs) = env.builtin(check).await;
    assert_eq!(
        (
            task.as_str(),
            inputs["mode"].as_str(),
            inputs["dry_run_items"].as_u64()
        ),
        ("eval_score", Some("dry_run"), Some(5))
    );
    let kinds: Vec<&str> = inputs["metrics"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["kind"].as_str().unwrap())
        .collect();
    assert_eq!(kinds, ["script", "builtin"]);
    // A replayed import changes nothing (no second dry run).
    assert_eq!(env.settle(&steps, import).await, Verification::Verified);
    assert_eq!(env.bench_row(&bmv).await.3, Some(check));

    // A good dry run: READY, and then nothing about it changes, even by SQL.
    env.outputs(
        check,
        &[("score-report.json", scored_all().to_string().into_bytes())],
    )
    .await;
    assert_eq!(env.settle(&steps, check).await, Verification::Verified);
    let (s, got) = env
        .call(
            Method::GET,
            &format!("/api/v1/benchmark-versions/{bmv}"),
            &env.owner,
            None,
        )
        .await;
    assert_eq!((s, got["state"].as_str()), (200, Some("READY")), "{got}");
    assert_eq!(got["dry_run"]["metrics"][0]["scored"], 3);
    let id = mrl_server::modules::evals::ids::parse("bmv", &bmv).unwrap();
    for sql in [
        "UPDATE benchmark_versions SET state = 'INVALID' WHERE id = $1",
        "UPDATE benchmark_versions SET spec = '{}' WHERE id = $1",
        "DELETE FROM benchmark_versions WHERE id = $1",
    ] {
        assert!(
            sqlx::query(sql)
                .bind(id)
                .execute(env.core.db.pool())
                .await
                .is_err(),
            "{sql}"
        );
    }

    // A script without a jail can't score: INVALID with MRL-CAP-320.
    let refused = env
        .benchmark(
            &bm_id,
            &"cd".repeat(20),
            json!({"passed": false, "code": "MRL-CAP-320",
            "message": "Scoring scripts run only in the Linux sandbox.", "metrics": []}),
        )
        .await;
    let (state, reason, _, _) = env.bench_row(&refused).await;
    assert_eq!(
        (
            state.as_str(),
            reason.unwrap()["code"].as_str().map(str::to_owned)
        ),
        ("INVALID", Some("MRL-CAP-320".to_owned()))
    );

    // A hostile script is stopped by the sandbox, which fails the dry-run job: INVALID.
    let (s, v) = env
        .call(
            Method::POST,
            &versions,
            &env.owner,
            Some(hf(&"ef".repeat(20))),
        )
        .await;
    assert_eq!(s, 201, "{v}");
    let hostile = v["id"].as_str().unwrap().to_owned();
    let (_, _, import, _) = env.bench_row(&hostile).await;
    env.outputs(import, &import_outputs(None)).await;
    env.settle(&steps, import).await;
    let check = env.bench_row(&hostile).await.3.unwrap();
    env.core
        .db
        .seed(&format!(
            "UPDATE jobs SET state = 'FAILED', state_reason = '{{\"message\": \"The sandbox stopped the job (signal 31).\"}}'
              WHERE id = '{check}';"
        ))
        .await;
    deliver(&env, &BenchmarkEnded, check, "job.failed").await;
    deliver(&env, &BenchmarkEnded, check, "job.failed").await;
    let (state, reason, _, _) = env.bench_row(&hostile).await;
    let reason = reason.unwrap();
    assert_eq!(
        (state.as_str(), reason["code"].as_str()),
        ("INVALID", Some("MRL-DATA-322")),
        "{reason}"
    );
    assert!(reason["message"].as_str().unwrap().contains("sandbox"));

    // Rows that can't be used: INVALID with the import's code and problems.
    let (_, v) = env
        .call(
            Method::POST,
            &versions,
            &env.owner,
            Some(hf(&"01".repeat(20))),
        )
        .await;
    let broken = v["id"].as_str().unwrap().to_owned();
    let (_, _, import, _) = env.bench_row(&broken).await;
    let report = json!({"passed": false, "code": "MRL-DATA-272", "message": "Row 2 has no `q`.",
                        "problems": [{"row": 2, "message": "no q"}]});
    env.outputs(
        import,
        &[("benchmark-report.json", report.to_string().into_bytes())],
    )
    .await;
    env.settle(&steps, import).await;
    let (state, reason, _, check) = env.bench_row(&broken).await;
    assert_eq!(
        (
            state.as_str(),
            reason.as_ref().and_then(|r| r["code"].as_str())
        ),
        ("INVALID", Some("MRL-DATA-272"))
    );
    assert_eq!(
        (reason.unwrap()["problems"][0]["row"].as_i64(), check),
        (Some(2), None)
    );

    // A suite can't use a version that isn't READY.
    let task = |bmv: &str| {
        json!({"tasks": [{"id": "bench", "provider": "custom", "benchmark_version_id": bmv,
        "metrics": [{"name": "script"}, {"name": "exact_match"}], "primary_metric": "script"}]})
    };
    let (s, v) = env
        .call(
            Method::POST,
            &format!("/api/v1/projects/{}/eval-suites", env.prj),
            &env.owner,
            Some(json!({"name": "broken", "spec": task(&broken)})),
        )
        .await;
    assert_eq!(s, 422, "{v}");
    assert!(v.to_string().contains("MRL-STATE-322"), "{v}");
    let (s, list) = env.call(Method::GET, &bench_url, &env.owner, None).await;
    assert_eq!(
        (s, list["items"][0]["versions"].as_array().map(Vec::len)),
        (200, Some(4)),
        "{list}"
    );

    // A mapping preview: a job whose report the GET answers once it completed.
    let (s, p) = env
        .call(
            Method::POST,
            &format!("/api/v1/projects/{}/benchmark-previews", env.prj),
            &env.owner,
            Some(json!({"source": hf(&"ab".repeat(20))["source"]})),
        )
        .await;
    assert_eq!(s, 202, "{p}");
    let job = mrl_domain::ids::JobId::from_str(p["id"].as_str().unwrap())
        .unwrap()
        .as_uuid();
    let preview_url = format!("/api/v1/benchmark-previews/{}", p["id"].as_str().unwrap());
    let (_, got) = env.call(Method::GET, &preview_url, &env.owner, None).await;
    assert_eq!(
        (got["state"].as_str(), &got["report"]),
        (Some("QUEUED"), &Value::Null),
        "{got}"
    );
    let report = json!({"passed": true, "columns": ["q", "a"], "rows": [{"q": "1+1?", "a": "2"}],
                        "suggested": {"input": "q", "reference": "a"}});
    env.outputs(
        job,
        &[("benchmark-report.json", report.to_string().into_bytes())],
    )
    .await;
    assert_eq!(env.settle(&steps, job).await, Verification::Verified);
    env.core
        .db
        .seed(&format!(
            "UPDATE jobs SET state = 'COMPLETED' WHERE id = '{job}';"
        ))
        .await;
    let (_, got) = env.call(Method::GET, &preview_url, &env.owner, None).await;
    assert_eq!(got["report"]["suggested"]["input"], "q", "{got}");

    // Another org's owner meets 404 everywhere.
    let (other, other_prj) = (OrgId::new(), ProjectId::new());
    seed_org(&env.core, other, other_prj).await;
    let stranger = person(&env, "stranger", other, Role::Owner).await;
    for path in [
        format!("/api/v1/benchmarks/{bm_id}"),
        format!("/api/v1/benchmark-versions/{bmv}"),
        preview_url.clone(),
        bench_url.clone(),
    ] {
        assert_eq!(
            env.call(Method::GET, &path, &stranger, None).await.0,
            404,
            "{path}"
        );
    }
    let (s, _) = env
        .call(
            Method::POST,
            &versions,
            &stranger,
            Some(hf(&"99".repeat(20))),
        )
        .await;
    assert_eq!(s, 404);
}

fn bench_lines(scores: &[f64]) -> String {
    scores
        .iter()
        .enumerate()
        .map(|(i, em)| {
            json!({"task": "bench", "sample_id": format!("s{i}"), "position": i, "input": format!("{i}+{i}?"),
                   "reference": "x", "prediction": "y", "scores": {"exact_match": em}})
            .to_string()
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p32_script_scores_are_added_after_the_run_and_contamination_warns() {
    let env = env().await;
    let train = env.training_set().await;
    let (_, trained) = env.trained_model(train).await;
    let (_, bm) = env
        .call(
            Method::POST,
            &format!("/api/v1/projects/{}/benchmarks", env.prj),
            &env.owner,
            Some(json!({"name": "arith"})),
        )
        .await;
    let bm_id = bm["id"].as_str().unwrap();
    // The import found 2 of 3 items in the training set the model was trained on.
    let (_, v) = env
        .call(
            Method::POST,
            &format!("/api/v1/benchmarks/{bm_id}/versions"),
            &env.owner,
            Some(hf(&"ab".repeat(20))),
        )
        .await;
    let bmv = v["id"].as_str().unwrap().to_owned();
    let steps = BenchmarkSteps::new(env.core.db.db().clone());
    let (_, _, import, _) = env.bench_row(&bmv).await;
    env.outputs(import, &import_outputs(Some(2))).await;
    env.settle(&steps, import).await;
    let check = env.bench_row(&bmv).await.3.unwrap();
    env.outputs(
        check,
        &[("score-report.json", scored_all().to_string().into_bytes())],
    )
    .await;
    env.settle(&steps, check).await;
    assert_eq!(env.bench_row(&bmv).await.0, "READY");

    let spec = json!({"tasks": [{"id": "bench", "provider": "custom", "benchmark_version_id": bmv,
        "metrics": [{"name": "script", "params": {"higher_is_better": true}}, {"name": "exact_match"}],
        "primary_metric": "script"}], "min_paired": 2});
    let (s, suite) = env
        .call(
            Method::POST,
            &format!("/api/v1/projects/{}/eval-suites", env.prj),
            &env.owner,
            Some(json!({"name": "arith", "spec": spec})),
        )
        .await;
    assert_eq!(s, 201, "{suite}");
    let evsv = suite["versions"][0]["id"].as_str().unwrap().to_owned();
    let (s, a) = env.start_for(&evsv, trained, "bench-a").await;
    assert_eq!(s, 201, "{a}");
    let warned = a["warnings"].as_array().unwrap().iter().any(|w| {
        w["code"] == "contaminated_eval"
            && w["benchmark_version_id"] == json!(bmv)
            && w["training_dataset_version_id"] == json!(train.to_string())
    });
    assert!(warned, "contamination is flagged: {}", a["warnings"]);
    // The engine stages the benchmark's folder and scores only the built-in metric.
    let run = RunId::from_str(a["run_id"].as_str().unwrap()).unwrap();
    let resolved: Value = sqlx::query_scalar("SELECT resolved FROM run_configs WHERE run_id = $1")
        .bind(run.as_uuid())
        .fetch_one(env.core.db.pool())
        .await
        .unwrap();
    let t = &resolved["engine"]["suite"]["tasks"][0];
    assert_eq!(t["input"], "benchmark_0");
    let names: Vec<&str> = t["metrics"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, ["exact_match"]);

    // The run's results: SCORING, with the scoring job started.
    let id = env.finishing(a["id"].as_str().unwrap()).await;
    env.final_checkpoint(id, &bench_lines(&[1.0, 0.0, 1.0]))
        .await;
    assert_eq!(env.verify(id).await, Verification::Verified);
    let (state, job): (String, Option<Uuid>) =
        sqlx::query_as("SELECT state, scoring_job_id FROM evaluations WHERE id = $1")
            .bind(id)
            .fetch_one(env.core.db.pool())
            .await
            .unwrap();
    assert_eq!(state, "SCORING");
    let job = job.unwrap();
    let (task, inputs) = env.builtin(job).await;
    assert_eq!(
        (task.as_str(), inputs["mode"].as_str()),
        ("eval_score", Some("evaluation"))
    );
    assert_eq!(inputs["metrics"][0]["kind"], "script");
    assert_eq!(
        env.verify(id).await,
        Verification::Verified,
        "a replay starts nothing new"
    );
    let scorer = EvalScored::new(env.core.db.db().clone());
    assert!(
        scorer.prepare(&env.job(job).await).await.is_err(),
        "outputs not saved yet"
    );

    // Scores for two items; the script failed on the third.
    let scores = [
        json!({"task": "bench", "sample_id": "s0", "metric": "script", "value": 1.0, "status": "OK"}),
        json!({"task": "bench", "sample_id": "s1", "metric": "script", "value": 0.0, "status": "OK"}),
        json!({"task": "bench", "sample_id": "s2", "metric": "script", "value": null, "status": "ERROR"}),
    ]
    .iter()
    .map(Value::to_string)
    .collect::<Vec<_>>()
    .join("\n");
    env.outputs(
        job,
        &[
            (
                "score-report.json",
                json!({"passed": true}).to_string().into_bytes(),
            ),
            ("scores.jsonl", scores.into_bytes()),
        ],
    )
    .await;
    assert_eq!(env.settle(&scorer, job).await, Verification::Verified);
    assert_eq!(
        env.settle(&scorer, job).await,
        Verification::Verified,
        "a replay changes nothing"
    );
    let (_, got) = env
        .call(
            Method::GET,
            &format!("/api/v1/evaluations/{}", a["id"].as_str().unwrap()),
            &env.owner,
            None,
        )
        .await;
    assert_eq!(got["state"], "READY", "{got}");
    let script = got["results"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["metric"] == "script")
        .unwrap();
    assert_eq!(
        (
            script["value"].as_f64(),
            script["n"].as_i64(),
            script["primary"].as_bool()
        ),
        (Some(0.5), Some(2), Some(true)),
        "{script}"
    );
    let results = got["results"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| r["metric"] == "script")
        .count();
    assert_eq!(results, 1, "a replay adds no second aggregate");
    assert!(
        got["warnings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|w| w["code"] == "scoring_failures"),
        "{got}"
    );
    let (_, page) = env
        .call(
            Method::GET,
            &format!("/api/v1/evaluations/{}/samples", a["id"].as_str().unwrap()),
            &env.owner,
            None,
        )
        .await;
    assert_eq!(
        page["items"][0]["scores"],
        json!({"exact_match": 1.0, "script": 1.0}),
        "{page}"
    );

    // A scoring job that couldn't run fails the evaluation with its code.
    let (_, b) = env.start_for(&evsv, trained, "bench-b").await;
    let idb = env.finishing(b["id"].as_str().unwrap()).await;
    env.final_checkpoint(idb, &bench_lines(&[1.0, 1.0])).await;
    env.verify(idb).await;
    let jobb: Uuid = sqlx::query_scalar("SELECT scoring_job_id FROM evaluations WHERE id = $1")
        .bind(idb)
        .fetch_one(env.core.db.pool())
        .await
        .unwrap();
    env.outputs(
        jobb,
        &[(
            "score-report.json",
            json!({"passed": false, "code": "MRL-CAP-320", "message": "No jail here."})
                .to_string()
                .into_bytes(),
        )],
    )
    .await;
    env.settle(&scorer, jobb).await;
    let (state, reason): (String, Value) =
        sqlx::query_as("SELECT state, state_reason FROM evaluations WHERE id = $1")
            .bind(idb)
            .fetch_one(env.core.db.pool())
            .await
            .unwrap();
    assert_eq!(
        (state.as_str(), reason["code"].as_str()),
        ("FAILED", Some("MRL-CAP-320"))
    );
    // A scoring job that ended without results fails it too.
    let (_, c) = env.start_for(&evsv, trained, "bench-c").await;
    let idc = env.finishing(c["id"].as_str().unwrap()).await;
    env.final_checkpoint(idc, &bench_lines(&[1.0])).await;
    env.verify(idc).await;
    let jobc: Uuid = sqlx::query_scalar("SELECT scoring_job_id FROM evaluations WHERE id = $1")
        .bind(idc)
        .fetch_one(env.core.db.pool())
        .await
        .unwrap();
    env.core
        .db
        .seed(&format!(
            "UPDATE jobs SET state = 'FAILED' WHERE id = '{jobc}';"
        ))
        .await;
    deliver(
        &env,
        &mrl_server::modules::evals::verifier::EvalEnded,
        jobc,
        "job.failed",
    )
    .await;
    let state: String = sqlx::query_scalar("SELECT state FROM evaluations WHERE id = $1")
        .bind(idc)
        .fetch_one(env.core.db.pool())
        .await
        .unwrap();
    assert_eq!(state, "FAILED");
}

fn policy(evs: &str, metric: &str, min: f64) -> Value {
    json!({"gates": [{"suite_id": evs, "task": "repeat", "metric": metric, "min_value": min}]})
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p37_promotion_checks_a_merged_base_on_request_and_approval() {
    let env = env().await;
    let (_, base) = env.trained_model(env.training_set().await).await;
    let adapter = ModelVersionId::new();
    let merged = ModelVersionId::new();
    env.core.db.seed(&format!(
        "INSERT INTO model_versions (id,org_id,project_id,model_id,seq,kind,source_kind,
           source_ref,base_model_version_id,state,weights_sha256,created_by)
         SELECT '{a}',org_id,project_id,model_id,2,'adapter','upload','{{}}',id,'READY',weights_sha256,'seed'
         FROM model_versions WHERE id='{b}';
         INSERT INTO model_versions (id,org_id,project_id,model_id,seq,kind,source_kind,
           source_ref,base_model_version_id,state,weights_sha256,created_by)
         SELECT '{m}',org_id,project_id,model_id,3,'full_weights','merge',
           jsonb_build_object('adapter','{adapter}'),id,'READY',weights_sha256,'seed'
         FROM model_versions WHERE id='{b}';",
        a=adapter.as_uuid(), b=base.as_uuid(), m=merged.as_uuid(),
    )).await;
    let suite = env.suite("gate", false).await;
    let (status, body) = env
        .call(
            Method::PUT,
            &format!("/api/v1/projects/{}/promotion-policy", env.prj),
            &env.owner,
            Some(policy(suite["id"].as_str().unwrap(), "exact_match", 0.5)),
        )
        .await;
    assert_eq!(status, 200, "{body}");
    env.ready_eval(
        suite["versions"][0]["id"].as_str().unwrap(),
        merged,
        "merge-gate",
        &lines(&[(2.0, 1.0), (1.0, 1.0), (3.0, 1.0)]),
    )
    .await;
    let set_status = |status: &'static str| {
        sqlx::query("UPDATE checkpoints SET safety_status=$1 WHERE layout='hf-trainer-v1'")
            .bind(status)
            .execute(env.core.db.pool())
    };
    let url = format!("/api/v1/model-versions/{merged}:request-promotion");
    set_status("SUSPECT").await.unwrap();
    let (s, blocked) = env
        .call(Method::POST, &url, &env.owner, Some(json!({})))
        .await;
    assert_eq!(
        (s, blocked["code"].as_str()),
        (409, Some("MRL-MODEL-377")),
        "{blocked}"
    );
    set_status("CLEAN").await.unwrap();
    let (s, req) = env
        .call(Method::POST, &url, &env.owner, Some(json!({})))
        .await;
    assert_eq!(
        (s, req["state"].as_str()),
        (201, Some("REQUESTED")),
        "{req}"
    );
    let approver = person(&env, "approver", env.org, Role::Maintainer).await;
    let approve = format!("/api/v1/promotions/{}:approve", req["id"].as_str().unwrap());
    set_status("SUSPECT").await.unwrap();
    let (s, blocked) = env
        .call(Method::POST, &approve, &approver, Some(json!({})))
        .await;
    assert_eq!(
        (s, blocked["code"].as_str()),
        (409, Some("MRL-MODEL-377")),
        "{blocked}"
    );
    assert_eq!(env.core.db.count("promotion_approvals").await, 0);
    set_status("CLEAN").await.unwrap();
    let (s, approved) = env
        .call(Method::POST, &approve, &approver, Some(json!({})))
        .await;
    assert_eq!(
        (s, approved["state"].as_str()),
        (200, Some("APPROVED")),
        "{approved}"
    );
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p32_promotion_needs_its_gates_an_independent_evaluator_and_someone_else() {
    let env = env().await;
    let suite = env.suite("gate", false).await;
    let evs = suite["id"].as_str().unwrap().to_owned();
    let evsv = suite["versions"][0]["id"].as_str().unwrap().to_owned();
    let requester = person(&env, "requester", env.org, Role::Maintainer).await;
    let approver = person(&env, "approver", env.org, Role::Maintainer).await;
    let researcher = person(&env, "researcher", env.org, Role::Researcher).await;
    let policy_url = format!("/api/v1/projects/{}/promotion-policy", env.prj);
    let request_url = |mv: ModelVersionId| format!("/api/v1/model-versions/{mv}:request-promotion");

    // No policy yet: nothing can be requested.
    let (s, v) = env
        .call(
            Method::POST,
            &request_url(env.model),
            &requester,
            Some(json!({})),
        )
        .await;
    assert_eq!((s, v["code"].as_str()), (409, Some("MRL-STATE-324")), "{v}");
    // Only approvers set the policy; it is checked against the suite.
    let (s, _) = env
        .call(
            Method::PUT,
            &policy_url,
            &researcher,
            Some(policy(&evs, "exact_match", 0.5)),
        )
        .await;
    assert_eq!(s, 403);
    let (s, v) = env
        .call(
            Method::PUT,
            &policy_url,
            &env.owner,
            Some(policy(&evs, "acc", 0.5)),
        )
        .await;
    assert_eq!(
        (
            s,
            v["errors"][0]["path"].as_str(),
            v["errors"][0]["code"].as_str()
        ),
        (422, Some("/gates/0/metric"), Some("MRL-VAL-323")),
        "{v}"
    );
    let (s, v) = env
        .call(
            Method::PUT,
            &policy_url,
            &env.owner,
            Some(policy(&evs, "exact_match", 0.5)),
        )
        .await;
    assert_eq!(s, 200, "{v}");

    // Without a finished evaluation the request is BLOCKED and the version stays put.
    let (s, blocked) = env
        .call(
            Method::POST,
            &request_url(env.model),
            &requester,
            Some(json!({"note": "Ship it."})),
        )
        .await;
    assert_eq!(
        (s, blocked["state"].as_str()),
        (201, Some("BLOCKED")),
        "{blocked}"
    );
    assert!(blocked["gates"][0]["reason"]
        .as_str()
        .unwrap()
        .contains("no finished evaluation"));
    let stage = |mv: ModelVersionId| {
        let pool = env.core.db.pool().clone();
        async move {
            sqlx::query_scalar::<_, String>("SELECT stage FROM model_versions WHERE id = $1")
                .bind(mv.as_uuid())
                .fetch_one(&pool)
                .await
                .unwrap()
        }
    };
    assert_eq!(stage(env.model).await, "EXPERIMENTAL");

    // A READY evaluation above the threshold: REQUESTED, and the version is a CANDIDATE.
    env.ready_eval(
        &evsv,
        env.model,
        "gate-a",
        &lines(&[(2.0, 1.0), (1.0, 0.0), (3.0, 1.0)]),
    )
    .await;
    let (s, req) = env
        .call(
            Method::POST,
            &request_url(env.model),
            &requester,
            Some(json!({})),
        )
        .await;
    assert_eq!(
        (s, req["state"].as_str()),
        (201, Some("REQUESTED")),
        "{req}"
    );
    assert_eq!(
        (
            req["gates"][0]["passed"].as_bool(),
            req["gates"][0]["independent"].as_bool()
        ),
        (Some(true), Some(true))
    );
    assert!((req["gates"][0]["value"].as_f64().unwrap() - 2.0 / 3.0).abs() < 1e-9);
    assert_eq!(stage(env.model).await, "CANDIDATE");
    let prm = req["id"].as_str().unwrap().to_owned();
    let (s, same) = env
        .call(
            Method::POST,
            &request_url(env.model),
            &approver,
            Some(json!({})),
        )
        .await;
    assert_eq!(
        (s, &same["id"]),
        (200, &req["id"]),
        "one open request per version"
    );

    // In Team mode the requester can't approve their own request; researchers can't approve.
    let approve = format!("/api/v1/promotions/{prm}:approve");
    let (s, v) = env
        .call(Method::POST, &approve, &requester, Some(json!({})))
        .await;
    assert_eq!((s, v["code"].as_str()), (403, Some("MRL-PERM-321")), "{v}");
    let (s, v) = env
        .call(Method::POST, &approve, &researcher, Some(json!({})))
        .await;
    assert_eq!((s, v["code"].as_str()), (403, Some("MRL-PERM-001")), "{v}");
    let (s, done) = env
        .call(
            Method::POST,
            &approve,
            &approver,
            Some(json!({"comment": "Looks good."})),
        )
        .await;
    assert_eq!(
        (s, done["state"].as_str()),
        (200, Some("APPROVED")),
        "{done}"
    );
    assert_eq!(done["approvals"][0]["comment"], "Looks good.");
    assert_eq!(stage(env.model).await, "APPROVED");
    let (s, v) = env
        .call(Method::POST, &approve, &approver, Some(json!({})))
        .await;
    assert_eq!(
        (s, v["code"].as_str()),
        (409, Some("MRL-STATE-324")),
        "decided once"
    );
    let reuse: i64 = sqlx::query_scalar("SELECT reuse_count FROM eval_suites WHERE id = $1")
        .bind(mrl_server::modules::evals::ids::parse("evs", &evs).unwrap())
        .fetch_one(env.core.db.pool())
        .await
        .unwrap();
    assert_eq!(reuse, 1, "the decision counts one reuse of the suite");
    let audited: Vec<String> = sqlx::query_scalar(
        "SELECT action FROM audit_events WHERE action LIKE 'promotions.%' AND outcome = 'success' ORDER BY at",
    )
    .fetch_all(env.core.db.pool())
    .await
    .unwrap();
    assert_eq!(
        audited,
        [
            "promotions.policy_update",
            "promotions.request",
            "promotions.request",
            "promotions.approve"
        ]
    );

    // Approving re-checks the gates: a newer evaluation below the threshold blocks it.
    let train = env.training_set().await;
    let (rv, trained) = env.trained_model(train).await;
    env.ready_eval(
        &evsv,
        trained,
        "gate-b",
        &lines(&[(2.0, 1.0), (1.0, 1.0), (3.0, 1.0)]),
    )
    .await;
    let set_status = |status: &'static str| {
        sqlx::query("UPDATE checkpoints SET safety_status=$1 WHERE layout='hf-trainer-v1'")
            .bind(status)
            .execute(env.core.db.pool())
    };
    set_status("SUSPECT").await.unwrap();
    let (s, blocked) = env
        .call(
            Method::POST,
            &request_url(trained),
            &requester,
            Some(json!({})),
        )
        .await;
    assert_eq!(
        (s, blocked["code"].as_str()),
        (409, Some("MRL-MODEL-377")),
        "{blocked}"
    );
    assert_eq!(stage(trained).await, "EXPERIMENTAL");
    set_status("CLEAN").await.unwrap();
    let (s, req) = env
        .call(
            Method::POST,
            &request_url(trained),
            &requester,
            Some(json!({})),
        )
        .await;
    assert_eq!(
        (s, req["state"].as_str()),
        (201, Some("REQUESTED")),
        "{req}"
    );
    set_status("SUSPECT").await.unwrap();
    let (s, blocked) = env
        .call(
            Method::POST,
            &format!("/api/v1/promotions/{}:approve", req["id"].as_str().unwrap()),
            &approver,
            Some(json!({})),
        )
        .await;
    assert_eq!(
        (s, blocked["code"].as_str()),
        (409, Some("MRL-MODEL-377")),
        "{blocked}"
    );
    assert_eq!(stage(trained).await, "CANDIDATE");
    set_status("CLEAN").await.unwrap();
    env.ready_eval(
        &evsv,
        trained,
        "gate-c",
        &lines(&[(2.0, 0.0), (1.0, 0.0), (3.0, 0.0)]),
    )
    .await;
    let approve = format!("/api/v1/promotions/{}:approve", req["id"].as_str().unwrap());
    let (s, v) = env
        .call(Method::POST, &approve, &approver, Some(json!({})))
        .await;
    assert_eq!((s, v["code"].as_str()), (409, Some("MRL-STATE-323")), "{v}");
    let (_, got) = env
        .call(
            Method::GET,
            &format!("/api/v1/promotions/{}", req["id"].as_str().unwrap()),
            &approver,
            None,
        )
        .await;
    assert_eq!(
        (got["state"].as_str(), got["gates"][0]["passed"].as_bool()),
        (Some("BLOCKED"), Some(false)),
        "{got}"
    );

    // A gate that scores with the reward the model was trained on isn't independent: with
    // only such gates nothing is promoted.
    let reward_spec = json!({"tasks": [{"id": "repeat", "provider": "custom", "dataset_version_id": env.data,
        "metrics": [{"name": "reward", "params": {"reward_version_id": rv}}]}], "min_paired": 2});
    let (s, rs) = env
        .call(
            Method::POST,
            &format!("/api/v1/projects/{}/eval-suites", env.prj),
            &env.owner,
            Some(json!({"name": "reward-gate", "spec": reward_spec})),
        )
        .await;
    assert_eq!(s, 201, "{rs}");
    let (revs, rsv) = (
        rs["id"].as_str().unwrap().to_owned(),
        rs["versions"][0]["id"].as_str().unwrap().to_owned(),
    );
    let (_, e) = env.start_for(&rsv, trained, "reward-a").await;
    let id = env.finishing(e["id"].as_str().unwrap()).await;
    let samples = (0..3)
        .map(|i| {
            json!({"task": "repeat", "sample_id": format!("s{i}"), "position": i, "input": "q",
                        "reference": "x", "prediction": "y", "scores": {}})
            .to_string()
        })
        .collect::<Vec<_>>()
        .join("\n");
    env.final_checkpoint(id, &samples).await;
    env.verify(id).await;
    let job: Uuid = sqlx::query_scalar("SELECT scoring_job_id FROM evaluations WHERE id = $1")
        .bind(id)
        .fetch_one(env.core.db.pool())
        .await
        .unwrap();
    let rewards = (0..3)
        .map(|i| json!({"task": "repeat", "sample_id": format!("s{i}"), "metric": "reward", "value": 0.9, "status": "OK"}).to_string())
        .collect::<Vec<_>>()
        .join("\n");
    env.outputs(
        job,
        &[
            (
                "score-report.json",
                json!({"passed": true}).to_string().into_bytes(),
            ),
            ("scores.jsonl", rewards.into_bytes()),
        ],
    )
    .await;
    env.settle(&EvalScored::new(env.core.db.db().clone()), job)
        .await;
    let only_reward = json!({"gates": [{"suite_id": revs, "task": "repeat", "metric": "reward", "min_value": 0.5}]});
    let (s, _) = env
        .call(Method::PUT, &policy_url, &env.owner, Some(only_reward))
        .await;
    assert_eq!(s, 200);
    let (s, v) = env
        .call(
            Method::POST,
            &request_url(trained),
            &requester,
            Some(json!({})),
        )
        .await;
    assert_eq!((s, v["state"].as_str()), (201, Some("BLOCKED")), "{v}");
    assert_eq!(
        (
            v["gates"][0]["passed"].as_bool(),
            v["gates"][0]["independent"].as_bool()
        ),
        (Some(true), Some(false)),
        "{v}"
    );
    assert!(v["reason"].as_str().unwrap().contains("trained on"), "{v}");

    // Another org sees none of it.
    let (other, other_prj) = (OrgId::new(), ProjectId::new());
    seed_org(&env.core, other, other_prj).await;
    let stranger = person(&env, "stranger", other, Role::Owner).await;
    for path in [
        policy_url.clone(),
        format!("/api/v1/projects/{}/promotions", env.prj),
        format!("/api/v1/promotions/{prm}"),
    ] {
        assert_eq!(
            env.call(Method::GET, &path, &stranger, None).await.0,
            404,
            "{path}"
        );
    }
    for path in [
        format!("/api/v1/promotions/{prm}:reject"),
        request_url(env.model),
    ] {
        assert_eq!(
            env.call(Method::POST, &path, &stranger, Some(json!({})))
                .await
                .0,
            404,
            "{path}"
        );
    }
    let (s, list) = env
        .call(
            Method::GET,
            &format!("/api/v1/projects/{}/promotions", env.prj),
            &env.owner,
            None,
        )
        .await;
    assert_eq!(
        (s, list["items"].as_array().map(Vec::len)),
        (200, Some(4)),
        "{list}"
    );
}

// ---- M3: run filter, mirroring ----

/// Calls a fake server saw: `METHOD path` and the JSON body.
type Calls = Arc<std::sync::Mutex<Vec<(String, Value)>>>;

/// A fake MLflow tracking server: records every call (`METHOD path` and body) and answers
/// like MLflow (no experiment at first, then the one made; a run found again by its tag).
async fn fake_mlflow(token: Option<&'static str>) -> (String, Calls) {
    use axum::extract::{OriginalUri, State};
    let calls: Calls = Arc::default();
    async fn answer(
        State((calls, token)): State<(Calls, Option<&'static str>)>,
        method: Method,
        OriginalUri(uri): OriginalUri,
        headers: axum::http::HeaderMap,
        body: axum::body::Bytes,
    ) -> axum::response::Response {
        use axum::response::IntoResponse;
        if token.is_some_and(|token| {
            headers.get("authorization").and_then(|v| v.to_str().ok()) != Some(token)
        }) {
            return axum::http::StatusCode::UNAUTHORIZED.into_response();
        }
        let body: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
        let path = uri.path().trim_start_matches("/api/2.0/mlflow/").to_owned();
        let mut seen = calls.lock().unwrap();
        let made_experiment = seen.iter().any(|(c, _)| c == "POST experiments/create");
        let made_run = seen.iter().any(|(c, _)| c == "POST runs/create");
        seen.push((format!("{method} {path}"), body));
        match path.as_str() {
            "experiments/get-by-name" if !made_experiment => (
                axum::http::StatusCode::NOT_FOUND,
                axum::Json(json!({"error_code": "RESOURCE_DOES_NOT_EXIST", "message": "no"})),
            )
                .into_response(),
            "experiments/get-by-name" => {
                axum::Json(json!({"experiment": {"experiment_id": "7"}})).into_response()
            }
            "experiments/create" => axum::Json(json!({"experiment_id": "7"})).into_response(),
            "runs/search" if made_run => {
                axum::Json(json!({"runs": [{"info": {"run_id": "r1"}}]})).into_response()
            }
            "runs/search" => axum::Json(json!({})).into_response(),
            "runs/create" => axum::Json(json!({"run": {"info": {"run_id": "r1"}}})).into_response(),
            _ => axum::Json(json!({})).into_response(),
        }
    }
    let app = axum::Router::new()
        .fallback(answer)
        .with_state((calls.clone(), token));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (format!("http://{addr}"), calls)
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p32_mirror_uses_the_secret_store_at_startup_without_a_lab_request() {
    use crate::agent::gateway::{fast_config, server_config};
    use crate::server::TestServer;
    use mrl_domain::ids::SecretId;
    use mrl_server::modules::mirror::{Kind, MirrorModule, Target, SECRET_USE};
    use mrl_server::seams::Secret;
    use std::time::Duration;

    let env = env().await;
    let suite = env.suite("mirror-startup", false).await;
    let version = suite["versions"][0]["id"].as_str().unwrap();
    let (_, evaluation) = env
        .ready_eval(
            version,
            env.model,
            "startup",
            &lines(&[(2.0, 1.0), (1.0, 0.0), (3.0, 1.0)]),
        )
        .await;
    let (url, _) = fake_mlflow(Some("Bearer mirror-test-token")).await;
    let secret = SecretId::new();
    sqlx::query(
        "INSERT INTO secrets_metadata (id, org_id, name, backend, ref, kind, allowed_uses, created_by)
         VALUES ($1, $2, 'mlflow', 'secret_store', 'mirror-startup', 'generic', $3, 'test')",
    )
    .bind(secret.as_uuid())
    .bind(env.org.to_string())
    .bind([SECRET_USE])
    .execute(env.core.db.pool())
    .await
    .unwrap();

    let seams = crate::seams::build(crate::seams::team(&[]), Mode::Team);
    seams
        .secrets
        .as_ref()
        .unwrap()
        .set("mirror-startup", Secret::new("mirror-test-token"))
        .await
        .unwrap();
    let mut config = server_config(fast_config(), Mode::Team, 0);
    config.mirror.enabled = true;
    config.mirror.targets = vec![Target {
        name: "mirror-startup".into(),
        kind: Kind::Mlflow,
        url,
        org_id: env.org.to_string(),
        secret_id: Some(secret.to_string()),
        project: None,
        entity: None,
        allow_private_network: true,
    }];
    let db = env.core.db.db();
    let module = MirrorModule::new(db.clone(), &config);
    let server = TestServer::start(config, seams, vec![Box::new(module)])
        .await
        .unwrap();
    let result = tokio::time::timeout(Duration::from_secs(15), async {
        loop {
            let delivery: Option<(String, Option<String>)> = sqlx::query_as(
                "SELECT state, remote_ref FROM mirror_deliveries
                 WHERE target = 'mirror-startup' AND evaluation_id = $1",
            )
            .bind(evaluation)
            .fetch_optional(db.pool())
            .await
            .unwrap();
            if let Some(delivery) = delivery {
                break delivery;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .expect("the startup mirror should attempt a delivery");
    assert_eq!(result, ("SENT".into(), Some("r1".into())));
    server.shutdown().await.unwrap();
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p32_ready_evaluations_are_mirrored_once_and_failures_retry_later() {
    use mrl_server::modules::mirror::{deliver::Sender, Kind, Target};
    let env = env().await;
    let suite = env.suite("mirrored", false).await;
    let evsv = suite["versions"][0]["id"].as_str().unwrap().to_owned();
    let (evr, id) = env
        .ready_eval(
            &evsv,
            env.model,
            "mirror-a",
            &lines(&[(2.0, 1.0), (1.0, 0.0), (3.0, 1.0)]),
        )
        .await;
    // The run filter finds the evaluation by its EVAL run.
    let run: Uuid = sqlx::query_scalar("SELECT run_id FROM evaluations WHERE id = $1")
        .bind(id)
        .fetch_one(env.core.db.pool())
        .await
        .unwrap();
    let (s, list) = env
        .call(
            Method::GET,
            &format!(
                "/api/v1/projects/{}/evaluations?run={}",
                env.prj,
                RunId::from_uuid(run)
            ),
            &env.owner,
            None,
        )
        .await;
    assert_eq!(
        (s, list["items"].as_array().map(Vec::len)),
        (200, Some(1)),
        "{list}"
    );
    let (s, none) = env
        .call(
            Method::GET,
            &format!(
                "/api/v1/projects/{}/evaluations?run={}",
                env.prj,
                RunId::new()
            ),
            &env.owner,
            None,
        )
        .await;
    assert_eq!((s, none["items"].as_array().map(Vec::len)), (200, Some(0)));

    let (url, calls) = fake_mlflow(None).await;
    let target = |name: &str, url: &str, private: bool| Target {
        name: name.into(),
        kind: Kind::Mlflow,
        url: url.into(),
        org_id: env.org.to_string(),
        secret_id: None,
        project: Some("lab".into()),
        entity: None,
        allow_private_network: private,
    };
    let sender = Sender::new(env.core.db.db().clone(), Mode::Team, None);
    let mlflow = target("team-mlflow", &url, true);
    assert_eq!(sender.pass(&mlflow).await.unwrap(), 1);
    let (state, remote): (String, Option<String>) = sqlx::query_as(
        "SELECT state, remote_ref FROM mirror_deliveries WHERE target = 'team-mlflow' AND evaluation_id = $1",
    )
    .bind(id)
    .fetch_one(env.core.db.pool())
    .await
    .unwrap();
    assert_eq!((state.as_str(), remote.as_deref()), ("SENT", Some("r1")));
    let seen = calls.lock().unwrap().clone();
    let names: Vec<&str> = seen.iter().map(|(c, _)| c.as_str()).collect();
    assert_eq!(
        names,
        [
            "GET experiments/get-by-name",
            "POST experiments/create",
            "POST runs/search",
            "POST runs/create",
            "POST runs/log-batch",
            "POST runs/log-batch",
            "POST runs/update"
        ]
    );
    assert_eq!(seen[1].1["name"], "lab/mirrored");
    assert_eq!(
        seen[3].1["tags"][0],
        json!({"key": "masterrl.evaluation_id", "value": evr})
    );
    let keys: Vec<&str> = seen[4].1["metrics"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["key"].as_str().unwrap())
        .collect();
    assert!(
        keys.contains(&"repeat.loss") && keys.contains(&"repeat.loss.ci_lo"),
        "{keys:?}"
    );
    // Sent once: a second pass sends nothing.
    assert_eq!(sender.pass(&mlflow).await.unwrap(), 0);
    assert_eq!(calls.lock().unwrap().len(), seen.len());

    // A private address without the target's say-so is never called; a server that is down
    // fails. Both are retried later, with the reason kept.
    let https = url.replace("http://", "https://");
    for (name, url, private, why) in [
        ("guarded", https.as_str(), false, "private or local address"),
        ("down", "http://127.0.0.1:9", true, "MLflow"),
    ] {
        let t = target(name, url, private);
        assert_eq!(sender.pass(&t).await.unwrap(), 0);
        let (state, attempts, error, due): (String, i32, Option<String>, bool) = sqlx::query_as(
            "SELECT state, attempts, last_error, next_at > now() FROM mirror_deliveries
              WHERE target = $1 AND evaluation_id = $2",
        )
        .bind(name)
        .bind(id)
        .fetch_one(env.core.db.pool())
        .await
        .unwrap();
        assert_eq!(
            (state.as_str(), attempts, due),
            ("FAILED", 1, true),
            "{name}"
        );
        assert!(
            error.as_deref().unwrap_or_default().contains(why),
            "{name}: {error:?}"
        );
        assert_eq!(sender.pass(&t).await.unwrap(), 0, "not due again yet");
    }
    assert_eq!(
        calls.lock().unwrap().len(),
        seen.len(),
        "the guarded target was never called"
    );
}
