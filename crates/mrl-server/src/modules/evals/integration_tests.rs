//! P32 evaluation tests against a real core and PostgreSQL (compiled by mrl-testkit as
//! `p32_evals`; run with `cargo test -p mrl-testkit --lib -- --ignored p32_`).
//!
//! The `lmeval` engine itself runs in python/adapters/mrl-adapter-lmeval/tests and
//! tests/e2e/evals; here its final checkpoint is placed in storage the way the commit
//! protocol leaves it, and the server's side is checked: suites, starting an evaluation
//! through the run submit, recording results with intervals, comparisons, sealed suites and
//! other orgs.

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
use mrl_server::modules::evals::verifier::EvalResults;
use mrl_server::modules::jobs::{CompletionVerifier, JobTransitions, Verification};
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
    let sb = MockSupabase::start().await;
    let config = crate::supabase::core::config(Mode::Team, &sb);
    let core = CoreServer::try_start(config, TestDb::new().await, Arc::default())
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
    async fn final_checkpoint(&self, evaluation: Uuid, samples: &str) {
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
