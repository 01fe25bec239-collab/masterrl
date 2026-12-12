//! P31 integration tests: `:branch` and `:resume` on a production-wired team core (every
//! registered resolver and validator) and a real PostgreSQL, plus the invariant checker.
//! Compiled by mrl-testkit under its P31 marker (`just test-integration`).
//!
//! No engine or machine is set up here, so every run these tests submit is REJECTED by the
//! registered validators: that shows the branch went through them. Runs that queue, train,
//! resume and continue their loss are the E2E-1 suite's (`tests/e2e/m1`).

use crate::pg::TestDb;
use crate::supabase::core::{config, Auth, CoreServer};
use crate::supabase::{MockSupabase, MockUser};
use axum::http::Method;
use mrl_domain::ids::{
    CheckpointId, DatasetVersionId, ModelVersionId, OrgId, ProjectId, RunId, UserId, WorkspaceId,
};
use mrl_domain::rbac::Role;
use mrl_server::config::Mode;
use mrl_server::modules::tenancy::{self, Scope};
use serde_json::{json, Value};
use std::str::FromStr;
use std::sync::Arc;
use uuid::Uuid;

struct World {
    core: CoreServer,
    sb: MockSupabase,
    org: OrgId,
    owner: Auth,
    /// The parent run, its job and its COMMITTED checkpoints at steps 10 and 20 (latest).
    run: String,
    job: Uuid,
    early: CheckpointId,
    latest: CheckpointId,
    /// A checkpoint of the run that is still being written.
    writing: CheckpointId,
    _objects: tempfile::TempDir,
}

async fn person(core: &CoreServer, sb: &MockSupabase, name: &str) -> (Auth, UserId) {
    let who = MockUser::new(&format!("{name}@example.com"), name);
    let jwt = sb.access_token(&who, 600);
    let me = core
        .call(
            Method::GET,
            "/api/v1/auth/me",
            &Auth::Bearer(jwt.clone()),
            None,
        )
        .await;
    assert_eq!(me.status, 200, "{}", me.text());
    let id: Uuid = sqlx::query_scalar("SELECT id FROM users WHERE supabase_user_id = $1")
        .bind(who.id)
        .fetch_one(core.db.pool())
        .await
        .unwrap();
    (Auth::Bearer(jwt), UserId::from_uuid(id))
}

async fn grant(core: &CoreServer, org: OrgId, user: UserId, role: Role) {
    let mut tx = core.db.db().begin().await.unwrap();
    tenancy::bind_role(&mut tx, org, user, role, Scope::Org)
        .await
        .unwrap();
    tx.commit().await.unwrap();
}

/// A team core with one org and project, an owner, and a run with three checkpoints.
async fn world() -> World {
    world_with_config(json!({"common":{"update":{"strategy":"full"}}, "engine": {"learning_rate": 0.001, "max_steps": 40}})).await
}

async fn world_with_config(run_config: Value) -> World {
    let sb = MockSupabase::start().await;
    let objects = tempfile::tempdir().unwrap();
    let mut settings = config(Mode::Team, &sb);
    let path = objects.path().display().to_string().replace('\\', "/");
    settings.object_store.url = Some(format!("file:///{}", path.trim_start_matches('/')));
    let core = CoreServer::try_start(settings, TestDb::new().await, Arc::default())
        .await
        .unwrap_or_else(|e| panic!("test core did not start: {}", e.explain()));
    let (org, ws, prj) = (OrgId::new(), WorkspaceId::new(), ProjectId::new());
    core.db
        .seed(&format!(
            "INSERT INTO organizations (id, slug, name, kind) VALUES ('{o}', 'lab', 'Lab', 'team');
             INSERT INTO workspaces (id, org_id, slug, name) VALUES ('{w}', '{o}', 'main', 'Main');
             INSERT INTO projects (id, org_id, workspace_id, slug, name)
               VALUES ('{p}', '{o}', '{w}', 'p31', 'P31');",
            o = org.as_uuid(),
            w = ws.as_uuid(),
            p = prj.as_uuid()
        ))
        .await;
    let (owner, user) = person(&core, &sb, "owner").await;
    grant(&core, org, user, Role::Owner).await;
    let submitted = core
        .call_with(
            Method::POST,
            &format!("/api/v1/projects/{prj}/runs"),
            &owner,
            Some(json!({
                "name": "sft",
                "algorithm_id": "sft",
                "base_model_version_id": ModelVersionId::new().to_string(),
                "dataset_version_ids": [DatasetVersionId::new().to_string()],
                "config": run_config,
            })),
            &[("idempotency-key", "parent")],
        )
        .await;
    assert_eq!(submitted.status, 201, "{}", submitted.text());
    let parent = submitted.json();
    let run = parent["id"].as_str().unwrap().to_owned();
    let job = mrl_domain::ids::JobId::from_str(parent["job_id"].as_str().unwrap())
        .unwrap()
        .as_uuid();
    let (early, latest, writing) = (
        CheckpointId::new(),
        CheckpointId::new(),
        CheckpointId::new(),
    );
    let r = RunId::from_str(&run).unwrap().as_uuid();
    core.db
        .seed(&format!(
            "UPDATE jobs SET epoch = 1 WHERE id = '{job}';
             INSERT INTO job_attempts (id, org_id, job_id, attempt_no, epoch, state, ended_at)
             VALUES ('{a}', '{o}', '{job}', 1, 1, 'EXITED_ERROR', now());
             INSERT INTO checkpoints (id, org_id, storage_org, run_id, job_id, attempt_id,
               attempt_epoch, global_step, kind, layout, state, committed_at)
             VALUES ('{e}', '{o}', '{org}', '{r}', '{job}', '{a}', 1, 10, 'full_resume', 'hf-trainer-v1', 'COMMITTED', now()),
                    ('{l}', '{o}', '{org}', '{r}', '{job}', '{a}', 1, 20, 'full_resume', 'hf-trainer-v1', 'COMMITTED', now()),
                    ('{w}', '{o}', '{org}', '{r}', '{job}', '{a}', 1, 30, 'full_resume', 'hf-trainer-v1', 'WRITING', NULL);
             UPDATE checkpoints SET hf_resume_files = ARRAY['model.safetensors'] WHERE id IN ('{e}','{l}');
             UPDATE runs SET latest_committed_checkpoint_id = '{l}' WHERE id = '{r}';",
            a = Uuid::now_v7(),
            o = org.as_uuid(),
            e = early.as_uuid(),
            l = latest.as_uuid(),
            w = writing.as_uuid(),
        ))
        .await;
    let store =
        mrl_server::modules::artifacts::ArtifactsModule::new(core.db.db().clone(), &core.config)
            .store();
    let objects_store = store.org_store(&org.to_string()).await.unwrap();
    for checkpoint in [early, latest] {
        let path = format!("orgs/{org}/checkpoints/{checkpoint}/file");
        objects_store.put(&path, "checkpoint".into()).await.unwrap();
        core.db.seed(&format!(
            "INSERT INTO checkpoint_files (checkpoint_id, org_id, path, role, object_key, sha256, size_bytes)
             SELECT '{}', '{}', path, role, '{}', decode('{}', 'hex'), 10
             FROM (VALUES ('model.safetensors','weights'), ('optimizer.pt','optimizer'),
               ('scheduler.pt','scheduler'), ('rng_state.pth','rng'),
               ('trainer_state.json','trainer_state')) f(path,role);",
            checkpoint.as_uuid(), org.as_uuid(), path, mrl_storage::sha256_hex(b"checkpoint"),
        )).await;
    }
    World {
        core,
        sb,
        org,
        owner,
        run,
        job,
        early,
        latest,
        writing,
        _objects: objects,
    }
}

impl World {
    async fn post(
        &self,
        auth: &Auth,
        path: &str,
        body: Option<Value>,
        key: Option<&str>,
    ) -> crate::server::TestResponse {
        let headers: Vec<(&str, &str)> = key.map(|k| ("idempotency-key", k)).into_iter().collect();
        self.core
            .call_with(
                Method::POST,
                &format!("/api/v1/runs/{path}"),
                auth,
                body,
                &headers,
            )
            .await
    }

    async fn submitted(&self, run: &str) -> Value {
        let id = RunId::from_str(run).unwrap().as_uuid();
        sqlx::query_scalar("SELECT submitted FROM run_configs WHERE run_id = $1")
            .bind(id)
            .fetch_one(self.core.db.pool())
            .await
            .unwrap()
    }

    async fn set_state(&self, state: &str) {
        sqlx::query("UPDATE jobs SET state = $2 WHERE id = $1")
            .bind(self.job)
            .bind(state)
            .execute(self.core.db.pool())
            .await
            .unwrap();
    }
}

#[tokio::test]
#[ignore = "needs DATABASE_URL"]
async fn a_branch_is_a_new_run_from_the_checkpoint_through_submit() {
    let w = world().await;
    let parent: Value = w
        .core
        .call(
            Method::GET,
            &format!("/api/v1/runs/{}", w.run),
            &w.owner,
            None,
        )
        .await
        .json();

    // No body: the latest checkpoint, the parent's settings, the default name.
    let b = w
        .post(&w.owner, &format!("{}:branch", w.run), None, None)
        .await;
    assert_eq!(b.status, 200, "{}", b.text());
    let b = b.json();
    assert_eq!(b["name"], "sft (branch)");
    assert_eq!(b["parent_run_id"], w.run.as_str());
    assert_eq!(b["parent_checkpoint_id"], w.latest.to_string());
    assert_eq!(b["experiment_id"], parent["experiment_id"]);
    assert_ne!(b["id"], parent["id"]);
    let sub = w.submitted(b["id"].as_str().unwrap()).await;
    assert_eq!(
        sub["config"],
        json!({"common":{"update":{"strategy":"full"}}, "engine": {"learning_rate": 0.001, "max_steps": 40}})
    );
    // The registered validators decided, exactly as they did for the parent.
    assert_eq!(b["state"], parent["state"]);
    assert_eq!(b["state_reason"]["code"], parent["state_reason"]["code"]);

    // A chosen checkpoint, a name and a config patch.
    let c = w
        .post(
            &w.owner,
            &format!("{}:branch", w.run),
            Some(json!({
                "checkpoint_id": w.early.to_string(),
                "name": "lower lr",
                "config_patch": {"engine": {"learning_rate": 0.0001}},
            })),
            Some("branch-1"),
        )
        .await;
    assert_eq!(c.status, 200, "{}", c.text());
    let c = c.json();
    let child = c["id"].as_str().unwrap().to_owned();
    assert_eq!(c["name"], "lower lr");
    assert_eq!(c["parent_checkpoint_id"], w.early.to_string());
    assert_eq!(
        w.submitted(&child).await["config"],
        json!({"common":{"update":{"strategy":"full"}}, "engine": {"learning_rate": 0.0001, "max_steps": 40}})
    );

    // Simulate a lost reply with no middleware cache. The run transaction owns replay.
    w.core.db.seed("DELETE FROM idempotency_keys").await;
    let again = w
        .post(
            &w.owner,
            &format!("{}:branch", w.run),
            Some(json!({
                "checkpoint_id": w.early.to_string(),
                "name": "lower lr",
                "config_patch": {"engine": {"learning_rate": 0.0001}},
            })),
            Some("branch-1"),
        )
        .await;
    assert_eq!(again.status, 200, "{}", again.text());
    assert_eq!(again.json()["id"], child.as_str());
    assert_eq!(
        again
            .headers
            .get("idempotent-replayed")
            .map(|v| v.as_bytes()),
        Some(&b"true"[..])
    );
    let other = w
        .post(
            &w.owner,
            &format!("{}:branch", w.run),
            Some(json!({"name": "x"})),
            Some("branch-1"),
        )
        .await;
    assert_eq!(other.status, 422, "{}", other.text());
    let runs: i64 = sqlx::query_scalar("SELECT count(*) FROM runs WHERE parent_run_id IS NOT NULL")
        .fetch_one(w.core.db.pool())
        .await
        .unwrap();
    assert_eq!(runs, 2, "a replay makes no run");

    // Lineage: the child is derived from the checkpoint and its run, in the submit transaction.
    let edges: Vec<(String, Uuid)> = sqlx::query_as(
        "SELECT to_kind, to_id FROM lineage_edges WHERE from_kind = 'run' AND from_id = $1
           AND relation = 'derived_from' ORDER BY to_kind",
    )
    .bind(RunId::from_str(&child).unwrap().as_uuid())
    .fetch_all(w.core.db.pool())
    .await
    .unwrap();
    assert_eq!(
        edges,
        vec![
            ("ckpt".to_owned(), w.early.as_uuid()),
            ("run".to_owned(), RunId::from_str(&w.run).unwrap().as_uuid()),
        ]
    );
    // Audited like every submit, in the org and project of the run.
    let audited: i64 = sqlx::query_scalar(
        "SELECT count(*) FROM audit_events WHERE action = 'runs.submit' AND target = $1
           AND outcome = 'success' AND org_id = $2",
    )
    .bind(&child)
    .bind(w.org.to_string())
    .fetch_one(w.core.db.pool())
    .await
    .unwrap();
    assert_eq!(audited, 1);

    // Refused: a checkpoint still being written or of another run (404), a patch that isn't
    // an object (422), an unreadable body (400), an unknown preset (the resolver's 422).
    let r = w
        .post(
            &w.owner,
            &format!("{}:branch", w.run),
            Some(json!({"checkpoint_id": w.writing.to_string()})),
            None,
        )
        .await;
    assert_eq!(r.status, 404, "{}", r.text());
    let r = w
        .post(
            &w.owner,
            &format!("{child}:branch"),
            Some(json!({"checkpoint_id": w.early.to_string()})),
            None,
        )
        .await;
    assert_eq!(r.status, 404, "{}", r.text());
    let r = w
        .post(
            &w.owner,
            &format!("{}:branch", w.run),
            Some(json!({"config_patch": [1]})),
            None,
        )
        .await;
    assert_eq!(r.status, 422, "{}", r.text());
    assert_eq!(r.json()["errors"][0]["path"], "/config_patch");
    let r = w
        .post(
            &w.owner,
            &format!("{}:branch", w.run),
            Some(json!({"bogus": true})),
            None,
        )
        .await;
    assert_eq!(r.status, 400, "{}", r.text());
    // A run with no committed checkpoint has nothing to branch from.
    let r = w
        .post(&w.owner, &format!("{child}:branch"), None, None)
        .await;
    assert_eq!(r.status, 409, "{}", r.text());
    assert_eq!(r.json()["code"], "MRL-STATE-311");
    w.core.stop().await;
}

#[tokio::test]
#[ignore = "needs DATABASE_URL"]
async fn resume_continues_paused_runs_in_place_and_finished_ones_as_a_branch() {
    let w = world().await;
    let resume = format!("{}:resume", w.run);

    // REJECTED (as submitted here): nothing to resume.
    let r = w.post(&w.owner, &resume, None, None).await;
    assert_eq!(r.status, 409, "{}", r.text());
    assert_eq!(r.json()["code"], "MRL-STATE-310");

    // FAILED: a new run from the latest checkpoint, named after the parent.
    w.set_state("FAILED").await;
    let r = w.post(&w.owner, &resume, None, Some("resume-failed")).await;
    assert_eq!(r.status, 200, "{}", r.text());
    let failed = r.json();
    assert_eq!(failed["name"], "sft (resumed)");
    assert_eq!(failed["parent_run_id"], w.run.as_str());
    assert_eq!(failed["parent_checkpoint_id"], w.latest.to_string());
    let again = w.post(&w.owner, &resume, None, Some("resume-failed")).await;
    assert_eq!(
        again.json()["id"],
        failed["id"],
        "a replay answers the same run"
    );

    // CANCELLED, from a chosen checkpoint.
    w.set_state("CANCELLED").await;
    let r = w
        .post(
            &w.owner,
            &resume,
            Some(json!({"checkpoint_id": w.early.to_string()})),
            None,
        )
        .await;
    assert_eq!(r.status, 200, "{}", r.text());
    assert_eq!(r.json()["parent_checkpoint_id"], w.early.to_string());

    // FAILED with no committed checkpoint.
    let child = failed["id"].as_str().unwrap();
    sqlx::query("UPDATE jobs SET state = 'FAILED' WHERE run_id = $1")
        .bind(RunId::from_str(child).unwrap().as_uuid())
        .execute(w.core.db.pool())
        .await
        .unwrap();
    let r = w
        .post(&w.owner, &format!("{child}:resume"), None, None)
        .await;
    assert_eq!(r.status, 409, "{}", r.text());
    assert_eq!(r.json()["code"], "MRL-STATE-311");

    // PAUSED from its latest: validated again first. Its settings are refused here, so it
    // stays PAUSED and the answer names the validator's code.
    w.set_state("PAUSED").await;
    let before: i64 = sqlx::query_scalar("SELECT count(*) FROM runs")
        .fetch_one(w.core.db.pool())
        .await
        .unwrap();
    let parent: Value = w
        .core
        .call(
            Method::GET,
            &format!("/api/v1/runs/{}", w.run),
            &w.owner,
            None,
        )
        .await
        .json();
    let r = w
        .post(
            &w.owner,
            &resume,
            Some(json!({"checkpoint_id": w.latest.to_string()})),
            None,
        )
        .await;
    assert_eq!(r.status, 422, "{}", r.text());
    let code = r.json()["code"].as_str().unwrap().to_owned();
    let problems: Vec<String> = parent["state_reason"]["problems"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p["code"].as_str().unwrap().to_owned())
        .collect();
    assert!(problems.contains(&code), "{code} is one of {problems:?}");
    let state: String = sqlx::query_scalar("SELECT state FROM jobs WHERE id = $1")
        .bind(w.job)
        .fetch_one(w.core.db.pool())
        .await
        .unwrap();
    assert_eq!(state, "PAUSED");
    let after: i64 = sqlx::query_scalar("SELECT count(*) FROM runs")
        .fetch_one(w.core.db.pool())
        .await
        .unwrap();
    assert_eq!(after, before, "an in-place resume makes no run");

    // PAUSED from an older checkpoint: a branch, the paused run stays as it is.
    let r = w
        .post(
            &w.owner,
            &resume,
            Some(json!({"checkpoint_id": w.early.to_string()})),
            None,
        )
        .await;
    assert_eq!(r.status, 200, "{}", r.text());
    assert_eq!(r.json()["parent_checkpoint_id"], w.early.to_string());
    w.core.stop().await;
}

#[tokio::test]
#[ignore = "needs DATABASE_URL"]
async fn other_orgs_get_404_and_readers_without_runs_submit_get_403() {
    let w = world().await;
    w.set_state("FAILED").await;
    // A viewer of the org may read the run but not start runs.
    let (viewer, v) = person(&w.core, &w.sb, "viewer").await;
    grant(&w.core, w.org, v, Role::Viewer).await;
    let seen = w
        .core
        .call(
            Method::GET,
            &format!("/api/v1/runs/{}", w.run),
            &viewer,
            None,
        )
        .await;
    assert_eq!(seen.status, 200, "{}", seen.text());
    // The owner of another org sees nothing.
    let other_org = OrgId::new();
    w.core
        .db
        .seed(&format!(
            "INSERT INTO organizations (id, slug, name, kind) VALUES ('{}', 'other', 'Other', 'team');",
            other_org.as_uuid()
        ))
        .await;
    let (stranger, s) = person(&w.core, &w.sb, "stranger").await;
    grant(&w.core, other_org, s, Role::Owner).await;
    for action in ["branch", "resume"] {
        let path = format!("{}:{action}", w.run);
        let r = w.post(&viewer, &path, None, None).await;
        assert_eq!(r.status, 403, "viewer {action}: {}", r.text());
        let r = w.post(&stranger, &path, None, None).await;
        assert_eq!(r.status, 404, "other org {action}: {}", r.text());
    }
    let made: i64 = sqlx::query_scalar("SELECT count(*) FROM runs WHERE parent_run_id IS NOT NULL")
        .fetch_one(w.core.db.pool())
        .await
        .unwrap();
    assert_eq!(made, 0);
    w.core.stop().await;
}

#[tokio::test]
#[ignore = "needs DATABASE_URL"]
async fn replay_checks_current_project_access_for_both_actions() {
    let w = world().await;
    w.set_state("FAILED").await;
    let paths = [
        format!("{}:branch", w.run),
        format!("{}:resume", w.run),
        format!("{}%3Abranch", w.run),
        format!("{}%3Aresume", w.run),
    ];
    for path in &paths {
        let first = w.post(&w.owner, path, None, Some(path)).await;
        assert_eq!(first.status, 200, "{path}: {}", first.text());
    }
    w.core
        .db
        .seed("UPDATE role_bindings SET role = 'viewer' WHERE role = 'owner'")
        .await;
    for path in &paths {
        let revoked = w.post(&w.owner, path, None, Some(path)).await;
        assert_eq!(revoked.status, 403, "{path}: {}", revoked.text());
    }
    w.core.db.seed("DELETE FROM role_bindings").await;
    for path in &paths {
        let hidden = w.post(&w.owner, path, None, Some(path)).await;
        assert_eq!(hidden.status, 404, "{path}: {}", hidden.text());
    }
    w.core.stop().await;
}

#[tokio::test]
#[ignore = "needs DATABASE_URL"]
async fn paused_run_with_no_checkpoint_cannot_restart_from_scratch() {
    let w = world().await;
    w.set_state("PAUSED").await;
    w.core
        .db
        .seed(
            "UPDATE runs SET latest_committed_checkpoint_id = NULL;
               UPDATE checkpoints SET state = 'CORRUPT' WHERE state = 'COMMITTED'",
        )
        .await;
    let response = w
        .post(&w.owner, &format!("{}:resume", w.run), None, Some("pause"))
        .await;
    assert_eq!(response.status, 409, "{}", response.text());
    assert_eq!(response.json()["code"], "MRL-STATE-311");
    w.core.stop().await;
}

#[tokio::test]
#[ignore = "needs DATABASE_URL"]
async fn p37_implicit_branch_and_resume_skip_weights_only_and_explicit_choice_fails() {
    let w = world().await;
    w.core
        .db
        .seed(&format!(
            "UPDATE checkpoints SET kind = 'weights_only' WHERE id = '{}'",
            w.latest.as_uuid()
        ))
        .await;
    w.set_state("FAILED").await;
    for action in ["branch", "resume"] {
        let response = w
            .post(&w.owner, &format!("{}:{action}", w.run), None, None)
            .await;
        assert_eq!(response.status, 200, "{}", response.text());
        assert_eq!(response.json()["parent_checkpoint_id"], w.early.to_string());
    }
    let response = w
        .post(
            &w.owner,
            &format!("{}:branch", w.run),
            Some(json!({"checkpoint_id": w.latest.to_string()})),
            None,
        )
        .await;
    assert_eq!(response.status, 422, "{}", response.text());
    assert!(
        response.text().contains("only weights"),
        "{}",
        response.text()
    );
    // Even with every state file and a valid hash, an index alone cannot be resumed.
    w.core
        .db
        .seed(&format!(
            "UPDATE checkpoints SET kind='full_resume', hf_resume_files='{{}}' WHERE id='{id}';
         UPDATE checkpoint_files SET path='model.safetensors.index.json'
           WHERE checkpoint_id='{id}' AND role='weights';",
            id = w.latest.as_uuid()
        ))
        .await;
    let response = w
        .post(
            &w.owner,
            &format!("{}:branch", w.run),
            Some(json!({"checkpoint_id": w.latest.to_string()})),
            None,
        )
        .await;
    assert_eq!(response.status, 422, "{}", response.text());
    w.core.stop().await;
}

#[tokio::test]
#[ignore = "needs DATABASE_URL"]
async fn explicit_branch_and_resume_refuse_missing_checkpoint_files() {
    let w = world().await;
    w.set_state("FAILED").await;
    for action in ["branch", "resume"] {
        let checkpoint = if action == "branch" {
            w.latest
        } else {
            w.early
        };
        sqlx::query(
            "UPDATE checkpoint_files SET object_key = object_key || '.missing' WHERE checkpoint_id = $1",
        )
        .bind(checkpoint.as_uuid())
        .execute(w.core.db.pool())
        .await
        .unwrap();
        let response = w
            .post(
                &w.owner,
                &format!("{}:{action}", w.run),
                Some(json!({"checkpoint_id": checkpoint.to_string()})),
                None,
            )
            .await;
        assert_eq!(response.status, 409, "{}", response.text());
        assert_eq!(response.json()["code"], "MRL-STORE-011");
        let state: String = sqlx::query_scalar("SELECT state FROM checkpoints WHERE id = $1")
            .bind(checkpoint.as_uuid())
            .fetch_one(w.core.db.pool())
            .await
            .unwrap();
        assert_eq!(state, "CORRUPT");
    }
    let runs: i64 = sqlx::query_scalar("SELECT count(*) FROM runs")
        .fetch_one(w.core.db.pool())
        .await
        .unwrap();
    assert_eq!(runs, 1);
    w.core.stop().await;
}

#[tokio::test]
#[ignore = "needs DATABASE_URL"]
async fn paused_resume_child_uses_the_same_ledger_as_in_place_resume() {
    let w = world().await;
    w.set_state("PAUSED").await;
    let action = format!("{}:resume", w.run);
    let child = w
        .post(
            &w.owner,
            &action,
            Some(json!({"checkpoint_id": w.early.to_string()})),
            Some("shared-key"),
        )
        .await;
    assert_eq!(child.status, 200, "{}", child.text());
    let child_id: RunId = child.json()["id"].as_str().unwrap().parse().unwrap();
    // Both paths must claim this row in their write transaction. A child with its own
    // submit key alone can race an in-place resume and let both effects commit.
    let claim: Uuid = sqlx::query_scalar(
        "SELECT a.result_run_id FROM run_action_results a JOIN runs r ON r.id = $1
          WHERE a.org_id = r.org_id AND a.principal_id = r.created_by
            AND a.key = 'p31:resume:shared-key'",
    )
    .bind(RunId::from_str(&w.run).unwrap().as_uuid())
    .fetch_one(w.core.db.pool())
    .await
    .unwrap();
    assert_eq!(claim, child_id.as_uuid());

    let response = w
        .post(
            &w.owner,
            &action,
            Some(json!({"checkpoint_id": w.latest.to_string()})),
            Some("shared-key"),
        )
        .await;
    assert_eq!(response.status, 422, "{}", response.text());
    assert_eq!(response.json()["code"], "MRL-IDEM-002");
    let state: String = sqlx::query_scalar("SELECT state FROM jobs WHERE id = $1")
        .bind(w.job)
        .fetch_one(w.core.db.pool())
        .await
        .unwrap();
    assert_eq!(state, "PAUSED");
    let runs: i64 = sqlx::query_scalar("SELECT count(*) FROM runs")
        .fetch_one(w.core.db.pool())
        .await
        .unwrap();
    assert_eq!(runs, 2);
    w.core.stop().await;
}

#[tokio::test]
#[ignore = "needs DATABASE_URL"]
async fn the_invariant_checker_names_each_broken_rule() {
    let w = world().await;
    let db = w.core.db.db().clone();
    assert_eq!(
        crate::invariants::check(&db).await.unwrap(),
        Vec::<String>::new()
    );
    let r = RunId::from_str(&w.run).unwrap().as_uuid();
    // A missing final checkpoint and a commit after a failed attempt's replacement launched.
    w.core
        .db
        .seed(&format!(
            "UPDATE jobs SET state = 'COMPLETED' WHERE id = '{job}';
             UPDATE checkpoints SET p31_commit_epoch = NULL WHERE id = '{latest}';
             INSERT INTO job_attempts (id, org_id, job_id, attempt_no, epoch, state, created_at)
             VALUES ('{attempt}', '{org}', '{job}', 2, 2, 'EXITED_ERROR', now());
             INSERT INTO outbox_events (event_id, aggregate_kind, aggregate_id, aggregate_seq, type, payload)
             VALUES ('{launched}', 'attempt', '{attempt}', 0, 'attempt.created', '{{}}'),
                    ('{committed}', 'checkpoint', '{latest}', 2, 'checkpoint.committed', '{{}}');",
            job = w.job, org = w.org.as_uuid(), latest = w.latest.as_uuid(),
            attempt = Uuid::now_v7(), launched = Uuid::now_v7(), committed = Uuid::now_v7()
        ))
        .await;
    let broken = crate::invariants::check(&db).await.unwrap();
    assert_eq!(broken.len(), 2, "{broken:?}");
    assert_eq!(
        broken[0],
        format!("completed training runs without a committed final checkpoint: {r}")
    );
    assert!(
        broken[1].starts_with("checkpoints committed from a fenced epoch: "),
        "{broken:?}"
    );
    w.core
        .db
        .seed(&format!(
            "UPDATE jobs SET epoch = 2 WHERE id = '{job}';
             UPDATE checkpoints SET committed_at = clock_timestamp() WHERE id = '{latest}';
             DELETE FROM outbox_events WHERE aggregate_id = '{latest}';",
            job = w.job,
            latest = w.latest.as_uuid(),
        ))
        .await;
    assert_eq!(crate::invariants::check(&db).await.unwrap(), broken);
    // The latest checkpoint goes CORRUPT behind the run's back.
    w.core
        .db
        .seed(&format!(
            "UPDATE checkpoints SET state = 'CORRUPT' WHERE id = '{}';",
            w.latest.as_uuid()
        ))
        .await;
    let broken = crate::invariants::check(&db).await.unwrap();
    assert!(
        broken.contains(&format!(
            "runs whose latest checkpoint is not committed: {r}"
        )),
        "{broken:?}"
    );
    w.core.stop().await;
}

async fn pending_rollback(w: &World) {
    w.core
        .db
        .seed(&format!(
            "UPDATE jobs SET state='CANCELLED', failure_class='SAFETY_HALT',
         state_reason=jsonb_build_object('code','MRL-MODEL-370'),
         current_attempt_id=(SELECT id FROM job_attempts WHERE job_id='{job}')
         WHERE id='{job}';
         INSERT INTO safety_rollbacks (run_id,attempt_id,checkpoint_id,learning_rate)
         SELECT run_id, attempt_id, id, 0.0005 FROM checkpoints WHERE id='{early}';",
            job = w.job,
            early = w.early.as_uuid()
        ))
        .await;
}

#[tokio::test]
#[ignore = "needs DATABASE_URL"]
async fn p37_pending_rollback_without_opt_in_settles_for_review() {
    let w = world().await;
    pending_rollback(&w).await;
    tokio::time::timeout(std::time::Duration::from_secs(18), async {
        loop {
            if let Some(action) = sqlx::query_scalar::<_, String>(
                "SELECT details->>'action' FROM alerts WHERE code='MRL-MODEL-370'",
            )
            .fetch_optional(w.core.db.pool())
            .await
            .unwrap()
            {
                assert_eq!(action, "review_resume");
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        }
    })
    .await
    .unwrap();
    assert_eq!(w.core.db.count("runs").await, 1);
    w.core.stop().await;
}

#[tokio::test]
#[ignore = "needs DATABASE_URL"]
async fn p37_rollback_uses_the_parent_permissions_and_p31_ledger_once() {
    let w = world_with_config(json!({
        "common":{"update":{"strategy":"full"}},
        "engine": {"learning_rate": 0.001, "max_steps": 40},
        "safety": {"rollback": {"policy": "auto_resume", "mitigation": "halve_learning_rate"}}
    }))
    .await;
    pending_rollback(&w).await;
    for delivery in 0..2 {
        let child = tokio::time::timeout(std::time::Duration::from_secs(18),async {
            loop {
                if let Some(id)=sqlx::query_scalar::<_,Uuid>(
                    "SELECT child_id FROM safety_rollbacks WHERE finished_at IS NOT NULL AND child_id IS NOT NULL"
                ).fetch_optional(w.core.db.pool()).await.unwrap(){break id;}
                tokio::time::sleep(std::time::Duration::from_millis(100)).await;
            }
        }).await.unwrap();
        let sub = w.submitted(&RunId::from_uuid(child).to_string()).await;
        assert_eq!(sub["config"]["engine"]["learning_rate"], 0.0005);
        assert_eq!(sub["parent_checkpoint_id"], w.early.to_string());
        assert_eq!(w.core.db.count("runs").await, 2);
        // Crash after P31 committed the child but before the safety receipt.
        if delivery == 0 {
            w.core
                .db
                .seed("UPDATE safety_rollbacks SET child_id=NULL,finished_at=NULL")
                .await;
        }
    }
    w.core.stop().await;
}
