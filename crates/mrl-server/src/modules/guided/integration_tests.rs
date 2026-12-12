//! PostgreSQL tests for plan ranking, scope and action refusals.

use crate::p22_telemetry::{seed_run_in, Seeded};
use crate::pg::TestDb;
use crate::supabase::core::{Auth, CoreServer};
use crate::supabase::{MockSupabase, MockUser};
use axum::http::Method;
use mrl_domain::ids::{GpuId, NodeId, OrgId, ProjectId, RunId, UserId, WorkspaceId};
use mrl_domain::rbac::Role;
use mrl_server::config::Mode;
use mrl_server::modules::tenancy::{self, Scope};
use serde_json::{json, Value};
use std::sync::Arc;
use uuid::Uuid;

async fn project(core: &CoreServer, slug: &str) -> (OrgId, ProjectId) {
    let (org, workspace, project) = (OrgId::new(), WorkspaceId::new(), ProjectId::new());
    sqlx::query("INSERT INTO organizations (id, slug, name, kind) VALUES ($1, $2, $2, 'team')")
        .bind(org.as_uuid())
        .bind(slug)
        .execute(core.db.pool())
        .await
        .unwrap();
    sqlx::query("INSERT INTO workspaces (id, org_id, slug, name) VALUES ($1, $2, 'lab', 'Lab')")
        .bind(workspace.as_uuid())
        .bind(org.as_uuid())
        .execute(core.db.pool())
        .await
        .unwrap();
    sqlx::query("INSERT INTO projects (id, org_id, workspace_id, slug, name) VALUES ($1, $2, $3, 'lab', 'Lab')")
        .bind(project.as_uuid()).bind(org.as_uuid()).bind(workspace.as_uuid()).execute(core.db.pool()).await.unwrap();
    (org, project)
}

async fn member(core: &CoreServer, sb: &MockSupabase, org: OrgId, role: Role) -> Auth {
    let handle = role.as_str();
    let person = MockUser::new(&format!("{handle}@example.com"), handle);
    let auth = Auth::Bearer(sb.access_token(&person, 600));
    let response = core.call(Method::GET, "/api/v1/auth/me", &auth, None).await;
    assert_eq!(response.status, 200, "{}", response.text());
    let user = sqlx::query_scalar("SELECT id FROM users WHERE supabase_user_id = $1")
        .bind(person.id)
        .fetch_one(core.db.pool())
        .await
        .unwrap();
    let mut tx = core.db.db().begin().await.unwrap();
    tenancy::bind_role(&mut tx, org, UserId::from_uuid(user), role, Scope::Org)
        .await
        .unwrap();
    tx.commit().await.unwrap();
    auth
}

fn body(project: ProjectId) -> Value {
    json!({"project_id": project, "goal_id": "learn-basics", "data": {"sample_id": "example-chat"}})
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn advice_for_zero_one_and_two_machines() {
    let sb = MockSupabase::start().await;
    let core = CoreServer::start(Mode::Team, &sb, TestDb::new().await, Arc::default()).await;
    let (org, id) = project(&core, "guided").await;
    let auth = member(&core, &sb, org, Role::Owner).await;
    let pool = Uuid::now_v7();
    sqlx::query("INSERT INTO compute_pools (id, org_id, name) VALUES ($1, $2, 'Guided test')")
        .bind(pool)
        .bind(org.as_uuid())
        .execute(core.db.pool())
        .await
        .unwrap();
    for count in 0..=2 {
        if count > 0 {
            sqlx::query(
                "INSERT INTO compute_nodes (id, pool_id, hostname, lifecycle, status, inventory)
                 VALUES ($1, $2, $3, 'STATIC', 'ONLINE', $4)",
            )
            .bind(Uuid::now_v7())
            .bind(pool)
            .bind(format!("CPU {count}"))
            .bind(json!({"ram_bytes": 16_u64 << 30, "platform": "PLATFORM_LINUX"}))
            .execute(core.db.pool())
            .await
            .unwrap();
        }
        let res = core
            .call(Method::POST, "/api/v1/guided/plan", &auth, Some(body(id)))
            .await;
        let replay = core
            .call(Method::POST, "/api/v1/guided/plan", &auth, Some(body(id)))
            .await;
        assert_eq!(res.status, 200, "{}", res.text());
        assert_eq!(res.json(), replay.json());
        let answer = res.json();
        let plans = answer["plans"].as_array().unwrap();
        if count == 0 {
            assert_eq!(plans.len(), 1);
            assert!(plans[0]["node_id"].is_null());
        } else {
            for n in 1..=count {
                assert!(plans.iter().any(|p| p["machine"] == format!("CPU {n}")));
            }
        }
    }
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn hidden_and_denied_plan_and_control_actions() {
    let sb = MockSupabase::start().await;
    let core = CoreServer::start(Mode::Team, &sb, TestDb::new().await, Arc::default()).await;
    let (org, id) = project(&core, "guided").await;
    let (foreign, foreign_project) = project(&core, "another-org").await;
    let auth = member(&core, &sb, org, Role::Owner).await;
    let reader = member(&core, &sb, org, Role::Viewer).await;
    for (who, project, status) in [(&auth, foreign_project, 404), (&reader, id, 403)] {
        let res = core
            .call(
                Method::POST,
                "/api/v1/guided/plan",
                who,
                Some(body(project)),
            )
            .await;
        assert_eq!(res.status, status, "{}", res.text());
    }
    let run = |org: OrgId, project: ProjectId| Seeded {
        org: org.as_uuid(),
        project: project.as_uuid(),
        run: Uuid::now_v7(),
        job: Uuid::now_v7(),
        attempt: Uuid::now_v7(),
        attempt_no: 1,
        node: Uuid::now_v7(),
    };
    let own = seed_run_in(&core.db, run(org, id), json!({})).await;
    let hidden = seed_run_in(&core.db, run(foreign, foreign_project), json!({})).await;
    for payload in [None, Some(json!({}))] {
        let plain = seed_run_in(&core.db, run(org, id), json!({})).await;
        let path = format!("/api/v1/runs/{}:cancel", RunId::from_uuid(plain.run));
        let response = core.call(Method::POST, &path, &auth, payload).await;
        assert_eq!(response.status, 200, "{}", response.text());
        assert!(matches!(
            response.json()["state"].as_str(),
            Some("CANCELLING" | "CANCELLED")
        ));
    }
    for (who, run, expected) in [
        (&auth, hidden.run, 404),
        (&reader, own.run, 403),
        (&auth, own.run, 409),
    ] {
        for verb in ["pause", "checkpoint"] {
            let path = format!("/api/v1/runs/{}:{verb}", RunId::from_uuid(run));
            let answer = core
                .call_with(
                    Method::POST,
                    &path,
                    who,
                    None,
                    &[("idempotency-key", "retry")],
                )
                .await;
            assert_eq!(answer.status, expected, "{}", answer.text());
            if expected == 409 {
                let message = answer.json()["detail"].as_str().unwrap().to_owned();
                assert!(
                    message.contains(if verb == "pause" {
                        "cannot pause"
                    } else {
                        "no active worker"
                    }),
                    "{message}"
                );
                let replay = core
                    .call_with(
                        Method::POST,
                        &path,
                        who,
                        None,
                        &[("idempotency-key", "retry")],
                    )
                    .await;
                assert_eq!(replay.status, 409);
                assert_eq!(replay.json()["detail"], message);
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL"]
async fn shared_controls_use_verified_checkpoints_and_effective_retention() {
    use crate::p22_telemetry::next_attempt;
    use mrl_domain::ids::CheckpointId;

    let sb = MockSupabase::start().await;
    let core = CoreServer::start(Mode::Team, &sb, TestDb::new().await, Arc::default()).await;
    let (org, prj) = project(&core, "saved-stop").await;
    let auth = member(&core, &sb, org, Role::Owner).await;
    let run = seed_run_in(
        &core.db,
        Seeded {
            org: org.as_uuid(),
            project: prj.as_uuid(),
            run: Uuid::now_v7(),
            job: Uuid::now_v7(),
            attempt: Uuid::now_v7(),
            attempt_no: 1,
            node: Uuid::now_v7(),
        },
        json!({"checkpoint": {"retention": {"keep_best_n": 7}}}),
    )
    .await;
    let pool = core.db.pool();
    let save = |attempt: Seeded, checkpoint: CheckpointId| async move {
        sqlx::query(
            "INSERT INTO checkpoints (id, org_id, storage_org, run_id, job_id, attempt_id,
                         attempt_epoch, global_step, kind, layout, state, committed_at)
             VALUES ($1, $2, $3, $4, $5, $6, $7, $7, 'full_resume', 'fake-v1', 'COMMITTED', now())",
        )
        .bind(checkpoint.as_uuid())
        .bind(attempt.org)
        .bind(org.to_string())
        .bind(attempt.run)
        .bind(attempt.job)
        .bind(attempt.attempt)
        .bind(attempt.attempt_no)
        .execute(pool)
        .await
        .unwrap();
    };
    let old = CheckpointId::new();
    save(run, old).await;
    let retention = core
        .call(
            Method::GET,
            &format!(
                "/api/v1/runs/{}/checkpoint-retention",
                RunId::from_uuid(run.run)
            ),
            &auth,
            None,
        )
        .await;
    assert_eq!(retention.status, 200, "{}", retention.text());
    assert_eq!(retention.json()["keep_best_n"], 7);
    assert_eq!(
        retention.json()["keep_last_n"],
        mrl_server::modules::checkpoints::CheckpointsConfig::default().keep_last_n
    );
    let list = core
        .call(
            Method::GET,
            &format!("/api/v1/projects/{prj}/checkpoints"),
            &auth,
            None,
        )
        .await;
    assert_eq!(list.status, 200, "{}", list.text());
    assert_eq!(list.json()["items"][0]["id"], old.to_string());

    let newer = next_attempt(&core.db, &run).await;
    sqlx::query("UPDATE jobs SET current_attempt_id = $2, epoch = 2 WHERE id = $1")
        .bind(run.job)
        .bind(newer.attempt)
        .execute(pool)
        .await
        .unwrap();
    let current = CheckpointId::new();
    save(newer, current).await;
    let path = format!("/api/v1/runs/{}:cancel", RunId::from_uuid(run.run));
    let stop = |id| {
        core.call(
            Method::POST,
            &path,
            &auth,
            Some(json!({"checkpoint_id": id})),
        )
    };
    for invalid in [
        json!({"checkpointId": old}),
        json!({"checkpoint_id": null}),
        json!({"checkpoint_id": "bad"}),
        json!({"checkpoint_id": current, "extra": true}),
        json!([]),
    ] {
        let response = core.call(Method::POST, &path, &auth, Some(invalid)).await;
        assert_eq!(response.status, 400, "{}", response.text());
    }
    let stale = stop(old).await;
    assert_eq!(stale.status, 409, "{}", stale.text());
    let state: String = sqlx::query_scalar("SELECT state FROM jobs WHERE id = $1")
        .bind(run.job)
        .fetch_one(pool)
        .await
        .unwrap();
    assert_eq!(state, "RUNNING");
    for _ in 0..2 {
        let response = stop(current).await;
        assert_eq!(response.status, 200, "{}", response.text());
    }
    sqlx::query("UPDATE checkpoints SET state = 'TOMBSTONED' WHERE id = $1")
        .bind(current.as_uuid())
        .execute(pool)
        .await
        .unwrap();
    let removed = stop(current).await;
    assert_eq!(removed.status, 409, "{}", removed.text());
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn ranking_cannot_borrow_another_machines_runtime_or_launch_a_probe() {
    let sb = MockSupabase::start().await;
    let core = CoreServer::start(Mode::Team, &sb, TestDb::new().await, Arc::default()).await;
    let (org, prj) = project(&core, "mixed").await;
    let auth = member(&core, &sb, org, Role::Owner).await;
    let linux = NodeId::new();
    core.db.seed(&format!(
        r#"INSERT INTO compute_pools (id, org_id, name) VALUES ('{pool}', '{o}', 'Mixed');
           INSERT INTO compute_nodes (id, pool_id, hostname, lifecycle, status, inventory) VALUES
             ('{a}', '{pool}', 'A', 'STATIC', 'ONLINE', '{{"ram_bytes":17179869184,"platform":"PLATFORM_WINDOWS","arch":"x86_64"}}'),
             ('{b}', '{pool}', 'B', 'STATIC', 'ONLINE', '{{"ram_bytes":17179869184,"platform":"PLATFORM_LINUX","arch":"x86_64","gpus":[{{"index":0,"compute_capability":"8.0"}}]}}');
           INSERT INTO gpu_devices (id, node_id, vendor, device_uuid, index_on_node, model, arch, vram_total_bytes)
             SELECT gen_random_uuid(), id, 'nvidia', 'GPU-test', 0, 'test', 'sm80', 25769803776
             FROM compute_nodes WHERE pool_id = '{pool}';
           UPDATE engine_versions SET status = 'ENABLED',
             probe_results = '{{"cpu":{{"status":"ENABLED"}},"nvidia":{{"status":"ENABLED"}}}}'
             WHERE engine_id IN (SELECT id FROM training_engines WHERE name = 'trl');
           INSERT INTO models (id, org_id, project_id, name, created_by) VALUES ('{m}', '{o}', '{p}', 'Tiny', 'seed');
           INSERT INTO model_versions (id, org_id, project_id, model_id, seq, kind, source_kind, source_ref,
             state, family, param_count, chat_template_sha256, weights_sha256, license_sha256, created_by)
             VALUES (gen_random_uuid(), '{o}', '{p}', '{m}', 1, 'full_weights', 'upload', '{{}}', 'READY',
                     'decoder', 1000000, {hash}, {hash}, {hash}, 'seed');
           INSERT INTO license_acknowledgements (org_id, project_id, model_id, user_id, license_text_sha256)
             VALUES ('{o}', '{p}', '{m}', 'seed', {hash});
           INSERT INTO datasets (id, org_id, project_id, name, created_by)
             VALUES ('{d}', '{o}', '{p}', 'Guided sample chat', 'seed');
           INSERT INTO dataset_versions (id, org_id, dataset_id, seq, schema_id, state, source_kind,
             row_count, content_sha256, ready_at, created_by)
             VALUES (gen_random_uuid(), '{o}', '{d}', 1, 'sft.messages.v1', 'READY', 'upload', 40, {hash}, now(), 'seed');"#,
        o = org.as_uuid(), p = prj.as_uuid(), pool = Uuid::now_v7(), a = Uuid::now_v7(), b = linux.as_uuid(),
        m = Uuid::now_v7(), d = Uuid::now_v7(), hash = "decode(repeat('ab', 32), 'hex')",
    )).await;
    let res = core
        .call(Method::POST, "/api/v1/guided/plan", &auth, Some(body(prj)))
        .await;
    assert_eq!(res.status, 200, "{}", res.text());
    let answer = res.json();
    let plans = answer["plans"].as_array().unwrap();
    let trl = |name: &str| {
        plans
            .iter()
            .filter(|p| {
                p["machine"] == name && p["engine"].as_str().is_some_and(|s| s.starts_with("trl@"))
            })
            .collect::<Vec<_>>()
    };
    let windows = trl("A");
    assert_eq!(windows.len(), 2, "{answer}");
    for plan in windows {
        assert!(plan["submission"].is_null(), "{answer}");
        assert_eq!(plan["verdict"], "does_not_fit");
    }
    for count in [0, 1] {
        assert!(
            trl("B")
                .iter()
                .any(|plan| plan["submission"]["resources"]["roles"][0]["gpu_count"] == count),
            "{answer}"
        );
    }
    let probes: i64 =
        sqlx::query_scalar("SELECT count(*) FROM jobs WHERE subject_ref->>'kind' = 'run_probe'")
            .fetch_one(core.db.pool())
            .await
            .unwrap();
    assert_eq!(probes, 0);

    // Submit the exact GPU plan. Recheck its engine pin against current inventory.
    let gpu_plan = trl("B")
        .into_iter()
        .find(|plan| plan["submission"]["resources"]["roles"][0]["gpu_count"] == 1)
        .unwrap();
    let submission = &gpu_plan["submission"];
    assert_eq!(
        submission["resources"]["roles"][0]["node_ids"],
        json!([linux])
    );
    let response = core
        .call_with(
            Method::POST,
            &format!("/api/v1/projects/{prj}/runs"),
            &auth,
            Some(submission.clone()),
            &[("idempotency-key", "submit-guided-gpu")],
        )
        .await;
    assert_eq!(response.status, 201, "{}", response.text());
    let run = response.json();
    assert_eq!(run["state"], "QUEUED", "{run}");
    let run_id: RunId = run["id"].as_str().unwrap().parse().unwrap();
    use mrl_domain::resources::WorkloadRole;
    use mrl_server::modules::engines::CapabilityValidator;
    use mrl_server::modules::jobs::{JobSpec, JobValidator};
    use sqlx::Row;

    let row = sqlx::query(
        "SELECT r.engine_version_id, r.algorithm_id, r.base_model_version_id, c.dataset_version_ids,
                c.resolved, j.resource_request
         FROM runs r JOIN run_configs c ON c.run_id = r.id JOIN jobs j ON j.run_id = r.id
         WHERE r.id = $1 AND r.org_id = $2",
    )
    .bind(run_id.as_uuid())
    .bind(org.as_uuid())
    .fetch_one(core.db.pool())
    .await
    .unwrap();
    let resources: Value = row.get("resource_request");
    assert_eq!(resources["roles"][0]["node_ids"], json!([linux]));
    let spec = JobSpec {
        org_id: org.as_uuid(),
        project_id: prj.as_uuid(),
        kind: "TRAIN".into(),
        algorithm_id: row.get("algorithm_id"),
        base_model_version_id: row.get("base_model_version_id"),
        reward_version_id: None,
        dataset_version_ids: row.get("dataset_version_ids"),
        resolved: row.get("resolved"),
        resources: serde_json::from_value(resources).unwrap(),
        max_runtime_seconds: None,
    };
    let placement = CapabilityValidator::new(core.db.db().clone())
        .pinned_placement(&spec, row.get("engine_version_id"))
        .await
        .unwrap()
        .unwrap();
    let gpu = sqlx::query_scalar("SELECT id FROM gpu_devices WHERE node_id = $1")
        .bind(linux.as_uuid())
        .fetch_one(core.db.pool())
        .await
        .unwrap();
    let trainer = &placement[&WorkloadRole::Trainer];
    assert_eq!(trainer.nodes, [linux].into());
    assert_eq!(trainer.devices, [GpuId::from_uuid(gpu)].into());
}
