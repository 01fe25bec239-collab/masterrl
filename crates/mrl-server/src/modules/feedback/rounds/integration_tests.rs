//! P46, compiled by the testkit against a fresh database and private object store.
use crate::pg::TestDb;
use crate::supabase::{
    core::{config, Auth, CoreServer},
    MockSupabase, MockUser,
};
use axum::http::Method;
use mrl_domain::{
    ids::{CheckpointId, ModelVersionId, OrgId, ProjectId, RewardVersionId, UserId},
    rbac::Role,
};
use mrl_server::{
    config::Mode,
    modules::{
        artifacts::ArtifactsModule,
        providers::{notices, provider_id_text},
        reward_compare::check_publish,
        rewards::store,
        tenancy::{bind_role, Scope},
    },
};
use serde_json::json;
use std::sync::Arc;
use uuid::Uuid;

async fn setup() -> (
    CoreServer,
    MockSupabase,
    Auth,
    OrgId,
    ProjectId,
    tempfile::TempDir,
) {
    let sb = MockSupabase::start().await;
    let tmp = tempfile::tempdir().unwrap();
    let mut cfg = config(Mode::Team, &sb);
    cfg.server
        .roles
        .retain(|r| *r != mrl_server::config::Role::Scheduler);
    cfg.object_store.url = Some(
        reqwest::Url::from_directory_path(tmp.path())
            .unwrap()
            .into(),
    );
    let core = CoreServer::try_start(cfg, TestDb::new().await, Arc::default())
        .await
        .unwrap();
    let (org, project) = (OrgId::new(), ProjectId::new());
    let (o, w, p) = (org.as_uuid(), Uuid::now_v7(), project.as_uuid());
    core.db.seed(&format!("INSERT INTO organizations (id,slug,name,kind) VALUES ('{o}','lab','Lab','team');
        INSERT INTO workspaces (id,org_id,slug,name) VALUES ('{w}','{o}','space','Space');
        INSERT INTO projects (id,org_id,workspace_id,slug,name) VALUES ('{p}','{o}','{w}','lab','Lab');")).await;
    let user = MockUser::new("owner@example.com", "owner");
    let auth = Auth::Bearer(sb.access_token(&user, 600));
    assert_eq!(
        core.call(Method::GET, "/api/v1/auth/me", &auth, None)
            .await
            .status,
        200
    );
    let id = sqlx::query_scalar("SELECT id FROM users WHERE supabase_user_id=$1")
        .bind(user.id)
        .fetch_one(core.db.pool())
        .await
        .unwrap();
    let mut tx = core.db.db().begin().await.unwrap();
    bind_role(&mut tx, org, UserId::from_uuid(id), Role::Owner, Scope::Org)
        .await
        .unwrap();
    tx.commit().await.unwrap();
    (core, sb, auth, org, project, tmp)
}

#[tokio::test]
#[ignore = "requires PostgreSQL"]
async fn p46_notice_is_personal_and_submission_rechecks_it() {
    let (core, _sb, auth, org, project, _tmp) = setup().await;
    let (o, p, prv, def, version) = (
        org.as_uuid(),
        project.as_uuid(),
        Uuid::now_v7(),
        Uuid::now_v7(),
        Uuid::now_v7(),
    );
    let policy = json!({"spec":{"components":[{"id":"j","use":"judge/ai_judge@1","weight":1,"params":{"provider_id":provider_id_text(prv),"criteria":[{"description":"Clear","weight":1}]}}]}});
    core.db.seed(&format!("INSERT INTO ai_providers(id,org_id,project_id,name,kind,open_weight,limits,created_by) VALUES ('{prv}','{o}','{p}','test','openai_compatible',false,'{{}}','owner');
        INSERT INTO reward_definitions(id,org_id,project_id,name,created_by) VALUES ('{def}','{o}','{p}','judge','owner');
        INSERT INTO reward_versions(id,org_id,project_id,reward_id,version_no,state,policy,content_sha256,hash_inputs,sandbox_tier,created_by) VALUES ('{version}','{o}','{p}','{def}',1,'PUBLISHED','{policy}',repeat('a',64),'{{}}','standard','owner');")).await;
    let mut tx = core.db.db().begin().await.unwrap();
    let row = store::lock_version(&mut tx, version)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        check_publish(&mut tx, &row, "owner")
            .await
            .unwrap_err()
            .code(),
        "MRL-STATE-390"
    );
    let notice = notices::text(notices::DISTILLATION).unwrap();
    notices::acknowledge(&mut tx, (o, p), prv, "judge_rewards", &notice, "owner")
        .await
        .unwrap();
    check_publish(&mut tx, &row, "owner").await.unwrap();
    assert!(check_publish(&mut tx, &row, "other").await.is_err());
    tx.commit().await.unwrap();
    let request = json!({"name":"notice","algorithm_id":"grpo","base_model_version_id":ModelVersionId::new().to_string(),"reward_version_id":RewardVersionId::from_uuid(version).to_string(),"dataset_version_ids":[]});
    let reply = core
        .call_with(
            Method::POST,
            &format!("/api/v1/projects/{project}/runs"),
            &auth,
            Some(request),
            &[("Idempotency-Key", "p46-notice-denied")],
        )
        .await;
    assert_eq!(reply.status, 409, "{}", reply.text());
    assert_eq!(reply.json()["code"], "MRL-STATE-390");
    core.stop().await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL"]
async fn p46_duplicate_sampling_and_restart_keep_one_task_and_lineage() {
    let (core, _sb, auth, org, project, _tmp) = setup().await;
    let o = org.as_uuid();
    let seed = crate::p22_telemetry::seed_run_in(
        &core.db,
        crate::p22_telemetry::Seeded {
            org: o,
            project: project.as_uuid(),
            run: Uuid::now_v7(),
            job: Uuid::now_v7(),
            attempt: Uuid::now_v7(),
            attempt_no: 1,
            node: Uuid::now_v7(),
        },
        json!({}),
    )
    .await;
    let (r, j, a, c) = (seed.run, seed.job, seed.attempt, Uuid::now_v7());
    let store = ArtifactsModule::new(core.db.db().clone(), &core.config).store();
    let st = store.org_store(&org.to_string()).await.unwrap();
    let samples = (0..32)
        .flat_map(|i| {
            ["A","B"].map(|text| json!({
        "sample_id":format!("{i}-{text}"),
        "prompt":format!("Request {i:04}: Reply with the first letter of the alphabet. Answer:"),
        "group_id":format!("g{i}"),"completion":text,"truncated":false,
        "completion_tokens":1,"policy_version":0
    }))
        })
        .collect::<Vec<_>>();
    let bytes = serde_json::to_vec(&json!({"samples":samples})).unwrap();
    let sha = mrl_storage::sha256_hex(&bytes);
    let key = st.keys().blob(&sha).unwrap();
    st.put(&key, bytes.into()).await.unwrap();
    core.db.seed(&format!("INSERT INTO checkpoints(id,org_id,storage_org,run_id,job_id,attempt_id,attempt_epoch,global_step,kind,layout,state) VALUES ('{c}','{o}','{org}','{r}','{j}','{a}',1,1,'full_resume','fake-v1','COMMITTED');
        UPDATE runs SET status_summary='PAUSED',latest_committed_checkpoint_id='{c}' WHERE id='{r}';
        UPDATE jobs SET state='PAUSED' WHERE id='{j}';
        INSERT INTO samples(org_id,run_id,attempt_id,worker_seq,step,object_key,count,sha256) VALUES ('{o}','{r}','{a}',1,1,'{key}',64,'{sha}');")).await;
    let url = format!("/api/v1/projects/{project}/feedback/rounds");
    let body = json!({"run_id":seed.run_id(),"checkpoint_id":CheckpointId::from_uuid(c).to_string(),"guidelines":"Choose the first letter."});
    let (one, two) = tokio::join!(
        core.call(Method::POST, &url, &auth, Some(body.clone())),
        core.call(Method::POST, &url, &auth, Some(body.clone()))
    );
    assert_eq!(one.status, 200, "{}", one.text());
    assert_eq!(one.json(), two.json());
    let cfg = core.config.clone();
    let core = core.restart(cfg).await;
    let replay = core.call(Method::POST, &url, &auth, Some(body)).await;
    assert_eq!(replay.json(), one.json());
    let rows = core.call(Method::GET, &url, &auth, None).await;
    assert_eq!(rows.json(), json!([one.json()]));
    assert_eq!(core.db.count("feedback_items").await, 32);
    let edges: i64 =
        sqlx::query_scalar("SELECT count(*) FROM lineage_edges WHERE from_kind='fbt' AND to_id=$1")
            .bind(c)
            .fetch_one(core.db.pool())
            .await
            .unwrap();
    assert_eq!(edges, 1);
    let response = one.json();
    let task = response["task_id"].as_str().unwrap();
    let me = core
        .call(Method::GET, "/api/v1/auth/me", &auth, None)
        .await
        .json();
    let person = me["user"]["id"].as_str().unwrap();
    let base = format!("/api/v1/feedback/tasks/{task}");
    let member = core
        .call(
            Method::PUT,
            &format!("{base}/members/{person}"),
            &auth,
            Some(json!({"member":true,"pii_allowed":false})),
        )
        .await;
    assert_eq!(member.status, 204, "{}", member.text());
    for _ in 0..32 {
        let next = core
            .call(Method::POST, &format!("{base}/next-item"), &auth, None)
            .await;
        assert_eq!(next.status, 200, "{}", next.text());
        let item = next.json();
        let id = item["id"].as_str().unwrap();
        let choice = if item["left"] == "A" { "left" } else { "right" };
        let record = core
            .call(
                Method::POST,
                &format!("/api/v1/feedback/items/{id}/records"),
                &auth,
                Some(json!({"lease_id":item["lease_id"],"value":{"choice":choice},"time_ms":5000})),
            )
            .await;
        assert_eq!(record.status, 201, "{}", record.text());
    }
    let dataset = core
        .call(
            Method::POST,
            &format!("/api/v1/projects/{project}/datasets"),
            &auth,
            Some(json!({"name":"m3-pairs"})),
        )
        .await;
    assert_eq!(dataset.status, 201, "{}", dataset.text());
    let export = core
        .call_with(
            Method::POST,
            &format!("{base}:export"),
            &auth,
            Some(json!({"dataset_id":dataset.json()["id"]})),
            &[("Idempotency-Key", "round-export")],
        )
        .await;
    assert_eq!(export.status, 202, "{}", export.text());
    assert_eq!(export.json()["rows"], 32);
    let listed = core.call(Method::GET, &url, &auth, None).await.json();
    assert_eq!(
        listed[0]["dataset_version_id"],
        export.json()["dataset_version_id"]
    );
    let key: String =
        sqlx::query_scalar("SELECT object_key FROM dataset_files WHERE role='original'")
            .fetch_one(core.db.pool())
            .await
            .unwrap();
    let bytes = st.get(&key).await.unwrap();
    for line in std::str::from_utf8(&bytes).unwrap().lines() {
        let row: serde_json::Value = serde_json::from_str(line).unwrap();
        assert_eq!(row["chosen"], "A", "{row}");
        assert_eq!(row["rejected"], "B", "{row}");
    }
    if let Some(path) = std::env::var_os("MRL_M3_FEEDBACK") {
        use std::io::Write;
        std::fs::File::create_new(path)
            .unwrap()
            .write_all(&bytes)
            .unwrap();
    }
    core.stop().await;
}
