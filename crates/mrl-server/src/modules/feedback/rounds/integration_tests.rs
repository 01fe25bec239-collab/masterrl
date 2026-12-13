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
    cfg.server.rate_limit.principal.burst = 160;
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
    let blocked = Uuid::now_v7();
    core.db.seed(&format!(r#"INSERT INTO reward_versions(id,org_id,project_id,reward_id,version_no,state,policy,content_sha256,hash_inputs,sandbox_tier,created_by,exec_sha256,test_summary,regression)
        VALUES ('{blocked}','{o}','{p}','{def}',2,'TESTING','{policy}',repeat('b',64),'{{}}','standard','owner',repeat('c',64),'{{"passed":true}}','{{"against_version_id":"{}"}}');"#,RewardVersionId::from_uuid(version))).await;
    let publish = core
        .call(
            Method::POST,
            &format!(
                "/api/v1/reward-versions/{}:publish",
                RewardVersionId::from_uuid(blocked)
            ),
            &auth,
            None,
        )
        .await;
    assert_eq!(publish.status, 409, "{}", publish.text());
    assert_eq!(
        publish.json()["code"],
        "MRL-STATE-390",
        "{}",
        publish.text()
    );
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
    sqlx::query("UPDATE ai_providers SET kind='custom_command',command=jsonb_build_object('program','/bin/true') WHERE id=$1").bind(prv).execute(&mut *tx).await.unwrap();
    assert_eq!(
        check_publish(&mut tx, &row, "owner")
            .await
            .unwrap_err()
            .code(),
        "MRL-RWD-461"
    );
    sqlx::query("UPDATE ai_providers SET kind='openai_compatible',command=NULL WHERE id=$1")
        .bind(prv)
        .execute(&mut *tx)
        .await
        .unwrap();
    let notice = notices::text(notices::DISTILLATION).unwrap();
    notices::acknowledge(&mut tx, (o, p), prv, "judge_rewards", &notice, "owner")
        .await
        .unwrap();
    check_publish(&mut tx, &row, "owner").await.unwrap();
    assert!(check_publish(&mut tx, &row, "other").await.is_err());
    tx.commit().await.unwrap();
    managed_probe(&core, o, p, version).await;
    let dataset = mrl_domain::ids::DatasetVersionId::new();
    let model = ModelVersionId::new();
    core.db.seed(&format!(r#"INSERT INTO models(id,org_id,project_id,name,created_by)
        VALUES ('{m}','{o}','{p}','tiny','seed');
        INSERT INTO model_versions(id,org_id,project_id,model_id,seq,kind,source_kind,
            source_ref,state,family,chat_template_sha256,license_sha256,weights_sha256,created_by)
        VALUES ('{mv}','{o}','{p}','{m}',1,'full_weights','upload','{{}}','READY','decoder',
            decode(repeat('ab',32),'hex'),decode(repeat('ab',32),'hex'),decode(repeat('cd',32),'hex'),'seed');
        INSERT INTO license_acknowledgements(org_id,project_id,model_id,user_id,license_text_sha256)
        VALUES ('{o}','{p}','{m}','seed',decode(repeat('ab',32),'hex'));
        INSERT INTO datasets(id,org_id,project_id,name,created_by)
        VALUES ('{d}','{o}','{p}','prompts','seed');
        INSERT INTO dataset_versions(id,org_id,dataset_id,seq,schema_id,state,source_kind,content_sha256,ready_at,row_count,created_by)
        VALUES ('{dv}','{o}','{d}',1,'rl.prompt.v1','READY','upload',decode(repeat('11',32),'hex'),now(),32,'seed');
        INSERT INTO compute_pools(id,org_id,name) VALUES ('{pool}','{o}','CPU');
        INSERT INTO compute_nodes(id,pool_id,hostname,lifecycle,status,inventory)
        VALUES (gen_random_uuid(),'{pool}','cpu','STATIC','ONLINE','{{"platform":"PLATFORM_LINUX","arch":"x86_64"}}');
        UPDATE engine_versions SET status='ENABLED',probe_results='{{"cpu":{{"status":"ENABLED"}}}}'
        WHERE engine_id IN (SELECT id FROM training_engines WHERE name='trl');"#,
        m=Uuid::now_v7(),mv=model.as_uuid(),d=Uuid::now_v7(),dv=dataset.as_uuid(),pool=Uuid::now_v7())).await;
    let request = json!({"name":"notice","algorithm_id":"grpo","config":{"common":{"engine":"trl","update":{"strategy":"full"}}},
        "base_model_version_id":model.to_string(),"reward_version_id":RewardVersionId::from_uuid(version).to_string(),
        "dataset_version_ids":[dataset.to_string()],"resources":{"roles":[{"role":"trainer","replicas":1,"gpu_count":0,"cpu_millis":1000,"mem_bytes":4294967296_u64}]}});
    let reply = core
        .call_with(
            Method::POST,
            &format!("/api/v1/projects/{project}/runs"),
            &auth,
            Some(request.clone()),
            &[("Idempotency-Key", "p46-notice-denied")],
        )
        .await;
    assert_eq!(reply.status, 409, "{}", reply.text());
    assert_eq!(reply.json()["code"], "MRL-STATE-390");
    // The real submit transaction records the consenting actor, even for a different author.
    let consent = core
        .call(
            Method::POST,
            &format!(
                "/api/v1/providers/{}/notice:acknowledge",
                provider_id_text(prv)
            ),
            &auth,
            Some(json!({"use":"judge_rewards","notice":"distillation","version":1})),
        )
        .await;
    assert_eq!(consent.status, 200, "{}", consent.text());
    for (inherited, level) in [(true, "internal"), (false, "restricted-pii")] {
        let dv = dataset.as_uuid();
        let artifact = mrl_domain::ids::ArtifactId::new();
        core.db.seed(&format!("UPDATE dataset_versions SET inherited_restricted_pii={inherited},artifact_id='{art}' WHERE id='{dv}';
            UPDATE datasets SET sensitivity='{level}' WHERE id=(SELECT dataset_id FROM dataset_versions WHERE id='{dv}');",art=artifact.as_uuid())).await;
        let denied = core
            .call_with(
                Method::POST,
                &format!("/api/v1/projects/{project}/runs"),
                &auth,
                Some(request.clone()),
                &[("Idempotency-Key", "p46-private")],
            )
            .await;
        assert_eq!(denied.status, 403, "{}", denied.text());
        for compare in [false, true] {
            let mut tx = core.db.db().begin().await.unwrap();
            let source = json!({"dataset_artifact_id":artifact.to_string()});
            let request = if compare {
                json!({"samples":source})
            } else {
                source
            };
            let error = mrl_server::modules::reward_compare::record_preview(
                &mut tx,
                &row,
                Uuid::now_v7(),
                "owner",
                &request,
            )
            .await
            .unwrap_err();
            assert_eq!(error.code(), "MRL-PERM-270");
        }
    }
    core.db
        .seed("UPDATE datasets SET sensitivity='internal'")
        .await;
    let submitted = core
        .call_with(
            Method::POST,
            &format!("/api/v1/projects/{project}/runs"),
            &auth,
            Some(request),
            &[("Idempotency-Key", "p46-notice-accepted")],
        )
        .await;
    assert_eq!(submitted.status, 201, "{}", submitted.text());
    assert_eq!(submitted.json()["state"], "QUEUED", "{}", submitted.text());
    let job = submitted.json()["job_id"]
        .as_str()
        .unwrap()
        .parse::<mrl_domain::ids::JobId>()
        .unwrap()
        .as_uuid();
    let uses = || {
        sqlx::query_scalar::<_,String>("SELECT u.used_by FROM provider_uses u JOIN jobs j ON j.id=u.job_id
        WHERE j.id=$1 AND u.provider_id=$2 AND u.use_kind='judge_rewards' AND u.provider->>'kind'='openai_compatible'
        AND u.notices->0->>'version'='1' AND length(u.notices->0->>'text_sha256')=64 ORDER BY u.created_at,u.id")
        .bind(job).bind(prv)
    };
    let first = uses().fetch_all(core.db.pool()).await.unwrap();
    assert_eq!(first.len(), 1);
    let actor: String = sqlx::query_scalar("SELECT created_by FROM jobs WHERE id=$1")
        .bind(job)
        .fetch_one(core.db.pool())
        .await
        .unwrap();
    assert_eq!(first[0], actor);
    // Simulate a superseded notice with a real, readable resume point.
    let r = submitted.json()["id"]
        .as_str()
        .unwrap()
        .parse::<mrl_domain::ids::RunId>()
        .unwrap();
    let (a, c) = (Uuid::now_v7(), CheckpointId::new());
    let path = format!("orgs/{org}/checkpoints/{c}/state");
    let store = ArtifactsModule::new(core.db.db().clone(), &core.config).store();
    store
        .org_store(&org.to_string())
        .await
        .unwrap()
        .put(&path, "state".into())
        .await
        .unwrap();
    core.db.seed(&format!("UPDATE jobs SET state='PAUSED',epoch=1 WHERE id='{job}';
        INSERT INTO job_attempts(id,org_id,job_id,attempt_no,epoch,state,ended_at)
        VALUES ('{a}','{o}','{job}',1,1,'EXITED_ERROR',now());
        INSERT INTO checkpoints(id,org_id,storage_org,run_id,job_id,attempt_id,attempt_epoch,global_step,kind,layout,state,committed_at)
        VALUES ('{checkpoint}','{o}','{org}','{run}','{job}','{a}',1,10,'full_resume','hf-trainer-v1','COMMITTED',now());
        UPDATE checkpoints SET hf_resume_files=ARRAY['model.safetensors'] WHERE id='{checkpoint}';
        INSERT INTO checkpoint_files(checkpoint_id,org_id,path,role,object_key,sha256,size_bytes)
        SELECT '{checkpoint}','{o}',path,role,'{path}',decode('{sha}','hex'),5
        FROM (VALUES ('model.safetensors','weights'),('optimizer.pt','optimizer'),
            ('scheduler.pt','scheduler'),('rng_state.pth','rng'),('trainer_state.json','trainer_state')) f(path,role);
        UPDATE runs SET latest_committed_checkpoint_id='{checkpoint}',status_summary='PAUSED' WHERE id='{run}';
        DELETE FROM provider_notice_acks WHERE provider_id='{prv}';",
        checkpoint=c.as_uuid(),run=r.as_uuid(),sha=mrl_storage::sha256_hex(b"state"))).await;
    // A queued training attempt must not follow an edited provider URL.
    core.db
        .seed(&format!(
            "UPDATE ai_providers SET base_url='https://other.invalid/v1' WHERE id='{prv}'"
        ))
        .await;
    let mut tx = core.db.db().begin().await.unwrap();
    notices::acknowledge(&mut tx, (o, p), prv, "judge_rewards", &notice, &actor)
        .await
        .unwrap();
    tx.commit().await.unwrap();
    let failure = training_launch_failure(&core, o, job, a).await;
    assert!(failure.contains("judge settings"), "{failure}");
    core.db
        .seed("UPDATE ai_providers SET base_url=NULL; DELETE FROM provider_notice_acks")
        .await;
    let resume = core
        .call(
            Method::POST,
            &format!("/api/v1/runs/{r}:resume"),
            &auth,
            None,
        )
        .await;
    assert_eq!(resume.json()["code"], "MRL-STATE-390", "{}", resume.text());
    assert_eq!(uses().fetch_all(core.db.pool()).await.unwrap(), first);
    // In-place resume rechecks and records a fresh authorization on the same job.
    let mut tx = core.db.db().begin().await.unwrap();
    notices::acknowledge(&mut tx, (o, p), prv, "judge_rewards", &notice, &actor)
        .await
        .unwrap();
    tx.commit().await.unwrap();
    let resumed = core
        .call(
            Method::POST,
            &format!("/api/v1/runs/{r}:resume"),
            &auth,
            None,
        )
        .await;
    assert_eq!(resumed.status, 200, "{}", resumed.text());
    assert_eq!(
        uses().fetch_all(core.db.pool()).await.unwrap(),
        vec![actor.clone(), actor]
    );
    core.stop().await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL"]
async fn p46_duplicate_sampling_and_restart_keep_one_task_and_lineage() {
    let (core, sb, auth, org, project, _tmp) = setup().await;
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
    // Fill page one with a different attempt at the same step.
    let old = Uuid::now_v7();
    let old_bytes = serde_json::to_vec(&json!({"samples":vec![samples[0].clone();500]})).unwrap();
    let old_sha = mrl_storage::sha256_hex(&old_bytes);
    let old_key = st.keys().blob(&old_sha).unwrap();
    st.put(&old_key, old_bytes.into()).await.unwrap();
    core.db
        .seed(&format!(
            "UPDATE samples SET id=10000 WHERE run_id='{r}';
        INSERT INTO samples(org_id,run_id,attempt_id,worker_seq,step,object_key,count,sha256)
        VALUES ('{o}','{r}','{old}',2,1,'{old_key}',500,'{old_sha}');"
        ))
        .await;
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
    let exported = export.json()["dataset_version_id"]
        .as_str()
        .unwrap()
        .parse::<mrl_domain::ids::DatasetVersionId>()
        .unwrap()
        .as_uuid();
    let mut children = Vec::new();
    for method in ["dpo", "reward_model"] {
        let child = Uuid::now_v7();
        children.push(child);
        use mrl_server::modules::{
            jobs::{SubmissionResolver, SubmitScope},
            reward_compare::Managed,
        };
        let scope = SubmitScope {
            org_id: o,
            project_id: project.as_uuid(),
            kind: "TRAIN".into(),
            algorithm_id: method.into(),
            base_model_version_id: Uuid::now_v7(),
            dataset_version_ids: vec![exported],
            reward_version_id: None,
            parent_checkpoint_id: None,
            resources: mrl_domain::resources::ResourceRequest { roles: vec![] },
            estimate_id: None,
            notes: Default::default(),
        };
        let mut tx = core.db.db().begin().await.unwrap();
        sqlx::query("INSERT INTO runs(id,org_id,project_id,experiment_id,name,kind,algorithm_id,
                base_model_version_id,submit_key,submit_fingerprint,created_by)
            SELECT $2,org_id,project_id,experiment_id,$3,'TRAIN',$3,base_model_version_id,$3,submit_fingerprint,created_by
            FROM runs WHERE id=$1").bind(r).bind(child).bind(method).execute(&mut *tx).await.unwrap();
        sqlx::query("INSERT INTO run_configs(run_id,org_id,submitted,resolved,resolved_sha256,dataset_version_ids,seeds)
            SELECT $2,org_id,submitted,resolved,resolved_sha256,ARRAY[$3::uuid],seeds FROM run_configs WHERE run_id=$1")
            .bind(r).bind(child).bind(exported).execute(&mut *tx).await.unwrap();
        Managed(core.db.db().clone())
            .record(&mut tx, child, &scope)
            .await
            .unwrap();
        tx.commit().await.unwrap();
        let path: bool = sqlx::query_scalar(
            "SELECT EXISTS (SELECT 1 FROM lineage_edges x
            JOIN lineage_edges y ON y.from_id=x.to_id AND y.relation='labelled_from'
            JOIN lineage_edges z ON z.from_id=y.to_id AND z.relation='generated_by'
            JOIN lineage_edges w ON w.to_id=z.to_id AND w.relation='produced'
            WHERE x.from_id=$1 AND x.relation='trained_on' AND w.from_id=$2)",
        )
        .bind(child)
        .bind(r)
        .fetch_one(core.db.pool())
        .await
        .unwrap();
        assert!(path);
    }
    let listed = core.call(Method::GET, &url, &auth, None).await.json();
    assert_eq!(listed.as_array().unwrap().len(), 2);
    assert!(listed[0]["training_run_id"].is_string());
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
    // A child trained on restricted feedback must never copy its prompts into a task.
    let child = children[0];
    let (job, attempt, checkpoint) = (Uuid::now_v7(), Uuid::now_v7(), Uuid::now_v7());
    core.db.seed(&format!("UPDATE datasets SET sensitivity='restricted-pii' WHERE id=(SELECT dataset_id FROM dataset_versions WHERE id='{exported}');
        INSERT INTO jobs(id,org_id,project_id,kind,run_id,state,epoch,resource_request,retry_policy,created_by)
        SELECT '{job}',org_id,project_id,kind,'{child}','PAUSED',1,resource_request,retry_policy,created_by FROM jobs WHERE id='{j}';
        INSERT INTO job_attempts(id,org_id,job_id,attempt_no,epoch,state) VALUES ('{attempt}','{o}','{job}',1,1,'RUNNING');
        INSERT INTO checkpoints(id,org_id,storage_org,run_id,job_id,attempt_id,attempt_epoch,global_step,kind,layout,state) VALUES ('{checkpoint}','{o}','{org}','{child}','{job}','{attempt}',1,1,'full_resume','fake-v1','COMMITTED');
        UPDATE runs SET status_summary='PAUSED',latest_committed_checkpoint_id='{checkpoint}' WHERE id='{child}';
        INSERT INTO samples(org_id,run_id,attempt_id,worker_seq,step,object_key,count,sha256)
        SELECT org_id,'{child}','{attempt}',worker_seq,step,object_key,count,sha256 FROM samples WHERE run_id='{r}' AND attempt_id='{a}';")).await;
    // A worker cannot bypass its launch permission by sending a raw P22 batch.
    let source = crate::p22_telemetry::Seeded {
        org: o,
        project: project.as_uuid(),
        job,
        run: child,
        attempt,
        attempt_no: 1,
        node: seed.node,
    };
    core.db
        .seed(&format!(
            "INSERT INTO attempt_placements(attempt_id,node_id,org_id,node_rank,rank_lo,rank_hi)
        VALUES ('{attempt}','{node}','{o}',0,0,0);",
            node = seed.node
        ))
        .await;
    private_samples(&core, &source, exported).await;
    let before = core.db.count("feedback_tasks").await;
    let restricted = core.call(Method::POST,&url,&auth,Some(json!({
        "run_id":mrl_domain::ids::RunId::from_uuid(child).to_string(),
        "checkpoint_id":CheckpointId::from_uuid(checkpoint).to_string(),"guidelines":"Choose A."
    }))).await;
    assert_eq!(restricted.status, 409, "{}", restricted.text());
    assert!(
        restricted.text().contains("sharing answers"),
        "{}",
        restricted.text()
    );
    assert_eq!(before, core.db.count("feedback_tasks").await);
    if let Some(python) = std::env::var_os("MRL_M3_PYTHON") {
        let stage = tempfile::tempdir().unwrap();
        let source = stage.path().join("feedback.jsonl");
        std::fs::write(&source, &bytes).unwrap();
        let result = stage.path().join("policy");
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let status = std::process::Command::new(python)
            .current_dir(root)
            .env("MRL_M3_FEEDBACK", source)
            .env("MRL_M3_RESULT", &result)
            .args([
                "-m",
                "pytest",
                "-sq",
                "tests/e2e/m3",
                "python/mrl-rewards/tests/builtin",
                "python/mrl-rewards/tests/scorers",
            ])
            .status()
            .unwrap();
        assert!(status.success());
        promote(&core, &sb, &auth, org, project, &result).await;
        let mut cfg = core.config.clone();
        cfg.server.mode = Mode::Solo;
        let core = core.restart(cfg).await;
        trainer_rounds(&core, &Auth::Launch, org, project, &result).await;
        core.stop().await;
        return;
    }
    core.stop().await;
}

async fn trainer_rounds(
    core: &CoreServer,
    auth: &Auth,
    org: OrgId,
    project: ProjectId,
    result: &std::path::Path,
) {
    use crate::p22_telemetry::{relay, seed_run_in, Seeded};
    use mrl_proto::worker::v1::{worker_message::Body as WorkerBody, SampleBatch};
    use mrl_server::modules::{
        nodes::lanes::{LaneItem, LaneKind, LaneSink},
        telemetry::{Ingest, MetricObservers, MetricsSink},
    };
    use prost::Message;
    let o = org.as_uuid();
    let seed = seed_run_in(
        &core.db,
        Seeded {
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
    let (r, j, a) = (seed.run, seed.job, seed.attempt);
    let store = ArtifactsModule::new(core.db.db().clone(), &core.config).store();
    let sink = MetricsSink(Arc::new(Ingest::new(
        core.db.db().clone(),
        store,
        MetricObservers::new(),
        1000,
    )));
    let url = format!("/api/v1/projects/{project}/feedback/rounds");
    let mut tasks = Vec::new();
    for i in 0..2 {
        let bytes = std::fs::read(result.join(format!("round-{i}.pb"))).unwrap();
        let batch = SampleBatch::decode(bytes.as_slice()).unwrap();
        let step = batch.step;
        let seq = i + 1;
        core.db.seed(&format!("UPDATE jobs SET state='RUNNING' WHERE id='{j}'; UPDATE runs SET status_summary='RUNNING',created_by='local-owner' WHERE id='{r}';")).await;
        sink.deliver(LaneItem {
            node_id: seed.node,
            session_epoch: 1,
            lane: LaneKind::Metrics,
            stream: mrl_proto::agent::v1::Lane::Bulk,
            seq,
            dropped_before: 0,
            message: relay(&seed, seq, WorkerBody::Samples(batch)),
        })
        .await
        .unwrap();
        let c = Uuid::now_v7();
        core.db.seed(&format!("INSERT INTO checkpoints(id,org_id,storage_org,run_id,job_id,attempt_id,attempt_epoch,global_step,kind,layout,state) VALUES ('{c}','{o}','{org}','{r}','{j}','{a}',1,{step},'full_resume','fake-v1','COMMITTED');
            UPDATE runs SET status_summary='PAUSED',latest_committed_checkpoint_id='{c}' WHERE id='{r}';
            UPDATE jobs SET state='PAUSED' WHERE id='{j}';")).await;
        let created=core.call(Method::POST,&url,auth,Some(json!({"run_id":seed.run_id(),"checkpoint_id":CheckpointId::from_uuid(c).to_string(),"guidelines":"Choose the first letter."}))).await;
        assert_eq!(created.status, 200, "{}", created.text());
        assert!(created.json()["pairs"].as_u64().unwrap() > 0);
        let task = created.json()["task_id"].as_str().unwrap().to_owned();
        let base = format!("/api/v1/feedback/tasks/{task}");
        let member = core
            .call(
                Method::PUT,
                &format!("{base}/members/local-owner"),
                auth,
                Some(json!({"member":true,"pii_allowed":false})),
            )
            .await;
        assert_eq!(member.status, 204, "{}", member.text());
        let item = core
            .call(Method::POST, &format!("{base}/next-item"), auth, None)
            .await;
        assert_eq!(item.status, 200, "{}", item.text());
        let pair = item.json();
        let id = pair["id"].as_str().unwrap();
        let choice = if pair["left"] == "A" { "left" } else { "right" };
        let vote = core
            .call(
                Method::POST,
                &format!("/api/v1/feedback/items/{id}/records"),
                auth,
                Some(json!({"lease_id":pair["lease_id"],"value":{"choice":choice},"time_ms":5000})),
            )
            .await;
        assert_eq!(vote.status, 201, "{}", vote.text());
        tasks.push(task);
    }
    assert_ne!(tasks[0], tasks[1]);
}

// As in P32, stage the worker's committed samples in the isolated store. The verifier,
// independent gate and separate approval all run against the same held-out predictions.
async fn promote(
    core: &CoreServer,
    sb: &MockSupabase,
    owner: &Auth,
    org: OrgId,
    project: ProjectId,
    output: &std::path::Path,
) {
    use mrl_domain::ids::{DatasetVersionId, EvaluationId, RunId};
    use mrl_server::modules::{
        evals::verifier::EvalResults,
        jobs::{CompletionVerifier, JobTransitions, Verification},
    };
    let samples = std::fs::read(output.join("samples.jsonl")).unwrap();
    let sha = mrl_storage::sha256_hex(&samples);
    let weights =
        mrl_storage::sha256_hex(&std::fs::read(output.join("model.safetensors")).unwrap());
    let (o, p, m, v, d, dv) = (
        org.as_uuid(),
        project.as_uuid(),
        Uuid::now_v7(),
        ModelVersionId::new(),
        Uuid::now_v7(),
        DatasetVersionId::new(),
    );
    core.db.seed(&format!("INSERT INTO models(id,org_id,project_id,name,created_by) VALUES ('{m}','{o}','{p}','grpo','trainer');
        INSERT INTO model_versions(id,org_id,project_id,model_id,seq,kind,source_kind,source_ref,state,license_kind,license_sha256,weights_sha256,created_by)
         VALUES ('{mv}','{o}','{p}','{m}',1,'full_weights','upload','{{}}','READY','spdx',decode(repeat('ab',32),'hex'),decode('{weights}','hex'),'trainer');
        INSERT INTO datasets(id,org_id,project_id,name,eval_set,created_by) VALUES ('{d}','{o}','{p}','letters',true,'trainer');
        INSERT INTO dataset_versions(id,org_id,dataset_id,seq,schema_id,state,source_kind,content_sha256,ready_at,row_count,created_by)
         VALUES ('{data}','{o}','{d}',1,'eval.v1','READY','upload',decode('{sha}','hex'),now(),16,'trainer');",
        mv=v.as_uuid(),data=dv.as_uuid())).await;
    let url = format!("/api/v1/projects/{project}");
    let suite=core.call(Method::POST,&format!("{url}/eval-suites"),owner,Some(json!({
        "name":"letters","sealed":false,"spec":{"tasks":[{"id":"letters","provider":"custom","dataset_version_id":dv,
        "metrics":[{"name":"exact_match"}],"primary_metric":"exact_match"}],"min_paired":3}}))).await;
    assert_eq!(suite.status, 201, "{}", suite.text());
    let gate=core.call(Method::PUT,&format!("{url}/promotion-policy"),owner,Some(json!({
        "gates":[{"suite_id":suite.json()["id"],"task":"letters","metric":"exact_match","min_value":0.75}]
    }))).await;
    assert_eq!(gate.status, 200, "{}", gate.text());
    let start=core.call_with(Method::POST,&format!("{url}/evaluations"),owner,
        Some(json!({"suite_version_id":suite.json()["versions"][0]["id"],"model_version_id":v,"use_gpu":false})),&[("Idempotency-Key","m3-eval")]).await;
    assert_eq!(start.status, 201, "{}", start.text());
    let ev: EvaluationId = start.json()["id"].as_str().unwrap().parse().unwrap();
    let (run, job): (Uuid, Uuid) = sqlx::query_as(
        "SELECT e.run_id,j.id FROM evaluations e JOIN jobs j ON j.run_id=e.run_id WHERE e.id=$1",
    )
    .bind(ev.as_uuid())
    .fetch_one(core.db.pool())
    .await
    .unwrap();
    let (attempt, ck) = (Uuid::now_v7(), Uuid::now_v7());
    let key = format!(
        "orgs/{org}/runs/{}/checkpoints/{ck}/samples.jsonl",
        RunId::from_uuid(run)
    );
    let store = ArtifactsModule::new(core.db.db().clone(), &core.config).store();
    let len = samples.len();
    store
        .org_store(&org.to_string())
        .await
        .unwrap()
        .put(&key, samples.into())
        .await
        .unwrap();
    core.db.seed(&format!("UPDATE jobs SET state='FINALIZING' WHERE id='{job}';
        UPDATE evaluations SET state='PENDING',state_reason=NULL,finished_at=NULL WHERE id='{eval}';
        INSERT INTO job_attempts(id,org_id,job_id,attempt_no,epoch,state) VALUES ('{attempt}','{o}','{job}',1,0,'EXITED_OK');
        INSERT INTO checkpoints(id,org_id,storage_org,run_id,job_id,attempt_id,attempt_epoch,global_step,kind,layout,state,is_final)
         VALUES ('{ck}','{o}','{org}','{run}','{job}','{attempt}',0,16,'weights_only','mrl-eval-progress-v1','COMMITTED',true);
        INSERT INTO checkpoint_files(checkpoint_id,org_id,path,role,object_key,sha256,size_bytes)
         VALUES ('{ck}','{o}','samples.jsonl','other','{key}',decode('{sha}','hex'),{len});",eval=ev.as_uuid())).await;
    let mut tx = core.db.db().begin().await.unwrap();
    let row = JobTransitions::lock(&mut tx, o, job)
        .await
        .unwrap()
        .unwrap();
    drop(tx);
    let (verdict, write) = EvalResults::new(core.db.db().clone())
        .prepare(&row)
        .await
        .unwrap();
    assert_eq!(verdict, Verification::Verified);
    let mut tx = core.db.db().begin().await.unwrap();
    write.unwrap().commit(&mut tx).await.unwrap();
    tx.commit().await.unwrap();
    let request = core
        .call(
            Method::POST,
            &format!("/api/v1/model-versions/{v}:request-promotion"),
            owner,
            Some(json!({})),
        )
        .await;
    assert_eq!(request.status, 201, "{}", request.text());
    let data = request.json();
    assert_eq!(data["state"], "REQUESTED", "{data}");
    assert_eq!(data["gates"][0]["independent"], true);
    let id = data["id"].as_str().unwrap();
    let reviewer = MockUser::new("reviewer@example.com", "reviewer");
    let auth = Auth::Bearer(sb.access_token(&reviewer, 600));
    let me = core
        .call(Method::GET, "/api/v1/auth/me", &auth, None)
        .await
        .json();
    let user: UserId = me["user"]["id"].as_str().unwrap().parse().unwrap();
    let mut tx = core.db.db().begin().await.unwrap();
    bind_role(&mut tx, org, user, Role::Maintainer, Scope::Org)
        .await
        .unwrap();
    tx.commit().await.unwrap();
    let done = core
        .call(
            Method::POST,
            &format!("/api/v1/promotions/{id}:approve"),
            &auth,
            Some(json!({})),
        )
        .await;
    assert_eq!(done.status, 200, "{}", done.text());
    assert_eq!(done.json()["state"], "APPROVED");
}

#[tokio::test]
#[ignore = "requires PostgreSQL"]
async fn p46_model_pin_requires_license_and_one_reward_role() {
    use mrl_domain::resources::{ResourceRequest, WorkloadRole};
    use mrl_server::modules::{
        jobs::{SubmissionResolver, SubmitScope},
        reward_compare::Managed,
    };
    let (core, _sb, _auth, org, project, _tmp) = setup().await;
    let (o, p, m, mv, def, version) = (
        org.as_uuid(),
        project.as_uuid(),
        Uuid::now_v7(),
        ModelVersionId::new(),
        Uuid::now_v7(),
        Uuid::now_v7(),
    );
    let policy = json!({"spec":{"components":[{"id":"rm","use":"builtin/learned_rm@1","weight":1,"params":{"model_version_id":mv,"manifest_sha256":"cd".repeat(32)}}]}});
    core.db.seed(&format!("INSERT INTO models(id,org_id,project_id,name,created_by) VALUES ('{m}','{o}','{p}','quality','owner');
        INSERT INTO model_versions(id,org_id,project_id,model_id,seq,kind,source_kind,source_ref,state,license_kind,license_sha256,weights_sha256,manifest_sha256,created_by)
         VALUES ('{id}','{o}','{p}','{m}',1,'full_weights','upload','{{}}','READY','spdx',decode(repeat('ab',32),'hex'),decode(repeat('12',32),'hex'),decode(repeat('cd',32),'hex'),'owner');
        INSERT INTO model_files(model_version_id,org_id,path,role,object_key,sha256,size_bytes,format)
         VALUES ('{id}','{o}','preference.json','other','metadata',decode(repeat('11',32),'hex'),30,'json');
        INSERT INTO reward_definitions(id,org_id,project_id,name,created_by) VALUES ('{def}','{o}','{p}','model','owner');
        INSERT INTO reward_versions(id,org_id,project_id,reward_id,version_no,state,policy,content_sha256,hash_inputs,sandbox_tier,created_by) VALUES ('{version}','{o}','{p}','{def}',1,'PUBLISHED','{policy}',repeat('a',64),'{{}}','standard','owner');",id=mv.as_uuid())).await;
    let mut tx = core.db.db().begin().await.unwrap();
    let mut row = store::lock_version(&mut tx, version)
        .await
        .unwrap()
        .unwrap();
    assert!(check_publish(&mut tx, &row, "owner").await.is_err());
    sqlx::query("INSERT INTO license_acknowledgements(org_id,project_id,model_id,user_id,license_text_sha256) VALUES ($1,$2,$3,'owner',decode(repeat('ab',32),'hex'))")
        .bind(o).bind(p).bind(m).execute(&mut *tx).await.unwrap();
    check_publish(&mut tx, &row, "owner").await.unwrap();
    row.project_id = Uuid::now_v7();
    assert!(check_publish(&mut tx, &row, "owner").await.is_err());
    row.project_id = p;
    row.policy["spec"]["components"][0]["params"]["manifest_sha256"] = json!("00".repeat(32));
    assert!(check_publish(&mut tx, &row, "owner").await.is_err());
    tx.commit().await.unwrap();
    managed_probe(&core, o, p, version).await;
    let resolver = Managed(core.db.db().clone());
    let mut scope = SubmitScope {
        org_id: o,
        project_id: p,
        kind: "TRAIN".into(),
        algorithm_id: "grpo".into(),
        base_model_version_id: Uuid::now_v7(),
        dataset_version_ids: vec![],
        reward_version_id: Some(version),
        parent_checkpoint_id: None,
        resources: ResourceRequest { roles: vec![] },
        estimate_id: None,
        notes: Default::default(),
    };
    for _ in 0..2 {
        resolver
            .resolve(&mut scope, &json!({}), json!({}))
            .await
            .unwrap();
    }
    assert_eq!(scope.resources.roles.len(), 1);
    let role = &mut scope.resources.roles[0];
    assert_eq!(role.role, WorkloadRole::Reward);
    assert_eq!(role.gpu_count, 0);
    assert_eq!(role.mem_bytes, 4 << 30);
    role.replicas = 2;
    assert!(resolver
        .resolve(&mut scope, &json!({}), json!({}))
        .await
        .is_err());
    use mrl_server::modules::{
        audit::PgAuditSink,
        jobs::JobTransitions,
        rewards::submission::RewardVersions,
        scheduler::{
            self,
            pipeline::{LaunchPlan, Placement},
        },
    };
    scope.resources.roles[0].replicas = 1;
    scope.resources.roles[0].gpu_count = 1;
    assert!(resolver
        .resolve(&mut scope, &json!({}), json!({}))
        .await
        .is_err());
    scope.resources.roles[0].gpu_count = 0;
    let seed = crate::p22_telemetry::seed_run_in(
        &core.db,
        crate::p22_telemetry::Seeded {
            org: o,
            project: p,
            run: Uuid::now_v7(),
            job: Uuid::now_v7(),
            attempt: Uuid::now_v7(),
            attempt_no: 1,
            node: Uuid::now_v7(),
        },
        json!({}),
    )
    .await;
    let db = core.db.db();
    let mut tx = db.begin().await.unwrap();
    sqlx::query("UPDATE runs SET algorithm_id='grpo',reward_version_id=$1 WHERE id=$2")
        .bind(version)
        .bind(seed.run)
        .execute(&mut *tx)
        .await
        .unwrap();
    sqlx::query("UPDATE jobs SET current_attempt_id=$1 WHERE id=$2")
        .bind(seed.attempt)
        .bind(seed.job)
        .execute(&mut *tx)
        .await
        .unwrap();
    RewardVersions::new(db.clone())
        .record(&mut tx, seed.run, &scope)
        .await
        .unwrap();
    resolver.record(&mut tx, seed.run, &scope).await.unwrap();
    let job = JobTransitions::lock(&mut tx, o, seed.job)
        .await
        .unwrap()
        .unwrap();
    let attempt = JobTransitions::lock_attempt(&mut tx, o, seed.attempt)
        .await
        .unwrap()
        .unwrap();
    tx.commit().await.unwrap();
    let linked:bool=sqlx::query_scalar("SELECT EXISTS(SELECT 1 FROM lineage_edges e JOIN lineage_edges m ON e.to_id=m.from_id
        WHERE e.from_id=$1 AND e.relation='rewarded_by' AND m.relation='derived_from' AND m.to_id=$2)").bind(seed.run).bind(mv.as_uuid()).fetch_one(db.pool()).await.unwrap();
    assert!(linked);
    let mut plan = LaunchPlan::default();
    let placement = Placement {
        node_id: seed.node,
        roles: vec![("trainer".into(), vec![]), ("reward".into(), vec![])],
        cpu_millis: 2000,
        mem_bytes: 6 << 30,
    };
    plan.launch.roles = placement
        .roles
        .iter()
        .map(|(name, _)| mrl_proto::agent::v1::RoleLaunch {
            kind: name.clone(),
            role_id: name.clone(),
            primary: name == "trainer",
            count: 1,
            ..Default::default()
        })
        .collect();
    let pipeline =
        scheduler::registry::pipeline(db, &core.config, Arc::new(PgAuditSink::new(db.clone())));
    for c in pipeline.launch.iter().filter(|c| {
        matches!(
            c.name(),
            "run_config_spec" | "reward_inputs" | "managed-reward-inputs"
        )
    }) {
        c.contribute(&job, &attempt, &placement, &mut plan)
            .await
            .unwrap();
    }
    assert_eq!(plan.inputs.len(), 1);
    assert_eq!(plan.inputs[0].local_path, "reward_model/preference.json");
    let store = ArtifactsModule::new(db.clone(), &core.config).store();
    let st = store.org_store(&org.to_string()).await.unwrap();
    let bytes=serde_json::to_vec(&json!({"samples":[{"completion":" ","truncated":false,"reward_total":10.0},{"completion":"ok","truncated":false,"reward_total":2.0}]})).unwrap();
    let sha = mrl_storage::sha256_hex(&bytes);
    let key = st.keys().blob(&sha).unwrap();
    st.put(&key, bytes.into()).await.unwrap();
    sqlx::query("INSERT INTO samples(org_id,run_id,attempt_id,worker_seq,step,object_key,count,sha256,reward_max) VALUES($1,$2,$3,1,1,$4,2,$5,10)")
        .bind(o).bind(seed.run).bind(seed.attempt).bind(key).bind(sha).execute(db.pool()).await.unwrap();
    let read = || {
        sqlx::query_scalar::<_,f64>("SELECT p.value FROM metric_points p JOIN metric_series s ON s.id=p.series_id WHERE s.name='rl/audit/top_reward_rejection_rate' AND p.attempt_id=$1").bind(seed.attempt).fetch_all(db.pool())
    };
    tokio::time::timeout(std::time::Duration::from_secs(25), async {
        while read().await.unwrap().is_empty() {
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        }
    })
    .await
    .unwrap();
    assert_eq!(read().await.unwrap(), vec![1.0]);
    use mrl_server::modules::telemetry::{Ingest, MetricObservers};
    let observers = MetricObservers::new();
    let _watch = mrl_server::modules::safety::SafetyModule::with_observers(
        db.clone(),
        &observers,
        Arc::new(PgAuditSink::new(db.clone())),
    );
    let ingest = Ingest::new(db.clone(), store, observers, 1000);
    sqlx::query("INSERT INTO safety_run_settings(run_id,action,options) VALUES($1,'alert','{}') ON CONFLICT(run_id) DO UPDATE SET action='alert'").bind(seed.run).execute(db.pool()).await.unwrap();
    let mut states = Vec::new();
    for (seq, step, rate) in [
        (10, 500, 0.),
        (11, 1500, 0.4),
        (12, 1000, 0.4),
        (13, 2000, 0.4),
        (14, 2500, 0.0),
        (15, 3000, 0.0),
        (16, 4000, 0.0),
        (17, 4500, 0.0),
        (18, 3500, 0.4),
        // A late first clear completes a pair with the already delivered second clear.
        (19, 5500, 0.4),
        (20, 6500, 0.0),
        (21, 6000, 0.0),
        // Start the next case with a clear monitor, even if the previous check fails.
        (22, 7000, 0.0),
        // A late failure upgrades the next warning, then two clean audits resolve it.
        (23, 8000, 0.4),
        (24, 8500, 0.0),
        (25, 9000, 0.0),
        (26, 7500, 0.4),
        (27, 9500, 0.4),
        // Replaying an older streak must preserve this later, open warning.
        (28, 7750, 0.4),
    ] {
        send_metric(&core, &ingest, &seed, seq, AUDIT_RATE, step, rate).await;
        if seq >= 18 {
            let state:(i64,i16,i32,bool)=sqlx::query_as(
                "SELECT step,severity,clear_count,EXISTS(
                     SELECT FROM alerts WHERE scope_id=$1 AND code='MRL-RWD-460' AND state<>'RESOLVED')
                 FROM safety_monitors WHERE run_id=$1 AND detector='D-RH-04'")
                .bind(seed.run).fetch_one(db.pool()).await.unwrap();
            states.push(state);
        }
    }
    assert_eq!(
        states,
        vec![
            (4500, 0, 0, false),
            (5500, 1, 0, true),
            (6500, 1, 1, true),
            (6500, 0, 0, false),
            (7000, 0, 0, false),
            (8000, 1, 0, true),
            (8500, 1, 1, true),
            (9000, 0, 0, false),
            (9000, 0, 0, false),
            (9500, 1, 0, true),
            (9500, 1, 0, true),
        ]
    );
    let critical=sqlx::query_scalar::<_,i64>("SELECT step FROM safety_findings WHERE attempt_id=$1 AND detector='D-RH-04' AND severity=2 ORDER BY step").bind(seed.attempt).fetch_all(db.pool()).await.unwrap();
    assert_eq!(critical, vec![1500, 2000, 7750, 8000]);
    core.stop().await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL"]
async fn p46_judge_launch_and_failed_attempt_release() {
    use mrl_domain::{
        ids::{AttemptId, JobId},
        resources::ReservationOwner,
    };
    use mrl_proto::{
        agent::v1::{
            agent_message::Body, AgentMessage, AttemptPhase, AttemptStatus, Lane, RoleLaunch,
        },
        common::v1::{AttemptRef, Failure, FailureClass},
        worker::v1::ExitKind,
    };
    use mrl_server::modules::{
        audit::PgAuditSink,
        jobs::{Chains, JobTransitions},
        nodes::{
            lanes::{LaneItem, LaneKind, LaneRouter},
            NodesModule,
        },
        scheduler::{
            self,
            launch::Transfer,
            pipeline::{LaunchPlan, Placement},
            reservations, SchedulerModule,
        },
    };
    let (core, _sb, auth, org, project, _tmp) = setup().await;
    let (o, p, provider, def, v) = (
        org.as_uuid(),
        project.as_uuid(),
        Uuid::now_v7(),
        Uuid::now_v7(),
        Uuid::now_v7(),
    );
    let prv = provider_id_text(provider);
    let policy = json!({"spec":{"components":[{"id":"j","use":"judge/ai_judge@1","weight":1,"params":{"provider_id":prv,"criteria":[{"description":"Clear","weight":1}]}}]}});
    let (pool, node, a) = (Uuid::now_v7(), Uuid::now_v7(), Uuid::now_v7());
    core.db.seed(&format!("INSERT INTO compute_pools(id,org_id,name) VALUES ('{pool}','{o}','CPU');
        INSERT INTO compute_nodes(id,pool_id,hostname,lifecycle,status) VALUES ('{node}','{pool}','test','STATIC','ONLINE');
        INSERT INTO ai_providers(id,org_id,project_id,name,kind,open_weight,limits,created_by,model,base_url) VALUES ('{provider}','{o}','{p}','test','openai_compatible',false,'{{}}','owner','tiny','https://mock.invalid/v1');
        INSERT INTO reward_definitions(id,org_id,project_id,name,created_by) VALUES ('{def}','{o}','{p}','judge','owner');
        INSERT INTO reward_versions(id,org_id,project_id,reward_id,version_no,state,policy,content_sha256,hash_inputs,sandbox_tier,created_by) VALUES ('{v}','{o}','{p}','{def}',1,'DRAFT','{policy}',repeat('a',64),'{{}}','standard','owner');
        INSERT INTO reward_test_cases(version_id,org_id,position,name,sample,expect) VALUES ('{v}','{o}',0,'test','{{\"prompt\":\"Say A\",\"completion\":\"A\"}}','{{}}');")).await;
    let uri = format!(
        "/api/v1/reward-versions/{}:test",
        RewardVersionId::from_uuid(v)
    );
    let denied = core.call(Method::POST, &uri, &auth, None).await;
    assert_eq!(denied.json()["code"], "MRL-STATE-390", "{}", denied.text());
    assert_eq!(core.db.count("reward_reports").await, 0);
    let notice = core
        .call(
            Method::POST,
            &format!("/api/v1/providers/{prv}/notice:acknowledge"),
            &auth,
            Some(json!({"use":"judge_rewards","notice":"distillation","version":1})),
        )
        .await;
    assert_eq!(notice.status, 200, "{}", notice.text());
    let test = core.call(Method::POST, &uri, &auth, None).await;
    assert_eq!(test.status, 202, "{}", test.text());
    let recorded:bool=sqlx::query_scalar("SELECT EXISTS(SELECT 1 FROM provider_uses u JOIN reward_reports r ON r.job_id=u.job_id WHERE u.provider_id=$1 AND u.use_kind='judge_rewards' AND u.used_by=r.created_by AND u.provider->>'id'=$2 AND u.notices->0->>'version'='1' AND length(u.notices->0->>'text_sha256')=64)").bind(provider).bind(&prv).fetch_one(core.db.pool()).await.unwrap();
    assert!(recorded);
    let j: Uuid = sqlx::query_scalar("SELECT job_id FROM reward_reports WHERE version_id=$1")
        .bind(v)
        .fetch_one(core.db.pool())
        .await
        .unwrap();
    core.db.seed(&format!("UPDATE jobs SET state='RUNNING',epoch=1 WHERE id='{j}';
        INSERT INTO job_attempts(id,org_id,job_id,attempt_no,epoch,state,lease_expires_at) VALUES ('{a}','{o}','{j}',1,1,'RUNNING',now()+interval '1 minute');
        UPDATE jobs SET current_attempt_id='{a}' WHERE id='{j}';
        INSERT INTO attempt_placements(attempt_id,node_id,org_id,node_rank,rank_lo,rank_hi) VALUES ('{a}','{node}','{o}',0,0,0);")).await;
    let db = core.db.db();
    let cfg = &core.config;
    let mut tx = db.begin().await.unwrap();
    let job = JobTransitions::lock(&mut tx, o, j).await.unwrap().unwrap();
    let attempt = JobTransitions::lock_attempt(&mut tx, o, a)
        .await
        .unwrap()
        .unwrap();
    let roles = job.resource_request["roles"].as_array().unwrap();
    assert_eq!(roles.len(), 2);
    assert_eq!(roles[1]["role"], "reward");
    assert_eq!(roles[1]["gpu_count"], 0);
    let placement = Placement {
        node_id: node,
        roles: vec![("reward".into(), vec![]), ("service".into(), vec![])],
        cpu_millis: roles
            .iter()
            .map(|r| r["cpu_millis"].as_u64().unwrap())
            .sum(),
        mem_bytes: roles.iter().map(|r| r["mem_bytes"].as_u64().unwrap()).sum(),
    };
    let held = reservations::hold(
        &mut tx,
        &reservations::NewReservation {
            id: Uuid::now_v7(),
            org_id: o,
            owner: ReservationOwner::Job(JobId::from_uuid(j)),
            pool_id: pool,
            node_id: node,
            gpus: vec![],
            roles: json!({"reward":[],"service":[]}),
            cpu_millis: placement.cpu_millis,
            mem_bytes: placement.mem_bytes,
            epoch: 1,
            lease: std::time::Duration::from_secs(60),
        },
    )
    .await
    .unwrap();
    reservations::activate(&mut tx, &held, a, 1).await.unwrap();
    tx.commit().await.unwrap();
    let pipeline = scheduler::registry::pipeline(db, cfg, Arc::new(PgAuditSink::new(db.clone())));
    let mut plan = LaunchPlan::default();
    plan.launch.roles = placement
        .roles
        .iter()
        .enumerate()
        .map(|(i, (name, _))| RoleLaunch {
            kind: name.clone(),
            role_id: name.clone(),
            primary: i == 0,
            count: 1,
            ..Default::default()
        })
        .collect();
    for contributor in &pipeline.launch {
        contributor
            .contribute(&job, &attempt, &placement, &mut plan)
            .await
            .unwrap_or_else(|e| panic!("{}: {e:?}", contributor.name()));
    }
    let launched: serde_json::Value = serde_json::from_str(&plan.launch.job_spec_json).unwrap();
    assert_eq!(launched["inputs"]["reward"]["judge_provider"]["id"], prv);
    assert!(plan.launch.roles[1].primary && !plan.launch.roles[0].primary);
    assert_eq!(plan.credentials.len(), 1);
    assert!(plan.credentials[0].name.ends_with("_ADMISSION"));
    assert_eq!(core.db.count("provider_call_grants").await, 1);
    let retry = pipeline
        .launch
        .iter()
        .find(|c| c.name() == "managed-reward-inputs")
        .unwrap();
    core.db
        .seed("UPDATE ai_providers SET model='different'")
        .await;
    assert!(retry
        .contribute(&job, &attempt, &placement, &mut plan)
        .await
        .is_err());
    let mut other: serde_json::Value = serde_json::from_str(&plan.launch.job_spec_json).unwrap();
    other["inputs"]["other"] = other["inputs"]["reward"].take();
    plan.launch.job_spec_json = other.to_string();
    core.db
        .seed("UPDATE reward_reports SET mode='compare',other_version_id=version_id")
        .await;
    assert!(retry
        .contribute(&job, &attempt, &placement, &mut plan)
        .await
        .is_err());
    core.db.seed("UPDATE ai_providers SET model='tiny'").await;
    retry
        .contribute(&job, &attempt, &placement, &mut plan)
        .await
        .unwrap();
    assert_eq!(plan.credentials.len(), 2);
    core.db.seed("UPDATE provider_uses SET notices='[]'").await;
    assert!(retry
        .contribute(&job, &attempt, &placement, &mut plan)
        .await
        .is_err());
    spend_by_provider(&core, &plan.credentials[0].value, a, node, provider).await;
    let lanes = LaneRouter::new();
    let gateway = NodesModule::from_config(db.clone(), cfg).gateway();
    let _scheduler = SchedulerModule::with_parts(
        db.clone(),
        cfg.scheduler.clone(),
        &gateway,
        &lanes,
        Chains::registered(db, cfg),
        pipeline,
        Transfer::from_config(db, cfg),
    );
    let sink = lanes.control_sink("attempt_status").unwrap();
    for seq in [1, 1, 2] {
        let status = AttemptStatus {
            attempt: Some(AttemptRef {
                job_id: JobId::from_uuid(j).to_string(),
                attempt_id: AttemptId::from_uuid(a).to_string(),
                fencing_epoch: 1,
            }),
            phase: AttemptPhase::Exited as i32,
            exit_kind: ExitKind::Failed as i32,
            failure: Some(Failure {
                class: FailureClass::RewardInfra as i32,
                message: "Scorer stopped".into(),
                ..Default::default()
            }),
            ..Default::default()
        };
        sink.deliver(LaneItem {
            node_id: node,
            session_epoch: 1,
            lane: LaneKind::Control,
            stream: Lane::Control,
            seq,
            dropped_before: 0,
            message: AgentMessage {
                seq,
                body: Some(Body::AttemptStatus(status)),
                ..Default::default()
            },
        })
        .await
        .unwrap();
    }
    let mut tx = db.begin().await.unwrap();
    assert!(reservations::live_for_job(&mut tx, j)
        .await
        .unwrap()
        .is_empty());
    let row = JobTransitions::lock(&mut tx, o, j).await.unwrap().unwrap();
    assert_eq!(row.retries_used["REWARD_INFRA"], 1, "{}", row.state);
    tx.commit().await.unwrap();
    core.stop().await;
}

async fn spend_by_provider(
    core: &CoreServer,
    token: &[u8],
    attempt: Uuid,
    node: Uuid,
    provider: Uuid,
) {
    let a = std::str::from_utf8(token).unwrap();
    let b = "b".repeat(64);
    let hash = mrl_storage::sha256_hex(b.as_bytes());
    let second = Uuid::now_v7();
    core.db.seed(&format!(r#"UPDATE ai_providers SET limits='{{"max_spend_usd_per_job":0.05,"price_in_per_mtok":1,"price_out_per_mtok":1}}' WHERE id='{provider}';
         INSERT INTO ai_providers(id,org_id,project_id,name,kind,open_weight,limits,created_by)
         SELECT '{second}',org_id,project_id,'other',kind,true,'{{"max_spend_usd_per_job":0.01,"price_in_per_mtok":1,"price_out_per_mtok":1}}',created_by FROM ai_providers WHERE id='{provider}';
         INSERT INTO provider_call_grants(digest,attempt_id,node_id,provider_id,revision) SELECT decode('{hash}','hex'),'{attempt}','{node}',id,limits_revision FROM ai_providers WHERE id='{second}';"#)).await;
    let permit = |token: String, call: Uuid, usage: Option<[u64; 2]>| async move {
        core.call_with(Method::POST,"/api/v1/transfer/provider-permit",&Auth::None,Some(json!({
            "attempt":mrl_domain::ids::AttemptId::from_uuid(attempt),"epoch":1,"call":call.simple().to_string(),"release":usage.is_some(),"usage":usage
        })),&[("x-mrl-provider-admission",&token)]).await.status
    };
    let call = Uuid::now_v7();
    assert_eq!(permit(a.into(), call, None).await, 204);
    assert_eq!(permit(a.into(), Uuid::now_v7(), None).await, 402);
    assert_eq!(permit(b.clone(), call, None).await, 204);
    assert_eq!(permit(a.into(), call, Some([50000, 0])).await, 204);
    assert_eq!(permit(b.clone(), call, Some([1, 0])).await, 204);
    assert_eq!(permit(a.into(), Uuid::now_v7(), None).await, 402);
    assert_eq!(permit(b, Uuid::now_v7(), None).await, 204);
}

async fn managed_probe(core: &CoreServer, o: Uuid, p: Uuid, version: Uuid) {
    use mrl_server::modules::{
        audit::PgAuditSink,
        jobs::JobTransitions,
        scheduler::{
            self,
            pipeline::{LaunchPlan, Placement},
        },
        submission::probe::{self, NewProbe, ProbeSpec},
    };
    let db = core.db.db();
    let engine_version_id=sqlx::query_scalar("SELECT ev.id FROM engine_versions ev JOIN training_engines te ON ev.engine_id=te.id WHERE te.name='trl' LIMIT 1").fetch_one(db.pool()).await.unwrap();
    let (_, j) = probe::start(
        db,
        &NewProbe {
            org: o,
            project: p,
            created_by: "owner",
            spec: &ProbeSpec {
                algorithm: "grpo".into(),
                base_model_version_id: ModelVersionId::new().to_string(),
                dataset_version_ids: vec![],
                reward_version_id: Some(RewardVersionId::from_uuid(version).to_string()),
                target_resources: None,
                seeds: json!({}),
                resolved: json!({}),
            },
            engine_version_id,
            estimator_version: "trl@0.2.2".into(),
            calibration_key: "p46".into(),
            inputs_sha256: vec![1; 32],
            node_ids: vec![],
            timeout_seconds: 60,
            max_runtime_seconds: 90,
            target_device: None,
        },
    )
    .await
    .unwrap();
    let a = Uuid::now_v7();
    core.db.seed(&format!("INSERT INTO job_attempts(id,org_id,job_id,attempt_no,epoch,state,lease_expires_at) VALUES ('{a}','{o}','{j}',1,1,'PENDING',now()+interval '1 minute');")).await;
    let mut tx = db.begin().await.unwrap();
    let job = JobTransitions::lock(&mut tx, o, j).await.unwrap().unwrap();
    let attempt = JobTransitions::lock_attempt(&mut tx, o, a)
        .await
        .unwrap()
        .unwrap();
    tx.commit().await.unwrap();
    let pipeline =
        scheduler::registry::pipeline(db, &core.config, Arc::new(PgAuditSink::new(db.clone())));
    let placement = Placement {
        node_id: Uuid::now_v7(),
        roles: vec![("trainer".into(), vec![])],
        cpu_millis: 1000,
        mem_bytes: 4 << 30,
    };
    let mut plan = LaunchPlan::default();
    plan.launch.roles.push(mrl_proto::agent::v1::RoleLaunch {
        kind: "trainer".into(),
        primary: true,
        count: 1,
        ..Default::default()
    });
    for contributor in pipeline.launch.iter().filter(|c| {
        matches!(
            c.name(),
            "run_probe" | "reward_inputs" | "managed-reward-inputs"
        )
    }) {
        contributor
            .contribute(&job, &attempt, &placement, &mut plan)
            .await
            .unwrap();
    }
    let spec: serde_json::Value = serde_json::from_str(&plan.launch.job_spec_json).unwrap();
    assert!(plan.launch.dry_run);
    assert_eq!(spec["managed_reward_probe"], true);
    assert!(plan.inputs.is_empty() && plan.credentials.is_empty());
}

async fn private_samples(core: &CoreServer, seed: &crate::p22_telemetry::Seeded, version: Uuid) {
    use mrl_proto::worker::v1::{worker_message::Body, Sample, SampleBatch};
    use mrl_server::modules::{
        nodes::lanes::{LaneItem, LaneKind, LaneSink},
        telemetry::{Ingest, MetricObservers, MetricsSink},
    };
    let db = core.db.db();
    let store = ArtifactsModule::new(db.clone(), &core.config).store();
    let sink = MetricsSink(Arc::new(Ingest::new(
        db.clone(),
        store,
        MetricObservers::new(),
        1000,
    )));
    let initial = core.db.count("samples").await;
    for (seq, level, inherited) in [(11, "restricted-pii", false), (12, "internal", true)] {
        core.db.seed(&format!("UPDATE dataset_versions SET inherited_restricted_pii={inherited} WHERE id='{version}';
            UPDATE datasets SET sensitivity='{level}' WHERE id=(SELECT dataset_id FROM dataset_versions WHERE id='{version}')")).await;
        let batch = SampleBatch {
            step: seq,
            samples: vec![Sample {
                prompt: "private".into(),
                completion: "secret".into(),
                ..Default::default()
            }],
            ..Default::default()
        };
        sink.deliver(LaneItem {
            node_id: seed.node,
            session_epoch: 1,
            lane: LaneKind::Metrics,
            stream: mrl_proto::agent::v1::Lane::Bulk,
            seq,
            dropped_before: 0,
            message: crate::p22_telemetry::relay(seed, seq, Body::Samples(batch)),
        })
        .await
        .unwrap();
        assert_eq!(core.db.count("samples").await, initial);
    }
}

async fn training_launch_failure(core: &CoreServer, o: Uuid, j: Uuid, a: Uuid) -> String {
    use mrl_server::modules::{
        audit::PgAuditSink,
        jobs::JobTransitions,
        scheduler::{
            self,
            pipeline::{LaunchPlan, Placement},
        },
    };
    let db = core.db.db();
    let mut tx = db.begin().await.unwrap();
    let job = JobTransitions::lock(&mut tx, o, j).await.unwrap().unwrap();
    let attempt = JobTransitions::lock_attempt(&mut tx, o, a)
        .await
        .unwrap()
        .unwrap();
    tx.commit().await.unwrap();
    let pipeline =
        scheduler::registry::pipeline(db, &core.config, Arc::new(PgAuditSink::new(db.clone())));
    let placement = Placement {
        node_id: Uuid::now_v7(),
        roles: vec![("trainer".into(), vec![]), ("reward".into(), vec![])],
        cpu_millis: 2000,
        mem_bytes: 6 << 30,
    };
    let mut plan = LaunchPlan::default();
    plan.launch.roles.push(mrl_proto::agent::v1::RoleLaunch {
        kind: "reward".into(),
        count: 1,
        ..Default::default()
    });
    for contributor in pipeline
        .launch
        .iter()
        .filter(|c| matches!(c.name(), "reward_inputs" | "managed-reward-inputs"))
    {
        if let Err(e) = contributor
            .contribute(&job, &attempt, &placement, &mut plan)
            .await
        {
            return format!("{e:?}");
        }
    }
    panic!("the judge changed");
}

const AUDIT_RATE: &str = "rl/audit/top_reward_rejection_rate";

async fn send_metric(
    core: &CoreServer,
    ingest: &mrl_server::modules::telemetry::Ingest,
    seed: &crate::p22_telemetry::Seeded,
    seq: u64,
    name: &str,
    step: u64,
    value: f64,
) {
    use mrl_server::modules::telemetry::ingest::{Delivery, Owner};
    let batch = ingest
        .metrics(
            Owner {
                org: seed.org,
                run: seed.run,
                attempt: seed.attempt,
                attempt_no: seed.attempt_no,
            },
            Delivery {
                node: seed.node,
                stream: mrl_proto::agent::v1::Lane::Telemetry,
                seq,
            },
            None,
            &crate::p22_telemetry::points(name, step..step + 1, |_| value),
        )
        .await
        .unwrap()
        .unwrap();
    tokio::time::timeout(std::time::Duration::from_secs(20), async {
        while !sqlx::query_scalar::<_, bool>(
            "SELECT EXISTS(SELECT 1 FROM safety_metric_receipts WHERE batch_id=$1)",
        )
        .bind(batch)
        .fetch_one(core.db.pool())
        .await
        .unwrap()
        {
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap();
}

#[derive(Debug, PartialEq, Eq, sqlx::FromRow)]
struct AuditState {
    severity: i16,
    clear_count: i32,
    alert: Option<String>,
    state: String,
    pauses: i64,
}

async fn audit_order(
    core: &CoreServer,
    owner: (Uuid, Uuid),
    action: &str,
    readings: &[(u64, f64)],
    retry_after: Option<u64>,
) -> AuditState {
    metric_order(
        core,
        owner,
        action,
        readings
            .iter()
            .map(|&(step, rate)| (AUDIT_RATE, step, rate)),
        retry_after,
    )
    .await
}

async fn metric_order(
    core: &CoreServer,
    owner: (Uuid, Uuid),
    action: &str,
    readings: impl IntoIterator<Item = (&'static str, u64, f64)>,
    retry_after: Option<u64>,
) -> AuditState {
    use crate::p22_telemetry::{seed_run_in, Seeded};
    use mrl_server::modules::{
        audit::PgAuditSink,
        safety::SafetyModule,
        telemetry::{Ingest, MetricObservers},
    };
    let mut seed = seed_run_in(
        &core.db,
        Seeded {
            org: owner.0,
            project: owner.1,
            run: Uuid::now_v7(),
            job: Uuid::now_v7(),
            attempt: Uuid::now_v7(),
            attempt_no: 1,
            node: Uuid::now_v7(),
        },
        json!({}),
    )
    .await;
    let db = core.db.db();
    core.db
        .seed(&format!(
            "UPDATE jobs SET current_attempt_id='{a}' WHERE id='{j}';
        INSERT INTO safety_run_settings(run_id,action) VALUES('{r}','{action}');",
            a = seed.attempt,
            j = seed.job,
            r = seed.run
        ))
        .await;
    let observers = MetricObservers::new();
    let _watch = SafetyModule::with_observers(
        db.clone(),
        &observers,
        Arc::new(PgAuditSink::new(db.clone())),
    );
    let store = ArtifactsModule::new(db.clone(), &core.config).store();
    let ingest = Ingest::new(db.clone(), store, observers, 1000);
    for (seq, (name, step, value)) in (1..).zip(readings) {
        if retry_after == Some(seq - 1) {
            seed = crate::p22_telemetry::next_attempt(&core.db, &seed).await;
            sqlx::query(
                "UPDATE jobs SET state='RUNNING', current_attempt_id=$1, epoch=2 WHERE id=$2",
            )
            .bind(seed.attempt)
            .bind(seed.job)
            .execute(db.pool())
            .await
            .unwrap();
        }
        send_metric(core, &ingest, &seed, seq, name, step, value).await;
    }
    sqlx::query_as("SELECT m.severity,m.clear_count,j.state,
        (SELECT severity FROM alerts WHERE scope_id=m.run_id AND code='MRL-RWD-460' AND state<>'RESOLVED') AS alert,
        (SELECT count(*) FROM safety_action_events WHERE run_id=m.run_id AND payload->>'code'='MRL-RWD-460' AND payload #>> '{details,action}'='pause') AS pauses
        FROM safety_monitors m JOIN jobs j ON j.run_id=m.run_id WHERE m.run_id=$1 AND detector='D-RH-04'")
        .bind(seed.run).fetch_one(db.pool()).await.unwrap()
}

#[tokio::test]
#[ignore = "requires PostgreSQL"]
async fn p46_loss_batch_does_not_replay_retry_audits() {
    let (core, _sb, _auth, org, project, _tmp) = setup().await;
    let state = metric_order(
        &core,
        (org.as_uuid(), project.as_uuid()),
        "default",
        [
            (AUDIT_RATE, 200, 0.),
            (AUDIT_RATE, 100, 0.4),
            (AUDIT_RATE, 300, 0.4),
            ("train/loss", 300, 1.),
        ],
        Some(1),
    )
    .await;
    assert_eq!(
        state,
        AuditState {
            severity: 1,
            clear_count: 0,
            alert: Some("warning".into()),
            state: "RUNNING".into(),
            pauses: 0,
        }
    );
    core.stop().await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL"]
async fn p46_replayed_audits_reconcile_alerts_and_pauses() {
    let (core, _sb, _auth, org, project, _tmp) = setup().await;
    let owner = (org.as_uuid(), project.as_uuid());
    let restored = audit_order(
        &core,
        owner,
        "default",
        &[(500, 0.4), (1000, 0.), (2000, 0.), (1500, 0.4)],
        None,
    )
    .await;
    let downgraded = audit_order(
        &core,
        owner,
        "alert",
        &[(500, 0.4), (1500, 0.4), (1000, 0.)],
        None,
    )
    .await;
    let pause = audit_order(
        &core,
        owner,
        "default",
        &[
            (1000, 0.4),
            (1500, 0.),
            (2000, 0.),
            (2500, 0.4),
            (500, 0.4),
            (500, 0.4),
        ],
        None,
    )
    .await;
    assert_eq!(
        [restored, downgraded, pause],
        [
            AuditState {
                severity: 1,
                clear_count: 1,
                alert: Some("warning".into()),
                state: "RUNNING".into(),
                pauses: 0
            },
            AuditState {
                severity: 1,
                clear_count: 0,
                alert: Some("warning".into()),
                state: "RUNNING".into(),
                pauses: 0
            },
            AuditState {
                severity: 1,
                clear_count: 0,
                alert: Some("warning".into()),
                state: "PAUSING".into(),
                pauses: 1
            },
        ]
    );
    // A retry can accept a new pause. Moving the first failing pair back
    // must not repeat the committed request, but a distinct streak may pause.
    let mut readings = vec![
        (500, 0.4),
        (1000, 0.4),
        (1500, 0.),
        (2000, 0.),
        (2500, 0.4),
        (250, 0.4),
    ];
    let replay = audit_order(&core, owner, "default", &readings, Some(4)).await;
    assert_eq!(replay.state, "RUNNING");
    assert_eq!(replay.pauses, 1);
    assert_eq!(replay.alert.as_deref(), Some("warning"));
    readings.swap(4, 5);
    assert_eq!(
        audit_order(&core, owner, "default", &readings, Some(4)).await,
        replay
    );
    // Inserting a failure inside the committed pair leaves the streak intact.
    readings.push((750, 0.4));
    assert_eq!(
        audit_order(&core, owner, "default", &readings, Some(4)).await,
        replay
    );
    readings.push((2250, 0.4));
    let next = audit_order(&core, owner, "default", &readings, Some(4)).await;
    assert_eq!(next.state, "PAUSING");
    assert_eq!(next.pauses, 2);
    assert_eq!(next.alert.as_deref(), Some("critical"));
    core.stop().await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL"]
async fn p46_retry_clears_do_not_cover_a_new_pause() {
    let (core, _sb, _auth, org, project, _tmp) = setup().await;
    let owner = (org.as_uuid(), project.as_uuid());
    for retry in [
        vec![(500, 0.), (1000, 0.), (2000, 0.4), (1500, 0.4)],
        // A single clear breaks the pair even if the warning remains open.
        vec![(1000, 0.), (2000, 0.4), (1500, 0.4)],
        // A different failing pair can also end at the old pause step.
        vec![(500, 0.), (750, 0.4)],
    ] {
        let mut readings = vec![(500, 0.4), (1000, 0.4)];
        readings.extend(retry);
        assert_eq!(
            audit_order(&core, owner, "default", &readings, Some(2)).await,
            AuditState {
                severity: 2,
                clear_count: 0,
                alert: Some("critical".into()),
                state: "PAUSING".into(),
                pauses: 2,
            }
        );
    }
    core.stop().await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL"]
async fn p46_every_audit_delivery_order_matches_chronological_delivery() {
    let (core, _sb, _auth, org, project, _tmp) = setup().await;
    let owner = (org.as_uuid(), project.as_uuid());
    let mut readings = [(500, 0.4), (1000, 0.4), (1500, 0.), (2000, 0.), (2500, 0.4)];
    let expected = audit_order(&core, owner, "default", &readings, None).await;
    assert_eq!(expected.pauses, 1);
    assert_eq!(expected.alert.as_deref(), Some("warning"));
    let mut count = 1;
    // Enumerate every permutation by increasing the lexicographic step order.
    while let Some(i) = (0..readings.len() - 1)
        .rev()
        .find(|&i| readings[i].0 < readings[i + 1].0)
    {
        let j = readings.iter().rposition(|v| v.0 > readings[i].0).unwrap();
        readings.swap(i, j);
        readings[i + 1..].reverse();
        assert_eq!(
            audit_order(&core, owner, "default", &readings, None).await,
            expected,
            "{readings:?}"
        );
        count += 1;
    }
    assert_eq!(count, 120);
    core.stop().await;
}
