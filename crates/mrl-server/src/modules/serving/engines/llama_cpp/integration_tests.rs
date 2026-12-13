//! Submit concurrent exports through the real authenticated API.
use crate::{
    pg::TestDb,
    supabase::{
        core::{Auth, CoreServer},
        MockSupabase,
    },
};
use axum::http::Method;
use mrl_domain::ids::{JobId, ModelVersionId, OrgId, ProjectId};
use mrl_server::modules::jobs::{Chains, JobRow, JobTransitions};
use mrl_server::Mode;
use serde_json::json;
use std::sync::Arc;
use uuid::Uuid;

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn licensed_exports_replay_by_source_and_format() {
    let sb = MockSupabase::start().await;
    let core = CoreServer::start(Mode::Solo, &sb, TestDb::new().await, Arc::default()).await;
    let (org, ws): (Uuid, Uuid) =
        sqlx::query_as("SELECT org_id, id FROM workspaces WHERE slug='default'")
            .fetch_one(core.db.pool())
            .await
            .unwrap();
    let project = Uuid::now_v7();
    let model = Uuid::now_v7();
    let version = ModelVersionId::new();
    let mv = version.as_uuid();
    let url = format!("/api/v1/gguf/{version}/exports");
    core.db.seed(&format!("INSERT INTO projects(id,org_id,workspace_id,slug,name) VALUES ('{project}','{org}','{ws}','tiny','Tiny');
    INSERT INTO models (id,org_id,project_id,name,created_by) VALUES ('{model}','{org}','{project}','tiny','seed');
    INSERT INTO model_versions (id,org_id,project_id,model_id,seq,kind,source_kind,source_ref,state,license_kind,license_sha256,weights_sha256,manifest_sha256,model_type,created_by)
    VALUES ('{mv}','{org}','{project}','{model}',1,'full_weights','upload','{{}}','READY','spdx',decode(repeat('ab',32),'hex'),decode(repeat('cd',32),'hex'),decode(repeat('ef',32),'hex'),'llama','seed');
    INSERT INTO model_files(model_version_id,org_id,path,role,object_key,sha256,size_bytes,format)
    SELECT '{mv}','{org}',name,role,'blob/'||name,decode(repeat('ab',32),'hex'),512,fmt FROM (VALUES ('model.safetensors','weights','safetensors'),('config.json','config','json'),('tokenizer.model','tokenizer','other')) AS f(name,role,fmt);")).await;
    let export = |fmt: &str| {
        core.call(
            Method::POST,
            &url,
            &Auth::Launch,
            Some(json!({"format":fmt})),
        )
    };
    let denied = export("q8_0").await;
    assert_eq!(denied.status, 409, "{}", denied.text());
    core.db.seed(&format!("INSERT INTO license_acknowledgements(org_id,project_id,model_id,user_id,license_text_sha256)
        VALUES ('{org}','{project}','{model}','seed',decode(repeat('ab',32),'hex'));")).await;
    let (one, two) = tokio::join!(export("q8_0"), export("q8_0"));
    assert_eq!(one.status, 202, "{}", one.text());
    assert_eq!(two.status, 202, "{}", two.text());
    assert_eq!(one.json()["id"], two.json()["id"]);
    assert_eq!(export("f16").await.status, 202);
    let pairs:Vec<(String,String,i32)>=sqlx::query_as("SELECT j.kind,b.task,jsonb_array_length(b.files) FROM builtin_jobs b JOIN jobs j ON j.id=b.job_id WHERE j.project_id=$1 ORDER BY j.kind").bind(project).fetch_all(core.db.pool()).await.unwrap();
    assert_eq!(
        pairs,
        [
            ("CONVERT".into(), "gguf".into(), 3),
            ("QUANTIZE".into(), "quantize".into(), 3)
        ]
    );
    let job = one.json()["id"]
        .as_str()
        .unwrap()
        .parse::<JobId>()
        .unwrap()
        .as_uuid();
    let attempt = Uuid::now_v7();
    let artifact = Uuid::now_v7();
    let manifest = json!({"kind":"model","source":{"task":"quantize"},"files":[
        {"path":"model.gguf","role":"weights","format":"gguf","size":512},
        {"path":"inference.json","role":"config","format":"json","size":100}
    ]});
    core.db.seed(&format!(
        "INSERT INTO artifacts (id,org_id,project_id,name,kind,prefix,manifest,size_bytes,state,created_by)
         VALUES ('{artifact}','{}','{}','tiny','model','tiny','{manifest}',612,'COMMITTED','system');
         INSERT INTO job_attempts(id,org_id,job_id,attempt_no,epoch,state)
         VALUES ('{attempt}','{org}','{job}',1,1,'EXITED_OK');
         UPDATE builtin_jobs SET upload_attempt_id='{attempt}',artifact_id='{artifact}' WHERE job_id='{job}';",
        OrgId::from_uuid(org),ProjectId::from_uuid(project)
    )).await;
    // Keep the fixture's transition invisible to the live scheduler until we finish.
    let mut tx = core.db.db().begin().await.unwrap();
    let row: JobRow = sqlx::query_as(
        "UPDATE jobs SET state='FINALIZING',epoch=1,current_attempt_id=$2 WHERE id=$1 RETURNING *",
    )
    .bind(job)
    .bind(attempt)
    .fetch_one(&mut *tx)
    .await
    .unwrap();
    let verdict = Chains::registered(core.db.db(), &core.config)
        .verify(&row)
        .await
        .unwrap();
    let done = JobTransitions::verify_completion(&mut tx, &row, verdict)
        .await
        .unwrap();
    assert_eq!(done.state, "COMPLETED", "{:?}", done.state_reason);
    tx.commit().await.unwrap();
    let edges:i64 = sqlx::query_scalar("SELECT count(*) FROM lineage_edges WHERE from_kind='mv' AND from_id=$1 AND relation='exported_as' AND to_kind='art' AND to_id=$2")
        .bind(mv).bind(artifact).fetch_one(core.db.pool()).await.unwrap();
    assert_eq!(edges, 1);
    core.stop().await;
}
