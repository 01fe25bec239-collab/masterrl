//! Submit concurrent exports through the real authenticated API.
use crate::{
    pg::TestDb,
    supabase::{
        core::{Auth, CoreServer},
        MockSupabase,
    },
};
use axum::http::Method;
use mrl_domain::ids::{CheckpointId, JobId, ModelVersionId, ProjectId, RunId};
use mrl_server::modules::jobs::{Chains, JobRow, JobTransitions};
use mrl_server::modules::{
    artifacts::ArtifactsModule,
    checkpoints::{service::storage_org, verifier, CheckpointsModule},
    models::store,
};
use mrl_server::Mode;
use mrl_storage::sha256_hex;
use serde_json::json;
use std::sync::Arc;
use uuid::Uuid;

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn licensed_exports_replay_by_source_and_format() {
    scenario("success").await;
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn export_reauthorizes_key() {
    scenario("replay").await;
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn export_checks_layout() {
    scenario("layout").await;
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn export_checks_hold_at_commit() {
    scenario("hold").await;
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn export_checks_metadata() {
    scenario("metadata").await;
}

async fn scenario(case: &str) {
    let sb = MockSupabase::start().await;
    let tmp = tempfile::tempdir().unwrap();
    let mut cfg = crate::supabase::core::config(Mode::Solo, &sb);
    cfg.object_store.url = Some(format!(
        "file:///{}",
        tmp.path()
            .display()
            .to_string()
            .replace('\\', "/")
            .trim_start_matches('/')
    ));
    let core = CoreServer::try_start(cfg, TestDb::new().await, Arc::default())
        .await
        .unwrap();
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
    let org_key = storage_org(org);
    let storage = ArtifactsModule::new(core.db.db().clone(), &core.config)
        .store()
        .org_store(&org_key)
        .await
        .unwrap();
    // HF LlamaForCausalLM, all parameters zero, converted with pinned b9000.
    // Keep only the nonzero prefix of each file and restore the exact data length.
    let mut source = include_bytes!("fixtures/source.header").to_vec();
    source.resize(87512, 0);
    for (name, data) in [
        ("model.safetensors", source),
        (
            "config.json",
            include_bytes!("fixtures/config.json").to_vec(),
        ),
    ] {
        let sha = sha256_hex(&data);
        let size = data.len();
        let key = storage.keys().blob(&sha).unwrap();
        storage.put(&key, data.into()).await.unwrap();
        sqlx::query("UPDATE model_files SET sha256=decode($1,'hex'),size_bytes=$2,object_key=$3 WHERE model_version_id=$4 AND path=$5")
            .bind(sha).bind(size as i64).bind(key).bind(mv).bind(name).execute(core.db.pool()).await.unwrap();
    }
    let files = store::files(core.db.db(), mv).await.unwrap();
    sqlx::query("UPDATE model_versions SET weights_sha256=$2,manifest_sha256=$3 WHERE id=$1")
        .bind(mv)
        .bind(store::weights_hash(&files))
        .bind(store::files_hash(files.iter()))
        .execute(core.db.pool())
        .await
        .unwrap();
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
    if case == "replay" {
        let key = Uuid::now_v7().to_string();
        let headers = [("idempotency-key", key.as_str())];
        let submit = || {
            core.call_with(
                Method::POST,
                &url,
                &Auth::Launch,
                Some(json!({"format":"f16"})),
                &headers,
            )
        };
        let first = submit().await;
        let (duplicate, replay) = tokio::join!(submit(), submit());
        assert_eq!(replay.status, 202);
        assert_eq!(first.status, 202);
        assert_eq!(first.json()["id"], duplicate.json()["id"]);
        core.db
            .seed(&format!(
                "DELETE FROM license_acknowledgements WHERE model_id='{model}'"
            ))
            .await;
        assert_eq!(submit().await.status, 409);
        core.stop().await;
        return;
    }
    if case == "layout" {
        for name in [
            "model.safetensors.index.json",
            "model-00001-of-00002.safetensors",
            "pytorch_model.bin",
        ] {
            core.db.seed(&format!("INSERT INTO model_files(model_version_id,org_id,path,role,object_key,sha256,size_bytes,format) VALUES ('{mv}','{org}','{name}','other','blob/extra',decode(repeat('ab',32),'hex'),512,'other')")).await;
            let rows = store::files(core.db.db(), mv).await.unwrap();
            sqlx::query("UPDATE model_versions SET manifest_sha256=$2 WHERE id=$1")
                .bind(mv)
                .bind(store::files_hash(rows.iter()))
                .execute(core.db.pool())
                .await
                .unwrap();
            assert_eq!(export("f16").await.status, 409, "{name}");
            core.db
                .seed(&format!(
                    "DELETE FROM model_files WHERE model_version_id='{mv}' AND path='{name}'"
                ))
                .await;
        }
        assert_eq!(export("q8_0").await.status, 409, "manifest changed");
        core.stop().await;
        return;
    }
    let (one, two) = tokio::join!(export("q8_0"), export("q8_0"));
    assert_eq!(one.status, 202, "{}", one.text());
    assert_eq!(two.status, 202, "{}", two.text());
    assert_eq!(one.json()["id"], two.json()["id"]);
    let f16 = export("f16").await;
    assert_eq!(f16.status, 202);
    let pairs:Vec<(String,String,i32)>=sqlx::query_as("SELECT j.kind,b.task,jsonb_array_length(b.files) FROM builtin_jobs b JOIN jobs j ON j.id=b.job_id WHERE j.project_id=$1 ORDER BY j.kind").bind(project).fetch_all(core.db.pool()).await.unwrap();
    assert_eq!(
        pairs,
        [
            ("CONVERT".into(), "gguf".into(), 3),
            ("QUANTIZE".into(), "quantize".into(), 3)
        ]
    );
    // We hold the job lock to keep the live scheduler out of the fixture. Its
    // waiters must not consume the connections used to prepare the verdict.
    let verifier_db = core.db.replica_with(&core.config.database);
    let chains = Chains::registered(&verifier_db, &core.config);
    let ckpt = CheckpointId::new();
    if case == "hold" {
        let run = RunId::new();
        let (exp, train, first) = (Uuid::now_v7(), Uuid::now_v7(), Uuid::now_v7());
        let source = json!({"checkpoint_id":ckpt.to_string(),"run_id":run.to_string()});
        let (run, c) = (run.as_uuid(), ckpt.as_uuid());
        core.db.seed(&format!("INSERT INTO experiments(id,org_id,project_id,name,created_by) VALUES ('{exp}','{org}','{project}','e','seed');
        INSERT INTO runs(id,org_id,project_id,experiment_id,name,kind,algorithm_id,base_model_version_id,submit_key,submit_fingerprint,created_by) VALUES ('{run}','{org}','{project}','{exp}','sft','TRAIN','sft','{mv}','{run}','','seed');
        INSERT INTO jobs(id,org_id,project_id,kind,run_id,state,resource_request,retry_policy,created_by) VALUES ('{train}','{org}','{project}','TRAIN','{run}','COMPLETED','{{}}','{{}}','seed');
        INSERT INTO job_attempts(id,org_id,job_id,attempt_no,epoch,state) VALUES ('{first}','{org}','{train}',1,1,'EXITED_OK');
        INSERT INTO checkpoints(id,org_id,storage_org,run_id,job_id,attempt_id,attempt_epoch,global_step,kind,layout,state) VALUES ('{c}','{org}','{org_key}','{run}','{train}','{first}',1,2,'weights_only','hf-trainer-v1','COMMITTED');
        UPDATE model_versions SET source_kind='checkpoint',source_ref='{source}' WHERE id='{mv}'")).await;
    }
    for (reply, task, fmt) in [(one, "quantize", "q8_0"), (f16, "gguf", "f16")] {
        let job = reply.json()["id"]
            .as_str()
            .unwrap()
            .parse::<JobId>()
            .unwrap()
            .as_uuid();
        let (attempt, artifact) = (Uuid::now_v7(), Uuid::now_v7());
        let source_files: serde_json::Value = files
            .iter()
            .map(|f| (f.path.clone(), json!(store::hex(&f.sha256))))
            .collect();
        let info = json!({"kind":"inference_only","format":"gguf","quantization":fmt,"llama_cpp":"b9000","chat_template_sha256":null,"source_files":source_files});
        core.db.seed(&format!("INSERT INTO job_attempts(id,org_id,job_id,attempt_no,epoch,state) VALUES ('{attempt}','{org}','{job}',1,1,'EXITED_OK')")).await;
        for field in [
            "quantization",
            "sha256",
            "source_files",
            "chat_template_sha256",
            "wrong_file_type",
            "empty_header",
            "tokenizer.ggml.model",
            "llama.attention.layer_norm_rms_epsilon",
            "bad_name",
            "bad_shape",
            "bad_dtype",
            "bad_offset",
            "truncated",
            "overlap",
            "valid",
        ] {
            if (case == "metadata") == (field == "valid") {
                continue;
            }
            let mut doc = info.clone();
            let mut header = if (fmt == "f16") != (field == "wrong_file_type") {
                let mut data = include_bytes!("fixtures/f16.header").to_vec();
                data.resize(53248, 0);
                data
            } else {
                let mut data = include_bytes!("fixtures/q8_0.header").to_vec();
                data.resize(33088, 0);
                data
            };
            let name = b"blk.0.attn_q.weight";
            let start = header.windows(name.len()).position(|s| s == name).unwrap();
            let dims = start + name.len() + 4;
            match field {
                "empty_header" => {
                    header = b"GGUF".to_vec();
                    header.extend(3u32.to_le_bytes());
                    header.extend(1u64.to_le_bytes());
                    header.extend(1u64.to_le_bytes());
                    header.extend(17u64.to_le_bytes());
                    header.extend(b"general.file_type");
                    header.extend(4u32.to_le_bytes());
                    header.extend(if fmt == "f16" { 1u32 } else { 7u32 }.to_le_bytes());
                    header.resize(512, 0);
                }
                "tokenizer.ggml.model" | "llama.attention.layer_norm_rms_epsilon" => {
                    let at = header
                        .windows(field.len())
                        .position(|s| s == field.as_bytes())
                        .unwrap();
                    header[at] = b'x';
                }
                "bad_name" => header[start] = b'x',
                "bad_shape" => header[dims] = 64,
                "bad_dtype" => header[dims + 16] = 0,
                "bad_offset" => header[dims + 20..dims + 28].fill(255),
                "overlap" => header[dims + 20..dims + 28].fill(0),
                "truncated" => header.truncate(header.len() - 256),
                "quantization" | "source_files" | "chat_template_sha256" => {
                    doc[field] = json!("wrong")
                }
                _ => {}
            }
            let length = header.len();
            let digest = sha256_hex(&header);
            storage
                .put(&storage.keys().blob(&digest).unwrap(), header.into())
                .await
                .unwrap();
            doc["sha256"] = json!(digest);
            if field == "sha256" {
                doc[field] = json!("wrong");
            }
            let bytes = doc.to_string().into_bytes();
            let size = bytes.len();
            let sha = sha256_hex(&bytes);
            storage
                .put(&storage.keys().blob(&sha).unwrap(), bytes.into())
                .await
                .unwrap();
            let manifest = json!({"schema_version":"artifact-manifest/v1","created_at":"2026-01-01T00:00:00Z","kind":"model","source":{"task":task},"files":[
                {"path":"model.gguf","role":"weights","format":"gguf","size":length,"sha256":digest},
                {"path":"inference.json","role":"config","format":"json","size":size,"sha256":sha}
            ]});
            core.db.seed(&format!("INSERT INTO artifacts (id,org_id,project_id,name,kind,prefix,manifest,size_bytes,state,created_by,files_checked)
            VALUES ('{artifact}','{org_key}','{}','tiny-{fmt}','model','{artifact}','{manifest}',{},'COMMITTED','system',true) ON CONFLICT(id) DO UPDATE SET manifest=excluded.manifest;
            UPDATE builtin_jobs SET upload_attempt_id='{attempt}',artifact_id='{artifact}' WHERE job_id='{job}';",ProjectId::from_uuid(project),size+length)).await;
            let mut tx = core.db.db().begin().await.unwrap();
            let row:JobRow=sqlx::query_as("UPDATE jobs SET state='FINALIZING',epoch=1,current_attempt_id=$2 WHERE id=$1 RETURNING *").bind(job).bind(attempt).fetch_one(&mut *tx).await.unwrap();
            if case == "success" {
                tx.commit().await.unwrap();
                let module = CheckpointsModule::new(core.db.db().clone(), &core.config);
                verifier::finalize(&module.service(), &chains)
                    .await
                    .unwrap();
                let edges:i64=sqlx::query_scalar("SELECT count(*) FROM lineage_edges WHERE from_kind='mv' AND from_id=$1 AND relation='exported_as' AND to_kind='art' AND to_id=$2").bind(mv).bind(artifact).fetch_one(core.db.pool()).await.unwrap();
                assert_eq!(edges, 1);
                let events:i64=sqlx::query_scalar("SELECT count(*) FROM audit_events WHERE action='models.gguf_exported' AND target=$1").bind(mrl_domain::ids::ArtifactId::from_uuid(artifact).to_string()).fetch_one(core.db.pool()).await.unwrap();
                assert_eq!(events, 1);
            } else {
                let verdict = chains.verify(&row).await.unwrap();
                if case == "hold" {
                    sqlx::query("UPDATE checkpoints SET safety_status='SUSPECT' WHERE id=$1")
                        .bind(ckpt.as_uuid())
                        .execute(&mut *tx)
                        .await
                        .unwrap();
                    assert!(JobTransitions::verify_completion(&mut tx, &row, verdict)
                        .await
                        .is_err());
                } else {
                    let done = JobTransitions::verify_completion(&mut tx, &row, verdict)
                        .await
                        .unwrap();
                    assert_eq!(done.state, "FAILED", "{field} for {task}");
                }
                tx.rollback().await.unwrap();
            }
        }
    }
    core.stop().await;
}
