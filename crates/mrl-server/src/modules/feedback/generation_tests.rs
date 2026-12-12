//! Exercises the same staged files and built-in tasks that the scheduler dispatches.

use super::*;
use mrl_domain::ids::{JobId, ModelVersionId, RunId};
use mrl_server::modules::{
    jobs::{AttemptRow, JobRow},
    scheduler::{
        pipeline::{LaunchPlan, Placement},
        registry::pipeline,
    },
};
use std::path::Path;

async fn file(e: &Env, id: DatasetVersionId, path: &str, bytes: &[u8]) {
    let st = e.store.org_store(&e.org.to_string()).await.unwrap();
    let hash = mrl_storage::sha256_hex(bytes);
    let key = st.keys().blob(&hash).unwrap();
    st.put(&key, bytes.to_vec().into()).await.unwrap();
    sqlx::query("INSERT INTO dataset_files (dataset_version_id,org_id,path,role,object_key,sha256,size_bytes)
        VALUES ($1,$2,$3,'derived',$4,decode($5,'hex'),$6)
        ON CONFLICT (dataset_version_id,path) DO UPDATE SET object_key=$4,sha256=decode($5,'hex'),size_bytes=$6")
        .bind(id.as_uuid()).bind(e.org.as_uuid()).bind(path).bind(key).bind(hash).bind(bytes.len() as i64)
        .execute(e.core.db.pool()).await.unwrap();
}

async fn model(e: &Env, project: ProjectId, real: bool) -> ModelVersionId {
    let id = ModelVersionId::new();
    let model = Uuid::now_v7();
    e.core.db.seed(&format!("INSERT INTO models (id,org_id,project_id,name,created_by)
        VALUES ('{model}','{org}','{project}','{model}','fixture');
        INSERT INTO model_versions (id,org_id,project_id,model_id,seq,kind,source_kind,source_ref,
        family,tokenizer_sha256,weights_sha256,license_sha256,state,created_by)
        VALUES ('{v}','{org}','{project}','{model}',1,'full_weights','upload','{{}}','decoder',
        decode(repeat('aa',32),'hex'),decode(repeat('bb',32),'hex'),decode(repeat('cc',32),'hex'),'READY','fixture');
        INSERT INTO license_acknowledgements (org_id,project_id,model_id,user_id,license_text_sha256)
        VALUES ('{org}','{project}','{model}','fixture',decode(repeat('cc',32),'hex'));
        ",v=id.as_uuid(),org=e.org.as_uuid(),project=project.as_uuid())).await;
    let tmp = tempfile::tempdir().unwrap();
    if real {
        python(
            tmp.path(),
            "import make_fixtures; from pathlib import Path; make_fixtures.build_models(Path('.'))",
        );
    } else {
        std::fs::create_dir(tmp.path().join("tiny-llama")).unwrap();
        std::fs::write(tmp.path().join("tiny-llama/model.safetensors"), b"fixture").unwrap();
    }
    let st = e.store.org_store(&e.org.to_string()).await.unwrap();
    for entry in std::fs::read_dir(tmp.path().join("tiny-llama")).unwrap() {
        let path = entry.unwrap().path();
        if !path.is_file() {
            continue;
        }
        let name = path.file_name().unwrap().to_str().unwrap();
        let bytes = std::fs::read(&path).unwrap();
        let sha = mrl_storage::sha256_hex(&bytes);
        let key = st.keys().blob(&sha).unwrap();
        let size = bytes.len() as i64;
        st.put(&key, bytes.into()).await.unwrap();
        let (role, fmt) = mrl_server::modules::models::store::classify(
            name,
            (name == "model.safetensors").then_some("weights"),
        );
        sqlx::query("INSERT INTO model_files VALUES ($1,$2,$3,$4,$5,decode($6,'hex'),$7,$8)")
            .bind(id.as_uuid())
            .bind(e.org.as_uuid())
            .bind(name)
            .bind(role)
            .bind(key)
            .bind(&sha)
            .bind(size)
            .bind(fmt)
            .execute(e.core.db.pool())
            .await
            .unwrap();
        if name == "model.safetensors" {
            sqlx::query("UPDATE model_versions SET weights_sha256=decode($1,'hex') WHERE id=$2")
                .bind(sha)
                .bind(id.as_uuid())
                .execute(e.core.db.pool())
                .await
                .unwrap();
        }
    }
    id
}

async fn wait_for(e: &Env, job: JobId, expected: &str) {
    tokio::time::timeout(Duration::from_secs(30), async {
        loop {
            let (state, reason): (String, Option<Value>) =
                sqlx::query_as("SELECT state,state_reason FROM jobs WHERE id=$1")
                    .bind(job.as_uuid())
                    .fetch_one(e.core.db.pool())
                    .await
                    .unwrap();
            if state != "FINALIZING" {
                assert_eq!(state, expected, "{reason:?}");
                return;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    })
    .await
    .unwrap();
}

async fn stage(e: &Env, job: Uuid, dir: &Path) -> Value {
    let db = e.core.db.db();
    let row: JobRow = sqlx::query_as("SELECT * FROM jobs WHERE id=$1")
        .bind(job)
        .fetch_one(db.pool())
        .await
        .unwrap();
    let mut tx = db.begin().await.unwrap();
    let attempt: AttemptRow = sqlx::query_as(
        "INSERT INTO job_attempts (id,org_id,job_id,attempt_no,epoch,state)
        VALUES ($1,$2,$3,1,1,'EXITED_OK') RETURNING *",
    )
    .bind(Uuid::now_v7())
    .bind(row.org_id)
    .bind(job)
    .fetch_one(&mut *tx)
    .await
    .unwrap();
    tx.rollback().await.unwrap();
    let placement = Placement {
        node_id: Uuid::now_v7(),
        roles: vec![("service".into(), vec![])],
        cpu_millis: 1000,
        mem_bytes: 2 << 30,
    };
    let mut plan = LaunchPlan::default();
    let audit = Arc::new(mrl_server::modules::audit::PgAuditSink::new(db.clone()));
    for contributor in pipeline(db, &e.core.config, audit).launch {
        contributor
            .contribute(&row, &attempt, &placement, &mut plan)
            .await
            .unwrap();
    }
    let spec: Value = serde_json::from_str(&plan.launch.job_spec_json).unwrap();
    assert_eq!(plan.launch.engine_name, "builtin");
    assert_eq!(spec["sandbox"], "data_prep");
    assert!(plan
        .credentials
        .iter()
        .all(|c| !c.name.starts_with("PROVIDER_")));
    assert_eq!(e.core.db.count("provider_call_grants").await, 0);
    let inputs = spec["inputs"].clone();
    let st = e.store.org_store(&e.org.to_string()).await.unwrap();
    for f in plan.inputs {
        let path = dir.join(f.local_path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let bytes = st.get(&f.key).await.unwrap();
        assert_eq!(mrl_storage::sha256_hex(&bytes), f.sha256);
        std::fs::write(path, bytes).unwrap();
    }
    std::fs::write(dir.join("inputs.json"), inputs.to_string()).unwrap();
    inputs
}

fn python(dir: &Path, code: &str) {
    let result = std::process::Command::new(std::env::var("MRL_TEST_FEEDBACK_PYTHON").unwrap())
        .current_dir(dir)
        .args(["-c", code])
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
}

fn worker_available() -> bool {
    if std::env::var_os("MRL_TEST_FEEDBACK_PYTHON").is_some() {
        return true;
    }
    assert!(
        std::env::var_os("MRL_REQUIRE_FEEDBACK_WORKER").is_none(),
        "Missing the required feedback worker"
    );
    eprintln!("SKIP: set MRL_TEST_FEEDBACK_PYTHON to the pinned CPU Python environment");
    false
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p39_generation_checks_scope_and_rejects_repeated_slots_and_unrelated_parquet() {
    generation(false).await;
}

#[tokio::test]
#[ignore = "needs PostgreSQL and MRL_TEST_FEEDBACK_PYTHON for local HF"]
async fn p39_generation_local_hf_and_self_review() {
    if worker_available() {
        generation(true).await;
    }
}

async fn generation(real: bool) {
    let e = Env::start().await;
    let data = e.eval_version(e.prj, "prompts").await;
    file(
        &e,
        data,
        "browse/00000.jsonl",
        b"{\"prompt\":\"one two\"}\n",
    )
    .await;
    e.core
        .db
        .seed(&format!(
            "UPDATE dataset_versions SET schema_id='rl.prompt.v1',row_count=1,
        summary='{{\"browse\":[{{\"path\":\"browse/00000.jsonl\"}}]}}' WHERE id='{}'",
            data.as_uuid()
        ))
        .await;
    let batch = e.eval_version(e.prj, "batch").await;
    let prompts: String = (0..200)
        .map(|n| format!("{}\n", json!({"prompt": format!("Repeat: word {n}")})))
        .collect();
    file(&e, batch, "browse/00000.jsonl", prompts.as_bytes()).await;
    e.core
        .db
        .seed(&format!(
            "UPDATE dataset_versions SET schema_id='rl.prompt.v1',row_count=200,
        summary='{{\"browse\":[{{\"path\":\"browse/00000.jsonl\"}}]}}' WHERE id='{}'",
            batch.as_uuid()
        ))
        .await;
    let a = model(&e, e.prj, real).await;
    let path = format!("/api/v1/projects/{}/feedback/tasks", e.prj);
    let request = |name: &str, d: DatasetVersionId, ids: Vec<ModelVersionId>| {
        json!({"name":name,"kind":"pairwise","config":{"no_self_review":name != "two"},
        "generate":{"dataset_version_id":d,"model_version_ids":ids,"max_tokens":8,"seed":21}})
    };
    let cases = if real {
        let b = model(&e, e.prj, true).await;
        [("one", vec![a]), ("two", vec![a, b])]
    } else {
        let sibling = e.sibling_project().await;
        let foreign = model(&e, sibling, false).await;
        let foreign_data = e.eval_version(sibling, "sibling").await;
        for (body, status) in [
            (request("foreign", data, vec![a, foreign]), 404),
            (request("other", foreign_data, vec![a]), 404),
            (request("repeated", data, vec![a, a]), 422),
        ] {
            let (s, v) = e.call(Method::POST, &path, &e.owner, Some(body)).await;
            assert_eq!(s, status, "{v}");
        }
        [("duplicate", vec![a]), ("unrelated", vec![a])]
    };
    for (name, ids) in cases {
        let body = request(name, if ids.len() == 2 { batch } else { data }, ids.clone());
        let headers = &[("Idempotency-Key", name)];
        let submit = || {
            e.core
                .call_with(Method::POST, &path, &e.owner, Some(body.clone()), headers)
        };
        let (first, second) = tokio::join!(submit(), submit());
        assert_eq!(first.status, 201, "{}", first.text());
        assert_eq!(second.status, 201, "{}", second.text());
        let v = first.json();
        assert_eq!(v, second.json());
        e.core.db.seed("DELETE FROM idempotency_keys").await;
        assert_eq!(v, submit().await.json());
        let mut changed = body.clone();
        changed["name"] = json!("different");
        let mismatch = e
            .core
            .call_with(Method::POST, &path, &e.owner, Some(changed), headers)
            .await;
        assert_eq!(mismatch.status, 422);
        let job: JobId = v["generation_job_id"].as_str().unwrap().parse().unwrap();
        let (run,kind,grants):(Uuid,String,Value)=sqlx::query_as("SELECT j.run_id,r.kind,b.grants FROM jobs j
            JOIN runs r ON j.run_id=r.id JOIN builtin_jobs b ON b.job_id=j.id WHERE j.id=$1 AND j.kind='GENERATE'")
            .bind(job.as_uuid()).fetch_one(e.core.db.pool()).await.unwrap();
        assert_eq!(kind, "GENERATE");
        assert_eq!(grants, json!([]));
        let tmp = tempfile::tempdir().unwrap();
        let inputs = stage(&e, job.as_uuid(), tmp.path()).await;
        assert_eq!(inputs["model_version_ids"], json!(ids));
        assert_eq!(inputs["samples"], 2 / ids.len());
        if !real {
            let answers: String = [0, usize::from(name != "duplicate")]
                .into_iter()
                .map(|sample| {
                    format!(
                        "{}\n",
                        json!({"prompt":0,"model":0,"sample":sample,
                    "completion":"yes","tokens":1,"finish":"stop"})
                    )
                })
                .collect();
            e.finish_files(
                job.as_uuid(),
                &[
                    ("generations.jsonl", answers.as_bytes()),
                    (
                        "generations.parquet",
                        include_bytes!(
                            "../../../../../tests/fixtures/p27/ready/shards/train-00000.parquet"
                        ),
                    ),
                ],
            )
            .await;
            wait_for(&e, job, "FAILED").await;
            assert_eq!(e.core.db.count("feedback_items").await, 0);
            continue;
        }
        python(
            tmp.path(),
            r#"
import json
from pathlib import Path
from mrl_runtime.builtin.tasks import TaskContext
from mrl_runtime.providers.tasks.generate import GENERATE
staged = {name:Path(name) for name in ("prompts","model","model_b") if Path(name).exists()}
list(GENERATE.run(TaskContext(json.loads(Path("inputs.json").read_text()),staged,Path("."),lambda:False)))
"#,
        );
        let parquet = std::fs::read(tmp.path().join("generations.parquet")).unwrap();
        let answers = std::fs::read(tmp.path().join("generations.jsonl")).unwrap();
        e.finish_files(
            job.as_uuid(),
            &[
                ("generations.jsonl", &answers),
                ("generations.parquet", &parquet),
            ],
        )
        .await;
        wait_for(&e, job, "COMPLETED").await;
        let (prompt, origin, count): (String, Value, i64) = sqlx::query_as(
            "SELECT prompt,origin,count(*) OVER () FROM feedback_items i JOIN feedback_tasks t
            ON t.id=i.task_id WHERE t.name=$1 AND response_b IS NOT NULL ORDER BY i.seq LIMIT 1",
        )
        .bind(name)
        .fetch_one(e.core.db.pool())
        .await
        .unwrap();
        if ids.len() == 2 {
            assert_eq!(count, 200);
            assert_eq!(prompt, "Repeat: word 0");
        } else {
            assert_eq!(count, 1);
            assert_eq!(prompt, "one two");
        }
        assert_eq!(origin["model_a"], a.to_string());
        assert_eq!(origin["model_b"], ids.last().unwrap().to_string());
        assert_eq!(origin["generated_by"], RunId::from_uuid(run).to_string());
        assert_eq!(origin["made_by"], v["created_by"]);
        let task = v["id"].as_str().unwrap();
        let next = format!("/api/v1/feedback/tasks/{task}/next-item");
        e.enroll(task, &e.owner, false).await;
        let (status, item) = e.call(Method::POST, &next, &e.owner, None).await;
        assert_eq!(status, if name == "one" { 204 } else { 200 }, "{item}");
        if name == "one" {
            let ann = e.person("other", e.org, Role::Annotator).await;
            e.enroll(task, &ann, false).await;
            assert_eq!(e.call(Method::POST, &next, &ann, None).await.0, 200);

            // A real archive with exactly the right schema and slots but different text.
            let body = request("mismatch", data, vec![a]);
            let (status, other) = e.call(Method::POST, &path, &e.owner, Some(body)).await;
            assert_eq!(status, 201, "{other}");
            let other: JobId = other["generation_job_id"]
                .as_str()
                .unwrap()
                .parse()
                .unwrap();
            let changed: String = String::from_utf8(answers)
                .unwrap()
                .lines()
                .map(|line| {
                    let mut row: Value = serde_json::from_str(line).unwrap();
                    row["completion"] = json!("another answer");
                    format!("{row}\n")
                })
                .collect();
            e.finish_files(
                other.as_uuid(),
                &[
                    ("generations.jsonl", changed.as_bytes()),
                    ("generations.parquet", &parquet),
                ],
            )
            .await;
            wait_for(&e, other, "FAILED").await;
            assert_eq!(e.core.db.count("feedback_items").await, 1);
        }
        let edges: i64 = sqlx::query_scalar(
            "SELECT count(*) FROM lineage_edges l JOIN feedback_tasks t ON t.id=l.from_id
            WHERE t.name=$1 AND l.relation='generated_by' AND l.to_kind IN ('mv','run')",
        )
        .bind(name)
        .fetch_one(e.core.db.pool())
        .await
        .unwrap();
        assert_eq!(edges, ids.len() as i64 + 1);
    }
}

#[tokio::test]
#[ignore = "needs PostgreSQL and MRL_TEST_FEEDBACK_PYTHON for the worker"]
async fn p39_feedback_export_exact_and_near_leakage() {
    if !worker_available() {
        return;
    }
    let e = Env::start().await;
    let eval = e.eval_version(e.prj, "holdout").await;
    let foreign = e.eval_version(e.sibling_project().await, "other").await;
    let prompt = (0..80)
        .map(|n| format!("word{n}"))
        .collect::<Vec<_>>()
        .join(" ");
    // A middle substitution changes five shingles (estimated similarity 0.8984375).
    let near = prompt.replace("word40", "changed");
    let hash = mrl_storage::sha256_hex(prompt.as_bytes());
    for id in [eval, foreign] {
        file(&e, id, "content_hashes.txt", format!("{hash}\n").as_bytes()).await;
        file(
            &e,
            id,
            "browse/00000.jsonl",
            json!({"prompt":prompt,"chosen":"yes","rejected":"no"})
                .to_string()
                .as_bytes(),
        )
        .await;
    }
    let task = e
        .task(
            json!({"name":"near","kind":"pairwise","config":{"overlap":1},
        "items":[{"prompt":near,"response_a":"x","response_b":"y"},
                 {"prompt":prompt,"response_a":"x","response_b":"y"}]}),
        )
        .await;
    let ann = e.person("ann", e.org, Role::Annotator).await;
    e.enroll(&task, &ann, false).await;
    assert_eq!(e.label_all(&task, &ann, prefer_x).await.len(), 2);
    let ds = e.dataset("answers").await;
    for invalid in [0.0, -0.2, 1.1] {
        let (status, problem) = e
            .call(
                Method::POST,
                &format!("/api/v1/feedback/tasks/{task}:export"),
                &e.owner,
                Some(json!({"dataset_id":ds, "minhash_threshold":invalid})),
            )
            .await;
        assert_eq!(status, 422, "{problem}");
    }
    for strict in [false, true] {
        let mut body = json!({"dataset_id":ds});
        if strict {
            body["minhash_threshold"] = json!(1.0);
        }
        let (status, export) = e
            .call(
                Method::POST,
                &format!("/api/v1/feedback/tasks/{task}:export"),
                &e.owner,
                Some(body),
            )
            .await;
        assert_eq!(status, 202, "{export}");
        let dsv: DatasetVersionId = export["dataset_version_id"]
            .as_str()
            .unwrap()
            .parse()
            .unwrap();
        let job: Uuid = sqlx::query_scalar("SELECT job_id FROM dataset_versions WHERE id=$1")
            .bind(dsv.as_uuid())
            .fetch_one(e.core.db.pool())
            .await
            .unwrap();
        let tmp = tempfile::tempdir().unwrap();
        let inputs = stage(&e, job, tmp.path()).await;
        assert_eq!(inputs["against"], json!({"against_0":eval}));
        assert_eq!(
            inputs["eval_schemas"],
            json!({"against_0":"pref.pairwise.v1"})
        );
        assert_eq!(inputs["minhash_threshold"], if strict { 1.0 } else { 0.85 });
        python(
            tmp.path(),
            r#"
import json
from pathlib import Path
from mrl_runtime.builtin.tasks import TaskContext
from mrl_runtime.builtin.data_prep import DATA_PREP
inputs=json.loads(Path("inputs.json").read_text())
staged={name:Path(name) for name in ("source","against_0")}
assert not DATA_PREP.validate(inputs,staged)
events=list(DATA_PREP.run(TaskContext(inputs,staged,Path("out"),lambda:False)))
Path("paths.json").write_text(json.dumps([e.path for e in events if hasattr(e, "path")]))
"#,
        );
        let result: Value =
            serde_json::from_slice(&std::fs::read(tmp.path().join("out/dataset.json")).unwrap())
                .unwrap();
        assert_eq!(
            result["leakage"][eval.to_string()]["records"],
            1,
            "{result}"
        );
        assert_eq!(
            result["minhash"][eval.to_string()]["examples"],
            if strict { json!([2]) } else { json!([1, 2]) },
            "{result}"
        );

        let names: Vec<String> =
            serde_json::from_slice(&std::fs::read(tmp.path().join("paths.json")).unwrap()).unwrap();
        let files: Vec<_> = names
            .iter()
            .map(|name| {
                (
                    name.as_str(),
                    std::fs::read(tmp.path().join("out").join(name)).unwrap(),
                )
            })
            .collect();
        e.finish_files(
            job,
            &files
                .iter()
                .map(|(k, v)| (*k, v.as_slice()))
                .collect::<Vec<_>>(),
        )
        .await;
        wait_for(&e, JobId::from_uuid(job), "COMPLETED").await;
        let url = format!("/api/v1/dataset-versions/{dsv}/validation");
        let (status, report) = e.call(Method::GET, &url, &e.owner, None).await;
        assert_eq!(status, 200, "{report}");
        assert_eq!(
            report["contamination"],
            json!([
                {"eval_dataset_version_id":eval,"method":"exact","overlapping_rows":1,"overlap_ratio":0.5},
                {"eval_dataset_version_id":eval,"method":"minhash","overlapping_rows":if strict {1} else {2},"overlap_ratio":if strict {0.5} else {1.0}}
            ]),
            "{report}"
        );
        if !strict {
            continue;
        }
        e.core.db.seed(&format!("UPDATE datasets SET eval_set=false WHERE id=(SELECT dataset_id FROM dataset_versions WHERE id='{}')",eval.as_uuid())).await;
        let (_, hidden) = e.call(Method::GET, &url, &e.owner, None).await;
        assert!(!hidden.to_string().contains(&eval.to_string()), "{hidden}");
        assert_eq!(hidden["report"]["check_passed"]["minhash"], Value::Null);
    }
}
