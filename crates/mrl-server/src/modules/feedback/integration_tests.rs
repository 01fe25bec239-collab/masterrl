//! P39 feedback tests against a real core and PostgreSQL (compiled by mrl-testkit as
//! `p39_feedback`; run with `cargo test -p mrl-testkit --lib -- --ignored p39_`).
//!
//! FB-1: items reach exactly `overlap` people; records are append-only and idempotent; an
//! export is a new dataset version that later labels never change. AI labels need the
//! provider's notice, come from the judge job's outputs under the server's rules, and stay
//! tagged `ai_pref`. Other orgs see nothing; annotators see only their own items.

use crate::p22_telemetry::{seed_run_in, Seeded};
use crate::pg::TestDb;
use crate::supabase::core::{config, Auth, CoreServer};
use crate::supabase::{MockSupabase, MockUser};
use axum::http::Method;
use mrl_domain::ids::{DatasetVersionId, OrgId, ProjectId, ProviderId, UserId, WorkspaceId};
use mrl_domain::rbac::Role;
use mrl_server::config::Mode;
use mrl_server::modules::artifacts::{ArtifactStore, ArtifactsModule};
use mrl_server::modules::feedback::{item_id_text, label, parse_item_id, Feedback};
use mrl_server::modules::lineage::{LineageWriter, NodeRef, Relation};
use mrl_server::modules::tenancy::{bind_role, Scope};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Duration;
use uuid::Uuid;

#[path = "queue_tests.rs"]
mod queue_tests;

struct Env {
    sb: MockSupabase,
    core: CoreServer,
    store: Arc<ArtifactStore>,
    org: OrgId,
    prj: ProjectId,
    owner: Auth,
    _objects: tempfile::TempDir,
}

async fn seed_org(core: &CoreServer, org: OrgId, prj: ProjectId) {
    let (o, w, p) = (org.as_uuid(), WorkspaceId::new().as_uuid(), prj.as_uuid());
    core.db
        .seed(&format!(
            "INSERT INTO organizations (id, slug, name, kind) VALUES ('{o}', 'o{n}', 'Lab', 'team');
             INSERT INTO workspaces (id, org_id, slug, name) VALUES ('{w}', '{o}', 'main', 'Main');
             INSERT INTO projects (id, org_id, workspace_id, slug, name)
             VALUES ('{p}', '{o}', '{w}', 'ai', 'AI');",
            n = o.simple(),
        ))
        .await;
}

impl Env {
    async fn start() -> Self {
        let sb = MockSupabase::start().await;
        let objects = tempfile::tempdir().unwrap();
        let mut cfg = config(Mode::Team, &sb);
        // Job outputs are placed by the tests; no scheduler or node runs the jobs.
        cfg.server
            .roles
            .retain(|role| *role != mrl_server::config::Role::Scheduler);
        cfg.object_store.url = Some(
            reqwest::Url::from_directory_path(objects.path())
                .unwrap()
                .into(),
        );
        let core = CoreServer::try_start(cfg.clone(), TestDb::new().await, Arc::default())
            .await
            .unwrap_or_else(|e| panic!("{}", e.explain()));
        let store = ArtifactsModule::new(core.db.db().clone(), &cfg).store();
        let (org, prj) = (OrgId::new(), ProjectId::new());
        seed_org(&core, org, prj).await;
        let mut env = Self {
            sb,
            core,
            store,
            org,
            prj,
            owner: Auth::None,
            _objects: objects,
        };
        env.owner = env.person("owner", org, Role::Owner).await;
        env
    }

    async fn person(&self, name: &str, org: OrgId, role: Role) -> Auth {
        self.person_in(name, org, role, Scope::Org).await
    }

    async fn person_in(&self, name: &str, org: OrgId, role: Role, scope: Scope) -> Auth {
        let user = MockUser::new(&format!("{name}@example.com"), name);
        let auth = Auth::Bearer(self.sb.access_token(&user, 600));
        let (s, v) = self.call(Method::GET, "/api/v1/auth/me", &auth, None).await;
        assert_eq!(s, 200, "{v}");
        let id: Uuid = sqlx::query_scalar("SELECT id FROM users WHERE supabase_user_id = $1")
            .bind(user.id)
            .fetch_one(self.core.db.pool())
            .await
            .unwrap();
        let mut tx = self.core.db.db().begin().await.unwrap();
        bind_role(&mut tx, org, UserId::from_uuid(id), role, scope)
            .await
            .unwrap();
        tx.commit().await.unwrap();
        auth
    }

    async fn call(&self, m: Method, path: &str, auth: &Auth, body: Option<Value>) -> (u16, Value) {
        let r = self.core.call(m, path, auth, body).await;
        let v = if r.text().is_empty() {
            Value::Null
        } else {
            r.json()
        };
        (r.status, v)
    }

    async fn task(&self, body: Value) -> String {
        let path = format!("/api/v1/projects/{}/feedback/tasks", self.prj);
        let (s, v) = self
            .call(Method::POST, &path, &self.owner, Some(body))
            .await;
        assert_eq!(s, 201, "{v}");
        v["id"].as_str().unwrap().to_owned()
    }

    async fn node(&self, org: OrgId) -> mrl_domain::ids::NodeId {
        let pool = Uuid::now_v7();
        let node = mrl_domain::ids::NodeId::new();
        self.core
            .db
            .seed(&format!(
                "INSERT INTO compute_pools (id, org_id, name) VALUES ('{pool}', '{}', '{pool}');
             INSERT INTO compute_nodes (id, pool_id, hostname, lifecycle, status)
             VALUES ('{}', '{pool}', 'provider-node', 'STATIC', 'ONLINE');",
                org.as_uuid(),
                node.as_uuid(),
            ))
            .await;
        node
    }

    async fn dataset(&self, name: &str) -> String {
        let path = format!("/api/v1/projects/{}/datasets", self.prj);
        let (s, v) = self
            .call(
                Method::POST,
                &path,
                &self.owner,
                Some(json!({"name": name})),
            )
            .await;
        assert_eq!(s, 201, "{v}");
        v["id"].as_str().unwrap().to_owned()
    }

    async fn run_on(&self, version: &str) -> String {
        let run = seed_run_in(
            &self.core.db,
            Seeded {
                org: self.org.as_uuid(),
                project: self.prj.as_uuid(),
                run: Uuid::now_v7(),
                job: Uuid::now_v7(),
                attempt: Uuid::now_v7(),
                attempt_no: 1,
                node: self.node(self.org).await.as_uuid(),
            },
            json!({}),
        )
        .await
        .run_id();
        self.link(&run, Relation::TrainedOn, version).await;
        run
    }

    async fn link(&self, from: &str, relation: Relation, to: &str) {
        let mut tx = self.core.db.db().begin().await.unwrap();
        LineageWriter::link(
            &mut tx,
            &self.org.to_string(),
            NodeRef::parse(from).unwrap(),
            relation,
            NodeRef::parse(to).unwrap(),
        )
        .await
        .unwrap();
        tx.commit().await.unwrap();
    }

    async fn lineage(&self, run: &str, auth: &Auth) -> Value {
        let (status, graph) = self
            .call(
                Method::GET,
                &format!("/api/v1/lineage/{run}?direction=up&depth=2"),
                auth,
                None,
            )
            .await;
        assert_eq!(status, 200, "{graph}");
        graph
    }

    async fn eval_version(&self, project: ProjectId, name: &str) -> DatasetVersionId {
        let ds = Uuid::now_v7();
        let v = DatasetVersionId::new();
        self.core.db.seed(&format!(
            "INSERT INTO datasets (id, org_id, project_id, name, eval_set, created_by)
             VALUES ('{ds}', '{org}', '{project}', '{name}', true, 'fixture');
             INSERT INTO dataset_versions
                (id, org_id, dataset_id, seq, schema_id, state, source_kind, content_sha256, ready_at, created_by)
             VALUES ('{version}', '{org}', '{ds}', 1, 'pref.pairwise.v1', 'READY', 'upload',
                decode(repeat('aa', 32), 'hex'), now(), 'fixture');
             INSERT INTO dataset_files (dataset_version_id, org_id, path, role, object_key, sha256, size_bytes)
             VALUES ('{version}', '{org}', 'content_hashes.txt', 'derived', 'fixture/{name}.txt',
                decode(repeat('bb', 32), 'hex'), 65);",
            version = v.as_uuid(), org = self.org.as_uuid(), project = project.as_uuid(),
        )).await;
        v
    }

    async fn sibling_project(&self) -> ProjectId {
        let project = ProjectId::new();
        sqlx::query(
            "INSERT INTO projects (id, org_id, workspace_id, slug, name)
             SELECT $1, org_id, workspace_id, 'sibling', 'Sibling' FROM projects WHERE id=$2",
        )
        .bind(project.as_uuid())
        .bind(self.prj.as_uuid())
        .execute(self.core.db.pool())
        .await
        .unwrap();
        project
    }

    /// Labels everything `who` is handed with `pick(item view)`; returns the item ids.
    async fn label_all(
        &self,
        ft: &str,
        who: &Auth,
        mut pick: impl FnMut(&Value) -> Value,
    ) -> Vec<String> {
        let mut done = Vec::new();
        loop {
            let next = format!("/api/v1/feedback/tasks/{ft}/next-item");
            let (s, item) = self.call(Method::POST, &next, who, None).await;
            if s == 204 {
                return done;
            }
            assert_eq!(s, 200, "{item}");
            for hidden in ["gold", "origin", "swapped", "response_a", "response_b"] {
                assert!(item.get(hidden).is_none(), "{hidden} leaked: {item}");
            }
            // Asking again before answering hands back the same item.
            let (_, again) = self.call(Method::POST, &next, who, None).await;
            assert_eq!(again["id"], item["id"]);
            assert_eq!(again["lease_id"], item["lease_id"]);
            let id = item["id"].as_str().unwrap().to_owned();
            let path = format!("/api/v1/feedback/items/{id}/records");
            let (s, v) = self
                .call(
                    Method::POST,
                    &path,
                    who,
                    Some(
                        json!({"lease_id":item["lease_id"], "value": pick(&item), "time_ms": 9000}),
                    ),
                )
                .await;
            assert_eq!(s, 201, "{v}");
            done.push(id);
            assert!(done.len() < 50, "the queue never ended");
        }
    }

    /// The original file of a dataset version.
    async fn version_file(&self, dsv: &str) -> (Vec<u8>, Vec<u8>) {
        let id: DatasetVersionId = dsv.parse().unwrap();
        let (key, sha): (String, Vec<u8>) = sqlx::query_as(
            "SELECT object_key, sha256 FROM dataset_files
              WHERE dataset_version_id = $1 AND role = 'original'",
        )
        .bind(id.as_uuid())
        .fetch_one(self.core.db.pool())
        .await
        .unwrap();
        let st = self.store.org_store(&self.org.to_string()).await.unwrap();
        let bytes = st.get(&key).await.unwrap().to_vec();
        (bytes, sha)
    }

    /// Places `labels.jsonl` as the finished outputs of `job`; the completion chain runs.
    async fn finish_job(&self, job: Uuid, labels: &[u8]) {
        self.finish_files(job, &[("labels.jsonl", labels)]).await;
    }

    async fn finish_files(&self, job: Uuid, files: &[(&str, &[u8])]) {
        let entries: Vec<_> = files
            .iter()
            .map(|&(path, bytes)| (path, bytes, bytes.len(), bytes))
            .collect();
        self.finish_manifest(job, &entries).await;
    }

    async fn finish_manifest(&self, job: Uuid, files: &[(&str, &[u8], usize, &[u8])]) {
        let st = self.store.org_store(&self.org.to_string()).await.unwrap();
        let mut manifest_files = Vec::new();
        for (path, bytes, size, original) in files {
            let sha = mrl_storage::sha256_hex(original);
            st.put(&st.keys().blob(&sha).unwrap(), bytes.to_vec().into())
                .await
                .unwrap();
            manifest_files.push(json!({"path":path,"size":size,"sha256":sha,"role":"data"}));
        }
        let manifest = json!({"schema_version": "artifact-manifest/v1", "kind": "dataset",
            "created_at": "2026-12-01T00:00:00Z","files":manifest_files});
        let artifact = Uuid::now_v7();
        let attempt = Uuid::now_v7();
        let org = self.org.as_uuid();
        let mut tx = self.core.db.db().begin().await.unwrap();
        sqlx::query(
            "INSERT INTO artifacts (id,org_id,project_id,name,kind,prefix,manifest,size_bytes,state,created_by,committed_at,files_checked)
             VALUES ($1,$2,$3,$4,'dataset',$5,$6,0,'COMMITTED','system',now(),true)",
        )
        .bind(artifact)
        .bind(self.org.to_string())
        .bind(self.prj.to_string())
        .bind(artifact.to_string())
        .bind(format!("orgs/{}/fixture/{artifact}", self.org))
        .bind(manifest)
        .execute(&mut *tx)
        .await
        .unwrap();
        sqlx::query(
            "INSERT INTO job_attempts (id,org_id,job_id,attempt_no,epoch,state)
             VALUES ($1,$2,$3,1,1,'EXITED_OK')",
        )
        .bind(attempt)
        .bind(org)
        .bind(job)
        .execute(&mut *tx)
        .await
        .unwrap();
        sqlx::query("UPDATE jobs SET state='FINALIZING',epoch=1,current_attempt_id=$2 WHERE id=$1")
            .bind(job)
            .bind(attempt)
            .execute(&mut *tx)
            .await
            .unwrap();
        sqlx::query("UPDATE builtin_jobs SET upload_attempt_id=$2,artifact_id=$3 WHERE job_id=$1")
            .bind(job)
            .bind(attempt)
            .bind(artifact)
            .execute(&mut *tx)
            .await
            .unwrap();
        tx.commit().await.unwrap();
    }
}

fn left() -> impl Fn(&Value) -> Value {
    |_| json!({"choice": "left"})
}

/// Prefers the answer `x` wherever it is shown.
fn prefer_x(item: &Value) -> Value {
    json!({"choice": if item["left"] == "x" { "left" } else { "right" }})
}

#[tokio::test]
#[ignore = "needs PostgreSQL (DATABASE_URL)"]
async fn p39_fb1_overlap_append_only_idempotent_and_exports_never_change() {
    let e = Env::start().await;
    let items: Vec<Value> = (0..4)
        .map(|n| json!({"prompt": format!("q{n}"), "response_a": "x", "response_b": "y"}))
        .chain([
            json!({"prompt": "gold", "response_a": "x", "response_b": "y",
            "gold": {"choice": "a"}}),
        ])
        .collect();
    let ft = e
        .task(
            json!({"name": "pairs", "kind": "pairwise", "guidelines": "Pick the better answer.",
            "config": {"overlap": 3}, "items": items}),
        )
        .await;
    // Overlap 3: three people each label every item; a fourth gets nothing.
    let mut ann: Vec<Auth> = Vec::new();
    for n in 0..4 {
        ann.push(e.person(&format!("ann{n}"), e.org, Role::Annotator).await);
    }
    for a in &ann {
        e.enroll(&ft, a, false).await;
    }
    let mut leases = Vec::new();
    for a in &ann[..3] {
        let done = e
            .label_all(&ft, a, |item| {
                if item["prompt"] == "q0" {
                    leases.push(item["lease_id"].clone());
                }
                prefer_x(item)
            })
            .await;
        assert_eq!(done.len(), 5);
    }
    let (s, _) = e
        .call(
            Method::POST,
            &format!("/api/v1/feedback/tasks/{ft}/next-item"),
            &ann[3],
            None,
        )
        .await;
    assert_eq!(s, 204);
    let per_item: Vec<i64> = sqlx::query_scalar(
        "SELECT count(DISTINCT annotator) FROM feedback_records GROUP BY item_id",
    )
    .fetch_all(e.core.db.pool())
    .await
    .unwrap();
    assert_eq!(per_item, vec![3; 5]);
    // Annotators see the task, not other people's records or the quality report.
    let (s, v) = e
        .call(
            Method::GET,
            &format!("/api/v1/feedback/tasks/{ft}"),
            &ann[0],
            None,
        )
        .await;
    assert_eq!((s, v["labelled_by_you"].as_i64()), (200, Some(5)), "{v}");
    let (s, _) = e
        .call(
            Method::GET,
            &format!("/api/v1/feedback/tasks/{ft}/agreement"),
            &ann[0],
            None,
        )
        .await;
    assert_eq!(s, 403);
    // Everyone agreed, and the gold item was answered right.
    let (s, report) = e
        .call(
            Method::GET,
            &format!("/api/v1/feedback/tasks/{ft}/agreement"),
            &e.owner,
            None,
        )
        .await;
    assert_eq!(s, 200, "{report}");
    assert_eq!(report["complete"], 5);
    assert_eq!(report["disputed"], json!([]));
    for a in report["annotators"].as_array().unwrap() {
        assert_eq!(a["gold_accuracy"], 1.0, "{report}");
    }

    // Records are append-only, even for the database's own users.
    let edited = sqlx::query("UPDATE feedback_records SET value = '{\"choice\":\"b\"}'")
        .execute(e.core.db.pool())
        .await;
    assert!(edited.is_err(), "records changed in place");
    assert!(sqlx::query("DELETE FROM feedback_records")
        .execute(e.core.db.pool())
        .await
        .is_err());

    // Export 1: four rows (gold is never exported), pseudonymous people.
    let ds = e.dataset("prefs").await;
    let eval = e.eval_version(e.prj, "holdout").await;
    let sibling = e.sibling_project().await;
    e.eval_version(sibling, "foreign-holdout").await;
    let export = format!("/api/v1/feedback/tasks/{ft}:export");
    let export_once = || {
        e.core.call_with(
            Method::POST,
            &export,
            &e.owner,
            Some(json!({"dataset_id": ds})),
            &[("Idempotency-Key", "fb1-hash")],
        )
    };
    let (a, b) = tokio::join!(export_once(), export_once());
    assert!(matches!(
        (a.status, b.status),
        (202, 409) | (409, 202) | (202, 202)
    ));
    let first = if a.status == 202 { a.json() } else { b.json() };
    let counts = || {
        sqlx::query_as::<_, (i64, i64, i64)>(
            "SELECT (SELECT count(*) FROM feedback_exports),
                    (SELECT count(*) FROM dataset_versions), (SELECT count(*) FROM jobs)",
        )
        .fetch_one(e.core.db.pool())
    };
    let before_replay = counts().await.unwrap();
    assert_eq!(before_replay, (1, 3, 1)); // Two seeded eval versions and one export.
    let replay = export_once().await;
    assert_eq!(replay.status, 202, "{}", replay.text());
    assert_eq!(replay.json(), first);
    assert_eq!(counts().await.unwrap(), before_replay);
    assert_eq!(
        (first["rows"].as_u64(), first["dropped"]["gold"].as_u64()),
        (Some(4), Some(1))
    );
    assert_eq!(first["schema_id"], "pref.pairwise.v1");
    let dsv1 = first["dataset_version_id"].as_str().unwrap().to_owned();
    let id: DatasetVersionId = dsv1.parse().unwrap();
    let (inputs, files, task, kind): (Value, Value, String, String) = sqlx::query_as(
        "SELECT b.inputs, b.files, b.task, j.kind FROM dataset_versions v
         JOIN jobs j ON j.id = v.job_id JOIN builtin_jobs b ON b.job_id = j.id WHERE v.id=$1",
    )
    .bind(id.as_uuid())
    .fetch_one(e.core.db.pool())
    .await
    .unwrap();
    assert_eq!((task.as_str(), kind.as_str()), ("data_prep", "DATA_PREP"));
    assert_eq!(inputs["against"], json!({"against_0": eval}));
    let files = files.as_array().unwrap();
    assert_eq!(files.len(), 2, "{files:?}");
    assert!(
        files
            .iter()
            .any(|f| f["local_path"] == "source/feedback.jsonl"),
        "{files:?}"
    );
    assert!(
        files.contains(&json!({
            "name": "against_0", "local_path": "against_0/content_hashes.txt",
            "key": "fixture/holdout.txt", "sha256": "bb".repeat(32), "size": 65
        })),
        "{files:?}"
    );
    let (bytes1, sha1) = e.version_file(&dsv1).await;
    let text = String::from_utf8(bytes1.clone()).unwrap();
    println!("FB-1 export SHA-256 {}", mrl_storage::sha256_hex(&bytes1));
    assert_eq!(text.lines().count(), 4);
    for line in text.lines() {
        let row: Value = serde_json::from_str(line).unwrap();
        assert_eq!(
            (row["chosen"].as_str(), row["rejected"].as_str()),
            (Some("x"), Some("y"))
        );
        assert_eq!(row["meta"]["source"], "human_pref");
        assert!(!line.contains("usr_") && !line.contains("ann0"), "{line}");
    }

    // A person changes their mind about one item: a new record naming the old one, sent
    // twice with the same key (one record), then the key with another label (refused).
    let item: Uuid = sqlx::query_scalar("SELECT id FROM feedback_items WHERE prompt = 'q0'")
        .fetch_one(e.core.db.pool())
        .await
        .unwrap();
    let fi = mrl_server::modules::feedback::item_id_text(item);
    let (s, recs) = e
        .call(
            Method::GET,
            &format!("/api/v1/feedback/items/{fi}/records"),
            &e.owner,
            None,
        )
        .await;
    assert_eq!(s, 200, "{recs}");
    let first_rec = recs["items"][0].clone();
    // Find which annotator owns the first record by asking each to supersede it.
    let path = format!("/api/v1/feedback/items/{fi}/records");
    let mut owner_of = None;
    assert_eq!(leases.len(), 3);
    for (a, lease) in ann[..3].iter().zip(leases) {
        let body = json!({"lease_id":lease, "value": {"choice": "tie"}, "supersedes_id": first_rec["id"],
            "client_key": "change-1"});
        let (s, v) = e.call(Method::POST, &path, a, Some(body.clone())).await;
        if s == 201 {
            let (s2, v2) = e.call(Method::POST, &path, a, Some(body)).await;
            assert_eq!(
                (s2, &v2["id"]),
                (200, &v["id"]),
                "a retry answers the same record"
            );
            let (s3, v3) = e
                .call(
                    Method::POST,
                    &path,
                    a,
                    Some(json!({"value": {"choice": "left"}, "client_key": "change-1"})),
                )
                .await;
            assert_eq!(
                (s3, v3["code"].as_str()),
                (422, Some("MRL-IDEM-002")),
                "{v3}"
            );
            owner_of = Some(v["supersedes_id"].clone());
        } else {
            // Someone else's record can't be replaced.
            assert_eq!((s, v["code"].as_str()), (422, Some("MRL-VAL-391")), "{v}");
        }
    }
    assert_eq!(owner_of, Some(first_rec["id"].clone()));
    let total: i64 = sqlx::query_scalar("SELECT count(*) FROM feedback_records WHERE item_id = $1")
        .bind(item)
        .fetch_one(e.core.db.pool())
        .await
        .unwrap();
    assert_eq!(total, 4, "the edit is one new record; the old one stays");

    // Export 2 sees the edit (q0 is now 2 x and a tie: still x by majority); export 1 is
    // untouched, byte for byte.
    let (s, second) = e
        .call(
            Method::POST,
            &export,
            &e.owner,
            Some(json!({"dataset_id": ds})),
        )
        .await;
    assert_eq!(s, 202, "{second}");
    let dsv2 = second["dataset_version_id"].as_str().unwrap().to_owned();
    assert_ne!(dsv1, dsv2);
    let (again, sha_again) = e.version_file(&dsv1).await;
    assert_eq!((again, sha_again), (bytes1, sha1));
    let (s, list) = e
        .call(
            Method::GET,
            &format!("/api/v1/feedback/tasks/{ft}/exports"),
            &e.owner,
            None,
        )
        .await;
    assert_eq!((s, list["items"].as_array().map(Vec::len)), (200, Some(2)));
    assert_eq!(list["items"][1]["dataset_version_id"], dsv1);
    assert!(list["items"][0]["provenance"]["records_up_to"].is_string());

    // The quality gate: a strict minimum blocks the export unless a maintainer overrides,
    // and a researcher may not override.
    let strict = e
        .task(
            json!({"name": "strict", "kind": "pairwise", "config": {"overlap": 2,
            "min_agreement": 0.99},
            "items": [{"prompt": "a", "response_a": "x", "response_b": "y"},
                      {"prompt": "b", "response_a": "x", "response_b": "y"},
                      {"prompt": "c", "response_a": "x", "response_b": "y"}]}),
        )
        .await;
    for a in &ann[..2] {
        e.enroll(&strict, a, false).await;
    }
    e.label_all(&strict, &ann[0], prefer_x).await;
    // Disagree on one item regardless of which side displays x. Two rows remain exportable.
    e.label_all(&strict, &ann[1], |item| {
        if item["prompt"] == "a" {
            json!({"choice": "tie"})
        } else {
            prefer_x(item)
        }
    })
    .await;
    let export = format!("/api/v1/feedback/tasks/{strict}:export");
    let (s, v) = e
        .call(
            Method::POST,
            &export,
            &e.owner,
            Some(json!({"dataset_id": ds})),
        )
        .await;
    assert_eq!((s, v["code"].as_str()), (409, Some("MRL-STATE-393")), "{v}");
    let researcher = e.person("res", e.org, Role::Researcher).await;
    let (s, v) = e
        .call(
            Method::POST,
            &export,
            &researcher,
            Some(json!({"dataset_id": ds, "override_gate": true})),
        )
        .await;
    assert_eq!(s, 403, "{v}");
    let (s, v) = e
        .call(
            Method::POST,
            &export,
            &e.owner,
            Some(json!({"dataset_id": ds, "override_gate": true})),
        )
        .await;
    assert_eq!(s, 202, "{v}");
    let audited: i64 = sqlx::query_scalar(
        "SELECT count(*) FROM audit_events WHERE action = 'feedback.export.override'",
    )
    .fetch_one(e.core.db.pool())
    .await
    .unwrap();
    assert_eq!(audited, 1);
}

#[tokio::test]
#[ignore = "needs PostgreSQL (DATABASE_URL)"]
async fn p39_jd1_ai_labels_need_the_notice_and_follow_the_servers_rules() {
    let e = Env::start().await;
    let items: Vec<Value> = (0..4)
        .map(|n| {
            json!({"prompt": format!("q{n}"), "response_a": format!("a{n}"),
            "response_b": format!("b{n}")})
        })
        .collect();
    let ft = e
        .task(json!({"name": "judge", "kind": "pairwise", "items": items}))
        .await;
    let path = format!("/api/v1/projects/{}/providers", e.prj);
    let (s, p) = e
        .call(
            Method::POST,
            &path,
            &e.owner,
            Some(json!({"name": "closed", "kind": "openai_compatible",
                "base_url": "https://api.example.com/v1", "model": "m"})),
        )
        .await;
    assert_eq!(s, 201, "{p}");
    let prv = p["id"].as_str().unwrap().to_owned();
    let label = format!("/api/v1/feedback/tasks/{ft}:label");
    // A closed model's labels are training data: its notice comes first.
    let (s, v) = e
        .call(
            Method::POST,
            &label,
            &e.owner,
            Some(json!({"provider_id": prv})),
        )
        .await;
    assert_eq!((s, v["code"].as_str()), (409, Some("MRL-STATE-390")), "{v}");
    let (s, v) = e
        .call(
            Method::POST,
            &format!("/api/v1/providers/{prv}/notice:acknowledge"),
            &e.owner,
            Some(json!({"use": "ai_labels", "notice": "distillation", "version": 1})),
        )
        .await;
    assert_eq!(s, 200, "{v}");
    let node = e.node(e.org).await;
    let foreign = e.node(OrgId::new()).await;
    let missing = e
        .call(
            Method::POST,
            &label,
            &e.owner,
            Some(json!({"provider_id": prv})),
        )
        .await;
    assert_eq!(missing.0, 422, "{missing:?}");
    let hidden = e
        .call(
            Method::POST,
            &label,
            &e.owner,
            Some(json!({"provider_id": prv, "node_id": foreign})),
        )
        .await;
    assert_eq!(hidden.0, 404, "{hidden:?}");
    let check = e
        .call(
            Method::POST,
            &format!("/api/v1/providers/{prv}:test"),
            &e.owner,
            Some(json!({"node_id": node})),
        )
        .await;
    assert_eq!(check.0, 202, "{check:?}");
    let check_job: mrl_domain::ids::JobId = check.1["job_id"].as_str().unwrap().parse().unwrap();
    let check_resource: Value =
        sqlx::query_scalar("SELECT resource_request FROM jobs WHERE id = $1")
            .bind(check_job.as_uuid())
            .fetch_one(e.core.db.pool())
            .await
            .unwrap();
    assert_eq!(check_resource["roles"][0]["node_ids"], json!([node]));
    let (s, run) = e
        .call(
            Method::POST,
            &label,
            &e.owner,
            Some(json!({"provider_id": prv, "node_id": node})),
        )
        .await;
    assert_eq!(s, 202, "{run}");
    assert_eq!(
        (run["state"].as_str(), run["items"].as_u64()),
        (Some("RUNNING"), Some(4))
    );
    let (s, v) = e
        .call(
            Method::POST,
            &label,
            &e.owner,
            Some(json!({"provider_id": prv, "node_id": node})),
        )
        .await;
    assert_eq!(
        (s, v["code"].as_str()),
        (409, Some("MRL-CONFLICT-392")),
        "{v}"
    );
    let job: mrl_domain::ids::JobId = run["job_id"].as_str().unwrap().parse().unwrap();
    // The job carries the template and the provider's public settings, never a key.
    let (kind, inputs, request): (String, Value, Value) = sqlx::query_as(
        "SELECT j.kind, b.inputs, j.resource_request FROM jobs j JOIN builtin_jobs b ON b.job_id = j.id WHERE j.id = $1",
    )
    .bind(job.as_uuid())
    .fetch_one(e.core.db.pool())
    .await
    .unwrap();
    assert_eq!(kind, "GENERATE");
    assert_eq!(request["roles"][0]["node_ids"], json!([node]));
    assert_eq!(inputs["template_version"], 1);
    assert!(inputs["template"].as_str().unwrap().contains("<<<ANSWER_1"));
    let uses: i64 = sqlx::query_scalar(
        "SELECT count(*) FROM provider_uses WHERE use_kind = 'ai_labels' AND job_id = $1",
    )
    .bind(job.as_uuid())
    .fetch_one(e.core.db.pool())
    .await
    .unwrap();
    assert_eq!(uses, 1);

    // The job's raw replies: one consistent pair, one position-biased, one unreadable, one
    // failed call, plus lines the server ignores (unknown item, a repeat, junk).
    let ids: BTreeMap<String, String> =
        sqlx::query_as::<_, (String, Uuid)>("SELECT prompt, id FROM feedback_items ORDER BY seq")
            .fetch_all(e.core.db.pool())
            .await
            .unwrap()
            .into_iter()
            .map(|(p, id)| (p, mrl_server::modules::feedback::item_id_text(id)))
            .collect();
    let lines = [
        json!({"item": ids["q0"], "ab": "2", "ba": "1."}),
        json!({"item": ids["q1"], "ab": "1", "ba": "1"}),
        json!({"item": ids["q2"], "ab": "Answer 1 is better", "ba": "2"}),
        json!({"item": ids["q3"], "error": "PROVIDER_UNREACHABLE"}),
        json!({"item": mrl_server::modules::feedback::item_id_text(Uuid::now_v7()), "ab": "1", "ba": "2"}),
        json!({"item": ids["q0"], "ab": "1", "ba": "2"}),
    ];
    let mut out: Vec<u8> = lines
        .iter()
        .flat_map(|l| format!("{l}\n").into_bytes())
        .collect();
    out.extend_from_slice(b"not json\n");
    e.finish_job(job.as_uuid(), &out).await;
    let runs = format!("/api/v1/feedback/tasks/{ft}/labelings");
    let done = tokio::time::timeout(Duration::from_secs(30), async {
        loop {
            let (_, v) = e.call(Method::GET, &runs, &e.owner, None).await;
            if v["items"][0]["state"] == "DONE" {
                return v["items"][0].clone();
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    })
    .await
    .expect("the labelling run never finished");
    assert_eq!(
        done["counts"],
        json!({"labelled": 1, "inconsistent": 1, "invalid_output": 1, "call_failed": 1,
            "ignored_lines": 3}),
        "{done}"
    );
    type StoredLabel = (Uuid, Option<Value>, Option<String>, String, String);
    let rows: Vec<StoredLabel> = sqlx::query_as(
        "SELECT item_id, value, skip_reason, source, annotator FROM feedback_records
          WHERE annotator_kind = 'ai_judge' ORDER BY created_at",
    )
    .fetch_all(e.core.db.pool())
    .await
    .unwrap();
    assert_eq!(rows.len(), 4);
    for (item, value, skip, source, who) in &rows {
        assert_eq!(source, "ai_pref");
        assert!(who.starts_with("ai:prv_"), "{who}");
        if mrl_server::modules::feedback::item_id_text(*item) == ids["q0"] {
            assert_eq!(value, &Some(json!({"choice": "b"})));
        } else {
            assert!(value.is_none() && skip.is_some());
        }
    }
    // Only the failed call is eligible for a retry, not the two dropped judgments.
    let mut conn = e.core.db.pool().acquire().await.unwrap();
    let remaining = label::pending(
        &mut conn,
        ft.parse::<mrl_domain::ids::FeedbackTaskId>()
            .unwrap()
            .as_uuid(),
        prv.parse::<ProviderId>().unwrap().as_uuid(),
        10,
    )
    .await
    .unwrap();
    drop(conn);
    assert_eq!(remaining.len(), 1);
    assert_eq!(item_id_text(remaining[0].id), ids["q3"]);

    let provider = |path: &str, name: &str, auth: &Auth| {
        let auth = auth.clone();
        let path = path.to_owned();
        let body = json!({"name": name, "kind": "openai_compatible",
            "base_url": "https://api.example.com/v1", "model": "m"});
        let e = &e;
        async move {
            let (status, out) = e.call(Method::POST, &path, &auth, Some(body)).await;
            assert_eq!(status, 201, "{out}");
            out["id"].as_str().unwrap().to_owned()
        }
    };
    let winner = provider(&path, "second-winner", &e.owner).await;
    let loser = provider(&path, "losing-vote", &e.owner).await;
    let task: mrl_domain::ids::FeedbackTaskId = ft.parse().unwrap();
    for (provider, choice) in [(&winner, "b"), (&loser, "a")] {
        sqlx::query(
            "INSERT INTO feedback_records (id, org_id, task_id, item_id, annotator,
                annotator_kind, source, provider_id, judge_template, value, guideline_version)
             VALUES ($1,$2,$3,$4,$5,'ai_judge','ai_pref',$6,1,$7,1)",
        )
        .bind(Uuid::now_v7())
        .bind(e.org.as_uuid())
        .bind(task.as_uuid())
        .bind(parse_item_id(&ids["q0"]).unwrap())
        .bind(format!("ai:{provider}"))
        .bind(provider.parse::<ProviderId>().unwrap().as_uuid())
        .bind(json!({"choice": choice}))
        .execute(e.core.db.pool())
        .await
        .unwrap();
    }

    // Exports keep the sources apart: AI labels only with `ai` (or `both`).
    let ds = e.dataset("ai-prefs").await;
    let export = format!("/api/v1/feedback/tasks/{ft}:export");
    let (s, v) = e
        .call(
            Method::POST,
            &export,
            &e.owner,
            Some(json!({"dataset_id": ds})),
        )
        .await;
    assert_eq!((s, v["code"].as_str()), (422, Some("MRL-VAL-391")), "{v}");
    let (s, v) = e
        .call(
            Method::POST,
            &export,
            &e.owner,
            Some(json!({"dataset_id": ds, "source": "ai"})),
        )
        .await;
    assert_eq!((s, v["rows"].as_u64()), (202, Some(1)), "{v}");
    let dsv = v["dataset_version_id"].as_str().unwrap();
    let run = e.run_on(dsv).await;
    let graph = e.lineage(&run, &e.owner).await;
    let ids_in = |graph: &Value| -> BTreeSet<String> {
        graph["nodes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|node| node["id"].as_str().unwrap().to_owned())
            .collect()
    };
    assert_eq!(
        ids_in(&graph),
        BTreeSet::from([
            run.clone(),
            dsv.into(),
            ft.clone(),
            prv.clone(),
            winner.clone()
        ])
    );
    let edges = graph["edges"].as_array().unwrap();
    assert_eq!(edges.len(), 4, "{graph}");
    for edge in [
        json!({"from": run, "relation": "trained_on", "to": dsv}),
        json!({"from": dsv, "relation": "labelled_from", "to": ft}),
        json!({"from": dsv, "relation": "generated_by", "to": prv}),
        json!({"from": dsv, "relation": "generated_by", "to": winner}),
    ] {
        assert!(edges.contains(&edge), "{graph}");
    }
    assert!(!graph.to_string().contains(&loser), "{graph}");

    // The same task already has accepted AI votes. A human export only links the task.
    e.label_all(&ft, &e.owner, left()).await;
    let (status, human) = e
        .call(
            Method::POST,
            &export,
            &e.owner,
            Some(json!({"dataset_id": ds, "source": "human"})),
        )
        .await;
    assert_eq!(status, 202, "{human}");
    let human_version = human["dataset_version_id"].as_str().unwrap();
    let human_run = e.run_on(human_version).await;
    let human_graph = e.lineage(&human_run, &e.owner).await;
    assert_eq!(
        ids_in(&human_graph),
        BTreeSet::from([human_run, human_version.into(), ft.clone()])
    );
    assert_eq!(
        human_graph["edges"].as_array().unwrap().len(),
        2,
        "{human_graph}"
    );

    // P19 requires org-wide lineage.read before checking individual nodes.
    let reader = e
        .person_in("project-reader", e.org, Role::Viewer, Scope::Project(e.prj))
        .await;
    let (status, _) = e
        .call(Method::GET, &format!("/api/v1/runs/{run}"), &reader, None)
        .await;
    assert_eq!(status, 200);
    let (status, _) = e
        .call(
            Method::GET,
            &format!("/api/v1/lineage/{run}"),
            &reader,
            None,
        )
        .await;
    assert_eq!(status, 404);

    // Even a graph reader must see redacted nodes for legacy edges into another org's project.
    let (foreign_org, foreign_project) = (OrgId::new(), ProjectId::new());
    seed_org(&e.core, foreign_org, foreign_project).await;
    let other_owner = e.person("foreign-owner", foreign_org, Role::Owner).await;
    let (status, task) = e
        .call(
            Method::POST,
            &format!("/api/v1/projects/{foreign_project}/feedback/tasks"),
            &other_owner,
            Some(json!({"name": "private-task", "kind": "pairwise"})),
        )
        .await;
    assert_eq!(status, 201, "{task}");
    let foreign_task = task["id"].as_str().unwrap();
    let foreign_provider = provider(
        &format!("/api/v1/projects/{foreign_project}/providers"),
        "private-provider",
        &other_owner,
    )
    .await;
    e.link(dsv, Relation::LabelledFrom, foreign_task).await;
    e.link(dsv, Relation::GeneratedBy, &foreign_provider).await;
    let scoped = e.lineage(&run, &e.owner).await;
    let visible = scoped["nodes"].as_array().unwrap();
    assert_eq!(
        visible.iter().filter(|n| n["redacted"] == true).count(),
        2,
        "{scoped}"
    );
    assert_eq!(visible.len(), 7, "{scoped}");
    let body = scoped.to_string();
    assert!(
        !body.contains(foreign_task) && !body.contains(&foreign_provider),
        "{body}"
    );
    let (bytes, _) = e
        .version_file(v["dataset_version_id"].as_str().unwrap())
        .await;
    let row: Value = serde_json::from_slice(bytes.split(|b| *b == b'\n').next().unwrap()).unwrap();
    assert_eq!(
        (row["chosen"].as_str(), row["meta"]["source"].as_str()),
        (Some("b0"), Some("ai_pref"))
    );
}

#[tokio::test]
#[ignore = "needs PostgreSQL (DATABASE_URL)"]
async fn p39_feedback_other_orgs_see_nothing_and_annotators_only_their_items() {
    let e = Env::start().await;
    let ft = e
        .task(
            json!({"name": "pairs", "kind": "pairwise", "config": {"overlap": 1},
            "items": [{"prompt": "q", "response_a": "x", "response_b": "y"},
                      {"prompt": "r", "response_a": "x", "response_b": "y"}]}),
        )
        .await;
    let ann = e.person("ann", e.org, Role::Annotator).await;
    let other = e.person("other", e.org, Role::Annotator).await;
    e.enroll(&ft, &ann, false).await;
    e.enroll(&ft, &other, false).await;
    let (s, item) = e
        .call(
            Method::POST,
            &format!("/api/v1/feedback/tasks/{ft}/next-item"),
            &ann,
            None,
        )
        .await;
    assert_eq!(s, 200, "{item}");
    let fi = item["id"].as_str().unwrap().to_owned();
    assert!(parse_item_id(&fi).is_some());
    // Another annotator neither sees nor labels an item that isn't theirs.
    let (s, _) = e
        .call(
            Method::GET,
            &format!("/api/v1/feedback/items/{fi}"),
            &other,
            None,
        )
        .await;
    assert_eq!(s, 404);
    let (s, _) = e
        .call(
            Method::POST,
            &format!("/api/v1/feedback/items/{fi}/records"),
            &other,
            Some(json!({"lease_id":item["lease_id"], "value": {"choice": "left"}})),
        )
        .await;
    assert_eq!(s, 404);
    let (s, _) = e
        .call(
            Method::GET,
            &format!("/api/v1/feedback/items/{fi}"),
            &ann,
            None,
        )
        .await;
    assert_eq!(s, 200);
    // A bad label shape is a field problem; skipping needs a reason.
    let rec = format!("/api/v1/feedback/items/{fi}/records");
    for mut bad in [
        json!({"value": {"choice": "a"}}),
        json!({}),
        json!({"skip_reason": " "}),
    ] {
        bad["lease_id"] = item["lease_id"].clone();
        let (s, v) = e.call(Method::POST, &rec, &ann, Some(bad)).await;
        assert_eq!((s, v["code"].as_str()), (422, Some("MRL-VAL-391")), "{v}");
    }
    // Closing stops new labels.
    let (s, _) = e
        .call(
            Method::POST,
            &format!("/api/v1/feedback/tasks/{ft}:close"),
            &e.owner,
            None,
        )
        .await;
    assert_eq!(s, 200);
    let (s, v) = e
        .call(
            Method::POST,
            &rec,
            &ann,
            Some(json!({"lease_id":item["lease_id"], "value": {"choice": "left"}})),
        )
        .await;
    assert_eq!((s, v["code"].as_str()), (409, Some("MRL-STATE-392")), "{v}");

    // Another org's owner gets 404 everywhere.
    let (far, far_prj) = (OrgId::new(), ProjectId::new());
    seed_org(&e.core, far, far_prj).await;
    let stranger = e.person("stranger", far, Role::Owner).await;
    let ds = e.dataset("mine").await;
    let prv = format!("prv_{}", "0".repeat(26));
    let routes: Vec<(Method, String, Option<Value>)> = vec![
        (
            Method::GET,
            format!("/api/v1/projects/{}/feedback/tasks", e.prj),
            None,
        ),
        (
            Method::POST,
            format!("/api/v1/projects/{}/feedback/tasks", e.prj),
            Some(json!({"name": "x", "kind": "thumbs"})),
        ),
        (Method::GET, format!("/api/v1/feedback/tasks/{ft}"), None),
        (
            Method::POST,
            format!("/api/v1/feedback/tasks/{ft}/items"),
            Some(json!({"items": [{"prompt": "q", "response_a": "x", "response_b": "y"}]})),
        ),
        (
            Method::POST,
            format!("/api/v1/feedback/tasks/{ft}/guidelines"),
            Some(json!({"body": "x"})),
        ),
        (
            Method::POST,
            format!("/api/v1/feedback/tasks/{ft}/next-item"),
            None,
        ),
        (
            Method::GET,
            format!("/api/v1/feedback/tasks/{ft}/agreement"),
            None,
        ),
        (
            Method::GET,
            format!("/api/v1/feedback/tasks/{ft}/exports"),
            None,
        ),
        (
            Method::GET,
            format!("/api/v1/feedback/tasks/{ft}/labelings"),
            None,
        ),
        (
            Method::POST,
            format!("/api/v1/feedback/tasks/{ft}:close"),
            None,
        ),
        (
            Method::POST,
            format!("/api/v1/feedback/tasks/{ft}:export"),
            Some(json!({"dataset_id": ds})),
        ),
        (
            Method::POST,
            format!("/api/v1/feedback/tasks/{ft}:label"),
            Some(json!({"provider_id": prv})),
        ),
        (Method::GET, format!("/api/v1/feedback/items/{fi}"), None),
        (
            Method::GET,
            format!("/api/v1/feedback/items/{fi}/records"),
            None,
        ),
        (
            Method::POST,
            format!("/api/v1/feedback/items/{fi}/records"),
            Some(json!({"value": {"choice": "left"}})),
        ),
        (
            Method::POST,
            format!("/api/v1/feedback/items/{fi}:resolve"),
            Some(json!({"discard": true})),
        ),
    ];
    for (m, p, b) in &routes {
        let (s, v) = e.call(m.clone(), p, &stranger, b.clone()).await;
        assert_eq!(s, 404, "{m} {p}: {v}");
    }
    // The owner's export to a dataset of another project is a 404 as well.
    let far_ds = {
        let (s, v) = e
            .call(
                Method::POST,
                &format!("/api/v1/projects/{far_prj}/datasets"),
                &stranger,
                Some(json!({"name": "theirs"})),
            )
            .await;
        assert_eq!(s, 201, "{v}");
        v["id"].as_str().unwrap().to_owned()
    };
    let (s, _) = e
        .call(
            Method::POST,
            &format!("/api/v1/feedback/tasks/{ft}:export"),
            &e.owner,
            Some(json!({"dataset_id": far_ds})),
        )
        .await;
    assert_eq!(s, 404);
}

#[tokio::test]
#[ignore = "needs PostgreSQL (DATABASE_URL)"]
async fn p39_settlement_checks_coverage_and_retries_only_failed_calls() {
    use mrl_server::modules::checkpoints::{verifier, CheckpointsModule};
    use mrl_server::modules::events::{Event, EventConsumer};
    use mrl_server::modules::jobs::{Chains, CompletionVerifier};

    let e = Env::start().await;
    let ft = e
        .task(json!({"name":"retry","kind":"pairwise","items":[
        {"prompt":"p","response_a":"a","response_b":"b"},
        {"prompt":"q","response_a":"x","response_b":"y"}]}))
        .await;
    let (s, p) = e
        .call(
            Method::POST,
            &format!("/api/v1/projects/{}/providers", e.prj),
            &e.owner,
            Some(
                json!({"name":"judge","kind":"openai_compatible","open_weight":true,
            "base_url":"https://api.example.com/v1","model":"m"}),
            ),
        )
        .await;
    assert_eq!(s, 201, "{p}");
    let input = json!({"provider_id":p["id"],"node_id":e.node(e.org).await});
    let label_path = format!("/api/v1/feedback/tasks/{ft}:label");
    let start = || e.call(Method::POST, &label_path, &e.owner, Some(input.clone()));
    let runs = format!("/api/v1/feedback/tasks/{ft}/labelings");
    let db = e.core.db.db();
    let chains = Chains::registered(db, &e.core.config);
    let service = CheckpointsModule::new(db.clone(), &e.core.config).service();
    let ended = mrl_server::registry::consumers(db)
        .into_iter()
        .find(|c| c.name() == label::LabelingEnded.name())
        .unwrap();
    let finalize = async |job: Uuid, expected: &str| {
        verifier::finalize(&service, &chains).await.unwrap();
        let state: String = sqlx::query_scalar("SELECT state FROM jobs WHERE id = $1")
            .bind(job)
            .fetch_one(db.pool())
            .await
            .unwrap();
        assert_eq!(state, expected, "job {job}");
    };
    let settled = async |run: &Value| {
        let (status, v) = e.call(Method::GET, &runs, &e.owner, None).await;
        assert_eq!(status, 200, "{v}");
        v["items"]
            .as_array()
            .unwrap()
            .iter()
            .find(|item| item["id"] == run["id"] && item["job_id"] == run["job_id"])
            .unwrap_or_else(|| panic!("missing labelling {run} in {v}"))
            .clone()
    };
    let job = |run: &Value| {
        run["job_id"]
            .as_str()
            .unwrap()
            .parse::<mrl_domain::ids::JobId>()
            .unwrap()
            .as_uuid()
    };
    let ids: Vec<Uuid> = sqlx::query_scalar("SELECT id FROM feedback_items ORDER BY seq")
        .fetch_all(e.core.db.pool())
        .await
        .unwrap();
    let vote = |id| json!({"item":item_id_text(id),"ab":"1","ba":"2"});
    let first = vote(ids[0]).to_string();
    let truncated = format!(
        "{first}\n{first}\n{{\"item\":\"{}\",\"ab\":\"1\"}}",
        item_id_text(ids[1])
    );
    let complete = format!("{first}\n{}", vote(ids[1]));
    let changed = complete.replace(r#""1""#, r#""2""#);
    for (name, size, bytes, original) in [
        ("other.jsonl", complete.len(), &complete, &complete),
        ("labels.jsonl", (64 << 20) + 1, &complete, &complete),
        ("labels.jsonl", complete.len(), &changed, &complete),
        ("labels.jsonl", truncated.len(), &truncated, &truncated),
    ] {
        let (s, run) = start().await;
        assert_eq!(s, 202, "{run}");
        e.finish_manifest(
            job(&run),
            &[(name, bytes.as_bytes(), size, original.as_bytes())],
        )
        .await;
        finalize(job(&run), "FAILED").await;
        // An older transaction in another test database can hold back the dispatcher's
        // snapshot xmin. Deliver this job's committed failure, even if it races a replay.
        let event: Event = sqlx::query_as(
            "SELECT id, event_id, org_id, aggregate_kind, aggregate_id, aggregate_seq,
                    type, schema_version, payload, trace_context, created_at, xid::text::bigint AS xid
               FROM outbox_events WHERE aggregate_kind = 'job' AND aggregate_id = $1 AND type = 'job.failed'",
        )
        .bind(job(&run))
        .fetch_one(db.pool())
        .await
        .unwrap();
        assert!(ended.accepts(&event.event_type));
        let mut tx = db.begin().await.unwrap();
        ended.handle(&mut tx, &event).await.unwrap();
        tx.commit().await.unwrap();
        let failed = settled(&run).await;
        assert_eq!(failed["state"], "FAILED", "{failed}");
        assert_eq!(failed["reason"]["code"], "MRL-DATA-390", "{failed}");
        assert_eq!(e.core.db.count("feedback_records").await, 0);
    }
    for (n, error) in ["PROVIDER_UNREACHABLE", "PROVIDER_LIMIT"]
        .into_iter()
        .enumerate()
    {
        let (s, run) = start().await;
        assert_eq!(s, 202, "{run}");
        let line = json!({"item":item_id_text(ids[1]),"error":error});
        let lines = format!("{first}\n{line}\n{line}\n");
        // Hold settlement while preparing a replay of the actual completion write.
        // Race it with the finalizer, then repeat it after the transaction commits.
        let mut hold = db.begin().await.unwrap();
        sqlx::query("SELECT id FROM feedback_labelings WHERE job_id = $1 FOR UPDATE")
            .bind(job(&run))
            .execute(&mut *hold)
            .await
            .unwrap();
        e.finish_job(job(&run), lines.as_bytes()).await;
        let row = sqlx::query_as("SELECT * FROM jobs WHERE id = $1")
            .bind(job(&run))
            .fetch_one(db.pool())
            .await
            .unwrap();
        let (_, write) = label::JudgeLabels::new(db.clone())
            .prepare(&row)
            .await
            .unwrap();
        let write = write.unwrap();
        hold.rollback().await.unwrap();
        let replay = || async {
            let mut tx = db.begin().await.unwrap();
            write.commit(&mut tx).await.unwrap();
            tx.commit().await.unwrap();
        };
        tokio::join!(finalize(job(&run), "COMPLETED"), replay(), replay());
        replay().await;
        let done = settled(&run).await;
        assert_eq!(done["state"], "DONE", "{done}");
        assert_eq!(done["items"], 2 - n);
        assert_eq!(done["counts"]["call_failed"], 1);
        assert_eq!(done["counts"]["ignored_lines"], n + 1);
    }
    let (a, b) = tokio::join!(start(), start());
    let (ok, busy) = if a.0 == 202 { (a, b) } else { (b, a) };
    assert_eq!((ok.0, busy.0), (202, 409), "{ok:?} {busy:?}");
    assert_eq!(ok.1["items"], 1);
    e.finish_job(job(&ok.1), vote(ids[1]).to_string().as_bytes())
        .await;
    finalize(job(&ok.1), "COMPLETED").await;
    let done = settled(&ok.1).await;
    assert_eq!(done["state"], "DONE", "{done}");
    assert_eq!(done["items"], 1);
    assert_eq!(done["counts"]["labelled"], 1);
    assert_eq!(start().await.0, 422);
    let totals: (i64, i64) = sqlx::query_as("SELECT count(*), count(value) FROM feedback_records")
        .fetch_one(e.core.db.pool())
        .await
        .unwrap();
    assert_eq!(totals, (4, 2));
    e.core.stop().await;
}

#[tokio::test]
#[ignore = "needs PostgreSQL (DATABASE_URL)"]
async fn p39_settlement_command_restarts_with_one_connection() {
    let db = TestDb::new().await;
    let mut cfg = mrl_server::Config::default();
    cfg.database.max_connections = 1;
    cfg.database.acquire_timeout_seconds = 30;
    let restart = || {
        let db = db.replica_with(&cfg.database);
        Feedback {
            store: ArtifactsModule::new(db.clone(), &cfg).store(),
            providers: mrl_server::modules::providers::ProvidersModule::new(db.clone(), &cfg)
                .shared(),
            db,
            mode: Mode::Solo,
        }
    };
    let org = Uuid::nil();
    let (task, provider, run, first, second) = (
        Uuid::now_v7(),
        Uuid::now_v7(),
        Uuid::now_v7(),
        Uuid::now_v7(),
        Uuid::now_v7(),
    );
    db.seed(&format!(
        "INSERT INTO feedback_tasks (id,org_id,project_id,name,kind,config,created_by)
         VALUES ('{task}','{org}',gen_random_uuid(),'judge','pairwise','{{}}','solo');
         INSERT INTO feedback_items (id,org_id,task_id,seq,prompt,response_a,response_b)
         VALUES ('{first}','{org}','{task}',1,'q','a','b'),
                ('{second}','{org}','{task}',2,'p','c','d');
         INSERT INTO ai_providers (id,org_id,project_id,name,kind,open_weight,limits,command,secret_id,created_by)
         SELECT '{provider}','{org}',project_id,'test','custom_command',true,'{{}}',
                '{{\"program\":\"/usr/bin/false\"}}',gen_random_uuid(),'solo' FROM feedback_tasks;
         INSERT INTO feedback_labelings (id,org_id,task_id,provider_id,state,created_by,item_ids,guideline_version,provider_revision)
         VALUES ('{run}','{org}','{task}','{provider}','RUNNING','solo',ARRAY['{second}']::uuid[],1,0);
         INSERT INTO feedback_records (id,org_id,task_id,item_id,annotator,annotator_kind,source,provider_id,value,skip_reason,guideline_version)
         VALUES (gen_random_uuid(),'{org}','{task}','{first}','judge','ai_judge','ai_pref','{provider}','{{\"choice\":\"a\"}}',NULL,1),
                (gen_random_uuid(),'{org}','{task}','{second}','judge','ai_judge','ai_pref','{provider}',NULL,'call_failed',1);"
    )).await;
    // A previous outage must not hide the item. Reaching the missing-key error also
    // exercises both pool lookups without waiting for a nested checkout to time out.
    let step = |svc: Feedback| async move {
        tokio::time::timeout(Duration::from_secs(5), label::step(&svc, None))
            .await
            .expect("a nested checkout blocked the worker")
            .unwrap()
    };
    assert!(step(restart()).await);
    let (state, reason, counts): (String, Value, Value) =
        sqlx::query_as("SELECT state,reason,counts FROM feedback_labelings")
            .fetch_one(db.pool())
            .await
            .unwrap();
    assert_eq!(state, "FAILED");
    assert_eq!(reason["code"], "MRL-LINK-390", "{reason}");
    assert_eq!(counts["labelled"], 0);
    assert_eq!(counts["call_failed"], 0);

    // Simulate a committed batch followed by process death before the final step.
    let retry = Uuid::now_v7();
    db.seed(&format!(
        "INSERT INTO feedback_labelings (id,org_id,task_id,provider_id,state,created_by,item_ids,guideline_version,provider_revision)
         VALUES ('{retry}','{org}','{task}','{provider}','RUNNING','solo',ARRAY['{second}']::uuid[],1,0);
         INSERT INTO feedback_records (id,org_id,task_id,item_id,annotator,annotator_kind,source,provider_id,skip_reason,guideline_version,idempotency_key)
         VALUES (gen_random_uuid(),'{org}','{task}','{second}','judge','ai_judge','ai_pref','{provider}','call_failed',1,'{retry}');"
    )).await;
    let (a, b) = tokio::join!(step(restart()), step(restart()));
    assert_ne!(a, b);
    let (state, counts): (String, Value) =
        sqlx::query_as("SELECT state,counts FROM feedback_labelings WHERE id = $1")
            .bind(retry)
            .fetch_one(db.pool())
            .await
            .unwrap();
    assert_eq!(state, "DONE");
    assert_eq!(counts["labelled"], 0);
    assert_eq!(counts["call_failed"], 1);
    assert_eq!(db.count("feedback_records").await, 3);
}
#[path = "generation_tests.rs"]
mod generation_tests;
