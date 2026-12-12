use super::*;

impl Env {
    async fn user_id(&self, who: &Auth) -> String {
        let (_, me) = self.call(Method::GET, "/api/v1/auth/me", who, None).await;
        me["user"]["id"].as_str().unwrap().to_owned()
    }

    pub(super) async fn enroll(&self, ft: &str, who: &Auth, pii: bool) {
        let user = self.user_id(who).await;
        let (s, v) = self
            .call(
                Method::PUT,
                &format!("/api/v1/feedback/tasks/{ft}/members/{user}"),
                &self.owner,
                Some(json!({"member":true,"pii_allowed":pii})),
            )
            .await;
        assert_eq!(s, 204, "{v}");
    }

    async fn keyed(&self, path: &str, who: &Auth, body: Option<Value>, expected: u16) -> Value {
        let r = self
            .core
            .call_with(
                Method::POST,
                path,
                who,
                body,
                &[("Idempotency-Key", "same")],
            )
            .await;
        assert_eq!(r.status, expected, "{path}: {}", r.text());
        if r.text().is_empty() {
            Value::Null
        } else {
            r.json()
        }
    }
}

#[tokio::test]
#[ignore = "needs PostgreSQL (DATABASE_URL)"]
async fn p39_feedback_queue_membership_clearance_and_lease_replay() {
    let e = Env::start().await;
    let ann = e
        .person_in("one", e.org, Role::Annotator, Scope::Project(e.prj))
        .await;
    let ft = e
        .task(
            json!({"name":"mine","kind":"thumbs","guidelines":"mine only",
        "items":[{"prompt":"private","response_a":"x","origin":{"sensitivity":"restricted-pii"}},
                 {"prompt":"safe","response_a":"x"}]}),
        )
        .await;
    let other = e
        .task(json!({"name":"hidden","kind":"thumbs","guidelines":"private rules"}))
        .await;
    e.enroll(&ft, &ann, false).await;
    let (_, list) = e
        .call(
            Method::GET,
            &format!("/api/v1/projects/{}/feedback/tasks", e.prj),
            &ann,
            None,
        )
        .await;
    assert_eq!(list["items"].as_array().unwrap().len(), 1, "{list}");
    assert_eq!(list["items"][0]["id"], ft);
    assert!(!list.to_string().contains("private rules"));
    let hidden = format!("/api/v1/feedback/tasks/{other}");
    assert_eq!(e.call(Method::GET, &hidden, &ann, None).await.0, 404);
    assert_eq!(
        e.call(Method::POST, &format!("{hidden}/next-item"), &ann, None)
            .await
            .0,
        404
    );
    let next = format!("/api/v1/feedback/tasks/{ft}/next-item");
    let safe = e.keyed(&next, &ann, None, 200).await;
    assert_eq!(safe["prompt"], "safe");
    let path = format!("/api/v1/feedback/items/{}", safe["id"].as_str().unwrap());
    e.core
        .db
        .seed("UPDATE feedback_assignments SET expires_at=now()-interval '1 minute'")
        .await;
    assert_eq!(e.call(Method::GET, &path, &ann, None).await.0, 404);
    assert_eq!(
        e.call(
            Method::POST,
            &format!("{path}/records"),
            &ann,
            Some(json!({"lease_id":safe["lease_id"],"value":{"thumb":"up"}}))
        )
        .await
        .0,
        409
    );
    e.keyed(&next, &ann, None, 204).await;
    let (_, renewed) = e.call(Method::POST, &next, &ann, None).await;
    assert_eq!(renewed["id"], safe["id"]);
    e.keyed(&next, &ann, None, 204).await;
    let records = format!("{path}/records");
    let vote = json!({"lease_id":renewed["lease_id"],"value":{"thumb":"up"}});
    let receipt = e.keyed(&records, &ann, Some(vote.clone()), 201).await;
    e.core.db.seed("DELETE FROM idempotency_keys").await;
    assert_eq!(
        e.keyed(&records, &ann, Some(vote.clone()), 201).await,
        receipt
    );
    assert_eq!(e.core.db.count("feedback_records").await, 1);
    assert_eq!(e.call(Method::GET, &path, &ann, None).await.0, 404);
    assert_eq!(e.call(Method::POST, &next, &ann, None).await.0, 204);
    let member = format!(
        "/api/v1/feedback/tasks/{ft}/members/{}",
        e.user_id(&ann).await
    );
    assert_eq!(
        e.call(
            Method::PUT,
            &member,
            &ann,
            Some(json!({"member":true,"pii_allowed":true}))
        )
        .await
        .0,
        403
    );
    e.enroll(&ft, &ann, true).await;
    let (_, private) = e.call(Method::POST, &next, &ann, None).await;
    assert_eq!(private["prompt"], "private");
    let path = format!("/api/v1/feedback/items/{}", private["id"].as_str().unwrap());
    // An ordinary project reader cannot bypass the prompt's classification.
    assert_eq!(e.call(Method::GET, &path, &e.owner, None).await.0, 404);
    let ds = e.dataset("sensitive").await;
    let export = format!("/api/v1/feedback/tasks/{ft}:export");
    assert_eq!(
        e.call(
            Method::POST,
            &export,
            &e.owner,
            Some(json!({"dataset_id":ds}))
        )
        .await
        .0,
        403
    );
    e.enroll(&ft, &e.owner, true).await;
    assert_eq!(e.call(Method::GET, &path, &e.owner, None).await.0, 200);
    e.enroll(&ft, &ann, false).await;
    assert_eq!(e.call(Method::GET, &path, &ann, None).await.0, 404);
    assert_eq!(e.call(Method::POST, &next, &ann, None).await.0, 204);
    assert_eq!(
        e.call(
            Method::PUT,
            &member,
            &e.owner,
            Some(json!({"member":false}))
        )
        .await
        .0,
        204
    );
    e.keyed(&next, &ann, None, 404).await;
    e.keyed(&records, &ann, Some(vote), 404).await;
    e.label_all(&ft, &e.owner, |_| json!({"thumb":"up"})).await;
    let body = json!({"dataset_id":ds});
    e.keyed(&export, &e.owner, Some(body.clone()), 202).await;
    e.enroll(&ft, &e.owner, false).await;
    e.keyed(&export, &e.owner, Some(body), 403).await;
    assert_eq!(e.core.db.count("feedback_exports").await, 1);
    let restricted: bool = sqlx::query_scalar(
        "SELECT dataset_version_is_restricted(dataset_version_id) FROM feedback_exports",
    )
    .fetch_one(e.core.db.pool())
    .await
    .unwrap();
    assert!(restricted);
}

#[tokio::test]
#[ignore = "needs PostgreSQL (DATABASE_URL)"]
async fn p39_feedback_skips_reopen_overlap_and_exports_pin_versions() {
    let e = Env::start().await;
    let ft = e
        .task(
            json!({"name":"votes","kind":"thumbs","config":{"overlap":2},
        "items":[{"prompt":"q","response_a":"x"}]}),
        )
        .await;
    let a = e.person("first", e.org, Role::Annotator).await;
    let b = e.person("second", e.org, Role::Annotator).await;
    let c = e.person("third", e.org, Role::Annotator).await;
    for who in [&a, &b, &c] {
        e.enroll(&ft, who, false).await;
    }
    let root = format!("/api/v1/feedback/tasks/{ft}");
    let ds = e.dataset("votes").await;
    let export = format!("{root}:export");
    let next = format!("{root}/next-item");
    let (_, item) = e.call(Method::POST, &next, &a, None).await;
    let rec = format!(
        "/api/v1/feedback/items/{}/records",
        item["id"].as_str().unwrap()
    );
    let vote = json!({"lease_id":item["lease_id"],"value":{"thumb":"up"}});
    let (_, first) = e.call(Method::POST, &rec, &a, Some(vote.clone())).await;
    let (_, rules) = e
        .call(
            Method::POST,
            &format!("{root}/guidelines"),
            &e.owner,
            Some(json!({"body":"new"})),
        )
        .await;
    assert_eq!(rules["guideline_version"], 2);
    e.label_all(&ft, &b, |_| json!({"thumb":"up"})).await;
    let (_, full) = e.call(Method::GET, &root, &a, None).await;
    assert_eq!(full["complete"], 1);
    let (_, out) = e
        .call(
            Method::POST,
            &export,
            &e.owner,
            Some(json!({"dataset_id":ds})),
        )
        .await;
    assert_eq!(out["rows"], 1, "{out}");
    let (_, list) = e
        .call(Method::GET, &format!("{root}/exports"), &e.owner, None)
        .await;
    assert_eq!(
        list["items"][0]["provenance"]["guideline_versions"],
        json!([1, 2])
    );
    let (s, skip) = e
        .call(
            Method::POST,
            &rec,
            &a,
            Some(json!({"lease_id":item["lease_id"],"supersedes_id":first["id"],"skip_reason":"not sure"})),
        )
        .await;
    assert_eq!(s, 201, "{skip}");
    let (_, progress) = e.call(Method::GET, &root, &a, None).await;
    assert_eq!(progress["complete"], 0);
    assert_eq!(progress["labelled_by_you"], 0);
    let (_, report) = e
        .call(Method::GET, &format!("{root}/agreement"), &e.owner, None)
        .await;
    assert_eq!(report["complete"], 0);
    assert_eq!(
        e.call(
            Method::POST,
            &export,
            &e.owner,
            Some(json!({"dataset_id":ds}))
        )
        .await
        .0,
        422
    );
    let (s, over) = e
        .call(
            Method::POST,
            &export,
            &e.owner,
            Some(json!({"dataset_id":ds,"override_gate":true})),
        )
        .await;
    assert_eq!((s, over["overridden"].as_bool()), (202, Some(true)));
    let (_, replacement) = e.call(Method::POST, &next, &c, None).await;
    assert_eq!(replacement["id"], item["id"]);
    assert_eq!(
        e.call(
            Method::POST,
            &rec,
            &a,
            Some(json!({"lease_id":item["lease_id"],"supersedes_id":skip["id"],"value":{"thumb":"up"}}))
        )
        .await
        .0,
        409
    );
    // A first submission that is a skip also releases its place.
    assert_eq!(
        e.call(
            Method::POST,
            &rec,
            &c,
            Some(json!({"lease_id":replacement["lease_id"],"skip_reason":"unclear"}))
        )
        .await
        .0,
        201
    );
    let (_, last) = e.call(Method::POST, &next, &e.owner, None).await;
    assert_eq!(last["id"], item["id"]);
    assert_eq!(
        e.call(
            Method::POST,
            &rec,
            &e.owner,
            Some(json!({"lease_id":last["lease_id"],"value":{"thumb":"up"}}))
        )
        .await
        .0,
        201
    );
    assert_eq!(e.call(Method::POST, &next, &e.owner, None).await.0, 204);
}

#[tokio::test]
#[ignore = "needs PostgreSQL (DATABASE_URL)"]
async fn p39_feedback_receipts_survive_restart_and_recheck_identities() {
    let mut e = Env::start().await;
    let ft = e.task(json!({"name":"retry","kind":"thumbs"})).await;
    let root = format!("/api/v1/feedback/tasks/{ft}");
    let items = format!("{root}/items");
    let rules = format!("{root}/guidelines");
    let add = json!({"items":[{"prompt":"q","response_a":"x"}]});
    let set = json!({"body":"first"});
    let (added, again) = tokio::join!(
        e.keyed(&items, &e.owner, Some(add.clone()), 201),
        e.keyed(&items, &e.owner, Some(add.clone()), 201),
    );
    assert_eq!(added, again);
    let first = e.keyed(&rules, &e.owner, Some(set.clone()), 200).await;
    let manager = e.person("manager", e.org, Role::Maintainer).await;
    let actor: UserId = e.user_id(&manager).await.parse().unwrap();
    let fi = &e.label_all(&ft, &e.owner, |_| json!({"thumb":"up"})).await[0];
    let resolve = format!("/api/v1/feedback/items/{fi}:resolve");
    let decision = json!({"value":{"thumb":"down"}});
    let result = e
        .keyed(&resolve, &manager, Some(decision.clone()), 200)
        .await;
    assert!(result["items"][0]["annotator"]
        .as_str()
        .unwrap()
        .starts_with("usr_"));
    // Lose all generic cache entries, restart the core, and change both state and role.
    e.core.db.seed("DELETE FROM idempotency_keys").await;
    let cfg = e.core.config.clone();
    e.core = e.core.restart(cfg).await;
    let (s, _) = e
        .call(
            Method::POST,
            &rules,
            &e.owner,
            Some(json!({"body":"second"})),
        )
        .await;
    assert_eq!(s, 200);
    assert_eq!(
        e.keyed(&items, &e.owner, Some(add.clone()), 201).await,
        added
    );
    assert_eq!(e.keyed(&rules, &e.owner, Some(set), 200).await, first);
    assert_eq!(
        e.keyed(&resolve, &manager, Some(decision.clone()), 200)
            .await,
        result
    );
    for (path, who, body) in [
        (
            &items,
            &e.owner,
            json!({"items":[{"prompt":"different","response_a":"y"}]}),
        ),
        (&rules, &e.owner, json!({"body":"different"})),
        (&resolve, &manager, json!({"discard":true})),
    ] {
        assert_eq!(
            e.keyed(path, who, Some(body), 422).await["code"],
            "MRL-IDEM-002"
        );
    }
    assert_eq!(e.core.db.count("feedback_items").await, 1);
    assert_eq!(e.core.db.count("annotation_guidelines").await, 3);
    assert_eq!(e.core.db.count("feedback_resolutions").await, 1);
    let change = |role: &'static str| {
        sqlx::query("UPDATE role_bindings SET role=$1 WHERE principal_id=$2")
            .bind(role)
            .bind(actor.as_uuid())
            .execute(e.core.db.pool())
    };
    change("researcher").await.unwrap();
    let redacted = e
        .keyed(&resolve, &manager, Some(decision.clone()), 200)
        .await;
    assert!(
        redacted["items"][0]["annotator"]
            .as_str()
            .unwrap()
            .starts_with("ann_"),
        "{redacted}"
    );
    let (_, records) = e
        .call(
            Method::GET,
            &format!("/api/v1/feedback/items/{fi}/records"),
            &manager,
            None,
        )
        .await;
    assert_eq!(records, redacted);
    let (_, report) = e
        .call(Method::GET, &format!("{root}/agreement"), &manager, None)
        .await;
    assert_eq!(report["annotators"][0]["annotator"], "Labeller 1");
    assert_ne!(
        e.keyed(&items, &manager, Some(add.clone()), 201).await,
        added
    );
    let other = e.task(json!({"name":"other","kind":"thumbs"})).await;
    assert_ne!(
        e.keyed(
            &format!("/api/v1/feedback/tasks/{other}/items"),
            &e.owner,
            Some(add),
            201
        )
        .await,
        added
    );
    change("viewer").await.unwrap();
    e.keyed(&resolve, &manager, Some(decision), 403).await;
    assert_eq!(e.core.db.count("feedback_resolutions").await, 1);
}

#[tokio::test]
#[ignore = "needs PostgreSQL (DATABASE_URL)"]
async fn p39_feedback_gold_is_mixed_per_person() {
    let e = Env::start().await;
    let ft = e
        .task(
            json!({"name":"gold","kind":"thumbs","config":{"gold_ratio":0.5},
        "items":[{"prompt":"a","response_a":"x"},{"prompt":"b","response_a":"y"},
                 {"prompt":"g","response_a":"x","gold":{"thumb":"up"}},
                 {"prompt":"h","response_a":"y","gold":{"thumb":"down"}}]}),
        )
        .await;
    let mut prompts = Vec::new();
    for _ in 0..4 {
        let (s, v) = e
            .call(
                Method::POST,
                &format!("/api/v1/feedback/tasks/{ft}/next-item"),
                &e.owner,
                None,
            )
            .await;
        assert_eq!(s, 200, "{v}");
        prompts.push(v["prompt"].clone());
        let (s, _) = e
            .call(
                Method::POST,
                &format!(
                    "/api/v1/feedback/items/{}/records",
                    v["id"].as_str().unwrap()
                ),
                &e.owner,
                Some(json!({"lease_id":v["lease_id"],"value":{"thumb":"up"}})),
            )
            .await;
        assert_eq!(s, 201);
    }
    assert_eq!(
        prompts[..2]
            .iter()
            .filter(|v| *v == "g" || *v == "h")
            .count(),
        1,
        "{prompts:?}"
    );
}

#[tokio::test]
#[ignore = "needs PostgreSQL (DATABASE_URL)"]
async fn p39_label_receipt_rechecks_clearance_and_selected_node_after_settlement() {
    let e = Env::start().await;
    let ft = e
        .task(json!({"name":"private","kind":"pairwise","items":[{
        "prompt":"private","response_a":"a","response_b":"b",
        "origin":{"sensitivity":"restricted-pii"}}]}))
        .await;
    let (status, p) = e
        .call(
            Method::POST,
            &format!("/api/v1/projects/{}/providers", e.prj),
            &e.owner,
            Some(json!({"name":"local","kind":"local","server":"ollama","model":"m"})),
        )
        .await;
    assert_eq!(status, 201, "{p}");
    let path = format!("/api/v1/feedback/tasks/{ft}:label");
    let body = json!({"provider_id":p["id"],"node_id":e.node(e.org).await});
    let submit = || e.keyed(&path, &e.owner, Some(body.clone()), 202);
    e.keyed(&path, &e.owner, Some(body.clone()), 403).await;
    assert_eq!(e.core.db.count("feedback_labelings").await, 0);
    e.enroll(&ft, &e.owner, true).await;
    let (first, retry) = tokio::join!(submit(), submit());
    assert_eq!(first, retry);
    // A lost confirmation and a failed job must not start a second pass with the same key.
    e.core
        .db
        .seed(
            "DELETE FROM idempotency_keys;
        UPDATE feedback_labelings SET state='FAILED', finished_at=now()",
        )
        .await;
    assert_eq!(submit().await, first);
    for (org, status) in [(e.org, 422), (OrgId::new(), 404)] {
        let other = json!({"provider_id":p["id"],"node_id":e.node(org).await});
        e.keyed(&path, &e.owner, Some(other), status).await;
    }
    e.enroll(&ft, &e.owner, false).await;
    e.keyed(
        &path.replace(":label", "%3Alabel"),
        &e.owner,
        Some(body),
        403,
    )
    .await;
    assert_eq!(e.core.db.count("feedback_labelings").await, 1);
    assert_eq!(e.core.db.count("provider_uses").await, 1);
    assert_eq!(e.core.db.count("builtin_jobs").await, 1);
    e.core.stop().await;
}

#[tokio::test]
#[ignore = "needs PostgreSQL (DATABASE_URL)"]
async fn p39_feedback_renewal_fences_stale_tabs_but_not_committed_retries() {
    let e = Env::start().await;
    let ft = e
        .task(json!({"name":"tabs","kind":"thumbs","guidelines":"old",
        "items":[{"prompt":"q","response_a":"a"}]}))
        .await;
    let root = format!("/api/v1/feedback/tasks/{ft}");
    let next = format!("{root}/next-item");
    let (_, a) = e.call(Method::POST, &next, &e.owner, None).await;
    assert_eq!(a["guideline_version"], 1);
    let item = format!("/api/v1/feedback/items/{}", a["id"].as_str().unwrap());
    let records = format!("{item}/records");
    let expire = "UPDATE feedback_assignments SET expires_at=clock_timestamp()-interval '1 second'";
    e.core.db.seed(expire).await;
    let (_, rules) = e
        .call(
            Method::POST,
            &format!("{root}/guidelines"),
            &e.owner,
            Some(json!({"body":"replacement"})),
        )
        .await;
    assert_eq!(rules["guideline_version"], 2);
    let (_, b) = e.call(Method::POST, &next, &e.owner, None).await;
    assert_eq!(a["id"], b["id"]);
    assert_ne!(a["lease_id"], b["lease_id"]);
    assert_eq!(b["guidelines"], "replacement");
    assert_eq!(
        e.call(Method::GET, &item, &e.owner, None).await.1["lease_id"],
        b["lease_id"]
    );
    for stale in [
        json!({"lease_id":a["lease_id"],"value":{"thumb":"down"}}),
        json!({"lease_id":a["lease_id"],"skip_reason":"old"}),
        json!({"value":{"thumb":"down"}}),
    ] {
        let (s, problem) = e.call(Method::POST, &records, &e.owner, Some(stale)).await;
        assert_eq!(
            (s, problem["code"].as_str()),
            (409, Some("MRL-STATE-392")),
            "{problem}"
        );
    }
    assert_eq!(e.core.db.count("feedback_records").await, 0);
    assert_eq!(e.call(Method::POST, &next, &e.owner, None).await.1, b);
    let vote = json!({"lease_id":b["lease_id"],"value":{"thumb":"up"},"client_key":"b"});
    let receipt = e.keyed(&records, &e.owner, Some(vote.clone()), 201).await;
    e.core.db.seed(expire).await;
    assert_eq!(
        e.keyed(&records, &e.owner, Some(vote.clone()), 201).await,
        receipt
    );
    assert_eq!(
        e.call(Method::POST, &records, &e.owner, Some(vote)).await,
        (200, receipt)
    );
    let versions: Vec<i32> = sqlx::query_scalar("SELECT guideline_version FROM feedback_records")
        .fetch_all(e.core.db.pool())
        .await
        .unwrap();
    assert_eq!(versions, [2]);
}

// Use actual exported rows for the browse page. Only the worker's output is a fixture.
async fn publish_rows(e: &Env, version: &str, rows: &[u8]) -> Uuid {
    let id = version.parse::<DatasetVersionId>().unwrap().as_uuid();
    let job: Uuid = sqlx::query_scalar("SELECT job_id FROM dataset_versions WHERE id=$1")
        .bind(id)
        .fetch_one(e.core.db.pool())
        .await
        .unwrap();
    let summary =
        json!({"schema_id":"pref.unpaired.v1","passed":true,"rows":1,"splits":{"train":1},
        "shards":[{"path":"shards/0.parquet","split":"train","rows":1}],
        "browse":[{"path":"browse/0.jsonl","first":0,"rows":1}]})
        .to_string();
    let hashes = format!("{}\n", mrl_storage::sha256_hex(rows));
    e.finish_files(
        job,
        &[
            ("dataset.json", summary.as_bytes()),
            ("shards/0.parquet", rows),
            ("browse/0.jsonl", rows),
            ("record_hashes.txt", hashes.as_bytes()),
            ("content_hashes.txt", hashes.as_bytes()),
            ("validation_report.json", b"{}"),
            ("stats.json", b"{}"),
        ],
    )
    .await;
    tokio::time::timeout(Duration::from_secs(30), async {
        loop {
            let (state, artifact): (String, Option<Uuid>) =
                sqlx::query_as("SELECT state, artifact_id FROM dataset_versions WHERE id=$1")
                    .bind(id)
                    .fetch_one(e.core.db.pool())
                    .await
                    .unwrap();
            if state != "VALIDATING" {
                assert_eq!(state, "READY");
                break artifact.unwrap();
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .unwrap()
}

#[tokio::test]
#[ignore = "needs PostgreSQL (DATABASE_URL)"]
async fn p39_feedback_export_previews_follow_clearance_through_transforms() {
    let e = Env::start().await;
    let reader = e
        .person_in("reader", e.org, Role::Researcher, Scope::Project(e.prj))
        .await;
    let ft = e.task(json!({"name":"private","kind":"thumbs",
        "items":[{"prompt":"restricted-canary","response_a":"x","origin":{"sensitivity":"restricted-pii"}}]})).await;
    e.enroll(&ft, &e.owner, true).await;
    e.enroll(&ft, &reader, false).await;
    let fi = &e.label_all(&ft, &e.owner, |_| json!({"thumb":"up"})).await[0];
    let item = format!("/api/v1/feedback/items/{fi}");
    assert_eq!(e.call(Method::GET, &item, &reader, None).await.0, 404);
    let ds = e.dataset("destination").await;
    let (s, result) = e
        .call(
            Method::POST,
            &format!("/api/v1/feedback/tasks/{ft}:export"),
            &e.owner,
            Some(json!({"dataset_id":ds})),
        )
        .await;
    assert_eq!(s, 202, "{result}");
    let root = result["dataset_version_id"].as_str().unwrap();
    let (rows, _) = e.version_file(root).await;
    let artifact = publish_rows(&e, root, &rows).await;
    let (_, dataset) = e
        .call(
            Method::GET,
            &format!("/api/v1/datasets/{ds}"),
            &reader,
            None,
        )
        .await;
    assert_eq!(dataset["policy"]["sample_logging"], false);
    let spec = json!({"schema_version":"transform/v1","name":"copy","to":"pref.unpaired.v1","steps":[{"op":"dedupe"}]});
    let (s, derived) = e
        .call(
            Method::POST,
            &format!("/api/v1/datasets/{ds}/versions"),
            &e.owner,
            Some(json!({"source":"transform","parent_version_id":root,"transform_spec":spec})),
        )
        .await;
    assert_eq!(s, 202, "{derived}");
    let child = derived["id"].as_str().unwrap();
    publish_rows(&e, child, &rows).await;
    let public_task = e
        .task(json!({"name":"public","kind":"thumbs","items":[{"prompt":"safe","response_a":"y"}]}))
        .await;
    e.label_all(&public_task, &e.owner, |_| json!({"thumb":"up"}))
        .await;
    let (_, normal) = e
        .call(
            Method::POST,
            &format!("/api/v1/feedback/tasks/{public_task}:export"),
            &e.owner,
            Some(json!({"dataset_id":ds})),
        )
        .await;
    let public = normal["dataset_version_id"].as_str().unwrap();
    publish_rows(&e, public, &e.version_file(public).await.0).await;
    let base = "/api/v1/dataset-versions";
    let (s, data) = e
        .call(
            Method::GET,
            &format!("{base}/{public}/records"),
            &reader,
            None,
        )
        .await;
    assert_eq!(s, 200, "{data}");
    assert!(data.to_string().contains("safe"));
    for (method, path, body) in [
        (Method::GET, format!("{base}/{child}/stats"), None),
        (Method::GET, format!("{base}/{child}/validation"), None),
        (
            Method::POST,
            format!("{base}/{child}:transform-preview"),
            Some(json!({"transform_spec":spec})),
        ),
        (
            Method::POST,
            format!("{base}/{child}:tokenize-preview"),
            Some(json!({})),
        ),
        (
            Method::POST,
            format!("/api/v1/datasets/{ds}/versions"),
            Some(json!({"source":"transform","parent_version_id":root,"transform_spec":spec})),
        ),
    ] {
        let (status, problem) = e.call(method, &path, &reader, body).await;
        assert_eq!(status, 404, "{path}: {problem}");
    }
    let (s, job) = e
        .call(
            Method::POST,
            &format!("{base}/{child}:transform-preview"),
            &e.owner,
            Some(json!({"transform_spec":spec})),
        )
        .await;
    assert_eq!(s, 202, "{job}");
    let job = job["job_id"].as_str().unwrap();
    sqlx::query("UPDATE dataset_work SET result=$2 WHERE job_id=$1")
        .bind(job.parse::<mrl_domain::ids::JobId>().unwrap().as_uuid())
        .bind(json!({"rows":[{"prompt":"restricted-canary"}]}))
        .execute(e.core.db.pool())
        .await
        .unwrap();
    let work = format!("{base}/{child}/work/{job}");
    for version in [root, child] {
        for (method, path, body) in [
            (Method::GET, format!("{base}/{version}/records"), None),
            (
                Method::POST,
                format!("{base}/{version}:diff"),
                Some(json!({"against":public})),
            ),
            (
                Method::POST,
                format!("{base}/{public}:diff"),
                Some(json!({"against":version})),
            ),
        ] {
            let (s, hidden) = e.call(method.clone(), &path, &reader, body.clone()).await;
            assert_eq!(s, 404, "{path}: {hidden}");
            assert!(!hidden.to_string().contains("restricted-canary"));
            let (s, visible) = e.call(method, &path, &e.owner, body).await;
            assert_eq!(s, 200, "{path}: {visible}");
            assert!(
                visible.to_string().contains("restricted-canary"),
                "{visible}"
            );
        }
    }
    let download = format!(
        "/api/v1/artifacts/{}:download",
        mrl_domain::ids::ArtifactId::from_uuid(artifact)
    );
    for who in [&reader, &e.owner] {
        let (s, error) = e
            .call(
                Method::POST,
                &download,
                who,
                Some(json!({"path":"browse/0.jsonl"})),
            )
            .await;
        assert_eq!(s, 403, "{error}");
    }
    // The graph itself requires an org-wide reader. Its edges reveal no prompt text.
    let viewer = e.person("viewer", e.org, Role::Viewer).await;
    let graph = e.lineage(root, &viewer).await;
    assert!(graph.to_string().contains(&ft));
    assert!(!graph.to_string().contains("restricted-canary"));
    for (cleared, expected) in [(false, 404), (true, 200), (false, 404)] {
        e.enroll(&ft, &reader, cleared).await;
        for path in [&work, &item, &format!("{base}/{child}/records")] {
            let (s, data) = e.call(Method::GET, path, &reader, None).await;
            assert_eq!(s, expected, "{path}: {data}");
            assert_eq!(data.to_string().contains("restricted-canary"), cleared);
        }
    }
    e.enroll(&ft, &reader, true).await;
    let versions = format!("/api/v1/datasets/{ds}/versions");
    let request = json!({"source":"transform","parent_version_id":root,"transform_spec":spec});
    let queued = e
        .keyed(&versions, &reader, Some(request.clone()), 202)
        .await;
    let invalid = queued["id"].as_str().unwrap();
    let diagnostic = json!({"code":"MRL-DATA-001","message":"restricted fixture diagnostic"});
    sqlx::query("UPDATE dataset_versions SET state='INVALID', state_reason=$2 WHERE id=$1")
        .bind(invalid.parse::<DatasetVersionId>().unwrap().as_uuid())
        .bind(&diagnostic)
        .execute(e.core.db.pool())
        .await
        .unwrap();
    let detail = format!("{base}/{invalid}");
    let report = format!("{detail}/validation");
    let (s, visible) = e.call(Method::GET, &report, &reader, None).await;
    assert_eq!(s, 200, "{visible}");
    assert_eq!(visible["state_reason"], diagnostic);

    e.enroll(&ft, &reader, false).await;
    let (s, metadata) = e.call(Method::GET, &detail, &reader, None).await;
    assert_eq!(s, 200, "{metadata}");
    let (s, page) = e.call(Method::GET, &versions, &reader, None).await;
    assert_eq!(s, 200, "{page}");
    let listed = page["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["id"] == invalid)
        .unwrap();
    let replayed = e.keyed(&versions, &reader, Some(request), 202).await;
    for response in [&metadata, listed, &replayed] {
        assert_eq!(response["id"], invalid);
        assert_eq!(response["state"], "INVALID");
        assert_eq!(
            response["state_reason"]["message"],
            "Open the validation report to see the reason."
        );
    }
    assert_eq!(e.call(Method::GET, &report, &reader, None).await.0, 404);

    e.enroll(&ft, &reader, true).await;
    let actor = e.user_id(&reader).await.parse::<UserId>().unwrap();
    sqlx::query("UPDATE role_bindings SET role='annotator' WHERE principal_id=$1")
        .bind(actor.as_uuid())
        .execute(e.core.db.pool())
        .await
        .unwrap();
    let (s, data) = e
        .call(
            Method::GET,
            &format!("{base}/{child}/records"),
            &reader,
            None,
        )
        .await;
    assert!(matches!(s, 403 | 404), "{data}");
}

#[tokio::test]
#[ignore = "needs PostgreSQL (DATABASE_URL)"]
async fn p39_feedback_legacy_receipts_still_match_the_original_body() {
    let e = Env::start().await;
    let task = e
        .task(json!({"name":"original","kind":"thumbs",
        "items":[{"prompt":"q","response_a":"a"}]}))
        .await;
    let (_, item) = e
        .call(
            Method::POST,
            &format!("/api/v1/feedback/tasks/{task}/next-item"),
            &e.owner,
            None,
        )
        .await;
    let path = format!(
        "/api/v1/feedback/items/{}/records",
        item["id"].as_str().unwrap()
    );
    // The exact pre-lease serialization, including defaults, is part of both receipt formats.
    let hash = mrl_storage::sha256_hex(br#"{"value":{"thumb":"up"},"skip_reason":null,"time_ms":null,"supersedes_id":null,"client_key":"old"}"#);
    let id = Uuid::now_v7();
    sqlx::query(
        "INSERT INTO feedback_records(id,org_id,task_id,item_id,annotator,annotator_kind,source,
            value,guideline_version,idempotency_key,request_sha256)
         SELECT $1,org_id,task_id,item_id,annotator,'human','human_pref',$2,guideline_version,'old',$3
         FROM feedback_assignments"
    ).bind(id).bind(json!({"thumb":"up"})).bind(&hash).execute(e.core.db.pool()).await.unwrap();
    sqlx::query(
        "INSERT INTO feedback_receipts(task_id,actor,action,target,request_key,request_hash,result)
         SELECT task_id,annotator,'record',item_id,'same',request_sha256,$1 FROM feedback_records",
    )
    .bind(json!([true, id.into_bytes()]))
    .execute(e.core.db.pool())
    .await
    .unwrap();
    e.core
        .db
        .seed("UPDATE feedback_assignments SET done_at=now(),expires_at=now()")
        .await;
    let body = json!({"client_key":"old","value":{"thumb":"up"}});
    let original = e.keyed(&path, &e.owner, Some(body.clone()), 201).await;
    assert_eq!(
        e.call(Method::POST, &path, &e.owner, Some(body)).await,
        (200, original)
    );
    assert_eq!(e.core.db.count("feedback_records").await, 1);
}
