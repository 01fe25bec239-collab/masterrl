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
            Some(json!({"value":{"thumb":"up"}}))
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
    let vote = json!({"value":{"thumb":"up"}});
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
    let vote = json!({"value":{"thumb":"up"}});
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
            Some(json!({"supersedes_id":first["id"],"skip_reason":"not sure"})),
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
            Some(json!({"supersedes_id":skip["id"],"value":{"thumb":"up"}}))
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
            Some(json!({"skip_reason":"unclear"}))
        )
        .await
        .0,
        201
    );
    let (_, last) = e.call(Method::POST, &next, &e.owner, None).await;
    assert_eq!(last["id"], item["id"]);
    assert_eq!(
        e.call(Method::POST, &rec, &e.owner, Some(vote)).await.0,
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
                Some(json!({"value":{"thumb":"up"}})),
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
