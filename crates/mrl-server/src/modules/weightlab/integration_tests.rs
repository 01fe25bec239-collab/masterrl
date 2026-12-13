//! A real core, disposable PostgreSQL database and independent HTTP client.
use crate::{
    pg::TestDb,
    supabase::{
        core::{Auth, CoreServer},
        MockSupabase, MockUser,
    },
};
use axum::http::Method;
use mrl_domain::{
    ids::{ModelVersionId, NodeId, OrgId, ProjectId, UserId},
    rbac::Role,
};
use mrl_server::{
    modules::tenancy::{self, Scope},
    Mode,
};
use serde_json::{json, Value};
use uuid::Uuid;

async fn user(core: &CoreServer, sb: &MockSupabase, org: OrgId, role: Role, name: &str) -> Auth {
    let profile = MockUser::new(&format!("{name}@example.org"), name);
    let jwt = Auth::Bearer(sb.access_token(&profile, 600));
    assert_eq!(
        core.call(Method::GET, "/api/v1/auth/me", &jwt, None)
            .await
            .status,
        200
    );
    let id = sqlx::query_scalar("SELECT id FROM users WHERE supabase_user_id=$1")
        .bind(profile.id)
        .fetch_one(core.db.pool())
        .await
        .unwrap();
    let mut tx = core.db.db().begin().await.unwrap();
    tenancy::bind_role(&mut tx, org, UserId::from_uuid(id), role, Scope::Org)
        .await
        .unwrap();
    tx.commit().await.unwrap();
    jwt
}

fn uid() -> String {
    Uuid::now_v7().to_string()
}
async fn setup(
    core: &CoreServer,
    org: OrgId,
    project: ProjectId,
) -> (ModelVersionId, ModelVersionId) {
    let (a, b) = (ModelVersionId::new(), ModelVersionId::new());
    core.db.seed(&format!("INSERT INTO organizations(id,slug,name,kind) VALUES ('{o}','experiment','Example','team');
    INSERT INTO workspaces(id,org_id,slug,name) VALUES ('{ws}','{o}','example','Example');
    INSERT INTO projects(id,org_id,workspace_id,slug,name) VALUES ('{p}','{o}','{ws}','lab','Lab'),('{s}','{o}','{ws}','other','Other');
    INSERT INTO models(id,org_id,project_id,name,created_by) VALUES ('{m}','{o}','{p}','Tiny','test');
    INSERT INTO model_versions(id,org_id,project_id,model_id,seq,source_kind,source_ref,state,kind,architecture,tokenizer_sha256,weights_sha256,created_by)
    SELECT id,'{o}','{p}','{m}',seq,'upload','{{}}','READY','full_weights','tiny',decode(repeat('ab',32),'hex'),decode(repeat('cd',32),'hex'),'test'
    FROM (VALUES ('{a}'::uuid,1),('{b}'::uuid,2)) AS f(id,seq);",o=org.as_uuid(),ws=uid(),p=project.as_uuid(),s=uid(),m=uid(),a=a.as_uuid(),b=b.as_uuid())).await;
    (a, b)
}

fn plan() -> Value {
    json!({"goal":"Improve accuracy","variables":{"ratio":[0.0,1.0]},"success":"accuracy","guards":["safety"],
        "mode":"ask_every_time","max_runs":1,"max_gpu_hours":0,"wall_seconds":600,"machines":[NodeId::new()],"providers":[],"max_spend":0})
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn restart_and_pat_approval() {
    let sb = MockSupabase::start().await;
    let core = CoreServer::start(Mode::Team, &sb, TestDb::new().await, Default::default()).await;
    let (org, foreign, project) = (OrgId::new(), OrgId::new(), ProjectId::new());
    let (a, b) = setup(&core, org, project).await;
    core.db
        .seed(&format!(
            "INSERT INTO organizations(id,slug,name,kind) VALUES ('{}','away','Other','team')",
            foreign.as_uuid()
        ))
        .await;
    let owner = user(&core, &sb, org, Role::Owner, "owner").await;
    let viewer = user(&core, &sb, org, Role::Viewer, "viewer").await;
    let stranger = user(&core, &sb, foreign, Role::Owner, "outside").await;
    let root = format!("/api/v1/projects/{project}");
    let path = format!("{root}/experimenter");
    let session = uid();
    let open = json!({"action":"open","session":session,"plan":plan()});
    for (auth, status) in [(&viewer, 403), (&stranger, 404), (&owner, 200)] {
        let r = core
            .call(Method::POST, &path, auth, Some(open.clone()))
            .await;
        assert_eq!(r.status, status, "{}", r.text());
    }
    let issued = core
        .call(
            Method::POST,
            "/api/v1/auth/tokens",
            &owner,
            Some(json!({"name":"Lab","scopes":["*"],"project_id":project})),
        )
        .await;
    assert_eq!(issued.status, 201, "{}", issued.text());
    let token = issued.json()["token"].as_str().unwrap().to_owned();
    let url = format!("http://{}{root}/mcp/{session}", core.server.api());
    if let Some(python) = std::env::var_os("MRL_MCP_PYTHON") {
        let mut command = std::process::Command::new(python);
        command
            .arg(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../tests/e2e/weightlab/mcp_client.py"
            ))
            .env("MRL_TEST_PAT", &token)
            .env("MRL_TEST_MCP_URL", &url);
        let status = tokio::task::spawn_blocking(move || command.status())
            .await
            .unwrap()
            .unwrap();
        assert!(status.success());
    }
    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let post = |v: Value| client.post(&url).bearer_auth(&token).json(&v).send();
    let list = post(json!({"id":1,"jsonrpc":"2.0","method":"tools/list"}))
        .await
        .unwrap()
        .json::<Value>()
        .await
        .unwrap();
    assert_eq!(list["result"]["tools"].as_array().unwrap().len(), 14);
    let op = json!({"model_version_id":a,"control":{"other":b,"ratio":0.5,"method":"linear"}});
    let rpc = json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"apply_weight_control","arguments":op}});
    for _ in 0..2 {
        let r = post(rpc.clone())
            .await
            .unwrap()
            .json::<Value>()
            .await
            .unwrap();
        assert_eq!(r["result"]["structuredContent"]["state"], "pending", "{r}");
    }
    assert_eq!(core.db.count("weight_controls").await, 0);
    let cfg = core.config.clone();
    let core = core.restart(cfg).await;
    let r = core.call(Method::GET, &path, &owner, None).await.json();
    assert_eq!(r["sessions"][0]["runs"], 1, "{r}");
    let id = r["sessions"][0]["journal"][0]["id"].clone();
    let approve = json!({"action":"approve","session":session,"id":id});
    let pat = Auth::Bearer(token);
    assert_eq!(
        core.call(Method::POST, &path, &pat, Some(approve.clone()))
            .await
            .status,
        403
    );
    let sibling = ProjectId::from_uuid(
        sqlx::query_scalar("SELECT id FROM projects WHERE slug='other' AND org_id=$1")
            .bind(org.as_uuid())
            .fetch_one(core.db.pool())
            .await
            .unwrap(),
    );
    assert_eq!(
        core.call(
            Method::POST,
            &format!("/api/v1/projects/{sibling}/experimenter"),
            &owner,
            Some(approve.clone())
        )
        .await
        .status,
        404
    );
    for status in [200, 409] {
        let r = core
            .call(Method::POST, &path, &owner, Some(approve.clone()))
            .await;
        assert_eq!(r.status, status, "{}", r.text());
    }
    assert_eq!(core.db.count("weight_controls").await, 1);
    let endpoint = format!("{root}/mcp/{session}");
    let replay = core
        .call(Method::POST, &endpoint, &pat, Some(rpc))
        .await
        .json();
    let other = json!({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"apply_weight_control","arguments":op}});
    let pending = core
        .call(Method::POST, &endpoint, &pat, Some(other.clone()))
        .await
        .json();
    let decision = json!({"action":"decline","session":session,"id":pending["result"]["structuredContent"]["id"]});
    assert_eq!(
        core.call(Method::POST, &path, &owner, Some(decision))
            .await
            .status,
        200
    );
    let declined = core
        .call(Method::POST, &endpoint, &pat, Some(other))
        .await
        .json();
    assert!(
        replay["result"]["structuredContent"]["model_version_id"].is_string()
            && declined["result"]["structuredContent"]["state"] == "declined",
        "{replay} {declined}"
    );
    let retry = json!({"session":session,"id":uid(),"name":"apply_weight_control","arguments":op});
    let r = core
        .call(Method::POST, &format!("{root}/tools"), &owner, Some(retry))
        .await;
    assert_eq!(r.json()["state"], "pending", "{}", r.text());
    assert_eq!(
        core.call(
            Method::POST,
            &path,
            &owner,
            Some(json!({"action":"approve","session":session,"id":r.json()["id"]}))
        )
        .await
        .status,
        422
    );
    for _ in 0..2 {
        let r = core
            .call(
                Method::POST,
                &format!("{root}/weight-lab"),
                &owner,
                Some(json!({"model_version_id":a,"id":uid()})),
            )
            .await;
        assert_eq!(r.status, 200, "{}", r.text());
    }
    let second = uid();
    let mut auto = plan();
    auto["mode"] = json!("full_permission");
    let opened = core
        .call(
            Method::POST,
            &path,
            &owner,
            Some(json!({"session":second,"action":"open","plan":auto})),
        )
        .await;
    assert_eq!(opened.status, 200);
    let suite = mrl_server::modules::evals::ids::text(
        mrl_server::modules::evals::ids::SUITE_VERSION,
        Uuid::now_v7(),
    );
    let invalid = json!({"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"start_eval","arguments":{"model_version_id":a,"benchmark":suite}}});
    for _ in 0..2 {
        let response = core
            .call(
                Method::POST,
                &format!("{root}/mcp/{second}"),
                &pat,
                Some(invalid.clone()),
            )
            .await;
        assert_eq!(
            response.json()["result"]["isError"],
            true,
            "{}",
            response.text()
        );
        assert!(
            response.text().contains("MRL-RES-001"),
            "{}",
            response.text()
        );
    }
    // A PAT requests training, but the human who approves it submits the run.
    let train_session = uid();
    let train_plan = plan();
    let node = train_plan["machines"][0]
        .as_str()
        .unwrap()
        .parse::<NodeId>()
        .unwrap();
    let open = core
        .call(
            Method::POST,
            &path,
            &owner,
            Some(json!({"action":"open","session":train_session,"plan":train_plan})),
        )
        .await;
    assert_eq!(open.status, 200, "{}", open.text());
    let train_id = uid();
    let req = json!({"session":train_session,"id":train_id,"name":"start_run","arguments":{"config":{
        "name":"Trial","algorithm_id":"sft","base_model_version_id":a,"max_runtime_seconds":60,
        "resources":{"roles":[{"role":"trainer","replicas":1,"gpu_count":0,"cpu_millis":1000,"mem_bytes":1073741824,"node_ids":[node]}]}}}});
    let pending = core
        .call(Method::POST, &format!("{root}/tools"), &pat, Some(req))
        .await;
    assert_eq!(pending.json()["state"], "pending", "{}", pending.text());
    let ok = core
        .call(
            Method::POST,
            &path,
            &owner,
            Some(json!({"action":"approve","id":train_id,"session":train_session})),
        )
        .await;
    assert_eq!(ok.status, 200, "{}", ok.text());
    let job: Uuid = sqlx::query_scalar(
        "SELECT b.id FROM jobs b JOIN runs r ON r.id=b.run_id
        JOIN experiment_journal j ON r.submit_key='experiment-'||j.ticket::text
        WHERE j.actor<>j.decided_by AND r.created_by=j.decided_by AND b.kind='TRAIN'",
    )
    .fetch_one(core.db.pool())
    .await
    .unwrap();
    assert!((1..=60).contains(&launch_seconds(&core, job, node).await.unwrap()));
    assert_eq!(core.db.count("weight_inspections").await, 1);
    core.stop().await;
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn local_mock_proposes_a_bounded_control() {
    let sb = MockSupabase::start().await;
    let core = CoreServer::start(Mode::Solo, &sb, TestDb::new().await, Default::default()).await;
    let (org, project) = (OrgId::new(), ProjectId::new());
    let (a, b) = setup(&core, org, project).await;
    let provider = Uuid::now_v7();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let seen = calls.clone();
    let mock = tokio::spawn(async move {
        let app = axum::Router::new().fallback(move || {
            let seen = seen.clone();
            async move {
                seen.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                axum::Json(json!({"choices":[{"message":{"content":"{\"ratio\":0.35}"}}]}))
            }
        });
        axum::serve(listener, app).await.unwrap();
    });
    core.db.seed(&format!("INSERT INTO ai_providers(id,org_id,project_id,name,kind,server,base_url,model,open_weight,limits,created_by)
        VALUES ('{provider}','{}','{}','mock','local','ollama','http://{addr}/v1','tiny',true,'{}','local-owner')",
        org.as_uuid(),project.as_uuid(),json!(mrl_server::modules::providers::spec::Limits::default()))).await;
    let mut plan = plan();
    plan["providers"] = json!([mrl_server::modules::providers::provider_id_text(provider)]);
    plan["template"] = json!({"model_version_id":a,"control":{"method":"linear","other":b}});
    plan["mode"] = json!("auto_review");
    let path = format!("/api/v1/projects/{project}/experimenter");
    let session = uid();
    for body in [
        json!({"session":session,"action":"open","plan":plan}),
        json!({"session":session,"action":"step","id":uid()}),
    ] {
        let r = core
            .call(Method::POST, &path, &Auth::Launch, Some(body))
            .await;
        assert_eq!(r.status, 200, "{}", r.text());
    }
    let request: Value = sqlx::query_scalar("SELECT request FROM weight_controls")
        .fetch_one(core.db.pool())
        .await
        .unwrap();
    assert_eq!(request["control"]["ratio"], 0.35);
    let limits = mrl_server::modules::providers::spec::Limits {
        price_in_per_mtok: Some(1.),
        price_out_per_mtok: None,
        ..Default::default()
    };
    sqlx::query("UPDATE ai_providers SET limits=$1")
        .bind(json!(limits))
        .execute(core.db.pool())
        .await
        .unwrap();
    let paid = uid();
    let root = format!("/api/v1/projects/{project}");
    open_session(&core, &root, &paid, plan.clone()).await;
    let partial = core
        .call(
            Method::POST,
            &path,
            &Auth::Launch,
            Some(json!({"action":"step","id":uid(),"session":paid})),
        )
        .await;
    let limits = mrl_server::modules::providers::spec::Limits {
        max_concurrency: 1,
        ..Default::default()
    };
    sqlx::query("UPDATE ai_providers SET limits=$1")
        .bind(json!(limits))
        .execute(core.db.pool())
        .await
        .unwrap();
    let gate = mrl_server::modules::providers::limits::Gate::of(provider, &limits, 999);
    let hold = gate
        .acquire(std::time::Duration::from_secs(1))
        .await
        .unwrap();
    let delayed = uid();
    open_session(&core, &root, &delayed, plan).await;
    let step = core.call(
        Method::POST,
        &path,
        &Auth::Launch,
        Some(json!({"action":"step","id":uid(),"session":delayed})),
    );
    let stop = async {
        for _ in 0..80 {
            if core
                .db
                .count(&format!(
                    "experiment_journal WHERE session_id='{delayed}' AND tool='suggest'"
                ))
                .await
                == 1
            {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        core.call(
            Method::POST,
            &path,
            &Auth::Launch,
            Some(json!({"action":"stop","session":delayed})),
        )
        .await;
        drop(hold);
    };
    tokio::join!(step, stop);
    assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), 1);
    assert_eq!(
        (
            partial.status,
            core.db
                .count("experiment_journal WHERE tool='suggest' AND state='done'")
                .await
        ),
        (422, 1)
    );
    mock.abort();
    core.stop().await;
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn compare_session_evaluations_and_escalate_promotion() {
    use mrl_domain::ids::DatasetVersionId;
    let sb = MockSupabase::start().await;
    let core = CoreServer::start(Mode::Solo, &sb, TestDb::new().await, Default::default()).await;
    let (org, project) = (OrgId::new(), ProjectId::new());
    let (base, candidate) = setup(&core, org, project).await;
    let root = format!("/api/v1/projects/{project}");
    let data = DatasetVersionId::new();
    core.db.seed(&format!("INSERT INTO datasets(id,org_id,project_id,name,eval_set,created_by) VALUES ('{d}','{o}','{p}','Test',true,'test');
        INSERT INTO dataset_versions(id,org_id,dataset_id,seq,schema_id,state,source_kind,content_sha256,ready_at,row_count,created_by)
        VALUES ('{dv}','{o}','{d}',1,'eval.v1','READY','upload',decode(repeat('11',32),'hex'),now(),5,'test');",
        d=uid(),dv=data.as_uuid(),o=org.as_uuid(),p=project.as_uuid())).await;
    let spec = json!({"tasks":[{"id":"test","provider":"custom","dataset_version_id":data,
        "metrics":[{"name":"exact_match"},{"name":"loss"}],"primary_metric":"exact_match"}],"min_paired":3});
    let suite = core
        .call(
            Method::POST,
            &format!("{root}/eval-suites"),
            &Auth::Launch,
            Some(json!({"name":"holdout","spec":spec,"sealed":false})),
        )
        .await;
    assert_eq!(suite.status, 201, "{}", suite.text());
    let benchmark = suite.json()["versions"][0]["id"].clone();
    let session = uid();
    let mut plan = plan();
    plan["benchmark"] = benchmark.clone();
    plan["success"] = json!("exact_match");
    plan["guards"] = json!(["loss"]);
    plan["max_runs"] = json!(4);
    let allowed = plan["machines"][0]
        .as_str()
        .unwrap()
        .parse::<NodeId>()
        .unwrap();
    core.db.seed(&format!(r#"INSERT INTO compute_pools(id,org_id,name) VALUES ('{pool}','{org}','Lab');
        INSERT INTO compute_nodes(id,pool_id,hostname,lifecycle,status,inventory)
        SELECT id,'{pool}',label,'STATIC','ONLINE','{{"ram_bytes":17179869184,"platform":"PLATFORM_LINUX","arch":"x86_64"}}'
        FROM (VALUES ('{a}'::uuid,'allowed'),('{b}'::uuid,'other')) AS nodes(id,label)"#,pool=uid(),org=org.as_uuid(),a=allowed.as_uuid(),b=uid())).await;
    plan["mode"] = json!("ask_every_time");
    let path = format!("{root}/experimenter");
    let r = core
        .call(
            Method::POST,
            &path,
            &Auth::Launch,
            Some(json!({"action":"open","session":session,"plan":plan})),
        )
        .await;
    assert_eq!(r.status, 200, "{}", r.text());
    let late = ModelVersionId::new();
    core.db.seed(&format!("INSERT INTO model_versions(id,org_id,project_id,model_id,seq,source_kind,source_ref,state,kind,architecture,tokenizer_sha256,weights_sha256,created_by)
        SELECT '{}',org_id,project_id,model_id,3,source_kind,source_ref,state,kind,architecture,tokenizer_sha256,weights_sha256,created_by FROM model_versions LIMIT 1",late.as_uuid())).await;
    let mut approvals = vec![];
    for model in [late, base, candidate, base] {
        let id = uid();
        let req = json!({"session":session,"id":id,"name":"start_eval","arguments":{"benchmark":benchmark,"model_version_id":model}});
        let r = core
            .call(
                Method::POST,
                &format!("{root}/tools"),
                &Auth::Launch,
                Some(req),
            )
            .await;
        assert_eq!(r.json()["state"], "pending", "{}", r.text());
        approvals.push(json!({"action":"approve","session":session,"id":id}));
    }
    for approval in &approvals[1..] {
        let r = core
            .call(Method::POST, &path, &Auth::Launch, Some(approval.clone()))
            .await;
        assert!(r.json()["run_id"].is_string(), "{}", r.text());
    }
    // Feed paired scores to the same store the P32 verifier populates.
    core.db.seed(&format!("UPDATE evaluations SET state='READY',results_checkpoint_id='{}';
        INSERT INTO evaluation_samples(evaluation_id,org_id,task,sample_id,position,input,prediction,scores)
        SELECT e.id,e.org_id,'test',i::text,i,'test','answer',jsonb_build_object('exact_match',(e.model_version_id='{}')::int,'loss',1)
        FROM evaluations e CROSS JOIN generate_series(1,5) i;",uid(),candidate.as_uuid())).await;
    let placement: Vec<Value> =
        sqlx::query_scalar("SELECT resource_request FROM jobs WHERE kind='EVAL'")
            .fetch_all(core.db.pool())
            .await
            .unwrap();
    let pinned = placement.len() == 3
        && placement
            .iter()
            .all(|r| r["roles"][0]["node_ids"] == plan["machines"]);
    let training = mrl_domain::ids::RunId::new();
    let settings = json!({"config":{"config":{"engine":{"learning_rate":0.001}}}});
    core.db.seed(&format!("INSERT INTO runs(id,org_id,project_id,experiment_id,name,kind,algorithm_id,base_model_version_id,submit_key,submit_fingerprint,created_by,status_summary)
        SELECT '{run}',org_id,project_id,experiment_id,'trial','TRAIN','sft','{base}','trial','','local-owner','COMPLETED' FROM runs LIMIT 1;
        INSERT INTO run_configs(run_id,org_id,submitted,resolved,resolved_sha256,dataset_version_ids,seeds)
        SELECT id,org_id,'{submitted}','{{}}',decode(repeat('ab',32),'hex'),'{{}}','{{}}' FROM runs WHERE id='{run}';
        UPDATE model_versions SET source_kind='checkpoint',source_ref=jsonb_build_object('run_id','{training}') WHERE id='{candidate}';",
        submitted=settings["config"],run=training.as_uuid(),base=base.as_uuid(),candidate=candidate.as_uuid())).await;
    let report_id = uid();
    let report = core
        .call(
            Method::POST,
            &path,
            &Auth::Launch,
            Some(json!({"action":"report","session":session,"id":report_id})),
        )
        .await;
    assert_eq!(report.json()["best"], json!(candidate), "{}", report.text());
    assert_eq!(report.json()["evidence"][0]["comparison"][0]["n_paired"], 5);
    let lineage = report.json()["settings"] == settings;
    // Approving the earliest proposal last must never change the baseline.
    let late_run = core
        .call(
            Method::POST,
            &path,
            &Auth::Launch,
            Some(approvals[0].clone()),
        )
        .await;
    assert!(late_run.json()["run_id"].is_string(), "{}", late_run.text());
    for ready in [false, true] {
        if ready {
            core.db.seed(&format!("UPDATE evaluations SET state='READY',results_checkpoint_id='{}' WHERE model_version_id='{}';
                INSERT INTO evaluation_samples(evaluation_id,org_id,task,sample_id,position,input,prediction,scores)
                SELECT e.id,e.org_id,'test',i::text,i,'test','answer',jsonb_build_object('exact_match',0,'loss',1)
                FROM evaluations e CROSS JOIN generate_series(1,5) i WHERE e.model_version_id='{}';",uid(),late.as_uuid(),late.as_uuid())).await;
        }
        let check = core
            .call(
                Method::POST,
                &path,
                &Auth::Launch,
                Some(json!({"action":"report","session":session,"id":uid()})),
            )
            .await;
        assert_eq!(
            check.json()["baseline_evaluation"],
            report.json()["baseline_evaluation"],
            "{}",
            check.text()
        );
    }
    let failed = report.json()["baseline_evaluation"]
        .as_str()
        .unwrap()
        .parse::<mrl_domain::ids::EvaluationId>()
        .unwrap()
        .as_uuid();
    sqlx::query("UPDATE evaluations SET state='FAILED' WHERE id=$1")
        .bind(failed)
        .execute(core.db.pool())
        .await
        .unwrap();
    let retry = core
        .call(
            Method::POST,
            &path,
            &Auth::Launch,
            Some(json!({"action":"report","session":session,"id":uid()})),
        )
        .await;
    let recovered = retry.json()["best"] == json!(candidate)
        && retry.json()["baseline_evaluation"]
            .as_str()
            .is_some_and(|s| s != mrl_domain::ids::EvaluationId::from_uuid(failed).to_string());
    sqlx::query("UPDATE evaluations SET state='READY' WHERE id=$1")
        .bind(failed)
        .execute(core.db.pool())
        .await
        .unwrap();
    core.db
        .seed(&format!(
            "UPDATE evaluation_samples SET scores=scores||'{{\"loss\":2}}'::jsonb
      WHERE evaluation_id IN (SELECT id FROM evaluations WHERE model_version_id='{}');",
            candidate.as_uuid()
        ))
        .await;
    let r = core
        .call(
            Method::POST,
            &path,
            &Auth::Launch,
            Some(json!({"action":"report","session":session,"id":uid()})),
        )
        .await;
    assert_eq!(r.status, 200, "{}", r.text());
    assert!(r.json()["best"].is_null(), "{}", r.text());
    let apply = core
        .call(
            Method::POST,
            &path,
            &Auth::Launch,
            Some(json!({"action":"apply","session":session,"id":report_id})),
        )
        .await;
    let saved = apply.json()["state"] == "pending";
    assert!(pinned && lineage && recovered && saved, "pinned {pinned} lineage {lineage} recovered {recovered} saved {saved} placement {placement:?} retry {} apply {}",retry.text(),apply.text());
    core.stop().await;
}

async fn solo() -> (CoreServer, String, String, ModelVersionId, ModelVersionId) {
    let sb = MockSupabase::start().await;
    let core = CoreServer::start(Mode::Solo, &sb, TestDb::new().await, Default::default()).await;
    let project = ProjectId::new();
    let (a, b) = setup(&core, OrgId::new(), project).await;
    let root = format!("/api/v1/projects/{project}");
    let session = uid();
    open_session(&core, &root, &session, plan()).await;
    (core, root, session, a, b)
}
async fn open_session(core: &CoreServer, root: &str, id: &str, plan: Value) {
    let r = core
        .call(
            Method::POST,
            &format!("{root}/experimenter"),
            &Auth::Launch,
            Some(json!({"action":"open","session":id,"plan":plan})),
        )
        .await;
    assert_eq!(r.status, 200, "{}", r.text());
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn scoped_tokens_and_idempotency_recheck_access() {
    let sb = MockSupabase::start().await;
    let core = CoreServer::start(Mode::Team, &sb, TestDb::new().await, Default::default()).await;
    let (org, project) = (OrgId::new(), ProjectId::new());
    let (model, _) = setup(&core, org, project).await;
    let owner = user(&core, &sb, org, Role::Owner, "owner").await;
    let root = format!("/api/v1/projects/{project}");
    let session = uid();
    let r = core
        .call(
            Method::POST,
            &format!("{root}/experimenter"),
            &owner,
            Some(json!({"action":"open","session":session,"plan":plan()})),
        )
        .await;
    assert_eq!(r.status, 200);
    let r = core
        .call(
            Method::POST,
            "/api/v1/auth/tokens",
            &owner,
            Some(json!({"name":"read","scopes":["runs:read"],"project_id":project})),
        )
        .await;
    assert_eq!(r.status, 201, "{}", r.text());
    let pat = Auth::Bearer(r.json()["token"].as_str().unwrap().to_owned());
    let tools = format!("{root}/tools");
    let mcp = format!("{root}/mcp/{session}");
    let names = json!({"name":"list_runs","arguments":{"project_id":project}});
    let experiment = format!("{root}/experimenter");
    let lab = format!("{root}/weight-lab");
    let queries = [
        (
            &experiment,
            json!({"action":"open","session":uid(),"plan":plan()}),
            uid(),
            &owner,
        ),
        (
            &lab,
            json!({"model_version_id":model,"id":uid()}),
            uid(),
            &owner,
        ),
        (
            &tools,
            json!({"name":"list_runs","arguments":names["arguments"],"id":uid(),"session":session}),
            uid(),
            &pat,
        ),
        (
            &mcp,
            json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":names}),
            uid(),
            &pat,
        ),
    ];
    for (p, b, k, auth) in &queries {
        let r = core
            .call_with(
                Method::POST,
                p,
                auth,
                Some(b.clone()),
                &[("idempotency-key", k)],
            )
            .await;
        assert_eq!(r.status, 200, "{}", r.text());
    }
    let args = json!({"run_id":mrl_domain::ids::RunId::new(),"names":["train/loss"]});
    let r = core
        .call(
            Method::POST,
            &tools,
            &pat,
            Some(json!({"session":session,"id":uid(),"name":"get_metrics","arguments":args})),
        )
        .await;
    let rpc=core.call(Method::POST,&mcp,&pat,Some(json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"get_metrics","arguments":args}}))).await;
    core.db.seed("DELETE FROM role_bindings").await;
    let mut statuses = vec![];
    for (p, b, k, auth) in queries {
        let retry = core
            .call_with(Method::POST, p, auth, Some(b), &[("idempotency-key", &k)])
            .await;
        statuses.push(retry.status);
    }
    assert_eq!(
        (r.status, statuses),
        (403, vec![404; 4]),
        "{} {}",
        r.text(),
        rpc.text()
    );
    assert!(rpc.text().contains("MRL-PERM-001"), "{}", rpc.text());
    core.stop().await;
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn failed_submission_keeps_original_problem_on_replay() {
    let (core, root, session, a, _) = solo().await;
    let id = uid();
    let foreign = mrl_server::modules::evals::ids::text(
        mrl_server::modules::evals::ids::SUITE_VERSION,
        Uuid::now_v7(),
    );
    let call = json!({"id":id,"session":session,"name":"start_eval","arguments":{"benchmark":foreign,"model_version_id":a}});
    let path = format!("{root}/tools");
    let r = core
        .call(Method::POST, &path, &Auth::Launch, Some(call.clone()))
        .await;
    assert_eq!(r.json()["state"], "pending");
    let fail = core
        .call(
            Method::POST,
            &format!("{root}/experimenter"),
            &Auth::Launch,
            Some(json!({"action":"approve","id":id,"session":session})),
        )
        .await;
    let replay = core
        .call(Method::POST, &path, &Auth::Launch, Some(call))
        .await;
    assert_eq!(
        (fail.status, replay.status),
        (404, 404),
        "{} {}",
        fail.text(),
        replay.text()
    );
    assert_eq!(fail.json()["code"], "MRL-RES-001");
    assert_eq!(fail.json()["code"], replay.json()["code"]);
    core.stop().await;
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn expired_inbox_closes_and_old_live_sessions_remain_visible() {
    let (core, root, session, a, b) = solo().await;
    let r=core.call(Method::POST,&format!("{root}/tools"),&Auth::Launch,Some(json!({"session":session,"id":uid(),"name":"apply_weight_control","arguments":{"model_version_id":a,"control":{"method":"linear","ratio":0.5,"other":b}}}))).await;
    assert_eq!(r.json()["state"], "pending");
    core.db.seed("INSERT INTO experiment_sessions(id,org_id,project_id,owner_id,plan,deadline) SELECT gen_random_uuid(),org_id,project_id,owner_id,plan,deadline FROM experiment_sessions CROSS JOIN generate_series(1,31)").await;
    let all = core
        .call(
            Method::GET,
            &format!("{root}/experimenter"),
            &Auth::Launch,
            None,
        )
        .await
        .json();
    let visible = all["sessions"]
        .as_array()
        .unwrap()
        .iter()
        .any(|s| s["id"] == session);
    core.db.seed(&format!("UPDATE experiment_sessions SET deadline=now()-interval '1 second' WHERE id='{session}'")).await;
    for _ in 0..40 {
        if core
            .db
            .count("experiment_journal WHERE state='pending'")
            .await
            == 0
        {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    }
    assert_eq!(
        (
            visible,
            core.db
                .count("experiment_journal WHERE state='pending'")
                .await,
            core.db
                .count("alerts WHERE code='experiment.approval' AND state='OPEN'")
                .await
        ),
        (true, 0, 0)
    );
    core.stop().await;
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn full_training_needs_a_winning_pilot() {
    let (core, root, _, a, _) = solo().await;
    let session = uid();
    let mut p = plan();
    let template = json!({"name":"Trial","algorithm_id":"sft","base_model_version_id":a,"config":{"engine":{"max_steps":100,"learning_rate":0.01}},"max_runtime_seconds":60,
        "resources":{"roles":[{"role":"trainer","replicas":1,"gpu_count":0,"cpu_millis":1000,"mem_bytes":1073741824,"node_ids":p["machines"]}]}});
    p["mode"] = json!("auto_review");
    p["max_runs"] = json!(6);
    p["template"] = template.clone();
    p["variables"] = json!({"learning_rate":[0.001,0.1]});
    open_session(&core, &root, &session, p).await;
    let run = |rate: f64, steps: i32| {
        let mut config = template.clone();
        config["config"]["engine"] = json!({"learning_rate":rate,"max_steps":steps});
        json!({"name":"start_run","session":session,"id":uid(),"arguments":{"config":config}})
    };
    let path = format!("{root}/tools");
    let early = core
        .call(Method::POST, &path, &Auth::Launch, Some(run(0.01, 100)))
        .await;
    for rate in [0.01, 0.02] {
        let r = core
            .call(Method::POST, &path, &Auth::Launch, Some(run(rate, 10)))
            .await;
        assert_eq!(r.status, 200, "{}", r.text());
    }
    mrl_server::modules::telemetry::rollup::ensure_partitions(
        core.db.db(),
        time::OffsetDateTime::now_utc(),
    )
    .await
    .unwrap();
    core.db.seed("UPDATE runs SET status_summary='COMPLETED';
        INSERT INTO metric_series(org_id,run_id,name,rank,freshness,declared)
        SELECT org_id,id,'train/loss',rank,'live',true FROM runs CROSS JOIN (VALUES (NULL::int),(0)) ranks(rank);
        INSERT INTO metric_points(series_id,attempt_id,attempt_no,batch_id,step,ts,value)
        SELECT s.id,gen_random_uuid(),attempt,delay,step,now()-delay*interval '1 second',
        CASE WHEN j.arguments#>>'{config,config,engine,learning_rate}'='0.01' THEN
            CASE WHEN rank IS NULL AND step=10 AND attempt=2 THEN 0.1 ELSE 0.9 END ELSE 0.5 END
        FROM metric_series s JOIN runs r ON r.id=s.run_id JOIN experiment_journal j ON r.submit_key='experiment-'||j.ticket::text
        CROSS JOIN (VALUES (2,10,4),(1,10,3),(2,2,2)) pts(attempt,step,delay)").await;
    let losing = core
        .call(Method::POST, &path, &Auth::Launch, Some(run(0.02, 100)))
        .await;
    let winning = core
        .call(Method::POST, &path, &Auth::Launch, Some(run(0.01, 100)))
        .await;
    let advance = core
        .call(
            Method::POST,
            &format!("{root}/experimenter"),
            &Auth::Launch,
            Some(json!({"action":"advance","session":session,"id":uid()})),
        )
        .await;
    let choice:Option<Value>=sqlx::query_scalar("SELECT arguments#>'{plan,settings,learning_rate}' FROM experiment_journal WHERE tool='propose_experiment'").fetch_optional(core.db.pool()).await.unwrap();
    assert_eq!(
        (
            early.json()["state"] == "pending",
            losing.json()["state"] == "pending",
            winning.json()["state"] != "pending" && winning.status == 200,
            choice
        ),
        (true, true, true, Some(json!(0.01))),
        "{}",
        advance.text()
    );
    core.stop().await;
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn blocked_promotion_is_bound_across_interrupted_completion() {
    let (core, root, session, a, _) = solo().await;
    let policy = json!({"gates":[{"suite_id":mrl_server::modules::evals::ids::text("evs",Uuid::now_v7()),"task":"test","min_value":1.0}]});
    sqlx::query("INSERT INTO promotion_policies(org_id,project_id,policy,updated_by) SELECT org_id,project_id,$1,'test' FROM experiment_sessions")
        .bind(policy).execute(core.db.pool()).await.unwrap();
    let id = uid();
    let body = json!({"name":"promote_model","arguments":{"model_version_id":a},"session":session,"id":id});
    core.call(
        Method::POST,
        &format!("{root}/tools"),
        &Auth::Launch,
        Some(body),
    )
    .await;
    let mut outcomes = vec![];
    for action in ["approve", "retry"] {
        if action == "retry" {
            core.db.seed("UPDATE experiment_journal SET state='reserved',result=NULL WHERE tool='promote_model'").await;
        }
        let r = core
            .call(
                Method::POST,
                &format!("{root}/experimenter"),
                &Auth::Launch,
                Some(json!({"action":action,"session":session,"id":id})),
            )
            .await;
        assert_eq!(r.json()["state"], "BLOCKED", "{}", r.text());
        outcomes.push(r.json()["id"].clone());
    }
    assert_eq!(outcomes[0], outcomes[1]);
    assert_eq!(core.db.count("promotions").await, 1);
    core.stop().await;
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn launch_refuses_work_that_will_outlast_the_session() {
    let (core, root, session, a, b) = solo().await;
    let id = uid();
    let req = json!({"id":id,"session":session,"name":"apply_weight_control","arguments":{"model_version_id":a,"control":{"method":"linear","ratio":0.5,"other":b}}});
    core.call(
        Method::POST,
        &format!("{root}/tools"),
        &Auth::Launch,
        Some(req),
    )
    .await;
    let r = core
        .call(
            Method::POST,
            &format!("{root}/experimenter"),
            &Auth::Launch,
            Some(json!({"session":session,"id":id,"action":"approve"})),
        )
        .await;
    assert_eq!(r.status, 200, "{}", r.text());
    let node: String = sqlx::query_scalar("SELECT plan->'machines'->>0 FROM experiment_sessions")
        .fetch_one(core.db.pool())
        .await
        .unwrap();
    let node = node.parse::<NodeId>().unwrap();
    let job: Uuid = sqlx::query_scalar("SELECT id FROM jobs WHERE kind='CONVERT'")
        .fetch_one(core.db.pool())
        .await
        .unwrap();
    assert_eq!(launch_seconds(&core, job, node).await.unwrap(), 90);
    core.db
        .seed("UPDATE jobs SET max_runtime_seconds=10 WHERE kind='CONVERT'")
        .await;
    assert!(matches!(launch_seconds(&core, job, node).await, Ok(1..=10)));
    core.db
        .seed("UPDATE experiment_sessions SET deadline=now()+interval '4 seconds'")
        .await;
    assert!(matches!(
        launch_seconds(&core, job, node).await,
        Ok(1..=4)
            | Err(mrl_server::modules::scheduler::pipeline::LaunchError::Fail(
                ..
            ))
    ));
    core.stop().await;
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn replay_preserves_validation_fields() {
    let (core, root, _, model, _) = solo().await;
    let session = uid();
    let mut p = plan();
    p["mode"] = json!("full_permission");
    let config = json!({"name":"Trial","algorithm_id":"sft","priority":1001,"base_model_version_id":model,"max_runtime_seconds":60,
        "resources":{"roles":[{"role":"trainer","replicas":1,"gpu_count":0,"cpu_millis":1000,"mem_bytes":1073741824,"node_ids":p["machines"]}]}});
    open_session(&core, &root, &session, p).await;
    let req =
        json!({"name":"start_run","session":session,"id":uid(),"arguments":{"config":config}});
    let mut errors = vec![];
    for _ in 0..2 {
        let r = core
            .call(
                Method::POST,
                &format!("{root}/tools"),
                &Auth::Launch,
                Some(req.clone()),
            )
            .await;
        assert_eq!(r.status, 422, "{}", r.text());
        errors.push(r.json()["errors"].clone());
    }
    assert_eq!(errors[0][0]["path"], "/priority", "{errors:?}");
    assert!(errors[0][0]["message"].as_str().unwrap().contains("1000"));
    assert_eq!(errors[1], errors[0]);
    let journal = core
        .call(
            Method::GET,
            &format!("{root}/experimenter"),
            &Auth::Launch,
            None,
        )
        .await
        .json();
    assert_eq!(
        journal["sessions"][0]["journal"][0]["result"]["errors"],
        errors[0]
    );
    core.stop().await;
}

async fn launch_seconds(
    core: &CoreServer,
    id: Uuid,
    node: NodeId,
) -> Result<u32, mrl_server::modules::scheduler::pipeline::LaunchError> {
    use mrl_server::modules::{
        experimenter::Guard,
        jobs::{AttemptRow, JobRow},
        scheduler::pipeline::{LaunchContributor, LaunchPlan, Placement},
    };
    let job: JobRow = sqlx::query_as("SELECT * FROM jobs WHERE id=$1")
        .bind(id)
        .fetch_one(core.db.pool())
        .await
        .unwrap();
    let attempt: AttemptRow = sqlx::query_as(
        "INSERT INTO job_attempts(id,org_id,job_id,attempt_no,epoch,state)
        SELECT gen_random_uuid(),org_id,id,1,1,'EXITED_OK' FROM jobs WHERE id=$1
        ON CONFLICT(job_id,attempt_no) DO UPDATE SET epoch=EXCLUDED.epoch RETURNING *",
    )
    .bind(id)
    .fetch_one(core.db.pool())
    .await
    .unwrap();
    let place = Placement {
        node_id: node.as_uuid(),
        roles: vec![],
        mem_bytes: 0,
        cpu_millis: 0,
    };
    let mut launch = LaunchPlan::default();
    launch.launch.lease_duration_s = 90;
    Guard(core.db.db().clone())
        .contribute(&job, &attempt, &place, &mut launch)
        .await?;
    Ok(launch.launch.lease_duration_s)
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn train_and_eval_launch_check_remaining_time_and_estimates() {
    use mrl_server::modules::scheduler::pipeline::LaunchError;
    let (core, _, session, model, _) = solo().await;
    let node: String = sqlx::query_scalar("SELECT plan->'machines'->>0 FROM experiment_sessions")
        .fetch_one(core.db.pool())
        .await
        .unwrap();
    let node = node.parse::<NodeId>().unwrap();
    core.db
        .seed(
            "UPDATE experiment_sessions SET deadline=now()+interval '40 seconds';
        INSERT INTO experiments(id,org_id,project_id,name,created_by)
        SELECT gen_random_uuid(),org_id,project_id,'trial','local-owner' FROM experiment_sessions",
        )
        .await;
    for (kind, tool) in [("TRAIN", "start_run"), ("EVAL", "start_eval")] {
        for estimate in [1, 50] {
            let job = Uuid::now_v7();
            core.db.seed(&format!("INSERT INTO experiment_journal(session_id,id,ticket,actor,tool,arguments,reason,state)
                VALUES ('{session}',gen_random_uuid(),'{ticket}','local-owner','{tool}','{{}}','trial','done');
                INSERT INTO runs(id,org_id,project_id,experiment_id,name,kind,algorithm_id,base_model_version_id,submit_key,submit_fingerprint,created_by)
                SELECT '{run}',org_id,project_id,id,'trial','{kind}','sft','{model}','experiment-{ticket}','','local-owner' FROM experiments LIMIT 1;
                INSERT INTO jobs(id,org_id,project_id,kind,run_id,state,resource_request,retry_policy,created_by)
                SELECT '{job}',org_id,project_id,kind,id,'ALLOCATING','{{}}','{{}}',created_by FROM runs WHERE id='{run}';
                INSERT INTO resource_estimates(id,org_id,project_id,job_id,inputs_sha256,engine_version_id,algorithm_id,calibration_key,estimator_version,probe_spec,state,wall_hi_seconds,deadline)
                SELECT '{est}',org_id,project_id,id,decode(repeat('ab',32),'hex'),(SELECT id FROM engine_versions LIMIT 1),'sft','test','test','{{}}','READY',{estimate},now() FROM jobs WHERE id='{job}';
                INSERT INTO run_configs(run_id,org_id,submitted,resolved,resolved_sha256,dataset_version_ids,seeds,estimate_id)
                SELECT id,org_id,'{{}}','{{}}',decode(repeat('ab',32),'hex'),'{{}}','{{}}','{est}' FROM runs WHERE id='{run}';",
                ticket=uid(),run=uid(),model=model.as_uuid(),est=uid())).await;
            let result = launch_seconds(&core, job, node).await;
            if estimate == 1 {
                assert!(matches!(result, Ok(1..=40)), "{kind}: {result:?}");
            } else {
                assert!(
                    matches!(result, Err(LaunchError::Fail(..))),
                    "{kind}: {result:?}"
                );
            }
        }
    }
    core.stop().await;
}
