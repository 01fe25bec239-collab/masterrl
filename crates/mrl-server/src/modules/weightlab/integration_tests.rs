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
    let mock = tokio::spawn(async move {
        let app = axum::Router::new().fallback(|| async {
            axum::Json(json!({"choices":[{"message":{"content":"{\"ratio\":0.35}"}}]}))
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
    plan["max_runs"] = json!(2);
    plan["mode"] = json!("auto_review");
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
    for model in [base, candidate] {
        let req = json!({"session":session,"id":uid(),"name":"start_eval","arguments":{"benchmark":benchmark,"model_version_id":model}});
        let r = core
            .call(
                Method::POST,
                &format!("{root}/tools"),
                &Auth::Launch,
                Some(req),
            )
            .await;
        assert_eq!(r.status, 200, "{}", r.text());
        assert!(r.json()["run_id"].is_string(), "{}", r.text());
    }
    // Feed paired scores to the same store the P32 verifier populates.
    core.db.seed(&format!("UPDATE evaluations SET state='READY',results_checkpoint_id='{}';
        INSERT INTO evaluation_samples(evaluation_id,org_id,task,sample_id,position,input,prediction,scores)
        SELECT e.id,e.org_id,'test',i::text,i,'test','answer',jsonb_build_object('exact_match',(e.model_version_id='{}')::int,'loss',1)
        FROM evaluations e CROSS JOIN generate_series(1,5) i;",uid(),candidate.as_uuid())).await;
    for action in ["report", "apply"] {
        let r = core
            .call(
                Method::POST,
                &path,
                &Auth::Launch,
                Some(json!({"action":action,"session":session,"id":uid()})),
            )
            .await;
        assert_eq!(r.status, 200, "{}", r.text());
        if action == "report" {
            assert_eq!(r.json()["best"], json!(candidate), "{}", r.text());
            assert_eq!(r.json()["evidence"][0]["comparison"][0]["n_paired"], 5);
        } else {
            assert_eq!(r.json()["state"], "pending", "{}", r.text());
        }
    }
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
    core.stop().await;
}
