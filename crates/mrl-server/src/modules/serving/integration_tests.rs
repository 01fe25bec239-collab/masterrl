//! Team-mode boundaries. Real authentication, HTTP listener, roles and keys.
use crate::{
    pg::TestDb,
    supabase::{
        core::{Auth, CoreServer},
        MockSupabase, MockUser,
    },
};
use axum::http::Method;
use mrl_domain::{
    ids::{OrgId, ProjectId, TokenId, UserId},
    rbac::Role,
};
use mrl_server::{
    modules::tenancy::{self, Scope},
    Mode,
};
use serde_json::json;
use std::sync::Arc;
use uuid::Uuid;

async fn person(core: &CoreServer, sb: &MockSupabase, org: OrgId, name: &str) -> (Auth, UserId) {
    let user = MockUser::new(&format!("{name}@example.com"), name);
    let auth = Auth::Bearer(sb.access_token(&user, 600));
    assert_eq!(
        core.call(Method::GET, "/api/v1/auth/me", &auth, None)
            .await
            .status,
        200
    );
    let id = UserId::from_uuid(
        sqlx::query_scalar("SELECT id FROM users WHERE supabase_user_id=$1")
            .bind(user.id)
            .fetch_one(core.db.pool())
            .await
            .unwrap(),
    );
    let mut tx = core.db.db().begin().await.unwrap();
    tenancy::bind_role(&mut tx, org, id, Role::Maintainer, Scope::Org)
        .await
        .unwrap();
    tx.commit().await.unwrap();
    (auth, id)
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn only_named_members_can_issue_keys_and_revocation_is_immediate() {
    let sb = MockSupabase::start().await;
    let core = CoreServer::start(Mode::Team, &sb, TestDb::new().await, Arc::default()).await;
    let org = OrgId::new();
    let other = OrgId::new();
    let project = ProjectId::new();
    let sibling = ProjectId::new();
    let (ws, pool, node, res, id) = (
        Uuid::now_v7(),
        Uuid::now_v7(),
        Uuid::now_v7(),
        Uuid::now_v7(),
        Uuid::now_v7(),
    );
    core.db.seed(&format!("INSERT INTO organizations (id,slug,name,kind) VALUES ('{o}','one','One','team'),('{foreign}','two','Two','team');
        INSERT INTO workspaces(id,org_id,slug,name) VALUES ('{ws}','{o}','lab','Lab');
        INSERT INTO projects(id,org_id,workspace_id,slug,name) VALUES ('{p}','{o}','{ws}','a','A'),('{s}','{o}','{ws}','b','B');
        INSERT INTO compute_pools(id,org_id,name) VALUES ('{pool}','{o}','CPU');
        INSERT INTO compute_nodes(id,pool_id,hostname,lifecycle,status) VALUES ('{node}','{pool}','test','STATIC','ONLINE');
        INSERT INTO resource_reservations(id,org_id,owner_kind,deployment_revision_id,pool_id,node_id,state,epoch,lease_expires_at)
        VALUES ('{res}','{o}','deployment','{id}','{pool}','{node}','ACTIVE',0,now()+interval '90 seconds');",o=org.as_uuid(),foreign=other.as_uuid(),p=project.as_uuid(),s=sibling.as_uuid())).await;
    let (owner, who) = person(&core, &sb, org, "owner").await;
    let (peer, member) = person(&core, &sb, org, "member").await;
    let (stranger, foreign) = person(&core, &sb, other, "outsider").await;
    sqlx::query(
        "INSERT INTO
         playground_sessions(id,org_id,project_id,owner_id,subject,engine,node_id,reservation_id,launch_id,idle_minutes,state,lease_until,health_at)
         VALUES($1,$2,$3,$4,'tiny','hf-generate',$5,$6,$7,30,'READY',now()+interval '90
         seconds',now())",
    )
        .bind(id).bind(org.as_uuid()).bind(project.as_uuid()).bind(who.to_string()).bind(node).bind(res).bind(Uuid::now_v7()).execute(core.db.pool()).await.unwrap();
    let path = format!("/api/v1/projects/{project}/playground/sessions/{id}");
    let token = format!("{path}/token");
    for auth in [&peer, &stranger] {
        assert_eq!(
            core.call(Method::POST, &token, auth, None).await.status,
            404
        );
    }
    assert_eq!(
        core.call(
            Method::POST,
            &token.replace(&project.to_string(), &sibling.to_string()),
            &owner,
            None
        )
        .await
        .status,
        404
    );
    for (user, status) in [(foreign, 422), (member, 204)] {
        let r = core
            .call(
                Method::PUT,
                &path,
                &owner,
                Some(json!({"version":0,"members":[user.to_string()]})),
            )
            .await;
        assert_eq!(r.status, status, "{}", r.text());
    }
    assert_eq!(
        core.call(Method::DELETE, &path, &peer, None).await.status,
        404
    );
    let pat = |auth, scope: &'static str| {
        let core = &core;
        async move {
            let r=core.call(Method::POST,"/api/v1/auth/tokens",auth,Some(json!({"name":"Playground","scopes":[scope],"project_id":project.to_string()}))).await;
            assert_eq!(r.status, 201, "{}", r.text());
            let token = r.json();
            (
                Auth::Bearer(token["token"].as_str().unwrap().to_owned()),
                token["id"].as_str().unwrap().parse::<TokenId>().unwrap(),
            )
        }
    };
    let (own_pat, _) = pat(&owner, "*").await;
    let (peer_pat, _) = pat(&peer, "*").await;
    let (narrow, _) = pat(&owner, "metrics_logs:read").await;
    let base = format!("/api/v1/projects/{project}/playground");
    assert_ne!(
        core.call(Method::GET, &base, &narrow, None).await.status,
        200
    );
    for (auth, is_owner) in [(&own_pat, true), (&peer_pat, false)] {
        let result = core.call(Method::GET, &base, auth, None).await;
        assert_eq!(
            result.json()["sessions"][0]["owner"],
            is_owner,
            "{}",
            result.text()
        );
    }
    let prompts = format!("{base}/prompts");
    let add = |auth, text: &'static str| {
        core.call(
            Method::PUT,
            &prompts,
            auth,
            Some(json!({"name":"Ideas","prompts":[text]})),
        )
    };
    let (a, b) = tokio::join!(add(&owner, "one"), add(&own_pat, "two"));
    assert_eq!((a.status, b.status), (204, 204));
    assert_eq!(add(&owner, "one").await.status, 204);
    let sets = core.call(Method::GET, &base, &owner, None).await.json();
    let saved = sets["prompt_sets"][0]["prompts"].as_array().unwrap();
    assert!(saved.len() == 2 && saved.contains(&json!("one")) && saved.contains(&json!("two")));
    let r = core.call(Method::POST, &token, &peer_pat, None).await;
    assert_eq!(r.status, 200, "{}", r.text());
    assert_eq!(
        core.call_with(
            Method::POST,
            &token,
            &peer,
            None,
            &[("Idempotency-Key", "secret")]
        )
        .await
        .status,
        400
    );
    let reply = r.json();
    let url = format!("{}/completions", reply["base_url"].as_str().unwrap());
    let key = reply["key"].as_str().unwrap();
    let request = || {
        reqwest::Client::new()
            .post(&url)
            .json(&json!({"model":"wrong","prompt":"Hello"}))
    };
    assert_eq!(request().send().await.unwrap().status(), 401);
    assert_eq!(
        request()
            .bearer_auth("wrong")
            .send()
            .await
            .unwrap()
            .status(),
        401
    );
    assert_eq!(
        request().bearer_auth(key).send().await.unwrap().status(),
        404
    );
    let mut statuses = Vec::new();
    for revoke in [true, false] {
        let (issuer, tid) = pat(&owner, "*").await;
        let issued = core.call(Method::POST, &token, &issuer, None).await.json();
        let child = issued["key"].as_str().unwrap();
        assert_eq!(
            request().bearer_auth(child).send().await.unwrap().status(),
            404
        );
        if revoke {
            let url = format!("/api/v1/auth/tokens/{tid}");
            assert_eq!(
                core.call(Method::DELETE, &url, &owner, None).await.status,
                204
            );
        } else {
            sqlx::query("UPDATE api_tokens SET expires_at=now()-interval '1 second' WHERE id=$1")
                .bind(tid.as_uuid())
                .execute(core.db.pool())
                .await
                .unwrap();
        }
        statuses.push(
            request()
                .bearer_auth(child)
                .send()
                .await
                .unwrap()
                .status()
                .as_u16(),
        );
    }
    assert_eq!(statuses, [401, 401]);
    assert_eq!(
        core.call(
            Method::PUT,
            &path,
            &own_pat,
            Some(json!({"version":1,"members":[]}))
        )
        .await
        .status,
        204
    );
    assert_eq!(
        request().bearer_auth(key).send().await.unwrap().status(),
        401
    );
    assert_eq!(
        core.call(Method::POST, &token, &peer, None).await.status,
        404
    );
    let stale = json!({"version":0,"members":[member.to_string()]});
    assert_eq!(
        core.call(Method::PUT, &path, &owner, Some(stale))
            .await
            .status,
        409
    );
    assert_eq!(
        core.call(Method::POST, &token, &peer, None).await.status,
        404
    );
    assert_eq!(
        core.call(Method::DELETE, &path, &own_pat, None)
            .await
            .status,
        204
    );
    core.stop().await;
}
