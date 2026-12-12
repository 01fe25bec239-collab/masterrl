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
    ids::{OrgId, ProjectId, UserId},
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
                Some(json!({"members":[user.to_string()]})),
            )
            .await;
        assert_eq!(r.status, status, "{}", r.text());
    }
    assert_eq!(
        core.call(Method::DELETE, &path, &peer, None).await.status,
        404
    );
    let r = core.call(Method::POST, &token, &peer, None).await;
    assert_eq!(r.status, 200, "{}", r.text());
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
    assert_eq!(
        core.call(Method::PUT, &path, &owner, Some(json!({"members":[]})))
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
    core.stop().await;
}
