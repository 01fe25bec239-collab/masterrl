//! P39 provider tests against a real core and PostgreSQL (compiled by mrl-testkit as
//! `p39_providers`; run with `cargo test -p mrl-testkit --lib -- --ignored p39_`).
//!
//! Notices block training uses until accepted and ask again when their text changes; keys
//! stay in the keychain (never in answers, logs, rows or use records); other orgs see
//! nothing and missing rights are refused; a team core refuses custom commands.

use crate::pg::TestDb;
use crate::supabase::core::{Auth, CoreServer};
use crate::supabase::{MockSupabase, MockUser};
use axum::http::Method;
use mrl_domain::ids::{OrgId, ProjectId, UserId, WorkspaceId};
use mrl_domain::rbac::Role;
use mrl_server::config::Mode;
use mrl_server::modules::providers::{api, parse_provider_id};
use mrl_server::modules::tenancy::{bind_role, Scope};
use serde_json::{json, Value};
use std::io::Write;
use std::sync::{Arc, Mutex};
use uuid::Uuid;

struct Env {
    sb: MockSupabase,
    core: CoreServer,
    org: OrgId,
    prj: ProjectId,
    owner: Auth,
}

async fn person(env: &Env, name: &str, org: OrgId, role: Role) -> Auth {
    let user = MockUser::new(&format!("{name}@example.com"), name);
    let auth = Auth::Bearer(env.sb.access_token(&user, 600));
    let me = env
        .core
        .call(Method::GET, "/api/v1/auth/me", &auth, None)
        .await;
    assert_eq!(me.status, 200, "{}", me.text());
    let id: Uuid = sqlx::query_scalar("SELECT id FROM users WHERE supabase_user_id = $1")
        .bind(user.id)
        .fetch_one(env.core.db.pool())
        .await
        .unwrap();
    let mut tx = env.core.db.db().begin().await.unwrap();
    bind_role(&mut tx, org, UserId::from_uuid(id), role, Scope::Org)
        .await
        .unwrap();
    tx.commit().await.unwrap();
    auth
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

async fn env() -> Env {
    let sb = MockSupabase::start().await;
    let config = crate::supabase::core::config(Mode::Team, &sb);
    let core = CoreServer::try_start(config, TestDb::new().await, Arc::default())
        .await
        .unwrap();
    let (org, prj) = (OrgId::new(), ProjectId::new());
    seed_org(&core, org, prj).await;
    let mut env = Env {
        sb,
        core,
        org,
        prj,
        owner: Auth::None,
    };
    env.owner = person(&env, "owner", org, Role::Owner).await;
    env
}

impl Env {
    async fn call(&self, m: Method, path: &str, auth: &Auth, body: Option<Value>) -> (u16, Value) {
        let r = self.core.call(m, path, auth, body).await;
        let v = if r.text().is_empty() {
            Value::Null
        } else {
            r.json()
        };
        (r.status, v)
    }

    /// A secret allowing `uses`, holding `value`.
    async fn secret(&self, name: &str, uses: &[&str], value: &str) -> String {
        let (s, v) = self
            .call(
                Method::POST,
                "/api/v1/secrets",
                &self.owner,
                Some(json!({"name": name, "kind": "generic", "allowed_uses": uses})),
            )
            .await;
        assert_eq!(s, 201, "{v}");
        let id = v["id"].as_str().unwrap().to_owned();
        let (s, v) = self
            .call(
                Method::PUT,
                &format!("/api/v1/secrets/{id}/value"),
                &self.owner,
                Some(json!({"value": value})),
            )
            .await;
        assert_eq!(s, 204, "{v}");
        id
    }

    async fn provider(&self, body: Value) -> String {
        let (s, v) = self
            .call(
                Method::POST,
                &format!("/api/v1/projects/{}/providers", self.prj),
                &self.owner,
                Some(body),
            )
            .await;
        assert_eq!(s, 201, "{v}");
        v["id"].as_str().unwrap().to_owned()
    }

    async fn notice(&self, prv: &str, use_: &str, who: &Auth) -> Value {
        let (s, v) = self
            .call(
                Method::GET,
                &format!("/api/v1/providers/{prv}/notice?use={use_}"),
                who,
                None,
            )
            .await;
        assert_eq!(s, 200, "{v}");
        v
    }
}

#[tokio::test]
#[ignore = "needs PostgreSQL (just dev)"]
async fn p39_registry_accepts_portable_provider_documents() {
    let e = env().await;
    let local: Value = serde_json::from_str(include_str!(
        "../../../../../tests/contracts/examples/provider/v1/valid-local-server.json"
    ))
    .unwrap();
    let id = e.provider(local.clone()).await;
    let path = format!("/api/v1/providers/{id}");
    let (status, view) = e.call(Method::PUT, &path, &e.owner, Some(local)).await;
    assert_eq!(status, 200, "{view}");
    assert_eq!(view["server"], "ollama");
    assert_eq!(view["model"], "qwen3:8b");
    assert_eq!(view["display_name"], "Ollama on this computer");

    let openrouter: Value = serde_json::from_str(include_str!(
        "../../../../../tests/contracts/examples/provider/v1/valid-openai-compatible.json"
    ))
    .unwrap();
    let key = e.secret("router-key", &["ai_provider"], "test-key").await;
    let id = e
        .provider(json!({
            "provider": openrouter,
            "setup": {
                "secret_id": key, "limits": {"price_in_per_mtok": 1.0, "price_out_per_mtok": 2.0}
            }
        }))
        .await;
    let (status, view) = e
        .call(
            Method::GET,
            &format!("/api/v1/providers/{id}"),
            &e.owner,
            None,
        )
        .await;
    assert_eq!(status, 200, "{view}");
    assert_eq!(view["secret_id"], key);
    assert_eq!(view["limits"]["max_spend_usd_per_job"], 5.0);
}

#[tokio::test]
#[ignore = "needs PostgreSQL (just dev)"]
async fn p39_notices_block_until_accepted_and_ask_again_when_the_text_changes() {
    let e = env().await;
    let key = e
        .secret("anthropic-key", &["ai_provider"], "sk-ant-notice")
        .await;
    let closed = e
        .provider(
            json!({"name": "claude", "kind": "anthropic", "model": "claude-haiku-5-5",
            "secret_id": key}),
        )
        .await;
    let local = e
        .provider(
            json!({"name": "ollama", "kind": "local", "server": "ollama", "model": "qwen3:1.7b"}),
        )
        .await;
    let n = e.notice(&closed, "ai_labels", &e.owner).await;
    assert_eq!(n["blocked"], true, "{n}");
    assert_eq!(n["notices"][0]["notice"]["id"], "distillation");
    let db = e.core.db.replica_with(&mrl_server::config::DatabaseConfig {
        max_connections: 1,
        ..Default::default()
    });
    let row = api::fetch(&db, parse_provider_id(&closed).unwrap())
        .await
        .unwrap()
        .unwrap();
    let blocked = tokio::time::timeout(
        std::time::Duration::from_secs(3),
        api::notice_view(&db, &row, "ai_labels", "unacknowledged"),
    )
    .await
    .unwrap()
    .unwrap();
    assert!(blocked.blocked);
    assert_eq!(blocked.alternatives[0].id, local);
    assert!(n["terms_url"].as_str().unwrap().starts_with("https://"));
    // "Use a local open-weight model instead".
    assert_eq!(n["alternatives"][0]["id"], local.as_str());
    // Uses that make no training signal, and open-weight providers, need no notice.
    for (p, use_) in [(&closed, "evaluation"), (&local, "ai_labels")] {
        let n = e.notice(p, use_, &e.owner).await;
        assert_eq!(
            (n["blocked"].clone(), n["notices"].clone()),
            (json!(false), json!([]))
        );
    }
    // The training use is refused until accepted (409 MRL-STATE-390).
    let row = api::fetch(e.core.db.db(), parse_provider_id(&closed).unwrap())
        .await
        .unwrap()
        .unwrap();
    let refused = api::require_notices(e.core.db.db(), &row, "ai_labels", "anyone")
        .await
        .unwrap_err();
    assert_eq!(refused.code(), "MRL-STATE-390");
    // An old version is refused: the text changed since it was shown.
    let ack =
        |version: u32| json!({"use": "ai_labels", "notice": "distillation", "version": version});
    let path = format!("/api/v1/providers/{closed}/notice:acknowledge");
    let (s, v) = e.call(Method::POST, &path, &e.owner, Some(ack(99))).await;
    assert_eq!((s, v["code"].as_str()), (409, Some("MRL-STATE-390")), "{v}");
    // A notice this use doesn't need is a field problem.
    let (s, v) = e
        .call(
            Method::POST,
            &path,
            &e.owner,
            Some(json!({"use": "ai_labels", "notice": "subscription_cli", "version": 1})),
        )
        .await;
    assert_eq!((s, v["code"].as_str()), (422, Some("MRL-VAL-390")), "{v}");
    let (s, v) = e.call(Method::POST, &path, &e.owner, Some(ack(1))).await;
    assert_eq!(s, 200, "{v}");
    assert_eq!(v["blocked"], false);
    assert!(v["notices"][0]["acknowledged_at"].is_string());
    // Accepting again (a replayed request) changes nothing.
    let (s, _) = e.call(Method::POST, &path, &e.owner, Some(ack(1))).await;
    assert_eq!(s, 200);
    let acks: Vec<(String, i32, String)> = sqlx::query_as(
        "SELECT acknowledged_by, version, text_sha256 FROM provider_notice_acks
          WHERE provider_id = $1",
    )
    .bind(row.id)
    .fetch_all(e.core.db.pool())
    .await
    .unwrap();
    assert_eq!(acks.len(), 1, "one record per person, notice, use and text");
    let who = acks[0].0.clone();
    assert_eq!(
        acks[0].2,
        n["notices"][0]["notice"]["text_sha256"].as_str().unwrap()
    );
    // Accepting is per use and per person.
    assert_eq!(
        e.notice(&closed, "judge_rewards", &e.owner).await["blocked"],
        true
    );
    let admin = person(&e, "maintainer", e.org, Role::Maintainer).await;
    assert_eq!(
        e.notice(&closed, "ai_labels", &admin).await["blocked"],
        true
    );
    // The use is allowed now; recording it keeps the provider and the accepted text.
    let accepted = api::require_notices(e.core.db.db(), &row, "ai_labels", &who)
        .await
        .unwrap();
    assert_eq!(accepted[0]["notice"], "distillation");
    let mut tx = e.core.db.db().begin().await.unwrap();
    api::record_use(&mut tx, &row, "ai_labels", None, None, &accepted, &who)
        .await
        .unwrap();
    tx.commit().await.unwrap();
    let (s, uses) = e
        .call(
            Method::GET,
            &format!("/api/v1/providers/{closed}/uses"),
            &e.owner,
            None,
        )
        .await;
    assert_eq!(s, 200, "{uses}");
    let u = &uses["items"][0];
    assert_eq!(
        (u["use"].as_str(), u["provider"]["kind"].as_str()),
        (Some("ai_labels"), Some("anthropic"))
    );
    assert_eq!(u["provider"]["id"], closed.as_str());
    assert_eq!(u["notices"][0]["text_sha256"], acks[0].2.as_str());
    // A new notice text asks again: an acceptance of another text no longer counts.
    sqlx::query(
        "UPDATE provider_notice_acks SET text_sha256 = repeat('0', 64) WHERE provider_id = $1",
    )
    .bind(row.id)
    .execute(e.core.db.pool())
    .await
    .unwrap();
    assert_eq!(
        e.notice(&closed, "ai_labels", &e.owner).await["blocked"],
        true
    );
    assert!(
        api::require_notices(e.core.db.db(), &row, "ai_labels", &who)
            .await
            .is_err()
    );
    // Accepting needs the right to make that kind of training signal.
    let viewer = person(&e, "viewer", e.org, Role::Viewer).await;
    let (s, v) = e.call(Method::POST, &path, &viewer, Some(ack(1))).await;
    assert_eq!((s, v["code"].as_str()), (403, Some("MRL-PERM-001")), "{v}");
    // Every change is audited.
    let audited: i64 = sqlx::query_scalar(
        "SELECT count(*) FROM audit_events WHERE action = 'providers.notice_acknowledge'",
    )
    .fetch_one(e.core.db.pool())
    .await
    .unwrap();
    assert_eq!(audited, 1, "only the first acceptance changed something");
}

#[derive(Clone, Default)]
struct Logs(Arc<Mutex<Vec<u8>>>);

impl Write for Logs {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[tokio::test(flavor = "current_thread")]
#[ignore = "needs PostgreSQL (just dev)"]
async fn p39_keys_never_appear_in_answers_logs_or_records() {
    // The server runs on this test's single thread, so a thread-local logger sees it all.
    let logs = Logs::default();
    let sink = logs.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::TRACE)
        .with_ansi(false)
        .with_span_events(
            tracing_subscriber::fmt::format::FmtSpan::NEW
                | tracing_subscriber::fmt::format::FmtSpan::CLOSE,
        )
        .with_writer(move || sink.clone())
        .finish();
    let _guard = tracing::subscriber::set_default(subscriber);
    // With a single registered dispatcher, tracing caches log sites other test threads hit
    // first as disabled for good; a second live dispatcher makes it ask this one too.
    let _second = tracing::Dispatch::new(
        tracing_subscriber::fmt()
            .with_writer(std::io::sink)
            .finish(),
    );
    let canary = format!("sk-canary-{}", Uuid::new_v4().simple());
    let e = env().await;
    let key = e.secret("openai-key", &["ai_provider"], &canary).await;
    let mut bodies = Vec::new();
    let body = json!({"name": "remote", "kind": "openai_compatible", "base_url": "https://127.0.0.1:9/v1",
        "model": "m", "secret_id": key});
    let (s, v) = e
        .call(
            Method::POST,
            &format!("/api/v1/projects/{}/providers", e.prj),
            &e.owner,
            Some(body.clone()),
        )
        .await;
    assert_eq!(s, 201, "{v}");
    assert_eq!(
        v["secret_id"],
        key.as_str(),
        "a provider shows the secret's id only"
    );
    let prv = v["id"].as_str().unwrap().to_owned();
    bodies.push(v.to_string());
    // A key pasted into the wrong field, or as the secret id, never comes back.
    for bad in [
        json!({"name": "x", "kind": "openai_compatible", "base_url": "https://a.example/v1",
            "model": "m", "api_key": canary}),
        json!({"name": "x", "kind": "openai_compatible", "base_url": "https://a.example/v1",
            "model": "m", "secret_id": canary}),
        json!({"name": "x", "kind": "openai_compatible", "base_url": format!("https://{canary}@a.example/v1"),
            "model": "m"}),
    ] {
        let (s, v) = e
            .call(
                Method::POST,
                &format!("/api/v1/projects/{}/providers", e.prj),
                &e.owner,
                Some(bad),
            )
            .await;
        assert!(matches!(s, 400 | 422), "{s} {v}");
        bodies.push(v.to_string());
    }
    // A secret that doesn't allow the provider use is refused.
    let other = e.secret("run-only", &["run"], &canary).await;
    let (s, v) = e
        .call(
            Method::PUT,
            &format!("/api/v1/providers/{prv}"),
            &e.owner,
            Some(json!({"name": "remote", "kind": "openai_compatible",
                "base_url": "https://a.example/v1", "model": "m", "secret_id": other})),
        )
        .await;
    assert_eq!((s, v["code"].as_str()), (422, Some("MRL-VAL-390")), "{v}");
    bodies.push(v.to_string());
    // HTTP checks require a selected machine before retrieving any credentials.
    for (m, p) in [
        (Method::POST, format!("/api/v1/providers/{prv}:test")),
        (Method::GET, format!("/api/v1/providers/{prv}")),
        (Method::GET, format!("/api/v1/projects/{}/providers", e.prj)),
        (
            Method::GET,
            format!("/api/v1/providers/{prv}/notice?use=synthetic_data"),
        ),
        (Method::GET, format!("/api/v1/providers/{prv}/uses")),
    ] {
        let (s, v) = e.call(m.clone(), &p, &e.owner, None).await;
        assert_eq!(s, if m == Method::POST { 422 } else { 200 }, "{m} {p}: {v}");
        bodies.push(v.to_string());
    }
    let report = serde_json::from_str::<Value>(&bodies[bodies.len() - 5]).unwrap();
    assert_eq!(report["code"], "MRL-VAL-003");
    let row = api::fetch(e.core.db.db(), parse_provider_id(&prv).unwrap())
        .await
        .unwrap()
        .unwrap();
    let mut tx = e.core.db.db().begin().await.unwrap();
    api::record_use(&mut tx, &row, "evaluation", None, None, &json!([]), "seed")
        .await
        .unwrap();
    tx.commit().await.unwrap();
    // No P39 row holds the key.
    let rows: i64 = sqlx::query_scalar(
        "SELECT (SELECT count(*) FROM ai_providers p WHERE p::text LIKE '%' || $1 || '%')
              + (SELECT count(*) FROM provider_uses u WHERE u::text LIKE '%' || $1 || '%')
              + (SELECT count(*) FROM provider_notice_acks a WHERE a::text LIKE '%' || $1 || '%')
              + (SELECT count(*) FROM audit_events a WHERE a::text LIKE '%' || $1 || '%')",
    )
    .bind(&canary)
    .fetch_one(e.core.db.pool())
    .await
    .unwrap();
    assert_eq!(rows, 0);
    for b in &bodies {
        assert!(!b.contains(&canary), "an answer holds the key: {b}");
    }
    let text = String::from_utf8_lossy(&logs.0.lock().unwrap()).into_owned();
    assert!(text.contains("providers"), "the logger saw the requests");
    assert!(!text.contains(&canary), "the logs hold the key");
}

#[tokio::test]
#[ignore = "needs PostgreSQL (just dev)"]
async fn p39_provider_keys_require_secret_store_on_create_and_replace() {
    let e = env().await;
    let key = e.secret("legacy-key", &["ai_provider"], "unused").await;
    let body = json!({"name":"closed", "kind":"openai_compatible",
        "base_url":"https://provider.example/v1", "model":"m", "secret_id":key});
    let prv = e.provider(body.clone()).await;
    let secret = key.parse::<mrl_domain::ids::SecretId>().unwrap();
    sqlx::query("UPDATE secrets_metadata SET backend = 'env' WHERE id = $1")
        .bind(secret.as_uuid())
        .execute(e.core.db.pool())
        .await
        .unwrap();

    for (method, path) in [
        (Method::PUT, format!("/api/v1/providers/{prv}")),
        (
            Method::POST,
            format!("/api/v1/projects/{}/providers", e.prj),
        ),
    ] {
        let (status, reply) = e.call(method, &path, &e.owner, Some(body.clone())).await;
        assert_eq!(
            (status, reply["code"].as_str()),
            (422, Some("MRL-VAL-390")),
            "{reply}"
        );
    }
}

#[tokio::test]
#[ignore = "needs PostgreSQL (just dev)"]
async fn p39_other_orgs_see_nothing_and_missing_rights_are_refused() {
    let e = env().await;
    let prv = e
        .provider(json!({"name": "ollama", "kind": "local", "server": "ollama", "model": "m"}))
        .await;
    let (other_org, other_prj) = (OrgId::new(), ProjectId::new());
    seed_org(&e.core, other_org, other_prj).await;
    let stranger = person(&e, "stranger", other_org, Role::Owner).await;
    let body = json!({"name": "ollama", "kind": "local", "server": "ollama", "model": "m"});
    let ack = json!({"use": "ai_labels", "notice": "distillation", "version": 1});
    let routes = [
        (
            Method::GET,
            format!("/api/v1/projects/{}/providers", e.prj),
            None,
        ),
        (
            Method::POST,
            format!("/api/v1/projects/{}/providers", e.prj),
            Some(body.clone()),
        ),
        (Method::GET, format!("/api/v1/providers/{prv}"), None),
        (
            Method::PUT,
            format!("/api/v1/providers/{prv}"),
            Some(body.clone()),
        ),
        (Method::POST, format!("/api/v1/providers/{prv}:test"), None),
        (
            Method::GET,
            format!("/api/v1/providers/{prv}/notice?use=ai_labels"),
            None,
        ),
        (
            Method::POST,
            format!("/api/v1/providers/{prv}/notice:acknowledge"),
            Some(ack),
        ),
        (Method::GET, format!("/api/v1/providers/{prv}/uses"), None),
        (Method::DELETE, format!("/api/v1/providers/{prv}"), None),
    ];
    for (m, p, b) in &routes {
        let (s, v) = e.call(m.clone(), p, &stranger, b.clone()).await;
        assert_eq!(s, 404, "{m} {p}: {v}");
    }
    // The stranger's own project lists none of them.
    let (s, v) = e
        .call(
            Method::GET,
            &format!("/api/v1/projects/{other_prj}/providers"),
            &stranger,
            None,
        )
        .await;
    assert_eq!((s, v["items"].clone()), (200, json!([])));
    // A viewer reads but can't change.
    let viewer = person(&e, "viewer", e.org, Role::Viewer).await;
    for (m, p, b) in &routes {
        let (s, v) = e.call(m.clone(), p, &viewer, b.clone()).await;
        if *m == Method::GET {
            assert_eq!(s, 200, "{m} {p}: {v}");
        } else {
            assert_eq!(
                (s, v["code"].as_str()),
                (403, Some("MRL-PERM-001")),
                "{m} {p}: {v}"
            );
        }
    }
    // Unknown and malformed ids are 404 too.
    for p in ["prv_00000000000000000000000000", "prv_x", "nothing"] {
        let (s, _) = e
            .call(
                Method::GET,
                &format!("/api/v1/providers/{p}"),
                &e.owner,
                None,
            )
            .await;
        assert_eq!(s, 404, "{p}");
    }
}

#[tokio::test]
#[ignore = "needs PostgreSQL (just dev)"]
async fn p39_team_cores_never_run_custom_commands() {
    let e = env().await;
    let (s, v) = e
        .call(
            Method::POST,
            &format!("/api/v1/projects/{}/providers", e.prj),
            &e.owner,
            Some(
                json!({"name": "my-cli", "kind": "custom_command", "model": "m",
                "command": {"program": "/usr/local/bin/ai", "args": ["--model", "{model}"]}}),
            ),
        )
        .await;
    assert_eq!((s, v["code"].as_str()), (409, Some("MRL-STATE-391")), "{v}");
    let (s, v) = e
        .call(
            Method::GET,
            &format!("/api/v1/projects/{}/providers", e.prj),
            &e.owner,
            None,
        )
        .await;
    assert_eq!((s, v["commands_available"].as_bool()), (200, Some(false)));
    // Names are unique per project among live providers; a removed name is free again.
    let body = json!({"name": "dup", "kind": "local", "server": "vllm", "model": "m"});
    let first = e.provider(body.clone()).await;
    let (s, v) = e
        .call(
            Method::POST,
            &format!("/api/v1/projects/{}/providers", e.prj),
            &e.owner,
            Some(body.clone()),
        )
        .await;
    assert_eq!(
        (s, v["code"].as_str()),
        (409, Some("MRL-CONFLICT-390")),
        "{v}"
    );
    let (s, _) = e
        .call(
            Method::DELETE,
            &format!("/api/v1/providers/{first}"),
            &e.owner,
            None,
        )
        .await;
    assert_eq!(s, 204);
    let (s, _) = e
        .call(
            Method::GET,
            &format!("/api/v1/providers/{first}"),
            &e.owner,
            None,
        )
        .await;
    assert_eq!(s, 404);
    e.provider(body).await;
}

async fn machine(e: &Env) -> mrl_domain::ids::NodeId {
    let pool = Uuid::now_v7();
    let node = mrl_domain::ids::NodeId::new();
    e.core
        .db
        .seed(&format!(
            "INSERT INTO compute_pools (id, org_id, name) VALUES ('{pool}', '{}', '{pool}');
         INSERT INTO compute_nodes (id, pool_id, hostname, lifecycle, status)
         VALUES ('{}', '{pool}', 'provider-node', 'STATIC', 'ONLINE');",
            e.org.as_uuid(),
            node.as_uuid()
        ))
        .await;
    node
}

async fn queue_env() -> (Env, tempfile::TempDir) {
    let mut e = env().await;
    let files = tempfile::tempdir().unwrap();
    let mut cfg = e.core.config.clone();
    cfg.server.roles = vec![mrl_server::config::Role::Api];
    cfg.object_store.url = Some(
        reqwest::Url::from_directory_path(files.path())
            .unwrap()
            .into(),
    );
    e.core = e.core.restart(cfg).await;
    (e, files)
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p39_generation_replay_and_deleted_history() {
    use mrl_server::modules::artifacts::NodeLookup;
    use mrl_server::modules::providers::LineageLookup;
    let (mut e, _files) = queue_env().await;
    let p = e
        .provider(json!({"name":"local","kind":"local","server":"ollama","model":"m"}))
        .await;
    let path = format!("/api/v1/providers/{p}:generate");
    let node = machine(&e).await;
    let body = json!({"node_id":node, "use":"synthetic_data","prompts":["hello"]});
    let headers = &[("idempotency-key", "generation")];
    let submit = || {
        e.core
            .call_with(Method::POST, &path, &e.owner, Some(body.clone()), headers)
    };
    let (a, b) = tokio::join!(submit(), submit());
    assert_eq!(
        (a.status, b.status),
        (202, 202),
        "{} {}",
        a.text(),
        b.text()
    );
    assert_eq!(a.json(), b.json());
    assert!(
        a.headers.contains_key("idempotent-replayed")
            || b.headers.contains_key("idempotent-replayed")
    );
    let config = e.core.config.clone();
    e.core = e.core.restart(config).await;
    let replay = e
        .core
        .call_with(Method::POST, &path, &e.owner, Some(body.clone()), headers)
        .await;
    assert_eq!(replay.json(), a.json());
    assert_eq!(e.core.db.count("provider_submissions").await, 1);
    assert_eq!(e.core.db.count("builtin_jobs").await, 1);
    assert_eq!(e.core.db.count("provider_uses").await, 1);
    let other = json!({"node_id":node, "use":"synthetic_data","prompts":["different"]});
    assert_eq!(
        e.core
            .call_with(Method::POST, &path, &e.owner, Some(other), headers)
            .await
            .status,
        422
    );
    let probe = format!("/api/v1/providers/{p}:test");
    let check = || {
        e.core.call_with(
            Method::POST,
            &probe,
            &e.owner,
            Some(json!({"node_id":node})),
            &[("idempotency-key", "probe")],
        )
    };
    let first = check().await;
    assert_eq!(first.status, 202);
    let second = check().await;
    assert_eq!(first.json(), second.json());
    assert_eq!(e.core.db.count("provider_submissions").await, 2);
    let base = format!("/api/v1/providers/{p}");
    assert_eq!(e.call(Method::DELETE, &base, &e.owner, None).await.0, 204);
    assert_eq!(
        e.core
            .call_with(Method::POST, &path, &e.owner, Some(body), headers)
            .await
            .status,
        404
    );
    let (status, uses) = e
        .call(Method::GET, &format!("{base}/uses"), &e.owner, None)
        .await;
    assert_eq!(status, 200);
    assert_eq!(uses["items"][0]["job_id"], a.json()["job_id"]);
    let id = parse_provider_id(&p).unwrap();
    let lookup = LineageLookup(e.core.db.db().clone());
    assert_eq!(
        lookup
            .find(&e.org.to_string(), id)
            .await
            .unwrap()
            .unwrap()
            .0,
        api::READ
    );
    assert!(lookup
        .find(&OrgId::new().to_string(), id)
        .await
        .unwrap()
        .is_none());
    assert!(api::fetch(e.core.db.db(), id).await.unwrap().is_none());
    e.core.stop().await;
}

struct Worker {
    attempt: mrl_domain::ids::AttemptId,
    grant: String,
    epoch: i64,
}

async fn launch(e: &Env, job: mrl_domain::ids::JobId, node: mrl_domain::ids::NodeId) -> Worker {
    use mrl_server::modules::jobs::{AttemptRow, JobRow};
    use mrl_server::modules::scheduler::{
        pipeline::{LaunchPlan, Placement},
        registry,
    };
    let id = job.as_uuid();
    let att = Uuid::now_v7();
    e.core.db.seed(&format!(
        "UPDATE job_attempts SET state='LOST' WHERE job_id='{id}' AND state='RUNNING';
         INSERT INTO job_attempts (id, org_id, job_id, attempt_no, epoch, state, lease_expires_at)
         SELECT '{att}', org_id, id, epoch + 1, epoch + 1, 'RUNNING', now() + interval '10 minutes' FROM jobs WHERE id = '{id}';
         UPDATE jobs SET state = 'RUNNING', current_attempt_id = '{att}', epoch = epoch + 1 WHERE id = '{id}';
         INSERT INTO attempt_placements (attempt_id, node_id, org_id, node_rank, rank_lo, rank_hi, role)
         VALUES ('{att}', '{}', '{}', 0, 0, 0, 'service');", node.as_uuid(), e.org.as_uuid())).await;
    let job: JobRow = sqlx::query_as("SELECT * FROM jobs WHERE id = $1")
        .bind(id)
        .fetch_one(e.core.db.pool())
        .await
        .unwrap();
    let attempt: AttemptRow = sqlx::query_as("SELECT * FROM job_attempts WHERE id = $1")
        .bind(att)
        .fetch_one(e.core.db.pool())
        .await
        .unwrap();
    let placement = Placement {
        node_id: node.as_uuid(),
        roles: vec![],
        cpu_millis: 1000,
        mem_bytes: 1 << 30,
    };
    let mut plan = LaunchPlan::default();
    let db = e.core.db.db();
    let audit = Arc::new(mrl_server::modules::audit::PgAuditSink::new(db.clone()));
    for hook in registry::pipeline(db, &e.core.config, audit).launch {
        if matches!(hook.name(), "builtin_launch" | "provider_admission") {
            if hook.name() == "provider_admission" {
                let wrong = Placement {
                    node_id: Uuid::now_v7(),
                    ..placement.clone()
                };
                assert!(hook
                    .contribute(&job, &attempt, &wrong, &mut plan)
                    .await
                    .is_err());
                assert!(plan
                    .credentials
                    .iter()
                    .all(|c| c.name != "PROVIDER_ADMISSION"));
            }
            hook.contribute(&job, &attempt, &placement, &mut plan)
                .await
                .unwrap();
        }
    }
    let grant = plan
        .credentials
        .into_iter()
        .find(|c| c.name == "PROVIDER_ADMISSION")
        .unwrap();
    let grant = String::from_utf8(grant.value).unwrap();
    assert!(!plan.launch.job_spec_json.contains(&grant));
    Worker {
        attempt: mrl_domain::ids::AttemptId::from_uuid(att),
        grant,
        epoch: attempt.epoch,
    }
}

async fn permit(e: &Env, w: &Worker, call: Uuid, release: bool) -> u16 {
    e.core.call_with(Method::POST, "/api/v1/transfer/provider-permit", &Auth::None,
        Some(json!({"attempt":w.attempt,"epoch":w.epoch,"call":call.simple().to_string(),"release":release})),
        &[("x-mrl-provider-admission", &w.grant)]).await.status
}

async fn submit(
    e: &Env,
    p: &str,
    action: &str,
    node: mrl_domain::ids::NodeId,
) -> mrl_domain::ids::JobId {
    let (path, body) = match action {
        "test" => (
            format!("/api/v1/providers/{p}:test"),
            json!({"node_id":node}),
        ),
        "generate" => (
            format!("/api/v1/providers/{p}:generate"),
            json!({"node_id":node,"use":"synthetic_data","prompts":["hello"]}),
        ),
        _ => {
            let (status, t) = e.call(Method::POST, &format!("/api/v1/projects/{}/feedback/tasks",e.prj), &e.owner,
                    Some(json!({"name":"judge","kind":"pairwise","items":[{"prompt":"q","response_a":"a","response_b":"b"}]}))).await;
            assert_eq!(status, 201, "{t}");
            (
                format!("/api/v1/feedback/tasks/{}:label", t["id"].as_str().unwrap()),
                json!({"node_id":node,"provider_id":p}),
            )
        }
    };
    let (status, job) = e.call(Method::POST, &path, &e.owner, Some(body)).await;
    assert_eq!(status, 202, "{job}");
    job["job_id"].as_str().unwrap().parse().unwrap()
}

async fn settle(e: &Env, w: &Worker, call: Uuid, usage: [u64; 2]) -> u16 {
    e.core.call_with(Method::POST, "/api/v1/transfer/provider-permit", &Auth::None,
        Some(json!({"attempt":w.attempt,"epoch":w.epoch,"call":call.simple().to_string(),"release":true,"usage":usage})),
        &[("x-mrl-provider-admission", &w.grant)]).await.status
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p39_spend_is_reserved_and_settled_once_per_job_across_attempts() {
    let (mut e, _files) = queue_env().await;
    let p = e
        .provider(
            json!({"name":"metered","kind":"local","server":"ollama","model":"m",
        "limits":{"max_spend_usd_per_job":1.0,"price_in_per_mtok":1.0,"price_out_per_mtok":2.0}}),
        )
        .await;
    for action in ["test", "generate", "label"] {
        let node = machine(&e).await;
        let job = submit(&e, &p, action, node).await;
        let first = launch(&e, job, node).await;
        let call = Uuid::now_v7();
        assert_eq!(permit(&e, &first, call, false).await, 204);
        assert_eq!(permit(&e, &first, Uuid::now_v7(), false).await, 402);
        // Reordered releases must neither refund nor double-charge the initial $0.60.
        for input in [600_000, 600_000, 0] {
            assert_eq!(settle(&e, &first, call, [input, 0]).await, 204);
        }
        let cfg = e.core.config.clone();
        e.core = e.core.restart(cfg).await;
        e.core.db.seed("DELETE FROM provider_calls").await;
        let next = launch(&e, job, node).await;
        assert_eq!(settle(&e, &first, call, [0, 0]).await, 403);
        assert_eq!(permit(&e, &next, call, false).await, 402);
        let second = Uuid::now_v7();
        assert_eq!(permit(&e, &next, second, false).await, 204);
        assert_eq!(settle(&e, &next, second, [0, 200_000]).await, 204);
        let last = launch(&e, job, node).await;
        assert_eq!(permit(&e, &last, Uuid::now_v7(), false).await, 402);
    }
    // Crash after admission: neither slot expiry nor a release without usage
    // can establish whether the provider charged for the lost answer.
    let node = machine(&e).await;
    let job = submit(&e, &p, "test", node).await;
    let first = launch(&e, job, node).await;
    let call = Uuid::now_v7();
    assert_eq!(permit(&e, &first, call, false).await, 204);
    assert_eq!(permit(&e, &first, call, true).await, 204);
    e.core.db.seed("DELETE FROM provider_calls").await;
    let cfg = e.core.config.clone();
    e.core = e.core.restart(cfg).await;
    let next = launch(&e, job, node).await;
    assert_eq!(settle(&e, &next, call, [0, 0]).await, 204);
    assert_eq!(permit(&e, &next, Uuid::now_v7(), false).await, 402);
    // A provider with no billable tokens needs no cost evidence, even if
    // the connection dropped. Nor does a provider with no configured cap.
    for (name, limits) in [
        (
            "free",
            json!({"max_spend_usd_per_job":1,"price_in_per_mtok":0,"price_out_per_mtok":0}),
        ),
        (
            "uncapped",
            json!({"price_in_per_mtok":1,"price_out_per_mtok":2}),
        ),
    ] {
        let p = e
            .provider(
                json!({"name":name,"kind":"local","server":"ollama","model":"m","limits":limits}),
            )
            .await;
        let job = submit(&e, &p, "test", node).await;
        let first = launch(&e, job, node).await;
        assert_eq!(permit(&e, &first, Uuid::now_v7(), false).await, 204);
        let next = launch(&e, job, node).await;
        assert_eq!(permit(&e, &next, Uuid::now_v7(), false).await, 204);
    }
    e.core.stop().await;
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p39_provider_jobs_finalize_only_their_current_verified_output() {
    use mrl_server::modules::artifacts::ArtifactsModule;
    use mrl_server::modules::checkpoints::{verifier, CheckpointsModule};
    use mrl_server::modules::jobs::Chains;
    let (e, _files) = queue_env().await;
    let db = e.core.db.db();
    let chains = Chains::registered(db, &e.core.config);
    let service = CheckpointsModule::new(db.clone(), &e.core.config).service();
    let store = ArtifactsModule::new(db.clone(), &e.core.config).store();
    let st = store.org_store(&e.org.to_string()).await.unwrap();
    let p = e
        .provider(json!({"name":"local","kind":"local","server":"ollama","model":"m"}))
        .await;
    let node = machine(&e).await;
    let connected = r#"{"connected":true}"#;
    let answer = r#"{"id":"0","sample":0,"completion":"hello","tokens_in":3,"tokens_out":2}"#;
    for (action, output, fault) in [
        ("test", connected, ""),
        ("generate", answer, ""),
        ("generate", connected, "shape"),
        ("test", answer, "shape"),
        ("test", connected, "stale"),
        ("test", connected, "path"),
        ("generate", answer, "project"),
        ("generate", answer, "subject"),
        ("test", r#"{"connected":false}"#, "negative"),
    ] {
        let job = submit(&e, &p, action, node).await;
        let worker = launch(&e, job, node).await;
        let id = job.as_uuid();
        let attempt = worker.attempt.as_uuid();
        let sha = mrl_storage::sha256_hex(output.as_bytes());
        st.put(
            &st.keys().blob(&sha).unwrap(),
            output.as_bytes().to_vec().into(),
        )
        .await
        .unwrap();
        let path = if fault == "path" {
            "other.jsonl"
        } else {
            "generations.jsonl"
        };
        let project = if fault == "project" {
            ProjectId::new()
        } else {
            e.prj
        };
        let upload = if fault == "stale" {
            Uuid::now_v7()
        } else {
            attempt
        };
        let manifest = json!({"schema_version":"artifact-manifest/v1","kind":"dataset",
            "created_at":"2026-12-01T00:00:00Z","files":[{"path":path,"size":output.len(),
            "sha256":sha,"role":"data","format":"jsonl"}]});
        let artifact = Uuid::now_v7();
        sqlx::query(
            "INSERT INTO artifacts (id,org_id,project_id,name,kind,prefix,manifest,size_bytes,state,created_by,committed_at,files_checked)
             VALUES ($1,$2,$3,$4,'dataset',$5,$6,0,'COMMITTED','system',now(),true)",
        ).bind(artifact).bind(e.org.to_string()).bind(project.to_string()).bind(artifact.to_string())
         .bind(format!("orgs/{}/fixture/{artifact}", e.org)).bind(manifest).execute(db.pool()).await.unwrap();
        if fault == "subject" {
            e.core
                .db
                .seed(&format!(
                    "UPDATE jobs SET subject_ref='{{\"kind\":\"unrelated\"}}' WHERE id='{id}'"
                ))
                .await;
        }
        e.core.db.seed(&format!(
            "UPDATE job_attempts SET state='EXITED_OK' WHERE id='{attempt}';
             UPDATE builtin_jobs SET upload_attempt_id='{upload}',artifact_id='{artifact}' WHERE job_id='{id}';
             UPDATE jobs SET state='FINALIZING' WHERE id='{id}'")).await;
        verifier::finalize(&service, &chains).await.unwrap();
        verifier::finalize(&service, &chains).await.unwrap();
        let (s, result) = e
            .call(Method::GET, &format!("/api/v1/jobs/{job}"), &e.owner, None)
            .await;
        assert_eq!(s, 200, "{result}");
        assert_eq!(
            result["state"],
            if fault.is_empty() {
                "COMPLETED"
            } else {
                "FAILED"
            },
            "{action}/{fault}: {result}"
        );
        assert!(result["finished_at"].is_string());
    }
    assert_eq!(e.core.db.count("feedback_records").await, 0);
    e.core.stop().await;
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p39_attempts_share_concurrency_and_minute_across_nodes_and_restart() {
    let (mut e, _files) = queue_env().await;
    let p = e
        .provider(
            json!({"name":"local","kind":"local","server":"ollama","model":"m",
        "limits":{"max_concurrency":1,"requests_per_minute":2}}),
        )
        .await;
    let mut workers = Vec::new();
    for action in ["test", "generate", "label"] {
        let node = machine(&e).await;
        workers.push(launch(&e, submit(&e, &p, action, node).await, node).await);
    }
    let x = Uuid::now_v7();
    let y = Uuid::now_v7();
    let (a, b) = tokio::join!(
        permit(&e, &workers[0], x, false),
        permit(&e, &workers[1], y, false)
    );
    assert!(matches!((a, b), (204, 429) | (429, 204)), "{a}, {b}");
    let (owner, id) = if a == 204 {
        (&workers[0], x)
    } else {
        (&workers[1], y)
    };
    let wrong = Worker {
        attempt: workers[2].attempt,
        grant: owner.grant.clone(),
        epoch: owner.epoch,
    };
    assert_eq!(permit(&e, &wrong, id, true).await, 403);
    assert_eq!(permit(&e, &workers[2], Uuid::now_v7(), false).await, 429);
    assert_eq!(permit(&e, owner, id, true).await, 204);
    let z = Uuid::now_v7();
    assert_eq!(permit(&e, &workers[2], z, false).await, 204);
    assert_eq!(permit(&e, &workers[2], z, true).await, 204);
    let config = e.core.config.clone();
    e.core = e.core.restart(config).await;
    assert_eq!(permit(&e, owner, Uuid::now_v7(), false).await, 429);
    e.core
        .db
        .seed("UPDATE provider_calls SET admitted_at = now() - interval '61 seconds'")
        .await;
    assert_eq!(permit(&e, owner, Uuid::now_v7(), false).await, 204);
    // A dead worker holds only its unexpired concurrency lease. A live request
    // must still spend the remaining minute debit after that lease expires.
    assert_eq!(permit(&e, &workers[2], Uuid::now_v7(), false).await, 429);
    e.core
        .db
        .seed("UPDATE provider_calls SET active_until = now() - interval '1 second'")
        .await;
    assert_eq!(permit(&e, &workers[2], Uuid::now_v7(), false).await, 204);
    e.core.db.seed("UPDATE jobs SET state = 'CANCELLING'").await;
    assert_eq!(permit(&e, owner, Uuid::now_v7(), false).await, 403);
    e.core
        .db
        .seed("UPDATE jobs SET state = 'RUNNING', epoch = epoch + 1")
        .await;
    assert_eq!(permit(&e, owner, Uuid::now_v7(), false).await, 403);
    e.core.stop().await;
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p39_team_retires_pending_solo_commands_before_resolving_keys() {
    use mrl_server::modules::{
        artifacts::ArtifactsModule,
        feedback::{label, Feedback},
        providers::ProvidersModule,
    };
    let (e, _files) = queue_env().await;
    let (p, task, run) = (Uuid::now_v7(), Uuid::now_v7(), Uuid::now_v7());
    let (org, project) = (e.org.as_uuid(), e.prj.as_uuid());
    e.core
        .db
        .seed(&format!(
            "INSERT INTO ai_providers (id, org_id, project_id, name, kind, open_weight,
             secret_id, limits, command, created_by)
         VALUES ('{p}','{org}','{project}','cmd','custom_command',true,'{}','{{}}',
                 '{{\"program\":\"/unavailable\"}}','solo');
         INSERT INTO feedback_tasks (id, org_id, project_id, name, kind, config, created_by)
         VALUES ('{task}', '{org}', '{project}', 'pairs','pairwise','{{}}','solo');
         INSERT INTO feedback_labelings (id, org_id, task_id, provider_id, item_ids,
             provider_revision, guideline_version, state, created_by)
         VALUES ('{run}','{org}','{task}','{p}','{{}}',0,1,'RUNNING','solo');",
            Uuid::now_v7()
        ))
        .await;
    let db = e.core.db.db().clone();
    let svc = Feedback {
        mode: Mode::Team,
        store: ArtifactsModule::new(db.clone(), &e.core.config).store(),
        providers: ProvidersModule::new(db.clone(), &e.core.config).shared(),
        db,
    };
    assert!(label::step(&svc, None).await.unwrap());
    assert!(!label::step(&svc, None).await.unwrap());
    let state: (String, String, bool) = sqlx::query_as(
        "SELECT state, reason->>'code', finished_at IS NOT NULL FROM feedback_labelings WHERE id=$1")
        .bind(run).fetch_one(e.core.db.pool()).await.unwrap();
    assert_eq!(state, ("FAILED".into(), "MRL-STATE-391".into(), true));
    let path = format!(
        "/api/v1/providers/{}:test",
        mrl_server::modules::providers::provider_id_text(p)
    );
    let (status, body) = e.call(Method::POST, &path, &e.owner, None).await;
    assert_eq!(
        (status, body["code"].as_str()),
        (409, Some("MRL-STATE-391"))
    );
    e.core.stop().await;
}
