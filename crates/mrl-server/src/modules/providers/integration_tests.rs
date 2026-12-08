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
    // The test reads the key, then fails at the address (a team core never calls a private
    // one): its report names no key.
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
        assert_eq!(s, 200, "{m} {p}: {v}");
        bodies.push(v.to_string());
    }
    let report = serde_json::from_str::<Value>(&bodies[bodies.len() - 5]).unwrap();
    assert_eq!(
        (report["ok"].as_bool(), report["code"].as_str()),
        (Some(false), Some("MRL-LINK-390"))
    );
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
