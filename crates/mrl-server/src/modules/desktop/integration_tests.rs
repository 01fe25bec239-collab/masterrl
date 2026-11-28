//! P30 desktop module tests against a real PostgreSQL (`just test-integration`).
//! Compiled into mrl-testkit (`p30_desktop`).

use crate::pg::TestDb;
use crate::server::{TestServer, TEST_SECRET};
use crate::supabase::core::{config, Auth, CoreServer};
use crate::supabase::MockSupabase;
use async_trait::async_trait;
use axum::body::Body;
use axum::http::Method;
use mrl_server::config::Mode;
use mrl_server::modules::checkpoints::service::EmergencyOutcome;
use mrl_server::modules::desktop::doctor::DoctorSource;
use mrl_server::modules::desktop::update::EmergencyCheckpoints;
use mrl_server::modules::desktop::DesktopModule;
use mrl_server::seams::LAUNCH_SECRET_HEADER;
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use uuid::Uuid;

async fn solo(sb: &MockSupabase) -> CoreServer {
    CoreServer::start(Mode::Solo, sb, TestDb::new().await, Arc::default()).await
}

async fn audits(core: &CoreServer, action: &str) -> i64 {
    sqlx::query_scalar("SELECT count(*) FROM audit_events WHERE action = $1")
        .bind(action)
        .fetch_one(core.db.pool())
        .await
        .unwrap_or_else(|e| panic!("{e}"))
}

#[tokio::test]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn onboarding_moves_through_its_steps_and_stays_done() {
    let sb = MockSupabase::start().await;
    let core = solo(&sb).await;
    let state = core
        .call(Method::GET, "/api/v1/desktop/state", &Auth::Launch, None)
        .await;
    assert_eq!(state.status, 200, "{}", state.text());
    assert_eq!(state.json()["onboarding"]["step"], "welcome");
    assert_eq!(state.json()["onboarding"]["completed_at"], Value::Null);
    assert_eq!(state.json()["bundled_database"], false);

    let put = |step: &'static str| {
        let core = &core;
        async move {
            core.call(
                Method::PUT,
                "/api/v1/desktop/onboarding",
                &Auth::Launch,
                Some(json!({ "step": step })),
            )
            .await
        }
    };
    let r = put("restore").await;
    assert_eq!(
        (r.status, r.json()["step"].as_str()),
        (200, Some("restore"))
    );
    let done = put("done").await;
    let finished = done.json()["completed_at"].clone();
    assert!(finished.is_string(), "{}", done.text());
    // Going back to a step later never brings first-run back.
    let again = put("check").await;
    assert_eq!(again.json()["completed_at"], finished);
    assert_eq!(again.json()["step"], "done");
    let bad = put("nowhere").await;
    assert_eq!(
        (bad.status, bad.json()["errors"][0]["path"].as_str()),
        (422, Some("/step"))
    );
    assert_eq!(audits(&core, "desktop.onboarding").await, 2);
    // Survives a restart of the core.
    let core = core.restart(config(Mode::Solo, &sb)).await;
    let state = core
        .call(Method::GET, "/api/v1/desktop/state", &Auth::Launch, None)
        .await;
    assert_eq!(state.json()["onboarding"]["completed_at"], finished);
    core.stop().await;
}

#[tokio::test]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn a_team_core_refuses_desktop_routes() {
    let sb = MockSupabase::start().await;
    let core = solo(&sb).await;
    let core = core.restart(config(Mode::Team, &sb)).await;
    let owner = crate::supabase::MockUser::new("owner@example.com", "Owner");
    let jwt = sb.access_token(&owner, 600);
    let r = core
        .call(
            Method::GET,
            "/api/v1/desktop/state",
            &Auth::Bearer(jwt),
            None,
        )
        .await;
    // A first-seen person has no role yet: refused before the mode matters.
    assert_eq!(r.status, 403, "{}", r.text());
    core.stop().await;
}

async fn personal_org(core: &CoreServer) -> Uuid {
    sqlx::query_scalar("SELECT id FROM organizations WHERE kind = 'personal' LIMIT 1")
        .fetch_one(core.db.pool())
        .await
        .unwrap_or_else(|e| panic!("{e}"))
}

async fn job(core: &CoreServer, org: Uuid, state: &str) -> Uuid {
    let id = Uuid::now_v7();
    sqlx::query(
        "INSERT INTO jobs (id, org_id, project_id, kind, state, resource_request, retry_policy,
                           created_by, started_at)
         VALUES ($1, $2, $3, 'DATA_PREP', $4, '{}', '{}', 'local-owner', now())",
    )
    .bind(id)
    .bind(org)
    .bind(Uuid::now_v7())
    .bind(state)
    .execute(core.db.pool())
    .await
    .unwrap_or_else(|e| panic!("{e}"));
    id
}

async fn set_state(core: &CoreServer, id: Uuid, state: &str) {
    sqlx::query(
        "WITH changed AS (
           UPDATE jobs SET state = $2, state_version = state_version + 1, updated_at = now()
            WHERE id = $1 RETURNING *
         )
         INSERT INTO outbox_events (event_id, org_id, aggregate_kind, aggregate_id, aggregate_seq, type, payload)
         SELECT gen_random_uuid(), org_id, 'job', id, state_version, 'job.test', jsonb_build_object('to', state)
           FROM changed",
    )
    .bind(id)
    .bind(state)
    .execute(core.db.pool())
    .await
    .unwrap_or_else(|e| panic!("{e}"));
}

async fn activity(core: &CoreServer, since: Option<&str>) -> Value {
    let path = match since {
        Some(s) => format!(
            "/api/v1/desktop/activity?since={}",
            s.replace('+', "%2B").replace(':', "%3A")
        ),
        None => "/api/v1/desktop/activity".to_owned(),
    };
    let r = core.call(Method::GET, &path, &Auth::Launch, None).await;
    assert_eq!(r.status, 200, "{}", r.text());
    r.json()
}

#[tokio::test]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn activity_shows_running_jobs_and_each_change_after_the_cursor() {
    let sb = MockSupabase::start().await;
    let core = solo(&sb).await;
    let org = personal_org(&core).await;
    let first = activity(&core, None).await;
    assert_eq!(first["training_active"], false);
    assert_eq!(first["running"], json!([]));

    let a = job(&core, org, "RUNNING").await;
    let b = job(&core, org, "ALLOCATING").await;
    let now = activity(&core, first["cursor"].as_str()).await;
    assert_eq!(
        now["training_active"], true,
        "a running job keeps the computer awake"
    );
    assert_eq!(now["running"].as_array().map(Vec::len), Some(2));
    assert_eq!(now["running"][0]["name"], "data prep job");

    set_state(&core, a, "PAUSED").await;
    set_state(&core, a, "RUNNING").await;
    set_state(&core, a, "COMPLETED").await;
    set_state(&core, b, "FAILED").await;
    let after = activity(&core, now["cursor"].as_str()).await;
    let changes: Vec<(String, String)> = after["changes"]
        .as_array()
        .unwrap_or_else(|| panic!("no changes"))
        .iter()
        .map(|c| {
            (
                c["job_id"].as_str().unwrap_or_default().to_owned(),
                c["state"].as_str().unwrap_or_default().to_owned(),
            )
        })
        .collect();
    assert_eq!(changes.len(), 3, "{after}");
    assert!(changes.iter().any(|(_, s)| s == "PAUSED"));
    assert!(changes.iter().any(|(_, s)| s == "COMPLETED"));
    assert!(changes.iter().any(|(_, s)| s == "FAILED"));
    assert_eq!(after["training_active"], false);
    // A replayed cursor answers the same changes again (the app shows each once).
    let replay = activity(&core, now["cursor"].as_str()).await;
    assert_eq!(replay["changes"], after["changes"]);
    let bad = core
        .call(
            Method::GET,
            "/api/v1/desktop/activity?since=yesterday",
            &Auth::Launch,
            None,
        )
        .await;
    assert_eq!(
        (bad.status, bad.json()["code"].as_str()),
        (400, Some("MRL-VAL-005"))
    );
    core.stop().await;
}

#[tokio::test]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn backups_need_the_bundled_database() {
    let sb = MockSupabase::start().await;
    let core = solo(&sb).await;
    let list = core
        .call(Method::GET, "/api/v1/desktop/backups", &Auth::Launch, None)
        .await;
    assert_eq!(list.status, 200);
    assert_eq!(
        list.json(),
        json!({"available": false, "folder": null, "items": []})
    );
    for path in [
        "/api/v1/desktop/backups",
        "/api/v1/desktop/backups/masterrl-20261127T093000123Z-daily.dump/restore",
    ] {
        let r = core
            .call(Method::POST, path, &Auth::Launch, Some(json!({})))
            .await;
        assert_eq!(
            (r.status, r.json()["code"].as_str()),
            (409, Some("MRL-ENV-300")),
            "{path}"
        );
    }
    let prep = core
        .call(
            Method::POST,
            "/api/v1/desktop/update/prepare",
            &Auth::Launch,
            None,
        )
        .await;
    assert_eq!(
        (prep.status, prep.json()["code"].as_str()),
        (409, Some("MRL-ENV-300"))
    );
    assert_eq!(audits(&core, "desktop.prepare_update").await, 0);
    core.stop().await;
}

#[tokio::test]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn the_computer_check_reads_the_agent_settings_it_is_given() {
    let sb = MockSupabase::start().await;
    let dir = tempfile::tempdir().unwrap_or_else(|e| panic!("{e}"));
    let file = dir.path().join("agent.toml");
    std::fs::write(
        &file,
        format!(
            "state_dir = {:?}\n",
            dir.path().join("state").to_string_lossy()
        ),
    )
    .unwrap_or_else(|e| panic!("{e}"));
    let mut c = config(Mode::Solo, &sb);
    c.desktop.agent_config = Some(file.clone());
    let core = CoreServer::try_start(c.clone(), TestDb::new().await, Arc::default())
        .await
        .unwrap_or_else(|e| panic!("{}", e.explain()));
    let r = core
        .call(Method::POST, "/api/v1/desktop/doctor", &Auth::Launch, None)
        .await;
    assert_eq!(r.status, 200, "{}", r.text());
    assert!(r.json()["checks"].as_array().is_some_and(|c| !c.is_empty()));
    assert!(r.json()["platform"].is_string());
    std::fs::write(&file, "state_dir = [").unwrap_or_else(|e| panic!("{e}"));
    let broken = core
        .call(Method::POST, "/api/v1/desktop/doctor", &Auth::Launch, None)
        .await;
    assert_eq!(
        (broken.status, broken.json()["code"].as_str()),
        (503, Some("MRL-ENV-301"))
    );
    core.stop().await;
}

/// Answers every emergency checkpoint request from a script, and records them.
struct ScriptedCheckpoints {
    asked: Mutex<Vec<(Uuid, String)>>,
    answer: fn(usize) -> Result<EmergencyOutcome, String>,
}

#[async_trait]
impl EmergencyCheckpoints for ScriptedCheckpoints {
    async fn checkpoint(
        &self,
        job: Uuid,
        reason: &str,
        _deadline: Duration,
    ) -> Result<EmergencyOutcome, String> {
        let n = {
            let mut asked = self.asked.lock().unwrap_or_else(|p| p.into_inner());
            asked.push((job, reason.to_owned()));
            asked.len() - 1
        };
        (self.answer)(n)
    }
}

struct NoDoctor;

#[async_trait]
impl DoctorSource for NoDoctor {
    async fn run(&self) -> Result<mrl_agent::doctor::DoctorReport, String> {
        Err("not used here".into())
    }
}

#[tokio::test]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn an_update_checkpoints_every_running_job_first() {
    use mrl_server::pgbundle::{BundleOptions, FileSecretStore, PgBinaries, PgBundle};
    let bin = std::env::var_os("MRL_TEST_PG_BIN").map(std::path::PathBuf::from);
    let bins = PgBinaries::locate(bin.as_deref())
        .await
        .expect("PostgreSQL binaries");
    let dir = tempfile::tempdir().expect("bundle directory");
    let bundle = PgBundle::start(BundleOptions {
        data_dir: dir.path().join("data"),
        binaries: bins,
        previous: None,
        backups_keep: 7,
        secrets: Arc::new(FileSecretStore::new(dir.path().join("secrets"))),
    })
    .await
    .expect("start bundled database");
    let db = mrl_server::db::Db::connect_lazy(
        &mrl_server::config::DatabaseConfig::default(),
        bundle.connect_options(),
    )
    .with_backups(bundle.backups());
    mrl_server::db::migrate::apply(&db)
        .await
        .expect("migrate bundled database");
    let org = Uuid::now_v7();
    let mut running = Vec::new();
    for state in ["RUNNING", "RUNNING", "QUEUED"] {
        let id = Uuid::now_v7();
        sqlx::query(
            "INSERT INTO jobs (id, org_id, project_id, kind, state, resource_request,
                               retry_policy, created_by)
             VALUES ($1, $2, $3, 'DATA_PREP', $4, '{}', '{}', 'local-owner')",
        )
        .bind(id)
        .bind(org)
        .bind(Uuid::now_v7())
        .bind(state)
        .execute(db.pool())
        .await
        .unwrap_or_else(|e| panic!("{e}"));
        if state == "RUNNING" {
            running.push(id);
        }
    }
    let script = Arc::new(ScriptedCheckpoints {
        asked: Mutex::new(Vec::new()),
        answer: |n| match n {
            0 => Ok(EmergencyOutcome::Committed(Uuid::now_v7())),
            _ => Ok(EmergencyOutcome::TimedOut),
        },
    });
    let config = mrl_server::Config::default();
    let module = DesktopModule::with_parts(db.clone(), &config, Arc::new(NoDoctor), script.clone());
    let server = TestServer::solo(vec![Box::new(module)]).await;
    let r = server
        .request(
            Method::POST,
            "/api/v1/desktop/update/prepare",
            &[(LAUNCH_SECRET_HEADER, TEST_SECRET)],
            Body::empty(),
        )
        .await;
    assert_eq!(r.status, 200, "{}", r.text());
    let mut asked: Vec<Uuid> = script
        .asked
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .iter()
        .map(|(j, why)| {
            assert_eq!(why, "app update");
            *j
        })
        .collect();
    asked.sort();
    running.sort();
    assert_eq!(asked, running, "only running jobs are asked");
    let outcomes: Vec<&str> = r.json()["checkpoints"]
        .as_array()
        .unwrap_or_else(|| panic!("no checkpoints"))
        .iter()
        .filter_map(|c| c["outcome"].as_str())
        .map(|s| {
            if s == "committed" {
                "committed"
            } else {
                "timed_out"
            }
        })
        .collect();
    assert_eq!(outcomes.len(), 2);
    assert!(outcomes.contains(&"committed") && outcomes.contains(&"timed_out"));
    // A slow checkpoint doesn't block the update: training goes on through it.
    assert_eq!(r.json()["ready"], true);
    assert!(r.json()["backup"]
        .as_str()
        .is_some_and(|name| name.ends_with("-before-update.dump")));
    server
        .shutdown()
        .await
        .unwrap_or_else(|e| panic!("{}", e.explain()));
    db.pool().close().await;
    bundle.stop().await.expect("stop bundled database");
}

#[tokio::test]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn activity_cursor_pages_events_with_equal_timestamps() {
    let sb = MockSupabase::start().await;
    let core = solo(&sb).await;
    let org = personal_org(&core).await;
    let id = job(&core, org, "RUNNING").await;
    let initial = activity(&core, None).await;
    sqlx::query(
        r#"INSERT INTO outbox_events (event_id, org_id, aggregate_kind, aggregate_id, aggregate_seq, type, payload)
         SELECT gen_random_uuid(), $1, 'job', $2, n, 'job.test', '{"to":"PAUSED"}'::jsonb
         FROM generate_series(1, 51) n"#,
    )
    .bind(org).bind(id).execute(core.db.pool()).await.expect("insert job transitions");
    let page1 = activity(&core, initial["cursor"].as_str()).await;
    let page2 = activity(&core, page1["cursor"].as_str()).await;
    let page3 = activity(&core, page2["cursor"].as_str()).await;
    assert_eq!(page1["changes"].as_array().map(Vec::len), Some(50));
    assert_eq!(page2["changes"].as_array().map(Vec::len), Some(1));
    assert_eq!(page2["changes"][0]["state_version"], 51);
    assert_eq!(page3["changes"], json!([]));
    core.stop().await;
}

#[tokio::test]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn a_cli_token_cannot_act_as_the_desktop_owner() {
    let sb = MockSupabase::start().await;
    let core = solo(&sb).await;
    let r = core
        .call(
            Method::POST,
            "/api/v1/auth/tokens",
            &Auth::Launch,
            Some(json!({"name": "CLI owner", "scopes": ["*"]})),
        )
        .await;
    assert_eq!(r.status, 201, "{}", r.text());
    let token = Auth::Bearer(r.json()["token"].as_str().expect("test token").to_owned());
    let routes = [
        (Method::GET, "state"),
        (Method::PUT, "onboarding"),
        (Method::POST, "doctor"),
        (Method::GET, "activity"),
        (Method::GET, "backups"),
        (Method::POST, "backups"),
        (Method::POST, "backups/test.dump/restore"),
        (Method::POST, "update/prepare"),
    ];
    for (method, route) in routes {
        let body = (method == Method::PUT).then(|| json!({"step": "done"}));
        let r = core
            .call(method, &format!("/api/v1/desktop/{route}"), &token, body)
            .await;
        assert_eq!(r.status, 403, "{route}: {}", r.text());
    }
    core.stop().await;
}

/// Holds every emergency checkpoint until `open` is notified (keeps the desktop lock taken).
struct GatedCheckpoints {
    entered: tokio::sync::Notify,
    open: tokio::sync::Notify,
}

#[async_trait]
impl EmergencyCheckpoints for GatedCheckpoints {
    async fn checkpoint(
        &self,
        _job: Uuid,
        _reason: &str,
        _deadline: Duration,
    ) -> Result<EmergencyOutcome, String> {
        self.entered.notify_one();
        self.open.notified().await;
        Ok(EmergencyOutcome::TimedOut)
    }
}

#[tokio::test]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn a_busy_answer_clears_and_a_retried_operation_runs_once() {
    use mrl_server::pgbundle::{BundleOptions, FileSecretStore, PgBinaries, PgBundle};
    let bin = std::env::var_os("MRL_TEST_PG_BIN").map(std::path::PathBuf::from);
    let bins = PgBinaries::locate(bin.as_deref())
        .await
        .expect("PostgreSQL binaries");
    let dir = tempfile::tempdir().expect("bundle directory");
    let bundle = PgBundle::start(BundleOptions {
        data_dir: dir.path().join("data"),
        binaries: bins,
        previous: None,
        backups_keep: 20,
        secrets: Arc::new(FileSecretStore::new(dir.path().join("secrets"))),
    })
    .await
    .expect("start bundled database");
    let db = mrl_server::db::Db::connect_lazy(
        &mrl_server::config::DatabaseConfig::default(),
        bundle.connect_options(),
    )
    .with_backups(bundle.backups());
    mrl_server::db::migrate::apply(&db)
        .await
        .expect("migrate bundled database");
    sqlx::query(
        "INSERT INTO jobs (id, org_id, project_id, kind, state, resource_request,
                           retry_policy, created_by)
         VALUES ($1, $2, $3, 'DATA_PREP', 'RUNNING', '{}', '{}', 'local-owner')",
    )
    .bind(Uuid::now_v7())
    .bind(Uuid::now_v7())
    .bind(Uuid::now_v7())
    .execute(db.pool())
    .await
    .unwrap_or_else(|e| panic!("{e}"));
    let gate = Arc::new(GatedCheckpoints {
        entered: tokio::sync::Notify::new(),
        open: tokio::sync::Notify::new(),
    });
    let config = mrl_server::Config::default();
    let module = DesktopModule::with_parts(db.clone(), &config, Arc::new(NoDoctor), gate.clone());
    let server = TestServer::solo(vec![Box::new(module)]).await;
    let post = |path: &'static str, key: &'static str| {
        let server = &server;
        async move {
            server
                .request(
                    Method::POST,
                    path,
                    &[
                        (LAUNCH_SECRET_HEADER, TEST_SECRET),
                        ("idempotency-key", key),
                    ],
                    Body::empty(),
                )
                .await
        }
    };
    let manual = || {
        bundle
            .backups()
            .list()
            .unwrap_or_else(|e| panic!("{e}"))
            .iter()
            .filter(|f| f.to_string_lossy().ends_with("-manual.dump"))
            .count()
    };

    // 1. An update preparation holds the lock: "Back up now" answers busy, with its key.
    let (update, busy) = tokio::join!(post("/api/v1/desktop/update/prepare", "update-1"), async {
        gate.entered.notified().await;
        let busy = post("/api/v1/desktop/backups", "backup-1").await;
        gate.open.notify_one();
        busy
    });
    assert_eq!(update.status, 200, "{}", update.text());
    assert_eq!(
        (busy.status, busy.json()["code"].as_str()),
        (409, Some("MRL-CONFLICT-300"))
    );
    // The lock is free again: the same key now makes the backup instead of replaying the 409.
    let made = post("/api/v1/desktop/backups", "backup-1").await;
    assert_eq!(made.status, 201, "{}", made.text());
    // 2. The reply was lost: the same key answers the same backup and makes no second one.
    let again = post("/api/v1/desktop/backups", "backup-1").await;
    assert_eq!(again.status, 201, "{}", again.text());
    assert_eq!(again.json()["name"], made.json()["name"]);
    assert_eq!(manual(), 1, "one backup for one operation");
    // 3. A new install attempt (new key) checkpoints and backs up again; a lost reply to it
    // (same key) replays that attempt.
    let (fresh, ()) = tokio::join!(post("/api/v1/desktop/update/prepare", "update-2"), async {
        gate.entered.notified().await;
        gate.open.notify_one();
    });
    assert_eq!(fresh.status, 200, "{}", fresh.text());
    assert_ne!(fresh.json()["backup"], update.json()["backup"]);
    let replayed = post("/api/v1/desktop/update/prepare", "update-2").await;
    assert_eq!(replayed.json()["backup"], fresh.json()["backup"]);
    server
        .shutdown()
        .await
        .unwrap_or_else(|e| panic!("{}", e.explain()));
    db.pool().close().await;
    bundle.stop().await.expect("stop bundled database");
}

#[tokio::test]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn saved_preferences_keep_a_team_added_meanwhile_locally_and_in_the_copy() {
    let sb = MockSupabase::start().await;
    let core = solo(&sb).await;
    assert_eq!(core.sign_in(&sb, &Auth::Launch, false).await.status, 200);
    let passphrase = "correct horse battery staple";
    let setup = core
        .call(
            Method::POST,
            "/api/v1/sync/setup",
            &Auth::Launch,
            Some(json!({ "passphrase": passphrase })),
        )
        .await;
    assert_eq!(setup.status, 200, "{}", setup.text());
    // The app's window opened before this: whatever it read then, a team is added now.
    let team = json!({"name": "Lab", "address": "https://lab.example:8443", "role": "researcher"});
    let joined = core
        .call(
            Method::PUT,
            "/api/v1/sync/profile",
            &Auth::Launch,
            Some(json!({
                "schema": "setup-profile/v1",
                "preferences": {"theme": "dark", "units": "metric"},
                "team_memberships": [team],
            })),
        )
        .await;
    assert_eq!(joined.status, 200, "{}", joined.text());
    let save = |prefs: Value| {
        let core = &core;
        async move {
            core.call(
                Method::PUT,
                "/api/v1/desktop/setup-preferences",
                &Auth::Launch,
                Some(prefs),
            )
            .await
        }
    };
    let saved = save(json!({"theme": "light", "mode": "advanced"})).await;
    assert_eq!(saved.status, 200, "{}", saved.text());
    assert_eq!(saved.json(), json!({"theme": "light", "mode": "advanced"}));
    let bad = save(json!({"theme": "neon"})).await;
    assert_eq!(
        (bad.status, bad.json()["errors"][0]["path"].as_str()),
        (422, Some("/theme"))
    );
    let push = |op: &'static str| {
        let core = &core;
        async move {
            core.call(
                Method::POST,
                "/api/v1/sync/push",
                &Auth::Launch,
                Some(json!({ "op_id": op })),
            )
            .await
        }
    };
    let op = "0193f3c4-0000-7000-8000-000000000301";
    let pushed = push(op).await;
    assert_eq!(pushed.status, 200, "{}", pushed.text());
    // The same save retried (its reply lost) adds no second copy.
    let again = push(op).await;
    assert_eq!(again.json()["version"], pushed.json()["version"]);
    assert_eq!(again.json()["copies"], pushed.json()["copies"]);

    let expect = |p: &Value| {
        assert_eq!(p["team_memberships"], json!([team]), "{p}");
        assert_eq!(
            p["preferences"],
            json!({"theme": "light", "mode": "advanced", "units": "metric"}),
            "{p}"
        );
    };
    let local = core
        .call(Method::GET, "/api/v1/sync/profile", &Auth::Launch, None)
        .await;
    expect(&local.json());
    let restored = core
        .call(
            Method::POST,
            "/api/v1/sync/restore",
            &Auth::Launch,
            Some(json!({ "passphrase": passphrase })),
        )
        .await;
    assert_eq!(restored.status, 200, "{}", restored.text());
    assert_eq!(restored.json()["version"], pushed.json()["version"]);
    expect(&restored.json()["profile"]);
    assert_eq!(audits(&core, "desktop.preferences").await, 1);
    core.stop().await;
}

/// Changes a job's state and writes its outbox event inside `tx`, left open.
async fn set_state_in(tx: &mut sqlx::PgConnection, id: Uuid, state: &str) {
    sqlx::query(
        "WITH changed AS (
           UPDATE jobs SET state = $2, state_version = state_version + 1, updated_at = now()
            WHERE id = $1 RETURNING *
         )
         INSERT INTO outbox_events (event_id, org_id, aggregate_kind, aggregate_id, aggregate_seq, type, payload)
         SELECT gen_random_uuid(), org_id, 'job', id, state_version, 'job.test', jsonb_build_object('to', state)
           FROM changed",
    )
    .bind(id)
    .bind(state)
    .execute(tx)
    .await
    .unwrap_or_else(|e| panic!("{e}"));
}

/// Follows the cursor until a call lists nothing new; returns `(job_id, state_version)` of
/// every change listed, in order, and the last cursor.
async fn drain(core: &CoreServer, cursor: &str) -> (Vec<(String, i64)>, String) {
    let mut seen = Vec::new();
    let mut cursor = cursor.to_owned();
    for _ in 0..20 {
        let a = activity(core, Some(&cursor)).await;
        let page: Vec<(String, i64)> = a["changes"]
            .as_array()
            .unwrap_or_else(|| panic!("no changes in {a}"))
            .iter()
            .map(|c| {
                (
                    c["job_id"].as_str().unwrap_or_default().to_owned(),
                    c["state_version"].as_i64().unwrap_or_default(),
                )
            })
            .collect();
        cursor = a["cursor"].as_str().unwrap_or_default().to_owned();
        if page.is_empty() {
            return (seen, cursor);
        }
        seen.extend(page);
    }
    panic!("the cursor never settled")
}

#[tokio::test]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn activity_lists_committed_events_while_older_transactions_stay_open() {
    let sb = MockSupabase::start().await;
    let core = solo(&sb).await;
    let org = personal_org(&core).await;
    let (a, b) = (
        job(&core, org, "RUNNING").await,
        job(&core, org, "RUNNING").await,
    );
    let start = activity(&core, None).await["cursor"]
        .as_str()
        .unwrap_or_default()
        .to_owned();
    let jid = |u: Uuid| mrl_domain::ids::JobId::from_uuid(u).to_string();

    // An unrelated transaction stays open (it holds back the oldest-open-transaction mark).
    // Its own connection, so it outlives the core's restart below.
    let mut unrelated = {
        use sqlx::Connection;
        sqlx::PgConnection::connect_with(&core.db.pool().connect_options())
            .await
            .expect("connect")
    };
    sqlx::raw_sql("BEGIN; SELECT pg_current_xact_id();")
        .execute(&mut unrelated)
        .await
        .expect("take an xid");
    // Order 1: an older transaction writes a job event; a newer one commits first.
    let mut older = core.db.pool().begin().await.expect("begin");
    set_state_in(&mut older, a, "PAUSED").await;
    set_state(&core, b, "PAUSED").await;
    let (first, cursor) = drain(&core, &start).await;
    assert_eq!(
        first,
        vec![(jid(b), 1)],
        "the committed event is not held back"
    );
    older.commit().await.expect("commit");
    let (second, cursor) = drain(&core, &cursor).await;
    assert_eq!(
        second,
        vec![(jid(a), 1)],
        "the older one comes when it commits"
    );

    // Order 2: the older transaction commits first, then the newer one.
    let mut older = core.db.pool().begin().await.expect("begin");
    set_state_in(&mut older, a, "COMPLETED").await;
    let mut newer = core.db.pool().begin().await.expect("begin");
    set_state_in(&mut newer, b, "COMPLETED").await;
    older.commit().await.expect("commit");
    let (third, cursor) = drain(&core, &cursor).await;
    assert_eq!(third, vec![(jid(a), 2)]);
    newer.commit().await.expect("commit");
    let (fourth, cursor) = drain(&core, &cursor).await;
    assert_eq!(fourth, vec![(jid(b), 2)]);

    // More than a page, in several transactions, while the unrelated one is still open.
    let c = job(&core, org, "RUNNING").await;
    for _ in 0..3 {
        sqlx::query(
            r#"INSERT INTO outbox_events (event_id, org_id, aggregate_kind, aggregate_id, aggregate_seq, type, payload)
               SELECT gen_random_uuid(), $1, 'job', $2, n, 'job.test', '{"to":"PAUSED"}'::jsonb
                 FROM generate_series(
                   (SELECT COALESCE(max(aggregate_seq), 0) + 1 FROM outbox_events WHERE aggregate_id = $2),
                   (SELECT COALESCE(max(aggregate_seq), 0) + 40 FROM outbox_events WHERE aggregate_id = $2)) n"#,
        )
        .bind(org)
        .bind(c)
        .execute(core.db.pool())
        .await
        .expect("insert job events");
    }
    let page = activity(&core, Some(&cursor)).await;
    assert_eq!(page["changes"].as_array().map(Vec::len), Some(50));
    // The reply is lost: the same cursor answers the same page again.
    let again = activity(&core, Some(&cursor)).await;
    assert_eq!(again["changes"], page["changes"]);
    // The core restarts in the middle of the pages; the app goes on with its cursor.
    let core = core.restart(config(Mode::Solo, &sb)).await;
    let (rest, cursor) = drain(&core, &cursor).await;
    assert_eq!(rest.len(), 120, "each event once");
    let versions: Vec<i64> = rest.iter().map(|(_, v)| *v).collect();
    assert_eq!(versions, (1..=120).collect::<Vec<_>>());
    sqlx::raw_sql("COMMIT")
        .execute(&mut unrelated)
        .await
        .expect("commit");
    let (none, _) = drain(&core, &cursor).await;
    assert_eq!(none, vec![]);
    core.stop().await;
}
