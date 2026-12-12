//! CPU-only team scenarios through the production router and real PostgreSQL.
use crate::{
    pg::TestDb,
    server::TestResponse,
    supabase::{
        core::{config, Auth, CoreServer},
        MockSupabase, MockUser,
    },
};
use axum::http::Method;
use mrl_domain::{
    ids::{ExperimentId, JobId, NodeId, OrgId, ProjectId, RunId, UserId},
    resources::ReservationOwner,
};
use mrl_server::{
    modules::{
        checkpoints::service::EmergencyOutcome,
        desktop::update::EmergencyCheckpoints,
        jobs::JobRow,
        policy::{MemberLimits, Preemption},
        scheduler::{
            pipeline::{Admission, AdmissionPolicy, PoolInfo, QueuedJob},
            reservations::{self, NewReservation},
        },
        team::Bootstrap,
    },
    Mode,
};
use serde_json::{json, Value};
use std::{sync::Arc, time::Duration};
use uuid::Uuid;

struct Lab {
    core: CoreServer,
    owner: Auth,
    sb: MockSupabase,
    org: OrgId,
    address: String,
    user: UserId,
}
impl Lab {
    async fn new() -> Self {
        let sb = MockSupabase::start().await;
        let mut cfg = config(Mode::Team, &sb);
        cfg.server.roles = vec![mrl_server::config::Role::Api];
        cfg.team.bootstrap = Some(Bootstrap {
            owner: sb.user().id.to_string(),
            name: "Lab".into(),
            address: "https://lab.example".into(),
            transport: "lan".into(),
        });
        let core = CoreServer::try_start(cfg, TestDb::new().await, Arc::default())
            .await
            .unwrap_or_else(|e| panic!("{}", e.explain()));
        let address = format!("http://{}", core.server.api());
        sqlx::query("UPDATE team_settings SET address=$1")
            .bind(&address)
            .execute(core.db.pool())
            .await
            .unwrap();
        let owner = Auth::Bearer(sb.access_token(&sb.user(), 600));
        let me = core
            .call(
                Method::POST,
                "/api/v1/team/join",
                &owner,
                Some(json!({"address":address})),
            )
            .await;
        assert_eq!(me.status, 200, "{}", me.text());
        let org = me.json()["org"].as_str().unwrap().parse().unwrap();
        let user = me.json()["user"].as_str().unwrap().parse().unwrap();
        Self {
            core,
            owner,
            sb,
            org,
            address,
            user,
        }
    }
    async fn change(&self, b: Value) -> TestResponse {
        self.core
            .call(
                Method::POST,
                &format!("/api/v1/team/{}/manage", self.org),
                &self.owner,
                Some(b),
            )
            .await
    }
    async fn invite(&self) -> String {
        let r = self
            .change(json!({"action":"invite","role":"researcher","hours":1}))
            .await;
        assert_eq!(r.status, 200, "{}", r.text());
        r.json()["invite"]
            .as_str()
            .unwrap()
            .strip_prefix("masterrl://team/join?invite=")
            .unwrap()
            .to_owned()
    }
    async fn redeem(&self, a: &Auth, token: &str) -> TestResponse {
        self.core
            .call(
                Method::POST,
                "/api/v1/team/join",
                a,
                Some(json!({"address":self.address,"invite":token})),
            )
            .await
    }
    async fn view(&self, a: &Auth) -> TestResponse {
        self.core
            .call(
                Method::GET,
                &format!("/api/v1/team/{}/overview", self.org),
                a,
                None,
            )
            .await
    }
    async fn member(&self) -> (Auth, UserId) {
        let a = Auth::Bearer(
            self.sb
                .access_token(&MockUser::new("m@example.com", "Mira"), 600),
        );
        let r = self.redeem(&a, &self.invite().await).await;
        assert_eq!(r.status, 200, "{}", r.text());
        (a, r.json()["user"].as_str().unwrap().parse().unwrap())
    }
}

#[tokio::test]
#[ignore = "PostgreSQL"]
async fn signed_links_single_use_expiry_revocation_and_foreign_routes() {
    let lab = Lab::new().await;
    let member = Auth::Bearer(
        lab.sb
            .access_token(&MockUser::new("member@example.com", "Member"), 600),
    );
    let other = Auth::Bearer(
        lab.sb
            .access_token(&MockUser::new("other@example.com", "Other"), 600),
    );
    let expired = lab.invite().await;
    lab.core
        .db
        .seed("UPDATE team_invites SET expires_at=now()-interval '1 second'")
        .await;
    assert_eq!(lab.redeem(&member, &expired).await.status, 422);
    let token = lab.invite().await;
    assert_eq!(lab.redeem(&member, &format!("a{token}")).await.status, 422);
    let (x, y) = tokio::join!(lab.redeem(&member, &token), lab.redeem(&other, &token));
    let (ok, no, auth, foreign) = if x.status == 200 {
        (x, y, &member, &other)
    } else {
        (y, x, &other, &member)
    };
    assert_eq!(ok.status, 200, "{}", ok.text());
    assert_eq!(no.status, 422);
    let user = ok.json()["user"].clone();
    assert_eq!(lab.redeem(auth, &token).await.status, 422);
    assert_eq!(lab.view(foreign).await.status, 404);
    lab.sb.set_offline(true);
    assert_eq!(lab.view(auth).await.status, 200);
    for (suffix, body) in [
        (
            "manage",
            json!({"action":"invite","role":"viewer","hours":1}),
        ),
        (
            "import",
            json!({"source":"p","name":"p","experiments":[],"runs":[]}),
        ),
    ] {
        for (a, status) in [(auth, 403), (foreign, 404)] {
            let r = lab
                .core
                .call(
                    Method::POST,
                    &format!("/api/v1/team/{}/{suffix}", lab.org),
                    a,
                    Some(body.clone()),
                )
                .await;
            assert_eq!(r.status, status, "{}", r.text());
        }
    }
    let revoke = json!({"action":"member","user":user,"revision":1});
    let r = lab.change(revoke.clone()).await;
    assert_eq!(r.status, 200, "{}", r.text());
    assert_eq!(lab.view(auth).await.status, 404);
    assert_eq!(lab.change(revoke).await.status, 409);
    assert_eq!(lab.redeem(auth, &token).await.status, 422);
    assert_eq!(lab.core.db.count("team_invites").await, 2);
    lab.core.stop().await;
}

#[tokio::test]
#[ignore = "PostgreSQL"]
async fn owner_can_copy_a_solo_project_once_with_run_ancestry() {
    let lab = Lab::new().await;
    let mut cfg = config(Mode::Solo, &lab.sb);
    cfg.team.trusted_cores.push(lab.address.clone());
    let solo = CoreServer::try_start(cfg, TestDb::new().await, Arc::default())
        .await
        .unwrap_or_else(|e| panic!("{}", e.explain()));
    assert_eq!(
        solo.sign_in(&lab.sb, &Auth::Launch, false).await.status,
        200
    );
    let o: Uuid = sqlx::query_scalar("SELECT id FROM organizations WHERE kind='personal'")
        .fetch_one(solo.db.pool())
        .await
        .unwrap();
    let (p, e, a, b) = (
        ProjectId::new(),
        ExperimentId::new(),
        RunId::new(),
        RunId::new(),
    );
    solo.db.seed(&format!("INSERT INTO projects(id,org_id,workspace_id,slug,name) SELECT '{p}','{o}',id,'corpus','Corpus' FROM workspaces WHERE org_id='{o}' LIMIT 1;
        INSERT INTO experiments(id,org_id,project_id,name,created_by) VALUES('{e}','{o}','{p}','Training','local');
        INSERT INTO runs(id,org_id,project_id,experiment_id,name,kind,algorithm_id,base_model_version_id,parent_run_id,submit_key,submit_fingerprint,created_by) VALUES
        ('{a}','{o}','{p}','{e}','Base','TRAIN','sft',gen_random_uuid(),null,'one','x','local'),
        ('{b}','{o}','{p}','{e}','Child','TRAIN','sft',gen_random_uuid(),'{a}','two','x','local')",
        p=p.as_uuid(),e=e.as_uuid(),a=a.as_uuid(),b=b.as_uuid())).await;
    for _ in 0..2 {
        let r = solo
            .call(
                Method::POST,
                "/api/v1/team/desktop",
                &Auth::Launch,
                Some(json!({"address":lab.address,"project":p.to_string()})),
            )
            .await;
        assert_eq!(r.status, 200, "{}", r.text());
    }
    let copies: Vec<Value> = sqlx::query_scalar("SELECT lineage FROM team_imports WHERE org_id=$1")
        .bind(lab.org.as_uuid())
        .fetch_all(lab.core.db.pool())
        .await
        .unwrap();
    assert_eq!(copies.len(), 1);
    assert!(copies[0]["runs"]
        .as_array()
        .unwrap()
        .iter()
        .any(|r| r["id"] == b.to_string() && r["parent"] == a.to_string()));
    assert_eq!(lab.core.db.count("experiments").await, 1);
    assert_eq!(lab.core.db.count("jobs").await, 0);
    solo.stop().await;
    lab.core.stop().await;
}

#[tokio::test]
#[ignore = "PostgreSQL"]
async fn signed_in_desktop_joins_and_keeps_no_token_in_the_profile() {
    let lab = Lab::new().await;
    let token = lab.invite().await;
    lab.sb.set_user(MockUser::new("local@example.com", "Local"));
    let mut cfg = config(Mode::Solo, &lab.sb);
    cfg.team.trusted_cores.push(lab.address.clone());
    let solo = CoreServer::try_start(cfg, TestDb::new().await, Arc::default())
        .await
        .unwrap_or_else(|e| panic!("{}", e.explain()));
    assert_eq!(
        solo.sign_in(&lab.sb, &Auth::Launch, false).await.status,
        200
    );
    let call = |address: &str, t: Option<&str>| {
        solo.call(
            Method::POST,
            "/api/v1/team/desktop",
            &Auth::Launch,
            Some(json!({"address":address,"invite":t})),
        )
    };
    assert_eq!(
        call("https://other.example", Some(&token)).await.status,
        422
    );
    let r = call(&lab.address, Some(&token)).await;
    assert_eq!(r.status, 200, "{}", r.text());
    assert_eq!(r.json()["identity"]["role"], "researcher");
    assert_eq!(call(&lab.address, None).await.status, 200);
    let profile = solo
        .call(Method::GET, "/api/v1/sync/profile", &Auth::Launch, None)
        .await;
    assert_eq!(
        profile.json()["team_memberships"],
        json!([{"address":lab.address,"name":"Lab","role":"researcher"}])
    );
    assert!(!profile.text().contains(&token));
    solo.stop().await;
    lab.core.stop().await;
}

struct Rig {
    org: Uuid,
    pool: Uuid,
    project: Uuid,
    node: Uuid,
    gpu: Uuid,
}
impl Rig {
    async fn new(lab: &Lab) -> Self {
        let org = lab.org.as_uuid();
        let (pool, project, node, gpu) = (
            Uuid::now_v7(),
            Uuid::now_v7(),
            Uuid::now_v7(),
            Uuid::now_v7(),
        );
        lab.core.db.seed(&format!("INSERT INTO projects(id,org_id,workspace_id,slug,name) SELECT '{project}','{org}',id,'data','Data' FROM workspaces WHERE org_id='{org}';
          INSERT INTO compute_pools(id,org_id,name) VALUES('{pool}','{org}','Lab');
          INSERT INTO compute_nodes(id,pool_id,hostname,lifecycle,status,inventory) VALUES('{node}','{pool}','box','STATIC','ONLINE','{{\"cpu_cores\":4,\"ram_bytes\":1000000}}');
          INSERT INTO gpu_devices(id,node_id,vendor,device_uuid,index_on_node,model,arch,vram_total_bytes) VALUES('{gpu}','{node}','nvidia','gpu',0,'Simulated','sm_80',10000000);")).await;
        Self {
            org,
            pool,
            project,
            node,
            gpu,
        }
    }
    async fn submit(&self, db: &TestDb, u: UserId) -> Uuid {
        let j = Uuid::now_v7();
        sqlx::query("INSERT INTO jobs(id,org_id,project_id,kind,state,queued_at,resource_request,retry_policy,created_by)
             VALUES($1,$2,$3,'DATA_PREP','QUEUED',now(),$4,'{}',$5)").bind(j).bind(self.org).bind(self.project)
            .bind(json!({"roles":[{"role":"trainer","replicas":1,"gpu_count":1,"cpu_millis":1,"mem_bytes":1}]})).bind(u.to_string()).execute(db.pool()).await.unwrap();
        j
    }
    async fn admit(&self, db: &TestDb, id: Uuid) -> bool {
        let job: JobRow = sqlx::query_as("SELECT * FROM jobs WHERE id=$1")
            .bind(id)
            .fetch_one(db.pool())
            .await
            .unwrap();
        let pool = PoolInfo {
            id: self.pool,
            org_id: Some(self.org),
            name: "Lab".into(),
            provider_kind: "agent".into(),
            flags: vec![],
            scheduling_policy: json!({}),
            lease_ttl: Duration::from_secs(60),
        };
        MemberLimits(db.db().clone())
            .admit(
                &QueuedJob {
                    job,
                    ahead_in_project: 0,
                },
                &pool,
            )
            .await
            .unwrap()
            == Admission::Admit
    }
    async fn reserve(&self, db: &TestDb, j: Uuid) -> bool {
        let mut tx = db.db().begin().await.unwrap();
        let r = NewReservation {
            id: Uuid::now_v7(),
            org_id: self.org,
            owner: ReservationOwner::Job(JobId::from_uuid(j)),
            pool_id: self.pool,
            node_id: self.node,
            gpus: vec![self.gpu],
            roles: json!({"trainer":[0]}),
            cpu_millis: 1,
            mem_bytes: 1,
            epoch: 1,
            lease: Duration::from_secs(60),
        };
        match reservations::hold(&mut tx, &r).await {
            Ok(_) => {
                tx.commit().await.unwrap();
                true
            }
            Err(e) => {
                assert!(e.is_unique_violation("one_holder_per_gpu"), "{e}");
                false
            }
        }
    }
}
#[tokio::test]
#[ignore = "PostgreSQL"]
async fn fair_order_limits_exclusive_reservations_showback_and_restart() {
    let lab = Lab::new().await;
    let (_, member) = lab.member().await;
    let rig = Rig::new(&lab).await;
    let db = &lab.core.db;
    let (a, b) = tokio::join!(rig.submit(db, lab.user), rig.submit(db, member));
    let (left, right) = tokio::join!(rig.reserve(db, a), rig.reserve(db, b));
    assert_ne!(left, right);
    let (used, next, u) = if left {
        (a, b, lab.user)
    } else {
        (b, a, member)
    };
    db.seed(&format!("UPDATE jobs SET state='COMPLETED' WHERE id='{used}';
        UPDATE resource_reservations SET state='RELEASED',created_at=now()-interval '2 hours',released_at=now();
        UPDATE reservation_devices SET active=false;")).await;
    let later = rig.submit(db, u).await;
    db.seed(&format!(
        "UPDATE jobs SET queued_at=now()-interval '3 minutes',priority=999 WHERE id='{later}'"
    ))
    .await;
    assert!(!rig.admit(db, later).await);
    assert!(rig.admit(db, next).await);
    let before = lab.view(&lab.owner).await;
    assert_eq!(before.status, 200, "{}", before.text());
    assert_eq!(before.json()["usage"][0]["gpu_hours"], 2.0);
    assert_eq!(
        before.json()["queue"][0]["job"],
        JobId::from_uuid(next).to_string()
    );
    let personal=lab.change(json!({"action":"settings","personal":[NodeId::from_uuid(rig.node).to_string()],"transport":"ssh","preemption":false,"revision":1})).await;
    assert_eq!(personal.status, 200, "{}", personal.text());
    assert!(!rig.admit(db, next).await);
    let cfg = lab.core.config.clone();
    let core = lab.core.restart(cfg).await;
    assert_eq!(core.db.count("team_queue").await, 2);
    assert_eq!(core.db.count("team_settings").await, 1);
    core.stop().await;
}

#[tokio::test]
#[ignore = "PostgreSQL"]
async fn limits_include_queue_gpu_length_and_the_machine_list() {
    let lab = Lab::new().await;
    let (_, u) = lab.member().await;
    let rig = Rig::new(&lab).await;
    let db = &lab.core.db;
    let a = rig.submit(db, u).await;
    let b = rig.submit(db, u).await;
    let limits = json!({"max_gpus":1,"max_queued":1,"max_seconds":600,"machines":[NodeId::from_uuid(rig.node).to_string()],"high":false});
    let response=lab.change(json!({"action":"member","user":u.to_string(),"role":"researcher","revision":1,"limits":limits})).await;
    assert_eq!(response.status, 200, "{}", response.text());
    let change = json!({"action":"member","user":lab.user.to_string(),"role":"owner","revision":2,"limits":limits});
    assert_eq!(lab.change(change).await.status, 200);
    assert_eq!(
        lab.change(json!({"action":"member","user":lab.user.to_string(),"revision":3}))
            .await
            .status,
        422
    );
    assert_eq!(lab.view(&lab.owner).await.status, 200);
    assert!(!rig.admit(db, b).await);
    assert!(!rig.admit(db, a).await);
    assert!(rig.admit(db, a).await);
    let row: Value = sqlx::query_scalar("SELECT resource_request FROM jobs WHERE id=$1")
        .bind(a)
        .fetch_one(db.pool())
        .await
        .unwrap();
    assert_eq!(row["roles"][0]["node_ids"], limits["machines"]);
    db.seed(&format!(
        "UPDATE jobs SET max_runtime_seconds=601 WHERE id='{a}'"
    ))
    .await;
    assert!(!rig.admit(db, a).await);
    db.seed("UPDATE jobs SET max_runtime_seconds=600; UPDATE team_limits SET max_gpus=0")
        .await;
    assert!(!rig.admit(db, a).await);
    db.seed("UPDATE team_limits SET max_gpus=1,machines=ARRAY[gen_random_uuid()]")
        .await;
    assert!(!rig.admit(db, a).await);
    lab.core.stop().await;
}

struct Save(Option<Uuid>);
#[async_trait::async_trait]
impl EmergencyCheckpoints for Save {
    async fn checkpoint(
        &self,
        _: Uuid,
        why: &str,
        _: Duration,
    ) -> Result<EmergencyOutcome, String> {
        assert_eq!(why, "team priority");
        Ok(self
            .0
            .map(EmergencyOutcome::Committed)
            .unwrap_or(EmergencyOutcome::TimedOut))
    }
}
#[tokio::test]
#[ignore = "PostgreSQL"]
async fn no_preemption_without_a_commit_and_resume_survives_restart() {
    let lab = Lab::new().await;
    let (_, u) = lab.member().await;
    let rig = Rig::new(&lab).await;
    let db = &lab.core.db;
    let waiting = rig.submit(db, u).await;
    let s = crate::p22_telemetry::seed_run(db, rig.org, json!({})).await;
    let (o, job, attempt, run, owner, member, ckpt) = (
        rig.org,
        s.job,
        s.attempt,
        s.run,
        lab.user.as_uuid(),
        u.as_uuid(),
        Uuid::now_v7(),
    );
    db.seed(&format!(
        "INSERT INTO team_jobs VALUES('{job}','{owner}');
        UPDATE jobs SET current_attempt_id='{attempt}' WHERE id='{job}';
        UPDATE jobs SET state_reason='{{\"code\":\"MRL-QUOTA-210\"}}' WHERE id='{waiting}';
        INSERT INTO team_limits VALUES('{o}','{member}',1,5,3600,'{{}}',true);"
    ))
    .await;
    assert!(rig.reserve(db, job).await);
    db.seed("UPDATE resource_reservations SET state='ACTIVE'")
        .await;
    let pass = |save| {
        Preemption::new(
            db.db().clone(),
            Arc::new(Save(save)),
            Duration::from_secs(1),
        )
    };
    pass(Some(ckpt)).tick().await.unwrap();
    assert_eq!(db.count("team_pauses").await, 0);
    db.seed("UPDATE team_settings SET preemption=true").await;
    pass(None).tick().await.unwrap();
    pass(Some(ckpt)).tick().await.unwrap();
    assert_eq!(db.count("team_pauses").await, 0);
    db.seed(&format!("INSERT INTO checkpoints(id,org_id,storage_org,run_id,job_id,attempt_id,attempt_epoch,global_step,kind,layout,state)
      VALUES('{ckpt}','{o}','lab','{run}','{job}','{attempt}',1,1,'full_resume','single','COMMITTED');
      UPDATE runs SET latest_committed_checkpoint_id='{ckpt}' WHERE id='{run}'")).await;
    db.seed(r#"UPDATE gpu_devices SET vram_total_bytes=100; UPDATE jobs SET resource_request=jsonb_set(resource_request,'{roles,0,gpu}','{"min_vram_bytes":200}') WHERE state='QUEUED'"#).await;
    pass(Some(ckpt)).tick().await.unwrap();
    assert_eq!(db.count("team_pauses").await, 0);
    db.seed("UPDATE gpu_devices SET vram_total_bytes=10000000")
        .await;
    pass(Some(ckpt)).tick().await.unwrap();
    assert_eq!(db.count("team_pauses").await, 1);
    db.seed(&format!("UPDATE jobs SET state='PAUSED' WHERE id='{job}' AND state='PAUSING';
        UPDATE resource_reservations SET state='RELEASED',released_at=now(); UPDATE reservation_devices SET active=false;
        UPDATE jobs SET state='RUNNING' WHERE id='{waiting}'")).await;
    let cfg = lab.core.config.clone();
    let core = lab.core.restart(cfg).await;
    Preemption::new(
        core.db.db().clone(),
        Arc::new(Save(None)),
        Duration::from_secs(1),
    )
    .tick()
    .await
    .unwrap();
    let status: String = sqlx::query_scalar("SELECT state FROM jobs WHERE id=$1")
        .bind(job)
        .fetch_one(core.db.pool())
        .await
        .unwrap();
    assert_eq!(status, "QUEUED");
    assert_eq!(core.db.count("team_pauses").await, 0);
    core.stop().await;
}

/// Two desktop sessions share one team core. Only machine provisioning is simulated.
#[tokio::test(flavor = "multi_thread", worker_threads = 3)]
#[ignore = "PostgreSQL and Playwright"]
async fn browser() {
    if std::env::var_os("MRL_TEAM_BROWSER").is_none() {
        return;
    }
    let lab = Lab::new().await;
    let mut desktops = Vec::new();
    for person in [lab.sb.user(), MockUser::new("second@example.com", "Riya")] {
        lab.sb.set_user(person);
        let mut cfg = config(Mode::Solo, &lab.sb);
        cfg.team.trusted_cores.push(lab.address.clone());
        cfg.server.roles = vec![mrl_server::config::Role::Api];
        let desktop = CoreServer::try_start(cfg, TestDb::new().await, Arc::default())
            .await
            .unwrap_or_else(|e| panic!("{}", e.explain()));
        assert_eq!(
            desktop.sign_in(&lab.sb, &Auth::Launch, false).await.status,
            200
        );
        desktops.push(desktop);
    }
    let rig = Rig::new(&lab).await;
    let (_, member) = lab.member().await;
    let db = &lab.core.db;
    let done = rig.submit(db, member).await;
    assert!(rig.reserve(db, done).await);
    db.seed(&format!("UPDATE jobs SET state='COMPLETED' WHERE id='{done}'; UPDATE resource_reservations SET state='RELEASED',created_at=now()-interval '1 hour',released_at=now(); UPDATE reservation_devices SET active=false;")).await;
    rig.submit(db, member).await;
    let result = tokio::process::Command::new("pnpm")
        .current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))
        .args([
            "--filter",
            "desktop",
            "exec",
            "playwright",
            "test",
            "-c",
            "../../tests/e2e/team/playwright.config.mjs",
        ])
        .env(
            "MRL_OWNER_API",
            format!("http://{}", desktops[0].server.api()),
        )
        .env(
            "MRL_MEMBER_API",
            format!("http://{}", desktops[1].server.api()),
        )
        .env("MRL_TEAM_ADDRESS", &lab.address)
        .env("MRL_TEST_LAUNCH", crate::server::TEST_SECRET)
        .kill_on_drop(true)
        .status()
        .await;
    for desktop in desktops {
        desktop.stop().await;
    }
    lab.core.stop().await;
    assert!(result.unwrap().success());
}
