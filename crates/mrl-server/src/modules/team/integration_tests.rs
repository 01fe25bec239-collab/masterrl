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
        let mut core = CoreServer::try_start(cfg, TestDb::new().await, Arc::default())
            .await
            .unwrap_or_else(|e| panic!("{}", e.explain()));
        let address = format!("http://{}", core.server.api());
        core.config.team.bootstrap.as_mut().unwrap().address = address.clone();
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
    use base64::{engine::general_purpose::URL_SAFE_NO_PAD as B64, Engine};
    use hmac::{Hmac, KeyInit, Mac};
    let raw = lab.invite().await;
    let (body, _) = raw.split_once('.').unwrap();
    let mut claims: Value = serde_json::from_slice(&B64.decode(body).unwrap()).unwrap();
    claims["expires"] = json!(1700000000);
    lab.core
        .db
        .seed("UPDATE team_invites SET expires_at=to_timestamp(1700000000)")
        .await;
    let key: Vec<u8> = sqlx::query_scalar("SELECT signing_key FROM team_settings")
        .fetch_one(lab.core.db.pool())
        .await
        .unwrap();
    let body = B64.encode(serde_json::to_vec(&claims).unwrap());
    let mut mac = <Hmac<sha2::Sha256> as KeyInit>::new_from_slice(&key).unwrap();
    mac.update(body.as_bytes());
    let expired = format!("{body}.{}", B64.encode(mac.finalize().into_bytes()));
    assert_eq!(lab.redeem(&member, &expired).await.status, 422);
    let token = lab.invite().await;
    let (body, tag) = token.split_once('.').unwrap();
    let mut forged = B64.decode(tag).unwrap();
    forged[0] ^= 1;
    assert_eq!(
        lab.redeem(&member, &format!("{body}.{}", B64.encode(forged)))
            .await
            .status,
        422
    );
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
    let (auth, _) = lab.member().await;
    let overview = lab.view(&auth).await.json();
    let mapped: Uuid = sqlx::query_scalar("SELECT id FROM experiments")
        .fetch_one(lab.core.db.pool())
        .await
        .unwrap();
    assert_ne!(mapped, e.as_uuid());
    assert!(overview.get("history").is_none());
    let history = lab
        .core
        .call(
            Method::GET,
            &format!("/api/v1/team/{}/history", lab.org),
            &auth,
            None,
        )
        .await
        .json()["project"]
        .clone();
    assert_eq!(
        history["experiments"][0]["id"],
        ExperimentId::from_uuid(mapped).to_string()
    );
    assert!(history["runs"]
        .as_array()
        .unwrap()
        .iter()
        .any(|r| r["id"] == b.to_string()
            && r["parent"] == a.to_string()
            && r["experiment"] == history["experiments"][0]["id"]));
    assert_eq!(lab.core.db.count("experiments").await, 1);
    assert_eq!(lab.core.db.count("jobs").await, 0);
    // Each import fits the HTTP limit. Together they exceed the desktop response limit.
    for n in 0..5 {
        let path = format!("/api/v1/team/{}/import", lab.org);
        let r=lab.core.call(Method::POST,&path,&lab.owner,Some(json!({"source":ProjectId::new().to_string(),"name":format!("Other {n}"),"experiments":[{"id":ExperimentId::new().to_string(),"name":"Large","description":"x".repeat(900_000),"tags":[]}],"runs":[]}))).await;
        assert_eq!(r.status, 200, "{}", r.text());
    }
    let mut after = None;
    let mut seen = std::collections::HashSet::new();
    loop {
        let res = solo
            .call(
                Method::POST,
                "/api/v1/team/desktop",
                &Auth::Launch,
                Some(json!({"address":lab.address,"history_after":after})),
            )
            .await;
        assert_eq!(res.status, 200, "{}", res.text());
        let page = res.json();
        if after.is_none() {
            assert!(page["overview"].is_object());
            after = Some(String::new());
            continue;
        }
        assert!(seen.insert(
            page["history"]["project"]["source"]
                .as_str()
                .unwrap()
                .to_owned()
        ));
        after = page["history"]["next"].as_str().map(String::from);
        if after.is_none() {
            break;
        }
    }
    assert_eq!(seen.len(), 6);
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
    let rig = Rig::new(&lab).await;
    let path = format!(
        "/api/v1/projects/{}/experiments",
        ProjectId::from_uuid(rig.project)
    );
    let proxy = |target: &str| {
        solo.call(Method::POST,"/api/v1/team/workspace",&Auth::Launch,Some(json!({"address":lab.address,"method":"POST","path":target,"body":json!({"name":"Remote"}).to_string()})))
    };
    let r = proxy(&path).await;
    assert_eq!(r.status, 201, "{}", r.text());
    assert_eq!(lab.core.db.count("experiments").await, 1);
    assert_eq!(solo.db.count("experiments").await, 0);
    assert_eq!(proxy("//other.test/api/v1/me").await.status, 422);
    let size = 2 * 1024 * 1024;
    let r=solo.call(Method::POST,"/api/v1/team/workspace",&Auth::Launch,Some(json!({"address":lab.address,"method":"POST","path":"/api/v1/uploads","body":json!({"filename":"test.bin","size":size,"sha256":"00".repeat(32)}).to_string()}))).await;
    let id = r.json()["id"].as_str().unwrap().to_string();
    let path = format!(
        "/api/v1/team/workspace/uploads/{id}/parts/0?address={}",
        lab.address
    );
    let part = solo
        .server
        .request(
            Method::PUT,
            &path,
            &[
                (
                    mrl_server::seams::LAUNCH_SECRET_HEADER,
                    crate::server::TEST_SECRET,
                ),
                ("content-type", "application/octet-stream"),
            ],
            axum::body::Body::from(vec![42u8; size]),
        )
        .await;
    assert_eq!(part.status, 200, "{}", part.text());
    assert_eq!(part.json()["size"], size);
    assert_eq!(solo.db.count("uploads").await, 0);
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
        MemberLimits::new(db.db().clone(), &mrl_server::Config::default())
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
    assert!(rig.admit(db, a).await);
    let row: Value = sqlx::query_scalar("SELECT resource_request FROM jobs WHERE id=$1")
        .bind(a)
        .fetch_one(db.pool())
        .await
        .unwrap();
    assert!(row["roles"][0]["node_ids"].is_null());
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

struct ChangeFit(mrl_server::db::Db, Uuid);
#[async_trait::async_trait]
impl EmergencyCheckpoints for ChangeFit {
    async fn checkpoint(&self, _: Uuid, _: &str, _: Duration) -> Result<EmergencyOutcome, String> {
        sqlx::query("UPDATE gpu_devices SET vram_total_bytes=100")
            .execute(self.0.pool())
            .await
            .unwrap();
        Ok(EmergencyOutcome::Committed(self.1))
    }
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
    Preemption::new(
        db.db().clone(),
        Arc::new(ChangeFit(db.db().clone(), ckpt)),
        Duration::from_secs(1),
    )
    .tick()
    .await
    .unwrap();
    assert_eq!(db.count("team_pauses").await, 0);
    db.seed("UPDATE gpu_devices SET vram_total_bytes=10000000")
        .await;
    db.seed("UPDATE checkpoints SET safety_status='SUSPECT'")
        .await;
    pass(Some(ckpt)).tick().await.unwrap();
    assert_eq!(db.count("team_pauses").await, 0);
    db.seed("UPDATE checkpoints SET safety_status=DEFAULT,kind='weights_only'")
        .await;
    pass(Some(ckpt)).tick().await.unwrap();
    assert_eq!(db.count("team_pauses").await, 0);
    db.seed("UPDATE checkpoints SET kind='full_resume'").await;
    pass(Some(ckpt)).tick().await.unwrap();
    assert_eq!(db.count("team_pauses").await, 1);
    db.seed(&format!("UPDATE jobs SET state='PAUSED',state_version=state_version+3 WHERE id='{job}' AND state='PAUSING'")).await;
    pass(Some(ckpt)).tick().await.unwrap();
    assert_eq!(db.count("team_pauses").await, 0);
    assert_eq!(
        sqlx::query_scalar::<_, String>("SELECT state FROM jobs WHERE id=$1")
            .bind(job)
            .fetch_one(db.pool())
            .await
            .unwrap(),
        "PAUSED"
    );
    db.seed(&format!("UPDATE jobs SET state='RUNNING' WHERE id='{job}'"))
        .await;
    pass(Some(ckpt)).tick().await.unwrap();
    db.seed(&format!("UPDATE jobs SET state='PAUSED',state_version=state_version+1 WHERE id='{job}' AND state='PAUSING';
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
    assert_eq!(core.db.count("team_pauses").await, 1);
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

#[tokio::test]
#[ignore = "PostgreSQL"]
async fn deletes_require_owner_scope_and_revoke_existing_access() {
    let lab = Lab::new().await;
    let (member, _) = lab.member().await;
    let other = Auth::Bearer(
        lab.sb
            .access_token(&MockUser::new("foreign@example.com", "Foreign"), 600),
    );
    let invite = lab.invite().await;
    let change = json!({"action":"delete","revision":1});
    for (who, status) in [(&other, 404), (&member, 403), (&lab.owner, 200)] {
        let r = lab
            .core
            .call(
                Method::POST,
                &format!("/api/v1/team/{}/manage", lab.org),
                who,
                Some(change.clone()),
            )
            .await;
        assert_eq!(r.status, status, "{}", r.text());
    }
    assert_eq!(lab.view(&member).await.status, 404);
    assert_eq!(lab.view(&lab.owner).await.status, 404);
    assert_ne!(lab.redeem(&other, &invite).await.status, 200);
    assert_eq!(lab.core.db.count("role_bindings").await, 0);
    assert_eq!(
        sqlx::query_scalar::<_, i64>(
            "SELECT count(*) FROM audit_events WHERE action='team.delete'"
        )
        .fetch_one(lab.core.db.pool())
        .await
        .unwrap(),
        1
    );
    lab.core.stop().await;
}
#[tokio::test]
#[ignore = "PostgreSQL"]
async fn import_checks_graph_before_writing_and_counts_characters() {
    let lab = Lab::new().await;
    let e = ExperimentId::new().to_string();
    let a = RunId::new().to_string();
    let exp = json!({"id":e,"name":"Exp","tags":[]});
    let run = json!({"id":a,"name":"Run","algorithm":"sft","experiment":e,"status":"COMPLETED"});
    let path = format!("/api/v1/team/{}/import", lab.org);
    let send = |exps, runs, name| {
        lab.core.call(Method::POST,&path,&lab.owner,Some(json!({"source":ProjectId::new().to_string(),"name":name,"experiments":exps,"runs":runs})))
    };
    let mut dup = exp.clone();
    dup["id"] = json!(ExperimentId::new().to_string());
    let mut cycle = run.clone();
    cycle["parent"] = json!(a);
    let mut orphan = run.clone();
    orphan["parent"] = json!(RunId::new().to_string());
    let mut alternate = run.clone();
    alternate["id"] = json!(a.to_lowercase());
    for (experiments, runs) in [
        (
            json!([exp,{"id":e.to_lowercase(),"name":"Other","tags":[]}]),
            json!([]),
        ),
        (json!([exp]), json!([run, alternate])),
        (json!([exp, dup]), json!([])),
        (json!([exp]), json!([run, run])),
        (json!([exp]), json!([cycle])),
        (json!([exp]), json!([orphan])),
    ] {
        let r = send(experiments, runs, "Test".to_string()).await;
        assert_eq!(r.status, 422, "{}", r.text());
    }
    assert_eq!(lab.core.db.count("team_imports").await, 0);
    let mut child = run.clone();
    child["id"] = json!(RunId::new().to_string());
    child["experiment"] = json!(e.to_lowercase());
    child["parent"] = json!(a.to_lowercase());
    let r = send(json!([exp]), json!([run, child]), "中".repeat(40)).await;
    assert_eq!(r.status, 200, "{}", r.text());
    lab.core.stop().await;
}
#[tokio::test]
#[ignore = "PostgreSQL"]
async fn retains_decommissioned_machine_on_runtime_edit() {
    let lab = Lab::new().await;
    let (_, u) = lab.member().await;
    let rig = Rig::new(&lab).await;
    let node = NodeId::from_uuid(rig.node).to_string();
    let save = |rev, seconds| {
        lab.change(json!({"action":"member","user":u.to_string(),"role":"researcher","revision":rev,"limits":{"max_gpus":1,"max_queued":1,"max_seconds":seconds,"machines":[node],"high":false}}))
    };
    assert_eq!(save(1, 100).await.status, 200);
    lab.core
        .db
        .seed("UPDATE compute_nodes SET status='DECOMMISSIONED'")
        .await;
    assert_eq!(lab.view(&lab.owner).await.json()["machines"][0]["id"], node);
    assert_eq!(save(2, 200).await.status, 200);
    lab.core.stop().await;
}
#[tokio::test]
#[ignore = "PostgreSQL"]
async fn eta_is_unknown_when_the_wait_overflows() {
    let lab = Lab::new().await;
    let rig = Rig::new(&lab).await;
    let db = &lab.core.db;
    let running = rig.submit(db, lab.user).await;
    let ahead = rig.submit(db, lab.user).await;
    rig.submit(db, lab.user).await;
    db.seed(&format!("UPDATE jobs SET state='RUNNING',started_at=now(),max_runtime_seconds=60 WHERE id='{running}';
        UPDATE jobs SET max_runtime_seconds=9223372036854775807,queued_at=now()-interval '10 seconds' WHERE id='{ahead}'")).await;
    let r = lab.view(&lab.owner).await;
    assert_eq!(r.status, 200, "{}", r.text());
    assert!(r.json()["queue"][1]["eta_seconds"].is_null());
    lab.core.stop().await;
}

#[tokio::test]
#[ignore = "PostgreSQL"]
async fn revoked_streams_and_existing_download_and_part_tickets_stop() {
    let lab = Lab::new().await;
    let (member, u) = lab.member().await;
    let rig = Rig::new(&lab).await;
    let Auth::Bearer(jwt) = &member else { panic!() };
    let client = reqwest::Client::new();
    let open = |path: String| {
        client
            .get(format!("{}/api/v1/{path}", lab.address))
            .bearer_auth(jwt)
            .send()
    };
    let project = ProjectId::from_uuid(rig.project);
    let node = NodeId::from_uuid(rig.node);
    let seed = crate::p22_telemetry::seed_run_in(
        &lab.core.db,
        crate::p22_telemetry::Seeded {
            org: rig.org,
            project: rig.project,
            run: Uuid::now_v7(),
            job: Uuid::now_v7(),
            attempt: Uuid::now_v7(),
            attempt_no: 1,
            node: rig.node,
        },
        json!({}),
    )
    .await;
    let run = RunId::from_uuid(seed.run);
    let mut logs = open(format!(
        "streams?topics=run:{run}:logs,run:{run}:metrics,run:{run}:progress,run:{run}:state"
    ))
    .await
    .unwrap()
    .error_for_status()
    .unwrap();
    let jobs = open(format!("streams?topics=project:{project}:jobs"))
        .await
        .unwrap()
        .error_for_status()
        .unwrap();
    let mut samples = open(format!("machines/{node}/live"))
        .await
        .unwrap()
        .error_for_status()
        .unwrap();
    assert!(samples.chunk().await.unwrap().is_some());
    let post = async |path: String, body: Value| {
        lab.core
            .call(Method::POST, &path, &member, Some(body))
            .await
    };
    let sha = "2552b1c0272ab701af519fff4e4299f03720e72a3e3b57f7214b81d13c7eceff";
    let upload = || {
        post(
            "/api/v1/uploads".into(),
            json!({"filename":"rbac.bin","size":4,"sha256":sha}),
        )
    };
    let part = |id: String| post(format!("/api/v1/uploads/{id}:presign"), json!({}));
    let id = upload().await.json()["id"].as_str().unwrap().to_owned();
    let url = |r: TestResponse| {
        format!(
            "{}{}",
            lab.address,
            r.json()["tickets"][0]["ticket"]["url"].as_str().unwrap()
        )
    };
    let put = url(part(id.clone()).await);
    assert_eq!(
        client.put(put).body("rbac").send().await.unwrap().status(),
        200
    );
    let r = post(format!("/api/v1/uploads/{id}:complete"), json!({})).await;
    assert!(r.status < 300, "{}", r.text());
    let r=post("/api/v1/artifacts".into(),json!({"name":"artifact","manifest":{"schema_version":"artifact-manifest/v1","kind":"eval","created_at":"2026-11-16T00:00:00Z","files":[{"path":"rbac.bin","size":4,"sha256":sha,"role":"report"}]},"uploads":{"rbac.bin":id}})).await;
    let artifact = r.json()["id"].as_str().unwrap().to_owned();
    let r = post(
        format!("/api/v1/artifacts/{artifact}:download"),
        json!({"path":"rbac.bin"}),
    )
    .await;
    let get = format!("{}{}", lab.address, r.json()["url"].as_str().unwrap());
    assert_eq!(
        client.get(&get).send().await.unwrap().text().await.unwrap(),
        "rbac"
    );
    let ds = Uuid::now_v7();
    let version = mrl_domain::ids::DatasetVersionId::new();
    let key = r.json()["key"].as_str().unwrap().to_owned();
    lab.core.db.seed(&format!("INSERT INTO datasets (id, org_id, project_id, name, created_by)
             VALUES ('{ds}', '{o}', '{project}', 'team-data', 'seed');
             INSERT INTO dataset_versions (id,org_id,dataset_id,seq,schema_id,state,source_kind,row_count,byte_size,content_sha256,summary,created_by,ready_at)
             VALUES ('{v}','{o}','{ds}',1,'sft.messages.v1','READY','upload',1,4,decode('{sha}','hex'),'{{}}','seed',now());
             INSERT INTO dataset_files (dataset_version_id,org_id,path,role,object_key,sha256,size_bytes)
             VALUES ('{v}','{o}','test.parquet','shard','{key}',decode('{sha}','hex'),4)",v=version.as_uuid(),o=rig.org,project=rig.project)).await;
    let download = post(
        format!("/api/v1/dataset-versions/{version}:export"),
        json!({"format":"parquet"}),
    )
    .await;
    assert_eq!(download.status, 200, "{}", download.text());
    let dataset = format!(
        "{}{}",
        lab.address,
        download.json()["files"][0]["url"].as_str().unwrap()
    );
    assert_eq!(client.get(&dataset).send().await.unwrap().status(), 200);
    let pending = url(part(upload().await.json()["id"].as_str().unwrap().into()).await);
    let revoke = lab
        .change(json!({"action":"member","user":u.to_string(),"revision":1}))
        .await;
    assert_eq!(revoke.status, 200);
    assert_eq!(client.get(&get).send().await.unwrap().status(), 403);
    assert_eq!(client.get(&dataset).send().await.unwrap().status(), 403);
    assert_eq!(
        client
            .put(pending)
            .body("rbac")
            .send()
            .await
            .unwrap()
            .status(),
        403
    );
    assert_eq!(lab.redeem(&member, &lab.invite().await).await.status, 200);
    assert_eq!(client.get(&get).send().await.unwrap().status(), 403);
    lab.core
        .db
        .seed("UPDATE compute_nodes SET status='OFFLINE'")
        .await;
    let id = rig.submit(&lab.core.db, lab.user).await;
    let mut tx = lab.core.db.db().begin().await.unwrap();
    use mrl_server::modules::jobs::JobTransitions;
    let row = JobTransitions::lock(&mut tx, rig.org, id)
        .await
        .unwrap()
        .unwrap();
    JobTransitions::request_cancel(&mut tx, &row, "revoked stream")
        .await
        .unwrap();
    tx.commit().await.unwrap();
    assert!(sqlx::query_scalar::<_, bool>(
        "SELECT EXISTS(SELECT FROM outbox_events WHERE aggregate_kind='job' AND aggregate_id=$1)"
    )
    .bind(id)
    .fetch_one(lab.core.db.pool())
    .await
    .unwrap());
    tokio::time::timeout(Duration::from_secs(8), async {
        assert!(samples.chunk().await.unwrap().is_none());
        assert!(logs.chunk().await.unwrap().is_none());
        assert!(!jobs.text().await.unwrap().contains("event: state"));
    })
    .await
    .unwrap();
    // Replace the exact binding inside the production authorization call on every path.
    let race = racing_server(&lab).await;
    let upload_id = upload().await.json()["id"].as_str().unwrap().to_owned();
    let bindings = || {
        sqlx::query_scalar::<_, Uuid>(
            "SELECT id FROM role_bindings WHERE scope_kind='org' ORDER BY id",
        )
        .fetch_all(lab.core.db.pool())
    };
    let mut previous = bindings().await.unwrap();
    for (path, body) in [
        (format!("streams?topics=run:{run}:logs"), None),
        (format!("streams?topics=run:{run}:metrics"), None),
        (format!("streams?topics=run:{run}:progress"), None),
        (format!("streams?topics=run:{run}:state"), None),
        (format!("streams?topics=project:{project}:jobs"), None),
        ("streams?topics=alerts".into(), None),
        (format!("runs/{run}/logs:download"), None),
        (format!("machines/{node}/live"), None),
        (format!("uploads/{upload_id}:presign"), Some(json!({}))),
        (
            format!("artifacts/{artifact}:download"),
            Some(json!({"path":"rbac.bin"})),
        ),
        (
            format!("dataset-versions/{version}:export"),
            Some(json!({"format":"parquet"})),
        ),
        (format!("machines/{node}/transfer-check"), Some(json!({}))),
        (format!("machines/{node}/live"), None),
    ] {
        let url = format!("http://{}/api/v1/{path}", race.api());
        let auth = if path.ends_with("transfer-check") {
            &lab.owner
        } else {
            &member
        };
        let Auth::Bearer(token) = auth else { panic!() };
        let request = if let Some(body) = body {
            client.post(url).json(&body)
        } else {
            client.get(url)
        };
        let response = request.bearer_auth(token).send().await.unwrap();
        let after = bindings().await.unwrap();
        assert_ne!(previous, after, "no role replacement on {path}");
        previous = after;
        assert_eq!(
            response.status(),
            403,
            "a replacement grant authorized {path}"
        );
        if path.ends_with("transfer-check") {
            // Repeat the live request for a platform machine with no pool org.
            lab.core
                .db
                .seed(&format!(
                    "UPDATE compute_pools SET org_id=NULL WHERE id='{}'",
                    rig.pool
                ))
                .await;
        }
    }
    race.shutdown().await.unwrap();
    assert_eq!(lab.core.db.count("team_grants").await, 0);
    // Move this user to viewer immediately after the first ticket in a batch.
    lab.core.db.seed(&format!("INSERT INTO dataset_files(dataset_version_id,org_id,path,role,object_key,sha256,size_bytes)
        SELECT dataset_version_id,org_id,'other.parquet',role,object_key,sha256,size_bytes FROM dataset_files;
        CREATE FUNCTION demote() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN
        IF EXISTS (SELECT FROM role_bindings WHERE id=NEW.binding AND role='researcher') THEN
            DELETE FROM role_bindings WHERE id=NEW.binding;
            INSERT INTO role_bindings(id,org_id,principal_kind,principal_id,scope_kind,scope_id,role)
            VALUES(gen_random_uuid(),'{o}','user','{u}','org','{o}','viewer');
        END IF;
        RETURN NEW; END $$;
        CREATE TRIGGER on_first_grant AFTER INSERT ON team_grants FOR EACH ROW EXECUTE FUNCTION demote()",o=rig.org,u=u.as_uuid())).await;
    let export = post(
        format!("/api/v1/dataset-versions/{version}:export"),
        json!({"format":"parquet"}),
    )
    .await;
    assert_ne!(
        export.status, 200,
        "a later grant inherited the viewer binding"
    );
    assert_eq!(lab.core.db.count("team_grants").await, 0);
    lab.core
        .db
        .seed("UPDATE role_bindings SET role='researcher' WHERE role='viewer'")
        .await;
    let big = post(
        "/api/v1/uploads".into(),
        json!({"filename":"parts.bin","size":3000000,"sha256":sha}),
    )
    .await;
    let parts = part(big.json()["id"].as_str().unwrap().into()).await;
    assert_ne!(parts.status, 200);
    assert_eq!(lab.core.db.count("team_grants").await, 0);
    lab.core.stop().await;
}

#[tokio::test]
#[ignore = "PostgreSQL"]
async fn builtin_enters_the_same_serialized_queue() {
    use mrl_server::modules::builtin::{self, BuiltinJob};
    let lab = Lab::new().await;
    let rig = Rig::new(&lab).await;
    let db = &lab.core.db;
    db.seed(&format!(
        "INSERT INTO team_limits VALUES('{}','{}',1,1,60,'{{}}',false)",
        rig.org,
        lab.user.as_uuid()
    ))
    .await;
    let submit = || async {
        let mut tx = db.db().begin().await.unwrap();
        let result = builtin::submit(
            &mut tx,
            BuiltinJob {
                org_id: rig.org,
                project_id: rig.project,
                created_by: lab.user.to_string(),
                kind: "IMPORT".into(),
                task: "import_model".into(),
                inputs: json!({}),
                files: vec![],
                grants: vec![],
                node_id: None,
                subject: json!({}),
            },
        )
        .await;
        if result.is_ok() {
            tx.commit().await.unwrap();
        }
        result
    };
    let (left, right) = tokio::join!(submit(), submit());
    assert_ne!(left.is_ok(), right.is_ok(), "{left:?} {right:?}");
    assert_eq!(db.count("team_queue").await, 1);
    let mut edit = db.db().begin().await.unwrap();
    sqlx::query("SELECT org_id FROM team_settings FOR UPDATE")
        .execute(&mut *edit)
        .await
        .unwrap();
    sqlx::query("DELETE FROM team_limits")
        .execute(&mut *edit)
        .await
        .unwrap();
    sqlx::query("INSERT INTO team_limits VALUES($1,$2,1,1,90,'{}',false)")
        .bind(rig.org)
        .bind(lab.user.as_uuid())
        .execute(&mut *edit)
        .await
        .unwrap();
    let (result, ()) = tokio::join!(submit(), async {
        tokio::time::timeout(Duration::from_secs(5),async {
            while !sqlx::query_scalar::<_,bool>("SELECT EXISTS(SELECT FROM pg_stat_activity WHERE datname=current_database() AND wait_event_type='Lock' AND pid<>pg_backend_pid())").fetch_one(db.pool()).await.unwrap(){
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        }).await.unwrap();
        edit.commit().await.unwrap();
    });
    assert_eq!(result.unwrap_err().code(), "MRL-QUOTA-430");
    use mrl_server::modules::submission::probe::{self, NewProbe, ProbeSpec};
    let spec = ProbeSpec {
        algorithm: "sft".into(),
        base_model_version_id: mrl_domain::ids::ModelVersionId::new().to_string(),
        dataset_version_ids: vec![],
        reward_version_id: None,
        target_resources: None,
        seeds: json!({}),
        resolved: json!({}),
    };
    let error = probe::start(
        db.db(),
        &NewProbe {
            org: rig.org,
            project: rig.project,
            created_by: &lab.user.to_string(),
            spec: &spec,
            engine_version_id: Uuid::now_v7(),
            estimator_version: "fake@1".into(),
            calibration_key: "test".into(),
            inputs_sha256: vec![0; 32],
            node_ids: vec![],
            timeout_seconds: 10,
            max_runtime_seconds: 10,
            target_device: None,
        },
    )
    .await
    .unwrap_err();
    assert_eq!(error.code(), "MRL-QUOTA-430");
    let retry = rig.submit(db, lab.user).await;
    db.seed(&format!(
        "UPDATE jobs SET state='RETRY_WAIT' WHERE id='{retry}'"
    ))
    .await;
    use mrl_server::modules::jobs::{JobChange, JobTransitions};
    let mut tx = db.db().begin().await.unwrap();
    let row = JobTransitions::lock(&mut tx, rig.org, retry)
        .await
        .unwrap()
        .unwrap();
    let error = JobTransitions::apply(
        &mut tx,
        &row,
        mrl_domain::state::JobEvent::Retry,
        mrl_domain::state::Owner::Scheduler,
        JobChange::default(),
    )
    .await
    .unwrap_err();
    assert_eq!(error.code(), "MRL-QUOTA-430");
    tx.rollback().await.unwrap();
    lab.core.stop().await;
}

#[tokio::test]
#[ignore = "PostgreSQL"]
async fn shared_roles_use_one_device_and_incompatible_jobs_never_win() {
    let lab = Lab::new().await;
    let (_, u) = lab.member().await;
    let rig = Rig::new(&lab).await;
    let db = &lab.core.db;
    let a = rig.submit(db, u).await;
    let b = rig.submit(db, lab.user).await;
    db.seed(&format!(
        "INSERT INTO team_limits VALUES('{}','{}',1,1,60,'{{}}',true)",
        rig.org,
        u.as_uuid()
    ))
    .await;
    let role = json!({"role":"trainer","replicas":1,"gpu_count":1,"cpu_millis":1,"mem_bytes":1,"gpu":{"shared":true}});
    let mut rollout = role.clone();
    rollout["role"] = json!("rollout");
    sqlx::query("UPDATE jobs SET resource_request=$1 WHERE id=$2")
        .bind(json!({"roles":[role,rollout]}))
        .bind(a)
        .execute(db.pool())
        .await
        .unwrap();
    assert!(rig.admit(db, a).await);
    assert!(!rig.admit(db, b).await);
    let exp = Uuid::now_v7();
    let run = Uuid::now_v7();
    db.seed(&format!("INSERT INTO experiments(id,org_id,project_id,name,created_by) VALUES('{exp}','{o}','{project}','Engine','test');
        INSERT INTO runs(id,org_id,project_id,experiment_id,name,kind,algorithm_id,base_model_version_id,submit_key,submit_fingerprint,created_by) VALUES
        ('{run}','{o}','{project}','{exp}','Pinned','TRAIN','sft',gen_random_uuid(),'engine','x','local');
        INSERT INTO run_configs(run_id,org_id,submitted,resolved,resolved_sha256,dataset_version_ids,seeds)
        VALUES('{run}','{o}','{{}}','{{}}',decode(repeat('00',32),'hex'),'{{}}','{{}}');
        UPDATE jobs SET run_id='{run}',kind='TRAIN' WHERE id='{a}'",o=rig.org,project=rig.project)).await;
    assert!(!rig.admit(db, b).await);
    db.seed(&format!(
        "UPDATE runs SET engine_version_id=gen_random_uuid() WHERE id='{run}'"
    ))
    .await;
    assert!(rig.admit(db, b).await);
    lab.core.stop().await;
}

#[tokio::test]
#[ignore = "PostgreSQL"]
async fn member_beyond_project_cutoff_cannot_block_the_head() {
    let lab = Lab::new().await;
    let (_, u) = lab.member().await;
    let rig = Rig::new(&lab).await;
    let db = &lab.core.db;
    let first = rig.submit(db, lab.user).await;
    db.seed(&format!("INSERT INTO jobs(id,org_id,project_id,kind,state,queued_at,resource_request,retry_policy,created_by)
        SELECT gen_random_uuid(),org_id,project_id,kind,state,now(),resource_request,retry_policy,created_by FROM jobs CROSS JOIN generate_series(1,99) WHERE id='{first}';
        INSERT INTO team_limits VALUES('{}','{}',1,10,3600,'{{}}',true)",rig.org,u.as_uuid())).await;
    rig.submit(db, u).await;
    assert!(rig.admit(db, first).await);
    lab.core.stop().await;
}

#[tokio::test]
#[ignore = "PostgreSQL"]
async fn refuses_an_upgrade_with_a_different_direct_address() {
    let lab = Lab::new().await;
    let mut cfg = lab.core.config.clone();
    cfg.team.bootstrap.as_mut().unwrap().address = "https://lab.example:8444".into();
    lab.core
        .server
        .shutdown()
        .await
        .unwrap_or_else(|e| panic!("{}", e.explain()));
    let start = CoreServer::try_start(cfg, lab.core.db, Arc::default()).await;
    assert!(start.is_err(), "changed the address of an existing team");
}

#[tokio::test]
#[ignore = "PostgreSQL"]
async fn both_queue_cutoffs_rank_priority_before_fifo() {
    let lab = Lab::new().await;
    let rig = Rig::new(&lab).await;
    let db = &lab.core.db;
    let first = rig.submit(db, lab.user).await;
    let second = rig.submit(db, lab.user).await;
    db.seed(&format!(
        "UPDATE jobs SET priority=5 WHERE id='{second}';
        INSERT INTO team_limits VALUES('{}','{}',1,1,60,'{{}}',false)",
        rig.org,
        lab.user.as_uuid()
    ))
    .await;
    let winner:Uuid=sqlx::query_scalar("SELECT id FROM team_queue WHERE member_position<=max_queued AND id=(SELECT id FROM jobs ORDER BY priority DESC,queued_at,id LIMIT 1)").fetch_one(db.pool()).await.unwrap();
    assert_eq!(winner, second);
    assert!(!rig.admit(db, first).await);
    assert!(rig.admit(db, second).await);
    lab.core.stop().await;
}

#[tokio::test]
#[ignore = "PostgreSQL"]
async fn across_node_contender_competes_on_the_shared_node_only() {
    let lab = Lab::new().await;
    let rig = Rig::new(&lab).await;
    let (_, u) = lab.member().await;
    let db = &lab.core.db;
    let low = rig.submit(db, lab.user).await;
    let high = rig.submit(db, u).await;
    let b = Uuid::now_v7();
    let a = rig.node;
    db.seed(&format!(r#"INSERT INTO compute_nodes(id,pool_id,hostname,lifecycle,status,inventory)
         SELECT '{b}',pool_id,'rollout',lifecycle,status,inventory FROM compute_nodes WHERE id='{a}';
         INSERT INTO gpu_devices(id,node_id,vendor,device_uuid,index_on_node,model,arch,vram_total_bytes) VALUES(gen_random_uuid(),'{b}','nvidia','gpu-b',0,'Simulated','sm_80',10000000);
         INSERT INTO team_limits VALUES('{o}','{owner}',1,1,60,'{{{a}}}',false),('{o}','{u}',2,1,60,'{{}}',true);
         INSERT INTO link_checks(id,org_id,project_id,node_a,node_b,address,port,state,job_a,side_a,result,created_by,finished_at)
         VALUES(gen_random_uuid(),'{o}','{p}','{b}','{a}','192.0.2.10',8000,'DONE','{high}',
         '{{"role":"listen","connected":true,"peer":"192.0.2.11"}}','{{"ready":true,"method":"tcp"}}','test',now())"#,o=rig.org,p=rig.project,owner=lab.user.as_uuid(),u=u.as_uuid())).await;
    let role = |name: &str, id| json!({"role":name,"replicas":1,"gpu_count":1,"cpu_millis":1,"mem_bytes":1,"node_ids":[NodeId::from_uuid(id)]});
    for (roles, admit) in [
        (json!([role("trainer", a), role("rollout", b)]), false),
        (json!([role("trainer", b)]), true),
    ] {
        sqlx::query("UPDATE jobs SET resource_request=$1 WHERE id=$2")
            .bind(json!({"roles":roles}))
            .bind(high)
            .execute(db.pool())
            .await
            .unwrap();
        assert_eq!(rig.admit(db, low).await, admit);
    }
    lab.core.stop().await;
}

#[tokio::test]
#[ignore = "PostgreSQL"]
async fn upgrade_restores_machine_requests_and_keeps_the_old_scheduler_usable() {
    let lab = Lab::new().await;
    let rig = Rig::new(&lab).await;
    let db = &lab.core.db;
    db.seed("DROP TABLE IF EXISTS team_requests;
        CREATE TABLE team_requests(job_id uuid PRIMARY KEY REFERENCES jobs ON DELETE CASCADE,original jsonb NOT NULL);
        DROP TABLE team_grants;
        ALTER TABLE team_settings DROP COLUMN deleted_at;
        ALTER TABLE team_pauses DROP COLUMN pause_version,DROP COLUMN min_step,DROP COLUMN queued_version;").await;
    for state in ["QUEUED", "RUNNING", "PAUSED", "RETRY_WAIT"] {
        let id = rig.submit(db, lab.user).await;
        db.seed(&format!(
            "INSERT INTO team_requests SELECT id,resource_request FROM jobs WHERE id='{id}';
            UPDATE jobs SET state='{state}',resource_request=jsonb_set(resource_request,'{{roles,0,node_ids}}',jsonb_build_array('{}'::text)) WHERE id='{id}'",NodeId::new()
        ))
        .await;
    }
    db.seed(include_str!("../../../migrations/43002_team_access.sql"))
        .await;
    assert_eq!(
        db.count("jobs WHERE resource_request #> '{roles,0,node_ids}' IS NULL")
            .await,
        4
    );
    assert_eq!(db.count("team_requests").await, 4);
    // The previous release can still read original pins and write its old pause shape.
    db.seed(
        "INSERT INTO team_pauses(job_id,epoch,checkpoint_id,waiting_for)
        SELECT job_id,1,gen_random_uuid(),gen_random_uuid() FROM team_requests LIMIT 1;
        DELETE FROM team_pauses;",
    )
    .await;
    use mrl_domain::state::{JobEvent, Owner};
    use mrl_server::modules::jobs::{JobChange, JobTransitions};
    let mut tx = db.db().begin().await.unwrap();
    let paused: JobRow = sqlx::query_as("SELECT * FROM jobs WHERE state='PAUSED' FOR UPDATE")
        .fetch_one(&mut *tx)
        .await
        .unwrap();
    let resumed = JobTransitions::apply(
        &mut tx,
        &paused,
        JobEvent::Resume,
        Owner::Jobs,
        JobChange::default(),
    )
    .await
    .unwrap();
    let queued = JobTransitions::apply(
        &mut tx,
        &resumed,
        JobEvent::Requeue,
        Owner::Jobs,
        JobChange::default(),
    )
    .await
    .unwrap();
    assert!(queued.resource_request["roles"][0]["node_ids"].is_null());
    tx.commit().await.unwrap();

    // A failed readiness check brought back the old binary after migration.
    // It saved and narrowed the job again. No SQL migration will rerun.
    let cfg = lab.core.config.clone();
    let core = lab.core.restart(cfg.clone()).await;
    core.db.seed(&format!("INSERT INTO team_requests SELECT id,resource_request FROM jobs ON CONFLICT DO NOTHING;
        UPDATE jobs SET resource_request=jsonb_set(resource_request,'{{roles,0,node_ids}}',jsonb_build_array('{}'::text))",NodeId::new())).await;
    let core = core.restart(cfg.clone()).await;
    assert_eq!(
        core.db
            .count("jobs WHERE resource_request #> '{roles,0,node_ids}' IS NULL")
            .await,
        4
    );
    // A later intentional edit must survive a normal restart.
    core.db.seed(&format!("UPDATE jobs SET resource_request=jsonb_set(resource_request,'{{roles,0,node_ids}}',jsonb_build_array('{}'::text))",NodeId::new())).await;
    let core = core.restart(cfg).await;
    assert_eq!(
        core.db
            .count("jobs WHERE resource_request #> '{roles,0,node_ids}' IS NOT NULL")
            .await,
        4
    );
    core.stop().await;
}

#[tokio::test]
#[ignore = "PostgreSQL"]
async fn download_loses_access_between_log_pages() {
    let lab = Lab::new().await;
    let (auth, u) = lab.member().await;
    let rig = Rig::new(&lab).await;
    let seed = crate::p22_telemetry::seed_run_in(
        &lab.core.db,
        crate::p22_telemetry::Seeded {
            org: rig.org,
            project: rig.project,
            run: Uuid::now_v7(),
            job: Uuid::now_v7(),
            attempt: Uuid::now_v7(),
            attempt_no: 1,
            node: rig.node,
        },
        json!({}),
    )
    .await;
    let insert = |from, to, text: &str| {
        format!(
            r#"INSERT INTO log_chunks(org_id,run_id,attempt_id,rank,stream,"offset",data)
        SELECT '{}','{}','{}',0,'stdout',n,convert_to('{text}', 'UTF8') FROM generate_series({from},{to}) n"#,
            rig.org, seed.run, seed.attempt
        )
    };
    lab.core.db.seed(&insert(1, 2001, &"a".repeat(8192))).await;
    let Auth::Bearer(jwt) = auth else { panic!() };
    let mut response = reqwest::Client::new()
        .get(format!(
            "{}/api/v1/runs/{}/logs:download",
            lab.address,
            RunId::from_uuid(seed.run)
        ))
        .bearer_auth(jwt)
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap();
    assert!(response.chunk().await.unwrap().is_some());
    assert_eq!(
        lab.change(json!({"action":"member","user":u.to_string(),"revision":1}))
            .await
            .status,
        200
    );
    lab.core.db.seed(&insert(2002, 2002, "secret")).await;
    assert!(!response.text().await.unwrap().contains("secret"));
    lab.core.stop().await;
}

#[tokio::test]
#[ignore = "PostgreSQL"]
async fn fair_order_reserves_capacity_for_both_higher_ranked_jobs() {
    let lab = Lab::new().await;
    let rig = Rig::new(&lab).await;
    let (_, member) = lab.member().await;
    let db = &lab.core.db;
    let low = rig.submit(db, lab.user).await;
    let first = rig.submit(db, member).await;
    let second = rig.submit(db, member).await;
    db.seed(&format!(
        "INSERT INTO gpu_devices(id,node_id,vendor,device_uuid,index_on_node,model,arch,vram_total_bytes)
         VALUES(gen_random_uuid(),'{node}','nvidia','second',1,'Simulated','sm_80',10000000);
         INSERT INTO team_limits VALUES('{org}','{user}',2,2,60,'{{}}',true)",
        node=rig.node, org=rig.org, user=member.as_uuid()
    )).await;
    assert!(rig.admit(db, first).await);
    assert!(rig.admit(db, second).await);
    assert!(
        !rig.admit(db, low).await,
        "both higher-ranked jobs need the two GPUs"
    );
    // If only one higher-ranked job can run, leave the other GPU usable.
    db.seed("UPDATE team_limits SET max_gpus=1").await;
    assert!(rig.admit(db, first).await);
    assert!(!rig.admit(db, second).await);
    assert!(rig.admit(db, low).await);
    lab.core.stop().await;
}

#[tokio::test]
#[ignore = "PostgreSQL"]
async fn fair_order_charges_a_job_that_fits_only_after_repacking() {
    let lab = Lab::new().await;
    let rig = Rig::new(&lab).await;
    let (_, fresh) = lab.member().await;
    let (_, recent) = lab.member().await;
    let db = &lab.core.db;
    let low = rig.submit(db, lab.user).await;
    let h2 = rig.submit(db, recent).await;
    let h1 = rig.submit(db, fresh).await;
    let h3 = rig.submit(db, recent).await;
    // H2's earlier attempt puts H1 first in fair order, ahead of H2 and H3.
    assert!(rig.reserve(db, h2).await);
    let b = Uuid::now_v7();
    db.seed(&format!(
        "UPDATE resource_reservations SET state='RELEASED',created_at=now()-interval '1 hour',released_at=now();
         UPDATE reservation_devices SET active=false;
         INSERT INTO team_limits VALUES('{org}','{fresh}',1,1,60,'{{}}',true),('{org}','{recent}',2,2,60,'{{}}',true);
         INSERT INTO compute_nodes(id,pool_id,hostname,lifecycle,status,inventory)
         SELECT '{b}',pool_id,'second',lifecycle,status,inventory FROM compute_nodes WHERE id='{a}';
         INSERT INTO gpu_devices(id,node_id,vendor,device_uuid,index_on_node,model,arch,vram_total_bytes)
         SELECT gen_random_uuid(),'{b}',vendor,'gpu-b-'||n,n,model,arch,vram_total_bytes FROM gpu_devices CROSS JOIN generate_series(0,1) n WHERE node_id='{a}';
         UPDATE jobs SET resource_request=jsonb_set(resource_request,'{{roles,0,node_ids}}',jsonb_build_array(CASE WHEN id='{low}' THEN '{pin_b}' ELSE '{pin_a}' END))
         WHERE id IN ('{low}','{h2}')",
        org=rig.org, fresh=fresh.as_uuid(), recent=recent.as_uuid(), a=rig.node,
        pin_a=NodeId::from_uuid(rig.node), pin_b=NodeId::from_uuid(b)
    )).await;
    for job in [h2, h1, h3] {
        assert!(rig.admit(db, job).await);
    }
    // Low moves H1 from A to B. H2 now takes A, leaving no GPU for H3.
    assert!(!rig.admit(db, low).await, "low displaced H3");
    lab.core.stop().await;
}

#[tokio::test]
#[ignore = "PostgreSQL"]
async fn fair_order_checks_remaining_cpu_memory_and_gpu_fit() {
    let lab = Lab::new().await;
    let rig = Rig::new(&lab).await;
    let (_, u) = lab.member().await;
    let db = &lab.core.db;
    let low = rig.submit(db, lab.user).await;
    let high = rig.submit(db, u).await;
    db.seed(&format!("INSERT INTO gpu_devices(id,node_id,vendor,device_uuid,index_on_node,model,arch,vram_total_bytes)
        VALUES(gen_random_uuid(),'{a}','nvidia','gpu-small',1,'Small','sm_80',5000000);
        INSERT INTO team_limits VALUES('{o}','{u}',1,1,60,'{{}}',true)",a=rig.node,o=rig.org,u=u.as_uuid())).await;
    let mut admitted = vec![];
    for (cpu, mem, model, min_vram) in [
        (1, 1, "Small", 9000000),
        (3000, 1, "Small", 9000000),
        (1, 600000, "Small", 9000000),
        (1, 1, "Simulated", 9000000),
        (1, 1, "Simulated", 4000000),
    ] {
        for (id, gpu) in [
            (low, json!({"models":[model]})),
            (high, json!({"min_vram_bytes":min_vram})),
        ] {
            sqlx::query("UPDATE jobs SET resource_request=$1 WHERE id=$2")
                .bind(json!({"roles":[{"role":"trainer","replicas":1,"gpu_count":1,"gpu":gpu,"cpu_millis":cpu,"mem_bytes":mem}]}))
                .bind(id).execute(db.pool()).await.unwrap();
        }
        admitted.push(rig.admit(db, low).await);
    }
    assert_eq!(admitted, [true, false, false, false, true]);
    lab.core.stop().await;
}

#[tokio::test]
#[ignore = "PostgreSQL"]
async fn fair_order_predicts_retry_avoidance_before_taking_a_pinned_gpu() {
    let lab = Lab::new().await;
    let rig = Rig::new(&lab).await;
    let (_, u) = lab.member().await;
    let db = &lab.core.db;
    let low = rig.submit(db, lab.user).await;
    rig.submit(db, u).await;
    let b = Uuid::now_v7();
    db.seed(&format!("INSERT INTO compute_nodes(id,pool_id,hostname,lifecycle,status,inventory)
        SELECT '{b}',pool_id,'second',lifecycle,status,inventory FROM compute_nodes WHERE id='{a}';
        INSERT INTO gpu_devices(id,node_id,vendor,device_uuid,index_on_node,model,arch,vram_total_bytes) VALUES(gen_random_uuid(),'{b}','nvidia','gpu-b',0,'Simulated','sm_80',10000000);
        INSERT INTO team_limits VALUES('{o}','{u}',1,1,60,'{{{b}}}',true)",a=rig.node,o=rig.org,u=u.as_uuid())).await;
    assert!(rig.admit(db, low).await);
    db.seed(&format!(
        "INSERT INTO job_attempts(id,org_id,job_id,attempt_no,epoch,state,failure_class)
        VALUES('{attempt}','{o}','{low}',1,1,'LOST','NODE_LOST');
        INSERT INTO attempt_placements(attempt_id,node_id,org_id,node_rank,rank_lo,rank_hi)
        VALUES('{attempt}','{a}','{o}',0,0,0)",
        attempt = Uuid::now_v7(),
        a = rig.node,
        o = rig.org
    ))
    .await;
    assert!(!rig.admit(db, low).await);
    lab.core.stop().await;
}

// The replacement still has the same role. Reading after authorization alone
// would silently grant access under a different binding.
async fn racing_server(lab: &Lab) -> crate::server::TestServer {
    use mrl_server::seams::{Authorizer, Decision, RequestContext, Resource, SeamError};
    struct Replace(mrl_server::db::Db, Arc<dyn Authorizer>);
    #[async_trait::async_trait]
    impl Authorizer for Replace {
        async fn authorize(
            &self,
            ctx: &RequestContext,
            action: &str,
            res: &Resource,
        ) -> Result<Decision, SeamError> {
            let decision = self.1.authorize(ctx, action, res).await?;
            if decision == Decision::Allow
                && matches!(
                    action,
                    "streams.subscribe"
                        | "metrics_logs.download"
                        | "compute.read"
                        | "compute.manage"
                        | "uploads.write"
                        | "lineage.read"
                        | "datasets.export"
                )
            {
                let u = ctx.principal.id.parse::<UserId>().unwrap();
                let changed=sqlx::query("WITH removed AS (DELETE FROM role_bindings WHERE principal_kind='user' AND principal_id=$1 AND scope_kind='org' RETURNING *)
                    INSERT INTO role_bindings(id,org_id,principal_kind,principal_id,scope_kind,scope_id,role)
                    SELECT gen_random_uuid(),org_id,principal_kind,principal_id,scope_kind,scope_id,role FROM removed")
                    .bind(u.as_uuid()).execute(self.0.pool()).await.unwrap();
                assert_eq!(changed.rows_affected(), 1);
            }
            Ok(decision)
        }
    }
    let cfg = lab.core.config.clone();
    let db = lab.core.db.db();
    let mut seams = mrl_server::modules::auth::production_seams(
        &cfg,
        db,
        lab.core.secrets.clone(),
        crate::server::TEST_SECRET,
    )
    .await
    .unwrap()
    .build(cfg.server.mode)
    .unwrap();
    seams.authorizer = Arc::new(Replace(db.clone(), seams.authorizer));
    let modules = mrl_server::registry::modules_with_audit(db, &cfg, seams.audit.clone());
    crate::server::TestServer::start(cfg, seams, modules)
        .await
        .unwrap()
}

#[tokio::test]
#[ignore = "PostgreSQL"]
async fn platform_machine_feed_stops_when_caller_org_revokes_access() {
    let lab = Lab::new().await;
    let (member, user) = lab.member().await;
    let rig = Rig::new(&lab).await;
    lab.core
        .db
        .seed(&format!(
            "UPDATE compute_pools SET org_id=NULL WHERE id='{}'",
            rig.pool
        ))
        .await;
    let Auth::Bearer(jwt) = member else { panic!() };
    let mut stream = reqwest::Client::new()
        .get(format!(
            "{}/api/v1/machines/{}/live",
            lab.address,
            NodeId::from_uuid(rig.node)
        ))
        .bearer_auth(jwt)
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap();
    assert!(stream.chunk().await.unwrap().is_some());
    let revoked = lab
        .change(json!({"action":"member","user":user.to_string(),"revision":1}))
        .await;
    assert_eq!(revoked.status, 200);
    lab.core
        .db
        .seed("UPDATE compute_nodes SET status='OFFLINE'")
        .await;
    assert!(tokio::time::timeout(Duration::from_secs(5), stream.chunk())
        .await
        .unwrap()
        .unwrap()
        .is_none());
    lab.core.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "PostgreSQL"]
async fn connected_team_machine_probes_both_directions_with_owner_grants() {
    use mrl_agent::{attempts::service::AttemptsService, registry::AgentService};
    use tokio_util::sync::CancellationToken;
    let lab = Lab::new().await;
    let rig = Rig::new(&lab).await;
    let mut cfg = lab.core.config.clone();
    cfg.server.roles.push(mrl_server::config::Role::Gateway);
    let core = lab.core.restart(cfg).await;
    let token = core
        .call(
            Method::POST,
            &format!(
                "/api/v1/pools/{}/enrollment-tokens",
                mrl_domain::ids::PoolId::from_uuid(rig.pool)
            ),
            &lab.owner,
            Some(json!({})),
        )
        .await;
    assert_eq!(token.status, 201, "{}", token.text());
    let agent = crate::agent::gateway::TestAgent::new(1, |cfg| {
        cfg.transfer.server_url = Some(format!("http://{}", core.server.api()))
    });
    let node = mrl_agent::enroll::enroll_dial(
        &agent.ctx,
        &core.server.running().grpc_addr().unwrap().to_string(),
        token.json()["token"].as_str().unwrap(),
        mrl_agent::transports::TransportKind::Direct,
        false,
    )
    .await
    .unwrap()
    .link
    .node_id;
    let stop = CancellationToken::new();
    let attempts = tokio::spawn({
        let (ctx, stop) = (agent.ctx.clone(), stop.clone());
        async move { AttemptsService::new().run(ctx, stop).await }
    });
    let link = agent.run();
    tokio::time::timeout(Duration::from_secs(10), async {
        while core
            .db
            .count("compute_nodes WHERE session_holder IS NOT NULL AND status='ONLINE'")
            .await
            == 0
        {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .unwrap();
    let r = core
        .call(
            Method::POST,
            &format!("/api/v1/machines/{node}/transfer-check"),
            &lab.owner,
            Some(json!({})),
        )
        .await;
    let grants = core
        .db
        .count("team_grants g JOIN role_bindings r ON g.binding=r.id WHERE r.role='owner'")
        .await;
    stop.cancel();
    attempts.await.unwrap().unwrap();
    link.stop().await;
    core.stop().await;
    assert_eq!(r.status, 200, "{}", r.text());
    assert_eq!(r.json()["bytes"], 17 << 20);
    assert_eq!(grants, 2);
}
