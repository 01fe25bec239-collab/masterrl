//! Real placement, durable commands and scheduler reports on isolated databases.
use crate::pg::TestDb;
use mrl_domain::ids::{AttemptId, NodeId};
use mrl_domain::state::{JobEvent, Owner};
use mrl_proto::agent::v1::{
    agent_message::Body, command::Kind, AgentMessage, AttemptPhase, AttemptStatus, Lane,
    LaunchAttempt,
};
use mrl_proto::worker::v1::ExitKind;
use mrl_server::modules::{
    compute::{ComputeProvider, LocalAgentPool},
    gang::{self, Barrier, Plan},
    jobs::{AttemptRow, Chains, JobChange, JobTransitions, NewJob},
    nodes::{
        commands::{CommandKind, CommandSender, NewCommand},
        lanes::{LaneItem, LaneKind, LaneRouter},
        NodesModule,
    },
    scheduler::{
        launch::{attempt_ref, Transfer},
        pipeline::{Demand, Fit, LaunchContributor, LaunchPlan, PoolInfo},
        registry, SchedulerModule,
    },
};
use serde_json::{json, Value};
use std::{sync::Arc, time::Duration};
use uuid::Uuid;

struct Lab {
    db: TestDb,
    pool: PoolInfo,
    org: Uuid,
    project: Uuid,
    ids: [Uuid; 2],
    request: Value,
}
impl Lab {
    async fn new() -> Self {
        let db = TestDb::new().await;
        let org = Uuid::now_v7();
        let project = Uuid::now_v7();
        let pool = PoolInfo {
            id: Uuid::now_v7(),
            org_id: Some(org),
            name: "lab".into(),
            provider_kind: "agent".into(),
            flags: vec![],
            scheduling_policy: json!({}),
            lease_ttl: Duration::from_secs(90),
        };
        sqlx::query(
            "INSERT INTO compute_pools(id,org_id,name)
             VALUES($1,$2,'lab')",
        )
        .bind(pool.id)
        .bind(org)
        .execute(db.pool())
        .await
        .unwrap();
        let ids = [Uuid::now_v7(), Uuid::now_v7()];
        for (i, n) in ids.iter().enumerate() {
            sqlx::query(
                "INSERT INTO compute_nodes(id,pool_id,hostname,lifecycle,status,inventory)
             VALUES ($1,$2,'test','STATIC','ONLINE',$3)",
            )
            .bind(n)
            .bind(pool.id)
            .bind(json!({"platform":"PLATFORM_LINUX","cpu_cores":4,"ram_bytes":8589934592_u64}))
            .execute(db.pool())
            .await
            .unwrap();
            sqlx::query(
                "INSERT INTO gpu_devices(id,node_id,vendor,device_uuid,index_on_node,
             model,arch,vram_total_bytes)
             VALUES ($1,$2,'nvidia','gpu',0,'test','sm_80',$3)",
            )
            .bind(Uuid::now_v7())
            .bind(n)
            .bind((4 + 2 * i as i64) << 30)
            .execute(db.pool())
            .await
            .unwrap();
        }
        let request = json!({"roles":[{
            "role":"trainer", "replicas":2, "gpu_count":1,
            "gpu":{"vendor":"nvidia","min_vram_bytes":4_u64<<30},
            "node_ids":ids.map(NodeId::from_uuid), "cpu_millis":100, "mem_bytes":1<<20
        }]});
        Self {
            db,
            pool,
            org,
            project,
            ids,
            request,
        }
    }
    async fn queue(&self) -> Uuid {
        let mut tx = self.db.db().begin().await.unwrap();
        let exp = Uuid::now_v7();
        let run = Uuid::now_v7();
        sqlx::query(
            "INSERT INTO experiments(id,org_id,project_id,name,created_by)
             VALUES($1,$2,$3,$1::text,'test')",
        )
        .bind(exp)
        .bind(self.org)
        .bind(self.project)
        .execute(&mut *tx)
        .await
        .unwrap();
        sqlx::query(
            "INSERT INTO runs(id,org_id,project_id,experiment_id,name,kind,algorithm_id,
             base_model_version_id,submit_key,submit_fingerprint,created_by)
             VALUES($1,$2,$3,$4,'train','TRAIN','sft',$5,$6,'\\x00','test')",
        )
        .bind(run)
        .bind(self.org)
        .bind(self.project)
        .bind(exp)
        .bind(Uuid::now_v7())
        .bind(run.to_string())
        .execute(&mut *tx)
        .await
        .unwrap();
        let j = NewJob {
            id: Uuid::now_v7(),
            org_id: self.org,
            project_id: self.project,
            kind: "TRAIN".into(),
            run_id: Some(run),
            subject_ref: None,
            priority: 0,
            resource_request: self.request.clone(),
            retry_policy: json!({}),
            max_runtime_seconds: None,
            created_by: "test".into(),
        };
        let mut row = JobTransitions::create(&mut tx, &j).await.unwrap();
        for event in [JobEvent::Submit, JobEvent::Accept] {
            row = JobTransitions::apply(&mut tx, &row, event, Owner::Jobs, JobChange::default())
                .await
                .unwrap();
        }
        tx.commit().await.unwrap();
        j.id
    }
    async fn link(&self) {
        let j = self.queue().await;
        sqlx::query(
            "INSERT INTO link_checks(id,org_id,project_id,node_a,node_b,address,port,state,job_a,
             side_a,side_b,result,created_by,finished_at)
             VALUES($1,$2,$3,$4,$5,'10.0.0.1',29500,'DONE',$6,$7,$8,$9,'test',now())",
        )
 .bind(Uuid::now_v7()).bind(self.org).bind(self.project).bind(self.ids[0]).bind(self.ids[1]).bind(j)
 .bind(json!({"role":"listen","connected":true,"peer":"10.0.0.2","local_ip":"10.0.0.1","interface":"eth0"}))
 .bind(json!({"role":"connect","connected":true,"interface":"wlan0","wifi":true}))
 .bind(json!({"ready":true,"method":"tcp"})).execute(self.db.pool()).await.unwrap();
    }
    async fn plan(&self) -> Result<Plan, Fit> {
        let nodes = LocalAgentPool::new(self.db.db().clone())
            .capacity(self.pool.id)
            .await
            .unwrap();
        gang::plan(
            self.db.db(),
            &self.pool,
            &Demand::from_request(&self.request).unwrap(),
            &nodes,
        )
        .await
        .unwrap()
    }
    async fn attempt(&self, j: Uuid) -> (mrl_server::db::Tx, AttemptRow) {
        let mut tx = self.db.db().begin().await.unwrap();
        let q = JobTransitions::lock(&mut tx, self.org, j)
            .await
            .unwrap()
            .unwrap();
        let placed = JobTransitions::apply(
            &mut tx,
            &q,
            JobEvent::Place,
            Owner::Scheduler,
            JobChange::default(),
        )
        .await
        .unwrap();
        sqlx::query("UPDATE jobs SET pool_id=$1 WHERE id=$2")
            .bind(self.pool.id)
            .bind(j)
            .execute(&mut *tx)
            .await
            .unwrap();
        let (_, a) = JobTransitions::launch(&mut tx, &placed, None)
            .await
            .unwrap();
        (tx, a)
    }
    async fn place(&self, j: Uuid, plan: &Plan, commit: bool) -> Option<AttemptRow> {
        let (tx, a) = self.attempt(j).await;
        let provider = LocalAgentPool::new(self.db.db().clone());
        let tx = plan.reserve(tx, &provider, &self.pool, &a).await.unwrap()?;
        if commit {
            tx.commit().await.unwrap();
        }
        Some(a)
    }
    async fn count(&self, query: &'static str) -> i64 {
        sqlx::query_scalar(query)
            .fetch_one(self.db.pool())
            .await
            .unwrap()
    }
    fn sender(&self) -> CommandSender {
        let gw = NodesModule::from_config(self.db.db().clone(), &mrl_server::Config::default())
            .gateway();
        CommandSender::new(
            &gw,
            &[CommandKind::LaunchAttempt, CommandKind::StartAttempt],
        )
    }
    async fn prepare(&self, a: &AttemptRow, n: Uuid) {
        let cmd = NewCommand::new(Kind::LaunchAttempt(LaunchAttempt {
            attempt: Some(attempt_ref(a)),
            barrier: true,
            ..Default::default()
        }))
        .attempt(AttemptId::from_uuid(a.id), a.epoch as u64);
        self.sender().send(NodeId::from_uuid(n), cmd).await.unwrap();
        sqlx::query(
            "UPDATE agent_commands SET sent_at=now(),state='COMPLETED',result=$1 WHERE node_id=$2",
        )
        .bind(json!({"accepted":true}))
        .bind(n)
        .execute(self.db.pool())
        .await
        .unwrap();
        sqlx::query(
            "INSERT INTO scheduler_attempt_reports(attempt_id,node_id,seq,prepared)
             VALUES ($1,$2,1,true)",
        )
        .bind(a.id)
        .bind(n)
        .execute(self.db.pool())
        .await
        .unwrap();
    }
    async fn advance(&self, a: &AttemptRow, commit: bool) -> Barrier {
        let mut tx = self.db.db().begin().await.unwrap();
        let audit = mrl_server::modules::audit::PgAuditSink::new(self.db.db().clone());
        let state = gang::barrier(&mut tx, &self.sender(), &audit, a)
            .await
            .unwrap();
        if commit {
            tx.commit().await.unwrap();
        }
        state
    }
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn link_platform_and_smallest_device_are_mandatory() {
    let mut lab = Lab::new().await;
    assert!(matches!(lab.plan().await,Err(Fit::Never(m)) if m.contains("Link Doctor")));
    lab.link().await;
    assert!(lab.plan().await.unwrap().wifi);
    lab.request["roles"][0]["gpu"]["min_vram_bytes"] = json!(5_u64 << 30);
    assert!(matches!(lab.plan().await,Err(Fit::Never(m)) if m.contains("smallest")));
    lab.request["roles"][0]["gpu"]["min_vram_bytes"] = json!(4_u64 << 30);
    for (platform, reason) in [
        ("PLATFORM_MACOS", "Mac"),
        ("PLATFORM_WSL2", "mirrored"),
        ("PLATFORM_WINDOWS", "mirrored"),
    ] {
        sqlx::query("UPDATE compute_nodes SET inventory=inventory || $1 WHERE id=$2")
            .bind(json!({"platform":platform}))
            .bind(lab.ids[1])
            .execute(lab.db.pool())
            .await
            .unwrap();
        assert!(matches!(lab.plan().await,Err(Fit::Never(m)) if m.contains(reason)));
    }
    sqlx::query("UPDATE compute_nodes SET inventory=inventory || $1 WHERE id=$2")
        .bind(json!({"platform":"PLATFORM_WSL2","wsl2_mirrored_networking":true}))
        .bind(lab.ids[1])
        .execute(lab.db.pool())
        .await
        .unwrap();
    assert!(lab.plan().await.is_ok());
    sqlx::query("UPDATE link_checks SET finished_at=now()-interval '8 days'")
        .execute(lab.db.pool())
        .await
        .unwrap();
    assert!(matches!(lab.plan().await,Err(Fit::Never(m)) if m.contains("Link Doctor")));
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn concurrent_placement_restart_and_release_are_atomic() {
    let lab = Lab::new().await;
    lab.link().await;
    let plan = lab.plan().await.unwrap();
    let (j, k) = (lab.queue().await, lab.queue().await);
    let last = lab.ids.iter().max().unwrap();
    sqlx::query("UPDATE compute_nodes SET status='OFFLINE' WHERE id=$1")
        .bind(last)
        .execute(lab.db.pool())
        .await
        .unwrap();
    assert!(lab.place(j, &plan, true).await.is_none());
    sqlx::query("UPDATE compute_nodes SET status='ONLINE' WHERE id=$1")
        .bind(last)
        .execute(lab.db.pool())
        .await
        .unwrap();
    lab.place(j, &plan, false).await.unwrap();
    assert_eq!(
        lab.count("SELECT count(*) FROM resource_reservations")
            .await,
        0
    );
    let (a, b) = tokio::join!(lab.place(j, &plan, true), lab.place(k, &plan, true));
    assert_ne!(a.is_some(), b.is_some());
    let a = a.or(b).unwrap();
    assert_eq!(
        lab.count("SELECT count(*) FROM resource_reservations WHERE state='ACTIVE'")
            .await,
        2
    );
    assert_eq!(lab.count("SELECT count(*) FROM job_attempts").await, 1);
    let mut tx = lab.db.db().begin().await.unwrap();
    let job = JobTransitions::lock(&mut tx, lab.org, a.job_id)
        .await
        .unwrap()
        .unwrap();
    tx.commit().await.unwrap();
    for (rank, p) in plan.placements().iter().enumerate() {
        let mut out = LaunchPlan::default();
        out.launch.engine_name = "trl".into();
        out.launch.allocation = Some(Default::default());
        gang::Launch(lab.db.db().clone())
            .contribute(&job, &a, p, &mut out)
            .await
            .unwrap();
        assert_eq!(out.launch.engine_name, "trl-distributed");
        assert!(out.launch.barrier);
        let alloc = out.launch.allocation.unwrap();
        assert_eq!(alloc.world_size, 2);
        assert_eq!(alloc.node_rank, rank as u32);
        assert_eq!(alloc.role_endpoints["master_addr"], "10.0.0.1");
        assert_eq!(alloc.role_endpoints["wifi"], "true");
        assert_eq!(alloc.role_endpoints["interface"], ["eth0", "wlan0"][rank]);
    }
    lab.prepare(&a, lab.ids[0]).await;
    assert_eq!(lab.advance(&a, true).await, Barrier::Waiting);
    lab.prepare(&a, lab.ids[1]).await;
    let starts = "SELECT count(*) FROM agent_commands WHERE kind='StartAttempt'";
    // The second machine can begin draining after it accepted its launch.
    sqlx::query("UPDATE compute_nodes SET status='DRAINING' WHERE id=$1")
        .bind(lab.ids[1])
        .execute(lab.db.pool())
        .await
        .unwrap();
    assert!(matches!(lab.advance(&a, true).await, Barrier::Failed(_)));
    assert_eq!(lab.count(starts).await, 0);
    sqlx::query("UPDATE compute_nodes SET status='ONLINE' WHERE id=$1")
        .bind(lab.ids[1])
        .execute(lab.db.pool())
        .await
        .unwrap();
    assert_eq!(lab.advance(&a, false).await, Barrier::Released);
    assert_eq!(lab.count(starts).await, 0);
    let (one, two) = tokio::join!(lab.advance(&a, true), lab.advance(&a, true));
    assert_eq!((one, two), (Barrier::Released, Barrier::Released));
    assert_eq!(lab.count(starts).await, 2);
    assert_eq!(
        lab.count(
            "SELECT count(*) FROM agent_commands c JOIN trainer_gangs g USING (attempt_id)
         WHERE c.kind='StartAttempt' AND c.not_after=g.deadline"
        )
        .await,
        2
    );
    let mut tx = lab.db.db().begin().await.unwrap();
    sqlx::query("UPDATE agent_commands SET sent_at=now(),state='SENT' WHERE kind='StartAttempt'")
        .execute(&mut *tx)
        .await
        .unwrap();
    for phase in [AttemptPhase::Running, AttemptPhase::Exited] {
        let status = AttemptStatus {
            attempt: Some(attempt_ref(&a)),
            phase: phase as i32,
            exit_kind: ExitKind::Completed as i32,
            ..Default::default()
        };
        for (node, hold) in [(lab.ids[1], true), (lab.ids[1], true), (lab.ids[0], false)] {
            assert_eq!(
                gang::hold_report(&mut tx, &a, node, &status).await.unwrap(),
                hold
            );
        }
    }
    tx.rollback().await.unwrap();
    sqlx::query(
        "UPDATE agent_commands SET state='FAILED' WHERE node_id=$1 AND kind='StartAttempt'",
    )
    .bind(lab.ids[1])
    .execute(lab.db.pool())
    .await
    .unwrap();
    assert!(matches!(lab.advance(&a, true).await, Barrier::Failed(_)));
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn timeout_persists_and_member_failure_ends_the_whole_attempt() {
    let lab = Lab::new().await;
    lab.link().await;
    let a = lab
        .place(lab.queue().await, &lab.plan().await.unwrap(), true)
        .await
        .unwrap();
    for n in lab.ids {
        lab.prepare(&a, n).await;
    }
    sqlx::query("UPDATE trainer_gangs SET deadline=now()-interval '1 second'")
        .execute(lab.db.pool())
        .await
        .unwrap();
    assert!(matches!(lab.advance(&a, true).await, Barrier::Failed(_)));
    assert_eq!(
        lab.count("SELECT count(*) FROM agent_commands WHERE kind='StartAttempt'")
            .await,
        0
    );
    let cfg = mrl_server::Config::default();
    let db = lab.db.db();
    let gw = NodesModule::from_config(db.clone(), &cfg).gateway();
    let lanes = LaneRouter::new();
    let audit = Arc::new(mrl_server::modules::audit::PgAuditSink::new(db.clone()));
    let _s = SchedulerModule::with_parts(
        db.clone(),
        cfg.scheduler.clone(),
        &gw,
        &lanes,
        Chains::registered(db, &cfg),
        registry::pipeline(db, &cfg, audit),
        Transfer::from_config(db, &cfg),
    );
    let status = AttemptStatus {
        attempt: Some(attempt_ref(&a)),
        phase: AttemptPhase::Exited as i32,
        exit_kind: ExitKind::Failed as i32,
        ..Default::default()
    };
    let mut tx = db.begin().await.unwrap();
    assert!(!gang::hold_report(&mut tx, &a, lab.ids[1], &status)
        .await
        .unwrap());
    tx.commit().await.unwrap();
    let sink = lanes.control_sink("attempt_status").unwrap();
    for seq in [3, 3, 2] {
        sink.deliver(LaneItem {
            node_id: lab.ids[1],
            session_epoch: 1,
            lane: LaneKind::Control,
            stream: Lane::Control,
            seq,
            dropped_before: 0,
            message: AgentMessage {
                body: Some(Body::AttemptStatus(status.clone())),
                ..Default::default()
            },
        })
        .await
        .unwrap();
    }
    assert_eq!(
        lab.count("SELECT count(*) FROM job_attempts WHERE state='EXITED_ERROR'")
            .await,
        1
    );
    assert_eq!(
        lab.count("SELECT count(*) FROM resource_reservations WHERE state='ACTIVE'")
            .await,
        0
    );
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn temporary_registration_cannot_be_reused_for_another_attempt() {
    use mrl_domain::{ids::JobId, resources::ReservationOwner};
    use mrl_server::modules::{
        audit::PgAuditSink, ephemeral::EphemeralPool, scheduler::reservations::NewReservation,
    };
    let lab = Lab::new().await;
    sqlx::query("UPDATE compute_pools SET provider_kind='ephemeral' WHERE id=$1")
        .bind(lab.pool.id)
        .execute(lab.db.pool())
        .await
        .unwrap();
    let db = lab.db.db();
    let (mut tx, a) = lab.attempt(lab.queue().await).await;
    let audit = PgAuditSink::new(db.clone());
    let issue = EphemeralPool::issue_in(&mut tx, &audit, lab.pool.id, &a, &"0".repeat(64))
        .await
        .unwrap()
        .unwrap();
    assert!(issue.starts_with("mrlj_"));
    tx.commit().await.unwrap();
    let temp = EphemeralPool::new(db.clone());
    assert!(temp.capacity(lab.pool.id).await.unwrap().is_empty());
    let n = lab.ids[0];
    sqlx::query("UPDATE compute_nodes SET lifecycle='EPHEMERAL' WHERE id=$1")
        .bind(n)
        .execute(lab.db.pool())
        .await
        .unwrap();
    sqlx::query(
        "UPDATE node_enrollment_tokens SET used_at=now(),used_by_node_id=$1 WHERE pool_id=$2",
    )
    .bind(n)
    .bind(lab.pool.id)
    .execute(lab.db.pool())
    .await
    .unwrap();
    assert_eq!(temp.capacity(lab.pool.id).await.unwrap().len(), 1);
    let mut tx = db.begin().await.unwrap();
    let mut req = NewReservation {
        id: Uuid::now_v7(),
        org_id: lab.org,
        owner: ReservationOwner::Job(JobId::from_uuid(a.job_id)),
        pool_id: lab.pool.id,
        node_id: n,
        gpus: vec![],
        roles: json!({"trainer":[]}),
        cpu_millis: 100,
        mem_bytes: 1024,
        epoch: a.epoch + 1,
        lease: Duration::from_secs(60),
    };
    assert!(temp.place(&mut tx, &req).await.unwrap().is_none());
    req.epoch = a.epoch;
    req.org_id = Uuid::now_v7();
    assert!(temp.place(&mut tx, &req).await.unwrap().is_none());
    req.org_id = lab.org;
    assert!(temp.place(&mut tx, &req).await.unwrap().is_some());
    tx.commit().await.unwrap();
    let cmd = NewCommand::new(Kind::LaunchAttempt(LaunchAttempt::default()))
        .attempt(AttemptId::from_uuid(Uuid::now_v7()), a.epoch as u64);
    assert!(lab.sender().send(NodeId::from_uuid(n), cmd).await.is_err());
    lab.prepare(&a, n).await;
}
