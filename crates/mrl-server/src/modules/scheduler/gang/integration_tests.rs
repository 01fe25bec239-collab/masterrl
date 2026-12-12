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
                "INSERT INTO compute_nodes(id,pool_id,hostname,lifecycle,status,inventory,session_holder,session_epoch)
             VALUES ($1,$2,'test','STATIC','ONLINE',$3,'core',1)",
            )
            .bind(n)
            .bind(pool.id)
            .bind(json!({"platform":"PLATFORM_LINUX","arch":"x86_64","cpu_cores":4,"ram_bytes":8589934592_u64,
                "gpus":[{"index":0,"compute_capability":"8.0","driver_version":"550.0"}]}))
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
        let job = self.unestimated().await;
        if self.request["roles"][0]["gpu_count"] == 1 {
            self.pin_estimate(job, &json!({}), vec![0u8; 32], 3.0).await;
        }
        job
    }

    async fn target(&self) -> Value {
        mrl_server::modules::submission::probe::target_device(
            self.db.db(),
            &self.ids,
            &serde_json::from_value(self.request.clone()).unwrap(),
            &Default::default(),
            "auto",
        )
        .await
        .unwrap()
        .unwrap()
    }

    async fn pin_estimate(&self, job: Uuid, resolved: &Value, inputs: Vec<u8>, gib: f64) {
        let db = self.db.db();
        let bundle = mrl_domain::capability::manifest::Bundle::parse(include_str!(
            "../../../../engines/first_party/trl.json"
        ))
        .unwrap();
        mrl_server::modules::engines::store::register(db, &[&bundle], false)
            .await
            .unwrap();
        self.db.seed(r#"UPDATE engine_versions SET status='ENABLED',probe_results='{"nvidia":{"status":"ENABLED"},"cpu":{"status":"ENABLED"}}'"#).await;
        sqlx::query(
            "UPDATE runs SET engine_version_id=(SELECT id FROM engine_versions LIMIT 1)
            WHERE id=(SELECT run_id FROM jobs WHERE id=$1)",
        )
        .bind(job)
        .execute(db.pool())
        .await
        .unwrap();
        let estimate = Uuid::now_v7();
        let target = self.target().await;
        let mut resolved = resolved.clone();
        if self.request["roles"][0]["gpu_count"] == 1
            && matches!(
                resolved["common"]["precision"].as_str(),
                None | Some("auto")
            )
        {
            resolved["common"]["precision"] = if target["bf16"] == true {
                json!("bf16")
            } else {
                json!("fp16")
            };
        }
        sqlx::query("UPDATE jobs SET subject_ref=$2 WHERE id=$1")
            .bind(job)
            .bind(json!({"launch_spec":{"target_device":target}}))
            .execute(db.pool())
            .await
            .unwrap();
        sqlx::query(
            "INSERT INTO resource_estimates(id,org_id,project_id,job_id,inputs_sha256,
            engine_version_id,algorithm_id,calibration_key,estimator_version,probe_spec,state,
            ok,gpu_mem_lo_gib,gpu_mem_hi_gib,deadline)
            SELECT $1,$2,$3,$4,$5,id,'sft','test','test',$6,'READY',true,$7,$7,now()
            FROM engine_versions LIMIT 1",
        )
        .bind(estimate)
        .bind(self.org)
        .bind(self.project)
        .bind(job)
        .bind(inputs)
        .bind(json!({"resolved":resolved}))
        .bind(gib)
        .execute(db.pool())
        .await
        .unwrap();
        sqlx::query(
            "INSERT INTO run_configs(run_id,org_id,submitted,resolved,resolved_sha256,
            dataset_version_ids,seeds,estimate_id)
            SELECT run_id,org_id,'{}',$2,$3,'{}','{}',$4 FROM jobs WHERE id=$1",
        )
        .bind(job)
        .bind(resolved)
        .bind(vec![0u8; 32])
        .bind(estimate)
        .execute(db.pool())
        .await
        .unwrap();
    }
    async fn unestimated(&self) -> Uuid {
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
    async fn launch(&self, a: &AttemptRow, n: Uuid) {
        let cmd = NewCommand::new(Kind::LaunchAttempt(LaunchAttempt {
            attempt: Some(attempt_ref(a)),
            barrier: true,
            ..Default::default()
        }))
        .attempt(AttemptId::from_uuid(a.id), a.epoch as u64);
        self.sender().send(NodeId::from_uuid(n), cmd).await.unwrap();
    }
    async fn prepare(&self, a: &AttemptRow, n: Uuid) {
        self.launch(a, n).await;
        sqlx::query(
            "UPDATE agent_commands SET sent_at=now(),state='COMPLETED',result=$1 WHERE node_id=$2",
        )
        .bind(json!({"accepted":true}))
        .bind(n)
        .execute(self.db.pool())
        .await
        .unwrap();
        sqlx::query(
            "INSERT INTO scheduler_attempt_reports(attempt_id,node_id,seq,prepared,prepared_session)
             VALUES ($1,$2,1,true,1)",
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
async fn mixed_gpu_probe_cannot_underestimate_the_smallest_rank() {
    let lab = Lab::new().await;
    lab.link().await;
    for (node, arch, gib) in [(lab.ids[0], "sm_86", 6_i64), (lab.ids[1], "sm_75", 8)] {
        sqlx::query("UPDATE gpu_devices SET arch=$1, vram_total_bytes=$2 WHERE node_id=$3")
            .bind(arch)
            .bind(gib << 30)
            .bind(node)
            .execute(lab.db.pool())
            .await
            .unwrap();
    }
    let target = lab.target().await;
    assert_eq!(target["memory_gib"], 6.0);
    // Full AdamW DDP, 405,859,968 parameters, batch 1, sequence length 128.
    let estimated = if target["bf16"] == true { 5.285 } else { 6.8 };
    let job = lab.unestimated().await;
    lab.pin_estimate(
        job,
        &json!({"common":{"precision":"auto"}}),
        vec![0; 32],
        estimated,
    )
    .await;
    assert!(
        lab.place(job, &lab.plan().await.unwrap(), true)
            .await
            .is_none(),
        "{target}"
    );
    assert_eq!(target["bf16"], false);
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn a_different_device_cannot_change_the_measured_precision() {
    let lab = Lab::new().await;
    lab.link().await;
    let job = lab.queue().await;
    let plan = lab.plan().await.unwrap();
    sqlx::query("UPDATE gpu_devices SET arch='sm_75' WHERE node_id=$1")
        .bind(lab.ids[1])
        .execute(lab.db.pool())
        .await
        .unwrap();
    assert!(lab.place(job, &plan, true).await.is_none());
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn mixed_gang_locks_recheck_the_pinned_engine_on_the_held_gpu() {
    for before_reservation in [true, false] {
        for (arch, capability) in [("sm_61", Some("6.1")), ("", None)] {
            let lab = Lab::new().await;
            lab.link().await;
            lab.db.seed("UPDATE gpu_devices SET arch='sm_75'; UPDATE compute_nodes SET inventory=jsonb_set(inventory,'{gpus,0,compute_capability}',to_jsonb('7.5'::text))").await;
            let job = lab.unestimated().await;
            lab.pin_estimate(
                job,
                &json!({"common":{"precision":"fp16"}}),
                vec![0; 32],
                3.0,
            )
            .await;
            let plan = lab.plan().await.unwrap();
            let attempt = if before_reservation {
                None
            } else {
                let a = lab.place(job, &plan, true).await.unwrap();
                for n in lab.ids {
                    lab.prepare(&a, n).await;
                }
                Some(a)
            };
            sqlx::query("UPDATE gpu_devices SET arch=$1 WHERE node_id=$2")
                .bind(arch)
                .bind(lab.ids[1])
                .execute(lab.db.pool())
                .await
                .unwrap();
            sqlx::query("UPDATE compute_nodes SET inventory=jsonb_set(inventory,'{gpus,0,compute_capability}',$1) WHERE id=$2")
            .bind(json!(capability)).bind(lab.ids[1]).execute(lab.db.pool()).await.unwrap();
            if let Some(a) = attempt {
                assert!(
                    matches!(lab.advance(&a, true).await, Barrier::Failed(_)),
                    "{arch}"
                );
                assert_eq!(
                    lab.count("SELECT count(*) FROM agent_commands WHERE kind='StartAttempt'")
                        .await,
                    0
                );
            } else {
                assert!(lab.place(job, &plan, false).await.is_none());
                assert_eq!(
                    lab.count("SELECT count(*) FROM reservation_devices WHERE active")
                        .await,
                    0
                );
            }
        }
    }
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn blackwell_probe_uses_the_full_compute_capability() {
    let mut lab = Lab::new().await;
    lab.db.seed("UPDATE gpu_devices SET arch='sm_120'").await;
    assert_eq!(lab.target().await["bf16"], true);
    lab.request["roles"][0]["replicas"] = json!(1);
    lab.request["roles"][0]["node_ids"] = json!([NodeId::from_uuid(lab.ids[0])]);
    assert_eq!(lab.target().await["bf16"], true);
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn automatic_precision_stays_bound_to_the_selected_devices() {
    for (strategy, arch, expected) in [
        ("ddp", None, "fp32"),
        ("ddp", Some("sm_75"), "fp16"),
        ("ddp", Some("sm_86"), "bf16"),
        ("fsdp", Some("sm_75"), "fp16"),
        ("fsdp", Some("sm_120"), "bf16"),
    ] {
        let mut lab = Lab::new().await;
        if let Some(arch) = arch {
            let cc = match arch {
                "sm_75" => "7.5",
                "sm_86" => "8.6",
                "sm_120" => "12.0",
                _ => unreachable!(),
            };
            sqlx::query("UPDATE compute_nodes SET inventory=jsonb_set(inventory,'{gpus,0,compute_capability}',$1) WHERE id=$2")
                .bind(json!(cc)).bind(lab.ids[1]).execute(lab.db.pool()).await.unwrap();
            sqlx::query("UPDATE gpu_devices SET arch=$1 WHERE node_id=$2")
                .bind(arch)
                .bind(lab.ids[1])
                .execute(lab.db.pool())
                .await
                .unwrap();
        } else {
            lab.request["roles"][0]["gpu_count"] = json!(0);
            lab.request["roles"][0]["gpu"] = json!({});
        }
        lab.link().await;
        assert_eq!(
            lab.target().await["bf16"],
            expected == "bf16",
            "{strategy} {arch:?}"
        );
        let spec = json!({"common":{"parallelism":strategy,"precision":"auto"}});
        let job = lab.unestimated().await;
        lab.pin_estimate(job, &spec, vec![0; 32], 3.0).await;
        let plan = lab.plan().await.unwrap();
        let a = lab.place(job, &plan, true).await.unwrap();
        let mut tx = lab.db.db().begin().await.unwrap();
        let job = JobTransitions::lock(&mut tx, lab.org, job)
            .await
            .unwrap()
            .unwrap();
        tx.commit().await.unwrap();
        // A later inventory refresh must not change an existing attempt's precision.
        lab.db.seed("UPDATE gpu_devices SET arch='sm_90'").await;
        for p in plan.placements() {
            let mut out = LaunchPlan::default();
            out.launch.engine_name = "trl".into();
            out.launch.job_spec_json = spec.to_string();
            out.launch.allocation = Some(Default::default());
            gang::Launch(lab.db.db().clone())
                .contribute(&job, &a, p, &mut out)
                .await
                .unwrap();
            let sent: Value = serde_json::from_str(&out.launch.job_spec_json).unwrap();
            assert_eq!(sent["common"]["precision"], expected, "{strategy} {arch:?}");
        }
    }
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
        out.launch.job_spec_json = json!({"common": {"precision":"auto"}}).to_string();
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
    let db = lab.db.db();
    let lanes = LaneRouter::new();
    let _s = lab.scheduler(&lanes);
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
async fn ephemeral_pool_requires_a_provisioner() {
    use mrl_server::modules::scheduler::pipeline::{Admission, AdmissionPolicy, QueuedJob};
    let mut lab = Lab::new().await;
    lab.pool.provider_kind = "ephemeral".into();
    lab.db
        .seed("UPDATE compute_pools SET provider_kind='ephemeral'")
        .await;
    let job = lab.queue().await;
    let mut tx = lab.db.db().begin().await.unwrap();
    let row = JobTransitions::lock(&mut tx, lab.org, job)
        .await
        .unwrap()
        .unwrap();
    tx.rollback().await.unwrap();
    let verdict = gang::Preflight(lab.db.db().clone())
        .admit(
            &QueuedJob {
                job: row,
                ahead_in_project: 0,
            },
            &lab.pool,
        )
        .await
        .unwrap();
    assert!(matches!(verdict,Admission::Hold{message,..} if message.contains("provision")));
    let provider = mrl_server::modules::ephemeral::EphemeralPool::new(lab.db.db().clone());
    assert!(
        matches!(provider.capacity(lab.pool.id).await, Err(e) if e.to_string().contains("provision"))
    );
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn concurrent_cpu_gangs_cannot_share_the_same_rendezvous() {
    let mut lab = Lab::new().await;
    lab.link().await;
    lab.request["roles"][0]["gpu_count"] = json!(0);
    lab.request["roles"][0]["gpu"] = json!({});
    let plan = lab.plan().await.unwrap();
    let (j, k) = (lab.queue().await, lab.queue().await);
    let (a, b) = tokio::join!(lab.place(j, &plan, true), lab.place(k, &plan, true));
    assert_ne!(a.is_some(), b.is_some());
    assert_eq!(lab.count("SELECT count(*) FROM job_attempts").await, 1);
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn a_prepared_rank_still_needs_a_live_grant_and_a_device() {
    let lab = Lab::new().await;
    lab.link().await;
    let a = lab
        .place(lab.queue().await, &lab.plan().await.unwrap(), true)
        .await
        .unwrap();
    for n in lab.ids {
        lab.prepare(&a, n).await;
    }
    for (break_it,restore) in [
        ("UPDATE compute_nodes SET status='OFFLINE'","UPDATE compute_nodes SET status='ONLINE'"),
        ("UPDATE resource_reservations SET lease_expires_at=now()-interval '1 second'; UPDATE agent_commands SET updated_at=now()-interval '1 day'", "UPDATE agent_commands SET updated_at=now()"),
        ("UPDATE gpu_devices SET vram_total_bytes=1024","UPDATE gpu_devices SET vram_total_bytes=8589934592")
    ] {
        lab.db.seed(break_it).await;
        assert!(matches!(lab.advance(&a,false).await, Barrier::Failed(_)), "{break_it}");
        lab.db.seed(restore).await;
    }
    assert_eq!(lab.advance(&a, true).await, Barrier::Released);
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn estimated_memory_is_required_on_each_pinned_gpu_even_without_vendor() {
    use mrl_server::modules::{
        estimates,
        jobs::{JobSpec, JobValidator, Verdict},
    };
    let mut lab = Lab::new().await;
    lab.link().await;
    lab.request["roles"][0]["gpu"] = json!({"min_vram_bytes":1});
    let db = lab.db.db();
    let spec = JobSpec {
        org_id: lab.org,
        project_id: lab.project,
        kind: "TRAIN".into(),
        algorithm_id: "sft".into(),
        base_model_version_id: Uuid::now_v7(),
        reward_version_id: None,
        dataset_version_ids: vec![],
        resources: serde_json::from_value(lab.request.clone()).unwrap(),
        max_runtime_seconds: None,
        resolved: json!({"common":{"parallelism":"ddp","update":{"strategy":"full"}}}),
    };
    let job = lab.unestimated().await;
    let result = gang::Preflight(db.clone()).validate(&spec).await.unwrap();
    assert!(matches!(result, Verdict::Abstain), "{result:?}");
    assert!(lab
        .place(job, &lab.plan().await.unwrap(), true)
        .await
        .is_none());
    lab.pin_estimate(job, &spec.resolved, estimates::inputs_sha256(&spec), 6.0)
        .await;
    let result = gang::Preflight(db.clone()).validate(&spec).await.unwrap();
    // L0 checks host and link constraints. Only a new private probe can
    // decide the fit, and reservation still requires a valid run pin.
    assert!(matches!(result, Verdict::Abstain), "{result:?}");
    assert!(lab
        .place(job, &lab.plan().await.unwrap(), true)
        .await
        .is_none());
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn early_terminal_reports_release_the_unlaunched_peer() {
    for (phase, kind) in [
        (AttemptPhase::Exited, ExitKind::Failed),
        (AttemptPhase::SelfFenced, ExitKind::Failed),
        (AttemptPhase::Exited, ExitKind::Cancelled),
        (AttemptPhase::Exited, ExitKind::Paused),
    ] {
        let lab = Lab::new().await;
        lab.link().await;
        let a = lab
            .place(lab.queue().await, &lab.plan().await.unwrap(), true)
            .await
            .unwrap();
        lab.prepare(&a, lab.ids[0]).await;
        lab.launch(&a, lab.ids[1]).await;
        if kind == ExitKind::Cancelled {
            lab.cancel(&a).await;
        } else if kind == ExitKind::Paused {
            lab.db.seed("UPDATE jobs SET state='PAUSING'").await;
        }
        let lanes = LaneRouter::new();
        let _module = lab.scheduler(&lanes);
        lanes
            .control_sink("attempt_status")
            .unwrap()
            .deliver(LaneItem {
                node_id: lab.ids[0],
                session_epoch: 1,
                lane: LaneKind::Control,
                stream: Lane::Control,
                seq: 2,
                dropped_before: 0,
                message: AgentMessage {
                    body: Some(Body::AttemptStatus(AttemptStatus {
                        attempt: Some(attempt_ref(&a)),
                        phase: phase as i32,
                        exit_kind: kind as i32,
                        ..Default::default()
                    })),
                    ..Default::default()
                },
            })
            .await
            .unwrap();
        assert_eq!(
            lab.count("SELECT count(*) FROM resource_reservations WHERE state='RELEASED'")
                .await,
            2,
            "{phase:?} {kind:?}"
        );
        assert_eq!(
            lab.count("SELECT count(*) FROM jobs WHERE state='PAUSED'")
                .await,
            0
        );
        assert_eq!(lab.count("SELECT count(*) FROM agent_commands WHERE kind='LaunchAttempt' AND state='SUPERSEDED'").await,1);
    }
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn cancellation_of_prepared_disconnected_trainers_is_bounded() {
    use crate::agent::gateway::{fast_config, server_config};
    use mrl_server::config::Mode;
    let lab = Lab::new().await;
    lab.link().await;
    let a = lab
        .place(lab.queue().await, &lab.plan().await.unwrap(), true)
        .await
        .unwrap();
    for n in lab.ids {
        lab.prepare(&a, n).await;
    }
    lab.cancel(&a).await;
    lab.db.seed("UPDATE trainer_gangs SET deadline=now()-interval '1 second'; UPDATE compute_nodes SET status='OFFLINE'").await;
    let module = lab.scheduler(&LaneRouter::new());
    let server = crate::server::TestServer::start(
        server_config(fast_config(), Mode::Solo, 0),
        crate::seams::build(crate::seams::solo(crate::server::TEST_SECRET), Mode::Solo),
        vec![Box::new(module)],
    )
    .await
    .unwrap();
    for _ in 0..80 {
        if lab
            .count("SELECT count(*) FROM job_attempts WHERE state='PENDING'")
            .await
            == 0
        {
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    server.shutdown().await.unwrap();
    assert_eq!(
        lab.count("SELECT count(*) FROM jobs WHERE state='CANCELLED'")
            .await,
        1
    );
    assert_eq!(
        lab.count("SELECT count(*) FROM resource_reservations WHERE state='QUARANTINED'")
            .await,
        2
    );
}

impl Lab {
    async fn cancel(&self, a: &AttemptRow) {
        let mut tx = self.db.db().begin().await.unwrap();
        let job = JobTransitions::lock(&mut tx, self.org, a.job_id)
            .await
            .unwrap()
            .unwrap();
        JobTransitions::request_cancel(&mut tx, &job, "test")
            .await
            .unwrap();
        tx.commit().await.unwrap();
    }
    fn scheduler(&self, lanes: &Arc<LaneRouter>) -> SchedulerModule {
        let cfg = mrl_server::Config::default();
        let db = self.db.db();
        let gw = NodesModule::from_config(db.clone(), &cfg).gateway();

        let audit = Arc::new(mrl_server::modules::audit::PgAuditSink::new(db.clone()));
        SchedulerModule::with_parts(
            db.clone(),
            cfg.scheduler.clone(),
            &gw,
            lanes,
            Chains::registered(db, &cfg),
            registry::pipeline(db, &cfg, audit),
            Transfer::from_config(db, &cfg),
        )
    }
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn reconnect_needs_a_fresh_prepared_report_from_the_live_session() {
    let lab = Lab::new().await;
    lab.link().await;
    let a = lab
        .place(lab.queue().await, &lab.plan().await.unwrap(), true)
        .await
        .unwrap();
    let node = lab.ids[0];
    lab.prepare(&a, node).await;
    sqlx::query("UPDATE compute_nodes SET session_holder=NULL WHERE id=$1")
        .bind(node)
        .execute(lab.db.pool())
        .await
        .unwrap();
    lab.prepare(&a, lab.ids[1]).await;
    assert_eq!(lab.advance(&a, true).await, Barrier::Waiting);
    sqlx::query("UPDATE compute_nodes SET session_holder='next', session_epoch=2 WHERE id=$1")
        .bind(node)
        .execute(lab.db.pool())
        .await
        .unwrap();
    let lanes = LaneRouter::new();
    let _module = lab.scheduler(&lanes);
    for session_epoch in [1, 2] {
        assert_eq!(lab.advance(&a, true).await, Barrier::Waiting);
        assert_eq!(
            lab.count("SELECT count(*) FROM agent_commands WHERE kind='StartAttempt'")
                .await,
            0
        );
        let status = AttemptStatus {
            attempt: Some(attempt_ref(&a)),
            phase: AttemptPhase::Prepared as i32,
            ..Default::default()
        };
        let (sink, body) = if session_epoch == 1 {
            ("attempt_status", Body::AttemptStatus(status))
        } else {
            (
                "reconcile",
                Body::Reconcile(mrl_proto::agent::v1::ReconcileReport {
                    attempts: vec![status],
                    ..Default::default()
                }),
            )
        };
        lanes
            .control_sink(sink)
            .unwrap()
            .deliver(LaneItem {
                node_id: node,
                session_epoch,
                lane: LaneKind::Control,
                stream: Lane::Control,
                seq: session_epoch as u64 + 1,
                dropped_before: 0,
                message: AgentMessage {
                    body: Some(body),
                    ..Default::default()
                },
            })
            .await
            .unwrap();
    }
    assert_eq!(lab.advance(&a, false).await, Barrier::Released);
    lanes
        .control_sink("attempt_status")
        .unwrap()
        .deliver(LaneItem {
            node_id: node,
            session_epoch: 2,
            lane: LaneKind::Control,
            stream: Lane::Control,
            seq: 4,
            dropped_before: 0,
            message: AgentMessage {
                body: Some(Body::AttemptStatus(AttemptStatus {
                    attempt: Some(attempt_ref(&a)),
                    phase: AttemptPhase::Stopping as i32,
                    ..Default::default()
                })),
                ..Default::default()
            },
        })
        .await
        .unwrap();
    assert_eq!(lab.advance(&a, true).await, Barrier::Waiting);
}

async fn writer_lab() -> (Lab, AttemptRow) {
    // controls sort the node ids, while checkpoint lookup prefers the newest launch.
    // Make both defaults choose the secondary unless the writer is explicitly selected.
    let mut lab = Lab::new().await;
    lab.ids.sort_by(|a, b| b.cmp(a));
    lab.request["roles"][0]["node_ids"] = json!(lab.ids.map(NodeId::from_uuid));
    lab.request["roles"][0]["gpu_count"] = json!(0);
    lab.request["roles"][0]["gpu"] = json!({});
    lab.link().await;
    let a = lab
        .place(lab.queue().await, &lab.plan().await.unwrap(), true)
        .await
        .unwrap();
    for n in lab.ids {
        lab.prepare(&a, n).await;
    }
    assert_eq!(lab.advance(&a, true).await, Barrier::Released);
    lab.db
        .seed("UPDATE agent_commands SET sent_at=now(),state='SENT' WHERE kind='StartAttempt'")
        .await;
    let lanes = LaneRouter::new();
    let _scheduler = lab.scheduler(&lanes);
    for node in lab.ids {
        lanes
            .control_sink("attempt_status")
            .unwrap()
            .deliver(LaneItem {
                node_id: node,
                session_epoch: 1,
                lane: LaneKind::Control,
                stream: Lane::Control,
                seq: 2,
                dropped_before: 0,
                message: AgentMessage {
                    body: Some(Body::AttemptStatus(AttemptStatus {
                        attempt: Some(attempt_ref(&a)),
                        phase: AttemptPhase::Running as i32,
                        ..Default::default()
                    })),
                    ..Default::default()
                },
            })
            .await
            .unwrap();
    }
    (lab, a)
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn only_the_writer_can_stage_commit_or_receive_scheduled_and_emergency_saves() {
    use mrl_domain::ids::CheckpointId;
    use mrl_proto::worker::v1::{CheckpointCommitRequest, CheckpointKind, CheckpointStaged};
    use mrl_server::modules::{
        artifacts::ArtifactsModule,
        checkpoints::{CheckpointsModule, EmergencyOutcome},
    };
    let (lab, a) = writer_lab().await;
    let db = lab.db.db();
    let dirs = tempfile::tempdir().unwrap();
    let store = ArtifactsModule::with_backend(
        db.clone(),
        mrl_storage::BackendConfig::Local {
            root: dirs.path().join("objects"),
        },
        mrl_server::config::Mode::Solo,
        dirs.path().join("scratch"),
    )
    .store();
    let chains = Chains::new(vec![], vec![], vec![]);
    let svc = CheckpointsModule::with_parts(
        db.clone(),
        store,
        Arc::new(crate::seams::InMemorySecretStore::default()),
        &NodesModule::from_config(db.clone(), &mrl_server::Config::default()).gateway(),
        &LaneRouter::new(),
        Default::default(),
        chains.clone(),
    )
    .service();
    lab.db.seed("UPDATE job_attempts SET started_at=now()-interval '1 hour',created_at=now()-interval '1 hour'").await;
    svc.tick(&chains).await;
    assert_eq!(
        svc.emergency_checkpoint(a.job_id, "guard", Duration::from_millis(100))
            .await
            .unwrap(),
        EmergencyOutcome::TimedOut
    );
    let saves: Vec<Uuid> =
        sqlx::query_scalar("SELECT node_id FROM agent_commands WHERE kind='CheckpointAttempt'")
            .fetch_all(db.pool())
            .await
            .unwrap();
    let id = CheckpointId::new().to_string();
    let digest = "ab".repeat(32);
    let at = attempt_ref(&a);
    svc.on_commit_request(
        lab.ids[1],
        &at,
        &CheckpointCommitRequest {
            checkpoint_id: id.clone(),
            manifest_sha256: digest.clone(),
        },
    )
    .await
    .unwrap();
    let early = lab.db.count("checkpoint_early_commits").await;
    svc.on_staged(
        lab.ids[1],
        &at,
        &CheckpointStaged {
            checkpoint_id: id,
            kind: CheckpointKind::FullResume as i32,
            format: "hf-trainer-v1".into(),
            step: 1,
            manifest_sha256: digest,
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert_eq!(
        (saves, early, lab.db.count("checkpoints").await),
        (vec![lab.ids[0]; 2], 0, 0)
    );
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn safety_fallback_asks_the_writer_even_when_the_peer_sorts_first() {
    use crate::agent::gateway::{fast_config, server_config};
    use mrl_server::config::Mode;
    let (lab, a) = writer_lab().await;
    let mut tx = lab.db.db().begin().await.unwrap();
    let row = JobTransitions::lock(&mut tx, lab.org, a.job_id)
        .await
        .unwrap()
        .unwrap();
    JobTransitions::apply(
        &mut tx,
        &row,
        JobEvent::RequestPause,
        Owner::Jobs,
        JobChange {
            reason: Some(json!({"source":"SAFETY","checkpoint":"save"})),
            failure: None,
        },
    )
    .await
    .unwrap();
    tx.commit().await.unwrap();
    let server = crate::server::TestServer::start(
        server_config(fast_config(), Mode::Solo, 0),
        crate::seams::build(crate::seams::solo(crate::server::TEST_SECRET), Mode::Solo),
        vec![Box::new(lab.scheduler(&LaneRouter::new()))],
    )
    .await
    .unwrap();
    for _ in 0..80 {
        if lab
            .count("SELECT count(*) FROM agent_commands WHERE kind='CheckpointAttempt'")
            .await
            > 0
        {
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    server.shutdown().await.unwrap();
    let saves: Vec<Uuid> =
        sqlx::query_scalar("SELECT node_id FROM agent_commands WHERE kind='CheckpointAttempt'")
            .fetch_all(lab.db.pool())
            .await
            .unwrap();
    assert_eq!(saves, vec![lab.ids[0]]);
}
