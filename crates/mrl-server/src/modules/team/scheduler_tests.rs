//! P21 scheduler, live agent, job transitions and restarts with a team policy.
use super::*;
use mrl_domain::ids::UserId;
use mrl_server::modules::{
    checkpoints::service::EmergencyOutcome, desktop::update::EmergencyCheckpoints, jobs::JobsError,
    policy::Preemption,
};

async fn team(w: &World) -> [UserId; 2] {
    let o = w.org;
    let a = UserId::new();
    let b = UserId::new();
    w.db.seed(&format!("INSERT INTO organizations(id,name,slug,kind) VALUES('{o}','Lab','lab','team');
        INSERT INTO team_settings(org_id,address,transport,signing_key,preemption) VALUES('{o}','https://team.example','lan',decode(repeat('00',32),'hex'),true);
        UPDATE compute_pools SET org_id='{o}' WHERE id='{}';",w.pool)).await;
    for (u, high) in [(a, false), (b, true)] {
        let id = u.as_uuid();
        w.db.seed(&format!(
            "INSERT INTO users(id) VALUES('{id}');
        INSERT INTO role_bindings(id,org_id,principal_kind,principal_id,scope_kind,scope_id,role)
        VALUES(gen_random_uuid(),'{o}','user','{id}','org','{o}','researcher');
        INSERT INTO team_limits VALUES('{o}','{id}',1,1,600,'{{}}',{high});"
        ))
        .await;
    }
    [a, b]
}
async fn submit(w: &World, user: UserId) -> Result<Uuid, JobsError> {
    use mrl_domain::ids::{DatasetVersionId, ModelVersionId, OrgId, ProjectId};
    use mrl_server::{
        modules::{
            jobs::Projects,
            runs::api::{self, Keyed},
        },
        seams::{RequestContext, RequestMeta},
        AppState,
    };
    let principal = crate::seams::user(&user.to_string(), &OrgId::from_uuid(w.org).to_string());
    let ctx = RequestContext::new(
        principal,
        &RequestMeta {
            trace_id: Uuid::new_v4().simple().to_string(),
            request_id: Uuid::new_v4().to_string(),
        },
    );
    let state = AppState::new(
        server_config(fast_config(), Mode::Team, 0),
        crate::seams::build(crate::seams::team(&[]), Mode::Team),
        &[],
    )
    .unwrap_or_else(|e| panic!("{}", e.explain()));
    let key = Uuid::new_v4().to_string();
    let sub = json!({"name":"Train","algorithm_id":"sft","base_model_version_id":ModelVersionId::new().to_string(),
        "dataset_version_ids":[DatasetVersionId::new().to_string()],"config":{"engine":{"steps":5}},
        "resources":{"roles":[{"role":"trainer","replicas":1,"gpu_count":1,"cpu_millis":100,"mem_bytes":1048576}]}});
    let chains = Chains::new(
        vec![Arc::new(FakeEngine)],
        vec![Arc::new(VerifyAll)],
        vec![],
    );
    let response = api::submit_keyed(
        &state,
        w.db.db().clone(),
        chains,
        Projects::default(),
        &ctx,
        &ProjectId::from_uuid(w.project).to_string(),
        Keyed {
            key: key.clone(),
            fingerprint: vec![1; 32],
        },
        sub.to_string().as_bytes(),
    )
    .await?;
    assert_eq!(response.status(), 201);
    Ok(sqlx::query_scalar(
        "SELECT j.id FROM jobs j JOIN runs r ON r.id=j.run_id WHERE r.submit_key=$1",
    )
    .bind(key)
    .fetch_one(w.db.pool())
    .await?)
}
struct Emergency(Uuid);
#[async_trait::async_trait]
impl EmergencyCheckpoints for Emergency {
    async fn checkpoint(&self, _: Uuid, _: &str, _: Duration) -> Result<EmergencyOutcome, String> {
        Ok(EmergencyOutcome::Committed(self.0))
    }
}
fn policy(w: &World, save: Uuid) -> Preemption {
    Preemption::new(
        w.db.db().clone(),
        Arc::new(Emergency(save)),
        Duration::from_secs(3),
    )
}
#[tokio::test(flavor = "multi_thread")]
#[ignore = "PostgreSQL"]
async fn simultaneous_submissions_use_one_gpu_in_priority_order_and_enforce_time() {
    let w = World::start(true).await;
    let m = w.agent(1).await;
    let [u, v] = team(&w).await;
    w.db.seed("UPDATE compute_pools SET flags=ARRAY['paused']")
        .await;
    let (a, b) = tokio::join!(submit(&w, u), submit(&w, v));
    let (a, b) = (a.unwrap(), b.unwrap());
    assert!(submit(&w, v).await.is_err());
    w.db.seed("UPDATE compute_pools SET flags='{}'").await;
    w.running(b).await;
    assert_eq!(w.job(a).await.state, "QUEUED");
    w.invariants().await;
    w.db.seed("UPDATE team_limits SET max_seconds=1 WHERE high; UPDATE job_attempts SET started_at=now()-interval '5 seconds'").await;
    policy(&w, Uuid::nil()).tick().await.unwrap();
    w.wait_state(b, "CANCELLED").await;
    let attempt = w.running(a).await;
    m.script.exit(attempt, ExitKind::Completed, None);
    w.wait_state(a, "COMPLETED").await;
    w.invariants().await;
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "PostgreSQL"]
async fn team_pause_survives_restart_and_launch_pins_the_replacement() {
    let mut w = World::start(true).await;
    let m = w.agent(1).await;
    let [u, v] = team(&w).await;
    let a = submit(&w, u).await.unwrap();
    let run = w.job(a).await.run_id.unwrap();
    let first = w.running(a).await;
    let b = submit(&w, v).await.unwrap();
    w.until("higher priority job waiting on the GPU", || async {
        w.job(b)
            .await
            .state_reason
            .is_some_and(|r| r["code"] == "MRL-QUOTA-210")
    })
    .await;
    let ckpt = checkpoint(&w, run, a, first, 10, "COMMITTED", false).await;
    policy(&w, ckpt).tick().await.unwrap();
    w.wait_state(a, "PAUSED").await;
    let high = w.running(b).await;
    let extra = submit(&w, u).await.unwrap();
    policy(&w, ckpt).tick().await.unwrap();
    assert_eq!(w.job(a).await.state, "PAUSED");
    let mut tx = w.db.db().begin().await.unwrap();
    let row = JobTransitions::lock(&mut tx, w.org, extra)
        .await
        .unwrap()
        .unwrap();
    JobTransitions::request_cancel(&mut tx, &row, "withdrawn")
        .await
        .unwrap();
    tx.commit().await.unwrap();
    // Manual Resume beats maintenance, then retention expires all pause events.
    // Roll this scenario back so the automatic path below is exercised too.
    {
        let mut tx = w.db.db().begin().await.unwrap();
        let mut row = JobTransitions::lock(&mut tx, w.org, a)
            .await
            .unwrap()
            .unwrap();
        for event in [JobEvent::Resume, JobEvent::Requeue] {
            row = JobTransitions::apply(&mut tx, &row, event, Owner::Jobs, JobChange::default())
                .await
                .unwrap();
        }
        let expired=sqlx::query("DELETE FROM outbox_events WHERE aggregate_kind='job' AND aggregate_id=$1 AND payload->>'to'='PAUSED'")
            .bind(a).execute(&mut *tx).await.unwrap();
        assert_eq!(expired.rows_affected(), 1);
        sqlx::query("UPDATE checkpoints SET safety_status='SUSPECT' WHERE id=$1")
            .bind(ckpt)
            .execute(&mut *tx)
            .await
            .unwrap();
        let placed = JobTransitions::apply(
            &mut tx,
            &row,
            JobEvent::Place,
            Owner::Scheduler,
            JobChange::default(),
        )
        .await
        .unwrap();
        assert!(
            JobTransitions::launch(&mut tx, &placed, None)
                .await
                .is_err(),
            "retention lost the required checkpoint"
        );
        tx.rollback().await.unwrap();
    }
    w.restart().await;
    let newer = checkpoint(&w, run, a, first, 20, "COMMITTED", false).await;
    w.db.seed(&format!(
        "UPDATE checkpoints SET state='TOMBSTONED' WHERE id='{ckpt}'"
    ))
    .await;
    policy(&w, ckpt).tick().await.unwrap();
    assert_eq!(w.job(a).await.state, "QUEUED");
    // Simulate loss between placement and dispatch on the real transition path.
    {
        use mrl_domain::{
            failure::{FailureClass, FailureCode},
            state::JobAttemptEvent,
        };
        use mrl_server::modules::jobs::AttemptChange;
        let mut tx = w.db.db().begin().await.unwrap();
        let row = JobTransitions::lock(&mut tx, w.org, a)
            .await
            .unwrap()
            .unwrap();
        let placed = JobTransitions::apply(
            &mut tx,
            &row,
            JobEvent::Place,
            Owner::Scheduler,
            JobChange::default(),
        )
        .await
        .unwrap();
        let (pending, attempt) = JobTransitions::launch(&mut tx, &placed, None)
            .await
            .unwrap();
        assert_eq!(attempt.resume_from_checkpoint_id, Some(newer));
        sqlx::query("UPDATE checkpoints SET state='TOMBSTONED' WHERE id=$1")
            .bind(newer)
            .execute(&mut *tx)
            .await
            .unwrap();
        JobTransitions::apply_attempt(
            &mut tx,
            &attempt,
            JobAttemptEvent::Kill,
            AttemptChange::default(),
        )
        .await
        .unwrap();
        let wait = JobTransitions::fail_or_retry(
            &mut tx,
            &pending,
            FailureCode::class_only(FailureClass::InfraTransient),
            "checkpoint lost",
        )
        .await
        .unwrap();
        let queued = JobTransitions::apply(
            &mut tx,
            &wait,
            JobEvent::Retry,
            Owner::Scheduler,
            JobChange::default(),
        )
        .await
        .unwrap();
        let retry = JobTransitions::apply(
            &mut tx,
            &queued,
            JobEvent::Place,
            Owner::Scheduler,
            JobChange::default(),
        )
        .await
        .unwrap();
        assert!(
            JobTransitions::launch(&mut tx, &retry, None).await.is_err(),
            "unstarted retry lost its checkpoint requirement"
        );
        tx.rollback().await.unwrap();
    }
    w.db.seed(&format!(
        "UPDATE checkpoints SET safety_status='SUSPECT' WHERE id='{newer}'"
    ))
    .await;
    m.script.exit(high, ExitKind::Completed, None);
    w.wait_state(b, "COMPLETED").await;
    w.db.seed("UPDATE team_limits SET high=NOT high").await;
    let contender = submit(&w, v).await.unwrap();
    let competing_attempt = w.running(contender).await;
    assert_eq!(w.job(a).await.state, "QUEUED");
    m.script.exit(competing_attempt, ExitKind::Completed, None);
    w.wait_state(contender, "COMPLETED").await;
    w.db.seed(&format!(
        "UPDATE checkpoints SET safety_status=DEFAULT WHERE id='{newer}'"
    ))
    .await;
    let second = w.running(a).await;
    assert_ne!(first, second);
    let used: Option<Uuid> =
        sqlx::query_scalar("SELECT resume_from_checkpoint_id FROM job_attempts WHERE id=$1")
            .bind(second)
            .fetch_one(w.db.pool())
            .await
            .unwrap();
    assert_eq!(used, Some(newer));
    assert_eq!(w.db.count("team_pauses").await, 0);
    w.invariants().await;
}

struct RefuseFirst {
    calls: std::sync::Mutex<Vec<Uuid>>,
    save: Uuid,
}
#[async_trait::async_trait]
impl EmergencyCheckpoints for RefuseFirst {
    async fn checkpoint(
        &self,
        job: Uuid,
        _: &str,
        _: Duration,
    ) -> Result<EmergencyOutcome, String> {
        let first = {
            let mut calls = self.calls.lock().unwrap();
            calls.push(job);
            calls.len() == 1
        };
        if first {
            Ok(EmergencyOutcome::TimedOut)
        } else {
            Ok(EmergencyOutcome::Committed(self.save))
        }
    }
}
#[tokio::test(flavor = "multi_thread")]
#[ignore = "PostgreSQL"]
async fn a_refused_save_does_not_block_other_victims() {
    let w = World::start(true).await;
    let _m = w.agent(2).await;
    let [u, v] = team(&w).await;
    w.db.seed("UPDATE team_limits SET max_gpus=2 WHERE NOT high")
        .await;
    let a = submit(&w, u).await.unwrap();
    let first = w.running(a).await;
    let run = w.job(a).await.run_id.unwrap();
    let save = checkpoint(&w, run, a, first, 10, "COMMITTED", false).await;
    let b = submit(&w, u).await.unwrap();
    w.running(b).await;
    let high = submit(&w, v).await.unwrap();
    w.until("both GPUs occupied", || async {
        w.job(high)
            .await
            .state_reason
            .is_some_and(|r| r["code"] == "MRL-QUOTA-210")
    })
    .await;
    let source = Arc::new(RefuseFirst {
        calls: Default::default(),
        save,
    });
    Preemption::new(w.db.db().clone(), source.clone(), Duration::from_secs(5))
        .tick()
        .await
        .unwrap();
    assert_eq!(source.calls.lock().unwrap().as_slice(), [b, a]);
    w.wait_state(a, "PAUSED").await;
    assert_eq!(w.job(b).await.state, "RUNNING");
    w.invariants().await;
}

struct Delayed(tokio::sync::Notify);
#[async_trait::async_trait]
impl EmergencyCheckpoints for Delayed {
    async fn checkpoint(&self, _: Uuid, _: &str, _: Duration) -> Result<EmergencyOutcome, String> {
        self.0.notify_one();
        std::future::pending().await
    }
}
#[tokio::test(flavor = "multi_thread")]
#[ignore = "PostgreSQL"]
async fn runtime_deadline_during_a_pending_save() {
    let w = World::start(true).await;
    let _m = w.agent(1).await;
    let [u, v] = team(&w).await;
    let a = submit(&w, u).await.unwrap();
    w.running(a).await;
    let high = submit(&w, v).await.unwrap();
    w.until("waiting for priority", || async {
        w.job(high)
            .await
            .state_reason
            .is_some_and(|r| r["code"] == "MRL-QUOTA-210")
    })
    .await;
    let delayed = Arc::new(Delayed(tokio::sync::Notify::new()));
    let service = Preemption::new(w.db.db().clone(), delayed.clone(), Duration::from_secs(120));
    tokio::select! {
        r=service.tick()=>panic!("save ended early {r:?}"),
        ()=async {
            tokio::time::timeout(Duration::from_secs(8),delayed.0.notified()).await.unwrap();
            w.db.seed("UPDATE team_limits SET max_seconds=1 WHERE NOT high; UPDATE job_attempts SET started_at=now()-interval '5 seconds'").await;
            tokio::time::timeout(Duration::from_secs(8),w.wait_state(a,"CANCELLED")).await.unwrap();
        }=>{}
    }
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "PostgreSQL"]
async fn placement_reacts_to_new_machine_access_without_persisting_pins() {
    let w = World::start(true).await;
    let first = w.agent(1).await;
    let second = w.agent(1).await;
    let [u, v] = team(&w).await;
    w.db.seed(&format!(
        "UPDATE team_limits SET machines=ARRAY['{}'::uuid]",
        first.node
    ))
    .await;
    let a = submit(&w, u).await.unwrap();
    w.running(a).await;
    let b = submit(&w, v).await.unwrap();
    let original = w.job(b).await.resource_request;
    w.until("only the allowed machine is busy", || async {
        w.job(b)
            .await
            .state_reason
            .is_some_and(|r| r["code"] == "MRL-QUOTA-210")
    })
    .await;
    w.db.seed(&format!(
        "UPDATE team_limits SET machines=ARRAY['{}'::uuid] WHERE high",
        second.node
    ))
    .await;
    w.running(b).await;
    assert_eq!(w.job(b).await.resource_request, original);
    let placed: Uuid = sqlx::query_scalar(
        "SELECT node_id FROM resource_reservations WHERE job_id=$1 AND state='ACTIVE'",
    )
    .bind(b)
    .fetch_one(w.db.pool())
    .await
    .unwrap();
    assert_eq!(placed, second.node);
    w.invariants().await;
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "PostgreSQL"]
async fn refused_pause_drops_intent_and_allows_another_victim() {
    let w = World::start(false).await;
    let _m = w.agent(1).await;
    let [u, v] = team(&w).await;
    let a = submit(&w, u).await.unwrap();
    let attempt = w.running(a).await;
    let run = w.job(a).await.run_id.unwrap();
    let high = submit(&w, v).await.unwrap();
    w.until("priority job needs the device", || async {
        w.job(high)
            .await
            .state_reason
            .is_some_and(|r| r["code"] == "MRL-QUOTA-210")
    })
    .await;
    let save = checkpoint(&w, run, a, attempt, 10, "COMMITTED", false).await;
    let service = policy(&w, save);
    service.tick().await.unwrap();
    w.wait_state(a, "RUNNING").await;
    assert!(w.events(a).await.iter().any(|e| e == "job.pause_refused"));
    service.tick().await.unwrap();
    assert_eq!(w.db.count("team_pauses").await, 0);
    assert_eq!(w.job(a).await.state, "RUNNING");
}
