//! CPU coverage for durable guard reports and safety holds.

use crate::{invariants, p22_telemetry, pg::TestDb};
use mrl_domain::ids::JobId;
use mrl_proto::agent::v1::{
    agent_message::Body, AgentMessage, GuardAction, GuardEvent, GuardLevel, GuardSignal, Lane,
};
use mrl_proto::common::v1::AttemptRef;
use mrl_server::modules::{
    audit::PgAuditSink,
    guardian::GuardianModule,
    nodes::lanes::{LaneItem, LaneKind, LaneRouter},
    safety::{check_checkpoint, SafetyModule},
    telemetry::{IngestedBatch, MetricObservers},
};
use serde_json::json;
use std::sync::Arc;
use std::time::Duration;
use uuid::Uuid;

pub(crate) async fn running(db: &TestDb) -> p22_telemetry::Seeded {
    let s = p22_telemetry::seed_run(
        db,
        Uuid::nil(),
        json!({"engine": {"per_device_train_batch_size": 4}}),
    )
    .await;
    let pool = Uuid::now_v7();
    db.seed(&format!(
        "INSERT INTO compute_pools (id, name) VALUES ('{pool}', 'guard test');
         INSERT INTO compute_nodes (id, pool_id, hostname, lifecycle, status)
            VALUES ('{node}', '{pool}', 'guard test', 'STATIC', 'ONLINE');
         UPDATE jobs SET current_attempt_id = '{attempt}' WHERE id = '{job}';",
        node = s.node,
        attempt = s.attempt,
        job = s.job,
    ))
    .await;
    s
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p37_guard_ack_replay_fences_machine_and_epoch() {
    let db = TestDb::new().await;
    let s = running(&db).await;
    let checkpoint = checkpoint(&db, &s, 20).await;
    let router = LaneRouter::new();
    let _module = GuardianModule::with_router(
        db.db().clone(),
        &router,
        Arc::new(PgAuditSink::new(db.db().clone())),
    );
    let sink = router.control_sink("guard").unwrap();
    let item = |node_id, epoch, age, seq| LaneItem {
        node_id,
        session_epoch: 1,
        lane: LaneKind::Control,
        stream: Lane::Control,
        seq,
        dropped_before: 0,
        message: AgentMessage {
            seq,
            body: Some(Body::Guard(GuardEvent {
                attempt: Some(AttemptRef {
                    job_id: JobId::from_uuid(s.job).to_string(),
                    attempt_id: s.attempt_id(),
                    fencing_epoch: epoch,
                }),
                signal: GuardSignal::GpuMemory as i32,
                level: GuardLevel::Hard as i32,
                action: GuardAction::Pause as i32,
                value: 0.95,
                threshold: 0.92,
                message: "untrusted arbitrary text".into(),
                time: Some(prost_types::Timestamp {
                    seconds: time::OffsetDateTime::now_utc().unix_timestamp() - age,
                    nanos: 0,
                }),
            })),
            ..AgentMessage::default()
        },
    };
    sink.deliver(item(Uuid::now_v7(), 1, 0, 42)).await.unwrap();
    sink.deliver(item(s.node, 2, 0, 42)).await.unwrap();
    assert_eq!(db.count("alerts").await, 0);
    sink.deliver(item(s.node, 1, 60, 41)).await.unwrap();
    let state: String = sqlx::query_scalar("SELECT state FROM jobs WHERE id = $1")
        .bind(s.job)
        .fetch_one(db.pool())
        .await
        .unwrap();
    assert_eq!(state, "RUNNING");
    sink.deliver(item(s.node, 1, 0, 42)).await.unwrap();
    sink.deliver(item(s.node, 1, 0, 42)).await.unwrap();
    let (state, reason): (String, String) =
        sqlx::query_as("SELECT state, state_reason->>'message' FROM jobs WHERE id = $1")
            .bind(s.job)
            .fetch_one(db.pool())
            .await
            .unwrap();
    assert_eq!(state, "PAUSING");
    let (count, title, details): (i32, String, serde_json::Value) = sqlx::query_as(
        "SELECT fire_count, title, details FROM alerts WHERE details->>'action' = 'pause'",
    )
    .fetch_one(db.pool())
    .await
    .unwrap();
    assert_eq!(count, 1);
    assert!(!title.contains("untrusted"));
    assert_eq!(details["message"], reason);
    assert_eq!(details["resume_batch_size"], 2);
    assert_eq!(
        details["resume_checkpoint_id"],
        mrl_domain::ids::CheckpointId::from_uuid(checkpoint).to_string()
    );
    assert_eq!(db.count("guardian_reports").await, 2);
    assert!(invariants::check(db.db()).await.unwrap().is_empty());
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p37_stall_alert_and_history_show_the_recorded_exit_reason() {
    use crate::server::{TestServer, TEST_SECRET};
    use mrl_domain::{
        failure::{FailureClass, FailureCode},
        state::JobAttemptEvent,
    };
    use mrl_server::{
        config::{Mode, Role},
        modules::{
            alerts::AlertsModule,
            events::{Event, EventConsumer},
            guardian::StalledWorker,
            jobs::transitions::{AttemptChange, JobTransitions},
        },
        Config,
    };

    let db = TestDb::new().await;
    let s = running(&db).await;
    let reason = "The training worker stopped sending updates, so the agent stopped it.";
    let mut tx = db.db().begin().await.unwrap();
    let attempt = JobTransitions::lock_attempt(&mut tx, s.org, s.attempt)
        .await
        .unwrap()
        .unwrap();
    JobTransitions::apply_attempt(
        &mut tx,
        &attempt,
        JobAttemptEvent::ExitError,
        AttemptChange {
            failure: Some(FailureCode::class_only(FailureClass::Stalled)),
            exit_report: Some(json!({"failure": {"message": reason}})),
            ..AttemptChange::default()
        },
    )
    .await
    .unwrap();
    tx.commit().await.unwrap();
    let event: Event = sqlx::query_as(
        "SELECT id, event_id, org_id, aggregate_kind, aggregate_id, aggregate_seq, type,
                schema_version, payload, trace_context, created_at, xid::text::bigint AS xid
         FROM outbox_events WHERE type = 'attempt.errored' AND aggregate_id = $1",
    )
    .bind(s.attempt)
    .fetch_one(db.pool())
    .await
    .unwrap();
    let mut tx = db.db().begin().await.unwrap();
    StalledWorker(db.db().clone(), Arc::new(PgAuditSink::new(db.db().clone())))
        .handle(&mut tx, &event)
        .await
        .unwrap();
    tx.commit().await.unwrap();
    let expected = json!({
        "action": "worker_stalled",
        "message": reason,
        "attempt_id": s.attempt_id(),
    });
    let mut config = Config::default();
    config.server.roles = vec![Role::Api];
    config.server.listeners.api = "127.0.0.1:0".parse().unwrap();
    let server = TestServer::start(
        config,
        crate::seams::build(crate::seams::solo(TEST_SECRET), Mode::Solo),
        vec![
            Box::new(AlertsModule::new(db.db().clone())),
            Box::new(SafetyModule::new(db.db().clone())),
        ],
    )
    .await
    .unwrap();
    let run = s.run_id();
    for path in [
        format!("/api/v1/alerts?run={run}"),
        format!("/api/v1/runs/{run}/safety-events"),
    ] {
        let response = server.get_authed(&path).await;
        assert_eq!(response.status, 200, "{path}: {}", response.text());
        assert_eq!(response.json()["items"][0]["details"], expected);
    }
    server.shutdown().await.unwrap();
}

pub(crate) async fn checkpoint(db: &TestDb, s: &p22_telemetry::Seeded, step: i64) -> Uuid {
    let id = Uuid::now_v7();
    sqlx::query(
        "INSERT INTO checkpoints (id, org_id, storage_org, run_id, job_id, attempt_id,
                attempt_epoch, global_step, kind, layout, state)
         VALUES ($1, $2, 'local', $3, $4, $5, 1, $6, 'full_resume', 'test', 'COMMITTED')",
    )
    .bind(id)
    .bind(s.org)
    .bind(s.run)
    .bind(s.job)
    .bind(s.attempt)
    .bind(step)
    .execute(db.pool())
    .await
    .unwrap();
    id
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p37_divergence_keeps_committed_progress_and_blocks_suspect_weights() {
    divergence_in_batched_history("default", false).await;
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p37_late_divergence_keeps_checkpoints_suspect_with_alert_only() {
    divergence_in_batched_history("alert", true).await;
}

async fn divergence_in_batched_history(action: &str, finished: bool) {
    let db = TestDb::new().await;
    let s = running(&db).await;
    let earlier = checkpoint(&db, &s, 46).await;
    let suspect = checkpoint(&db, &s, 52).await;
    db.seed(&format!(
        "CREATE TABLE p37_test_points PARTITION OF metric_points DEFAULT;
        INSERT INTO safety_run_settings (run_id, action) VALUES ('{}', '{action}');",
        s.run
    ))
    .await;
    let batch: i64 = sqlx::query_scalar(
        "INSERT INTO metric_batches (org_id, run_id, attempt_id, agent_seq, point_count, min_step, max_step)
         VALUES ($1, $2, $3, 1, 91, 10, 100) RETURNING id",
    ).bind(s.org).bind(s.run).bind(s.attempt).fetch_one(db.pool()).await.unwrap();
    let series: i64 = sqlx::query_scalar(
        "INSERT INTO metric_series (org_id, run_id, name, freshness, declared)
         VALUES ($1, $2, 'train/loss', 'live', true) RETURNING id",
    )
    .bind(s.org)
    .bind(s.run)
    .fetch_one(db.pool())
    .await
    .unwrap();
    sqlx::query(
        "INSERT INTO metric_points (series_id, attempt_id, attempt_no, batch_id, step, ts, value)
         SELECT $1, $2, 1, $3, step, now(), CASE WHEN step BETWEEN 51 AND 53 THEN 200.0 ELSE 1.0 END
           FROM generate_series(10, 100) step",
    )
    .bind(series)
    .bind(s.attempt)
    .bind(batch)
    .execute(db.pool())
    .await
    .unwrap();

    if finished {
        db.seed(&format!(
            "UPDATE jobs SET current_attempt_id = NULL, state = 'CANCELLED', finished_at = now() WHERE id = '{}';
             UPDATE runs SET status_summary = 'CANCELLED' WHERE id = '{}';
             UPDATE job_attempts SET state = 'KILLED', ended_at = now() WHERE id = '{}';",
            s.job, s.run, s.attempt,
        )).await;
    }
    let observers = MetricObservers::new();
    let _module = SafetyModule::with_observers(
        db.db().clone(),
        &observers,
        Arc::new(PgAuditSink::new(db.db().clone())),
    );
    let published = IngestedBatch {
        run_id: s.run_id(),
        attempt_id: s.attempt_id(),
        batch_id: batch,
        points: Vec::new(),
    };
    observers.publish(published.clone());
    observers.publish(published);
    tokio::time::timeout(Duration::from_secs(10), async {
        while db.count("safety_metric_receipts").await == 0 {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .unwrap();
    let state: String = sqlx::query_scalar("SELECT state FROM jobs WHERE id = $1")
        .bind(s.job)
        .fetch_one(db.pool())
        .await
        .unwrap();
    assert_eq!(state, if finished { "CANCELLED" } else { "CANCELLING" });
    assert_eq!(db.count("safety_holds").await, 1);
    assert!(check_checkpoint(db.db(), earlier).await.is_ok());
    let denied = check_checkpoint(db.db(), suspect).await.unwrap_err();
    assert!(matches!(denied, mrl_server::modules::jobs::JobsError::Domain(p) if p.status == 409));
    let late = checkpoint(&db, &s, 53).await;
    assert!(check_checkpoint(db.db(), late).await.is_err());
    let saved: i64 =
        sqlx::query_scalar("SELECT count(*) FROM checkpoints WHERE state = 'COMMITTED'")
            .fetch_one(db.pool())
            .await
            .unwrap();
    assert_eq!(saved, 3);
    assert!(invariants::check(db.db()).await.unwrap().is_empty());
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p37_recovery_requires_a_checkpoint_and_honors_two_tries() {
    use mrl_server::modules::{
        guardian::GuardianLaunch,
        jobs::transitions::JobTransitions,
        scheduler::pipeline::{LaunchContributor, LaunchError, LaunchPlan, Placement},
    };

    let db = TestDb::new().await;
    let s = running(&db).await;
    let ckpt = checkpoint(&db, &s, 20).await;
    let retry_id = Uuid::now_v7();
    db.seed(&format!(
        "UPDATE job_attempts SET state = 'LOST', failure_class = 'NODE_LOST/node_rebooted'
            WHERE id = '{old}';
         INSERT INTO job_attempts (id, org_id, job_id, attempt_no, epoch, state, resume_from_checkpoint_id)
            VALUES ('{retry_id}', '{org}', '{job}', 2, 2, 'PENDING', '{ckpt}');
         UPDATE jobs SET current_attempt_id = '{retry_id}', epoch = 2, state = 'PREPARING',
                         retries_used = '{{\"NODE_LOST\": 1}}' WHERE id = '{job}';",
        old = s.attempt, org = s.org, job = s.job,
    )).await;
    let mut tx = db.db().begin().await.unwrap();
    let mut job = JobTransitions::lock(&mut tx, s.org, s.job)
        .await
        .unwrap()
        .unwrap();
    let mut attempt = JobTransitions::lock_attempt(&mut tx, s.org, retry_id)
        .await
        .unwrap()
        .unwrap();
    tx.commit().await.unwrap();
    let placement = Placement {
        node_id: s.node,
        roles: Vec::new(),
        cpu_millis: 0,
        mem_bytes: 0,
    };
    let contributor = GuardianLaunch(db.db().clone(), Arc::new(PgAuditSink::new(db.db().clone())));
    let mut plan = LaunchPlan::default();
    plan.launch.job_spec_json = "{}".into();
    contributor
        .contribute(&job, &attempt, &placement, &mut plan)
        .await
        .unwrap();
    job.retries_used = json!({"NODE_LOST": 2});
    contributor
        .contribute(&job, &attempt, &placement, &mut plan)
        .await
        .unwrap();
    job.retries_used = json!({"NODE_LOST": 3});
    for _ in 0..2 {
        let denied = contributor
            .contribute(&job, &attempt, &placement, &mut plan)
            .await;
        assert!(matches!(denied, Err(LaunchError::Fail(_, why)) if why.contains("twice")));
    }
    assert_eq!(db.count("alerts").await, 1);
    job.retries_used = json!({"NODE_LOST": 1});
    attempt.resume_from_checkpoint_id = None;
    let denied = contributor
        .contribute(&job, &attempt, &placement, &mut plan)
        .await;
    assert!(
        matches!(denied, Err(LaunchError::Fail(_, why)) if why.contains("no committed checkpoint"))
    );
    attempt.resume_from_checkpoint_id = Some(ckpt);
    db.seed(&format!(
        "INSERT INTO guardian_settings VALUES ('{}', 0.1, false, 20);",
        s.node
    ))
    .await;
    let denied = contributor
        .contribute(&job, &attempt, &placement, &mut plan)
        .await;
    assert!(matches!(denied, Err(LaunchError::Fail(_, why)) if why.contains("recovery is off")));
}
