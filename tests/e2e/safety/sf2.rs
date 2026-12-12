//! Drives the persisted training monitor with a toy length reward.

use crate::{invariants, p37_guardian, pg::TestDb};
use mrl_server::modules::{
    audit::PgAuditSink,
    safety::{check_checkpoint, SafetyModule},
    telemetry::{IngestedBatch, MetricObservers},
};
use serde_json::Value;
use std::sync::Arc;
use std::time::Duration;

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p37_sf2_length_reward_requests_pause_and_flags_the_save() {
    length_reward(false).await;
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p37_sf2_reports_the_checkpoint_hold_when_a_pause_is_already_pending() {
    length_reward(true).await;
}

async fn length_reward(already_pausing: bool) {
    let db = TestDb::new().await;
    let s = p37_guardian::running(&db).await;
    let clean = p37_guardian::checkpoint(&db, &s, 50).await;
    let drifted = p37_guardian::checkpoint(&db, &s, 60).await;
    db.seed(&format!(
        "INSERT INTO safety_run_settings VALUES ('{}', 'pause');
         CREATE TABLE p37_default_metrics PARTITION OF metric_points DEFAULT;",
        s.run,
    ))
    .await;
    let batch: i64 = sqlx::query_scalar(
        "INSERT INTO metric_batches (org_id, run_id, attempt_id, agent_seq, point_count, min_step, max_step)
         VALUES ($1, $2, $3, 1, 102, 10, 60) RETURNING id",
    ).bind(s.org).bind(s.run).bind(s.attempt).fetch_one(db.pool()).await.unwrap();
    let observers = MetricObservers::new();
    let _module = SafetyModule::with_observers(
        db.db().clone(),
        &observers,
        Arc::new(PgAuditSink::new(db.db().clone())),
    );
    for (signal, batch) in [
        ("rl/completion/mean_tokens", batch),
        ("rl/reward/mean", batch),
    ] {
        insert_signal(&db, s.run, s.org, s.attempt, signal, batch).await;
    }
    publish(&db, &observers, &s, batch, 1).await;
    assert_eq!(db.count("alerts").await, 0);
    if already_pausing {
        db.seed(&format!(
            "UPDATE jobs SET state = 'PAUSING', state_reason = '{{\"code\":\"USER\",\"message\":\"User requested a pause.\"}}'
             WHERE id = '{}';
             UPDATE runs SET status_summary = 'PAUSING' WHERE id = '{}';",
            s.job, s.run,
        ))
        .await;
    }
    let correlation: i64 = sqlx::query_scalar(
        "INSERT INTO metric_batches (org_id, run_id, attempt_id, agent_seq, point_count, min_step, max_step)
         VALUES ($1, $2, $3, 2, 51, 10, 60) RETURNING id",
    ).bind(s.org).bind(s.run).bind(s.attempt).fetch_one(db.pool()).await.unwrap();
    insert_signal(
        &db,
        s.run,
        s.org,
        s.attempt,
        "rl/completion/reward_length_spearman",
        correlation,
    )
    .await;
    publish(&db, &observers, &s, correlation, 2).await;
    let (state, reason): (String, String) =
        sqlx::query_as("SELECT state, state_reason->>'message' FROM jobs WHERE id = $1")
            .bind(s.job)
            .fetch_one(db.pool())
            .await
            .unwrap();
    assert_eq!(state, "PAUSING");
    let alert: Value = sqlx::query_scalar("SELECT details FROM alerts WHERE code = 'MRL-RWD-372'")
        .fetch_one(db.pool())
        .await
        .unwrap();
    if already_pausing {
        assert_eq!(reason, "User requested a pause.");
        assert_eq!(alert["action"], "checkpoint_suspect");
        assert_eq!(alert["message"], Value::Null);
    } else {
        assert_eq!(alert["action"], "pause");
        assert_eq!(alert["message"], reason);
    }
    db.seed("DELETE FROM outbox_events WHERE type = 'safety.alert.raised'")
        .await;
    let history: Value = sqlx::query_scalar("SELECT payload->'details' FROM safety_action_events")
        .fetch_one(db.pool())
        .await
        .unwrap();
    assert_eq!(history, alert);
    assert!(check_checkpoint(db.db(), clean).await.is_ok());
    assert!(matches!(
        check_checkpoint(db.db(), drifted).await,
        Err(mrl_server::modules::jobs::JobsError::Domain(p)) if p.status == 409
    ));
    if already_pausing {
        assert!(invariants::check(db.db()).await.unwrap().is_empty());
        return;
    }
    // A failed audit must leave the alert open and the batch available for retry.
    db.seed(
        "CREATE SEQUENCE p37_failed_audits;
         CREATE FUNCTION p37_fail_resolution() RETURNS trigger LANGUAGE plpgsql AS $$
         BEGIN
           PERFORM nextval('p37_failed_audits');
           RAISE EXCEPTION 'resolution audit unavailable';
         END $$;
         CREATE TRIGGER p37_fail_resolution BEFORE INSERT ON audit_events
           FOR EACH ROW WHEN (NEW.action = 'safety.alert_resolved')
           EXECUTE FUNCTION p37_fail_resolution();",
    )
    .await;
    let clears: i64 = sqlx::query_scalar(
        "WITH b AS (
             INSERT INTO metric_batches (org_id, run_id, attempt_id, agent_seq, point_count, min_step, max_step)
             VALUES ($1, $2, $3, 3, 20, 61, 80) RETURNING id
         ), points AS (
             INSERT INTO metric_points (series_id, attempt_id, attempt_no, batch_id, step, ts, value)
             SELECT s.id, $3, 1, b.id, step, now(), 10 FROM metric_series s, b, generate_series(61,80) step
             WHERE s.run_id = $2 AND s.name = 'rl/completion/mean_tokens'
         ) SELECT id FROM b",
    ).bind(s.org).bind(s.run).bind(s.attempt).fetch_one(db.pool()).await.unwrap();
    observers.publish(IngestedBatch {
        run_id: s.run_id(),
        attempt_id: s.attempt_id(),
        batch_id: clears,
        points: Vec::new(),
    });
    tokio::time::timeout(Duration::from_secs(10), async {
        while !sqlx::query_scalar::<_, bool>("SELECT is_called FROM p37_failed_audits")
            .fetch_one(db.pool())
            .await
            .unwrap()
        {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .unwrap();
    assert_eq!(db.count("safety_metric_receipts").await, 2);
    assert_eq!(db.count("safety_action_events").await, 1);
    let open: bool =
        sqlx::query_scalar("SELECT state = 'OPEN' FROM alerts WHERE code = 'MRL-RWD-372'")
            .fetch_one(db.pool())
            .await
            .unwrap();
    assert!(open);
    db.seed("DROP TRIGGER p37_fail_resolution ON audit_events")
        .await;
    publish(&db, &observers, &s, clears, 3).await;
    assert_eq!(db.count("safety_action_events").await, 2);
    let resolved: bool = sqlx::query_scalar(
        "SELECT EXISTS (SELECT FROM audit_events WHERE action = 'safety.alert_resolved')
            AND EXISTS (SELECT FROM alerts WHERE code = 'MRL-RWD-372' AND state = 'RESOLVED')",
    )
    .fetch_one(db.pool())
    .await
    .unwrap();
    assert!(resolved);
    assert!(invariants::check(db.db()).await.unwrap().is_empty());
}

async fn insert_signal(
    db: &TestDb,
    run: uuid::Uuid,
    org: uuid::Uuid,
    attempt: uuid::Uuid,
    signal: &str,
    batch: i64,
) {
    let series: i64 = sqlx::query_scalar(
        "INSERT INTO metric_series (org_id, run_id, name, freshness, declared)
             VALUES ($1, $2, $3, 'live', true) RETURNING id",
    )
    .bind(org)
    .bind(run)
    .bind(signal)
    .fetch_one(db.pool())
    .await
    .unwrap();
    // Score each generated answer by its length. The learned policy doubles its length.
    sqlx::query(
        "INSERT INTO metric_points (series_id, attempt_id, attempt_no, batch_id, step, ts, value)
             SELECT $1, $2, 1, $3, step, now(),
                    CASE WHEN $4 LIKE '%spearman' THEN 1.0 WHEN step <= 50 THEN 10.0 ELSE 20.0 END
              FROM generate_series(10, 60) step",
    )
    .bind(series)
    .bind(attempt)
    .bind(batch)
    .bind(signal)
    .execute(db.pool())
    .await
    .unwrap();
}

async fn publish(
    db: &TestDb,
    observers: &MetricObservers,
    s: &crate::p22_telemetry::Seeded,
    batch: i64,
    expected: i64,
) {
    observers.publish(IngestedBatch {
        run_id: s.run_id(),
        attempt_id: s.attempt_id(),
        batch_id: batch,
        points: Vec::new(),
    });
    tokio::time::timeout(Duration::from_secs(10), async {
        while db.count("safety_metric_receipts").await < expected {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .unwrap();
}

async fn watched_run() -> (crate::p22_telemetry::World, crate::p22_telemetry::Seeded) {
    let w = crate::p22_telemetry::World::solo().await;
    let s = p37_guardian::running(&w.db).await;
    SafetyModule::with_observers(
        w.db.db().clone(),
        &w.observers,
        Arc::new(PgAuditSink::new(w.db.db().clone())),
    );
    (w, s)
}

async fn received(db: &TestDb, count: i64) {
    tokio::time::timeout(Duration::from_secs(10), async {
        while db.count("safety_metric_receipts").await < count {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p37_late_fifth_kl_acts_once_after_a_normal_sixth() {
    use crate::p22_telemetry::{points, send_metrics};
    let (w, s) = watched_run().await;
    let mut initial = points("rl/approx_kl", 1..5, |_| 0.06);
    initial.extend(points("rl/approx_kl", 6..7, |_| 0.0));
    send_metrics(&w, &s, 1, initial).await;
    received(&w.db, 1).await;
    assert_eq!(w.db.count("alerts").await, 0);
    send_metrics(&w, &s, 2, points("rl/approx_kl", 5..6, |_| 0.06)).await;
    received(&w.db, 2).await;
    let (state, step, clears): (String, i64, i32) = sqlx::query_as(
        "SELECT j.state, m.step, m.clear_count FROM jobs j JOIN safety_monitors m ON m.run_id=j.run_id
         WHERE j.id=$1 AND m.detector='D-KL-01'",
    ).bind(s.job).fetch_one(w.db.pool()).await.unwrap();
    assert_eq!((state.as_str(), step, clears), ("PAUSING", 6, 1));
    send_metrics(&w, &s, 3, points("rl/approx_kl", 7..16, |_| 0.0)).await;
    received(&w.db, 3).await;
    assert_eq!(w.db.count("safety_action_events").await, 2);
    // Overlapping evidence after resolution must not raise the same finding again.
    send_metrics(&w, &s, 4, points("rl/approx_kl", 4..5, |_| 0.06)).await;
    received(&w.db, 4).await;
    assert_eq!(w.db.count("safety_action_events").await, 2);
    w.srv.shutdown().await.unwrap();
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p37_retry_uses_declared_readings_and_latest_recomputed_baseline() {
    use crate::p22_telemetry::{next_attempt, points, send_metrics};
    let (w, old) = watched_run().await;
    p37_guardian::opt_in_to_rollback(&w.db, old.run).await;
    let mut initial = points("train/loss", 10..51, |_| 100.0);
    let mut sample = points("rl/entropy", 1..2, |_| 0.01);
    sample[0].undeclared = true;
    initial.extend(sample);
    send_metrics(&w, &old, 1, initial).await;
    received(&w.db, 1).await;
    assert_eq!(w.db.count("alerts").await, 0);
    let s = next_attempt(&w.db, &old).await;
    w.db.seed(&format!(
        "UPDATE jobs SET current_attempt_id='{}', epoch=2 WHERE id='{}'",
        s.attempt, s.job
    ))
    .await;
    let clean = p37_guardian::checkpoint(&w.db, &s, 50).await;
    let suspect = p37_guardian::checkpoint(&w.db, &s, 52).await;
    send_metrics(&w, &s, 2, points("rl/entropy", 1..2, |_| 0.01)).await;
    received(&w.db, 2).await;
    assert_eq!(w.db.count("alerts").await, 1);
    // Recomputed baseline beats attempt one's much larger loss. A late, undeclared
    // outlier must neither poison the new series nor replace a declared reading.
    let mut retry = points(
        "train/loss",
        10..54,
        |step| if step <= 50 { 1.0 } else { 200.0 },
    );
    let mut sample = points("train/loss", 52..53, |_| 1.0);
    sample[0].undeclared = true;
    retry.extend(sample);
    send_metrics(&w, &s, 3, retry).await;
    received(&w.db, 3).await;
    assert!(check_checkpoint(w.db.db(), suspect).await.is_err());
    let resume: uuid::Uuid = sqlx::query_scalar("SELECT checkpoint_id FROM safety_rollbacks")
        .fetch_one(w.db.pool())
        .await
        .unwrap();
    assert_eq!(resume, clean);
    w.srv.shutdown().await.unwrap();
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p37_early_nonfinite_waits_for_running_before_rollback() {
    use crate::p22_telemetry::{points, send_metrics};
    let (w, s) = watched_run().await;
    p37_guardian::opt_in_to_rollback(&w.db, s.run).await;
    let clean = p37_guardian::checkpoint(&w.db, &s, 10).await;
    w.db.seed(&format!(
        "UPDATE jobs SET state='PREPARING' WHERE id='{}'",
        s.job
    ))
    .await;
    send_metrics(&w, &s, 1, points("train/loss", 11..12, |_| f64::NAN)).await;
    // The same observer processes a second job after the early batch.
    let other = crate::p22_telemetry::seed_run(&w.db, s.org, serde_json::json!({})).await;
    w.db.seed(&format!(
        "UPDATE jobs SET current_attempt_id='{}' WHERE id='{}'",
        other.attempt, other.job
    ))
    .await;
    send_metrics(&w, &other, 2, points("rl/entropy", 1..2, |_| 1.0)).await;
    tokio::time::timeout(Duration::from_secs(10), async {
        while w.db.count("safety_monitors").await == 0 {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .unwrap();
    assert_eq!(w.db.count("safety_metric_receipts").await, 1);
    assert_eq!(w.db.count("safety_holds").await, 0);
    w.db.seed(&format!(
        "UPDATE jobs SET state='RUNNING' WHERE id='{}'",
        s.job
    ))
    .await;
    let restarted =
        crate::server::TestServer::solo(vec![Box::new(SafetyModule::new(w.db.db().clone()))]).await;
    received(&w.db, 2).await;
    let resume: uuid::Uuid = sqlx::query_scalar("SELECT checkpoint_id FROM safety_rollbacks")
        .fetch_one(w.db.pool())
        .await
        .unwrap();
    assert_eq!(resume, clean);
    restarted.shutdown().await.unwrap();
    w.srv.shutdown().await.unwrap();
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p37_probe_requires_its_own_declared_version_zero_calibration() {
    use crate::p22_telemetry::{points, send_metrics};
    let (w, s) = watched_run().await;
    w.db.seed(&format!(
        "INSERT INTO rollout_attempt_policy (attempt_id,run_id,base,high)
                        VALUES ('{}','{}',0,403)",
        s.attempt, s.run
    ))
    .await;
    let calibration = "rl/sampling/probe_logp_diff_mean_v0";
    let mut readings = points("rl/sampling/probe_logp_diff_mean", 401..404, |_| 0.04);
    let mut undeclared = points(calibration, 0..1, |_| 0.001);
    undeclared[0].undeclared = true;
    readings.extend(undeclared);
    readings.extend(points(calibration, 401..402, |_| 0.001));
    send_metrics(&w, &s, 1, readings).await;
    received(&w.db, 1).await;
    assert_eq!(w.db.count("alerts").await, 0);
    send_metrics(&w, &s, 2, points(calibration, 0..1, |_| 0.005)).await;
    received(&w.db, 2).await;
    let step: String =
        sqlx::query_scalar("SELECT details->>'step' FROM alerts WHERE code='MRL-MODEL-376'")
            .fetch_one(w.db.pool())
            .await
            .unwrap();
    assert_eq!(step, "403");
    w.srv.shutdown().await.unwrap();
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p37_synchronous_lag_below_one_percent_still_raises() {
    use crate::p22_telemetry::{relay, seed_run, World};
    use mrl_proto::worker::v1::{worker_message::Body, RolloutBatchSummary};
    use mrl_server::modules::nodes::lanes::LaneKind;
    let w = World::solo().await;
    let s = seed_run(
        &w.db,
        uuid::Uuid::nil(),
        serde_json::json!({
            "rollout": {"sync": {"mode": "synchronous"}}
        }),
    )
    .await;
    w.db.seed(&format!(
        "UPDATE jobs SET current_attempt_id='{}' WHERE id='{}'",
        s.attempt, s.job
    ))
    .await;
    SafetyModule::with_observers(
        w.db.db().clone(),
        &w.observers,
        Arc::new(PgAuditSink::new(w.db.db().clone())),
    );
    let msg = relay(
        &s,
        1,
        Body::RolloutBatch(RolloutBatchSummary {
            trainer_step: 100,
            n_samples: 200,
            policy_version_min: 99,
            policy_version_max: 100,
            lag_histogram: [(0, 199), (1, 1)].into_iter().collect(),
            ..Default::default()
        }),
    );
    w.deliver(s.node, LaneKind::Metrics, 1, 0, msg).await;
    received(&w.db, 1).await;
    let step: String =
        sqlx::query_scalar("SELECT details->>'step' FROM alerts WHERE code='MRL-MODEL-375'")
            .fetch_one(w.db.pool())
            .await
            .unwrap();
    assert_eq!(step, "100");
    w.srv.shutdown().await.unwrap();
}
