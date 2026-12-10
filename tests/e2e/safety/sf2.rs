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
