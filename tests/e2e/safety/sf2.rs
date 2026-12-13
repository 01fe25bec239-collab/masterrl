//! Drives the persisted training monitor with a toy length reward.

use crate::{invariants, p37_guardian, pg::TestDb};
use mrl_server::modules::{
    safety::{check_checkpoint, SafetyModule},
    telemetry::{IngestedBatch, MetricObservers},
};
use std::time::Duration;

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p37_sf2_length_reward_requests_pause_and_flags_the_save() {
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
         VALUES ($1, $2, $3, 1, 153, 10, 60) RETURNING id",
    ).bind(s.org).bind(s.run).bind(s.attempt).fetch_one(db.pool()).await.unwrap();
    for signal in [
        "rl/completion/mean_tokens",
        "rl/completion/reward_length_spearman",
        "rl/reward/mean",
    ] {
        let series: i64 = sqlx::query_scalar(
            "INSERT INTO metric_series (org_id, run_id, name, freshness, declared)
             VALUES ($1, $2, $3, 'live', true) RETURNING id",
        )
        .bind(s.org)
        .bind(s.run)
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
        ).bind(series).bind(s.attempt).bind(batch).bind(signal).execute(db.pool()).await.unwrap();
    }
    let observers = MetricObservers::new();
    let _module = SafetyModule::with_observers(db.db().clone(), &observers);
    observers.publish(IngestedBatch {
        run_id: s.run_id(),
        attempt_id: s.attempt_id(),
        batch_id: batch,
        points: Vec::new(),
    });
    tokio::time::timeout(Duration::from_secs(10), async {
        while db.count("safety_metric_receipts").await == 0 {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .unwrap();
    let job: String = sqlx::query_scalar("SELECT state FROM jobs WHERE id = $1")
        .bind(s.job)
        .fetch_one(db.pool())
        .await
        .unwrap();
    assert_eq!(job, "PAUSING");
    let alert: bool =
        sqlx::query_scalar("SELECT EXISTS(SELECT FROM alerts WHERE code = 'MRL-RWD-372')")
            .fetch_one(db.pool())
            .await
            .unwrap();
    assert!(alert);
    assert!(check_checkpoint(db.db(), clean).await.is_ok());
    assert!(matches!(
        check_checkpoint(db.db(), drifted).await,
        Err(mrl_server::modules::jobs::JobsError::Domain(p)) if p.status == 409
    ));
    assert!(invariants::check(db.db()).await.unwrap().is_empty());
}
