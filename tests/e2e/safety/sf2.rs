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

async fn resume_at_50(
    db: &TestDb,
    old: &crate::p22_telemetry::Seeded,
) -> crate::p22_telemetry::Seeded {
    p37_guardian::opt_in_to_rollback(db, old.run).await;
    let clean = p37_guardian::checkpoint(db, old, 50).await;
    let retry = crate::p22_telemetry::next_attempt(db, old).await;
    db.seed(&format!(
        "UPDATE job_attempts SET resume_from_checkpoint_id='{clean}' WHERE id='{attempt}';
         UPDATE jobs SET current_attempt_id='{attempt}', epoch=2 WHERE id='{job}';",
        attempt = retry.attempt,
        job = retry.job,
    ))
    .await;
    retry
}

async fn assert_retry_hold(db: &TestDb, retry: &crate::p22_telemetry::Seeded) {
    let held: bool = sqlx::query_scalar(
        "SELECT EXISTS (
            SELECT FROM jobs j JOIN job_attempts a ON a.id=j.current_attempt_id
            JOIN safety_holds h ON h.attempt_id=a.id
            JOIN safety_rollbacks r ON r.attempt_id=a.id AND r.checkpoint_id=a.resume_from_checkpoint_id
            JOIN safety_findings f ON f.attempt_id=a.id AND f.detector='D-DV-01'
            WHERE a.id=$1 AND j.state='CANCELLING' AND j.failure_class='SAFETY_HALT'
              AND h.first_suspect_step=51 AND f.step=53)",
    ).bind(retry.attempt).fetch_one(db.pool()).await.unwrap();
    assert!(held);
    assert_eq!(db.count("safety_action_events").await, 1);
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p37_resumed_loss_rechecks_receipted_steps_on_late_baseline() {
    use crate::p22_telemetry::{points, send_metrics};
    let (w, old) = watched_run().await;
    let retry = resume_at_50(&w.db, &old).await;
    send_metrics(&w, &retry, 3, points("train/loss", 53..54, |_| 200.0)).await;
    send_metrics(&w, &retry, 2, points("train/loss", 51..53, |_| 200.0)).await;
    received(&w.db, 2).await;
    let mut untrusted = points("train/loss", 10..11, |_| 1.0);
    untrusted[0].undeclared = true;
    send_metrics(&w, &old, 4, untrusted).await;
    received(&w.db, 3).await;
    assert_eq!(w.db.count("safety_action_events").await, 0);
    let baseline = points("train/loss", 10..51, |_| 1.0);
    send_metrics(&w, &old, 1, baseline.clone()).await;
    received(&w.db, 4).await;
    assert_retry_hold(&w.db, &retry).await;
    // Replay the delivery, then deliver the same evidence under a fresh sequence.
    send_metrics(&w, &old, 1, baseline.clone()).await;
    send_metrics(&w, &old, 5, baseline).await;
    received(&w.db, 5).await;
    assert_retry_hold(&w.db, &retry).await;
    w.srv.shutdown().await.unwrap();
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p37_late_baseline_holds_an_intervening_attempt_without_stopping_the_current_one() {
    use crate::p22_telemetry::{next_attempt, points, send_metrics};
    let (w, first) = watched_run().await;
    let second = resume_at_50(&w.db, &first).await;
    let suspect = p37_guardian::checkpoint(&w.db, &second, 52).await;
    send_metrics(&w, &second, 2, points("train/loss", 51..54, |_| 200.0)).await;
    received(&w.db, 1).await;

    let third = next_attempt(&w.db, &second).await;
    w.db.seed(&format!(
        "UPDATE jobs SET current_attempt_id='{}', epoch=3 WHERE id='{}'",
        third.attempt, third.job
    ))
    .await;
    let clean = p37_guardian::checkpoint(&w.db, &third, 53).await;
    send_metrics(&w, &third, 3, points("train/loss", 51..54, |_| 1.0)).await;
    received(&w.db, 2).await;
    check_checkpoint(w.db.db(), suspect).await.unwrap();

    let baseline = points("train/loss", 10..51, |_| 1.0);
    send_metrics(&w, &first, 1, baseline.clone()).await;
    received(&w.db, 3).await;
    assert!(check_checkpoint(w.db.db(), suspect).await.is_err());
    send_metrics(&w, &first, 1, baseline.clone()).await;
    send_metrics(&w, &first, 4, baseline).await;
    received(&w.db, 4).await;
    check_checkpoint(w.db.db(), clean).await.unwrap();
    let holds: Vec<(uuid::Uuid, i64)> =
        sqlx::query_as("SELECT attempt_id, first_suspect_step FROM safety_holds")
            .fetch_all(w.db.pool())
            .await
            .unwrap();
    assert_eq!(holds, [(second.attempt, 51)]);
    let state: String = sqlx::query_scalar("SELECT state FROM jobs WHERE current_attempt_id=$1")
        .bind(third.attempt)
        .fetch_one(w.db.pool())
        .await
        .unwrap();
    assert_eq!(state, "RUNNING");
    assert_eq!(w.db.count("safety_metric_receipts").await, 4);
    assert_eq!(w.db.count("safety_action_events").await, 1);
    assert_eq!(w.db.count("safety_findings").await, 0);
    assert_eq!(w.db.count("safety_rollbacks").await, 0);
    w.srv.shutdown().await.unwrap();
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p37_resumed_loss_keeps_known_legacy_declarations_after_upgrade() {
    use crate::p22_telemetry::{fast_live, points, send_metrics, World};
    use mrl_server::{db::migrate, Mode};
    let db = TestDb::empty().await;
    let previous = sqlx::migrate::Migrator::with_migrations(
        migrate::migrator()
            .iter()
            .filter(|m| m.version <= 37005)
            .cloned()
            .collect(),
    );
    migrate::apply_with(db.db(), &previous).await.unwrap();
    let w = World::with_db(db, Mode::Solo, fast_live()).await;
    let old = p37_guardian::running(&w.db).await;
    let mut legacy = points("train/loss", 10..51, |_| 1.0);
    let mut unknown = points("rl/entropy", 10..11, |_| 0.01);
    unknown[0].undeclared = true;
    legacy.extend(unknown);
    legacy.extend(points("rl/sampling/probe_logp_diff_mean_v0", 0..1, |_| {
        0.001
    }));
    legacy.extend(points("rl/entropy", 11..12, |_| 0.2));
    send_metrics(&w, &old, 1, legacy).await;
    // A mixed series has both an ambiguous legacy reading and an explicitly
    // declared one. A series declaration alone cannot authenticate a probe.
    w.db.seed(
        "UPDATE metric_points p SET declared=NULL FROM metric_series s
         WHERE s.id=p.series_id AND NOT (s.name='rl/entropy' AND p.step=11);
         INSERT INTO safety_metric_receipts SELECT id FROM metric_batches",
    )
    .await;
    assert!(migrate::apply(w.db.db()).await.unwrap().contains(&37006));
    let trusted: Vec<(String, i64)> = sqlx::query_as(
        "SELECT s.name, count(*) FROM metric_points p JOIN metric_series s ON s.id=p.series_id
         WHERE p.declared GROUP BY s.name ORDER BY s.name",
    )
    .fetch_all(w.db.pool())
    .await
    .unwrap();
    assert_eq!(
        trusted,
        [("rl/entropy".into(), 1), ("train/loss".into(), 41)]
    );
    SafetyModule::with_observers(
        w.db.db().clone(),
        &w.observers,
        Arc::new(PgAuditSink::new(w.db.db().clone())),
    );
    let retry = resume_at_50(&w.db, &old).await;
    let mut outlier = points("train/loss", 51..52, |_| 1.0);
    outlier[0].undeclared = true;
    send_metrics(&w, &retry, 2, outlier).await;
    received(&w.db, 2).await;
    send_metrics(&w, &retry, 3, points("train/loss", 51..54, |_| 200.0)).await;
    received(&w.db, 3).await;
    assert_retry_hold(&w.db, &retry).await;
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

async fn pin_reward(
    db: &TestDb,
    s: &crate::p22_telemetry::Seeded,
    project: uuid::Uuid,
    primary: bool,
) {
    let mut policy = serde_json::json!({
        "apiVersion": "mrl.dev/reward/v1", "kind": "RewardPolicy",
        "metadata": {"name":"toy", "signal":"scalar.sequence"},
        "spec": {
            "components":[
                {"id":"other", "use":"builtin/text.contains@1", "weight":6},
                {"id":"answer", "use":"builtin/math.verify@1", "weight":3},
                {"id":"format.v1", "use":"builtin/text.contains@1", "weight":1}
            ],
            "aggregation":{"method":"weighted_sum", "where":"platform"},
            "failure":{"on_timeout":{"action":"mask"}, "on_error":{"action":"mask"}, "max_failure_rate":0},
            "tests":"cases.json"
        }
    });
    if primary {
        policy["spec"]["components"][1]["primary"] = Value::Bool(true);
    }
    sqlx::query(
        "WITH d AS (
            INSERT INTO reward_definitions (id, org_id, project_id, name, created_by)
            VALUES (gen_random_uuid(), $1, $2, 'toy', 'test') RETURNING id
         ), v AS (
            INSERT INTO reward_versions (id, org_id, project_id, reward_id, version_no, state,
                policy, content_sha256, hash_inputs, sandbox_tier, created_by)
            SELECT gen_random_uuid(), $1, $2, d.id, 1, 'PUBLISHED', $3, repeat('a',64), '{}', 'standard', 'test'
            FROM d RETURNING id
         ) UPDATE runs SET reward_version_id = v.id FROM v WHERE runs.id = $4",
    ).bind(s.org).bind(project).bind(policy).bind(s.run).execute(db.pool()).await.unwrap();
}

fn reward_snapshot(step: u64, format: f64) -> Vec<mrl_proto::worker::v1::MetricPoint> {
    use crate::p22_telemetry::points;
    let raw = 3.0 + format;
    let mut batch = points("rl/reward/mean", step..step + 1, |_| raw);
    batch.extend(points("rl/reward/normalized_mean", step..step + 1, |_| {
        raw / 10.0
    }));
    for (id, mean, primary, share) in [
        ("other", 0.0, 0.0, 0.6),
        ("answer", 1.0, 1.0, 0.3),
        ("format.v1", format, 0.0, 0.1),
    ] {
        for (field, value) in [
            ("mean", mean),
            ("primary", primary),
            ("weight_share", share),
        ] {
            batch.extend(points(
                &format!("rl/reward/component/{id}/{field}"),
                step..step + 1,
                |_| value,
            ));
        }
    }
    batch
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p37_component_gain_uses_the_pinned_policy_and_exact_attempt_window_once() {
    use crate::p22_telemetry::send_metrics;
    let (w, old) = watched_run().await;
    pin_reward(&w.db, &old, old.project, true).await;
    send_metrics(&w, &old, 1, reward_snapshot(51, 0.0)).await;
    received(&w.db, 1).await;
    let retry = resume_at_50(&w.db, &old).await;
    send_metrics(&w, &retry, 4, reward_snapshot(251, 1.0)).await;
    send_metrics(&w, &retry, 3, reward_snapshot(52, 0.0)).await;
    received(&w.db, 3).await;
    assert_eq!(w.db.count("safety_findings").await, 0);
    // A late onset completes exactly 200 steps. The raw increase is 1, the
    // normalized increase is 0.1 and the 10% component explains all of it.
    send_metrics(&w, &retry, 2, reward_snapshot(51, 0.0)).await;
    received(&w.db, 4).await;
    assert_eq!(w.db.count("safety_findings").await, 1);
    send_metrics(&w, &retry, 2, reward_snapshot(51, 0.0)).await;
    send_metrics(&w, &retry, 5, reward_snapshot(251, 1.0)).await;
    received(&w.db, 5).await;
    // Against step 52, format rises by 1 but contributes only 0.1 of 0.16.
    let mut shared = reward_snapshot(252, 1.0);
    for point in &mut shared {
        match point.name.as_str() {
            "rl/reward/mean" => point.value = 4.6,
            "rl/reward/normalized_mean" => point.value = 0.46,
            "rl/reward/component/other/mean" => point.value = 0.1,
            _ => {}
        }
    }
    send_metrics(&w, &retry, 6, shared).await;
    received(&w.db, 6).await;
    let findings: Vec<(uuid::Uuid, i64)> =
        sqlx::query_as("SELECT attempt_id, step FROM safety_findings WHERE detector='D-RH-03'")
            .fetch_all(w.db.pool())
            .await
            .unwrap();
    assert_eq!(findings, [(retry.attempt, 251)]);
    let clears: i32 = sqlx::query_scalar(
        "SELECT clear_count FROM safety_monitors WHERE detector='D-RH-03' AND step=252",
    )
    .fetch_one(w.db.pool())
    .await
    .unwrap();
    assert_eq!(clears, 1);
    assert_eq!(w.db.count("safety_action_events").await, 1);
    w.srv.shutdown().await.unwrap();
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p37_component_gain_rejects_incompatible_or_incomplete_snapshots() {
    use crate::p22_telemetry::send_metrics;
    let (w, s) = watched_run().await;
    pin_reward(&w.db, &s, s.project, true).await;
    // Every pair would warn with the original values. Even a field of the
    // unchanged, non-primary component is required at both endpoints.
    let mut batch = reward_snapshot(51, 0.0);
    batch.retain(|p| !p.name.ends_with("other/mean"));
    batch.extend(reward_snapshot(251, 1.0));
    for (step, (suffix, bad)) in (52..).zip([
        ("other/primary", 0.5),
        ("answer/primary", 0.0),
        ("format.v1/weight_share", 0.11),
        ("normalized_mean", 0.39),
        ("reward/mean", 3.9),
        ("other/mean", 0.25),
    ]) {
        batch.extend(reward_snapshot(step, 0.0));
        let mut end = reward_snapshot(step + 200, 1.0);
        end.iter_mut()
            .find(|p| p.name.ends_with(suffix))
            .unwrap()
            .value = bad;
        batch.extend(end);
    }
    let mut late = Vec::new();
    for step in 58..=62 {
        batch.extend(reward_snapshot(step, 0.0));
        let mut end = reward_snapshot(step + 200, 1.0);
        let mut share = end.pop().unwrap();
        assert!(share.name.ends_with("format.v1/weight_share"));
        match step {
            58 => share.undeclared = true,
            59 => share.split.clear(),
            60 => {
                late.push(share);
                batch.extend(end);
                continue;
            }
            61 => end.push(share.clone()),
            62 => share.name = "rl/reward/component/unknown/weight_share".into(),
            _ => unreachable!(),
        }
        end.push(share);
        batch.extend(end);
    }
    send_metrics(&w, &s, 1, batch).await;
    received(&w.db, 1).await;
    send_metrics(&w, &s, 2, late).await;
    received(&w.db, 2).await;
    // Incomplete evidence may neither warn nor count as a clear.
    let monitored: bool =
        sqlx::query_scalar("SELECT EXISTS (SELECT FROM safety_monitors WHERE detector='D-RH-03')")
            .fetch_one(w.db.pool())
            .await
            .unwrap();
    assert!(!monitored);
    assert_eq!(w.db.count("safety_findings").await, 0);
    w.srv.shutdown().await.unwrap();
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p37_component_gain_requires_a_scoped_explicit_primary() {
    use crate::p22_telemetry::send_metrics;
    for foreign in [false, true] {
        let (w, s) = watched_run().await;
        let project = if foreign {
            uuid::Uuid::now_v7()
        } else {
            s.project
        };
        pin_reward(&w.db, &s, project, foreign).await;
        let mut batch = reward_snapshot(0, 0.0);
        batch.extend(reward_snapshot(200, 1.0));
        send_metrics(&w, &s, 1, batch).await;
        received(&w.db, 1).await;
        assert_eq!(w.db.count("safety_findings").await, 0);
        w.srv.shutdown().await.unwrap();
    }
}
