use crate::p22_telemetry::{relay, seed_run, World};
use mrl_proto::worker::v1::{worker_message::Body, PolicyVersionEvent, RolloutBatchSummary};
use mrl_server::modules::{audit::ensure_partitions, nodes::lanes::LaneKind, rl::RolloutModule};
use serde_json::json;
use uuid::Uuid;

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p35_control_replay_reordering_and_foreign_node() {
    let w = World::solo().await;
    let _module = RolloutModule::with_router(w.db.db().clone(), &w.lanes);
    ensure_partitions(w.db.db()).await.unwrap();
    let s = seed_run(&w.db, Uuid::nil(), json!({})).await;
    let version = |state| {
        Body::PolicyVersion(PolicyVersionEvent {
            policy_version: 7,
            state,
            ..Default::default()
        })
    };
    let batch = |batch_no| {
        Body::RolloutBatch(RolloutBatchSummary {
            batch_no,
            ..Default::default()
        })
    };
    for (i, body) in [version(4), version(1), version(4), batch(8), batch(8)]
        .into_iter()
        .enumerate()
    {
        let seq = i as u64 + 1;
        w.deliver(s.node, LaneKind::Control, seq, 0, relay(&s, seq, body))
            .await;
    }
    w.deliver(
        Uuid::now_v7(),
        LaneKind::Control,
        6,
        0,
        relay(&s, 6, batch(9)),
    )
    .await;
    let versions: Vec<i16> = sqlx::query_scalar("SELECT state FROM policy_versions")
        .fetch_all(w.db.pool())
        .await
        .unwrap();
    assert_eq!(versions, [4]);
    let batches: Vec<i64> = sqlx::query_scalar("SELECT batch_no FROM rollout_batches")
        .fetch_all(w.db.pool())
        .await
        .unwrap();
    assert_eq!(batches, [8]);
    let audits:i64=sqlx::query_scalar("SELECT count(*) FROM audit_events WHERE action IN ('worker.policy_version','worker.rollout_batch')").fetch_one(w.db.pool()).await.unwrap();
    assert_eq!(audits, 2);
}
