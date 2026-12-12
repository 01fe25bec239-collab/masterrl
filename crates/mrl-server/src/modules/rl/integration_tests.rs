use crate::p22_telemetry::{relay, seed_run, World};
use mrl_domain::ids::{ArtifactId, ProjectId};
use mrl_proto::worker::v1::{worker_message::Body, PolicyVersionEvent, RolloutBatchSummary};
use mrl_server::config::Mode;
use mrl_server::modules::artifacts::{ArtifactsModule, NewArtifact};
use mrl_server::modules::lineage::{LineageWriter, NodeRef, Relation};
use mrl_server::modules::{audit::ensure_partitions, nodes::lanes::LaneKind, rl::RolloutModule};
use mrl_server::seams::{Principal, RequestContext, RequestMeta};
use serde_json::{json, Value};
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

async fn reserve_trainer(w: &World, s: &crate::p22_telemetry::Seeded) {
    let pool = Uuid::now_v7();
    sqlx::query("INSERT INTO compute_pools (id, name) VALUES ($1, 'rollout fixture')")
        .bind(pool)
        .execute(w.db.pool())
        .await
        .unwrap();
    sqlx::query(
        "INSERT INTO compute_nodes (id, pool_id, hostname, lifecycle, status)
                 VALUES ($1, $2, 'trainer', 'STATIC', 'ONLINE')",
    )
    .bind(s.node)
    .bind(pool)
    .execute(w.db.pool())
    .await
    .unwrap();
    sqlx::query("UPDATE jobs SET current_attempt_id=$1 WHERE id=$2")
        .bind(s.attempt)
        .bind(s.job)
        .execute(w.db.pool())
        .await
        .unwrap();
    sqlx::query("INSERT INTO resource_reservations
                 (id, org_id, owner_kind, job_id, attempt_id, pool_id, node_id, state, epoch, lease_expires_at)
                 VALUES ($1,$2,'job',$3,$4,$5,$6,'ACTIVE',1,now()+interval '2 minutes')")
        .bind(Uuid::now_v7()).bind(s.org).bind(s.job).bind(s.attempt).bind(pool).bind(s.node)
        .execute(w.db.pool()).await.unwrap();
}

async fn grouped_trainer(w: &World) -> crate::p22_telemetry::Seeded {
    RolloutModule::with_router(w.db.db().clone(), &w.lanes);
    ensure_partitions(w.db.db()).await.unwrap();
    let s = seed_run(&w.db, Uuid::nil(), json!({})).await;
    reserve_trainer(w, &s).await;
    sqlx::query("UPDATE runs SET algorithm_id='grpo' WHERE id=$1")
        .bind(s.run)
        .execute(w.db.pool())
        .await
        .unwrap();
    sqlx::query(
        "INSERT INTO rollout_attempt_policy (attempt_id,run_id,base,high,reserved_through)
                 VALUES ($1,$2,0,0,4294967295)",
    )
    .bind(s.attempt)
    .bind(s.run)
    .execute(w.db.pool())
    .await
    .unwrap();
    s
}

fn sample(batch_no: u64, version: u64, trainer_step: u64) -> Body {
    Body::RolloutBatch(RolloutBatchSummary {
        batch_no,
        trainer_step,
        policy_version_min: version,
        policy_version_max: version,
        n_samples: 2,
        lag_histogram: [(0, 2)].into_iter().collect(),
        ..Default::default()
    })
}

fn publication(policy_version: u64, state: i32, trainer_step: u64) -> Body {
    Body::PolicyVersion(PolicyVersionEvent {
        policy_version,
        state,
        trainer_step,
        optimizer_updates: trainer_step,
        fingerprint: format!("fp:{trainer_step}"),
        acked_workers: u32::from(state >= 3),
        ..Default::default()
    })
}

async fn enqueue(w: &World, s: &crate::p22_telemetry::Seeded, seq: u64, body: Body) {
    use mrl_proto::agent::v1::Lane;
    use mrl_server::modules::nodes::{lanes::Admission, store};
    let mut msg = relay(s, seq, body);
    msg.seq = seq;
    let control = w.lanes.control_sink("worker.rollout_batch").unwrap();
    let mut tx = w.db.db().begin().await.unwrap();
    let admission = control.admit(&mut tx, s.node, &msg).await.unwrap();
    assert_ne!(admission, Admission::Refused);
    store::inbox(&mut tx, s.node, 1, Lane::Control, &msg, admission)
        .await
        .unwrap();
    tx.commit().await.unwrap();
}

async fn drain(w: &World, node: Uuid) {
    let dispatch = w.lanes.sink_for(LaneKind::Control).unwrap();
    mrl_server::modules::nodes::store::dispatch(w.db.db(), dispatch.as_ref(), node)
        .await
        .unwrap();
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p38_only_verified_event_fields_can_prove_a_batch() {
    let w = World::solo().await;
    let s = grouped_trainer(&w).await;
    for (i, body) in [
        sample(1, 1, 11),
        sample(2, 1, 10),
        publication(1, 1, 11),
        publication(1, 4, 10),
        publication(1, 5, 11),
        publication(2, 4, 0),
        publication(2, 3, 11),
        sample(3, 2, 0),
        sample(4, 2, 11),
    ]
    .into_iter()
    .enumerate()
    {
        enqueue(&w, &s, i as u64 + 1, body).await;
    }
    drain(&w, s.node).await;
    let batches: Vec<i64> =
        sqlx::query_scalar("SELECT batch_no FROM rollout_batches ORDER BY batch_no")
            .fetch_all(w.db.pool())
            .await
            .unwrap();
    assert_eq!(batches, [2, 3]);
    let versions: Vec<(i16, Value)> =
        sqlx::query_as("SELECT state,summary FROM policy_versions ORDER BY version")
            .fetch_all(w.db.pool())
            .await
            .unwrap();
    assert_eq!(versions.len(), 2);
    for ((state, summary), step) in versions.iter().zip([10, 0]) {
        assert_eq!(*state, 4);
        assert_eq!(summary["trainer_step"], step);
        assert_eq!(summary["optimizer_updates"], step);
        assert_eq!(summary["fingerprint"], format!("fp:{step}"));
    }
    assert_eq!(w.db.count("node_control_inbox").await, 0);
    // Future admission also sees the verified identity, including a real zero step.
    let control = w.lanes.control_sink("worker.rollout_batch").unwrap();
    let mut tx = w.db.db().begin().await.unwrap();
    for (version, step) in [(1, 10), (2, 0)] {
        use mrl_server::modules::nodes::lanes::Admission;
        for (reported, expected) in [(step, Admission::Fenced), (11, Admission::Refused)] {
            let msg = relay(&s, 10, sample(5, version, reported));
            assert_eq!(
                control.admit(&mut tx, s.node, &msg).await.unwrap(),
                expected
            );
        }
    }
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p38_upgrade_defers_an_already_acknowledged_batch_until_proof() {
    use mrl_proto::agent::v1::Lane;
    use prost::Message;
    let w = World::solo().await;
    let s = grouped_trainer(&w).await;
    sqlx::raw_sql(
        "ALTER TABLE node_control_inbox DROP COLUMN waiting_attempt,
                   DROP COLUMN waiting_version, DROP COLUMN waiting_step;
                   DELETE FROM _sqlx_migrations WHERE version=38002;",
    )
    .execute(w.db.pool())
    .await
    .unwrap();
    let mut msg = relay(&s, 1, sample(1, 0, 10));
    msg.seq = 1;
    sqlx::query(
        "INSERT INTO node_control_inbox (node_id,stream,seq,session_epoch,message,admission_fenced)
                 VALUES ($1,$2,1,1,$3,true)",
    )
    .bind(s.node)
    .bind(Lane::Control as i16)
    .bind(msg.encode_to_vec())
    .execute(w.db.pool())
    .await
    .unwrap();
    assert_eq!(
        mrl_server::db::migrate::apply(w.db.db()).await.unwrap(),
        [38002]
    );
    drain(&w, s.node).await;
    assert_eq!(w.db.count("rollout_batches").await, 0);
    let waiting: Option<(Uuid, i64, i64)> = sqlx::query_as(
        "SELECT waiting_attempt,waiting_version,waiting_step FROM node_control_inbox
         WHERE lease_token IS NULL AND leased_until IS NULL",
    )
    .fetch_optional(w.db.pool())
    .await
    .unwrap();
    assert_eq!(waiting, Some((s.attempt, 0, 10)));
    enqueue(&w, &s, 2, publication(0, 4, 10)).await;
    drain(&w, s.node).await;
    assert_eq!(w.db.count("rollout_batches").await, 1);
    assert_eq!(w.db.count("node_control_inbox").await, 0);
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p38_retry_drains_admitted_proof_then_retires_unpublished_waiters() {
    use mrl_server::modules::nodes::store;
    let w = World::solo().await;
    let s = grouped_trainer(&w).await;
    enqueue(&w, &s, 1, sample(1, 1, 10)).await;
    enqueue(&w, &s, 2, sample(2, 2, 11)).await;
    assert!(store::inbox_nodes(w.db.db()).await.unwrap().is_empty());
    assert_eq!(w.db.count("node_control_inbox").await, 2);
    enqueue(&w, &s, 3, publication(1, 4, 10)).await;
    let next = crate::p22_telemetry::next_attempt(&w.db, &s).await;
    let mut tx = w.db.db().begin().await.unwrap();
    sqlx::query("UPDATE jobs SET epoch=2, current_attempt_id=$2 WHERE id=$1")
        .bind(s.job)
        .bind(next.attempt)
        .execute(&mut *tx)
        .await
        .unwrap();
    let attempt =
        mrl_server::modules::jobs::JobTransitions::lock_attempt(&mut tx, s.org, next.attempt)
            .await
            .unwrap()
            .unwrap();
    assert!(
        mrl_server::modules::rl::policy::assign(&mut tx, s.run, &attempt)
            .await
            .unwrap()
    );
    sqlx::query("UPDATE resource_reservations SET epoch=2, attempt_id=$2 WHERE attempt_id=$1")
        .bind(s.attempt)
        .bind(next.attempt)
        .execute(&mut *tx)
        .await
        .unwrap();
    tx.commit().await.unwrap();
    assert_eq!(store::inbox_nodes(w.db.db()).await.unwrap(), [s.node]);
    drain(&w, s.node).await;
    // New traffic on this trainer must not keep waiters for its old attempt alive.
    enqueue(&w, &next, 4, publication(1 << 32, 4, 12)).await;
    assert_eq!(store::inbox_nodes(w.db.db()).await.unwrap(), [s.node]);
    assert_eq!(w.db.count("node_control_inbox").await, 1);
    drain(&w, s.node).await;
    let batches: Vec<i64> = sqlx::query_scalar("SELECT batch_no FROM rollout_batches")
        .fetch_all(w.db.pool())
        .await
        .unwrap();
    assert_eq!(batches, [1]);
    assert_eq!(w.db.count("node_control_inbox").await, 0);
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p38_resumed_batches_wait_for_current_zero_lag_proof() {
    use mrl_proto::agent::v1::Lane;
    use mrl_server::modules::nodes::{lanes::Admission, store};

    let w = World::solo().await;
    let _module = RolloutModule::with_router(w.db.db().clone(), &w.lanes);
    ensure_partitions(w.db.db()).await.unwrap();
    let s = seed_run(&w.db, Uuid::nil(), json!({})).await;
    reserve_trainer(&w, &s).await;
    let base = 1_u64 << 32;
    sqlx::query(
        "INSERT INTO rollout_attempt_policy
                 (attempt_id,run_id,base,parent,high,reserved_through)
                 VALUES ($1,$2,4294967296,1,4294967296,8589934591)",
    )
    .bind(s.attempt)
    .bind(s.run)
    .execute(w.db.pool())
    .await
    .unwrap();
    let control = w.lanes.control_sink("worker.rollout_batch").unwrap();
    let batch = |batch_no, min, max, lag, step| {
        Body::RolloutBatch(RolloutBatchSummary {
            batch_no,
            policy_version_min: min,
            policy_version_max: max,
            trainer_step: step,
            n_samples: 2,
            lag_histogram: [(lag, 2)].into_iter().collect(),
            ..Default::default()
        })
    };
    let version = |policy_version, state, acked_workers, probe_delta| {
        Body::PolicyVersion(PolicyVersionEvent {
            policy_version,
            parent_policy_version: 1,
            state,
            trainer_step: 10,
            fingerprint: "fp1:current".into(),
            acked_workers,
            probe_delta,
            ..Default::default()
        })
    };
    let mut tx = w.db.db().begin().await.unwrap();
    // The P35 path can still attribute a batch to the committed parent.
    let stale = relay(&s, 1, batch(1, 1, 1, 0, 10));
    assert_eq!(
        control.admit(&mut tx, s.node, &stale).await.unwrap(),
        Admission::Fenced
    );
    sqlx::query("UPDATE runs SET algorithm_id='grpo' WHERE id=$1")
        .bind(s.run)
        .execute(&mut *tx)
        .await
        .unwrap();
    for body in [
        batch(1, 1, 1, 0, 10),
        batch(1, 1, base, 0, 10),
        batch(1, base, base + 1, 0, 10),
        batch(1, base, base, 1, 10),
        version(base, 4, 0, 0.0),
        version(base, 4, 1, 0.06),
    ] {
        assert_eq!(
            control
                .admit(&mut tx, s.node, &relay(&s, 1, body))
                .await
                .unwrap(),
            Admission::Refused
        );
    }
    tx.commit().await.unwrap();
    let dispatch = w.lanes.sink_for(LaneKind::Control).unwrap();
    for (index, body) in [
        batch(1, base, base, 0, 10),
        batch(2, base, base, 0, 11),
        version(base, 3, 1, 0.01),
        version(base, 5, 1, 0.01),
        version(base, 4, 1, 0.01),
        batch(1, base, base, 0, 10),
        batch(3, base, base, 0, 10),
        batch(4, base + 1, base + 1, 0, 11),
        version(base + 1, 6, 0, 0.0),
    ]
    .into_iter()
    .enumerate()
    {
        let seq = index as u64 + 1;
        let mut msg = relay(&s, seq, body);
        msg.seq = seq;
        let mut tx = w.db.db().begin().await.unwrap();
        let admission = control.admit(&mut tx, s.node, &msg).await.unwrap();
        assert_ne!(admission, Admission::Refused);
        store::inbox(&mut tx, s.node, 1, Lane::Control, &msg, admission)
            .await
            .unwrap();
        tx.commit().await.unwrap();
        store::dispatch(w.db.db(), dispatch.as_ref(), s.node)
            .await
            .unwrap();
        let batches: Vec<i64> =
            sqlx::query_scalar("SELECT batch_no FROM rollout_batches ORDER BY batch_no")
                .fetch_all(w.db.pool())
                .await
                .unwrap();
        let expected: &[i64] = match seq {
            1..=3 => &[],
            4..=6 => &[1],
            _ => &[1, 3],
        };
        assert_eq!(batches, expected, "after event {seq}");
    }
    assert_eq!(w.db.count("node_control_inbox").await, 0);
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p35_durable_rollout_admission_survives_retry() {
    use mrl_proto::agent::v1::Lane;
    use mrl_server::modules::nodes::{lanes::Admission, store};

    let w = World::solo().await;
    let _module = RolloutModule::with_router(w.db.db().clone(), &w.lanes);
    ensure_partitions(w.db.db()).await.unwrap();
    let s = seed_run(&w.db, Uuid::nil(), json!({})).await;
    reserve_trainer(&w, &s).await;
    let make = |seq| {
        let mut msg = relay(
            &s,
            seq,
            Body::RolloutBatch(RolloutBatchSummary {
                batch_no: seq,
                ..Default::default()
            }),
        );
        msg.seq = seq;
        msg
    };
    let control = w.lanes.control_sink("worker.rollout_batch").unwrap();
    let msg = make(1);
    let mut tx = w.db.db().begin().await.unwrap();
    let accepted = control.admit(&mut tx, s.node, &msg).await.unwrap();
    assert_eq!(accepted, Admission::Fenced);
    store::inbox(&mut tx, s.node, 1, Lane::Control, &msg, accepted)
        .await
        .unwrap();
    tx.commit().await.unwrap();
    let version = |seq, s: &crate::p22_telemetry::Seeded, policy_version, state| {
        let mut msg = relay(
            s,
            seq,
            Body::PolicyVersion(PolicyVersionEvent {
                policy_version,
                state,
                abort_reason: if state == 6 {
                    "transfer stopped".into()
                } else {
                    String::new()
                },
                ..Default::default()
            }),
        );
        msg.seq = seq;
        msg
    };
    let dispatch = w.lanes.sink_for(LaneKind::Control).unwrap();
    for (seq, number, state) in [(3, 0, 4), (4, 1, 4), (5, 2, 1), (6, 2, 6)] {
        let mut tx = w.db.db().begin().await.unwrap();
        let msg = version(seq, &s, number, state);
        let accepted = control.admit(&mut tx, s.node, &msg).await.unwrap();
        assert_eq!(accepted, Admission::Fenced);
        store::inbox(&mut tx, s.node, 1, Lane::Control, &msg, accepted)
            .await
            .unwrap();
        tx.commit().await.unwrap();
        if state == 1 {
            store::dispatch(w.db.db(), dispatch.as_ref(), s.node)
                .await
                .unwrap();
        }
    }

    let checkpoint = Uuid::now_v7();
    sqlx::query("INSERT INTO checkpoints
        (id,org_id,storage_org,run_id,job_id,attempt_id,attempt_epoch,global_step,policy_version,kind,layout,state)
        VALUES ($1,$2,'local',$3,$4,$5,1,10,0,'full_resume','hf-trainer-v1','COMMITTED')")
        .bind(checkpoint).bind(s.org).bind(s.run).bind(s.job).bind(s.attempt)
        .execute(w.db.pool()).await.unwrap();
    let next = crate::p22_telemetry::next_attempt(&w.db, &s).await;
    let mut tx = w.db.db().begin().await.unwrap();
    sqlx::query("UPDATE jobs SET epoch=2, current_attempt_id=$2 WHERE id=$1")
        .bind(s.job)
        .bind(next.attempt)
        .execute(&mut *tx)
        .await
        .unwrap();
    sqlx::query("UPDATE job_attempts SET resume_from_checkpoint_id=$2 WHERE id=$1")
        .bind(next.attempt)
        .bind(checkpoint)
        .execute(&mut *tx)
        .await
        .unwrap();
    let attempt =
        mrl_server::modules::jobs::JobTransitions::lock_attempt(&mut tx, s.org, next.attempt)
            .await
            .unwrap()
            .unwrap();
    for high in [i64::MAX - 1, i64::MAX] {
        sqlx::query("UPDATE checkpoints SET policy_version=$2 WHERE id=$1")
            .bind(checkpoint)
            .bind(high)
            .execute(&mut *tx)
            .await
            .unwrap();
        for _ in 0..2 {
            assert!(
                !mrl_server::modules::rl::policy::assign(&mut tx, s.run, &attempt)
                    .await
                    .unwrap()
            );
        }
    }
    sqlx::query("UPDATE checkpoints SET policy_version=0 WHERE id=$1")
        .bind(checkpoint)
        .execute(&mut *tx)
        .await
        .unwrap();
    assert!(
        mrl_server::modules::rl::policy::assign(&mut tx, s.run, &attempt)
            .await
            .unwrap()
    );
    let during: i16 =
        sqlx::query_scalar("SELECT state FROM policy_versions WHERE run_id=$1 AND version=2")
            .bind(s.run)
            .fetch_one(&mut *tx)
            .await
            .unwrap();
    assert_eq!(
        during, 7,
        "recovery runs before the admitted abort is dispatched"
    );
    sqlx::query("UPDATE resource_reservations SET epoch=2, attempt_id=$2 WHERE attempt_id=$1")
        .bind(s.attempt)
        .bind(next.attempt)
        .execute(&mut *tx)
        .await
        .unwrap();
    tx.commit().await.unwrap();
    let assigned: (i64, i64) =
        sqlx::query_as("SELECT base, parent FROM rollout_attempt_policy WHERE attempt_id=$1")
            .bind(next.attempt)
            .fetch_one(w.db.pool())
            .await
            .unwrap();
    assert_eq!(assigned, (3, 0));

    let mut tx = w.db.db().begin().await.unwrap();
    assert_eq!(
        control
            .admit(&mut tx, next.node, &version(6, &next, 2, 4))
            .await
            .unwrap(),
        Admission::Refused
    );
    let new = version(7, &next, 3, 4);
    let accepted = control.admit(&mut tx, next.node, &new).await.unwrap();
    assert_eq!(accepted, Admission::Fenced);
    store::inbox(&mut tx, next.node, 1, Lane::Control, &new, accepted)
        .await
        .unwrap();
    tx.commit().await.unwrap();

    let newer = make(2);
    let mut tx = w.db.db().begin().await.unwrap();
    let refused = control.admit(&mut tx, s.node, &newer).await.unwrap();
    assert_eq!(refused, Admission::Refused);
    tx.rollback().await.unwrap();
    store::dispatch(w.db.db(), dispatch.as_ref(), s.node)
        .await
        .unwrap();
    let batches: Vec<i64> = sqlx::query_scalar("SELECT batch_no FROM rollout_batches")
        .fetch_all(w.db.pool())
        .await
        .unwrap();
    assert_eq!(batches, [1]);
    let versions: Vec<(i64, i16)> =
        sqlx::query_as("SELECT version, state FROM policy_versions ORDER BY version")
            .fetch_all(w.db.pool())
            .await
            .unwrap();
    assert_eq!(versions, [(0, 4), (1, 7), (2, 6), (3, 4)]);
    let reason: String = sqlx::query_scalar(
        "SELECT summary->>'abort_reason' FROM policy_versions WHERE run_id=$1 AND version=2",
    )
    .bind(s.run)
    .fetch_one(w.db.pool())
    .await
    .unwrap();
    assert_eq!(reason, "transfer stopped");
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn vanished_trainer_cannot_reuse_an_unreported_policy_version() {
    let w = World::solo().await;
    let seeded = seed_run(&w.db, Uuid::nil(), json!({})).await;
    let first = crate::p22_telemetry::next_attempt(&w.db, &seeded).await;
    let mut tx = w.db.db().begin().await.unwrap();
    let attempt =
        mrl_server::modules::jobs::JobTransitions::lock_attempt(&mut tx, seeded.org, first.attempt)
            .await
            .unwrap()
            .unwrap();
    assert!(
        mrl_server::modules::rl::policy::assign(&mut tx, seeded.run, &attempt)
            .await
            .unwrap()
    );
    let offered: i64 = sqlx::query_scalar(
        "SELECT reserved_through FROM rollout_attempt_policy WHERE attempt_id=$1",
    )
    .bind(first.attempt)
    .fetch_one(&mut *tx)
    .await
    .unwrap();
    tx.commit().await.unwrap();

    // The trainer may have transferred any reserved version before sending an event.
    let next = crate::p22_telemetry::next_attempt(&w.db, &first).await;
    let mut tx = w.db.db().begin().await.unwrap();
    let attempt =
        mrl_server::modules::jobs::JobTransitions::lock_attempt(&mut tx, seeded.org, next.attempt)
            .await
            .unwrap()
            .unwrap();
    assert!(
        mrl_server::modules::rl::policy::assign(&mut tx, seeded.run, &attempt)
            .await
            .unwrap()
    );
    let base: i64 =
        sqlx::query_scalar("SELECT base FROM rollout_attempt_policy WHERE attempt_id=$1")
            .bind(next.attempt)
            .fetch_one(&mut *tx)
            .await
            .unwrap();
    assert_eq!(base, offered + 1);
    tx.commit().await.unwrap();
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p35_control_keeps_policy_metadata_across_sparse_and_reordered_updates() {
    let w = World::solo().await;
    let _module = RolloutModule::with_router(w.db.db().clone(), &w.lanes);
    ensure_partitions(w.db.db()).await.unwrap();
    let s = seed_run(&w.db, Uuid::nil(), json!({})).await;
    let events = [
        (1, 1, "allocated", ""),
        (1, 4, "", ""),
        (2, 4, "", ""),
        (2, 1, "late", ""),
        (3, 6, "", "transfer failed"),
        (3, 7, "", ""),
        (4, 2, "", ""),
        (4, 6, "", "transfer failed"),
        (4, 4, "", ""),
    ];
    for (i, (policy_version, state, fingerprint, abort_reason)) in events.into_iter().enumerate() {
        let seq = i as u64 + 1;
        let body = Body::PolicyVersion(PolicyVersionEvent {
            policy_version,
            state,
            fingerprint: fingerprint.into(),
            abort_reason: abort_reason.into(),
            ..Default::default()
        });
        w.deliver(s.node, LaneKind::Control, seq, 0, relay(&s, seq, body))
            .await;
    }
    let rows: Vec<(i16, Value)> =
        sqlx::query_as("SELECT state, summary FROM policy_versions ORDER BY version")
            .fetch_all(w.db.pool())
            .await
            .unwrap();
    assert_eq!(rows.iter().map(|r| r.0).collect::<Vec<_>>(), [4, 4, 6, 6]);
    assert_eq!(rows[0].1["fingerprint"], "allocated");
    assert_eq!(rows[1].1["fingerprint"], "late");
    assert_eq!(rows[1].1["state"], "POLICY_VERSION_STATE_ACTIVE");
    assert_eq!(rows[2].1["abort_reason"], "transfer failed");
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p35_control_indexes_only_committed_run_archives_allowed_by_dataset_policy() {
    let w = World::solo().await;
    let _module = RolloutModule::with_router(w.db.db().clone(), &w.lanes);
    ensure_partitions(w.db.db()).await.unwrap();
    let s = seed_run(&w.db, Uuid::nil(), json!({})).await;
    let project = ProjectId::from_uuid(s.project).to_string();
    let run = s.run_id();
    let dataset = Uuid::now_v7();
    let version = Uuid::now_v7();
    sqlx::query(
        "INSERT INTO datasets (id, org_id, project_id, name, sensitivity, created_by)
                 VALUES ($1, $2, $3, 'P35 data', 'internal', 'fixture')",
    )
    .bind(dataset)
    .bind(s.org)
    .bind(s.project)
    .execute(w.db.pool())
    .await
    .unwrap();
    sqlx::query("INSERT INTO dataset_versions (id, org_id, dataset_id, seq, schema_id, state, source_kind, created_by)
                 VALUES ($1, $2, $3, 1, 'fixture', 'INGESTING', 'generated', 'fixture')")
        .bind(version).bind(s.org).bind(dataset).execute(w.db.pool()).await.unwrap();
    let mut tx = w.db.pool().begin().await.unwrap();
    sqlx::query("ALTER TABLE run_configs DISABLE TRIGGER run_configs_immutable")
        .execute(&mut *tx)
        .await
        .unwrap();
    sqlx::query("UPDATE run_configs SET dataset_version_ids=ARRAY[$1] WHERE run_id=$2")
        .bind(version)
        .bind(s.run)
        .execute(&mut *tx)
        .await
        .unwrap();
    sqlx::query("ALTER TABLE run_configs ENABLE TRIGGER run_configs_immutable")
        .execute(&mut *tx)
        .await
        .unwrap();
    tx.commit().await.unwrap();

    let dir = tempfile::tempdir().unwrap();
    let artifacts = ArtifactsModule::with_backend(
        w.db.db().clone(),
        mrl_storage::BackendConfig::Local {
            root: dir.path().join("objects"),
        },
        Mode::Solo,
        dir.path().join("scratch"),
    )
    .store();
    let payload = b"rollout archive fixture";
    let store = artifacts.org_store("local").await.unwrap();
    let source = store.keys().rollout(&run, "7", "8").unwrap();
    store.put(&source, payload.as_slice().into()).await.unwrap();
    let artifact = artifacts.register(
        &crate::seams::build(crate::seams::solo("fixture"), Mode::Solo),
        &RequestContext::new(Principal::local_owner(), &RequestMeta {
            trace_id: "00000000000000000000000000000001".into(),
            request_id: "p35".into(),
        }),
        NewArtifact {
            name: "rollouts-7-8".into(),
            prefix: Some(format!("runs/{run}/")),
            project_id: Some(project),
            manifest: json!({
                "schema_version": "artifact-manifest/v1", "kind": "other", "created_at": "2026-11-30T00:00:00Z",
                    "files": [{"path": "rollouts/7/8.parquet", "size": payload.len(), "sha256": mrl_storage::sha256_hex(payload), "role": "other"}],
            }),
            links: vec![],
            uploads: Default::default(),
        },
        None,
    ).await.unwrap();
    assert_eq!(artifact.state, "COMMITTED");
    let deliver = |seq, batch_no, archive_ref| {
        let body = Body::RolloutBatch(RolloutBatchSummary {
            batch_no,
            archive_ref,
            policy_version_min: 7,
            policy_version_max: 7,
            ..Default::default()
        });
        w.deliver(s.node, LaneKind::Control, seq, 0, relay(&s, seq, body))
    };
    let reference = async |batch_no: i64| {
        sqlx::query_scalar::<_, Option<String>>(
            "SELECT summary->>'archive_ref' FROM rollout_batches WHERE batch_no=$1",
        )
        .bind(batch_no)
        .fetch_one(w.db.pool())
        .await
        .unwrap()
    };
    deliver(1, 8, "x".repeat(8192)).await;
    deliver(2, 8, ArtifactId::new().to_string()).await;
    deliver(3, 8, artifact.id.clone()).await;
    assert_eq!(reference(8).await, None);
    let mut tx = w.db.pool().begin().await.unwrap();
    LineageWriter::link(
        &mut tx,
        "local",
        NodeRef::parse(&run).unwrap(),
        Relation::Produced,
        NodeRef::parse(&artifact.id).unwrap(),
    )
    .await
    .unwrap();
    tx.commit().await.unwrap();
    sqlx::query("UPDATE datasets SET sensitivity='restricted-pii' WHERE id=$1")
        .bind(dataset)
        .execute(w.db.pool())
        .await
        .unwrap();
    deliver(4, 8, artifact.id.clone()).await;
    assert_eq!(reference(8).await, None, "restricted data");
    sqlx::query("UPDATE datasets SET sensitivity='internal' WHERE id=$1")
        .bind(dataset)
        .execute(w.db.pool())
        .await
        .unwrap();
    deliver(5, 7, artifact.id.clone()).await;
    assert_eq!(reference(7).await, None, "wrong batch");
    deliver(6, 8, artifact.id.clone()).await;
    assert_eq!(reference(8).await, Some(artifact.id));
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p35_control_publishes_a_cpu_staged_archive_through_p19() {
    publishes_archive(ArchiveDelivery::Interrupted).await;
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p35_archive_recovers_late_put_after_command_was_cleared() {
    publishes_archive(ArchiveDelivery::Expired).await;
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p35_archive_recovers_late_put_after_trainer_removal() {
    publishes_archive(ArchiveDelivery::Removed).await;
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p35_archive_reconciles_stored_bytes_after_losing_the_put_receipt() {
    publishes_archive(ArchiveDelivery::LostReceipt).await;
}

enum ArchiveDelivery {
    Interrupted,
    Expired,
    Removed,
    LostReceipt,
}

async fn publishes_archive(delivery: ArchiveDelivery) {
    use axum::{body::Body as HttpBody, http::Method};
    use mrl_proto::agent::v1::{command::Kind, CommandResult, Lane};
    use mrl_proto::worker::v1::RolloutArchiveStaged;
    use mrl_server::modules::nodes::{lanes::Admission, store, NodesModule};
    use mrl_server::modules::rl::archive::Publisher;
    use prost::Message;

    let w = World::team().await;
    let _module = RolloutModule::with_router(w.db.db().clone(), &w.lanes);
    ensure_partitions(w.db.db()).await.unwrap();
    let s = seed_run(&w.db, w.orgs[0], json!({})).await;
    let pool = Uuid::now_v7();
    sqlx::query("INSERT INTO compute_pools (id, org_id, name) VALUES ($1,$2,'archive fixture')")
        .bind(pool)
        .bind(s.org)
        .execute(w.db.pool())
        .await
        .unwrap();
    sqlx::query(
        "INSERT INTO compute_nodes (id,pool_id,hostname,lifecycle,status)
        VALUES ($1,$2,'trainer','STATIC','ONLINE')",
    )
    .bind(s.node)
    .bind(pool)
    .execute(w.db.pool())
    .await
    .unwrap();
    sqlx::query("UPDATE jobs SET current_attempt_id=$1 WHERE id=$2")
        .bind(s.attempt)
        .bind(s.job)
        .execute(w.db.pool())
        .await
        .unwrap();
    sqlx::query(
        "INSERT INTO resource_reservations
        (id,org_id,owner_kind,job_id,attempt_id,pool_id,node_id,state,epoch,lease_expires_at)
        VALUES ($1,$2,'job',$3,$4,$5,$6,'ACTIVE',1,now()+interval '2 minutes')",
    )
    .bind(Uuid::now_v7())
    .bind(s.org)
    .bind(s.job)
    .bind(s.attempt)
    .bind(pool)
    .bind(s.node)
    .execute(w.db.pool())
    .await
    .unwrap();
    let bytes =
        include_bytes!("../../../../../tests/fixtures/p27/filtered/shards/train-00000.parquet");
    let sha256 = mrl_storage::sha256_hex(bytes);
    let mut msg = relay(
        &s,
        1,
        Body::RolloutBatch(RolloutBatchSummary {
            batch_no: 1,
            policy_version_min: 7,
            policy_version_max: 7,
            staged_archive: Some(RolloutArchiveStaged {
                policy_version: 7,
                size: bytes.len() as u64,
                sha256,
            }),
            ..Default::default()
        }),
    );
    msg.seq = 1;
    let sink = w.lanes.control_sink("worker.rollout_batch").unwrap();
    let mut tx = w.db.db().begin().await.unwrap();
    let admission = sink.admit(&mut tx, s.node, &msg).await.unwrap();
    assert_eq!(admission, Admission::Fenced);
    store::inbox(&mut tx, s.node, 1, Lane::Control, &msg, admission)
        .await
        .unwrap();
    tx.commit().await.unwrap();
    let dispatch = w.lanes.sink_for(LaneKind::Control).unwrap();
    store::dispatch(w.db.db(), dispatch.as_ref(), s.node)
        .await
        .unwrap();

    sqlx::query("UPDATE jobs SET state='FINALIZING' WHERE id=$1")
        .bind(s.job)
        .execute(w.db.pool())
        .await
        .unwrap();
    let dir = tempfile::tempdir().unwrap();
    let module = ArtifactsModule::with_backend(
        w.db.db().clone(),
        mrl_storage::BackendConfig::Local {
            root: dir.path().join("objects"),
        },
        Mode::Solo,
        dir.path().join("scratch"),
    );
    let artifacts = module.store();
    let config = mrl_server::Config::default();
    let gateway = NodesModule::from_config(w.db.db().clone(), &config).gateway();
    let publisher = Publisher::new(w.db.db().clone(), artifacts.clone(), &gateway);
    let http = crate::seams::build(crate::seams::solo(crate::server::TEST_SECRET), Mode::Solo);
    let mut seams = http.clone();
    seams.authorizer = std::sync::Arc::new(mrl_server::modules::tenancy::Rbac::new(
        w.db.db().clone(),
        Mode::Team,
    ));
    let srv = crate::server::TestServer::start(config, http, vec![Box::new(module)])
        .await
        .unwrap();
    publisher.pass(&seams).await.unwrap();
    let (id, payload): (Uuid, Vec<u8>) = sqlx::query_as(
        "SELECT c.id,c.payload FROM rollout_archive_uploads u JOIN agent_commands c ON c.id=u.command_id",
    ).fetch_one(w.db.pool()).await.unwrap();
    let command = mrl_proto::agent::v1::Command::decode(payload.as_slice()).unwrap();
    let Some(Kind::UploadArtifacts(upload)) = command.kind else {
        panic!("upload command")
    };
    assert!(upload.retained_rollout_archive);
    assert_eq!(upload.attempt.unwrap().attempt_id, s.attempt_id());
    assert_eq!(upload.items[0].local_path, "rollouts/7/1.parquet");
    sqlx::query("UPDATE agent_commands SET state='SENT' WHERE id=$1")
        .bind(id)
        .execute(w.db.pool())
        .await
        .unwrap();
    let interrupted = |id: Uuid| CommandResult {
        command_id: id.to_string(),
        accepted: false,
        failure: Some(mrl_proto::common::v1::Failure {
            class: mrl_proto::common::v1::FailureClass::InfraTransient as i32,
            sub_code: "interrupted".into(),
            ..Default::default()
        }),
    };
    let remove = || async {
        sqlx::query("UPDATE compute_nodes SET status='DECOMMISSIONED' WHERE id=$1")
            .bind(s.node)
            .execute(w.db.pool())
            .await
            .unwrap();
    };
    let pending = || async {
        sqlx::query_as::<_, (Option<Uuid>, Option<time::OffsetDateTime>)>(
            "SELECT command_id, finished_at FROM rollout_archive_uploads",
        )
        .fetch_one(w.db.pool())
        .await
        .unwrap()
    };
    let put = |url: String| {
        let srv = &srv;
        async move {
            let response = srv
                .request(
                    Method::PUT,
                    &url,
                    &[("x-mrl-launch-secret", srv.secret.as_str())],
                    HttpBody::from(bytes.as_slice()),
                )
                .await;
            assert_eq!(response.status, 200, "{}", response.text());
        }
    };
    match delivery {
        ArchiveDelivery::Interrupted => {
            let mut tx = w.db.db().begin().await.unwrap();
            store::command_result(&mut tx, s.node, &interrupted(id))
                .await
                .unwrap();
            tx.commit().await.unwrap();
            publisher.pass(&seams).await.unwrap();
            assert_eq!(
                pending().await,
                (None, None),
                "interruption before PUT queues a retry"
            );

            sqlx::query("UPDATE rollout_archive_uploads SET retry_at=now()")
                .execute(w.db.pool())
                .await
                .unwrap();
            publisher.pass(&seams).await.unwrap();
            let (retry, payload): (Uuid, Vec<u8>) = sqlx::query_as(
                "SELECT c.id,c.payload FROM rollout_archive_uploads u JOIN agent_commands c ON c.id=u.command_id",
            ).fetch_one(w.db.pool()).await.unwrap();
            assert_ne!(retry, id);
            let command = mrl_proto::agent::v1::Command::decode(payload.as_slice()).unwrap();
            let Some(Kind::UploadArtifacts(upload)) = command.kind else {
                panic!("retry upload command")
            };
            sqlx::query("UPDATE agent_commands SET state='SENT' WHERE id=$1")
                .bind(retry)
                .execute(w.db.pool())
                .await
                .unwrap();
            put(upload.items[0].url.clone()).await;
            let mut tx = w.db.db().begin().await.unwrap();
            store::command_result(&mut tx, s.node, &interrupted(retry))
                .await
                .unwrap();
            tx.commit().await.unwrap();
            remove().await;
        }
        ArchiveDelivery::Expired => {
            sqlx::query("UPDATE agent_commands SET state='EXPIRED' WHERE id=$1")
                .bind(id)
                .execute(w.db.pool())
                .await
                .unwrap();
            publisher.pass(&seams).await.unwrap();
            assert_eq!(pending().await, (None, None));
            put(upload.items[0].url.clone()).await;
            // Recover from storage even if the proxy's PUT receipt is missing.
            sqlx::query("UPDATE rollout_archive_uploads SET put_ready=false")
                .execute(w.db.pool())
                .await
                .unwrap();
            remove().await;
        }
        ArchiveDelivery::Removed | ArchiveDelivery::LostReceipt => {
            let lose_receipt = matches!(delivery, ArchiveDelivery::LostReceipt);
            remove().await;
            publisher.pass(&seams).await.unwrap();
            assert_eq!(
                pending().await,
                (Some(id), None),
                "issued ticket can still complete"
            );

            let mut wrong = bytes.to_vec();
            wrong[0] ^= 1;
            let headers = [("x-mrl-launch-secret", srv.secret.as_str())];
            let bad = srv
                .request(
                    Method::PUT,
                    &upload.items[0].url,
                    &headers,
                    HttpBody::from(wrong),
                )
                .await;
            assert_eq!(bad.status, 200, "{}", bad.text());
            publisher.pass(&seams).await.unwrap();
            let archive: Option<String> =
                sqlx::query_scalar("SELECT summary->>'archive_ref' FROM rollout_batches")
                    .fetch_one(w.db.pool())
                    .await
                    .unwrap();
            assert!(
                archive.is_none(),
                "the PUT receipt cannot bypass the P19 digest check"
            );

            // Park the body after ticket validation and let the publisher's deadline pass.
            let (started, started_rx) = tokio::sync::oneshot::channel();
            let (release, release_rx) = tokio::sync::oneshot::channel();
            use tokio_stream::StreamExt as _;
            let body = HttpBody::from_stream(tokio_stream::once((started, release_rx)).then(
                move |(started, release_rx)| async move {
                    started.send(()).unwrap();
                    release_rx.await.unwrap();
                    Ok::<_, std::io::Error>(axum::body::Bytes::from_static(bytes))
                },
            ));
            let url = &upload.items[0].url;
            let request = srv.request(Method::PUT, url, &headers, body);
            let settle = async {
                started_rx.await.unwrap();
                sqlx::query(
                    "UPDATE rollout_archive_uploads SET ticket_expires_at=now(), retry_at=now()",
                )
                .execute(w.db.pool())
                .await
                .unwrap();
                publisher.pass(&seams).await.unwrap();
                assert!(
                    pending().await.1.is_some(),
                    "an empty issued transfer reaches its deadline"
                );
                if lose_receipt {
                    w.db.seed(
                        "CREATE FUNCTION test_fail_archive_receipt() RETURNS trigger LANGUAGE plpgsql AS $$
                         BEGIN RAISE EXCEPTION 'test PUT receipt connection failure'; END $$;
                         CREATE TRIGGER test_fail_archive_receipt BEFORE UPDATE ON rollout_archive_uploads
                         FOR EACH ROW WHEN (NEW.put_ready AND NOT OLD.put_ready)
                         EXECUTE FUNCTION test_fail_archive_receipt();",
                    ).await;
                }
                release.send(()).unwrap();
            };
            let (response, ()) = tokio::join!(request, settle);
            if lose_receipt {
                assert_eq!(response.status, 500, "{}", response.text());
                assert!(
                    pending().await.1.is_some(),
                    "the completion receipt never reopened the row"
                );
            } else {
                assert_eq!(response.status, 200, "{}", response.text());
                assert!(
                    pending().await.1.is_none(),
                    "the acknowledged PUT wakes publication"
                );
            }
        }
    }
    publisher.pass(&seams).await.unwrap();
    publisher.pass(&seams).await.unwrap();
    let receipt: String = sqlx::query_scalar("SELECT summary->>'archive_ref' FROM rollout_batches")
        .fetch_one(w.db.pool())
        .await
        .unwrap();
    let id = receipt.parse::<ArtifactId>().unwrap();
    assert_eq!(
        artifacts
            .get(
                &mrl_domain::ids::OrgId::from_uuid(s.org).to_string(),
                id.as_uuid()
            )
            .await
            .unwrap()
            .unwrap()
            .state,
        "COMMITTED"
    );
    let count: i64 = sqlx::query_scalar("SELECT count(*) FROM artifacts WHERE state='COMMITTED'")
        .fetch_one(w.db.pool())
        .await
        .unwrap();
    assert_eq!(count, 1);
    srv.shutdown().await.unwrap();
}

#[tokio::test]
#[ignore = "needs PostgreSQL"]
async fn p35_archive_dispatch_failures_cannot_starve_other_machines() {
    use mrl_server::modules::nodes::NodesModule;
    use mrl_server::modules::rl::archive::Publisher;

    let w = World::solo().await;
    let removed = seed_run(&w.db, Uuid::nil(), json!({})).await;
    let blocked = seed_run(&w.db, Uuid::nil(), json!({})).await;
    let healthy = seed_run(&w.db, Uuid::nil(), json!({})).await;

    let pool = Uuid::now_v7();
    sqlx::query("INSERT INTO compute_pools (id, name) VALUES ($1, 'archive retries')")
        .bind(pool)
        .execute(w.db.pool())
        .await
        .unwrap();
    for (source, host, status, count) in [
        (&removed, "removed", "DECOMMISSIONED", 32_i64),
        (&blocked, "dispatch-error", "ONLINE", 32),
        (&healthy, "healthy", "ONLINE", 1),
    ] {
        sqlx::query(
            "INSERT INTO compute_nodes (id,pool_id,hostname,lifecycle,status)
             VALUES ($1,$2,$3,'STATIC',$4)",
        )
        .bind(source.node)
        .bind(pool)
        .bind(host)
        .bind(status)
        .execute(w.db.pool())
        .await
        .unwrap();
        sqlx::query(
            "INSERT INTO rollout_batches(run_id,attempt_id,batch_no,summary)
             SELECT $1,$2,n,'{}' FROM generate_series(1,$3) n",
        )
        .bind(source.run)
        .bind(source.attempt)
        .bind(count)
        .execute(w.db.pool())
        .await
        .unwrap();
        sqlx::query(
            "INSERT INTO rollout_archive_uploads
             (attempt_id,batch_no,node_id,policy_version,size_bytes,sha256,retained)
             SELECT attempt_id,batch_no,$2,0,1,repeat('0',64),true
             FROM rollout_batches WHERE attempt_id=$1",
        )
        .bind(source.attempt)
        .bind(source.node)
        .execute(w.db.pool())
        .await
        .unwrap();
    }
    w.db.seed(
        "CREATE FUNCTION test_archive_dispatch_error() RETURNS trigger LANGUAGE plpgsql AS $$
         BEGIN
             IF EXISTS (SELECT FROM compute_nodes WHERE id=NEW.node_id AND hostname='dispatch-error')
             THEN RAISE EXCEPTION 'test dispatch failure'; END IF;
             RETURN NEW;
         END $$;
         CREATE TRIGGER test_archive_dispatch_error BEFORE INSERT ON agent_commands
         FOR EACH ROW EXECUTE FUNCTION test_archive_dispatch_error();",
    )
    .await;
    let dir = tempfile::tempdir().unwrap();
    let module = ArtifactsModule::with_backend(
        w.db.db().clone(),
        mrl_storage::BackendConfig::Local {
            root: dir.path().join("objects"),
        },
        Mode::Solo,
        dir.path().join("scratch"),
    );
    let config = mrl_server::Config::default();
    let gateway = NodesModule::from_config(w.db.db().clone(), &config).gateway();
    let publisher = Publisher::new(w.db.db().clone(), module.store(), &gateway);
    let seams = crate::seams::build(crate::seams::solo(crate::server::TEST_SECRET), Mode::Solo);

    for _ in 0..3 {
        publisher.pass(&seams).await.unwrap();
    }
    let finished: i64 = sqlx::query_scalar(
        "SELECT count(*) FROM rollout_archive_uploads WHERE node_id=$1 AND finished_at IS NOT NULL",
    )
    .bind(removed.node)
    .fetch_one(w.db.pool())
    .await
    .unwrap();
    assert_eq!(finished, 32, "end retries for a removed trainer");
    let deferred: i64 = sqlx::query_scalar(
        "SELECT count(*) FROM rollout_archive_uploads
         WHERE node_id=$1 AND retry_at>now() AND finished_at IS NULL AND command_id IS NULL",
    )
    .bind(blocked.node)
    .fetch_one(w.db.pool())
    .await
    .unwrap();
    assert_eq!(
        deferred, 32,
        "defer the full batch of transient dispatch errors"
    );
    let sent: i64 = sqlx::query_scalar(
        "SELECT count(*) FROM rollout_archive_uploads WHERE node_id=$1 AND command_id IS NOT NULL",
    )
    .bind(healthy.node)
    .fetch_one(w.db.pool())
    .await
    .unwrap();
    assert_eq!(
        sent, 1,
        "the healthy trainer gets its upload on the next pass"
    );
}
