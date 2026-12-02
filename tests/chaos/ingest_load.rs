//! Metrics-ingest load run (S10-T12): the R1 target load through P22's ingest path on a real
//! PostgreSQL. 20 concurrent runs × 50 series × 1 point/s (1,000 points/s) for
//! `MRL_LOAD_SECONDS` (default 60; the recorded run used 1800), then a 10× burst for
//! `MRL_LOAD_BURST_SECONDS` (default 20; recorded 60). Each write is one worker metrics batch
//! (one point per series); its latency is the whole ingest call (receipt, series, points,
//! progress, commit). Prints one `P31_INGEST_LOAD {…}` line with the achieved rates and
//! p50/p95/p99 per phase; fails if any write errors, a point is missing, or the sustained phase
//! falls below 95 % of its target rate. Compiled by mrl-testkit under its P31 marker:
//!
//! ```text
//! MRL_LOAD_SECONDS=1800 MRL_LOAD_BURST_SECONDS=60 \
//!   cargo test -p mrl-testkit --lib p31_ingest_load -- --ignored --nocapture
//! ```

use crate::p22_telemetry::{seed_run, Seeded};
use crate::pg::TestDb;
use mrl_proto::worker::v1::MetricPoint;
use mrl_server::config::Mode;
use mrl_server::modules::artifacts::ArtifactsModule;
use mrl_server::modules::telemetry::ingest::{Delivery, Owner};
use mrl_server::modules::telemetry::{Ingest, MetricObservers};
use serde_json::json;
use std::sync::Arc;
use std::time::{Duration, Instant};
use uuid::Uuid;

const RUNS: usize = 20;
const SERIES: usize = 50;

fn seconds(var: &str, default: u64) -> u64 {
    std::env::var(var)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// Every run writes `per_second` batches each second for `secs`; returns each write's latency.
async fn phase(
    ingest: &Arc<Ingest>,
    runs: &[Seeded],
    first_step: u64,
    per_second: u64,
    secs: u64,
) -> (Vec<Duration>, Duration) {
    let started = Instant::now();
    let mut tasks = Vec::new();
    for (i, s) in runs.iter().enumerate() {
        let (ingest, s) = (ingest.clone(), *s);
        tasks.push(tokio::spawn(async move {
            let owner = Owner {
                org: s.org,
                run: s.run,
                attempt: s.attempt,
                attempt_no: s.attempt_no,
            };
            let mut lat = Vec::new();
            let mut tick = tokio::time::interval(Duration::from_micros(1_000_000 / per_second));
            for n in 0..secs * per_second {
                tick.tick().await;
                let step = first_step + n;
                let points: Vec<MetricPoint> = (0..SERIES)
                    .map(|k| MetricPoint {
                        name: format!("load/series_{k:02}"),
                        split: "train".into(),
                        step,
                        value: (step as f64).mul_add(1e-3, k as f64),
                        ..MetricPoint::default()
                    })
                    .collect();
                let delivery = Delivery {
                    node: s.node,
                    stream: mrl_proto::agent::v1::Lane::Telemetry,
                    // Unique per run and step across both phases.
                    seq: (i as u64) << 40 | step,
                };
                let t = Instant::now();
                ingest
                    .metrics(owner, delivery, None, &points)
                    .await
                    .unwrap_or_else(|e| panic!("ingest failed: {e}"));
                lat.push(t.elapsed());
            }
            lat
        }));
    }
    let mut all = Vec::new();
    for t in tasks {
        all.extend(t.await.unwrap());
    }
    (all, started.elapsed())
}

fn summary(lat: &mut [Duration], took: Duration, target_pps: f64) -> serde_json::Value {
    lat.sort();
    let pct = |p: f64| {
        let i = ((lat.len() as f64 * p).ceil() as usize).clamp(1, lat.len()) - 1;
        lat[i].as_secs_f64() * 1000.0
    };
    let points = (lat.len() * SERIES) as f64;
    json!({
        "batches": lat.len(),
        "points": points,
        "seconds": took.as_secs_f64(),
        "target_points_per_s": target_pps,
        "points_per_s": points / took.as_secs_f64(),
        "p50_ms": pct(0.50), "p95_ms": pct(0.95), "p99_ms": pct(0.99), "max_ms": pct(1.0),
    })
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "needs DATABASE_URL; a load run"]
async fn p31_ingest_load_records_rate_and_p99() {
    let db = TestDb::new().await;
    let objects = tempfile::tempdir().unwrap();
    let artifacts = ArtifactsModule::with_backend(
        db.db().clone(),
        mrl_storage::BackendConfig::Local {
            root: objects.path().join("objects"),
        },
        Mode::Solo,
        objects.path().join("scratch"),
    );
    let ingest = Arc::new(Ingest::new(
        db.db().clone(),
        artifacts.store(),
        MetricObservers::new(),
        // The default per-run limit is above SERIES.
        1000,
    ));
    let org = Uuid::now_v7();
    let mut runs = Vec::new();
    for _ in 0..RUNS {
        runs.push(seed_run(&db, org, json!({})).await);
    }
    let (sustain, burst) = (
        seconds("MRL_LOAD_SECONDS", 60),
        seconds("MRL_LOAD_BURST_SECONDS", 20),
    );
    let (mut a, took_a) = phase(&ingest, &runs, 1, 1, sustain).await;
    let (mut b, took_b) = phase(&ingest, &runs, 1 + sustain, 10, burst).await;
    let target = (RUNS * SERIES) as f64;
    let sustained = summary(&mut a, took_a, target);
    let bursty = summary(&mut b, took_b, 10.0 * target);
    let stored: i64 = sqlx::query_scalar("SELECT count(*) FROM metric_points")
        .fetch_one(db.pool())
        .await
        .unwrap();
    let expected = (RUNS as u64 * SERIES as u64 * (sustain + 10 * burst)) as i64;
    println!(
        "P31_INGEST_LOAD {}",
        json!({"runs": RUNS, "series_per_run": SERIES, "sustained": sustained, "burst": bursty,
               "stored_points": stored, "expected_points": expected})
    );
    assert_eq!(stored, expected, "every point is stored once");
    let rate = sustained["points_per_s"].as_f64().unwrap_or_default();
    assert!(
        rate >= 0.95 * target,
        "the sustained phase kept {rate:.0} points/s, under 95 % of {target}"
    );
}
