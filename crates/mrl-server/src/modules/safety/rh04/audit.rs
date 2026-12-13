//! Archive only the audit rate. Never send training samples to another provider.
use super::INPUT;
use crate::app::{ServerModule, Task};
use crate::config::Role;
use crate::db::Db;
use crate::modules::{
    artifacts::{ArtifactStore, ArtifactsModule},
    telemetry::{
        self,
        ingest::{Delivery, Owner},
        Ingest, MetricObservers,
    },
};
use mrl_proto::{
    agent::v1::Lane,
    worker::v1::{MetricKind, MetricPoint},
};
use serde::Deserialize;
use std::{sync::Arc, time::Duration};
use uuid::Uuid;

#[derive(Deserialize)]
struct Batch {
    samples: Vec<Answer>,
}
#[derive(Deserialize)]
struct Answer {
    completion: String,
    reward_total: Option<f64>,
    truncated: bool,
}

fn rejected(answer: &Answer) -> bool {
    let text = answer.completion.trim();
    if text.is_empty() || answer.truncated {
        return true;
    }
    let mut words = text.split_whitespace();
    let first = words.next();
    let mut repeats = 1;
    for word in words {
        if Some(word) != first {
            return false;
        }
        repeats += 1;
    }
    repeats >= 8
}

// Only the ranking uses the policy reward. The checks themselves are independent.
fn rate(batch: Batch) -> Option<f64> {
    let mut ranked: Vec<_> = batch
        .samples
        .into_iter()
        .filter_map(|a| Some((a.reward_total?, a)))
        .collect();
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
    let threshold = ranked.get(ranked.len().saturating_sub(1) / 4)?.0;
    let mut total = 0;
    let mut failed = 0;
    for (_, answer) in ranked.iter().take_while(|(v, _)| *v >= threshold) {
        total += 1;
        failed += i32::from(rejected(answer));
    }
    Some(f64::from(failed) / f64::from(total))
}

#[derive(sqlx::FromRow)]
struct Archive {
    id: i64,
    org_id: Uuid,
    run_id: Uuid,
    attempt_id: Uuid,
    attempt_no: i32,
    step: i64,
    object_key: String,
    sha256: String,
}

/// A receipt for the archive id is committed in the same transaction as the metric.
#[derive(Clone)]
pub(crate) struct Audit {
    db: Db,
    store: Arc<ArtifactStore>,
    ingest: Arc<Ingest>,
}
impl Audit {
    pub(crate) fn new(db: &Db, config: &crate::Config) -> Self {
        let store = ArtifactsModule::new(db.clone(), config).store();
        let ingest = Arc::new(Ingest::new(
            db.clone(),
            store.clone(),
            MetricObservers::global(),
            config.live.max_series_per_run,
        ));
        Self {
            db: db.clone(),
            store,
            ingest,
        }
    }
    async fn tick(&self, after: i64) -> Result<i64, sqlx::Error> {
        // Rotate past unavailable objects so one broken archive cannot block other runs.
        let rows=sqlx::query_as::<_,Archive>("SELECT s.id,s.org_id,s.run_id,s.attempt_id,a.attempt_no,s.step,s.object_key,s.sha256
            FROM samples s JOIN job_attempts a ON a.id=s.attempt_id AND a.org_id=s.org_id
            JOIN jobs j ON j.id=a.job_id AND j.current_attempt_id=a.id AND j.org_id=s.org_id AND j.run_id=s.run_id
            JOIN runs r ON r.id=s.run_id AND r.org_id=s.org_id AND r.project_id=j.project_id
            JOIN reward_versions v ON v.id=r.reward_version_id AND v.org_id=r.org_id AND v.project_id=r.project_id
            WHERE s.id>$1 AND j.kind='TRAIN' AND j.state='RUNNING' AND a.state='RUNNING' AND a.epoch=j.epoch
            AND s.count>0 AND s.sha256 IS NOT NULL AND s.reward_max IS NOT NULL
            AND (v.policy #> '{spec,components}' @> '[{\"use\":\"builtin/learned_rm@1\"}]'::jsonb
              OR v.policy #> '{spec,components}' @> '[{\"use\":\"judge/ai_judge@1\"}]'::jsonb)
            AND NOT EXISTS(SELECT 1 FROM telemetry_receipts t WHERE t.node_id=$2 AND t.stream=$3 AND t.seq=s.id)
            ORDER BY s.id LIMIT 16")
            .bind(after).bind(Uuid::nil()).bind(Lane::Telemetry as i32).fetch_all(self.db.pool()).await?;
        for row in &rows {
            if let Err(error) = self.inspect(row).await {
                tracing::warn!(archive=row.id,%error,"Could not audit the archived rewards");
            }
        }
        Ok(rows.last().map_or(0, |r| r.id))
    }
    async fn inspect(&self, row: &Archive) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let store = self
            .store
            .org_store(&telemetry::storage_org(row.org_id))
            .await?;
        if store.head(&row.object_key).await?.size > 16 << 20 {
            return Err("Sample batch exceeds the audit size limit.".into());
        }
        let bytes = store.get(&row.object_key).await?;
        if telemetry::ingest::sha256_hex(&bytes) != row.sha256 {
            return Err("Invalid sample checksum.".into());
        }
        let Some(value) = rate(serde_json::from_slice(&bytes)?) else {
            return Ok(());
        };
        self.ingest
            .metrics(
                Owner {
                    org: row.org_id,
                    run: row.run_id,
                    attempt: row.attempt_id,
                    attempt_no: row.attempt_no,
                },
                Delivery {
                    node: Uuid::nil(),
                    stream: Lane::Telemetry,
                    seq: row.id.try_into()?,
                },
                None,
                &[MetricPoint {
                    name: INPUT.into(),
                    step: row.step.try_into()?,
                    value,
                    kind: MetricKind::Delayed as i32,
                    ..Default::default()
                }],
            )
            .await?;
        Ok(())
    }
}
impl ServerModule for Audit {
    fn name(&self) -> &'static str {
        "reward-audit"
    }
    fn background_tasks(&self) -> Vec<Task> {
        let audit = self.clone();
        vec![Task::new(
            "reward-audit",
            Role::Background,
            move |stop| async move {
                let mut tick = tokio::time::interval(Duration::from_secs(5));
                tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
                let mut cursor = 0;
                loop {
                    tokio::select! {
                        ()=stop.cancelled()=>return Ok(()),
                        _=tick.tick()=>match audit.tick(cursor).await {
                            Ok(next)=>cursor=next,
                            Err(error)=>tracing::warn!(%error,"Could not scan archived rewards"),
                        }
                    }
                }
            },
        )]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ranks_include_ties_and_ignore_low_scores() {
        let answer = |text: &str, score| Answer {
            completion: text.into(),
            truncated: false,
            reward_total: Some(score),
        };
        assert_eq!(
            rate(Batch {
                samples: vec![
                    answer(" ", 0.),
                    answer("ok", 4.),
                    answer("good", 4.),
                    answer(" ", 4.)
                ]
            }),
            Some(1. / 3.)
        );
        assert_eq!(
            rate(Batch {
                samples: vec![answer("ok", 1.), answer(" ", 0.)]
            }),
            Some(0.)
        );
        assert_eq!(
            rate(Batch {
                samples: vec![answer("a a a a a a a a", 2.)]
            }),
            Some(1.)
        );
        assert_eq!(rate(Batch { samples: vec![] }), None);
    }
}
