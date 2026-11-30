//! One mirror pass: find READY evaluations of the target's org not sent yet (or due for a
//! retry), send each, record the outcome.

use super::guard::{self, GuardError};
use super::{Kind, Target, MAX_ATTEMPTS, SECRET_USE};
use crate::config::Mode;
use crate::db::Db;
use crate::modules::evals::{ids, store as evals};
use crate::modules::secrets::SecretResolver;
use crate::seams::SecretStore;
use mrl_domain::ids::{CheckpointId, EvaluationId, ModelVersionId, OrgId, SecretId};
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use uuid::Uuid;

/// Most evaluations one pass sends per target.
pub const BATCH: i64 = 20;

/// Why a pass or a delivery failed.
#[derive(Debug, thiserror::Error)]
pub enum DeliverError {
    /// The database failed (the pass stops; nothing is recorded).
    #[error("database: {0}")]
    Db(#[from] sqlx::Error),
    /// The target can't be called safely.
    #[error(transparent)]
    Guard(#[from] GuardError),
    /// The token can't be read.
    #[error("the token secret can't be read: {0}")]
    Secret(String),
    /// The target answered with an error or couldn't be reached.
    #[error("{0}")]
    Remote(String),
}

/// What is sent for one evaluation (both kinds of target get the same facts).
pub fn payload(
    e: &evals::EvaluationRow,
    suite: &str,
    seq: i32,
    results: &[evals::ResultRow],
) -> Value {
    let metrics: Vec<Value> = results
        .iter()
        .map(|r| {
            json!({"key": format!("{}.{}", r.task, r.metric), "value": r.value,
                   "ci_lo": r.ci_lo, "ci_hi": r.ci_hi, "n": r.n, "primary": r.is_primary})
        })
        .collect();
    let finished = e.finished_at.unwrap_or(e.created_at);
    json!({
        "evaluation_id": EvaluationId::from_uuid(e.id).to_string(),
        "suite": suite,
        "suite_version": seq,
        "suite_version_id": ids::text(ids::SUITE_VERSION, e.suite_version_id),
        "subject_kind": e.subject_kind,
        "model_version_id": ModelVersionId::from_uuid(e.model_version_id).to_string(),
        "checkpoint_id": e.checkpoint_id.map(|c| CheckpointId::from_uuid(c).to_string()),
        "metrics": metrics,
        "finished_ms": finished.unix_timestamp() * 1000 + i64::from(finished.millisecond()),
    })
}

fn remote(what: &str, e: impl std::fmt::Display) -> DeliverError {
    DeliverError::Remote(format!("{what}: {e}"))
}

async fn json_of(what: &str, r: reqwest::Response) -> Result<Value, DeliverError> {
    let status = r.status();
    let body: Value = r.json().await.unwrap_or(Value::Null);
    if status.is_success() {
        Ok(body)
    } else {
        let msg = body["message"]
            .as_str()
            .or_else(|| body["errors"][0]["message"].as_str())
            .unwrap_or("no details");
        Err(DeliverError::Remote(format!(
            "{what} answered {status}: {}",
            msg.chars().take(300).collect::<String>()
        )))
    }
}

/// Sends evaluations to targets.
pub struct Sender {
    db: Db,
    secrets: SecretResolver,
    store: Option<Arc<dyn SecretStore>>,
}

impl Sender {
    /// A sender over `db` for a server in `mode`.
    pub fn new(db: Db, mode: Mode, store: Option<Arc<dyn SecretStore>>) -> Self {
        Self {
            secrets: SecretResolver::new(db.clone(), mode),
            db,
            store,
        }
    }

    /// Sends what's due for `t`; returns how many were sent.
    pub async fn pass(&self, t: &Target) -> Result<usize, DeliverError> {
        let org = t
            .org_id
            .parse::<OrgId>()
            .map_err(|_| DeliverError::Remote("the target's org_id can't be read".into()))?;
        let due: Vec<Uuid> = sqlx::query_scalar(
            "SELECT e.id FROM evaluations e
               LEFT JOIN mirror_deliveries d ON d.target = $1 AND d.evaluation_id = e.id
              WHERE e.org_id = $2 AND e.state = 'READY'
                AND (d.evaluation_id IS NULL
                     OR (d.state = 'FAILED' AND d.attempts < $3 AND d.next_at <= now()))
              ORDER BY e.finished_at, e.id LIMIT $4",
        )
        .bind(&t.name)
        .bind(org.as_uuid())
        .bind(MAX_ATTEMPTS)
        .bind(BATCH)
        .fetch_all(self.db.pool())
        .await?;
        let mut sent = 0;
        for id in due {
            let outcome = self.one(t, org, id).await;
            if let Err(DeliverError::Db(e)) = outcome {
                return Err(DeliverError::Db(e));
            }
            sent += usize::from(outcome.is_ok());
            self.record(t, org, id, outcome).await?;
        }
        Ok(sent)
    }

    async fn record(
        &self,
        t: &Target,
        org: OrgId,
        id: Uuid,
        outcome: Result<String, DeliverError>,
    ) -> Result<(), DeliverError> {
        match outcome {
            Ok(remote_ref) => {
                sqlx::query(
                    "INSERT INTO mirror_deliveries (target, evaluation_id, org_id, state, remote_ref)
                     VALUES ($1, $2, $3, 'SENT', $4)
                     ON CONFLICT (target, evaluation_id) DO UPDATE SET state = 'SENT',
                       attempts = mirror_deliveries.attempts + 1, last_error = NULL,
                       remote_ref = $4, next_at = NULL, updated_at = now()",
                )
                .bind(&t.name)
                .bind(id)
                .bind(org.as_uuid())
                .bind(remote_ref)
                .execute(self.db.pool())
                .await?;
            }
            Err(e) => {
                let why: String = e.to_string().chars().take(1000).collect();
                tracing::warn!(target = %t.name, evaluation = %EvaluationId::from_uuid(id), error = %why, "mirror delivery failed");
                // Backoff: 1, 2, 4 … minutes, at most a day.
                sqlx::query(
                    "INSERT INTO mirror_deliveries (target, evaluation_id, org_id, state, last_error, next_at)
                     VALUES ($1, $2, $3, 'FAILED', $4, now() + interval '1 minute')
                     ON CONFLICT (target, evaluation_id) DO UPDATE SET state = 'FAILED',
                       attempts = mirror_deliveries.attempts + 1, last_error = $4, updated_at = now(),
                       next_at = now() + least(interval '1 day',
                         interval '1 minute' * power(2, mirror_deliveries.attempts))",
                )
                .bind(&t.name)
                .bind(id)
                .bind(org.as_uuid())
                .bind(why)
                .execute(self.db.pool())
                .await?;
            }
        }
        Ok(())
    }

    async fn token(&self, t: &Target, org: OrgId) -> Result<Option<String>, DeliverError> {
        let Some(secret) = &t.secret_id else {
            return Ok(None);
        };
        let id: SecretId = secret
            .parse()
            .map_err(|_| DeliverError::Secret("the secret id can't be read".into()))?;
        let value = self
            .secrets
            .resolve(self.store.as_ref(), &org.to_string(), id, SECRET_USE)
            .await
            .map_err(|e| DeliverError::Secret(e.to_string()))?;
        Ok(Some(value.expose().to_owned()))
    }

    async fn one(&self, t: &Target, org: OrgId, id: Uuid) -> Result<String, DeliverError> {
        let e = evals::evaluation(&self.db, id)
            .await?
            .ok_or_else(|| DeliverError::Remote("the evaluation is gone".into()))?;
        let version = evals::version(&self.db, e.suite_version_id).await?;
        let (suite, seq) = match &version {
            Some(v) => (
                evals::suite(&self.db, v.suite_id)
                    .await?
                    .map_or_else(|| "suite".to_owned(), |s| s.name),
                v.seq,
            ),
            None => ("suite".to_owned(), 0),
        };
        let results = evals::results(&self.db, id).await?;
        let doc = payload(&e, &suite, seq, &results);
        let token = self.token(t, org).await?;
        let client = guard::client(&t.url, t.allow_private_network).await?;
        let base = t.url.trim_end_matches('/');
        match t.kind {
            Kind::Mlflow => mlflow(&client, base, token.as_deref(), t, &doc).await,
            Kind::Wandb => wandb(&client, base, token.as_deref(), t, &doc).await,
        }
    }
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX))
}

fn auth(req: reqwest::RequestBuilder, token: Option<&str>) -> reqwest::RequestBuilder {
    match token {
        Some(t) => req.bearer_auth(t),
        None => req,
    }
}

/// MLflow REST 2.0: the experiment `{project}/{suite}`, one run per evaluation (found again
/// by its `masterrl.evaluation_id` tag), every metric with its interval, then FINISHED.
async fn mlflow(
    c: &reqwest::Client,
    base: &str,
    token: Option<&str>,
    t: &Target,
    doc: &Value,
) -> Result<String, DeliverError> {
    let api = format!("{base}/api/2.0/mlflow");
    let name = format!(
        "{}/{}",
        t.project.as_deref().unwrap_or("masterrl"),
        doc["suite"].as_str().unwrap_or("suite")
    );
    let found = auth(c.get(format!("{api}/experiments/get-by-name")), token)
        .query(&[("experiment_name", &name)])
        .send()
        .await
        .map_err(|e| remote("MLflow", e))?;
    let experiment = if found.status() == reqwest::StatusCode::NOT_FOUND {
        let made = json_of(
            "MLflow experiments/create",
            auth(c.post(format!("{api}/experiments/create")), token)
                .json(&json!({"name": name}))
                .send()
                .await
                .map_err(|e| remote("MLflow", e))?,
        )
        .await?;
        made["experiment_id"]
            .as_str()
            .unwrap_or_default()
            .to_owned()
    } else {
        let got = json_of("MLflow experiments/get-by-name", found).await?;
        got["experiment"]["experiment_id"]
            .as_str()
            .unwrap_or_default()
            .to_owned()
    };
    if experiment.is_empty() {
        return Err(DeliverError::Remote("MLflow gave no experiment id".into()));
    }
    let evr = doc["evaluation_id"].as_str().unwrap_or_default();
    let search = json_of(
        "MLflow runs/search",
        auth(c.post(format!("{api}/runs/search")), token)
            .json(&json!({"experiment_ids": [experiment],
                          "filter": format!("tags.`masterrl.evaluation_id` = '{evr}'"),
                          "max_results": 1}))
            .send()
            .await
            .map_err(|e| remote("MLflow", e))?,
    )
    .await?;
    let run = match search["runs"][0]["info"]["run_id"].as_str() {
        Some(r) => r.to_owned(),
        None => {
            let tags: Vec<Value> = [
                ("masterrl.evaluation_id", doc["evaluation_id"].clone()),
                ("masterrl.suite_version_id", doc["suite_version_id"].clone()),
                ("masterrl.model_version_id", doc["model_version_id"].clone()),
                ("masterrl.checkpoint_id", doc["checkpoint_id"].clone()),
            ]
            .into_iter()
            .filter_map(|(k, v)| v.as_str().map(|v| json!({"key": k, "value": v})))
            .collect();
            let made = json_of(
                "MLflow runs/create",
                auth(c.post(format!("{api}/runs/create")), token)
                    .json(&json!({"experiment_id": experiment, "run_name": evr,
                                  "start_time": now_ms(), "tags": tags}))
                    .send()
                    .await
                    .map_err(|e| remote("MLflow", e))?,
            )
            .await?;
            made["run"]["info"]["run_id"]
                .as_str()
                .ok_or_else(|| DeliverError::Remote("MLflow gave no run id".into()))?
                .to_owned()
        }
    };
    let ts = doc["finished_ms"]
        .as_i64()
        .ok_or_else(|| DeliverError::Remote("The evaluation has no valid finish time.".into()))?;
    let mut metrics = Vec::new();
    for m in doc["metrics"].as_array().into_iter().flatten() {
        let key = m["key"].as_str().unwrap_or_default();
        for (suffix, field) in [("", "value"), (".ci_lo", "ci_lo"), (".ci_hi", "ci_hi")] {
            metrics.push(json!({"key": format!("{key}{suffix}"), "value": m[field],
                                "timestamp": ts, "step": 0}));
        }
    }
    let params = json!([
        {"key": "suite", "value": doc["suite"]},
        {"key": "suite_version", "value": doc["suite_version"].to_string()},
        {"key": "subject_kind", "value": doc["subject_kind"]},
    ]);
    for chunk in metrics.chunks(900) {
        json_of(
            "MLflow runs/log-batch",
            auth(c.post(format!("{api}/runs/log-batch")), token)
                .json(&json!({"run_id": run, "metrics": chunk}))
                .send()
                .await
                .map_err(|e| remote("MLflow", e))?,
        )
        .await?;
    }
    // Params can be logged once only; a repeat after a crash may find them there already.
    let logged = auth(c.post(format!("{api}/runs/log-batch")), token)
        .json(&json!({"run_id": run, "params": params}))
        .send()
        .await
        .map_err(|e| remote("MLflow", e))?;
    if !logged.status().is_success() && logged.status() != reqwest::StatusCode::BAD_REQUEST {
        json_of("MLflow runs/log-batch (params)", logged).await?;
    }
    json_of(
        "MLflow runs/update",
        auth(c.post(format!("{api}/runs/update")), token)
            .json(&json!({"run_id": run, "status": "FINISHED", "end_time": ts}))
            .send()
            .await
            .map_err(|e| remote("MLflow", e))?,
    )
    .await?;
    Ok(run)
}

const UPSERT: &str = "mutation UpsertBucket($name: String!, $project: String!, $entity: String!, \
                      $config: JSONString, $summaryMetrics: JSONString) { upsertBucket(input: \
                      {name: $name, modelName: $project, entityName: $entity, config: $config, \
                      summaryMetrics: $summaryMetrics}) { bucket { id name } } }";

/// Weights & Biases: one run per evaluation, upserted by name (the evaluation id), with the
/// results as its summary and the suite and subject as its config.
async fn wandb(
    c: &reqwest::Client,
    base: &str,
    token: Option<&str>,
    t: &Target,
    doc: &Value,
) -> Result<String, DeliverError> {
    let token = token.ok_or_else(|| {
        DeliverError::Secret("Weights & Biases needs an API key in secret_id".into())
    })?;
    let name = doc["evaluation_id"]
        .as_str()
        .unwrap_or_default()
        .to_lowercase();
    let mut summary = serde_json::Map::new();
    for m in doc["metrics"].as_array().into_iter().flatten() {
        let key = m["key"].as_str().unwrap_or_default();
        summary.insert(key.to_owned(), m["value"].clone());
        summary.insert(format!("{key}.ci_lo"), m["ci_lo"].clone());
        summary.insert(format!("{key}.ci_hi"), m["ci_hi"].clone());
    }
    let config = json!({
        "suite": {"value": doc["suite"]},
        "suite_version_id": {"value": doc["suite_version_id"]},
        "model_version_id": {"value": doc["model_version_id"]},
        "checkpoint_id": {"value": doc["checkpoint_id"]},
        "subject_kind": {"value": doc["subject_kind"]},
    });
    let body = json!({"query": UPSERT, "variables": {
        "name": name,
        "project": t.project,
        "entity": t.entity,
        "config": config.to_string(),
        "summaryMetrics": Value::Object(summary).to_string(),
    }});
    let got = json_of(
        "Weights & Biases",
        c.post(format!("{base}/graphql"))
            .basic_auth("api", Some(token))
            .json(&body)
            .send()
            .await
            .map_err(|e| remote("Weights & Biases", e))?,
    )
    .await?;
    if let Some(err) = got["errors"][0]["message"].as_str() {
        return Err(DeliverError::Remote(format!(
            "Weights & Biases refused the run: {}",
            err.chars().take(300).collect::<String>()
        )));
    }
    let confirmed = got["data"]["upsertBucket"]["bucket"]["name"].as_str();
    if confirmed != Some(name.as_str()) {
        return Err(DeliverError::Remote(
            "Weights & Biases did not confirm the run.".into(),
        ));
    }
    Ok(name)
}
