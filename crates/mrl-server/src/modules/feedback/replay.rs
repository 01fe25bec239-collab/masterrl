//! The task row serializes equal keys. A crash commits both the change and receipt, or neither.
use crate::db::Tx;
use crate::error::{ApiError, ErrorCode};
use crate::modules::artifacts::Idempotency;
use crate::modules::evals::EvalsError;
use axum::http::HeaderMap;
use serde::{de::DeserializeOwned, Serialize};
use sqlx::types::Json;
use uuid::Uuid;

pub(super) struct Request<'a> {
    task: Uuid,
    actor: &'a str,
    action: &'static str,
    target: Uuid,
    key: Option<Idempotency>,
}

impl<'a> Request<'a> {
    pub(super) fn new(
        task: Uuid,
        actor: &'a str,
        action: &'static str,
        target: Uuid,
        headers: &HeaderMap,
        input: &impl Serialize,
    ) -> Self {
        Self {
            task,
            actor,
            action,
            target,
            key: Idempotency::of(headers, input),
        }
    }

    pub(super) async fn earlier<T: DeserializeOwned + Send + Unpin + 'static>(
        &self,
        tx: &mut Tx,
    ) -> Result<Option<T>, EvalsError> {
        let Some(key) = &self.key else {
            return Ok(None);
        };
        if self.action == "create" {
            // No task row exists to lock yet. Serialize this actor's key in the project.
            sqlx::query("SELECT pg_advisory_xact_lock(hashtextextended($1, 0))")
                .bind(format!(
                    "feedback.create:{}:{}:{}",
                    self.target, self.actor, key.key
                ))
                .execute(&mut **tx)
                .await?;
        }
        let prior: Option<(String, Json<T>)> = sqlx::query_as(
            "SELECT request_hash, result FROM feedback_receipts
             WHERE (task_id=$1 OR action='create') AND actor=$2 AND action=$3
               AND target=$4 AND request_key=$5",
        )
        .bind(self.task)
        .bind(self.actor)
        .bind(self.action)
        .bind(self.target)
        .bind(&key.key)
        .fetch_optional(&mut **tx)
        .await?;
        match prior {
            Some((hash, _)) if hash != key.request_sha256 => Err(ApiError::new(
                ErrorCode::IdempotencyMismatch,
                "This key was already used for a different request. Use a new key.",
            )
            .into()),
            other => Ok(other.map(|(_, result)| result.0)),
        }
    }

    pub(super) async fn save<T: Serialize + Sync>(
        &self,
        tx: &mut Tx,
        result: &T,
    ) -> Result<(), EvalsError> {
        if let Some(key) = &self.key {
            sqlx::query(
                "INSERT INTO feedback_receipts(task_id, actor, action, target, request_key, request_hash, result)
                 VALUES ($1,$2,$3,$4,$5,$6,$7)",
            ).bind(self.task).bind(self.actor).bind(self.action).bind(self.target)
             .bind(&key.key).bind(&key.request_sha256).bind(Json(result))
             .execute(&mut **tx).await?;
        }
        Ok(())
    }
}
