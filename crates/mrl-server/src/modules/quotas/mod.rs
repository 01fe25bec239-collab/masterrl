//! Owner-set limits shared by submission and the scheduler.
use crate::{
    db::Tx,
    error::{ErrorCode, FieldError},
    modules::jobs::{JobsError, ResolveError, SubmissionResolver, SubmitScope},
};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// One member's limits across all projects in the team.
#[derive(Serialize, Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub struct TeamLimits {
    /// Maximum number of occupied devices.
    pub max_gpus: i32,
    /// Maximum number of jobs waiting.
    pub max_queued: i32,
    /// Maximum runtime in seconds.
    pub max_seconds: i64,
    /// Allowed machine IDs. Empty means all shared machines.
    pub machines: Vec<String>,
    /// Place ahead of normal priority members.
    pub high: bool,
}
impl TeamLimits {
    pub(crate) async fn store(
        &self,
        tx: &mut Tx,
        org: Uuid,
        user: Uuid,
        allowed: &[Uuid],
    ) -> Result<(), JobsError> {
        if !(0..=4096).contains(&self.max_gpus)
            || !(0..=10000).contains(&self.max_queued)
            || !(1..=31536000).contains(&self.max_seconds)
        {
            return Err(crate::error::ApiError::new(
                ErrorCode::FieldValue,
                "Choose 0–4096 GPUs, 0–10000 queued jobs and a runtime from 1 second to 365 days.",
            )
            .into());
        }
        sqlx::query("INSERT INTO team_limits(org_id,user_id,max_gpus,max_queued,max_seconds,machines,high) VALUES($1,$2,$3,$4,$5,$6,$7)")
            .bind(org).bind(user).bind(self.max_gpus).bind(self.max_queued).bind(self.max_seconds).bind(allowed).bind(self.high).execute(&mut **tx).await?;
        Ok(())
    }
}

/// Serialize run submissions for each member before creating the job.
pub struct QueueLimit;
#[async_trait::async_trait]
impl SubmissionResolver for QueueLimit {
    fn name(&self) -> &'static str {
        "team_queue"
    }
    async fn resolve(
        &self,
        _: &mut SubmitScope,
        _: &serde_json::Value,
        resolved: serde_json::Value,
    ) -> Result<serde_json::Value, ResolveError> {
        Ok(resolved)
    }
    async fn record(
        &self,
        tx: &mut Tx,
        run: Uuid,
        scope: &SubmitScope,
    ) -> Result<(), ResolveError> {
        let limit=sqlx::query_as::<_,(Uuid,i32)>("SELECT l.user_id,l.max_queued FROM team_limits l JOIN runs r ON r.org_id=l.org_id AND r.id=$1
            WHERE l.org_id=$2 AND l.user_id=team_author(r.created_by) FOR UPDATE OF l")
            .bind(run).bind(scope.org_id).fetch_optional(&mut **tx).await.map_err(crate::db::DbError::from).map_err(crate::seams::SeamError::from)?;
        if let Some((user, cap)) = limit {
            let queued:i64=sqlx::query_scalar("SELECT count(*) FROM jobs j JOIN team_jobs t ON t.job_id=j.id WHERE j.org_id=$1 AND t.member=$2 AND j.state='QUEUED' AND j.run_id IS DISTINCT FROM $3")
                .bind(scope.org_id).bind(user).bind(run).fetch_one(&mut **tx).await.map_err(crate::db::DbError::from).map_err(crate::seams::SeamError::from)?;
            if queued >= i64::from(cap) {
                return Err(ResolveError::Invalid(vec![FieldError::new(
                    "/resources",
                    ErrorCode::FieldValue,
                    "You have reached your team queue limit.",
                    "Wait for a job to start or ask the owner to raise your limit.",
                )]));
            }
        }
        Ok(())
    }
}
