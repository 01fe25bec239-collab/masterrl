//! Owner-set limits shared by submission and the scheduler.
use crate::{
    db::Tx,
    error::ErrorCode,
    modules::jobs::{JobRow, JobsError},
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

/// The job transition holds this lock until the new queue entry commits.
pub(crate) async fn entering_queue(tx: &mut Tx, job: &JobRow) -> Result<(), JobsError> {
    // Edits replace limits rows. Take the same stable lock as the editor, then
    // read limits in a fresh statement so a waiting submit sees the new cap.
    if sqlx::query("SELECT org_id FROM team_settings WHERE org_id=$1 FOR UPDATE")
        .bind(job.org_id)
        .fetch_optional(&mut **tx)
        .await?
        .is_none()
    {
        return Ok(());
    }
    let Some((member, cap)) = sqlx::query_as::<_, (Uuid, i32)>(
        "SELECT l.user_id,l.max_queued FROM team_jobs t JOIN team_limits l ON l.user_id=t.member
         WHERE t.job_id=$1 AND l.org_id=$2",
    )
    .bind(job.id)
    .bind(job.org_id)
    .fetch_optional(&mut **tx)
    .await?
    else {
        return Ok(());
    };
    let n:i64=sqlx::query_scalar("SELECT count(*) FROM jobs j JOIN team_jobs t ON t.job_id=j.id WHERE j.org_id=$1 AND t.member=$2 AND j.state='QUEUED'")
        .bind(job.org_id).bind(member).fetch_one(&mut **tx).await?;
    if n >= i64::from(cap) {
        let code = mrl_domain::errors::ErrorCode::new(mrl_domain::errors::ErrorFamily::Quota, 430)
            .ok_or_else(|| JobsError::illegal("Check your team queue limit."))?;
        return Err(JobsError::domain(code,axum::http::StatusCode::CONFLICT,"You have reached your team queue limit. Wait for a job to start or ask the owner to raise the limit."));
    }
    Ok(())
}
