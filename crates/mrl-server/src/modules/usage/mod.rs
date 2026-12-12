//! GPU time from reservation history, with no prices or billing.
use crate::{db::Tx, modules::jobs::JobsError};
use mrl_domain::ids::{JobId, ProjectId, UserId};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

#[derive(Serialize, Deserialize, utoipa::ToSchema)]
pub(crate) struct TeamUsage {
    member: String,
    project: String,
    project_id: String,
    gpu_hours: f64,
}
#[derive(Serialize, Deserialize, utoipa::ToSchema)]
pub(crate) struct TeamWaiting {
    job: String,
    name: String,
    member: String,
    high: bool,
    reason: String,
    eta_seconds: Option<i64>,
}

pub(crate) async fn totals(tx: &mut Tx, org: Uuid) -> Result<Vec<TeamUsage>, JobsError> {
    let rows=sqlx::query_as::<_,(Uuid,Uuid,String,f64)>(
        "SELECT d.member,d.project_id,p.name,sum(greatest(0,extract(epoch FROM d.ended-d.created_at)))::float8/3600
         FROM team_device_time d JOIN projects p ON p.id=d.project_id AND p.org_id=d.org_id
         WHERE d.org_id=$1 GROUP BY d.member,d.project_id,p.name ORDER BY 4 DESC,1,2")
        .bind(org).fetch_all(&mut **tx).await?;
    Ok(rows
        .into_iter()
        .map(|(m, p, project, gpu_hours)| TeamUsage {
            member: UserId::from_uuid(m).to_string(),
            project,
            project_id: ProjectId::from_uuid(p).to_string(),
            gpu_hours,
        })
        .collect())
}

pub(crate) async fn queue(tx: &mut Tx, org: Uuid) -> Result<Vec<TeamWaiting>, JobsError> {
    let rows=sqlx::query_as::<_,(Uuid,String,Uuid,bool,Option<String>,Option<i64>)>(
        "WITH active AS (
            SELECT min(greatest(0,least(max_runtime_seconds,max_seconds)-seconds)) remaining
            FROM team_runtime WHERE org_id=$1 AND least(max_runtime_seconds,max_seconds) IS NOT NULL
        )
        , estimates AS (SELECT q.id,coalesce(r.name,j.kind) AS name,q.member,q.high,q.state_reason->>'message' AS reason,
          a.remaining + coalesce(sum(least(j.max_runtime_seconds,q.max_seconds)) OVER
            (ORDER BY q.high DESC,q.recent,q.priority DESC,q.queued_at,q.id ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING),0) AS eta,q.recent,q.priority,q.queued_at
        FROM team_queue q JOIN jobs j ON j.id=q.id LEFT JOIN runs r ON j.run_id=r.id CROSS JOIN active a
        WHERE q.org_id=$1) SELECT id,name,member,high,reason,CASE WHEN eta<=9007199254740991 THEN eta::bigint END FROM estimates ORDER BY high DESC,recent,priority DESC,queued_at,id LIMIT 500")
        .bind(org).fetch_all(&mut **tx).await?;
    Ok(rows
        .into_iter()
        .map(|(j, name, m, high, reason, eta_seconds)| TeamWaiting {
            job: JobId::from_uuid(j).to_string(),
            name,
            member: UserId::from_uuid(m).to_string(),
            high,
            reason: reason.unwrap_or_else(|| "Waiting for the next available machine.".into()),
            eta_seconds,
        })
        .collect())
}
