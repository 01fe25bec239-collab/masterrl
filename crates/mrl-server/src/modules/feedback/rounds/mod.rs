//! Snapshot a paused run into a P39 task. Exports and child runs stay immutable.
use crate::app::{AppState, ServerModule};
use crate::db::Db;
use crate::modules::artifacts::{ArtifactsModule, LOCAL_ORG};
use crate::modules::feedback::spec::{self, ItemInput, TaskInput};
use crate::modules::jobs::{scope, JobsError, Projects};
use crate::modules::lineage::{LineageWriter, NodeRef, Relation};
use crate::modules::telemetry::{
    self,
    samples::{self, SampleView},
    Ingest, MetricObservers, Telemetry,
};
use crate::seams::RequestContext;
use axum::{
    extract::{Path, Query, State},
    routing::get,
    Extension, Json, Router,
};
use mrl_domain::ids::{CheckpointId, DatasetVersionId, FeedbackTaskId, ProjectId, RunId};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::sync::Arc;
use utoipa::{OpenApi, ToSchema};
use uuid::Uuid;

#[derive(Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
struct RlhfSampleRequest {
    run_id: String,
    checkpoint_id: String,
    guidelines: String,
}

#[derive(Serialize, ToSchema)]
struct RlhfRound {
    run_id: String,
    checkpoint_id: String,
    task_id: String,
    pairs: i32,
    dataset_version_id: Option<String>,
    training_run_id: Option<String>,
}

fn round_config(mode: crate::config::Mode) -> spec::TaskConfig {
    spec::TaskConfig {
        no_self_review: mode != crate::config::Mode::Solo,
        ..Default::default()
    }
}

fn group(samples: Vec<SampleView>, run: &str, creator: &str) -> Vec<ItemInput> {
    let mut first = std::collections::HashMap::new();
    let mut pairs = vec![];
    for s in samples {
        if s.group_id.is_empty() || s.completion.trim().is_empty() {
            continue;
        }
        let key = (
            s.batch_id,
            s.attempt_id,
            s.step,
            s.policy_version,
            s.group_id,
            s.prompt.clone(),
        );
        let slot = first
            .entry(key)
            .or_insert_with(|| Some((s.sample_id.clone(), s.completion.clone())));
        let Some((id, answer)) = slot else { continue };
        if *id != s.sample_id && *answer != s.completion {
            pairs.push(ItemInput{prompt:s.prompt,response_a:std::mem::take(answer),response_b:Some(s.completion),
                origin:Some(json!({"generated_by":run,"made_by":creator,"batch":s.batch_id,"sample_a":id,"sample_b":s.sample_id})),gold:None});
            *slot = None;
            if pairs.len() == 100 {
                break;
            }
        }
    }
    pairs
}

async fn owner(
    db: &Db,
    state: &AppState,
    ctx: &RequestContext,
    prj: &str,
) -> Result<(Uuid, Uuid), JobsError> {
    let project: ProjectId = scope::parse_id(prj, "project")?;
    let org = Projects::registered(db).org_for(ctx, project).await?;
    scope::authorize(
        state,
        ctx,
        "feedback.manage",
        &scope::resource("feedback_task", None, org, project.as_uuid()),
    )
    .await?;
    Ok((org, project.as_uuid()))
}

#[utoipa::path(get,path="/projects/{prj}/feedback/rounds",operation_id="list_rlhf_rounds",tag="feedback",
params(("prj"=String,Path,description="Project id")),responses((status=200,body=Vec<RlhfRound>)))]
async fn list(
    State(state): State<AppState>,
    Extension(t): Extension<Arc<Telemetry>>,
    ctx: RequestContext,
    Path(prj): Path<String>,
) -> Result<Json<Vec<RlhfRound>>, JobsError> {
    let (org, project) = owner(&t.db, &state, &ctx, &prj).await?;
    scope::authorize(
        &state,
        &ctx,
        "runs.read",
        &scope::resource("run", None, org, project),
    )
    .await?;
    let rows=sqlx::query_as::<_,(Uuid,Uuid,Uuid,i32,Option<Uuid>,Option<Uuid>)>(
        "SELECT r.source_run_id,r.checkpoint_id,r.task_id,r.pair_count,e.dataset_version_id,child.id
         FROM feedback_rounds r JOIN feedback_tasks t ON t.id=r.task_id
         JOIN runs src ON src.id=r.source_run_id AND src.org_id=t.org_id AND src.project_id=t.project_id
         LEFT JOIN feedback_exports e ON e.task_id=t.id AND e.org_id=t.org_id
         LEFT JOIN LATERAL (SELECT a.id FROM runs a JOIN run_configs c ON c.run_id=a.id
            WHERE a.org_id=t.org_id AND a.project_id=t.project_id AND a.kind='TRAIN'
              AND a.algorithm_id IN ('dpo','reward_model') AND c.dataset_version_ids[1]=e.dataset_version_id) child ON true
         WHERE t.org_id=$1 AND t.project_id=$2 ORDER BY r.created_at DESC,e.id DESC,child.id DESC LIMIT 100")
        .bind(org).bind(project).fetch_all(t.db.pool()).await?;
    Ok(Json(
        rows.into_iter()
            .map(|(run, ck, task, pairs, ds, child)| RlhfRound {
                run_id: RunId::from_uuid(run).to_string(),
                checkpoint_id: CheckpointId::from_uuid(ck).to_string(),
                task_id: FeedbackTaskId::from_uuid(task).to_string(),
                pairs,
                dataset_version_id: ds.map(|id| DatasetVersionId::from_uuid(id).to_string()),
                training_run_id: child.map(|id| RunId::from_uuid(id).to_string()),
            })
            .collect(),
    ))
}

#[utoipa::path(post,path="/projects/{prj}/feedback/rounds",operation_id="sample_rlhf_round",tag="feedback",
params(("prj"=String,Path,description="Project id")),request_body=RlhfSampleRequest,
responses((status=200,body=RlhfRound),(status=409,description="Pause with a committed checkpoint and paired answers first.")))]
async fn sample(
    State(state): State<AppState>,
    Extension(t): Extension<Arc<Telemetry>>,
    ctx: RequestContext,
    Path(prj): Path<String>,
    Json(input): Json<RlhfSampleRequest>,
) -> Result<Json<RlhfRound>, JobsError> {
    let (org, project) = owner(&t.db, &state, &ctx, &prj).await?;
    let source =
        telemetry::read_run(&state, &t.db, &ctx, &input.run_id, "metrics_logs.read").await?;
    if (org, project) != (source.org_id, source.project_id) {
        return Err(JobsError::not_found("run"));
    }
    let ck: CheckpointId = scope::parse_id(&input.checkpoint_id, "checkpoint")?;
    let result = |task, pairs| {
        Json(RlhfRound {
            run_id: input.run_id.clone(),
            checkpoint_id: input.checkpoint_id.clone(),
            task_id: FeedbackTaskId::from_uuid(task).to_string(),
            pairs,
            dataset_version_id: None,
            training_run_id: None,
        })
    };
    let existing = |row: (Uuid, i32, String)| {
        if row.2 != input.guidelines {
            return Err(JobsError::changed("round guidelines"));
        }
        Ok(result(row.0, row.1))
    };
    const SAVED: &str = "SELECT r.task_id,r.pair_count,g.body FROM feedback_rounds r
        JOIN annotation_guidelines g ON g.task_id=r.task_id AND g.version=1
        JOIN feedback_tasks t ON t.id=r.task_id
        WHERE r.checkpoint_id=$1 AND r.source_run_id=$2 AND t.org_id=$3 AND t.project_id=$4";
    let saved = || {
        sqlx::query_as::<_, (Uuid, i32, String)>(SAVED)
            .bind(ck.as_uuid())
            .bind(source.id)
            .bind(org)
            .bind(project)
    };
    if let Some(row) = saved().fetch_optional(t.db.pool()).await? {
        return existing(row);
    }
    if source.state != "PAUSED" || source.latest_committed_checkpoint_id != Some(ck.as_uuid()) {
        return Err(JobsError::illegal(
            "Pause training and select the latest committed checkpoint.",
        ));
    }
    let (attempt, step): (Uuid, i64) = sqlx::query_as(
        "SELECT attempt_id,global_step FROM checkpoints
        WHERE id=$1 AND org_id=$2 AND run_id=$3 AND state='COMMITTED'",
    )
    .bind(ck.as_uuid())
    .bind(org)
    .bind(source.id)
    .fetch_optional(t.db.pool())
    .await?
    .ok_or_else(|| JobsError::not_found("checkpoint"))?;
    let last: Option<i64> = sqlx::query_scalar(
        "SELECT max(step) FROM samples
        WHERE run_id=$1 AND org_id=$2 AND step <= $3 AND attempt_id=$4",
    )
    .bind(source.id)
    .bind(org)
    .bind(step)
    .bind(attempt)
    .fetch_one(t.db.pool())
    .await?;
    let last = last.ok_or_else(|| JobsError::illegal("This run has no saved answers."))?;
    let attempt_id = mrl_domain::ids::AttemptId::from_uuid(attempt).to_string();
    let mut cursor = None;
    let mut selected = Vec::new();
    loop {
        let Json(page) = samples::list(
            State(state.clone()),
            Extension(t.clone()),
            ctx.clone(),
            Path(input.run_id.clone()),
            Query(samples::SampleParams {
                step: Some(last.to_string()),
                limit: Some("500".into()),
                cursor,
                ..Default::default()
            }),
        )
        .await?;
        selected.extend(
            page.items
                .into_iter()
                .filter(|s| s.attempt_id == attempt_id)
                .take(500 - selected.len()),
        );
        cursor = page.next_cursor;
        if selected.len() == 500 || cursor.is_none() {
            break;
        }
    }
    let items = group(selected, &input.run_id, &source.created_by);
    if items.is_empty() {
        return Err(JobsError::illegal(
            "Save two distinct answers for each prompt before sampling.",
        ));
    }
    // The object read may take seconds. Recheck under lock only after it finishes.
    let mut tx = t.db.begin().await?;
    let paused: bool = sqlx::query_scalar(
        "SELECT r.status_summary='PAUSED'
        AND r.latest_committed_checkpoint_id=c.id AND c.state='COMMITTED'
        FROM runs r JOIN checkpoints c ON c.run_id=r.id AND c.org_id=r.org_id
        WHERE r.id=$1 AND r.org_id=$2 AND r.project_id=$3 AND c.id=$4 FOR UPDATE OF r",
    )
    .bind(source.id)
    .bind(org)
    .bind(project)
    .bind(ck.as_uuid())
    .fetch_one(&mut *tx)
    .await?;
    if let Some(row) = saved().fetch_optional(&mut *tx).await? {
        return existing(row);
    }
    if !paused {
        return Err(JobsError::changed("source run"));
    }
    // P35 checks inherited restrictions too. Do not copy text to an unrestricted task.
    let allowed: bool = sqlx::query_scalar("SELECT rollout_archive_allowed($1,$2)")
        .bind(org)
        .bind(source.id)
        .fetch_one(&mut *tx)
        .await?;
    if !allowed {
        return Err(JobsError::illegal(
            "Use a run whose training data allows sharing answers with reviewers.",
        ));
    }
    let task = state.seams.ids.new_uuid();
    let request = TaskInput {
        name: format!("round-{task}"),
        kind: "pairwise".into(),
        items,
        guidelines: input.guidelines,
        config: Some(round_config(state.config.server.mode)),
        ..Default::default()
    };
    let config = spec::check_task(&request).map_err(|_| {
        JobsError::illegal("Check the guidelines and sampled text before creating the round.")
    })?;
    let count = request.items.len() as i32;
    let actor = &ctx.principal.id;
    sqlx::query("INSERT INTO feedback_tasks(id,org_id,project_id,name,kind,config,created_by,next_seq) VALUES($1,$2,$3,$4,'pairwise',$5,$6,$7)")
        .bind(task).bind(org).bind(project).bind(request.name).bind(json!(config)).bind(actor).bind(count+1).execute(&mut *tx).await?;
    sqlx::query("INSERT INTO annotation_guidelines(task_id,version,org_id,body,created_by) VALUES($1,1,$2,$3,$4)")
        .bind(task).bind(org).bind(request.guidelines).bind(actor).execute(&mut *tx).await?;
    for (index, item) in request.items.into_iter().enumerate() {
        sqlx::query("INSERT INTO feedback_items(id,org_id,task_id,seq,prompt,response_a,response_b,swapped,origin) VALUES($1,$2,$3,$4,$5,$6,$7,$8,$9)")
            .bind(state.seams.ids.new_uuid()).bind(org).bind(task).bind(index as i32+1).bind(item.prompt).bind(item.response_a).bind(item.response_b)
            .bind(Uuid::new_v4().as_bytes()[0]&1==1).bind(item.origin).execute(&mut *tx).await?;
    }
    sqlx::query("INSERT INTO feedback_rounds(checkpoint_id,source_run_id,task_id,pair_count) VALUES($1,$2,$3,$4)")
        .bind(ck.as_uuid()).bind(source.id).bind(task).bind(count).execute(&mut *tx).await?;
    LineageWriter::link(
        &mut tx,
        scope::org_text(org).as_deref().unwrap_or(LOCAL_ORG),
        NodeRef::new("run", source.id),
        Relation::Produced,
        NodeRef::new("ckpt", ck.as_uuid()),
    )
    .await?;
    LineageWriter::link(
        &mut tx,
        scope::org_text(org).as_deref().unwrap_or(LOCAL_ORG),
        NodeRef::new("fbt", task),
        Relation::GeneratedBy,
        NodeRef::new("ckpt", ck.as_uuid()),
    )
    .await?;
    scope::audit(
        &mut tx,
        &state,
        &ctx,
        (org, project),
        "feedback.round.create",
        FeedbackTaskId::from_uuid(task).to_string(),
    )
    .await?;
    tx.commit().await?;
    Ok(result(task, count))
}

#[derive(OpenApi)]
#[openapi(paths(list, sample), components(schemas(RlhfRound, RlhfSampleRequest)))]
struct Doc;

/// Project feedback rounds over the existing P22 sample reader.
pub struct Rounds(Arc<Telemetry>);
impl Rounds {
    /// Use the configured object store without registering another ingest sink.
    pub fn new(db: Db, config: &crate::Config) -> Self {
        let store = ArtifactsModule::new(db.clone(), config).store();
        let ingest = Arc::new(Ingest::new(
            db.clone(),
            store.clone(),
            MetricObservers::new(),
            config.live.max_series_per_run,
        ));
        Self(Arc::new(Telemetry {
            db,
            store,
            ingest,
            config: config.live.clone(),
        }))
    }
}
impl ServerModule for Rounds {
    fn name(&self) -> &'static str {
        "feedback-rounds"
    }
    fn routes(&self) -> Router<AppState> {
        Router::new()
            .route("/projects/{prj}/feedback/rounds", get(list).post(sample))
            .route_layer(axum::middleware::from_fn(
                crate::modules::jobs::error::render,
            ))
            .layer(Extension(self.0.clone()))
    }
    fn openapi(&self) -> utoipa::openapi::OpenApi {
        Doc::openapi()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Mode;
    #[test]
    fn generated_answers_allow_self_review_only_in_solo() {
        assert!(!round_config(Mode::Solo).no_self_review);
        assert!(round_config(Mode::Team).no_self_review);
    }
    #[test]
    fn never_splice_two_different_batches() {
        let sample = |batch_id, answer: &str| SampleView {
            batch_id,
            step: 1,
            attempt_id: "a".into(),
            sample_id: answer.into(),
            group_id: "g".into(),
            prompt: "question".into(),
            completion: answer.into(),
            reward_total: Some(1.),
            reward_components: Default::default(),
            truncated: false,
            completion_tokens: 1,
            policy_version: 1,
        };
        assert!(group(vec![sample(1, "a"), sample(2, "b")], "r", "u").is_empty());
        let paired = group(
            vec![sample(1, "a"), sample(2, "b"), sample(2, "c")],
            "r",
            "u",
        );
        assert_eq!(paired[0].origin.as_ref().unwrap()["sample_a"], "b");
    }
}
