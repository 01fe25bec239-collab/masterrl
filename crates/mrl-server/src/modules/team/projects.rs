//! Copy project and experiment metadata with a read-only lineage graph. No secrets or live jobs.
use super::api::{bad, begin, record, TeamReply};
use crate::{
    db::Db,
    modules::{
        auth::Caller,
        jobs::{scope, JobsError},
    },
    AppState,
};
use axum::{
    extract::{Path, State},
    Extension, Json,
};
use mrl_domain::ids::{ExperimentId, ProjectId, RunId};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use utoipa::ToSchema;
use uuid::Uuid;

#[derive(Serialize, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct TeamProject {
    source: String,
    name: String,
    experiments: Vec<TeamExperiment>,
    runs: Vec<TeamRun>,
}
#[derive(Serialize, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct TeamExperiment {
    id: String,
    name: String,
    description: Option<String>,
    tags: Vec<String>,
}
#[derive(Serialize, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct TeamRun {
    id: String,
    experiment: String,
    name: String,
    algorithm: String,
    parent: Option<String>,
    status: String,
}
pub(super) async fn export(db: &Db, source: &str) -> Result<TeamProject, JobsError> {
    let id = scope::parse_id::<ProjectId>(source, "project")?.as_uuid();
    let mut tx = db.begin().await?;
    sqlx::query("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
        .execute(&mut *tx)
        .await?;
    let (name,org):(String,Uuid)=sqlx::query_as("SELECT p.name,p.org_id FROM projects p JOIN organizations o ON p.org_id=o.id WHERE p.id=$1 AND p.deleted_at IS NULL AND o.kind='personal'")
        .bind(id).fetch_optional(&mut *tx).await?.ok_or_else(||JobsError::not_found("project"))?;
    let experiments=sqlx::query_as::<_,(Uuid,String,Option<String>,Vec<String>)>("SELECT id,name,description,tags FROM experiments WHERE org_id=$1 AND project_id=$2 ORDER BY id LIMIT 1001")
        .bind(org).bind(id).fetch_all(&mut *tx).await?.into_iter().map(|(e,name,description,tags)|TeamExperiment{id:ExperimentId::from_uuid(e).to_string(),name,description,tags}).collect();
    let runs=sqlx::query_as::<_,(Uuid,Uuid,String,String,Option<Uuid>,String)>("SELECT id,experiment_id,name,algorithm_id,parent_run_id,status_summary FROM runs WHERE org_id=$1 AND project_id=$2 ORDER BY id LIMIT 10001")
        .bind(org).bind(id).fetch_all(&mut *tx).await?.into_iter().map(|(r,e,name,algorithm,p,status)|TeamRun{id:RunId::from_uuid(r).to_string(),experiment:ExperimentId::from_uuid(e).to_string(),name,algorithm,parent:p.map(|p|RunId::from_uuid(p).to_string()),status}).collect();
    let mut project = TeamProject {
        source: source.to_owned(),
        name,
        experiments,
        runs,
    };
    project.check()?;
    Ok(project)
}
impl TeamProject {
    fn check(&mut self) -> Result<(), JobsError> {
        let invalid_id = |_| bad("Use valid experiment, run and parent IDs in the copied project.");
        // Normalize before duplicate, ancestry and replacement-map lookups.
        for e in &mut self.experiments {
            e.id =
                e.id.parse::<ExperimentId>()
                    .map_err(invalid_id)?
                    .to_string();
        }
        for r in &mut self.runs {
            r.id = r.id.parse::<RunId>().map_err(invalid_id)?.to_string();
            r.experiment = r
                .experiment
                .parse::<ExperimentId>()
                .map_err(invalid_id)?
                .to_string();
            if let Some(parent) = &mut r.parent {
                *parent = parent.parse::<RunId>().map_err(invalid_id)?.to_string();
            }
        }
        let v = serde_json::json!(self);
        scope::no_nul(&v)?;
        if !super::valid_name(&self.name)
            || self.experiments.len() > 1000
            || self.runs.len() > 10000
            || self
                .experiments
                .iter()
                .any(|e| e.name.trim().is_empty() || e.name.chars().count() > 200)
            || self
                .runs
                .iter()
                .any(|r| !self.experiments.iter().any(|e| e.id == r.experiment))
            || crate::modules::sync::find_secret(&v, "").is_some()
        {
            return Err(bad(
                "Check the project size, names, lineage and private values before copying.",
            ));
        }
        let mut ids = HashSet::new();
        let mut names = HashSet::new();
        for e in &self.experiments {
            if !ids.insert(&e.id) || !names.insert(&e.name) {
                return Err(bad("Each experiment needs its own ID and name."));
            }
        }
        let parents: HashMap<_, _> = self
            .runs
            .iter()
            .map(|r| (r.id.as_str(), r.parent.as_deref()))
            .collect();
        if parents.len() != self.runs.len() {
            return Err(bad("Each run needs its own ID."));
        }
        let mut checked = HashSet::new();
        for start in parents.keys() {
            let mut path = HashSet::new();
            let mut current = Some(*start);
            while let Some(id) = current {
                if checked.contains(id) {
                    break;
                }
                if !path.insert(id) {
                    return Err(bad(
                        "A run cannot be its own ancestor. Check parent run IDs.",
                    ));
                }
                current = *parents
                    .get(id)
                    .ok_or_else(|| bad("Include the parent of each imported run."))?;
            }
            checked.extend(path);
        }
        Ok(())
    }
}

#[utoipa::path(post,path="/team/{org}/import",operation_id="team_import",tag="team",params(("org"=String,Path,description="Team organization")),request_body=TeamProject,responses((status=200,body=TeamReply,description="Copied project and history")))]
pub(super) async fn import(
    State(state): State<AppState>,
    Extension(db): Extension<Db>,
    Caller(ctx): Caller,
    Path(id): Path<String>,
    Json(mut project): Json<TeamProject>,
) -> Result<Json<TeamReply>, JobsError> {
    let (org, _, mut tx) = begin(&db, &state, &ctx, &id, "tenancy.manage_org").await?;
    let o = org.as_uuid();
    project.check()?;
    let source = scope::parse_id::<ProjectId>(&project.source, "project")?.as_uuid();
    if !sqlx::query_scalar::<_, bool>(
        "SELECT EXISTS(SELECT FROM team_imports WHERE org_id=$1 AND source=$2)",
    )
    .bind(o)
    .bind(source)
    .fetch_one(&mut *tx)
    .await?
    {
        let target = ProjectId::new();
        let ws:Uuid=sqlx::query_scalar("SELECT id FROM workspaces WHERE org_id=$1 AND deleted_at IS NULL ORDER BY created_at,id LIMIT 1").bind(o).fetch_optional(&mut *tx).await?.ok_or_else(||JobsError::not_found("workspace"))?;
        sqlx::query(
            "INSERT INTO projects(id,org_id,workspace_id,slug,name) VALUES($1,$2,$3,$4,$5)",
        )
        .bind(target.as_uuid())
        .bind(o)
        .bind(ws)
        .bind(format!("solo-{source}"))
        .bind(&project.name)
        .execute(&mut *tx)
        .await?;
        let mut replacements = HashMap::new();
        project.source = target.to_string();
        for e in &mut project.experiments {
            let id = ExperimentId::new();
            replacements.insert(e.id.clone(), id);
            e.id = id.to_string();
            sqlx::query("INSERT INTO experiments(id,org_id,project_id,name,description,tags,created_by) VALUES($1,$2,$3,$4,$5,$6,$7)")
                .bind(id.as_uuid()).bind(o).bind(target.as_uuid()).bind(&e.name).bind(&e.description).bind(&e.tags).bind(&ctx.principal.id).execute(&mut *tx).await?;
        }
        for run in &mut project.runs {
            run.experiment = replacements[&run.experiment].to_string();
        }
        sqlx::query(
            "INSERT INTO team_imports(org_id,source,project_id,lineage) VALUES($1,$2,$3,$4)",
        )
        .bind(o)
        .bind(source)
        .bind(target.as_uuid())
        .bind(serde_json::json!(project))
        .execute(&mut *tx)
        .await?;
        record(
            &mut tx,
            &state,
            &ctx,
            org,
            "team.import",
            &target.to_string(),
        )
        .await?;
        tx.commit().await?;
    }
    Ok(Json(TeamReply::default()))
}
