//! Paired evaluator comparisons. Positive margins prefer answer A, negative prefer B.
mod managed;
pub use managed::{check_publish, record_preview, record_use, Managed};
pub(crate) use managed::{managed, managed_component, reward_role, ManagedLaunch};

use crate::app::{AppState, ServerModule};
use crate::db::Db;
use crate::modules::jobs::{scope, JobsError, Projects};
use crate::modules::{evals::stats, rewards};
use crate::seams::RequestContext;
use axum::{
    extract::{Path, State},
    routing::post,
    Extension, Json, Router,
};
use mrl_domain::ids::ProjectId;
use serde::{Deserialize, Serialize};
use utoipa::{OpenApi, ToSchema};

#[derive(Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
struct RlhfPair {
    /// Stable pair identity. Each pair has equal weight.
    id: String,
    /// Signed A versus B margins. Zero is a tie.
    human: f64,
    rm: f64,
    judge: f64,
    verifier: f64,
}

#[derive(Serialize, ToSchema)]
struct RlhfAgreement {
    left: String,
    right: String,
    n: usize,
    agreement: f64,
    lo: f64,
    hi: f64,
    spearman: Option<f64>,
    scatter: Vec<[f64; 2]>,
}

fn comparisons(rows: &[RlhfPair]) -> Result<Vec<RlhfAgreement>, JobsError> {
    let mut ids = std::collections::HashSet::new();
    let columns = rows
        .iter()
        .map(|r| [r.human, r.rm, r.judge, r.verifier])
        .collect::<Vec<_>>();
    if !(2..=2000).contains(&rows.len())
        || rows
            .iter()
            .any(|r| r.id.trim().is_empty() || r.id.len() > 128 || !ids.insert(r.id.trim()))
        || columns
            .iter()
            .flatten()
            .any(|x| !x.is_finite() || x.abs() > 1e9)
    {
        return Err(JobsError::domain(
            crate::modules::jobs::codes::FIELD_VALUE,
            axum::http::StatusCode::UNPROCESSABLE_ENTITY,
            "Provide 2 to 2000 unique pairs with finite score differences up to one billion.",
        ));
    }
    let names = ["human", "rm", "judge", "verifier"];
    let mut output = vec![];
    for (i, &left) in names.iter().enumerate() {
        for (j, &right) in names.iter().enumerate().skip(i + 1) {
            let pairs: Vec<_> = columns.iter().map(|row| (row[i], row[j])).collect();
            let votes = pairs
                .iter()
                .map(|(x, y)| f64::from(x.partial_cmp(&0.) == y.partial_cmp(&0.)))
                .collect::<Vec<_>>();
            let ci = stats::bootstrap(&votes, 1000, stats::seed_of("rlhf-agreement/v1"))
                .ok_or_else(|| JobsError::illegal("There are no paired scores."))?;
            output.push(RlhfAgreement {
                left: left.into(),
                right: right.into(),
                n: rows.len(),
                agreement: ci.mean,
                lo: ci.lo,
                hi: ci.hi,
                spearman: rewards::stats::spearman(&pairs),
                scatter: pairs.into_iter().take(500).map(|(x, y)| [x, y]).collect(),
            });
        }
    }
    Ok(output)
}

#[utoipa::path(post,path="/projects/{prj}/reward-agreement",operation_id="compare_rlhf_evaluators",tag="rewards",
    params(("prj"=String,Path,description="Project id")),request_body=Vec<RlhfPair>,
    responses((status=200,body=Vec<RlhfAgreement>),(status=422,description="Invalid pairs")))]
async fn compare(
    State(state): State<AppState>,
    Extension(db): Extension<Db>,
    ctx: RequestContext,
    Path(prj): Path<String>,
    Json(rows): Json<Vec<RlhfPair>>,
) -> Result<Json<Vec<RlhfAgreement>>, JobsError> {
    let project: ProjectId = scope::parse_id(&prj, "project")?;
    let org = Projects::registered(&db).org_for(&ctx, project).await?;
    scope::authorize(
        &state,
        &ctx,
        "rewards.read",
        &scope::resource("reward", None, org, project.as_uuid()),
    )
    .await?;
    tokio::task::spawn_blocking(move || comparisons(&rows).map(Json))
        .await
        .map_err(|_| JobsError::illegal("Could not compare the scores."))?
}

#[derive(OpenApi)]
#[openapi(paths(compare), components(schemas(RlhfPair, RlhfAgreement)))]
struct Doc;

/// Authenticated stateless comparison of supplied pairwise scores.
pub struct Comparison(pub Db);
impl ServerModule for Comparison {
    fn name(&self) -> &'static str {
        "reward-comparison"
    }
    fn routes(&self) -> Router<AppState> {
        Router::new()
            .route("/projects/{prj}/reward-agreement", post(compare))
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
    use serde_json::json;
    #[test]
    fn ties_count_once_and_bootstrap_uses_pairs() {
        let mut rows: Vec<_> = [-1., 0., 1.]
            .into_iter()
            .enumerate()
            .map(|(i, x)| RlhfPair {
                id: i.to_string(),
                human: x,
                rm: x,
                judge: -x,
                verifier: 1.,
            })
            .collect();
        let results = comparisons(&rows).unwrap();
        assert_eq!(results.len(), 6);
        assert_eq!((results[0].lo, results[0].hi), (1., 1.));
        assert!((results[0].spearman.unwrap() - 1.).abs() < 1e-12);
        assert_eq!(results[1].agreement, 1. / 3.);
        assert!((results[1].spearman.unwrap() + 1.).abs() < 1e-12);
        assert!(results[1].lo < results[1].agreement && results[1].hi > results[1].agreement);
        assert!(results[2].spearman.is_none());
        rows[1].id = "0".into();
        assert!(comparisons(&rows).is_err());
    }
    #[test]
    fn only_valid_managed_configs_without_code() {
        let judge = "judge/ai_judge@1";
        let mut rubric = json!({"provider_id":"prv_00000000000000000000000000","criteria":[{"description":"Helpful","weight":1}]});
        assert!(managed_component(judge, &rubric, false).unwrap().is_ok());
        assert!(managed_component(judge, &rubric, true).unwrap().is_err());
        rubric["criteria"][0]["weight"] = json!(0);
        assert!(managed_component(judge, &rubric, false).unwrap().is_err());
        let mut model = json!({"model_version_id":"mv_00000000000000000000000000","manifest_sha256":"a".repeat(64)});
        assert!(managed_component("builtin/learned_rm@1", &model, false)
            .unwrap()
            .is_ok());
        model["clip"] = json!(0);
        assert!(managed_component("builtin/learned_rm@1", &model, false)
            .unwrap()
            .is_err());
    }
}
