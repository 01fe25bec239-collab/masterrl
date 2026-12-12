//! Admission and input staging for HTTP calls on a selected machine.

use super::api::Row;
use super::spec;
use crate::app::AppState;
use crate::config::Mode;
use crate::db::Db;
use crate::error::{ApiError, ErrorCode};
use crate::modules::builtin::BuiltinGrant;
use crate::modules::checkpoints::service::storage_org;
use crate::modules::evals::EvalsError;
use crate::modules::jobs::JobsError;
use crate::modules::machines;
use crate::seams::RequestContext;
use mrl_domain::ids::{ProjectId, SecretId};
use serde_json::{json, Value};
use uuid::Uuid;

const CREDENTIAL: &str = "PROVIDER_KEY";

pub(super) const GENERATE: &str = "GENERATE";

/// Resolves a visible machine in the provider's org. A job always uses this node.
pub(crate) async fn selected_node(
    state: &AppState,
    db: &Db,
    ctx: &RequestContext,
    org: Uuid,
    node: Option<&str>,
) -> Result<Uuid, EvalsError> {
    let node = node.ok_or_else(|| {
        ApiError::new(
            ErrorCode::FieldValue,
            "Choose the machine that will contact the provider.",
        )
    })?;
    let node = machines::node_id(node)?;
    let owner = machines::authorize_node(state, db, ctx, "compute.read", node).await?;
    if owner.unwrap_or_default() != org {
        return Err(JobsError::not_found("machine").into());
    }
    Ok(node)
}

/// The public provider settings and the credential grant for a built-in job.
pub(crate) async fn provider_inputs(
    db: &Db,
    row: &Row,
    mode: Mode,
) -> Result<(Value, Vec<BuiltinGrant>), EvalsError> {
    let provider = json!({
        "id": super::provider_id_text(row.id),
        "kind": row.kind,
        "revision": row.limits_revision,
        "shared_admission": true,
        "base_url": row.base_url,
        "model": row.model,
        "limits": row.limits.0,
        "credential_env": row.secret_id.map(|_| format!("MRL_CREDENTIAL_{CREDENTIAL}")),
        "allow_private": mode == Mode::Solo,
        "open_weight": row.open_weight,
    });
    let mut grants = Vec::new();
    if let Some(id) = row.secret_id {
        let owned = storage_org(row.org_id);
        let legacy = (mode == Mode::Solo).then_some(crate::modules::artifacts::LOCAL_ORG);
        let org: Option<String> = sqlx::query_scalar(
            "SELECT org_id FROM secrets_metadata
             WHERE id = $1 AND NOT deleting AND backend = 'secret_store'
               AND (org_id = $2 OR org_id = $3)
               AND (project_id IS NULL OR project_id = $4) AND $5 = ANY(allowed_uses)",
        )
        .bind(id)
        .bind(&owned)
        .bind(legacy)
        .bind(ProjectId::from_uuid(row.project_id).to_string())
        .bind(spec::KEY_USE)
        .fetch_optional(db.pool())
        .await?;
        let org = org.ok_or_else(|| JobsError::not_found("provider key"))?;
        grants.push(BuiltinGrant {
            secret: SecretId::from_uuid(id),
            storage_org: (org != owned).then_some(org),
            allowed_use: spec::KEY_USE.into(),
            name: CREDENTIAL.into(),
        });
    }
    Ok((provider, grants))
}
