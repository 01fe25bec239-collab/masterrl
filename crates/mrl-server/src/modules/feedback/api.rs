//! Feedback routes under `/api/v1`. Another org's tasks and items, and ids that don't exist,
//! answer 404. People who only annotate see the tasks, guidelines and the items assigned to
//! them, nothing else.
//!
//! | Route | Action |
//! |---|---|
//! | `GET /projects/{prj}/feedback/tasks`, `GET /feedback/tasks/{ft}` | `feedback.read_assigned` |
//! | `POST /projects/{prj}/feedback/tasks` | `feedback.manage` |
//! | `PUT /feedback/tasks/{ft}/members/{user}` | `tenancy.manage_projects` |
//! | `POST /feedback/tasks/{ft}/items`, `…/guidelines`, `:close` | `feedback.manage` |
//! | `POST /feedback/tasks/{ft}/next-item`, `POST /feedback/items/{fi}/records` | `feedback.annotate` |
//! | `GET /feedback/items/{fi}` | `feedback.read_assigned` (own assignment) or `feedback.read` |
//! | `GET /feedback/items/{fi}/records`, `GET /feedback/tasks/{ft}/agreement`, `…/labelings`, `…/exports` | `feedback.read` |
//! | `POST /feedback/items/{fi}:resolve` | `feedback.manage` |
//! | `POST /feedback/tasks/{ft}:export` | `feedback.manage` and `datasets.import` on the dataset; an override needs `tenancy.manage_projects` |
//! | `POST /feedback/tasks/{ft}:label` | `feedback.manage`, the provider's `ai_labels` notice |

use super::assign::{self, Assigned, NewRecord};
use super::export::{self, Dropped, ExportInput};
use super::quality::{self, Report};
use super::replay::Request;
use super::spec::{self, ItemInput, TaskConfig, TaskInput};
use super::{item_id_text, label, parse_item_id, Feedback};
use crate::app::AppState;
use crate::config::Mode;
use crate::db::Tx;
use crate::error::{ApiError, ErrorCode, FieldError};
use crate::http::idempotency::REPLAYED;
use crate::modules::artifacts::{self, Idempotency};
use crate::modules::builtin::{self, BuiltinJob};

use crate::modules::evals::EvalsError;
use crate::modules::jobs::{scope, JobsError, Projects};
use crate::modules::lineage::{LineageWriter, NodeRef, Relation};
use crate::modules::providers::api::{self as providers, read_body};
use crate::modules::providers::codes;
use crate::seams::{RequestContext, Resource};
use axum::body::Bytes;
use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post, put};
use axum::{Extension, Json, Router};
use mrl_domain::ids::{DatasetVersionId, FeedbackRecordId, FeedbackTaskId, ProjectId, UserId};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use time::OffsetDateTime;
use utoipa::{OpenApi, ToSchema};
use uuid::Uuid;

const READ_ASSIGNED: &str = "feedback.read_assigned";
const READ: &str = "feedback.read";
const MANAGE: &str = "feedback.manage";
const ANNOTATE: &str = "feedback.annotate";
const MAINTAINER: &str = "tenancy.manage_projects";

#[derive(Clone)]
struct Ctx {
    svc: Feedback,
    projects: Projects,
}

/// A stored task.
#[derive(Debug, Clone, sqlx::FromRow)]
pub struct TaskRow {
    /// Id.
    pub id: Uuid,
    /// Org.
    pub org_id: Uuid,
    /// Project.
    pub project_id: Uuid,
    /// Name.
    pub name: String,
    /// Kind.
    pub kind: String,
    /// Settings.
    pub config: sqlx::types::Json<TaskConfig>,
    /// `OPEN` or `CLOSED`.
    pub state: String,
    /// Current guideline version.
    pub guideline_version: i32,
    /// Who made it.
    pub created_by: String,
    /// When.
    pub created_at: OffsetDateTime,
    /// When it closed.
    pub closed_at: Option<OffsetDateTime>,
}

const TASK_COLS: &str = "id, org_id, project_id, name, kind, config, state, guideline_version, \
                         created_by, created_at, closed_at";

/// A task as the API shows it.
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
#[schema(as = FeedbackTask)]
pub struct TaskView {
    /// `fbt_…`.
    pub id: String,
    /// `prj_…`.
    pub project_id: String,
    /// Name.
    pub name: String,
    /// `thumbs`, `rating`, `pairwise` or `correction`.
    pub kind: String,
    /// `OPEN` or `CLOSED`.
    pub state: String,
    /// Settings.
    pub config: TaskConfig,
    /// The guidelines' current version.
    pub guideline_version: i32,
    /// The guidelines (Markdown).
    pub guidelines: String,
    /// Items in the task.
    pub items: i64,
    /// Returned to the submitter on creation for generated tasks.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub generation_job_id: Option<String>,
    /// Items with at least `overlap` people's labels.
    pub complete: i64,
    /// Items you labelled.
    pub labelled_by_you: i64,
    /// Who made it.
    pub created_by: String,
    /// When.
    #[serde(with = "time::serde::rfc3339")]
    #[schema(value_type = String, format = DateTime)]
    pub created_at: OffsetDateTime,
}

/// `GET /projects/{prj}/feedback/tasks`.
#[derive(Debug, Clone, Serialize, ToSchema)]
#[schema(as = FeedbackTaskList)]
pub struct TaskList {
    /// Newest first (at most 200).
    pub items: Vec<TaskView>,
}

/// `POST /feedback/tasks/{ft}/items`.
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = FeedbackItemsInput)]
pub struct ItemsInput {
    /// Up to 2000 items.
    pub items: Vec<ItemInput>,
}

/// `POST /feedback/tasks/{ft}/items` answer.
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
#[schema(as = FeedbackItemsAdded)]
pub struct ItemsAdded {
    /// The new items' ids, in order.
    pub ids: Vec<String>,
}

/// `POST /feedback/tasks/{ft}/guidelines`.
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = FeedbackGuidelinesInput)]
pub struct GuidelinesInput {
    /// The new text (Markdown, up to 64 KiB). Records keep the version their person saw.
    pub body: String,
}

/// An item as a person labelling it sees it. Pairwise answers are "left" and "right"; which
/// one came from where stays on the server.
#[derive(Debug, Clone, Serialize, ToSchema)]
#[schema(as = FeedbackItem)]
pub struct ItemView {
    /// `fbi_…`.
    pub id: String,
    /// `fbt_…`.
    pub task_id: String,
    /// The task's kind.
    pub kind: String,
    /// Its number in the task.
    pub seq: i32,
    /// The request.
    pub prompt: String,
    /// The answer (thumbs, rating, correction).
    pub response: Option<String>,
    /// Pairwise: the left answer.
    pub left: Option<String>,
    /// Pairwise: the right answer.
    pub right: Option<String>,
    /// Rating scale.
    pub scale_min: i64,
    /// Rating scale.
    pub scale_max: i64,
    /// The guideline version shown.
    pub guideline_version: i32,
    /// The guidelines for this assignment.
    pub guidelines: String,
    /// Send this lease with each label or skip. It changes on reassignment.
    pub lease_id: Option<String>,
    /// Your assignment ends (then the item goes back to the queue).
    #[serde(with = "time::serde::rfc3339::option")]
    #[schema(value_type = Option<String>, format = DateTime)]
    pub expires_at: Option<OffsetDateTime>,
}

/// `POST /feedback/items/{fi}/records`.
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = FeedbackRecordInput)]
pub struct RecordInput {
    /// The lease from next-item, including on retries and edits.
    // Missing only for replay of a receipt committed before leases were exposed.
    // Keep that request's serialized bytes identical for both idempotency hashes.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    #[schema(required)]
    pub lease_id: String,
    /// The label: `{"thumb": "up"}`, `{"rating": 4}`, `{"choice": "left" | "right" | "tie"}`
    /// or `{"text": "…"}`. Leave it out to skip.
    #[serde(default)]
    #[schema(value_type = Option<BTreeMap<String, Value>>)]
    pub value: Option<Value>,
    /// Why you skip (up to 200 characters).
    #[serde(default)]
    pub skip_reason: Option<String>,
    /// Milliseconds you spent.
    #[serde(default)]
    pub time_ms: Option<i32>,
    /// Your earlier record of this item that this one replaces, `fbr_…`.
    #[serde(default)]
    pub supersedes_id: Option<String>,
    /// A key you choose; sending the same request again with it answers the same record.
    #[serde(default)]
    pub client_key: Option<String>,
}

/// A record as its maker sees it.
#[derive(Debug, Clone, Serialize, ToSchema)]
#[schema(as = FeedbackRecordReceipt)]
pub struct Receipt {
    /// `fbr_…`.
    pub id: String,
    /// `fbi_…`.
    pub item_id: String,
    /// Skipped instead of labelled.
    pub skipped: bool,
    /// The record it replaces.
    pub supersedes_id: Option<String>,
    /// When.
    #[serde(with = "time::serde::rfc3339")]
    #[schema(value_type = String, format = DateTime)]
    pub created_at: OffsetDateTime,
}

/// One record as people who read feedback see it.
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
#[schema(as = FeedbackRecord)]
pub struct RecordView {
    /// `fbr_…`.
    pub id: String,
    /// The person's id for project maintainers; otherwise a pseudonym (`ann_…`). AI labels
    /// show `ai:prv_…`.
    pub annotator: String,
    /// `human` or `ai_judge`.
    pub annotator_kind: String,
    /// `human_pref` or `ai_pref`.
    pub source: String,
    /// The label in stored terms (`a` is the item's first answer).
    #[schema(value_type = Option<BTreeMap<String, Value>>)]
    pub value: Option<Value>,
    /// Why it was skipped or dropped.
    pub skip_reason: Option<String>,
    /// The record it replaces.
    pub supersedes_id: Option<String>,
    /// Guideline version seen.
    pub guideline_version: i32,
    /// Milliseconds spent.
    pub time_ms: Option<i32>,
    /// When.
    #[serde(with = "time::serde::rfc3339")]
    #[schema(value_type = String, format = DateTime)]
    pub created_at: OffsetDateTime,
}

/// `GET /feedback/items/{fi}/records`.
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
#[schema(as = FeedbackRecordList)]
pub struct RecordList {
    /// Oldest first.
    pub items: Vec<RecordView>,
    /// The latest decision, when there is one.
    #[schema(value_type = Option<BTreeMap<String, Value>>)]
    pub resolution: Option<Value>,
}

/// `POST /feedback/items/{fi}:resolve`.
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = FeedbackResolveInput)]
pub struct ResolveInput {
    /// The label that counts. Pairwise choices can use the displayed left/right or the stored a/b.
    #[serde(default)]
    #[schema(value_type = Option<BTreeMap<String, Value>>)]
    pub value: Option<Value>,
    /// Leave the item out of exports instead.
    #[serde(default)]
    pub discard: bool,
}

/// `POST /feedback/tasks/{ft}:export` answer.
#[derive(Debug, Clone, Deserialize, Serialize, ToSchema)]
#[schema(as = FeedbackExport)]
pub struct ExportView {
    /// The new dataset version, `dsv_…` (P27 checks it, then it becomes READY).
    pub dataset_version_id: String,
    /// The dataset schema.
    pub schema_id: String,
    /// Rows written.
    pub rows: u64,
    /// Items left out, by reason.
    pub dropped: Dropped,
    /// Krippendorff's alpha at export time.
    pub agreement: Option<f64>,
    /// The gate was overridden.
    pub overridden: bool,
}

/// `GET /feedback/tasks/{ft}/exports`.
#[derive(Debug, Clone, Serialize, ToSchema)]
#[schema(as = FeedbackExportList)]
pub struct ExportList {
    /// Newest first: `{dataset_version_id, filters, provenance, created_by, created_at}`.
    #[schema(value_type = Vec<BTreeMap<String, Value>>)]
    pub items: Vec<Value>,
}

/// `POST /feedback/tasks/{ft}:label`.
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = FeedbackLabelInput)]
pub struct LabelInput {
    /// The provider, `prv_…` (same project).
    pub provider_id: String,
    /// The selected machine for HTTP providers. Omit for a Solo custom command.
    pub node_id: Option<String>,
}

/// An AI labelling run.
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
#[schema(as = FeedbackLabeling)]
pub struct LabelingView {
    /// Id.
    pub id: String,
    /// `prv_…`.
    pub provider_id: String,
    /// The built-in job, `job_…` (none when the core runs a custom command).
    pub job_id: Option<String>,
    /// `RUNNING`, `DONE` or `FAILED`.
    pub state: String,
    /// `{labelled, inconsistent, invalid_output, call_failed}`.
    #[schema(value_type = BTreeMap<String, Value>)]
    pub counts: Value,
    /// Why it failed.
    #[schema(value_type = Option<BTreeMap<String, Value>>)]
    pub reason: Option<Value>,
    /// Pairs to label.
    pub items: u64,
    /// When.
    #[serde(with = "time::serde::rfc3339")]
    #[schema(value_type = String, format = DateTime)]
    pub created_at: OffsetDateTime,
}

/// `GET /feedback/tasks/{ft}/labelings`.
#[derive(Debug, Clone, Serialize, ToSchema)]
#[schema(as = FeedbackLabelingList)]
pub struct LabelingList {
    /// Newest first (at most 50).
    pub items: Vec<LabelingView>,
}

#[derive(OpenApi)]
#[openapi(
    paths(set_member, list_tasks, create_task, get_task, add_items, new_guidelines, next_item, get_item,
          submit_record, list_records, resolve_item, close_task, agreement, export_task,
          list_exports, label_task, list_labelings),
    components(schemas(MemberInput, TaskView, TaskList, TaskInput, super::generate::GenerationInput,
                       TaskConfig, ItemInput, ItemsInput,
                       ItemsAdded, GuidelinesInput, ItemView, RecordInput, Receipt, RecordView,
                       RecordList, ResolveInput, ExportInput, ExportView, ExportList, Dropped,
                       LabelInput, LabelingView, LabelingList, Report, quality::Annotator,
                       quality::AiCounts)),
    tags((name = "feedback", description = "Feedback tasks, labels, quality and exports."))
)]
struct Doc;

/// The module's OpenAPI document.
pub fn openapi() -> utoipa::openapi::OpenApi {
    Doc::openapi()
}

/// The routes.
pub fn routes(svc: Feedback) -> Router<AppState> {
    let projects = Projects::registered(&svc.db);
    Router::new()
        .route(
            "/projects/{prj}/feedback/tasks",
            get(list_tasks).post(create_task),
        )
        .route("/feedback/tasks/{ft}", get(get_task).post(task_action))
        .route("/feedback/tasks/{ft}/members/{user}", put(set_member))
        .route("/feedback/tasks/{ft}/items", post(add_items))
        .route("/feedback/tasks/{ft}/guidelines", post(new_guidelines))
        .route("/feedback/tasks/{ft}/next-item", post(next_item))
        .route("/feedback/tasks/{ft}/agreement", get(agreement))
        .route("/feedback/tasks/{ft}/exports", get(list_exports))
        .route("/feedback/tasks/{ft}/labelings", get(list_labelings))
        .route("/feedback/items/{fi}", get(get_item).post(item_action))
        .route(
            "/feedback/items/{fi}/records",
            get(list_records).post(submit_record),
        )
        .layer(axum::middleware::from_fn(crate::modules::evals::render))
        .layer(axum::middleware::from_fn(
            crate::modules::jobs::error::render,
        ))
        .layer(Extension(Ctx { svc, projects }))
}

fn invalid(errors: Vec<FieldError>) -> EvalsError {
    EvalsError::fields(errors)
}

pub(super) fn field(path: &str, message: &str, hint: &str) -> EvalsError {
    invalid(vec![FieldError {
        path: path.into(),
        code: codes::FEEDBACK_INVALID.to_string(),
        message: message.into(),
        hint: hint.into(),
    }])
}

fn hidden_as(kind: &'static str) -> impl Fn(JobsError) -> JobsError {
    move |e| match e {
        JobsError::Api(a) if a.code == ErrorCode::NotFound => JobsError::not_found(kind),
        other => other,
    }
}

fn task_resource(t: &TaskRow) -> Resource {
    scope::resource(
        "feedback_task",
        Some(FeedbackTaskId::from_uuid(t.id).to_string()),
        t.org_id,
        t.project_id,
    )
}

pub(super) async fn fetch_task(
    db: &crate::db::Db,
    id: Uuid,
) -> Result<Option<TaskRow>, sqlx::Error> {
    sqlx::query_as(sqlx::AssertSqlSafe(format!(
        "SELECT {TASK_COLS} FROM feedback_tasks WHERE id = $1"
    )))
    .bind(id)
    .fetch_optional(db.pool())
    .await
}

/// Lineage requires full feedback access, never assignment-only access.
pub struct LineageLookup(pub crate::db::Db);

#[async_trait::async_trait]
impl artifacts::NodeLookup for LineageLookup {
    async fn find(
        &self,
        org: &str,
        id: Uuid,
    ) -> Result<Option<(&'static str, Resource)>, artifacts::Error> {
        Ok(fetch_task(&self.0, id)
            .await?
            .filter(|t| crate::modules::checkpoints::service::storage_org(t.org_id) == org)
            .map(|t| (READ, task_resource(&t))))
    }
}

/// Project permission is necessary even for an explicitly enrolled person.
async fn queue_access(
    state: &AppState,
    ctx: &RequestContext,
    c: &Ctx,
    t: &TaskRow,
    kind: &'static str,
) -> Result<bool, EvalsError> {
    let grant: Option<bool> = sqlx::query_scalar(
        "SELECT pii_allowed FROM feedback_members WHERE task_id = $1 AND principal = $2",
    )
    .bind(t.id)
    .bind(&ctx.principal.id)
    .fetch_optional(c.svc.db.pool())
    .await?;
    if grant.is_none() && !scope::allowed(state, ctx, READ, &task_resource(t)).await? {
        return Err(JobsError::not_found(kind).into());
    }
    Ok(grant.unwrap_or(false))
}

/// Only the server's export row and parent links identify a source queue. Never trust
/// caller-supplied provenance or public lineage edges to grant or remove clearance.
pub(crate) async fn authorize_preview(
    state: &AppState,
    db: &crate::db::Db,
    ctx: &RequestContext,
    version: &crate::modules::datasets::store::VersionRow,
) -> Result<(), JobsError> {
    let tasks: Vec<(Uuid, bool)> = sqlx::query_as(
        "WITH RECURSIVE ancestors AS (
            SELECT id, parent_version_id, inherited_restricted_pii FROM dataset_versions WHERE id=$1
            UNION
            SELECT v.id, v.parent_version_id, v.inherited_restricted_pii FROM dataset_versions v
            JOIN ancestors a ON v.id=a.parent_version_id
         )
         SELECT e.task_id, coalesce(m.pii_allowed, false) AND t.org_id=$2 AND t.project_id=$3
           FROM ancestors a JOIN feedback_exports e ON e.dataset_version_id=a.id
           JOIN feedback_tasks t ON t.id=e.task_id
           LEFT JOIN feedback_members m ON m.task_id=t.id AND m.principal=$4
          WHERE a.inherited_restricted_pii",
    )
    .bind(version.id)
    .bind(version.org_id)
    .bind(version.project_id)
    .bind(&ctx.principal.id)
    .fetch_all(db.pool())
    .await?;
    for (id, cleared) in tasks {
        let task = scope::resource(
            "feedback_task",
            Some(FeedbackTaskId::from_uuid(id).to_string()),
            version.org_id,
            version.project_id,
        );
        if !cleared || !scope::allowed(state, ctx, READ_ASSIGNED, &task).await? {
            return Err(JobsError::not_found("dataset version"));
        }
    }
    Ok(())
}

/// A maintainer grants queue access and, separately, clearance for restricted prompts.
#[derive(Debug, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = FeedbackMemberInput)]
pub struct MemberInput {
    /// False removes this grant and cancels any open assignment.
    member: bool,
    /// May see prompts marked `restricted-pii`. Defaults to false.
    #[serde(default)]
    pii_allowed: bool,
}

#[utoipa::path(put, path = "/feedback/tasks/{ft}/members/{user}", tag = "feedback", operation_id = "set_feedback_member",
    params(("ft" = String, Path, description = "Task id."), ("user" = String, Path, description = "User id, or local-owner in Solo.")),
    request_body = MemberInput,
    responses((status = 204, description = "Queue grant updated."),
              (status = 404, description = "No such task.", body = crate::error::Problem)))]
async fn set_member(
    State(state): State<AppState>,
    Extension(c): Extension<Ctx>,
    ctx: RequestContext,
    Path((ft, user)): Path<(String, String)>,
    raw: Bytes,
) -> Result<StatusCode, EvalsError> {
    let t = load_task(&state, &ctx, &c, &ft, MAINTAINER).await?;
    let input: MemberInput = read_body(&raw)?;
    let who = if user == "local-owner" && c.svc.mode == Mode::Solo {
        user
    } else {
        user.parse::<UserId>()
            .map_err(|_| field("/user", "Give a user id.", "Use a usr_… id."))?
            .to_string()
    };
    let mut tx = c.svc.db.begin().await?;
    sqlx::query("SELECT id FROM feedback_tasks WHERE id = $1 FOR UPDATE")
        .bind(t.id)
        .fetch_one(&mut *tx)
        .await?;
    if input.member {
        sqlx::query("INSERT INTO feedback_members (task_id, principal, pii_allowed) VALUES ($1,$2,$3)
                     ON CONFLICT (task_id, principal) DO UPDATE SET pii_allowed = EXCLUDED.pii_allowed")
            .bind(t.id).bind(&who).bind(input.pii_allowed).execute(&mut *tx).await?;
    } else {
        sqlx::query("DELETE FROM feedback_members WHERE task_id=$1 AND principal=$2")
            .bind(t.id)
            .bind(&who)
            .execute(&mut *tx)
            .await?;
    }
    sqlx::query(
        "UPDATE feedback_assignments a SET expires_at = clock_timestamp()
                 FROM feedback_items i WHERE i.id=a.item_id AND a.task_id=$1 AND a.annotator=$2
                   AND a.done_at IS NULL AND (NOT $3 OR (i.restricted_pii AND NOT $4))",
    )
    .bind(t.id)
    .bind(&who)
    .bind(input.member)
    .bind(input.pii_allowed)
    .execute(&mut *tx)
    .await?;
    let action = match (input.member, input.pii_allowed) {
        (false, _) => "feedback.member.remove",
        (true, false) => "feedback.member.assign",
        (true, true) => "feedback.member.clear_pii",
    };
    audit(&mut tx, &state, &ctx, &t, action, format!("{ft}/{who}")).await?;
    tx.commit().await.map_err(crate::db::DbError::from)?;
    Ok(StatusCode::NO_CONTENT)
}

async fn load_task(
    state: &AppState,
    ctx: &RequestContext,
    c: &Ctx,
    ft: &str,
    action: &str,
) -> Result<TaskRow, EvalsError> {
    let id: FeedbackTaskId = scope::parse_id(ft, "feedback task")?;
    let t = fetch_task(&c.svc.db, id.as_uuid())
        .await?
        .ok_or_else(|| JobsError::not_found("feedback task"))?;
    scope::authorize(state, ctx, action, &task_resource(&t))
        .await
        .map_err(hidden_as("feedback task"))?;
    if action == READ_ASSIGNED {
        queue_access(state, ctx, c, &t, "feedback task").await?;
    }
    Ok(t)
}

/// The item `fi` and its task, after checking `action` on the task.
async fn load_item(
    state: &AppState,
    ctx: &RequestContext,
    c: &Ctx,
    fi: &str,
    action: &str,
) -> Result<(Uuid, TaskRow), EvalsError> {
    let id = parse_item_id(fi).ok_or_else(|| JobsError::not_found("feedback item"))?;
    let task: Option<(Uuid, bool)> =
        sqlx::query_as("SELECT task_id, restricted_pii FROM feedback_items WHERE id = $1")
            .bind(id)
            .fetch_optional(c.svc.db.pool())
            .await?;
    let (task, restricted) = task.ok_or_else(|| JobsError::not_found("feedback item"))?;
    let t = fetch_task(&c.svc.db, task)
        .await?
        .ok_or_else(|| JobsError::not_found("feedback item"))?;
    scope::authorize(state, ctx, action, &task_resource(&t))
        .await
        .map_err(hidden_as("feedback item"))?;
    if !queue_access(state, ctx, c, &t, "feedback item").await? && restricted {
        return Err(JobsError::not_found("feedback item").into());
    }
    Ok((id, t))
}

fn not_open() -> EvalsError {
    EvalsError::problem(
        codes::TASK_NOT_OPEN,
        StatusCode::CONFLICT,
        "This task is closed and takes no more labels.",
    )
}

async fn audit(
    tx: &mut Tx,
    state: &AppState,
    ctx: &RequestContext,
    t: &TaskRow,
    action: &str,
    target: String,
) -> Result<(), EvalsError> {
    scope::audit(tx, state, ctx, (t.org_id, t.project_id), action, target).await?;
    Ok(())
}

async fn view(c: &Ctx, t: &TaskRow, who: &str) -> Result<TaskView, EvalsError> {
    let mut conn = c.svc.db.pool().acquire().await?;
    task_view(&mut conn, t, who).await
}

async fn task_view(
    conn: &mut sqlx::PgConnection,
    t: &TaskRow,
    who: &str,
) -> Result<TaskView, EvalsError> {
    let (items, complete, mine): (i64, i64, i64) = sqlx::query_as(
        "SELECT (SELECT count(*) FROM feedback_items WHERE task_id = $1),
                (SELECT count(*) FROM (SELECT r.item_id FROM feedback_human_votes r
                   WHERE r.task_id = $1
                   GROUP BY r.item_id HAVING count(DISTINCT r.annotator) >= $3) x),
                (SELECT count(*) FROM feedback_human_votes
                  WHERE task_id = $1 AND annotator = $2)",
    )
    .bind(t.id)
    .bind(who)
    .bind(i64::from(t.config.0.overlap))
    .fetch_one(&mut *conn)
    .await?;
    let guidelines: Option<String> = sqlx::query_scalar(
        "SELECT body FROM annotation_guidelines WHERE task_id = $1 AND version = $2",
    )
    .bind(t.id)
    .bind(t.guideline_version)
    .fetch_optional(conn)
    .await?;
    Ok(TaskView {
        id: FeedbackTaskId::from_uuid(t.id).to_string(),
        project_id: ProjectId::from_uuid(t.project_id).to_string(),
        name: t.name.clone(),
        kind: t.kind.clone(),
        state: t.state.clone(),
        config: t.config.0.clone(),
        guideline_version: t.guideline_version,
        guidelines: guidelines.unwrap_or_default(),
        items,
        generation_job_id: None,
        complete,
        labelled_by_you: mine,
        created_by: t.created_by.clone(),
        created_at: t.created_at,
    })
}

pub(super) async fn insert_items(
    tx: &mut Tx,
    t: &TaskRow,
    items: &[ItemInput],
) -> Result<Vec<String>, EvalsError> {
    let (start,): (i32,) = sqlx::query_as(
        "UPDATE feedback_tasks SET next_seq = next_seq + $2 WHERE id = $1
         RETURNING next_seq - $2",
    )
    .bind(t.id)
    .bind(i32::try_from(items.len()).unwrap_or(i32::MAX))
    .fetch_one(&mut **tx)
    .await?;
    let mut ids = Vec::with_capacity(items.len());
    for (n, item) in items.iter().enumerate() {
        let id = Uuid::now_v7();
        // The left/right order is decided here, once, and never shown.
        let swapped = t.kind == "pairwise" && Uuid::new_v4().as_bytes()[0] & 1 == 1;
        sqlx::query(
            "INSERT INTO feedback_items (id, org_id, task_id, seq, prompt, response_a,
                response_b, swapped, gold, origin)
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)",
        )
        .bind(id)
        .bind(t.org_id)
        .bind(t.id)
        .bind(start + i32::try_from(n).unwrap_or(i32::MAX))
        .bind(&item.prompt)
        .bind(&item.response_a)
        .bind(&item.response_b)
        .bind(swapped)
        .bind(&item.gold)
        .bind(item.origin.clone().unwrap_or_else(|| json!({})))
        .execute(&mut **tx)
        .await?;
        ids.push(item_id_text(id));
    }
    Ok(ids)
}

#[utoipa::path(get, path = "/projects/{prj}/feedback/tasks", tag = "feedback", operation_id = "list_feedback_tasks",
    params(("prj" = String, Path, description = "Project id, `prj_…`.")),
    responses((status = 200, description = "The project's feedback tasks.", body = TaskList),
              (status = 404, description = "No such project.", body = crate::error::Problem)))]
async fn list_tasks(
    State(state): State<AppState>,
    Extension(c): Extension<Ctx>,
    ctx: RequestContext,
    Path(prj): Path<String>,
) -> Result<Json<TaskList>, EvalsError> {
    let project: ProjectId = scope::parse_id(&prj, "project")?;
    let org = c.projects.org_for(&ctx, project).await?;
    scope::authorize(
        &state,
        &ctx,
        READ_ASSIGNED,
        &scope::resource("feedback_task", None, org, project.as_uuid()),
    )
    .await
    .map_err(hidden_as("project"))?;
    let all = scope::allowed(
        &state,
        &ctx,
        READ,
        &scope::resource("feedback_task", None, org, project.as_uuid()),
    )
    .await?;
    let rows: Vec<TaskRow> = sqlx::query_as(sqlx::AssertSqlSafe(format!(
        "SELECT {TASK_COLS} FROM feedback_tasks WHERE org_id = $1 AND project_id = $2
            AND ($3 OR EXISTS (SELECT FROM feedback_members m WHERE m.task_id=feedback_tasks.id AND m.principal=$4))
          ORDER BY created_at DESC, id DESC LIMIT 200"
    )))
    .bind(org)
    .bind(project.as_uuid()).bind(all).bind(&ctx.principal.id)
    .fetch_all(c.svc.db.pool())
    .await?;
    let mut items = Vec::with_capacity(rows.len());
    for t in &rows {
        items.push(view(&c, t, &ctx.principal.id).await?);
    }
    Ok(Json(TaskList { items }))
}

#[utoipa::path(post, path = "/projects/{prj}/feedback/tasks", tag = "feedback", operation_id = "create_feedback_task",
    params(("prj" = String, Path, description = "Project id, `prj_…`."),
            ("Idempotency-Key" = Option<String>, Header, description = "Reuse this key to retry creation, including generation.")),
    request_body = TaskInput,
    responses((status = 201, description = "The new task.", body = TaskView),
              (status = 404, description = "No such project.", body = crate::error::Problem),
              (status = 409, description = "The name is taken (MRL-CONFLICT-391).", body = crate::error::Problem),
              (status = 422, description = "Fields to change (MRL-VAL-391).", body = crate::error::Problem)))]
async fn create_task(
    State(state): State<AppState>,
    Extension(c): Extension<Ctx>,
    ctx: RequestContext,
    Path(prj): Path<String>,
    headers: HeaderMap,
    raw: Bytes,
) -> Result<Response, EvalsError> {
    let project: ProjectId = scope::parse_id(&prj, "project")?;
    let org = c.projects.org_for(&ctx, project).await?;
    scope::authorize(
        &state,
        &ctx,
        MANAGE,
        &scope::resource("feedback_task", None, org, project.as_uuid()),
    )
    .await
    .map_err(hidden_as("project"))?;
    let input: TaskInput = read_body(&raw)?;
    let config = spec::check_task(&input).map_err(invalid)?;
    let id = state.seams.ids.new_uuid();
    let request = Request::new(
        id,
        &ctx.principal.id,
        "create",
        project.as_uuid(),
        &headers,
        &input,
    );
    let generation = if let Some(g) = input.generate {
        Some(
            super::generate::prepare(
                &state,
                &c.svc,
                &ctx,
                (org, project.as_uuid()),
                &input.kind,
                g,
            )
            .await?,
        )
    } else {
        None
    };
    let mut tx = c.svc.db.begin().await?;
    if let Some(created) = request.earlier::<TaskView>(&mut tx).await? {
        return Ok((StatusCode::CREATED, [(REPLAYED, "true")], Json(created)).into_response());
    }
    let made = sqlx::query_scalar(
        "INSERT INTO feedback_tasks (id, org_id, project_id, name, kind, config, created_by)
         VALUES ($1, $2, $3, $4, $5, $6, $7) RETURNING created_at",
    )
    .bind(id)
    .bind(org)
    .bind(project.as_uuid())
    .bind(&input.name)
    .bind(&input.kind)
    .bind(sqlx::types::Json(&config))
    .bind(&ctx.principal.id)
    .fetch_one(&mut *tx)
    .await;
    let created_at = match made {
        Err(sqlx::Error::Database(d)) if d.constraint() == Some("feedback_tasks_name") => {
            return Err(EvalsError::problem(
                codes::TASK_NAME_TAKEN,
                StatusCode::CONFLICT,
                "This project already has a feedback task with this name. Pick another name.",
            ));
        }
        other => other?,
    };
    sqlx::query(
        "INSERT INTO annotation_guidelines (task_id, version, org_id, body, created_by)
         VALUES ($1, 1, $2, $3, $4)",
    )
    .bind(id)
    .bind(org)
    .bind(&input.guidelines)
    .bind(&ctx.principal.id)
    .execute(&mut *tx)
    .await?;
    let t = TaskRow {
        id,
        org_id: org,
        project_id: project.as_uuid(),
        name: input.name.clone(),
        kind: input.kind.clone(),
        config: sqlx::types::Json(config),
        state: "OPEN".into(),
        guideline_version: 1,
        created_by: ctx.principal.id.clone(),
        created_at,
        closed_at: None,
    };
    let job = if let Some(plan) = generation {
        Some(plan.queue(&mut tx, &state, &ctx, &t).await?)
    } else {
        insert_items(&mut tx, &t, &input.items).await?;
        None
    };
    let target = FeedbackTaskId::from_uuid(id).to_string();
    audit(&mut tx, &state, &ctx, &t, "feedback.task.create", target).await?;
    let mut created = task_view(&mut tx, &t, &ctx.principal.id).await?;
    created.generation_job_id = job.map(|id| id.to_string());
    request.save(&mut tx, &created).await?;
    tx.commit().await.map_err(crate::db::DbError::from)?;
    Ok((StatusCode::CREATED, Json(created)).into_response())
}

#[utoipa::path(get, path = "/feedback/tasks/{ft}", tag = "feedback", operation_id = "get_feedback_task",
    params(("ft" = String, Path, description = "Task id, `fbt_…`.")),
    responses((status = 200, description = "The task and its guidelines.", body = TaskView),
              (status = 404, description = "No such task.", body = crate::error::Problem)))]
async fn get_task(
    State(state): State<AppState>,
    Extension(c): Extension<Ctx>,
    ctx: RequestContext,
    Path(ft): Path<String>,
) -> Result<Json<TaskView>, EvalsError> {
    let t = load_task(&state, &ctx, &c, &ft, READ_ASSIGNED).await?;
    Ok(Json(view(&c, &t, &ctx.principal.id).await?))
}

#[utoipa::path(post, path = "/feedback/tasks/{ft}/items", tag = "feedback", operation_id = "add_feedback_items",
    params(("ft" = String, Path, description = "Task id, `fbt_…`."),
            ("Idempotency-Key" = Option<String>, Header, description = "Reuse this key to retry the same request.")),
    request_body = ItemsInput,
    responses((status = 201, description = "The new items.", body = ItemsAdded),
              (status = 404, description = "No such task.", body = crate::error::Problem),
              (status = 409, description = "The task is closed (MRL-STATE-392).", body = crate::error::Problem),
              (status = 422, description = "Fields to change (MRL-VAL-391).", body = crate::error::Problem)))]
async fn add_items(
    State(state): State<AppState>,
    Extension(c): Extension<Ctx>,
    ctx: RequestContext,
    Path(ft): Path<String>,
    headers: HeaderMap,
    raw: Bytes,
) -> Result<Response, EvalsError> {
    let t = load_task(&state, &ctx, &c, &ft, MANAGE).await?;
    let input: ItemsInput = read_body(&raw)?;
    let mut problems = Vec::new();
    if input.items.is_empty() {
        return Err(field(
            "/items",
            "Give at least one item.",
            "Add 1 to 2000 items.",
        ));
    }
    spec::check_items(&t.kind, &t.config.0, &input.items, &mut problems);
    if !problems.is_empty() {
        return Err(invalid(problems));
    }
    let mut tx = c.svc.db.begin().await?;
    let open: Option<String> =
        sqlx::query_scalar("SELECT state FROM feedback_tasks WHERE id = $1 FOR UPDATE")
            .bind(t.id)
            .fetch_optional(&mut *tx)
            .await?;
    let request = Request::new(t.id, &ctx.principal.id, "add", t.id, &headers, &input);
    if let Some(result) = request.earlier::<ItemsAdded>(&mut tx).await? {
        return Ok((StatusCode::CREATED, Json(result)).into_response());
    }
    if open.as_deref() != Some("OPEN") {
        return Err(not_open());
    }
    let result = ItemsAdded {
        ids: insert_items(&mut tx, &t, &input.items).await?,
    };
    request.save(&mut tx, &result).await?;
    let target = FeedbackTaskId::from_uuid(t.id).to_string();
    audit(&mut tx, &state, &ctx, &t, "feedback.items.add", target).await?;
    tx.commit().await.map_err(crate::db::DbError::from)?;
    Ok((StatusCode::CREATED, Json(result)).into_response())
}

#[utoipa::path(post, path = "/feedback/tasks/{ft}/guidelines", tag = "feedback", operation_id = "update_feedback_guidelines",
    params(("ft" = String, Path, description = "Task id, `fbt_…`."),
            ("Idempotency-Key" = Option<String>, Header, description = "Reuse this key to retry the same request.")),
    request_body = GuidelinesInput,
    responses((status = 200, description = "The task with its new guideline version.", body = TaskView),
              (status = 404, description = "No such task.", body = crate::error::Problem),
              (status = 422, description = "Too long (MRL-VAL-391).", body = crate::error::Problem)))]
async fn new_guidelines(
    State(state): State<AppState>,
    Extension(c): Extension<Ctx>,
    ctx: RequestContext,
    Path(ft): Path<String>,
    headers: HeaderMap,
    raw: Bytes,
) -> Result<Json<TaskView>, EvalsError> {
    let t = load_task(&state, &ctx, &c, &ft, MANAGE).await?;
    let input: GuidelinesInput = read_body(&raw)?;
    if input.body.chars().count() > spec::MAX_TEXT {
        return Err(field(
            "/body",
            "Guidelines are at most 65536 characters.",
            "Shorten them or link to a longer page.",
        ));
    }
    let mut tx = c.svc.db.begin().await?;
    let request = Request::new(
        t.id,
        &ctx.principal.id,
        "guidelines",
        t.id,
        &headers,
        &input,
    );
    let mut t: TaskRow = sqlx::query_as(sqlx::AssertSqlSafe(format!(
        "SELECT {TASK_COLS} FROM feedback_tasks WHERE id=$1 FOR UPDATE"
    )))
    .bind(t.id)
    .fetch_one(&mut *tx)
    .await?;
    if let Some(result) = request.earlier::<TaskView>(&mut tx).await? {
        return Ok(Json(result));
    }
    let (version,): (i32,) = sqlx::query_as(
        "UPDATE feedback_tasks SET guideline_version = guideline_version + 1 WHERE id = $1
         RETURNING guideline_version",
    )
    .bind(t.id)
    .fetch_one(&mut *tx)
    .await?;
    sqlx::query(
        "INSERT INTO annotation_guidelines (task_id, version, org_id, body, created_by)
         VALUES ($1, $2, $3, $4, $5)",
    )
    .bind(t.id)
    .bind(version)
    .bind(t.org_id)
    .bind(&input.body)
    .bind(&ctx.principal.id)
    .execute(&mut *tx)
    .await?;
    let target = FeedbackTaskId::from_uuid(t.id).to_string();
    audit(
        &mut tx,
        &state,
        &ctx,
        &t,
        "feedback.guidelines.update",
        target,
    )
    .await?;
    t.guideline_version = version;
    let result = task_view(&mut tx, &t, &ctx.principal.id).await?;
    request.save(&mut tx, &result).await?;
    tx.commit().await.map_err(crate::db::DbError::from)?;
    Ok(Json(result))
}

fn item_view(t: &TaskRow, a: &Assigned) -> ItemView {
    let c = &t.config.0;
    let (response, left, right) = match (&a.response_b, a.swapped) {
        (Some(b), false) => (None, Some(a.response_a.clone()), Some(b.clone())),
        (Some(b), true) => (None, Some(b.clone()), Some(a.response_a.clone())),
        (None, _) => (Some(a.response_a.clone()), None, None),
    };
    ItemView {
        id: item_id_text(a.item_id),
        task_id: FeedbackTaskId::from_uuid(t.id).to_string(),
        kind: t.kind.clone(),
        seq: a.seq,
        prompt: a.prompt.clone(),
        response,
        left,
        right,
        scale_min: c.scale_min,
        scale_max: c.scale_max,
        guideline_version: a.guideline_version,
        guidelines: a.guidelines.clone(),
        lease_id: a.lease.map(|id| id.to_string()),
        expires_at: a.lease.map(|_| a.expires_at),
    }
}

#[utoipa::path(post, path = "/feedback/tasks/{ft}/next-item", tag = "feedback", operation_id = "next_feedback_item",
    params(("ft" = String, Path, description = "Task id, `fbt_…`."),
            ("Idempotency-Key" = Option<String>, Header, description = "Reuse this key to retry the same request.")),
    responses((status = 200, description = "Your next item (the same one until you answer it or it runs out).", body = ItemView),
              (status = 204, description = "Nothing is left for you in this task."),
              (status = 404, description = "No such task.", body = crate::error::Problem),
              (status = 409, description = "The task is closed (MRL-STATE-392).", body = crate::error::Problem)))]
async fn next_item(
    State(state): State<AppState>,
    Extension(c): Extension<Ctx>,
    ctx: RequestContext,
    Path(ft): Path<String>,
    headers: HeaderMap,
) -> Result<Response, EvalsError> {
    let t = load_task(&state, &ctx, &c, &ft, ANNOTATE).await?;
    let reader = scope::allowed(&state, &ctx, READ, &task_resource(&t)).await?;
    let mut tx = c.svc.db.begin().await?;
    let current: String =
        sqlx::query_scalar("SELECT state FROM feedback_tasks WHERE id = $1 FOR NO KEY UPDATE")
            .bind(t.id)
            .fetch_one(&mut *tx)
            .await?;
    let who = &ctx.principal.id;
    let grant: Option<bool> = sqlx::query_scalar(
        "SELECT pii_allowed FROM feedback_members WHERE task_id=$1 AND principal=$2",
    )
    .bind(t.id)
    .bind(who)
    .fetch_optional(&mut *tx)
    .await?;
    if grant.is_none() && !reader {
        return Err(JobsError::not_found("feedback task").into());
    }
    if current != "OPEN" {
        return Err(not_open());
    }
    let pii = grant.unwrap_or(false);
    let request = Request::new(t.id, who, "next", t.id, &headers, &());
    let got = match request.earlier::<Option<[u8; 16]>>(&mut tx).await? {
        Some(Some(lease)) => {
            assign::open(&mut tx, t.id, who, pii, Some(Uuid::from_bytes(lease))).await?
        }
        Some(None) => None,
        None => {
            let got = assign::next(&mut tx, t.id, who, &t.config.0, pii).await?;
            request
                .save(
                    &mut tx,
                    &got.as_ref().and_then(|a| a.lease).map(Uuid::into_bytes),
                )
                .await?;
            got
        }
    };
    tx.commit().await.map_err(crate::db::DbError::from)?;
    Ok(match got {
        Some(a) => Json(item_view(&t, &a)).into_response(),
        None => StatusCode::NO_CONTENT.into_response(),
    })
}

#[utoipa::path(get, path = "/feedback/items/{fi}", tag = "feedback", operation_id = "get_feedback_item",
    params(("fi" = String, Path, description = "Item id, `fbi_…`.")),
    responses((status = 200, description = "The item, as labellers see it.", body = ItemView),
              (status = 404, description = "No such item, or not assigned to you.", body = crate::error::Problem)))]
async fn get_item(
    State(state): State<AppState>,
    Extension(c): Extension<Ctx>,
    ctx: RequestContext,
    Path(fi): Path<String>,
) -> Result<Json<ItemView>, EvalsError> {
    let (id, t) = load_item(&state, &ctx, &c, &fi, READ_ASSIGNED).await?;
    let readers = scope::allowed(&state, &ctx, READ, &task_resource(&t)).await?;
    let row: Option<Assigned> = sqlx::query_as(
        "SELECT CASE WHEN t.state='OPEN' AND a.done_at IS NULL AND a.expires_at > clock_timestamp()
                     THEN a.id END AS lease, i.id AS item_id, i.seq, i.prompt, i.response_a, i.response_b, i.swapped,
                coalesce(a.expires_at, now()) AS expires_at, g.version AS guideline_version, g.body AS guidelines
           FROM feedback_items i
           JOIN feedback_tasks t ON t.id = i.task_id
           LEFT JOIN feedback_assignments a ON a.item_id = i.id AND a.annotator = $2
           JOIN annotation_guidelines g ON g.task_id = t.id
             AND g.version = coalesce(a.guideline_version, t.guideline_version)
          WHERE i.id = $1 AND ($3 OR (t.state='OPEN' AND a.done_at IS NULL AND a.expires_at > clock_timestamp()))",
    )
    .bind(id)
    .bind(&ctx.principal.id)
    .bind(readers)
    .fetch_optional(c.svc.db.pool())
    .await?;
    let a = row.ok_or_else(|| JobsError::not_found("feedback item"))?;
    Ok(Json(item_view(&t, &a)))
}

fn request_hash(input: &RecordInput) -> String {
    let mut h = Sha256::new();
    h.update(serde_json::to_vec(input).unwrap_or_default());
    crate::modules::datasets::store::hex(&h.finalize())
}

#[utoipa::path(post, path = "/feedback/items/{fi}/records", tag = "feedback", operation_id = "create_feedback_record",
    params(("fi" = String, Path, description = "Item id, `fbi_…`."),
            ("Idempotency-Key" = Option<String>, Header, description = "Reuse this key to retry a submission.")),
    request_body = RecordInput,
    responses((status = 201, description = "Your label is saved.", body = Receipt),
              (status = 200, description = "The same request again with the same key: the first answer.", body = Receipt),
              (status = 404, description = "No such item, or not assigned to you.", body = crate::error::Problem),
              (status = 409, description = "The task is closed or the assignment ran out (MRL-STATE-392).", body = crate::error::Problem),
              (status = 422, description = "The label doesn't fit the task (MRL-VAL-391), or the key was used for another request (MRL-IDEM-002).", body = crate::error::Problem)))]
async fn submit_record(
    State(state): State<AppState>,
    Extension(c): Extension<Ctx>,
    ctx: RequestContext,
    Path(fi): Path<String>,
    headers: HeaderMap,
    raw: Bytes,
) -> Result<Response, EvalsError> {
    let (item, t) = load_item(&state, &ctx, &c, &fi, ANNOTATE).await?;
    let input: RecordInput = read_body(&raw)?;
    let who = ctx.principal.id.clone();
    if let Some(k) = &input.client_key {
        if k.is_empty() || k.len() > 200 {
            return Err(field(
                "/client_key",
                "The key must be 1 to 200 characters.",
                "Use a random id per submission.",
            ));
        }
    }
    let request = Request::new(t.id, &who, "record", item, &headers, &input);
    let hash = request_hash(&input);
    let mut tx = c.svc.db.begin().await?;
    sqlx::query("SELECT id FROM feedback_tasks WHERE id = $1 FOR NO KEY UPDATE")
        .bind(t.id)
        .execute(&mut *tx)
        .await?;
    if let Some((created, id)) = request.earlier::<(bool, [u8; 16])>(&mut tx).await? {
        tx.rollback().await.map_err(crate::db::DbError::from)?;
        let status = if created {
            StatusCode::CREATED
        } else {
            StatusCode::OK
        };
        return Ok((
            status,
            [(REPLAYED, "true")],
            Json(receipt(&c, Uuid::from_bytes(id)).await?),
        )
            .into_response());
    }
    if let Some(k) = &input.client_key {
        let earlier: Option<(Uuid, Option<String>)> = sqlx::query_as(
            "SELECT id, request_sha256 FROM feedback_records
              WHERE item_id = $3 AND annotator = $1 AND idempotency_key = $2",
        )
        .bind(&who)
        .bind(k)
        .bind(item)
        .fetch_optional(&mut *tx)
        .await?;
        if let Some((id, h)) = earlier {
            if h.as_deref() != Some(hash.as_str()) {
                return Err(ApiError::new(
                    ErrorCode::IdempotencyMismatch,
                    "This key was already used for a different label. Use a new key.",
                )
                .into());
            }
            request.save(&mut tx, &(false, id.into_bytes())).await?;
            tx.commit().await.map_err(crate::db::DbError::from)?;
            return Ok(Json(receipt(&c, id).await?).into_response());
        }
    }
    // Only a new write consumes a lease. A retry must still find its receipt after expiry.
    let row: Option<(String, Option<OffsetDateTime>, bool, bool, i32)> = sqlx::query_as(
        "SELECT t.state, a.done_at, a.id::text = $3 AND a.expires_at > clock_timestamp(),
                i.swapped, a.guideline_version
           FROM feedback_items i JOIN feedback_tasks t ON t.id = i.task_id
           JOIN feedback_assignments a ON a.item_id = i.id AND a.annotator = $2
          WHERE i.id = $1 FOR UPDATE OF a",
    )
    .bind(item)
    .bind(&who)
    .bind(&input.lease_id)
    .fetch_optional(&mut *tx)
    .await?;
    let Some((task_state, done_at, live_lease, swapped, guideline_version)) = row else {
        return Err(JobsError::not_found("feedback item").into());
    };
    if task_state != "OPEN" {
        return Err(not_open());
    }
    if !live_lease {
        return Err(EvalsError::problem(
            codes::TASK_NOT_OPEN,
            StatusCode::CONFLICT,
            "This assignment is missing or has expired. Ask for the next item.",
        ));
    }
    if done_at.is_some() && input.supersedes_id.is_none() {
        return Err(field(
            "/supersedes_id",
            "This item already has your label.",
            "Use the most recent record ID to edit it.",
        ));
    }
    let (value, skip) = match (&input.value, &input.skip_reason) {
        (Some(v), None) => {
            let v = if t.kind == "pairwise" {
                let side = v.get("choice").and_then(Value::as_str).unwrap_or_default();
                match (
                    v.as_object().map(serde_json::Map::len),
                    spec::from_screen(side, swapped),
                ) {
                    (Some(1), Some(choice)) => json!({"choice": choice}),
                    _ => {
                        return Err(field(
                            "/value",
                            "Pairwise labels are {\"choice\": \"left\"}, \"right\" or \"tie\".",
                            "Pick the better answer, or tie.",
                        ));
                    }
                }
            } else {
                spec::canonical(&t.kind, &t.config.0, v)
                    .map_err(|m| field("/value", m, "Use the task's label shape."))?
            };
            (Some(v), None)
        }
        (None, Some(r)) if !r.trim().is_empty() && r.chars().count() <= 200 => {
            (None, Some(r.clone()))
        }
        _ => {
            return Err(field(
                "/value",
                "Give a label, or a reason to skip (up to 200 characters), not both.",
                "Send {\"value\": …} or {\"skip_reason\": \"…\"}.",
            ));
        }
    };
    if input.time_ms.is_some_and(|ms| ms < 0) {
        return Err(field(
            "/time_ms",
            "Time can't be negative.",
            "Send milliseconds spent.",
        ));
    }
    let supersedes = match &input.supersedes_id {
        None => None,
        Some(s) => {
            let id: FeedbackRecordId = s.parse().map_err(|_| {
                field(
                    "/supersedes_id",
                    "This isn't a record id.",
                    "Use your record's fbr_… id.",
                )
            })?;
            let latest: Option<Uuid> = sqlx::query_scalar(
                "SELECT r.id FROM feedback_records r
                  WHERE r.id = $1 AND r.item_id = $2 AND r.annotator = $3
                    AND NOT EXISTS (SELECT 1 FROM feedback_records s WHERE s.supersedes_id = r.id)",
            )
            .bind(id.as_uuid())
            .bind(item)
            .bind(&who)
            .fetch_optional(&mut *tx)
            .await?;
            Some(latest.ok_or_else(|| {
                field(
                    "/supersedes_id",
                    "You can only replace your own latest record of this item.",
                    "Use the id of your latest record.",
                )
            })?)
        }
    };
    // A skip released this seat. An edit cannot take it back from another labeller.
    if supersedes.is_some() && value.is_some() {
        let taken: i64 = sqlx::query_scalar(
            "SELECT (SELECT count(*) FROM feedback_human_votes WHERE item_id=$1 AND annotator<>$2)
                  + (SELECT count(*) FROM feedback_assignments WHERE item_id=$1 AND annotator<>$2
                       AND done_at IS NULL AND expires_at > clock_timestamp())",
        )
        .bind(item)
        .bind(&who)
        .fetch_one(&mut *tx)
        .await?;
        if taken >= i64::from(t.config.0.overlap) {
            return Err(EvalsError::problem(
                codes::TASK_NOT_OPEN,
                StatusCode::CONFLICT,
                "Another person has taken this spot. Ask for the next item.",
            ));
        }
    }
    let rec = NewRecord {
        org_id: t.org_id,
        task_id: t.id,
        item_id: item,
        annotator: who.clone(),
        provider_id: None,
        judge_template: None,
        value,
        skip_reason: skip,
        guideline_version,
        time_ms: input.time_ms,
        supersedes_id: supersedes,
        idempotency_key: input.client_key.clone(),
        request_sha256: Some(hash),
    };
    let id = Uuid::now_v7();
    assign::insert(&mut tx, &rec, id).await?;
    request.save(&mut tx, &(true, id.into_bytes())).await?;
    let target = FeedbackRecordId::from_uuid(id).to_string();
    audit(&mut tx, &state, &ctx, &t, "feedback.record.create", target).await?;
    tx.commit().await.map_err(crate::db::DbError::from)?;
    Ok((StatusCode::CREATED, Json(receipt(&c, id).await?)).into_response())
}

async fn receipt(c: &Ctx, id: Uuid) -> Result<Receipt, EvalsError> {
    let (item, skipped, sup, at): (Uuid, bool, Option<Uuid>, OffsetDateTime) = sqlx::query_as(
        "SELECT item_id, value IS NULL, supersedes_id, created_at FROM feedback_records WHERE id = $1",
    )
    .bind(id)
    .fetch_one(c.svc.db.pool())
    .await?;
    Ok(Receipt {
        id: FeedbackRecordId::from_uuid(id).to_string(),
        item_id: item_id_text(item),
        skipped,
        supersedes_id: sup.map(|s| FeedbackRecordId::from_uuid(s).to_string()),
        created_at: at,
    })
}

#[utoipa::path(get, path = "/feedback/items/{fi}/records", tag = "feedback", operation_id = "list_feedback_records",
    params(("fi" = String, Path, description = "Item id, `fbi_…`.")),
    responses((status = 200, description = "Every record of the item (append-only) and the latest decision.", body = RecordList),
              (status = 404, description = "No such item.", body = crate::error::Problem)))]
async fn list_records(
    State(state): State<AppState>,
    Extension(c): Extension<Ctx>,
    ctx: RequestContext,
    Path(fi): Path<String>,
) -> Result<Json<RecordList>, EvalsError> {
    let (item, t) = load_item(&state, &ctx, &c, &fi, READ).await?;
    let names = scope::allowed(&state, &ctx, MAINTAINER, &task_resource(&t)).await?;
    let mut conn = c.svc.db.pool().acquire().await?;
    Ok(records_view(records(&mut conn, item).await?, t.id, names))
}

// Redact on every response, including retries after a role change.
fn records_view(mut records: RecordList, task: Uuid, names: bool) -> Json<RecordList> {
    if !names {
        for row in &mut records.items {
            if row.annotator_kind == "human" {
                row.annotator = export::pseudonym(task, &row.annotator);
            }
        }
    }
    Json(records)
}

async fn records(conn: &mut sqlx::PgConnection, item: Uuid) -> Result<RecordList, EvalsError> {
    #[allow(clippy::type_complexity)]
    let rows: Vec<(
        Uuid,
        String,
        String,
        String,
        Option<Value>,
        Option<String>,
        Option<Uuid>,
        i32,
        Option<i32>,
        OffsetDateTime,
    )> = sqlx::query_as(
        "SELECT id, annotator, annotator_kind, source, value, skip_reason, supersedes_id,
                    guideline_version, time_ms, created_at
               FROM feedback_records WHERE item_id = $1 ORDER BY created_at, id LIMIT 500",
    )
    .bind(item)
    .fetch_all(&mut *conn)
    .await?;
    let resolution: Option<(Option<Value>, bool)> = sqlx::query_as(
        "SELECT value, discard FROM feedback_resolutions WHERE item_id = $1
          ORDER BY created_at DESC, id DESC LIMIT 1",
    )
    .bind(item)
    .fetch_optional(conn)
    .await?;
    Ok(RecordList {
        items: rows
            .into_iter()
            .map(
                |(id, who, kind, source, value, skip, sup, gv, ms, at)| RecordView {
                    id: FeedbackRecordId::from_uuid(id).to_string(),
                    annotator: who,
                    annotator_kind: kind,
                    source,
                    value,
                    skip_reason: skip,
                    supersedes_id: sup.map(|s| FeedbackRecordId::from_uuid(s).to_string()),
                    guideline_version: gv,
                    time_ms: ms,
                    created_at: at,
                },
            )
            .collect(),
        resolution: resolution.map(|(v, discard)| json!({"value": v, "discard": discard})),
    })
}

async fn item_action(
    State(state): State<AppState>,
    Extension(c): Extension<Ctx>,
    ctx: RequestContext,
    Path(segment): Path<String>,
    headers: HeaderMap,
    raw: Bytes,
) -> Result<Response, EvalsError> {
    match segment.split_once(':') {
        Some((fi, "resolve")) => resolve_item(&state, &c, &ctx, fi, &headers, &raw).await,
        _ => Err(ApiError::new(ErrorCode::RouteNotFound, "No endpoint has this path.").into()),
    }
}

#[utoipa::path(post, path = "/feedback/items/{fi}:resolve", tag = "feedback", operation_id = "resolve_feedback_item",
    params(("fi" = String, Path, description = "Item id, `fbi_…`."),
            ("Idempotency-Key" = Option<String>, Header, description = "Reuse this key to retry the same request.")),
    request_body = ResolveInput,
    responses((status = 200, description = "The item's records and the new decision.", body = RecordList),
              (status = 404, description = "No such item.", body = crate::error::Problem),
              (status = 422, description = "The label doesn't fit the task (MRL-VAL-391).", body = crate::error::Problem)))]
async fn resolve_item(
    state: &AppState,
    c: &Ctx,
    ctx: &RequestContext,
    fi: &str,
    headers: &HeaderMap,
    raw: &Bytes,
) -> Result<Response, EvalsError> {
    let (item, t) = load_item(state, ctx, c, fi, MANAGE).await?;
    let input: ResolveInput = read_body(raw)?;
    let value = match (&input.value, input.discard) {
        (Some(v), false) => {
            let mut v = v.clone();
            if t.kind == "pairwise" && matches!(v["choice"].as_str(), Some("left" | "right")) {
                let swapped: bool =
                    sqlx::query_scalar("SELECT swapped FROM feedback_items WHERE id = $1")
                        .bind(item)
                        .fetch_one(c.svc.db.pool())
                        .await?;
                let choice = v["choice"]
                    .as_str()
                    .and_then(|side| spec::from_screen(side, swapped));
                v["choice"] = json!(choice);
            }
            Some(
                spec::canonical(&t.kind, &t.config.0, &v)
                    .map_err(|m| field("/value", m, "Use the task's label shape."))?,
            )
        }
        (None, true) => None,
        _ => {
            return Err(field(
                "/value",
                "Give the label that counts, or discard the item, not both.",
                "Send {\"value\": …} or {\"discard\": true}.",
            ));
        }
    };
    scope::authorize(state, ctx, READ, &task_resource(&t)).await?;
    let names = scope::allowed(state, ctx, MAINTAINER, &task_resource(&t)).await?;
    let request = Request::new(t.id, &ctx.principal.id, "resolve", item, headers, &input);
    let mut tx = c.svc.db.begin().await?;
    sqlx::query("SELECT id FROM feedback_tasks WHERE id = $1 FOR UPDATE")
        .bind(t.id)
        .fetch_one(&mut *tx)
        .await?;
    if let Some(result) = request.earlier::<RecordList>(&mut tx).await? {
        return Ok(records_view(result, t.id, names).into_response());
    }
    sqlx::query(
        "INSERT INTO feedback_resolutions (id, org_id, task_id, item_id, value, discard, resolved_by, created_at)
         VALUES ($1, $2, $3, $4, $5, $6, $7, clock_timestamp())",
    )
    .bind(Uuid::now_v7())
    .bind(t.org_id)
    .bind(t.id)
    .bind(item)
    .bind(&value)
    .bind(input.discard)
    .bind(&ctx.principal.id)
    .execute(&mut *tx)
    .await?;
    audit(
        &mut tx,
        state,
        ctx,
        &t,
        "feedback.item.resolve",
        item_id_text(item),
    )
    .await?;
    let result = records(&mut tx, item).await?;
    request.save(&mut tx, &result).await?;
    tx.commit().await.map_err(crate::db::DbError::from)?;
    Ok(records_view(result, t.id, names).into_response())
}

async fn task_action(
    State(state): State<AppState>,
    Extension(c): Extension<Ctx>,
    ctx: RequestContext,
    Path(segment): Path<String>,
    headers: HeaderMap,
    raw: Bytes,
) -> Result<Response, EvalsError> {
    match segment.split_once(':') {
        Some((ft, "close")) => close_task(&state, &c, &ctx, ft).await,
        Some((ft, "export")) => export_task(&state, &c, &ctx, ft, &headers, &raw).await,
        Some((ft, "label")) => label_task(&state, &c, &ctx, ft, &headers, &raw).await,
        _ => Err(ApiError::new(ErrorCode::RouteNotFound, "No endpoint has this path.").into()),
    }
}

#[utoipa::path(post, path = "/feedback/tasks/{ft}:close", tag = "feedback", operation_id = "close_feedback_task",
    params(("ft" = String, Path, description = "Task id, `fbt_…`.")),
    responses((status = 200, description = "The task, closed (also when it already was).", body = TaskView),
              (status = 404, description = "No such task.", body = crate::error::Problem)))]
async fn close_task(
    state: &AppState,
    c: &Ctx,
    ctx: &RequestContext,
    ft: &str,
) -> Result<Response, EvalsError> {
    let t = load_task(state, ctx, c, ft, MANAGE).await?;
    let mut tx = c.svc.db.begin().await?;
    let closed = sqlx::query(
        "UPDATE feedback_tasks SET state = 'CLOSED', closed_at = now()
          WHERE id = $1 AND state = 'OPEN'",
    )
    .bind(t.id)
    .execute(&mut *tx)
    .await?;
    if closed.rows_affected() == 1 {
        let target = FeedbackTaskId::from_uuid(t.id).to_string();
        audit(&mut tx, state, ctx, &t, "feedback.task.close", target).await?;
    }
    tx.commit().await.map_err(crate::db::DbError::from)?;
    let t = fetch_task(&c.svc.db, t.id)
        .await?
        .ok_or_else(|| JobsError::not_found("feedback task"))?;
    Ok(Json(view(c, &t, &ctx.principal.id).await?).into_response())
}

async fn resolutions(
    conn: &mut sqlx::PgConnection,
    task: Uuid,
) -> Result<BTreeMap<Uuid, Option<Value>>, sqlx::Error> {
    let rows: Vec<(Uuid, Option<Value>)> = sqlx::query_as(
        "SELECT DISTINCT ON (item_id) item_id, value FROM feedback_resolutions
          WHERE task_id = $1 ORDER BY item_id, created_at DESC, id DESC",
    )
    .bind(task)
    .fetch_all(conn)
    .await?;
    Ok(rows.into_iter().collect())
}

async fn quality_of(
    c: &Ctx,
    t: &TaskRow,
    show_names: bool,
) -> Result<(Report, Vec<quality::Label>), EvalsError> {
    let mut conn = c.svc.db.pool().acquire().await?;
    let labels = quality::labels(&mut conn, t.id).await?;
    let items: i64 = sqlx::query_scalar("SELECT count(*) FROM feedback_items WHERE task_id = $1")
        .bind(t.id)
        .fetch_one(&mut *conn)
        .await?;
    let resolved: BTreeSet<Uuid> = resolutions(&mut conn, t.id).await?.into_keys().collect();
    let r = quality::report(
        &t.kind,
        &t.config.0,
        u64::try_from(items).unwrap_or(0),
        &labels,
        &resolved,
        show_names,
    );
    Ok((r, labels))
}

#[utoipa::path(get, path = "/feedback/tasks/{ft}/agreement", tag = "feedback", operation_id = "get_feedback_agreement",
    params(("ft" = String, Path, description = "Task id, `fbt_…`.")),
    responses((status = 200, description = "Agreement, gold accuracy, disputed items and fast labellers.", body = Report),
              (status = 404, description = "No such task.", body = crate::error::Problem)))]
async fn agreement(
    State(state): State<AppState>,
    Extension(c): Extension<Ctx>,
    ctx: RequestContext,
    Path(ft): Path<String>,
) -> Result<Json<Report>, EvalsError> {
    let t = load_task(&state, &ctx, &c, &ft, READ).await?;
    let names = scope::allowed(&state, &ctx, MAINTAINER, &task_resource(&t)).await?;
    Ok(Json(quality_of(&c, &t, names).await?.0))
}

// Exports and judge jobs both copy prompts out of the queue.
async fn check_clearance(tx: &mut Tx, task: Uuid, actor: &str) -> Result<bool, EvalsError> {
    let restricted: bool = sqlx::query_scalar(
        "SELECT EXISTS(SELECT FROM feedback_items WHERE task_id=$1 AND restricted_pii)",
    )
    .bind(task)
    .fetch_one(&mut **tx)
    .await?;
    if restricted {
        let cleared: bool = sqlx::query_scalar(
            "SELECT EXISTS(SELECT FROM feedback_members WHERE task_id=$1 AND principal=$2 AND pii_allowed)",
        ).bind(task).bind(actor).fetch_one(&mut **tx).await?;
        if !cleared {
            return Err(ApiError::new(
                ErrorCode::Forbidden,
                "This queue includes restricted prompts. Ask a maintainer for clearance.",
            )
            .into());
        }
    }
    Ok(restricted)
}

async fn earlier_export(
    conn: &mut sqlx::PgConnection,
    task: Uuid,
    actor: &str,
    key: &Idempotency,
) -> Result<Option<ExportView>, EvalsError> {
    let replay: Option<(String, sqlx::types::Json<ExportView>)> = sqlx::query_as(
        "SELECT request_hash, result FROM feedback_exports
         WHERE task_id = $1 AND created_by = $2 AND request_key = $3",
    )
    .bind(task)
    .bind(actor)
    .bind(&key.key)
    .fetch_optional(conn)
    .await?;
    match replay {
        Some((hash, _)) if hash != key.request_sha256 => Err(ApiError::new(
            ErrorCode::IdempotencyMismatch,
            "This key was already used for a different feedback export.",
        )
        .into()),
        other => Ok(other.map(|(_, result)| result.0)),
    }
}

#[utoipa::path(post, path = "/feedback/tasks/{ft}:export", tag = "feedback", operation_id = "export_feedback_task",
    params(("ft" = String, Path, description = "Task id, `fbt_…`."),
            ("Idempotency-Key" = Option<String>, Header, description = "Reuse this key to retry an export.")),
    request_body = ExportInput,
    responses((status = 202, description = "A new dataset version; P27 checks it next.", body = ExportView),
              (status = 403, description = "You may not add versions to the dataset, or override the gate.", body = crate::error::Problem),
              (status = 404, description = "No such task or dataset.", body = crate::error::Problem),
              (status = 409, description = "Agreement is below the task's minimum (MRL-STATE-393).", body = crate::error::Problem),
              (status = 422, description = "No usable labels, or fields to change (MRL-VAL-391).", body = crate::error::Problem)))]
async fn export_task(
    state: &AppState,
    c: &Ctx,
    ctx: &RequestContext,
    ft: &str,
    headers: &HeaderMap,
    raw: &Bytes,
) -> Result<Response, EvalsError> {
    let t = load_task(state, ctx, c, ft, MANAGE).await?;
    let input: ExportInput = read_body(raw)?;
    let threshold = crate::modules::datasets::minhash_threshold(input.minhash_threshold)?;
    if !matches!(input.source.as_str(), "human" | "ai" | "both") {
        return Err(field(
            "/source",
            "The source must be human, ai or both.",
            "Use human for people's labels.",
        ));
    }
    let dataset = crate::modules::datasets::api::authorized_dataset(
        state,
        &c.svc.db,
        ctx,
        &input.dataset_id,
        "datasets.import",
    )
    .await?;
    if dataset.project_id != t.project_id || dataset.org_id != t.org_id {
        return Err(JobsError::not_found("dataset").into());
    }
    if input.override_gate {
        scope::authorize(state, ctx, MAINTAINER, &task_resource(&t)).await?;
    }
    let idem = Idempotency::of(headers, &input);
    // Read inputs from one snapshot, even while people and AI jobs submit new labels.
    let mut snapshot = c.svc.db.begin().await?;
    sqlx::query("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        .execute(&mut *snapshot)
        .await?;
    let guideline_version: i32 =
        sqlx::query_scalar("SELECT guideline_version FROM feedback_tasks WHERE id = $1")
            .bind(t.id)
            .fetch_one(&mut *snapshot)
            .await?;
    let restricted = check_clearance(&mut snapshot, t.id, &ctx.principal.id).await?;
    if let Some(key) = &idem {
        if let Some(result) = earlier_export(&mut snapshot, t.id, &ctx.principal.id, key).await? {
            return Ok((StatusCode::ACCEPTED, Json(result)).into_response());
        }
    }
    let labels = quality::labels(&mut snapshot, t.id).await?;
    let items: Vec<export::Item> = sqlx::query_as(
        "SELECT id, prompt, response_a, response_b, gold FROM feedback_items
          WHERE task_id = $1 ORDER BY seq",
    )
    .bind(t.id)
    .fetch_all(&mut *snapshot)
    .await?;
    let decided = resolutions(&mut snapshot, t.id).await?;
    snapshot.commit().await.map_err(crate::db::DbError::from)?;
    let cfg = &t.config.0;
    let report = quality::report(
        &t.kind,
        cfg,
        items.len() as u64,
        &labels,
        &decided.keys().copied().collect(),
        false,
    );
    let below = cfg.min_agreement > 0.0 && report.alpha.is_some_and(|a| a < cfg.min_agreement);
    if below && !input.override_gate {
        return Err(EvalsError::problem(
            codes::QUALITY_GATE,
            StatusCode::CONFLICT,
            format!(
                "Agreement is {:.2}, below this task's minimum of {:.2}. Resolve disputed items, or a maintainer can override.",
                report.alpha.unwrap_or_default(),
                cfg.min_agreement
            ),
        ));
    }
    let failing = if input.exclude_failing_gold {
        quality::failing_gold(&labels, cfg)
    } else {
        BTreeSet::new()
    };
    let (rows, dropped, contributors) = export::rows(
        t.id,
        &t.kind,
        &items,
        &labels,
        &decided,
        &input.source,
        &failing,
        if input.override_gate { 1 } else { cfg.overlap },
    );
    if rows.is_empty() {
        return Err(field(
            "/source",
            "No item has enough usable labels from this source yet.",
            "Label more items, resolve disputed ones, or pick another source.",
        ));
    }
    let overridden = below
        || rows.iter().any(|row| {
            row["meta"]["source"] != "resolution"
                && row["meta"]["votes"]
                    .as_u64()
                    .is_some_and(|n| n < u64::from(cfg.overlap))
        });
    let versions: BTreeSet<i64> = rows
        .iter()
        .filter_map(|row| row["meta"]["guideline_versions"].as_array())
        .flatten()
        .filter_map(Value::as_i64)
        .collect();
    let schema = export::schema_of(&t.kind);
    let file = label::stage(
        &c.svc.store,
        t.org_id,
        "source",
        "feedback.jsonl",
        export::jsonl(&rows),
    )
    .await
    .map_err(JobsError::from)?;
    let until = labels.iter().map(|l| l.created_at).max();
    let task_text = FeedbackTaskId::from_uuid(t.id).to_string();
    let filters = json!({"minhash_threshold": threshold, "source": input.source, "exclude_failing_gold": input.exclude_failing_gold,
        "min_agreement": cfg.min_agreement, "overlap": cfg.overlap, "override": overridden});
    let provenance = json!({"feedback_task": task_text, "rows": rows.len(), "dropped": dropped,
        "agreement": report.alpha, "guideline_version": guideline_version, "guideline_versions": versions,
        "records_up_to": until.and_then(|u| u.format(&time::format_description::well_known::Rfc3339).ok()),
        "filters": filters});
    let mut tx = c.svc.db.begin().await?;
    // Serialize keyed requests on the feedback task even if they name different datasets.
    sqlx::query("SELECT id FROM feedback_tasks WHERE id = $1 FOR UPDATE")
        .bind(t.id)
        .fetch_one(&mut *tx)
        .await?;
    if restricted {
        check_clearance(&mut tx, t.id, &ctx.principal.id).await?;
    }
    if let Some(key) = &idem {
        if let Some(result) = earlier_export(&mut tx, t.id, &ctx.principal.id, key).await? {
            return Ok((StatusCode::ACCEPTED, Json(result)).into_response());
        }
    }
    let id = crate::modules::datasets::create_generated_version_in(
        &mut tx,
        state,
        ctx,
        &dataset,
        (schema, threshold),
        provenance.clone(),
        vec![file],
    )
    .await?;
    if restricted {
        sqlx::query("UPDATE dataset_versions SET inherited_restricted_pii=true WHERE id=$1")
            .bind(id)
            .execute(&mut *tx)
            .await?;
    }
    let result = ExportView {
        dataset_version_id: DatasetVersionId::from_uuid(id).to_string(),
        schema_id: schema.into(),
        rows: rows.len() as u64,
        dropped,
        agreement: report.alpha,
        overridden,
    };
    sqlx::query(
        "INSERT INTO feedback_exports (id, org_id, task_id, dataset_version_id, filters,
            provenance, created_by, request_key, request_hash, result)
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)",
    )
    .bind(Uuid::now_v7())
    .bind(t.org_id)
    .bind(t.id)
    .bind(id)
    .bind(&filters)
    .bind(&provenance)
    .bind(&ctx.principal.id)
    .bind(idem.as_ref().map(|key| &key.key))
    .bind(idem.as_ref().map(|key| &key.request_sha256))
    .bind(sqlx::types::Json(&result))
    .execute(&mut *tx)
    .await?;
    let org_text = scope::org_text(t.org_id)
        .unwrap_or_else(|| crate::modules::artifacts::LOCAL_ORG.to_owned());
    LineageWriter::link(
        &mut tx,
        &org_text,
        NodeRef::new("dsv", id),
        Relation::LabelledFrom,
        NodeRef::new("fbt", t.id),
    )
    .await?;
    for provider in contributors {
        LineageWriter::link(
            &mut tx,
            &org_text,
            NodeRef::new("dsv", id),
            Relation::GeneratedBy,
            NodeRef {
                kind: crate::modules::providers::PROVIDER_PREFIX,
                id: provider,
            },
        )
        .await?;
    }
    let action = if overridden {
        "feedback.export.override"
    } else {
        "feedback.export"
    };
    audit(
        &mut tx,
        state,
        ctx,
        &t,
        action,
        result.dataset_version_id.clone(),
    )
    .await?;
    tx.commit().await.map_err(crate::db::DbError::from)?;
    Ok((StatusCode::ACCEPTED, Json(result)).into_response())
}

#[utoipa::path(get, path = "/feedback/tasks/{ft}/exports", tag = "feedback", operation_id = "list_feedback_exports",
    params(("ft" = String, Path, description = "Task id, `fbt_…`.")),
    responses((status = 200, description = "The task's exports, newest first.", body = ExportList),
              (status = 404, description = "No such task.", body = crate::error::Problem)))]
async fn list_exports(
    State(state): State<AppState>,
    Extension(c): Extension<Ctx>,
    ctx: RequestContext,
    Path(ft): Path<String>,
) -> Result<Json<ExportList>, EvalsError> {
    let t = load_task(&state, &ctx, &c, &ft, READ).await?;
    let rows: Vec<(Uuid, Value, Value, String, OffsetDateTime)> = sqlx::query_as(
        "SELECT dataset_version_id, filters, provenance, created_by, created_at
           FROM feedback_exports WHERE task_id = $1 ORDER BY created_at DESC LIMIT 100",
    )
    .bind(t.id)
    .fetch_all(c.svc.db.pool())
    .await?;
    Ok(Json(ExportList {
        items: rows
            .into_iter()
            .map(|(dsv, filters, provenance, by, at)| {
                json!({"dataset_version_id": DatasetVersionId::from_uuid(dsv).to_string(),
                       "filters": filters, "provenance": provenance, "created_by": by,
                       "created_at": at.format(&time::format_description::well_known::Rfc3339).ok()})
            })
            .collect(),
    }))
}

fn labeling_view(
    (id, provider, job, state, counts, reason, at, items): (
        Uuid,
        Uuid,
        Option<Uuid>,
        String,
        Value,
        Option<Value>,
        OffsetDateTime,
        i32,
    ),
) -> LabelingView {
    LabelingView {
        id: id.to_string(),
        provider_id: crate::modules::providers::provider_id_text(provider),
        job_id: job.map(|j| mrl_domain::ids::JobId::from_uuid(j).to_string()),
        state,
        counts,
        reason,
        items: u64::try_from(items).unwrap_or(0),
        created_at: at,
    }
}

#[utoipa::path(post, path = "/feedback/tasks/{ft}:label", tag = "feedback", operation_id = "label_feedback_task",
    params(("ft" = String, Path, description = "Task id, `fbt_…`."),
            ("Idempotency-Key" = Option<String>, Header, description = "Reuse this key to retry a labelling run.")),
    request_body = LabelInput,
    responses((status = 202, description = "AI labelling started.", body = LabelingView),
              (status = 403, description = "This queue needs clearance for restricted prompts.", body = crate::error::Problem),
              (status = 404, description = "No such task or provider.", body = crate::error::Problem),
              (status = 409, description = "Accept the provider's notice first (MRL-STATE-390), another run uses the provider (MRL-CONFLICT-392), a team server never runs commands (MRL-STATE-391), or commands need Linux with bubblewrap (MRL-CAP-390).", body = crate::error::Problem),
              (status = 422, description = "Only pairwise tasks, and only pairs without a label from this provider (MRL-VAL-391).", body = crate::error::Problem)))]
async fn label_task(
    state: &AppState,
    c: &Ctx,
    ctx: &RequestContext,
    ft: &str,
    headers: &HeaderMap,
    raw: &Bytes,
) -> Result<Response, EvalsError> {
    let t = load_task(state, ctx, c, ft, MANAGE).await?;
    let input: LabelInput = read_body(raw)?;
    let p = providers::load(state, ctx, &c.svc.db, &input.provider_id, providers::READ).await?;
    if p.project_id != t.project_id || p.org_id != t.org_id {
        return Err(JobsError::not_found("provider").into());
    }
    if t.kind != "pairwise" {
        return Err(field(
            "/provider_id",
            "AI judges label pairwise tasks only.",
            "Use a pairwise task.",
        ));
    }
    let request = Request::new(t.id, &ctx.principal.id, "label", t.id, headers, &input);
    let accepted =
        providers::require_notices(&c.svc.db, &p, "ai_labels", &ctx.principal.id).await?;
    let command = p.kind == "custom_command";
    if command && c.svc.mode == Mode::Team {
        return Err(EvalsError::problem(
            codes::COMMAND_SOLO_ONLY,
            StatusCode::CONFLICT,
            "A team server never runs people's own commands. Use the desktop app, or an API provider.",
        ));
    }
    if command && !crate::modules::providers::command::Runner::available() {
        return Err(EvalsError::problem(
            codes::COMMAND_NEEDS_SANDBOX,
            StatusCode::CONFLICT,
            "Custom commands need Linux with bubblewrap, which isn't available here. Use an API or local provider.",
        ));
    }
    let placement = if command {
        if input.node_id.is_some() {
            return Err(field(
                "/node_id",
                "Custom commands run on this desktop.",
                "Remove the machine selection.",
            ));
        }
        None
    } else {
        let node = crate::modules::providers::work::selected_node(
            state,
            &c.svc.db,
            ctx,
            t.org_id,
            input.node_id.as_deref(),
        )
        .await?;
        let (provider, grants) =
            crate::modules::providers::work::provider_inputs(&c.svc.db, &p, c.svc.mode).await?;
        Some((node, provider, grants))
    };
    let id = Uuid::now_v7();
    let mut tx = c.svc.db.begin().await?;
    providers::lock_live(&mut tx, &p).await?;
    let (current, guideline_version): (String, i32) = sqlx::query_as(
        "SELECT state, guideline_version FROM feedback_tasks WHERE id = $1 FOR NO KEY UPDATE",
    )
    .bind(t.id)
    .fetch_one(&mut *tx)
    .await?;
    check_clearance(&mut tx, t.id, &ctx.principal.id).await?;
    if let Some(result) = request.earlier::<LabelingView>(&mut tx).await? {
        return Ok((StatusCode::ACCEPTED, [(REPLAYED, "true")], Json(result)).into_response());
    }
    if current != "OPEN" {
        return Err(not_open());
    }
    // Claim the busy slot before selecting pairs. A previous run may commit its votes
    // while this INSERT waits. The next statement sees those votes under READ COMMITTED.
    let made = sqlx::query(
        "INSERT INTO feedback_labelings (id, org_id, task_id, provider_id, state, created_by, item_ids, guideline_version, provider_revision)
         VALUES ($1, $2, $3, $4, 'RUNNING', $5, '{}', $6, $7)",
    )
    .bind(id)
    .bind(t.org_id)
    .bind(t.id)
    .bind(p.id)
    .bind(&ctx.principal.id)
    .bind(guideline_version)
    .bind(p.limits_revision)
    .execute(&mut *tx)
    .await;
    match made {
        Err(sqlx::Error::Database(d)) if d.constraint() == Some("feedback_labelings_busy") => {
            return Err(EvalsError::problem(
                codes::PROVIDER_BUSY,
                StatusCode::CONFLICT,
                "Another labelling run uses this provider. Wait for it to finish.",
            ));
        }
        other => {
            other?;
        }
    }
    let items = label::pending(&mut tx, t.id, p.id, label::MAX_ITEMS as i64).await?;
    if items.is_empty() {
        return Err(field(
            "/provider_id",
            "Every pair already has a label from this provider.",
            "Add items, or use another provider.",
        ));
    }
    let job = match placement {
        None => None,
        Some((node, provider, grants)) => Some(
            builtin::submit(
                &mut tx,
                BuiltinJob {
                    org_id: t.org_id,
                    project_id: t.project_id,
                    kind: label::KIND.into(),
                    task: label::TASK.into(),
                    inputs: json!({"provider": provider,
                        "template": super::judge::TEMPLATE,
                        "template_version": super::judge::TEMPLATE_VERSION,
                        "max_tokens": label::MAX_TOKENS}),
                    files: vec![label::stage(&c.svc.store, t.org_id, "items", "items.jsonl",
                        label::items_file(&items)).await.map_err(JobsError::from)?],
                    subject: json!({"feedback_task_id": FeedbackTaskId::from_uuid(t.id).to_string()}),
                    created_by: ctx.principal.id.clone(),
                    grants,
                    node_id: Some(node),
                },
            )
            .await?
            .id,
        ),
    };
    let created_at = sqlx::query_scalar("UPDATE feedback_labelings SET job_id = $2, item_ids = $3 WHERE id = $1 RETURNING created_at")
        .bind(id)
        .bind(job)
        .bind(items.iter().map(|i| i.id).collect::<Vec<_>>())
        .fetch_one(&mut *tx)
        .await?;
    providers::record_use(
        &mut tx,
        &p,
        "ai_labels",
        job,
        Some(t.id),
        &accepted,
        &ctx.principal.id,
    )
    .await?;
    audit(
        &mut tx,
        state,
        ctx,
        &t,
        "feedback.label",
        crate::modules::providers::provider_id_text(p.id),
    )
    .await?;
    let result = labeling_view((
        id,
        p.id,
        job,
        "RUNNING".into(),
        json!({}),
        None,
        created_at,
        items.len() as i32,
    ));
    request.save(&mut tx, &result).await?;
    tx.commit().await.map_err(crate::db::DbError::from)?;
    Ok((StatusCode::ACCEPTED, Json(result)).into_response())
}

#[utoipa::path(get, path = "/feedback/tasks/{ft}/labelings", tag = "feedback", operation_id = "list_feedback_labelings",
    params(("ft" = String, Path, description = "Task id, `fbt_…`.")),
    responses((status = 200, description = "AI labelling runs, newest first.", body = LabelingList),
              (status = 404, description = "No such task.", body = crate::error::Problem)))]
async fn list_labelings(
    State(state): State<AppState>,
    Extension(c): Extension<Ctx>,
    ctx: RequestContext,
    Path(ft): Path<String>,
) -> Result<Json<LabelingList>, EvalsError> {
    let t = load_task(&state, &ctx, &c, &ft, READ).await?;
    #[allow(clippy::type_complexity)]
    let rows: Vec<(
        Uuid,
        Uuid,
        Option<Uuid>,
        String,
        Value,
        Option<Value>,
        OffsetDateTime,
        i32,
    )> = sqlx::query_as(
        "SELECT id, provider_id, job_id, state, counts, reason, created_at, cardinality(item_ids)
               FROM feedback_labelings WHERE task_id = $1 ORDER BY created_at DESC LIMIT 50",
    )
    .bind(t.id)
    .fetch_all(c.svc.db.pool())
    .await?;
    Ok(Json(LabelingList {
        items: rows.into_iter().map(labeling_view).collect(),
    }))
}
