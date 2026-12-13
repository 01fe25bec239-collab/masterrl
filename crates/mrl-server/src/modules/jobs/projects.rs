//! Which org owns a project. Runs, jobs and experiments are stored under their project's
//! org, whoever asks (the solo launch secret, a person, a project-bound token).
//!
//! P16 owns projects, so it registers the lookup: one line inside
//! `// <mrl:project-directory>` in [`Projects::registered`]. P17 never reads P16's tables.
//! With nothing registered (P17 on its own), a request acts in the caller's org.
//!
//! [`RehomeLocalRows`] runs at startup: rows stored under the nil org (by a solo build
//! without a directory) move to their project's org once a directory can say which.
//! Projects linked by a parent run move together in one transaction; a local experiment
//! whose name the org already uses gets a fixed new name, keeping its id and metadata, and
//! a local run whose key conflicts keeps its original request replayable.

use super::error::JobsError;
use super::scope;
use crate::db::Db;
use crate::modules::artifacts::ArtifactStore;
use crate::seams::{RequestContext, SeamError, StartupStep};
use async_trait::async_trait;
use mrl_domain::ids::{OrgId, ProjectId};
use std::sync::Arc;
use uuid::Uuid;

/// Answers which org owns a project (P16 implements it).
#[async_trait]
pub trait ProjectDirectory: Send + Sync {
    /// The org that owns `project`, or `None` when no such project exists.
    async fn owner(&self, project: ProjectId) -> Result<Option<OrgId>, SeamError>;
}

/// The registered [`ProjectDirectory`], if any.
#[derive(Clone, Default)]
pub struct Projects(Option<Arc<dyn ProjectDirectory>>);

impl Projects {
    /// The directory this build registers.
    pub fn registered(db: &Db) -> Self {
        let found: Vec<Arc<dyn ProjectDirectory>> = vec![
            // <mrl:project-directory> P16's lookup goes right below this line.
            Arc::new(crate::modules::tenancy::Directory(db.clone())),
        ];
        Self(found.into_iter().next())
    }

    /// Exactly this directory (tests use this).
    pub fn with(directory: Arc<dyn ProjectDirectory>) -> Self {
        Self(Some(directory))
    }

    /// The org a request on `project` acts in: the project's owner (a missing project is
    /// 404), or the caller's org when no directory is registered.
    pub async fn org_for(
        &self,
        ctx: &RequestContext,
        project: ProjectId,
    ) -> Result<Uuid, JobsError> {
        match &self.0 {
            None => scope::tenant(ctx),
            Some(d) => d
                .owner(project)
                .await?
                .map(|o| o.as_uuid())
                .ok_or_else(|| JobsError::not_found("project")),
        }
    }
}

/// Startup step: moves nil-org rows to their project's org (see the module docs).
pub struct RehomeLocalRows {
    db: Db,
    projects: Projects,
    artifacts: Option<Arc<ArtifactStore>>,
}

impl RehomeLocalRows {
    /// The step for `db` and `projects`.
    pub fn new(db: Db, projects: Projects) -> Self {
        Self {
            db,
            projects,
            artifacts: None,
        }
    }

    /// Storage used to copy local model objects into the destination org.
    pub fn with_artifacts(mut self, artifacts: Option<Arc<ArtifactStore>>) -> Self {
        self.artifacts = artifacts;
        self
    }

    /// Moves every nil-org row of `projects` to `org` in one transaction, so runs linked
    /// across these projects (parent and child) move together.
    async fn rehome(&self, org: Uuid, projects: &[Uuid]) -> Result<(), sqlx::Error> {
        let mut tx = self.db.pool().begin().await?;
        // The (org_id, id) foreign keys are checked at commit, when every row has moved.
        sqlx::query("SET CONSTRAINTS ALL DEFERRED")
            .execute(&mut *tx)
            .await?;
        // Keep candidate names free until the move commits, even with an active replica.
        sqlx::query("LOCK TABLE experiments IN SHARE ROW EXCLUSIVE MODE")
            .execute(&mut *tx)
            .await?;
        Self::rename_dup_experiments(&mut tx, org, projects).await?;
        for sql in [
            "UPDATE experiments SET org_id = $1 WHERE org_id = $3 AND project_id = ANY($2)",
            // Job transitions lock the job before mirroring the run.
            "UPDATE jobs SET org_id = $1 WHERE org_id = $3 AND project_id = ANY($2)",
            // Reserve an internal key (spaces are invalid on the wire). Keep the original
            // key and fingerprint so either accepted request can still be replayed.
            "UPDATE runs dup \
                SET legacy_submit_key = dup.submit_key, submit_key = 'legacy ' || dup.id::text \
               FROM runs keep \
              WHERE dup.org_id = $3 AND dup.project_id = ANY($2) AND keep.org_id = $1 \
                AND keep.created_by = dup.created_by AND keep.submit_key = dup.submit_key",
            "UPDATE runs SET org_id = $1 WHERE org_id = $3 AND project_id = ANY($2)",
            "UPDATE run_configs SET org_id = $1 WHERE org_id = $3 \
               AND run_id IN (SELECT id FROM runs WHERE project_id = ANY($2))",
            "UPDATE job_attempts SET org_id = $1 WHERE org_id = $3 \
               AND job_id IN (SELECT id FROM jobs WHERE project_id = ANY($2))",
            "UPDATE attempt_placements SET org_id = $1 WHERE org_id = $3 AND attempt_id IN \
               (SELECT a.id FROM job_attempts a JOIN jobs j ON j.id = a.job_id \
                WHERE j.project_id = ANY($2))",
            // The retained job and attempt events (the timeline) follow their rows.
            "UPDATE outbox_events SET org_id = $1 WHERE org_id = $3 AND ( \
               (aggregate_kind = 'job' AND aggregate_id IN \
                  (SELECT id FROM jobs WHERE project_id = ANY($2))) OR \
               (aggregate_kind = 'attempt' AND aggregate_id IN \
                  (SELECT a.id FROM job_attempts a JOIN jobs j ON j.id = a.job_id \
                   WHERE j.project_id = ANY($2))))",
            // Later parts' project-scoped rows ($1 team org, $2 projects, $3 nil org).
            // <mrl:rehome P26> P26 statements go right below this line.
            "UPDATE models SET org_id = $1 WHERE org_id = $3 AND project_id = ANY($2)",
            "UPDATE model_versions SET org_id = $1 WHERE org_id = $3 AND project_id = ANY($2)",
            "UPDATE model_files SET org_id = $1 WHERE org_id = $3 AND model_version_id IN \
               (SELECT id FROM model_versions WHERE project_id = ANY($2))",
            "UPDATE license_acknowledgements SET org_id = $1 WHERE org_id = $3 AND project_id = ANY($2)",
            "UPDATE model_submission_keys SET org_id = $1 WHERE org_id = $3 AND project_id = ANY($2)
               AND NOT EXISTS (SELECT 1 FROM model_submission_keys keep
                   WHERE keep.org_id = $1 AND keep.project_id = model_submission_keys.project_id
                     AND keep.principal_id = model_submission_keys.principal_id
                     AND keep.key = model_submission_keys.key)",
            // <mrl:rehome P27> P27 statements go right below this line.
            // <mrl:rehome P28> P28 statements go right below this line.
            "UPDATE resource_estimates SET org_id = $1 WHERE org_id = $3 AND project_id = ANY($2)",
            // <mrl:rehome P29> P29 statements go right below this line.
            // <mrl:rehome P31> P31 statements go right below this line.
            // <mrl:rehome P32> P32 statements go right below this line.
            "UPDATE eval_suites SET org_id = $1 WHERE org_id = $3 AND project_id = ANY($2)",
            "UPDATE eval_suite_versions SET org_id = $1 WHERE org_id = $3 AND project_id = ANY($2)",
            "UPDATE evaluations SET org_id = $1 WHERE org_id = $3 AND project_id = ANY($2)",
            "UPDATE evaluation_results SET org_id = $1 WHERE org_id = $3 AND evaluation_id IN \
               (SELECT id FROM evaluations WHERE project_id = ANY($2))",
            "UPDATE evaluation_samples SET org_id = $1 WHERE org_id = $3 AND evaluation_id IN \
               (SELECT id FROM evaluations WHERE project_id = ANY($2))",
            "UPDATE benchmarks SET org_id = $1 WHERE org_id = $3 AND project_id = ANY($2)",
            "UPDATE benchmark_versions SET org_id = $1 WHERE org_id = $3 AND project_id = ANY($2)",
            "UPDATE benchmark_contamination SET org_id = $1 WHERE org_id = $3 AND benchmark_version_id IN \
               (SELECT id FROM benchmark_versions WHERE project_id = ANY($2))",
            "UPDATE benchmark_previews SET org_id = $1 WHERE org_id = $3 AND project_id = ANY($2)",
            "UPDATE promotion_policies SET org_id = $1 WHERE org_id = $3 AND project_id = ANY($2)",
            "UPDATE promotions SET org_id = $1 WHERE org_id = $3 AND project_id = ANY($2)",
            "UPDATE promotion_approvals SET org_id = $1 WHERE org_id = $3 AND promotion_id IN \
               (SELECT id FROM promotions WHERE project_id = ANY($2))",
            "UPDATE mirror_deliveries SET org_id = $1 WHERE org_id = $3 AND evaluation_id IN \
               (SELECT id FROM evaluations WHERE project_id = ANY($2))",
            // <mrl:rehome P33> P33 statements go right below this line.
            // <mrl:rehome P34> P34 statements go right below this line.
            // <mrl:rehome P35> P35 statements go right below this line.
            // <mrl:rehome P36> P36 statements go right below this line.
            // <mrl:rehome P37> P37 statements go right below this line.
            "UPDATE outbox_events SET org_id = $1 WHERE org_id = $3 AND aggregate_kind = 'alert' AND \
               type IN ('guardian.alert.raised', 'safety.alert.raised', 'safety.alert.resolved') AND \
               aggregate_id IN (SELECT id FROM alerts WHERE org_id = $3 AND scope_kind = 'run' \
                                 AND project_id = ANY($2))",
            "UPDATE alerts SET org_id = $1 WHERE org_id = $3 AND scope_kind = 'run' AND \
               project_id = ANY($2) AND (dedup_key LIKE 'safety:%' OR (source = 'node' AND \
                split_part(dedup_key, ':', 2) = scope_id::text))",
            // <mrl:rehome P38> P38 statements go right below this line.
            // <mrl:rehome P39> P39 statements go right below this line.
            "UPDATE feedback_tasks SET org_id = $1 WHERE org_id = $3 AND project_id = ANY($2)",
            "UPDATE annotation_guidelines SET org_id = $1 WHERE org_id = $3
               AND task_id IN (SELECT id FROM feedback_tasks WHERE project_id = ANY($2))",
            "UPDATE feedback_items SET org_id = $1 WHERE org_id = $3
               AND task_id IN (SELECT id FROM feedback_tasks WHERE project_id = ANY($2))",
            "UPDATE feedback_assignments SET org_id = $1 WHERE org_id = $3
               AND task_id IN (SELECT id FROM feedback_tasks WHERE project_id = ANY($2))",
            "UPDATE feedback_records SET org_id = $1 WHERE org_id = $3
               AND task_id IN (SELECT id FROM feedback_tasks WHERE project_id = ANY($2))",
            "UPDATE feedback_resolutions SET org_id = $1 WHERE org_id = $3
               AND task_id IN (SELECT id FROM feedback_tasks WHERE project_id = ANY($2))",
            "UPDATE feedback_exports SET org_id = $1 WHERE org_id = $3
               AND task_id IN (SELECT id FROM feedback_tasks WHERE project_id = ANY($2))",
            "UPDATE feedback_labelings SET org_id = $1 WHERE org_id = $3
               AND task_id IN (SELECT id FROM feedback_tasks WHERE project_id = ANY($2))",
            "UPDATE ai_providers SET org_id = $1 WHERE org_id = $3 AND project_id = ANY($2)",
            "UPDATE provider_notice_acks SET org_id = $1 WHERE org_id = $3 AND project_id = ANY($2)",
            "UPDATE provider_uses SET org_id = $1 WHERE org_id = $3 AND project_id = ANY($2)",
            // <mrl:rehome P40> P40 statements go right below this line.
            // <mrl:rehome P41> P41 statements go right below this line.
            // <mrl:rehome P42> P42 statements go right below this line.
            // <mrl:rehome P43> P43 statements go right below this line.
            // <mrl:rehome P44> P44 statements go right below this line.
            // <mrl:rehome P45> P45 statements go right below this line.
            // <mrl:rehome P46> P46 statements go right below this line.
            // <mrl:rehome P47> P47 statements go right below this line.
            // <mrl:rehome P48> P48 statements go right below this line.
            // <mrl:rehome P49> P49 statements go right below this line.
            // <mrl:rehome P50> P50 statements go right below this line.
        ] {
            sqlx::query(sql)
                .bind(org)
                .bind(projects)
                .bind(Uuid::nil())
                .execute(&mut *tx)
                .await?;
        }
        crate::modules::models::rehome::copy_blobs(
            &mut tx,
            self.artifacts.as_deref(),
            org,
            projects,
        )
        .await?;
        tx.commit().await
    }

    async fn rename_dup_experiments(
        tx: &mut crate::Tx,
        org: Uuid,
        projects: &[Uuid],
    ) -> Result<(), sqlx::Error> {
        let nil = Uuid::nil();
        let duplicates: Vec<(Uuid, Uuid, String)> = sqlx::query_as(
            "SELECT dup.id, dup.project_id, dup.name FROM experiments dup \
             JOIN experiments keep ON keep.org_id = $1 AND keep.project_id = dup.project_id \
               AND keep.name = dup.name \
             WHERE dup.org_id = $2 AND dup.project_id = ANY($3) ORDER BY dup.id",
        )
        .bind(org)
        .bind(nil)
        .bind(projects)
        .fetch_all(&mut **tx)
        .await?;
        for (id, project, name) in duplicates {
            let id_text = id.simple().to_string();
            for n in 0u64.. {
                let suffix = if n == 0 {
                    format!(" (local {})", &id_text[24..])
                } else {
                    format!(" (local {id_text}-{n})")
                };
                let prefix: String = name.chars().take(200 - suffix.len()).collect();
                let candidate = format!("{prefix}{suffix}");
                let updated = sqlx::query(
                    "UPDATE experiments SET name = $1, version = version + 1, updated_at = now() \
                     WHERE id = $2 AND NOT EXISTS (SELECT 1 FROM experiments \
                       WHERE org_id IN ($3, $4) AND project_id = $5 AND name = $1)",
                )
                .bind(candidate)
                .bind(id)
                .bind(nil)
                .bind(org)
                .bind(project)
                .execute(&mut **tx)
                .await?;
                if updated.rows_affected() == 1 {
                    break;
                }
            }
        }
        Ok(())
    }
}

/// Groups `projects` so that projects linked by a parent run are in the same group.
// ponytail: relabels groups on every merge (quadratic); fine for the few local projects.
fn linked_groups(projects: &[Uuid], links: &[(Uuid, Uuid)]) -> Vec<Vec<Uuid>> {
    let mut group: std::collections::BTreeMap<Uuid, usize> =
        projects.iter().enumerate().map(|(i, p)| (*p, i)).collect();
    for (a, b) in links {
        let (Some(&ga), Some(&gb)) = (group.get(a), group.get(b)) else {
            continue;
        };
        if ga != gb {
            for g in group.values_mut() {
                if *g == gb {
                    *g = ga;
                }
            }
        }
    }
    let mut out: std::collections::BTreeMap<usize, Vec<Uuid>> = Default::default();
    for (p, g) in group {
        out.entry(g).or_default().push(p);
    }
    out.into_values().collect()
}

#[async_trait]
impl StartupStep for RehomeLocalRows {
    fn name(&self) -> &str {
        "runs-rehome"
    }

    async fn run(&self) -> Result<(), SeamError> {
        let Some(directory) = &self.projects.0 else {
            return Ok(());
        };
        let fail = |e: sqlx::Error| SeamError::new("runs-rehome", e.to_string());
        let projects: Vec<Uuid> = sqlx::query_scalar(
            "SELECT project_id FROM experiments WHERE org_id = $1 \
             UNION SELECT project_id FROM runs WHERE org_id = $1 \
             UNION SELECT project_id FROM jobs WHERE org_id = $1 \
             UNION SELECT project_id FROM models WHERE org_id = $1 \
             UNION SELECT v.project_id FROM model_versions v JOIN model_files f ON f.model_version_id = v.id \
               WHERE f.object_key LIKE 'orgs/local/blobs/sha256/%'",
        )
        .bind(Uuid::nil())
        .fetch_all(self.db.pool())
        .await
        .map_err(fail)?;
        // Projects linked by a parent run must move together, so each group moves in one
        // transaction. A group with a project the directory doesn't know, or spanning two
        // orgs, can't keep its links and is left as it is (logged); other groups still move.
        let links: Vec<(Uuid, Uuid)> = sqlx::query_as(
            "SELECT DISTINCT c.project_id, p.project_id FROM runs c \
               JOIN runs p ON p.id = c.parent_run_id \
              WHERE c.org_id = $1 AND c.project_id <> p.project_id",
        )
        .bind(Uuid::nil())
        .fetch_all(self.db.pool())
        .await
        .map_err(fail)?;
        let mut owners = std::collections::BTreeMap::new();
        for project in &projects {
            owners.insert(
                *project,
                directory.owner(ProjectId::from_uuid(*project)).await?,
            );
        }
        for group in linked_groups(&projects, &links) {
            let orgs: std::collections::BTreeSet<Option<OrgId>> = group
                .iter()
                .map(|p| owners.get(p).copied().flatten())
                .collect();
            let names: Vec<String> = group
                .iter()
                .map(|p| ProjectId::from_uuid(*p).to_string())
                .collect();
            let org = match orgs.into_iter().collect::<Vec<_>>().as_slice() {
                [Some(org)] => *org,
                _ => {
                    tracing::warn!(projects = ?names, "local runs are linked to a project that is missing or in another org; left as they are");
                    continue;
                }
            };
            // A group that can't move is logged and left as it is, rather than stopping
            // the server; the next start tries again.
            if let Err(e) = self.rehome(org.as_uuid(), &group).await {
                tracing::error!(%org, projects = ?names, error = %e, "could not move local runs to their project's org");
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linked_projects_group_together() {
        let [a, b, c, d] = [1u128, 2, 3, 4].map(Uuid::from_u128);
        let groups = linked_groups(&[a, b, c, d], &[(a, c), (c, d)]);
        assert_eq!(groups, vec![vec![a, c, d], vec![b]]);
        assert_eq!(linked_groups(&[a, b], &[]), vec![vec![a], vec![b]]);
        // Links to projects with no local rows are ignored.
        assert_eq!(linked_groups(&[a], &[(a, b)]), vec![vec![a]]);
    }
}
