//! Stage a frozen teacher for logit distillation. Only registry files from
//! the run's own project may become inputs to the worker.
use crate::modules::{
    artifacts::InputFile,
    jobs::{AttemptRow, JobRow},
    models::{gates, store},
    scheduler::pipeline::{LaunchContributor, LaunchError, LaunchPlan, Placement},
};
use mrl_domain::{failure::FailureClass, ids::ModelVersionId};
use serde_json::Value;

/// A second full model for single-machine TRL jobs.
pub(crate) struct TeacherInputs(pub(crate) crate::Db);

fn unavailable() -> LaunchError {
    LaunchError::Fail(
        FailureClass::UserConfig,
        "Choose a ready, licensed full teacher in this project.".into(),
    )
}

fn transient(error: impl std::fmt::Display) -> LaunchError {
    LaunchError::Transient(format!("Could not read the teacher model: {error}"))
}

#[async_trait::async_trait]
impl LaunchContributor for TeacherInputs {
    fn name(&self) -> &'static str {
        "teacher_inputs"
    }

    async fn contribute(
        &self,
        job: &JobRow,
        _attempt: &AttemptRow,
        _placement: &Placement,
        plan: &mut LaunchPlan,
    ) -> Result<(), LaunchError> {
        if plan.launch.engine_name != "trl"
            || (job.run_id.is_none() && !crate::modules::jobs::is_probe(job))
        {
            return Ok(());
        }
        let mut spec: Value =
            serde_json::from_str(&plan.launch.job_spec_json).map_err(|_| unavailable())?;
        if spec["algorithm"] != "distill_logit" {
            return Ok(());
        }
        let id = spec["common"]["teacher_model_version_id"]
            .as_str()
            .and_then(|v| v.parse::<ModelVersionId>().ok())
            .ok_or_else(unavailable)?;
        let v = gates::ready_in(&self.0, job.org_id, job.project_id, id.as_uuid())
            .await
            .map_err(transient)?
            .filter(|v| {
                v.kind.as_deref() == Some("full_weights")
                    && v.quantization.is_none()
                    && !v.requires_remote_code
            })
            .ok_or_else(unavailable)?;
        let accepted = store::acknowledged(&self.0, job.project_id, v.model_id)
            .await
            .map_err(transient)?;
        let digest = v.weights_sha256.as_ref().ok_or_else(unavailable)?;
        if !v
            .license_sha256
            .as_ref()
            .is_some_and(|h| accepted.contains(h))
            || plan.inputs.iter().any(|i| i.name == "teacher")
        {
            return Err(unavailable());
        }
        let files = store::files(&self.0, v.id).await.map_err(transient)?;
        let mut conn = self.0.pool().acquire().await.map_err(transient)?;
        if files.is_empty()
            || !gates::source_eligible(&mut conn, &v)
                .await
                .map_err(transient)?
        {
            return Err(unavailable());
        }
        for f in files {
            plan.inputs.push(InputFile {
                name: "teacher".into(),
                key: f.object_key,
                sha256: store::hex(&f.sha256),
                size: u64::try_from(f.size_bytes).map_err(|_| unavailable())?,
                local_path: format!("teacher/{}", f.path),
            });
        }
        spec["teacher_model_sha256"] = Value::from(store::hex(digest));
        plan.launch.job_spec_json = spec.to_string();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::modules::providers::notices;
    #[test]
    fn closed_teacher_requires_distillation_notice() {
        assert_eq!(
            notices::required("openai_compatible", false, "teacher_outputs"),
            [notices::DISTILLATION]
        );
        assert!(notices::required("openai_compatible", true, "teacher_outputs").is_empty());
        assert!(notices::text(notices::DISTILLATION).is_some());
    }
}
