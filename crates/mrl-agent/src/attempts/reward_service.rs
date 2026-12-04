//! Supervise the pinned reward beside the trainer, in P29's reward sandbox.

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Duration;

use crate::attempts::spec::RuntimeSpec;
use crate::attempts::{error::AttemptError, record::AttemptRecord, AttemptSpec};
use crate::envs::{builtin, Materialized, WorkerCommand};
use crate::sandbox::profiles::reward::{self, Outcome, RewardExecLaunch};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use super::{Early, Runner};

/// A cancellation guard also covers early launch errors and runner shutdown.
#[derive(Default)]
pub(super) struct RewardService {
    socket: Option<PathBuf>,
    task: Option<JoinHandle<Outcome>>,
    cancel: CancellationToken,
    outcome: Option<Outcome>,
}

impl Drop for RewardService {
    fn drop(&mut self) {
        self.cancel.cancel();
    }
}

/// Read evidence left by the host-side keeper if the supervisor stopped first.
pub(in crate::attempts) fn saved_violation(
    job_dir: &std::path::Path,
    rec: &AttemptRecord,
) -> Option<Outcome> {
    if !RewardService::required(&rec.spec) {
        return None;
    }
    let name = format!("{}-reward", &super::attempt_token(&rec.nonce)[..16]);
    let status = std::fs::read_to_string(reward::launcher_status(job_dir, &name)).ok()?;
    (status.trim().parse::<i32>().ok()? == 128 + crate::sandbox::profiles::SIGSYS)
        .then(|| Outcome::Violation("the reward sandbox stopped the program".into()))
}

const BUILD_BUNDLE: &str = r#"
import json
import sys
from pathlib import Path
from mrl_rewards.server_bundle import assemble, python_paths

policy, code, dest = sys.argv[1:]
assemble(json.loads(Path(policy).read_text()), Path(code) if code else None, Path(dest))
print(json.dumps([str(p) for p in python_paths()]))
"#;

fn invalid(message: &str) -> AttemptError {
    AttemptError::Spec(message.into())
}

fn host_runtime_ref() -> String {
    format!("uv:sha256:{}", builtin::lock_hash())
}

/// Materialize the host-only reward runtime during cancellable attempt preparation.
pub(super) fn host_runtime(
    spec: &AttemptSpec,
    state: &std::path::Path,
) -> Result<Option<RuntimeSpec>, AttemptError> {
    if !RewardService::required(spec)
        || !spec
            .roles
            .iter()
            .any(|r| r.primary && r.runtime_ref.starts_with("oci:"))
    {
        return Ok(None);
    }
    Ok(Some(RuntimeSpec {
        runtime_ref: host_runtime_ref(),
        project: builtin::project(state, &builtin::lock_hash())?,
        package: None,
    }))
}

impl RewardService {
    /// Start only on the node that owns a TRAIN attempt's primary worker.
    pub(super) async fn launch(
        runner: &mut Runner,
        envs: &HashMap<String, Materialized>,
    ) -> Result<(), Early> {
        Self::start(runner, envs).await.map_err(Early::Failed)
    }

    async fn start(
        runner: &mut Runner,
        envs: &HashMap<String, Materialized>,
    ) -> Result<(), AttemptError> {
        let spec = &runner.rec.spec;
        let pin = &spec.job_spec["reward"];
        if !Self::required(spec) {
            return Ok(());
        }
        let workers = spec.workers();
        let Some((role_id, role, _)) = workers.iter().find(|(_, _, primary)| *primary) else {
            return Ok(());
        };
        let version = pin["version_id"]
            .as_str()
            .filter(|id| {
                id.strip_prefix("rwdv_").is_some_and(|body| {
                    body.len() == 26
                        && body.as_bytes()[0] <= b'7'
                        && body
                            .bytes()
                            .all(|b| b"0123456789ABCDEFGHJKMNPQRSTVWXYZ".contains(&b))
                })
            })
            .ok_or_else(|| invalid("The pinned reward version is invalid."))?;
        let tier2 = match pin["sandbox_tier"].as_str() {
            Some("standard") => false,
            Some("code_exec") => true,
            _ => return Err(invalid("The pinned reward sandbox is invalid.")),
        };
        let user_code = match pin["code_dir"].as_str() {
            None if pin["code_dir"].is_null() => false,
            Some("reward/code") => true,
            _ => return Err(invalid("The pinned reward code folder is invalid.")),
        };
        let mat = envs
            .get(&role.runtime_ref)
            .ok_or_else(|| invalid("The reward service has no prepared runtime."))?;
        let WorkerCommand::Process { program } = (match &mat.worker {
            worker @ WorkerCommand::Process { .. } => worker,
            WorkerCommand::Container { .. } => {
                &envs
                    .get(&host_runtime_ref())
                    .ok_or_else(|| invalid("The trainer's host reward runtime was not prepared."))?
                    .worker
            }
        }) else {
            return Err(invalid("The host reward runtime is not a process."));
        };
        let bin = program
            .parent()
            .ok_or_else(|| invalid("The trainer program has no runtime folder."))?;
        let runtime_err = |reason: String| AttemptError::EnvInstall {
            runtime_ref: role.runtime_ref.clone(),
            reason,
        };
        let backend =
            crate::sandbox::select(&runner.sh.ctx.config.sandbox).map_err(AttemptError::Agent)?;
        if (user_code || tier2) && (!backend.isolates() || backend.name() != "bubblewrap") {
            return Err(invalid("This reward needs the Linux bubblewrap sandbox."));
        }
        let socket_dir = runner
            .rec
            .socket
            .parent()
            .ok_or_else(|| invalid("The worker socket has no parent folder."))?
            .join("r");
        let job_dir = &runner.job_dir;
        let bundle = job_dir.join("reward-bundle");
        let policy = job_dir.join("reward-policy.json");
        if !pin["policy"].is_object() {
            return Err(invalid("The pinned reward has no policy."));
        }
        let code = super::inputs_dir(job_dir).join("reward").join("code");
        let code = if user_code {
            if !code.is_dir() {
                return Err(invalid("The pinned reward code was not staged."));
            }
            code
        } else {
            PathBuf::new()
        };
        std::fs::create_dir_all(&socket_dir)
            .map_err(|e| crate::AgentError::state(&socket_dir, e))?;
        crate::state::atomic_write(&policy, pin["policy"].to_string().as_bytes())
            .map_err(|e| crate::AgentError::state(&policy, e))?;
        let mut command = tokio::process::Command::new(bin.join("python"));
        command
            .kill_on_drop(true)
            .env_clear()
            .args(["-I", "-c", BUILD_BUNDLE])
            .arg(&policy)
            .arg(code)
            .arg(&bundle);
        let output = tokio::time::timeout(Duration::from_secs(15), command.output())
            .await
            .map_err(|_| runtime_err("The reward bundle preparation timed out.".into()))?
            .map_err(|e| runtime_err(format!("The reward runtime could not start ({e}).")))?;
        if !output.status.success() {
            return Err(invalid("The pinned reward bundle could not be prepared."));
        }
        let read_paths = serde_json::from_slice(&output.stdout)
            .map_err(|_| invalid("The reward runtime did not report its Python folders."))?;
        let launch = RewardExecLaunch {
            name: format!("{}-reward", &super::attempt_token(&runner.rec.nonce)[..16]),
            job_dir: job_dir.clone(),
            program: bin.join("mrl-reward-sandboxed"),
            read_paths,
            bundle,
            socket_dir,
            reward_version_id: version.into(),
            nonce: crate::worker_server::role_nonce(&runner.rec.nonce, role_id, workers.len()),
            limits: spec.limits,
            user_code,
            tier2,
            attempt_token: Some(super::attempt_token(&runner.rec.nonce)),
        };
        let executor = runner.sh.ctx.executor.clone();
        let service = &mut runner.reward_service;
        let cancel = service.cancel.clone();
        service.socket = Some(launch.socket());
        service.task = Some(tokio::spawn(async move {
            let outcome =
                reward::supervise(executor.as_ref(), backend.as_ref(), &launch, cancel, |_| {})
                    .await
                    .unwrap_or_else(|error| Outcome::GaveUp {
                        crashes: 0,
                        last: error.to_string(),
                    });
            let _ = std::fs::remove_dir_all(&launch.socket_dir);
            outcome
        }));
        Ok(())
    }

    /// The attempt's private socket path, or empty when no reward is pinned.
    pub(super) fn socket(&self) -> String {
        self.socket
            .as_ref()
            .map_or_else(String::new, |path| path.display().to_string())
    }

    fn required(spec: &AttemptSpec) -> bool {
        spec.trains()
            && !spec.job_spec["reward"].is_null()
            && spec.workers().iter().any(|(_, _, primary)| *primary)
    }

    pub(super) fn recover(&mut self, job_dir: &std::path::Path, rec: &AttemptRecord) {
        self.outcome = saved_violation(job_dir, rec);
    }

    /// Fail and retry a re-adopted trainer when its reward supervisor was lost.
    pub(super) async fn monitor(&mut self, spec: &AttemptSpec) {
        if self.task.is_none() && !self.cancel.is_cancelled() && Self::required(spec) {
            self.outcome.get_or_insert_with(|| Outcome::GaveUp {
                crashes: 0,
                last: "The agent restarted while the reward service was running.".into(),
            });
            return;
        }
        self.wait().await;
    }

    async fn wait(&mut self) {
        if let Some(task) = &mut self.task {
            self.outcome = Some(task.await.unwrap_or_else(|_| Outcome::GaveUp {
                crashes: 0,
                last: "The agent lost the reward supervisor.".into(),
            }));
            self.task = None;
        } else {
            std::future::pending::<()>().await;
        }
    }

    /// Stop the service and collect any terminal failure before deciding the attempt's result.
    pub(super) async fn stop(&mut self) -> Option<Outcome> {
        self.cancel.cancel();
        if self.task.is_some() {
            self.wait().await;
        }
        self.outcome.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attempts::exit::{decide, ExitEvidence};
    use mrl_proto::common::v1::FailureClass;

    #[test]
    fn supervisor_outcomes_reach_attempt_results() {
        for (outcome, class, retryable) in [
            (
                Outcome::GaveUp {
                    crashes: 4,
                    last: "process stopped".into(),
                },
                FailureClass::RewardInfra,
                true,
            ),
            (
                Outcome::Violation("SIGSYS".into()),
                FailureClass::SandboxViolation,
                false,
            ),
        ] {
            let evidence = ExitEvidence {
                reward_outcome: Some(outcome),
                ..ExitEvidence::default()
            };
            let failure = decide(&evidence).failure.unwrap();
            assert_eq!(failure.class, class as i32);
            assert_eq!(failure.retryable_hint, retryable);
        }
    }

    #[tokio::test]
    async fn stop_cancels_and_joins_supervision() {
        let mut service = RewardService::default();
        let cancel = service.cancel.clone();
        service.task = Some(tokio::spawn(async move {
            cancel.cancelled().await;
            Outcome::Stopped
        }));
        assert_eq!(service.stop().await, Some(Outcome::Stopped));
        assert!(service.task.is_none());
    }

    #[tokio::test]
    async fn without_a_service_the_worker_gets_no_socket() {
        let mut service = RewardService::default();
        assert!(service.socket().is_empty());
        assert_eq!(service.stop().await, None);
    }
}
