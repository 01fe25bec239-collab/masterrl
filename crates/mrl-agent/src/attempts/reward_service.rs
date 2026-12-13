//! Supervise the pinned reward beside the trainer, in P29's reward sandbox.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::attempts::exit::ExitDecision;
use crate::attempts::spec::RuntimeSpec;
use crate::attempts::{error::AttemptError, record::AttemptRecord, AttemptSpec};
use crate::envs::{builtin, Materialized, WorkerCommand};
use crate::sandbox::profiles::reward::{self, Outcome, RewardExecLaunch};
use mrl_proto::common::v1::{Failure, FailureClass};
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
    recovered: bool,
}

impl Drop for RewardService {
    fn drop(&mut self) {
        self.cancel.cancel();
    }
}

/// Read evidence left by the host-side keeper if the supervisor stopped first.
pub(in crate::attempts) async fn collect_violation(
    job_dir: &Path,
    rec: &AttemptRecord,
) -> Option<Outcome> {
    if RewardService::required(&rec.spec) && rec.spec.managed_rewards().next().is_none() {
        collect_keeper_violation(job_dir, &rec.nonce).await
    } else {
        None
    }
}

fn reward_name(nonce: &str) -> String {
    format!("{}-reward", &super::attempt_token(nonce)[..16])
}

fn keeper_violation(job_dir: &Path, nonce: &str) -> Option<Outcome> {
    violation(keeper_status(job_dir, nonce)?)
}

fn keeper_status(job_dir: &Path, nonce: &str) -> Option<i32> {
    read_status(&reward::launcher_status(job_dir, &reward_name(nonce)))
}

fn read_status(path: &Path) -> Option<i32> {
    std::fs::read_to_string(path).ok()?.trim().parse().ok()
}

fn violation(status: i32) -> Option<Outcome> {
    (status == 128 + crate::sandbox::profiles::SIGSYS)
        .then(|| Outcome::Violation("the reward sandbox stopped the program".into()))
}

async fn collect_keeper_violation(job_dir: &Path, nonce: &str) -> Option<Outcome> {
    let status = reward::launcher_status(job_dir, &reward_name(nonce));
    #[cfg(unix)]
    if read_status(&status).is_none() {
        wait_for_keeper(&status, &super::attempt_token(nonce)).await;
    }
    violation(read_status(&status)?)
}

#[cfg(unix)]
async fn wait_for_keeper(status: &Path, token: &str) {
    use crate::attempts::record::ProcIdentity;
    use std::ffi::OsStr;
    use sysinfo::{ProcessRefreshKind, ProcessStatus, ProcessesToUpdate, System, UpdateKind};

    let mark = format!("{}={token}", super::TOKEN_ENV);
    let Ok(mut sys) = System::new() else {
        return;
    };
    let refresh = ProcessRefreshKind::nothing()
        .with_cmd(UpdateKind::Always)
        .with_environ(UpdateKind::Always);
    let mut stopped = None;
    while read_status(status).is_none() {
        sys.refresh_processes_specifics(ProcessesToUpdate::All, true, refresh);
        let keeper = sys.processes().values().find(|process| {
            !matches!(
                process.status(),
                ProcessStatus::Zombie | ProcessStatus::Dead
            ) && process.cmd().get(2).is_some_and(|arg| arg == super::KEEPER)
                && process.cmd().get(3).is_some_and(|arg| arg == "mrl-keeper")
                && process
                    .cmd()
                    .get(4)
                    .is_some_and(|arg| arg == status.as_os_str())
                // macOS hides the system shell's environment. The private status path
                // already includes the attempt token prefix.
                && (!cfg!(target_os = "linux")
                    || process.environ().iter().any(|var| var == OsStr::new(&mark)))
        });
        let Some(keeper) = keeper else { return };

        // The shell may now be publishing the status. Signal only the launched command,
        // whose trailing launch arguments survive the sandbox wrapper's exec.
        let launched = &keeper.cmd()[5..];
        if let Some(child) = sys.processes().values().find(|child| {
            child.parent() == Some(keeper.pid())
                && child.cmd() != keeper.cmd()
                && launched
                    .last()
                    .is_some_and(|last| child.cmd().last() == Some(last))
                && !matches!(child.status(), ProcessStatus::Zombie | ProcessStatus::Dead)
        }) {
            if let Some(identity) = ProcIdentity::of_pid(child.pid().as_u32()) {
                match &stopped {
                    Some((previous, deadline)) if *previous == identity => {
                        if tokio::time::Instant::now() >= *deadline {
                            super::signal_identity(&identity, true);
                        }
                    }
                    _ => {
                        super::signal_identity(&identity, false);
                        stopped = Some((
                            identity,
                            tokio::time::Instant::now() + Duration::from_secs(5),
                        ));
                    }
                }
            }
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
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
    state: &Path,
) -> Result<Option<RuntimeSpec>, AttemptError> {
    if !RewardService::required(spec)
        || (spec.managed_rewards().next().is_none()
            && !spec
                .roles
                .iter()
                .any(|r| r.primary && r.runtime_ref.starts_with("oci:")))
    {
        return Ok(None);
    }
    Ok(Some(RuntimeSpec {
        runtime_ref: host_runtime_ref(),
        project: builtin::project(state, &builtin::lock_hash())?,
        package: None,
    }))
}

fn socket_directory(
    worker_socket: &Path,
) -> Result<(PathBuf, Option<tempfile::TempDir>), AttemptError> {
    let path = worker_socket
        .parent()
        .ok_or_else(|| invalid("The worker socket has no parent folder."))?
        .join("r");
    // Linux fits beside the worker socket. macOS has four fewer bytes and no bubblewrap mount.
    if cfg!(target_os = "macos") && path.join(reward::SOCKET_FILE).as_os_str().len() >= 104 {
        let dir = tempfile::Builder::new()
            .prefix("mrl-r-")
            .tempdir_in("/tmp")
            .map_err(|e| crate::AgentError::state("/tmp", e))?;
        return Ok((dir.path().to_path_buf(), Some(dir)));
    }
    Ok((path, None))
}

/// Map supervisor evidence to the attempt's classification.
pub(in crate::attempts) fn failure(outcome: &Outcome) -> Option<Failure> {
    use mrl_proto::common::v1::ClassifiedBy;

    let (class, sub_code, message, retryable_hint) = match outcome {
        Outcome::GaveUp { .. } => (
            FailureClass::RewardInfra,
            "MRL-RWD-293",
            "The reward service stopped and could not restart.",
            true,
        ),
        Outcome::Violation(_) => (
            FailureClass::SandboxViolation,
            "MRL-RWD-294",
            "The reward sandbox stopped code that tried something it is not allowed to do.",
            false,
        ),
        Outcome::Stopped => return None,
    };
    Some(Failure {
        class: class as i32,
        sub_code: sub_code.into(),
        message: message.into(),
        retryable_hint,
        classified_by: ClassifiedBy::Agent as i32,
        ..Failure::default()
    })
}

/// Keep the private stdin open for the lifetime of the scorer. On agent death the
/// scorer sees EOF even if its caller and worker are still alive.
struct Scorer {
    command: tokio::process::Command,
    startup: Vec<u8>,
    socket: PathBuf,
}

impl Scorer {
    async fn run(mut self, cancel: CancellationToken) -> Outcome {
        use tokio::io::AsyncWriteExt;
        for crashes in 1..=reward::MAX_RESTARTS + 1 {
            let _ = std::fs::remove_file(&self.socket);
            let result = async {
                let mut child = self.command.spawn()?;
                let mut input = child
                    .stdin
                    .take()
                    .ok_or_else(|| std::io::Error::other("Missing scorer pipe"))?;
                input.write_all(&self.startup).await?;
                tokio::select! {
                    ()=cancel.cancelled()=>{let _=child.kill().await; Ok::<_,std::io::Error>(None)}
                    status=child.wait()=>Ok(Some(status?))
                }
            }
            .await;
            if matches!(result, Ok(None)) {
                return Outcome::Stopped;
            }
            if crashes > reward::MAX_RESTARTS {
                return Outcome::GaveUp {
                    crashes,
                    last: format!("Scorer stopped: {result:?}"),
                };
            }
            tokio::select! {
                ()=cancel.cancelled()=>return Outcome::Stopped,
                ()=tokio::time::sleep(reward::BACKOFF)=>{}
            }
        }
        Outcome::Stopped
    }
}

fn managed_start(
    runner: &mut Runner,
    envs: &HashMap<String, Materialized>,
) -> Result<(), AttemptError> {
    use std::process::Stdio;
    let rec = &mut runner.rec;
    let spec = &rec.spec;
    let workers = spec.workers();
    let (primary, _, _) = workers
        .iter()
        .find(|(_, _, p)| *p)
        .ok_or_else(|| invalid("No primary worker."))?;
    let nonce = crate::worker_server::role_nonce(&rec.nonce, primary, workers.len());
    let mut roles = spec.roles.iter().filter(|r| r.kind == "reward");
    roles
        .next()
        .filter(|r| !r.primary && r.count == 1 && r.gpus.is_empty() && roles.next().is_none())
        .ok_or_else(|| invalid("Reserve one CPU Reward role beside the primary worker."))?;
    let Some(WorkerCommand::Process { program }) = envs.get(&host_runtime_ref()).map(|m| &m.worker)
    else {
        return Err(invalid("The managed reward runtime is missing."));
    };
    let python = program.with_file_name(if cfg!(windows) {
        "python.exe"
    } else {
        "python"
    });
    let (dir, short) = socket_directory(&rec.socket)?;
    std::fs::create_dir_all(&dir).map_err(|e| crate::AgentError::state(&dir, e))?;
    let mut scorers = Vec::new();
    let mut grants = HashMap::new();
    runner.secrets.retain(|(name, value)| {
        if let Some(key) = name.strip_prefix("MRL_CREDENTIAL_JUDGE_") {
            grants.insert(key.to_owned(), value.clone());
            false
        } else {
            true
        }
    });
    let preview = spec.job_spec["job_kind"] == "REWARD_PREVIEW";
    for (slot, pin) in spec.managed_rewards() {
        if !pin["code_dir"].is_null() || pin["sandbox_tier"] != "standard" {
            return Err(invalid("Keep custom code separate from managed scoring."));
        }
        let version = pin["version_id"]
            .as_str()
            .ok_or_else(|| invalid("Missing reward version."))?;
        let socket = dir.join(if slot == "A" {
            reward::SOCKET_FILE
        } else {
            "b.sock"
        });
        let bundle = runner.job_dir.join(format!("managed-{slot}"));
        std::fs::create_dir_all(&bundle).map_err(|e| crate::AgentError::state(&bundle, e))?;
        crate::state::atomic_write(
            &bundle.join("policy.json"),
            pin["policy"].to_string().as_bytes(),
        )
        .map_err(|e| crate::AgentError::state(&bundle, e))?;
        let mut command = tokio::process::Command::new(&python);
        command
            .env_clear()
            .kill_on_drop(true)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .env("CUDA_VISIBLE_DEVICES", "")
            .env("OMP_NUM_THREADS", "1")
            .env("HF_HUB_OFFLINE", "1")
            .args([
                "-I",
                "-m",
                "mrl_rewards.scorers",
                "--supervised",
                "--bundle",
            ])
            .arg(&bundle)
            .args(["--reward-version-id", version, "--listen"])
            .arg(format!("unix:{}", socket.display()));
        if preview {
            command.arg("--preview");
        }
        if let Some(model) = pin["policy"]["spec"]["components"]
            .as_array()
            .and_then(|list| list.iter().find(|c| c["use"] == "builtin/learned_rm@1"))
        {
            let name = if slot == "A" {
                "reward_model"
            } else {
                "reward_model_b"
            };
            let path = rec
                .staged_paths
                .get(name)
                .ok_or_else(|| invalid("The reward model was not staged."))?;
            let params = &model["params"];
            command.arg("--model").arg(path).args([
                "--model-version",
                params["model_version_id"].as_str().unwrap_or_default(),
                "--manifest-sha256",
                params["manifest_sha256"].as_str().unwrap_or_default(),
            ]);
        }
        let mut provider = pin["judge_provider"].clone();
        if !provider.is_null() {
            let missing = || invalid("The judge grant changed. Restart the job.");
            let rev = provider["revision"].as_i64().ok_or_else(missing)?;
            let grant = |key: &str| {
                grants
                    .get(&format!("{slot}_{rev}_{key}"))
                    .ok_or_else(missing)
            };
            provider["relay_port"] = spec.job_spec["managed_relay_port"].clone();
            command
                .env(super::TOKEN_ENV, super::attempt_token(&rec.nonce))
                .env(
                    "MRL_CREDENTIAL_PROVIDER_ADMISSION",
                    grant("ADMISSION")?.expose(),
                );
            if !provider["credential_env"].is_null() {
                command.env("MRL_CREDENTIAL_PROVIDER_KEY", grant("KEY")?.expose());
            }
        }
        let mut startup = serde_json::json!({"nonce":nonce,"provider":provider})
            .to_string()
            .into_bytes();
        startup.push(b'\n');
        scorers.push((
            slot,
            Scorer {
                command,
                startup,
                socket,
            },
        ));
    }
    let service = &mut runner.reward_service;
    let cancel = service.cancel.clone();
    let mut tasks = tokio::task::JoinSet::new();
    for (slot, scorer) in scorers {
        if preview {
            let name = if slot == "A" { "reward" } else { "other" };
            rec.spec.job_spec["inputs"][name]["managed_socket"] =
                scorer.socket.display().to_string().into();
        } else {
            service.socket = Some(scorer.socket.clone());
        }
        tasks.spawn(scorer.run(cancel.clone()));
    }
    service.task = Some(tokio::spawn(async move {
        let outcome = match tasks.join_next().await {
            Some(Ok(outcome)) => outcome,
            _ => Outcome::GaveUp {
                crashes: 0,
                last: "The managed scorer stopped.".into(),
            },
        };
        cancel.cancel();
        while tasks.join_next().await.is_some() {}
        if short.is_none() {
            let _ = std::fs::remove_dir_all(&dir);
        }
        drop(short);
        outcome
    }));
    Ok(())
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
        if !Self::required(spec) {
            return Ok(());
        }
        if spec.managed_rewards().next().is_some() {
            return managed_start(runner, envs);
        }
        let pin = &spec.job_spec["reward"];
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
        let (socket_dir, short_socket_dir) = socket_directory(&runner.rec.socket)?;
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
            name: reward_name(&runner.rec.nonce),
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
            if short_socket_dir.is_none() {
                let _ = std::fs::remove_dir_all(&launch.socket_dir);
            }
            drop(short_socket_dir);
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
        let managed = spec.managed_rewards().next().is_some();
        if managed && spec.dry_run && spec.job_spec["managed_reward_probe"] == true {
            return false;
        }
        (managed || (spec.trains() && !spec.job_spec["reward"].is_null()))
            && spec.workers().iter().any(|(_, _, primary)| *primary)
    }

    pub(super) fn recover(&mut self, job_dir: &Path, rec: &AttemptRecord) {
        self.recovered = Self::required(&rec.spec);
        if self.recovered {
            self.outcome = keeper_violation(job_dir, &rec.nonce);
        }
    }

    pub(super) async fn finalize_recovered(
        &self,
        job_dir: &Path,
        rec: &AttemptRecord,
        mut decision: ExitDecision,
    ) -> ExitDecision {
        if self.recovered {
            if let Some(verdict) = collect_violation(job_dir, rec).await {
                decision.exit_kind = mrl_proto::worker::v1::ExitKind::Failed as i32;
                decision.failure = failure(&verdict);
            }
        }
        decision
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

    #[cfg(unix)]
    #[tokio::test]
    async fn managed_process_death_restarts_and_bounds_retries() {
        use std::process::Stdio;
        let dir = tempfile::tempdir().unwrap();
        for survive in [true, false] {
            let log = dir.path().join(if survive { "retry" } else { "failed" });
            let mut command = tokio::process::Command::new("/bin/sh");
            command
                .stdin(Stdio::piped())
                .kill_on_drop(true)
                .args([
                    "-c",
                    r#"read -r startup || exit 2
                    echo "$startup" >> "$1"
                    if [ "$2" = yes ] && [ "$(wc -l < "$1")" -gt 1 ]; then
                        read -r more
                    else
                        kill -9 $$
                    fi"#,
                    "scorer",
                ])
                .arg(&log)
                .arg(if survive { "yes" } else { "no" });
            let cancel = CancellationToken::new();
            let scorer = Scorer {
                command,
                socket: dir.path().join("s.sock"),
                startup: b"nonce\n".to_vec(),
            };
            let task = tokio::spawn(scorer.run(cancel.clone()));
            if survive {
                tokio::time::timeout(Duration::from_secs(20), async {
                    while std::fs::read_to_string(&log)
                        .unwrap_or_default()
                        .lines()
                        .count()
                        < 2
                    {
                        tokio::time::sleep(Duration::from_millis(50)).await;
                    }
                })
                .await
                .unwrap();
                assert!(!task.is_finished());
                cancel.cancel();
                assert!(matches!(task.await.unwrap(), Outcome::Stopped));
            } else {
                assert!(matches!(
                    task.await.unwrap(),
                    Outcome::GaveUp { crashes: 4, .. }
                ));
                assert_eq!(std::fs::read_to_string(&log).unwrap(), "nonce\n".repeat(4));
            }
        }
    }

    #[cfg(unix)]
    fn keeper_command(status: &Path, nonce: &str) -> tokio::process::Command {
        let mut command = tokio::process::Command::new("/bin/sh");
        command
            .args(["-c", super::super::KEEPER, "mrl-keeper"])
            .arg(status)
            .env(super::super::TOKEN_ENV, super::super::attempt_token(nonce))
            .kill_on_drop(true);
        command
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn recovery_collects_a_late_keeper_violation_before_finishing() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let nonce = "recovering-attempt";
        let path = reward::launcher_status(dir.path(), &reward_name(nonce));
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let mv = dir.path().join("mv");
        std::fs::write(&mv, "#!/bin/sh\n/bin/sleep 1.3\nexec /bin/mv \"$@\"\n").unwrap();
        std::fs::set_permissions(&mv, std::fs::Permissions::from_mode(0o700)).unwrap();
        let status = 128 + crate::sandbox::profiles::SIGSYS;
        let mut keeper = keeper_command(&path, nonce)
            .env("PATH", dir.path())
            .args(["/bin/sh", "-c", &format!("exit {status}")])
            .spawn()
            .unwrap();
        let outcome = collect_keeper_violation(dir.path(), nonce).await;
        assert_eq!(keeper.wait().await.unwrap().code(), Some(status));
        let failure = failure(&outcome.unwrap()).unwrap();
        assert_eq!(failure.class, FailureClass::SandboxViolation as i32);
        assert!(!failure.retryable_hint);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn recovery_stops_the_sandbox_and_preserves_the_keeper() {
        let dir = tempfile::tempdir().unwrap();
        let nonce = "attempt-with-a-live-sandbox";
        let path = reward::launcher_status(dir.path(), &reward_name(nonce));
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let mut keeper = keeper_command(&path, nonce)
            .args(["/bin/sleep", "60"])
            .spawn()
            .unwrap();
        let outcome = tokio::time::timeout(
            Duration::from_secs(8),
            collect_keeper_violation(dir.path(), nonce),
        )
        .await
        .unwrap();
        assert_eq!(outcome, None);
        let status = 128 + nix::sys::signal::Signal::SIGTERM as i32;
        assert_eq!(read_status(&path), Some(status));
        assert_eq!(keeper.wait().await.unwrap().code(), Some(status));
    }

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

    #[cfg(unix)]
    #[tokio::test]
    async fn four_process_exits_exhaust_the_reward_supervisor() {
        use crate::config::ExecConfig;
        use crate::exec::process::ProcessExecutor;
        use crate::sandbox::NoSandbox;

        let dir = tempfile::tempdir().unwrap();
        let launch = RewardExecLaunch {
            name: "test-reward-exits".into(),
            job_dir: dir.path().to_path_buf(),
            program: "/usr/bin/false".into(),
            read_paths: vec![],
            bundle: dir.path().join("bundle"),
            socket_dir: dir.path().join("socket"),
            reward_version_id: "rwdv_test".into(),
            nonce: "test".into(),
            limits: Default::default(),
            user_code: false,
            tier2: false,
            attempt_token: None,
        };
        let executor = ProcessExecutor::new(&ExecConfig::default()).unwrap();
        let mut service = RewardService::default();
        let cancel = service.cancel.clone();
        service.task = Some(tokio::spawn(async move {
            reward::supervise_with(
                &executor,
                &NoSandbox,
                &launch,
                cancel,
                Duration::from_millis(1),
                |_| {},
            )
            .await
            .unwrap()
        }));
        tokio::time::timeout(Duration::from_secs(10), service.wait())
            .await
            .unwrap();
        let outcome = service.stop().await.unwrap();
        assert!(matches!(outcome, Outcome::GaveUp { crashes: 4, .. }));
        let failure = super::failure(&outcome).unwrap();
        assert_eq!(failure.class, FailureClass::RewardInfra as i32);
        assert_eq!(failure.sub_code, "MRL-RWD-293");
        assert!(failure.retryable_hint);
    }

    #[tokio::test]
    async fn without_a_service_the_worker_gets_no_socket() {
        use mrl_proto::agent::v1::{LaunchAttempt, RoleLaunch};
        use mrl_proto::common::v1::AttemptRef;

        let dir = tempfile::tempdir().unwrap();
        let launch = LaunchAttempt {
            attempt: Some(AttemptRef {
                job_id: "job_1".into(),
                attempt_id: "att_1".into(),
                fencing_epoch: 1,
            }),
            engine_name: "trl".into(),
            job_spec_json: serde_json::json!({"job_kind": "TRAIN"}).to_string(),
            roles: vec![RoleLaunch {
                role_id: "trainer".into(),
                kind: "trainer".into(),
                primary: true,
                count: 1,
                runtime_ref: format!("uv:sha256:{}", "a".repeat(64)),
                ..RoleLaunch::default()
            }],
            lease_duration_s: 30,
            ..LaunchAttempt::default()
        };
        let mut spec = AttemptSpec::from_launch(&launch, &[], dir.path()).unwrap();
        assert!(!RewardService::required(&spec));
        spec.job_spec["reward"] = serde_json::json!({"version_id": "rwdv_test"});
        assert!(RewardService::required(&spec));
        spec.job_spec["reward"]["policy"] =
            serde_json::json!({"spec":{"components":[{"use":"judge/ai_judge@1"}]}});
        spec.job_spec["managed_reward_probe"] = serde_json::json!(true);
        assert!(RewardService::required(&spec));
        spec.dry_run = true;
        assert!(!RewardService::required(&spec));
        spec.dry_run = false;
        spec.job_spec["job_kind"] = serde_json::json!("EVAL");
        assert!(!RewardService::required(&spec));
        let mut service = RewardService::default();
        assert!(service.socket().is_empty());
        assert_eq!(service.stop().await, None);
    }

    #[test]
    fn reward_keeper_preserves_only_its_attempt_violation() {
        let dir = tempfile::tempdir().unwrap();
        let nonce = "attempt-nonce";
        let status = reward::launcher_status(dir.path(), &reward_name(nonce));
        std::fs::create_dir_all(status.parent().unwrap()).unwrap();
        std::fs::write(&status, "143\n").unwrap();
        assert_eq!(keeper_violation(dir.path(), nonce), None);
        std::fs::write(&status, "159\n").unwrap();
        assert_eq!(keeper_violation(dir.path(), "another-attempt"), None);
        let outcome = keeper_violation(dir.path(), nonce).unwrap();
        let failure = super::failure(&outcome).unwrap();
        assert_eq!(failure.class, FailureClass::SandboxViolation as i32);
        assert_eq!(failure.sub_code, "MRL-RWD-294");
        assert!(!failure.retryable_hint);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn reward_socket_binds_when_the_worker_uses_the_full_path_budget() {
        use std::os::unix::net::UnixListener;

        let dir = tempfile::tempdir_in("/tmp").unwrap();
        let parent = dir
            .path()
            .join("x".repeat(92 - dir.path().as_os_str().len()));
        std::fs::create_dir(&parent).unwrap();
        let worker = parent.join("w.sock");
        assert_eq!(worker.as_os_str().len(), 100);
        let _worker = UnixListener::bind(&worker).unwrap();
        let (reward, short_dir) = socket_directory(&worker).unwrap();
        assert!(short_dir.is_some());
        let _reward = UnixListener::bind(reward.join(reward::SOCKET_FILE)).unwrap();
    }
}
