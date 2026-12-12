//! Staging, process supervision and local fencing for a single deployment.
use super::{failed, now, report, runtime, Frame, Generation};
use crate::attempts::{
    files::stage_inputs,
    record::private_dir,
    spec::{safe_name, AttemptId, AttemptSpec, InputSpec, RoleSpec, RuntimeSpec},
};
use crate::envs::Envs;
use crate::session::Link;
use crate::{AgentContext, AgentError};
use mrl_proto::{agent::v1::DeploymentPhase as Phase, common::v1::Failure};
use std::{
    path::PathBuf,
    process::Stdio,
    sync::Arc,
    time::{Duration, Instant},
};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    process::{Child, ChildStdout, Command},
    sync::{mpsc, watch},
};
use tokio_util::sync::CancellationToken;

// P37 keeps its hardware reader private to the training guard.
#[allow(clippy::duplicate_mod)]
#[path = "../guard/power.rs"]
mod power;

pub(super) struct Service {
    ctx: Arc<AgentContext>,
    id: String,
    spec: AttemptSpec,
    headroom: f64,
    battery: u32,
    envs: Envs,
    folder: PathBuf,
}

fn root(ctx: &AgentContext) -> PathBuf {
    ctx.state.root().join("serving")
}

// A stop or a failed renewal may arrive before its launch. Persist the fence
// before acknowledging either one, even if there is no worker on this boot.
pub(super) fn mark_once(dir: &std::path::Path, id: &str) -> Result<bool, Failure> {
    if id.len() != 32
        || !id
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    {
        return Err(failed());
    }
    match std::fs::File::create_new(dir.join("serving").join(format!("once-{id}"))) {
        Ok(file) => file.sync_all().map(|()| true).map_err(|_| failed()),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Ok(false),
        Err(_) => Err(failed()),
    }
}

pub(super) fn recover(ctx: &AgentContext) -> crate::Result<()> {
    let path = root(ctx);
    private_dir(&path).map_err(|e| AgentError::state(&path, e))?;
    let _lock = crate::envs::lock_state(ctx.state.root())?;
    let envs = Envs::open(ctx.state.root(), ctx.cache.clone())
        .map_err(|e| AgentError::exec("serving", e))?;
    for entry in std::fs::read_dir(&path)
        .map_err(|e| AgentError::state(&path, e))?
        .flatten()
    {
        let holder = entry.file_name().to_string_lossy().into_owned();
        if holder.starts_with("once-")
            && entry
                .metadata()
                .and_then(|m| m.modified())
                .ok()
                .and_then(|t| t.elapsed().ok())
                .is_some_and(|age| age > Duration::from_secs(120))
        {
            std::fs::remove_file(entry.path()).map_err(|e| AgentError::state(entry.path(), e))?;
        }
        if holder.starts_with("serve-") && safe_name(&holder) {
            envs.unpin_all(&holder)
                .map_err(|e| AgentError::exec("serving", e))?;
            std::fs::remove_dir_all(entry.path())
                .map_err(|e| AgentError::state(entry.path(), e))?;
        }
    }
    Ok(())
}

fn input_ok(i: &InputSpec) -> bool {
    matches!(i.name.as_str(), "model" | "adapter")
        && i.file.is_none()
        && i.local_path.split_once('/').is_some_and(|(folder, name)| {
            folder == i.name
                && safe_name(name)
                && ["safetensors", "json", "model", "txt", "jinja", "tiktoken"]
                    .iter()
                    .any(|ext| name.ends_with(&format!(".{ext}")))
        })
}

impl Service {
    pub(super) fn new(
        ctx: Arc<AgentContext>,
        id: String,
        engine: String,
        role: RoleSpec,
        inputs: Vec<InputSpec>,
        headroom: f64,
        battery: u32,
    ) -> Result<Self, Failure> {
        if role.kind != "service"
            || !role.primary
            || role.count != 1
            || runtime(&engine).as_ref() != Some(&role.runtime_ref)
            || inputs.is_empty()
            || inputs.len() > 4096
            || !inputs.iter().all(input_ok)
            || !(0.04..=0.35).contains(&headroom)
            || !(15..=90).contains(&battery)
        {
            return Err(failed());
        }
        let mut rt = RuntimeSpec {
            runtime_ref: role.runtime_ref.clone(),
            project: None,
            package: None,
        };
        rt.project = if engine == "hf-generate" {
            let hash = rt
                .runtime_ref
                .strip_prefix("uv:sha256:")
                .ok_or_else(failed)?;
            crate::envs::builtin::trl_project(ctx.state.root(), hash).map_err(|_| failed())?
        } else {
            Some(ctx.state.root().join("runtimes").join(rt.dir_name()))
        };
        let holder = format!("serve-{id}");
        let spec = AttemptSpec {
            attempt: AttemptId {
                job_id: id.clone(),
                attempt_id: holder.clone(),
                fencing_epoch: 0,
            },
            engine,
            engine_version: String::new(),
            job_spec: Default::default(),
            runtimes: vec![rt],
            roles: vec![role],
            inputs,
            secrets: vec![],
            limits: Default::default(),
            lease_s: 90,
            barrier: false,
            dry_run: false,
            smoke_steps: 0,
            placement: Default::default(),
            upload_dir: None,
        };
        spec.validate().map_err(|_| failed())?;
        let envs = Envs::open(ctx.state.root(), ctx.cache.clone()).map_err(|_| failed())?;
        let folder = root(&ctx).join(holder);
        std::fs::create_dir(&folder).map_err(|_| failed())?;
        Ok(Self {
            headroom: headroom.max(f64::from(ctx.config.guard.memory_headroom_percent) / 100.),
            battery: battery.max(ctx.config.guard.battery_pause_percent),
            ctx,
            id,
            spec,
            envs,
            folder,
        })
    }

    async fn start(&self) -> Result<Child, Failure> {
        let holder = &self.spec.attempt.attempt_id;
        let env = self
            .envs
            .materialize(&self.spec.runtimes[0], holder, &|_| {})
            .await
            .map_err(|e| {
                eprintln!("mrl-agent: serving environment: {e}");
                failed()
            })?;
        stage_inputs(&self.ctx, &self.spec, &self.folder, holder)
            .await
            .map_err(|_| failed())?;
        let python = env.dir.join(if cfg!(windows) {
            "Scripts/python.exe"
        } else {
            "bin/python"
        });
        let mut cmd = Command::new(python);
        cmd.env_clear()
            .env("HF_HUB_OFFLINE", "1")
            .env("HF_HOME", &self.folder)
            .env("TOKENIZERS_PARALLELISM", "false")
            .env("CUDA_VISIBLE_DEVICES", "")
            .env("OMP_NUM_THREADS", "1")
            .env("HOME", &self.folder);
        for name in ["PATH", "SYSTEMROOT", "TMPDIR", "TEMP", "TMP"] {
            if let Some(value) = std::env::var_os(name) {
                cmd.env(name, value);
            }
        }
        cmd.current_dir(&self.folder)
            .args([
                "-I",
                "-u",
                "-c",
                include_str!("inference.py"),
                &self.spec.engine,
                &std::process::id().to_string(),
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .map_err(|_| failed())
    }

    async fn guard(&self) {
        let cfg = &self.ctx.config.guard;
        let mut hot = None;
        let mut inhibitor = None;
        loop {
            let mem = crate::hw::cpu::memory();
            let pressure = crate::hw::apple::memory_pressure()
                .unwrap_or_else(|| 1. - mem.available_bytes as f64 / mem.total_bytes.max(1) as f64);
            if pressure >= 1. - self.headroom {
                return;
            }
            match power::power() {
                power::Power::Battery(Some(n)) if n <= self.battery => return,
                power::Power::Ac if cfg.block_sleep => {
                    if inhibitor.is_none() {
                        inhibitor = power::inhibit().ok().flatten();
                    }
                }
                _ => inhibitor = None,
            }
            let mut hot_now = false;
            for gpu in self
                .ctx
                .hw
                .iter()
                .filter_map(|hw| hw.sample().ok())
                .flatten()
                .filter(|gpu| self.spec.roles[0].gpus.contains(&gpu.index))
            {
                let total = gpu.memory_used_bytes.saturating_add(gpu.memory_free_bytes);
                if total > 0 && (gpu.memory_free_bytes as f64) <= total as f64 * self.headroom {
                    return;
                }
                hot_now |= gpu
                    .temperature_c
                    .is_some_and(|t| f64::from(t) >= f64::from(cfg.thermal_limit_c));
            }
            if hot_now {
                if hot.get_or_insert_with(Instant::now).elapsed()
                    >= Duration::from_secs(60 * u64::from(cfg.thermal_pause_minutes))
                {
                    return;
                }
            } else {
                hot = None;
            }
            tokio::time::sleep(Duration::from_secs(2)).await;
        }
    }

    pub(super) async fn run(
        self,
        link: &Link,
        cancel: CancellationToken,
        expiry: watch::Receiver<i64>,
        inbox: mpsc::Receiver<Generation>,
    ) -> Phase {
        let mut process = None;
        let status = tokio::select! {
            biased;
            ()=cancel.cancelled()=>Phase::Stopped,
            ()=self.guard()=>Phase::Failed,
            ()=async{while now()<*expiry.borrow(){tokio::time::sleep(Duration::from_secs(1)).await;}}=>Phase::Failed,
            _=self.serve(link,inbox,&mut process)=>Phase::Failed,
        };
        if let Some(mut child) = process {
            let _ = child.kill().await;
            let _ = child.wait().await;
        }
        if self.envs.unpin_all(&self.spec.attempt.attempt_id).is_ok() {
            let _ = tokio::fs::remove_dir_all(&self.folder).await;
        }
        status
    }

    async fn serve(
        &self,
        link: &Link,
        mut inbox: mpsc::Receiver<Generation>,
        process: &mut Option<Child>,
    ) -> Result<(), Failure> {
        let child = process.insert(self.start().await?);
        let mut input = child.stdin.take().ok_or_else(failed)?;
        let mut out = BufReader::new(child.stdout.take().ok_or_else(failed)?);
        let ready = read(&mut out).await?;
        if ready["ready"] != true {
            return Err(failed());
        }
        let template = ready["template"].as_str().map(ToOwned::to_owned);
        loop {
            report(
                link,
                &self.id,
                Phase::Serving,
                Frame {
                    template: template.clone(),
                    ..Default::default()
                },
            )?;
            let req = tokio::select! {
                _=child.wait()=>return Err(failed()),
                _=tokio::time::sleep(Duration::from_secs(15))=>continue,
                r=inbox.recv()=>r.ok_or_else(failed)?,
            };
            let mut bytes = serde_json::to_vec(&req).map_err(|_| failed())?;
            bytes.push(b'\n');
            input.write_all(&bytes).await.map_err(|_| failed())?;
            tokio::time::timeout(Duration::from_secs(150), async {
                loop {
                    let mut frame: Frame =
                        serde_json::from_value(read(&mut out).await?).map_err(|_| failed())?;
                    frame.id = Some(req.id.clone());
                    let done = frame.completion_tokens.is_some() || frame.error.is_some();
                    report(link, &self.id, Phase::Serving, frame)?;
                    if done {
                        return Ok(());
                    }
                }
            })
            .await
            .map_err(|_| failed())??;
        }
    }
}

async fn read(out: &mut BufReader<ChildStdout>) -> Result<serde_json::Value, Failure> {
    let mut bytes = vec![];
    out.take(65536)
        .read_until(b'\n', &mut bytes)
        .await
        .map_err(|_| failed())?;
    if bytes.last() != Some(&b'\n') {
        return Err(failed());
    }
    serde_json::from_slice(&bytes).map_err(|_| failed())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stopped_or_replayed_launch_cannot_start_again_after_restart() {
        let state = tempfile::tempdir().unwrap();
        std::fs::create_dir(state.path().join("serving")).unwrap();
        let id = "f".repeat(32);
        assert!(mark_once(state.path(), &id).unwrap());
        assert!(!mark_once(state.path(), &id).unwrap());
        assert!(mark_once(state.path(), &"../".repeat(11)).is_err());
    }
}
