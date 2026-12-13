//! Staging, process supervision and local fencing for a single deployment.
use super::{failed, report, runtime, Frame, Generation, Lease};
use crate::attempts::{
    files::stage_inputs,
    record::private_dir,
    spec::{safe_name, AttemptId, AttemptSpec, InputSpec, RoleSpec, RuntimeSpec},
};
use crate::envs::Envs;
use crate::exec::{ExecSpec, Execution, LimitSupport, Limits};
use crate::guard::{host_pressure, power};
use crate::sandbox::{self, SandboxBackend};
use crate::session::Link;
use crate::{AgentContext, AgentError};
use mrl_proto::{agent::v1::DeploymentPhase as Phase, common::v1::Failure};
use std::{
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    sync::{mpsc, watch},
};
use tokio_util::sync::CancellationToken;

fn memory_limit(mem: &crate::hw::cpu::MemoryInfo, pressure: Option<f64>, headroom: f64) -> bool {
    host_pressure(mem, pressure).is_some_and(|p| p >= 1. - headroom)
}

fn sandboxed(
    backend: &dyn SandboxBackend,
    mut spec: ExecSpec,
    limits: Limits,
    allowed: &[PathBuf],
    support: &LimitSupport,
) -> crate::Result<ExecSpec> {
    spec.limits = limits;
    sandbox::profiles::wrap(backend, &sandbox::worker(), spec, allowed, support)
}

#[cfg(unix)]
fn socket_dir(root: &std::path::Path, holder: &str) -> PathBuf {
    let mut path = crate::attempts::runner::socket_path(root, holder);
    path.pop();
    path
}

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
            #[cfg(unix)]
            let _ = std::fs::remove_dir_all(socket_dir(ctx.state.root(), &holder));
            envs.unpin_all(&holder)
                .map_err(|e| AgentError::exec("serving", e))?;
            std::fs::remove_dir_all(entry.path())
                .map_err(|e| AgentError::state(entry.path(), e))?;
        }
    }
    Ok(())
}

fn inputs_ok(engine: &str, inputs: &[InputSpec]) -> bool {
    if engine == "llama_cpp" {
        return matches!(inputs, [i] if i.name=="model" && i.file.is_none() && i.url.is_some()
            && i.local_path=="model/model.gguf" && (1..=2 << 30).contains(&i.size));
    }
    !inputs.is_empty() && inputs.len() <= 4096 && inputs.iter().all(input_ok)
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
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        ctx: Arc<AgentContext>,
        id: String,
        engine: String,
        role: RoleSpec,
        inputs: Vec<InputSpec>,
        limits: Limits,
        headroom: f64,
        battery: u32,
    ) -> Result<Self, Failure> {
        if role.kind != "service"
            || !role.primary
            || role.count != 1
            || runtime(&engine).as_ref() != Some(&role.runtime_ref)
            || limits.cpu_millis.unwrap_or_default() == 0
            || limits.memory_bytes.unwrap_or_default() == 0
            || !inputs_ok(&engine, &inputs)
            || (engine == "llama_cpp" && !role.gpus.is_empty())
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
        rt.project = if engine == "llama_cpp" {
            crate::envs::builtin::project(ctx.state.root(), &crate::envs::builtin::lock_hash())
                .map_err(|_| failed())?
        } else if engine == "hf-generate" {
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
            limits,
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

    async fn start(&self, address: &str, nonce: &str) -> Result<Box<dyn Execution>, Failure> {
        let holder = &self.spec.attempt.attempt_id;
        let env = self
            .envs
            .materialize(&self.spec.runtimes[0], holder, &|_| {})
            .await
            .map_err(|e| {
                eprintln!("mrl-agent: serving environment: {e}");
                failed()
            })?;
        if self.spec.engine == "llama_cpp" {
            crate::envs::builtin::llama_cpp(&env).await.map_err(|e| {
                eprintln!("mrl-agent: llama.cpp environment: {e}");
                failed()
            })?;
        }
        stage_inputs(&self.ctx, &self.spec, &self.folder.join("work"), holder)
            .await
            .map_err(|_| failed())?;
        let python = env.dir.join(if cfg!(windows) {
            "Scripts/python.exe"
        } else {
            "bin/python"
        });
        let backend = sandbox::select(&self.ctx.config.sandbox).map_err(|_| failed())?;
        // Bubblewrap has its own PID namespace and uses --die-with-parent.
        let parent = if backend.isolates() {
            0
        } else {
            std::process::id()
        };
        let mut spec = ExecSpec::new(
            holder,
            python.to_str().ok_or_else(failed)?,
            &[
                "-I",
                "-u",
                "-c",
                include_str!("inference.py"),
                &self.spec.engine,
                &parent.to_string(),
                address,
            ],
            &self.folder,
        );
        spec.gpus = self.spec.roles[0].gpus.iter().map(u32::to_string).collect();
        #[cfg(unix)]
        if self.spec.engine == "llama_cpp" {
            // Only this short, private subdirectory is writable under bubblewrap.
            // Agent stop and recovery already remove its parent.
            spec.staging_dir = socket_dir(self.ctx.state.root(), holder).join("g");
            private_dir(&spec.staging_dir).map_err(|_| failed())?;
        }
        let home = spec.staging_dir.display().to_string();
        for (k, v) in [
            ("HF_HUB_OFFLINE", "1"),
            ("HF_HOME", &home),
            ("HOME", &home),
            ("TOKENIZERS_PARALLELISM", "false"),
            ("OMP_NUM_THREADS", "1"),
            ("MRL_SERVICE_NONCE", nonce),
        ] {
            spec.env.insert(k.into(), v.into());
        }
        let allowed = env.read_paths;
        #[cfg(unix)]
        let allowed = {
            let mut dirs = allowed;
            dirs.push(socket_dir(self.ctx.state.root(), holder));
            dirs
        };
        let command = sandboxed(
            backend.as_ref(),
            spec,
            self.spec.worker_limits(&self.spec.roles[0].role_id),
            &allowed,
            &self.ctx.executor.limit_support(),
        )
        .map_err(|_| failed())?;
        self.ctx.executor.spawn(command).await.map_err(|_| failed())
    }

    async fn guard(&self) {
        let cfg = &self.ctx.config.guard;
        let mut hot = None;
        let mut inhibitor = None;
        loop {
            let mem = crate::hw::cpu::memory();
            if memory_limit(&mem, crate::hw::apple::memory_pressure(), self.headroom) {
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
        expiry: watch::Receiver<Lease>,
        inbox: mpsc::Receiver<Generation>,
    ) -> Phase {
        let mut process = None;
        let status = tokio::select! {
            biased;
            ()=cancel.cancelled()=>Phase::Stopped,
            ()=self.guard()=>Phase::Failed,
            ()=async{while !expiry.borrow().expired(){tokio::time::sleep(Duration::from_secs(1)).await;}}=>Phase::Failed,
            _=self.serve(link,inbox,&mut process)=>Phase::Failed,
        };
        if let Some(mut child) = process {
            // A terminal report gives the device back. Never send it on a failed wait.
            loop {
                let _ = child.kill().await;
                if child.wait().await.is_ok() {
                    break;
                }
                tokio::time::sleep(Duration::from_secs(1)).await;
            }
        }
        #[cfg(unix)]
        let _ = tokio::fs::remove_dir_all(socket_dir(
            self.ctx.state.root(),
            &self.spec.attempt.attempt_id,
        ))
        .await;
        if self.envs.unpin_all(&self.spec.attempt.attempt_id).is_ok() {
            let _ = tokio::fs::remove_dir_all(&self.folder).await;
        }
        status
    }

    async fn serve(
        &self,
        link: &Link,
        mut inbox: mpsc::Receiver<Generation>,
        process: &mut Option<Box<dyn Execution>>,
    ) -> Result<(), Failure> {
        // The executor owns stdout/stderr. Keep prompts and answers off its logs.
        #[cfg(unix)]
        let (listener, address) = {
            let dir = socket_dir(self.ctx.state.root(), &self.spec.attempt.attempt_id);
            private_dir(&dir).map_err(|_| failed())?;
            let path = dir.join("w.sock");
            (
                tokio::net::UnixListener::bind(&path).map_err(|_| failed())?,
                path.display().to_string(),
            )
        };
        #[cfg(not(unix))]
        let (listener, address) = {
            let socket = tokio::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
                .await
                .map_err(|_| failed())?;
            let addr = socket.local_addr().map_err(|_| failed())?;
            (socket, addr.port().to_string())
        };
        let nonce = crate::attempts::runner::new_nonce().map_err(|_| failed())?;
        let child = process.insert(self.start(&address, &nonce).await?);
        let (channel, _) = tokio::select! {
            _=child.wait()=>return Err(failed()),
            result=listener.accept()=>result.map_err(|_|failed())?,
        };
        drop(listener);
        let (reader, mut input) = tokio::io::split(channel);
        let mut out = BufReader::new(reader);
        let ready = read(&mut out).await?;
        if ready["ready"] != true || ready["nonce"] != nonce {
            return Err(failed());
        }
        let template = ready["template"].as_str().map(ToOwned::to_owned);
        loop {
            // Read the journal first. A settled Generate has already queued its request.
            // This worker is the only consumer and finishes the reply before looping.
            let through = link.commands_through();
            report(
                link,
                &self.id,
                Phase::Serving,
                Frame {
                    template: template.clone(),
                    idle_through: inbox.is_empty().then_some(through),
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

async fn read(
    out: &mut BufReader<impl tokio::io::AsyncRead + Unpin>,
) -> Result<serde_json::Value, Failure> {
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
    fn gguf_requires_one_bounded_ticket_and_never_reaches_hf_or_mlx() {
        let mut input: InputSpec = serde_json::from_value(serde_json::json!({
            "name":"model","local_path":"model/model.gguf","sha256":"ab".repeat(32),
            "size":2048,"url":"https://example.invalid/weights"
        }))
        .unwrap();
        let check = |i: &InputSpec| inputs_ok("llama_cpp", std::slice::from_ref(i));
        assert!(check(&input));
        assert!(!inputs_ok("hf-generate", std::slice::from_ref(&input)));
        assert!(!inputs_ok("mlx", std::slice::from_ref(&input)));
        assert!(!inputs_ok("llama_cpp", &[input.clone(), input.clone()]));
        input.file = Some("/outside".into());
        assert!(!check(&input));
        input.file = None;
        input.size = (2 << 30) + 1;
        assert!(!check(&input));
        input.size = 2048;
        input.local_path = "model/../model.gguf".into();
        assert!(!check(&input));
        input.local_path = "model/model.safetensors".into();
        assert!(!check(&input));
        assert!(inputs_ok("hf-generate", std::slice::from_ref(&input)));
        assert!(inputs_ok("mlx", &[input]));
    }

    #[test]
    fn service_uses_the_worker_sandbox_with_reserved_limits() {
        let limits = Limits {
            cpu_millis: Some(1000),
            memory_bytes: Some(2 << 30),
            pids: None,
        };
        let dir = tempfile::tempdir().unwrap();
        let spec = ExecSpec::new("serve-test", "python", &[], dir.path());
        let backend = crate::sandbox::bwrap::Bubblewrap::new(Some("/bin/bwrap".into()));
        let cmd = sandboxed(
            &backend,
            spec,
            limits,
            &["/model".into()],
            &Default::default(),
        )
        .unwrap();
        assert_eq!(cmd.limits, limits);
        assert!(cmd.args.iter().any(|a| a == "--unshare-all"));
        assert!(!cmd.args.iter().any(|a| a == "--share-net"));
        assert!(cmd.args.iter().any(|a| a == "/model"));
    }

    #[test]
    fn serving_obeys_swap_pressure_on_fixed_swap_systems() {
        let memory = crate::hw::cpu::MemoryInfo {
            total_bytes: 100,
            available_bytes: 30,
            swap_total_bytes: 100,
            swap_used_bytes: 98,
        };
        assert_eq!(
            memory_limit(&memory, None, 0.08),
            !cfg!(target_os = "macos")
        );
        assert!(memory_limit(&memory, Some(0.95), 0.08));
    }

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
