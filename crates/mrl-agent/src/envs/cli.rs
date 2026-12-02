//! Local commands that prepare a verified task runtime or inspect an existing Python.

use super::{Envs, RuntimeKind, RuntimeSpec};
use crate::{attempts::AttemptError, config::AgentConfig, AgentContext, AgentError};
use std::path::{Path, PathBuf};
use std::process::{ExitCode, Stdio};
use std::time::Duration;

#[derive(Debug, clap::Subcommand)]
/// Task environment operations.
pub enum EnvCommand {
    /// Prepare a verified runtime. Repeat the same command to resume interrupted downloads.
    Prepare {
        /// A JSON RuntimeSpec for the task.
        #[arg(long)]
        spec: PathBuf,
    },
    /// Inspect an existing Python without installing or changing packages.
    Check {
        /// Absolute path of the Python interpreter to check.
        #[arg(long)]
        python: PathBuf,
        /// Adapter distribution the task needs, e.g. mrl-adapter-trl.
        #[arg(long)]
        package: String,
    },
}

/// Runs an environment command with an explicit exit status.
pub async fn cli(config: Option<&Path>, cmd: EnvCommand) -> ExitCode {
    let result = match cmd {
        EnvCommand::Prepare { spec } => prepare(config, &spec).await,
        EnvCommand::Check { python, package } => check(&python, &package)
            .await
            .map(|report| print!("{report}")),
    };
    if let Err(e) = result {
        eprintln!("mrl-agent: {}", e.explain());
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

async fn prepare(config: Option<&Path>, spec: &Path) -> Result<(), AttemptError> {
    let bytes = tokio::fs::read(spec)
        .await
        .map_err(|e| AgentError::state(spec, e))?;
    let mut runtime: RuntimeSpec =
        serde_json::from_slice(&bytes).map_err(|e| AttemptError::Spec(e.to_string()))?;
    if let Some(project) = &mut runtime.project {
        if project.is_relative() {
            *project = spec.parent().unwrap_or(Path::new(".")).join(&*project);
        }
    }
    let (config, _) = AgentConfig::load(config)?;
    let _writer = super::lock_state(&config.state_dir)?;
    if let RuntimeKind::Process { lock_sha256 } = runtime.kind()? {
        if runtime.project.is_none() {
            runtime.project = super::builtin::project(&config.state_dir, &lock_sha256)?;
        }
    }
    let ctx = AgentContext::from_config(config)?;
    let envs = Envs::open(ctx.state.root(), ctx.cache)?;
    let holder = "doctor-prepare";
    envs.unpin_all(holder)?;
    let result = envs
        .materialize(&runtime, holder, &|progress| {
            if let Ok(line) = serde_json::to_string(&progress) {
                println!("{line}");
            }
        })
        .await;
    let released = envs.unpin_all(holder);
    result?;
    released?;
    Ok(())
}

pub(super) async fn check(python: &Path, package: &str) -> Result<String, AttemptError> {
    if !python.is_absolute() || !python.is_file() {
        return Err(AttemptError::Spec(
            "choose the absolute path to an existing Python interpreter".into(),
        ));
    }
    if package.is_empty()
        || !package
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
    {
        return Err(AttemptError::Spec(
            "choose a task adapter package name".into(),
        ));
    }
    const INSPECT: &str = r#"
import importlib.metadata as metadata
import json
import sys

if sys.version_info < (3, 12):
    sys.exit("Python 3.12 or newer is needed.")
try:
    adapter = metadata.distribution(sys.argv[1])
    runtime = metadata.distribution("mrl-runtime")
except metadata.PackageNotFoundError as error:
    sys.exit(f"{error.name} is missing from the selected Python.")
if not any(e.group == "console_scripts" and e.name == "mrl-worker" for e in runtime.entry_points):
    sys.exit("The selected Python has no mrl-worker entry point.")
print(json.dumps({"python": sys.version.split()[0], "adapter": adapter.version, "runtime": runtime.version}))
"#;
    let failure = |reason: String| AgentError::Exec {
        program: "Python environment check".into(),
        reason,
    };
    let mut command = tokio::process::Command::new(python);
    command
        .args(["-I", "-B", "-c", INSPECT, package])
        .stdin(Stdio::null())
        .kill_on_drop(true);
    let checked = tokio::time::timeout(Duration::from_secs(15), command.output())
        .await
        .map_err(|_| failure("the interpreter did not answer in 15 seconds".into()))?
        .map_err(|e| failure(e.to_string()))?;
    if !checked.status.success() {
        return Err(failure(String::from_utf8_lossy(&checked.stderr).trim().to_owned()).into());
    }
    let uv = super::which("uv")
        .ok_or_else(|| AttemptError::UvMissing("install uv to check Python dependencies".into()))?;
    let mut command = tokio::process::Command::new(uv);
    command
        .args(["--offline", "--no-cache", "pip", "check", "--python"])
        .arg(python)
        .stdin(Stdio::null())
        .kill_on_drop(true);
    let checked_deps = tokio::time::timeout(Duration::from_secs(30), command.output())
        .await
        .map_err(|_| failure("dependency checks did not finish in 30 seconds".into()))?
        .map_err(|e| failure(e.to_string()))?;
    if !checked_deps.status.success() {
        return Err(failure(
            String::from_utf8_lossy(&checked_deps.stderr)
                .trim()
                .to_owned(),
        )
        .into());
    }
    Ok(String::from_utf8_lossy(&checked.stdout).into_owned())
}
