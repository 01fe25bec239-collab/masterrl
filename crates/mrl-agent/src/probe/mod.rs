//! Bind the Environment Doctor's adapter task name to the right local runtime.
//! The existing materializer checks the actual uv.lock bytes before installation.

use crate::{
    attempts::{spec::is_sha256, AttemptSpec},
    config::AgentConfig,
    AgentContext, AgentError,
};
use std::sync::Arc;
use tokio_util::sync::CancellationToken;

/// Operator-selected Doctor task for one signed adapter bundle.
pub fn task(hash: &str) -> String {
    format!("adapter-{hash}")
}

/// The Python inside the runtime prepared by Environment Doctor.
pub fn interpreter(state: &std::path::Path, hash: &str) -> std::path::PathBuf {
    state
        .join("envs")
        .join(format!("uv-sha256-{hash}"))
        .join(if cfg!(windows) {
            "Scripts/python.exe"
        } else {
            "bin/python"
        })
}

fn check(config: &AgentConfig) -> crate::Result<()> {
    for (name, profile) in &config.task_environments {
        let Some(hash) = name.strip_prefix("adapter-") else {
            continue;
        };
        let lock = profile
            .runtime_ref
            .strip_prefix("uv:sha256:")
            .unwrap_or_default();
        if !is_sha256(hash)
            || !is_sha256(lock)
            || profile.python.as_ref() != Some(&interpreter(&config.state_dir, lock))
            || profile.package.as_deref().is_none_or(str::is_empty)
        {
            return Err(AgentError::Config {
                path: config.source.clone().unwrap_or_default(),
                reason: format!(
                    "For {name}, choose the matching runtime, its Python interpreter and the installed adapter package."
                ),
            });
        }
    }
    Ok(())
}

/// Check the operator-selected installation at Doctor time and again before launch.
pub(crate) async fn verify(
    config: &AgentConfig,
    name: &str,
    attempt: Option<&AttemptSpec>,
) -> bool {
    let Some(digest) = name.strip_prefix("adapter-") else {
        return attempt.is_none();
    };
    let Some(profile) = config.task_environments.get(name) else {
        return false;
    };
    let (Some(lock), Some(python), Some(package)) = (
        profile.runtime_ref.strip_prefix("uv:sha256:"),
        profile.python.as_ref(),
        profile.package.as_ref(),
    ) else {
        return false;
    };
    if !is_sha256(digest) || !is_sha256(lock) || python != &interpreter(&config.state_dir, lock) {
        return false;
    }
    let mut command = tokio::process::Command::new(python);
    command
        .args([
            "-I",
            "-B",
            "-c",
            include_str!("verify.py"),
            package,
            digest,
            lock,
        ])
        .stdin(std::process::Stdio::null())
        .kill_on_drop(true);
    if let Some(spec) = attempt {
        let Some(method) = spec.job_spec["algorithm"].as_str() else {
            return false;
        };
        if spec.roles.len() != 1 || spec.roles[0].runtime_ref != profile.runtime_ref {
            return false;
        }
        command.args([&spec.engine, &spec.engine_version, method]);
    }
    matches!(tokio::time::timeout(std::time::Duration::from_secs(30), command.output()).await, Ok(Ok(output)) if output.status.success())
}

/// Check operator mappings at each start, including after an interrupted install.
pub struct AdapterProfiles;

#[async_trait::async_trait]
impl crate::registry::AgentService for AdapterProfiles {
    fn name(&self) -> &'static str {
        "adapter_profiles"
    }
    async fn run(&self, ctx: Arc<AgentContext>, shutdown: CancellationToken) -> crate::Result<()> {
        check(&ctx.config)?;
        shutdown.cancelled().await;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn task_cannot_prepare_a_different_lock() {
        let mut cfg = AgentConfig::default();
        let name = task(&"a".repeat(64));
        cfg.task_environments.insert(
            name.clone(),
            crate::config::TaskEnvironment {
                runtime_ref: format!("uv:sha256:{}", "b".repeat(64)),
                python: Some(interpreter(&cfg.state_dir, &"a".repeat(64))),
                package: Some("mrl-adapter-hello".into()),
            },
        );
        assert!(check(&cfg).is_err());
        cfg.task_environments.get_mut(&name).unwrap().runtime_ref =
            format!("uv:sha256:{}", "a".repeat(64));
        check(&cfg).unwrap();
        cfg.task_environments.get_mut(&name).unwrap().python = Some("/other/python".into());
        assert!(check(&cfg).is_err());
    }
}
