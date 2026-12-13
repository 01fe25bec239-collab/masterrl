//! Bind the Environment Doctor's adapter task name to the right local runtime.
//! The existing materializer checks the actual uv.lock bytes before installation.

use crate::{config::AgentConfig, AgentContext, AgentError};
use std::sync::Arc;
use tokio_util::sync::CancellationToken;

/// Operator-selected Doctor task for one signed adapter lock.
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
        if hash.len() != 64
            || !hash
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
            || profile.runtime_ref != format!("uv:sha256:{hash}")
            || profile.python.as_ref() != Some(&interpreter(&config.state_dir, hash))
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
