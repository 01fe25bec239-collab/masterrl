//! Role process supervision and model readiness.

use super::exec::{ExecSpec, Executor};
use std::collections::HashSet;
use std::net::SocketAddr;
use std::time::Duration;
use tokio::task::JoinSet;
use tokio_util::sync::CancellationToken;

/// The expected model at the role's agent-assigned endpoint.
pub struct ModelProbe {
    /// Bind address inside the isolated role network.
    pub endpoint: SocketAddr,
    /// Staged model identifier reported by the service.
    pub model: String,
}

/// A role's fully sandboxed P20 command with its own cgroup name and device mask.
pub struct RoleProcess {
    /// The wrapped command produced by the runner.
    pub command: ExecSpec,
    /// The primary's successful exit completes the attempt.
    pub primary: bool,
    /// Gate later roles on both service health and a loaded model.
    pub probe: Option<ModelProbe>,
}

impl ModelProbe {
    async fn ready(&self, client: &reqwest::Client) -> bool {
        let base = format!("http://{}", self.endpoint);
        let Ok(response) = client.get(format!("{base}/health")).send().await else {
            return false;
        };
        if response.status() != reqwest::StatusCode::OK {
            return false;
        }
        let Ok(mut response) = client.get(format!("{base}/v1/models")).send().await else {
            return false;
        };
        if response.status() != reqwest::StatusCode::OK {
            return false;
        }
        let mut body = Vec::new();
        loop {
            match response.chunk().await {
                Ok(Some(chunk)) if body.len() + chunk.len() <= 65536 => {
                    body.extend_from_slice(&chunk)
                }
                Ok(None) => break,
                _ => return false,
            }
        }
        let Ok(models) = serde_json::from_slice::<serde_json::Value>(&body) else {
            return false;
        };
        models["data"].as_array().is_some_and(|rows| {
            rows.iter()
                .any(|r| r["id"].as_str() == Some(self.model.as_str()))
        })
    }
}

/// Failure while preparing, monitoring or stopping an attempt role.
#[derive(Debug, thiserror::Error)]
pub enum RoleError {
    /// The role list cannot describe an attempt.
    #[error("{0}")]
    Invalid(&'static str),
    /// A role did not load the required model within the startup budget.
    #[error("Model {0} did not become ready.")]
    ModelTimeout(String),
    /// The attempt was stopped externally.
    #[error("Attempt stopped.")]
    Stopped,
    /// An unexpected process exit or executor error.
    #[error("{0}")]
    Process(String),
    /// The local health client could not be created.
    #[error(transparent)]
    Http(#[from] reqwest::Error),
    /// A watcher failed while supervising the attempt.
    #[error(transparent)]
    Watch(#[from] tokio::task::JoinError),
}

/// Starts secondaries before the primary and reaps every role before returning.
pub async fn run_group(
    executor: &dyn Executor,
    mut roles: Vec<RoleProcess>,
    shutdown: CancellationToken,
    ready_timeout: Duration,
) -> Result<(), RoleError> {
    if roles.iter().filter(|r| r.primary).count() != 1 {
        return Err(RoleError::Invalid("Select one primary role."));
    }
    let mut names = HashSet::new();
    if !roles.iter().all(|r| names.insert(&r.command.name)) {
        return Err(RoleError::Invalid("Each role needs its own process name."));
    }
    roles.sort_by_key(|r| r.primary);
    let client = reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(2))
        .build()?;
    let stop = shutdown.child_token();
    let mut children = JoinSet::new();
    let mut outcome = start_and_wait(
        executor,
        roles,
        &client,
        &stop,
        ready_timeout,
        &mut children,
    )
    .await;
    stop.cancel();
    while let Some(result) = children.join_next().await {
        outcome = outcome.and(finished(Some(result)));
    }
    if shutdown.is_cancelled() {
        return Err(RoleError::Stopped);
    }
    outcome
}

async fn start_and_wait(
    executor: &dyn Executor,
    roles: Vec<RoleProcess>,
    client: &reqwest::Client,
    stop: &CancellationToken,
    timeout: Duration,
    children: &mut JoinSet<Result<(), RoleError>>,
) -> Result<(), RoleError> {
    for role in roles {
        if stop.is_cancelled() {
            return Err(RoleError::Stopped);
        }
        let name = role.command.name.clone();
        let mut child = executor
            .spawn(role.command)
            .await
            .map_err(|e| RoleError::Process(e.to_string()))?;
        let cancel = stop.clone();
        children.spawn(async move {
            let report = tokio::select! {
                r = child.wait() => r,
                () = cancel.cancelled() => {
                    child.stop(Duration::from_secs(2)).await.map_err(|e| RoleError::Process(e.to_string()))?;
                    return Ok(());
                }
            }.map_err(|e| RoleError::Process(e.to_string()))?;
            if role.primary && report.success() {
                Ok(())
            } else {
                Err(RoleError::Process(format!("Role {name} exited (code {:?}, signal {:?}).", report.code, report.signal)))
            }
        });
        if let Some(probe) = role.probe {
            let ready = async {
                while !probe.ready(client).await {
                    tokio::time::sleep(Duration::from_millis(100)).await;
                }
            };
            tokio::select! {
                biased;
                () = stop.cancelled() => return Err(RoleError::Stopped),
                r = tokio::time::timeout(timeout, ready) => r.map_err(|_| RoleError::ModelTimeout(probe.model))?,
                result = children.join_next() => {
                    finished(result)?;
                    return Err(RoleError::Process(format!(
                        "The role exited before loading model {}.", probe.model
                    )));
                }
            }
        }
    }
    tokio::select! {
        result = children.join_next() => finished(result),
        () = stop.cancelled() => Err(RoleError::Stopped),
    }
}

fn finished(
    result: Option<Result<Result<(), RoleError>, tokio::task::JoinError>>,
) -> Result<(), RoleError> {
    result.ok_or(RoleError::Invalid("No role was running."))??
}
