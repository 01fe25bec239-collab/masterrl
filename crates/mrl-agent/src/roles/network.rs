//! An attempt's private Docker bridge and its operator-scoped firewall.

use crate::attempts::record::{docker_output, DOCKER_TIMEOUT};
use crate::attempts::AttemptError;
use serde::{Deserialize, Serialize};
use std::net::{IpAddr, SocketAddr};
use std::time::Duration;

const HELPER: &str = "/usr/local/libexec/mrl-rollout-network";
const LABEL: &str = "dev.masterrl.rollout";

/// Enough information to revalidate or remove the exact network after a restart.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PeerNetwork {
    token: String,
    local: IpAddr,
    peer: IpAddr,
    port: u16,
    listening: bool,
}

impl PeerNetwork {
    pub(crate) fn new(
        token: &str,
        rollout: SocketAddr,
        trainer: IpAddr,
        listening: bool,
    ) -> Result<Self, AttemptError> {
        let (local, peer) = if listening {
            (rollout.ip(), trainer)
        } else {
            (trainer, rollout.ip())
        };
        let valid = |ip: IpAddr| !ip.is_loopback() && !ip.is_unspecified() && !ip.is_multicast();
        if !valid(local)
            || !valid(peer)
            || local == peer
            || local.is_ipv4() != peer.is_ipv4()
            || rollout.port() < 1024
        {
            return Err(fail(
                "The measured rollout address, peer, or port cannot be used.",
            ));
        }
        Ok(Self {
            token: token[..16].to_owned(),
            local,
            peer,
            port: rollout.port(),
            listening,
        })
    }

    pub(crate) fn name(&self) -> String {
        format!("mrl-rollout-{}", self.token)
    }

    pub(crate) fn publish(&self) -> Option<String> {
        self.listening
            .then(|| format!("{}:8000", SocketAddr::new(self.local, self.port)))
    }

    /// Apply the guard before Docker creates the bridge or publishes the port.
    pub(crate) async fn prepare(&self) -> Result<(), AttemptError> {
        self.helper(true).await?;
        let name = self.name();
        if !self.verified().await? {
            let mut args = vec![
                "network".to_owned(),
                "create".to_owned(),
                "--label".to_owned(),
                format!("{LABEL}={}", self.token),
                "--opt".to_owned(),
                format!("com.docker.network.bridge.name=mrlb_{}", &self.token[..10]),
            ];
            if self.local.is_ipv6() {
                args.push("--ipv6".into());
            }
            args.push(name);
            let args: Vec<&str> = args.iter().map(String::as_str).collect();
            let created = docker_output(&args, DOCKER_TIMEOUT)
                .await
                .is_some_and(|r| r.status.success());
            if !created {
                return Err(fail("Docker could not create the private rollout network."));
            }
        }
        Ok(())
    }

    /// Stop using the guard only after the attempt's containers and bridge are gone.
    pub(crate) async fn cleanup(&self) -> Result<(), AttemptError> {
        if self.verified().await?
            && !docker_output(&["network", "rm", &self.name()], DOCKER_TIMEOUT)
                .await
                .is_some_and(|r| r.status.success())
        {
            return Err(fail("Docker could not remove the private rollout network."));
        }
        self.helper(false).await
    }

    async fn verified(&self) -> Result<bool, AttemptError> {
        let pattern = format!("{{{{index .Labels \"{LABEL}\"}}}}");
        let output = docker_output(
            &["network", "inspect", "--format", &pattern, &self.name()],
            DOCKER_TIMEOUT,
        )
        .await
        .ok_or_else(|| fail("Docker did not answer while checking the rollout network."))?;
        if !output.status.success() {
            return if String::from_utf8_lossy(&output.stderr).contains("not found")
                || String::from_utf8_lossy(&output.stderr).contains("No such network")
            {
                Ok(false)
            } else {
                Err(fail("Docker could not verify the rollout network."))
            };
        }
        if String::from_utf8_lossy(&output.stdout).trim() != self.token {
            return Err(fail(
                "The rollout network name is already owned by another launch.",
            ));
        }
        Ok(true)
    }

    async fn helper(&self, open: bool) -> Result<(), AttemptError> {
        if !cfg!(target_os = "linux") {
            return Err(fail("Direct rollout networking needs Linux or WSL2."));
        }
        let action = match (open, self.listening) {
            (true, true) => "listen",
            (true, false) => "dial",
            (false, _) => "close",
        };
        let mut command = tokio::process::Command::new("/usr/bin/sudo");
        command
            .args(["-n", HELPER, action, &self.token])
            .kill_on_drop(true);
        if open {
            command.args([
                self.local.to_string(),
                self.port.to_string(),
                self.peer.to_string(),
            ]);
        }
        let output = tokio::time::timeout(Duration::from_secs(10), command.output())
            .await
            .ok()
            .and_then(Result::ok)
            .ok_or_else(|| fail("The rollout network helper did not answer."))?;
        if !output.status.success() {
            let detail = String::from_utf8_lossy(&output.stderr);
            return Err(fail(format!(
                "Install or check the rollout network helper and its local peer policy. {}",
                detail.trim().chars().take(240).collect::<String>()
            )));
        }
        Ok(())
    }
}

fn fail(detail: impl Into<String>) -> AttemptError {
    AttemptError::Spec(detail.into())
}
