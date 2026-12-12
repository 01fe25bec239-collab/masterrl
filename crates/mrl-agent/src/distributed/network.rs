//! A worker can only join a network provisioned for this exact set of peer IPs.
//! Names and paths never come from the job. Linux namespaces are pinned by the
//! operator under /run, with the user namespace owned by the agent's UID.
use super::Rendezvous;
use crate::attempts::record::{docker_output, DOCKER_TIMEOUT};
use crate::attempts::AttemptError;
use crate::exec::ExecSpec;

fn unavailable() -> AttemptError {
    AttemptError::Spec(
        "Set up a private trainer network for the machines that passed Link Doctor.".into(),
    )
}

impl Rendezvous {
    fn network_name(&self) -> String {
        let ips = std::iter::once(&self.local)
            .chain(&self.peers)
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(",");
        format!("mrl-trainers-{}", mrl_storage::sha256_hex(ips.as_bytes()))
    }

    /// Only the provisioner can create a peer-restricted network with this name.
    /// Resolve its immutable ID before launch. Never use Docker's default bridge.
    pub(crate) async fn docker_network(&self) -> Result<String, AttemptError> {
        let out = docker_output(
            &[
                "network",
                "inspect",
                "--format",
                "{{.Id}}",
                &self.network_name(),
            ],
            DOCKER_TIMEOUT,
        )
        .await
        .ok_or_else(unavailable)?;
        let id = String::from_utf8_lossy(&out.stdout).trim().to_owned();
        if !out.status.success() || !crate::attempts::spec::is_sha256(&id) {
            return Err(unavailable());
        }
        Ok(id)
    }

    /// Enter the provisioned network before starting the normal worker sandbox.
    /// The agent itself keeps its connection to the server. No privilege elevation.
    pub(crate) fn confine(&self, spec: ExecSpec) -> Result<ExecSpec, AttemptError> {
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::fs::MetadataExt;
            let dir = format!("/run/{}", self.network_name());
            for kind in ["user", "net"] {
                let pin = std::fs::metadata(format!("{dir}/{kind}")).map_err(|_| unavailable())?;
                let host = std::fs::metadata(format!("/proc/self/ns/{kind}"))
                    .map_err(|_| unavailable())?;
                if pin.dev() != host.dev() || pin.ino() == host.ino() {
                    return Err(unavailable());
                }
            }
            let mut args = vec![
                format!("--user={dir}/user"),
                format!("--net={dir}/net"),
                "--preserve-credentials".into(),
                "--".into(),
                spec.program,
            ];
            args.extend(spec.args);
            return Ok(ExecSpec {
                program: "/usr/bin/nsenter".into(),
                args,
                ..spec
            });
        }
        #[cfg(target_os = "macos")]
        if self.local.is_loopback() {
            // Local Gloo uses ephemeral TCP ports and the existing Unix worker socket.
            let policy = r#"(version 1)(allow default)(deny network*)
                (allow network* (local unix-socket) (remote unix-socket)
                    (local ip "localhost:*") (remote ip "localhost:*"))"#;
            let mut args = vec!["-p".into(), policy.into(), spec.program];
            args.extend(spec.args);
            return Ok(ExecSpec {
                program: "/usr/bin/sandbox-exec".into(),
                args,
                ..spec
            });
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = spec;
            Err(unavailable())
        }
    }
}
