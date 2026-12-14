//! Optional restricted Docker execution for one distributed trainer.
use crate::attempts::{
    runner::docker_run_args,
    spec::{RoleSpec, RuntimeKind, RuntimeSpec},
};
use crate::exec::Limits;
use std::path::Path;

/// An invalid local policy must fail closed.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// Only a preloaded, digest-pinned image can run.
    #[error("Use a local trainer image pinned by its SHA-256 digest.")]
    Image,
    /// The Docker daemon must not interpret host names, mounts or environment options from a job.
    #[error("Use private agent paths, a non-root account and a dedicated training network.")]
    Isolation,
    /// Unbounded jobs cannot run in this mode.
    #[error("Set CPU and memory limits for this worker and assign at most one GPU.")]
    Limits,
}

/// Trusted agent inputs. Only the provisioner can supply the ID of an isolated peer network.
pub struct Worker<'a> {
    /// Agent-generated container name.
    pub name: &'a str,
    /// Private attempt directory.
    pub job_dir: &'a Path,
    /// Private agent socket directory.
    pub socket_dir: &'a Path,
    /// Docker network ID after the operator's peer firewall is applied, or no network.
    pub network_id: Option<&'a str>,
    /// A single trainer role.
    pub role: &'a RoleSpec,
    /// Resource limits from the reservation.
    pub limits: &'a Limits,
}

impl Worker<'_> {
    /// Build argv directly. P20 supplies the read-only inputs and socket and the
    /// writable staging mount. No secret value is passed on the command line.
    pub fn args(&self, worker_args: &[String]) -> Result<Vec<String>, Error> {
        let runtime = RuntimeSpec {
            runtime_ref: self.role.runtime_ref.clone(),
            project: None,
            package: None,
        };
        let Ok(RuntimeKind::Container { image }) = runtime.kind() else {
            return Err(Error::Image);
        };
        if !image
            .as_bytes()
            .first()
            .is_some_and(u8::is_ascii_alphanumeric)
            || !image
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"/:_.@-".contains(&b))
        {
            return Err(Error::Image);
        }
        let valid = |path: &Path| {
            path.is_absolute()
                && path
                    .to_str()
                    .is_some_and(|s| !s.contains([':', ',', '\n', '\r']))
                && path
                    .components()
                    .all(|c| !matches!(c, std::path::Component::ParentDir))
                && path.parent().is_some()
        };
        if !valid(self.job_dir)
            || !valid(self.socket_dir)
            || !self.name.starts_with("mrl-")
            || !self
                .name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"_-".contains(&b))
            || self
                .network_id
                .is_some_and(|id| !crate::attempts::spec::is_sha256(id))
        {
            return Err(Error::Isolation);
        }
        let mut limits = *self.limits;
        if self.role.kind != "trainer"
            || self.role.count != 1
            || self.role.gpus.len() > 1
            || limits.memory_bytes.unwrap_or_default() < 6 << 20
            || limits.cpu_millis.unwrap_or_default() == 0
            || limits.pids == Some(0)
        {
            return Err(Error::Limits);
        }
        limits.pids = Some(limits.pids.unwrap_or(512).min(512));
        if !non_root() {
            return Err(Error::Isolation);
        }
        let mut args = docker_run_args(
            self.name,
            &image,
            self.job_dir,
            Some(self.socket_dir),
            self.role,
            &limits,
            [
                "MRL_WORKER_NONCE",
                "MRL_ATTEMPT_TOKEN",
                "MRL_ENVIRONMENT_DIGEST",
                "MRL_ROLE_ID",
                "GLOO_SOCKET_IFNAME",
                "NCCL_SOCKET_IFNAME",
                "NCCL_NET",
                "NCCL_IB_DISABLE",
                "TORCH_NCCL_ASYNC_ERROR_HANDLING",
            ]
            .into_iter(),
            worker_args,
            self.network_id,
        );
        let mut extra = vec![
            "--pull=never",
            "--read-only",
            "--ipc=private",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,nodev,size=256m",
            "--env",
            "HOME=/tmp",
        ];
        if self.network_id.is_none() {
            extra.extend(["--cap-drop", "ALL", "--security-opt", "no-new-privileges"]);
        }
        args.splice(1..1, extra.into_iter().map(str::to_owned));
        Ok(args)
    }
}

#[cfg(unix)]
fn non_root() -> bool {
    !nix::unistd::getuid().is_root()
}

#[cfg(not(unix))]
fn non_root() -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_host_network_unpinned_image_and_mount_injection() {
        let role = RoleSpec {
            role_id: "trainer".into(),
            kind: "trainer".into(),
            count: 1,
            primary: true,
            gpus: vec![2],
            runtime_ref: format!("oci:trainer@sha256:{}", "a".repeat(64)),
        };
        let limits = Limits {
            cpu_millis: Some(2000),
            memory_bytes: Some(1 << 30),
            pids: None,
        };
        let mut w = Worker {
            name: "mrl-test",
            job_dir: Path::new("/job/one"),
            socket_dir: Path::new("/s/one"),
            network_id: Some("host"),
            role: &role,
            limits: &limits,
        };
        assert!(matches!(w.args(&[]), Err(Error::Isolation)));
        w.network_id = None;
        #[cfg(unix)]
        if !nix::unistd::getuid().is_root() {
            let args = w.args(&[]).unwrap().join(" ");
            for flag in [
                "--pull=never",
                "--read-only",
                "--cap-drop ALL",
                "--security-opt no-new-privileges",
                "--network none",
                "--pids-limit 512",
                "--memory-swap",
                "--user",
            ] {
                assert!(args.contains(flag));
            }
        }
        w.socket_dir = Path::new("/s:/etc");
        assert!(matches!(w.args(&[]), Err(Error::Isolation)));
        let mut bad = role.clone();
        bad.runtime_ref = "oci:latest".into();
        w.role = &bad;
        assert!(matches!(w.args(&[]), Err(Error::Image)));
        let malicious = RoleSpec {
            runtime_ref: format!("oci:--privileged@sha256:{}", "a".repeat(64)),
            ..role.clone()
        };
        w.role = &malicious;
        assert!(matches!(w.args(&[]), Err(Error::Image)));
    }
}
