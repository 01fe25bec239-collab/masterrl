//! One-click agent install: over SSH to another machine, or on this computer.
//!
//! [`flow::install`] runs the same steps on every target, each recorded in plain words:
//!
//! 1. `connect`: SSH with the host key checked against the core's own `known_hosts` and the
//!    user's own keys (SSH agent, `~/.ssh/config`, `~/.ssh/id_*`), or a password typed once for
//!    this install (never stored). This computer needs no connection.
//! 2. `detect`: the OS and processor (`uname -s -m`). A Windows machine is installed inside
//!    WSL2 (`wsl.exe`); Windows without WSL2 stops with the steps to add it.
//! 3. `upload`: the `mrl-agent` build for that OS and processor (from `[machines]
//!    agent_builds`, or next to this server), skipped when the same file is there; checked by
//!    SHA-256 on the machine before it replaces `~/.local/bin/mrl-agent`.
//! 4. `enroll`: a single-use join token (P18). Over SSH the agent waits on its loopback port
//!    and the core's dialer finishes the enrollment through SSH, so no port is opened on the
//!    machine. A machine already enrolled here keeps its identity (re-runs are idempotent).
//! 5. `service`: `mrl-agent service install` (systemd user unit, launchd agent, or the WSL2
//!    sign-in task), restarted when the program changed. Without a service manager the agent
//!    is started in the background, with a note that it won't start again after a reboot.
//! 6. `verify`: the machine is ONLINE on this core.
//! 7. `doctor`: `mrl-agent doctor --json` on the machine, saved as its Environment Doctor
//!    report.

pub mod flow;
pub mod session;
pub mod store;

use std::path::{Path, PathBuf};
use std::time::Duration;

/// Codes this part adds for installs (guidance/fragments/errors/p33.yaml).
pub mod codes {
    /// The SSH server refused every key and the password.
    pub const SIGN_IN_REFUSED: &str = "MRL-LINK-330";
    /// The machine's OS or processor can't run the agent (or Windows has no WSL2).
    pub const UNSUPPORTED: &str = "MRL-ENV-330";
    /// No `mrl-agent` build for that OS and processor is on this computer.
    pub const NO_BUILD: &str = "MRL-ENV-331";
    /// A step on the machine failed (upload, enroll, service).
    pub const COMMAND_FAILED: &str = "MRL-NODE-330";
    /// The agent was installed but did not come online here in time.
    pub const NOT_ONLINE: &str = "MRL-NODE-331";
    /// Another install for this machine is running.
    pub const BUSY: &str = "MRL-STATE-330";
}

/// Why a step failed: a catalogued code and plain words.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{detail}")]
pub struct InstallError {
    /// Catalogued code, like `MRL-LINK-185`.
    pub code: String,
    /// What happened and what to do.
    pub detail: String,
    /// For an unknown host key: its fingerprint, to confirm.
    pub fingerprint: Option<String>,
}

impl InstallError {
    /// An error with `code`.
    pub fn new(code: &str, detail: impl Into<String>) -> Self {
        Self {
            code: code.to_owned(),
            detail: detail.into(),
            fingerprint: None,
        }
    }

    /// Adds the host key fingerprint to confirm.
    pub fn with_fingerprint(mut self, fp: String) -> Self {
        self.fingerprint = Some(fp);
        self
    }
}

/// Operating systems the agent runs on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, utoipa::ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum Os {
    /// Linux (also inside WSL2).
    Linux,
    /// macOS.
    Macos,
}

impl Os {
    fn as_str(self) -> &'static str {
        match self {
            Self::Linux => "linux",
            Self::Macos => "macos",
        }
    }
}

/// Where the agent goes on a machine.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, utoipa::ToSchema)]
pub struct Platform {
    /// The agent's OS.
    pub os: Os,
    /// `x86_64` or `aarch64`.
    pub arch: String,
    /// True when the machine runs Windows and the agent goes inside WSL2.
    pub wsl: bool,
}

impl Platform {
    /// Plain name, like "Linux on x86-64" or "Windows (WSL2) on x86-64".
    pub fn label(&self) -> String {
        let arch = match self.arch.as_str() {
            "x86_64" => "x86-64",
            "aarch64" => "ARM64",
            a => a,
        };
        match (self.os, self.wsl) {
            (_, true) => format!("Windows (WSL2) on {arch}"),
            (Os::Linux, false) => format!("Linux on {arch}"),
            (Os::Macos, false) => format!("macOS on {arch}"),
        }
    }

    /// The build file name, like `mrl-agent-linux-x86_64`.
    pub fn build_name(&self) -> String {
        format!("mrl-agent-{}-{}", self.os.as_str(), self.arch)
    }
}

/// `uname -s -m` output → OS and processor (`None`: not one the agent supports).
pub fn parse_uname(text: &str) -> Option<(Os, String)> {
    let mut words = text.split_whitespace();
    let os = match words.next()? {
        "Linux" => Os::Linux,
        "Darwin" => Os::Macos,
        _ => return None,
    };
    let arch = match words.next()? {
        "x86_64" | "amd64" => "x86_64",
        "aarch64" | "arm64" => "aarch64",
        _ => return None,
    };
    Some((os, arch.to_owned()))
}

/// This computer's platform, as the agent sees it.
pub fn this_computer() -> Option<Platform> {
    let os = match std::env::consts::OS {
        "linux" => Os::Linux,
        "macos" => Os::Macos,
        _ => return None,
    };
    let arch = match std::env::consts::ARCH {
        "x86_64" => "x86_64",
        "aarch64" => "aarch64",
        _ => return None,
    };
    Some(Platform {
        os,
        arch: arch.to_owned(),
        wsl: false,
    })
}

/// Where `mrl-agent` builds are found.
#[derive(Debug, Clone)]
pub struct Builds {
    /// `[machines] agent_builds`.
    pub dir: Option<PathBuf>,
    /// The folder of the running server (the desktop app ships `mrl-agent` there).
    pub beside: Option<PathBuf>,
}

impl Builds {
    /// Builds from the setting and the running program's folder.
    pub fn new(dir: Option<PathBuf>) -> Self {
        Self {
            dir,
            beside: std::env::current_exe()
                .ok()
                .and_then(|e| e.parent().map(Path::to_path_buf)),
        }
    }

    /// The build for `p`: `<dir>/mrl-agent-<os>-<arch>`, then the same name next to the server,
    /// then a plain `mrl-agent` next to the server when `p` is this computer's platform.
    pub fn find(&self, p: &Platform) -> Result<PathBuf, InstallError> {
        let name = p.build_name();
        let mut tried = Vec::new();
        for dir in [&self.dir, &self.beside].into_iter().flatten() {
            let f = dir.join(&name);
            if f.is_file() {
                return Ok(f);
            }
            tried.push(f.display().to_string());
        }
        let native = this_computer().is_some_and(|me| me.os == p.os && me.arch == p.arch);
        if native {
            if let Some(dir) = &self.beside {
                let f = dir.join(if cfg!(windows) {
                    "mrl-agent.exe"
                } else {
                    "mrl-agent"
                });
                if f.is_file() {
                    return Ok(f);
                }
                tried.push(f.display().to_string());
            }
        }
        Err(InstallError::new(
            codes::NO_BUILD,
            format!(
                "this computer has no agent program for {} (looked for {}); put the {name} build in the folder set as machines.agent_builds",
                p.label(),
                tried.join(", ")
            ),
        ))
    }
}

/// How scripts reach the machine's shell.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Wrap {
    /// A POSIX shell (`sh -c '…'`).
    Posix,
    /// Windows: through WSL2 (`wsl.exe -e sh -c "…"` from cmd.exe).
    Wsl,
}

impl Wrap {
    /// The command line for `script`. Scripts never contain `"` or `%` (checked), so the same
    /// text works inside the double quotes cmd.exe needs.
    pub fn command(self, script: &str) -> Result<String, InstallError> {
        if script.contains(['"', '%', '\n']) {
            return Err(InstallError::new(
                codes::COMMAND_FAILED,
                "an install step can't be sent to this machine safely",
            ));
        }
        Ok(match self {
            Self::Posix => format!("sh -c '{}'", script.replace('\'', r"'\''")),
            Self::Wsl => format!("wsl.exe -e sh -c \"{script}\""),
        })
    }
}

/// Quotes one word for a POSIX shell, without double quotes (see [`Wrap::command`]).
pub fn sh_word(s: &str) -> String {
    if !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_./:@=+,".contains(&b))
    {
        s.to_owned()
    } else {
        format!("'{}'", s.replace('\'', r"'\''"))
    }
}

/// Runs scripts on the machine being installed.
#[async_trait::async_trait]
pub trait Shell: Send + Sync {
    /// Runs the POSIX `script` (wrapped for the machine) with `stdin` as its input, at most
    /// `limit`.
    async fn run(
        &self,
        script: &str,
        stdin: Option<&[u8]>,
        limit: Duration,
    ) -> Result<session::Output, InstallError>;

    /// Runs `command` as the machine's own shell reads it (no wrapper), at most `limit`.
    async fn run_raw(
        &self,
        command: &str,
        limit: Duration,
    ) -> Result<session::Output, InstallError>;
}

/// A shell over an SSH session.
pub struct SshShell<'a> {
    /// The session.
    pub session: &'a session::Session,
    /// How scripts are wrapped.
    pub wrap: Wrap,
}

#[async_trait::async_trait]
impl Shell for SshShell<'_> {
    async fn run(
        &self,
        script: &str,
        stdin: Option<&[u8]>,
        limit: Duration,
    ) -> Result<session::Output, InstallError> {
        let command = self.wrap.command(script)?;
        self.session.run_with_input(&command, stdin, limit).await
    }

    async fn run_raw(
        &self,
        command: &str,
        limit: Duration,
    ) -> Result<session::Output, InstallError> {
        self.session.run(command, limit).await
    }
}

/// A shell on this computer: `sh`, or `wsl.exe -e sh` on Windows.
pub struct LocalShell {
    wrap: Wrap,
}

impl LocalShell {
    /// A shell that wraps scripts like `wrap`.
    pub fn new(wrap: Wrap) -> Self {
        Self { wrap }
    }

    async fn spawn(
        mut cmd: tokio::process::Command,
        stdin: Option<&[u8]>,
        limit: Duration,
    ) -> Result<session::Output, InstallError> {
        use tokio::io::AsyncWriteExt;
        let failed = |e: std::io::Error| InstallError::new(codes::COMMAND_FAILED, format!("{e}"));
        let mut child = cmd
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .map_err(failed)?;
        let mut input = child.stdin.take();
        let run = async {
            if let (Some(i), Some(bytes)) = (input.as_mut(), stdin) {
                i.write_all(bytes).await.map_err(failed)?;
            }
            drop(input);
            child.wait_with_output().await.map_err(failed)
        };
        let out = tokio::time::timeout(limit, run).await.map_err(|_| {
            InstallError::new(
                codes::COMMAND_FAILED,
                format!("a step did not finish within {} s", limit.as_secs()),
            )
        })??;
        Ok(session::Output {
            status: out.status.code().and_then(|c| u32::try_from(c).ok()),
            stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        })
    }
}

#[async_trait::async_trait]
impl Shell for LocalShell {
    async fn run(
        &self,
        script: &str,
        stdin: Option<&[u8]>,
        limit: Duration,
    ) -> Result<session::Output, InstallError> {
        // Same checks as remote scripts, so both run the same text.
        self.wrap.command(script)?;
        let cmd = match self.wrap {
            Wrap::Posix => {
                let mut c = tokio::process::Command::new("sh");
                c.arg("-c").arg(script);
                c
            }
            Wrap::Wsl => {
                let mut c = tokio::process::Command::new("wsl.exe");
                c.args(["-e", "sh", "-c", script]);
                c
            }
        };
        Self::spawn(cmd, stdin, limit).await
    }

    async fn run_raw(
        &self,
        command: &str,
        limit: Duration,
    ) -> Result<session::Output, InstallError> {
        let mut cmd = if cfg!(windows) {
            let mut c = tokio::process::Command::new("cmd");
            c.arg("/c").arg(command);
            c
        } else {
            let mut c = tokio::process::Command::new("sh");
            c.arg("-c").arg(command);
            c
        };
        cmd.kill_on_drop(true);
        Self::spawn(cmd, None, limit).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uname_output_names_the_build() {
        assert_eq!(
            parse_uname("Linux x86_64\n"),
            Some((Os::Linux, "x86_64".into()))
        );
        assert_eq!(
            parse_uname("Darwin arm64"),
            Some((Os::Macos, "aarch64".into()))
        );
        assert_eq!(parse_uname("FreeBSD amd64"), None);
        assert_eq!(parse_uname("Linux i686"), None);
        assert_eq!(parse_uname("'uname' is not recognized"), None);
        let p = Platform {
            os: Os::Linux,
            arch: "aarch64".into(),
            wsl: true,
        };
        assert_eq!(p.build_name(), "mrl-agent-linux-aarch64");
        assert_eq!(p.label(), "Windows (WSL2) on ARM64");
    }

    #[test]
    fn scripts_are_wrapped_for_sh_and_for_cmd_exe() {
        assert_eq!(
            Wrap::Posix.command("echo 'a b'").unwrap(),
            r"sh -c 'echo '\''a b'\'''"
        );
        assert_eq!(
            Wrap::Wsl.command("echo 'a b'").unwrap(),
            "wsl.exe -e sh -c \"echo 'a b'\""
        );
        assert!(Wrap::Wsl.command("echo \"x\"").is_err());
        assert!(Wrap::Posix.command("echo %PATH%").is_err());
        assert_eq!(sh_word("mrlj_ab12_cd"), "mrlj_ab12_cd");
        assert_eq!(sh_word("a b'c"), r"'a b'\''c'");
        assert_eq!(sh_word(""), "''");
    }

    #[tokio::test]
    async fn the_local_shell_runs_the_same_scripts() {
        if cfg!(windows) {
            return; // this computer's install needs a POSIX shell (the agent runs in WSL2)
        }
        let out = LocalShell::new(Wrap::Posix)
            .run("cat; echo done", Some(b"in "), Duration::from_secs(10))
            .await
            .unwrap();
        assert!(out.ok());
        assert_eq!(out.stdout, "in done\n");
        let bad = LocalShell::new(Wrap::Posix)
            .run("echo oops >&2; exit 3", None, Duration::from_secs(10))
            .await
            .unwrap();
        assert_eq!((bad.status, bad.last_line()), (Some(3), "oops".into()));
    }

    #[test]
    fn a_missing_build_names_what_to_put_where() {
        let dir = tempfile::tempdir().unwrap();
        let builds = Builds {
            dir: Some(dir.path().to_path_buf()),
            beside: None,
        };
        let p = Platform {
            os: Os::Linux,
            arch: "aarch64".into(),
            wsl: false,
        };
        let e = builds.find(&p).unwrap_err();
        assert_eq!(e.code, codes::NO_BUILD);
        assert!(e.detail.contains("mrl-agent-linux-aarch64"), "{e}");
        std::fs::write(dir.path().join("mrl-agent-linux-aarch64"), b"x").unwrap();
        assert!(builds
            .find(&p)
            .unwrap()
            .ends_with("mrl-agent-linux-aarch64"));
    }
}
