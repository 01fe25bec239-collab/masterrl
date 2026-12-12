//! Custom command providers: the user's program runs in the agent's `command` sandbox
//! profile (P29), on this computer (Solo cores only).
//!
//! The contract: the prompt is the command's standard input, the answer is its standard
//! output. No shell ever sees user text: the program and its arguments are passed as they
//! are behind a fixed `/bin/sh -c 'exec "$@" < "$MRL_PROMPT_FILE"'` (the script is a
//! constant, the user's words are positional parameters), and `{model}` only replaces a
//! whole argument. The sandbox shows the system folders, the folders the user named (never
//! MasterRL's data folders), the prompt file and a scratch output folder. The network is off
//! unless the provider allows it; the time and output limits stop the command (MRL-RWD-298).
//! The key, when the provider has one, is the only credential: `MRL_PROVIDER_KEY`.

use super::connect::{Answer, CallError};
use super::spec::CommandTemplate;
use crate::seams::Secret;
use mrl_agent::exec::logs::LogMask;
use mrl_agent::sandbox::profiles::command::{self as profile, CommandSpec};
use mrl_agent::sandbox::profiles::{Ending, ProfileError};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use tokio_util::sync::CancellationToken;

/// The fixed wrapper script: the user's program with the prompt file as standard input.
const WRAPPER: &str = r#"exec "$@" < "$MRL_PROMPT_FILE""#;

/// Most prompt bytes handed to a command.
pub const MAX_PROMPT: usize = 256 * 1024;

/// Runs custom commands.
#[derive(Debug, Clone)]
pub struct Runner {
    /// Folders the command must never see.
    pub forbidden: Vec<PathBuf>,
    /// Where scratch folders are made.
    pub scratch: PathBuf,
}

/// The program and arguments the sandbox runs: the wrapper, then the user's own words.
pub fn argv(tpl: &CommandTemplate, model: &str) -> (String, Vec<String>) {
    let mut args = vec![
        "-c".to_owned(),
        WRAPPER.to_owned(),
        "mrl-command".to_owned(),
    ];
    args.push(tpl.program.clone());
    args.extend(tpl.args.iter().map(|a| {
        if a == "{model}" {
            model.to_owned()
        } else {
            a.clone()
        }
    }));
    ("/bin/sh".to_owned(), args)
}

fn sandbox_error(e: &ProfileError) -> CallError {
    match e {
        ProfileError::UserCodeRefused(_) => CallError::Sandbox(
            "Custom commands need Linux with bubblewrap, which isn't available here.".into(),
        ),
        ProfileError::CommandLimit(why) => {
            CallError::Command(format!("The command was stopped: {why}."))
        }
        ProfileError::Violation(_) => CallError::Command(
            "The sandbox stopped the command: it tried something commands may not do.".into(),
        ),
        ProfileError::Agent(_) => {
            CallError::Command("The command could not be started in its sandbox.".into())
        }
    }
}

impl Runner {
    /// The sandbox backend for commands, or why there is none.
    fn backend() -> Result<Box<dyn mrl_agent::sandbox::SandboxBackend>, CallError> {
        let b = mrl_agent::sandbox::select(&mrl_agent::config::SandboxConfig::default()).map_err(
            |_| {
                CallError::Sandbox(
                    "Custom commands need Linux with bubblewrap, which isn't available here."
                        .into(),
                )
            },
        )?;
        if !b.isolates() {
            return Err(CallError::Sandbox(
                "Custom commands need Linux with bubblewrap, which isn't available here.".into(),
            ));
        }
        Ok(b)
    }

    /// True when commands can run on this computer.
    pub fn available() -> bool {
        Self::backend().is_ok()
    }

    /// Bound the command by both the template and provider time limits.
    pub fn bounded_template(tpl: &CommandTemplate, timeout_seconds: u32) -> CommandTemplate {
        CommandTemplate {
            timeout_seconds: tpl.timeout_seconds.min(timeout_seconds),
            ..tpl.clone()
        }
    }

    /// One answer from the command for `prompt`.
    pub async fn answer(
        &self,
        tpl: &CommandTemplate,
        model: &str,
        key: Option<&Secret>,
        prompt: &str,
        cancel: CancellationToken,
    ) -> Result<Answer, CallError> {
        let backend = Self::backend()?;
        self.answer_with(backend.as_ref(), tpl, model, key, prompt, cancel)
            .await
    }

    /// [`Self::answer`] with an explicit sandbox backend.
    pub async fn answer_with(
        &self,
        backend: &dyn mrl_agent::sandbox::SandboxBackend,
        tpl: &CommandTemplate,
        model: &str,
        key: Option<&Secret>,
        prompt: &str,
        cancel: CancellationToken,
    ) -> Result<Answer, CallError> {
        if prompt.len() > MAX_PROMPT {
            return Err(CallError::Command(
                "The prompt is larger than 256 KiB, the most a command gets.".into(),
            ));
        }
        std::fs::create_dir_all(&self.scratch).map_err(|_| {
            CallError::Command("The command's scratch folder can't be made.".into())
        })?;
        let dir = tempfile::Builder::new()
            .prefix("cmd-")
            .tempdir_in(&self.scratch)
            .map_err(|_| {
                CallError::Command("The command's scratch folder can't be made.".into())
            })?;
        let work = dir.path().join("work");
        std::fs::create_dir_all(&work)
            .and_then(|()| std::fs::create_dir_all(dir.path().join("staging")))
            .map_err(|_| {
                CallError::Command("The command's scratch folder can't be made.".into())
            })?;
        let prompt_file = work.join("prompt.txt");
        std::fs::write(&prompt_file, prompt.as_bytes()).map_err(|_| {
            CallError::Command("The prompt can't be written for the command.".into())
        })?;
        let (program, args) = argv(tpl, model);
        let mut env = vec![
            ("MRL_PROMPT_FILE".to_owned(), path_text(&prompt_file)),
            ("PATH".to_owned(), "/usr/local/bin:/usr/bin:/bin".to_owned()),
            ("LANG".to_owned(), "C.UTF-8".to_owned()),
            ("HOME".to_owned(), "/tmp".to_owned()),
        ];
        if let Some(k) = key {
            env.push(("MRL_PROVIDER_KEY".to_owned(), k.expose().to_owned()));
        }
        let spec = CommandSpec {
            name: format!("provider-cmd-{}", uuid::Uuid::now_v7().simple()),
            dir: dir.path().to_path_buf(),
            program,
            args,
            env,
            read_paths: tpl.read_paths.iter().map(PathBuf::from).collect(),
            forbidden: self.forbidden.clone(),
            network: tpl.network,
            timeout: Duration::from_secs(u64::from(tpl.timeout_seconds)),
            output_cap: tpl.output_limit_bytes,
            limits: mrl_agent::exec::Limits::default(),
        };
        let executor = mrl_agent::exec::process::ProcessExecutor::new(
            &mrl_agent::config::ExecConfig::default(),
        )
        .map_err(|_| CallError::Command("The command could not be started.".into()))?;
        let mask = key.and_then(|key| LogMask::new(key.expose())).map(Arc::new);
        let executor = match &mask {
            Some(mask) => executor.with_log_mask(mask.clone()),
            None => executor,
        };
        let result = profile::run(&executor, backend, &spec, cancel)
            .await
            .map_err(|e| sandbox_error(&e))?;
        if mask.is_some_and(|mask| mask.was_seen()) {
            return Err(CallError::Command(
                "The command printed its credential.".into(),
            ));
        }
        match result.ending {
            Ending::Ok => {}
            Ending::OutOfMemory => {
                return Err(CallError::Command(
                    "The command used more memory than its limit.".into(),
                ))
            }
            Ending::Failed(_) | Ending::Violation(_) => {
                return Err(CallError::Command(match result.report.code {
                    Some(c) => format!(
                        "The command ended with exit code {c}. Run it by hand with the same prompt to see why."
                    ),
                    None => "The command was stopped by a signal.".into(),
                }))
            }
        }
        let out = std::fs::read(dir.path().join("logs").join("stdout.log"))
            .map_err(|_| CallError::Command("The command's answer can't be read.".into()))?;
        let text = String::from_utf8_lossy(&out).trim().to_owned();
        if text.is_empty() {
            return Err(CallError::Command(
                "The command printed nothing. It must print the answer on standard output.".into(),
            ));
        }
        Ok(Answer {
            text,
            tokens_in: None,
            tokens_out: None,
        })
    }
}

fn path_text(p: &Path) -> String {
    p.to_string_lossy().into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tpl(program: &str, args: &[&str]) -> CommandTemplate {
        CommandTemplate {
            program: program.into(),
            args: args.iter().map(|a| (*a).to_owned()).collect(),
            network: false,
            read_paths: vec![],
            timeout_seconds: 5,
            output_limit_bytes: 4096,
        }
    }

    #[test]
    fn user_words_are_arguments_never_script() {
        let hostile = "$(touch /tmp/pwned); `id` && rm -rf ~ | cat";
        let (program, args) = argv(&tpl("/usr/bin/ai", &["--model", "{model}", hostile]), "m1");
        assert_eq!(program, "/bin/sh");
        assert_eq!(args[0], "-c");
        assert_eq!(args[1], WRAPPER, "the script is a constant");
        assert_eq!(&args[3..], ["/usr/bin/ai", "--model", "m1", hostile]);
        // `{model}` replaces a whole argument only.
        let (_, args) = argv(&tpl("/usr/bin/ai", &["x{model}"]), "m1");
        assert_eq!(args[4], "x{model}");
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    #[ignore = "needs Linux bubblewrap with user namespaces"]
    async fn bubblewrap_provider_runs_with_stdin_network_and_output_limits() {
        if !Runner::available() && std::env::var_os("MRL_TEST_PROVIDER_SANDBOX").is_none() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let runner = Runner {
            forbidden: vec![],
            scratch: dir.path().to_path_buf(),
        };
        let run = |tpl| {
            let runner = &runner;
            async move {
                runner
                    .answer(&tpl, "", None, "one prompt", CancellationToken::new())
                    .await
            }
        };

        let literal = "literal ; with $(substitution) and spaces";
        let input = tpl(
            "/bin/sh",
            &["-c", r#"printf '%s\n' "$1"; /bin/cat"#, "format", literal],
        );
        let answer = run(input).await.unwrap();
        assert_eq!(answer.text, format!("{literal}\none prompt"));

        let credential = Secret::new("fixture-provider-key");
        for print in [
            r#"printf '%s' "$MRL_PROVIDER_KEY""#,
            r#"printf OK; printf '%s' "$MRL_PROVIDER_KEY" >&2"#,
        ] {
            let err = runner
                .answer(
                    &tpl("/bin/sh", &["-c", print]),
                    "",
                    Some(&credential),
                    "fixture prompt",
                    CancellationToken::new(),
                )
                .await
                .unwrap_err();
            assert_eq!(err.to_string(), "The command printed its credential.");
        }

        let mut ns = tpl("/usr/bin/readlink", &["/proc/self/ns/net"]);
        let host = std::fs::read_link("/proc/self/ns/net").unwrap();
        assert_ne!(run(ns.clone()).await.unwrap().text, host.to_string_lossy());
        ns.network = true;
        assert_eq!(run(ns).await.unwrap().text, host.to_string_lossy());

        let slow = Runner::bounded_template(&tpl("/bin/sleep", &["10"]), 1);
        let err = run(slow).await.unwrap_err();
        assert!(err.to_string().contains("ran longer"), "{err}");

        let err = run(tpl("/usr/bin/head", &["-c", "8192", "/dev/zero"]))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("printed more"), "{err}");
    }

    #[test]
    fn without_an_isolating_sandbox_commands_are_refused_plainly() {
        let r = Runner {
            forbidden: vec![],
            scratch: std::env::temp_dir().join("mrl-p39-cmd-test"),
        };
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let e = rt
            .block_on(r.answer_with(
                &mrl_agent::sandbox::NoSandbox,
                &tpl("/bin/cat", &[]),
                "",
                None,
                "hi",
                CancellationToken::new(),
            ))
            .unwrap_err();
        assert_eq!(e.code().to_string(), "MRL-CAP-390");
    }
}
