//! Environment Doctor actions use only this machine's locally selected profiles.

use std::sync::Arc;
use std::time::Duration;

use mrl_proto::agent::v1::{EnvironmentProbe, ProbeResult};
use serde_json::{json, Value};
use tokio::sync::watch;

use crate::attempts::runner::Shared;
use crate::attempts::{send_event, AttemptError, AttemptEvent};

use super::{RuntimeKind, RuntimeSpec};

const HOLDER: &str = "doctor-prepare";

pub(crate) fn reply(id: &str, update: Value) -> ProbeResult {
    ProbeResult {
        request_id: id.to_owned(),
        doctor_report_json: Some(update.to_string()),
        ..Default::default()
    }
}

pub(crate) async fn run(shared: &Arc<Shared>, id: &str, probe: &EnvironmentProbe) -> Value {
    let profiles = &shared.ctx.config.task_environments;
    if probe.task.is_empty() && !probe.check_python {
        let profiles: Vec<_> = profiles
            .iter()
            .map(|(task, spec)| {
                json!({
                    "task": task,
                    "can_check_python": spec.python.is_some() && spec.package.is_some(),
                })
            })
            .collect();
        return json!({"phase": "ready", "profiles": profiles});
    }

    let Some(profile) = profiles.get(&probe.task) else {
        return json!({"phase": "failed", "detail": "The machine operator needs to configure this task."});
    };
    if probe.check_python {
        let (Some(python), Some(package)) = (&profile.python, &profile.package) else {
            return json!({"phase": "failed", "detail": "Choose an existing Python and its adapter package in the agent settings."});
        };
        return match super::cli::check(python, package).await {
            Ok(_) if !crate::probe::verify(&shared.ctx.config, &probe.task, None).await => {
                json!({"phase":"failed","detail":"Check the installed adapter files, version and methods against the signed bundle."})
            }
            Ok(_) => {
                json!({"phase": "ready", "detail": "This Python has the adapter, the worker entry point and compatible dependencies."})
            }
            Err(_) => {
                json!({"phase": "failed", "detail": "This Python did not pass the compatibility check. Run the agent's env check on the machine for details."})
            }
        };
    }

    let mut runtime = RuntimeSpec {
        runtime_ref: profile.runtime_ref.clone(),
        project: None,
        package: None,
    };
    let state = shared.ctx.state.root();
    match runtime.kind() {
        Ok(RuntimeKind::Process { lock_sha256 }) => {
            runtime.project = match super::builtin::project(state, &lock_sha256) {
                Ok(path) => path.or_else(|| Some(state.join("runtimes").join(runtime.dir_name()))),
                Err(_) => {
                    return json!({"phase": "failed", "detail": "The built-in runtime could not be staged on this machine."})
                }
            };
        }
        Ok(RuntimeKind::Container { .. }) => {}
        Err(_) => {
            return json!({"phase": "failed", "detail": "Pin this task's runtime by lock hash or image digest in the agent settings."})
        }
    }

    let (send, mut progress) = watch::channel("checking");
    let say = move |line: super::EnvProgress| {
        if line.stage != "ready" {
            send.send_if_modified(|phase| {
                let changed = *phase != line.stage;
                *phase = line.stage;
                changed
            });
        }
    };
    let prepare = async {
        shared.envs.unpin_all(HOLDER)?;
        let result = shared.envs.materialize(&runtime, HOLDER, &say).await;
        let release = shared.envs.unpin_all(HOLDER);
        result?;
        release
    };
    let run = tokio::time::timeout(Duration::from_secs(90 * 60), prepare);
    tokio::pin!(run);
    loop {
        let phase = *progress.borrow_and_update();
        // Only show install stages. Tool output can contain package registry details.
        let event = AttemptEvent::Probe(reply(id, json!({"phase": phase})));
        tokio::select! {
            result = &mut run => return match result {
                Ok(Ok(_)) => json!({"phase": "ready"}),
                Ok(Err(AttemptError::LockMismatch { .. })) => json!({
                    "phase": "failed", "detail": "The runtime lock on this machine does not match the task's pinned lock."
                }),
                _ => json!({"phase": "failed", "detail": "The environment could not be prepared. Check the runtime files and connection, then resume."}),
            },
            () = async {
                let _ = send_event(&shared.events, event).await;
                let _ = progress.changed().await;
            } => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn environment_reply_only_carries_the_selected_task_status() {
        let result = reply("doctor-env:request", json!({"phase": "installing"}));
        assert_eq!(result.request_id, "doctor-env:request");
        assert_eq!(
            result.doctor_report_json.as_deref(),
            Some(r#"{"phase":"installing"}"#)
        );
        assert!(result.inventory.is_none());
    }
}
