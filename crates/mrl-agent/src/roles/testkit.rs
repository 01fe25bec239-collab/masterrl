//! CPU test harness for the role launcher. Uses the same process executor as the agent.
use mrl_agent::exec;

#[path = "group.rs"]
pub mod group;

#[cfg(all(test, unix))]
mod tests {
    use super::group::*;
    use mrl_agent::exec::{process::ProcessExecutor, ExecSpec};
    use std::net::{Ipv4Addr, TcpListener};
    use std::time::Duration;

    #[tokio::test]
    async fn p35_mock_rollout_failure_reaps_trainer_and_scorer() {
        let dir = tempfile::tempdir().unwrap();
        let addr = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
            .unwrap()
            .local_addr()
            .unwrap();
        let script = include_str!("mock_role.py");
        let executor = ProcessExecutor::new(&Default::default()).unwrap();
        let roles = ["scorer", "rollout", "trainer"].map(|name| {
            let mut command = ExecSpec::new(
                name,
                "python3",
                &[
                    "-c",
                    script,
                    name,
                    &addr.port().to_string(),
                    dir.path().to_str().unwrap(),
                ],
                dir.path(),
            );
            command.log_dir = dir.path().join(name);
            RoleProcess {
                command,
                primary: name == "trainer",
                probe: (name == "rollout").then(|| ModelProbe {
                    endpoint: addr,
                    model: "fixture".into(),
                }),
            }
        });
        let result = tokio::time::timeout(
            Duration::from_secs(20),
            run_group(
                &executor,
                roles.into(),
                Default::default(),
                Duration::from_secs(10),
            ),
        )
        .await
        .unwrap();
        assert!(result.unwrap_err().to_string().contains("rollout"));
        for name in ["trainer", "scorer", "rollout"] {
            let pid = std::fs::read_to_string(dir.path().join(format!("{name}.pid")))
                .unwrap()
                .parse::<u32>()
                .unwrap();
            assert!(
                mrl_agent::attempts::record::ProcIdentity::of_pid(pid).is_none(),
                "{name} still alive"
            );
        }
    }
}
