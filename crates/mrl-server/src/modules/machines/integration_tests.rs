//! P33 end to end, compiled by mrl-testkit under its P33 marker (`p33_machines`). Every test
//! needs PostgreSQL (`just test-integration`); the SSH one also needs an SSH server
//! (ci-machines runs one in a container).

use crate::agent::gateway::{fast_config, server_config, GatewayHarness, TestAgent};
use crate::pg::TestDb;
use crate::seams::InMemorySecretStore;
use crate::server::{TestResponse, TestServer, TEST_SECRET};
use axum::body::Body;
use axum::http::Method;
use mrl_domain::ids::{NodeId, OrgId, PoolId};
use mrl_server::config::Config;
use mrl_server::modules::machines::{Machines, MachinesModule};
use mrl_server::modules::nodes::lanes::LaneRouter;
use mrl_server::modules::nodes::{Gateway, NodesModule};
use mrl_server::modules::ssh_install::flow::{install_on, THIS_COMPUTER};
use mrl_server::modules::ssh_install::session::Output;
use mrl_server::modules::ssh_install::store::{self, NewInstall};
use mrl_server::modules::ssh_install::{InstallError, Os, Platform, Shell};
use mrl_server::seams::LAUNCH_SECRET_HEADER;
use mrl_server::Mode;
use serde_json::{json, Value};
use std::str::FromStr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use uuid::Uuid;

/// A doctor that always reports a fixed computer (tests never read the host).
struct FixedDoctor;

#[async_trait::async_trait]
impl mrl_server::modules::desktop::doctor::DoctorSource for FixedDoctor {
    async fn run(&self) -> Result<mrl_agent::doctor::DoctorReport, String> {
        Ok(fake_report().await)
    }
}

async fn fake_report() -> mrl_agent::doctor::DoctorReport {
    let hw: Arc<dyn mrl_agent::hw::HwBackend> = Arc::new(mrl_agent::hw::fake::FakeHw::with_gpus(
        1,
        "NVIDIA RTX 4090",
        24 << 30,
    ));
    let dir = std::env::temp_dir();
    let facts = mrl_agent::doctor::Facts::gather_from(vec![hw], &dir, Vec::new()).await;
    mrl_agent::doctor::run(&facts)
}

/// Hides what belongs to another org, as P16's role checks do (404).
struct OrgScoped;

#[async_trait::async_trait]
impl mrl_server::seams::Authorizer for OrgScoped {
    async fn authorize(
        &self,
        ctx: &mrl_server::seams::RequestContext,
        _: &str,
        resource: &mrl_server::seams::Resource,
    ) -> Result<mrl_server::seams::Decision, mrl_server::seams::SeamError> {
        Ok(match &resource.org {
            Some(o) if Some(o) != ctx.org.as_ref() => mrl_server::seams::Decision::Hide,
            _ => mrl_server::seams::Decision::Allow,
        })
    }
}

/// A core with the nodes and machines modules on its own database.
struct Core {
    server: TestServer,
    machines: Arc<Machines>,
    _gw: Arc<Gateway>,
    lanes: Arc<LaneRouter>,
    db: TestDb,
    pool: String,
    auth: (&'static str, String),
    _dir: tempfile::TempDir,
}

const TEAM_TOKEN: &str = "tok-machines";

impl Core {
    async fn start(
        mode: Mode,
        org: OrgId,
        tune: impl FnOnce(&mut Config, &std::path::Path),
    ) -> Self {
        let db = TestDb::new().await;
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = server_config(fast_config(), mode, 0);
        cfg.gateway.known_hosts = Some(dir.path().join("known_hosts"));
        let ssh_config = dir.path().join("ssh_config");
        std::fs::write(&ssh_config, "").unwrap();
        cfg.gateway.ssh_config = Some(ssh_config);
        cfg.machines.verify_seconds = 30;
        tune(&mut cfg, dir.path());
        let lanes = LaneRouter::new();
        let nodes = NodesModule::new(
            db.db().clone(),
            &cfg,
            Arc::new(InMemorySecretStore::default()),
            lanes.clone(),
        );
        let gw = nodes.gateway();
        let module =
            MachinesModule::with_parts(db.db().clone(), &cfg, gw.clone(), Arc::new(FixedDoctor));
        let machines = module.machines();
        let (seams, auth) = match mode {
            Mode::Solo => (
                crate::seams::build(crate::seams::solo(TEST_SECRET), Mode::Solo),
                (LAUNCH_SECRET_HEADER, TEST_SECRET.to_owned()),
            ),
            Mode::Team => (
                crate::seams::build(
                    crate::seams::team(&[(
                        TEAM_TOKEN,
                        crate::seams::user("u-machines", &org.to_string()),
                    )])
                    .authorizer(OrgScoped),
                    Mode::Team,
                ),
                ("authorization", format!("Bearer {TEAM_TOKEN}")),
            ),
        };
        let server =
            match TestServer::start(cfg, seams, vec![Box::new(nodes), Box::new(module)]).await {
                Ok(s) => s,
                Err(e) => panic!("machines test server did not start: {}", e.explain()),
            };
        let mut core = Self {
            server,
            machines,
            _gw: gw,
            lanes,
            db,
            pool: String::new(),
            auth,
            _dir: dir,
        };
        let r = core
            .call(Method::POST, "/api/v1/pools", Some(json!({"name": "mine"})))
            .await;
        assert_eq!(r.status, 201, "{}", r.text());
        core.pool = r.json()["id"].as_str().unwrap().to_owned();
        core
    }

    async fn call(&self, method: Method, path: &str, body: Option<Value>) -> TestResponse {
        let auth = (self.auth.0, self.auth.1.as_str());
        match body {
            Some(b) => {
                self.server
                    .request(
                        method,
                        path,
                        &[auth, ("content-type", "application/json")],
                        Body::from(b.to_string()),
                    )
                    .await
            }
            None => {
                self.server
                    .request(method, path, &[auth], Body::empty())
                    .await
            }
        }
    }

    fn pool_uuid(&self) -> Uuid {
        PoolId::from_str(&self.pool).unwrap().as_uuid()
    }
}

// ---------- a scripted machine for the shared install steps ----------

#[derive(Default)]
struct MachineState {
    binary: Option<String>,
    identity: Option<String>,
    running: bool,
    enrolls: usize,
    restart_pending: bool,
    scripts: Vec<String>,
    damage_uploads: bool,
}

/// A Linux machine without systemd that answers the install's scripts like the real one.
struct ScriptedMachine {
    db: mrl_server::db::Db,
    pool: Uuid,
    state: Mutex<MachineState>,
}

fn out(status: u32, stdout: &str, stderr: &str) -> Output {
    Output {
        status: Some(status),
        stdout: stdout.to_owned(),
        stderr: stderr.to_owned(),
    }
}

#[async_trait::async_trait]
impl Shell for ScriptedMachine {
    async fn run(
        &self,
        script: &str,
        stdin: Option<&[u8]>,
        _limit: Duration,
    ) -> Result<Output, InstallError> {
        // Every script goes through the same checks the real wrappers make.
        mrl_server::modules::ssh_install::Wrap::Posix.command(script)?;
        mrl_server::modules::ssh_install::Wrap::Wsl.command(script)?;
        enum Then {
            Reply(Output),
            Enroll(NodeId),
            Doctor,
        }
        let then = {
            let mut s = self.state.lock().unwrap();
            s.scripts.push(script.to_owned());
            if script.contains("cat > $HOME/.local/bin/.mrl-agent.part") {
                let sha = mrl_storage::sha256_hex(stdin.unwrap_or_default());
                assert!(
                    script.contains(&format!("x{sha}")),
                    "the upload checks its hash"
                );
                if s.damage_uploads {
                    Then::Reply(out(4, "", "the uploaded file was damaged on the way"))
                } else {
                    s.binary = Some(sha);
                    s.restart_pending = true;
                    Then::Reply(out(0, "", ""))
                }
            } else if script.starts_with("f=$HOME/.local/bin/mrl-agent;") {
                Then::Reply(out(
                    0,
                    &s.binary
                        .clone()
                        .map(|b| format!("{b}\n"))
                        .unwrap_or_default(),
                    "",
                ))
            } else if script.contains("identity/identity.json") {
                Then::Reply(out(
                    0,
                    &s.identity.clone().unwrap_or_else(|| "absent".into()),
                    "",
                ))
            } else if script.contains(" enroll --listen 127.0.0.1:") {
                s.enrolls += 1;
                let node = NodeId::new();
                s.identity = Some(format!("{{\"link\":{{\"node_id\":\"{node}\"}}}}"));
                Then::Enroll(node)
            } else if script.starts_with("test -f ") {
                Then::Reply(out(u32::from(!s.restart_pending), "", ""))
            } else if script.starts_with("rm -f ") && script.contains(".restart-pending") {
                s.restart_pending = false;
                Then::Reply(out(0, "", ""))
            } else if script.ends_with("service install") {
                Then::Reply(out(1, "", "mrl-agent: this Linux has no systemd, so the agent can't install itself as a service"))
            } else if script.contains("nohup $HOME/.local/bin/mrl-agent") {
                s.running = true;
                Then::Reply(out(0, "", ""))
            } else if script.ends_with("doctor --json") {
                Then::Doctor
            } else {
                Then::Reply(out(0, "", ""))
            }
        };
        let reply = match then {
            Then::Reply(o) => o,
            Then::Enroll(node) => {
                sqlx::query(
                    "INSERT INTO compute_nodes (id, pool_id, hostname, lifecycle, status, last_heartbeat_at)
                     VALUES ($1, $2, 'scripted', 'STATIC', 'ONLINE', now())",
                )
                .bind(node.as_uuid())
                .bind(self.pool)
                .execute(self.db.pool())
                .await
                .unwrap();
                out(0, &format!("This machine joined the app as {node}. Start the agent with `mrl-agent run`.\n"), "")
            }
            Then::Doctor => out(0, &serde_json::to_string(&fake_report().await).unwrap(), ""),
        };
        // A running agent keeps sending heartbeats.
        sqlx::query(
            "UPDATE compute_nodes SET last_heartbeat_at = now() WHERE hostname = 'scripted'",
        )
        .execute(self.db.pool())
        .await
        .unwrap();
        Ok(reply)
    }

    async fn run_raw(&self, command: &str, limit: Duration) -> Result<Output, InstallError> {
        self.run(command, None, limit).await
    }
}

async fn new_install(core: &Core, target: &str) -> store::InstallRow {
    let mut tx = core.db.db().begin().await.unwrap();
    let row = store::create(
        &mut tx,
        &NewInstall {
            org_id: None,
            pool_id: core.pool_uuid(),
            target: target.to_owned(),
            ssh_port: Some(22),
            ssh_user: Some("me".into()),
            node_id: None,
            created_by: "test".into(),
        },
    )
    .await
    .unwrap()
    .unwrap();
    tx.commit().await.unwrap();
    row
}

fn steps(v: &Value) -> Vec<(String, bool, String)> {
    v["steps"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| {
            (
                s["name"].as_str().unwrap().to_owned(),
                s["ok"].as_bool().unwrap(),
                s["detail"].as_str().unwrap().to_owned(),
            )
        })
        .collect()
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn the_install_steps_run_once_and_a_rerun_keeps_what_is_there() {
    let core = Core::start(Mode::Solo, OrgId::new(), |cfg, dir| {
        let builds = dir.join("builds");
        std::fs::create_dir_all(&builds).unwrap();
        std::fs::write(builds.join("mrl-agent-linux-x86_64"), b"agent build one").unwrap();
        cfg.machines.agent_builds = Some(builds);
    })
    .await;
    let machine = ScriptedMachine {
        db: core.db.db().clone(),
        pool: core.pool_uuid(),
        state: Mutex::new(MachineState::default()),
    };
    let linux = Platform {
        os: Os::Linux,
        arch: "x86_64".into(),
        wsl: false,
    };
    let endpoint = mrl_server::transports::Endpoint::Ssh {
        host: "gpu-box".into(),
        port: Some(22),
        user: Some("me".into()),
        agent_port: 7443,
        key_secret: None,
    };

    // First install: copy, join, start, online, doctor.
    let row = new_install(&core, "gpu-box").await;
    install_on(
        &core.machines.installer,
        &row,
        &machine,
        &linux,
        Some(endpoint.clone()),
    )
    .await
    .unwrap();
    let r = core
        .call(
            Method::GET,
            &format!("/api/v1/machines/installs/{}", row.id),
            None,
        )
        .await;
    assert_eq!(r.status, 200, "{}", r.text());
    let first = r.json();
    assert_eq!(first["state"], "SUCCEEDED", "{first}");
    let names: Vec<String> = steps(&first).into_iter().map(|s| s.0).collect();
    assert_eq!(names, ["upload", "enroll", "service", "verify", "doctor"]);
    assert!(steps(&first).iter().all(|s| s.1), "{first}");
    assert!(steps(&first)[0].2.contains("SHA-256 checked"));
    assert!(
        steps(&first)[2]
            .2
            .contains("won't start again after a restart"),
        "no systemd: a plain note"
    );
    let node = first["node_id"].as_str().unwrap().to_owned();
    // The token the machine joined with names the SSH endpoint the core dials.
    let endpoint_json: Value = sqlx::query_scalar(
        "SELECT endpoint FROM node_enrollment_tokens ORDER BY created_at DESC LIMIT 1",
    )
    .fetch_one(core.db.pool())
    .await
    .unwrap();
    assert_eq!(endpoint_json["kind"], "ssh");
    assert_eq!(endpoint_json["agent_port"], 7443);

    // Its Environment Doctor report is saved and shown.
    let d = core
        .call(
            Method::GET,
            &format!("/api/v1/machines/{node}/doctor"),
            None,
        )
        .await;
    assert_eq!(d.status, 200, "{}", d.text());
    let d = d.json();
    assert_eq!(d["latest"]["source"], "ssh");
    assert_eq!(
        d["latest"]["report"]["platform"],
        fake_report().await.capabilities.platform
    );
    assert!(!d["latest"]["report"]["checks"]
        .as_array()
        .unwrap()
        .is_empty());

    // Run again: nothing is copied or joined twice; the agent keeps running.
    let again = new_install(&core, "gpu-box").await;
    install_on(
        &core.machines.installer,
        &again,
        &machine,
        &linux,
        Some(endpoint.clone()),
    )
    .await
    .unwrap();
    let second = core
        .call(
            Method::GET,
            &format!("/api/v1/machines/installs/{}", again.id),
            None,
        )
        .await
        .json();
    assert_eq!(second["state"], "SUCCEEDED", "{second}");
    let s = steps(&second);
    assert!(s[0].2.contains("already this version"), "{s:?}");
    assert!(
        s[1].2.contains("already joined") && s[1].2.contains(&node),
        "{s:?}"
    );
    assert_eq!(second["node_id"], node.as_str());
    assert_eq!(machine.state.lock().unwrap().enrolls, 1);

    // An interrupted update left the right file in place but missed the service restart.
    {
        let mut state = machine.state.lock().unwrap();
        state.restart_pending = true;
        state.scripts.clear();
    }
    let recovering = new_install(&core, "gpu-box").await;
    install_on(
        &core.machines.installer,
        &recovering,
        &machine,
        &linux,
        Some(endpoint.clone()),
    )
    .await
    .unwrap();
    {
        let state = machine.state.lock().unwrap();
        assert!(!state.restart_pending);
        assert!(state
            .scripts
            .iter()
            .any(|s| s.contains("nohup") && s.contains("kill $p")));
    }

    // A machine belonging to another core must stay untouched.
    {
        let mut state = machine.state.lock().unwrap();
        let unknown = NodeId::new();
        state.identity = Some(format!("{{\"link\":{{\"node_id\":\"{unknown}\"}}}}"));
        state.scripts.clear();
    }
    let foreign = new_install(&core, "gpu-box").await;
    let err = install_on(
        &core.machines.installer,
        &foreign,
        &machine,
        &linux,
        Some(endpoint.clone()),
    )
    .await
    .unwrap_err();
    assert!(err.detail.contains("already enrolled elsewhere"));
    {
        let mut state = machine.state.lock().unwrap();
        assert_eq!(state.scripts.len(), 1);
        assert!(state.scripts[0].contains("identity/identity.json"));
        state.identity = Some(format!("{{\"link\":{{\"node_id\":\"{node}\"}}}}"));
    }

    // A new build damaged on the way fails the upload with a plain reason; nothing is replaced.
    let builds = core.machines.installer.builds.dir.clone().unwrap();
    std::fs::write(builds.join("mrl-agent-linux-x86_64"), b"agent build two").unwrap();
    machine.state.lock().unwrap().damage_uploads = true;
    let broken = new_install(&core, "gpu-box").await;
    let e = install_on(
        &core.machines.installer,
        &broken,
        &machine,
        &linux,
        Some(endpoint),
    )
    .await
    .unwrap_err();
    assert_eq!(e.code, "MRL-NODE-330");
    let third = core
        .call(
            Method::GET,
            &format!("/api/v1/machines/installs/{}", broken.id),
            None,
        )
        .await
        .json();
    assert_eq!(
        (third["state"].as_str(), third["code"].as_str()),
        (Some("FAILED"), Some("MRL-NODE-330"))
    );
    assert!(
        third["detail"].as_str().unwrap().contains("damaged"),
        "{third}"
    );
    assert_eq!(
        machine.state.lock().unwrap().binary.as_deref(),
        Some(mrl_storage::sha256_hex(b"agent build one").as_str())
    );
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn a_second_install_waits_and_a_stopped_one_can_run_again() {
    let core = Core::start(Mode::Solo, OrgId::new(), |_, _| {}).await;
    let body = json!({"pool": core.pool, "target": "127.0.0.1", "port": 1});
    // Port 1 refuses at once: the install fails at `connect` with the plain reason.
    let r = core
        .call(
            Method::POST,
            "/api/v1/machines/installs",
            Some(body.clone()),
        )
        .await;
    assert_eq!(r.status, 202, "{}", r.text());
    let id = r.json()["id"].as_str().unwrap().to_owned();
    let done = loop {
        let v = core
            .call(
                Method::GET,
                &format!("/api/v1/machines/installs/{id}"),
                None,
            )
            .await
            .json();
        if v["state"] != "RUNNING" {
            break v;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    };
    assert_eq!(done["state"], "FAILED");
    assert_eq!(done["code"], "MRL-LINK-184", "{done}");
    assert_eq!(steps(&done)[0].0, "connect");

    // One install per machine at a time.
    let running = new_install(&core, "lab-box").await;
    let r = core
        .call(
            Method::POST,
            "/api/v1/machines/installs",
            Some(json!({"pool": core.pool, "target": "LAB-box"})),
        )
        .await;
    assert_eq!(
        (r.status, r.json()["code"].as_str()),
        (409, Some("MRL-STATE-330")),
        "{}",
        r.text()
    );
    // The core stopped mid-install: once its heartbeat is old the row closes, and a new one runs.
    core.db
        .seed(&format!(
            "UPDATE machine_installs SET alive_at = now() - interval '2 minutes' WHERE id = '{}'",
            running.id
        ))
        .await;
    assert_eq!(store::close_abandoned(core.db.db()).await.unwrap(), 1);
    let closed = store::get(core.db.db(), running.id).await.unwrap().unwrap();
    assert_eq!(closed.state, "FAILED");
    assert!(closed.detail.unwrap().contains("Run it again"));
    let r = core
        .call(
            Method::POST,
            "/api/v1/machines/installs",
            Some(json!({"pool": core.pool, "target": "lab-box", "port": 1})),
        )
        .await;
    assert_eq!(r.status, 202, "{}", r.text());

    // Bad values are refused before anything runs.
    for (body, path) in [
        (
            json!({"pool": core.pool, "target": "-oProxyCommand=sh"}),
            "/host",
        ),
        (
            json!({"pool": core.pool, "target": "box", "user": "a b"}),
            "/user",
        ),
        (
            json!({"pool": core.pool, "target": THIS_COMPUTER, "user": "me"}),
            "/target",
        ),
    ] {
        let r = core
            .call(Method::POST, "/api/v1/machines/installs", Some(body))
            .await;
        assert_eq!(r.status, 422, "{}", r.text());
        assert!(r.text().contains(path), "{}", r.text());
    }
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn another_orgs_machines_and_installs_stay_hidden() {
    let org = OrgId::new();
    let core = Core::start(Mode::Team, org, |_, _| {}).await;
    let (theirs_pool, theirs_node, mine_node, theirs_install) =
        (Uuid::now_v7(), NodeId::new(), NodeId::new(), Uuid::now_v7());
    core.db
        .seed(&format!(
            "INSERT INTO compute_pools (id, org_id, name) VALUES ('{theirs_pool}', '{other}', 'theirs');
             INSERT INTO compute_nodes (id, pool_id, hostname, lifecycle, status, endpoint)
               VALUES ('{t}', '{theirs_pool}', 'their-box', 'STATIC', 'ONLINE',
                       '{{\"kind\":\"ssh\",\"host\":\"their-box\",\"port\":null,\"user\":null,\"agent_port\":7443,\"key_secret\":null}}'),
                      ('{m}', '{mine}', 'my-box', 'STATIC', 'ONLINE', NULL);
             INSERT INTO machine_installs (id, org_id, pool_id, target, created_by)
               VALUES ('{theirs_install}', '{other}', '{theirs_pool}', 'their-box', 'someone');
             INSERT INTO link_checks (id, project_id, node_a, node_b, address, port, state,
                created_by, finished_at)
               VALUES ('{theirs_install}', '{theirs_pool}', '{t}', '{m}', 'their-box', 29500,
                'REFUSED', 'someone', now());",
            other = OrgId::new().as_uuid(),
            t = theirs_node.as_uuid(),
            m = mine_node.as_uuid(),
            mine = core.pool_uuid(),
        ))
        .await;
    let list = core.call(Method::GET, "/api/v1/machines", None).await;
    assert_eq!(list.status, 200, "{}", list.text());
    let ids: Vec<String> = list.json()["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap().to_owned())
        .collect();
    assert_eq!(ids, [mine_node.to_string()]);
    let pool = PoolId::from_uuid(theirs_pool).to_string();
    for (method, path, body) in [
        (
            Method::GET,
            format!("/api/v1/machines/{theirs_node}/doctor"),
            None,
        ),
        (
            Method::POST,
            format!("/api/v1/machines/{theirs_node}/doctor/run"),
            None,
        ),
        (
            Method::GET,
            format!("/api/v1/machines/{theirs_node}/attempts"),
            None,
        ),
        (
            Method::POST,
            format!("/api/v1/machines/{theirs_node}/update-agent"),
            None,
        ),
        (
            Method::GET,
            format!("/api/v1/machines/installs/{theirs_install}"),
            None,
        ),
        (
            Method::POST,
            "/api/v1/machines/installs".to_owned(),
            Some(json!({"pool": pool, "target": "x"})),
        ),
        (
            Method::POST,
            "/api/v1/machines/install-command".to_owned(),
            Some(
                json!({"pool": pool, "system": "linux", "endpoint": {"kind": "direct", "address": "10.0.0.5:7443"}}),
            ),
        ),
        (
            Method::POST,
            "/api/v1/machines/link-checks".to_owned(),
            Some(
                json!({"node_a": mine_node.to_string(), "node_b": theirs_node.to_string(),
                "project_id": mrl_domain::ids::ProjectId::new().to_string()}),
            ),
        ),
        (
            Method::GET,
            format!("/api/v1/machines/link-checks/{theirs_install}"),
            None,
        ),
        (
            Method::GET,
            format!("/api/v1/machines/link-checks?node={theirs_node}"),
            None,
        ),
    ] {
        let r = core.call(method.clone(), &path, body).await;
        assert_eq!(r.status, 404, "{method} {path}: {}", r.text());
    }
    // Their install is no different from one that doesn't exist.
    let missing = core
        .call(
            Method::GET,
            &format!("/api/v1/machines/installs/{}", Uuid::now_v7()),
            None,
        )
        .await;
    assert_eq!(missing.json()["code"], "MRL-RES-330");

    // A machine without SSH or a connected agent cannot run the Doctor or self-update.
    let d = core
        .call(
            Method::GET,
            &format!("/api/v1/machines/{mine_node}/doctor"),
            None,
        )
        .await
        .json();
    assert_eq!(
        (d["can_run"].as_bool(), d["latest"].is_null()),
        (Some(false), true)
    );
    let u = core
        .call(
            Method::POST,
            &format!("/api/v1/machines/{mine_node}/update-agent"),
            None,
        )
        .await;
    assert_eq!(
        (u.status, u.json()["code"].as_str()),
        (409, Some("MRL-STATE-331"))
    );

    // The one-line install holds a fresh single-use token for this pool.
    let c = core
        .call(
            Method::POST,
            "/api/v1/machines/install-command",
            Some(json!({"pool": core.pool, "system": "windows", "endpoint": {"kind": "tailscale", "address": "100.64.0.9:7443"}})),
        )
        .await;
    assert_eq!(c.status, 201, "{}", c.text());
    let command = c.json()["command"].as_str().unwrap().to_owned();
    assert!(
        command.starts_with("wsl.exe -e sh -c '") && command.contains("--token mrlj_"),
        "{command}"
    );
    assert!(command.contains("enroll --listen 0.0.0.0:7443"));
    let tokens: i64 =
        sqlx::query_scalar("SELECT count(*) FROM node_enrollment_tokens WHERE pool_id = $1")
            .bind(core.pool_uuid())
            .fetch_one(core.db.pool())
            .await
            .unwrap();
    assert_eq!(tokens, 1);
    // The wizard's advice.
    let a = core
        .call(
            Method::POST,
            "/api/v1/machines/transport-advice",
            Some(json!({"same_network": true})),
        )
        .await;
    assert_eq!(a.json()["recommended"], "direct");
}

/// Forwards TCP from a new port to `to`, counting connections.
async fn forwarder(to: std::net::SocketAddr) -> (std::net::SocketAddr, Arc<AtomicUsize>) {
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap();
    let count = Arc::new(AtomicUsize::new(0));
    let c = count.clone();
    tokio::spawn(async move {
        while let Ok((mut inbound, _)) = l.accept().await {
            c.fetch_add(1, Ordering::SeqCst);
            tokio::spawn(async move {
                if let Ok(mut outbound) = tokio::net::TcpStream::connect(to).await {
                    let _ = tokio::io::copy_bidirectional(&mut inbound, &mut outbound).await;
                }
            });
        }
    });
    (addr, count)
}

/// The desktop app rewrites the agent's settings file at every launch. A running agent
/// follows `[gateway] server` without a restart: it dials the new address, and the attempt it
/// runs stays running (reported in every heartbeat, its job not lost).
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn a_settings_change_redials_the_core_and_keeps_the_running_attempt() {
    let gw = GatewayHarness::start(TestDb::new().await).await;
    let (a, via_a) = forwarder(gw.addr()).await;
    let (b, via_b) = forwarder(gw.addr()).await;
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("agent.toml");
    let write = |server: std::net::SocketAddr| {
        let tmp = file.with_extension("tmp");
        std::fs::write(
            &tmp,
            format!(
                "state_dir = {:?}\n[gateway]\nserver = \"{server}\"\n",
                dir.path().join("unused-state").to_string_lossy()
            ),
        )
        .unwrap();
        std::fs::rename(&tmp, &file).unwrap();
    };
    write(a);
    if mrl_agent::envs::which("uv").is_none() {
        eprintln!("SKIPPED: the real attempt needs uv");
        return;
    }
    let agent = TestAgent::new(0, |c| {
        c.source = Some(file.clone());
        c.gateway.server = Some(a.to_string());
    });
    let node = agent.enroll(&gw, &gw.token(json!({})).await).await.unwrap();
    let attempt = mrl_domain::ids::AttemptId::new();
    gw.track_attempt(attempt, 1).await;
    let job: Uuid = sqlx::query_scalar("SELECT job_id FROM job_attempts WHERE id = $1")
        .bind(attempt.as_uuid())
        .fetch_one(gw.db.pool())
        .await
        .unwrap();

    let project = agent.ctx.state.root().join("runtimes").join("build");
    let runtime = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../python/mrl-runtime")
        .canonicalize()
        .unwrap();
    std::fs::create_dir_all(&project).unwrap();
    std::fs::write(project.join("pyproject.toml"), format!(
        "[project]\nname = \"p33-fixture\"\nversion = \"0\"\nrequires-python = \">=3.12,<3.13\"\ndependencies = [\"mrl-runtime\"]\n[tool.uv.sources]\nmrl-runtime = {{ path = {:?} }}\n",
        runtime.display().to_string()
    )).unwrap();
    let locked = tokio::process::Command::new("uv")
        .arg("lock")
        .current_dir(&project)
        .output()
        .await
        .unwrap();
    assert!(
        locked.status.success(),
        "{}",
        String::from_utf8_lossy(&locked.stderr)
    );
    let lock = std::fs::read(project.join("uv.lock")).unwrap();
    let runtime_ref = format!("uv:sha256:{}", mrl_storage::sha256_hex(&lock));
    std::fs::rename(
        &project,
        project.with_file_name(runtime_ref.replace(':', "-")),
    )
    .unwrap();

    use mrl_proto::agent::v1::{command::Kind, CancelAttempt, LaunchAttempt, RoleLaunch};
    use mrl_server::modules::nodes::commands::{CommandKind, CommandSender, NewCommand};
    let attempt_ref = mrl_proto::common::v1::AttemptRef {
        job_id: mrl_domain::ids::JobId::from_uuid(job).to_string(),
        attempt_id: attempt.to_string(),
        fencing_epoch: 1,
    };
    let stop = tokio_util::sync::CancellationToken::new();
    let daemon = tokio::spawn(mrl_agent::run_agent(
        agent.ctx.clone(),
        mrl_agent::registry::services(),
        stop.clone(),
    ));
    gw.wait_status(&node, "ONLINE").await;
    let sender = CommandSender::new(
        &gw.gw,
        &[CommandKind::LaunchAttempt, CommandKind::CancelAttempt],
    );
    let node_id = NodeId::from_str(&node).unwrap();
    sender
        .send(
            node_id,
            NewCommand::new(Kind::LaunchAttempt(LaunchAttempt {
                attempt: Some(attempt_ref.clone()),
                engine_name: "fake".into(),
                job_spec_json: json!({
                    "run_id": "run_t", "job_kind": "TRAIN", "algorithm": "x-fake.steps",
                    "common": {"seed": 7}, "engine": {"steps": 600, "step_seconds": 0.2},
                    "switch": {}, "base_model_sha256": "0".repeat(64)
                })
                .to_string(),
                roles: vec![RoleLaunch {
                    role_id: "trainer".into(),
                    kind: "trainer".into(),
                    primary: true,
                    count: 1,
                    runtime_ref,
                    ..RoleLaunch::default()
                }],
                lease_duration_s: 90,
                ..LaunchAttempt::default()
            }))
            .attempt(attempt, 1),
        )
        .await
        .unwrap();
    let before = gw
        .wait(
            &node,
            |n| n["status"] == "ONLINE" && n["running_attempts"] == 1,
            "online with its attempt",
        )
        .await;
    assert!(
        via_a.load(Ordering::SeqCst) >= 1,
        "the agent dialed the address in its file"
    );
    let epoch = before["session_epoch"].as_i64().unwrap();

    write(b);
    let after = gw
        .wait(
            &node,
            |n| n["session_epoch"].as_i64().unwrap_or(0) > epoch && n["status"] == "ONLINE",
            "a new session over the new address",
        )
        .await;
    assert!(
        via_b.load(Ordering::SeqCst) >= 1,
        "the new address was dialed"
    );
    assert_eq!(after["running_attempts"], 1, "the attempt still runs");
    // Heartbeats on the new session keep reporting it.
    tokio::time::sleep(Duration::from_secs(3)).await;
    let later = gw.node(&node).await;
    assert_eq!(
        (later["status"].as_str(), later["running_attempts"].as_i64()),
        (Some("ONLINE"), Some(1))
    );
    let state: String = sqlx::query_scalar("SELECT state FROM job_attempts WHERE id = $1")
        .bind(attempt.as_uuid())
        .fetch_one(gw.db.pool())
        .await
        .unwrap();
    assert_eq!(state, "RUNNING");
    sender
        .send(
            node_id,
            NewCommand::new(Kind::CancelAttempt(CancelAttempt {
                attempt: Some(attempt_ref),
                request_id: "stop-reload-fixture".into(),
                grace_s: 5,
                reason: "test finished".into(),
            }))
            .attempt(attempt, 1),
        )
        .await
        .unwrap();
    gw.wait(
        &node,
        |n| n["running_attempts"] == 0,
        "worker stopped through new connection",
    )
    .await;
    stop.cancel();
    tokio::time::timeout(Duration::from_secs(60), daemon)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
}

/// A real SSH server (ci-machines runs one in a container): one-click install, idempotent
/// re-run, the first-use host key and a refused sign-in with their plain fixes. Needs
/// `MRL_TEST_SSH_ADDR` (`host:port`), `MRL_TEST_SSH_USER` (keys from the SSH agent) and
/// `MRL_TEST_AGENT_BUILD` (an `mrl-agent` that runs there). Prints SKIPPED without them unless
/// `MRL_TEST_SSH_REQUIRED` is set.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL and an SSH server (ci-machines)"]
async fn ssh_install_into_a_container_in_one_click() {
    let env = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
    let (Some(addr), Some(user), Some(build)) = (
        env("MRL_TEST_SSH_ADDR"),
        env("MRL_TEST_SSH_USER"),
        env("MRL_TEST_AGENT_BUILD"),
    ) else {
        assert!(
            env("MRL_TEST_SSH_REQUIRED").is_none(),
            "MRL_TEST_SSH_* must be set"
        );
        eprintln!("SKIPPED: no MRL_TEST_SSH_ADDR");
        return;
    };
    let (host, port) = mrl_server::transports::split_host_port(&addr).unwrap();
    let core = Core::start(Mode::Solo, OrgId::new(), |cfg, dir| {
        let builds = dir.join("builds");
        std::fs::create_dir_all(&builds).unwrap();
        // The container runs this runner's own system: x86-64 in CI, ARM64 on an Apple
        // silicon Mac.
        for arch in ["x86_64", "aarch64"] {
            std::fs::copy(&build, builds.join(format!("mrl-agent-linux-{arch}"))).unwrap();
        }
        cfg.machines.agent_builds = Some(builds);
        cfg.machines.verify_seconds = 120;
    })
    .await;
    let wait = |id: String| {
        let core = &core;
        async move {
            for _ in 0..600 {
                let v = core
                    .call(
                        Method::GET,
                        &format!("/api/v1/machines/installs/{id}"),
                        None,
                    )
                    .await
                    .json();
                if v["state"] != "RUNNING" {
                    return v;
                }
                tokio::time::sleep(Duration::from_millis(500)).await;
            }
            panic!("the install did not finish")
        }
    };
    let install = |extra: Value| {
        let mut body = json!({"pool": core.pool, "target": host, "port": port, "user": user});
        if let (Some(b), Some(e)) = (body.as_object_mut(), extra.as_object()) {
            b.extend(e.clone());
        }
        let core = &core;
        async move {
            let r = core
                .call(Method::POST, "/api/v1/machines/installs", Some(body))
                .await;
            assert_eq!(r.status, 202, "{}", r.text());
            r.json()["id"].as_str().unwrap().to_owned()
        }
    };

    // First use: the check stops at the host key with its fingerprint (and the plain fix).
    let check = core
        .call(
            Method::POST,
            "/api/v1/machines/ssh-check",
            Some(json!({"host": host, "port": port, "user": user})),
        )
        .await
        .json();
    assert_eq!(check["code"], "MRL-LINK-185", "{check}");
    let fp = check["fingerprint"].as_str().unwrap().to_owned();
    let first = wait(install(json!({})).await).await;
    assert_eq!(
        (first["code"].as_str(), first["fingerprint"].as_str()),
        (Some("MRL-LINK-185"), Some(fp.as_str()))
    );
    let wrong = core
        .call(
            Method::POST,
            "/api/v1/machines/ssh-trust",
            Some(json!({"host": host, "port": port, "fingerprint": "SHA256:not-it"})),
        )
        .await;
    assert_eq!(wrong.status, 422, "{}", wrong.text());
    let ok = core
        .call(
            Method::POST,
            "/api/v1/machines/ssh-trust",
            Some(json!({"host": host, "port": port, "fingerprint": fp})),
        )
        .await;
    assert_eq!(ok.status, 204, "{}", ok.text());

    // A wrong user and password: refused, with the fix.
    let refused = core
        .call(
            Method::POST,
            "/api/v1/machines/ssh-check",
            Some(json!({"host": host, "port": port, "user": "nobody", "password": "wrong"})),
        )
        .await
        .json();
    assert_eq!(refused["code"], "MRL-LINK-330", "{refused}");
    assert!(refused["steps"][0]["detail"]
        .as_str()
        .unwrap()
        .contains("password"));

    // One click: detect, copy, join, start, online, doctor.
    let check = core
        .call(
            Method::POST,
            "/api/v1/machines/ssh-check",
            Some(json!({"host": host, "port": port, "user": user})),
        )
        .await
        .json();
    assert_eq!(
        (check["ok"].as_bool(), check["platform"]["os"].as_str()),
        (Some(true), Some("linux")),
        "{check}"
    );
    let done = wait(install(json!({})).await).await;
    assert_eq!(done["state"], "SUCCEEDED", "{done}");
    let names: Vec<String> = steps(&done).into_iter().map(|s| s.0).collect();
    assert_eq!(
        names,
        ["connect", "detect", "upload", "enroll", "service", "verify", "doctor"],
        "{done}"
    );
    let node = done["node_id"].as_str().unwrap().to_owned();
    let doctor = core
        .call(
            Method::GET,
            &format!("/api/v1/machines/{node}/doctor"),
            None,
        )
        .await
        .json();
    assert_eq!(doctor["latest"]["source"], "ssh", "{doctor}");
    let list = core
        .call(Method::GET, "/api/v1/machines", None)
        .await
        .json();
    assert_eq!(list["items"][0]["ssh"], true);

    // Again: idempotent, same machine.
    let again = wait(install(json!({})).await).await;
    assert_eq!(again["state"], "SUCCEEDED", "{again}");
    assert_eq!(again["node_id"], node.as_str());
    assert!(
        steps(&again)[2].2.contains("already this version"),
        "{again}"
    );
    // Refreshing the doctor over SSH works too.
    let refreshed = core
        .call(
            Method::POST,
            &format!("/api/v1/machines/{node}/doctor/run"),
            None,
        )
        .await;
    assert_eq!(refreshed.status, 200, "{}", refreshed.text());
    // And the update button runs the same install.
    let update = core
        .call(
            Method::POST,
            &format!("/api/v1/machines/{node}/update-agent"),
            None,
        )
        .await;
    assert_eq!(update.status, 202, "{}", update.text());
    let updated = wait(update.json()["id"].as_str().unwrap().to_owned()).await;
    assert_eq!(updated["state"], "SUCCEEDED", "{updated}");
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn the_doctor_uses_the_agent_connection_without_ssh() {
    use mrl_agent::attempts::service::AttemptsService;
    use mrl_agent::registry::AgentService;
    use tokio_util::sync::CancellationToken;

    let core = Core::start(Mode::Solo, OrgId::new(), |_, _| {}).await;
    let token = core
        .call(
            Method::POST,
            &format!("/api/v1/pools/{}/enrollment-tokens", core.pool),
            Some(json!({})),
        )
        .await;
    assert_eq!(token.status, 201, "{}", token.text());
    let digest = mrl_storage::sha256_hex(b"pinned lock");
    let agent = TestAgent::new(1, |config| {
        config.task_environments.insert(
            "sft-lora".into(),
            mrl_agent::config::TaskEnvironment {
                runtime_ref: format!("uv:sha256:{digest}"),
                python: None,
                package: None,
            },
        );
    });
    let project = agent
        .ctx
        .state
        .root()
        .join("runtimes")
        .join(format!("uv-sha256-{digest}"));
    std::fs::create_dir_all(&project).unwrap();
    std::fs::write(project.join("uv.lock"), b"wrong lock").unwrap();
    let enrolled = mrl_agent::enroll::enroll_dial(
        &agent.ctx,
        &core.server.running().grpc_addr().unwrap().to_string(),
        token.json()["token"].as_str().unwrap(),
        mrl_agent::transports::TransportKind::Direct,
        false,
    )
    .await
    .unwrap();
    let node = enrolled.link.node_id;
    let path = format!("/api/v1/machines/{node}/doctor");
    assert_eq!(
        core.call(Method::GET, &path, None).await.json()["can_run"],
        false
    );

    let stop = CancellationToken::new();
    let attempts = tokio::spawn({
        let (ctx, stop) = (agent.ctx.clone(), stop.clone());
        async move { AttemptsService::new().run(ctx, stop).await }
    });
    let link = agent.run();
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            if core.call(Method::GET, &path, None).await.json()["can_run"] == true {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .expect("the agent should connect");

    let r = core.call(Method::POST, &format!("{path}/run"), None).await;
    assert_eq!(r.status, 200, "{}", r.text());
    let report = r.json();
    assert_eq!(report["node_id"], node);
    assert_eq!(report["source"], "agent");
    assert!(report["report"]["checks"]
        .as_array()
        .is_some_and(|c| !c.is_empty()));
    assert_eq!(
        core.call(Method::GET, &path, None).await.json()["latest"],
        report
    );

    let environments = format!("{path}/environment");
    let wait = |operation: &'static str| {
        let core = &core;
        let environments = &environments;
        async move {
            tokio::time::timeout(Duration::from_secs(10), async {
                loop {
                    let response = core.call(Method::GET, environments, None).await;
                    assert_eq!(response.status, 200, "{}", response.text());
                    if let Some(update) = response.json().as_array().unwrap().iter().find(|x| {
                        x["operation"] == operation
                            && matches!(x["update"]["phase"].as_str(), Some("ready" | "failed"))
                    }) {
                        break update["update"].clone();
                    }
                    tokio::time::sleep(Duration::from_millis(50)).await;
                }
            })
            .await
            .expect("the agent should report its environment result")
        }
    };
    for (operation, task) in [
        ("list", None),
        ("prepare", Some("sft-lora")),
        ("check", Some("sft-lora")),
    ] {
        let response = core
            .call(
                Method::POST,
                &environments,
                Some(json!({"operation": operation, "task": task})),
            )
            .await;
        assert_eq!(response.status, 202, "{}", response.text());
        let update = wait(operation).await;
        match operation {
            "list" => assert_eq!(
                update["profiles"],
                json!([
                    {"task": "sft-lora", "can_check_python": false}
                ])
            ),
            "prepare" => {
                assert_eq!(update["phase"], "failed");
                assert!(update["detail"].as_str().unwrap().contains("pinned lock"));
            }
            _ => {
                assert_eq!(update["phase"], "failed");
                assert!(update["detail"]
                    .as_str()
                    .unwrap()
                    .contains("existing Python"));
            }
        }
    }

    stop.cancel();
    attempts.await.unwrap().unwrap();
    link.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn the_doctor_keeps_only_the_first_reply_from_the_machine_it_asked() {
    use mrl_proto::agent::v1::{agent_message::Body, AgentMessage, Lane, ProbeResult};
    use mrl_server::modules::nodes::lanes::{LaneItem, LaneKind};

    let core = Core::start(Mode::Solo, OrgId::new(), |_, _| {}).await;
    let (request, a, b) = (Uuid::now_v7(), Uuid::now_v7(), Uuid::now_v7());
    let pool = core.pool_uuid();
    core.db
        .seed(&format!(
            "INSERT INTO compute_nodes (id, pool_id, hostname, lifecycle, status) VALUES
             ('{a}', '{pool}', 'a', 'STATIC', 'ONLINE'), ('{b}', '{pool}', 'b', 'STATIC', 'ONLINE');
         INSERT INTO machine_doctor_requests (id, node_id, expires_at)
             VALUES ('{request}', '{a}', now() + interval '20 seconds');",
        ))
        .await;
    let sink = core.lanes.control_sink("doctor_probe_result").unwrap();
    let reply = |node, seq, doc| LaneItem {
        node_id: node,
        session_epoch: 1,
        lane: LaneKind::Control,
        stream: Lane::Control,
        seq,
        dropped_before: 0,
        message: AgentMessage {
            body: Some(Body::ProbeResult(ProbeResult {
                request_id: format!("{}{request}", mrl_proto::DOCTOR_PROBE_PREFIX),
                doctor_report_json: doc,
                ..Default::default()
            })),
            ..Default::default()
        },
    };
    let valid = serde_json::to_string(&fake_report().await).unwrap();
    sink.deliver(reply(b, 1, Some(valid.clone())))
        .await
        .unwrap();
    let latest = |node| mrl_server::modules::doctor::report::latest(core.db.db(), node);
    assert!(latest(a).await.unwrap().is_none());
    assert!(latest(b).await.unwrap().is_none());
    sink.deliver(reply(a, 1, Some(valid.clone())))
        .await
        .unwrap();
    let saved = latest(a)
        .await
        .unwrap()
        .expect("the requested machine can answer");
    sink.deliver(reply(a, 2, Some(valid))).await.unwrap();
    assert_eq!(latest(a).await.unwrap(), Some(saved));
}

// ---------- the Link Doctor ----------

/// The workspace Python with mrl-runtime (`uv sync`), to run the real `link_check` task.
fn task_python() -> Option<std::path::PathBuf> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let found = std::env::var_os("MRL_TEST_PYTHON")
        .map(std::path::PathBuf::from)
        .or_else(|| {
            [".venv/bin/python", ".venv/Scripts/python.exe"]
                .iter()
                .map(|p| root.join(p))
                .find(|p| p.is_file())
        });
    if found.is_none() && std::env::var("MRL_TEST_LINK_PYTHON_REQUIRED").as_deref() == Ok("1") {
        panic!("MRL_TEST_LINK_PYTHON_REQUIRED=1 but no Python with mrl-runtime (run uv sync)");
    }
    found
}

const RUN_LINK_TASK: &str = r#"
import json, sys
from pathlib import Path
from mrl_runtime.builtin.link_check import LINK_CHECK
from mrl_runtime.builtin.tasks import TaskContext
inputs = json.loads(sys.argv[1])
assert not LINK_CHECK.validate(inputs, {})
list(LINK_CHECK.run(TaskContext(inputs, {}, Path(sys.argv[2]), lambda: False)))
"#;

/// Runs the job's real task on this machine and returns its `link.json`.
async fn run_link_task(python: &std::path::Path, inputs: &Value) -> Vec<u8> {
    let out = tempfile::tempdir().unwrap();
    let status = tokio::process::Command::new(python)
        .arg("-c")
        .arg(RUN_LINK_TASK)
        .arg(inputs.to_string())
        .arg(out.path())
        .status()
        .await
        .unwrap();
    assert!(status.success(), "link_check task failed");
    std::fs::read(out.path().join("link.json")).unwrap()
}

fn side_json(role: &str, extra: Value) -> Vec<u8> {
    let mut doc = json!({"format": "mrl-link-check/1", "method": "tcp", "role": role});
    for (k, v) in extra.as_object().unwrap() {
        doc[k] = v.clone();
    }
    doc.to_string().into_bytes()
}

/// What INT-6 records once a built-in job's outputs are in: a committed artifact holding
/// `link.json`, on the job's row, with the job FINALIZING.
async fn register_link_outputs(
    core: &Core,
    store: &mrl_server::modules::artifacts::ArtifactStore,
    org: OrgId,
    project: Uuid,
    job: Uuid,
    bytes: Vec<u8>,
) {
    let org_text = org.to_string();
    let st = store.org_store(&org_text).await.unwrap();
    let sha = mrl_storage::sha256_hex(&bytes);
    let key = st.keys().blob(&sha).unwrap();
    st.put(&key, bytes.clone().into()).await.unwrap();
    let manifest = json!({"schema_version": "artifact-manifest/v1", "kind": "other",
        "created_at": "2026-11-30T00:00:00Z",
        "files": [{"path": "link.json", "size": bytes.len(), "sha256": sha, "role": "data"}]});
    let art = Uuid::now_v7();
    sqlx::query(
        "INSERT INTO artifacts (id, org_id, project_id, name, kind, prefix, manifest, size_bytes,
            state, created_by, committed_at, files_checked)
         VALUES ($1, $2, $3, $4, 'other', $5, $6, $7, 'COMMITTED', 'test', now(), true)",
    )
    .bind(art)
    .bind(&org_text)
    .bind(mrl_domain::ids::ProjectId::from_uuid(project).to_string())
    .bind(format!("outputs-{job}"))
    .bind(format!("orgs/{org_text}/outputs/{job}/"))
    .bind(&manifest)
    .bind(i64::try_from(bytes.len()).unwrap())
    .execute(core.db.pool())
    .await
    .unwrap();
    sqlx::query("UPDATE builtin_jobs SET artifact_id = $2 WHERE job_id = $1")
        .bind(job)
        .bind(art)
        .execute(core.db.pool())
        .await
        .unwrap();
    sqlx::query("UPDATE jobs SET state = 'FINALIZING' WHERE id = $1")
        .bind(job)
        .execute(core.db.pool())
        .await
        .unwrap();
}

/// Runs the verifier on a finished job and applies its write, as the finalize pass does.
async fn finish_link_job(
    core: &Core,
    verifier: &mrl_server::modules::doctor::link::LinkCheckVerifier,
    job: Uuid,
) {
    use mrl_server::modules::jobs::chains::{CompletionVerifier, Verification};
    let row: mrl_server::modules::jobs::JobRow = sqlx::query_as("SELECT * FROM jobs WHERE id = $1")
        .bind(job)
        .fetch_one(core.db.pool())
        .await
        .unwrap();
    let (verdict, write) = verifier.prepare(&row).await.unwrap();
    assert_eq!(verdict, Verification::Verified);
    let mut tx = core.db.db().begin().await.unwrap();
    sqlx::query("UPDATE jobs SET state = 'COMPLETED' WHERE id = $1")
        .bind(job)
        .execute(&mut *tx)
        .await
        .unwrap();
    write.unwrap().commit(&mut tx).await.unwrap();
    tx.commit().await.unwrap();
}

/// `(task, inputs, node_ids)` of a check's job.
async fn link_job(core: &Core, job: Uuid) -> (String, Value, Value) {
    sqlx::query_as(
        "SELECT j.kind, b.inputs, j.resource_request -> 'roles' -> 0 -> 'node_ids'
           FROM jobs j JOIN builtin_jobs b ON b.job_id = j.id WHERE j.id = $1",
    )
    .bind(job)
    .fetch_one(core.db.pool())
    .await
    .unwrap()
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn the_link_doctor_pins_a_job_to_each_machine_and_shows_the_firewall_fix() {
    use mrl_server::modules::doctor::link::{passed, LinkCheckVerifier};
    let org = OrgId::new();
    // Keep the three probe ports out of the runner's outbound ephemeral range.
    let (port, reserved) = (24_000..24_500)
        .step_by(3)
        .find_map(|port| {
            let [Ok(main), Ok(first), Ok(second)] = [port, port + 1, port + 2]
                .map(|port| std::net::TcpListener::bind(("0.0.0.0", port)))
            else {
                return None;
            };
            Some((port, (main, first, second)))
        })
        .expect("three adjacent Link Doctor test ports");
    let core = Core::start(Mode::Team, org, |cfg, _| {
        cfg.machines.link_check_port = port;
        cfg.machines.link_check_seconds = 5;
    })
    .await;
    let (ws, prj) = (Uuid::now_v7(), mrl_domain::ids::ProjectId::new());
    let (a, b, mac) = (NodeId::new(), NodeId::new(), NodeId::new());
    let linux = r#"{"platform": "PLATFORM_LINUX", "disk_free_bytes": 107374182400, "cuda_runtime": "12.4",
        "gpus": [{"vendor": "nvidia", "driver_version": "550.1", "model": "RTX 4060"}]}"#;
    core.db
        .seed(&format!(
            "INSERT INTO organizations (id, slug, name, kind) VALUES ('{o}', 'p33-link', 'Link', 'team');
             INSERT INTO workspaces (id, org_id, slug, name) VALUES ('{ws}', '{o}', 'w', 'W');
             INSERT INTO projects (id, org_id, workspace_id, slug, name)
               VALUES ('{p}', '{o}', '{ws}', 'p', 'P');
             UPDATE compute_pools SET org_id = '{o}' WHERE id = '{pool}';
             INSERT INTO compute_nodes (id, pool_id, hostname, lifecycle, status, agent_version, inventory)
               VALUES ('{a}', '{pool}', 'laptop-a', 'STATIC', 'ONLINE', '0.7.0', '{linux}'),
                      ('{b}', '{pool}', 'laptop-b', 'STATIC', 'ONLINE', '0.7.0', '{linux}'),
                      ('{mac}', '{pool}', 'the-mac', 'STATIC', 'ONLINE', '0.7.0',
                       '{{\"platform\": \"PLATFORM_MACOS\", \"apple_silicon\": true}}');",
            o = org.as_uuid(),
            p = prj.as_uuid(),
            pool = core.pool_uuid(),
            a = a.as_uuid(),
            b = b.as_uuid(),
            mac = mac.as_uuid(),
        ))
        .await;
    let start = |x: NodeId, y: NodeId| {
        json!({"node_a": x.to_string(), "node_b": y.to_string(), "project_id": prj.to_string(),
               "address": "127.0.0.1"})
    };

    // Different chips: refused at once, with why and what to do instead; nothing runs.
    let r = core
        .call(
            Method::POST,
            "/api/v1/machines/link-checks",
            Some(start(a, mac)),
        )
        .await;
    assert_eq!(r.status, 201, "{}", r.text());
    let refused = r.json();
    assert_eq!(refused["state"], "REFUSED");
    assert_eq!(refused["result"]["findings"][0]["code"], "MRL-LINK-001");
    assert_eq!(
        refused["result"]["alternatives"].as_array().unwrap().len(),
        3
    );
    // Machine work needs no project (a new install has none yet).
    let no_project = core
        .call(
            Method::POST,
            "/api/v1/machines/link-checks",
            Some(json!({"node_a": a.to_string(), "node_b": mac.to_string()})),
        )
        .await;
    assert_eq!(
        (no_project.status, no_project.json()["state"].clone()),
        (201, json!("REFUSED")),
        "{}",
        no_project.text()
    );
    let jobs: i64 = sqlx::query_scalar("SELECT count(*) FROM jobs WHERE kind = 'LINK_CHECK'")
        .fetch_one(core.db.pool())
        .await
        .unwrap();
    assert_eq!(jobs, 0);

    // Two NVIDIA laptops: one job pinned to each, A waits and B dials A.
    let r = core
        .call(
            Method::POST,
            "/api/v1/machines/link-checks",
            Some(start(a, b)),
        )
        .await;
    assert_eq!(r.status, 201, "{}", r.text());
    let check = r.json();
    assert_eq!(check["state"], "RUNNING");
    assert_eq!(check["waiting_for"], json!(["laptop-a", "laptop-b"]));
    let id = Uuid::from_str(check["id"].as_str().unwrap()).unwrap();
    let (job_a, job_b): (Uuid, Uuid) =
        sqlx::query_as("SELECT job_a, job_b FROM link_checks WHERE id = $1")
            .bind(id)
            .fetch_one(core.db.pool())
            .await
            .unwrap();
    let (kind_a, in_a, pin_a) = link_job(&core, job_a).await;
    let (kind_b, in_b, pin_b) = link_job(&core, job_b).await;
    assert_eq!(
        (kind_a.as_str(), kind_b.as_str()),
        ("LINK_CHECK", "LINK_CHECK")
    );
    assert_eq!(
        (pin_a, pin_b),
        (json!([a.to_string()]), json!([b.to_string()]))
    );
    assert_eq!(
        (in_a["role"].clone(), in_b["role"].clone()),
        (json!("listen"), json!("connect"))
    );
    assert_eq!(in_a["session"], in_b["session"]);
    assert_eq!(in_a["session"].as_str().unwrap().len(), 64);
    assert_eq!(
        (in_b["peer"].clone(), in_b["port"].clone()),
        (json!("127.0.0.1"), json!(port))
    );

    // One check per machine at a time.
    let busy = core
        .call(
            Method::POST,
            "/api/v1/machines/link-checks",
            Some(start(b, a)),
        )
        .await;
    assert_eq!(
        (busy.status, busy.json()["code"].clone()),
        (409, json!("MRL-STATE-332"))
    );

    // The verifier waits for outputs, then stores each side; with both in, the verdict.
    let store = mrl_server::modules::artifacts::ArtifactsModule::with_backend(
        core.db.db().clone(),
        mrl_storage::BackendConfig::Local {
            root: core._dir.path().join("objects"),
        },
        Mode::Team,
        core._dir.path().join("scratch"),
    )
    .store();
    let verifier = LinkCheckVerifier::with_store(core.db.db().clone(), store.clone());
    {
        use mrl_server::modules::jobs::chains::CompletionVerifier;
        let row: mrl_server::modules::jobs::JobRow =
            sqlx::query_as("SELECT * FROM jobs WHERE id = $1")
                .bind(job_a)
                .fetch_one(core.db.pool())
                .await
                .unwrap();
        assert!(verifier.verify(&row).await.is_err(), "no outputs yet: wait");
    }
    let python = task_python();
    let (main, probes_a, probes_b) = reserved;
    drop(main); // the first connect sees the same refusal as a rejecting firewall
    let blocked = match &python {
        Some(py) => run_link_task(py, &in_b).await,
        None => side_json(
            "connect",
            json!({"connected": false, "error": "refused", "peer": "127.0.0.1", "port": port}),
        ),
    };
    let listened = side_json(
        "listen",
        json!({"connected": false, "error": "no_peer", "port": port}),
    );
    register_link_outputs(&core, &store, org, prj.as_uuid(), job_b, blocked).await;
    finish_link_job(&core, &verifier, job_b).await;
    let half = core
        .call(
            Method::GET,
            &format!("/api/v1/machines/link-checks/{id}"),
            None,
        )
        .await
        .json();
    assert_eq!(half["state"], "RUNNING", "one side in: still running");
    register_link_outputs(&core, &store, org, prj.as_uuid(), job_a, listened).await;
    finish_link_job(&core, &verifier, job_a).await;
    let done = core
        .call(
            Method::GET,
            &format!("/api/v1/machines/link-checks/{id}"),
            None,
        )
        .await
        .json();
    assert_eq!(done["state"], "DONE", "{done}");
    assert_eq!(done["result"]["ready"], false);
    let f = &done["result"]["findings"][0];
    assert_eq!(
        (f["code"].as_str(), f["machine"].as_str()),
        (Some("MRL-LINK-004"), Some("laptop-a"))
    );
    assert!(
        f["detail"]
            .as_str()
            .unwrap()
            .contains(&format!("port {port}")),
        "{f}"
    );
    let fix = f["fix"][0].as_str().unwrap();
    assert!(
        fix.contains(&format!("sudo ufw allow {port}:{}/tcp", port + 2)),
        "{fix}"
    );
    assert!(passed(
        core.db.db(),
        Some(org.as_uuid()),
        a.as_uuid(),
        b.as_uuid(),
        Duration::from_secs(60)
    )
    .await
    .unwrap()
    .is_none());

    // With the port open: the real measurement between the two (both tasks on this machine
    // when it has the Python environment), bandwidth and a passing verdict.
    let r = core
        .call(
            Method::POST,
            "/api/v1/machines/link-checks",
            Some(start(a, b)),
        )
        .await;
    assert_eq!(r.status, 201, "{}", r.text());
    let id = Uuid::from_str(r.json()["id"].as_str().unwrap()).unwrap();
    let (job_a, job_b): (Uuid, Uuid) =
        sqlx::query_as("SELECT job_a, job_b FROM link_checks WHERE id = $1")
            .bind(id)
            .fetch_one(core.db.pool())
            .await
            .unwrap();
    let (_, in_a, _) = link_job(&core, job_a).await;
    let (_, in_b, _) = link_job(&core, job_b).await;
    let (side_a, side_b) = match &python {
        Some(py) => {
            drop((probes_a, probes_b));
            let listener = tokio::spawn({
                let (py, in_a) = (py.clone(), in_a.clone());
                async move { run_link_task(&py, &in_a).await }
            });
            tokio::time::sleep(Duration::from_millis(500)).await;
            let b_side = run_link_task(py, &in_b).await;
            (listener.await.unwrap(), b_side)
        }
        None => {
            let good = json!({"connected": true, "rtt_ms": {"median": 0.3, "min": 0.2},
                "clock_offset_ms": 0.0, "send_mbps": 5000.0, "receive_mbps": 5000.0,
                "wifi": false, "peer": "127.0.0.1", "ports": [{"port": port + 1, "open": true, "listening": true}, {"port": port + 2, "open": true, "listening": true}]});
            (
                side_json("listen", good.clone()),
                side_json("connect", good),
            )
        }
    };
    register_link_outputs(&core, &store, org, prj.as_uuid(), job_a, side_a).await;
    finish_link_job(&core, &verifier, job_a).await;
    register_link_outputs(&core, &store, org, prj.as_uuid(), job_b, side_b).await;
    finish_link_job(&core, &verifier, job_b).await;
    let good = core
        .call(
            Method::GET,
            &format!("/api/v1/machines/link-checks/{id}"),
            None,
        )
        .await
        .json();
    assert_eq!(good["state"], "DONE", "{good}");
    let res = &good["result"];
    assert!(
        res["a_to_b_mbps"].as_f64().is_some_and(|v| v > 0.0)
            && res["b_to_a_mbps"].as_f64().is_some_and(|v| v > 0.0),
        "{res}"
    );
    assert!(res["rtt_ms"].as_f64().is_some());
    assert_eq!(res["ready"], true, "{res}");
    let measured = passed(
        core.db.db(),
        Some(org.as_uuid()),
        b.as_uuid(),
        a.as_uuid(),
        Duration::from_secs(60),
    )
    .await
    .unwrap()
    .expect("either way round");
    assert_eq!((measured.listener, measured.port), (a.as_uuid(), port));
    assert_eq!(measured.peer_ip.to_string(), "127.0.0.1");
    assert!(passed(
        core.db.db(),
        Some(Uuid::new_v4()),
        a.as_uuid(),
        b.as_uuid(),
        Duration::from_secs(60)
    )
    .await
    .unwrap()
    .is_none());
    assert!(passed(
        core.db.db(),
        Some(org.as_uuid()),
        a.as_uuid(),
        b.as_uuid(),
        Duration::ZERO
    )
    .await
    .unwrap()
    .is_none());
    let list = core
        .call(
            Method::GET,
            &format!("/api/v1/machines/link-checks?node={a}"),
            None,
        )
        .await
        .json();
    assert_eq!(list["items"].as_array().unwrap().len(), 4);
    assert_eq!(list["items"][0]["id"], id.to_string());
    assert_eq!(measured.dialer, b.as_uuid());
    assert!(!measured.measured_by.is_empty());
    sqlx::query("INSERT INTO link_checks (id, org_id, project_id, node_a, node_b, address, port, state, created_by, finished_at)
                 VALUES ($1, $2, $3, $4, $5, '127.0.0.1', $6, 'REFUSED', 'test', now())")
        .bind(Uuid::now_v7()).bind(org.as_uuid()).bind(prj.as_uuid()).bind(b.as_uuid()).bind(a.as_uuid()).bind(i32::from(port))
        .execute(core.db.pool()).await.unwrap();
    assert!(passed(
        core.db.db(),
        Some(org.as_uuid()),
        a.as_uuid(),
        b.as_uuid(),
        Duration::from_secs(60)
    )
    .await
    .unwrap()
    .is_none());

    let expired = core
        .call(
            Method::POST,
            "/api/v1/machines/link-checks",
            Some(start(a, b)),
        )
        .await;
    assert_eq!(expired.status, 201, "{}", expired.text());
    let expired = Uuid::from_str(expired.json()["id"].as_str().unwrap()).unwrap();
    sqlx::query("UPDATE link_checks SET created_at = now() - interval '16 minutes' WHERE id = $1")
        .bind(expired)
        .execute(core.db.pool())
        .await
        .unwrap();

    use mrl_server::modules::doctor::link::{get, settle_checks};
    settle_checks(core.db.db()).await.unwrap();
    let settled = get(core.db.db(), expired).await.unwrap().unwrap();
    assert_eq!(settled.state, "FAILED");
    assert!(settled.finished_at.is_some());
    let states: Vec<String> = sqlx::query_scalar("SELECT state FROM jobs WHERE id IN ($1, $2)")
        .bind(settled.job_a)
        .bind(settled.job_b)
        .fetch_all(core.db.pool())
        .await
        .unwrap();
    assert_eq!(states, ["CANCELLED", "CANCELLED"]);
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL (just test-integration)"]
async fn live_readings_stream_as_they_arrive_and_end_when_the_machine_is_removed() {
    let core = Core::start(Mode::Solo, OrgId::new(), |_, _| {}).await;
    let (node, gpu) = (NodeId::new(), Uuid::now_v7());
    core.db
        .seed(&format!(
            "INSERT INTO compute_nodes (id, pool_id, hostname, lifecycle, status, inventory,
                telemetry, telemetry_at)
               VALUES ('{n}', '{pool}', 'laptop-a', 'STATIC', 'ONLINE',
                '{{\"ram_bytes\": 17179869184}}',
                '{{\"ram_used_bytes\": 4294967296, \"memory_pressure\": \"\"}}', now());
             INSERT INTO gpu_devices (id, node_id, vendor, device_uuid, index_on_node, model, arch,
                vram_total_bytes)
               VALUES ('{gpu}', '{n}', 'nvidia', 'GPU-1', 0, 'RTX 4060', 'sm_89', 8589934592);
             INSERT INTO node_telemetry_latest (gpu_device_id, util_pct, mem_used_bytes, temp_c,
                thermal_throttling, observed_at)
               VALUES ('{gpu}', 87, 6442450944, 71, false, now());",
            n = node.as_uuid(),
            pool = core.pool_uuid(),
        ))
        .await;
    let (send, mut events) = tokio::sync::mpsc::unbounded_channel::<String>();
    let addr = core.server.api();
    let (header, secret) = (core.auth.0, core.auth.1.clone());
    let reader = tokio::spawn(async move {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut tcp = tokio::net::TcpStream::connect(addr).await.unwrap();
        tcp.write_all(
            format!(
                "GET /api/v1/machines/{node}/live HTTP/1.1\r\nhost: {addr}\r\nconnection: close\r\n{header}: {secret}\r\n\r\n"
            )
            .as_bytes(),
        )
        .await
        .unwrap();
        let mut buf = vec![0u8; 16 << 10];
        loop {
            let n = tcp.read(&mut buf).await.unwrap();
            if n == 0 {
                break;
            }
            send.send(String::from_utf8_lossy(&buf[..n]).into_owned())
                .unwrap();
        }
    });
    let mut seen = String::new();
    let sample = |seen: &str, nth: usize| -> Option<Value> {
        seen.split("event: sample\n")
            .nth(nth)
            .and_then(|rest| rest.lines().next())
            .and_then(|l| l.strip_prefix("data: "))
            .and_then(|d| serde_json::from_str(d).ok())
    };
    let first = loop {
        let chunk = tokio::time::timeout(Duration::from_secs(10), events.recv())
            .await
            .unwrap()
            .unwrap();
        seen.push_str(&chunk);
        if let Some(s) = sample(&seen, 1) {
            break s;
        }
    };
    assert!(seen.starts_with("HTTP/1.1 200"), "{seen}");
    assert!(seen.contains("text/event-stream"));
    assert_eq!(first["status"], "ONLINE");
    assert_eq!(first["ram_total_bytes"], 17179869184u64);
    assert_eq!(first["ram_used_bytes"], 4294967296u64);
    assert_eq!(first["unified_memory"], false);
    assert!(first["memory_pressure"].is_null());
    let g = &first["gpus"][0];
    assert_eq!(
        (
            g["model"].as_str(),
            g["utilization_percent"].as_i64(),
            g["temperature_c"].as_i64()
        ),
        (Some("RTX 4060"), Some(87), Some(71))
    );
    assert_eq!(g["memory_total_bytes"], 8589934592u64);

    // New readings make a new sample; removing the machine ends the stream.
    core.db
        .seed(&format!(
            "UPDATE node_telemetry_latest SET util_pct = 12, observed_at = now() + interval '1 second'
              WHERE gpu_device_id = '{gpu}';"
        ))
        .await;
    let second = loop {
        let chunk = tokio::time::timeout(Duration::from_secs(10), events.recv())
            .await
            .unwrap()
            .unwrap();
        seen.push_str(&chunk);
        if let Some(s) = sample(&seen, 2) {
            break s;
        }
    };
    assert_eq!(second["gpus"][0]["utilization_percent"], 12);
    core.db
        .seed(&format!(
            "UPDATE compute_nodes SET status = 'DECOMMISSIONED' WHERE id = '{}';",
            node.as_uuid()
        ))
        .await;
    tokio::time::timeout(Duration::from_secs(15), reader)
        .await
        .expect("the stream ends after the machine is removed")
        .unwrap();
    let other = core
        .call(
            Method::GET,
            &format!("/api/v1/machines/{}/live", NodeId::new()),
            None,
        )
        .await;
    assert_eq!(other.status, 404);
}
