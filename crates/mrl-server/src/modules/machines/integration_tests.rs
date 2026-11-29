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
        let nodes = NodesModule::new(
            db.db().clone(),
            &cfg,
            Arc::new(InMemorySecretStore::default()),
            LaneRouter::new(),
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
            } else if script.starts_with("cat ") && script.contains("identity/identity.json") {
                Then::Reply(out(0, &s.identity.clone().unwrap_or_default(), ""))
            } else if script.contains(" enroll --listen 127.0.0.1:") {
                s.enrolls += 1;
                let node = NodeId::new();
                s.identity = Some(format!("{{\"link\":{{\"node_id\":\"{node}\"}}}}"));
                Then::Enroll(node)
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
               VALUES ('{theirs_install}', '{other}', '{theirs_pool}', 'their-box', 'someone');",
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

    // A machine without SSH: no doctor run from here, and no self-update.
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
        command.starts_with("wsl.exe -e sh -c \"") && command.contains("--token mrlj_"),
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
    let agent = TestAgent::new(0, |c| {
        c.source = Some(file.clone());
        c.gateway.server = Some(a.to_string());
    });
    let node = agent.enroll(&gw, &gw.token(json!({})).await).await.unwrap();
    let attempt = mrl_domain::ids::AttemptId::new();
    gw.track_attempt(attempt, 1).await;
    mrl_agent::session::Link::of(&agent.ctx)
        .unwrap()
        .set_running(vec![mrl_proto::common::v1::AttemptRef {
            attempt_id: attempt.to_string(),
            fencing_epoch: 1,
            ..Default::default()
        }]);
    let running = agent.run();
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
    running.stop().await;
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
        std::fs::copy(&build, builds.join("mrl-agent-linux-x86_64")).unwrap();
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
