//! Use the verified machine install target and P33's existing SSH and WSL transports.
use super::{
    api::{bad, TeamReply},
    desktop, Bootstrap,
};
use crate::{
    db::Db,
    modules::{
        auth::Caller,
        jobs::{scope, JobsError},
        machines::{codes, MachinesModule},
        ssh_install::{
            session::{Credentials, Session},
            LocalShell, Shell, SshShell, Wrap,
        },
    },
    transports::ssh::SshTarget,
    AppState,
};
use axum::{extract::State, http::StatusCode, Extension, Json};
use mrl_domain::ids::NodeId;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{path::Path, time::Duration};

#[derive(Serialize, Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct TeamInstall {
    node: String,
    name: String,
    address: String,
    transport: String,
}
fn failed() -> JobsError {
    JobsError::domain(codes::COMMAND_FAILED,StatusCode::SERVICE_UNAVAILABLE,"The team service could not start. Check the machine’s SSH connection, user service, certificate and installation package.")
}
async fn run(shell: &dyn Shell, cmd: &str, input: &[u8]) -> Result<(), JobsError> {
    let output = shell
        .run(cmd, Some(input), Duration::from_secs(300))
        .await
        .map_err(|_| failed())?;
    if !output.ok() {
        return Err(failed());
    }
    Ok(())
}
async fn provision(shell: &dyn Shell, archive: &Path, config: &str) -> Result<(), JobsError> {
    let data = tokio::fs::read(archive).await.map_err(|_| {
        JobsError::domain(
            codes::NO_BUILD,
            StatusCode::SERVICE_UNAVAILABLE,
            "Add the matching team package to the team builds folder.",
        )
    })?;
    let sha: String = Sha256::digest(&data)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let attempt = uuid::Uuid::new_v4().simple().to_string();
    let cd=format!("set -eu; umask 077; mkdir -p ~/.local/share/masterrl-team; cd ~/.local/share/masterrl-team; mkdir -p {attempt}; cd {attempt};");
    run(shell,&format!("{cd} cat > team.tar.gz; test x$({{ sha256sum team.tar.gz 2>/dev/null || shasum -a 256 team.tar.gz; }} | cut -d' ' -f1) = x{sha}"),&data).await?;
    run(
        shell,
        &format!("{cd} cat > settings.toml"),
        config.as_bytes(),
    )
    .await?;
    run(shell, &format!("{cd} cat > run"), include_bytes!("run.sh")).await?;
    run(
        shell,
        &format!("{cd} cat > install.sh; sh install.sh"),
        include_bytes!("install.sh"),
    )
    .await
}

#[utoipa::path(post,path="/team/install",operation_id="team_install",tag="team",request_body=TeamInstall,responses((status=200,body=TeamReply,description="Headless team service installed")))]
pub(super) async fn install(
    State(state): State<AppState>,
    Extension(db): Extension<Db>,
    Caller(ctx): Caller,
    Json(b): Json<TeamInstall>,
) -> Result<Json<TeamReply>, JobsError> {
    let (_, account) = desktop::access(&db, &state, &ctx).await?;
    let node = scope::parse_id::<NodeId>(&b.node, "machine")?;
    if !state.config.team.trusted_cores.contains(&b.address) {
        return Err(bad(
            "Add this address to team.trusted_cores before installing the team server.",
        ));
    }
    if !super::valid_name(&b.name) || !super::origin(&b.address) || !super::transport(&b.transport)
    {
        return Err(bad("Check the team name, transport and server address."));
    }
    let target=sqlx::query_as::<_,(String,Option<i32>,Option<String>,serde_json::Value)>(
      "SELECT i.target,i.ssh_port,i.ssh_user,i.platform FROM machine_installs i JOIN compute_nodes n ON n.id=i.node_id
       JOIN compute_pools p ON p.id=n.pool_id LEFT JOIN organizations o ON o.id=p.org_id
       WHERE n.id=$1 AND n.status='ONLINE' AND i.state='SUCCEEDED' AND i.pool_id=p.id AND (p.org_id IS NULL OR o.kind='personal')
       ORDER BY i.finished_at DESC LIMIT 1").bind(node.as_uuid()).fetch_optional(db.pool()).await?.ok_or_else(||bad("Choose an online machine added through the app or SSH."))?;
    let (host, port, user, p) = target;
    let (Some(os @ ("linux" | "macos")), Some(arch @ ("aarch64" | "x86_64"))) =
        (p["os"].as_str(), p["arch"].as_str())
    else {
        return Err(failed());
    };
    let wrap = if p["wsl"] == true {
        Wrap::Wsl
    } else {
        Wrap::Posix
    };
    let dir = state
        .config
        .team
        .builds
        .clone()
        .or_else(|| std::env::current_exe().ok()?.parent().map(Path::to_owned))
        .ok_or_else(failed)?;
    let package = dir.join(format!("mrl-team-{os}-{arch}.tar.gz"));
    let mut conf = crate::Config {
        auth: state.config.auth.clone(),
        ..Default::default()
    };
    conf.auth.keychain_service = "masterrl-team".to_owned();
    let public = url::Url::parse(&b.address).map_err(|_| failed())?;
    let direct = matches!(b.transport.as_str(), "lan" | "tailscale");
    if direct && public.scheme() != "https" {
        return Err(bad("LAN and Tailscale need an HTTPS server address."));
    }
    let bind = if direct { "0.0.0.0" } else { "127.0.0.1" };
    let port_api = if direct {
        public.port_or_known_default().unwrap_or(8443)
    } else {
        8443
    };
    conf.server.listeners.api = format!("{bind}:{port_api}").parse().map_err(|_| failed())?;
    conf.server.listeners.grpc = "0.0.0.0:9444".parse().map_err(|_| failed())?;
    conf.server.listeners.internal = "127.0.0.1:9091".parse().map_err(|_| failed())?;
    if direct {
        conf.server.tls = Some(crate::config::TlsConfig {
            cert_path: "../cert.pem".into(),
            key_path: "../key.pem".into(),
        })
    }
    conf.team.bootstrap = Some(Bootstrap {
        owner: account.user.id.to_string(),
        name: b.name,
        address: b.address,
        transport: b.transport,
    });
    #[derive(Serialize)]
    struct Settings<'a> {
        auth: &'a crate::modules::auth::AuthConfig,
        team: &'a super::TeamConfig,
        server: &'a crate::config::ServerConfig,
    }
    let config = toml::to_string(&Settings {
        auth: &conf.auth,
        team: &conf.team,
        server: &conf.server,
    })
    .map_err(|_| failed())?;
    let mut tx = db.begin().await?;
    crate::modules::desktop::api::audit(&mut tx, &state, &ctx, "team.install_requested", &b.node)
        .await?;
    tx.commit().await?;
    if host == "this_computer" {
        provision(&LocalShell::new(wrap), &package, &config).await?;
    } else {
        let machines = MachinesModule::new(db.clone(), &state.config).machines();
        let inst = &machines.installer;
        let target = SshTarget::resolve(
            &host,
            port.and_then(|p| u16::try_from(p).ok()),
            user.as_deref(),
            inst.ssh_config.as_deref(),
        );
        let session = Session::open(&target, &inst.known_hosts, &Credentials::default())
            .await
            .map_err(|_| failed())?;
        let result = provision(
            &SshShell {
                session: &session,
                wrap,
            },
            &package,
            &config,
        )
        .await;
        session.close().await;
        result?;
    }
    let mut tx = db.begin().await?;
    crate::modules::desktop::api::audit(&mut tx, &state, &ctx, "team.install", &b.node).await?;
    tx.commit().await?;
    Ok(Json(TeamReply::default()))
}
