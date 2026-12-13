//! Verify both directions on the machine's authenticated transfer path.

use super::{authorize_node, codes, node_id, Machines};
use crate::app::AppState;
use crate::modules::artifacts::{self, ArtifactsModule};
use crate::modules::jobs::{scope, JobsError};
use crate::modules::nodes::commands::{CommandKind, CommandSender, NewCommand};
use crate::seams::RequestContext;
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::{Extension, Json};
use mrl_domain::ids::NodeId;
use mrl_proto::agent::v1::{command::Kind, Probe, TransferProbe};
use mrl_storage::TicketMethod;
use serde::Serialize;
use std::sync::Arc;
use std::time::Duration;
use uuid::Uuid;

const PROBE_BYTES: u64 = 17 << 20;
const PROBE_WAIT: Duration = Duration::from_secs(100);

/// A verified upload and download, including the multipart path.
#[derive(Debug, Serialize, utoipa::ToSchema)]
pub(super) struct TransferCheck {
    bytes: u64,
}

fn failure(detail: impl Into<String>) -> JobsError {
    JobsError::domain(
        codes::COMMAND_FAILED,
        StatusCode::UNPROCESSABLE_ENTITY,
        detail.into(),
    )
}

#[utoipa::path(post, path="/machines/{node}/transfer-check", tag="machines", operation_id="machine_transfer_check",
    params(("node"=String, Path, description="Machine id.")),
    responses((status=200, body=TransferCheck), (status=422, body=crate::error::Problem)))]
pub(super) async fn route(
    State(state): State<AppState>,
    Extension(machines): Extension<Arc<Machines>>,
    Path(node): Path<String>,
    ctx: RequestContext,
) -> Result<Json<TransferCheck>, JobsError> {
    let node = node_id(&node)?;
    let org = crate::modules::nodes::store::node_org(&machines.db, node)
        .await
        .map_err(super::unavailable)?
        .ok_or_else(|| JobsError::not_found("machine"))?;
    verify(&state, &machines, &ctx, node, org).await?;
    Ok(Json(TransferCheck { bytes: PROBE_BYTES }))
}

pub(crate) async fn verify(
    state: &AppState,
    machines: &Machines,
    ctx: &RequestContext,
    node: Uuid,
    org: Option<Uuid>,
) -> Result<(), JobsError> {
    let (authorized, member) =
        crate::modules::team::access::Membership::authorize(&machines.db, ctx, org, async {
            authorize_node(state, &machines.db, ctx, "compute.manage", node)
                .await
                .map_err(JobsError::from)
        })
        .await?;
    if authorized != org {
        return Err(JobsError::not_found("machine"));
    }
    if !crate::modules::doctor::remote::connected(&machines.db, node)
        .await
        .map_err(super::unavailable)?
    {
        return Err(failure(
            "Connect the machine before checking its file transfers.",
        ));
    }
    let namespace = org
        .and_then(scope::org_text)
        .unwrap_or_else(|| artifacts::LOCAL_ORG.to_owned());
    let mut ctx = ctx.clone();
    ctx.org = Some(namespace.clone());
    let request_id = Uuid::now_v7();
    let prefix = format!("orgs/{namespace}/jobs/{request_id}/transfer-check");
    let input = format!("{prefix}/download.bin");
    let output = format!("{prefix}/upload.bin");
    let store = ArtifactsModule::new(machines.db.clone(), &state.config).store();
    let objects = store
        .org_store(&namespace)
        .await
        .map_err(super::unavailable)?;
    let payload = vec![0x4d; PROBE_BYTES as usize];
    let sha = mrl_storage::sha256_hex(&payload);

    // Intents let the existing storage sweep reclaim either object if the core stops.
    for key in [&input, &output] {
        store
            .intend(&namespace, key, None)
            .await
            .map_err(super::unavailable)?;
    }
    let verified = async {
        objects.put(&input, payload.into()).await.map_err(super::unavailable)?;
        let download = store
            .bound_agent_ticket(&state.seams, &ctx, &input, TicketMethod::Get, PROBE_BYTES, member)
            .await.map_err(super::unavailable)?;
        let upload = store
            .bound_agent_ticket(&state.seams, &ctx, &output, TicketMethod::Put, PROBE_BYTES, member)
            .await.map_err(super::unavailable)?;
        let pack = |ticket: &mrl_storage::TransferTicket| {
            serde_json::to_vec(ticket).map_err(|_| failure("A transfer ticket could not be prepared."))
        };
        let command = Kind::Probe(Probe {
            request_id: format!("transfer:{request_id}"),
            transfer: Some(TransferProbe {
                download_ticket_json: pack(&download)?,
                upload_ticket_json: pack(&upload)?,
                sha256: sha.clone(),
            }),
            ..Default::default()
        });
        let sender = CommandSender::new(&machines.gateway, &[CommandKind::Probe]);
        let sent = sender
            .send(NodeId::from_uuid(node), NewCommand::new(command).deadline(PROBE_WAIT))
            .await.map_err(|_| failure("The machine did not accept a transfer test."))?;
        tokio::time::timeout(PROBE_WAIT, async {
            loop {
                let status = sender.status(sent.id).await.map_err(super::unavailable)?;
                if let Some(status) = status {
                    if status.state == "COMPLETED"
                        && status.result.as_ref().is_some_and(|r| r["accepted"] == true)
                    {
                        break Ok(());
                    }
                    if matches!(status.state.as_str(), "FAILED" | "EXPIRED" | "SUPERSEDED" | "COMPLETED") {
                        break Err(failure("The machine could not transfer files. Check its connection to the HTTPS transfer endpoint, then try again."));
                    }
                }
                tokio::time::sleep(Duration::from_millis(250)).await;
            }
        }).await.map_err(|_| failure("The transfer test timed out. Check that the machine is online and can reach the HTTPS transfer endpoint."))??;
        let bytes = objects.get(&output).await
            .map_err(|_| failure("The machine did not return the test file. Update its agent and check the transfer endpoint."))?;
        if bytes.len() as u64 != PROBE_BYTES || mrl_storage::sha256_hex(&bytes) != sha {
            return Err(failure("The returned transfer test file did not match."));
        }
        Ok(())
    }.await;
    for key in [&input, &output] {
        let _ = objects.delete(key).await;
    }
    verified
}
