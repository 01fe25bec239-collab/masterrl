//! A loopback-only admission channel for a built-in HTTP provider attempt.
//! The worker can only acquire or release a call. The agent fixes the destination,
//! attempt and epoch. No provider settings, prompts or answers cross this channel.

use super::spec::{AttemptId, AttemptSpec};
use super::AttemptError;
use crate::transfer::TransferClient;
use sha2::{Digest, Sha256};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::task::JoinSet;

pub(super) async fn start(
    spec: &mut AttemptSpec,
    transfer: TransferClient,
    local_token: String,
    tasks: &mut JoinSet<()>,
) -> Result<(), AttemptError> {
    let judge = spec
        .managed_rewards()
        .any(|(_, pin)| pin["judge_provider"]["shared_admission"] == true);
    let job = &mut spec.job_spec;
    if !judge
        && (spec.engine != "builtin"
            || job["job_kind"] != "GENERATE"
            || !matches!(job["task"].as_str(), Some("generate" | "judge_label"))
            || job["inputs"]["provider"]["shared_admission"] != true)
    {
        return Ok(());
    }
    // Re-adoption restores the port from the private attempt record. The worker
    // verifies the agent before handing over its single-attempt admission credential.
    let port = if judge {
        &mut job["managed_relay_port"]
    } else {
        &mut job["inputs"]["provider"]["relay_port"]
    };
    let previous = port
        .as_u64()
        .and_then(|v| u16::try_from(v).ok())
        .unwrap_or(0);
    let failure = |_| AttemptError::Spec("The provider admission channel could not open.".into());
    let listener = TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, previous))
        .await
        .map_err(failure)?;
    *port = listener.local_addr().map_err(failure)?.port().into();
    let attempt = spec.attempt.clone();
    // A remote Solo agent receives an absolute transfer ticket from the core.
    // Only its HTTPS origin is reused, never a presigned object-storage link.
    let origin = spec.inputs.iter().find_map(|i| {
        let url = reqwest::Url::parse(i.url.as_ref()?).ok()?;
        (url.scheme() == "https"
            && url.path().starts_with("/api/v1/transfer/")
            && url.query().is_none()
            && url.fragment().is_none())
        .then(|| url.origin().ascii_serialization())
    });
    tasks.spawn(async move {
        let mut pending = JoinSet::new();
        loop {
            tokio::select! {
                result = listener.accept(), if pending.len() < 128 => {
                    let Ok((conn, _)) = result else { break };
                    let (client, at, origin, token) = (transfer.clone(), attempt.clone(), origin.clone(), local_token.clone());
                    pending.spawn(async move {
                        let _ = tokio::time::timeout(Duration::from_secs(5),
                            handle(conn, &client, &at, origin.as_deref(), &token)).await;
                    });
                }
                _ = pending.join_next(), if !pending.is_empty() => {}
            }
        }
    });
    Ok(())
}

fn proof(role: &[u8], challenge: &[u8; 32], local_token: &str) -> [u8; 32] {
    Sha256::new()
        .chain_update(role)
        .chain_update(challenge)
        .chain_update(local_token)
        .finalize()
        .into()
}

async fn handle(
    mut conn: TcpStream,
    client: &TransferClient,
    attempt: &AttemptId,
    origin: Option<&str>,
    local_token: &str,
) -> std::io::Result<()> {
    let mut challenge = [0_u8; 32];
    conn.read_exact(&mut challenge).await?;
    let mut worker = [0_u8; 32];
    conn.read_exact(&mut worker).await?;
    if worker != proof(b"worker", &challenge, local_token) {
        return Ok(());
    }
    let proof = proof(b"agent", &challenge, local_token);
    conn.write_all(&proof).await?;
    // Fixed-size message: operation, random per-request identifier, scoped credential.
    let mut frame = [0_u8; 97];
    conn.read_exact(&mut frame).await?;
    let Ok(key) = std::str::from_utf8(&frame[33..]) else {
        return Ok(());
    };
    let Ok(call) = std::str::from_utf8(&frame[1..33]) else {
        return Ok(());
    };
    if frame[0] > 2 || !frame[1..].iter().all(u8::is_ascii_hexdigit) {
        return Ok(());
    }
    let mut request = serde_json::json!({
        "attempt": attempt.attempt_id, "epoch": attempt.fencing_epoch,
        "call": call, "release": frame[0] != 0,
    });
    // A metered release adds only two big-endian token counts.
    if frame[0] == 2 {
        request["usage"] = serde_json::json!([conn.read_u64().await?, conn.read_u64().await?]);
    }
    let status = client.provider_permit(origin, key, request).await;
    conn.write_u16(status).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::TransferConfig;
    use axum::{routing::post, Json, Router};
    use serde_json::{json, Value};

    #[tokio::test]
    async fn provider_relay_is_attempt_local_and_sends_only_permit_metadata() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin = format!("http://{}", listener.local_addr().unwrap());
        let (tx, mut rx) = tokio::sync::mpsc::channel(1);
        let app = Router::new().route(
            "/api/v1/transfer/provider-permit",
            post(move |Json(request): Json<Value>| async move {
                tx.send(request).await.unwrap();
                axum::http::StatusCode::NO_CONTENT
            }),
        );
        let server = tokio::spawn(async move { axum::serve(listener, app).await });
        let client = TransferClient::new(&TransferConfig {
            server_url: Some(origin),
            ..Default::default()
        })
        .unwrap();
        let mut spec: AttemptSpec = serde_json::from_value(json!({
            "engine":"builtin", "attempt":{"job_id":"job_example","attempt_id":"att_example","fencing_epoch":7},
            "job_spec":{"job_kind":"GENERATE","task":"other","inputs":{"provider":{"shared_admission":true}}},
            "runtimes":[], "roles":[]
        })).unwrap();
        let mut tasks = JoinSet::new();
        let token = super::super::runner::new_nonce().unwrap();
        start(&mut spec, client.clone(), token.clone(), &mut tasks)
            .await
            .unwrap();
        assert!(tasks.is_empty());
        for kind in ["TRAIN", "REWARD_PREVIEW"] {
            let mut managed = spec.clone();
            let pin = json!({"policy":{"spec":{"components":[{"use":"judge/ai_judge@1"}]}},"judge_provider":{"shared_admission":true}});
            managed.job_spec = if kind == "TRAIN" {
                json!({"job_kind":kind,"reward":pin})
            } else {
                json!({"job_kind":kind,"task":"reward_preview","inputs":{"other":pin}})
            };
            start(&mut managed, client.clone(), token.clone(), &mut tasks)
                .await
                .unwrap();
            assert!(managed.job_spec["managed_relay_port"].as_u64().unwrap() > 0);
            tasks.shutdown().await;
        }
        spec.job_spec["task"] = json!("judge_label");
        start(&mut spec, client, token.clone(), &mut tasks)
            .await
            .unwrap();
        let port = u16::try_from(
            spec.job_spec["inputs"]["provider"]["relay_port"]
                .as_u64()
                .unwrap(),
        )
        .unwrap();
        let challenge = [1; 32];
        for (authorized, op) in [(false, 0), (true, 0), (true, 1), (true, 2)] {
            let mut socket = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
            socket.write_all(&challenge).await.unwrap();
            let token = if authorized { token.as_str() } else { "" };
            socket
                .write_all(&proof(b"worker", &challenge, token))
                .await
                .unwrap();
            let mut reply = [0_u8; 32];
            let read = socket.read_exact(&mut reply).await;
            if !authorized {
                assert!(read.is_err());
                assert!(rx.try_recv().is_err());
                continue;
            }
            read.unwrap();
            assert!(reply == proof(b"agent", &challenge, token));
            socket.write_u8(op).await.unwrap();
            socket.write_all(&[b'a'; 32]).await.unwrap();
            socket
                .write_all(super::super::runner::new_nonce().unwrap().as_bytes())
                .await
                .unwrap();
            let mut expected =
                json!({"attempt":"att_example","epoch":7,"call":"a".repeat(32),"release":op != 0});
            if op == 2 {
                socket.write_u64(1234).await.unwrap();
                socket.write_u64(17).await.unwrap();
                expected["usage"] = json!([1234, 17]);
            }
            assert_eq!(socket.read_u16().await.unwrap(), 204);
            assert_eq!(rx.recv().await.unwrap(), expected);
        }
        tasks.shutdown().await;
        assert!(TcpStream::connect(("127.0.0.1", port)).await.is_err());
        server.abort();
    }
}
