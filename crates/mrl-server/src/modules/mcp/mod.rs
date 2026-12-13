//! Stateless MCP Streamable HTTP. Personal tokens inherit their project and user.
use crate::app::AppState;
use crate::modules::{
    jobs::scope,
    tools_api::{self, ExperimentCall, CATALOG},
    weightlab::{Call, Lab, Result},
};
use crate::seams::{PrincipalKind, RequestContext};
use axum::{
    extract::{Path, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    Extension, Json,
};
use serde_json::{json, Value};
use uuid::Uuid;

#[utoipa::path(post,path="/projects/{prj}/mcp/{session}",operation_id="weight_lab_mcp",tag="weightlab",
 params(("prj"=String,Path),("session"=String,Path)),request_body=Object,responses((status=200,body=Object),(status=202,description="Notification received.")))]
pub(crate) async fn rpc(
    State(state): State<AppState>,
    Extension(lab): Extension<Lab>,
    ctx: RequestContext,
    Path((prj, session)): Path<(String, String)>,
    Json(raw): Json<Value>,
) -> Result<Response> {
    let c = Call::new(state, lab, ctx, prj, "runs.read").await?;
    if c.ctx.principal.kind != PrincipalKind::Service {
        return Ok(StatusCode::UNAUTHORIZED.into_response());
    }
    let id = &raw["id"];
    let error = |code: i32, message: &str| {
        Json(json!({"jsonrpc":"2.0","id":id,"error":{"code":code,"message":message}}))
            .into_response()
    };
    if raw["jsonrpc"] != "2.0" || !raw["method"].is_string() {
        return Ok(error(-32600, "Invalid JSON-RPC request."));
    }
    if raw.get("id").is_none() {
        return Ok(StatusCode::ACCEPTED.into_response());
    }
    if !(id.is_string() || id.is_i64() || id.is_u64()) {
        return Ok(error(-32600, "Use a string or number for the request id."));
    }
    let params = &raw["params"];
    let result = match raw["method"].as_str() {
        Some("initialize") => {
            json!({"protocolVersion":"2025-06-18","capabilities":{"tools":{}},"serverInfo":{"name":"masterrl","version":env!("CARGO_PKG_VERSION")}})
        }
        Some("ping") => json!({}),
        Some("tools/list") => {
            let tools:Vec<_>=CATALOG["tools"].as_array().into_iter().flatten().map(|t|json!({
               "name":t["name"],"description":t["description"],"inputSchema":t["input_schema"],"outputSchema":t["output_schema"],
               "annotations":{"readOnlyHint":t["risk"]=="read_only"},"_meta":{"masterrl/risk":t["risk"]}
            })).collect();
            json!({"tools":tools})
        }
        Some("tools/call") => {
            use sha2::{Digest, Sha256};
            let _: Uuid = scope::parse_id(&session, "session")?;
            let Some(name) = params["name"].as_str() else {
                return Ok(error(-32602, "Choose a tool."));
            };
            let stable = params["_meta"].get("masterrl/requestId").unwrap_or(id);
            let digest = Sha256::digest(json!([c.actor(), session, stable]).to_string());
            let mut bytes = [0; 16];
            bytes.copy_from_slice(&digest[..16]);
            let body = ExperimentCall {
                session,
                id: Uuid::from_bytes(bytes).to_string(),
                name: name.into(),
                arguments: params
                    .get("arguments")
                    .cloned()
                    .unwrap_or_else(|| json!({})),
            };
            match tools_api::dispatch(&c, body).await {
                Ok(v) => {
                    json!({"content":[{"type":"text","text":v.to_string()}],"structuredContent":v,"isError":false})
                }
                Err(e) => {
                    json!({"content":[{"type":"text","text":format!("{}: The tool request was refused. Check the arguments, access and session limits.",e.code())}],"isError":true})
                }
            }
        }
        _ => return Ok(error(-32601, "Unknown method.")),
    };
    Ok(Json(json!({"jsonrpc":"2.0","id":id,"result":result})).into_response())
}
