//! `GET /machines/{node}/live`: a machine's readings as server-sent events, for the live GPU
//! and memory charts. One `sample` event each time new readings arrive (the agent sends them
//! with its heartbeats), checked every [`EVERY`]; the first one right away. The stream ends
//! once the machine is removed (DECOMMISSIONED), after its last sample.

use super::{authorize_node, node_id, Machines};
use crate::app::AppState;
use crate::modules::jobs::JobsError;
use crate::seams::RequestContext;
use axum::extract::{Path, State};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::Extension;
use futures_util::Stream;
use serde::Serialize;
use serde_json::Value;
use std::convert::Infallible;
use std::sync::Arc;
use std::time::Duration;
use time::OffsetDateTime;
use uuid::Uuid;

/// How often the stream looks for new readings.
pub const EVERY: Duration = Duration::from_secs(2);

/// One GPU's readings.
#[derive(Debug, Clone, PartialEq, Serialize, utoipa::ToSchema)]
pub struct MachineLiveGpu {
    /// Index on the machine.
    pub index: i32,
    /// Model.
    pub model: String,
    /// Busy (%).
    pub utilization_percent: Option<i32>,
    /// Memory in use.
    pub memory_used_bytes: Option<i64>,
    /// Memory in all.
    pub memory_total_bytes: i64,
    /// Temperature (°C).
    pub temperature_c: Option<i32>,
    /// Slowed down to cool off.
    pub thermal_throttling: Option<bool>,
}

/// A `sample` event.
#[derive(Debug, Clone, PartialEq, Serialize, utoipa::ToSchema)]
pub struct MachineLiveSample {
    /// When the readings were taken.
    #[serde(with = "time::serde::rfc3339::option")]
    #[schema(value_type = Option<String>, format = DateTime)]
    pub at: Option<OffsetDateTime>,
    /// `ONLINE`, `DEGRADED`, `OFFLINE`, ….
    pub status: String,
    /// Attempts running there.
    pub running_attempts: i32,
    /// Memory in use (on Apple silicon, the unified memory the GPU shares).
    pub ram_used_bytes: Option<i64>,
    /// Memory in all.
    pub ram_total_bytes: Option<i64>,
    /// True on Apple silicon: the GPU uses this same memory.
    pub unified_memory: bool,
    /// The system's memory pressure, when it reports one.
    pub memory_pressure: Option<String>,
    /// Its GPUs.
    pub gpus: Vec<MachineLiveGpu>,
}

type NodeRow = (
    String,
    i32,
    Option<Value>,
    Option<OffsetDateTime>,
    Option<Value>,
);
type GpuRow = (
    i32,
    String,
    i64,
    Option<i32>,
    Option<i64>,
    Option<i32>,
    Option<bool>,
    Option<OffsetDateTime>,
);

/// The latest readings and a key that changes when any of them do.
pub async fn sample(
    db: &crate::db::Db,
    node: Uuid,
) -> Result<Option<(MachineLiveSample, String)>, sqlx::Error> {
    let row: Option<NodeRow> = sqlx::query_as(
        "SELECT status, running_attempts, telemetry, telemetry_at, inventory
           FROM compute_nodes WHERE id = $1",
    )
    .bind(node)
    .fetch_optional(db.pool())
    .await?;
    let Some((status, running, telemetry, at, inventory)) = row else {
        return Ok(None);
    };
    let gpus: Vec<GpuRow> = sqlx::query_as(
        "SELECT g.index_on_node, g.model, g.vram_total_bytes, t.util_pct, t.mem_used_bytes,
                t.temp_c, t.thermal_throttling, t.observed_at
           FROM gpu_devices g LEFT JOIN node_telemetry_latest t ON t.gpu_device_id = g.id
          WHERE g.node_id = $1 AND g.present ORDER BY g.index_on_node",
    )
    .bind(node)
    .fetch_all(db.pool())
    .await?;
    let t = telemetry.unwrap_or(Value::Null);
    let inv = inventory.unwrap_or(Value::Null);
    let unified = inv["apple_silicon"].as_bool() == Some(true);
    let total = if unified {
        inv["unified_memory_bytes"].as_i64().filter(|n| *n > 0)
    } else {
        None
    }
    .or_else(|| inv["ram_bytes"].as_i64());
    let key = format!(
        "{status}|{running}|{at:?}|{}",
        gpus.iter()
            .map(|g| format!("{:?}", g.7))
            .collect::<Vec<_>>()
            .join(",")
    );
    Ok(Some((
        MachineLiveSample {
            at,
            status,
            running_attempts: running,
            ram_used_bytes: t["ram_used_bytes"].as_i64(),
            ram_total_bytes: total,
            unified_memory: unified,
            memory_pressure: t["memory_pressure"]
                .as_str()
                .filter(|s| !s.is_empty())
                .map(str::to_owned),
            gpus: gpus
                .into_iter()
                .map(|g| MachineLiveGpu {
                    index: g.0,
                    model: g.1,
                    memory_total_bytes: g.2,
                    utilization_percent: g.3,
                    memory_used_bytes: g.4,
                    temperature_c: g.5,
                    thermal_throttling: g.6,
                })
                .collect(),
        },
        key,
    )))
}

fn events(m: Arc<Machines>, node: Uuid) -> impl Stream<Item = Result<Event, Infallible>> {
    futures_util::stream::unfold(
        (m, None::<String>, true),
        move |(m, last, first)| async move {
            if last
                .as_deref()
                .is_some_and(|k| k.starts_with("DECOMMISSIONED|"))
            {
                return None;
            }
            let mut first = first;
            loop {
                if !first {
                    tokio::time::sleep(EVERY).await;
                }
                first = false;
                match sample(&m.db, node).await {
                    Ok(Some((s, key))) if last.as_deref() != Some(&key) => {
                        let event = Event::default()
                            .event("sample")
                            .json_data(&s)
                            .unwrap_or_else(|_| Event::default().comment("unreadable sample"));
                        return Some((Ok(event), (m, Some(key), false)));
                    }
                    Ok(None) => return None,
                    Ok(Some(_)) => {}
                    Err(e) => tracing::warn!(error = %e, "machine readings not read"),
                }
            }
        },
    )
}

#[utoipa::path(get, path = "/machines/{node}/live", tag = "machines", operation_id = "machines_live",
    params(("node" = String, Path, description = "`node_…`")),
    responses((status = 200, description = "`sample` events (MachineLiveSample) as new readings arrive", content_type = "text/event-stream", body = MachineLiveSample),
        (status = 404, description = "No such machine", body = crate::error::Problem)))]
/// A machine's GPU and memory readings, live (server-sent events).
pub async fn live(
    State(state): State<AppState>,
    Extension(m): Extension<Arc<Machines>>,
    ctx: RequestContext,
    Path(node): Path<String>,
) -> Result<Sse<impl Stream<Item = Result<Event, Infallible>>>, JobsError> {
    let node = node_id(&node)?;
    use crate::modules::team::access::Membership;
    let db = m.db.clone();
    let org = crate::modules::nodes::store::node_org(&db, node)
        .await
        .map_err(super::unavailable)?
        .ok_or_else(|| JobsError::not_found("machine"))?;
    let (authorized, member) = Membership::authorize(&db, &ctx, org, async {
        authorize_node(&state, &db, &ctx, "compute.read", node)
            .await
            .map_err(JobsError::from)
    })
    .await?;
    if authorized != org {
        return Err(JobsError::not_found("machine"));
    }
    Ok(Sse::new(Membership::guard(
        db,
        member.into_iter().collect(),
        events(m, node),
    ))
    .keep_alive(KeepAlive::new().interval(Duration::from_secs(15))))
}
