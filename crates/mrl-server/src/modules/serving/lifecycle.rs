//! The session, reservation, command and audit commit together. If the link
//! dies, the agent self-fences and the core waits for confirmation.
use super::*;
use crate::modules::{
    compute::{ComputeProvider, LocalAgentPool},
    nodes::lanes::{LaneItem, LaneKind, LaneSink, SinkError},
    scheduler::reservations::{self, NewReservation},
};
use crate::seams::{Principal, PrincipalKind, RequestMeta};
use mrl_agent::{
    attempts::spec::RoleSpec,
    serving::{runtime, Frame},
};
use mrl_domain::{
    ids::DeploymentId,
    resources::{Platform, ReservationOwner, WorkloadRole},
    state::ReservationEvent,
};
use mrl_proto::agent::v1::{agent_message::Body, DeploymentPhase as Phase, StopDeployment};
use serde_json::json;
use time::OffsetDateTime;

fn system(s: &Session) -> RequestContext {
    RequestContext::new(
        Principal {
            id: "system:playground".into(),
            kind: PrincipalKind::Service,
            org: scope::org_text(s.org_id),
        },
        &RequestMeta {
            trace_id: s.id.simple().to_string(),
            request_id: Uuid::now_v7().to_string(),
        },
    )
}

async fn existing_start(
    db: impl sqlx::PgExecutor<'_>,
    access: &Access,
    body: &playground::PlaygroundStart,
    id: Uuid,
    node: Uuid,
    idle: i32,
) -> Result<bool> {
    let Some(s) = sqlx::query_as::<_, Session>("SELECT * FROM playground_sessions WHERE id=$1")
        .bind(id)
        .fetch_optional(db)
        .await?
    else {
        return Ok(false);
    };
    if s.scope() != access.scope {
        return Err(JobsError::not_found("session"));
    }
    s.owner(access)?;
    if s.node_id != node
        || s.subject != body.subject
        || s.engine != body.engine
        || s.idle_minutes != idle
    {
        return Err(ApiError::new(
            ErrorCode::IdempotencyMismatch,
            "Choose a new session ID for different settings.",
        )
        .into());
    }
    Ok(true)
}

impl Core {
    pub async fn start(
        &self,
        state: &AppState,
        ctx: &RequestContext,
        access: Access,
        body: playground::PlaygroundStart,
        retry: Retry,
    ) -> Result<Uuid> {
        // A committed start is independent of later checkpoint retention and machine state.
        if let Some(existing) = retry.receipt(self.db.pool(), &access).await? {
            return Ok(existing);
        }
        let scope @ (org, project) = access.scope;
        let id = body
            .id
            .parse::<Uuid>()
            .map_err(|_| invalid("Use a fresh session ID."))?;
        let node = crate::modules::machines::node_id(&body.node_id)?;
        let idle = body.idle_minutes.unwrap_or(30);
        let reference = runtime(&body.engine)
            .ok_or_else(|| invalid("Choose MLX, Hugging Face or llama.cpp."))?;
        if !(1..=1440).contains(&idle) {
            return Err(invalid("Set an idle time from 1 to 1440 minutes."));
        }
        // Replays never wait for file preparation. Recheck after winning the UUID
        // because another core may have committed between the lookup and the claim.
        let mut exists = existing_start(self.db.pool(), &access, &body, id, node, idle).await?;
        let _session = if exists {
            if retry.0.is_none() {
                return Ok(id);
            }
            None
        } else {
            let guard =
                Preparing::begin(state, "playground:session".into(), id.to_string(), [0; 32])
                    .await?;
            exists = existing_start(self.db.pool(), &access, &body, id, node, idle).await?;
            Some(guard)
        };
        let _key = retry.prepare(state, &access).await?;
        if let Some(existing) = retry.receipt(self.db.pool(), &access).await? {
            return Ok(existing);
        }
        if exists {
            let mut tx = self.db.begin().await?;
            retry.claim(&mut tx, &access, id).await?;
            tx.commit().await?;
            return Ok(id);
        }
        let provider = LocalAgentPool::new(self.db.clone());
        let pool: Uuid = sqlx::query_scalar(
            "SELECT p.id FROM compute_nodes n JOIN compute_pools p ON n.pool_id=p.id
            WHERE n.id=$1 AND (p.org_id=$2 OR p.org_id IS NULL) AND p.provider_kind='agent'",
        )
        .bind(node)
        .bind(org)
        .fetch_optional(self.db.pool())
        .await?
        .ok_or_else(|| JobsError::not_found("machine"))?;
        let source = if body.engine == "llama_cpp" {
            self.gguf_source(state, ctx, scope, &body.subject).await?
        } else {
            self.source(state, ctx, scope, &body.subject).await?
        };
        let bytes = source
            .inputs
            .iter()
            .try_fold(0u64, |sum, f| sum.checked_add(f.size))
            .ok_or_else(|| invalid("Model files are too large."))?;
        if body.engine == "hf-generate" && bytes > 2 << 30 {
            return Err(invalid("CPU serving supports small models up to 2 GiB."));
        }
        let capacity = provider
            .capacity(pool)
            .await
            .map_err(unavailable)?
            .into_iter()
            .find(|n| n.node_id == node);
        if body.engine == "llama_cpp"
            && capacity
                .as_ref()
                .is_some_and(|n| n.platform == Some(Platform::Windows))
        {
            return Err(invalid("Choose Apple silicon or Linux x64 for llama.cpp."));
        }
        // PostgreSQL now() dates both the command and lease from transaction start.
        let mut tx = self.db.begin().await?;
        if let Some(existing) = retry.claim(&mut tx, &access, id).await? {
            return Ok(existing);
        }
        source.recheck(&mut tx, scope).await?;
        let mut gpus = vec![];
        let mut indices = vec![];
        if body.engine == "mlx" {
            let gpu = capacity
                .as_ref()
                .filter(|n| n.platform == Some(Platform::AppleSilicon))
                .and_then(|n| n.gpus.iter().find(|g| g.free && g.vendor == "apple"))
                .ok_or_else(|| {
                    JobsError::illegal("Choose an Apple silicon Mac with its GPU free.")
                })?;
            gpus.push(gpu.id);
            indices.push(gpu.index);
        }
        let role = WorkloadRole::Service.to_string();
        let new = NewReservation {
            id: Uuid::now_v7(),
            org_id: org,
            owner: ReservationOwner::Deployment(DeploymentId::from_uuid(id)),
            pool_id: pool,
            node_id: node,
            gpus,
            roles: json!({&role:indices}),
            cpu_millis: 1000,
            mem_bytes: bytes.saturating_mul(2).saturating_add(1 << 30),
            epoch: 0,
            lease: Duration::from_secs(90),
        };
        let held = provider
            .place(&mut tx, &new)
            .await
            .map_err(unavailable)?
            .ok_or_else(|| {
                JobsError::illegal(
                    "The machine is busy or offline. Free some memory or choose another machine.",
                )
            })?;
        reservations::settle(
            &mut tx,
            &held,
            ReservationEvent::Activate,
            "start model service",
        )
        .await
        .map_err(unavailable)?;
        let (headroom, battery) = sqlx::query_as::<_, (f64, i32)>(
            "SELECT memory_headroom,battery_pause_percent FROM guardian_settings WHERE node_id=$1",
        )
        .bind(node)
        .fetch_optional(&mut *tx)
        .await?
        .unwrap_or((0.08, 15));
        let op = Operation::Start {
            engine: body.engine.clone(),
            role: RoleSpec {
                role_id: role.clone(),
                kind: role,
                primary: true,
                count: 1,
                gpus: indices,
                runtime_ref: reference,
            },
            inputs: source.inputs,
            limits: mrl_agent::exec::Limits {
                cpu_millis: Some(new.cpu_millis),
                memory_bytes: Some(new.mem_bytes),
                pids: None,
            },
            until: held.lease_expires_at.unix_timestamp(),
            headroom,
            battery: battery as u32,
        };
        let launch = self.send(&mut tx, id, node, &body.subject, op).await?;
        sqlx::query(
        "INSERT INTO
             playground_sessions(id,org_id,project_id,owner_id,subject,engine,node_id,reservation_id,launch_id,idle_minutes,state,lease_until,training_template)
             VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,'STARTING',$11,$12)",
        )
            .bind(id).bind(org).bind(project).bind(&access.who).bind(body.subject).bind(body.engine).bind(node).bind(held.id).bind(launch).bind(idle)
            .bind(held.lease_expires_at).bind(source.training_template).execute(&mut *tx).await?;
        scope::audit(
            &mut tx,
            state,
            ctx,
            scope,
            "playground.start",
            id.to_string(),
        )
        .await?;
        tx.commit().await?;
        Ok(id)
    }

    pub async fn stop(
        &self,
        tx: &mut Tx,
        state: &AppState,
        ctx: &RequestContext,
        s: &Session,
    ) -> Result<()> {
        if !matches!(s.state.as_str(), "STARTING" | "READY") {
            return Ok(());
        }
        self.request_stop(tx, s).await?;
        let held = reservations::lock(tx, s.reservation_id)
            .await
            .map_err(unavailable)?
            .ok_or_else(|| unavailable(()))?;
        if s.lease_until <= OffsetDateTime::now_utc() {
            reservations::quarantine(tx, &held, "waiting for the agent to confirm shutdown")
                .await
                .map_err(unavailable)?;
        } else {
            reservations::start_release(tx, &held, "stop model service")
                .await
                .map_err(unavailable)?;
        }
        sqlx::query("UPDATE playground_sessions SET state='STOPPING' WHERE id=$1")
            .bind(s.id)
            .execute(&mut **tx)
            .await?;
        scope::audit(
            tx,
            state,
            ctx,
            s.scope(),
            "playground.stop",
            s.id.to_string(),
        )
        .await
    }

    async fn request_stop(&self, tx: &mut Tx, s: &Session) -> Result<()> {
        let op = Kind::StopDeployment(StopDeployment {
            deployment_id: s.id.simple().to_string(),
            grace_s: 0,
        });
        let stop = self
            .commands
            .send_in(tx, NodeId::from_uuid(s.node_id), NewCommand::new(op))
            .await
            .map_err(unavailable)?;
        sqlx::query("UPDATE playground_sessions SET stop_id=$2 WHERE id=$1")
            .bind(s.id)
            .bind(stop.id)
            .execute(&mut **tx)
            .await?;
        Ok(())
    }

    pub(super) async fn tick(&self, state: &AppState) -> Result<()> {
        // A waiter may time out while the agent still owes us a result.
        sqlx::query(
            "DELETE FROM playground_requests r WHERE r.expires_at<=now()
                     AND NOT EXISTS (SELECT 1 FROM playground_generations g WHERE g.id=r.result_id
                                     AND g.completion_tokens IS NULL AND NOT g.rejected)",
        )
        .execute(self.db.pool())
        .await?;
        retire_failed(self.db.pool(), None, None).await?;
        sqlx::query(
            "DELETE FROM playground_generations g WHERE g.expires_at<now()
             AND (g.completion_tokens IS NOT NULL OR g.rejected)
             AND NOT EXISTS (SELECT 1 FROM playground_requests r WHERE r.result_id=g.id)",
        )
        .execute(self.db.pool())
        .await?;
        sqlx::query(
            "UPDATE agent_commands SET payload=''::bytea WHERE kind='LaunchDeployment' AND state
             IN ('COMPLETED','FAILED','EXPIRED') AND octet_length(payload)>0",
        )
        .execute(self.db.pool())
        .await?;
        let ids = sqlx::query_scalar::<_, Uuid>(
            "SELECT id FROM playground_sessions WHERE state IN ('STARTING','READY','STOPPING')",
        )
        .fetch_all(self.db.pool())
        .await?;
        for id in ids {
            if let Err(err) = self.advance(state, id).await {
                tracing::warn!("serve {id}: {err}");
            }
        }
        Ok(())
    }

    async fn advance(&self, state: &AppState, id: Uuid) -> Result<()> {
        let mut tx = self.db.begin().await?;
        let Some(s) = sqlx::query_as::<_, Session>(
            "SELECT * FROM playground_sessions WHERE id=$1 AND state IN
             ('STARTING','READY','STOPPING') FOR UPDATE SKIP LOCKED",
        )
        .bind(id)
        .fetch_optional(&mut *tx)
        .await?
        else {
            return Ok(());
        };
        let now = OffsetDateTime::now_utc();
        let (dead, idle, lost, retry_stop): (bool, bool, bool, bool) = sqlx::query_as(
            "SELECT
             (EXISTS(SELECT 1 FROM agent_commands WHERE id=s.launch_id AND state IN
             ('FAILED','EXPIRED')) OR
             (state='STARTING' AND created_at < now()-interval '10 minutes') OR
             (state='READY' AND health_at < now()-interval '170 seconds') OR
             EXISTS(SELECT 1 FROM compute_nodes n WHERE n.id=s.node_id AND n.status IN
             ('DRAINING','DECOMMISSIONED'))),
             state='READY' AND used_at < now()-make_interval(mins=>idle_minutes) AND NOT EXISTS(
             SELECT 1 FROM playground_generations g WHERE g.session_id=s.id AND
             g.completion_tokens IS NULL AND NOT rejected),
             EXISTS(SELECT 1 FROM compute_nodes n WHERE n.id=s.node_id AND n.status='DECOMMISSIONED'),
             NOT EXISTS(SELECT 1 FROM agent_commands c WHERE c.id=s.stop_id
                        AND (c.state IN ('PENDING','SENT') OR c.updated_at>now()-interval '30 seconds'))
             FROM playground_sessions s WHERE id=$1",
        )
        .bind(id)
        .fetch_one(&mut *tx)
        .await?;
        // Only permanent removal or a terminal worker report releases the reservation.
        // An offline machine can still be running the last grant.
        if lost {
            finish(&mut tx, state, &s, s.state == "STOPPING").await?;
        } else if s.state == "STOPPING" {
            if retry_stop {
                self.request_stop(&mut tx, &s).await?;
            }
        } else if dead || idle || s.lease_until <= now {
            self.stop(&mut tx, state, &system(&s), &s).await?;
        } else if s.lease_until < now + time::Duration::seconds(60) {
            let expiry = now + time::Duration::seconds(90);
            self.send(
                &mut tx,
                id,
                s.node_id,
                &s.subject,
                Operation::Renew {
                    until: expiry.unix_timestamp(),
                },
            )
            .await?;
            sqlx::query("UPDATE playground_sessions SET lease_until=$2 WHERE id=$1")
                .bind(id)
                .bind(expiry)
                .execute(&mut *tx)
                .await?;
            sqlx::query(
                "UPDATE resource_reservations SET
                     lease_expires_at=GREATEST(lease_expires_at,$2) WHERE id=$1 AND
                     state='ACTIVE' AND deployment_revision_id=$3",
            )
            .bind(s.reservation_id)
            .bind(expiry)
            .bind(id)
            .execute(&mut *tx)
            .await?;
        }
        tx.commit().await?;
        Ok(())
    }
}

// The busy slot and its receipt must disappear together, even if the caller disconnected.
// A completed answer or a definitive input rejection still belongs to its original key.
pub(super) async fn retire_failed(
    db: impl sqlx::PgExecutor<'_>,
    session: Option<Uuid>,
    idle_through: Option<i64>,
) -> Result<()> {
    // EXPIRED covers both unsent and sent-but-unacknowledged commands. Only an
    // ordered idle report past a sent command proves that its answer isn't in flight.
    sqlx::query(
        "WITH retired AS (
             DELETE FROM playground_generations g
             WHERE ($1::uuid IS NULL OR g.session_id=$1)
               AND g.completion_tokens IS NULL AND NOT g.rejected
               AND (EXISTS (
                   SELECT 1 FROM agent_commands c WHERE c.id=g.command_id AND (
                       (c.state='FAILED' AND c.result #>> '{failure,sub_code}' IS DISTINCT FROM 'interrupted')
                       OR (c.state IN ('EXPIRED','SUPERSEDED') AND (c.sent_at IS NULL OR c.seq<=$2))))
                   OR EXISTS (SELECT 1 FROM playground_sessions s WHERE s.id=g.session_id
                              AND s.state IN ('FAILED','STOPPED')))
             RETURNING g.id
         )
         DELETE FROM playground_requests r USING retired WHERE r.result_id=retired.id",
    )
    .bind(session)
    .bind(idle_through)
    .execute(db)
    .await?;
    Ok(())
}

fn delta(frame: &Frame) -> std::result::Result<&str, ()> {
    if frame.error.is_some() || frame.text.contains('\0') || frame.text.len() > 65536 {
        Err(())
    } else {
        Ok(&frame.text)
    }
}

async fn finish(tx: &mut Tx, state: &AppState, s: &Session, stopped: bool) -> Result<()> {
    let held = reservations::lock(tx, s.reservation_id)
        .await
        .map_err(unavailable)?
        .ok_or_else(|| unavailable(()))?;
    reservations::release(tx, &held, "model service ended")
        .await
        .map_err(unavailable)?;
    sqlx::query("DELETE FROM playground_keys WHERE session_id=$1")
        .bind(s.id)
        .execute(&mut **tx)
        .await?;
    sqlx::query("UPDATE playground_sessions SET state=$2 WHERE id=$1")
        .bind(s.id)
        .bind(if stopped { "STOPPED" } else { "FAILED" })
        .execute(&mut **tx)
        .await?;
    scope::audit(
        tx,
        state,
        &system(s),
        s.scope(),
        if stopped {
            "playground.stopped"
        } else {
            "playground.failed"
        },
        s.id.to_string(),
    )
    .await
}

pub(super) struct Reports(pub Core, pub AppState);

#[async_trait::async_trait]
impl LaneSink for Reports {
    fn name(&self) -> &'static str {
        "playground"
    }
    fn lanes(&self) -> &'static [LaneKind] {
        &[LaneKind::Control]
    }
    fn control_kinds(&self) -> &'static [&'static str] {
        &["deployment_status"]
    }
    async fn deliver(&self, item: LaneItem) -> std::result::Result<(), SinkError> {
        self.record(item).await.map_err(|e| SinkError {
            sink: self.name(),
            detail: e.to_string(),
        })
    }
}
impl Reports {
    async fn record(&self, item: LaneItem) -> Result<()> {
        let Some(Body::DeploymentStatus(status)) = item.message.body else {
            return Ok(());
        };
        let (Ok(id), Ok(seq)) = (
            status.deployment_id.parse::<Uuid>(),
            i64::try_from(item.seq),
        ) else {
            return Ok(());
        };
        let mut tx = self.0.db.begin().await?;
        let Some(s) = sqlx::query_as::<_, Session>(
            "SELECT * FROM playground_sessions WHERE id=$1 AND node_id=$2 AND state IN
             ('STARTING','READY','STOPPING') FOR UPDATE",
        )
        .bind(id)
        .bind(item.node_id)
        .fetch_optional(&mut *tx)
        .await?
        else {
            return Ok(());
        };
        if seq <= s.last_seq {
            return Ok(());
        }
        match status.phase() {
            Phase::Stopped | Phase::Failed => {
                finish(
                    &mut tx,
                    &self.1,
                    &s,
                    status.phase() == Phase::Stopped && s.state == "STOPPING",
                )
                .await?
            }
            // Output spooled before a disconnect precedes the terminal report,
            // even if the core has since requested a stop.
            Phase::Serving => {
                let frame =
                    serde_json::from_str::<Frame>(&status.endpoint).unwrap_or_else(|_| Frame {
                        error: Some("Invalid output".into()),
                        ..Default::default()
                    });
                if matches!(s.state.as_str(), "READY" | "STOPPING")
                    && (frame.id.is_some()
                        || frame.error.is_some()
                        || !frame.text.is_empty()
                        || frame.completion_tokens.is_some())
                {
                    let req = frame.id.as_deref().and_then(|v| v.parse::<Uuid>().ok());
                    let text = delta(&frame);
                    let rejected = text.is_err() || req.is_none();
                    let done = frame.completion_tokens.is_some() || rejected;
                    // Never feed NUL to PostgreSQL. A rejected answer is terminal: a
                    // later completion must not turn a partial answer into success.
                    sqlx::query(
                        "UPDATE playground_generations SET
                         content=CASE WHEN octet_length(content||$3::text)<=262144 THEN content||$3 ELSE content END,
                         prompt_tokens=$4,completion_tokens=$5,
                         rejected=$6 OR octet_length(content||$3::text)>262144
                         WHERE ($1::uuid IS NULL OR id=$1) AND session_id=$2 AND NOT rejected AND completion_tokens IS NULL",
                    )
                    .bind(req)
                    .bind(id)
                    .bind(text.unwrap_or_default())
                    .bind(frame.prompt_tokens.map(|v| v.min(8192) as i32))
                    .bind(frame.completion_tokens.map(|v| v.min(1024) as i32))
                    .bind(rejected)
                    .execute(&mut *tx)
                    .await?;
                    if done {
                        sqlx::query("UPDATE playground_sessions SET used_at=now() WHERE id=$1")
                            .bind(id)
                            .execute(&mut *tx)
                            .await?;
                    }
                } else if let Some(through) = frame.idle_through.filter(|_| s.state != "STARTING") {
                    retire_failed(&mut *tx, Some(id), i64::try_from(through).ok()).await?;
                } else if s.state == "STARTING"
                    && frame.error.is_none()
                    && frame.id.is_none()
                    && s.lease_until > OffsetDateTime::now_utc()
                {
                    let warn =
                        s.training_template.is_some() && frame.template != s.training_template;
                    sqlx::query(
                        "UPDATE playground_sessions SET state='READY',warning=$2,used_at=now()
                         WHERE id=$1",
                    )
                    .bind(id)
                    .bind(warn)
                    .execute(&mut *tx)
                    .await?;
                    scope::audit(
                        &mut tx,
                        &self.1,
                        &system(&s),
                        s.scope(),
                        "playground.ready",
                        id.to_string(),
                    )
                    .await?;
                }
                sqlx::query(
                    "UPDATE playground_sessions SET last_seq=$2,health_at=now() WHERE id=$1",
                )
                .bind(id)
                .bind(seq)
                .execute(&mut *tx)
                .await?;
            }
            _ => return Ok(()),
        }
        tx.commit().await?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_deltas_fail_the_entire_answer() {
        for text in ["\0".to_owned(), "a".repeat(65537)] {
            let f = Frame {
                text,
                ..Default::default()
            };
            assert!(delta(&f).is_err());
        }
    }
}
