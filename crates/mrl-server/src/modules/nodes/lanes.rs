//! The four logical lanes of D-04-05 and where their messages go.
//!
//! An agent opens one gRPC stream per protobuf lane (CONTROL, TELEMETRY, BULK). Each message
//! also belongs to one logical lane, which decides its loss rule:
//!
//! | Lane | Messages | On overflow | Acked |
//! |---|---|---|---|
//! | CONTROL | hello, heartbeat, inventory, command results, attempt/deployment status, reconcile, probe results, guard events, other worker messages | never dropped: the stream waits | after it is handled and recorded |
//! | METRICS | worker metrics, samples, rollout and reward stats | decimated: every other queued item dropped; kept items after a gap count it (`dropped_before`) | on receipt |
//! | LOGS | worker log chunks | new chunks dropped; the first chunk after the gap counts them (truncation marker) | on receipt |
//! | TELEMETRY | node telemetry | latest wins, never queued | on receipt |
//!
//! Later parts consume lanes through a [`LaneSink`] registered on a [`LaneRouter`]. CONTROL is
//! shared by message kind: each sink names the kinds it takes ([`LaneSink::control_kinds`],
//! names from [`control_kind`], like `attempt_status` or `worker.checkpoint_staged`); a sink
//! naming none takes every kind no other sink names. The node's
//! kept CONTROL messages still go out one at a time, in order, each to its own sink. With no
//! sink, CONTROL messages are journaled to `node_events` (`control_unrouted`, warning metric)
//! and METRICS/LOGS are acked and discarded (counter). TELEMETRY always updates
//! `node_telemetry_latest` here, and also reaches a sink that takes it.

use mrl_proto::agent::v1::{agent_message::Body, AgentMessage};
use mrl_proto::worker::v1::worker_message::Body as WorkerBody;
use prometheus::{IntCounterVec, Opts};
use std::sync::{Arc, OnceLock, RwLock};
use uuid::Uuid;

/// A logical lane (D-04-05).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LaneKind {
    /// Never dropped.
    Control,
    /// Bounded, decimated on overflow.
    Metrics,
    /// Bounded, truncated with a marker on overflow.
    Logs,
    /// Latest wins, no spool.
    Telemetry,
}

impl LaneKind {
    /// Metric label, like `metrics`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Control => "control",
            Self::Metrics => "metrics",
            Self::Logs => "logs",
            Self::Telemetry => "telemetry",
        }
    }

    /// The logical lane of an agent message.
    pub fn of(msg: &AgentMessage) -> LaneKind {
        match &msg.body {
            Some(Body::Telemetry(_)) => Self::Telemetry,
            Some(Body::Worker(w)) => match w.message.as_ref().and_then(|m| m.body.as_ref()) {
                Some(WorkerBody::Log(_)) => Self::Logs,
                // RolloutBatch is CONTROL (kept for the rl sink); its summary metrics still
                // reach the METRICS sink after it ([`ControlFanout`]).
                Some(
                    WorkerBody::Metrics(_)
                    | WorkerBody::Samples(_)
                    | WorkerBody::RewardBatchStats(_),
                ) => Self::Metrics,
                _ => Self::Control,
            },
            _ => Self::Control,
        }
    }
}

/// Whether the relaying role may send this message. RL events come
/// only from the attempt's trainer role (the primary: `trainer`, or `trainer.0` with replicas);
/// the agent sets `role_id` from the worker's authenticated hello.
pub fn role_may_send(msg: &AgentMessage) -> bool {
    let Some(Body::Worker(w)) = &msg.body else {
        return true;
    };
    match w.message.as_ref().and_then(|m| m.body.as_ref()) {
        Some(
            WorkerBody::PolicyVersion(_)
            | WorkerBody::RolloutBatch(_)
            | WorkerBody::RewardBatchStats(_),
        ) => {
            matches!(w.role_id.as_str(), "trainer" | "trainer.0")
        }
        _ => true,
    }
}

/// One agent message handed to a sink.
#[derive(Debug, Clone)]
pub struct LaneItem {
    /// The node (uuid of its `node_…` id).
    pub node_id: Uuid,
    /// The node's session epoch when the message arrived.
    pub session_epoch: i64,
    /// The logical lane.
    pub lane: LaneKind,
    /// The protobuf stream it came on (CONTROL, TELEMETRY or BULK); `seq` counts per stream.
    pub stream: mrl_proto::agent::v1::Lane,
    /// `AgentMessage.seq`: unique per `(node, stream)` across reconnects and agent restarts.
    /// Delivery is at-least-once: dedupe on `(node_id, stream, seq)`.
    pub seq: u64,
    /// METRICS/LOGS: how many items of this lane were dropped right before this one (the gap).
    pub dropped_before: u64,
    /// The message.
    pub message: AgentMessage,
}

/// Why a sink could not take an item.
#[derive(Debug, thiserror::Error)]
#[error("{sink}: {detail}")]
pub struct SinkError {
    /// The sink's name.
    pub sink: &'static str,
    /// What went wrong.
    pub detail: String,
}

/// The result of an optional fence before a CONTROL message is acknowledged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Admission {
    /// This sink uses its existing delivery checks.
    Unchecked,
    /// The fence passed inside the inbox transaction.
    Fenced,
    /// Fenced rollout waiting for a verified policy from the same attempt and step.
    AwaitingPolicy {
        /// Trainer attempt that generated the batch.
        attempt: Uuid,
        /// Policy version used for every sample.
        version: i64,
        /// Trainer step at generation.
        step: i64,
    },
    /// The message must be journaled without delivery.
    Refused,
}

/// Outcome of dispatching an admitted CONTROL row.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Delivery {
    /// The sink consumed the message.
    Taken,
    /// The sink put the row back to wait for a prerequisite and released its lease.
    Deferred,
    /// The message failed its delivery checks and must not reach metrics.
    Rejected,
}

/// Where a later part takes the messages of some lanes.
///
/// CONTROL items are kept in the database (only from the node's current session) before the
/// agent gets its ack, then delivered with no lock held, so a sink may send commands to the
/// same node. A sink error keeps the item; it is retried in order (at-least-once). METRICS and
/// LOGS items come from a bounded queue; TELEMETRY items are the latest reading.
#[async_trait::async_trait]
pub trait LaneSink: Send + Sync {
    /// Short name for logs and metrics.
    fn name(&self) -> &'static str;
    /// The lanes this sink takes. For METRICS, LOGS and TELEMETRY the first registered sink for
    /// a lane wins; CONTROL goes by [`LaneSink::control_kinds`].
    fn lanes(&self) -> &'static [LaneKind];
    /// For CONTROL: the message kinds this sink takes, like `"attempt_status"` or
    /// `"worker.checkpoint_staged"` (see [`control_kind`]). The first sink naming a kind gets it.
    /// Empty (the default): every CONTROL kind that no registered sink names.
    fn control_kinds(&self) -> &'static [&'static str] {
        &[]
    }
    /// Fence the message before recording it. This runs before the node row is locked.
    async fn admit(
        &self,
        _: &mut crate::Tx,
        _: Uuid,
        _: &AgentMessage,
    ) -> Result<Admission, sqlx::Error> {
        Ok(Admission::Unchecked)
    }
    /// Deliver an item whose admission fence passed in the inbox transaction.
    async fn deliver_fenced(&self, item: LaneItem, _lease: Uuid) -> Result<Delivery, SinkError> {
        self.deliver(item).await.map(|()| Delivery::Taken)
    }
    /// Handles one item. Must be idempotent per `(node_id, stream, seq)`. Lossy delivery
    /// holds the node session fence. Keep lossy callbacks short and finish their writes before
    /// returning. A lossy callback cannot change session ownership for its own node.
    async fn deliver(&self, item: LaneItem) -> Result<(), SinkError>;
}

/// The registered sinks.
#[derive(Default)]
pub struct LaneRouter {
    sinks: RwLock<Vec<Arc<dyn LaneSink>>>,
}

impl LaneRouter {
    /// An empty router (tests, or a module built with its own router).
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// The process-wide router `NodesModule::from_config` uses. Later parts register their sink
    /// here when their module is built: `LaneRouter::global().register(Arc::new(MySink))`.
    pub fn global() -> Arc<Self> {
        // ponytail: one router per process; production runs one server per process.
        static GLOBAL: OnceLock<Arc<LaneRouter>> = OnceLock::new();
        GLOBAL.get_or_init(LaneRouter::new).clone()
    }

    /// Adds a sink.
    pub fn register(&self, sink: Arc<dyn LaneSink>) {
        if let Ok(mut s) = self.sinks.write() {
            s.push(sink);
        }
    }

    /// The sink for `lane`, if any. For CONTROL this hands each item to the sink that takes its
    /// kind ([`LaneRouter::control_sink`]).
    pub fn sink_for(&self, lane: LaneKind) -> Option<Arc<dyn LaneSink>> {
        if lane == LaneKind::Control {
            return self.control_dispatch(None);
        }
        self.sinks
            .read()
            .ok()?
            .iter()
            .find(|s| s.lanes().contains(&lane))
            .cloned()
    }

    pub(crate) fn control_dispatch(
        &self,
        metrics: Option<Arc<LossyLane>>,
    ) -> Option<Arc<dyn LaneSink>> {
        let sinks: Vec<_> = self
            .sinks
            .read()
            .ok()?
            .iter()
            .filter(|s| s.lanes().contains(&LaneKind::Control))
            .cloned()
            .collect();
        (!sinks.is_empty()).then(|| Arc::new(ControlFanout(sinks, metrics)) as Arc<dyn LaneSink>)
    }

    /// The CONTROL sink that takes messages of this kind (a [`control_kind`]), if any.
    pub fn control_sink(&self, kind: &str) -> Option<Arc<dyn LaneSink>> {
        let sinks = self.sinks.read().ok()?;
        pick(
            sinks
                .iter()
                .filter(|s| s.lanes().contains(&LaneKind::Control)),
            kind,
        )
    }
}

/// The first sink naming `kind`, else the first naming no kind.
fn pick<'a>(
    sinks: impl Iterator<Item = &'a Arc<dyn LaneSink>> + Clone,
    kind: &str,
) -> Option<Arc<dyn LaneSink>> {
    sinks
        .clone()
        .find(|s| s.control_kinds().contains(&kind))
        .or_else(|| sinks.clone().find(|s| s.control_kinds().is_empty()))
        .cloned()
}

/// The CONTROL sinks, as one: each item goes to the sink that takes its kind. A delivered
/// rollout batch also goes to the bounded METRICS queue.
struct ControlFanout(Vec<Arc<dyn LaneSink>>, Option<Arc<LossyLane>>);

#[async_trait::async_trait]
impl LaneSink for ControlFanout {
    fn name(&self) -> &'static str {
        "control"
    }

    fn lanes(&self) -> &'static [LaneKind] {
        &[LaneKind::Control]
    }

    async fn deliver(&self, item: LaneItem) -> Result<(), SinkError> {
        self.forward(item, None).await.map(|_| ())
    }

    async fn deliver_fenced(&self, item: LaneItem, lease: Uuid) -> Result<Delivery, SinkError> {
        self.forward(item, Some(lease)).await
    }
}

impl ControlFanout {
    async fn forward(&self, item: LaneItem, lease: Option<Uuid>) -> Result<Delivery, SinkError> {
        let kind = control_kind(&item.message);
        match pick(self.0.iter(), kind) {
            Some(sink) => {
                let metrics = self.1.as_ref().filter(|_| kind == "worker.rollout_batch");
                let copy = metrics.map(|_| item.clone());
                if let Some(token) = lease {
                    let outcome = sink.deliver_fenced(item, token).await?;
                    if outcome != Delivery::Taken {
                        return Ok(outcome);
                    }
                } else {
                    sink.deliver(item).await?;
                }
                if let Some((queue, mut copy)) = metrics.zip(copy) {
                    copy.lane = LaneKind::Metrics;
                    queue.offer(copy);
                }
                Ok(Delivery::Taken)
            }
            // Only reachable if a build kept messages for a sink this build no longer has.
            None => {
                tracing::warn!(
                    kind,
                    "no sink takes this kept CONTROL message any more; dropped"
                );
                LaneMetrics::get().unrouted(kind);
                Ok(Delivery::Rejected)
            }
        }
    }
}

/// Lane counters in the process-wide Prometheus registry (all no-ops if they can't be built).
pub struct LaneMetrics(Option<[IntCounterVec; 3]>);

impl LaneMetrics {
    /// The process-wide instance.
    pub fn get() -> &'static LaneMetrics {
        static M: OnceLock<LaneMetrics> = OnceLock::new();
        M.get_or_init(|| {
            let make = |name: &str, help: &str, label: &str| {
                let c = IntCounterVec::new(Opts::new(name, help), &[label]).ok()?;
                let _ = prometheus::default_registry().register(Box::new(c.clone()));
                Some(c)
            };
            let all = (|| {
                Some([
                    make(
                        "mrl_gateway_lane_dropped_total",
                        "Agent lane items dropped because the lane buffer was full.",
                        "lane",
                    )?,
                    make(
                        "mrl_gateway_lane_discarded_total",
                        "Agent lane items acked and discarded because no sink takes the lane yet.",
                        "lane",
                    )?,
                    make(
                        "mrl_gateway_control_unrouted_total",
                        "CONTROL messages journaled to node_events because no sink takes them yet.",
                        "body",
                    )?,
                ])
            })();
            LaneMetrics(all)
        })
    }

    fn inc(&self, which: usize, label: &str) {
        if let Some(m) = &self.0 {
            m[which].with_label_values(&[label]).inc();
        }
    }

    fn value(&self, which: usize, label: &str) -> u64 {
        self.0
            .as_ref()
            .map_or(0, |m| m[which].with_label_values(&[label]).get())
    }

    /// `mrl_gateway_lane_dropped_total{lane}` += 1.
    pub fn dropped(&self, lane: LaneKind) {
        self.inc(0, lane.as_str());
    }

    /// `mrl_gateway_lane_discarded_total{lane}` += 1.
    pub fn discarded(&self, lane: LaneKind) {
        self.inc(1, lane.as_str());
    }

    /// `mrl_gateway_control_unrouted_total{body}` += 1.
    pub fn unrouted(&self, body: &str) {
        self.inc(2, body);
    }

    /// Current `discarded` count for `lane`.
    pub fn discarded_count(&self, lane: LaneKind) -> u64 {
        self.value(1, lane.as_str())
    }

    /// Current `unrouted` count for `body`.
    pub fn unrouted_count(&self, body: &str) -> u64 {
        self.value(2, body)
    }
}

/// The session a lane's items belong to: node and session epoch.
pub(crate) struct Owner {
    /// Where the current epoch is read.
    pub db: crate::db::Db,
    /// The node.
    pub node: Uuid,
    /// The session epoch the items came under.
    pub epoch: i64,
}

impl Owner {
    /// A lossy item is delivered under the session fence. Use a dedicated connection so
    /// sinks can acquire a pooled connection, even when the pool has only one.
    pub async fn deliver(
        &self,
        session: &tokio_util::sync::CancellationToken,
        sink: &dyn LaneSink,
        item: LaneItem,
    ) {
        use sqlx::Connection;
        let delivery = async {
            let mut conn = self.db.dedicated().await?;
            let mut tx = conn.begin().await.map_err(crate::db::DbError::from)?;
            super::store::lock_lane_epoch(&mut tx, self.node, true).await?;
            if !super::store::holds_lane(&mut tx, self.node, self.epoch).await? {
                session.cancel();
                return Ok(());
            }
            if !session.is_cancelled() {
                if let Err(e) = sink.deliver(item).await {
                    tracing::warn!(error = %e, "lossy lane sink failed");
                }
            }
            Ok::<_, super::NodesError>(())
        };
        tokio::select! {
            biased;
            () = session.cancelled() => {}
            result = tokio::time::timeout(std::time::Duration::from_secs(5), delivery) => {
                match result {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) => tracing::debug!(error = %e, "lossy lane fence unavailable"),
                    Err(_) => tracing::debug!("lossy lane delivery timed out"),
                }
            }
        }
    }
}

/// A bounded METRICS or LOGS queue for one stream, drained into the sink by its own task.
///
/// - METRICS, when full: every other queued item is dropped (oldest first), so the series stays
///   even but coarser; the new item is kept.
/// - LOGS, when full: the new item is dropped.
///
/// Each kept item that follows dropped ones carries their count in `dropped_before`, so the
/// marker sits exactly at the gap.
pub(crate) struct LossyLane {
    lane: LaneKind,
    cap: usize,
    shared: Option<Arc<Shared>>,
    session: tokio_util::sync::CancellationToken,
}

struct Shared {
    q: std::sync::Mutex<Queue>,
    notify: tokio::sync::Notify,
}

#[derive(Default)]
struct Queue {
    items: std::collections::VecDeque<LaneItem>,
    gap: u64,
    closed: bool,
}

impl Queue {
    /// Drops every other item (oldest first); kept items carry the count dropped before them.
    fn decimate(&mut self) -> u64 {
        let mut kept = std::collections::VecDeque::with_capacity(self.items.len());
        let (mut run, mut dropped) = (self.gap, 0);
        for (i, mut item) in self.items.drain(..).enumerate() {
            if i % 2 == 0 {
                // The dropped item's own gap carries over to the next kept one.
                run += 1 + item.dropped_before;
                dropped += 1;
            } else {
                item.dropped_before += run;
                run = 0;
                kept.push_back(item);
            }
        }
        self.items = kept;
        self.gap = run;
        dropped
    }
}

impl LossyLane {
    /// A queue of `capacity` items feeding `router`'s sink for `lane` (none: discard), for one
    /// CONTROL session: once `session` is cancelled (it ended or was taken over) nothing more
    /// is queued or delivered.
    /// With `owner`, each item is delivered only while that session is still the node's in the
    /// database (a takeover on another replica stops delivery before this stream hears of it).
    // ponytail: items still queued when their session ends are dropped (lossy lanes, D-04-05);
    // shortcut: one fenced connection per item, batch delivery when lane rates require it.
    pub fn start(
        router: &LaneRouter,
        lane: LaneKind,
        capacity: usize,
        session: tokio_util::sync::CancellationToken,
        owner: Option<Owner>,
    ) -> Self {
        let shared = router.sink_for(lane).map(|sink| {
            let shared = Arc::new(Shared {
                q: std::sync::Mutex::new(Queue::default()),
                notify: tokio::sync::Notify::new(),
            });
            let s = shared.clone();
            let session = session.clone();
            tokio::spawn(async move {
                loop {
                    let next = match s.q.lock() {
                        Ok(_) if session.is_cancelled() => return,
                        Ok(mut q) => match q.items.pop_front() {
                            Some(i) => Some(i),
                            None if q.closed => return,
                            None => None,
                        },
                        Err(_) => return,
                    };
                    match next {
                        Some(item) => {
                            if let Some(o) = &owner {
                                o.deliver(&session, sink.as_ref(), item).await;
                            } else {
                                tokio::select! {
                                    () = session.cancelled() => return,
                                    result = sink.deliver(item) => {
                                        if let Err(e) = result {
                                            tracing::warn!(lane = lane.as_str(), error = %e, "lane sink failed; item dropped");
                                        }
                                    }
                                }
                            }
                        }
                        None => tokio::select! {
                            () = s.notify.notified() => {}
                            () = session.cancelled() => return,
                        },
                    }
                }
            });
            shared
        });
        Self {
            lane,
            cap: capacity.max(2),
            shared,
            session,
        }
    }

    /// Queues `item` under the lane's overflow rule. Never waits.
    pub fn offer(&self, mut item: LaneItem) {
        let m = LaneMetrics::get();
        if self.session.is_cancelled() {
            m.discarded(self.lane);
            return;
        }
        let Some(shared) = &self.shared else {
            m.discarded(self.lane);
            return;
        };
        let Ok(mut q) = shared.q.lock() else { return };
        if q.items.len() >= self.cap {
            if self.lane == LaneKind::Metrics {
                for _ in 0..q.decimate() {
                    m.dropped(self.lane);
                }
            } else {
                q.gap += 1;
                m.dropped(self.lane);
                return;
            }
        }
        item.dropped_before += q.gap;
        q.gap = 0;
        q.items.push_back(item);
        drop(q);
        shared.notify.notify_one();
    }
}

impl Drop for LossyLane {
    fn drop(&mut self) {
        if let Some(s) = &self.shared {
            if let Ok(mut q) = s.q.lock() {
                q.closed = true;
            }
            s.notify.notify_one();
        }
    }
}

/// The CONTROL kind of a message, which picks its sink: the body name, or
/// `worker.<body>` for a relayed worker message (like `worker.checkpoint_staged`).
pub fn control_kind(msg: &AgentMessage) -> &'static str {
    let Some(Body::Worker(w)) = &msg.body else {
        return body_name(msg);
    };
    match w.message.as_ref().and_then(|m| m.body.as_ref()) {
        None => "worker",
        Some(WorkerBody::Hello(_)) => "worker.hello",
        Some(WorkerBody::Prepared(_)) => "worker.prepared",
        Some(WorkerBody::Progress(_)) => "worker.progress",
        Some(WorkerBody::Metrics(_)) => "worker.metrics",
        Some(WorkerBody::Log(_)) => "worker.log",
        Some(WorkerBody::Samples(_)) => "worker.samples",
        Some(WorkerBody::CheckpointStaged(_)) => "worker.checkpoint_staged",
        Some(WorkerBody::CheckpointCommit(_)) => "worker.checkpoint_commit",
        Some(WorkerBody::Heartbeat(_)) => "worker.heartbeat",
        Some(WorkerBody::Exit(_)) => "worker.exit",
        Some(WorkerBody::PolicyVersion(_)) => "worker.policy_version",
        Some(WorkerBody::RolloutBatch(_)) => "worker.rollout_batch",
        Some(WorkerBody::RewardBatchStats(_)) => "worker.reward_batch_stats",
        Some(WorkerBody::OutputsStaged(_)) => "worker.outputs_staged",
    }
}

/// The body name of a message, for metrics and the journal.
pub(crate) fn body_name(msg: &AgentMessage) -> &'static str {
    match &msg.body {
        None => "none",
        Some(Body::Hello(_)) => "hello",
        Some(Body::Heartbeat(_)) => "heartbeat",
        Some(Body::Reconcile(_)) => "reconcile",
        Some(Body::CommandResult(_)) => "command_result",
        Some(Body::AttemptStatus(_)) => "attempt_status",
        Some(Body::Worker(_)) => "worker",
        Some(Body::Inventory(_)) => "inventory",
        Some(Body::Telemetry(_)) => "telemetry",
        Some(Body::Guard(_)) => "guard",
        Some(Body::ProbeResult(result))
            if result
                .request_id
                .starts_with(mrl_proto::DOCTOR_PROBE_PREFIX)
                || result
                    .request_id
                    .starts_with(mrl_proto::ENVIRONMENT_PROBE_PREFIX) =>
        {
            "doctor_probe_result"
        }
        Some(Body::ProbeResult(_)) => "probe_result",
        Some(Body::DeploymentStatus(_)) => "deployment_status",
        Some(Body::Enroll(_)) => "enroll",
        Some(Body::RenewCertificate(_)) => "renew_certificate",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mrl_proto::agent::v1::{NodeTelemetry, WorkerRelay};
    use mrl_proto::worker::v1::{LogChunk, MetricsBatch, WorkerMessage};
    use std::sync::Mutex;
    use tokio::sync::Notify;

    fn worker(body: WorkerBody) -> AgentMessage {
        AgentMessage {
            body: Some(Body::Worker(WorkerRelay {
                message: Some(WorkerMessage {
                    body: Some(body),
                    ..Default::default()
                }),
                ..Default::default()
            })),
            ..Default::default()
        }
    }

    #[test]
    fn messages_map_to_lanes() {
        assert_eq!(LaneKind::of(&AgentMessage::default()), LaneKind::Control);
        let t = AgentMessage {
            body: Some(Body::Telemetry(NodeTelemetry::default())),
            ..Default::default()
        };
        assert_eq!(LaneKind::of(&t), LaneKind::Telemetry);
        assert_eq!(
            LaneKind::of(&worker(WorkerBody::Log(LogChunk::default()))),
            LaneKind::Logs
        );
        assert_eq!(
            LaneKind::of(&worker(WorkerBody::Metrics(MetricsBatch::default()))),
            LaneKind::Metrics
        );
        assert_eq!(
            LaneKind::of(&worker(WorkerBody::Heartbeat(Default::default()))),
            LaneKind::Control
        );
        assert_eq!(
            LaneKind::of(&worker(WorkerBody::RolloutBatch(Default::default()))),
            LaneKind::Control
        );
    }

    #[test]
    fn only_the_trainer_sends_policy_versions_and_rollout_batches() {
        let from = |role: &str, body: WorkerBody| {
            let mut m = worker(body);
            if let Some(Body::Worker(w)) = &mut m.body {
                w.role_id = role.into();
            }
            m
        };
        let batch = || WorkerBody::RolloutBatch(Default::default());
        let reward = || WorkerBody::RewardBatchStats(Default::default());
        let version = || WorkerBody::PolicyVersion(Default::default());
        for role in ["trainer", "trainer.0"] {
            assert!(role_may_send(&from(role, batch())));
            assert!(role_may_send(&from(role, version())));
            assert!(role_may_send(&from(role, reward())));
        }
        for role in ["rollout", "trainer.1", "reward", ""] {
            assert!(!role_may_send(&from(role, batch())), "{role}");
            assert!(!role_may_send(&from(role, version())), "{role}");
            assert!(!role_may_send(&from(role, reward())), "{role}");
        }
        let metrics = WorkerBody::Metrics(MetricsBatch::default());
        assert!(role_may_send(&from("rollout", metrics)));
    }

    /// A sink that blocks until released and records what it got.
    struct Gate {
        open: Notify,
        got: Mutex<Vec<(u64, u64)>>,
    }

    #[async_trait::async_trait]
    impl LaneSink for Gate {
        fn name(&self) -> &'static str {
            "gate"
        }
        fn lanes(&self) -> &'static [LaneKind] {
            &[LaneKind::Metrics, LaneKind::Logs]
        }
        async fn deliver(&self, item: LaneItem) -> Result<(), SinkError> {
            self.open.notified().await;
            self.got
                .lock()
                .unwrap()
                .push((item.seq, item.dropped_before));
            Ok(())
        }
    }

    fn item(seq: u64, lane: LaneKind) -> LaneItem {
        LaneItem {
            node_id: Uuid::nil(),
            session_epoch: 1,
            lane,
            stream: mrl_proto::agent::v1::Lane::Telemetry,
            seq,
            dropped_before: 0,
            message: AgentMessage::default(),
        }
    }

    #[test]
    fn a_second_decimation_keeps_the_gaps_of_the_items_it_drops() {
        let mut q = Queue::default();
        q.items.extend((1..=4).map(|s| item(s, LaneKind::Metrics)));
        assert_eq!(q.decimate(), 2); // drops 1, 3
        q.items.extend((5..=6).map(|s| item(s, LaneKind::Metrics)));
        assert_eq!(q.decimate(), 2); // drops 2 (gap 1), 5
        let kept: Vec<(u64, u64)> = q.items.iter().map(|i| (i.seq, i.dropped_before)).collect();
        assert_eq!(kept, [(4, 3), (6, 1)], "1, 2, 3 before 4; 5 before 6");
        assert_eq!(q.gap, 0);
    }

    async fn drain(gate: &Gate, n: usize) -> Vec<(u64, u64)> {
        for _ in 0..n {
            gate.open.notify_one();
            tokio::time::sleep(std::time::Duration::from_millis(30)).await;
        }
        gate.got.lock().unwrap().clone()
    }

    fn gate() -> (Arc<LaneRouter>, Arc<Gate>) {
        let router = LaneRouter::new();
        let gate = Arc::new(Gate {
            open: Notify::new(),
            got: Mutex::new(Vec::new()),
        });
        router.register(gate.clone());
        (router, gate)
    }

    #[tokio::test]
    async fn metrics_overflow_decimates_and_marks_the_gaps() {
        let (router, gate) = gate();
        let lane = LossyLane::start(
            &router,
            LaneKind::Metrics,
            4,
            tokio_util::sync::CancellationToken::new(),
            None,
        );
        lane.offer(item(1, LaneKind::Metrics)); // taken by the sink task, held at the gate
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        for s in 2..=7 {
            lane.offer(item(s, LaneKind::Metrics));
        }
        // Queue [2,3,4,5] was full at #6: 2 and 4 dropped, 3 and 5 each mark one lost item.
        assert_eq!(
            drain(&gate, 5).await,
            vec![(1, 0), (3, 1), (5, 1), (6, 0), (7, 0)]
        );
    }

    #[tokio::test]
    async fn logs_overflow_drops_new_chunks_and_marks_the_first_after_the_gap() {
        let (router, gate) = gate();
        let lane = LossyLane::start(
            &router,
            LaneKind::Logs,
            2,
            tokio_util::sync::CancellationToken::new(),
            None,
        );
        lane.offer(item(1, LaneKind::Logs));
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        for s in 2..=5 {
            lane.offer(item(s, LaneKind::Logs)); // 2, 3 queued; 4, 5 dropped
        }
        let first = drain(&gate, 2).await; // delivers 1 and 2, frees space
        assert_eq!(first, vec![(1, 0), (2, 0)]);
        lane.offer(item(6, LaneKind::Logs));
        assert_eq!(drain(&gate, 2).await, vec![(1, 0), (2, 0), (3, 0), (6, 2)]);
    }

    #[tokio::test]
    async fn without_a_sink_items_are_discarded_and_counted() {
        let router = LaneRouter::new();
        let lane = LossyLane::start(
            &router,
            LaneKind::Logs,
            4,
            tokio_util::sync::CancellationToken::new(),
            None,
        );
        let before = LaneMetrics::get().discarded_count(LaneKind::Logs);
        lane.offer(item(1, LaneKind::Logs));
        lane.offer(item(2, LaneKind::Logs));
        let after = LaneMetrics::get().discarded_count(LaneKind::Logs);
        assert_eq!(after - before, 2);
        assert!(router.sink_for(LaneKind::Control).is_none());
    }

    /// A CONTROL sink taking `bodies` that records what it got.
    struct Taker(
        &'static str,
        &'static [&'static str],
        Arc<Mutex<Vec<(&'static str, u64)>>>,
    );

    #[async_trait::async_trait]
    impl LaneSink for Taker {
        fn name(&self) -> &'static str {
            self.0
        }
        fn lanes(&self) -> &'static [LaneKind] {
            &[LaneKind::Control]
        }
        fn control_kinds(&self) -> &'static [&'static str] {
            self.1
        }
        async fn deliver(&self, item: LaneItem) -> Result<(), SinkError> {
            self.2.lock().unwrap().push((self.0, item.seq));
            Ok(())
        }
    }

    fn control(seq: u64, body: Body) -> LaneItem {
        LaneItem {
            message: AgentMessage {
                seq,
                body: Some(body),
                ..Default::default()
            },
            ..item(seq, LaneKind::Control)
        }
    }

    #[test]
    fn doctor_probe_results_do_not_route_to_engine_probes() {
        for (request_id, expected) in [
            ("engine-1", "probe_result"),
            ("doctor:1", "doctor_probe_result"),
            ("doctor-env:1", "doctor_probe_result"),
        ] {
            let item = control(
                1,
                Body::ProbeResult(mrl_proto::agent::v1::ProbeResult {
                    request_id: request_id.into(),
                    ..Default::default()
                }),
            );
            assert_eq!(control_kind(&item.message), expected);
        }
    }

    #[tokio::test]
    async fn stalled_rollout_metrics_do_not_hold_control_delivery() {
        struct Stalled(tokio::sync::Notify);
        #[async_trait::async_trait]
        impl LaneSink for Stalled {
            fn name(&self) -> &'static str {
                "metrics"
            }
            fn lanes(&self) -> &'static [LaneKind] {
                &[LaneKind::Metrics]
            }
            async fn deliver(&self, _: LaneItem) -> Result<(), SinkError> {
                self.0.notify_one();
                std::future::pending().await
            }
        }

        let got = Arc::new(Mutex::new(Vec::new()));
        let router = LaneRouter::new();
        let metrics = Arc::new(Stalled(tokio::sync::Notify::new()));
        router.register(metrics.clone());
        router.register(Arc::new(Taker("control", &[], got.clone())));
        let stop = tokio_util::sync::CancellationToken::new();
        let queue = Arc::new(LossyLane::start(
            &router,
            LaneKind::Metrics,
            2,
            stop.clone(),
            None,
        ));
        let sink = router.control_dispatch(Some(queue)).unwrap();
        let batch = Body::Worker(mrl_proto::agent::v1::WorkerRelay {
            message: Some(mrl_proto::worker::v1::WorkerMessage {
                body: Some(WorkerBody::RolloutBatch(Default::default())),
                ..Default::default()
            }),
            ..Default::default()
        });
        tokio::time::timeout(std::time::Duration::from_secs(2), async {
            sink.deliver(control(1, batch)).await.unwrap();
            metrics.0.notified().await;
            sink.deliver(control(2, Body::AttemptStatus(Default::default())))
                .await
                .unwrap();
        })
        .await
        .expect("CONTROL must finish with metrics stalled");
        assert_eq!(*got.lock().unwrap(), [("control", 1), ("control", 2)]);
        stop.cancel();
    }

    #[tokio::test]
    async fn control_messages_go_to_the_sink_that_names_their_body() {
        let got = Arc::new(Mutex::new(Vec::new()));
        let router = LaneRouter::new();
        router.register(Arc::new(Taker("rest", &[], got.clone())));
        router.register(Arc::new(Taker(
            "attempts",
            &["attempt_status"],
            got.clone(),
        )));
        router.register(Arc::new(Taker("probes", &["probe_result"], got.clone())));
        router.register(Arc::new(Taker(
            "checkpoints",
            &["worker.checkpoint_staged"],
            got.clone(),
        )));
        let sink = router.sink_for(LaneKind::Control).unwrap();
        sink.deliver(control(1, Body::AttemptStatus(Default::default())))
            .await
            .unwrap();
        sink.deliver(control(2, Body::ProbeResult(Default::default())))
            .await
            .unwrap();
        sink.deliver(control(3, Body::Guard(Default::default())))
            .await
            .unwrap();
        let staged = WorkerRelay {
            message: Some(WorkerMessage {
                body: Some(WorkerBody::CheckpointStaged(Default::default())),
                ..Default::default()
            }),
            ..Default::default()
        };
        sink.deliver(control(4, Body::Worker(staged)))
            .await
            .unwrap();
        assert_eq!(
            *got.lock().unwrap(),
            vec![
                ("attempts", 1),
                ("probes", 2),
                ("rest", 3),
                ("checkpoints", 4)
            ]
        );
        assert_eq!(
            router.control_sink("probe_result").unwrap().name(),
            "probes"
        );
        assert_eq!(router.control_sink("guard").unwrap().name(), "rest");
    }

    #[tokio::test]
    async fn a_control_body_no_sink_names_has_no_sink() {
        let got = Arc::new(Mutex::new(Vec::new()));
        let router = LaneRouter::new();
        router.register(Arc::new(Taker(
            "attempts",
            &["attempt_status"],
            got.clone(),
        )));
        assert!(router.control_sink("guard").is_none());
        assert!(router.control_sink("attempt_status").is_some());
        // Kept before a build change: dropped with a warning, never stuck.
        let sink = router.sink_for(LaneKind::Control).unwrap();
        sink.deliver(control(1, Body::Guard(Default::default())))
            .await
            .unwrap();
        assert!(got.lock().unwrap().is_empty());
    }
}
