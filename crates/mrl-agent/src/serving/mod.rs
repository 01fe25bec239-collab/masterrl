//! A service role runs in a pinned, offline Python environment. Requests, health
//! reports and output all travel over the enrolled agent's CONTROL stream.
mod worker;

use crate::attempts::spec::{InputSpec, RoleSpec};
use crate::registry::AgentService;
use crate::session::{CommandHandler, Link};
use crate::AgentContext;
use mrl_proto::agent::v1::{
    agent_message::Body, command::Kind, Command, DeploymentPhase, DeploymentStatus,
};
use mrl_proto::common::v1::{Failure, FailureClass};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};
use time::OffsetDateTime;
use tokio::sync::{mpsc, watch, Mutex};
use tokio_util::sync::CancellationToken;

/// Process runtime installed like the corresponding training adapter.
pub fn runtime(engine: &str) -> Option<String> {
    let lock: &[u8] = match engine {
        "llama_cpp" => include_bytes!("../../../../python/builtin-env/uv.lock"),
        "mlx" => include_bytes!("../../../../python/adapters/mrl-adapter-mlx/uv.lock"),
        "hf-generate" => include_bytes!("../../../../python/adapters/mrl-adapter-trl/uv.lock"),
        _ => return None,
    };
    Some(format!("uv:sha256:{}", mrl_storage::sha256_hex(lock)))
}

/// Input to a single generation. The core validates sampling and message limits.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Generation {
    /// Unique request, used to fence late output.
    pub id: String,
    /// Raw completion input.
    pub prompt: Option<String>,
    /// Chat input.
    pub messages: Vec<serde_json::Value>,
    /// New tokens.
    pub max_tokens: u32,
    /// Zero is greedy.
    pub temperature: f64,
    /// Nucleus probability.
    pub top_p: f64,
}

/// Commands on one immutable deployment revision. Renew and Generate never launch.
#[derive(Serialize, Deserialize)]
#[serde(tag = "op", deny_unknown_fields)]
pub enum Operation {
    /// Start once, using only server-issued model file tickets.
    Start {
        /// Serving engine.
        engine: String,
        /// One primary service.
        role: RoleSpec,
        /// Verified input files.
        inputs: Vec<InputSpec>,
        /// CPU and memory assigned by the reservation.
        limits: crate::exec::Limits,
        /// Absolute expiry, in seconds.
        until: i64,
        /// Guardian memory reserve.
        headroom: f64,
        /// Guardian battery threshold.
        battery: u32,
    },
    /// Extend a live lease.
    Renew {
        /// Absolute expiry, in seconds.
        until: i64,
    },
    /// Dispatch to a ready process.
    Generate(Generation),
}

/// The status endpoint is an inline frame, never a URL for the core to dial.
#[derive(Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Frame {
    /// Template loaded by the tokenizer.
    pub template: Option<String>,
    /// On idle reports, every accepted generation through this command sequence
    /// has already sent its final frame on the same ordered CONTROL stream.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_through: Option<u64>,
    /// Request id for output frames.
    pub id: Option<String>,
    /// Text delta.
    #[serde(default)]
    pub text: String,
    /// Usage, present only on the final frame.
    pub prompt_tokens: Option<u32>,
    /// Tokens produced.
    pub completion_tokens: Option<u32>,
    /// A prompt that cannot be generated.
    pub error: Option<String>,
}

fn now() -> i64 {
    OffsetDateTime::now_utc().unix_timestamp()
}

fn report(link: &Link, id: &str, phase: DeploymentPhase, frame: Frame) -> Result<(), Failure> {
    let endpoint = serde_json::to_string(&frame).map_err(|_| failed())?;
    link.send_control(Body::DeploymentStatus(DeploymentStatus {
        deployment_id: id.into(),
        phase: phase as i32,
        endpoint,
        failure: None,
    }))
    .map_err(|_| failed())?;
    Ok(())
}

fn failed() -> Failure {
    Failure { class:FailureClass::EngineError as i32, message:"The model service could not accept the request. Check its status and the installed runtime.".into(), ..Default::default() }
}

// Never run for more than the grant, even if the wall clock moves backwards.
#[derive(Clone, Copy)]
struct Lease {
    until: i64,
    deadline: Instant,
}
impl Lease {
    fn new(until: i64, wall: i64, instant: Instant) -> Result<Self, Failure> {
        let remaining = until.saturating_sub(wall);
        if !(1..=120).contains(&remaining) {
            return Err(failed());
        }
        Ok(Self {
            until,
            deadline: instant + Duration::from_secs(remaining.min(90) as u64),
        })
    }
    fn expired(&self) -> bool {
        now() >= self.until || Instant::now() >= self.deadline
    }
}

struct Live {
    cancel: CancellationToken,
    lease: watch::Sender<Lease>,
    requests: mpsc::Sender<Generation>,
}

struct Handler {
    ctx: Arc<AgentContext>,
    link: std::sync::Weak<Link>,
    shutdown: CancellationToken,
    sessions: Arc<Mutex<HashMap<String, Live>>>,
    workers: std::sync::Mutex<tokio::task::JoinSet<()>>,
}

#[async_trait::async_trait]
impl CommandHandler for Handler {
    async fn handle(&self, command: Command) -> Result<(), Failure> {
        let link = self.link.upgrade().ok_or_else(failed)?;
        let mut sessions = self.sessions.lock().await;
        if self.shutdown.is_cancelled() {
            return Err(failed());
        }
        let start = match command.kind {
            Some(Kind::StopDeployment(s)) => {
                if let Some(live) = sessions.get(&s.deployment_id) {
                    live.cancel.cancel();
                } else {
                    worker::mark_once(self.ctx.state.root(), &s.deployment_id)?;
                    report(
                        &link,
                        &s.deployment_id,
                        DeploymentPhase::Stopped,
                        Frame::default(),
                    )?;
                }
                return Ok(());
            }
            Some(Kind::LaunchDeployment(d)) => d,
            _ => return Err(failed()),
        };
        let id = start.deployment_id;
        if id.len() != 32 || !id.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(failed());
        }
        let op: Operation = serde_json::from_str(&start.config_json).map_err(|_| failed())?;
        match op {
            Operation::Renew { until } => {
                let Some(live) = sessions.get(&id) else {
                    worker::mark_once(self.ctx.state.root(), &id)?;
                    return report(&link, &id, DeploymentPhase::Failed, Frame::default());
                };
                let grant = Lease::new(until, now(), Instant::now())?;
                if live.lease.borrow().expired() {
                    return Err(failed());
                }
                if until > live.lease.borrow().until {
                    live.lease.send_replace(grant);
                }
            }
            Operation::Generate(request) => {
                let live = sessions.get(&id).ok_or_else(failed)?;
                live.requests.try_send(request).map_err(|_| failed())?;
            }
            Operation::Start {
                engine,
                role,
                inputs,
                limits,
                until,
                headroom,
                battery,
            } => {
                let grant = Lease::new(until, now(), Instant::now())?;
                if sessions.contains_key(&id)
                    || role.gpus != start.gpu_indices
                    || role.runtime_ref != start.environment_digest
                    || !worker::mark_once(self.ctx.state.root(), &id)?
                {
                    return Err(failed());
                }
                let service = worker::Service::new(
                    self.ctx.clone(),
                    id.clone(),
                    engine,
                    role,
                    inputs,
                    limits,
                    headroom,
                    battery,
                )?;
                let (lease, expiry) = watch::channel(grant);
                let (requests, inbox) = mpsc::channel(1);
                let cancel = self.shutdown.child_token();
                sessions.insert(
                    id.clone(),
                    Live {
                        cancel: cancel.clone(),
                        lease,
                        requests,
                    },
                );
                let active = self.sessions.clone();
                let mut workers = self.workers.lock().map_err(|_| failed())?;
                while workers.try_join_next().is_some() {}
                workers.spawn(async move {
                    let phase = service.run(&link, cancel, expiry, inbox).await;
                    active.lock().await.remove(&id);
                    let _ = report(&link, &id, phase, Frame::default());
                });
            }
        }
        Ok(())
    }
}

/// Registers the two deployment commands in the agent.
pub struct ServingService;

#[async_trait::async_trait]
impl AgentService for ServingService {
    fn name(&self) -> &'static str {
        "serving"
    }
    fn command_kinds(&self) -> &'static [&'static str] {
        &["LaunchDeployment", "StopDeployment"]
    }
    async fn run(&self, ctx: Arc<AgentContext>, shutdown: CancellationToken) -> crate::Result<()> {
        let link = Link::of(&ctx)?;
        worker::recover(&ctx)?;
        let handler = Arc::new(Handler {
            ctx,
            link: Arc::downgrade(&link),
            shutdown: shutdown.clone(),
            sessions: Default::default(),
            workers: Default::default(),
        });
        for kind in self.command_kinds() {
            link.register(kind, handler.clone());
        }
        shutdown.cancelled().await;
        let _guard = handler.sessions.lock().await;
        let mut workers =
            std::mem::take(&mut *handler.workers.lock().unwrap_or_else(|p| p.into_inner()));
        drop(_guard);
        while workers.join_next().await.is_some() {}
        Ok(())
    }
}

#[test]
fn a_slow_wall_clock_cannot_extend_the_grant() {
    let start = Instant::now();
    let skewed = Lease::new(90, -20, start).unwrap();
    assert_eq!(skewed.deadline, start + Duration::from_secs(90));
    assert_eq!(
        Lease::new(90, 30, start).unwrap().deadline,
        start + Duration::from_secs(60)
    );
}
