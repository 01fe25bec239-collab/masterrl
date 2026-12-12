//! Machine-side training guard. Uses the existing attempt command and durable control paths.

pub(crate) mod power;
#[cfg(unix)]
mod prune;
pub(crate) mod sizing;
mod threshold;

use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use mrl_proto::agent::v1::{
    agent_message, command, AttemptPhase, CheckpointAttempt, Command, GuardAction, GuardEvent,
    GuardLevel, GuardSignal,
};
use mrl_proto::common::v1::AttemptRef;
use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;

use crate::attempts::{record::AttemptRecord, Attempts};
use crate::registry::AgentService;
use crate::session::Link;
use crate::{AgentContext, Result};
use power::Power;
use threshold::{Level, Threshold};

/// Local defaults for agents and for jobs launched without machine overrides.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct GuardConfig {
    /// Keep this percent of memory free at the hard limit.
    pub memory_headroom_percent: u32,
    /// Pause when unplugged at or below this percent.
    pub battery_pause_percent: u32,
    /// Conservative pause temperature in degrees Celsius.
    pub thermal_limit_c: u32,
    /// How long to allow continuous temperature above the limit.
    pub thermal_pause_minutes: u32,
    /// Hold an idle-sleep inhibitor during training on AC.
    pub block_sleep: bool,
}

impl Default for GuardConfig {
    fn default() -> Self {
        Self {
            memory_headroom_percent: 8,
            battery_pause_percent: 15,
            thermal_limit_c: 85,
            thermal_pause_minutes: 2,
            block_sleep: true,
        }
    }
}

impl GuardConfig {
    fn valid(&self) -> bool {
        (4..=35).contains(&self.memory_headroom_percent)
            && (15..=90).contains(&self.battery_pause_percent)
            && (65..=95).contains(&self.thermal_limit_c)
            && (1..=10).contains(&self.thermal_pause_minutes)
    }
}

type Handles = Mutex<Vec<(Weak<AgentContext>, Weak<Attempts>)>>;
static HANDLES: Handles = Mutex::new(Vec::new());

/// Publishes the manager for this agent instance without extending its lifetime.
pub fn attach(ctx: &Arc<AgentContext>, attempts: Arc<Attempts>) {
    let mut handles = HANDLES.lock().unwrap_or_else(|p| p.into_inner());
    handles.retain(|(context, manager)| context.strong_count() > 0 && manager.strong_count() > 0);
    handles.push((Arc::downgrade(ctx), Arc::downgrade(&attempts)));
}

fn manager(ctx: &Arc<AgentContext>) -> Option<Arc<Attempts>> {
    let handles = HANDLES.lock().unwrap_or_else(|p| p.into_inner());
    let ctx = Arc::downgrade(ctx);
    handles
        .iter()
        .rev()
        .find(|(context, _)| context.ptr_eq(&ctx))
        .and_then(|(_, manager)| manager.upgrade())
}

/// Samples live hardware and protects running training attempts.
pub struct GuardService;

struct Reading {
    signal: GuardSignal,
    value: f64,
    soft: f64,
    hard: f64,
    clear: f64,
    dwell: Duration,
    checkpoint: bool,
}

fn memory(signal: GuardSignal, usage: f64, headroom: f64) -> Reading {
    let hard = 1.0 - headroom;
    Reading {
        signal,
        value: usage,
        soft: hard - 0.10,
        hard,
        clear: hard - 0.14,
        dwell: Duration::ZERO,
        checkpoint: true,
    }
}

#[derive(Default)]
struct AttemptGuard {
    signals: HashMap<GuardSignal, Threshold>,
    pending: HashMap<(GuardSignal, GuardLevel), Pending>,
    inhibitor: Option<tokio::process::Child>,
    tried_inhibitor: bool,
    sleep_reported: bool,
    local_pause: bool,
    local_stop: bool,
}

struct Pending {
    event: GuardEvent,
    reported: bool,
    warning_reported: bool,
    issued: bool,
}

impl Pending {
    // The fsynced CONTROL spool orders this intent before any exit or startup
    // reconcile. A command timeout can mean the runner already acted.
    fn save_stop(&mut self, link: &Link) -> std::result::Result<(), crate::session::LinkError> {
        if !self.reported {
            let mut intent = self.event.clone();
            intent.message = "guard_stop_intent".into();
            link.send_control(agent_message::Body::Guard(intent))?;
            self.reported = true;
        }
        Ok(())
    }
}

impl AttemptGuard {
    fn measure(&mut self, a: &AttemptRef, reading: Reading, now: Instant) {
        let level = self.signals.entry(reading.signal).or_default().sample(
            reading.value,
            reading.soft,
            reading.hard,
            reading.clear,
            reading.dwell,
            now,
        );
        let (level, action, limit) = match level {
            Some(Level::Soft) => (
                GuardLevel::Soft,
                if reading.checkpoint {
                    GuardAction::EmergencyCheckpoint
                } else {
                    GuardAction::Warn
                },
                reading.soft,
            ),
            Some(Level::Hard) => (GuardLevel::Hard, GuardAction::Pause, reading.hard),
            None => return,
        };
        self.event(a, reading.signal, level, action, reading.value, limit);
    }

    fn event(
        &mut self,
        a: &AttemptRef,
        signal: GuardSignal,
        level: GuardLevel,
        action: GuardAction,
        value: f64,
        threshold: f64,
    ) {
        let time = time::OffsetDateTime::now_utc();
        let event = GuardEvent {
            attempt: Some(a.clone()),
            signal: signal as i32,
            level: level as i32,
            action: action as i32,
            value,
            threshold,
            message: String::new(),
            time: Some(prost_types::Timestamp {
                seconds: time.unix_timestamp(),
                nanos: time.nanosecond() as i32,
            }),
        };
        self.pending.entry((signal, level)).or_insert(Pending {
            event,
            reported: false,
            warning_reported: false,
            issued: !matches!(
                action,
                GuardAction::EmergencyCheckpoint | GuardAction::Pause
            ),
        });
    }

    fn update_sleep(&mut self, attempt: &AttemptRef, on_ac: bool) {
        if !on_ac {
            self.inhibitor = None;
            self.tried_inhibitor = false;
            self.sleep_reported = false;
            return;
        }
        if !self.tried_inhibitor {
            self.tried_inhibitor = true;
            match power::inhibit() {
                Ok(child) => self.inhibitor = child,
                Err(err) => eprintln!("mrl-agent: could not keep the machine awake: {err}"),
            }
        } else if let Some(child) = &mut self.inhibitor {
            match child.try_wait() {
                Ok(None) => {
                    if !self.sleep_reported {
                        self.event(
                            attempt,
                            GuardSignal::SystemSleep,
                            GuardLevel::Soft,
                            GuardAction::BlockSleep,
                            1.0,
                            1.0,
                        );
                        self.sleep_reported = true;
                    }
                }
                Ok(Some(status)) => {
                    eprintln!("mrl-agent: sleep inhibitor exited ({status})");
                    self.inhibitor = None;
                }
                Err(err) => eprintln!("mrl-agent: could not check sleep inhibitor: {err}"),
            }
        }
    }

    async fn dispatch(&mut self, attempts: &Arc<Attempts>, link: &Link, deadline: u32) {
        // Disk exhaustion takes priority over any request that writes another save.
        let no_save = self
            .pending
            .contains_key(&(GuardSignal::DiskFree, GuardLevel::Hard));
        if no_save {
            self.pending
                .retain(|(signal, _), _| *signal == GuardSignal::DiskFree);
        }
        for pending in self.pending.values_mut() {
            let hard = pending.event.action == GuardAction::Pause as i32;
            if hard && (self.local_stop || (!no_save && self.local_pause)) {
                pending.issued = true;
            }
            if hard {
                if let Err(err) = pending.save_stop(link) {
                    eprintln!("mrl-agent: could not save guard stop: {}", err.explain());
                    continue;
                }
            }
            if !pending.issued {
                if let Some(command) = command_for(&pending.event, deadline) {
                    // A runner with a backed-up command queue cannot delay the sampler.
                    if let Ok(Some(result)) =
                        tokio::time::timeout(Duration::from_millis(200), attempts.handle(&command))
                            .await
                    {
                        pending.issued = result.accepted;
                        if hard && result.accepted {
                            if no_save {
                                self.local_stop = true;
                            } else {
                                self.local_pause = true;
                            }
                        }
                    }
                }
            }
            if !pending.reported && (pending.issued || !pending.warning_reported) {
                let mut report = pending.event.clone();
                if !pending.issued {
                    report.action = GuardAction::Warn as i32;
                }
                match link.send_control(agent_message::Body::Guard(report)) {
                    Ok(_) if pending.issued => pending.reported = true,
                    Ok(_) => pending.warning_reported = true,
                    Err(err) => {
                        eprintln!("mrl-agent: could not save guard event: {}", err.explain())
                    }
                }
            }
        }
        self.pending
            .retain(|_, pending| !(pending.issued && pending.reported));
    }
}

fn command_for(event: &GuardEvent, deadline: u32) -> Option<Command> {
    let attempt = event.attempt.clone()?;
    let time = event.time.as_ref()?;
    let id = format!(
        "guard-{}-{}-{}-{}-{}",
        attempt.attempt_id, attempt.fencing_epoch, event.signal, time.seconds, time.nanos
    );
    let kind = match GuardAction::try_from(event.action).ok()? {
        GuardAction::EmergencyCheckpoint => command::Kind::CheckpointAttempt(CheckpointAttempt {
            attempt: Some(attempt),
            request_id: id.clone(),
            deadline_s: deadline,
            reason: "guard_soft_threshold".into(),
        }),
        GuardAction::Pause if event.signal == GuardSignal::DiskFree as i32 => {
            command::Kind::CancelAttempt(mrl_proto::agent::v1::CancelAttempt {
                attempt: Some(attempt),
                request_id: id.clone(),
                grace_s: 0,
                reason: "GUARD".into(),
            })
        }
        GuardAction::Pause => command::Kind::PauseAttempt(mrl_proto::agent::v1::PauseAttempt {
            attempt: Some(attempt),
            request_id: id.clone(),
            deadline_s: deadline,
            reason: mrl_proto::worker::v1::PauseReason::Guard as i32,
        }),
        _ => return None,
    };
    Some(Command {
        command_id: id,
        kind: Some(kind),
    })
}

#[async_trait::async_trait]
impl AgentService for GuardService {
    fn name(&self) -> &'static str {
        "guard"
    }

    async fn run(&self, ctx: Arc<AgentContext>, shutdown: CancellationToken) -> Result<()> {
        let cfg = &ctx.config.guard;
        if !cfg.valid() {
            return Err(crate::AgentError::exec(
                "Guardian",
                "The memory, temperature or battery limits are outside the allowed range.",
            ));
        }
        let link = Link::of(&ctx)?;
        let mut tick = tokio::time::interval(Duration::from_millis(1500));
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        let inventory = ctx.inventory();
        let gpu_indices = Arc::new(
            inventory
                .gpus
                .into_iter()
                .map(|gpu| (gpu.uuid, gpu.index))
                .collect(),
        );
        let mut guards = HashMap::<_, AttemptGuard>::new();
        loop {
            tokio::select! {
                () = shutdown.cancelled() => return Ok(()),
                _ = tick.tick() => {}
            }
            let Some(attempts) = manager(&ctx) else {
                continue;
            };
            let running = attempts.running();
            let records: Vec<_> = running
                .into_iter()
                .filter_map(|a| {
                    let r = AttemptRecord::load(&ctx.state.job_dir(&a.attempt_id)).ok()??;
                    (r.spec.attempt.to_proto() == a
                        && r.exit.is_none()
                        && r.spec.trains()
                        && r.phase == AttemptPhase::Running as i32)
                        .then_some((a, r))
                })
                .collect();
            guards.retain(|id, _| records.iter().any(|(a, _)| &a.attempt_id == id));
            if records.is_empty() {
                continue;
            }
            let hardware = ctx.clone();
            let indices = Arc::clone(&gpu_indices);
            #[allow(unused_mut)]
            let Ok(mut sample) =
                tokio::task::spawn_blocking(move || sample(&hardware, &indices)).await
            else {
                continue;
            };
            let now = Instant::now();
            for (a, r) in records {
                let guard = guards.entry(a.attempt_id.clone()).or_default();
                let deadline = r.spec.job_spec["mrl_guard"]["emergency_deadline_seconds"]
                    .as_u64()
                    .filter(|n| r.spec.lease_s > 0 && (1..=3600).contains(n))
                    .unwrap_or(120) as u32;
                guard.update_sleep(&a, cfg.block_sleep && matches!(sample.power, Power::Ac));
                #[cfg(unix)]
                if r.spec.lease_s > 0
                    && r.adhoc_uploads.is_empty()
                    && sample.readings(&r, cfg).iter().any(|reading| {
                        reading.signal == GuardSignal::DiskFree && reading.value >= reading.soft
                    })
                {
                    let staging =
                        crate::attempts::runner::staging_dir(&ctx.state.job_dir(&a.attempt_id));
                    prune::committed_copies(&staging, &r.checkpoints);
                    sample.free_disk =
                        crate::hw::cpu::volume_of(ctx.state.root()).map(|(_, free)| free);
                }
                for reading in sample.readings(&r, cfg) {
                    #[cfg(target_os = "macos")]
                    if reading.signal == GuardSignal::HostMemory && reading.value >= reading.soft {
                        for worker in &r.workers {
                            lower_priority(&worker.identity);
                        }
                    }
                    guard.measure(&a, reading, now);
                }
                tokio::select! {
                    () = shutdown.cancelled() => return Ok(()),
                    () = guard.dispatch(&attempts, &link, deadline) => {}
                }
            }
        }
    }
}

// Lower only this attempt's live workers. Raising priority again can require
// elevated privileges, so leave the lower priority in place until they exit.
#[cfg(target_os = "macos")]
fn lower_priority(identity: &crate::attempts::record::ProcIdentity) {
    use rustix::process::{getpriority_process, setpriority_process, Pid};
    let crate::attempts::record::ProcIdentity::Pid { pid, .. } = identity else {
        return;
    };
    let Some(pid) = i32::try_from(*pid).ok().and_then(Pid::from_raw) else {
        return;
    };
    if identity.alive() && getpriority_process(Some(pid)).is_ok_and(|nice| nice < 10) {
        if let Err(e) = setpriority_process(Some(pid), 10) {
            eprintln!("mrl-agent: could not lower training priority: {e}");
        }
    }
}

struct Sample {
    gpus: Vec<crate::hw::GpuSample>,
    memory: crate::hw::cpu::MemoryInfo,
    pressure: Option<f64>,
    free_disk: Option<u64>,
    power: Power,
}

fn assigned_sample(
    indices: &HashMap<String, u32>,
    mut gpu: crate::hw::GpuSample,
) -> Option<crate::hw::GpuSample> {
    gpu.index = *indices.get(&gpu.uuid)?;
    Some(gpu)
}

fn sample(ctx: &AgentContext, indices: &HashMap<String, u32>) -> Sample {
    Sample {
        // The attempts runtime owns the hardware-event drain.
        gpus: ctx
            .hw
            .iter()
            .filter(|b| b.name() != "mps")
            .filter_map(|b| b.sample().ok())
            .flatten()
            .filter_map(|gpu| assigned_sample(indices, gpu))
            .collect(),
        memory: crate::hw::cpu::memory(),
        pressure: crate::hw::apple::memory_pressure(),
        free_disk: crate::hw::cpu::volume_of(ctx.state.root()).map(|(_, free)| free),
        power: power::power(),
    }
}

fn ratio(used: u64, total: u64) -> Option<f64> {
    (total > 0).then(|| used as f64 / total as f64)
}

pub(crate) fn host_pressure(
    mem: &crate::hw::cpu::MemoryInfo,
    pressure: Option<f64>,
) -> Option<f64> {
    let ram = ratio(
        mem.total_bytes.saturating_sub(mem.available_bytes),
        mem.total_bytes,
    );
    let fixed_swap = (!cfg!(target_os = "macos"))
        .then(|| ratio(mem.swap_used_bytes, mem.swap_total_bytes))
        .flatten();
    // macOS grows its swap file on demand. The share of that file in use is not a pressure reading.
    pressure.or_else(|| ram.into_iter().chain(fixed_swap).reduce(f64::max))
}

impl Sample {
    fn host_pressure(&self) -> Option<f64> {
        host_pressure(&self.memory, self.pressure)
    }

    fn readings(&self, r: &AttemptRecord, cfg: &GuardConfig) -> Vec<Reading> {
        let mut out = Vec::new();
        let (mut headroom, mut battery_pause) = (
            f64::from(cfg.memory_headroom_percent) / 100.0,
            cfg.battery_pause_percent,
        );
        if r.spec.lease_s > 0 {
            let launch = &r.spec.job_spec["mrl_guard"];
            if let Some(value) = launch["memory_headroom"]
                .as_f64()
                .filter(|v| (0.04..=0.35).contains(v))
            {
                headroom = value;
            }
            if let Some(value) = launch["battery_pause_percent"]
                .as_u64()
                .filter(|v| (15..=90).contains(v))
            {
                battery_pause = value as u32;
            }
            if let Some(value) = launch["run_memory_headroom"]
                .as_f64()
                .filter(|v| (0.04..=0.35).contains(v))
            {
                headroom = headroom.max(value);
            }
            if let Some(value) = launch["run_battery_pause_percent"]
                .as_u64()
                .filter(|v| (15..=90).contains(v))
            {
                battery_pause = battery_pause.max(value as u32);
            }
        }
        if let Some(usage) = self.host_pressure() {
            out.push(memory(GuardSignal::HostMemory, usage, headroom));
        }
        let assigned = self
            .gpus
            .iter()
            .filter(|g| r.spec.roles.iter().any(|role| role.gpus.contains(&g.index)));
        if let Some(usage) = assigned
            .clone()
            .filter_map(|g| {
                ratio(
                    g.memory_used_bytes,
                    g.memory_used_bytes.saturating_add(g.memory_free_bytes),
                )
            })
            .reduce(f64::max)
        {
            out.push(memory(GuardSignal::GpuMemory, usage, headroom));
        }
        let hard = f64::from(cfg.thermal_limit_c);
        if let Some(value) = assigned
            .filter_map(|g| {
                let temperature = g.temperature_c.map(f64::from);
                if g.thermal_throttling {
                    Some(temperature.unwrap_or(0.0).max(hard - 5.0))
                } else {
                    temperature
                }
            })
            .reduce(f64::max)
        {
            out.push(Reading {
                signal: GuardSignal::GpuTemperature,
                value,
                soft: hard - 5.0,
                hard,
                clear: hard - 9.0,
                dwell: Duration::from_secs(u64::from(cfg.thermal_pause_minutes) * 60),
                checkpoint: false,
            });
        }
        let last_size = r
            .checkpoints
            .values()
            .filter(|c| c.state == Some(mrl_proto::worker::v1::CommitState::Committed as i32))
            .max_by_key(|c| c.step)
            .map(|c| {
                c.files
                    .iter()
                    .fold(0u64, |sum, f| sum.saturating_add(f.size))
            });
        let resume_bytes = (r.spec.lease_s > 0)
            .then(|| r.spec.job_spec["mrl_guard"]["resume_checkpoint_bytes"].as_u64())
            .flatten();
        if let Some((free, bytes)) = self.free_disk.zip(
            last_size
                .filter(|s| *s > 0)
                .or(resume_bytes.filter(|s| *s > 0))
                .or_else(|| {
                    r.spec.job_spec["mrl_guard"]["first_checkpoint_bytes"]
                        .as_u64()
                        .filter(|n| r.spec.lease_s > 0 && *n > 0)
                }),
        ) {
            out.push(Reading {
                signal: GuardSignal::DiskFree,
                value: -(free as f64),
                soft: -(bytes as f64 * 2.0),
                hard: -(bytes as f64),
                clear: -(bytes as f64 * 2.2),
                dwell: Duration::ZERO,
                checkpoint: false,
            });
        }
        let battery = match self.power {
            Power::Ac => Some(0.0),
            Power::Battery(percent) => Some(101.0 - f64::from(percent.unwrap_or(100))),
            Power::Unknown => None,
        };
        if let Some(value) = battery {
            out.push(Reading {
                signal: GuardSignal::Battery,
                value,
                soft: 1.0,
                hard: 101.0 - f64::from(battery_pause),
                clear: 0.0,
                dwell: Duration::ZERO,
                checkpoint: false,
            });
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hw::{fake::FakeHw, HwBackend};

    #[cfg(target_os = "macos")]
    #[test]
    fn memory_pressure_lowers_only_the_recorded_worker_priority() {
        use crate::attempts::record::ProcIdentity;
        use rustix::process::{getpriority_process, Pid};
        let mut child = std::process::Command::new("/bin/sleep")
            .arg("5")
            .spawn()
            .unwrap();
        let pid = child.id();
        let nice = || getpriority_process(Pid::from_raw(pid as i32)).unwrap();
        let before = nice();
        lower_priority(&ProcIdentity::Pid { pid, start_time: 0 });
        assert_eq!(nice(), before);
        lower_priority(&ProcIdentity::of_pid(pid).unwrap());
        let after = nice();
        child.kill().unwrap();
        child.wait().unwrap();
        assert_eq!(after, before.max(10));
    }

    #[test]
    fn samples_use_inventory_indices_and_skip_unknown_devices() {
        let fake = FakeHw::with_gpus(1, "GPU from another backend", 4 << 30);
        let raw = fake.sample().unwrap().remove(0);
        assert_eq!(raw.index, 0);
        let inventory = HashMap::from([(raw.uuid.clone(), 1)]);
        assert_eq!(assigned_sample(&inventory, raw.clone()).unwrap().index, 1);
        assert!(assigned_sample(&HashMap::new(), raw).is_none());
    }

    #[test]
    fn stop_intent_survives_full_queue_and_restart_before_runner_ack() {
        use agent_message::Body;
        let dir = tempfile::tempdir().unwrap();
        let settings = crate::session::GatewaySettings {
            spool_max_entries: 1,
            ..Default::default()
        };
        let link = Link::open(dir.path(), &settings).unwrap();
        link.send_control(Body::AttemptStatus(Default::default()))
            .unwrap();
        assert!(link
            .send_control(Body::Reconcile(Default::default()))
            .is_err());
        let attempt = AttemptRef {
            job_id: "job".into(),
            attempt_id: "attempt".into(),
            fencing_epoch: 19,
        };
        let mut guard = AttemptGuard::default();
        guard.event(
            &attempt,
            GuardSignal::DiskFree,
            GuardLevel::Hard,
            GuardAction::Pause,
            1.,
            2.,
        );
        let pending = guard.pending.values_mut().next().unwrap();
        pending.save_stop(&link).unwrap();
        pending.save_stop(&link).unwrap();
        drop(link);
        // The process died without observing the result. Its next reconcile
        // cannot overtake the stop, even after a second replay.
        let mut spool =
            crate::spool::Spool::open(&dir.path().join("gateway/spool"), 4, 4096).unwrap();
        spool
            .push(Body::Reconcile(Default::default()))
            .unwrap()
            .unwrap();
        for _ in 0..2 {
            let (messages, _) = spool.pending(1, false).unwrap();
            assert_eq!(messages.len(), 2);
            let Some(Body::Guard(intent)) = &messages[0].body else {
                panic!("missing intent")
            };
            assert_eq!(intent.attempt.as_ref(), Some(&attempt));
            assert_eq!(intent.signal, GuardSignal::DiskFree as i32);
            assert_eq!(intent.message, "guard_stop_intent");
            assert!(matches!(messages[1].body, Some(Body::Reconcile(_))));
        }
    }

    #[test]
    fn p37_commands_preserve_deadline_fence_and_disk_stop() {
        let a = AttemptRef {
            job_id: "job".into(),
            attempt_id: "att".into(),
            fencing_epoch: 7,
        };
        for (signal, level, action) in [
            (
                GuardSignal::GpuMemory,
                GuardLevel::Soft,
                GuardAction::EmergencyCheckpoint,
            ),
            (GuardSignal::GpuMemory, GuardLevel::Hard, GuardAction::Pause),
            (GuardSignal::DiskFree, GuardLevel::Hard, GuardAction::Pause),
        ] {
            let mut g = AttemptGuard::default();
            g.event(&a, signal, level, action, 1.0, 1.0);
            let p = &g.pending[&(signal, level)];
            assert!(!p.issued);
            match command_for(&p.event, 37).unwrap().kind.unwrap() {
                command::Kind::CheckpointAttempt(c) => {
                    assert_eq!(level, GuardLevel::Soft);
                    assert_eq!(c.deadline_s, 37);
                    assert_eq!(c.attempt.as_ref(), Some(&a));
                }
                command::Kind::PauseAttempt(c) => {
                    assert_eq!(signal, GuardSignal::GpuMemory);
                    assert_eq!(c.reason, mrl_proto::worker::v1::PauseReason::Guard as i32);
                    assert_eq!(c.deadline_s, 37);
                    assert_eq!(c.attempt.as_ref(), Some(&a));
                }
                command::Kind::CancelAttempt(c) => {
                    assert_eq!(signal, GuardSignal::DiskFree);
                    assert_eq!(c.grace_s, 0);
                    assert_eq!(c.reason, "GUARD");
                    assert_eq!(c.attempt.as_ref(), Some(&a));
                }
                _ => panic!("unexpected guard command"),
            }
        }
    }

    #[test]
    fn p37_fake_gpu_ramps_request_checkpoint_before_pause() {
        let fake = FakeHw::with_gpus(1, "fake laptop", 4 * 1024 * 1024 * 1024);
        let a = AttemptRef {
            attempt_id: "fake".into(),
            ..AttemptRef::default()
        };
        let mut before = 0;
        for ramp in 0..100 {
            let mut guard = AttemptGuard::default();
            let start = Instant::now();
            for (tick, value) in (40 + ramp % 3..=100).step_by(1 + ramp % 5).enumerate() {
                fake.update_sample(0, |gpu| {
                    let total = 4 * 1024 * 1024 * 1024;
                    gpu.memory_used_bytes = total * value as u64 / 100;
                    gpu.memory_free_bytes = total - gpu.memory_used_bytes;
                });
                let readings = fake.sample().unwrap();
                let gpu = &readings[0];
                let usage = ratio(
                    gpu.memory_used_bytes,
                    gpu.memory_used_bytes + gpu.memory_free_bytes,
                )
                .unwrap();
                guard.measure(
                    &a,
                    memory(GuardSignal::GpuMemory, usage, 0.08),
                    start + Duration::from_millis(tick as u64 * 1500),
                );
                if guard
                    .pending
                    .contains_key(&(GuardSignal::GpuMemory, GuardLevel::Hard))
                {
                    if guard
                        .pending
                        .get(&(GuardSignal::GpuMemory, GuardLevel::Soft))
                        .is_some_and(|p| {
                            matches!(
                                command_for(&p.event, 37).and_then(|c| c.kind),
                                Some(command::Kind::CheckpointAttempt(_))
                            )
                        })
                    {
                        before += 1;
                    }
                    break;
                }
            }
        }
        println!("Emergency checkpoint command before hard threshold: {before}/100");
        assert!(before >= 99);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn apple_pressure_ignores_dynamic_swap_occupancy() {
        let sample = Sample {
            gpus: Vec::new(),
            memory: crate::hw::cpu::MemoryInfo {
                total_bytes: 100,
                available_bytes: 60,
                swap_total_bytes: 10,
                swap_used_bytes: 10,
            },
            pressure: Some(0.45),
            free_disk: None,
            power: Power::Unknown,
        };
        assert_eq!(sample.host_pressure(), Some(0.45));
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "requires the owner's Mac and the live Apple pressure backend"]
    fn p37_mac_live_pressure_input() {
        let pressure = crate::hw::apple::memory_pressure().unwrap();
        let total = crate::hw::cpu::memory().total_bytes;
        println!("Apple backend: {total} bytes unified memory, current pressure {pressure:.2}");
        assert!(total > 0);
        assert!((0.0..=1.0).contains(&pressure));
        let a = AttemptRef::default();
        let mut guard = AttemptGuard::default();
        let start = Instant::now();
        for (tick, sample) in (0..=100).enumerate() {
            guard.measure(
                &a,
                memory(GuardSignal::HostMemory, f64::from(sample) / 100.0, 0.08),
                start + Duration::from_millis(tick as u64 * 1500),
            );
        }
        assert!(guard
            .pending
            .contains_key(&(GuardSignal::HostMemory, GuardLevel::Soft)));
        assert!(guard
            .pending
            .contains_key(&(GuardSignal::HostMemory, GuardLevel::Hard)));
    }
}
