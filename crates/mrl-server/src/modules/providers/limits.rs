//! Limits for calls the core makes itself (connection tests, custom-command labelling):
//! requests per minute and at once per provider ([`Gate`]), identical calls answered once
//! ([`Cache`], single-flight: concurrent identical calls share one request) and a spending
//! cap per job ([`Spend`]). Jobs on connected machines apply the same limits in the Python
//! client and request admission for every HTTP attempt through the agent.

use super::connect::{Answer, CallError};
use super::spec::Limits;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, VecDeque};
use std::future::Future;
use std::sync::{Arc, LazyLock, Mutex};
use std::time::Duration;
use tokio::sync::{Notify, OnceCell};
use tokio::time::Instant;
use uuid::Uuid;

/// Requests per minute and at once for one provider.
pub struct Gate {
    state: Mutex<GateState>,
    changed: Notify,
}

struct GateState {
    per_minute: usize,
    max_concurrency: usize,
    in_flight: usize,
    sent: VecDeque<Instant>,
    revision: Option<i64>,
}

/// Holding one of the provider's request slots.
pub struct Slot<'a>(&'a Gate);

impl Drop for Slot<'_> {
    fn drop(&mut self) {
        self.0.state().in_flight -= 1;
        self.0.changed.notify_waiters();
    }
}

static GATES: LazyLock<Mutex<HashMap<Uuid, Arc<Gate>>>> = LazyLock::new(Default::default);

impl Gate {
    /// A gate for `limits`.
    pub fn new(limits: &Limits) -> Self {
        Self {
            state: Mutex::new(GateState {
                per_minute: limits.requests_per_minute.max(1) as usize,
                max_concurrency: limits.max_concurrency.max(1) as usize,
                in_flight: 0,
                sent: VecDeque::new(),
                revision: None,
            }),
            changed: Notify::new(),
        }
    }

    fn state(&self) -> std::sync::MutexGuard<'_, GateState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Apply the latest settings without losing active requests or minute history.
    pub fn of(provider: Uuid, limits: &Limits, revision: i64) -> Arc<Self> {
        let gate = GATES
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entry(provider)
            .or_insert_with(|| Arc::new(Self::new(limits)))
            .clone();
        {
            let mut state = gate.state();
            if state.revision.is_none_or(|old| old < revision) {
                state.revision = Some(revision);
                state.per_minute = limits.requests_per_minute.max(1) as usize;
                state.max_concurrency = limits.max_concurrency.max(1) as usize;
                gate.changed.notify_waiters();
            }
        }
        gate
    }

    /// Waits for a free slot and room in the last minute's budget, up to `wait`.
    pub async fn acquire(&self, wait: Duration) -> Result<Slot<'_>, CallError> {
        const MINUTE: Duration = Duration::from_secs(60);
        let deadline = Instant::now() + wait;
        loop {
            let changed = self.changed.notified();
            let (wake_at, busy) = {
                let mut state = self.state();
                let now = Instant::now();
                while state
                    .sent
                    .front()
                    .is_some_and(|t| now.duration_since(*t) >= MINUTE)
                {
                    state.sent.pop_front();
                }
                if state.sent.len() >= state.per_minute {
                    let oldest = state.sent[state.sent.len() - state.per_minute];
                    (
                        deadline.min(oldest + MINUTE),
                        CallError::Limit(format!(
                            "The provider's limit of {} requests per minute was reached.",
                            state.per_minute
                        )),
                    )
                } else if state.in_flight >= state.max_concurrency {
                    (
                        deadline,
                        CallError::Limit("Too many calls are using this provider.".into()),
                    )
                } else {
                    state.sent.push_back(now);
                    state.in_flight += 1;
                    return Ok(Slot(self));
                }
            };
            if Instant::now() >= deadline {
                return Err(busy);
            }
            tokio::select! {
                () = changed => {},
                () = tokio::time::sleep_until(wake_at) => {},
            }
        }
    }
}

/// Identical calls answered once. Failed calls are not kept.
#[derive(Default)]
pub struct Cache {
    entries: Mutex<HashMap<String, Arc<OnceCell<Answer>>>>,
}

impl Cache {
    /// The cache key of a call: SHA-256 over the provider and the exact request.
    pub fn key(provider: Uuid, model: &str, prompt: &str, max_tokens: u32) -> String {
        let mut h = Sha256::new();
        for part in [
            provider.to_string().as_bytes(),
            model.as_bytes(),
            prompt.as_bytes(),
            max_tokens.to_string().as_bytes(),
        ] {
            h.update((part.len() as u64).to_le_bytes());
            h.update(part);
        }
        crate::modules::datasets::store::hex(&h.finalize())
    }

    /// Only calls against the same command configuration and revision can share a result.
    pub(crate) async fn command<F, Fut>(
        &self,
        provider: &super::api::Row,
        prompt: &str,
        tokens: u32,
        call: F,
    ) -> Result<Answer, CallError>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<Answer, CallError>>,
    {
        if !provider.limits.cache {
            return call().await;
        }
        let model = serde_json::json!([provider.limits_revision, provider.model, provider.command])
            .to_string();
        let key = Self::key(provider.id, &model, prompt, tokens);
        self.get_or_call(&key, call).await.map(|(answer, _)| answer)
    }

    /// The answer for `key`: from the cache, or from `call` (concurrent callers with the same
    /// key wait for one call). The second value is true when it came from the cache.
    pub async fn get_or_call<F, Fut>(&self, key: &str, call: F) -> Result<(Answer, bool), CallError>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<Answer, CallError>>,
    {
        let cell = {
            let mut e = self
                .entries
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            e.entry(key.to_owned()).or_default().clone()
        };
        let mut fresh = false;
        let answer = cell
            .get_or_try_init(|| {
                fresh = true;
                call()
            })
            .await?;
        Ok((answer.clone(), !fresh))
    }
}

/// Spending of one job against the provider's cap.
#[derive(Debug)]
pub struct Spend {
    cap: Option<f64>,
    price_in: f64,
    price_out: f64,
    spent: Mutex<f64>,
}

impl Spend {
    /// The cap and prices of `limits`.
    pub fn new(limits: &Limits) -> Self {
        Self {
            cap: limits.max_spend_usd_per_job,
            price_in: limits.price_in_per_mtok.unwrap_or(0.0),
            price_out: limits.price_out_per_mtok.unwrap_or(0.0),
            spent: Mutex::new(0.0),
        }
    }

    /// Refuses a new call once the cap is reached.
    pub fn check(&self) -> Result<(), CallError> {
        let spent = *self
            .spent
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match self.cap {
            Some(cap) if spent >= cap => Err(CallError::Limit(format!(
                "This job reached the provider's spending cap of {cap:.2} US dollars."
            ))),
            _ => Ok(()),
        }
    }

    /// Adds what `a` cost (when the provider reported its tokens).
    pub fn add(&self, a: &Answer) {
        let cost = a.tokens_in.unwrap_or(0) as f64 * self.price_in / 1e6
            + a.tokens_out.unwrap_or(0) as f64 * self.price_out / 1e6;
        *self
            .spent
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) += cost;
    }

    /// US dollars spent so far.
    pub fn spent(&self) -> f64 {
        *self
            .spent
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn answer(t: &str) -> Answer {
        Answer {
            text: t.into(),
            tokens_in: Some(1_000_000),
            tokens_out: Some(500_000),
        }
    }

    #[tokio::test]
    async fn concurrent_identical_calls_make_one_request() {
        let cache = Arc::new(Cache::default());
        let calls = Arc::new(AtomicUsize::new(0));
        let key = Cache::key(Uuid::nil(), "m", "same prompt", 8);
        let mut tasks = Vec::new();
        for _ in 0..32 {
            let (cache, calls, key) = (cache.clone(), calls.clone(), key.clone());
            tasks.push(tokio::spawn(async move {
                cache
                    .get_or_call(&key, || async {
                        calls.fetch_add(1, Ordering::SeqCst);
                        tokio::time::sleep(Duration::from_millis(20)).await;
                        Ok(answer("A"))
                    })
                    .await
            }));
        }
        let mut cached = 0;
        for t in tasks {
            let (a, hit) = t.await.unwrap().unwrap();
            assert_eq!(a.text, "A");
            cached += usize::from(hit);
        }
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(cached, 31);
        assert_ne!(key, Cache::key(Uuid::nil(), "m", "other prompt", 8));
    }

    #[tokio::test]
    async fn command_cache_respects_opt_out_revision_and_argv() {
        use super::super::api::Row;
        use super::super::command::Runner;
        let now = time::OffsetDateTime::now_utc();
        let mut row = Row {
            id: Uuid::now_v7(),
            org_id: Uuid::nil(),
            project_id: Uuid::nil(),
            name: "judge".into(),
            display_name: None,
            kind: "custom_command".into(),
            server: None,
            base_url: None,
            model: "m".into(),
            model_version_id: None,
            secret_id: None,
            open_weight: true,
            terms_url: None,
            limits: sqlx::types::Json(Limits::default()),
            command: Some(sqlx::types::Json(
                serde_json::from_value(serde_json::json!({"program":"/judge"})).unwrap(),
            )),
            created_by: "test".into(),
            created_at: now,
            updated_at: now,
            limits_revision: 0,
        };
        let calls = AtomicUsize::new(0);
        let call = || async {
            let n = calls.fetch_add(1, Ordering::SeqCst);
            Ok(answer(&n.to_string()))
        };
        let cache = Cache::default();
        for expected in ["0", "0"] {
            assert_eq!(
                cache.command(&row, "prompt", 8, call).await.unwrap().text,
                expected
            );
        }
        row.limits_revision += 1;
        assert_eq!(
            cache.command(&row, "prompt", 8, call).await.unwrap().text,
            "1"
        );
        row.command.as_mut().unwrap().args.push("--new".into());
        assert_eq!(
            cache.command(&row, "prompt", 8, call).await.unwrap().text,
            "2"
        );
        row.command.as_mut().unwrap().program = "/other".into();
        assert_eq!(
            cache.command(&row, "prompt", 8, call).await.unwrap().text,
            "3"
        );
        row.limits.cache = false;
        for expected in ["4", "5"] {
            assert_eq!(
                cache.command(&row, "prompt", 8, call).await.unwrap().text,
                expected
            );
        }
        let cmd = row.command.as_ref().unwrap();
        assert_eq!(Runner::bounded_template(cmd, 1).timeout_seconds, 1);
        assert_eq!(
            Runner::bounded_template(cmd, 120).timeout_seconds,
            cmd.timeout_seconds
        );
    }

    #[tokio::test]
    async fn failed_calls_are_not_cached() {
        let cache = Cache::default();
        let r = cache
            .get_or_call("k", || async { Err(CallError::Network("down".into())) })
            .await;
        assert!(r.is_err());
        let (a, hit) = cache
            .get_or_call("k", || async { Ok(answer("B")) })
            .await
            .unwrap();
        assert_eq!((a.text.as_str(), hit), ("B", false));
    }

    #[tokio::test(start_paused = true)]
    async fn the_minute_budget_and_concurrency_hold_under_load() {
        let limits = Limits {
            requests_per_minute: 5,
            max_concurrency: 2,
            ..Limits::default()
        };
        let gate = Arc::new(Gate::new(&limits));
        let live = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let started = Instant::now();
        let mut tasks = Vec::new();
        for _ in 0..12 {
            let (gate, live, peak) = (gate.clone(), live.clone(), peak.clone());
            tasks.push(tokio::spawn(async move {
                let _slot = gate.acquire(Duration::from_secs(600)).await.unwrap();
                let n = live.fetch_add(1, Ordering::SeqCst) + 1;
                peak.fetch_max(n, Ordering::SeqCst);
                tokio::time::sleep(Duration::from_millis(10)).await;
                live.fetch_sub(1, Ordering::SeqCst);
                Instant::now()
            }));
        }
        let mut done = Vec::new();
        for t in tasks {
            done.push(t.await.unwrap().duration_since(started));
        }
        done.sort();
        assert!(peak.load(Ordering::SeqCst) <= 2);
        // 12 requests at 5 a minute: the 6th waits a minute, the 11th two.
        assert!(done[4] < Duration::from_secs(60));
        assert!(done[5] >= Duration::from_secs(60));
        assert!(done[10] >= Duration::from_secs(120));
        let refused = Gate::new(&Limits {
            requests_per_minute: 1,
            ..Limits::default()
        });
        refused.acquire(Duration::from_secs(1)).await.unwrap();
        assert!(matches!(
            refused.acquire(Duration::from_secs(1)).await,
            Err(CallError::Limit(_))
        ));
    }

    #[tokio::test(start_paused = true)]
    async fn settings_edits_preserve_rate_and_active_slots() {
        let id = Uuid::now_v7();
        let before = 0;
        let mut limits = Limits {
            requests_per_minute: 2,
            max_concurrency: 1,
            ..Limits::default()
        };
        let original = Gate::of(id, &limits, before);
        let active = original.acquire(Duration::ZERO).await.unwrap();
        limits.cache = !limits.cache;
        let updated = Gate::of(id, &limits, before + 1);
        assert!(updated.acquire(Duration::ZERO).await.is_err());
        drop(active);
        drop(updated.acquire(Duration::ZERO).await.unwrap());
        assert!(updated.acquire(Duration::ZERO).await.is_err());
        tokio::time::advance(Duration::from_secs(60)).await;
        assert!(updated.acquire(Duration::ZERO).await.is_ok());
    }

    #[test]
    fn spending_stops_at_the_cap() {
        let s = Spend::new(&Limits {
            max_spend_usd_per_job: Some(2.0),
            price_in_per_mtok: Some(1.0),
            price_out_per_mtok: Some(2.0),
            ..Limits::default()
        });
        s.check().unwrap();
        s.add(&answer("x")); // 1.0 + 1.0
        assert!((s.spent() - 2.0).abs() < 1e-9);
        assert!(matches!(s.check(), Err(CallError::Limit(_))));
        let free = Spend::new(&Limits::default());
        free.add(&answer("x"));
        free.check().unwrap();
    }
}
