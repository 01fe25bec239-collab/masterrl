//! Limits for calls the core makes itself (connection tests, custom-command labelling):
//! requests per minute and at once per provider ([`Gate`]), identical calls answered once
//! ([`Cache`], single-flight: concurrent identical calls share one request) and a spending
//! cap per job ([`Spend`]). Jobs on connected machines apply the same limits in the Python
//! client (`mrl_runtime.providers`); one labelling or generation job per provider runs at a
//! time, so these limits hold per provider.

use super::connect::{Answer, CallError};
use super::spec::Limits;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, VecDeque};
use std::future::Future;
use std::sync::{Arc, LazyLock, Mutex};
use std::time::Duration;
use tokio::sync::{OnceCell, OwnedSemaphorePermit, Semaphore};
use tokio::time::Instant;
use uuid::Uuid;

/// Requests per minute and at once for one provider.
pub struct Gate {
    per_minute: u32,
    at_once: Arc<Semaphore>,
    sent: Mutex<VecDeque<Instant>>,
    limits: Limits,
}

/// Holding one of the provider's request slots.
pub struct Slot(#[allow(dead_code)] OwnedSemaphorePermit);

static GATES: LazyLock<Mutex<HashMap<Uuid, Arc<Gate>>>> = LazyLock::new(Default::default);

impl Gate {
    /// A gate for `limits`.
    pub fn new(limits: &Limits) -> Self {
        Self {
            per_minute: limits.requests_per_minute.max(1),
            at_once: Arc::new(Semaphore::new(limits.max_concurrency.max(1) as usize)),
            sent: Mutex::new(VecDeque::new()),
            limits: limits.clone(),
        }
    }

    /// The process-wide gate of `provider` (a new one when its limits changed).
    pub fn of(provider: Uuid, limits: &Limits) -> Arc<Self> {
        let mut all = GATES
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let g = all
            .entry(provider)
            .or_insert_with(|| Arc::new(Self::new(limits)));
        if g.limits != *limits {
            *g = Arc::new(Self::new(limits));
        }
        g.clone()
    }

    /// Waits for a free slot and room in the last minute's budget, up to `wait`.
    pub async fn acquire(&self, wait: Duration) -> Result<Slot, CallError> {
        let deadline = Instant::now() + wait;
        let busy = || {
            CallError::Limit(format!(
                "The provider's limit of {} requests per minute was reached.",
                self.per_minute
            ))
        };
        let permit = tokio::time::timeout(wait, self.at_once.clone().acquire_owned())
            .await
            .map_err(|_| busy())?
            .map_err(|_| busy())?;
        loop {
            let pause = {
                let mut sent = self
                    .sent
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let now = Instant::now();
                while sent
                    .front()
                    .is_some_and(|t| now.duration_since(*t) >= Duration::from_secs(60))
                {
                    sent.pop_front();
                }
                if sent.len() < self.per_minute as usize {
                    sent.push_back(now);
                    None
                } else {
                    sent.front()
                        .map(|t| Duration::from_secs(60).saturating_sub(now.duration_since(*t)))
                }
            };
            match pause {
                None => return Ok(Slot(permit)),
                Some(p) if Instant::now() + p <= deadline => tokio::time::sleep(p).await,
                Some(_) => return Err(busy()),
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
