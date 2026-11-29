//! Optional mirroring of evaluation results to MLflow or Weights & Biases (P32). Off by
//! default: nothing is sent unless `[mirror] enabled = true` and a target is listed.
//!
//! ```toml
//! [mirror]
//! enabled = true
//! [[mirror.targets]]
//! name = "team-mlflow"
//! kind = "mlflow"                       # or "wandb"
//! url = "https://mlflow.example.com"
//! org_id = "org_…"                      # whose evaluations are sent
//! secret_id = "sec_…"                   # optional: a secret of that org allowing `experiment_mirror`
//! project = "masterrl"                  # MLflow experiment prefix, or the W&B project
//! # entity = "my-team"                  # W&B only
//! ```
//!
//! A background task (one leader per database) sends each READY evaluation of the target's
//! org once: its suite, subject and every result with its 95% interval
//! ([`deliver::payload`]). Deliveries are recorded in `mirror_deliveries`; a failed one is
//! retried with backoff up to [`MAX_ATTEMPTS`] times, and a sent one never again (MLflow runs
//! are also found by their `masterrl.evaluation_id` tag, W&B runs are upserted by name, so a
//! repeat after a crash doesn't make a second run). Every call goes through [`guard`]: https
//! only, no redirects, and no private, loopback or link-local addresses unless the target sets
//! `allow_private_network` (a self-hosted server on the same network).
//!
//! Tokens come from the P19 secret store through `SecretResolver` (use `experiment_mirror`).
//! Background tasks don't see the server's seams, so the store is remembered the first time
//! an Evaluation Lab route is served ([`remember`]); deliveries needing a stored secret wait
//! until then.

pub mod deliver;
pub mod guard;

use crate::app::{ServerModule, Task};
use crate::config::Role;
use crate::db::{Db, LeaderElection};
use crate::seams::SecretStore;
use mrl_domain::ids::{OrgId, SecretId};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::{Arc, LazyLock, RwLock};
use std::time::Duration;

/// Attempts before a delivery is given up (it stays FAILED with its reason).
pub const MAX_ATTEMPTS: i32 = 8;
/// How often the task looks for evaluations to send.
pub const EVERY: Duration = Duration::from_secs(30);
/// The secret use a mirror token must allow.
pub const SECRET_USE: &str = "experiment_mirror";

/// Where results go.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    /// An MLflow tracking server (REST API 2.0).
    Mlflow,
    /// Weights & Biases (its GraphQL API).
    Wandb,
}

/// One `[[mirror.targets]]` entry.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Target {
    /// Short name, used in `mirror_deliveries` (lowercase letters, digits and dashes).
    pub name: String,
    /// `mlflow` or `wandb`.
    pub kind: Kind,
    /// The server, like `https://mlflow.example.com` or `https://api.wandb.ai`.
    pub url: String,
    /// The org whose evaluations are sent, `org_…`.
    pub org_id: String,
    /// A secret of that org holding the token (allowing `experiment_mirror`).
    #[serde(default)]
    pub secret_id: Option<String>,
    /// MLflow: experiment name prefix (default `masterrl`). W&B: the project.
    #[serde(default)]
    pub project: Option<String>,
    /// W&B: the entity (team or user).
    #[serde(default)]
    pub entity: Option<String>,
    /// Allow http and private or loopback addresses (a server on your own network).
    #[serde(default)]
    pub allow_private_network: bool,
}

/// `[mirror]` settings.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields, default)]
pub struct MirrorConfig {
    /// Send anything at all (default false).
    pub enabled: bool,
    /// Where to send.
    pub targets: Vec<Target>,
}

fn is_name(s: &str) -> bool {
    let b = s.as_bytes();
    (1..=40).contains(&b.len())
        && b.iter()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || *c == b'-')
        && b[0] != b'-'
        && b[b.len() - 1] != b'-'
}

impl MirrorConfig {
    /// Problems with the settings, as `mirror.…: what to change`.
    pub fn problems(&self) -> Vec<String> {
        let mut out = Vec::new();
        let mut names = std::collections::HashSet::new();
        for (i, t) in self.targets.iter().enumerate() {
            let at = format!("mirror.targets[{i}]");
            if !is_name(&t.name) {
                out.push(format!(
                    "{at}.name: use 1–40 lowercase letters, digits and dashes"
                ));
            }
            if !names.insert(t.name.as_str()) {
                out.push(format!("{at}.name: `{}` is used twice", t.name));
            }
            match url::Url::parse(&t.url) {
                Ok(u)
                    if u.scheme() == "https"
                        || (u.scheme() == "http" && t.allow_private_network) =>
                {
                    if u.host_str().is_none() || !u.username().is_empty() || u.password().is_some()
                    {
                        out.push(format!("{at}.url: give a host, without a user or password"));
                    }
                }
                Ok(_) => out.push(format!(
                    "{at}.url: use https (http only with allow_private_network = true)"
                )),
                Err(e) => out.push(format!("{at}.url: {e}")),
            }
            if t.org_id.parse::<OrgId>().is_err() {
                out.push(format!("{at}.org_id: use an org id, `org_…`"));
            }
            if t.secret_id
                .as_ref()
                .is_some_and(|s| s.parse::<SecretId>().is_err())
            {
                out.push(format!("{at}.secret_id: use a secret id, `sec_…`"));
            }
            if t.kind == Kind::Wandb && (t.entity.is_none() || t.project.is_none()) {
                out.push(format!(
                    "{at}: Weights & Biases needs `entity` and `project`"
                ));
            }
            for (field, v) in [("project", &t.project), ("entity", &t.entity)] {
                if v.as_ref()
                    .is_some_and(|v| v.is_empty() || v.len() > 128 || v.contains(['/', '\0']))
                {
                    out.push(format!("{at}.{field}: use 1–128 characters without `/`"));
                }
            }
        }
        out
    }
}

static STORES: LazyLock<RwLock<HashMap<String, Arc<dyn SecretStore>>>> =
    LazyLock::new(Default::default);

fn key(db: &Db) -> String {
    let o = db.pool().connect_options();
    format!(
        "{}:{}/{}",
        o.get_host(),
        o.get_port(),
        o.get_database().unwrap_or_default()
    )
}

/// Remembers the server's secret store for `db` (called by Evaluation Lab handlers).
pub fn remember(db: &Db, store: Option<&Arc<dyn SecretStore>>) {
    let Some(store) = store else { return };
    let k = key(db);
    let known = STORES
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains_key(&k);
    if !known {
        STORES
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(k, store.clone());
    }
}

/// The remembered secret store for `db`.
pub fn store_for(db: &Db) -> Option<Arc<dyn SecretStore>> {
    STORES
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&key(db))
        .cloned()
}

/// The `mirror` module: only a background task, and only when enabled.
pub struct MirrorModule {
    db: Db,
    config: MirrorConfig,
    mode: crate::config::Mode,
}

impl MirrorModule {
    /// The module for this build.
    pub fn new(db: Db, config: &crate::Config) -> Self {
        Self {
            db,
            config: config.mirror.clone(),
            mode: config.server.mode,
        }
    }
}

impl ServerModule for MirrorModule {
    fn name(&self) -> &'static str {
        "mirror"
    }

    fn background_tasks(&self) -> Vec<Task> {
        if !self.config.enabled || self.config.targets.is_empty() {
            return Vec::new();
        }
        let (db, config, mode) = (self.db.clone(), self.config.clone(), self.mode);
        vec![Task::new(
            "evals.mirror",
            Role::Background,
            move |cancel| async move {
                let election = LeaderElection::new(db.clone(), "evals-mirror", EVERY);
                election
                    .run(cancel, |lead| {
                        let (db, config) = (db.clone(), config.clone());
                        async move {
                            let sender = deliver::Sender::new(db.clone(), mode);
                            loop {
                                for t in &config.targets {
                                    match sender.pass(t).await {
                                        Ok(n) if n > 0 => tracing::info!(target = %t.name, sent = n, "mirrored evaluations"),
                                        Ok(_) => {}
                                        Err(e) => tracing::warn!(target = %t.name, error = %e, "mirror pass failed; trying again later"),
                                    }
                                }
                                tokio::select! {
                                    () = lead.cancelled() => return Ok(()),
                                    () = tokio::time::sleep(EVERY) => {}
                                }
                            }
                        }
                    })
                    .await;
                Ok(())
            },
        )]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn target() -> Target {
        Target {
            name: "team-mlflow".into(),
            kind: Kind::Mlflow,
            url: "https://mlflow.example.com".into(),
            org_id: OrgId::new().to_string(),
            secret_id: None,
            project: None,
            entity: None,
            allow_private_network: false,
        }
    }

    #[test]
    fn mirroring_is_off_by_default_and_targets_are_checked() {
        let c = MirrorConfig::default();
        assert!(!c.enabled && c.targets.is_empty() && c.problems().is_empty());
        let good = MirrorConfig {
            enabled: true,
            targets: vec![target()],
        };
        assert!(good.problems().is_empty(), "{:?}", good.problems());
        let mut http = target();
        http.url = "http://10.0.0.5:5000".into();
        let mut wandb = target();
        wandb.name = "Bad Name".into();
        wandb.kind = Kind::Wandb;
        wandb.org_id = "nope".into();
        let bad = MirrorConfig {
            enabled: true,
            targets: vec![http.clone(), wandb, target()],
        };
        let p = bad.problems().join("\n");
        for needle in [
            "targets[0].url",
            "targets[1].name",
            "targets[1].org_id",
            "targets[1]: Weights",
            "used twice",
        ] {
            assert!(p.contains(needle), "{needle} in {p}");
        }
        http.allow_private_network = true;
        assert!(MirrorConfig {
            enabled: true,
            targets: vec![http]
        }
        .problems()
        .is_empty());
    }
}
