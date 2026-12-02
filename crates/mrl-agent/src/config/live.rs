//! Settings a running agent follows without a restart: where the core is.
//!
//! The desktop app keeps the core's gRPC port stable, but its HTTP port and launch secret
//! change at every launch, and it rewrites the local agent's settings file each time
//! (`[transfer] server_url`, `server_launch_secret_file`, `[gateway] server`). A running agent
//! re-reads that file:
//!
//! - the transfer client reads [`LiveSettings::current`] before each request, so the next
//!   download or upload (and every retry of one in flight) uses the new address;
//! - the gateway link waits on [`LiveSettings::gateway_changed`] while it is connected and
//!   re-dials as soon as `[gateway] server` or `transport` change. Attempts are not touched:
//!   they run in their own service, and CONTROL messages wait in the spool, as they do across
//!   any network drop.
//!
//! Every other setting still needs a restart. A file that can't be read or parsed keeps the
//! last good values (and is reported once), so a half-written file never breaks the link.

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use tokio_util::sync::CancellationToken;

use super::AgentConfig;
use crate::transports::TransportKind;

/// How often the gateway link looks at the file while connected.
pub const POLL: Duration = Duration::from_secs(1);

/// Reads closer together than this reuse the last read (many transfers start at once).
const REREAD_AFTER: Duration = Duration::from_millis(250);

/// The settings that may change while the agent runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinkSettings {
    /// `[transfer] server_url`.
    pub server_url: Option<String>,
    /// `[transfer] server_launch_secret_file`.
    pub server_launch_secret_file: Option<PathBuf>,
    /// `[gateway] server`.
    pub gateway_server: Option<String>,
    /// `[gateway] transport`.
    pub gateway_transport: TransportKind,
}

impl LinkSettings {
    /// The values in `config`.
    pub fn of(config: &AgentConfig) -> Self {
        Self {
            server_url: config.transfer.server_url.clone(),
            server_launch_secret_file: config.transfer.server_launch_secret_file.clone(),
            gateway_server: config.gateway.server.clone(),
            gateway_transport: config.gateway.transport,
        }
    }

    fn gateway(&self) -> (&Option<String>, TransportKind) {
        (&self.gateway_server, self.gateway_transport)
    }
}

#[derive(Debug)]
struct Seen {
    /// The file's bytes at the last read (`None`: not read yet, or missing).
    text: Option<Vec<u8>>,
    /// The values from the last good read.
    settings: LinkSettings,
    /// When the file was last read.
    read_at: Option<Instant>,
}

/// One agent's view of its settings file.
#[derive(Debug)]
pub struct LiveSettings {
    file: Option<PathBuf>,
    seen: Mutex<Seen>,
}

impl LiveSettings {
    /// Follows `file`, starting from `initial` (what the agent was started with). Without a
    /// file the values never change.
    pub fn new(file: Option<PathBuf>, initial: LinkSettings) -> Self {
        Self {
            file,
            seen: Mutex::new(Seen {
                text: None,
                settings: initial,
                read_at: None,
            }),
        }
    }

    /// Follows the file `config` was loaded from ([`AgentConfig::source`]).
    pub fn of(config: &AgentConfig) -> Self {
        Self::new(config.source.clone(), LinkSettings::of(config))
    }

    /// The file followed, if any.
    pub fn file(&self) -> Option<&Path> {
        self.file.as_deref()
    }

    /// The values now: the file is read again when the last read is older than 250 ms.
    pub fn current(&self) -> LinkSettings {
        self.read(false)
    }

    /// The values now, reading the file whatever the last read's age.
    pub fn refresh(&self) -> LinkSettings {
        self.read(true)
    }

    fn read(&self, force: bool) -> LinkSettings {
        let mut seen = self
            .seen
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(file) = &self.file else {
            return seen.settings.clone();
        };
        if !force && seen.read_at.is_some_and(|t| t.elapsed() < REREAD_AFTER) {
            return seen.settings.clone();
        }
        seen.read_at = Some(Instant::now());
        // A missing file keeps the last values: the app replaces it with a rename.
        let Ok(text) = std::fs::read(file) else {
            return seen.settings.clone();
        };
        if seen.text.as_deref() == Some(text.as_slice()) {
            return seen.settings.clone();
        }
        let parsed = std::str::from_utf8(&text)
            .map_err(|_| crate::AgentError::Config {
                path: file.clone(),
                reason: "the file is not UTF-8 text".into(),
            })
            .and_then(|t| AgentConfig::parse(t, file))
            .and_then(|c| c.validate(file).map(|()| c));
        match parsed {
            Ok(c) => {
                let next = LinkSettings::of(&c);
                if next != seen.settings {
                    eprintln!(
                        "mrl-agent: {} changed; using its new link to the core",
                        file.display()
                    );
                }
                seen.settings = next;
            }
            Err(e) => eprintln!(
                "mrl-agent: {}; keeping the link settings read before",
                e.explain()
            ),
        }
        seen.text = Some(text);
        seen.settings.clone()
    }

    /// Waits until `[gateway] server` or `transport` differ from `from` (true), or `stop` is
    /// cancelled (false). Looks every [`POLL`].
    pub async fn gateway_changed(&self, from: &LinkSettings, stop: &CancellationToken) -> bool {
        loop {
            if self.refresh().gateway() != from.gateway() {
                return true;
            }
            tokio::select! {
                () = stop.cancelled() => return false,
                () = tokio::time::sleep(POLL) => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(path: &Path, text: &str) {
        // As the desktop app does: a new file renamed over the old one.
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, text).unwrap();
        std::fs::rename(&tmp, path).unwrap();
    }

    fn settings(dir: &Path, body: &str) -> String {
        format!(
            "state_dir = {:?}\n{body}",
            dir.join("state").to_string_lossy()
        )
    }

    #[test]
    fn a_changed_file_is_followed_and_a_broken_one_keeps_the_last_values() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("agent.toml");
        write(
            &file,
            &settings(
                dir.path(),
                "[transfer]\nserver_url = \"http://127.0.0.1:1000\"\n",
            ),
        );
        let (cfg, _) = AgentConfig::load(Some(&file)).unwrap();
        let live = LiveSettings::of(&cfg);
        assert_eq!(live.file(), Some(file.as_path()));
        assert_eq!(
            live.current().server_url.as_deref(),
            Some("http://127.0.0.1:1000")
        );

        write(
            &file,
            &settings(
                dir.path(),
                "[transfer]\nserver_url = \"http://127.0.0.1:2000\"\n[gateway]\nserver = \"127.0.0.1:9443\"\n",
            ),
        );
        let now = live.refresh();
        assert_eq!(now.server_url.as_deref(), Some("http://127.0.0.1:2000"));
        assert_eq!(now.gateway_server.as_deref(), Some("127.0.0.1:9443"));

        // Half written, then gone: the last good values stay.
        write(&file, "[transfer\nserver_url = ");
        assert_eq!(live.refresh(), now);
        std::fs::remove_file(&file).unwrap();
        assert_eq!(live.refresh(), now);
        // Unknown keys are refused like at start.
        write(&file, &settings(dir.path(), "colour = 1\n"));
        assert_eq!(live.refresh(), now);
    }

    #[test]
    fn without_a_file_nothing_changes() {
        let cfg = AgentConfig::default();
        let live = LiveSettings::new(None, LinkSettings::of(&cfg));
        assert_eq!(live.refresh(), LinkSettings::of(&cfg));
    }

    #[tokio::test]
    async fn the_gateway_wait_ends_on_a_new_server_or_on_stop() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("agent.toml");
        write(
            &file,
            &settings(dir.path(), "[gateway]\nserver = \"127.0.0.1:9443\"\n"),
        );
        let (cfg, _) = AgentConfig::load(Some(&file)).unwrap();
        let live = std::sync::Arc::new(LiveSettings::of(&cfg));
        let start = live.current();

        let stop = CancellationToken::new();
        let s = stop.clone();
        let l = live.clone();
        let from = start.clone();
        let wait = tokio::spawn(async move { l.gateway_changed(&from, &s).await });
        // A transfer-only change does not end the wait.
        write(
            &file,
            &settings(
                dir.path(),
                "[transfer]\nserver_url = \"http://127.0.0.1:2000\"\n[gateway]\nserver = \"127.0.0.1:9443\"\n",
            ),
        );
        tokio::time::sleep(POLL * 2).await;
        assert!(!wait.is_finished());
        write(
            &file,
            &settings(dir.path(), "[gateway]\nserver = \"127.0.0.1:9555\"\n"),
        );
        assert!(tokio::time::timeout(POLL * 5, wait).await.unwrap().unwrap());

        stop.cancel();
        assert!(!live.gateway_changed(&live.current(), &stop).await);
    }
}
