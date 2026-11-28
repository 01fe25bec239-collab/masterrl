//! Local crash reports (Doc 22 §14): a panic hook that writes one redacted JSON report per
//! crash to this computer. Nothing is uploaded; the desktop app lists the reports and lets the
//! person copy one or open a GitHub issue with it.
//!
//! The same file serves the agent and the core (`mrl-server/src/crash.rs` includes it).
//!
//! Reports contain build metadata and the source line. Panic payloads can contain arbitrary
//! user data, so they are excluded from reports.
//!
//! Reports go to `$MRL_CRASH_DIR` (the desktop app sets it), else the per-account app data
//! folder plus `crash-reports`. The newest [`KEEP`] reports per program are kept.

use std::path::{Path, PathBuf};

/// Environment variable naming the report folder.
pub const DIR_ENV: &str = "MRL_CRASH_DIR";
/// Report format tag.
pub const SCHEMA: &str = "mrl-crash/v1";
/// Reports kept per program.
pub const KEEP: usize = 20;
/// Installs the hook for `program`. The previous hook (the standard message on stderr) still
/// runs afterwards.
pub fn install(program: &'static str, version: &'static str, commit: &'static str) {
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let location = info
            .location()
            .map(|l| format!("{}:{}", source_file(l.file()), l.line()))
            .unwrap_or_default();
        let report = report(program, version, commit, &location);
        if let Some(dir) = folder() {
            // A crash report must never crash: errors only skip the report.
            let _ = write(&dir, program, &report);
        }
        previous(info);
    }));
}

/// The report folder: `$MRL_CRASH_DIR`, else the app data folder's `crash-reports`.
pub fn folder() -> Option<PathBuf> {
    if let Some(d) = std::env::var_os(DIR_ENV).filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(d));
    }
    let env = |k: &str| {
        std::env::var_os(k)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    };
    let base = if cfg!(windows) {
        env("LOCALAPPDATA").map(|d| d.join("MasterRL"))
    } else if cfg!(target_os = "macos") {
        env("HOME").map(|h| h.join("Library/Application Support/MasterRL"))
    } else {
        env("XDG_STATE_HOME")
            .or_else(|| env("HOME").map(|h| h.join(".local/state")))
            .map(|d| d.join("masterrl"))
    };
    base.map(|b| b.join("crash-reports"))
}

/// Keep only the compile-time source filename.
fn source_file(file: &str) -> String {
    file.rsplit(['/', '\\']).next().unwrap_or("").to_owned()
}

/// The report document.
fn report(program: &str, version: &str, commit: &str, location: &str) -> serde_json::Value {
    let now = time::OffsetDateTime::now_utc();
    serde_json::json!({
        "schema": SCHEMA,
        "program": program,
        "version": version,
        "commit": commit,
        "os": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
        "time": now.format(&time::format_description::well_known::Rfc3339).unwrap_or_default(),
        "message": "A Rust process panicked.",
        "location": location,
    })
}

/// Writes `report` as `<program>-<unix ms>-<pid>.json` (private to this account), then keeps
/// only the newest [`KEEP`] of `program`.
fn write(dir: &Path, program: &str, report: &serde_json::Value) -> std::io::Result<PathBuf> {
    std::fs::create_dir_all(dir)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))?;
    }
    let ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let name = format!("{program}-{ms:013}-{}.json", std::process::id());
    let partial = dir.join(format!(".{name}.partial"));
    {
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut f = options.open(&partial)?;
        std::io::Write::write_all(&mut f, report.to_string().as_bytes())?;
        f.sync_all()?;
    }
    let path = dir.join(&name);
    std::fs::rename(&partial, &path)?;
    let prefix = format!("{program}-");
    let mut mine: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with(&prefix) && n.ends_with(".json"))
        })
        .collect();
    mine.sort();
    let extra = mine.len().saturating_sub(KEEP);
    for old in mine.into_iter().take(extra) {
        let _ = std::fs::remove_file(old);
    }
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_panic_writes_one_redacted_report() {
        let dir = tempfile::tempdir().unwrap_or_else(|e| panic!("{e}"));
        // Only this test sets the variable; the binary's other tests never panic on purpose.
        std::env::set_var(DIR_ENV, dir.path());
        install("mrl-hooktest", "9.9.9", "abc123");
        let crashed = std::thread::Builder::new()
            .name("worker".into())
            .spawn(|| panic!("failed to parse prompt Please summarize the private memo"))
            .unwrap_or_else(|e| panic!("{e}"))
            .join();
        let _ = std::panic::take_hook();
        assert!(crashed.is_err());
        let files: Vec<PathBuf> = std::fs::read_dir(dir.path())
            .unwrap_or_else(|e| panic!("{e}"))
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.to_string_lossy().contains("mrl-hooktest-"))
            .collect();
        assert_eq!(files.len(), 1);
        let text = std::fs::read_to_string(&files[0]).unwrap_or_else(|e| panic!("{e}"));
        let doc: serde_json::Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(doc["message"], "A Rust process panicked.");
        assert_eq!(doc["program"], "mrl-hooktest");
        assert!(!text.contains("private memo"));
    }

    #[test]
    fn source_files_name_code_not_the_computer() {
        assert_eq!(source_file("crates/mrl-agent/src/main.rs"), "main.rs");
        assert_eq!(
            source_file("/Users/ada/.cargo/registry/src/x/tokio-1.0/src/rt.rs"),
            "rt.rs"
        );
        assert_eq!(source_file(r"C:\Users\ada\x\lib.rs"), "lib.rs");
    }

    #[test]
    fn a_report_is_written_privately_and_old_ones_go() {
        let dir = tempfile::tempdir().unwrap_or_else(|e| panic!("{e}"));
        let doc = report("mrl-test", "1.0.0", "abc", "crash.rs:1");
        assert_eq!(doc["schema"], SCHEMA);
        let mut last = PathBuf::new();
        for _ in 0..KEEP + 3 {
            last = write(dir.path(), "mrl-test", &doc).unwrap_or_else(|e| panic!("{e}"));
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        let left: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap_or_else(|e| panic!("{e}"))
            .filter_map(Result::ok)
            .collect();
        assert_eq!(left.len(), KEEP);
        assert!(last.exists(), "the newest report stays");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&last)
                .unwrap_or_else(|e| panic!("{e}"))
                .permissions()
                .mode();
            assert_eq!(mode & 0o077, 0, "only this account can read reports");
        }
    }
}
