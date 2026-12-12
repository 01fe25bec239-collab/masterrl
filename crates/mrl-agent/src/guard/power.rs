//! Read laptop power and hold an idle-sleep inhibitor while training on AC.

use std::path::Path;
use tokio::process::{Child, Command};

#[cfg_attr(
    not(any(target_os = "linux", target_os = "macos", test)),
    allow(dead_code)
)]
pub(crate) enum Power {
    Ac,
    Battery(Option<u32>),
    Unknown,
}

pub(crate) fn power() -> Power {
    #[cfg(target_os = "macos")]
    {
        if let Ok(output) = std::process::Command::new("/usr/bin/pmset")
            .args(["-g", "batt"])
            .output()
        {
            if output.status.success() {
                return mac_power(&String::from_utf8_lossy(&output.stdout));
            }
        }
    }
    #[cfg(target_os = "linux")]
    if let Ok(entries) = std::fs::read_dir("/sys/class/power_supply") {
        let mut percent = None;
        let mut battery = false;
        let mut ac_known = false;
        for entry in entries.flatten() {
            let path = entry.path();
            if std::fs::read_to_string(path.join("scope")).is_ok_and(|s| s.trim() == "Device") {
                continue;
            }
            if std::fs::read_to_string(path.join("type")).is_ok_and(|s| s.trim() == "Battery") {
                battery = true;
                if let Some(n) = read_number(&path, "capacity").filter(|n| *n <= 100) {
                    percent = Some(percent.map_or(n, |p: u32| p.min(n)));
                }
            } else {
                match read_number(&path, "online") {
                    Some(1) => return Power::Ac,
                    Some(0) => ac_known = true,
                    _ => {}
                }
            }
        }
        if battery {
            return Power::Battery(percent);
        }
        if ac_known {
            return Power::Unknown;
        }
        // Desktops and servers generally have no entries.
        return Power::Ac;
    }
    Power::Unknown
}

#[cfg(target_os = "linux")]
fn read_number(path: &Path, name: &str) -> Option<u32> {
    std::fs::read_to_string(path.join(name))
        .ok()?
        .trim()
        .parse()
        .ok()
}

#[cfg(any(target_os = "macos", test))]
fn mac_power(text: &str) -> Power {
    match text.lines().next() {
        Some(line) if line.contains("'AC Power'") => Power::Ac,
        Some(line) if line.contains("'Battery Power'") => Power::Battery(
            text.split_whitespace()
                .filter_map(|part| part.trim_end_matches(';').strip_suffix('%')?.parse().ok())
                .filter(|n| *n <= 100)
                .min(),
        ),
        _ => Power::Unknown,
    }
}

pub(crate) fn inhibit() -> std::io::Result<Option<Child>> {
    use std::process::Stdio;

    let mut command =
        if cfg!(target_os = "linux") && Path::new("/usr/bin/systemd-inhibit").is_file() {
            let mut cmd = Command::new("/usr/bin/systemd-inhibit");
            // Closing the agent's pipe also releases the inhibitor after a crash.
            cmd.args([
                "--what=sleep",
                "--who=MasterRL",
                "--why=Training is running",
                "--mode=block",
                "/bin/cat",
            ])
            .stdin(Stdio::piped());
            cmd
        } else if cfg!(target_os = "macos") {
            let mut cmd = Command::new("/usr/bin/caffeinate");
            cmd.args(["-i", "-w", &std::process::id().to_string()])
                .stdin(Stdio::null());
            cmd
        } else {
            return Ok(None);
        };
    command
        .stdout(Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_ac_and_low_battery() {
        assert!(matches!(
            mac_power("Now drawing from 'AC Power'"),
            Power::Ac
        ));
        assert!(matches!(
            mac_power("Now drawing from 'Battery Power'\n -InternalBattery 15%; discharging"),
            Power::Battery(Some(15))
        ));
        assert!(matches!(mac_power(""), Power::Unknown));
    }
}
