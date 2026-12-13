//! MLX on this Mac: can it run here, and which MLX an app environment has installed.
//!
//! MLX runs on Apple silicon with macOS 14 or later (the oldest macOS its pinned wheels are
//! built for) and needs the Mac's GPU through Metal. An environment's MLX is read from its
//! `site-packages` metadata (`mlx-<version>.dist-info`), so nothing is imported or run.

use std::path::Path;

use serde::{Deserialize, Serialize};

/// The oldest macOS the pinned MLX wheels support (`macosx_14_0_arm64`).
pub const MIN_MACOS: (u32, u32) = (14, 0);

/// Why MLX can't run on this Mac.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "reason", rename_all = "snake_case")]
pub enum MlxBlocker {
    /// macOS is older than [`MIN_MACOS`].
    OldMacos {
        /// The macOS version found, like `13.6.1` (empty when unknown).
        version: String,
    },
    /// No Apple GPU was found, so Metal can't run MLX.
    NoAppleGpu,
}

impl MlxBlocker {
    /// The reason in plain words, for the Doctor and logs.
    pub fn message(&self) -> String {
        match self {
            Self::OldMacos { version } if version.is_empty() => format!(
                "MLX needs macOS {}.{} or later, and this Mac's version could not be read.",
                MIN_MACOS.0, MIN_MACOS.1
            ),
            Self::OldMacos { version } => format!(
                "MLX needs macOS {}.{} or later; this Mac has {version}.",
                MIN_MACOS.0, MIN_MACOS.1
            ),
            Self::NoAppleGpu => "MLX can't find this Mac's GPU, so it can't train here.".into(),
        }
    }
}

/// `"14.2.1"` -> `(14, 2)`; parts that aren't numbers count as 0.
pub fn macos_version(version: &str) -> (u32, u32) {
    let mut parts = version
        .split('.')
        .map(|p| p.trim().parse::<u32>().unwrap_or(0));
    (parts.next().unwrap_or(0), parts.next().unwrap_or(0))
}

/// Why MLX can't run on an Apple silicon Mac with this macOS and GPU (`None`: it can).
pub fn blocker(macos: &str, apple_gpu: bool) -> Option<MlxBlocker> {
    if macos_version(macos) < MIN_MACOS {
        return Some(MlxBlocker::OldMacos {
            version: macos.trim().to_owned(),
        });
    }
    (!apple_gpu).then_some(MlxBlocker::NoAppleGpu)
}

/// True when `ioreg -rc AGXAccelerator -d1` output lists an Apple GPU.
pub fn lists_apple_gpu(ioreg: &str) -> bool {
    ioreg.contains("AGXAccelerator")
}

/// MLX as installed in one environment.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MlxInstall {
    /// The `mlx` version, like `0.32.4`.
    pub mlx: String,
    /// The `mlx-lm` version, when installed.
    pub mlx_lm: Option<String>,
    /// The `mlx` wheel is built for arm64 (an x86_64 Python under Rosetta gets none that runs).
    pub native: bool,
}

/// The version in a dist-info folder name for `package` (a normalized name like `mlx_lm`):
/// `mlx_lm-0.32.2.dist-info` -> `0.32.2`. Other packages (`mlx_metal-…`) give `None`.
pub fn dist_info_version(dir_name: &str, package: &str) -> Option<String> {
    let version = dir_name
        .strip_prefix(package)?
        .strip_prefix('-')?
        .strip_suffix(".dist-info")?;
    let valid = version.starts_with(|c: char| c.is_ascii_digit())
        && version
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '+' | '!' | '_'));
    valid.then(|| version.to_owned())
}

/// True when a wheel's `WHEEL` metadata has an arm64 macOS tag.
pub fn arm64_wheel(wheel: &str) -> bool {
    wheel.lines().any(|line| {
        line.strip_prefix("Tag:")
            .is_some_and(|tag| tag.trim().ends_with("_arm64"))
    })
}

/// The `site-packages` folders of a uv environment (`lib/python3.*/site-packages`).
fn site_packages(env_dir: &Path) -> Vec<std::path::PathBuf> {
    std::fs::read_dir(env_dir.join("lib"))
        .map(|rd| {
            rd.flatten()
                .map(|py| py.path().join("site-packages"))
                .filter(|p| p.is_dir())
                .collect()
        })
        .unwrap_or_default()
}

/// MLX installed in the environment at `env_dir` (`None`: no MLX there).
pub fn installed(env_dir: &Path) -> Option<MlxInstall> {
    for site in site_packages(env_dir) {
        let Ok(entries) = std::fs::read_dir(&site) else {
            continue;
        };
        let names: Vec<String> = entries
            .flatten()
            .filter_map(|e| e.file_name().into_string().ok())
            .collect();
        let find = |pkg: &str| names.iter().find_map(|n| dist_info_version(n, pkg));
        let Some(mlx) = find("mlx") else {
            continue;
        };
        let wheel = std::fs::read_to_string(site.join(format!("mlx-{mlx}.dist-info/WHEEL")))
            .unwrap_or_default();
        return Some(MlxInstall {
            native: arm64_wheel(&wheel),
            mlx_lm: find("mlx_lm"),
            mlx,
        });
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn macos_14_or_later_with_a_gpu_runs_mlx() {
        assert_eq!(blocker("14.0", true), None);
        assert_eq!(blocker("15.3.1", true), None);
        assert_eq!(blocker("27.2", true), None);
        assert_eq!(
            blocker("13.6.1", true),
            Some(MlxBlocker::OldMacos {
                version: "13.6.1".into()
            })
        );
        assert!(matches!(
            blocker("", true),
            Some(MlxBlocker::OldMacos { .. })
        ));
        assert_eq!(blocker("15.0", false), Some(MlxBlocker::NoAppleGpu));
    }

    #[test]
    fn blockers_say_what_to_do_in_plain_words() {
        let old = blocker("13.6", true)
            .map(|b| b.message())
            .unwrap_or_default();
        assert_eq!(old, "MLX needs macOS 14.0 or later; this Mac has 13.6.");
        let unknown = blocker("", true).map(|b| b.message()).unwrap_or_default();
        assert!(unknown.contains("could not be read"));
        assert!(MlxBlocker::NoAppleGpu.message().contains("GPU"));
    }

    #[test]
    fn dist_info_names() {
        assert_eq!(
            dist_info_version("mlx-0.32.4.dist-info", "mlx").as_deref(),
            Some("0.32.4")
        );
        assert_eq!(
            dist_info_version("mlx_lm-0.32.2.dist-info", "mlx_lm").as_deref(),
            Some("0.32.2")
        );
        assert_eq!(dist_info_version("mlx_lm-0.32.2.dist-info", "mlx"), None);
        assert_eq!(dist_info_version("mlx_metal-0.32.4.dist-info", "mlx"), None);
        assert_eq!(dist_info_version("mlx", "mlx"), None);
        assert_eq!(dist_info_version("mlx-../x.dist-info", "mlx"), None);
    }

    #[test]
    fn wheel_tags() {
        assert!(arm64_wheel(
            "Wheel-Version: 1.0\nTag: cp312-cp312-macosx_14_0_arm64\n"
        ));
        assert!(!arm64_wheel("Tag: cp312-cp312-macosx_13_0_x86_64\n"));
        assert!(!arm64_wheel(""));
        assert!(lists_apple_gpu(
            "+-o AGXAcceleratorG16X  <class AGXAccelerator>"
        ));
        assert!(!lists_apple_gpu(""));
    }

    #[test]
    fn reads_the_versions_an_environment_installed() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(installed(dir.path()), None);
        let site = dir.path().join("lib/python3.12/site-packages");
        std::fs::create_dir_all(site.join("mlx-0.32.4.dist-info")).unwrap();
        std::fs::create_dir_all(site.join("mlx_lm-0.32.2.dist-info")).unwrap();
        std::fs::create_dir_all(site.join("mlx_metal-0.32.4.dist-info")).unwrap();
        std::fs::write(
            site.join("mlx-0.32.4.dist-info/WHEEL"),
            "Tag: cp312-cp312-macosx_15_0_arm64\n",
        )
        .unwrap();
        assert_eq!(
            installed(dir.path()),
            Some(MlxInstall {
                mlx: "0.32.4".into(),
                mlx_lm: Some("0.32.2".into()),
                native: true,
            })
        );
    }

    #[test]
    fn reads_this_checkouts_mlx_environment_when_present() {
        let env = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../python/adapters/mrl-adapter-mlx/.venv");
        if let Some(found) = installed(&env) {
            assert_eq!(found.mlx, "0.32.4");
            assert_eq!(found.mlx_lm.as_deref(), Some("0.32.2"));
            assert!(found.native);
        }
    }
}
