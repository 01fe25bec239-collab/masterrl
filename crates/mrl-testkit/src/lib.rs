//! Shared test helpers for MasterRL's Rust crates. Used only from tests.
//!
//! - [`seams`]: in-memory and deterministic seam implementations.
//! - [`server`]: start a real `mrl-server` on loopback and talk HTTP to it.

pub mod seams;
pub mod server;

// <mrl:testkit P11> `pub mod pg;` goes right below this line.
pub mod pg;

// <mrl:testkit P12> `pub mod agent;` goes right below this line.
pub mod agent;

// <mrl:testkit P16> P16 `pub mod` lines go right below this line.
pub mod supabase;

// <mrl:testkit P17> P17 `pub mod` lines go right below this line.

// <mrl:testkit P18> P18 `pub mod` lines go right below this line.

// <mrl:testkit P19> P19 `pub mod` lines go right below this line.
#[cfg(test)]
#[path = "../../mrl-server/src/modules/artifacts/integration_tests.rs"]
mod p19_artifacts;

// <mrl:testkit P20> P20 `pub mod` lines go right below this line.
// <mrl:testkit P21> P21 `pub mod` lines go right below this line.
#[cfg(test)]
#[path = "../../mrl-server/src/modules/scheduler/integration_tests.rs"]
mod p21_scheduler;
// <mrl:testkit P22> P22 `pub mod` lines go right below this line.
#[cfg(test)]
#[path = "../../mrl-server/src/modules/telemetry/integration_tests.rs"]
mod p22_telemetry;
// <mrl:testkit P23> P23 `pub mod` lines go right below this line.
#[cfg(test)]
#[path = "../../mrl-server/src/modules/checkpoints/integration_tests.rs"]
mod p23_checkpoints;
// <mrl:testkit P24> P24 `pub mod` lines go right below this line.
#[path = "../../mrl-server/src/modules/engines/testkit.rs"]
pub mod engines;
#[cfg(test)]
#[path = "../../mrl-server/src/modules/engines/integration_tests.rs"]
mod p24_engines;
// A1 (INT-6): built-in jobs.
#[cfg(test)]
#[path = "../../mrl-server/src/modules/builtin/integration_tests.rs"]
mod int6_builtin;
// <mrl:testkit P26> P26 `pub mod` lines go right below this line.
#[cfg(test)]
#[path = "../../mrl-server/src/modules/models/integration_tests.rs"]
mod p26_models;
// <mrl:testkit P27> P27 `pub mod` lines go right below this line.
#[cfg(test)]
#[path = "../../mrl-server/src/modules/datasets/integration_tests.rs"]
mod p27_datasets;
// <mrl:testkit P28> P28 `pub mod` lines go right below this line.
#[cfg(test)]
#[path = "../../mrl-server/src/modules/submission/integration_tests.rs"]
mod p28_submission;
// <mrl:testkit P29> P29 `pub mod` lines go right below this line.
#[cfg(test)]
#[path = "../../mrl-server/src/modules/rewards/integration_tests.rs"]
mod p29_rewards;
// <mrl:testkit P30> P30 `pub mod` lines go right below this line.
#[cfg(test)]
#[path = "../../mrl-server/src/modules/desktop/integration_tests.rs"]
mod p30_desktop;

/// The version of this crate, taken from its `Cargo.toml`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    use super::VERSION;

    #[test]
    fn version_is_major_minor_patch() {
        let parts: Vec<&str> = VERSION.split('.').collect();
        assert_eq!(
            parts.len(),
            3,
            "version {VERSION} must be MAJOR.MINOR.PATCH"
        );
        for part in parts {
            assert!(
                part.parse::<u64>().is_ok(),
                "version {VERSION} has a non-numeric part"
            );
        }
    }
}
// <mrl:testkit P31> P31 `pub mod` lines go right below this line.
#[path = "../../../tools/invariants/src/lib.rs"]
pub mod invariants;
#[cfg(test)]
#[path = "../../mrl-server/src/modules/runs/branch/integration_tests.rs"]
mod p31_branch;
#[cfg(test)]
#[path = "../../../tests/chaos/ingest_load.rs"]
mod p31_ingest_load;
// <mrl:testkit P32> P32 `pub mod` lines go right below this line.
#[cfg(test)]
#[path = "../../mrl-server/src/modules/evals/integration_tests.rs"]
mod p32_evals;
// <mrl:testkit P33> P33 `pub mod` lines go right below this line.
#[cfg(test)]
#[path = "../../mrl-server/src/modules/machines/integration_tests.rs"]
mod p33_machines;
// <mrl:testkit P34> P34 `pub mod` lines go right below this line.
// <mrl:testkit P35> P35 `pub mod` lines go right below this line.
// <mrl:testkit P36> P36 `pub mod` lines go right below this line.
#[cfg(test)]
#[path = "../../mrl-server/src/modules/guided/integration_tests.rs"]
mod p36_guided;
// <mrl:testkit P37> P37 `pub mod` lines go right below this line.
#[cfg(test)]
#[path = "../../../tests/chaos/guardian/integration.rs"]
mod p37_guardian;
#[cfg(test)]
#[path = "../../../tests/e2e/safety/sf2.rs"]
mod p37_sf2;
// <mrl:testkit P38> P38 `pub mod` lines go right below this line.
// <mrl:testkit P39> P39 `pub mod` lines go right below this line.
#[cfg(test)]
#[path = "../../mrl-server/src/modules/feedback/integration_tests.rs"]
mod p39_feedback;
#[cfg(test)]
#[path = "../../mrl-server/src/modules/providers/integration_tests.rs"]
mod p39_providers;
// <mrl:testkit P40> P40 `pub mod` lines go right below this line.
// <mrl:testkit P41> P41 `pub mod` lines go right below this line.
// <mrl:testkit P42> P42 `pub mod` lines go right below this line.
// <mrl:testkit P43> P43 `pub mod` lines go right below this line.
#[cfg(test)]
#[path = "../../mrl-server/src/modules/team/integration_tests.rs"]
mod p43_team;
// <mrl:testkit P44> P44 `pub mod` lines go right below this line.
#[cfg(test)]
#[path = "../../mrl-server/src/modules/scheduler/gang/integration_tests.rs"]
mod p44_distributed;
// <mrl:testkit P45> P45 `pub mod` lines go right below this line.
#[cfg(test)]
#[path = "../../mrl-server/src/modules/serving/integration_tests.rs"]
mod p45_playground;
// <mrl:testkit P46> P46 `pub mod` lines go right below this line.
// <mrl:testkit P47> P47 `pub mod` lines go right below this line.
// <mrl:testkit P48> P48 `pub mod` lines go right below this line.
#[cfg(test)]
#[path = "../../mrl-server/src/modules/serving/engines/llama_cpp/integration_tests.rs"]
mod p48_gguf;
// <mrl:testkit P49> P49 `pub mod` lines go right below this line.
// <mrl:testkit P50> P50 `pub mod` lines go right below this line.

#[cfg(test)]
#[path = "../../mrl-server/src/modules/rl/integration_tests.rs"]
mod p35_rollout;
#[path = "../../mrl-agent/src/roles/testkit.rs"]
pub mod rollout_roles;
