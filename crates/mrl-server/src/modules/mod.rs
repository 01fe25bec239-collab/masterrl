//! Server modules. Each part adds one `pub mod <name>;` line inside the block below
//! and registers its module in `registry.rs`.

// <mrl:modules>
pub mod builtin;
pub mod events;

// <mrl:modules P16> P16 `pub mod` lines go right below this line.
pub mod audit;
pub mod auth;
pub mod keychain;
pub mod sync;
pub mod tenancy;

// <mrl:modules P17> P17 `pub mod` lines go right below this line.
pub mod jobs;
pub mod runs;

// <mrl:modules P18> P18 `pub mod` lines go right below this line.
pub mod nodes;

// <mrl:modules P19> P19 `pub mod` lines go right below this line.
pub mod artifacts;
pub mod lineage;
pub mod secrets;
pub mod uploads;
// <mrl:modules P21> P21 `pub mod` lines go right below this line.
pub mod compute;
pub mod scheduler;
// <mrl:modules P22> P22 `pub mod` lines go right below this line.
pub mod alerts;
pub mod streams;
pub mod telemetry;
// <mrl:modules P23> P23 `pub mod` lines go right below this line.
pub mod checkpoints;
// <mrl:modules P24> P24 `pub mod` lines go right below this line.
pub mod engines;
// <mrl:modules P26> P26 `pub mod` lines go right below this line.
pub mod models;
// <mrl:modules P27> P27 `pub mod` lines go right below this line.
pub mod datasets;
// <mrl:modules P28> P28 `pub mod` lines go right below this line.
pub mod estimates;
pub mod preflight;
pub mod submission;
// <mrl:modules P29> P29 `pub mod` lines go right below this line.
pub mod rewards;
// <mrl:modules P30> P30 `pub mod` lines go right below this line.
pub mod desktop;
// <mrl:modules P31> P31 `pub mod` lines go right below this line.
// <mrl:modules P32> P32 `pub mod` lines go right below this line.
pub mod evals;
pub mod mirror;
pub mod promotion;
// <mrl:modules P33> P33 `pub mod` lines go right below this line.
pub mod doctor;
pub mod machines;
pub mod ssh_install;
// <mrl:modules P34> P34 `pub mod` lines go right below this line.
// <mrl:modules P35> P35 `pub mod` lines go right below this line.
pub mod rl;
// <mrl:modules P36> P36 `pub mod` lines go right below this line.
pub mod guided;
// <mrl:modules P37> P37 `pub mod` lines go right below this line.
pub mod guardian;
pub mod safety;
// <mrl:modules P38> P38 `pub mod` lines go right below this line.
// <mrl:modules P39> P39 `pub mod` lines go right below this line.
pub mod feedback;
pub mod providers;
// <mrl:modules P40> P40 `pub mod` lines go right below this line.
// <mrl:modules P41> P41 `pub mod` lines go right below this line.
// <mrl:modules P42> P42 `pub mod` lines go right below this line.
// <mrl:modules P43> P43 `pub mod` lines go right below this line.
#[path = "scheduler/policy/mod.rs"]
pub mod policy;
pub mod quotas;
pub mod team;
pub mod usage;
// <mrl:modules P44> P44 `pub mod` lines go right below this line.
#[path = "compute/ephemeral/mod.rs"]
pub mod ephemeral;
#[path = "scheduler/gang/mod.rs"]
pub mod gang;
// <mrl:modules P45> P45 `pub mod` lines go right below this line.
pub mod playground;
pub mod serving;
// <mrl:modules P46> P46 `pub mod` lines go right below this line.
#[path = "feedback/rounds/mod.rs"]
pub mod feedback_rounds;
#[path = "rewards/compare/mod.rs"]
pub mod reward_compare;
#[path = "safety/rh04/mod.rs"]
pub(crate) mod rh04;
// <mrl:modules P47> P47 `pub mod` lines go right below this line.
// <mrl:modules P48> P48 `pub mod` lines go right below this line.
// <mrl:modules P49> P49 `pub mod` lines go right below this line.
// <mrl:modules P50> P50 `pub mod` lines go right below this line.
// </mrl:modules>
