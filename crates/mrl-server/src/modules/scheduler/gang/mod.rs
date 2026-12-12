//! Distributed SFT and conversion of its verified Trainer checkpoints.
mod convert;
pub(crate) use convert::{model_metadata, shard_name};

pub use convert::{consolidate, ConvertedModel, DistributedModule};
mod devices;
pub(crate) use devices::{gpu_group, probe_target, publish, supports_bf16, Probe};
mod lifecycle;
mod plan;
pub(crate) use plan::plan_for_run;

pub use lifecycle::{barrier, hold_report, Barrier, Launch};
pub use plan::{plan, requested, Member, Plan, Preflight, Refusal};
