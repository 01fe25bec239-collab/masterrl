//! Distributed SFT and conversion of its verified Trainer checkpoints.
mod convert;
pub(crate) use convert::model_metadata;

pub use convert::{consolidate, ConvertedModel, DistributedModule};
mod lifecycle;
mod plan;
pub(crate) use plan::{after_probe, plan_for_run};

pub use lifecycle::{barrier, hold_report, Barrier, Launch};
pub use plan::{plan, requested, Member, Plan, Preflight, Refusal};
