//! Distributed SFT and conversion of its verified Trainer checkpoints.
mod convert;

pub use convert::{consolidate, ConvertedModel, DistributedModule};
mod lifecycle;
mod plan;

pub use lifecycle::{barrier, hold_report, Barrier, Launch};
pub use plan::{plan, requested, Member, Plan, Preflight, Refusal};
