//! Launch and supervise role processes after the runner has prepared their sandboxes.
use crate::exec;
mod group;
pub mod network;
pub use group::{run_group, ModelProbe, RoleError, RoleProcess};
