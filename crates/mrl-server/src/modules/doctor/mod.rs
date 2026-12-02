//! The doctors (P33).
//!
//! - [`report`]: each machine's Environment Doctor report ("can / can't / install"), from the
//!   agent's own doctor (P20), stored per machine.
//! - [`api`]: `GET /machines/{node}/doctor` and `POST /machines/{node}/doctor/run` (over SSH,
//!   through the agent connection, or in the core for this computer).
//! - [`link`]: the Link Doctor between two machines: what their reports tell, one measuring
//!   `link_check` job on each, the verdict and its fixes; [`link_api`]: its endpoints.
//! - [`wsl`]: turning on WSL2 mirrored networking and the ports over SSH, once confirmed.

pub mod api;
pub(crate) mod environment;
pub mod link;
pub mod link_api;
pub(crate) mod remote;
pub mod report;
pub mod wsl;
