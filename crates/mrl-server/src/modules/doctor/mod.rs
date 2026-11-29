//! The doctors (P33).
//!
//! - [`report`]: each machine's Environment Doctor report ("can / can't / install"), from the
//!   agent's own doctor (P20), stored per machine.
//! - [`api`]: `GET /machines/{node}/doctor` and `POST /machines/{node}/doctor/run` (over SSH,
//!   or in the core for this computer).

pub mod api;
pub mod report;
