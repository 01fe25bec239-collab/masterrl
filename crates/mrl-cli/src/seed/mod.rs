//! `mrl dev seed`: idempotently sets up a dev install (Doc 20 item 17).
//!
//! Steps run in order and each one checks before it creates, so running the seed again
//! changes nothing. Registry parts add their step (fixture model, datasets, …) as one
//! `<name>.rs` file under `steps/` and one line inside `// <mrl:seed-steps>` below.

pub mod steps;

use crate::api::Api;

/// What earlier steps made; later steps read it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SeedState {
    /// The signed-in admin's principal id.
    pub admin: Option<String>,
    /// Org `dev`.
    pub org: Option<String>,
    /// Workspace `default`.
    pub workspace: Option<String>,
    /// Project `demo`.
    pub project: Option<String>,
}

/// One idempotent seed step.
pub trait SeedStep {
    /// Short name, printed while it runs.
    fn name(&self) -> &'static str;
    /// Finds or creates what this step owns; returns a line for the user.
    fn run(&self, api: &Api, state: &mut SeedState) -> Result<String, String>;
}

/// Every step, in order.
pub fn steps() -> Vec<Box<dyn SeedStep>> {
    vec![
        Box::new(steps::tenancy::Admin),
        Box::new(steps::tenancy::Org),
        Box::new(steps::tenancy::Workspace),
        Box::new(steps::tenancy::Project),
        // <mrl:seed-steps> Later parts' steps go right below this line.
        // <mrl:seed-steps P26> P26 steps go right below this line.
        Box::new(steps::models::Model),
        // <mrl:seed-steps P27> P27 steps go right below this line.
        Box::new(steps::datasets::Datasets),
        // <mrl:seed-steps P31> P31 steps go right below this line.
        // <mrl:seed-steps P32> P32 steps go right below this line.
        // <mrl:seed-steps P33> P33 steps go right below this line.
        // <mrl:seed-steps P34> P34 steps go right below this line.
        // <mrl:seed-steps P35> P35 steps go right below this line.
        // <mrl:seed-steps P36> P36 steps go right below this line.
        // <mrl:seed-steps P37> P37 steps go right below this line.
        // <mrl:seed-steps P38> P38 steps go right below this line.
        // <mrl:seed-steps P39> P39 steps go right below this line.
        // <mrl:seed-steps P40> P40 steps go right below this line.
        // <mrl:seed-steps P41> P41 steps go right below this line.
        // <mrl:seed-steps P42> P42 steps go right below this line.
        // <mrl:seed-steps P43> P43 steps go right below this line.
        // <mrl:seed-steps P44> P44 steps go right below this line.
        // <mrl:seed-steps P45> P45 steps go right below this line.
        // <mrl:seed-steps P46> P46 steps go right below this line.
        // <mrl:seed-steps P47> P47 steps go right below this line.
        // <mrl:seed-steps P48> P48 steps go right below this line.
        // <mrl:seed-steps P49> P49 steps go right below this line.
        // <mrl:seed-steps P50> P50 steps go right below this line.
    ]
}

/// Runs every step and prints what each found or made.
pub fn run(api: &Api) -> Result<SeedState, String> {
    let mut state = SeedState::default();
    for step in steps() {
        let line = step
            .run(api, &mut state)
            .map_err(|e| format!("seed step `{}` failed:\n{e}", step.name()))?;
        println!("{:<10} {line}", step.name());
    }
    Ok(state)
}
