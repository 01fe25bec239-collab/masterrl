//! The agent services this build registers. Each part adds one line inside the block, like
//! `Box::new(crate::gateway::GatewayService::new()),` (P18). The main loop
//! ([`crate::run_agent`]) runs every one until shutdown. An empty list is valid: no networked
//! service exists yet.

use std::sync::Arc;

use tokio_util::sync::CancellationToken;

use crate::{AgentContext, Result};

/// A long-running part of the agent (gateway link, telemetry, janitor, ...).
#[async_trait::async_trait]
pub trait AgentService: Send + Sync {
    /// Short name for logs, like `gateway`.
    fn name(&self) -> &'static str;
    /// Command kinds this service registers handlers for (see `Link::expect`).
    fn command_kinds(&self) -> &'static [&'static str] {
        &[]
    }
    /// Runs until `shutdown` is cancelled. Returning an error stops the whole agent.
    async fn run(&self, ctx: Arc<AgentContext>, shutdown: CancellationToken) -> Result<()>;
}

/// Every registered service, in start order.
pub fn services() -> Vec<Box<dyn AgentService>> {
    vec![
        // <mrl:register>
        // <mrl:register P18> P18 services go right below this line.
        Box::new(crate::session::GatewayService::new()),
        // <mrl:register P20> P20 services go right below this line.
        Box::new(crate::attempts::service::AttemptsService::new()),
        Box::new(crate::janitor::JanitorService),
        Box::new(crate::doctor::DoctorService),
        // <mrl:register P35> P35 services go right below this line.
        // <mrl:register P37> P37 services go right below this line.
        Box::new(crate::guard::GuardService),
        // <mrl:register P44> P44 services go right below this line.
        // <mrl:register P45> P45 services go right below this line.
        Box::new(crate::serving::ServingService),
        // <mrl:register P47> P47 services go right below this line.
        Box::new(crate::probe::AdapterProfiles),
        // </mrl:register>
    ]
}
