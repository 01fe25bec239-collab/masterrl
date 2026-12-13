//! The list of modules this build registers. Each part adds one line inside the block,
//! like `Box::new(crate::modules::runs::RunsModule::new(db.clone(), config)),`.
//!
//! Event consumers go inside `// <mrl:consumers>`, like
//! `Arc::new(crate::modules::runs::RunSummary::new(db.clone())),`.

use crate::app::ServerModule;
use crate::db::Db;
use crate::modules::audit::PgAuditSink;
use crate::modules::events::{EventConsumer, EventsModule};
use crate::seams::AuditSink;
use std::sync::Arc;

/// Every event consumer, delivered to by the `events` dispatcher.
pub fn consumers(db: &Db) -> Vec<Arc<dyn EventConsumer>> {
    consumers_with_audit(db, Arc::new(PgAuditSink::new(db.clone())))
}

/// Registers event consumers with the application's audit sink.
pub fn consumers_with_audit(db: &Db, audit: Arc<dyn AuditSink>) -> Vec<Arc<dyn EventConsumer>> {
    vec![
        // <mrl:consumers>
        // <mrl:consumers P16> P16 consumers go right below this line.

        // <mrl:consumers P17> P17 consumers go right below this line.

        // <mrl:consumers P18> P18 consumers go right below this line.

        // <mrl:consumers P19> P19 consumers go right below this line.
        // <mrl:consumers P21> P21 consumers go right below this line.
        Arc::new(crate::modules::scheduler::Wake),
        // <mrl:consumers P22> P22 consumers go right below this line.
        Arc::new(crate::modules::alerts::NodeHealthAlerts),
        // <mrl:consumers P23> P23 consumers go right below this line.
        // <mrl:consumers P24> P24 consumers go right below this line.
        // <mrl:consumers P26> P26 consumers go right below this line.
        Arc::new(crate::modules::models::outputs::ModelJobEnds),
        // <mrl:consumers P27> P27 consumers go right below this line.
        // <mrl:consumers P28> P28 consumers go right below this line.
        Arc::new(crate::modules::estimates::Calibrate::new(db.clone())),
        // <mrl:consumers P29> P29 consumers go right below this line.
        Arc::new(crate::modules::rewards::verifier::EndedEarly::new(
            db.clone(),
        )),
        // <mrl:consumers P30> P30 consumers go right below this line.
        // <mrl:consumers P31> P31 consumers go right below this line.
        // <mrl:consumers P32> P32 consumers go right below this line.
        Arc::new(crate::modules::evals::verifier::EvalEnded),
        Arc::new(crate::modules::evals::benchmarks::verifier::BenchmarkEnded),
        // <mrl:consumers P33> P33 consumers go right below this line.
        // <mrl:consumers P34> P34 consumers go right below this line.
        // <mrl:consumers P35> P35 consumers go right below this line.
        // <mrl:consumers P36> P36 consumers go right below this line.
        // <mrl:consumers P37> P37 consumers go right below this line.
        std::sync::Arc::new(crate::modules::guardian::StalledWorker(db.clone(), audit)),
        // <mrl:consumers P38> P38 consumers go right below this line.
        // <mrl:consumers P39> P39 consumers go right below this line.
        Arc::new(crate::modules::feedback::label::LabelingEnded),
        // <mrl:consumers P40> P40 consumers go right below this line.
        // <mrl:consumers P41> P41 consumers go right below this line.
        // <mrl:consumers P42> P42 consumers go right below this line.
        // <mrl:consumers P43> P43 consumers go right below this line.
        // <mrl:consumers P44> P44 consumers go right below this line.
        // <mrl:consumers P45> P45 consumers go right below this line.
        // <mrl:consumers P46> P46 consumers go right below this line.
        // <mrl:consumers P47> P47 consumers go right below this line.
        // <mrl:consumers P48> P48 consumers go right below this line.
        // <mrl:consumers P49> P49 consumers go right below this line.
        // <mrl:consumers P50> P50 consumers go right below this line.
        // </mrl:consumers>
    ]
}

/// Every registered module, in startup order. `events` comes first: it applies migrations.
/// Modules read their own settings from `config`.
pub fn modules(db: &Db, config: &crate::Config) -> Vec<Box<dyn ServerModule>> {
    modules_with_audit(db, config, Arc::new(PgAuditSink::new(db.clone())))
}

/// Registers the modules with the same audit sink used by the application.
pub fn modules_with_audit(
    db: &Db,
    config: &crate::Config,
    audit: Arc<dyn AuditSink>,
) -> Vec<Box<dyn ServerModule>> {
    vec![
        // <mrl:register>
        Box::new(EventsModule::new(
            db.clone(),
            consumers_with_audit(db, audit.clone()),
        )),
        Box::new(crate::modules::builtin::BuiltinModule::new(
            db.clone(),
            config,
        )),
        // <mrl:register P16> P16 modules go right below this line.
        Box::new(crate::modules::tenancy::TenancyModule::new(
            db.clone(),
            config.server.mode,
        )),
        Box::new(crate::modules::audit::AuditModule::new(db.clone())),
        Box::new(crate::modules::auth::AuthModule::new(db.clone(), config)),
        Box::new(crate::modules::sync::SyncModule::new(
            db.clone(),
            &config.auth,
        )),
        // <mrl:register P17> P17 modules go right below this line.
        Box::new(crate::modules::runs::RunsModule::new(db.clone(), config)),
        // <mrl:register P18> P18 modules go right below this line.
        Box::new(crate::modules::nodes::NodesModule::from_config(
            db.clone(),
            config,
        )),
        // <mrl:register P19> P19 modules go right below this line.
        Box::new(crate::modules::artifacts::ArtifactsModule::new(
            db.clone(),
            config,
        )),
        // <mrl:register P21> P21 modules go right below this line.
        Box::new(crate::modules::scheduler::SchedulerModule::with_audit(
            db.clone(),
            config,
            audit,
        )),
        // <mrl:register P22> P22 modules go right below this line.
        Box::new(crate::modules::telemetry::TelemetryModule::new(
            db.clone(),
            config,
        )),
        Box::new(crate::modules::streams::StreamsModule::new(
            db.clone(),
            config.live.clone(),
        )),
        Box::new(crate::modules::alerts::AlertsModule::new(db.clone())),
        // <mrl:register P23> P23 modules go right below this line.
        Box::new(crate::modules::checkpoints::CheckpointsModule::new(
            db.clone(),
            config,
        )),
        // <mrl:register P24> P24 modules go right below this line.
        Box::new(crate::modules::engines::EnginesModule::new(
            db.clone(),
            config,
        )),
        // <mrl:register P26> P26 modules go right below this line.
        Box::new(crate::modules::models::ModelsModule::new(
            db.clone(),
            config,
        )),
        // <mrl:register P27> P27 modules go right below this line.
        Box::new(crate::modules::datasets::DatasetsModule::new(
            db.clone(),
            config,
        )),
        // <mrl:register P28> P28 modules go right below this line.
        Box::new(crate::modules::submission::SubmissionModule::new(
            db.clone(),
            config,
        )),
        // <mrl:register P29> P29 modules go right below this line.
        Box::new(crate::modules::rewards::RewardsModule::new(
            db.clone(),
            config,
        )),
        // <mrl:register P30> P30 modules go right below this line.
        Box::new(crate::modules::desktop::DesktopModule::new(
            db.clone(),
            config,
        )),
        // <mrl:register P31> P31 modules go right below this line.
        Box::new(crate::modules::runs::branch::BranchModule),
        // <mrl:register P32> P32 modules go right below this line.
        Box::new(crate::modules::evals::EvalsModule::new(db.clone(), config)),
        Box::new(crate::modules::promotion::PromotionModule::new(
            db.clone(),
            config,
        )),
        Box::new(crate::modules::mirror::MirrorModule::new(
            db.clone(),
            config,
        )),
        // <mrl:register P33> P33 modules go right below this line.
        Box::new(crate::modules::machines::MachinesModule::new(
            db.clone(),
            config,
        )),
        // <mrl:register P34> P34 modules go right below this line.
        // <mrl:register P35> P35 modules go right below this line.
        Box::new(crate::modules::rl::RolloutModule::new(db.clone(), config)),
        // <mrl:register P36> P36 modules go right below this line.
        Box::new(crate::modules::guided::GuidedModule::new(
            db.clone(),
            config,
        )),
        Box::new(crate::modules::runs::control::ControlModule),
        // <mrl:register P37> P37 modules go right below this line.
        Box::new(crate::modules::safety::SafetyModule::new(db.clone())),
        Box::new(crate::modules::guardian::GuardianModule::new(db.clone())),
        // <mrl:register P38> P38 modules go right below this line.
        // <mrl:register P39> P39 modules go right below this line.
        Box::new(crate::modules::feedback::FeedbackModule::new(
            db.clone(),
            config,
        )),
        Box::new(crate::modules::providers::ProvidersModule::new(
            db.clone(),
            config,
        )),
        // <mrl:register P40> P40 modules go right below this line.
        // <mrl:register P41> P41 modules go right below this line.
        // <mrl:register P42> P42 modules go right below this line.
        // <mrl:register P43> P43 modules go right below this line.
        Box::new(crate::modules::team::TeamModule::new(db.clone(), config)),
        // <mrl:register P44> P44 modules go right below this line.
        Box::new(crate::modules::gang::DistributedModule),
        // <mrl:register P45> P45 modules go right below this line.
        Box::new(crate::modules::serving::ServingModule::new(
            db.clone(),
            config,
        )),
        // <mrl:register P46> P46 modules go right below this line.
        Box::new(crate::modules::rh04::Audit::new(db, config)),
        Box::new(crate::modules::reward_compare::Comparison(db.clone())),
        Box::new(crate::modules::feedback_rounds::Rounds::new(
            db.clone(),
            config,
        )),
        // <mrl:register P47> P47 modules go right below this line.
        // <mrl:register P48> P48 modules go right below this line.
        // <mrl:register P49> P49 modules go right below this line.
        // <mrl:register P50> P50 modules go right below this line.
        // </mrl:register>
    ]
}
