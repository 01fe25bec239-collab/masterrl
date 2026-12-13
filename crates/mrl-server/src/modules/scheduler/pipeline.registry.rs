//! The registered pipeline members. Each part adds one line inside its block, like
//! `Arc::new(crate::modules::engines::EngineRuntime::new(db.clone())),`.

use super::admission::{MaxQueuedPerProject, PoolFlags, PoolMembership};
use super::launch::RunConfigSpec;
use super::pipeline::Pipeline;
use super::placement::SingleNodePacking;
use crate::db::Db;
use crate::modules::compute::LocalAgentPool;
use crate::seams::AuditSink;
use crate::Config;
use std::sync::Arc;

/// Every registered member.
pub fn pipeline(db: &Db, cfg: &Config, audit: Arc<dyn AuditSink>) -> Pipeline {
    Pipeline::new(
        vec![
            Arc::new(PoolMembership),
            Arc::new(PoolFlags),
            Arc::new(MaxQueuedPerProject {
                max: cfg.scheduler.max_queued_per_project,
            }),
            // <mrl:admission-policies> Admission policies go right below this line.
            // <mrl:admission-policies P43> P43 policies go right below this line.
            std::sync::Arc::new(crate::modules::policy::MemberLimits::new(db.clone(), cfg)),
            // <mrl:admission-policies P44> P44 policies go right below this line.
            std::sync::Arc::new(crate::modules::gang::Preflight(db.clone())),
        ],
        vec![
            Arc::new(SingleNodePacking),
            // <mrl:placement-strategies> Placement strategies go right below this line.
            // <mrl:placement-strategies P31> P31 entries go right below this line.
            // <mrl:placement-strategies P32> P32 entries go right below this line.
            // <mrl:placement-strategies P33> P33 entries go right below this line.
            // <mrl:placement-strategies P34> P34 entries go right below this line.
            // <mrl:placement-strategies P35> P35 entries go right below this line.
            std::sync::Arc::new(crate::modules::scheduler::roles::MultiRolePlacement),
            // <mrl:placement-strategies P36> P36 entries go right below this line.
            // <mrl:placement-strategies P37> P37 entries go right below this line.
            // <mrl:placement-strategies P38> P38 entries go right below this line.
            // <mrl:placement-strategies P39> P39 entries go right below this line.
            // <mrl:placement-strategies P40> P40 entries go right below this line.
            // <mrl:placement-strategies P41> P41 entries go right below this line.
            // <mrl:placement-strategies P42> P42 entries go right below this line.
            // <mrl:placement-strategies P43> P43 entries go right below this line.
            std::sync::Arc::new(crate::modules::policy::FairShare),
            // <mrl:placement-strategies P44> P44 entries go right below this line.
            // <mrl:placement-strategies P45> P45 entries go right below this line.
            // <mrl:placement-strategies P46> P46 entries go right below this line.
            // <mrl:placement-strategies P47> P47 entries go right below this line.
            // <mrl:placement-strategies P48> P48 entries go right below this line.
            // <mrl:placement-strategies P49> P49 entries go right below this line.
            // <mrl:placement-strategies P50> P50 entries go right below this line.
        ],
        vec![
            Arc::new(RunConfigSpec::new(db.clone())),
            // <mrl:launch-contributors> Launch contributors (runtime, inputs, credentials) go right below this line.
            Arc::new(crate::modules::engines::launch::EngineRuntime::new(
                db.clone(),
            )),
            Arc::new(crate::modules::checkpoints::resume::ResumeInputs::new(
                db.clone(),
            )),
            Arc::new(crate::modules::builtin::launch::BuiltinLaunch::new(
                db.clone(),
            )),
            // <mrl:launch-contributors P26> P26 launch contributors go right below this line.
            Arc::new(crate::modules::models::launch::ModelInputs::new(db.clone())),
            // <mrl:launch-contributors P27> P27 launch contributors go right below this line.
            Arc::new(crate::modules::datasets::launch::DatasetInputs::new(
                db.clone(),
            )),
            // <mrl:launch-contributors P28> P28 launch contributors go right below this line.
            Arc::new(crate::modules::submission::probe::ProbeLaunch::new(
                db.clone(),
            )),
            // <mrl:launch-contributors P29> P29 launch contributors go right below this line.
            Arc::new(crate::modules::rewards::launch::RewardInputs::registered(
                db.clone(),
            )),
            // <mrl:launch-contributors P31> P31 launch contributors go right below this line.
            Arc::new(crate::modules::runs::branch::RequireResumeCheckpoint(
                db.clone(),
            )),
            // <mrl:launch-contributors P32> P32 launch contributors go right below this line.
            Arc::new(crate::modules::evals::launch::EvalInputs::new(db.clone())),
            // <mrl:launch-contributors P33> P33 launch contributors go right below this line.
            // <mrl:launch-contributors P34> P34 launch contributors go right below this line.
            // <mrl:launch-contributors P35> P35 launch contributors go right below this line.
            // <mrl:launch-contributors P36> P36 launch contributors go right below this line.
            // <mrl:launch-contributors P37> P37 launch contributors go right below this line.
            std::sync::Arc::new(crate::modules::safety::SafeResume(db.clone())),
            std::sync::Arc::new(crate::modules::guardian::GuardianLaunch(
                db.clone(),
                audit,
                cfg.checkpoints.emergency_deadline_seconds as u32,
            )),
            // <mrl:launch-contributors P38> P38 launch contributors go right below this line.
            // <mrl:launch-contributors P39> P39 launch contributors go right below this line.
            Arc::new(crate::modules::providers::admission::ProviderLaunch(
                db.clone(),
            )),
            // <mrl:launch-contributors P40> P40 launch contributors go right below this line.
            // <mrl:launch-contributors P41> P41 launch contributors go right below this line.
            // <mrl:launch-contributors P42> P42 launch contributors go right below this line.
            // <mrl:launch-contributors P43> P43 launch contributors go right below this line.
            // <mrl:launch-contributors P44> P44 launch contributors go right below this line.
            std::sync::Arc::new(crate::modules::gang::Launch(db.clone())),
            // <mrl:launch-contributors P45> P45 launch contributors go right below this line.
            // <mrl:launch-contributors P46> P46 launch contributors go right below this line.
            std::sync::Arc::new(crate::modules::reward_compare::ManagedLaunch::new(db, cfg)),
            // <mrl:launch-contributors P47> P47 launch contributors go right below this line.
            // <mrl:launch-contributors P48> P48 launch contributors go right below this line.
            // <mrl:launch-contributors P49> P49 launch contributors go right below this line.
            // <mrl:launch-contributors P50> P50 launch contributors go right below this line.
        ],
        vec![
            // <mrl:pause-support> Engines that can pause go right below this line.
            Arc::new(crate::modules::engines::launch::EnginePause::new(
                db.clone(),
            )),
        ],
        vec![
            Arc::new(LocalAgentPool::new(db.clone())),
            // <mrl:compute-providers> Compute providers go right below this line.
            // <mrl:compute-providers P44> P44 providers go right below this line.
            std::sync::Arc::new(crate::modules::ephemeral::EphemeralPool::new(db.clone())),
        ],
    )
}
