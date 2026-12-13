//! Exercise the full-update resume gate and final-step retry with real TRL settings.
use super::*;
use mrl_domain::failure::{FailureClass, FailureCode};
use mrl_server::modules::jobs::chains::SubmitScope;

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs PostgreSQL"]
async fn advanced_checkpoint_recovery() {
    let env = Env::start().await;
    let cfg = server_config(fast_config(), Mode::Solo, 0);
    let chains = Chains::registered(env.db.db(), &cfg);
    use mrl_server::modules::engines;
    let bundles = engines::embedded_bundles().unwrap();
    let trl = bundles.iter().find(|b| b.name == "trl").unwrap();
    engines::store::register(env.db.db(), &[trl], false)
        .await
        .unwrap();
    for method in [
        "distill_logit",
        "distill_offline",
        "pretrain_clm",
        "x-trl.mm_sft",
    ] {
        let mut scope = SubmitScope {
            org_id: Uuid::nil(),
            project_id: Uuid::now_v7(),
            kind: "TRAIN".into(),
            algorithm_id: method.into(),
            base_model_version_id: Uuid::now_v7(),
            dataset_version_ids: vec![],
            reward_version_id: None,
            parent_checkpoint_id: None,
            resources: mrl_domain::resources::ResourceRequest { roles: vec![] },
            estimate_id: None,
            notes: Default::default(),
        };
        let mut submitted = json!({"engine":{"max_steps":2}});
        if method == "distill_logit" {
            submitted["common"] = json!({"teacher_model_version_id":mrl_domain::ids::ModelVersionId::new().to_string()});
        }
        let resolved = chains.resolve(&mut scope, &submitted).await.unwrap();
        let (run, job) = env.running_run(resolved.clone()).await;
        env.db.seed(&format!("UPDATE runs SET engine_version_id=(SELECT ev.id FROM engine_versions ev JOIN training_engines te ON te.id=ev.engine_id WHERE te.name='trl') WHERE id='{run}'")).await;
        let checkpoint = env
            .trainer_save(
                2,
                false,
                vec![("model.safetensors", "weights", tensors(&["x"]))],
            )
            .await;
        assert_eq!(
            env.service.resume_point(run).await.unwrap(),
            Some(checkpoint),
            "{method}: {resolved}"
        );
        let mut tx = env.db.db().begin().await.unwrap();
        let row = env.lock(&mut tx, job).await;
        let first =
            JobTransitions::lock_attempt(&mut tx, Uuid::nil(), row.current_attempt_id.unwrap())
                .await
                .unwrap()
                .unwrap();
        JobTransitions::apply_attempt(
            &mut tx,
            &first,
            JobAttemptEvent::Kill,
            AttemptChange::default(),
        )
        .await
        .unwrap();
        JobTransitions::fail_or_retry(
            &mut tx,
            &row,
            FailureCode::class_only(FailureClass::NodeLost),
            "node gone",
        )
        .await
        .unwrap();
        tx.commit().await.unwrap();
        env.start_attempt(job, Some(checkpoint)).await;
        env.finish_at(job, 0).await;
        sqlx::query("UPDATE job_attempts SET exit_report=$2 WHERE job_id=$1 AND state='EXITED_OK'").bind(job).bind(json!({"last_committed_checkpoint_id":CheckpointId::from_uuid(checkpoint).to_string(),"final_metrics":{}})).execute(env.db.pool()).await.unwrap();
        env.service.tick(&env.chains).await;
        assert_eq!(
            env.job_state(job).await.0,
            "COMPLETED",
            "{method}: {resolved}"
        );
        assert!(
            env.service
                .find(checkpoint)
                .await
                .unwrap()
                .unwrap()
                .is_final
        );
    }
    env.stop().await;
}
