use super::*;
use time::OffsetDateTime;

fn row() -> RunRow {
    RunRow {
        id: Uuid::now_v7(),
        org_id: Uuid::nil(),
        project_id: Uuid::now_v7(),
        experiment_id: Uuid::now_v7(),
        job_id: Uuid::now_v7(),
        name: "sft".into(),
        kind: "TRAIN".into(),
        algorithm_id: "sft".into(),
        engine_version_id: None,
        base_model_version_id: Uuid::now_v7(),
        reward_version_id: None,
        parent_run_id: None,
        parent_checkpoint_id: None,
        latest_committed_checkpoint_id: None,
        final_checkpoint_id: None,
        state: "FAILED".into(),
        state_reason: None,
        failure_class: None,
        created_by: "me".into(),
        created_at: OffsetDateTime::UNIX_EPOCH,
        submit_fingerprint: Vec::new(),
    }
}

#[test]
fn names_default_to_the_parent_with_a_suffix_within_200_characters() {
    assert_eq!(child_name(None, "sft", "(branch)"), "sft (branch)");
    assert_eq!(child_name(Some("mine"), "sft", "(branch)"), "mine");
    let long = "x".repeat(200);
    let name = child_name(None, &long, "(resumed)");
    assert_eq!(name.chars().count(), 200);
    assert!(name.ends_with(" (resumed)"));
}

#[test]
fn the_child_keeps_the_submission_and_patches_only_config() {
    let r = row();
    let ckpt = Uuid::now_v7();
    let submitted = json!({
        "name": "sft", "algorithm_id": "sft", "dataset_version_ids": ["dsv_x"],
        "config": {"engine": {"learning_rate": 0.001, "max_steps": 10}, "preset": "p"},
    });
    let patch = json!({"engine": {"learning_rate": 0.0001}, "preset": null});
    let sub = child_submission(&submitted, &r, ckpt, "b".into(), Some(&patch)).unwrap();
    assert_eq!(
        sub["config"],
        json!({"engine": {"learning_rate": 0.0001, "max_steps": 10}})
    );
    assert_eq!(sub["name"], "b");
    assert_eq!(sub["algorithm_id"], "sft");
    assert_eq!(sub["dataset_version_ids"], json!(["dsv_x"]));
    assert_eq!(sub["parent_run_id"], RunId::from_uuid(r.id).to_string());
    assert_eq!(
        sub["parent_checkpoint_id"],
        CheckpointId::from_uuid(ckpt).to_string()
    );
    assert_eq!(
        sub["experiment_id"],
        ExperimentId::from_uuid(r.experiment_id).to_string()
    );
}

#[test]
fn a_patch_that_is_not_an_object_is_a_field_error() {
    let JobsError::Api(e) = child_submission(
        &json!({}),
        &row(),
        Uuid::now_v7(),
        "b".into(),
        Some(&json!([1])),
    )
    .unwrap_err() else {
        panic!("expected a 422");
    };
    assert_eq!(e.errors[0].path, "/config_patch");
}

#[test]
fn empty_bodies_read_as_defaults_and_unknown_fields_are_refused() {
    let r: RunResumeRequest = parse(&Bytes::from_static(b"")).unwrap();
    assert!(parse::<RunBranchRequest>(&Bytes::from_static(b"null"))
        .unwrap()
        .checkpoint_id
        .is_none());
    assert!(r.checkpoint_id.is_none());
    assert!(parse::<RunBranchRequest>(&Bytes::from_static(b"{\"bogus\": 1}")).is_err());
    assert!(parse::<RunBranchRequest>(&Bytes::from_static(b"{\"name\": \"a\\u0000\"}")).is_err());
}

#[test]
fn openapi_lists_both_actions_with_their_ids() {
    let doc = <Doc as utoipa::OpenApi>::openapi();
    for (p, id) in [
        ("/runs/{run}:branch", "branch_run"),
        ("/runs/{run}:resume", "resume_run"),
    ] {
        let item = doc
            .paths
            .paths
            .get(p)
            .unwrap_or_else(|| panic!("{p} missing"));
        assert_eq!(
            item.post.as_ref().unwrap().operation_id.as_deref(),
            Some(id)
        );
    }
}
