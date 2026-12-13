-- The hold and its single recovery intent commit together. P31 owns the child ledger.
CREATE TABLE safety_rollbacks (
    run_id uuid PRIMARY KEY REFERENCES runs(id) ON DELETE CASCADE,
    attempt_id uuid NOT NULL REFERENCES job_attempts(id),
    checkpoint_id uuid NOT NULL REFERENCES checkpoints(id),
    learning_rate double precision NOT NULL CHECK (learning_rate > 0 AND learning_rate < 'Infinity'),
    child_id uuid UNIQUE REFERENCES runs(id),
    finished_at timestamptz
);

-- Invalid floating point values stay out of metric_points and its rollups.
CREATE TABLE safety_nonfinite (
    batch_id bigint REFERENCES metric_batches(id) ON DELETE CASCADE,
    step bigint NOT NULL CHECK (step >= 0),
    metric text NOT NULL CHECK (metric IN ('train/loss', 'train/grad_norm')),
    PRIMARY KEY (batch_id, step, metric)
);
