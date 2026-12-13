-- One immutable sampling decision per checkpoint. P39 owns labels and exports.
CREATE TABLE feedback_rounds (
    checkpoint_id uuid PRIMARY KEY REFERENCES checkpoints(id),
    source_run_id uuid NOT NULL REFERENCES runs(id),
    task_id uuid UNIQUE NOT NULL REFERENCES feedback_tasks(id),
    pair_count integer NOT NULL CHECK (pair_count BETWEEN 1 AND 100),
    created_at timestamptz NOT NULL DEFAULT now()
);
