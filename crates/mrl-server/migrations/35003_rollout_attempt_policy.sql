CREATE TABLE rollout_attempt_policy (
    attempt_id uuid PRIMARY KEY REFERENCES job_attempts(id) ON DELETE CASCADE,
    run_id uuid NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    base bigint NOT NULL CHECK (base >= 0),
    parent bigint CHECK (parent >= 0),
    high bigint NOT NULL CHECK (high >= base)
);
CREATE INDEX rollout_attempt_policy_run ON rollout_attempt_policy(run_id);
