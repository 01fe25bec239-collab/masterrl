CREATE TABLE policy_versions (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    run_id uuid NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    attempt_id uuid NOT NULL REFERENCES job_attempts(id) ON DELETE CASCADE,
    version bigint NOT NULL CHECK (version >= 0),
    state smallint NOT NULL CHECK (state BETWEEN 1 AND 7),
    summary jsonb NOT NULL,
    UNIQUE (run_id, version)
);
CREATE INDEX policy_versions_page ON policy_versions(run_id, id);

CREATE TABLE rollout_batches (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    run_id uuid NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    attempt_id uuid NOT NULL REFERENCES job_attempts(id) ON DELETE CASCADE,
    batch_no bigint NOT NULL CHECK (batch_no >= 0),
    summary jsonb NOT NULL,
    UNIQUE (attempt_id, batch_no)
);
CREATE INDEX rollout_batches_page ON rollout_batches(run_id, id);
CREATE INDEX rollout_batches_archive ON rollout_batches(run_id, (summary->>'archive_ref'))
    WHERE summary->>'archive_ref' IS NOT NULL;
