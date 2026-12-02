CREATE TABLE rollout_archive_uploads (
    attempt_id uuid NOT NULL,
    batch_no bigint NOT NULL,
    node_id uuid NOT NULL REFERENCES compute_nodes(id),
    policy_version bigint NOT NULL CHECK (policy_version >= 0),
    size_bytes bigint NOT NULL CHECK (size_bytes BETWEEN 1 AND 67108864),
    sha256 text NOT NULL CHECK (sha256 ~ '^[0-9a-f]{64}$'),
    command_id uuid REFERENCES agent_commands(id) ON DELETE SET NULL,
    recorded_at timestamptz NOT NULL DEFAULT now(),
    finished_at timestamptz,
    PRIMARY KEY (attempt_id, batch_no),
    FOREIGN KEY (attempt_id, batch_no) REFERENCES rollout_batches(attempt_id, batch_no) ON DELETE CASCADE
);

CREATE INDEX rollout_archive_uploads_pending ON rollout_archive_uploads(attempt_id, batch_no)
    WHERE finished_at IS NULL;
