-- The request, command and audit commit together. A retry can read the same
-- command or the saved answer after any core restart.
CREATE TABLE run_control_requests (
    run_id uuid NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    principal_id text NOT NULL,
    action text NOT NULL CHECK (action IN ('pause', 'checkpoint')),
    key text NOT NULL,
    command_id uuid,
    request_id text,
    attempt_id uuid,
    epoch bigint,
    started_at timestamptz NOT NULL DEFAULT now(),
    deadline timestamptz NOT NULL DEFAULT now(),
    answer jsonb,
    PRIMARY KEY (run_id, principal_id, action, key),
    CHECK (answer IS NOT NULL OR (command_id IS NOT NULL AND request_id IS NOT NULL
        AND attempt_id IS NOT NULL AND epoch IS NOT NULL))
);
