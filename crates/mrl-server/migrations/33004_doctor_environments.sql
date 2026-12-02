CREATE TABLE machine_environment_requests (
    node_id uuid NOT NULL REFERENCES compute_nodes (id) ON DELETE CASCADE,
    operation text NOT NULL CHECK (operation IN ('list', 'prepare', 'check')),
    request_id uuid NOT NULL UNIQUE,
    command_id uuid NOT NULL,
    task text NOT NULL,
    expires_at timestamptz NOT NULL,
    progress smallint NOT NULL DEFAULT 0 CHECK (progress BETWEEN 0 AND 4),
    result jsonb,
    PRIMARY KEY (node_id, operation)
);
