ALTER TABLE playground_sessions ADD COLUMN version integer NOT NULL DEFAULT 0;

-- Commit the request identity with the command. Keep only its digest and result ID.
CREATE TABLE playground_requests (
    org_id uuid NOT NULL,
    project_id uuid NOT NULL,
    owner_id text NOT NULL,
    key text NOT NULL,
    request_sha256 bytea NOT NULL,
    result_id uuid NOT NULL,
    expires_at timestamptz NOT NULL DEFAULT now() + interval '24 hours',
    PRIMARY KEY (org_id,project_id,owner_id,key)
);
CREATE INDEX playground_retry_result ON playground_requests (result_id);
CREATE INDEX playground_retry_expiry ON playground_requests (expires_at);
