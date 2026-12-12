-- Queue receipts survive a lost response. Prompts and credentials never enter this table.
CREATE TABLE provider_submissions (
    org_id uuid NOT NULL,
    principal_id text NOT NULL,
    key text NOT NULL,
    fingerprint bytea NOT NULL,
    job_id uuid NOT NULL,
    PRIMARY KEY (org_id, principal_id, key),
    FOREIGN KEY (org_id, job_id) REFERENCES jobs (org_id, id)
);

-- Only hashes of short-lived, attempt-scoped admission credentials are retained.
CREATE TABLE provider_call_grants (
    digest bytea PRIMARY KEY,
    attempt_id uuid NOT NULL REFERENCES job_attempts (id) ON DELETE CASCADE,
    node_id uuid NOT NULL,
    provider_id uuid NOT NULL REFERENCES ai_providers (id),
    revision bigint NOT NULL
);
CREATE INDEX provider_call_grants_attempt ON provider_call_grants (attempt_id);

-- A release ends concurrency occupancy but never refunds a minute debit. Expiry
-- bounds occupancy when a worker dies or a completion message is lost.
CREATE TABLE provider_calls (
    provider_id uuid NOT NULL REFERENCES ai_providers (id),
    call_id uuid NOT NULL,
    attempt_id uuid NOT NULL REFERENCES job_attempts (id),
    admitted_at timestamptz NOT NULL,
    active_until timestamptz NOT NULL,
    PRIMARY KEY (provider_id, call_id)
);
CREATE INDEX provider_calls_window ON provider_calls (provider_id, admitted_at);
