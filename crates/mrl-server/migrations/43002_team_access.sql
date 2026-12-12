-- Keep the tombstone so a restart cannot recreate a deleted team.
ALTER TABLE team_settings ADD COLUMN deleted_at timestamptz;

-- Never persist the bearer capability itself. Revoking a binding deletes its tickets.
CREATE TABLE team_grants (
    digest bytea PRIMARY KEY,
    binding uuid NOT NULL REFERENCES role_bindings(id) ON DELETE CASCADE,
    claims jsonb NOT NULL,
    expires_at timestamptz NOT NULL
);
CREATE INDEX team_grants_expiry ON team_grants(expires_at);
CREATE INDEX team_grants_binding ON team_grants(binding);

-- Discard unproven old intents. A manual pause must never be auto-resumed.
DELETE FROM team_pauses;
ALTER TABLE team_pauses ADD COLUMN pause_version bigint NOT NULL,
    ADD COLUMN min_step bigint NOT NULL, ADD COLUMN queued_version bigint;
-- Reverse only the old placement-only narrowing, before retiring that cache.
UPDATE jobs j SET resource_request=t.original FROM team_requests t
 WHERE t.job_id=j.id AND j.state='QUEUED';
DROP TABLE team_requests;
