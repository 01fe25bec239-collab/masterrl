-- A single fenced attempt, with immutable rank order and measured routes.
CREATE TABLE trainer_gangs (
    attempt_id uuid PRIMARY KEY REFERENCES job_attempts(id) ON DELETE CASCADE,
    members jsonb NOT NULL CHECK (jsonb_typeof(members) = 'array'
        AND jsonb_array_length(members) BETWEEN 2 AND 16),
    master_port integer NOT NULL CHECK (master_port BETWEEN 1024 AND 65535),
    wifi boolean NOT NULL,
    deadline timestamptz NOT NULL,
    released_at timestamptz
);

-- Progress and terminal reports use P21's per-node sequence fence.
ALTER TABLE scheduler_attempt_reports
    ADD COLUMN trainer_running boolean NOT NULL DEFAULT false,
    ADD COLUMN trainer_completed boolean NOT NULL DEFAULT false;

ALTER TABLE compute_pools DROP CONSTRAINT compute_pools_provider_kind_check;
ALTER TABLE compute_pools ADD CONSTRAINT compute_pools_provider_kind_check
    CHECK (provider_kind IN ('agent','kubernetes','slurm','cloud_vm','ephemeral'));

-- One join token can be consumed by one node, for one attempt only. Never use
-- caller-supplied labels or a new attempt of the same job as proof of identity.
CREATE TABLE ephemeral_bindings (
    token_id uuid PRIMARY KEY REFERENCES node_enrollment_tokens(id) ON DELETE CASCADE,
    attempt_id uuid NOT NULL REFERENCES job_attempts(id) ON DELETE CASCADE
);
CREATE INDEX ephemeral_by_attempt ON ephemeral_bindings(attempt_id);

CREATE VIEW live_ephemeral_nodes AS
    SELECT n.id AS node_id, n.pool_id, j.org_id, j.id AS job_id, a.id AS attempt_id, a.epoch
      FROM ephemeral_bindings b
      JOIN node_enrollment_tokens t ON t.id=b.token_id
      JOIN compute_nodes n ON n.id=t.used_by_node_id AND n.pool_id=t.pool_id
      JOIN compute_pools p ON p.id=n.pool_id
      JOIN job_attempts a ON a.id=b.attempt_id AND a.org_id=p.org_id
      JOIN jobs j ON j.id=a.job_id AND j.current_attempt_id=a.id
                  AND j.epoch=a.epoch AND j.org_id=a.org_id AND j.pool_id=p.id
     WHERE p.provider_kind='ephemeral' AND t.lifecycle='EPHEMERAL'
       AND t.used_at IS NOT NULL AND n.lifecycle='EPHEMERAL'
       AND j.state='PREPARING' AND a.state='PENDING';

-- Also fence launches sent outside the placement path. Cleanup and cancellation
-- must still be deliverable after the attempt has ended.
CREATE FUNCTION check_ephemeral_launch() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF EXISTS (SELECT FROM compute_nodes n JOIN compute_pools p ON p.id=n.pool_id
                WHERE n.id=NEW.node_id AND p.provider_kind='ephemeral')
       AND NOT EXISTS (SELECT FROM live_ephemeral_nodes
                        WHERE node_id=NEW.node_id AND attempt_id=NEW.attempt_id AND epoch=NEW.epoch)
    THEN
        RAISE EXCEPTION 'This temporary machine can only start its assigned attempt.';
    END IF;
    RETURN NEW;
END $$;
CREATE TRIGGER ephemeral_launch BEFORE INSERT ON agent_commands
    FOR EACH ROW WHEN (NEW.kind IN ('LaunchAttempt','StartAttempt','LaunchDeployment'))
    EXECUTE FUNCTION check_ephemeral_launch();
