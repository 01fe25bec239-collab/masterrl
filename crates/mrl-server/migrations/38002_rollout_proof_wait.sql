-- An out-of-order batch is durable but must not block the policy event behind it.
ALTER TABLE node_control_inbox
    ADD COLUMN waiting_attempt uuid REFERENCES job_attempts(id) ON DELETE CASCADE,
    ADD COLUMN waiting_version bigint,
    ADD COLUMN waiting_step bigint;

CREATE INDEX node_control_waiting_policy ON node_control_inbox(waiting_attempt, waiting_version)
    WHERE waiting_attempt IS NOT NULL;
