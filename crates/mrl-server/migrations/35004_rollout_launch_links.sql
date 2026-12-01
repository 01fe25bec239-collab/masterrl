-- Keep the checked route with the attempt so command replay uses the same endpoints.
CREATE TABLE rollout_attempt_links (
    attempt_id uuid PRIMARY KEY REFERENCES job_attempts(id) ON DELETE CASCADE,
    trainer uuid NOT NULL,
    rollout uuid NOT NULL,
    endpoint text NOT NULL,
    peer_ip text NOT NULL,
    CHECK (trainer <> rollout)
);
ALTER TABLE scheduler_attempt_reports ADD COLUMN prepared boolean NOT NULL DEFAULT false;
