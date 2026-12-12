-- A capped job reserves its remaining budget before the worker can send a call.
-- A lost response leaves the reservation open, even after the rate lease expires.
CREATE TABLE provider_job_spend (
    job_id uuid NOT NULL REFERENCES jobs (id) ON DELETE CASCADE,
    call_id uuid NOT NULL,
    attempt_id uuid REFERENCES job_attempts (id),
    cost_microusd numeric CHECK (cost_microusd >= 0),
    PRIMARY KEY (job_id, call_id)
);

-- Older grants have no durable usage history. Don't give in-flight capped jobs
-- a fresh budget on upgrade. No attempt can settle this unknown charge.
INSERT INTO provider_job_spend (job_id, call_id)
SELECT DISTINCT j.id, j.id FROM jobs j
JOIN builtin_jobs b ON b.job_id = j.id
JOIN job_attempts a ON a.job_id = j.id
JOIN provider_call_grants g ON g.attempt_id = a.id
WHERE j.finished_at IS NULL AND b.inputs->'provider'->'limits'->>'max_spend_usd_per_job' IS NOT NULL;
