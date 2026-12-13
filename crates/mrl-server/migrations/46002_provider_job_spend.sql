-- Before comparisons a job used only one provider. Keep unattributed
-- pre-upgrade charges against every cap until those jobs finish.
ALTER TABLE provider_job_spend ADD COLUMN provider_id uuid;
UPDATE provider_job_spend s SET provider_id=g.provider_id
FROM provider_call_grants g WHERE g.attempt_id=s.attempt_id;
UPDATE provider_job_spend SET provider_id='00000000-0000-0000-0000-000000000000'
WHERE provider_id IS NULL;
ALTER TABLE provider_job_spend
    ALTER COLUMN provider_id SET NOT NULL,
    DROP CONSTRAINT provider_job_spend_pkey,
    ADD PRIMARY KEY (job_id, provider_id, call_id);
