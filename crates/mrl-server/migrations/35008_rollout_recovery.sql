ALTER TABLE policy_versions
    ADD COLUMN state_before_recovery smallint;
ALTER TABLE rollout_archive_uploads
    ADD COLUMN retry_at timestamptz NOT NULL DEFAULT now();
