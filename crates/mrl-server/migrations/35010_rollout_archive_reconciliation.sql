ALTER TABLE rollout_archive_uploads
    ADD COLUMN reconcile_put boolean NOT NULL DEFAULT false;

CREATE INDEX rollout_archive_uploads_reconcile ON rollout_archive_uploads(retry_at)
    WHERE reconcile_put AND finished_at IS NOT NULL;
