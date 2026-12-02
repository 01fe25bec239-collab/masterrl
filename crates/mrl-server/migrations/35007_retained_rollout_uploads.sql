ALTER TABLE rollout_archive_uploads
    ADD COLUMN retained boolean NOT NULL DEFAULT false;
