ALTER TABLE rollout_archive_uploads
    ADD COLUMN ticket_expires_at timestamptz,
    ADD COLUMN put_revision bigint NOT NULL DEFAULT 0,
    ADD COLUMN put_ready boolean NOT NULL DEFAULT false;

-- An older retry may have cleared the command that stored its ticket deadline.
UPDATE rollout_archive_uploads u
SET ticket_expires_at = COALESCE(
    (SELECT c.not_after FROM agent_commands c WHERE c.id = u.command_id),
    now() + interval '15 minutes'
)
WHERE u.retained OR u.command_id IS NOT NULL;
