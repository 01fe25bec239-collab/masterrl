-- Remember the fence observed at commit after the outbox history has expired.
ALTER TABLE checkpoints ADD COLUMN p31_commit_epoch bigint;

-- Preserve already observable violations before the retained events expire.
WITH stale AS (
  SELECT c.id, max(newer.epoch) AS epoch
    FROM checkpoints c
    JOIN job_attempts newer ON newer.job_id = c.job_id AND newer.epoch > c.attempt_epoch
    JOIN outbox_events launched ON launched.aggregate_kind = 'attempt'
      AND launched.aggregate_id = newer.id AND launched.aggregate_seq = 0
      AND launched.type = 'attempt.created'
    JOIN outbox_events committed ON committed.aggregate_kind = 'checkpoint'
      AND committed.aggregate_id = c.id AND committed.type = 'checkpoint.committed'
    WHERE c.committed_at IS NOT NULL AND launched.id < committed.id
    GROUP BY c.id
)
UPDATE checkpoints c SET p31_commit_epoch = stale.epoch FROM stale WHERE c.id = stale.id;

CREATE FUNCTION p31_record_checkpoint_commit_epoch() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  IF NEW.committed_at IS NOT NULL AND
      (TG_OP = 'INSERT' OR NEW.committed_at IS DISTINCT FROM OLD.committed_at) THEN
    SELECT epoch INTO NEW.p31_commit_epoch
      FROM jobs WHERE id = NEW.job_id AND org_id = NEW.org_id;
  END IF;
  RETURN NEW;
END;
$$;

CREATE TRIGGER p31_checkpoint_commit_epoch
BEFORE INSERT OR UPDATE OF committed_at ON checkpoints
FOR EACH ROW EXECUTE FUNCTION p31_record_checkpoint_commit_epoch();
