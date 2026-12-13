ALTER TABLE safety_monitors ADD COLUMN clear_after integer NOT NULL DEFAULT 40;

ALTER TABLE safety_run_settings ADD COLUMN options jsonb NOT NULL DEFAULT '{}';

-- A run's action history survives outbox retention and follows its run on project rehome.
CREATE TABLE safety_action_events (
  id bigint PRIMARY KEY,
  run_id uuid NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
  at timestamptz NOT NULL,
  payload jsonb NOT NULL
);
CREATE INDEX safety_action_events_run ON safety_action_events (run_id, id);

CREATE FUNCTION p37_keep_safety_event() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  INSERT INTO safety_action_events (id, run_id, at, payload)
    SELECT NEW.id, r.id, NEW.created_at, NEW.payload
    FROM alerts a JOIN runs r ON r.id = a.scope_id AND r.org_id = a.org_id
    WHERE a.id = NEW.aggregate_id AND a.org_id = NEW.org_id AND a.scope_kind = 'run';
  RETURN NULL;
END;
$$;

CREATE TRIGGER p37_safety_event AFTER INSERT ON outbox_events FOR EACH ROW
  WHEN (NEW.aggregate_kind = 'alert' AND NEW.type IN
    ('guardian.alert.raised', 'safety.alert.raised', 'safety.alert.resolved'))
  EXECUTE FUNCTION p37_keep_safety_event();

INSERT INTO safety_action_events (id, run_id, at, payload)
  SELECT e.id, r.id, e.created_at, e.payload FROM outbox_events e
  JOIN alerts a ON a.id = e.aggregate_id AND a.org_id = e.org_id AND a.scope_kind = 'run'
  JOIN runs r ON r.id = a.scope_id AND r.org_id = a.org_id
  WHERE e.aggregate_kind = 'alert'
    AND e.type IN ('guardian.alert.raised', 'safety.alert.raised', 'safety.alert.resolved');

-- The old watcher only evaluated the last step of a batch. Recheck retained evidence.
DELETE FROM safety_metric_receipts;
