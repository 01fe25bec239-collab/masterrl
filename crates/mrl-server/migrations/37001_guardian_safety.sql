CREATE TABLE guardian_settings (
  node_id uuid PRIMARY KEY REFERENCES compute_nodes(id) ON DELETE CASCADE,
  memory_headroom double precision NOT NULL CHECK (memory_headroom BETWEEN 0.04 AND 0.35),
  auto_resume boolean NOT NULL,
  battery_pause_percent integer NOT NULL CHECK (battery_pause_percent BETWEEN 15 AND 90)
);

-- The gateway replays a delivery until its effects commit.
CREATE TABLE guardian_reports (
  node_id uuid NOT NULL REFERENCES compute_nodes(id) ON DELETE CASCADE,
  seq bigint NOT NULL,
  PRIMARY KEY (node_id, seq)
);

CREATE TABLE safety_monitors (
  run_id uuid NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
  detector text NOT NULL,
  attempt_id uuid NOT NULL REFERENCES job_attempts(id),
  step bigint NOT NULL,
  severity smallint NOT NULL,
  clear_count integer NOT NULL DEFAULT 0,
  PRIMARY KEY (run_id, detector)
);

CREATE TABLE safety_holds (
  run_id uuid NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
  attempt_id uuid NOT NULL REFERENCES job_attempts(id),
  first_suspect_step bigint NOT NULL CHECK (first_suspect_step >= 0),
  PRIMARY KEY (run_id, attempt_id)
);

ALTER TABLE checkpoints ADD COLUMN safety_status text NOT NULL DEFAULT 'UNKNOWN'
  CHECK (safety_status IN ('UNKNOWN', 'CLEAN', 'SUSPECT'));

CREATE FUNCTION p37_mark_suspect_checkpoint() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  IF EXISTS (SELECT FROM safety_holds h
             WHERE h.run_id = NEW.run_id AND h.attempt_id = NEW.attempt_id
               AND NEW.global_step >= h.first_suspect_step) THEN
    NEW.safety_status := 'SUSPECT';
  END IF;
  RETURN NEW;
END;
$$;

CREATE TRIGGER p37_mark_suspect_checkpoint
  BEFORE INSERT OR UPDATE ON checkpoints
  FOR EACH ROW EXECUTE FUNCTION p37_mark_suspect_checkpoint();

CREATE TABLE safety_run_settings (
  run_id uuid PRIMARY KEY REFERENCES runs(id) ON DELETE CASCADE,
  action text NOT NULL CHECK (action IN ('default', 'alert', 'pause'))
);

CREATE TABLE safety_metric_receipts (
  batch_id bigint PRIMARY KEY REFERENCES metric_batches(id) ON DELETE CASCADE
);

CREATE TABLE guardian_recovery_holds (
  attempt_id uuid PRIMARY KEY REFERENCES job_attempts(id) ON DELETE CASCADE
);
