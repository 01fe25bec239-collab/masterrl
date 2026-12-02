ALTER TABLE machine_doctor_reports
  DROP CONSTRAINT machine_doctor_reports_source_check,
  ADD CONSTRAINT machine_doctor_reports_source_check CHECK (source IN ('ssh', 'local', 'agent'));

CREATE TABLE machine_doctor_requests (
  id uuid PRIMARY KEY,
  node_id uuid NOT NULL REFERENCES compute_nodes (id) ON DELETE CASCADE,
  expires_at timestamptz NOT NULL,
  finished_at timestamptz,
  report jsonb
);
CREATE INDEX machine_doctor_requests_expiry ON machine_doctor_requests (expires_at);
