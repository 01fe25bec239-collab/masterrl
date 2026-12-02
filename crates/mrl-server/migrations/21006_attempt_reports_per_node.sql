ALTER TABLE scheduler_attempt_reports
  DROP CONSTRAINT scheduler_attempt_reports_pkey,
  ADD PRIMARY KEY (attempt_id, node_id);
