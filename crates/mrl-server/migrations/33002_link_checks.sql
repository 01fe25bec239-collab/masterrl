-- P33 Link Doctor: whether two machines can share one training job.
--
-- The LINK_CHECK job kind (one built-in `link_check` job per machine). The kind list is
-- extended in place, not rewritten, so other parts' kinds added the same way are kept
-- whatever order the migrations run in.
DO $$
DECLARE def text;
BEGIN
  SELECT pg_get_constraintdef(oid) INTO def FROM pg_constraint
   WHERE conrelid = 'jobs'::regclass AND conname = 'jobs_kind_check';
  IF def IS NULL THEN
    RAISE EXCEPTION 'jobs_kind_check is missing';
  END IF;
  IF position('''LINK_CHECK''' IN def) = 0 THEN
    IF position('ARRAY[' IN def) = 0 THEN
      RAISE EXCEPTION 'jobs_kind_check has an unexpected form: %', def;
    END IF;
    EXECUTE 'ALTER TABLE jobs DROP CONSTRAINT jobs_kind_check';
    EXECUTE 'ALTER TABLE jobs ADD CONSTRAINT jobs_kind_check '
         || replace(def, 'ARRAY[', 'ARRAY[''LINK_CHECK''::text, ');
  END IF;
END $$;

-- One Link Doctor check between machine A (listens) and machine B (dials A at `address`).
CREATE TABLE link_checks (
  id uuid PRIMARY KEY,
  org_id uuid NULL,                          -- the machines' org (NULL: platform pool)
  project_id uuid NOT NULL,                  -- the project its two jobs belong to
  node_a uuid NOT NULL REFERENCES compute_nodes(id),
  node_b uuid NOT NULL REFERENCES compute_nodes(id),
  address text NOT NULL,                     -- how B reaches A
  port integer NOT NULL CHECK (port BETWEEN 1024 AND 65535),
  state text NOT NULL CHECK (state IN ('RUNNING', 'DONE', 'REFUSED', 'FAILED')),
  job_a uuid NULL REFERENCES jobs(id),
  job_b uuid NULL REFERENCES jobs(id),
  side_a jsonb NULL,                         -- A's link.json, once its job finished
  side_b jsonb NULL,
  result jsonb NOT NULL DEFAULT '{}',        -- rating, measurements, findings
  created_by text NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(),
  finished_at timestamptz NULL,
  CHECK (node_a <> node_b),
  CHECK ((state = 'REFUSED') = (job_a IS NULL))
);
CREATE INDEX link_checks_a ON link_checks (node_a, created_at DESC);
CREATE INDEX link_checks_b ON link_checks (node_b, created_at DESC);
CREATE UNIQUE INDEX link_checks_job_a ON link_checks (job_a);
CREATE UNIQUE INDEX link_checks_job_b ON link_checks (job_b);
