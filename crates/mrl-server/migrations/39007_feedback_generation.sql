-- Local feedback generation owns a Run. Provider probes and judge jobs still run without one.
ALTER TABLE runs DROP CONSTRAINT runs_kind_check;
ALTER TABLE runs ADD CONSTRAINT runs_kind_check CHECK (kind IN ('TRAIN','EVAL','GENERATE'));
ALTER TABLE jobs DROP CONSTRAINT jobs_check;
ALTER TABLE jobs ADD CONSTRAINT jobs_check CHECK (
  (kind IN ('TRAIN', 'EVAL')) = (run_id IS NOT NULL)
  OR (kind = 'TRAIN' AND run_id IS NULL AND (subject_ref ->> 'kind' = 'run_probe') IS TRUE)
  OR (kind = 'GENERATE' AND run_id IS NOT NULL AND (subject_ref ->> 'kind' = 'feedback_generation') IS TRUE)
);

-- Publish a result once, in the job's guarded completion transaction.
ALTER TABLE feedback_tasks ADD COLUMN generated_artifact_id uuid;

-- Creation targets the project, before there is a task id to retry against.
CREATE UNIQUE INDEX feedback_create_once ON feedback_receipts (target, actor, request_key)
    WHERE action = 'create';
