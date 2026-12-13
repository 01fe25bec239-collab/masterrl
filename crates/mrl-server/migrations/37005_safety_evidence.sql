-- Older P22 points have only the series-wide declaration flag. New deliveries
-- keep their own evidence even when another attempt emits an undeclared sample.
ALTER TABLE metric_points ADD COLUMN declared boolean;

-- A late input can complete a streak behind the monitor's displayed step.
-- Record positive evaluations (including sustained ones) atomically with actions.
CREATE TABLE safety_findings (
    attempt_id uuid NOT NULL REFERENCES job_attempts(id) ON DELETE CASCADE,
    detector text NOT NULL,
    step bigint NOT NULL,
    severity smallint NOT NULL CHECK (severity > 0),
    PRIMARY KEY (attempt_id, detector, step)
);
