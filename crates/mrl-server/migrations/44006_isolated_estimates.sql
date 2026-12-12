-- Private dry runs are visible only to their caller. A successful submission
-- publishes its selected answer in the transaction that pins the run config.
ALTER TABLE resource_estimates DROP CONSTRAINT resource_estimates_state_check;
ALTER TABLE resource_estimates ADD CONSTRAINT resource_estimates_state_check
    CHECK (state IN ('PENDING','READY','EXPIRED','ISOLATED'));
CREATE INDEX isolated_estimate_deadlines ON resource_estimates (deadline)
    WHERE state='ISOLATED';
