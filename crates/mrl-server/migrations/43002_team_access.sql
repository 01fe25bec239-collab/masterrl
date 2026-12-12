-- Keep the tombstone so a restart cannot recreate a deleted team.
ALTER TABLE team_settings ADD COLUMN deleted_at timestamptz;

-- Never persist the bearer capability itself. Revoking a binding deletes its tickets.
CREATE TABLE team_grants (
    digest bytea PRIMARY KEY,
    binding uuid NOT NULL REFERENCES role_bindings(id) ON DELETE CASCADE,
    claims jsonb NOT NULL,
    expires_at timestamptz NOT NULL
);
CREATE INDEX team_grants_expiry ON team_grants(expires_at);
CREATE INDEX team_grants_binding ON team_grants(binding);

-- Discard unproven old intents. A manual pause must never be auto-resumed.
DELETE FROM team_pauses;
ALTER TABLE team_pauses ADD COLUMN pause_version bigint NOT NULL DEFAULT -1,
    ADD COLUMN min_step bigint NOT NULL DEFAULT -1, ADD COLUMN queued_version bigint;
-- Restore submitted machine pins on all work that can still run. The previous
-- release still reads team_requests when rolling back a failed service upgrade.
UPDATE jobs j SET resource_request=t.original FROM team_requests t
 WHERE t.job_id=j.id AND j.state NOT IN ('COMPLETED','FAILED','CANCELLED');

-- Use the same priority and FIFO order as the scheduler's project cutoff.
CREATE OR REPLACE VIEW team_queue AS
  WITH used AS (
    SELECT org_id,member,count(*) FILTER (WHERE active) active,
           sum(greatest(0,extract(epoch FROM ended-greatest(created_at,now()-interval '7 days')))) seconds
    FROM team_device_time WHERE ended >= now()-interval '7 days' GROUP BY org_id,member
  )
  SELECT j.id,j.org_id,j.project_id,j.pool_id,j.priority,j.queued_at,j.resource_request,j.state_reason,
         t.member,coalesce(l.high,false) high,coalesce(u.seconds,0)::float8 recent,
         coalesce(u.active,0) active,l.max_gpus,l.max_queued,l.max_seconds,
         coalesce(l.machines,'{}') machines,s.personal,
         row_number() OVER(PARTITION BY j.org_id,t.member ORDER BY j.priority DESC,j.queued_at,j.id) AS member_position
  FROM jobs j JOIN team_settings s ON s.org_id=j.org_id JOIN team_jobs t ON t.job_id=j.id
  LEFT JOIN used u ON u.org_id=j.org_id AND u.member=t.member
  LEFT JOIN team_limits l ON l.org_id=j.org_id AND l.user_id=t.member
  WHERE j.state='QUEUED';
