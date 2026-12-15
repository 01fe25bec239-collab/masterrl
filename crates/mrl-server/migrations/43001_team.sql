-- Roles stay in role_bindings. The org row here serializes changes and invite redemption.
CREATE TABLE team_settings (
  org_id uuid PRIMARY KEY REFERENCES organizations(id) ON DELETE CASCADE,
  address text NOT NULL UNIQUE,
  transport text NOT NULL CHECK (transport IN ('lan','tailscale','ssh','cloudflare_tunnel')),
  signing_key bytea NOT NULL CHECK (octet_length(signing_key)=32),
  preemption boolean NOT NULL DEFAULT false,
  personal uuid[] NOT NULL DEFAULT '{}',
  revision bigint NOT NULL DEFAULT 0
);
CREATE TABLE team_invites (
  id uuid PRIMARY KEY,
  org_id uuid NOT NULL REFERENCES team_settings ON DELETE CASCADE,
  issuer uuid NOT NULL REFERENCES users,
  expires_at timestamptz NOT NULL,
  used_by uuid REFERENCES users,
  withdrawn boolean NOT NULL DEFAULT false
);
CREATE TABLE team_limits (
  org_id uuid NOT NULL REFERENCES team_settings ON DELETE CASCADE,
  user_id uuid NOT NULL REFERENCES users,
  max_gpus int NOT NULL CHECK (max_gpus >= 0),
  max_queued int NOT NULL CHECK (max_queued >= 0),
  max_seconds bigint NOT NULL CHECK (max_seconds > 0),
  machines uuid[] NOT NULL DEFAULT '{}',
  high boolean NOT NULL,
  PRIMARY KEY (org_id,user_id)
);
CREATE TABLE team_pauses (
  job_id uuid PRIMARY KEY REFERENCES jobs ON DELETE CASCADE,
  epoch bigint NOT NULL,
  checkpoint_id uuid NOT NULL,
  waiting_for uuid NOT NULL
);
CREATE TABLE team_imports (
  org_id uuid NOT NULL REFERENCES team_settings ON DELETE CASCADE,
  source uuid NOT NULL,
  project_id uuid NOT NULL REFERENCES projects ON DELETE CASCADE,
  lineage jsonb NOT NULL,
  PRIMARY KEY (org_id,source)
);
-- A restriction may be relaxed while the job waits. Keep its original pins.
CREATE TABLE team_requests (
  job_id uuid PRIMARY KEY REFERENCES jobs ON DELETE CASCADE,
  original jsonb NOT NULL
);
-- Snapshot the human behind a CLI token at submission, even if it is later retired.
CREATE FUNCTION team_principal_id(actor text) RETURNS uuid LANGUAGE plpgsql IMMUTABLE STRICT AS $$
DECLARE
  bits bit(130) := 0::bit(130);
  n int;
  bytes text := '';
BEGIN
  IF actor !~ '^(usr|tok)_[0-7][0-9A-HJKMNP-TV-Z]{25}$' THEN RETURN NULL; END IF;
  FOR i IN 5..30 LOOP
    n := strpos('0123456789ABCDEFGHJKMNPQRSTVWXYZ',substr(actor,i,1))-1;
    bits := (bits << 5) | n::bit(130);
  END LOOP;
  FOR i IN 0..15 LOOP
    bytes := bytes || lpad(to_hex(substring(bits FROM 3+8*i FOR 8)::int),2,'0');
  END LOOP;
  RETURN bytes::uuid;
END $$;
CREATE FUNCTION team_author(actor text) RETURNS uuid LANGUAGE sql STABLE AS $$
  SELECT CASE WHEN actor LIKE 'tok_%' THEN
    (SELECT user_id FROM api_tokens WHERE id=team_principal_id(actor))
    ELSE team_principal_id(actor) END
$$;
CREATE TABLE team_jobs (
  job_id uuid PRIMARY KEY REFERENCES jobs ON DELETE CASCADE,
  member uuid NOT NULL
);
CREATE FUNCTION team_attribute() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  IF EXISTS (SELECT FROM team_settings WHERE org_id=NEW.org_id) THEN
    INSERT INTO team_jobs SELECT NEW.id, u FROM team_author(NEW.created_by) u WHERE u IS NOT NULL;
  END IF;
  RETURN NEW;
END $$;
CREATE TRIGGER team_attribute AFTER INSERT ON jobs FOR EACH ROW EXECUTE FUNCTION team_attribute();
CREATE INDEX team_jobs_member ON team_jobs(member);
-- One row per device, including closed and quarantined reservations.
CREATE VIEW team_device_time AS
  SELECT r.org_id,j.project_id,t.member,j.id job_id,r.node_id,r.created_at,
         coalesce(r.released_at,now()) AS ended,d.active
  FROM resource_reservations r JOIN reservation_devices d ON d.reservation_id=r.id
  JOIN jobs j ON j.id=r.job_id AND j.org_id=r.org_id JOIN team_jobs t ON t.job_id=j.id;
-- Paused time between attempts does not count against a member's run limit.
CREATE VIEW team_runtime AS
  SELECT j.id, j.org_id, j.epoch, j.max_runtime_seconds, l.max_seconds,
    coalesce((SELECT sum(extract(epoch FROM coalesce(a.ended_at,now())-a.started_at))
              FROM job_attempts a WHERE a.job_id=j.id AND a.started_at IS NOT NULL),
             extract(epoch FROM now()-j.started_at)) AS seconds
  FROM jobs j JOIN team_jobs t ON t.job_id=j.id
  LEFT JOIN team_limits l ON l.org_id=j.org_id AND l.user_id=t.member
  WHERE j.state='RUNNING';
CREATE VIEW team_queue AS
  WITH used AS (
    SELECT org_id,member,count(*) FILTER (WHERE active) active,
           sum(greatest(0,extract(epoch FROM ended-greatest(created_at,now()-interval '7 days')))) seconds
    FROM team_device_time WHERE ended >= now()-interval '7 days' GROUP BY org_id,member
  )
  SELECT j.id,j.org_id,j.project_id,j.pool_id,j.priority,j.queued_at,j.resource_request,j.state_reason,
         t.member,coalesce(l.high,false) high,coalesce(u.seconds,0)::float8 recent,
         coalesce(u.active,0) active,l.max_gpus,l.max_queued,l.max_seconds,
         coalesce(l.machines,'{}') machines,s.personal,
         row_number() OVER(PARTITION BY j.org_id,t.member ORDER BY j.queued_at,j.id) AS member_position
  FROM jobs j JOIN team_settings s ON s.org_id=j.org_id JOIN team_jobs t ON t.job_id=j.id
  LEFT JOIN used u ON u.org_id=j.org_id AND u.member=t.member
  LEFT JOIN team_limits l ON l.org_id=j.org_id AND l.user_id=t.member
  WHERE j.state='QUEUED';
-- Placement is optimistic. Check the actual device and current limits under a lock,
-- including every leg of a multi-node placement and two competing schedulers.
CREATE FUNCTION team_check_reservation() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
  settings team_settings;
  limits team_limits;
  who uuid;
BEGIN
  IF NEW.state <> 'ACTIVE' OR NEW.job_id IS NULL THEN RETURN NEW; END IF;
  SELECT * INTO settings FROM team_settings WHERE org_id=NEW.org_id FOR UPDATE;
  IF NOT FOUND THEN RETURN NEW; END IF;
  SELECT member INTO who FROM team_jobs WHERE job_id=NEW.job_id;
  SELECT * INTO limits FROM team_limits WHERE org_id=NEW.org_id AND user_id=who;
  IF NEW.node_id=ANY(settings.personal) OR
     (cardinality(limits.machines)>0 AND NOT NEW.node_id=ANY(limits.machines)) OR
     (who IS NOT NULL AND NOT EXISTS(SELECT FROM role_bindings b JOIN users u ON u.id=b.principal_id WHERE b.org_id=NEW.org_id AND u.status='active'
       AND principal_kind='user' AND principal_id=who AND scope_kind='org'
       AND role IN ('owner','maintainer','researcher'))) OR
     limits.max_gpus < (SELECT count(*) FROM team_device_time WHERE org_id=NEW.org_id AND member=who AND active)
  THEN RAISE EXCEPTION 'Team access changed during placement' USING ERRCODE='40001'; END IF;
  RETURN NEW;
END $$;
CREATE TRIGGER team_check_reservation BEFORE UPDATE OF state ON resource_reservations
  FOR EACH ROW WHEN (NEW.state='ACTIVE') EXECUTE FUNCTION team_check_reservation();
