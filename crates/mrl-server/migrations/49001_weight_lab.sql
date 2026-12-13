-- The artifact is immutable. A failed inspection can be replaced by a new job.
CREATE TABLE weight_inspections (
    version_id uuid PRIMARY KEY REFERENCES model_versions(id),
    job_id uuid UNIQUE NOT NULL REFERENCES jobs(id)
);

CREATE TABLE weight_controls (
    id uuid PRIMARY KEY,
    project_id uuid NOT NULL,
    actor text NOT NULL,
    request jsonb NOT NULL,
    version_id uuid UNIQUE NOT NULL REFERENCES model_versions(id)
);

CREATE TABLE experiment_sessions (
    id uuid PRIMARY KEY,
    org_id uuid NOT NULL,
    project_id uuid NOT NULL,
    owner_id uuid NOT NULL,
    plan jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    deadline timestamptz NOT NULL,
    stopped boolean NOT NULL DEFAULT false,
    runs integer NOT NULL DEFAULT 0,
    gpu_seconds bigint NOT NULL DEFAULT 0,
    spend double precision NOT NULL DEFAULT 0
);
CREATE INDEX experiment_owner ON experiment_sessions(project_id,owner_id,created_at DESC);

-- The bound request is also the approval. A ticket is private and stable across retries.
CREATE TABLE experiment_journal (
    session_id uuid NOT NULL REFERENCES experiment_sessions(id),
    id uuid NOT NULL,
    ticket uuid UNIQUE NOT NULL,
    actor text NOT NULL,
    tool text NOT NULL,
    arguments jsonb NOT NULL,
    reason text NOT NULL,
    state text NOT NULL CHECK (state IN ('pending','declined','reserved','done','failed')),
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    approved_at timestamptz,
    result jsonb,
    PRIMARY KEY(session_id,id)
);
CREATE INDEX experiment_history ON experiment_journal(session_id,created_at);
