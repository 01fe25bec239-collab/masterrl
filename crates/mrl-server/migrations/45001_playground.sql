-- Each session is one immutable deployment revision. A new start needs a fresh id.
CREATE TABLE playground_sessions (
    id uuid PRIMARY KEY,
    org_id uuid NOT NULL,
    project_id uuid NOT NULL,
    owner_id text NOT NULL,
    subject text NOT NULL,
    engine text NOT NULL,
    node_id uuid NOT NULL REFERENCES compute_nodes,
    reservation_id uuid UNIQUE NOT NULL REFERENCES resource_reservations,
    launch_id uuid NOT NULL,
    idle_minutes integer NOT NULL CHECK (idle_minutes BETWEEN 1 AND 1440),
    state text NOT NULL CHECK (state IN ('STARTING','READY','STOPPING','STOPPED','FAILED')),
    created_at timestamptz NOT NULL DEFAULT now(),
    used_at timestamptz NOT NULL DEFAULT now(),
    health_at timestamptz,
    lease_until timestamptz NOT NULL,
    last_seq bigint NOT NULL DEFAULT 0,
    training_template text,
    warning boolean NOT NULL DEFAULT false,
    members text[] NOT NULL DEFAULT '{}'
);
CREATE INDEX playground_project ON playground_sessions (org_id,project_id,created_at DESC);
CREATE INDEX playground_active ON playground_sessions (lease_until)
    WHERE state IN ('STARTING','READY','STOPPING');

CREATE TABLE playground_keys (
    session_id uuid NOT NULL REFERENCES playground_sessions,
    member_id text NOT NULL,
    digest bytea NOT NULL UNIQUE,
    PRIMARY KEY(session_id,member_id)
);

-- In-flight generation, including the last frame accepted by the core. No history.
CREATE TABLE playground_generations (
    id uuid PRIMARY KEY,
    session_id uuid NOT NULL REFERENCES playground_sessions,
    command_id uuid NOT NULL,
    expires_at timestamptz NOT NULL DEFAULT now() + interval '160 seconds',
    content text NOT NULL DEFAULT '',
    prompt_tokens integer,
    completion_tokens integer,
    rejected boolean NOT NULL DEFAULT false
);
CREATE UNIQUE INDEX playground_busy ON playground_generations(session_id)
    WHERE completion_tokens IS NULL AND NOT rejected;

CREATE TABLE playground_prompts (
    org_id uuid NOT NULL,
    project_id uuid NOT NULL,
    owner_id text NOT NULL,
    name text NOT NULL,
    prompts text[] NOT NULL,
    PRIMARY KEY(org_id, project_id, owner_id, name)
);
