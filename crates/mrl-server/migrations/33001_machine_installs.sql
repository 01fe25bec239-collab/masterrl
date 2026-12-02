-- P33: one-click agent installs (over SSH, or on the computer running the core) and the
-- latest Environment Doctor report of each machine.
CREATE TABLE machine_installs (
  id uuid PRIMARY KEY,
  org_id uuid NULL,                                   -- the pool's org (NULL: platform pool)
  pool_id uuid NOT NULL REFERENCES compute_pools (id) ON DELETE CASCADE,
  target text NOT NULL CHECK (length(target) BETWEEN 1 AND 255),  -- 'this_computer' or the SSH host
  ssh_port integer NULL CHECK (ssh_port BETWEEN 1 AND 65535),
  ssh_user text NULL,
  state text NOT NULL DEFAULT 'RUNNING' CHECK (state IN ('RUNNING', 'SUCCEEDED', 'FAILED')),
  steps jsonb NOT NULL DEFAULT '[]',                  -- [{name, ok, detail}] in order
  code text NULL,                                     -- the failing step's guidance code
  detail text NULL,
  fingerprint text NULL,                              -- unknown SSH host key, to confirm
  platform jsonb NULL,                                -- {os, arch, wsl}
  node_id uuid NULL REFERENCES compute_nodes (id) ON DELETE SET NULL,
  created_by text NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(),
  alive_at timestamptz NOT NULL DEFAULT now(),        -- renewed while it runs
  finished_at timestamptz NULL,
  CHECK ((state = 'RUNNING') = (finished_at IS NULL))
);
-- One running install per machine of a pool.
CREATE UNIQUE INDEX machine_installs_one_running
  ON machine_installs (pool_id, lower(target)) WHERE state = 'RUNNING';
CREATE INDEX machine_installs_by_node ON machine_installs (node_id, created_at DESC);

CREATE TABLE machine_doctor_reports (
  node_id uuid PRIMARY KEY REFERENCES compute_nodes (id) ON DELETE CASCADE,
  report jsonb NOT NULL,
  source text NOT NULL CHECK (source IN ('ssh', 'local')),
  taken_at timestamptz NOT NULL DEFAULT now()
);
