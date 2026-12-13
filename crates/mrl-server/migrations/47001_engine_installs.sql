-- Only publish an immutable version to the shared P24 catalog after a real machine
-- has prepared its signed runtime. Until then P24's generic host checks cannot enable it.
CREATE TABLE engine_installs (
    id uuid PRIMARY KEY,
    name text NOT NULL,
    version text NOT NULL,
    digest text UNIQUE NOT NULL,
    document text NOT NULL,
    signature text NOT NULL,
    lock_hash text NOT NULL,
    org text,
    approved_by text,
    status text NOT NULL CHECK (status IN ('PENDING_APPROVAL','PROBING','ENABLED','DISABLED')),
    UNIQUE(name, version)
);

CREATE TABLE engine_install_probes (
    install_id uuid NOT NULL REFERENCES engine_installs(id),
    node_id uuid NOT NULL REFERENCES compute_nodes(id) ON DELETE CASCADE,
    request_id uuid NOT NULL UNIQUE,
    expires_at timestamptz NOT NULL,
    state text NOT NULL CHECK (state IN ('PENDING','PREPARED','CHECKING','PASSED','FAILED')),
    PRIMARY KEY(install_id, node_id)
);
