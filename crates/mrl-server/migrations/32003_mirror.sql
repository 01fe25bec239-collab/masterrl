-- P32 optional mirroring: each READY evaluation sent once to each configured MLflow or
-- Weights & Biases target. Off unless `[mirror] enabled = true`.
CREATE TABLE mirror_deliveries (
    target        text NOT NULL CHECK (target ~ '^[a-z0-9]([a-z0-9-]{0,38}[a-z0-9])?$'),
    evaluation_id uuid NOT NULL REFERENCES evaluations (id),
    org_id        uuid NOT NULL,
    state         text NOT NULL CHECK (state IN ('SENT', 'FAILED')),
    attempts      integer NOT NULL DEFAULT 1 CHECK (attempts >= 1),
    -- Why the last attempt failed, in plain words (never a secret).
    last_error    text CHECK (length(last_error) <= 1000),
    -- The target's id for what was sent (MLflow run id, W&B run name).
    remote_ref    text,
    next_at       timestamptz,
    updated_at    timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (target, evaluation_id),
    CHECK ((state = 'FAILED') = (next_at IS NOT NULL))
);

CREATE INDEX mirror_deliveries_retry ON mirror_deliveries (target, next_at) WHERE state = 'FAILED';
