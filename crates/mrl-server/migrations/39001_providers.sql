-- P39 bring-your-own AI providers: the registry (no keys: a provider names a secret whose
-- value lives in the keychain), the local record of terms-notice acknowledgements, and which
-- jobs used which provider for what (shown with the provider and in feedback provenance).

CREATE TABLE ai_providers (
    id               uuid PRIMARY KEY,
    org_id           uuid NOT NULL,
    project_id       uuid NOT NULL,
    name             text NOT NULL CHECK (name ~ '^[a-z0-9]([a-z0-9._-]{0,62}[a-z0-9])?$'),
    kind             text NOT NULL CHECK (kind IN ('openai_compatible', 'anthropic', 'gemini',
                                                   'local', 'masterrl_model', 'custom_command')),
    -- Local servers: which one (sets the default address and the request shape).
    server           text CHECK (server IN ('ollama', 'lm_studio', 'vllm', 'llama_cpp', 'mlx')),
    base_url         text CHECK (length(base_url) <= 2048),
    model            text NOT NULL DEFAULT '' CHECK (length(model) <= 256),
    -- MasterRL model versions served on a connected machine.
    model_version_id uuid,
    -- The secret (P19 `secrets_metadata`) holding the API key; its value never lands here.
    secret_id        uuid,
    -- Open-weight or local models never need the terms notice.
    open_weight      boolean NOT NULL,
    terms_url        text CHECK (length(terms_url) <= 2048),
    -- {requests_per_minute, max_concurrency, timeout_seconds, cache, max_spend_usd_per_job,
    --  price_in_per_mtok, price_out_per_mtok}
    limits           jsonb NOT NULL,
    -- Custom commands: {program, args[], network, read_paths[], timeout_seconds,
    -- output_limit_bytes}. The prompt goes to the command's standard input.
    command          jsonb,
    created_by       text NOT NULL,
    created_at       timestamptz NOT NULL DEFAULT now(),
    updated_at       timestamptz NOT NULL DEFAULT now(),
    -- Removed providers stay for the records that name them.
    deleted_at       timestamptz,
    CHECK ((kind = 'custom_command') = (command IS NOT NULL)),
    CHECK (kind <> 'local' OR server IS NOT NULL),
    CHECK (kind <> 'masterrl_model' OR model_version_id IS NOT NULL)
);

CREATE UNIQUE INDEX ai_providers_live_name ON ai_providers (org_id, project_id, name)
    WHERE deleted_at IS NULL;
CREATE INDEX ai_providers_project ON ai_providers (project_id, created_at);

-- One row per person, provider, use and notice text. Kept locally; never synced.
CREATE TABLE provider_notice_acks (
    id               uuid PRIMARY KEY,
    org_id           uuid NOT NULL,
    project_id       uuid NOT NULL,
    provider_id      uuid NOT NULL REFERENCES ai_providers (id),
    use_kind         text NOT NULL CHECK (use_kind IN ('judge_rewards', 'ai_labels',
                                                       'teacher_outputs', 'synthetic_data')),
    notice           text NOT NULL CHECK (notice ~ '^[a-z][a-z0-9_]{1,39}$'),
    version          integer NOT NULL CHECK (version >= 1),
    text_sha256      text NOT NULL CHECK (text_sha256 ~ '^[0-9a-f]{64}$'),
    acknowledged_by  text NOT NULL,
    acknowledged_at  timestamptz NOT NULL DEFAULT now(),
    UNIQUE (provider_id, use_kind, notice, version, text_sha256, acknowledged_by)
);

-- Which job used a provider for what, with the provider as it was then and the notices
-- that were acknowledged.
CREATE TABLE provider_uses (
    id               uuid PRIMARY KEY,
    org_id           uuid NOT NULL,
    project_id       uuid NOT NULL,
    provider_id      uuid NOT NULL REFERENCES ai_providers (id),
    use_kind         text NOT NULL CHECK (use_kind IN ('judge_rewards', 'ai_labels',
                                                       'teacher_outputs', 'synthetic_data',
                                                       'evaluation', 'candidates')),
    job_id           uuid,
    feedback_task_id uuid,
    provider         jsonb NOT NULL,
    notices          jsonb NOT NULL DEFAULT '[]',
    used_by          text NOT NULL,
    created_at       timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX provider_uses_provider ON provider_uses (provider_id, created_at DESC);
CREATE INDEX provider_uses_job ON provider_uses (job_id);
