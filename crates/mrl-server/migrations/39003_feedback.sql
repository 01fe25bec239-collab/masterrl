-- P39 feedback (15b S13-T02, T05, T06, T07): tasks with versioned guidelines, items with a
-- server-side side map, time-limited assignments, append-only records (human and AI),
-- resolutions of disputed items, exports to dataset versions, and AI labelling runs.

CREATE TABLE feedback_tasks (
    id                uuid PRIMARY KEY,
    org_id            uuid NOT NULL,
    project_id        uuid NOT NULL,
    name              text NOT NULL CHECK (name ~ '^[a-z0-9]([a-z0-9._-]{0,62}[a-z0-9])?$'),
    kind              text NOT NULL CHECK (kind IN ('thumbs', 'rating', 'pairwise', 'correction')),
    -- {scale_min, scale_max, overlap, gold_ratio, assignment_ttl_seconds, no_self_review,
    --  min_gold_accuracy, min_agreement}
    config            jsonb NOT NULL,
    state             text NOT NULL DEFAULT 'OPEN' CHECK (state IN ('OPEN', 'CLOSED')),
    guideline_version integer NOT NULL DEFAULT 1 CHECK (guideline_version >= 1),
    next_seq          integer NOT NULL DEFAULT 1,
    created_by        text NOT NULL,
    created_at        timestamptz NOT NULL DEFAULT now(),
    closed_at         timestamptz,
    CHECK ((state = 'CLOSED') = (closed_at IS NOT NULL))
);

CREATE UNIQUE INDEX feedback_tasks_name ON feedback_tasks (org_id, project_id, name);
CREATE INDEX feedback_tasks_project ON feedback_tasks (project_id, created_at);

-- Every guideline text a task ever had; records name the version their annotator saw.
CREATE TABLE annotation_guidelines (
    task_id    uuid NOT NULL REFERENCES feedback_tasks (id),
    version    integer NOT NULL CHECK (version >= 1),
    org_id     uuid NOT NULL,
    body       text NOT NULL CHECK (length(body) <= 65536),
    created_by text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (task_id, version)
);

CREATE TABLE feedback_items (
    id          uuid PRIMARY KEY,
    org_id      uuid NOT NULL,
    task_id     uuid NOT NULL REFERENCES feedback_tasks (id),
    seq         integer NOT NULL,
    prompt      text NOT NULL CHECK (length(prompt) BETWEEN 1 AND 65536),
    -- The answer to judge (thumbs, rating, correction) or the first of two (pairwise).
    response_a  text NOT NULL CHECK (length(response_a) <= 65536),
    response_b  text CHECK (length(response_b) <= 65536),
    -- Pairwise: true when response_b is shown on the left. Never sent to annotators.
    swapped     boolean NOT NULL DEFAULT false,
    -- A gold item's expected value, in the task's value shape.
    gold        jsonb,
    -- Where the responses came from: {generated_by, model_a, model_b, made_by}.
    origin      jsonb NOT NULL DEFAULT '{}',
    created_at  timestamptz NOT NULL DEFAULT now(),
    UNIQUE (task_id, seq)
);

CREATE TABLE feedback_assignments (
    id          uuid PRIMARY KEY,
    org_id      uuid NOT NULL,
    task_id     uuid NOT NULL REFERENCES feedback_tasks (id),
    item_id     uuid NOT NULL REFERENCES feedback_items (id),
    annotator   text NOT NULL,
    assigned_at timestamptz NOT NULL DEFAULT now(),
    expires_at  timestamptz NOT NULL,
    done_at     timestamptz,
    guideline_version integer NOT NULL,
    UNIQUE (item_id, annotator)
);

CREATE INDEX feedback_assignments_open ON feedback_assignments (task_id, annotator)
    WHERE done_at IS NULL;

CREATE TABLE feedback_records (
    id              uuid PRIMARY KEY,
    org_id          uuid NOT NULL,
    task_id         uuid NOT NULL REFERENCES feedback_tasks (id),
    item_id         uuid NOT NULL REFERENCES feedback_items (id),
    annotator       text NOT NULL,
    annotator_kind  text NOT NULL CHECK (annotator_kind IN ('human', 'ai_judge')),
    source          text NOT NULL CHECK (source IN ('human_pref', 'ai_pref')),
    -- AI labels: the provider and the judge template version.
    provider_id     uuid REFERENCES ai_providers (id),
    judge_template  integer,
    -- The label in the task's shape, sides already mapped back ({choice: a|b|tie}).
    value           jsonb,
    -- Skipped (or an AI label that couldn't be used): why.
    skip_reason     text CHECK (length(skip_reason) <= 200),
    guideline_version integer NOT NULL,
    time_ms         integer CHECK (time_ms >= 0),
    supersedes_id   uuid REFERENCES feedback_records (id),
    idempotency_key text CHECK (length(idempotency_key) <= 200),
    request_sha256  text,
    created_at      timestamptz NOT NULL DEFAULT now(),
    CHECK ((value IS NULL) <> (skip_reason IS NULL)),
    CHECK ((annotator_kind = 'ai_judge') = (source = 'ai_pref')),
    CHECK ((annotator_kind = 'ai_judge') = (provider_id IS NOT NULL))
);

CREATE UNIQUE INDEX feedback_records_key ON feedback_records (item_id, annotator, idempotency_key)
    WHERE idempotency_key IS NOT NULL;
CREATE INDEX feedback_records_item ON feedback_records (item_id, created_at);
CREATE INDEX feedback_records_task ON feedback_records (task_id, annotator);
-- One AI label per item and provider: a replayed labelling pass adds nothing.
CREATE UNIQUE INDEX feedback_records_ai_once ON feedback_records (item_id, provider_id)
    WHERE annotator_kind = 'ai_judge';

-- Records are append-only: an edit is a new record naming the one it supersedes. Only moving
-- a Solo owner's rows into a team org (P16 rehome) may change them, and only their org.
CREATE FUNCTION feedback_records_append_only() RETURNS trigger AS $$
BEGIN
  IF TG_OP = 'UPDATE'
     AND OLD.org_id = '00000000-0000-0000-0000-000000000000'
     AND to_jsonb(NEW) - 'org_id' = to_jsonb(OLD) - 'org_id' THEN
    RETURN NEW;
  END IF;
  RAISE EXCEPTION 'feedback_records rows cannot be changed or deleted';
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER feedback_records_read_only BEFORE UPDATE OR DELETE ON feedback_records
    FOR EACH ROW EXECUTE FUNCTION feedback_records_append_only();

-- A maintainer's decision for a disputed item (the latest one counts).
CREATE TABLE feedback_resolutions (
    id          uuid PRIMARY KEY,
    org_id      uuid NOT NULL,
    task_id     uuid NOT NULL REFERENCES feedback_tasks (id),
    item_id     uuid NOT NULL REFERENCES feedback_items (id),
    value       jsonb,
    discard     boolean NOT NULL DEFAULT false,
    resolved_by text NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT now(),
    CHECK (discard = (value IS NULL))
);

CREATE INDEX feedback_resolutions_item ON feedback_resolutions (item_id, created_at);

CREATE TABLE feedback_exports (
    id                 uuid PRIMARY KEY,
    org_id             uuid NOT NULL,
    task_id            uuid NOT NULL REFERENCES feedback_tasks (id),
    dataset_version_id uuid NOT NULL REFERENCES dataset_versions (id),
    -- {source, min_agreement, exclude_failing_gold, resolution, override}
    filters            jsonb NOT NULL,
    -- {rows, items, dropped: {...}, agreement, guideline_version, records_up_to}
    provenance         jsonb NOT NULL,
    request_key        text,
    request_hash       text,
    result             jsonb NOT NULL,
    created_by         text NOT NULL,
    created_at         timestamptz NOT NULL DEFAULT now()
);

CREATE UNIQUE INDEX feedback_exports_key ON feedback_exports (task_id, created_by, request_key)
    WHERE request_key IS NOT NULL;
CREATE INDEX feedback_exports_task ON feedback_exports (task_id, created_at);

-- AI labelling passes. One runs per provider at a time.
CREATE TABLE feedback_labelings (
    id          uuid PRIMARY KEY,
    org_id      uuid NOT NULL,
    task_id     uuid NOT NULL REFERENCES feedback_tasks (id),
    provider_id uuid NOT NULL REFERENCES ai_providers (id),
    -- The built-in job, or none when the core runs a custom command itself.
    job_id      uuid,
    item_ids    uuid[] NOT NULL,
    provider_revision bigint NOT NULL,
    guideline_version integer NOT NULL,
    state       text NOT NULL CHECK (state IN ('RUNNING', 'DONE', 'FAILED')),
    -- {labelled, inconsistent, invalid, skipped}
    counts      jsonb NOT NULL DEFAULT '{}',
    reason      jsonb,
    created_by  text NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT now(),
    finished_at timestamptz,
    CHECK ((state = 'RUNNING') = (finished_at IS NULL))
);

CREATE UNIQUE INDEX feedback_labelings_busy ON feedback_labelings (provider_id)
    WHERE state = 'RUNNING';
CREATE INDEX feedback_labelings_task ON feedback_labelings (task_id, created_at);
CREATE INDEX feedback_labelings_job ON feedback_labelings (job_id) WHERE job_id IS NOT NULL;
