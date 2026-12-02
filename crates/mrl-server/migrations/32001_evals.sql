-- P32 Evaluation Lab: suites with immutable versions, evaluations (one EVAL run each), their
-- aggregate results (with 95% bootstrap intervals) and per-sample results.

CREATE TABLE eval_suites (
    id           uuid PRIMARY KEY,
    org_id       uuid NOT NULL,
    project_id   uuid NOT NULL,
    name         text NOT NULL CHECK (name ~ '^[a-z0-9]([a-z0-9._-]{0,98}[a-z0-9])?$'),
    description  text NOT NULL DEFAULT '' CHECK (length(description) <= 2000),
    -- Sealed suites show aggregates only; per-sample rows need promotions.approve.
    sealed       boolean NOT NULL DEFAULT false,
    -- How many promotion decisions used this suite's results (overfitting warning).
    reuse_count  bigint NOT NULL DEFAULT 0 CHECK (reuse_count >= 0),
    created_by   text NOT NULL,
    created_at   timestamptz NOT NULL DEFAULT now(),
    UNIQUE (org_id, project_id, name)
);

CREATE TABLE eval_suite_versions (
    id                  uuid PRIMARY KEY,
    suite_id            uuid NOT NULL REFERENCES eval_suites (id),
    org_id              uuid NOT NULL,
    project_id          uuid NOT NULL,
    seq                 integer NOT NULL CHECK (seq >= 1),
    -- The validated suite spec (eval-suite/v1).
    spec                jsonb NOT NULL,
    spec_sha256         text NOT NULL CHECK (spec_sha256 ~ '^[0-9a-f]{64}$'),
    -- Every dataset version the tasks read, in task order (staged as dataset_<n>).
    dataset_version_ids uuid[] NOT NULL,
    created_by          text NOT NULL,
    created_at          timestamptz NOT NULL DEFAULT now(),
    UNIQUE (suite_id, seq),
    UNIQUE (suite_id, spec_sha256)
);

-- A suite version's content never changes and it is never deleted (a project move may
-- still change its org).
CREATE FUNCTION eval_suite_versions_frozen() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP = 'DELETE' THEN
        RAISE EXCEPTION 'evaluation suite versions are never deleted';
    END IF;
    IF NEW.id <> OLD.id OR NEW.suite_id <> OLD.suite_id OR NEW.seq <> OLD.seq
       OR NEW.spec <> OLD.spec OR NEW.spec_sha256 <> OLD.spec_sha256
       OR NEW.dataset_version_ids <> OLD.dataset_version_ids
       OR NEW.project_id <> OLD.project_id OR NEW.created_by <> OLD.created_by
       OR NEW.created_at <> OLD.created_at THEN
        RAISE EXCEPTION 'evaluation suite versions are immutable';
    END IF;
    RETURN NEW;
END $$;

CREATE TRIGGER eval_suite_versions_frozen
    BEFORE UPDATE OR DELETE ON eval_suite_versions
    FOR EACH ROW EXECUTE FUNCTION eval_suite_versions_frozen();

CREATE TABLE evaluations (
    id                     uuid PRIMARY KEY,
    org_id                 uuid NOT NULL,
    project_id             uuid NOT NULL,
    -- The EVAL run (and through it the job) that produces the results.
    run_id                 uuid NOT NULL UNIQUE REFERENCES runs (id),
    suite_version_id       uuid NOT NULL REFERENCES eval_suite_versions (id),
    subject_kind           text NOT NULL CHECK (subject_kind IN ('model_version', 'checkpoint')),
    -- The model version evaluated, or the checkpoint's base model.
    model_version_id       uuid NOT NULL,
    checkpoint_id          uuid,
    baseline_evaluation_id uuid REFERENCES evaluations (id),
    state                  text NOT NULL DEFAULT 'PENDING'
                           CHECK (state IN ('PENDING', 'READY', 'FAILED')),
    state_reason           jsonb,
    -- The run's final checkpoint the results were read from.
    results_checkpoint_id  uuid,
    -- Plain-language warnings, like training data that overlaps the suite's datasets.
    warnings               jsonb NOT NULL DEFAULT '[]',
    created_by             text NOT NULL,
    created_at             timestamptz NOT NULL DEFAULT now(),
    finished_at            timestamptz,
    CHECK ((subject_kind = 'checkpoint') = (checkpoint_id IS NOT NULL)),
    CHECK ((state = 'READY') = (results_checkpoint_id IS NOT NULL))
);

CREATE INDEX evaluations_project ON evaluations (org_id, project_id, created_at DESC);
CREATE INDEX evaluations_subject ON evaluations (org_id, model_version_id, checkpoint_id);

CREATE TABLE evaluation_results (
    evaluation_id uuid NOT NULL REFERENCES evaluations (id),
    org_id        uuid NOT NULL,
    task          text NOT NULL,
    metric        text NOT NULL,
    value         double precision NOT NULL,
    ci_lo         double precision NOT NULL,
    ci_hi         double precision NOT NULL,
    n             integer NOT NULL CHECK (n >= 1),
    is_primary    boolean NOT NULL DEFAULT false,
    PRIMARY KEY (evaluation_id, task, metric),
    CHECK (ci_lo <= value AND value <= ci_hi)
);

CREATE TABLE evaluation_samples (
    evaluation_id uuid NOT NULL REFERENCES evaluations (id),
    org_id        uuid NOT NULL,
    task          text NOT NULL,
    sample_id     text NOT NULL,
    position      integer NOT NULL,
    input         text NOT NULL,
    reference     text,
    prediction    text NOT NULL,
    -- {metric: value} for this sample.
    scores        jsonb NOT NULL,
    PRIMARY KEY (evaluation_id, task, sample_id)
);

CREATE INDEX evaluation_samples_order ON evaluation_samples (evaluation_id, task, position);
