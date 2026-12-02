-- P32 Evaluation Lab, part 2: user-brought benchmarks with immutable versions, evaluations
-- scored in the sandbox after their run, and promotion gates with approvals.

CREATE TABLE benchmarks (
    id           uuid PRIMARY KEY,
    org_id       uuid NOT NULL,
    project_id   uuid NOT NULL,
    name         text NOT NULL CHECK (name ~ '^[a-z0-9]([a-z0-9._-]{0,98}[a-z0-9])?$'),
    description  text NOT NULL DEFAULT '' CHECK (length(description) <= 2000),
    -- How many promotion decisions used results on this benchmark (overfitting warning).
    reuse_count  bigint NOT NULL DEFAULT 0 CHECK (reuse_count >= 0),
    created_by   text NOT NULL,
    created_at   timestamptz NOT NULL DEFAULT now(),
    UNIQUE (org_id, project_id, name)
);

CREATE TABLE benchmark_versions (
    id             uuid PRIMARY KEY,
    benchmark_id   uuid NOT NULL REFERENCES benchmarks (id),
    org_id         uuid NOT NULL,
    project_id     uuid NOT NULL,
    seq            integer NOT NULL CHECK (seq >= 1),
    -- What was asked for: {source, mapping, scoring, output} (benchmark/v1).
    spec           jsonb NOT NULL,
    spec_sha256    text NOT NULL CHECK (spec_sha256 ~ '^[0-9a-f]{64}$'),
    -- The uploads the version was built from (their content hashes are part of spec_sha256).
    upload_sha256s text[] NOT NULL DEFAULT '{}',
    state          text NOT NULL DEFAULT 'IMPORTING'
                   CHECK (state IN ('IMPORTING', 'CHECKING', 'READY', 'INVALID')),
    state_reason   jsonb,
    -- After the import: the mapping, scoring and output in effect, the row count and a
    -- preview of the first mapped items.
    resolved       jsonb,
    row_count      bigint CHECK (row_count >= 0),
    preview        jsonb,
    -- The import job's outputs (the eval.v1 folder, its hashes and the scoring script).
    artifact_id    uuid,
    has_script     boolean NOT NULL DEFAULT false,
    import_job_id  uuid UNIQUE,
    check_job_id   uuid UNIQUE,
    -- The 5-sample dry run's summary.
    dry_run        jsonb,
    created_by     text NOT NULL,
    created_at     timestamptz NOT NULL DEFAULT now(),
    ready_at       timestamptz,
    UNIQUE (benchmark_id, seq),
    UNIQUE (benchmark_id, spec_sha256),
    CHECK (state <> 'READY' OR (artifact_id IS NOT NULL AND resolved IS NOT NULL))
);

-- What a version is built from never changes and versions are never deleted (a project
-- move may still change the org). The import fills in the results once.
CREATE FUNCTION benchmark_versions_frozen() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP = 'DELETE' THEN
        RAISE EXCEPTION 'benchmark versions are never deleted';
    END IF;
    IF NEW.id <> OLD.id OR NEW.benchmark_id <> OLD.benchmark_id OR NEW.seq <> OLD.seq
       OR NEW.spec <> OLD.spec OR NEW.spec_sha256 <> OLD.spec_sha256
       OR NEW.upload_sha256s <> OLD.upload_sha256s OR NEW.project_id <> OLD.project_id
       OR NEW.created_by <> OLD.created_by OR NEW.created_at <> OLD.created_at THEN
        RAISE EXCEPTION 'benchmark versions are immutable';
    END IF;
    IF OLD.state IN ('READY', 'INVALID') AND (NEW.state <> OLD.state
       OR NEW.resolved IS DISTINCT FROM OLD.resolved OR NEW.artifact_id IS DISTINCT FROM OLD.artifact_id
       OR NEW.row_count IS DISTINCT FROM OLD.row_count OR NEW.dry_run IS DISTINCT FROM OLD.dry_run) THEN
        RAISE EXCEPTION 'a settled benchmark version never changes';
    END IF;
    RETURN NEW;
END $$;

CREATE TRIGGER benchmark_versions_frozen
    BEFORE UPDATE OR DELETE ON benchmark_versions
    FOR EACH ROW EXECUTE FUNCTION benchmark_versions_frozen();

-- Benchmark items that share a prompt with a training dataset version of the project
-- (P27's leakage hashes), found by the import.
CREATE TABLE benchmark_contamination (
    benchmark_version_id        uuid NOT NULL REFERENCES benchmark_versions (id),
    training_dataset_version_id uuid NOT NULL,
    org_id                      uuid NOT NULL,
    overlapping_rows            bigint NOT NULL CHECK (overlapping_rows >= 0),
    overlap_ratio               double precision NOT NULL CHECK (overlap_ratio BETWEEN 0 AND 1),
    PRIMARY KEY (benchmark_version_id, training_dataset_version_id)
);

-- Column-mapping previews: one BENCHMARK import job in preview mode each.
CREATE TABLE benchmark_previews (
    job_id     uuid PRIMARY KEY,
    org_id     uuid NOT NULL,
    project_id uuid NOT NULL,
    created_by text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

-- Suites may read benchmark versions as well as dataset versions.
ALTER TABLE eval_suite_versions ADD COLUMN benchmark_version_ids uuid[] NOT NULL DEFAULT '{}';

CREATE OR REPLACE FUNCTION eval_suite_versions_frozen() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP = 'DELETE' THEN
        RAISE EXCEPTION 'evaluation suite versions are never deleted';
    END IF;
    IF NEW.id <> OLD.id OR NEW.suite_id <> OLD.suite_id OR NEW.seq <> OLD.seq
       OR NEW.spec <> OLD.spec OR NEW.spec_sha256 <> OLD.spec_sha256
       OR NEW.dataset_version_ids <> OLD.dataset_version_ids
       OR NEW.benchmark_version_ids <> OLD.benchmark_version_ids
       OR NEW.project_id <> OLD.project_id OR NEW.created_by <> OLD.created_by
       OR NEW.created_at <> OLD.created_at THEN
        RAISE EXCEPTION 'evaluation suite versions are immutable';
    END IF;
    RETURN NEW;
END $$;

-- Evaluations with scoring scripts or reward metrics are SCORING between their run and the
-- sandboxed scoring job (EVAL_SCORE, served by the REWARD_PREVIEW job kind).
DO $$
DECLARE c text;
BEGIN
    FOR c IN SELECT conname FROM pg_constraint
              WHERE conrelid = 'evaluations'::regclass AND contype = 'c'
                AND (pg_get_constraintdef(oid) LIKE '%results_checkpoint_id%'
                     OR pg_get_constraintdef(oid) LIKE '%''PENDING''%')
    LOOP
        EXECUTE format('ALTER TABLE evaluations DROP CONSTRAINT %I', c);
    END LOOP;
END $$;

ALTER TABLE evaluations
    ADD COLUMN scoring_job_id uuid UNIQUE,
    ADD CONSTRAINT evaluations_state CHECK (state IN ('PENDING', 'SCORING', 'READY', 'FAILED')),
    ADD CONSTRAINT evaluations_results CHECK (
        (state IN ('SCORING', 'READY')) = (results_checkpoint_id IS NOT NULL)
        OR (state = 'FAILED')),
    ADD CONSTRAINT evaluations_scoring CHECK (state <> 'SCORING' OR scoring_job_id IS NOT NULL);

-- Promotion (S13-T10): one policy per project, requests with their gate results, approvals.
CREATE TABLE promotion_policies (
    org_id     uuid NOT NULL,
    project_id uuid NOT NULL,
    -- promotion-policy/v1: {gates: [...], approvals}.
    policy     jsonb NOT NULL,
    updated_by text NOT NULL,
    updated_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (org_id, project_id)
);

CREATE TABLE promotions (
    id               uuid PRIMARY KEY,
    org_id           uuid NOT NULL,
    project_id       uuid NOT NULL,
    model_version_id uuid NOT NULL REFERENCES model_versions (id),
    -- REQUESTED: gates passed, waiting for approvals; BLOCKED: a gate failed (nothing moved).
    state            text NOT NULL CHECK (state IN ('REQUESTED', 'BLOCKED', 'APPROVED', 'REJECTED')),
    -- The policy as it was when the request was made, and the last gate results.
    policy           jsonb NOT NULL,
    gates            jsonb NOT NULL,
    note             text NOT NULL DEFAULT '' CHECK (length(note) <= 2000),
    requested_by     text NOT NULL,
    requested_at     timestamptz NOT NULL DEFAULT now(),
    decided_by       text,
    decided_at       timestamptz,
    CHECK ((state IN ('APPROVED', 'REJECTED')) = (decided_at IS NOT NULL))
);

CREATE UNIQUE INDEX promotions_open ON promotions (model_version_id) WHERE state = 'REQUESTED';
CREATE INDEX promotions_project ON promotions (org_id, project_id, requested_at DESC);

CREATE TABLE promotion_approvals (
    promotion_id uuid NOT NULL REFERENCES promotions (id),
    org_id       uuid NOT NULL,
    approver     text NOT NULL,
    decision     text NOT NULL CHECK (decision IN ('APPROVE', 'REJECT')),
    comment      text NOT NULL DEFAULT '' CHECK (length(comment) <= 2000),
    created_at   timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (promotion_id, approver)
);
