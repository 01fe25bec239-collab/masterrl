-- Project roles remain necessary. Queue grants and clearance are per principal and task.
CREATE TABLE feedback_members (
    task_id uuid NOT NULL REFERENCES feedback_tasks(id),
    principal text NOT NULL,
    pii_allowed boolean NOT NULL DEFAULT false,
    PRIMARY KEY (task_id, principal)
);

-- Also protect items imported before the queue grants existed.
ALTER TABLE feedback_items ADD COLUMN restricted_pii boolean GENERATED ALWAYS AS (
    coalesce(origin->>'sensitivity' = 'restricted-pii', false)
    OR coalesce(origin->>'pii' = 'true', false)
    OR coalesce(origin->>'restricted_pii' = 'true', false)
) STORED;

-- Edits replace votes, including edits to a skip. Keep skips for quality statistics.
CREATE INDEX feedback_superseded ON feedback_records(supersedes_id) WHERE supersedes_id IS NOT NULL;
CREATE VIEW feedback_current_records AS
    SELECT DISTINCT ON (r.task_id, r.item_id, r.annotator) r.*
    FROM feedback_records r
    WHERE NOT EXISTS (SELECT FROM feedback_records s WHERE s.supersedes_id = r.id)
    ORDER BY r.task_id, r.item_id, r.annotator, r.created_at DESC, r.id DESC;

CREATE VIEW feedback_human_votes AS
    SELECT * FROM feedback_current_records WHERE annotator_kind = 'human' AND value IS NOT NULL;

-- Store the mutation and its replay result in one transaction. A task belongs to one
-- project. For item actions the target is the item id, otherwise the task id.
CREATE TABLE feedback_receipts (
    task_id uuid NOT NULL REFERENCES feedback_tasks(id),
    actor text NOT NULL,
    action text NOT NULL,
    target uuid NOT NULL,
    request_key text NOT NULL,
    request_hash text NOT NULL,
    result jsonb NOT NULL,
    PRIMARY KEY (task_id, actor, action, target, request_key)
);
