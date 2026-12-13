-- Keep the requesting principal intact across a human decision.
ALTER TABLE experiment_journal ADD COLUMN decided_by text;
-- A promotion may have returned an already-open P32 request. Never submit it twice.
ALTER TABLE experiment_journal ADD COLUMN promotion_dispatched boolean NOT NULL DEFAULT false;
