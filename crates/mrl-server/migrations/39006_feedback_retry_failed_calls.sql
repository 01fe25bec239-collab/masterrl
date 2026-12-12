-- Outages and exhausted budgets are attempts, not judgments. Preserve their history
-- while allowing a later run to settle the same item once for this provider.
DROP INDEX feedback_records_ai_once;
CREATE UNIQUE INDEX feedback_records_ai_once ON feedback_records (item_id, provider_id)
    WHERE annotator_kind = 'ai_judge' AND skip_reason IS DISTINCT FROM 'call_failed';
