-- Only a new placement can attest to the precision the ranks used.
-- Earlier attempts can supply verified model weights, not a full resume.
ALTER TABLE trainer_gangs ADD COLUMN effective_precision text
    CHECK (effective_precision IN ('fp32','fp16','bf16'));
