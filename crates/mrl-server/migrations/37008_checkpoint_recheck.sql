-- Earlier proofs checked neither the trainer step nor whether a full save
-- contained base weights. Recheck them before using them for recovery.
ALTER TABLE checkpoints ADD COLUMN hf_last_check timestamptz;
UPDATE checkpoints SET hf_resume_files = NULL
 WHERE state = 'COMMITTED' AND layout = 'hf-trainer-v1' AND kind <> 'weights_only'
   AND hf_resume_files IS NOT NULL;

-- Keep each batch bounded even with a large backlog of storage failures.
DROP INDEX checkpoints_hf_unchecked;
CREATE INDEX checkpoints_hf_unchecked ON checkpoints (hf_last_check NULLS FIRST, committed_at DESC, id)
  WHERE state = 'COMMITTED' AND layout = 'hf-trainer-v1'
    AND kind <> 'weights_only' AND hf_resume_files IS NULL;
