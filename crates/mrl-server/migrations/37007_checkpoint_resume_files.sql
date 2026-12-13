-- Only the server fills this from the published HF files. NULL means unchecked
-- (including saves from before this migration), an empty array means unusable.
ALTER TABLE checkpoints ADD COLUMN hf_resume_files text[];

CREATE INDEX checkpoints_hf_unchecked ON checkpoints (committed_at DESC)
  WHERE state = 'COMMITTED' AND layout = 'hf-trainer-v1'
    AND kind <> 'weights_only' AND hf_resume_files IS NULL;
