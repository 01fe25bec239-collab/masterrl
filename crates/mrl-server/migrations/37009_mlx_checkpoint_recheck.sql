-- Prior MLX saves have no proof. Include them in the bounded backfill queue.
DROP INDEX checkpoints_hf_unchecked;
CREATE INDEX checkpoints_hf_unchecked ON checkpoints (hf_last_check NULLS FIRST, committed_at DESC, id)
  WHERE state = 'COMMITTED' AND layout IN ('hf-trainer-v1','mlx-sft-v1')
    AND kind <> 'weights_only' AND hf_resume_files IS NULL;
