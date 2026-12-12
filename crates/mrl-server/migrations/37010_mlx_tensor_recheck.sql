-- Earlier MLX checks did not bind the weights and optimizer to the pinned model.
-- Recheck both accepted and rejected saves before they can guide retention or recovery.
UPDATE checkpoints SET hf_resume_files = NULL, hf_last_check = NULL
 WHERE state = 'COMMITTED' AND layout = 'mlx-sft-v1' AND kind <> 'weights_only'
   AND hf_resume_files IS NOT NULL;
