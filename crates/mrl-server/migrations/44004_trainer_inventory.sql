-- Older checks accepted incomplete indexed models, altered architecture
-- settings and mismatched scaler state. Recheck before resume or conversion.
UPDATE checkpoints SET hf_resume_files=NULL, hf_last_check=NULL
WHERE state='COMMITTED' AND attempt_id IN (SELECT attempt_id FROM trainer_gangs);
