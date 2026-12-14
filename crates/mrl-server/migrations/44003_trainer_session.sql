-- Readiness belongs to the CONTROL session that sent it.
ALTER TABLE scheduler_attempt_reports ADD COLUMN prepared_session bigint;

-- Earlier distributed proofs authenticated only the worker's own tensor list.
UPDATE checkpoints SET hf_resume_files=NULL, hf_last_check=NULL
WHERE state='COMMITTED' AND attempt_id IN (SELECT attempt_id FROM trainer_gangs);
