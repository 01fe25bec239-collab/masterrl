-- Resolve auto once, from the devices held for this attempt. Every rank
-- needs the same scaler. Native NVIDIA bf16 starts at compute capability 8.
CREATE FUNCTION trainer_precision(attempt uuid) RETURNS text
LANGUAGE sql STABLE AS $$
    SELECT COALESCE(
        (SELECT NULLIF(rc.resolved #>> '{common,precision}', 'auto')
         FROM job_attempts a JOIN jobs j ON j.id=a.job_id
         JOIN run_configs rc ON rc.run_id=j.run_id AND rc.org_id=j.org_id
         WHERE a.id=attempt),
        (SELECT CASE WHEN count(*)=0 THEN 'fp32'
                     WHEN bool_and(d.arch ~ '^sm_([89][0-9]|[1-9][0-9]{2,})$') THEN 'bf16'
                     ELSE 'fp16' END
         FROM resource_reservations r JOIN reservation_devices h ON h.reservation_id=r.id
         JOIN gpu_devices d ON d.id=h.gpu_device_id WHERE r.attempt_id=attempt)
    )
$$;

ALTER TABLE trainer_gangs ADD COLUMN effective_precision text;
UPDATE trainer_gangs SET effective_precision=trainer_precision(attempt_id);
ALTER TABLE trainer_gangs ALTER COLUMN effective_precision SET NOT NULL;
ALTER TABLE trainer_gangs ADD CHECK (effective_precision IN ('fp32','fp16','bf16'));

-- Recheck Trainer metadata and auto-precision proofs from earlier releases.
UPDATE checkpoints SET hf_resume_files=NULL, hf_last_check=NULL
WHERE state='COMMITTED' AND attempt_id IN (SELECT attempt_id FROM trainer_gangs);
