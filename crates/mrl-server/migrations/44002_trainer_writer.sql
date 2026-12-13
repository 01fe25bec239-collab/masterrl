-- A single checkpoint writer for distributed training. Ordinary commands
-- keep the existing recipient selection.
CREATE FUNCTION trainer_writer(attempt uuid, node uuid) RETURNS boolean
LANGUAGE sql STABLE AS $$
    SELECT NOT EXISTS (SELECT FROM trainer_gangs WHERE attempt_id=attempt)
        OR EXISTS (SELECT FROM attempt_placements WHERE attempt_id=attempt
                    AND node_id=node AND role='trainer' AND node_rank=0)
$$;

-- Recheck any distributed checkpoints created before the shard proof.
UPDATE checkpoints SET hf_resume_files=NULL, hf_last_check=NULL
WHERE state='COMMITTED' AND attempt_id IN (SELECT attempt_id FROM trainer_gangs);
