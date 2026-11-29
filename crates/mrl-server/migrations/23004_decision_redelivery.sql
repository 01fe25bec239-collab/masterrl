-- P31 review #3: the CheckpointDecision command that carried a checkpoint's decision. One that
-- never ran (the agent restarted mid-command, or it expired) is sent again.
ALTER TABLE checkpoints ADD COLUMN decision_command_id uuid NULL;
