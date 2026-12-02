-- The gateway sets this only after it verifies the attempt while recording the message.
ALTER TABLE node_control_inbox ADD COLUMN admission_fenced boolean NOT NULL DEFAULT false;
