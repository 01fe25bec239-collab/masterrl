ALTER TABLE rollout_attempt_policy
    ADD COLUMN reserved_through bigint CHECK (reserved_through >= base);
