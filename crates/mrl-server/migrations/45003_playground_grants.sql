-- Keys from older builds have no verifiable issuer. Require a new key for those sessions.
ALTER TABLE playground_keys ADD COLUMN issuer_token text, ADD COLUMN not_after timestamptz;
UPDATE playground_keys SET not_after = now();

-- Preserve the skew allowed when a grant was sent, even across a configuration change.
-- Older grants have no recorded bound, so allow the gateway maximum for those sessions.
ALTER TABLE playground_sessions ADD COLUMN clock_skew_seconds bigint NOT NULL DEFAULT 3600;
