-- A stop command may expire or be interrupted. Keep its identity so the
-- core can request confirmation again without releasing the device.
ALTER TABLE playground_sessions
    DROP COLUMN clock_skew_seconds,
    ADD COLUMN stop_id uuid;
