ALTER TABLE ai_providers
    ADD COLUMN display_name text CHECK (length(display_name) BETWEEN 1 AND 256),
    ADD COLUMN limits_revision bigint NOT NULL DEFAULT 0;
