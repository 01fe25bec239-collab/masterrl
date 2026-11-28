-- The first version identifies the immutable test cases in the definition's golden set.
ALTER TABLE reward_definitions ADD COLUMN golden_version_id uuid REFERENCES reward_versions(id);

UPDATE reward_definitions d
SET golden_version_id = (
    SELECT v.id FROM reward_versions v
    WHERE v.reward_id = d.id AND v.state IN ('PUBLISHED', 'DEPRECATED')
    ORDER BY v.published_at NULLS LAST, v.version_no
    LIMIT 1
);

-- Earlier workers staged samples in the verification payload until event delivery.
UPDATE reward_reports
SET golden_samples = prepared_result #> '{Ok,Preview,golden_samples}'
WHERE mode = 'preview' AND golden_samples IS NULL
  AND prepared_result #> '{Ok,Preview,golden_samples}' IS NOT NULL;
