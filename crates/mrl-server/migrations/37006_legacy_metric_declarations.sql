-- Before another delivery can flag the series, preserve what was known at
-- upgrade. Mixed series cannot vouch for individual legacy readings. Probe
-- calibration always requires an explicit declaration on the reading itself.
UPDATE metric_points p
SET declared = s.declared
FROM metric_series s
WHERE p.series_id = s.id AND p.declared IS NULL
  AND s.name <> 'rl/sampling/probe_logp_diff_mean_v0';
