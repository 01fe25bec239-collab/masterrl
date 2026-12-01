-- Launch and archive indexing use the same privacy decision. Unknown runs or
-- dataset versions are never permission to stage sample text.
CREATE FUNCTION rollout_archive_allowed(owning_org uuid, source_run uuid)
RETURNS boolean LANGUAGE sql STABLE AS $$
    SELECT EXISTS (
        SELECT 1 FROM run_configs c
        WHERE c.org_id = owning_org AND c.run_id = source_run
          AND NOT EXISTS (
              SELECT 1 FROM unnest(c.dataset_version_ids) AS dataset(id)
              LEFT JOIN dataset_versions v ON v.id = dataset.id AND v.org_id = c.org_id
              WHERE v.id IS NULL OR dataset_version_is_restricted(v.id)
          )
    )
$$;
