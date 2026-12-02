-- The claim and result commit with the run action. The result may be a run inserted in this
-- transaction, so its foreign key is checked at commit.
CREATE TABLE run_action_results (
  org_id uuid NOT NULL,
  principal_id text NOT NULL,
  key text NOT NULL,
  fingerprint bytea NOT NULL,
  result_run_id uuid NOT NULL REFERENCES runs (id) ON DELETE CASCADE DEFERRABLE INITIALLY DEFERRED,
  PRIMARY KEY (org_id, principal_id, key)
);

-- An explicit in-place resume must never launch from scratch, even if its checkpoint
-- becomes unusable after the API transaction commits.
CREATE TABLE run_manual_resumes (
  run_id uuid PRIMARY KEY REFERENCES runs (id) ON DELETE CASCADE
);
