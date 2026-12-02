import tempfile
import unittest
from pathlib import Path

import pyarrow.parquet as pq
from archive import RolloutArchive, sampled


class Sampling(unittest.TestCase):
    def test_privacy_warmup_tails_failures_and_stable_uniform_sample(self):
        rows = [
            {"sample_id": str(i), "reward_total": i, "status": "TIMEOUT" if i == 500 else "OK"}
            for i in range(1000)
        ]

        def choose(batch, restricted=False):
            return sampled(rows, batch_no=batch, restricted_pii=restricted, run_id="run_1")

        assert choose(0, True) == []
        assert choose(49) == rows
        chosen = choose(50)
        assert chosen == choose(50)
        assert chosen == sampled(iter(rows), batch_no=50, restricted_pii=False, run_id="run_1")
        assert all(r in chosen for r in rows[:10] + rows[-10:] + rows[500:501])
        assert 21 < len(chosen) < 100

    def test_parquet_is_staged_only_for_allowed_text(self):
        rows = [{"sample_id": "s1", "reward_total": 0.5, "status": "OK", "completion": "answer"}]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            assert RolloutArchive(root, "r", True).stage(rows, policy_version=2, batch_no=0) is None
            assert list(root.iterdir()) == []
            key = RolloutArchive(root, "r", False).stage(rows, policy_version=2, batch_no=0)
            assert key == "rollouts/2/0.parquet"
            assert pq.read_table(root / key).to_pylist() == rows

    def test_launch_policy_precedes_staging_and_descriptor_matches_file(self):
        rows = [{"sample_id": "cpu", "reward_total": 1.0, "status": "OK", "completion": "test"}]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            archive = RolloutArchive.from_launch(root, "run_1", {})
            assert archive.stage_batch(rows, policy_version=9, batch_no=0) is None
            assert list(root.iterdir()) == []
            archive = RolloutArchive.from_launch(root, "run_1", {"rollout_archive_allowed": True})
            descriptor = archive.stage_batch(rows, policy_version=9, batch_no=0)
            path = root / "rollouts/9/0.parquet"
            assert descriptor is not None
            assert descriptor["size"] == path.stat().st_size
            assert len(descriptor["sha256"]) == 64
            assert pq.read_table(path).to_pylist() == rows

    def test_optional_fields_and_conflicting_replays(self):
        rows = [
            {"sample_id": "first", "components": {}},
            {"sample_id": "second", "components": {"score": 0.5}, "episode": {"turns": 2}},
        ]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            archive = RolloutArchive(root, "r", False)
            key = archive.stage(rows, policy_version=2, batch_no=0)
            assert key is not None
            dest = root / key
            original = dest.read_bytes()
            assert pq.read_table(dest).column("episode").to_pylist() == [None, {"turns": 2}]
            assert archive.stage(iter(rows), policy_version=2, batch_no=0) == key
            with self.assertRaisesRegex(ValueError, "different archive"):  # noqa: PT027
                archive.stage(rows[:1], policy_version=2, batch_no=0)
            assert dest.read_bytes() == original
