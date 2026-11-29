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
