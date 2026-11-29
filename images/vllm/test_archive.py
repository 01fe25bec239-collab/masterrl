import unittest

from archive import sampled


class Sampling(unittest.TestCase):
    def test_privacy_warmup_tails_failures_and_stable_uniform_sample(self):
        rows = [
            {"sample_id": str(i), "reward_total": i, "status": "TIMEOUT" if i == 500 else "OK"}
            for i in range(1000)
        ]

        def choose(batch, restricted=False):
            return sampled(rows, batch_no=batch, restricted_pii=restricted, run_id="run_1")

        self.assertEqual(choose(0, True), [])
        self.assertEqual(choose(49), rows)
        chosen = choose(50)
        self.assertEqual(chosen, choose(50))
        self.assertTrue(all(r in chosen for r in rows[:10] + rows[-10:] + rows[500:501]))
        self.assertTrue(21 < len(chosen) < 100)
