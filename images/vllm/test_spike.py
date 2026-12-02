import io
import threading
import unittest
from contextlib import redirect_stdout
from subprocess import TimeoutExpired
from unittest.mock import patch

import spike


class Spike(unittest.TestCase):
    def test_sampler_failure_prevents_a_peak_report(self):
        failed = threading.Event()
        is_sample = iter((False, True))

        def gpu_used():
            if not next(is_sample):
                return 100
            failed.set()
            raise TimeoutExpired("nvidia-smi", 5)

        def measure(_args):
            assert failed.wait(3), "GPU sampling did not run"
            return {"tokens": 32}

        output = io.StringIO()
        with (
            patch("sys.argv", ["spike.py", "/model", "hf"]),
            patch.object(spike, "gpu_used", side_effect=gpu_used),
            patch.object(spike, "measure", side_effect=measure),
            redirect_stdout(output),
            self.assertRaises(TimeoutExpired),  # noqa: PT027
        ):
            spike.main()
        assert output.getvalue() == ""
