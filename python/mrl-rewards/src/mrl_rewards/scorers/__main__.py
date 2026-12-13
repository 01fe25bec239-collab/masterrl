"""Start a managed HF scorer in a Reward role with a staged, read-only model."""

import argparse
import signal
import threading
from pathlib import Path

from mrl_rewards.exec.main import read_nonce
from mrl_rewards.exec.server import serve
from mrl_rewards.scorers import service
from mrl_rewards.scorers.seqcls import Batcher, SequenceClassifier


def main() -> None:
    """Read the attempt nonce on an inherited descriptor and serve the worker socket."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--model-version", required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--reward-version-id", required=True)
    parser.add_argument("--listen", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--nonce-fd", type=int, default=5)
    args = parser.parse_args()
    nonce = read_nonce(args.nonce_fd)
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda _signum, _frame: stop.set())
    signal.signal(signal.SIGINT, lambda _signum, _frame: stop.set())
    worker = Batcher(SequenceClassifier(args.model, args.manifest_sha256, device=args.device))
    try:
        svc = service(
            args.bundle,
            args.reward_version_id,
            nonce,
            models={(args.model_version, args.manifest_sha256): worker},
            judges={},
        )
        try:
            server, _ = serve(svc, args.listen)
            try:
                svc.audit(
                    "ready",
                    model_version=args.model_version,
                    head="sequence_classification",
                    content_sha256=svc.bundle.content_sha256,
                )
                stop.wait()
            finally:
                server.stop(2).wait()
        finally:
            svc.close()
    finally:
        worker.close()


if __name__ == "__main__":
    main()
