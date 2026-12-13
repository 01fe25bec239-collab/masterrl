"""Start a managed HF scorer in a Reward role with a staged, read-only model."""

import argparse
import json
import os
import signal
import sys
import threading
from importlib import import_module
from pathlib import Path
from typing import Any

from mrl_rewards.builtin.ai_judge import Judge
from mrl_rewards.exec.main import read_nonce
from mrl_rewards.exec.server import serve
from mrl_rewards.scorers import service
from mrl_rewards.scorers.seqcls import Batcher, SequenceClassifier


def _watch_agent() -> None:
    # Only the agent holds the write end. EOF also covers SIGKILL of the agent.
    sys.stdin.buffer.read(1)
    os._exit(1)


def _supervised() -> tuple[str, dict[str, Judge]]:
    launch: dict[str, Any] = json.loads(sys.stdin.buffer.readline(65536))
    threading.Thread(target=_watch_agent, daemon=True).start()
    judges: dict[str, Judge] = {}
    if settings := launch.get("provider"):
        providers = import_module("mrl_runtime.providers")
        if settings.get("shared_admission") is not True:
            raise ValueError("Judge admission is missing.")
        spec = providers.ProviderSpec.from_input(settings)
        judges[settings["id"]] = providers.ProviderClient(
            spec, key=os.environ.get("MRL_CREDENTIAL_PROVIDER_KEY"), wait_seconds=25.0
        )
    return launch["nonce"], judges


def main() -> None:
    """Read the attempt nonce on an inherited descriptor and serve the worker socket."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--model-version")
    parser.add_argument("--manifest-sha256")
    parser.add_argument("--reward-version-id", required=True)
    parser.add_argument("--listen", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--nonce-fd", type=int, default=5)
    parser.add_argument("--supervised", action="store_true")
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    nonce, judges = _supervised() if args.supervised else (read_nonce(args.nonce_fd), {})
    if not judges and not args.model:
        parser.error("A model or registered judge is required.")
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda _signum, _frame: stop.set())
    signal.signal(signal.SIGINT, lambda _signum, _frame: stop.set())
    worker = None
    models: dict[tuple[str, str], Batcher] = {}
    if args.model:
        worker = Batcher(
            SequenceClassifier(args.model, args.manifest_sha256, device=args.device),
            on_stuck=lambda: os._exit(70),
        )
        models[(args.model_version, args.manifest_sha256)] = worker
    try:
        svc = service(
            args.bundle,
            args.reward_version_id,
            nonce,
            models=models,
            judges=judges,
            preview=args.preview,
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
        if worker is not None:
            worker.close()


if __name__ == "__main__":
    main()
