"""Local, merged P42 exports. Only the trainer environment needs Transformers."""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Callable
from concurrent.futures import Future
from importlib import import_module
from pathlib import Path
from queue import Empty, Queue
from typing import Any, cast

from mrl_rewards.types import RewardSample


def digest(path: Path) -> str:
    """Hash a regular staged file without loading its contents into memory."""
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular file in the model export.")
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def model_hash(root: Path) -> str:
    """Match P26's sorted file list for an inspected model version."""
    lines = sorted(f"{p.name}\0{digest(p)}\n" for p in root.iterdir())
    return hashlib.sha256("".join(lines).encode()).hexdigest()


def verify(root: Path, expected: str) -> None:
    """Require an exact, flat, hash-verified merged export before loading any HF files."""
    manifest = root / "artifact-manifest.json"
    if root.is_symlink():
        raise ValueError("The model folder must not be a symbolic link.")
    if manifest.exists():
        _verify_export(root, manifest, expected)
    elif model_hash(root) != expected:
        raise ValueError("The model manifest does not match the reward policy.")
    if (root / "adapter_config.json").exists() or not (root / "model.safetensors").is_file():
        raise ValueError("Choose a merged safetensors export.")
    if json.loads((root / "preference.json").read_bytes()).get("role") != "reward_model":
        raise ValueError("Choose a reward model export.")


def _verify_export(root: Path, manifest: Path, expected: str) -> None:
    if manifest.stat().st_size > 1 << 20 or (
        digest(manifest) != expected and model_hash(root) != expected
    ):
        raise ValueError("The model manifest does not match the reward policy.")
    doc = json.loads(manifest.read_bytes())
    if doc["schema_version"] != "artifact-manifest/v1":
        raise ValueError("Expected a model export.")
    files: dict[str, str] = {}
    for item in doc["files"]:
        name = item["path"]
        if not isinstance(name, str) or Path(name).name != name or name in files:
            raise ValueError("Invalid path in model export.")
        if digest(root / name) != item["sha256"]:
            raise ValueError("A model file does not match the manifest.")
        files[name] = item["role"]
    if {p.name for p in root.iterdir()} != {*files, manifest.name}:
        raise ValueError("Unexpected files in model export.")
    if files.get("preference.json") != "reward_model":
        raise ValueError("Choose a reward model export.")


class SequenceClassifier:
    """Load a single scalar head for offline HF scoring on CPU or a reserved GPU."""

    def __init__(self, root: Path, expected: str, *, device: str = "cpu") -> None:
        verify(root, expected)
        self.torch = import_module("torch")
        hf = import_module("transformers")
        self.device = device
        local = {"local_files_only": True, "trust_remote_code": False}
        self.tokenizer: Any = hf.AutoTokenizer.from_pretrained(root, **local)
        model, info = hf.AutoModelForSequenceClassification.from_pretrained(
            root,
            **local,
            use_safetensors=True,
            dtype=self.torch.float32,
            output_loading_info=True,
        )
        if any(
            info.get(k)
            for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
        ):
            raise ValueError("The model weights do not match the reward head.")
        self.model: Any = model.to(device).eval()
        if self.model.config.num_labels != 1 or self.tokenizer.pad_token_id is None:
            raise ValueError("Choose a one-score reward model with a padding token.")
        self.model.config.pad_token_id = self.tokenizer.pad_token_id
        self.limit = min(2048, int(getattr(self.model.config, "max_position_embeddings", 2048)))
        self.tokenizer.truncation_side = "left"

    def __call__(self, samples: list[RewardSample]) -> list[float]:
        """The prompt has already been rendered by the rollout tokenizer."""
        texts = [s.prompt + s.completion for s in samples]
        eos = self.tokenizer.eos_token
        if eos:
            texts = [text if text.endswith(eos) else text + eos for text in texts]
        with self.torch.inference_mode():
            inputs = self.tokenizer(
                texts, padding=True, truncation=True, max_length=self.limit, return_tensors="pt"
            ).to(self.device)
            scores = self.model(**inputs).logits
            if tuple(scores.shape) != (len(samples), 1):
                raise ValueError("The model did not return one score per sample.")
            return cast("list[float]", scores[:, 0].cpu().tolist())


class Batcher:
    """Coalesce P14's parallel single-sample calls into bounded inference batches."""

    def __init__(
        self, infer: Callable[[list[RewardSample]], list[float]], *, timeout: float = 30
    ) -> None:
        self.infer = infer
        self.timeout = timeout
        self.queue: Queue[tuple[RewardSample, Future[float]] | None] = Queue(maxsize=32)
        self.thread = threading.Thread(target=self._work, daemon=True, name="reward-inference")
        self.thread.start()

    def __call__(self, sample: RewardSample) -> float:
        future: Future[float] = Future()
        self.queue.put_nowait((sample, future))
        return future.result(timeout=self.timeout)

    def close(self) -> None:
        """Drain accepted requests and stop the worker."""
        self.queue.put(None, timeout=self.timeout)
        self.thread.join(timeout=self.timeout)

    def _work(self) -> None:
        while (first := self.queue.get()) is not None:
            group = [first]
            stop = False
            while len(group) < 8:
                try:
                    item = self.queue.get(timeout=0.002)
                except Empty:
                    break
                if item is None:
                    stop = True
                    break
                group.append(item)
            try:
                values = self.infer([s for s, _ in group])
                if len(values) != len(group):
                    raise ValueError("Unexpected score count.")
            except Exception as exc:
                for _, future in group:
                    future.set_exception(exc)
            else:
                for (_, future), value in zip(group, values, strict=True):
                    future.set_result(value)
            if stop:
                return
