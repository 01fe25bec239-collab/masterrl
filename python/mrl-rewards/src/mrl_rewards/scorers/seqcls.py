"""Local, merged P42 exports. Only the trainer environment needs Transformers."""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from importlib import import_module
from pathlib import Path
from queue import Empty, Queue
from typing import Any, cast

from mrl_rewards.scorers.preprocessing import answer_text, normalize_tokenizer, prefix_text, render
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
    index = root / "model.safetensors.index.json"
    single = (root / "model.safetensors").is_file()
    if (root / "adapter_config.json").exists() or single == index.is_file():
        raise ValueError("Choose a merged safetensors export.")
    if not single:
        if index.stat().st_size > 16 << 20:
            raise ValueError("The model index is too large.")
        weights: dict[str, str] = json.loads(index.read_bytes())["weight_map"]
        shards = set(weights.values())
        if (
            not shards
            or shards != {p.name for p in root.glob("*.safetensors")}
            or any(
                not re.fullmatch(r"model-[0-9]{5}-of-[0-9]{5}\.safetensors", name)
                for name in shards
            )
        ):
            raise ValueError("The model index must name exactly the exported shards.")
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
        normalize_tokenizer(self.tokenizer)
        if not self.tokenizer.eos_token:
            raise ValueError("The tokenizer needs an end-of-sequence token.")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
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
        self.limit = int(
            getattr(self.model.config, "max_position_embeddings", self.tokenizer.model_max_length)
        )

    def _text(self, sample: RewardSample) -> str:
        prompt, answer = sample.prompt, sample.completion
        if isinstance(sample.episode, dict) and sample.episode.get("mrl_messages"):
            prompt, answer = render(self.tokenizer, sample.episode["mrl_messages"], answer)
        return prefix_text(self.tokenizer, prompt) + answer_text(self.tokenizer, answer)

    def __call__(self, samples: list[RewardSample]) -> list[float]:
        """Score the complete training sequence. Never discard a prompt prefix."""
        texts = [self._text(s) for s in samples]
        with self.torch.inference_mode():
            inputs = self.tokenizer(texts, padding=True, truncation=False, return_tensors="pt").to(
                self.device
            )
            if inputs["input_ids"].shape[1] > self.limit:
                raise ValueError("The answer exceeds the reward model context.")
            scores = self.model(**inputs).logits
            if tuple(scores.shape) != (len(samples), 1):
                raise ValueError("The model did not return one score per sample.")
            return cast("list[float]", scores[:, 0].cpu().tolist())


class Batcher:
    """Coalesce P14's parallel single-sample calls into bounded inference batches."""

    def __init__(
        self,
        infer: Callable[[list[RewardSample]], list[float]],
        *,
        timeout: float = 30,
        on_stuck: Callable[[], None] | None = None,
    ) -> None:
        self.infer = infer
        self.timeout = timeout
        self.on_stuck = on_stuck
        self.stalled = threading.Event()
        self.queue: Queue[tuple[RewardSample, Future[float], float] | None] = Queue(maxsize=32)
        self.thread = threading.Thread(target=self._work, daemon=True, name="reward-inference")
        self.thread.start()

    def __call__(self, sample: RewardSample) -> float:
        future: Future[float] = Future()
        if self.stalled.is_set():
            raise TimeoutError
        self.queue.put_nowait((sample, future, time.monotonic() + self.timeout))
        try:
            return future.result(timeout=self.timeout)
        except TimeoutError:
            future.cancel()
            raise

    def _stall(self) -> None:
        self.stalled.set()
        if self.on_stuck is not None:
            self.on_stuck()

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
            ready = [
                (s, f)
                for s, f, end in group
                if not self.stalled.is_set()
                and time.monotonic() < end
                and f.set_running_or_notify_cancel()
            ]
            if ready:
                self._infer(ready)
            if stop:
                return

    def _infer(self, ready: list[tuple[RewardSample, Future[float]]]) -> None:
        # A caller timing out must not disarm recovery of a stuck inference thread.
        watchdog = threading.Timer(2 * self.timeout, self._stall)
        watchdog.start()
        try:
            values = self.infer([s for s, _ in ready])
            if len(values) != len(ready):
                raise ValueError("Unexpected score count.")
        except Exception as exc:
            for _, future in ready:
                future.set_exception(exc)
        else:
            for (_, future), value in zip(ready, values, strict=True):
                future.set_result(value)
        finally:
            watchdog.cancel()
