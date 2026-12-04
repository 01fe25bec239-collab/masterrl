"""Verify the policy used by Hugging Face or a native TRL vLLM rollout."""

# pyright: reportMissingImports=false

import json
from collections.abc import Sequence
from contextlib import closing
from hashlib import sha256
from http.client import HTTPConnection, HTTPException
from ipaddress import ip_address
from typing import Any
from urllib.parse import urlsplit

from mrl_adapter_trl.failures import ConfigError
from mrl_runtime.rl import SyncError


def score_model(model: Any, tokens: Sequence[int]) -> list[float]:
    """Score fixed tokens in eval mode without advancing the sampler RNG."""
    import torch  # noqa: PLC0415 (lazy ML import)

    training = model.training
    try:
        model.eval()
        with torch.inference_mode():
            ids = torch.tensor([tokens], device=model.device)
            logits = model(input_ids=ids, use_cache=False).logits[0, :-1].float()
            return logits.log_softmax(dim=-1).gather(1, ids[0, 1:, None]).flatten().tolist()
    finally:
        model.train(training)


def fingerprint(model: Any) -> str:
    """Fingerprint sorted trainable tensors with small per-tensor device reductions."""
    digest = sha256()
    for name, param in sorted(model.named_parameters(), key=lambda item: item[0]):
        if param.requires_grad:
            values = param.detach().float()
            digest.update(
                repr(
                    (
                        name,
                        tuple(param.shape),
                        str(param.dtype),
                        values.sum().item(),
                        values.abs().sum().item(),
                    )
                ).encode()
            )
    return "fp1-sha256:" + digest.hexdigest()


def server_url(endpoint: str) -> str:
    """Use only the numeric rollout endpoint bound to this attempt by the agent."""
    try:
        raw_host, port = endpoint.rsplit(":", 1)
        host = ip_address(raw_host.removeprefix("[").removesuffix("]"))
        if not port.isascii() or not port.isdecimal() or not 1 <= int(port) <= 65535:
            raise ValueError
    except ValueError as error:
        raise ConfigError(
            "MRL-VAL-003", "The rollout role needs a numeric address and port."
        ) from error
    address = f"[{host}]" if host.version == 6 else str(host)
    return f"http://{address}:{int(port)}"


class SharedModel:
    """With HF generation the rollout reads the trainer's model directly."""

    def __init__(self, trainer: Any) -> None:
        self.model = trainer.model
        self.version = ""

    def transfer(self, label: str) -> None:
        """Bind the current shared weights before generation."""
        self.version = label

    def label(self) -> str:
        """Read the label from the in-process rollout."""
        return self.version

    def score(self, tokens: Sequence[int]) -> list[float]:
        """Score tokens through the model used for in-process generation."""
        return score_model(self.model, tokens)


class VllmPeer:
    """Use TRL's native tensor transfer and vLLM's rollout-side verification."""

    def __init__(self, trainer: Any, url: str | None) -> None:
        self.generation = trainer.vllm_generation
        self.url = url

    def _request(self, path: str, body: dict[str, Any] | None = None) -> Any:
        address = urlsplit(self.url or "")
        try:
            with closing(HTTPConnection(address.hostname or "", address.port, timeout=30)) as conn:
                data = json.dumps(body) if body is not None else None
                conn.request(
                    "GET" if data is None else "POST",
                    path,
                    data,
                    headers={"Content-Type": "application/json"},
                )
                response = conn.getresponse()
                if response.status != 200:
                    raise SyncError(f"The rollout refused {path} ({response.status}).")
                payload = response.read(65537)
                if len(payload) > 65536:
                    raise SyncError(f"The rollout returned too much data for {path}.")
                return json.loads(payload) if payload else {}
        except (OSError, HTTPException, ValueError) as error:
            raise SyncError(f"The rollout did not answer {path}.") from error

    def transfer(self, label: str) -> None:
        """Commit a label only once the native transfer has returned."""
        try:
            self.generation.sync_weights()
            if self.url:
                self._request("/update_weight_version", {"weight_version": label})
            else:
                self.generation.llm.collective_rpc(_set_label, args=(label,))
        except (RuntimeError, OSError, ValueError) as error:
            raise SyncError("The native rollout weight transfer failed.") from error

    def label(self) -> str:
        """Read the label from the serving process or all colocated workers."""
        if self.url:
            info = self._request("/weight_info")
            if not isinstance(info, dict) or not isinstance(info.get("weight_version"), str):
                raise SyncError("The rollout weight label is missing.")
            return info["weight_version"]
        try:
            labels = self.generation.llm.collective_rpc(_get_label)
        except (OSError, RuntimeError, ValueError) as error:
            raise SyncError("The colocated rollout workers did not report their label.") from error
        if not labels or len(set(labels)) != 1:
            raise SyncError("The colocated rollout workers disagree on their label.")
        return labels[0]

    def score(self, tokens: Sequence[int]) -> list[float]:
        """Read the rollout worker's log probabilities on the probe tokens."""
        try:
            if self.url:
                response = self._request(
                    "/v1/completions",
                    {
                        "prompt": list(tokens),
                        "max_tokens": 1,
                        "temperature": 0,
                        "echo": True,
                        "logprobs": 1,
                        "add_special_tokens": False,
                    },
                )
                return response["choices"][0]["logprobs"]["token_logprobs"][1 : len(tokens)]
            from vllm import SamplingParams  # noqa: PLC0415 (optional rollout backend)

            result = self.generation.llm.generate(
                [{"prompt_token_ids": list(tokens)}],
                SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=0),
                use_tqdm=False,
            )
            return [
                entries[token].logprob
                for token, entries in zip(tokens[1:], result[0].prompt_logprobs[1:], strict=True)
            ]
        except (KeyError, IndexError, TypeError, ValueError, RuntimeError) as error:
            raise SyncError(
                "The rollout did not return the requested log-probability probe."
            ) from error


def _set_label(worker: Any, label: str) -> None:
    worker.mrl_policy_label = label


def _get_label(worker: Any) -> str:
    return getattr(worker, "mrl_policy_label", "")
