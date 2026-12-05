"""Verify the policy used by Hugging Face or a native TRL vLLM rollout."""

# pyright: reportMissingImports=false

import json
from collections.abc import Callable, Sequence
from concurrent.futures import Future, wait
from contextlib import closing, nullcontext
from copy import copy
from hashlib import sha256
from http.client import HTTPConnection, HTTPException
from ipaddress import ip_address
from threading import Thread
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

from mrl_adapter_trl.failures import ConfigError
from mrl_runtime.rl import SyncError, SyncTimeoutError

NATIVE_TIMEOUT_S = 300


class StaleRolloutError(SyncError):
    """A generation reply did not belong to the current request."""


def _native[T](operation: Callable[[], T], description: str) -> T:
    # Native CUDA/NCCL calls cannot be interrupted safely inside a process.
    import torch  # noqa: PLC0415 (lazy ML import)

    stream = torch.cuda.current_stream() if torch.cuda.is_available() else None
    result: Future[T] = Future()

    def invoke() -> None:
        try:
            context = nullcontext() if stream is None else torch.cuda.stream(stream)
            with context, torch.no_grad():
                result.set_result(operation())
        except BaseException as error:
            result.set_exception(error)

    Thread(target=invoke, daemon=True).start()
    if not wait([result], timeout=NATIVE_TIMEOUT_S).done:
        raise SyncTimeoutError(f"The rollout timed out while {description}.")
    try:
        return result.result()
    except SyncError:
        raise
    except Exception as error:
        # The pinned TRL client also raises plain Exception on non-200 HTTP responses.
        raise SyncError(f"The rollout failed while {description}.") from error


def start_server_trainer[T](construct: Callable[[], T]) -> T:
    """Bound the pinned TRL client's NCCL rendezvous during trainer construction."""
    from trl.generation.vllm_client import VLLMClient  # noqa: PLC0415 (optional backend)

    initialize = VLLMClient.init_communicator

    def rendezvous(client: Any, device: Any = 0) -> None:
        _native(lambda: initialize(client, device), "joining the rollout weight-transfer group")

    # A worker prepares one trainer at a time. Keep the hook scoped to construction.
    VLLMClient.init_communicator = rendezvous
    try:
        return construct()
    finally:
        VLLMClient.init_communicator = initialize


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
        _native(self.generation.sync_weights, "transferring weights")
        if self.url:
            self._request("/update_weight_version", {"new_version": label})
        else:
            _native(
                lambda: self.generation.llm.collective_rpc(_set_label, args=(label,)),
                "setting its weight label",
            )

    def label(self) -> str:
        """Read the label from the serving process or all colocated workers."""
        if self.url:
            info = self._request("/weight_info")
            if not isinstance(info, dict) or not isinstance(info.get("weight_version"), str):
                raise SyncError("The rollout weight label is missing.")
            return info["weight_version"]
        labels = _native(
            lambda: self.generation.llm.collective_rpc(_get_label), "reading its weight label"
        )
        if not labels or any(not isinstance(label, str) or label != labels[0] for label in labels):
            raise SyncError("The colocated rollout workers disagree on their label.")
        return labels[0]

    def score(self, tokens: Sequence[int]) -> list[float]:
        """Read the rollout worker's log probabilities on the probe tokens."""
        try:
            if self.url:
                request_id = uuid4().hex
                response = self._request(
                    "/v1/completions",
                    {
                        "request_id": request_id,
                        "prompt": list(tokens),
                        "max_tokens": 1,
                        "temperature": 0,
                        "echo": True,
                        "logprobs": 1,
                        "add_special_tokens": False,
                    },
                )
                _check_response_id(response, request_id)
                return response["choices"][0]["logprobs"]["token_logprobs"][1 : len(tokens)]
            from vllm import SamplingParams  # noqa: PLC0415 (optional rollout backend)

            result = _native(
                lambda: self.generation.llm.generate(
                    [{"prompt_token_ids": list(tokens)}],
                    SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=0),
                    use_tqdm=False,
                ),
                "scoring the policy probe",
            )
            return [
                entries[token].logprob
                for token, entries in zip(tokens[1:], result[0].prompt_logprobs[1:], strict=True)
            ]
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise SyncError(
                "The rollout did not return the requested log-probability probe."
            ) from error

    def generate[T](self, generate: Callable[[], T], seed: int) -> T:
        """Use the checkpoint-derived seed and correlate native server completions."""
        operation = self._server_generate if self.url else self._colocated_generate
        return _native(lambda: operation(generate, seed), "generating completions")

    def _server_generate[T](self, generate: Callable[[], T], seed: int) -> T:
        client = self.generation.vllm_client
        post = client._post
        kwargs = self.generation.generation_kwargs

        def post_completion(url: str, *, json: dict[str, Any]) -> Any:
            request_id = uuid4().hex
            response = post(url, json={**json, "request_id": request_id})
            _check_response_id(response, request_id)
            return response

        self.generation.generation_kwargs = kwargs | {"seed": seed}
        client._post = post_completion
        try:
            return generate()
        finally:
            client._post = post
            self.generation.generation_kwargs = kwargs

    def _colocated_generate[T](self, generate: Callable[[], T], seed: int) -> T:
        llm = self.generation.llm
        native_generate = llm.generate

        def seeded(prompts: list[Any], sampling_params: Any, **kwargs: Any) -> Any:
            # Repeated prompts must sample independently within each reward group.
            per_sample = []
            for index in range(len(prompts)):
                params = copy(sampling_params)
                params.seed = seed + index
                per_sample.append(params)
            return native_generate(prompts, sampling_params=per_sample, **kwargs)

        llm.generate = seeded
        try:
            return generate()
        finally:
            llm.generate = native_generate


def _check_response_id(response: Any, request_id: str) -> None:
    if not isinstance(response, dict) or response.get("id") != f"cmpl-{request_id}":
        raise StaleRolloutError("The rollout replied to a different completion request.")


def _set_label(worker: Any, label: str) -> None:
    worker.mrl_policy_label = label


def _get_label(worker: Any) -> str:
    return getattr(worker, "mrl_policy_label", "")
