"""Bounded scorer batching and file validation."""

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from mrl_rewards.scorers.seqcls import Batcher, digest, model_hash, verify
from mrl_rewards.types import RewardSample


def test_batches_order_timeout_and_recovery():
    calls = []
    gate = Event()

    def infer(samples):
        gate.wait(timeout=3)
        calls.append(len(samples))
        return [float(s.prompt) for s in samples]

    batch = Batcher(infer, timeout=0.05)
    samples = [RewardSample(str(i), "g", str(i), "x", 1, "stop") for i in range(8)]
    try:
        with pytest.raises(TimeoutError):
            batch(samples[0])
        gate.set()
        batch.timeout = 3
        with ThreadPoolExecutor(8) as pool:
            assert list(pool.map(batch, samples)) == list(range(8))
        assert max(calls) > 1
    finally:
        batch.close()
    assert not batch.thread.is_alive()


def test_only_complete_verified_exports(tmp_path):
    files = []
    for name, data, role in [
        ("preference.json", b'{"role":"reward_model"}', "reward_model"),
        ("model.safetensors", b"weight data", "model"),
    ]:
        path = tmp_path / name
        path.write_bytes(data)
        files.append({"path": name, "sha256": digest(path), "role": role})
    manifest = tmp_path / "artifact-manifest.json"
    manifest.write_text(
        json.dumps({"schema_version": "artifact-manifest/v1", "files": files}), encoding="utf-8"
    )
    pin = digest(manifest)
    verify(tmp_path, model_hash(tmp_path))
    verify(tmp_path, pin)
    with pytest.raises(ValueError, match="manifest"):
        verify(tmp_path, "0" * 64)
    extra = tmp_path / "adapter_config.json"
    extra.write_bytes(b"{}")
    with pytest.raises(ValueError, match="Unexpected"):
        verify(tmp_path, pin)
    extra.unlink()
    (tmp_path / "model.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="does not match"):
        verify(tmp_path, pin)

    manifest.unlink()
    pin = model_hash(tmp_path)
    verify(tmp_path, pin)
    (tmp_path / "preference.json").write_text('{"role":"policy"}', encoding="utf-8")
    with pytest.raises(ValueError, match="manifest"):
        verify(tmp_path, pin)
    with pytest.raises(ValueError, match="reward model"):
        verify(tmp_path, model_hash(tmp_path))
