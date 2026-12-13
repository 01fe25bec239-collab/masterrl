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


def test_sharded_index_requires_exact_verified_files(tmp_path):
    (tmp_path / "preference.json").write_text('{"role":"reward_model"}')
    shards = [tmp_path / f"model-{i:05}-of-00002.safetensors" for i in [1, 2]]
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {str(i): p.name for i, p in enumerate(shards)}}))
    for shard in shards:
        shard.write_bytes(b"weights")
    pin = model_hash(tmp_path)
    verify(tmp_path, pin)
    shards[0].write_bytes(b"changed")
    with pytest.raises(ValueError, match=r"manifest|index"):
        verify(tmp_path, pin)
    shards[0].unlink()
    with pytest.raises(ValueError, match=r"manifest|index"):
        verify(tmp_path, model_hash(tmp_path))
    index.write_text('{"weight_map":{"score":"../model-00002-of-00002.safetensors"}}')
    with pytest.raises(ValueError, match=r"manifest|index"):
        verify(tmp_path, model_hash(tmp_path))


def test_inference_stall_rejects_new_calls_and_discards_expired_work():
    entered, hung, release = Event(), Event(), Event()
    calls = []

    def stall(items):
        calls.append(len(items))
        entered.set()
        release.wait(5)
        return [0.0] * len(items)

    batch = Batcher(stall, timeout=0.1, on_stuck=hung.set)
    sample = RewardSample("0", "g", "p", "x", 1, "stop")
    try:
        with ThreadPoolExecutor(2) as pool:
            first = pool.submit(batch, sample)
            assert entered.wait(2)
            second = pool.submit(batch, sample)
            for work in [first, second]:
                with pytest.raises(TimeoutError):
                    work.result(timeout=1)
            assert hung.wait(2)
            with pytest.raises(TimeoutError):
                batch(sample)
    finally:
        release.set()
        batch.close()
    assert calls == [1]
