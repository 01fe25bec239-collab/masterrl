"""Tiny CPU fixtures for inspection and immutable controls."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

from mrl_runtime.builtin.engine import discover_tasks
from mrl_runtime.builtin.import_model import IMPORT_MODEL
from mrl_runtime.builtin.merge_adapter import write_safetensors
from mrl_runtime.builtin.tasks import TaskContext
from mrl_runtime.builtin.weight_ops import WEIGHT_OPS
from mrl_runtime.builtin.weight_stats import LIMIT, WEIGHT_STATS

NAME = "model.layers.0.q_proj.weight"


def model(path: Path, data: list[float], **config: Any) -> Path:
    path.mkdir()
    cfg = {"architectures": ["LlamaForCausalLM"], "model_type": "llama"} | config
    (path / "config.json").write_text(json.dumps(cfg))
    (path / "tokenizer.json").write_text("{}")
    val = np.array([data], dtype=np.float32)
    save_file({NAME: val, "head.weight": val}, path / "model.safetensors")
    return path


def run(folder: Path, paths: dict[str, Path], **inputs: Any) -> dict[str, np.ndarray]:
    list(WEIGHT_OPS.run(TaskContext(inputs, paths, folder, lambda: False)))
    assert json.loads((folder / "inspection.json").read_text())["kind"] == "full_weights"
    return load_file(folder / "model/model.safetensors")


def test_stats(tmp_path: Path) -> None:
    tasks, errors = discover_tasks()
    assert not errors
    assert {"weight_ops", "weight_stats"} <= tasks.keys()
    paths = {"model": model(tmp_path / "a", [0, 3, 4]), "base": model(tmp_path / "b", [0, 0, 0])}
    list(WEIGHT_STATS.run(TaskContext({}, paths, tmp_path, lambda: False)))
    data = json.loads((tmp_path / "stats.json").read_text())
    assert data["parameters"] == 6
    assert not data["sampled"]
    item = data["tensors"][0]
    assert item["norm"] == item["change"] == 5
    assert item["sparsity"] == 1 / 3
    assert item["mean"] == 7 / 3
    assert item["std"] == pytest.approx(np.std([0, 3, 4]))
    assert sum(item["bins"]) == 3


def test_sample(tmp_path: Path) -> None:
    paths = {"model": model(tmp_path / "a", [1.0] * (LIMIT + 1))}
    list(WEIGHT_STATS.run(TaskContext({}, paths, tmp_path, lambda: False)))
    data = json.loads((tmp_path / "stats.json").read_text())
    assert data["sampled"]
    assert data["tensors"][0]["samples"] <= LIMIT
    assert data["tensors"][0]["norm"] == pytest.approx(np.sqrt(LIMIT + 1))


@pytest.mark.parametrize(
    ("method", "expected"),
    [
        ("linear", [0.5, 0.5]),
        ("blend", [0.5, 0.5]),
        ("slerp", [2**-0.5, 2**-0.5]),
        ("unmerge", [1, 0]),
        ("ties", [1, 1]),
        ("dare", [1, 1]),
    ],
)
def test_merge(tmp_path: Path, method: str, expected: list[float]) -> None:
    paths = {
        "base": model(tmp_path / "a", [1, 0]),
        "other": model(tmp_path / "b", [0, 1]),
        "origin": model(tmp_path / "c", [0, 0]),
    }
    (paths["base"] / "model.safetensors").chmod(0o444)
    result = run(tmp_path / "out", paths, method=method, ratio=0.5, layers=[0])
    np.testing.assert_allclose(result[NAME], [expected], atol=1e-6)
    if method == "blend":
        np.testing.assert_array_equal(result["head.weight"], [[1, 0]])
    np.testing.assert_array_equal(load_file(paths["base"] / "model.safetensors")[NAME], [[1, 0]])


def lora(tmp_path: Path) -> Path:
    adapter = tmp_path / "lora"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(
        json.dumps({"r": 1, "lora_alpha": 2, "peft_type": "LORA"})
    )
    save_file(
        {
            f"base_model.model.{NAME[:-7]}.lora_{side}.weight": np.ones(shape, dtype=np.float32)
            for side, shape in [("A", (1, 2)), ("B", (1, 1))]
        },
        adapter / "adapter_model.safetensors",
    )
    return adapter


def test_scale_and_inspect_adapter(tmp_path: Path) -> None:
    adapter = lora(tmp_path)
    paths = {"base": model(tmp_path / "a", [1, 0]), "other": adapter}
    result = run(tmp_path / "out", paths, method="scale", ratio=1.5)
    np.testing.assert_array_equal(result[NAME], [[4, 3]])
    list(WEIGHT_STATS.run(TaskContext({}, {"model": adapter}, tmp_path, lambda: False)))
    rows = json.loads((tmp_path / "stats.json").read_text())["tensors"]
    assert rows[0]["adapter_rank"] == 1
    assert rows[0]["norm"] == pytest.approx(np.sqrt(2))


@pytest.mark.parametrize(
    "reason", ["quantization", "tokenizer", "architecture", "shape", "strength"]
)
def test_incompatible(tmp_path: Path, reason: str) -> None:
    cfg: dict[str, Any] = (
        {"quantization_config": {"quant_method": "gptq"}} if reason == "quantization" else {}
    )
    base = model(tmp_path / "a", [1, 2], **cfg)
    b = model(
        tmp_path / "b",
        [1] if reason == "shape" else [3, 4],
        architectures=["Other"] if reason == "architecture" else ["LlamaForCausalLM"],
    )
    if reason == "tokenizer":
        (b / "tokenizer.json").write_text('{"other":true}')
    with pytest.raises(ValueError, match=r"Choose|Use|Check"):
        run(
            tmp_path / "out",
            {"base": base, "other": b},
            method="linear",
            ratio=3 if reason == "strength" else 0.5,
        )


def test_constant_extrema(tmp_path: Path) -> None:
    paths = {"model": model(tmp_path / "a", [1, 1])}
    list(WEIGHT_STATS.run(TaskContext({}, paths, tmp_path, lambda: False)))
    row = json.loads((tmp_path / "stats.json").read_text())["tensors"][0]
    assert row["min"] == row["max"] == 1


@pytest.mark.parametrize("source", ["other", "origin"])
@pytest.mark.parametrize(
    "dimension",
    [
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "n_heads",
        "num_heads",
        "num_kv_heads",
        "kv_channels",
        "rope_parameters",
        "rope_scaling",
        "moe_topk",
    ],
)
def test_attention_layout(tmp_path: Path, source: str, dimension: str) -> None:
    paths = {}
    for key in ("base", "other", "origin"):
        value = 2 if source == key else 1
        setting: Any = value
        if dimension == "rope_parameters":
            setting = {"rope_type": "linear", "factor": value}
        elif dimension == "rope_scaling":
            setting = {"rope_type": "llama3", "factor": 8, "low_freq_factor": value}
        paths[key] = model(tmp_path / key, [1, 2], num_local_experts=3, **{dimension: setting})
    with pytest.raises(ValueError, match="architecture"):
        run(tmp_path / "out", paths, method="ties" if source == "origin" else "linear")


@pytest.mark.parametrize("method", ["linear", "unmerge"])
def test_nonfinite_encoded_weights(tmp_path: Path, method: str) -> None:
    base = model(tmp_path / "base", [0])
    other = model(tmp_path / "other", [float(np.finfo(np.float32).max)])
    raw = b"\x80\x7f" if method == "unmerge" else b"\x00\x00"
    write_safetensors(
        base / "model.safetensors", [(n, "BF16", [1, 1], raw) for n in (NAME, "head.weight")], {}
    )
    with pytest.raises(ValueError, match=r"overflow|finite"):
        list(
            WEIGHT_OPS.run(
                TaskContext(
                    {"method": method, "ratio": 1},
                    {"base": base, "other": other},
                    tmp_path / "out",
                    lambda: False,
                )
            )
        )
    assert not (tmp_path / "out/inspection.json").exists()


@pytest.mark.parametrize("case", ["replacement", "undeclared", "indexed", "overflow"])
def test_unsafe_adapter(tmp_path: Path, case: str) -> None:
    base = model(tmp_path / "base", [1])
    save_file(
        {NAME: np.ones((1, 1), dtype=np.float16), "head.weight": np.ones((1, 1), dtype=np.float16)},
        base / "model.safetensors",
    )
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    cfg: dict[str, Any] = {"r": 1, "lora_alpha": 1, "peft_type": "LORA"}
    if case == "replacement":
        cfg["modules_to_save"] = ["head"]
    (adapter / "adapter_config.json").write_text(json.dumps(cfg))
    tensors = {
        f"base_model.model.{NAME[:-7]}.lora_{side}.weight": np.full((1, 1), 200, dtype=np.float32)
        for side in ("A", "B")
    }
    if case == "indexed":
        add_index(adapter, tensors)
    if case != "overflow":
        tensors["base_model.model.head.weight"] = np.array([[3]], dtype=np.float32)
    save_file(tensors, adapter / "adapter_model.safetensors")
    with (
        np.errstate(over="ignore"),
        pytest.raises(ValueError, match=r"overflow|replacement|ambiguous"),
    ):
        run(
            tmp_path / "out",
            {"base": base, "other": adapter},
            method="scale",
            ratio=2 if case == "overflow" else 0,
        )


def add_index(folder: Path, tensors: dict[str, np.ndarray]) -> None:
    name = "model-00001-of-00001.safetensors"
    save_file(tensors, folder / name)
    (folder / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(tensors, name)})
    )


@pytest.mark.parametrize("method", ["linear", "unmerge"])
def test_ambiguous_checkpoint(tmp_path: Path, method: str) -> None:
    base = model(tmp_path / "base", [float("nan")])
    other = model(tmp_path / "other", [1])
    add_index(base, load_file(other / "model.safetensors"))
    with pytest.raises(ValueError, match="ambiguous"):
        run(tmp_path / "out", {"base": base, "other": other}, method=method)
    assert not (tmp_path / "out/inspection.json").exists()


def test_shards_with_equivalent_layout_aliases(tmp_path: Path) -> None:
    base = model(tmp_path / "base", [1], num_attention_heads=2)
    other = model(tmp_path / "other", [3], n_heads=2)
    add_index(other, load_file(other / "model.safetensors"))
    (other / "model.safetensors").unlink()
    np.testing.assert_array_equal(
        run(tmp_path / "out", {"base": base, "other": other}, method="linear")[NAME], [[2]]
    )


def staged_mlx(folder: Path) -> Path:
    save_file({"optimizer.step": np.array([17], dtype=np.int32)}, folder / "optimizer.safetensors")
    (folder / "trainer_state.json").write_text('{"step":17}')
    dest = folder.with_name(folder.name + "-staged")
    list(
        IMPORT_MODEL.run(
            TaskContext({"source": {"kind": "staged"}}, {"model": folder}, dest, lambda: False)
        )
    )
    assert (dest / "model/optimizer.safetensors").exists()
    return dest / "model"


@pytest.mark.parametrize("layout", ["single", "sharded", "lora"])
def test_mlx_inspection(tmp_path: Path, layout: str) -> None:
    folder = lora(tmp_path) if layout == "lora" else model(tmp_path / "base", [1, 0])
    if layout == "sharded":
        add_index(folder, load_file(folder / "model.safetensors"))
        (folder / "model.safetensors").unlink()
    staged = staged_mlx(folder)
    list(WEIGHT_STATS.run(TaskContext({}, {"model": staged}, tmp_path, lambda: False)))
    stats = json.loads((tmp_path / "stats.json").read_text())
    assert stats["parameters"] == (3 if layout == "lora" else 4)
    assert len(stats["tensors"]) == 2


@pytest.mark.parametrize("method", ["linear", "unmerge", "scale"])
@pytest.mark.parametrize("sharded", [False, True])
def test_mlx_weights_only(tmp_path: Path, method: str, sharded: bool) -> None:
    base = model(tmp_path / "base", [1, 0])
    if sharded:
        add_index(base, load_file(base / "model.safetensors"))
        (base / "model.safetensors").unlink()
    paths = {
        "base": staged_mlx(base),
        "other": staged_mlx(
            lora(tmp_path) if method == "scale" else model(tmp_path / "other", [3, 2])
        ),
    }
    out = tmp_path / "result"
    list(WEIGHT_OPS.run(TaskContext({"method": method, "ratio": 0.5}, paths, out, lambda: False)))
    assert (paths["base"] / "optimizer.safetensors").exists()
    assert not (out / "model/optimizer.safetensors").exists()
    assert not (out / "model/trainer_state.json").exists()
    assert json.loads((out / "inspection.json").read_text())["param_count"] == 4
    name = "model-00001-of-00001.safetensors" if sharded else "model.safetensors"
    np.testing.assert_array_equal(
        load_file(out / "model" / name)[NAME], [[1, 0]] if method == "unmerge" else [[2, 1]]
    )


@pytest.mark.parametrize("source", ["other", "origin"])
@pytest.mark.parametrize("setting", ["vision", "dynamic_rope", "nested"])
def test_full_architecture(tmp_path: Path, source: str, setting: str) -> None:
    paths = {}
    for key in ("base", "other", "origin"):
        different = key == source
        config: dict[str, Any] = {
            "model_type": "qwen2_vl",
            "architectures": ["Qwen2VLForConditionalGeneration"],
        }
        if setting == "vision":
            config["vision_config"] = {"embed_dim": 32, "num_heads": 4 if different else 2}
        elif setting == "dynamic_rope":
            config["rope_scaling"] = {"rope_type": "dynamic", "factor": 2}
            config["max_position_embeddings"] = 4096 if different else 2048
        else:
            config["text_config"] = {"attention_layers": [{"window": 64 if different else 32}]}
        paths[key] = model(tmp_path / key, [1, 2], **config)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="architecture"):
        run(out, paths, method="linear" if source == "other" else "ties")
    assert not (out / "inspection.json").exists()


def test_nonstructural_metadata(tmp_path: Path) -> None:
    base = model(
        tmp_path / "base",
        [1],
        architectures=["A", "B"],
        _name_or_path="a",
        use_cache=True,
        text_config={"dtype": "float16"},
    )
    other = model(
        tmp_path / "other",
        [3],
        architectures=["B", "A"],
        _name_or_path="b",
        transformers_version="4",
        torch_dtype="float32",
        text_config={"dtype": "float32"},
    )
    np.testing.assert_array_equal(
        run(tmp_path / "out", {"base": base, "other": other}, method="linear")[NAME], [[2]]
    )


@pytest.mark.parametrize("source", ["other", "origin"])
@pytest.mark.parametrize(
    ("section", "canonical", "aliases"),
    [
        ("text_config", "num_attention_heads", "n_head n_heads num_heads"),
        ("vision_config", "num_attention_heads", "n_head n_heads num_heads"),
        ("text_config", "num_key_value_heads", "n_kv_heads num_kv_heads n_head_kv"),
        ("text_config", "hidden_size", "n_embd d_model dim"),
        ("text_config", "head_dim", "kv_channels"),
        ("text_config", "num_hidden_layers", "n_layer num_layers n_layers"),
        ("text_config", "intermediate_size", "n_inner ffn_dim ffn_hidden_size"),
        ("text_config", "vocab_size", "padded_vocab_size"),
        (
            "text_config",
            "max_position_embeddings",
            "n_positions max_sequence_length seq_length n_ctx",
        ),
        ("text_config", "num_local_experts", "num_experts n_routed_experts moe_num_experts"),
        ("text_config", "n_shared_experts", "num_shared_experts"),
        ("text_config", "num_experts_per_tok", "num_experts_per_token moe_topk top_k"),
        ("text_config", "moe_intermediate_size", "expert_intermediate_size"),
        ("vision_config", "hidden_size", "embed_dim width"),
        ("vision_config", "num_hidden_layers", "depth num_layers"),
        ("vision_config", "patch_size", "spatial_patch_size"),
        ("rope_parameters", "rope_type", "type"),
        ("text_config", "rope_scaling", "rope_parameters"),
    ],
)
def test_layout_aliases(
    tmp_path: Path, source: str, section: str, canonical: str, aliases: str
) -> None:
    same, different = {
        "rope_type": ("linear", "dynamic"),
        "rope_scaling": ({"factor": 2}, {"factor": 4}),
    }.get(canonical, (2, 4))
    config = {section: {canonical: same}}
    paths = {k: model(tmp_path / k, [1, 2], **config) for k in ("base", "other", "origin")}
    method = "linear" if source == "other" else "ties"
    for alias in aliases.split():
        for value in (same, different):
            candidate = model(
                tmp_path / f"{alias}-{value == same}", [1, 2], **{section: {alias: value}}
            )
            inputs = paths | {source: candidate}
            if value == same:
                run(tmp_path / alias, inputs, method=method)
            else:
                with pytest.raises(ValueError, match="architecture"):
                    run(tmp_path / f"bad-{alias}", inputs, method=method)


@pytest.mark.parametrize(
    ("method", "source"),
    [
        ("linear", "other"),
        ("ties", "other"),
        ("dare", "other"),
        ("ties", "origin"),
        ("dare", "origin"),
    ],
)
def test_layout_numbers(tmp_path: Path, method: str, source: str) -> None:
    paths = {
        k: model(
            tmp_path / k, [1, 2], rope_parameters={"rope_theta": 10000.0 if k == source else 10000}
        )
        for k in ("base", "other", "origin")
    }
    run(tmp_path / "out", paths, method=method)


@pytest.mark.parametrize("source", ["other", "origin"])
def test_duplicate_layout_keys(tmp_path: Path, source: str) -> None:
    config = {"rope_scaling": {"type": "linear", "factor": 1}}
    paths = {k: model(tmp_path / k, [1], **config) for k in ("base", "other", "origin")}
    method = "linear" if source == "other" else "dare"
    for factor, equivalent in ((1.0, True), (4, False), (True, False)):
        paths[source] = model(
            tmp_path / str(factor),
            [1],
            **config,
            rope_parameters={"rope_type": "linear", "factor": factor},
        )
        if equivalent:
            run(tmp_path / "good", paths, method=method)
        else:
            with pytest.raises(ValueError, match="architecture"):
                run(tmp_path / "bad", paths, method=method)


@pytest.mark.parametrize("alias", ["n_heads", "num_heads"])
def test_conflicting_layout_keys_even_when_inputs_identical(tmp_path: Path, alias: str) -> None:
    config = {"text_config": {"layers": [{"num_attention_heads": 2, alias: 4}]}}
    paths = {k: model(tmp_path / k, [1], **config) for k in ("base", "other")}
    with pytest.raises(ValueError, match="architecture"):
        run(tmp_path / "out", paths, method="linear")


@pytest.mark.parametrize("source", ["other", "origin"])
def test_layout_integer_dimensions(tmp_path: Path, source: str) -> None:
    paths = {
        k: model(tmp_path / k, [1], hidden_size=32.0 if k == source else 32)
        for k in ("base", "other", "origin")
    }
    run(tmp_path / "out", paths, method="linear" if source == "other" else "ties")


@pytest.mark.parametrize("method", ["linear", "ties", "dare"])
def test_qwen2_vl_vision_dimensions(tmp_path: Path, method: str) -> None:
    # https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct/blob/main/config.json
    vision = {
        "depth": 32,
        "embed_dim": 1280,
        "mlp_ratio": 4,
        "num_heads": 16,
        "in_chans": 3,
        "hidden_size": 3584,
        "patch_size": 14,
        "spatial_merge_size": 2,
        "spatial_patch_size": 14,
        "temporal_patch_size": 2,
    }

    def checkpoint(name: str, settings: dict[str, int]) -> Path:
        return model(
            tmp_path / name,
            [1, 2],
            architectures=["Qwen2VLForConditionalGeneration"],
            model_type="qwen2_vl",
            vision_config=settings,
        )

    paths = {k: checkpoint(k, vision) for k in ("base", "other", "origin")}
    run(tmp_path / "ok", paths, method=method)
    for key in ("embed_dim", "hidden_size", "patch_size", "spatial_patch_size"):
        changed = checkpoint(key, vision | {key: vision[key] + 16})
        for source in ["other"] if method == "linear" else ["other", "origin"]:
            with pytest.raises(ValueError, match="architecture"):
                run(tmp_path / "out", paths | {source: changed}, method=method)


def test_keep_multiple_layout_keys_without_canonical_spelling(tmp_path: Path) -> None:
    paths = {
        k: model(tmp_path / k, [1], vision_config={"embed_dim": 1280, "width": 3584})
        for k in ("base", "other")
    }
    run(tmp_path / "ok", paths, method="linear")
    changed = model(
        tmp_path / "changed", [1], vision_config={"embed_dim": 1280, "hidden_size": 3584}
    )
    with pytest.raises(ValueError, match="architecture"):
        run(tmp_path / "bad", paths | {"other": changed}, method="linear")
