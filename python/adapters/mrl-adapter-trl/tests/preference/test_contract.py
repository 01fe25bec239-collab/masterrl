"""Method settings, canonical records, declared metrics and estimates."""

# pyright: reportMissingImports=false

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
from jsonschema import Draft202012Validator

from mrl_adapter_trl import MANIFEST_DIR, manifest
from mrl_adapter_trl.failures import ConfigError
from mrl_adapter_trl.preference import TrlEngine, config
from mrl_adapter_trl.preference.data import columns, tokenizer_for
from mrl_adapter_trl.preference.training import memory
from mrl_runtime.adapter import HardwareProfile, ResolvedConfig, TargetDevice, ValidationRequest
from mrl_runtime.metrics import MetricsMapper
from mrl_runtime.model import TensorInfo, inspect_model


def cfg(method, engine, common=None):
    return ResolvedConfig(method, common or {}, engine, {}, {})


@pytest.mark.parametrize("method", config.METHODS)
def test_schema_pins_presets_and_metrics(method):
    bundle = manifest()
    entry = next(m for m in bundle.raw["spec"]["algorithms"] if m["id"] == method)
    assert entry["switch"] == config.METHODS[method][1]
    assert entry["maturity"] == ("experimental" if method in config.EXPERIMENTAL else "stable")
    requires = entry["requires"]
    assert requires["datasetSchemas"]["train"] == [config.dataset_schema(method)]
    assert (requires["signals"]["reference"] == "required") == (method in config.REFERENCE)
    form = entry["config"]
    schema = json.loads((MANIFEST_DIR / form["schema"]).read_text(encoding="utf-8"))
    assert schema == config.schema(method)
    validator = Draft202012Validator(schema)
    for preset in form["presets"]:
        patch = preset["patch"]
        validator.validate(patch["engine"])
        _, settings = config.parse(cfg(method, patch["engine"], patch["common"]))
        assert settings.precompute_ref_log_probs == (method in config.PRECOMPUTE)
    assert len(form["presets"]) >= 3
    for bad in [
        {"lr": 1},
        {"max_steps": True},
        {"max_length": -1},
        *({key: "invalid"} for key in entry["switch"]),
    ]:
        assert not validator.is_valid(bad)
        with pytest.raises(ConfigError):
            config.parse(cfg(method, bad))
    mapper = MetricsMapper(bundle.algorithms[method], bundle.namespaces)
    assert mapper.canonical("loss")[0] == "train/loss"
    rm = method == "reward_model"
    assert mapper.canonical("margin" if rm else "rewards/margins")[0] == "pref/rewards/margins"
    if method != "kto":
        assert (
            mapper.canonical("accuracy" if rm else "rewards/accuracies")[0]
            == "pref/rewards/accuracies"
        )


@pytest.mark.parametrize("method", config.EXPERIMENTAL)
def test_unavailable_experiment_names_the_missing_trainer(method, monkeypatch):
    original = config.import_module

    def unavailable(name, *args):
        if name.startswith("trl.experimental."):
            raise ImportError
        return original(name, *args)

    monkeypatch.setattr(config, "import_module", unavailable)
    with pytest.raises(ConfigError, match=f"{method} is unavailable"):
        config.trainer_types(method)
    assert config.trainer_types("dpo")[1].__name__ == "DPOTrainer"


@pytest.mark.parametrize("method", config.METHODS)
def test_chat_and_text_columns(method, model_dir):
    prompt = [{"role": "user", "content": "Two + two?"}]
    yes = [{"role": "assistant", "content": "four"}]
    tokenizer = tokenizer_for(model_dir)
    if method == "online_dpo":
        row = {"prompt": prompt, "reference": {"answer": "four"}, "verifier_tests": None}
    elif method == "kto":
        row = {"prompt": prompt, "completion": "four", "label": False}
    else:
        row = {
            "prompt": prompt,
            "chosen": yes,
            "rejected": "three",
            "margin": 0.4,
            "meta": {"source": "one"},
        }
    mapped = columns(row, method, tokenizer)
    assert mapped["prompt"] == tokenizer.apply_chat_template(
        prompt, tokenize=False, add_generation_prompt=True
    )
    if method == "online_dpo":
        assert mapped["reference"] == row["reference"]
    elif method == "kto":
        assert mapped["label"] is False
        assert "four" in mapped["completion"]
    else:
        assert "four" in mapped["chosen"]
        assert "three" in mapped["rejected"]
        assert mapped.get("margin") == (0.4 if method == "reward_model" else None)
        assert "meta" not in mapped
    with pytest.raises(ConfigError, match="MRL-CAP-016"):
        columns(row, method, SimpleNamespace(chat_template=None))


@pytest.mark.parametrize(
    ("method", "bad"),
    [
        ("dpo", {"prompt": "p", "chosen": "same", "rejected": "same"}),
        ("kto", {"prompt": "p", "completion": "same", "label": 1}),
        ("reward_model", {"prompt": "p", "chosen": "a"}),
        ("ipo", {"prompt": "p", "chosen": "a", "rejected": "b", "input_ids": [0]}),
        ("orpo", {"prompt": "p", "chosen": "a" * 5000, "rejected": "b"}),
    ],
)
def test_worker_rejects_bad_rows(tmp_path, model_dir, method, bad):
    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps(bad) + "\n", encoding="utf-8")
    report = TrlEngine().validate(
        ValidationRequest(cfg(method, {}), {"model": model_dir, "train": path}, HardwareProfile())
    )
    assert report.issues[0].code == "MRL-DATA-001"


def test_reference_estimates(model_dir):
    model = inspect_model(model_dir)
    hw = HardwareProfile(target=TargetDevice("cuda", "Laptop", 4.0, True))

    def estimate(strategy, precompute):
        common, settings = config.parse(
            cfg("dpo", {"precompute_ref_log_probs": precompute}, {"update": {"strategy": strategy}})
        )
        return memory("dpo", model, common, settings, hw)

    assert estimate("full", False).gpu_mem_gib[1] > estimate("full", True).gpu_mem_gib[1]
    assert "Reference: adapter_disabled" in estimate("lora", False).assumptions
    assert "Reference: precomputed log probabilities" in estimate("qlora", True).assumptions


def test_rejects_incompatible_settings():
    for method, settings in [
        ("reward_model", {"precompute_ref_log_probs": True}),
        ("online_dpo", {"max_new_tokens": 128, "max_length": 128}),
        ("kto", {"per_device_train_batch_size": 1}),
        ("dpo", {"optim": "adamw_anyprecision"}),
        ("simpo", {"cpo_alpha": False}),
        ("orpo", {"beta": float("nan")}),
    ]:
        with pytest.raises(ConfigError):
            config.parse(cfg(method, settings))


@pytest.mark.parametrize("field", ["common", "engine", "switch"])
def test_rejects_invalid_config_blocks(field):
    # The harness converts non-object blocks to {} but keeps the original job spec.
    with pytest.raises(ConfigError, match=field):
        config.parse(ResolvedConfig("dpo", {}, {}, {}, {field: []}))


def test_chat_template_rejection_is_a_dataset_issue(model_dir):
    from mrl_adapter_trl.failures import DatasetError  # noqa: PLC0415

    tokenizer = tokenizer_for(model_dir)
    tokenizer.chat_template = "{{ raise_exception('invalid chat') }}"
    row = {"prompt": [{"role": "user", "content": "p"}], "chosen": "a", "rejected": "b"}
    with pytest.raises(DatasetError, match="could not render"):
        columns(row, "dpo", tokenizer)


def test_reward_model_has_scalar_logits(model_dir):
    model = inspect_model(model_dir)
    wide = replace(model, shape=replace(model.shape, vocab_size=152064))
    hw = HardwareProfile(target=TargetDevice("cuda", "Laptop", 4.0, True))
    common, settings = config.parse(cfg("reward_model", {}))
    assert (
        memory("reward_model", model, common, settings, hw).gpu_mem_gib
        == memory("reward_model", wide, common, settings, hw).gpu_mem_gib
    )


@pytest.mark.parametrize("method", ["orpo", "cpo", "simpo"])
def test_fp16_qlora_counts_upcast_weights(model_dir, method):
    model = inspect_model(model_dir)
    embedding = TensorInfo("model.embed_tokens.weight", "F16", (152064, 3584))
    model = replace(model, tensors=(*model.tensors, embedding))
    common, settings = config.parse(cfg(method, {}, {"update": {"strategy": "qlora"}}))

    def peak(bf16):
        hw = HardwareProfile(target=TargetDevice("cuda", "Laptop", 4.0, bf16))
        return memory(method, model, common, settings, hw).gpu_mem_gib[1]

    assert peak(False) > peak(True)
