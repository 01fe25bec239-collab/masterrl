"""Real tiny CPU attempts through the installed engine and checkpoint bridge."""

# pyright: reportMissingImports=false
# ruff: noqa: PLC0415 -- load trainer dependencies only in a worker or fixture
import asyncio
import json
import runpy

import pytest

from mrl_adapter_trl.common import Device
from mrl_runtime._generated.mrl.worker.v1 import worker_control_pb2 as pb
from mrl_runtime.adapter import load_engine, resolve_engine
from mrl_runtime.testkit.agent import AgentScript
from mrl_runtime.testkit.runner import job_spec, run_in_process


def job(tmp, model, method):
    common = {"seed": 11, "update": {"strategy": "full"}}
    spec = job_spec(method, {"max_steps": 2, "max_length": 128, "save_steps": 1}, common=common)
    train = tmp / "train.jsonl"
    paths = {"model": str(model)}
    if method == "x-trl.mm_sft":
        build = runpy.run_path(str(model.parents[1] / "tiny-vlm/make.py"))["build"]
        train = build(model, tmp / "vlm")
        paths["model"] = str(tmp / "vlm")
    else:
        row = {"prompt": "One plus one is "}
        if method == "distill_logit":
            from transformers import AutoConfig, AutoModelForCausalLM, set_seed

            set_seed(27)
            teacher = tmp / "teacher"
            AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(model)).save_pretrained(
                teacher
            )
            import shutil

            for name in ("tokenizer.json", "tokenizer_config.json"):
                shutil.copyfile(model / name, teacher / name)
            paths["teacher"] = str(teacher)
            spec["common"]["teacher_model_version_id"] = "mv_teacher"
        elif method == "distill_offline":
            row["teacher_completion"] = "two"
        else:
            row = {"text": "A tiny document for training."}
        train.write_text(json.dumps(row) + "\n", encoding="utf-8")
    return AgentScript(spec, tmp, {**paths, "train": str(train)})


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    import torch

    torch.set_num_threads(1)
    for module in ("sft", "advanced"):
        monkeypatch.setattr(
            f"mrl_adapter_trl.{module}.detect_device", lambda: Device("cpu", "CPU", False)
        )


def run(script):
    manifest = resolve_engine("trl")
    return asyncio.run(run_in_process(load_engine(manifest), manifest, script))


@pytest.mark.parametrize(
    "method", ["pretrain_clm", "distill_offline", "distill_logit", "x-trl.mm_sft", "cpt"]
)
def test_training(method, model_dir, tmp_path):
    script = job(tmp_path, model_dir, method)
    if method != "cpt":
        script.job_spec["common"]["max_steps"] = script.job_spec["engine"].pop("max_steps")
    result = run(script)
    assert result.exit_code == 0, (result.prepared, result.exit_report)
    assert result.exit_report is not None
    assert result.exit_report.kind == pb.EXIT_KIND_COMPLETED
    assert not result.agent.protocol_errors
    assert result.exit_report.final_step == 2
    folder = result.committed()[-1][2]
    assert (folder / "optimizer.pt").exists()
    if method != "cpt":
        assert (
            json.loads((folder / "advanced.json").read_text(encoding="utf-8"))["algorithm"]
            == method
        )


@pytest.mark.slow
@pytest.mark.parametrize(
    "method", ["distill_offline", "distill_logit", "pretrain_clm", "x-trl.mm_sft"]
)
def test_conformance(method, model_dir, tmp_path, monkeypatch):
    from mrl_runtime.testkit.conformance import ConformanceProfile, Suite

    monkeypatch.setenv("ACCELERATE_USE_CPU", "true")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    sample = job(tmp_path, model_dir, method)

    class StagedSuite(Suite):
        def _script(self, engine, **kw):
            script = super()._script(engine, **kw)
            script.staged_paths = {**sample.staged_paths, **script.staged_paths}
            return script

    good = {"max_steps": 12, "max_length": 128, "save_steps": 6, "learning_rate": 0.0005}
    if method == "distill_logit":
        good.update(temperature=0.8, max_completion_length=4)
    profile = ConformanceProfile(
        resolve_engine("trl"),
        "trl",
        method,
        good,
        {**good, "max_steps": 24, "save_steps": 3},
        {"learning_rate": 0},
        "MRL-VAL-003",
        ("train/loss", "down"),
        sample.job_spec["common"],
    )
    suite = StagedSuite(profile, tmp_path)

    async def cases():
        for case in (suite.tc1, suite.tc2, suite.tc3, suite.tc4, suite.tc5, suite.tc6, suite.tc7):
            print(await case())

    asyncio.run(cases())


def test_process_rewards_have_no_verified_route():
    from mrl_runtime.adapter import HardwareProfile, ResolvedConfig, ValidationRequest

    manifest = resolve_engine("trl")
    assert "prm" not in manifest.algorithms
    engine = load_engine(manifest)
    report = engine.validate(
        ValidationRequest(ResolvedConfig("prm", {}, {}, {}, {}), {}, HardwareProfile())
    )
    assert not report.ok
    assert report.issues[0].code == "MRL-CAP-001"


@pytest.mark.parametrize(
    ("method", "bad"),
    [
        ("cpt", " "),
        ("pretrain_clm", ""),
        ("distill_offline", "missing"),
        ("distill_logit", "teacher"),
        ("x-trl.mm_sft", "hash"),
    ],
)
def test_bad_inputs(method, bad, model_dir, tmp_path):
    from pathlib import Path

    script = job(tmp_path, model_dir, method)
    train = Path(script.staged_paths["train"])
    if bad == "teacher":
        script.staged_paths = {k: v for k, v in script.staged_paths.items() if k != "teacher"}
    else:
        row = json.loads(train.read_text(encoding="utf-8"))
        if bad == "hash":
            row["meta"]["images"] = {}
        elif bad == "missing":
            row.pop("teacher_completion")
            row["teacher_logits_ref"] = "sha256:unavailable"
        else:
            row["text"] = bad
        train.write_text(json.dumps(row), encoding="utf-8")
    script.dry_run = True
    result = run(script)
    assert result.prepared is not None
    assert not result.prepared.ok
    assert result.prepared.issues[0].code in {"MRL-DATA-001", "MRL-VAL-002"}


def test_cpt_context(model_dir, tmp_path):
    script = job(tmp_path, model_dir, "cpt")
    script.job_spec = {**script.job_spec, "engine": {"max_length": 1024}}
    result = run(script)
    assert result.prepared is not None
    assert not result.prepared.ok
    assert result.prepared.issues[0].code == "MRL-VAL-003"


@pytest.mark.parametrize(
    ("method", "role"),
    [
        ("distill_offline", "model"),
        ("distill_logit", "model"),
        ("distill_logit", "teacher"),
        ("x-trl.mm_sft", "model"),
        ("cpt", "model"),
    ],
)
def test_missing_weight(method, role, model_dir, tmp_path):
    import shutil
    from pathlib import Path

    from safetensors.torch import load_file, save_file

    script = job(tmp_path, model_dir, method)
    copy = shutil.copytree(Path(script.staged_paths[role]), tmp_path / "incomplete")
    script.staged_paths = {**script.staged_paths, role: str(copy)}
    weights = copy / "model.safetensors"
    state = load_file(weights)
    del state[next(key for key in state if key.endswith("q_proj.weight"))]
    weights.unlink()
    save_file(state, weights)
    result = run(script)
    assert result.exit_code != 0
    assert not result.committed()
    assert "MRL-VAL-003" in str(result.exit_report), result.exit_report


@pytest.mark.parametrize("size", [2, 1000000])
def test_pretrain_rejects_wrong_shape_before_training(size, model_dir, tmp_path):
    import shutil
    from pathlib import Path

    from mrl_runtime.adapter import HardwareProfile, ResolvedConfig, ValidationRequest

    copy = shutil.copytree(model_dir, tmp_path / "wrong")
    config = copy / "config.json"
    cfg = json.loads(config.read_text(encoding="utf-8"))
    cfg["intermediate_size"] *= size
    config.write_text(json.dumps(cfg), encoding="utf-8")
    script = job(tmp_path, copy, "pretrain_clm")
    paths = {k: Path(v) for k, v in script.staged_paths.items()}
    report = load_engine(resolve_engine("trl")).validate(
        ValidationRequest(ResolvedConfig("pretrain_clm", {}, {}, {}, {}), paths, HardwareProfile())
    )
    assert not report.ok
    assert report.issues[0].code == "MRL-VAL-003"
    script.dry_run = True
    result = run(script)
    assert result.prepared is not None
    assert not result.prepared.ok


@pytest.mark.parametrize("chat", [True, False])
def test_logit_generation_matches_validated_ids(chat, model_dir, tmp_path, monkeypatch):
    from pathlib import Path

    from tokenizers.processors import TemplateProcessing
    from trl import DistillationTrainer

    from mrl_adapter_trl.preference.data import tokenizer_for

    script = job(tmp_path, model_dir, "distill_logit")
    tok = tokenizer_for(model_dir)
    tok.backend_tokenizer.post_processor = TemplateProcessing(
        single="<|im_start|> $A",
        special_tokens=[("<|im_start|>", tok.convert_tokens_to_ids("<|im_start|>"))],
    )
    monkeypatch.setattr("mrl_adapter_trl.advanced.tokenizer_for", lambda _: tok)
    prompt = [{"role": "user", "content": "hello"}] if chat else "<|im_start|>hello"
    text = (
        tok.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
        if chat
        else prompt
    )
    expected = tok.encode(text, add_special_tokens=False)
    Path(script.staged_paths["train"]).write_text(json.dumps({"prompt": prompt}), encoding="utf-8")
    seen = []
    generate = DistillationTrainer._generate_single_turn

    def capture(self, prompt_ids, *args, **kwargs):
        seen.extend(prompt_ids)
        return generate(self, prompt_ids, *args, **kwargs)

    monkeypatch.setattr(DistillationTrainer, "_generate_single_turn", capture)
    result = run(script)
    assert result.exit_code == 0, result.prepared
    assert seen == [expected, expected]


METHODS = ["distill_offline", "distill_logit", "pretrain_clm", "x-trl.mm_sft", "cpt"]


def alter_weights(folder, change):
    from safetensors.torch import load_file, save_file

    file = folder / "model.safetensors"
    weights = load_file(file)
    key = next(k for k in weights if k.endswith("q_proj.weight"))
    if change == "index":
        save_file(weights, folder / "shard.safetensors")
        (folder / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": dict.fromkeys(weights, "shard.safetensors")}),
            encoding="utf-8",
        )
    if change == "extra":
        save_file({key: weights[key]}, folder / "extra.safetensors")
    if change == "unexpected":
        weights["unused.weight"] = weights[key].clone()
    else:
        del weights[key]
    file.unlink()
    save_file(weights, file)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("change", ["missing", "unexpected", "resume"])
def test_exact_resume(method, change, tmp_path, model_dir):
    from dataclasses import replace

    from safetensors.torch import load_file

    first = job(tmp_path, model_dir, method)
    baseline = run(first)
    assert baseline.exit_code == 0, baseline.exit_report
    checkpoint = baseline.committed()[0][2]
    if change != "resume":
        alter_weights(checkpoint, change)
    work = tmp_path / "restart"
    work.mkdir()
    retry = replace(
        first, staging_dir=work, staged_paths={**first.staged_paths, "resume_from": str(checkpoint)}
    )
    resumed = run(retry)
    if change != "resume":
        assert resumed.exit_code != 0, resumed.exit_report
        assert not resumed.committed()
        assert "MRL-CAP-251" in str(resumed.exit_report)
        return
    assert resumed.exit_code == 0, resumed.exit_report
    expected = load_file(baseline.committed()[-1][2] / "model.safetensors")
    actual = load_file(resumed.committed()[-1][2] / "model.safetensors")
    assert expected.keys() == actual.keys()
    assert [k for k in expected if not expected[k].equal(actual[k])] == []


@pytest.mark.parametrize(
    ("method", "role"), [(m, "model") for m in METHODS] + [("distill_logit", "teacher")]
)
@pytest.mark.parametrize("change", ["extra", "index", "layers"])
def test_only_loader_selected_weights(method, role, change, tmp_path, model_dir):
    import shutil
    from pathlib import Path

    script = job(tmp_path, model_dir, method)
    copy = shutil.copytree(Path(script.staged_paths[role]), tmp_path / "changed")
    script.staged_paths = {**script.staged_paths, role: str(copy)}
    if change == "layers":
        config = copy / "config.json"
        cfg = json.loads(config.read_text(encoding="utf-8"))
        cfg.get("vision_config", cfg)["num_hidden_layers"] //= 2
        config.write_text(json.dumps(cfg), encoding="utf-8")
    else:
        alter_weights(copy, change)
    script.dry_run = True
    result = run(script)
    assert result.exit_code != 0, result.exit_report
    assert not result.committed()
    assert "MRL-VAL-003" in str(result.exit_report)


@pytest.mark.parametrize("method", ["cpt", "distill_offline"])
def test_valid_index_loads_every_shard(method, tmp_path, model_dir):
    import shutil

    from safetensors.torch import load_file, save_file

    folder = shutil.copytree(model_dir, tmp_path / "sharded")
    single = folder / "model.safetensors"
    weights = load_file(single)
    single.unlink()
    index = {}
    for i in (0, 1):
        name = f"shard-{i}.safetensors"
        part = {key: weights[key] for key in list(weights)[i::2]}
        save_file(part, folder / name)
        index.update(dict.fromkeys(part, name))
    (folder / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": index}), encoding="utf-8"
    )
    result = run(job(tmp_path, folder, method))
    assert result.exit_code == 0, result.exit_report


@pytest.mark.parametrize("method", METHODS[:-1])
def test_legacy_budget_and_conflict(method):
    from mrl_adapter_trl.advanced.settings import parse
    from mrl_adapter_trl.failures import ConfigError
    from mrl_runtime.adapter import ResolvedConfig

    cfg = ResolvedConfig(method, {}, {"max_steps": 2}, {}, {})
    assert parse(cfg)[0].max_steps == 2
    with pytest.raises(ConfigError):
        parse(ResolvedConfig(method, {"max_steps": 10}, {"max_steps": 2}, {}, {}))


@pytest.mark.parametrize("method", [m for m in METHODS if m != "x-trl.mm_sft"])
def test_conflicting_tied_checkpoint(method, tmp_path, model_dir):
    from dataclasses import replace

    from safetensors.torch import load_file, save_file

    first = job(tmp_path, model_dir, method)
    checkpoint = run(first).committed()[0][2]
    weights = checkpoint / "model.safetensors"
    state = load_file(weights)
    state["lm_head.weight"] = state["model.embed_tokens.weight"].clone().zero_()
    weights.unlink()
    save_file(state, weights)
    work = tmp_path / "restart"
    work.mkdir()
    retry = replace(
        first, staging_dir=work, staged_paths={**first.staged_paths, "resume_from": str(checkpoint)}
    )
    result = run(retry)
    assert result.exit_code != 0
    assert not result.committed()
    assert "MRL-CAP-251" in str(result.exit_report)


@pytest.mark.parametrize("other", ["backup", "default", "pytorch_model.bin"])
def test_cpt_restores_only_checked_adapter(other, tmp_path, model_dir):
    import shutil
    from dataclasses import replace

    import torch
    from safetensors.torch import load_file

    first = job(tmp_path, model_dir, "cpt")
    first.job_spec["engine"]["max_steps"] = 3
    first.job_spec["common"]["update"] = {"strategy": "lora"}
    baseline = run(first)
    assert baseline.exit_code == 0, baseline.exit_report
    early, checkpoint, final = [item[2] for item in baseline.committed()]
    if other == "pytorch_model.bin":
        torch.save({}, checkpoint / other)
    else:
        (checkpoint / other).mkdir()
        for name in ("adapter_model.safetensors", "adapter_config.json"):
            shutil.copyfile(early / name, checkpoint / other / name)
    work = tmp_path / "restart"
    work.mkdir()
    retry = replace(
        first, staging_dir=work, staged_paths={**first.staged_paths, "resume_from": str(checkpoint)}
    )
    result = run(retry)
    assert result.exit_code == 0, result.exit_report
    expected = load_file(final / "adapter_model.safetensors")
    actual = load_file(result.committed()[-1][2] / "adapter_model.safetensors")
    assert expected.keys() == actual.keys()
    assert [k for k in expected if not expected[k].equal(actual[k])] == []
