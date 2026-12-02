"""The real `lmeval` engine on tiny-llama (CPU), through the harness and the FakeAgent."""

# pyright: reportMissingImports=false

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from helpers import EVR, ROOT, TINY, attempt, fixture, samples, stage, suite

from mrl_adapter_lmeval import manifest
from mrl_runtime._generated.mrl.worker.v1 import worker_control_pb2 as pb
from mrl_runtime.builtin.tasks import TaskContext
from mrl_runtime.evals.benchmark import BENCHMARK_IMPORT, REPORT
from mrl_runtime.evals.scoring import REPORT as SCORE_REPORT
from mrl_runtime.evals.scoring import SCORES

pytestmark = pytest.mark.skipif(
    not TINY.is_dir(), reason="run tools/fixtures/make_fixtures.py first"
)

CUSTOM = {
    "id": "repeat",
    "provider": "custom",
    "input": "dataset_0",
    "metrics": [{"name": "loss"}, {"name": "exact_match"}, {"name": "token_f1"}],
}
CHOICE = {
    "id": "quiz",
    "provider": "lmeval",
    "output": "multiple_choice",
    "input": "dataset_1",
    "metrics": [{"name": "acc"}, {"name": "acc_norm"}],
}
GENERATE = {
    "id": "gen",
    "provider": "lmeval",
    "output": "generate_until",
    "input": "dataset_0",
    "max_samples": 4,
    "metrics": [{"name": "exact_match"}],
}


def quiz(n: int = 6) -> list[dict[str, Any]]:
    return [
        {
            "input": f"Pick the animal: {i}",
            "reference": "tiger",
            "meta": {"id": f"mc-{i}", "choices": ["tiger", "planet", "pencil"]},
        }
        for i in range(n)
    ]


@pytest.fixture
def staged(tmp_path: Path) -> dict[str, Path]:
    return {
        "model": TINY,
        "dataset_0": stage(tmp_path / "d0", fixture()[:12]),
        "dataset_1": stage(tmp_path / "d1", quiz()),
    }


def _final(run: Any) -> Path:
    report = run.exit_report
    assert report is not None
    assert report.kind == pb.EXIT_KIND_COMPLETED, report
    finals = [
        where
        for _, _, where in run.committed()
        if json.loads((where / "checkpoint-manifest.json").read_text())["is_final"]
    ]
    assert len(finals) == 1
    return finals[0]


def test_manifest_offers_the_eval_method_offline() -> None:
    doc = manifest()
    assert list(doc.algorithms) == ["eval"]
    assert doc.name == "lmeval"


def test_every_task_kind_scores_each_item_the_same_way_twice(
    tmp_path: Path, staged: dict[str, Path]
) -> None:
    engine = {"evaluation_id": EVR, "subject": "model", "suite": suite([CUSTOM, CHOICE, GENERATE])}
    first = samples(_final(attempt(tmp_path, engine, staged)))
    assert [(s["task"], s["position"]) for s in first][:2] == [("repeat", 0), ("repeat", 1)]
    by_task = {t: [s for s in first if s["task"] == t] for t in ("repeat", "quiz", "gen")}
    assert [len(v) for v in by_task.values()] == [12, 6, 4]
    assert set(by_task["repeat"][0]["scores"]) == {"loss", "exact_match", "token_f1"}
    assert by_task["repeat"][0]["scores"]["loss"] > 0
    assert by_task["quiz"][0]["prediction"] in ("tiger", "planet", "pencil")
    assert set(by_task["quiz"][0]["scores"]) == {"acc", "acc_norm"}
    second = samples(_final(attempt(tmp_path, engine, staged)))
    assert second == first, "greedy decoding and a fixed seed give the same results"


def test_a_stopped_evaluation_continues_from_its_last_progress(
    tmp_path: Path, staged: dict[str, Path]
) -> None:
    limits = {"max_samples": 500, "batch_size": 4, "checkpoint_every": 4}
    engine = {
        "evaluation_id": EVR,
        "subject": "model",
        "suite": suite([CUSTOM], limits=limits, generation={"temperature": 1, "seed": 11}),
    }
    whole = attempt(tmp_path, engine, staged)
    reference = samples(_final(whole))
    progress = sorted(whole.committed(), key=lambda c: c[1])
    assert [step for _, step, _ in progress] == [4, 8, 12, 12]
    # A new attempt staged with the step-8 checkpoint scores only the last 4 items.
    resumed = attempt(tmp_path, engine, staged, resume_from=progress[1][2])
    steps = [m.progress.step for m in resumed.agent.of("progress")]
    assert steps
    assert min(steps) == 12
    assert samples(_final(resumed)) == reference
    # Another evaluation's progress is never used.
    other = {**engine, "evaluation_id": "evr_01JD8X3F4G5H6J7K8M9N0PQRSV"}
    fresh = attempt(tmp_path, other, staged, resume_from=progress[1][2])
    assert min(m.progress.step for m in fresh.agent.of("progress")) == 4


def test_a_lora_checkpoint_is_scored_on_its_base_model(
    tmp_path: Path, staged: dict[str, Path]
) -> None:
    peft = pytest.importorskip("peft")
    transformers = pytest.importorskip("transformers")
    adapter = tmp_path / "adapter"
    model = transformers.AutoModelForCausalLM.from_pretrained(str(TINY))
    lora = peft.get_peft_model(
        model, peft.LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"])
    )
    torch = pytest.importorskip("torch")
    with torch.no_grad():
        for name, param in lora.named_parameters():
            if "lora_B" in name:
                param.normal_(0, 0.3, generator=torch.Generator().manual_seed(17))
    lora.save_pretrained(str(adapter))
    engine = {"evaluation_id": EVR, "subject": "subject", "suite": suite([CUSTOM])}
    with_adapter = samples(_final(attempt(tmp_path, engine, {**staged, "subject": adapter})))
    base = samples(_final(attempt(tmp_path, {**engine, "subject": "model"}, staged)))
    via_version = samples(
        _final(
            attempt(tmp_path, {**engine, "subject": "model"}, {**staged, "model_adapter": adapter})
        )
    )
    assert with_adapter == via_version
    assert with_adapter != base
    full = tmp_path / "full"
    shutil.copytree(TINY, full)
    engine_full = {**engine, "subject": "subject"}
    assert len(samples(_final(attempt(tmp_path, engine_full, {**staged, "subject": full})))) == 12


def test_items_a_task_can_not_score_fail_the_attempt_with_a_plain_reason(
    tmp_path: Path, staged: dict[str, Path]
) -> None:
    bad = quiz(2)
    bad[1]["reference"] = "zebra"
    staged = {**staged, "dataset_1": stage(tmp_path / "bad", bad)}
    run = attempt(
        tmp_path, {"evaluation_id": EVR, "subject": "model", "suite": suite([CHOICE])}, staged
    )
    report = run.exit_report
    assert report is not None
    assert report.kind == pb.EXIT_KIND_FAILED
    assert "choices" in report.failure.message
    no_ref = stage(tmp_path / "noref", [{"input": "x"}])
    run = attempt(
        tmp_path,
        {"evaluation_id": EVR, "subject": "model", "suite": suite([CUSTOM])},
        {**staged, "dataset_0": no_ref},
    )
    assert run.exit_report is not None
    assert run.exit_report.kind == pb.EXIT_KIND_FAILED
    assert "reference" in run.exit_report.failure.message


def test_answers_for_sandboxed_scoring_are_written_without_built_in_metrics(
    tmp_path: Path, staged: dict[str, Path]
) -> None:
    # A benchmark task scored only by its script: the server leaves the metric out of the
    # engine's suite and asks for answers (`generate`); items need no reference.
    scripted = {
        "id": "bench",
        "provider": "custom",
        "input": "dataset_0",
        "generate": True,
        "max_samples": 3,
        "metrics": [],
    }
    items = stage(tmp_path / "bench", [{"input": f"Say {i}"} for i in range(3)])
    engine = {"evaluation_id": EVR, "subject": "model", "suite": suite([scripted])}
    got = samples(_final(attempt(tmp_path, engine, {**staged, "dataset_0": items})))
    assert [s["position"] for s in got] == [0, 1, 2]
    assert all(isinstance(s["prediction"], str) and s["scores"] == {} for s in got)
    assert all(s["reference"] is None for s in got)


@pytest.mark.skipif(
    not sys.platform.startswith("linux") or not os.environ.get("MRL_JAIL_SECCOMP"),
    reason="the Linux Evaluation Lab jail job supplies the agent seccomp filter",
)
def test_csv_benchmark_scores_real_model_answers_in_the_jail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MRL_SANDBOX_PROFILE", "code_exec")
    monkeypatch.setenv("MRL_USER_CODE_ALLOWED", "1")
    source = tmp_path / "source"
    source.mkdir()
    (source / "items.csv").write_text(
        "question,answer,level\nWhat is 2 + 2?,4,2\nWhat is 3 + 3?,6,3\n", encoding="utf-8"
    )
    script = tmp_path / "score.py"
    script.write_text(
        "def score(prediction, reference, item):\n"
        "    assert prediction is not None and reference in ('4', '6')\n"
        "    return int(item['meta']['level']) / 10\n",
        encoding="utf-8",
    )
    benchmark = tmp_path / "benchmark"
    config = {
        "mode": "import",
        "source": {"kind": "file"},
        "mapping": {"input": "question", "reference": "answer", "meta": ["level"]},
    }
    list(
        BENCHMARK_IMPORT.run(
            TaskContext(config, {"source": source, "script": script}, benchmark, lambda: False)
        )
    )
    imported = json.loads((benchmark / REPORT).read_text())
    assert imported["passed"] is True, imported
    task = {
        "id": "csv",
        "provider": "custom",
        "input": "benchmark_0",
        "metrics": [],
        "generate": True,
    }
    engine = {"evaluation_id": EVR, "subject": "model", "suite": suite([task])}
    final = _final(attempt(tmp_path, engine, {"model": TINY, "benchmark_0": benchmark}))
    scored = tmp_path / "scores"
    config = {
        "mode": "evaluation",
        "items": "items",
        "evaluation_id": EVR,
        "metrics": [{"task": "csv", "metric": "script", "kind": "script", "code": "script"}],
    }
    # Eval scoring runs in the built-in worker environment, which includes mrl-rewards.
    subprocess.run(
        [
            str(ROOT / ".venv" / "bin" / "python"),
            "-c",
            "import json, sys; from pathlib import Path; "
            "from mrl_runtime.builtin.tasks import TaskContext; "
            "from mrl_runtime.evals.scoring import EVAL_SCORE; "
            "config, items, script, output = sys.argv[1:]; "
            "list(EVAL_SCORE.run(TaskContext(json.loads(config), "
            "{'items': Path(items), 'script': Path(script)}, Path(output), lambda: False)))",
            json.dumps(config),
            str(final),
            str(benchmark / "score.py"),
            str(scored),
        ],
        check=True,
    )
    report = json.loads((scored / SCORE_REPORT).read_text())
    assert report["passed"] is True, report
    assert [json.loads(line)["value"] for line in (scored / SCORES).read_text().splitlines()] == [
        0.2,
        0.3,
    ]
