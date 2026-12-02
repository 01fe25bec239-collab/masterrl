"""User-brought benchmarks: the `benchmark_import` task (preview, mapping, schema check,
contamination, the scoring script) and the `eval_score` task (dry runs, reward versions as
metrics, custom scripts in the reward sandbox).

Custom scripts need the reward sandbox's jail (Linux, bubblewrap and the agent's filter in
`MRL_JAIL_SECCOMP`): those tests run in ci-evals' jail job; elsewhere a script is refused with
its own code, which is tested here.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from mrl_runtime.builtin.engine import discover_tasks
from mrl_runtime.builtin.tasks import TaskContext, TaskOutput
from mrl_runtime.data.adapter import DatasetAdapter
from mrl_runtime.data.validate import content_hashes
from mrl_runtime.evals.benchmark import (
    BENCHMARK_IMPORT,
    REPORT,
    SOURCE_UNREADABLE,
    UnreadableError,
    map_row,
    render,
)
from mrl_runtime.evals.items import items
from mrl_runtime.evals.scoring import EVAL_SCORE, SCORES, SCORING_FAILED, SCRIPT_NEEDS_JAIL
from mrl_runtime.evals.scoring import REPORT as SCORE_REPORT

JAIL = sys.platform.startswith("linux") and bool(os.environ.get("MRL_JAIL_SECCOMP"))
needs_jail = pytest.mark.skipif(
    not JAIL, reason="needs Linux, bubblewrap and an agent filter in MRL_JAIL_SECCOMP (ci-evals)"
)
unix = pytest.mark.skipif(sys.platform == "win32", reason="the reward service uses Unix sockets")


@pytest.fixture
def as_the_agent_starts_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """What the agent sets on an `eval_score` job it starts in its code_exec sandbox; the
    reward service still proves the jail itself (seccomp, no_new_privs, no network)."""
    monkeypatch.setenv("MRL_SANDBOX_PROFILE", "code_exec")
    monkeypatch.setenv("MRL_USER_CODE_ALLOWED", "1")


ROWS = [
    {"id": f"q{i}", "question": f"What is {i} plus {i}?", "answer": str(2 * i), "level": i % 3}
    for i in range(12)
]
SCRIPT = """
def score(prediction, reference, item):
    return 1.0 if prediction.strip() == (reference or "").strip() else 0.0
"""


@pytest.fixture
def tmp() -> Iterator[Path]:
    # Short path: the reward service's Unix socket lives under it.
    with tempfile.TemporaryDirectory(
        prefix="bm", dir="/tmp" if Path("/tmp").is_dir() else None
    ) as d:
        yield Path(d)


def csv_source(folder: Path, rows: list[dict[str, Any]] = ROWS) -> Path:
    src = folder / "source"
    src.mkdir(parents=True)
    with (src / "bench.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return src


def run_import(
    tmp: Path, inputs: dict[str, Any], staged: dict[str, Path]
) -> tuple[dict[str, Any], list[TaskOutput], Path]:
    assert BENCHMARK_IMPORT.validate(inputs, staged) == []
    out = tmp / "out"
    events = list(BENCHMARK_IMPORT.run(TaskContext(inputs, staged, out, lambda: False)))
    outputs = [e for e in events if isinstance(e, TaskOutput)]
    for o in outputs:
        assert (out / o.path).is_file(), o.path
    return json.loads((out / REPORT).read_text(encoding="utf-8")), outputs, out


MAPPING = {"input": "{{question}}", "reference": "answer", "id": "id", "meta": ["level"]}


def test_both_tasks_are_registered_for_existing_job_kinds() -> None:
    tasks, problems = discover_tasks()
    assert problems == []
    assert tasks["benchmark_import"].job_kind == "IMPORT"
    assert tasks["eval_score"].job_kind == "REWARD_PREVIEW"


def test_preview_lists_columns_ten_rows_a_guess_and_each_mapped_row(tmp: Path) -> None:
    src = csv_source(tmp, [*ROWS[:11], {"id": "", "question": "", "answer": "x", "level": 0}])
    report, outputs, _ = run_import(
        tmp,
        {"mode": "preview", "source": {"kind": "file"}, "mapping": {"input": "question"}},
        {"source": src},
    )
    assert [o.path for o in outputs] == [REPORT]
    assert report["passed"] is True
    assert report["columns"] == ["id", "question", "answer", "level"]
    assert len(report["rows"]) == 10
    assert report["suggested"] == {"input": "question", "reference": "answer", "id": "id"}
    assert report["mapped"][0] == {"row": 1, "record": {"input": "What is 0 plus 0?"}}


def test_a_csv_benchmark_imports_as_an_eval_dataset_with_its_script(tmp: Path) -> None:
    src = csv_source(tmp)
    script = tmp / "script"
    script.mkdir()
    (script / "score.py").write_text(SCRIPT, encoding="utf-8")
    train = tmp / "against_0"
    train.mkdir()
    leaked = content_hashes("eval.v1", {"input": "What is 3 plus 3?"})
    (train / "content_hashes.txt").write_text("".join(f"{h}\n" for h in leaked), encoding="utf-8")
    report, outputs, out = run_import(
        tmp,
        {
            "mode": "import",
            "source": {"kind": "file"},
            "mapping": MAPPING,
            "against": {"against_0": "dsv_train"},
        },
        {"source": src, "script": script, "against_0": train},
    )
    assert report["passed"] is True, report
    assert report["rows"] == 12
    assert report["contamination"]["against_0"]["overlapping"] == 1
    assert report["contamination"]["against_0"]["dataset_version_id"] == "dsv_train"
    paths = {o.path for o in outputs}
    assert {"dataset.json", "content_hashes.txt", "score.py", REPORT} <= paths
    data = DatasetAdapter(out)
    got = list(items(data, 100))
    assert [it.sample_id for it in got[:2]] == ["q0", "q1"]
    assert got[3].text == "What is 3 plus 3?"
    assert got[3].reference == "6"
    assert got[3].meta["level"] in (0, "0")
    assert (out / "score.py").read_text(encoding="utf-8") == SCRIPT


@pytest.mark.parametrize(
    ("script", "why"),
    [("def score(:\n", "can't be read as Python"), ("x = 1\n", "def score(")],
)
def test_a_script_that_isnt_usable_python_is_refused(tmp: Path, script: str, why: str) -> None:
    src = csv_source(tmp)
    folder = tmp / "script"
    folder.mkdir()
    (folder / "score.py").write_text(script, encoding="utf-8")
    report, _, _ = run_import(
        tmp,
        {"mode": "import", "source": {"kind": "file"}, "mapping": MAPPING},
        {"source": src, "script": folder},
    )
    assert report["passed"] is False
    assert report["code"] == SOURCE_UNREADABLE
    assert why in report["message"]


def test_rows_that_dont_map_fail_the_import_with_examples(tmp: Path) -> None:
    rows = [*ROWS[:3], {"id": "q1", "question": "dup", "answer": "1", "level": 0}]
    src = csv_source(tmp, rows)
    report, outputs, _ = run_import(
        tmp, {"mode": "import", "source": {"kind": "file"}, "mapping": MAPPING}, {"source": src}
    )
    assert [o.path for o in outputs] == [REPORT]
    assert report["passed"] is False
    assert report["code"] == SOURCE_UNREADABLE
    assert report["problems"] == [{"row": 4, "problem": "item id 'q1' is used twice"}]


def test_templates_read_columns_fields_and_indexes_and_nothing_else() -> None:
    row = {"q": "2+2?", "choices": ["3", "4"], "answer": 1, "nested": {"a": "x"}}
    assert render("Q: {{ q }}", row) == "Q: 2+2?"
    assert render("{{choices[answer]}}", row) == "4"
    assert render("{{nested.a}}", row) == "x"
    assert render("{{choices}}", row) == ["3", "4"], "a whole placeholder keeps the value"
    for bad in ("{{ q | upper }}", "{% if q %}x{% endif %}", "{{missing}}", "{{choices[9]}}"):
        with pytest.raises(UnreadableError):
            render(bad, row)
    rec = map_row({"input": "q", "reference": "answer", "choices": "choices"}, row)
    assert rec == {"input": "2+2?", "reference": "4", "meta": {"choices": ["3", "4"]}}


def test_a_folder_benchmark_brings_its_own_mapping_and_scoring(tmp: Path) -> None:
    src = csv_source(tmp)
    (src / "score.py").write_text(SCRIPT, encoding="utf-8")
    (src / "benchmark.yaml").write_text(
        "data: [bench.csv]\n"
        "mapping: {input: question, reference: answer, id: id}\n"
        "scoring: {metrics: [{name: exact_match}], script: score.py, range: [0, 1]}\n"
        "output: generate\n",
        encoding="utf-8",
    )
    report, outputs, _ = run_import(
        tmp, {"mode": "import", "source": {"kind": "folder"}}, {"source": src}
    )
    assert report["passed"] is True, report
    assert report["resolved"]["mapping"] == {"input": "question", "reference": "answer", "id": "id"}
    assert report["resolved"]["scoring"]["script"] == "score.py"
    assert "score.py" in {o.path for o in outputs}


@pytest.mark.parametrize(
    "yaml_text",
    [
        "dataset_path: a/b\ndoc_to_text: !function utils.doc_to_text\n",
        "dataset_path: a/b\nprocess_docs: x\ndoc_to_text: '{{q}}'\n",
        "doc_to_text: '{{q}}'\n",
    ],
)
def test_lmeval_tasks_with_code_or_no_dataset_are_refused_before_any_download(
    tmp: Path, yaml_text: str
) -> None:
    report, _, _ = run_import(
        tmp,
        {
            "mode": "preview",
            "source": {"kind": "lmeval_yaml", "yaml": yaml_text, "revision": "a" * 40},
        },
        {},
    )
    assert report["passed"] is False
    assert report["code"] == SOURCE_UNREADABLE


def test_bad_inputs_are_named_before_anything_runs() -> None:
    issues = BENCHMARK_IMPORT.validate(
        {
            "mode": "nope",
            "source": {"kind": "hf", "repo": "a/b", "revision": "main"},
            "mapping": {"inputs": "q"},
        },
        {},
    )
    paths = {i.path for i in issues}
    assert {
        "/inputs/mode",
        "/inputs/source/revision",
        "/inputs/mapping/inputs",
        "/inputs/mapping/input",
    } <= paths


# ---- eval_score ----


def imported(tmp: Path) -> Path:
    src = csv_source(tmp)
    _, _, out = run_import(
        tmp, {"mode": "import", "source": {"kind": "file"}, "mapping": MAPPING}, {"source": src}
    )
    return out


def run_score(
    tmp: Path, inputs: dict[str, Any], staged: dict[str, Path]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    assert EVAL_SCORE.validate(inputs, staged) == []
    out = tmp / "scored"
    list(EVAL_SCORE.run(TaskContext(inputs, staged, out, lambda: False)))
    rows = [json.loads(line) for line in (out / SCORES).read_text(encoding="utf-8").splitlines()]
    return json.loads((out / SCORE_REPORT).read_text(encoding="utf-8")), rows


def test_a_dry_run_scores_five_items_with_their_references(tmp: Path) -> None:
    bench = imported(tmp)
    report, rows = run_score(
        tmp,
        {
            "mode": "dry_run",
            "items": "benchmark",
            "metrics": [{"task": "t", "metric": "exact_match", "kind": "builtin"}],
        },
        {"benchmark": bench},
    )
    assert report["passed"] is True
    assert report["metrics"] == [
        {"task": "t", "metric": "exact_match", "scored": 5, "failed": 0, "first_problem": ""}
    ]
    assert [r["value"] for r in rows] == [1.0] * 5


@pytest.mark.parametrize("metric", ["exact_match", "acc"])
def test_dry_run_rejects_an_item_missing_a_metric_input(tmp: Path, metric: str) -> None:
    src = csv_source(tmp)
    mapping = {"input": "question"}
    if metric == "acc":
        mapping["reference"] = "answer"
    imported, _, folder = run_import(
        tmp, {"mode": "import", "source": {"kind": "file"}, "mapping": mapping}, {"source": src}
    )
    assert imported["passed"] is True
    report, _ = run_score(
        tmp,
        {
            "mode": "dry_run",
            "items": "benchmark",
            "metrics": [{"task": "t", "metric": metric, "kind": "builtin"}],
        },
        {"benchmark": folder},
    )
    assert report["passed"] is False
    assert report["metrics"][0]["failed"] == 5


def samples(tmp: Path) -> Path:
    folder = tmp / "samples"
    folder.mkdir()
    lines = [
        {
            "task": "t",
            "sample_id": f"s{i}",
            "position": i,
            "input": "1+1?",
            "reference": "2",
            "prediction": f"<answer>{1 + i % 2}</answer>",
            "scores": {},
        }
        for i in range(4)
    ]
    (folder / "samples.jsonl").write_text(
        "".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8"
    )
    return folder


MATH_POLICY = {
    "apiVersion": "mrl.dev/reward/v1",
    "kind": "RewardPolicy",
    "metadata": {"name": "math", "signal": "scalar.sequence"},
    "spec": {
        "components": [{"id": "correct", "use": "builtin/math.verify@1", "weight": 1.0}],
        "aggregation": {"method": "weighted_sum", "where": "platform"},
        "failure": {
            "on_timeout": {"action": "mask"},
            "on_error": {"action": "mask"},
            "max_failure_rate": 1.0,
        },
        "tests": "tests.yaml",
    },
}


@unix
def test_a_published_reward_scores_evaluation_answers_in_its_service(tmp: Path) -> None:
    report, rows = run_score(
        tmp,
        {
            "mode": "evaluation",
            "evaluation_id": "evr_x",
            "items": "samples",
            "metrics": [
                {
                    "task": "t",
                    "metric": "reward",
                    "kind": "reward",
                    "prefix": "reward_0",
                    "reward": {
                        "version_id": "rwdv_a",
                        "sandbox_tier": "standard",
                        "policy": MATH_POLICY,
                    },
                }
            ],
        },
        {"samples": samples(tmp)},
    )
    assert report["passed"] is True, report
    assert [(r["sample_id"], r["value"]) for r in rows] == [
        ("s0", 0.0),
        ("s1", 1.0),
        ("s2", 0.0),
        ("s3", 1.0),
    ]


@unix
def test_without_a_jail_a_scoring_script_is_refused_with_its_own_code(tmp: Path) -> None:
    if JAIL:
        pytest.skip("this machine has a jail; the jail tests cover it")
    if sys.platform.startswith("linux") and os.environ.get("MRL_USER_CODE_ALLOWED") == "1":
        pytest.skip("an isolating sandbox allows user code here")
    script = tmp / "script"
    script.mkdir()
    (script / "score.py").write_text("raise SystemExit('must never run')\n", encoding="utf-8")
    report, rows = run_score(
        tmp,
        {
            "mode": "evaluation",
            "items": "samples",
            "metrics": [{"task": "t", "metric": "script", "kind": "script", "code": "script"}],
        },
        {"samples": samples(tmp), "script": script},
    )
    assert report["passed"] is False
    assert report["code"] == SCRIPT_NEEDS_JAIL
    assert rows == []


# ---- in the jail (ci-evals, Linux + bubblewrap) ----


def script_run(tmp: Path, code: str, mode: str = "evaluation") -> tuple[dict[str, Any], list[Any]]:
    script = tmp / "script"
    script.mkdir()
    (script / "score.py").write_text(code, encoding="utf-8")
    staged = {"script": script}
    if mode == "evaluation":
        staged["items"] = samples(tmp)
    else:
        staged["items"] = imported(tmp)
    return run_score(
        tmp,
        {
            "mode": mode,
            "items": "items",
            "metrics": [{"task": "t", "metric": "script", "kind": "script", "code": "script"}],
        },
        staged,
    )


@needs_jail
@pytest.mark.usefixtures("as_the_agent_starts_it")
def test_in_the_jail_a_scoring_script_scores_every_item(tmp: Path) -> None:
    report, rows = script_run(tmp, SCRIPT, mode="dry_run")
    assert report["passed"] is True, report
    assert [r["value"] for r in rows] == [1.0] * 5
    assert "reward_exec.ready" in report["logs"]["0"]
    assert "jail_skipped" not in report["logs"]["0"]


@needs_jail
@pytest.mark.usefixtures("as_the_agent_starts_it")
def test_pass_at_two_requires_one_answer_to_pass_its_tests(tmp: Path) -> None:
    source = tmp / "samples.jsonl"
    sample = {
        "task": "code",
        "sample_id": "one",
        "input": "Implement increment(n).",
        "meta": {"tests": "assert increment(2) == 3"},
    }
    incorrect = "def increment(n): return n"
    correct = "def increment(n): return n + 1"
    variants = [
        {**sample, "prediction": incorrect, "predictions": [incorrect, correct]},
        {**sample, "sample_id": "two", "prediction": incorrect, "predictions": [incorrect] * 2},
    ]
    source.write_text("\n".join(map(json.dumps, variants)), encoding="utf-8")
    report, scores = run_score(
        tmp,
        {
            "mode": "evaluation",
            "items": "items",
            "metrics": [{"task": "code", "metric": "pass_at_k", "kind": "pass_at_k", "k": 2}],
        },
        {"items": source},
    )
    assert report["passed"] is True, report
    assert [row["value"] for row in scores] == [1.0, 0.0]


HOSTILE = """
import glob, os, socket

SECRET = {secret!r}
OUTSIDE = {outside!r}

def score(prediction, reference, item):
    findings = []
    try:
        socket.create_connection(("1.1.1.1", 80), timeout=2)
        findings.append("network")
    except OSError:
        pass
    # The test's own environment holds SECRET: it must not show up anywhere in here, not
    # in this process and not in any process this one can see.
    if SECRET in "".join(os.environ.values()):
        findings.append("environment")
    for path in glob.glob("/proc/*/environ"):
        try:
            if SECRET.encode() in open(path, "rb").read():
                findings.append(path)
        except OSError:
            pass
    for path in (OUTSIDE + "/canary.txt", os.path.expanduser("~/.ssh/id_rsa")):
        try:
            open(path).read()
            findings.append("read " + path)
        except OSError:
            pass
    try:
        open(OUTSIDE + "/written.txt", "w").write("x")
        findings.append("write")
    except OSError:
        pass
    if findings:
        raise RuntimeError("escaped: " + ",".join(findings))
    return 0.5
"""


@needs_jail
@pytest.mark.usefixtures("as_the_agent_starts_it")
def test_in_the_jail_a_hostile_script_reaches_nothing(
    tmp: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "canary-" + os.urandom(8).hex()
    monkeypatch.setenv("MRL_CREDENTIAL_EVAL_CANARY", secret)
    outside = tmp / "outside"
    outside.mkdir()
    (outside / "canary.txt").write_text(secret, encoding="utf-8")
    report, rows = script_run(tmp, HOSTILE.format(secret=secret, outside=str(outside)))
    assert not (outside / "written.txt").exists()
    # Either every attempt failed inside the jail (each item scores 0.5), or the sandbox
    # stopped the service; nothing the script tried got out.
    if report["passed"]:
        assert {r["value"] for r in rows} == {0.5}, rows
    else:
        assert report["code"] in ("MRL-RWD-293", "MRL-RWD-298", SCORING_FAILED), report
        assert all(r["value"] is None for r in rows)
    assert "escaped" not in json.dumps(report), report
    assert secret not in json.dumps(report) + json.dumps(rows)


@needs_jail
@pytest.mark.usefixtures("as_the_agent_starts_it")
def test_in_the_jail_a_script_that_never_answers_times_out_per_item(tmp: Path) -> None:
    report, rows = script_run(tmp, "def score(p, r, i):\n    while True:\n        pass\n")
    assert report["passed"] is False
    assert report["code"] in (SCORING_FAILED, "MRL-RWD-293")
    assert all(r["value"] is None for r in rows)
