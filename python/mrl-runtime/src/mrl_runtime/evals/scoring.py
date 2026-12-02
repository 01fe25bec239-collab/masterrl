"""The `eval_score` task (EVAL_SCORE jobs, `code_exec` sandbox: no network, no secrets).

It scores answers with code that must never run next to the harness: a benchmark's custom
scoring script, or a published reward version used as a metric. Each runs in P29's reward
service (`mrl-reward-sandboxed --jail`, started by `reward_preview.Service`), its own
bubblewrap jail inside this job's sandbox. Where there is no jail (not Linux, no
bubblewrap), custom code is refused and the report says so with `SCRIPT_NEEDS_JAIL`.

A scoring script is plain Python with `def score(prediction, reference, item) -> float`
(`item`: `{id, task, input, meta}`). This task wraps it as a one-component reward bundle
(`code/mrl_eval_score.py` loads `code/user_score.py`), so it gets the reward sandbox's limits:
per-sample timeouts, memory, no network, a read-only bundle. An exception, a value that is not
a finite number or one outside the declared `range` fails that item only (no score).

Modes (`inputs.mode`):
- `dry_run`: the first `dry_run_items` (5) items of the staged benchmark folder, with each
  reference as the answer; built-in metrics are scored too. The server makes the benchmark
  version READY only if every metric passes on all trial items.
- `evaluation`: every line of the staged `samples.jsonl` (the EVAL run's final results).

Outputs: `scores.jsonl` (`{task, sample_id, metric, value, status}` per item and metric) and
`score-report.json` (format `mrl-eval-scores/1`).
"""

from __future__ import annotations

import json
import math
import os
import shutil
import signal
import sys
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, cast

from mrl_runtime.adapter.events import Progress
from mrl_runtime.adapter.types import Issue
from mrl_runtime.builtin.reward_preview import Service
from mrl_runtime.builtin.tasks import BuiltinTask, TaskContext, TaskEvent, TaskOutput
from mrl_runtime.data.adapter import DatasetAdapter
from mrl_runtime.errors import TASK_INPUT_INVALID, MrlError
from mrl_runtime.evals import metrics as builtin
from mrl_runtime.evals.items import items
from mrl_runtime.rewards_client import SANDBOX_VIOLATION, RewardInfraError, Sample

SCORES = "scores.jsonl"
REPORT = "score-report.json"
REPORT_FORMAT = "mrl-eval-scores/1"
MODES = ("dry_run", "evaluation")
KINDS = ("script", "reward", "pass_at_k")
DRY_RUN_ITEMS = 5
MAX_ITEMS = 100_000
BATCH = 64
LOG_EXCERPT = 4096
# Codes this part owns (guidance/fragments/errors/p32.yaml).
SCRIPT_NEEDS_JAIL = "MRL-CAP-320"
SCORING_FAILED = "MRL-DATA-322"
# P29's codes the reward service answers with.
USER_CODE_REFUSED = "MRL-RWD-295"

WRAPPER = '''"""A benchmark's scoring script as a reward component (by mrl_runtime.evals)."""

import importlib.util
import math
from pathlib import Path

from mrl_rewards.types import ComponentSpec, RewardResult, Status

LO, HI = {lo!r}, {hi!r}
_spec = importlib.util.spec_from_file_location(
    "mrl_eval_user_score", Path(__file__).with_name("user_score.py")
)
if _spec is None or _spec.loader is None:
    raise ImportError("user_score.py can't be loaded")
_user = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_user)


class Score:
    spec = ComponentSpec(
        name="mrl.eval.score",
        version="1.0.0",
        value_range=(LO, HI),
        deterministic=True,
        param_schema={{"type": "object"}},
        description="A benchmark's scoring script.",
    )

    def setup(self, ctx):
        pass

    def teardown(self):
        pass

    def score(self, batch):
        out = []
        for s in batch.samples:
            ref = s.reference if isinstance(s.reference, dict) else {{}}
            try:
                item = ref.get("item") or {{}}
                value = float(_user.score(s.completion, ref.get("reference"), item))
            except Exception as e:  # the user's code: any failure scores this item as failed
                out.append(RewardResult.failed(Status.ERROR, f"{{type(e).__name__}}: {{e}}"))
                continue
            if not math.isfinite(value) or not LO <= value <= HI:
                out.append(
                    RewardResult.failed(
                        Status.INVALID_OUTPUT, f"the score {{value!r}} is outside {{LO}} to {{HI}}"
                    )
                )
                continue
            out.append(RewardResult.ok(value))
        return out
'''

COMPONENTS = "components: [{module: mrl_eval_score, class: Score, namespace: org}]\n"


def script_policy() -> dict[str, Any]:
    """The reward policy of a wrapped scoring script: one component, failures masked."""
    return {
        "apiVersion": "mrl.dev/reward/v1",
        "kind": "RewardPolicy",
        "metadata": {"name": "benchmark-script", "signal": "scalar.sequence"},
        "spec": {
            "components": [{"id": "score", "use": "org/mrl.eval.score@1", "weight": 1.0}],
            "aggregation": {"method": "weighted_sum", "where": "platform"},
            "failure": {
                "on_timeout": {"action": "mask"},
                "on_error": {"action": "mask"},
                "max_failure_rate": 1.0,
            },
            "tests": "tests.yaml",
        },
    }


def _bad(message: str, path: str) -> Issue:
    return Issue(TASK_INPUT_INVALID, message, path=path)


def _range(m: Mapping[str, Any]) -> tuple[float, float] | None:
    r = m.get("range", [0.0, 1.0])
    if not isinstance(r, list) or len(cast(list[object], r)) != 2:
        return None
    lo, hi = cast(list[object], r)
    if not all(isinstance(x, int | float) and not isinstance(x, bool) for x in (lo, hi)):
        return None
    flo, fhi = float(cast(float, lo)), float(cast(float, hi))
    return (flo, fhi) if math.isfinite(flo) and math.isfinite(fhi) and flo < fhi else None


def _validate(inputs: Mapping[str, Any], staged: Mapping[str, Path]) -> list[Issue]:  # noqa: PLR0912
    issues: list[Issue] = []
    mode = inputs.get("mode")
    if mode not in MODES:
        return [_bad("mode must be dry_run or evaluation.", "/inputs/mode")]
    name = inputs.get("items")
    if not isinstance(name, str) or name not in staged:
        issues.append(_bad("Name the staged items input.", "/inputs/items"))
    raw = inputs.get("metrics")
    mets = cast(list[object], raw) if isinstance(raw, list) else None
    if mets is None:
        return [*issues, _bad("metrics must be a list.", "/inputs/metrics")]
    for i, m in enumerate(mets):
        at = f"/inputs/metrics/{i}"
        if not isinstance(m, Mapping):
            issues.append(_bad("Each metric is an object.", at))
            continue
        d = cast(Mapping[str, Any], m)
        if d.get("kind") not in (*KINDS, "builtin"):
            issues.append(_bad("kind must be script, reward, pass_at_k or builtin.", f"{at}/kind"))
        if not isinstance(d.get("task"), str) or not isinstance(d.get("metric"), str):
            issues.append(_bad("Each metric names its task and metric.", at))
        if d.get("kind") == "script":
            code = d.get("code")
            if not isinstance(code, str) or code not in staged:
                issues.append(_bad("A script metric names its staged script.", f"{at}/code"))
            if _range(d) is None:
                issues.append(_bad("range must be [low, high] with low < high.", f"{at}/range"))
        if d.get("kind") == "reward":
            r = d.get("reward")
            if not isinstance(r, Mapping) or not str(
                cast(Mapping[str, Any], r).get("version_id", "")
            ).startswith("rwdv_"):
                issues.append(_bad("A reward metric needs its reward version.", f"{at}/reward"))
        if d.get("kind") == "pass_at_k":
            k = d.get("k")
            if type(k) is not int or not 1 <= k <= 10:
                issues.append(_bad("k must be an integer from 1 to 10.", f"{at}/k"))
        if d.get("kind") == "builtin" and (
            mode != "dry_run"
            or d.get("metric")
            not in (
                *builtin.METRICS,
                *builtin.MODEL_METRICS,
                *builtin.CHOICE_METRICS,
            )
        ):
            issues.append(_bad("Use a supported built-in dry-run metric.", f"{at}/metric"))
    return issues


@dataclass(frozen=True)
class Answer:
    task: str
    sample_id: str
    input: str
    reference: str | None
    prediction: str
    meta: Mapping[str, Any]
    choices: tuple[str, ...] = ()
    predictions: tuple[str, ...] = ()


def _samples(path: Path) -> list[Answer]:
    f = path / "samples.jsonl" if path.is_dir() else path
    out: list[Answer] = []
    try:
        lines = f.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise MrlError(TASK_INPUT_INVALID, "The answers can't be read.", detail=str(exc)) from exc
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            d = cast(Mapping[str, Any], json.loads(line))
            out.append(
                Answer(
                    str(d["task"]),
                    str(d["sample_id"]),
                    str(d.get("input", "")),
                    None if d.get("reference") is None else str(d["reference"]),
                    str(d["prediction"]),
                    cast(Mapping[str, Any], d.get("meta", {})),
                    predictions=tuple(cast(list[str], d.get("predictions", []))),
                )
            )
        except (ValueError, KeyError, TypeError) as exc:
            raise MrlError(
                TASK_INPUT_INVALID, f"Line {n} of samples.jsonl can't be read.", detail=str(exc)
            ) from exc
        if len(out) > MAX_ITEMS:
            raise MrlError(TASK_INPUT_INVALID, f"There are more than {MAX_ITEMS} answers.")
    return out


def _dry_run(path: Path, tasks: Sequence[str], n: int) -> list[Answer]:
    data = DatasetAdapter(path)
    out: list[Answer] = []
    for it in items(data, n):
        ref = it.reference or ""
        out.extend(
            Answer(t, it.sample_id, it.text, it.reference, ref, it.meta, it.choices) for t in tasks
        )
    return out


def _bundle(work: Path, i: int, script: Path, lo: float, hi: float) -> dict[str, Path]:
    """Staged-style entries (`<prefix>.code/<file>`) of a wrapped scoring script."""
    d = Path(tempfile.mkdtemp(prefix=f"sc{i}-", dir=work))
    (d / "components.yaml").write_text(COMPONENTS, encoding="utf-8")
    (d / "mrl_eval_score.py").write_text(WRAPPER.format(lo=lo, hi=hi), encoding="utf-8")
    f = script / "score.py" if script.is_dir() else script
    (d / "user_score.py").write_bytes(f.read_bytes())
    prefix = f"script_{i}"
    return {f"{prefix}.code/{p.name}": p for p in sorted(d.iterdir())}


@dataclass
class Tally:
    task: str
    metric: str
    scored: int = 0
    failed: int = 0
    first_problem: str = ""


def _reference(kind: str, a: Answer) -> object:
    if kind == "script":
        return {
            "reference": a.reference,
            "item": {"id": a.sample_id, "task": a.task, "input": a.input, "meta": dict(a.meta)},
        }
    return a.reference


def _service_scores(
    ctx: TaskContext, work: Path, i: int, m: Mapping[str, Any], answers: Sequence[Answer]
) -> Iterator[tuple[Answer, float | None, str, str]]:
    kind = str(m["kind"])
    if kind == "script":
        lo, hi = _range(m) or (0.0, 1.0)
        staged = _bundle(work, i, ctx.staged_paths[str(m["code"])], lo, hi)
        reward: Mapping[str, Any] = {
            "version_id": f"rwdv_script{i}",
            "sandbox_tier": "standard",
            "policy": script_policy(),
        }
        prefix = f"script_{i}"
    else:
        reward = cast(Mapping[str, Any], m["reward"])
        prefix = str(m.get("prefix", f"reward_{i}"))
        staged = dict(ctx.staged_paths)
    service = Service(work, staged, reward, prefix)
    try:
        service.start()
        for start in range(0, len(answers), BATCH):
            if ctx.cancelled():
                return
            batch = answers[start : start + BATCH]
            samples = [
                Sample(
                    prompt=a.input,
                    completion=a.prediction,
                    group_id=a.sample_id,
                    reference=_reference(kind, a),
                )
                for a in batch
            ]
            for a, o in zip(batch, service.score(samples), strict=True):
                status = o.worst_status
                reason = next(
                    (str(d.get("reason", "")) for d in o.diagnostics.values() if d.get("reason")),
                    "",
                )
                yield (
                    a,
                    (o.value if o.value is not None and math.isfinite(o.value) else None),
                    ("OK" if o.value is not None else status),
                    reason,
                )
    finally:
        log = service.excerpt()
        service.close()
        (work / f"service-{i}.log").write_text(log[-LOG_EXCERPT:], encoding="utf-8")


def _builtin_scores(
    m: Mapping[str, Any], answers: Sequence[Answer]
) -> Iterator[tuple[Answer, float | None, str, str]]:
    params = cast(Mapping[str, Any], m.get("params") or {})
    metric = str(m["metric"])
    for a in answers:
        if a.reference is None:
            yield a, None, "ERROR", "The item needs an expected answer."
            continue
        if metric in builtin.CHOICE_METRICS and (
            len(a.choices) < 2 or a.reference not in a.choices
        ):
            yield a, None, "ERROR", "The expected answer must be one of at least two choices."
            continue
        if metric in (*builtin.CHOICE_METRICS, *builtin.MODEL_METRICS):
            # The trial checks the inputs these metrics will need from a real model run.
            yield a, 1.0, "OK", ""
            continue
        try:
            value = builtin.score(metric, a.prediction, a.reference, params)
        except (ValueError, KeyError) as exc:
            yield a, None, "ERROR", str(exc)
            continue
        yield a, value, "OK", ""


def _code_answer(prediction: str) -> str:
    code = prediction.strip()
    if code.startswith("```") and code.endswith("```"):
        return code.partition("\n")[2][:-3]
    return code


def _pass_scores(
    answers: Sequence[Answer],
    k: int,
    *,
    trial: bool,
) -> Iterator[tuple[Answer, float | None, str, str]]:
    if (
        os.environ.get("MRL_SANDBOX_PROFILE") != "code_exec"
        or os.environ.get("MRL_USER_CODE_ALLOWED") != "1"
    ):
        raise MrlError(USER_CODE_REFUSED, "Code evaluation needs the agent's code sandbox.")
    # Built-in task discovery also runs in trainer environments without mrl-rewards.
    from mrl_rewards.code.components import CodeUnitTests  # noqa: PLC0415
    from mrl_rewards.types import RewardContext, RewardError, RewardSample, Status  # noqa: PLC0415

    component = CodeUnitTests()
    try:
        component.setup(RewardContext({"answer_extractor": "full"}))
    except RewardError as exc:
        raise MrlError(USER_CODE_REFUSED, exc.message) from exc
    for a in answers:
        tests = a.meta.get("tests")
        predictions = (a.reference or "",) if trial else (a.predictions or (a.prediction,))[:k]
        if not isinstance(tests, str) or not tests.strip() or (trial and not a.reference):
            yield a, None, "ERROR", "Code items need tests in metadata and a reference solution."
            continue
        if not trial and len(predictions) != k:
            yield (
                a,
                None,
                "ERROR",
                "The evaluation did not generate the requested number of answers.",
            )
            continue
        passed = False
        error = ""
        for prediction in predictions:
            code = _code_answer(prediction)
            result = component.score_one(
                RewardSample(
                    a.sample_id,
                    a.sample_id,
                    a.input,
                    code,
                    0,
                    "stop",
                    {"verifier": {"tests": tests}},
                )
            )
            if "sandbox_violation" in result.flags:
                raise MrlError(SANDBOX_VIOLATION, "The sandbox stopped a code answer.")
            if result.status == Status.OK:
                passed |= result.value == 1.0
            elif result.status != Status.TIMEOUT or trial:
                error = str(result.diagnostics.get("reason", "The code checks did not finish."))
        if error:
            yield a, None, "ERROR", error
        elif trial and not passed:
            yield a, None, "ERROR", "The reference solution did not pass its tests."
        else:
            yield a, float(passed), "OK", ""


def _write_report(out: Path, doc: dict[str, Any]) -> None:
    body = {"format": REPORT_FORMAT, **doc}
    (out / REPORT).write_text(
        json.dumps(body, ensure_ascii=False, sort_keys=True), encoding="utf-8"
    )


def _run(ctx: TaskContext) -> Iterator[TaskEvent]:
    out = ctx.output_dir
    out.mkdir(parents=True, exist_ok=True)
    mode = str(ctx.inputs["mode"])
    mets = [cast(Mapping[str, Any], m) for m in cast(list[object], ctx.inputs["metrics"])]
    source = ctx.staged_paths[str(ctx.inputs["items"])]
    if mode == "dry_run":
        tasks = list(dict.fromkeys(str(m["task"]) for m in mets))
        n = int(ctx.inputs.get("dry_run_items", DRY_RUN_ITEMS))
        answers = _dry_run(source, tasks, max(1, min(n, DRY_RUN_ITEMS)))
    else:
        answers = _samples(source)
    tallies: list[Tally] = []
    base: dict[str, Any] = {"mode": mode, "evaluation_id": ctx.inputs.get("evaluation_id")}
    work = Path(tempfile.mkdtemp(prefix="mrl-es-"))
    violation = False
    try:
        with (out / SCORES).open("w", encoding="utf-8") as f:
            for i, m in enumerate(mets):
                tally = Tally(str(m["task"]), str(m["metric"]))
                tallies.append(tally)
                failure = _score_one(ctx, work, i, m, answers, tally, f)
                if failure is not None:
                    violation = _is_violation(failure)
                    if violation:
                        break
                    f.truncate(0)
                    _write_report(
                        out, {**base, "passed": False, **failure, "log_excerpt": _log(work, i)}
                    )
                    yield TaskOutput(SCORES, "data", "jsonl")
                    yield TaskOutput(REPORT, "report", "json")
                    return
                yield Progress(step=i + 1, total_steps=len(mets), phase="score")
        logs = {str(i): _log(work, i) for i in range(len(mets))}
    finally:
        shutil.rmtree(work, ignore_errors=True)
    if violation:
        # The agent receives the same exit status as a bubblewrap wrapper that caught SIGSYS
        # (as P29's reward preview does), so the job fails SANDBOX_VIOLATION.
        os._exit(128 + signal.SIGSYS)
    incomplete = [t for t in tallies if t.scored == 0 or (mode == "dry_run" and t.failed)]
    summary = [
        {
            "task": t.task,
            "metric": t.metric,
            "scored": t.scored,
            "failed": t.failed,
            "first_problem": t.first_problem[:500],
        }
        for t in tallies
    ]
    doc: dict[str, Any] = {**base, "passed": not incomplete, "metrics": summary, "logs": logs}
    if incomplete:
        t = incomplete[0]
        doc["code"] = SCORING_FAILED
        doc["message"] = (
            f"The {t.metric} metric of task {t.task} could not score {t.failed} trial items"
            + (f": {t.first_problem[:300]}" if t.first_problem else ".")
        )
    _write_report(out, doc)
    yield TaskOutput(SCORES, "data", "jsonl")
    yield TaskOutput(REPORT, "report", "json")


def _is_violation(failure: Mapping[str, Any]) -> bool:
    return (
        failure.get("code") == SANDBOX_VIOLATION
        and os.environ.get("MRL_SANDBOX_PROFILE") == "code_exec"
        and os.environ.get("MRL_USER_CODE_ALLOWED") == "1"
        and sys.platform.startswith("linux")
    )


def _score_one(  # noqa: PLR0913, PLR0917
    ctx: TaskContext,
    work: Path,
    i: int,
    m: Mapping[str, Any],
    answers: Sequence[Answer],
    tally: Tally,
    f: IO[str],
) -> dict[str, Any] | None:
    """Scores metric `m` into `f`; the report fields of a failure that stops the job."""
    mine = [a for a in answers if a.task == m["task"]]
    if m["kind"] == "builtin":
        scores = _builtin_scores(m, mine)
    elif m["kind"] == "pass_at_k":
        scores = _pass_scores(mine, int(m["k"]), trial=ctx.inputs["mode"] == "dry_run")
    else:
        scores = _service_scores(ctx, work, i, m, mine)
    try:
        for a, value, status, reason in scores:
            if value is None:
                tally.failed += 1
                tally.first_problem = tally.first_problem or reason or status
            else:
                tally.scored += 1
            row = {
                "task": a.task,
                "sample_id": a.sample_id,
                "metric": tally.metric,
                "value": value,
                "status": status,
            }
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    except RewardInfraError as exc:
        return {
            "code": "MRL-RWD-293",
            "message": "The scoring sandbox stopped answering.",
            "detail": str(exc)[:500],
            "metric": {"task": tally.task, "metric": tally.metric},
        }
    except MrlError as exc:
        refused = exc.code == USER_CODE_REFUSED
        return {
            "code": SCRIPT_NEEDS_JAIL if refused else exc.code,
            "message": (
                "Custom scoring scripts run only on Linux machines with bubblewrap."
                if refused
                else exc.message
            ),
            "metric": {"task": tally.task, "metric": tally.metric},
        }
    return None


def _log(work: Path, i: int) -> str:
    p = work / f"service-{i}.log"
    return p.read_text(encoding="utf-8")[-LOG_EXCERPT:] if p.is_file() else ""


EVAL_SCORE = BuiltinTask(
    name="eval_score",
    job_kind="REWARD_PREVIEW",
    artifact_kind="eval",
    validate=_validate,
    run=_run,
)
