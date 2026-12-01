"""The `benchmark_import` task (BENCHMARK_IMPORT jobs, `fetch` sandbox: network for the Hub,
no secrets beyond its grant, writes only to its output folder).

It turns a user-brought benchmark into an `eval.v1` dataset folder the evaluation engine
reads like any dataset version (`dataset.json` + `shards/`, see `mrl_runtime.data.adapter`).

Sources (`inputs.source.kind`):
- `file`: the staged uploads in `source/` (JSONL, JSON, CSV, TSV, Parquet, Arrow).
- `hf`: a Hugging Face dataset at a pinned commit (`repo`, `revision` = 40 hex, `config?`,
  `split?`, `token_env?`), downloaded with P27's `import_dataset` task.
- `lmeval_yaml`: an lm-evaluation-harness task file (`yaml`, plain text) plus the pinned
  `revision` of its `dataset_path`. Only plain templates are read (`{{column}}`,
  `{{a.b}}`, `{{list[index]}}`); `!function` and Python hooks are refused.
- `folder`: the staged uploads with a `benchmark.yaml` (`data`, `mapping`, `scoring`, `output`).

Mapping (`inputs.mapping`) to `eval.v1`: `input` (a column or a template), `reference?`,
`choices?` (a list column, a template list or a literal list), `id?`, `meta?` (columns kept).
A `reference` that is a whole number with `choices` picks that choice.

Modes: `preview` reads the first rows and writes `benchmark-report.json` with the columns,
10 raw rows, a suggested mapping and, when a mapping is given, the 10 mapped rows with each
row's problem. `import` maps every row (at most `max_rows`), checks each record against the
`eval.v1` schema (P15 validation), counts items that share a prompt with each staged
training set (`against_<n>/content_hashes.txt`, P27's leakage hashes) and writes the folder,
`content_hashes.txt`, the scoring script (`score.py`, syntax-checked, never run here) and
the report. Data problems never fail the job: the report says `passed: false` with a code.
"""

from __future__ import annotations

import json
import re
import shutil
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import yaml

from mrl_runtime.adapter.events import Progress
from mrl_runtime.adapter.types import Issue
from mrl_runtime.builtin.import_dataset import FILES_DIR, IMPORT_DATASET
from mrl_runtime.builtin.tasks import BuiltinTask, TaskContext, TaskEvent, TaskOutput
from mrl_runtime.data.adapter import ShardWriter, write_manifest
from mrl_runtime.data.readers import SUFFIXES, Limits, RawRecord, read_records
from mrl_runtime.data.validate import CheckOptions, content_hashes, validate_records
from mrl_runtime.errors import TASK_INPUT_INVALID, MrlError

REPORT = "benchmark-report.json"
REPORT_FORMAT = "mrl-benchmark-report/1"
SCRIPT = "score.py"
HASHES = "content_hashes.txt"
BENCHMARK_YAML = "benchmark.yaml"
SCHEMA = "eval.v1"
MODES = ("preview", "import")
KINDS = ("file", "hf", "lmeval_yaml", "folder")
PREVIEW_ROWS = 10
MAX_ROWS = 100_000
MAX_SCRIPT_BYTES = 256 << 10
MAX_YAML_BYTES = 64 << 10
MAX_CELL_CHARS = 500
MAX_PROBLEMS = 20
# Codes this part owns (guidance/fragments/errors/p32.yaml).
SOURCE_UNREADABLE = "MRL-DATA-321"
SPLIT = "test"

_SHA = re.compile(r"^[0-9a-f]{40}$")
_PLACEHOLDER = re.compile(r"\{\{\s*([^{}]*?)\s*\}\}")
_PATH = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*|\[[A-Za-z0-9_]+\])*$")
_STEP = re.compile(r"\.([A-Za-z_][A-Za-z0-9_]*)|\[([A-Za-z0-9_]+)\]")
_INPUT_GUESS = ("input", "question", "prompt", "query", "problem", "text", "instruction")
_REFERENCE_GUESS = ("reference", "answer", "target", "label", "output", "solution", "response")


class UnreadableError(Exception):
    """The source can't be read or mapped; the report carries `SOURCE_UNREADABLE`."""


def _bad(message: str, path: str) -> Issue:
    return Issue(TASK_INPUT_INVALID, message, path=path)


def _mapping_issues(raw: object, at: str) -> list[Issue]:
    if raw is None:
        return []
    if not isinstance(raw, Mapping):
        return [_bad("The mapping must be an object.", at)]
    m = cast(Mapping[str, Any], raw)
    issues: list[Issue] = []
    known = {"input", "reference", "choices", "id", "meta"}
    issues.extend(
        _bad(f"The mapping has no field {k!r}.", f"{at}/{k}") for k in m if k not in known
    )
    if not isinstance(m.get("input"), str) or not str(m.get("input")).strip():
        issues.append(_bad("Map `input` to a column or a template.", f"{at}/input"))
    for key in ("reference", "id"):
        if key in m and m[key] is not None and not isinstance(m[key], str):
            issues.append(_bad(f"`{key}` must be a column name or a template.", f"{at}/{key}"))
    choices = m.get("choices")
    if choices is not None and not isinstance(choices, str | list):
        issues.append(_bad("`choices` must be a column, a template or a list.", f"{at}/choices"))
    meta = m.get("meta")
    if meta is not None and not (
        isinstance(meta, list) and all(isinstance(x, str) for x in cast(list[object], meta))
    ):
        issues.append(_bad("`meta` must be a list of column names.", f"{at}/meta"))
    return issues


def _validate(inputs: Mapping[str, Any], staged: Mapping[str, Path]) -> list[Issue]:
    issues: list[Issue] = []
    if inputs.get("mode") not in MODES:
        issues.append(_bad("mode must be preview or import.", "/inputs/mode"))
    raw = inputs.get("source")
    source: Mapping[str, Any] = cast(Mapping[str, Any], raw) if isinstance(raw, Mapping) else {}
    kind: object = source.get("kind")
    if kind not in KINDS:
        issues.append(_bad(f"source.kind must be one of {', '.join(KINDS)}.", "/inputs/source"))
    if kind in ("file", "folder") and "source" not in staged:
        issues.append(_bad("No staged input is named 'source'.", "/inputs/source"))
    if kind in ("hf", "lmeval_yaml") and not _SHA.match(str(source.get("revision", ""))):
        issues.append(
            _bad("Pin the Hub dataset to a commit (40 hex characters).", "/inputs/source/revision")
        )
    if kind == "hf" and not isinstance(source.get("repo"), str):
        issues.append(_bad("Name the Hub dataset as owner/name.", "/inputs/source/repo"))
    if kind == "lmeval_yaml":
        text = source.get("yaml")
        if not isinstance(text, str) or not text.strip():
            issues.append(_bad("Give the lm-eval task file's text.", "/inputs/source/yaml"))
        elif len(text.encode("utf-8")) > MAX_YAML_BYTES:
            issues.append(_bad("The task file is larger than 64 KiB.", "/inputs/source/yaml"))
    issues.extend(_mapping_issues(inputs.get("mapping"), "/inputs/mapping"))
    max_rows = inputs.get("max_rows", MAX_ROWS)
    if not isinstance(max_rows, int) or not 1 <= max_rows <= MAX_ROWS:
        issues.append(_bad(f"max_rows must be 1 to {MAX_ROWS}.", "/inputs/max_rows"))
    return issues


# ---- templates ----


def _lookup(row: Mapping[str, Any], path: str) -> object:
    """`a`, `a.b`, `a[0]` or `a[col]` (a column's value as the index) in `row`."""
    if not _PATH.match(path):
        raise UnreadableError(f"{{{{{path}}}}} is not a plain column reference")
    head = re.match(r"[A-Za-z_][A-Za-z0-9_]*", path)
    if head is None or head.group(0) not in row:
        column = re.split(r"[.\[]", path, maxsplit=1)[0]
        raise UnreadableError(f"there is no column {column!r}")
    value: object = row[head.group(0)]
    for step in _STEP.finditer(path, head.end()):
        attr, index = step.group(1), step.group(2)
        if attr is not None:
            if not isinstance(value, Mapping) or attr not in value:
                raise UnreadableError(f"{path} has no field {attr!r}")
            value = cast(Mapping[str, Any], value)[attr]
            continue
        key: object = int(index) if index.isdigit() else row.get(index)
        if isinstance(value, Mapping):
            m = cast(Mapping[str, Any], value)
            if str(key) not in m:
                raise UnreadableError(f"{path} has no entry {key!r}")
            value = m[str(key)]
        elif isinstance(value, list) and isinstance(key, int) and not isinstance(key, bool):
            seq = cast(list[object], value)
            if not 0 <= key < len(seq):
                raise UnreadableError(f"{path}: index {key} is out of range")
            value = seq[key]
        else:
            raise UnreadableError(f"{path} can't be indexed with {key!r}")
    return value


def _text(value: object) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, bool) or value is None:
        return "" if value is None else str(value).lower()
    if isinstance(value, int | float):
        return str(value)
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def render(template: str, row: Mapping[str, Any]) -> object:
    """A column's value when `template` is a bare column name, else the text with each
    `{{path}}` replaced. Nothing else of Jinja is evaluated."""
    if "{{" not in template:
        if template not in row:
            raise UnreadableError(f"there is no column {template!r}")
        return row[template]
    whole = _PLACEHOLDER.fullmatch(template.strip())
    if whole is not None:
        return _lookup(row, whole.group(1))
    if "{%" in template or "{#" in template:
        raise UnreadableError("templates may only use {{column}} placeholders")
    return _PLACEHOLDER.sub(lambda m: _text(_lookup(row, m.group(1))), template)


# ---- mapping ----


def _choices(spec: object, row: Mapping[str, Any]) -> list[str] | None:
    if spec is None:
        return None
    value = render(spec, row) if isinstance(spec, str) else spec
    if isinstance(value, str):
        try:
            value = yaml.safe_load(value)
        except yaml.YAMLError:
            raise UnreadableError("choices is not a list") from None
    if not isinstance(value, list) or not value:
        raise UnreadableError("choices is not a non-empty list")
    return [_text(c) for c in cast(list[object], value)]


def map_row(mapping: Mapping[str, Any], row: Mapping[str, Any]) -> dict[str, Any]:  # noqa: PLR0912
    """The `eval.v1` record for one source row, or `UnreadableError`."""
    raw_input = render(str(mapping["input"]), row)
    if isinstance(raw_input, list):
        messages = cast(list[object], raw_input)
        if not all(isinstance(m, Mapping) for m in messages):
            raise UnreadableError("input is a list that is not chat messages")
        record: dict[str, Any] = {"input": raw_input}
    else:
        text = _text(raw_input)
        if not text.strip():
            raise UnreadableError("input is empty")
        record = {"input": text}
    meta: dict[str, Any] = {}
    choices = _choices(mapping.get("choices"), row)
    if choices is not None:
        meta["choices"] = choices
    ref_spec = mapping.get("reference")
    if isinstance(ref_spec, str) and ref_spec:
        ref = render(ref_spec, row)
        if choices is not None and isinstance(ref, int) and not isinstance(ref, bool):
            if not 0 <= ref < len(choices):
                raise UnreadableError(f"reference {ref} is not one of the {len(choices)} choices")
            ref = choices[ref]
        elif choices is not None and isinstance(ref, str) and ref.isdigit() and ref not in choices:
            index = int(ref)
            if index < len(choices):
                ref = choices[index]
        record["reference"] = _text(ref)
    id_spec = mapping.get("id")
    if isinstance(id_spec, str) and id_spec:
        ident = _text(render(id_spec, row)).strip()
        if not ident or len(ident) > 200:
            raise UnreadableError("the item id is empty or longer than 200 characters")
        meta["id"] = ident
    for col in cast(Sequence[str], mapping.get("meta") or ()):
        if col in ("id", "choices"):
            raise UnreadableError(f"meta column {col!r} would replace a field the mapping sets")
        if col not in row:
            raise UnreadableError(f"there is no column {col!r}")
        meta[col] = row[col]
    if meta:
        record["meta"] = meta
    return record


def suggest(columns: Sequence[str]) -> dict[str, Any]:
    """A first guess at the mapping from common column names."""
    lower = {c.lower(): c for c in columns}
    out: dict[str, Any] = {}
    for key, names in (("input", _INPUT_GUESS), ("reference", _REFERENCE_GUESS)):
        found = next((lower[n] for n in names if n in lower), None)
        if found is not None:
            out[key] = found
    for name in ("choices", "options"):
        if name in lower:
            out["choices"] = lower[name]
            break
    if "id" in lower:
        out["id"] = lower["id"]
    return out


# ---- sources ----


def _files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in SUFFIXES)


def _yaml_doc(path: Path) -> Mapping[str, Any]:
    try:
        doc: object = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise UnreadableError(f"{path.name} can't be read: {exc}") from None
    if not isinstance(doc, Mapping):
        raise UnreadableError(f"{path.name} is not a mapping")
    return cast(Mapping[str, Any], doc)


def _hub(  # noqa: PLR0913, PLR0917
    ctx: TaskContext, tmp: Path, repo: str, revision: str, config: object, split: object
) -> list[Path]:
    inputs: dict[str, Any] = {"source": "hub", "repo": repo, "revision": revision}
    if isinstance(config, str) and config:
        inputs["config"] = config
    if isinstance(split, str) and split:
        inputs["split"] = split
    src = cast(Mapping[str, Any], ctx.inputs.get("source") or {})
    if isinstance(src.get("token_env"), str):
        inputs["token_env"] = src["token_env"]
    issues = IMPORT_DATASET.validate(inputs, {})
    if issues:
        raise UnreadableError(issues[0].message)
    out = tmp / "hub"
    for _ in IMPORT_DATASET.run(TaskContext(inputs, {}, out, ctx.cancelled)):
        pass
    return _files(out / FILES_DIR)


class Resolved:
    """Where the rows come from, and what the source itself says about mapping and scoring."""

    def __init__(self) -> None:
        self.files: list[Path] = []
        self.mapping: dict[str, Any] | None = None
        self.scoring: dict[str, Any] | None = None
        self.output: str | None = None
        self.script: Path | None = None
        self.source: dict[str, Any] = {}


_LMEVAL_REFUSED = ("!function", "process_docs", "process_results", "include", "group")


def _lmeval(ctx: TaskContext, tmp: Path, src: Mapping[str, Any], out: Resolved) -> None:
    text = str(src.get("yaml", ""))
    if "!function" in text:
        raise UnreadableError("lm-eval tasks with Python functions (!function) can't be imported")
    try:
        doc: object = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise UnreadableError(f"the task file can't be read: {exc}") from None
    if not isinstance(doc, Mapping):
        raise UnreadableError("the task file is not a mapping")
    d = cast(Mapping[str, Any], doc)
    for key in _LMEVAL_REFUSED:
        if key in d:
            raise UnreadableError(f"lm-eval tasks with `{key}` can't be imported; use plain fields")
    path = d.get("dataset_path")
    if not isinstance(path, str) or "/" not in path:
        raise UnreadableError("the task file needs a Hub `dataset_path` (owner/name)")
    split = next(
        (d[k] for k in ("test_split", "validation_split") if isinstance(d.get(k), str)), None
    )
    hub_split = split if split in ("train", "validation", "test") else None
    out.files = _hub(ctx, tmp, path, str(src["revision"]), d.get("dataset_name"), hub_split)
    output = d.get("output_type", "generate_until")
    if output not in ("multiple_choice", "generate_until"):
        raise UnreadableError(f"output_type {output!r} can't be imported")
    out.output = "multiple_choice" if output == "multiple_choice" else "generate"
    mapping: dict[str, Any] = {"input": str(d.get("doc_to_text", "{{input}}"))}
    target = d.get("doc_to_target")
    if isinstance(target, int):
        mapping["reference"] = "{{__target__}}"
        mapping["__target_index__"] = target
    elif isinstance(target, str):
        mapping["reference"] = target
    choice = d.get("doc_to_choice")
    if choice is not None:
        mapping["choices"] = choice if isinstance(choice, str | list) else None
    out.mapping = mapping
    metrics = d.get("metric_list")
    names: list[str] = []
    for m in cast(list[object], metrics) if isinstance(metrics, list) else []:
        name = cast(Mapping[str, Any], m).get("metric") if isinstance(m, Mapping) else None
        if isinstance(name, str):
            names.append(name)
    default = ["acc"] if out.output == "multiple_choice" else ["exact_match"]
    known = {"acc", "acc_norm"} if out.output == "multiple_choice" else {"exact_match"}
    out.scoring = {
        "metrics": [{"name": n} for n in (names or default) if n in known] or [{"name": default[0]}]
    }
    out.source = {"kind": "lmeval_yaml", "repo": path, "revision": src["revision"]}


def _folder(staged: Path, out: Resolved) -> None:  # noqa: PLR0912
    yml = staged / BENCHMARK_YAML
    if not yml.is_file():
        raise UnreadableError(f"the folder has no {BENCHMARK_YAML}")
    doc = _yaml_doc(yml)
    data = doc.get("data")
    if data is None:
        out.files = _files(staged)
    else:
        names = cast(list[object], data) if isinstance(data, list) else [data]
        out.files = []
        for n in names:
            p = staged / str(n)
            if not isinstance(n, str) or not p.is_file() or p.resolve().parent != staged.resolve():
                raise UnreadableError(
                    f"{BENCHMARK_YAML} names a data file the folder doesn't have: {n}"
                )
            out.files.append(p)
    for key in ("mapping", "scoring"):
        value = doc.get(key)
        if value is not None and not isinstance(value, Mapping):
            raise UnreadableError(f"{BENCHMARK_YAML}: `{key}` must be a mapping")
    if isinstance(doc.get("mapping"), Mapping):
        out.mapping = dict(cast(Mapping[str, Any], doc["mapping"]))
    if isinstance(doc.get("scoring"), Mapping):
        scoring = dict(cast(Mapping[str, Any], doc["scoring"]))
        script = scoring.get("script")
        if isinstance(script, str):
            p = staged / script
            if not p.is_file() or p.resolve().parent != staged.resolve():
                raise UnreadableError(f"{BENCHMARK_YAML} names a script the folder doesn't have")
            out.script = p
        out.scoring = scoring
    output = doc.get("output")
    if output is not None:
        if output not in ("generate", "multiple_choice"):
            raise UnreadableError(f"{BENCHMARK_YAML}: output must be generate or multiple_choice")
        out.output = str(output)
    out.source = {"kind": "folder"}


def resolve(ctx: TaskContext, tmp: Path) -> Resolved:
    """The data files, plus mapping and scoring from the source itself (folder, lm-eval)."""
    src = cast(Mapping[str, Any], ctx.inputs["source"])
    out = Resolved()
    kind = src["kind"]
    if kind == "file":
        out.files = _files(ctx.staged_paths["source"])
        out.source = {"kind": "file"}
    elif kind == "folder":
        _folder(ctx.staged_paths["source"], out)
    elif kind == "hf":
        out.files = _hub(
            ctx, tmp, str(src["repo"]), str(src["revision"]), src.get("config"), src.get("split")
        )
        out.source = {"kind": "hf", "repo": src["repo"], "revision": src["revision"]}
    else:
        _lmeval(ctx, tmp, src, out)
    if not out.files:
        raise UnreadableError("the benchmark has no data file the app can read")
    script = ctx.staged_paths.get("script")
    if script is not None and out.script is None:
        found = list(script.rglob("*.py")) if script.is_dir() else [script]
        if len(found) != 1:
            raise UnreadableError("give exactly one scoring script (.py)")
        out.script = found[0]
    return out


def rows(files: Sequence[Path], limit: int) -> Iterator[tuple[int, Mapping[str, Any]]]:
    """The source rows in file order, numbered from 1, at most `limit`."""
    n = 0
    for path in files:
        for rec in read_records(path, limits=Limits(max_records=limit - n)):
            value: object = rec.value
            if rec.defect is not None or not isinstance(value, Mapping):
                raise UnreadableError(
                    f"{path.name} row {rec.number}: {rec.defect or 'not an object'}"
                )
            n += 1
            yield n, cast(Mapping[str, Any], value)
            if n >= limit:
                return


def _cell(value: object) -> object:
    if isinstance(value, str):
        return value if len(value) <= MAX_CELL_CHARS else value[:MAX_CELL_CHARS] + "…"
    if isinstance(value, int | float | bool) or value is None:
        return value
    return _cell(json.dumps(value, ensure_ascii=False, sort_keys=True))


def _with_target(mapping: Mapping[str, Any], row: Mapping[str, Any]) -> Mapping[str, Any]:
    """lm-eval's `doc_to_target: <int>` is a fixed choice index for every row."""
    index = mapping.get("__target_index__")
    return {**row, "__target__": index} if isinstance(index, int) else row


def _clean(mapping: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in mapping.items() if not k.startswith("__") and v is not None}


def check_script(path: Path) -> None:
    """The scoring script is UTF-8 Python that compiles (it is never run here)."""
    data = path.read_bytes()
    if len(data) > MAX_SCRIPT_BYTES:
        raise UnreadableError("the scoring script is larger than 256 KiB")
    try:
        source = data.decode("utf-8")
        compile(source, SCRIPT, "exec", dont_inherit=True)
    except (UnicodeDecodeError, SyntaxError, ValueError) as exc:
        raise UnreadableError(f"the scoring script can't be read as Python: {exc}") from None
    if not re.search(r"^def score\(", source, re.MULTILINE):
        raise UnreadableError(
            "the scoring script needs a top-level `def score(prediction, reference, item)`"
        )


def _report(out: Path, doc: dict[str, Any]) -> None:
    doc = {"format": REPORT_FORMAT, **doc}
    (out / REPORT).write_text(json.dumps(doc, ensure_ascii=False, sort_keys=True), encoding="utf-8")


def _against(staged: Mapping[str, Path]) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for name, path in staged.items():
        if not name.startswith("against_"):
            continue
        f = path / HASHES if path.is_dir() else path
        try:
            lines = f.read_text(encoding="utf-8").splitlines()
            out[name] = {line.strip() for line in lines if line.strip()}
        except OSError as exc:
            raise MrlError(
                TASK_INPUT_INVALID, "A training set's hashes can't be read.", detail=str(exc)
            ) from exc
    return out


def _preview(ctx: TaskContext, res: Resolved, mapping: Mapping[str, Any] | None) -> dict[str, Any]:
    sample = [row for _, row in rows(res.files, PREVIEW_ROWS)]
    columns: list[str] = []
    for row in sample:
        columns.extend(c for c in row if c not in columns)
    mapped: list[dict[str, Any]] = []
    if mapping is not None:
        for i, row in enumerate(sample):
            try:
                mapped.append(
                    {"row": i + 1, "record": map_row(mapping, _with_target(mapping, row))}
                )
            except UnreadableError as exc:
                mapped.append({"row": i + 1, "problem": str(exc)})
    return {
        "mode": "preview",
        "passed": True,
        "columns": columns,
        "rows": [{c: _cell(row.get(c)) for c in columns} for row in sample],
        "suggested": suggest(columns),
        "mapped": mapped,
        "resolved": {
            "mapping": _clean(mapping) if mapping is not None else None,
            "scoring": res.scoring,
            "output": res.output,
        },
        "source": res.source,
    }


def _import(  # noqa: PLR0912
    ctx: TaskContext, res: Resolved, mapping: Mapping[str, Any], out: Path
) -> Iterator[TaskEvent]:
    limit = int(ctx.inputs.get("max_rows", MAX_ROWS))
    writer = ShardWriter(out)
    mapped: list[RawRecord] = []
    problems: list[dict[str, Any]] = []
    ids: set[str] = set()
    failed = 0
    hashes: set[str] = set()
    for number, row in rows(res.files, limit):
        if ctx.cancelled():
            raise MrlError(SOURCE_UNREADABLE, "The import was cancelled.")
        try:
            record = map_row(mapping, _with_target(mapping, row))
            ident = cast(Mapping[str, Any], record.get("meta") or {}).get("id")
            if isinstance(ident, str):
                if ident in ids:
                    raise UnreadableError(f"item id {ident!r} is used twice")
                ids.add(ident)
        except UnreadableError as exc:
            failed += 1
            if len(problems) < MAX_PROBLEMS:
                problems.append({"row": number, "problem": str(exc)})
            continue
        size = len(json.dumps(record, ensure_ascii=False).encode("utf-8"))
        mapped.append(RawRecord(number, record, None, size))
        hashes |= content_hashes(SCHEMA, record)
        if number % 1000 == 0:
            yield Progress(step=number, total_steps=limit, phase="map")
    against = _against(ctx.staged_paths)
    report = validate_records(mapped, SCHEMA, CheckOptions(against=against), source="benchmark")
    for ex in report.examples:
        if len(problems) < MAX_PROBLEMS:
            problems.append({"row": ex.record, "problem": f"{ex.path or '/'}: {ex.message}"})
    total = len(mapped) + failed
    contamination = {
        name: {
            "dataset_version_id": cast(Mapping[str, Any], ctx.inputs.get("against") or {}).get(
                name
            ),
            "overlapping": leak.records,
            "ratio": leak.records / max(1, len(mapped)),
        }
        for name, leak in report.leakage.items()
    }
    base: dict[str, Any] = {
        "mode": "import",
        "rows": total,
        "valid": report.valid if not failed else 0,
        "problems": problems,
        "contamination": contamination,
        "resolved": {"mapping": _clean(mapping), "scoring": res.scoring, "output": res.output},
        "source": res.source,
    }
    if failed or report.invalid or not mapped:
        why = (
            f"{failed + report.invalid} of {total} rows can't be used as benchmark items"
            if total
            else "the benchmark has no rows"
        )
        _report(out, {**base, "passed": False, "code": SOURCE_UNREADABLE, "message": why})
        yield TaskOutput(REPORT, "report", "json")
        return
    for raw in mapped:
        writer.add(raw.value, SPLIT)
    write_manifest(out, SCHEMA, writer.close())
    (out / HASHES).write_text("".join(f"{h}\n" for h in sorted(hashes)), encoding="utf-8")
    if res.script is not None:
        check_script(res.script)
        shutil.copyfile(res.script, out / SCRIPT)
        yield TaskOutput(SCRIPT, "script", "python")
    preview = [{"row": r.number, "record": r.value} for r in mapped[:PREVIEW_ROWS]]
    _report(out, {**base, "passed": True, "preview": preview})
    for shard in sorted((out / "shards").iterdir()):
        yield TaskOutput(f"shards/{shard.name}", "shard", "parquet")
    yield TaskOutput(HASHES, "hashes", "text")
    yield TaskOutput("dataset.json", "manifest", "json")
    yield TaskOutput(REPORT, "report", "json")


def _run(ctx: TaskContext) -> Iterator[TaskEvent]:
    out = ctx.output_dir
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="bm-"))
    try:
        try:
            res = resolve(ctx, tmp)
            given = ctx.inputs.get("mapping")
            mapping = cast(Mapping[str, Any], given) if isinstance(given, Mapping) else res.mapping
            if ctx.inputs["mode"] == "preview":
                _report(out, _preview(ctx, res, mapping))
                yield TaskOutput(REPORT, "report", "json")
                return
            if mapping is None:
                raise UnreadableError("map the benchmark's columns first (at least `input`)")
            if res.mapping is not None and given is not None:
                mapping = {**res.mapping, **cast(Mapping[str, Any], given)}
            if res.script is not None:
                check_script(res.script)
            yield from _import(ctx, res, mapping, out)
        except UnreadableError as exc:
            for p in out.iterdir():
                if p.is_file():
                    p.unlink()
                else:
                    shutil.rmtree(p)
            _report(
                out,
                {
                    "mode": str(ctx.inputs["mode"]),
                    "passed": False,
                    "code": SOURCE_UNREADABLE,
                    "message": str(exc),
                },
            )
            yield TaskOutput(REPORT, "report", "json")
        except MrlError as exc:
            if exc.code != "MRL-DATA-272":
                raise
            _report(
                out,
                {
                    "mode": str(ctx.inputs["mode"]),
                    "passed": False,
                    "code": exc.code,
                    "message": f"{exc.message} {exc.detail or ''}".strip(),
                },
            )
            yield TaskOutput(REPORT, "report", "json")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


BENCHMARK_IMPORT = BuiltinTask(
    name="benchmark_import",
    job_kind="IMPORT",
    artifact_kind="eval",
    validate=_validate,
    run=_run,
)
