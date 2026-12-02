"""The `lmeval` engine: the `eval` method of EVAL runs (P32).

Job spec `engine` block (written by the server's eval-suites resolver):
`{suite, evaluation_id, subject}`. `suite` is an eval-suite/v1 spec whose tasks name their
staged dataset folder (`input`, like `dataset_0`); `subject` is the staged folder to score:
`model` (a model version) or `subject` (a checkpoint: full weights, or a LoRA adapter on
`model`).

Each task reads its eval.v1 items (test split first) up to its limit:
- `custom` tasks generate an answer per item (greedy unless the suite's temperature is above
  0) and score it with the built-in metrics; `loss` and `perplexity` score the reference
  itself, teacher forced.
- `lmeval` tasks run lm-evaluation-harness over the same items: `multiple_choice` picks one of
  `meta.choices` by likelihood (`acc`, `acc_norm`), `generate_until` compares the answer
  (`exact_match`). Task configs are generated here from those two templates; no task file
  from elsewhere (which could hold code) is ever loaded, and nothing is downloaded.

Progress is committed as a checkpoint every `limits.checkpoint_every` items; a restarted
attempt continues from the last one. The final checkpoint holds `samples.jsonl` and
`results.json` (mrl_runtime.evals.results).
"""

# pyright: reportMissingImports=false
# (the root type check runs without this adapter's environment)

import hashlib
import importlib
import json
import math
import os
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from mrl_runtime._generated.mrl.common.v1 import common_pb2 as common
from mrl_runtime.adapter import (
    BaseEngine,
    CheckpointReady,
    EngineEvent,
    EnvInfo,
    ExportContext,
    ExportResult,
    FailureInfo,
    HardwareProfile,
    Issue,
    JobContext,
    Log,
    Metrics,
    PreparedJob,
    ProbeReport,
    Progress,
    ResolvedConfig,
    ResourceEstimate,
    ValidationReport,
    ValidationRequest,
)
from mrl_runtime.data.adapter import DatasetAdapter
from mrl_runtime.errors import FIELD_INVALID, FIELD_MISSING, METHOD_UNSUPPORTED, MrlError
from mrl_runtime.evals import metrics as builtin
from mrl_runtime.evals.items import Item, items
from mrl_runtime.evals.results import Scored, resume, write

UPSTREAM = ("lm_eval", "transformers", "torch")
DATA_MISSING = "MRL-DATA-002"


def _bad(message: str, hint: str = "", code: str = FIELD_INVALID) -> MrlError:
    return MrlError(code, message, hint=hint)


@dataclass(frozen=True)
class TaskPlan:
    id: str
    provider: str
    output: str | None
    input: str
    metrics: tuple[tuple[str, Mapping[str, Any]], ...]
    limit: int
    # Write answers even when no built-in metric needs them: a scoring script or a reward
    # version scores them afterwards, in its own sandbox (the server's EVAL_SCORE step).
    generate: bool = False
    num_predictions: int = 1


@dataclass(frozen=True)
class Plan:
    evaluation_id: str
    subject: str
    tasks: tuple[TaskPlan, ...]
    max_new_tokens: int
    temperature: float
    seed: int
    use_chat_template: bool
    batch_size: int
    checkpoint_every: int


def _plan(cfg: ResolvedConfig) -> Plan:
    engine = cfg.engine
    suite = engine.get("suite")
    if not isinstance(suite, Mapping):
        raise _bad(
            "The evaluation has no suite.", "Start it from the Evaluation Lab.", FIELD_MISSING
        )
    s = cast(Mapping[str, Any], suite)
    gen = cast(Mapping[str, Any], s.get("generation") or {})
    limits = cast(Mapping[str, Any], s.get("limits") or {})
    tasks: list[TaskPlan] = []
    for raw in cast(Sequence[object], s.get("tasks") or []):
        t = cast(Mapping[str, Any], raw) if isinstance(raw, Mapping) else {}
        mets = tuple(
            (str(m.get("name")), cast(Mapping[str, Any], m.get("params") or {}))
            for m in (
                cast(Mapping[str, Any], x) for x in cast(Sequence[object], t.get("metrics") or [])
            )
        )
        tasks.append(
            TaskPlan(
                id=str(t.get("id", "")),
                provider=str(t.get("provider", "")),
                output=None if t.get("output") is None else str(t.get("output")),
                input=str(t.get("input", "")),
                metrics=mets,
                limit=int(t.get("max_samples") or limits.get("max_samples") or 500),
                generate=bool(t.get("generate", False)),
                num_predictions=int(t.get("num_predictions", 1)),
            )
        )
    if not tasks:
        raise _bad("The evaluation suite has no tasks.", "Add a task to the suite.")
    subject = str(engine.get("subject", "model"))
    if subject not in ("model", "subject"):
        raise _bad("The evaluation names an unknown subject folder.")
    return Plan(
        evaluation_id=str(engine.get("evaluation_id", "")),
        subject=subject,
        tasks=tuple(tasks),
        max_new_tokens=int(gen.get("max_new_tokens", 64)),
        temperature=float(gen.get("temperature", 0.0)),
        seed=int(gen.get("seed", 0)),
        use_chat_template=bool(gen.get("use_chat_template", True)),
        batch_size=max(1, int(limits.get("batch_size", 8))),
        checkpoint_every=max(1, int(limits.get("checkpoint_every", 200))),
    )


def _device(hw_gpus: Sequence[int]) -> str:
    torch = importlib.import_module("torch")
    if hw_gpus and torch.cuda.is_available():
        return "cuda"
    if hw_gpus and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class LmEvalEngine(BaseEngine):
    """See the module docs."""

    def __init__(self) -> None:
        super().__init__()
        self._plan: Plan | None = None
        self._model: Any = None
        self._tokenizer: Any = None
        self._device = "cpu"
        self._items: dict[str, list[Item]] = {}
        self._done: list[Scored] = []
        self._versions: dict[str, str] = {}

    # ---- side-effect free ----

    def probe(self, env: EnvInfo) -> ProbeReport:
        versions: dict[str, str] = {"mrl-runtime": env.mrl_runtime_version}
        for name in UPSTREAM:
            try:
                mod = importlib.import_module(name)
            except ImportError as exc:
                message = f"The evaluation environment is missing {name} ({exc})."
                return ProbeReport(False, versions, issues=(Issue("MRL-ENV-001", message),))
            versions[name] = str(getattr(mod, "__version__", "")) or _dist_version(name)
        torch = importlib.import_module("torch")
        return ProbeReport(True, versions, features={"cuda": bool(torch.cuda.is_available())})

    def validate(self, req: ValidationRequest) -> ValidationReport:
        try:
            plan = _plan(req.config)
        except MrlError as exc:
            return ValidationReport(
                (Issue(exc.code, exc.message, path="/config/engine", hint=exc.hint),)
            )
        issues: list[Issue] = []
        if req.staged_paths:
            if plan.subject not in req.staged_paths:
                issues.append(
                    Issue(FIELD_MISSING, f"The {plan.subject} to evaluate was not staged.")
                )
            for t in plan.tasks:
                if t.input not in req.staged_paths:
                    issues.append(Issue(DATA_MISSING, f"The data of task {t.id} was not staged."))
        return ValidationReport(tuple(issues))

    def estimate(self, cfg: ResolvedConfig, hw: HardwareProfile) -> ResourceEstimate:
        try:
            plan = _plan(cfg)
        except MrlError:
            return ResourceEstimate(assumptions=("the suite can't be read",))
        return ResourceEstimate(
            total_steps=sum(t.limit for t in plan.tasks),
            assumptions=("one step per scored item, at most each task's limit",),
        )

    # ---- in the sandbox ----

    def prepare(self, ctx: JobContext) -> PreparedJob:
        plan = _plan(ctx.config)
        self._plan = plan
        for t in plan.tasks:
            folder = ctx.staged_paths.get(t.input)
            if folder is None:
                raise _bad(f"The data of task {t.id} was not staged.", code=DATA_MISSING)
            self._items[t.id] = list(items(DatasetAdapter(folder), t.limit))
            if not self._items[t.id]:
                raise _bad(
                    f"Task {t.id} has no items.",
                    "Use a dataset with at least one item.",
                    DATA_MISSING,
                )
            if t.provider == "lmeval" and t.output == "multiple_choice":
                for it in self._items[t.id]:
                    if len(it.choices) < 2 or it.reference not in it.choices:
                        raise _bad(
                            f"Item {it.sample_id} of task {t.id} needs meta.choices with its "
                            "reference among them.",
                            "Give every item at least two choices in meta.choices, one equal to "
                            "its reference.",
                            DATA_MISSING,
                        )
        self._done = resume(ctx.resume_from, plan.evaluation_id)
        self._device = _device(ctx.allocation.gpu_indices)
        self._load(ctx, plan)
        total = sum(len(v) for v in self._items.values())
        return PreparedJob(
            effective_config={
                "suite_tasks": [t.id for t in plan.tasks],
                "device": self._device,
                "resumed_items": len(self._done),
            },
            total_steps=total,
        )

    def _load(self, ctx: JobContext, plan: Plan) -> None:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        transformers = importlib.import_module("transformers")
        torch = importlib.import_module("torch")
        base = ctx.staged_paths.get("model")
        subject = ctx.staged_paths.get(plan.subject)
        if subject is None:
            raise _bad(f"The {plan.subject} to evaluate was not staged.", code=FIELD_MISSING)
        dtype = (
            torch.bfloat16
            if self._device == "cuda" and torch.cuda.is_bf16_supported()
            else torch.float32
        )
        if plan.subject == "model":
            subject = ctx.staged_paths.get("model_adapter", subject)
        adapter = (subject / "adapter_config.json").is_file()
        weights = base if adapter else subject
        if weights is None:
            raise _bad(
                "A LoRA checkpoint is evaluated on its base model, which was not staged.",
                code=FIELD_MISSING,
            )
        load = {"trust_remote_code": False, "local_files_only": True, "dtype": dtype}
        model = transformers.AutoModelForCausalLM.from_pretrained(str(weights), **load)
        if adapter:
            peft = importlib.import_module("peft")
            model = peft.PeftModel.from_pretrained(model, str(subject), is_trainable=False)
        tok_dir = subject if (subject / "tokenizer_config.json").is_file() else (base or subject)
        tok = transformers.AutoTokenizer.from_pretrained(
            str(tok_dir), trust_remote_code=False, local_files_only=True
        )
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        self._model = model.to(self._device).eval()
        self._tokenizer = tok
        self._versions = {n: _dist_version(n) for n in ("lm-eval", "transformers", "torch")}

    def run(self, ctx: JobContext) -> Iterator[EngineEvent]:
        plan = self._plan
        if plan is None or self._model is None:
            raise _bad("run() was called before prepare().")
        torch = importlib.import_module("torch")
        torch.manual_seed(plan.seed)
        done = {(s.task, s.sample_id) for s in self._done}
        total = sum(len(v) for v in self._items.values())
        since = 0
        for task in plan.tasks:
            todo = [it for it in self._items[task.id] if (task.id, it.sample_id) not in done]
            for start in range(0, len(todo), plan.batch_size):
                if self.cancel_requested.is_set():
                    return
                batch = todo[start : start + plan.batch_size]
                if plan.temperature > 0 and task.provider == "custom":
                    key = f"{plan.seed}\n{task.id}\n{batch[0].position}".encode()
                    torch.manual_seed(int.from_bytes(hashlib.sha256(key).digest()[:8], "big"))
                self._done.extend(self._score(task, batch, plan))
                since += len(batch)
                yield Progress(step=len(self._done), total_steps=total, phase="eval")
                if (
                    self.pause_requested.is_set()
                    or self.checkpoint_requested.is_set()
                    or since >= plan.checkpoint_every
                ):
                    self.checkpoint_requested.clear()
                    since = 0
                    yield self._checkpoint(ctx, plan, final=False)
                    if self.pause_requested.is_set():
                        return
        final = self._checkpoint(ctx, plan, final=True)
        yield Metrics(step=len(self._done), values=dict(final.metrics), split="eval")
        yield Log(f"Scored {len(self._done)} items in {len(plan.tasks)} tasks.")
        yield final

    def _checkpoint(self, ctx: JobContext, plan: Plan, *, final: bool) -> CheckpointReady:
        folder = Path(tempfile.mkdtemp(prefix="eval-", dir=ctx.work_dir))
        means = write(folder, plan.evaluation_id, self._done, final=final, versions=self._versions)
        values = {
            f"eval/{t}/{m}": v for t, ms in means.items() for m, v in ms.items() if math.isfinite(v)
        }
        values["items_scored"] = float(len(self._done))
        return CheckpointReady(
            step=max(1, len(self._done)),
            path=folder,
            kind="weights_only",
            is_final=final,
            metrics=values,
        )

    # ---- scoring ----

    def _prompt(self, it: Item, plan: Plan) -> str:
        tok = self._tokenizer
        template = getattr(tok, "chat_template", None)
        if it.messages and template:
            msgs = [dict(m) for m in it.messages]
            return str(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        if plan.use_chat_template and template:
            msgs = [{"role": "user", "content": it.text}]
            return str(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        return it.text

    def _score(self, task: TaskPlan, batch: list[Item], plan: Plan) -> list[Scored]:
        if task.provider == "lmeval":
            return self._lm_eval(task, batch, plan)
        prompts = [self._prompt(it, plan) for it in batch]
        names = [n for n, _ in task.metrics]
        needs_answer = task.generate or any(n in builtin.METRICS for n in names)
        answers = self._generate(prompts, plan) if needs_answer else [""] * len(batch)
        extra = [self._generate(prompts, plan) for _ in range(task.num_predictions - 1)]
        losses = (
            self._losses(prompts, [it.reference or "" for it in batch])
            if any(n in builtin.MODEL_METRICS for n in names)
            else [0.0] * len(batch)
        )
        out: list[Scored] = []
        for index, (it, answer, loss) in enumerate(zip(batch, answers, losses, strict=True)):
            reference = it.reference
            if reference is None and names:
                raise _bad(
                    f"Item {it.sample_id} of task {task.id} has no reference to score against.",
                    "Give every item a reference.",
                    DATA_MISSING,
                )
            scores: dict[str, float] = {}
            for name, params in task.metrics:
                if name == "loss":
                    scores[name] = loss
                elif name == "perplexity":
                    scores[name] = math.exp(min(loss, 50.0))
                else:
                    scores[name] = builtin.score(name, answer, reference or "", params)
            out.append(
                Scored(
                    task.id,
                    it.sample_id,
                    it.position,
                    it.text,
                    it.reference,
                    answer if needs_answer else (it.reference or ""),
                    scores,
                    it.meta,
                    (answer, *(predictions[index] for predictions in extra)),
                )
            )
        return out

    def _generate(self, prompts: list[str], plan: Plan) -> list[str]:
        torch = importlib.import_module("torch")
        tok = self._tokenizer
        tok.padding_side = "left"
        enc = tok(
            prompts,
            return_tensors="pt",
            padding=True,
            add_special_tokens=not getattr(tok, "chat_template", None),
        )
        enc = {k: v.to(self._device) for k, v in enc.items()}
        kwargs: dict[str, Any] = {
            "max_new_tokens": plan.max_new_tokens,
            "pad_token_id": tok.pad_token_id,
        }
        if plan.temperature > 0:
            kwargs.update(do_sample=True, temperature=plan.temperature)
        else:
            kwargs.update(do_sample=False)
        with torch.no_grad():
            out = self._model.generate(**enc, **kwargs)
        new = out[:, enc["input_ids"].shape[1] :]
        return [str(t).strip() for t in tok.batch_decode(new, skip_special_tokens=True)]

    def _losses(self, prompts: list[str], references: list[str]) -> list[float]:
        """Mean token loss of each reference after its prompt (teacher forced)."""
        torch = importlib.import_module("torch")
        tok = self._tokenizer
        special = not getattr(tok, "chat_template", None)
        seqs: list[list[int]] = []
        starts: list[int] = []
        for p, r in zip(prompts, references, strict=True):
            pid = list(tok(p, add_special_tokens=special)["input_ids"])
            rid = list(tok(r, add_special_tokens=False)["input_ids"])
            if tok.eos_token_id is not None:
                rid.append(int(tok.eos_token_id))
            seqs.append(pid + rid)
            starts.append(len(pid))
        width = max(len(s) for s in seqs)
        pad = int(tok.pad_token_id or 0)
        ids = torch.full((len(seqs), width), pad, dtype=torch.long)
        mask = torch.zeros((len(seqs), width), dtype=torch.long)
        labels = torch.full((len(seqs), width), -100, dtype=torch.long)
        for i, (s, start) in enumerate(zip(seqs, starts, strict=True)):
            ids[i, : len(s)] = torch.tensor(s)
            mask[i, : len(s)] = 1
            labels[i, start : len(s)] = torch.tensor(s[start:])
        with torch.no_grad():
            logits = self._model(
                input_ids=ids.to(self._device), attention_mask=mask.to(self._device)
            ).logits.float()
        shift = logits[:, :-1, :].cpu()
        target = labels[:, 1:]
        loss = torch.nn.functional.cross_entropy(
            shift.reshape(-1, shift.shape[-1]),
            target.reshape(-1),
            ignore_index=-100,
            reduction="none",
        ).reshape(target.shape)
        valid = (target != -100).float()
        per = (loss * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        return [float(v) for v in per.tolist()]

    def _lm_eval(self, task: TaskPlan, batch: list[Item], plan: Plan) -> list[Scored]:
        evaluator = importlib.import_module("lm_eval.evaluator")
        hflm = importlib.import_module("lm_eval.models.huggingface")
        tasks_mod = importlib.import_module("lm_eval.tasks")
        names = [n for n, _ in task.metrics]
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "items.jsonl"
            with data.open("w", encoding="utf-8") as f:
                for it in batch:
                    row: dict[str, Any] = {
                        "input": self._prompt(it, plan),
                        "sample_id": it.sample_id,
                    }
                    if task.output == "multiple_choice":
                        row["choices"] = list(it.choices)
                        row["target"] = it.choices.index(it.reference or "")
                    else:
                        row["reference"] = it.reference or ""
                    f.write(json.dumps(row) + "\n")
            config: dict[str, Any] = {
                "task": f"mrl_{task.id}".replace("-", "_").replace(".", "_"),
                "dataset_path": "json",
                "dataset_kwargs": {"data_files": {"test": str(data)}},
                "test_split": "test",
                "doc_to_text": "input",
                "num_fewshot": 0,
            }
            if task.output == "multiple_choice":
                config.update(
                    output_type="multiple_choice",
                    doc_to_choice="choices",
                    doc_to_target="target",
                    target_delimiter=" ",
                    metric_list=[
                        {"metric": n, "aggregation": "mean", "higher_is_better": True}
                        for n in names
                    ],
                )
            else:
                config.update(
                    output_type="generate_until",
                    doc_to_target="reference",
                    target_delimiter="",
                    generation_kwargs={
                        "until": [],
                        "do_sample": False,
                        "max_gen_toks": plan.max_new_tokens,
                    },
                    metric_list=[
                        {"metric": "exact_match", "aggregation": "mean", "higher_is_better": True}
                    ],
                )
            lm = hflm.HFLM(
                pretrained=self._model,
                tokenizer=self._tokenizer,
                batch_size=plan.batch_size,
                device=self._device,
            )
            manager = tasks_mod.TaskManager(include_defaults=False)
            out = evaluator.simple_evaluate(
                model=lm,
                tasks=[config],
                task_manager=manager,
                log_samples=True,
                random_seed=plan.seed,
                numpy_random_seed=plan.seed,
                torch_random_seed=plan.seed,
                fewshot_random_seed=plan.seed,
                bootstrap_iters=0,
            )
        logged = next(iter(cast(Mapping[str, Any], out["samples"]).values()))
        by_doc = {int(s["doc_id"]): s for s in cast(list[Mapping[str, Any]], logged)}
        result: list[Scored] = []
        for i, it in enumerate(batch):
            s = by_doc.get(i)
            if s is None:
                raise _bad(
                    f"lm-evaluation-harness returned no result for item {it.sample_id} "
                    f"of task {task.id}."
                )
            if task.output == "multiple_choice":
                ll = [float(r[0]) for r in cast(list[Sequence[Any]], s["filtered_resps"])]
                prediction = it.choices[max(range(len(ll)), key=ll.__getitem__)]
            else:
                resp = cast(list[Any], s["filtered_resps"])
                prediction = str(resp[0] if resp else "").strip()
            scores = {n: float(s[n]) for n in names}
            result.append(
                Scored(
                    task.id,
                    it.sample_id,
                    it.position,
                    it.text,
                    it.reference,
                    prediction,
                    scores,
                    it.meta,
                )
            )
        return result

    def export(self, ctx: ExportContext) -> ExportResult:
        raise MrlError(METHOD_UNSUPPORTED, "Evaluations have nothing to export.")

    def cleanup(self, ctx: JobContext) -> None:
        self._model = None
        self._tokenizer = None
        self._items.clear()

    def classify_failure(
        self, exc: BaseException | None, exit_code: int | None, log_tail: str
    ) -> FailureInfo | None:
        seen: set[int] = set()
        while exc is not None and id(exc) not in seen:
            seen.add(id(exc))
            if isinstance(exc, MrlError):
                cls = (
                    common.FAILURE_CLASS_DATA
                    if exc.code == DATA_MISSING
                    else common.FAILURE_CLASS_USER_CONFIG
                )
                return FailureInfo(cls, exc.code, f"{exc.message} {exc.hint}".strip())
            name = type(exc).__name__
            if name == "OutOfMemoryError" or "out of memory" in str(exc).lower():
                return FailureInfo(
                    common.FAILURE_CLASS_OOM,
                    "OOM",
                    "The model ran out of memory. Lower the suite's batch size or answer length.",
                )
            exc = exc.__cause__ or exc.__context__
        return None


def _dist_version(name: str) -> str:
    try:
        return importlib.import_module("importlib.metadata").version(name)
    except Exception:  # an unknown distribution has no version to report
        return ""


__all__ = ["LmEvalEngine"]
