"""One CPU step fits a unigram language model to the training prompts."""

import json
import math
from collections import Counter
from pathlib import Path

from mrl_runtime.adapter import (
    BaseEngine,
    CheckpointReady,
    ExportResult,
    Issue,
    Metrics,
    PreparedJob,
    ProbeReport,
    Progress,
    ResourceEstimate,
    ValidationReport,
    load_manifest,
)
from mrl_runtime.data.adapter import DatasetAdapter
from mrl_runtime.errors import FIELD_INVALID


def manifest():
    return load_manifest(Path(__file__).parent)


class Hello(BaseEngine):
    data: DatasetAdapter | None = None

    def probe(self, env):
        return ProbeReport(ok=env.python.startswith("3.12"))

    def validate(self, req):
        if req.config.algorithm != "x-ext-hello.unigram" or req.hardware.gpu_indices:
            return ValidationReport((Issue(FIELD_INVALID, "Choose Hello on CPU."),))
        return ValidationReport()

    def estimate(self, cfg, hw):
        return ResourceEstimate(total_steps=1, assumptions=("One CPU pass over the prompts.",))

    def prepare(self, ctx):
        self.data = DatasetAdapter(ctx.staged_paths["dataset_0"])
        if self.data.schema_id != "rl.prompt.v1" or ctx.resume_from:
            raise ValueError("Choose a prompt dataset and start a new run.")
        return PreparedJob({"max_steps": 1}, 1)

    def run(self, ctx):
        if self.data is None:
            raise ValueError("Prepare the training prompts first.")
        counts = Counter()
        for row in self.data.records("train"):
            if self.cancel_requested.is_set():
                return
            prompt = row["prompt"]
            if isinstance(prompt, list):
                prompt = " ".join(m["content"] for m in prompt)
            counts.update(prompt.split())
        total = counts.total()
        if not total:
            raise ValueError("Use a dataset with at least one word.")
        model = {word: n / total for word, n in counts.items()}
        metrics = {"train/loss": -sum(p * math.log(p) for p in model.values())}
        folder = ctx.work_dir / "unigram"
        folder.mkdir()
        (folder / "model.json").write_text(json.dumps(model), encoding="utf-8")
        yield Metrics(1, metrics)
        yield Progress(1, 1)
        yield CheckpointReady(1, folder, kind="weights_only", is_final=True, metrics=metrics)

    def export(self, ctx):
        if ctx.format != "json":
            raise ValueError("Choose JSON for the word probabilities.")
        (ctx.output_dir / "model.json").write_bytes(
            (ctx.checkpoint_path / "model.json").read_bytes()
        )
        return ExportResult("json", (("model.json", "weights"),))

    def cleanup(self, ctx):
        self.data = None
