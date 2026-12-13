"""Owner-run S13 on a 4 or 6 GB laptop using a staged, unquantized decoder."""

# pyright: reportMissingImports=false

import argparse
import asyncio
import gc
import json
import random
import statistics
import tempfile
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

from mrl_adapter_trl import manifest
from mrl_runtime.testkit.agent import AgentScript
from mrl_runtime.testkit.runner import job_spec, run_subprocess

SEED = 42


def examples(start: int, count: int) -> list[dict[str, str]]:
    """A balanced, deterministic codebook with ticket IDs disjoint across splits."""
    records = []
    for i in range(start, start + count):
        color = "red" if i % 2 else "green"
        records.append(
            {
                "prompt": f"Ticket {i:06}: status {color}. Output letter A or B. Letter:",
                "chosen": " A" if color == "red" else " B",
                "rejected": " B" if color == "red" else " A",
            }
        )
    random.Random(SEED).shuffle(records)
    return records


def paired_interval(deltas: list[int]) -> tuple[float, float]:
    """Bootstrap whole held-out prompts, keeping before/after answers paired."""
    rng = random.Random(SEED)
    draws = sorted(statistics.fmean(rng.choices(deltas, k=len(deltas))) for _ in range(10000))
    return draws[249], draws[9749]


def train(work: Path, base: Path, method: str, profile: int) -> Path:
    """Train with the actual installed worker and wait for its final committed checkpoint."""
    entry = next(m for m in manifest().raw["spec"]["algorithms"] if m["id"] == method)
    selected = next(p for p in entry["config"]["presets"] if p["id"].endswith(f"-{profile}gb"))
    preset = selected["patch"]
    data = work / "train.jsonl"
    data.write_text("".join(json.dumps(row) + "\n" for row in examples(0, 512)), encoding="utf-8")
    spec = job_spec(
        method,
        {**preset["engine"], "max_steps": 100, "learning_rate": 0.0002},
        common={**preset["common"], "seed": SEED},
    )
    script = AgentScript(spec, work, {"model": str(base), "train": str(data)})
    result = asyncio.run(run_subprocess("trl", script, timeout=5400))
    if result.exit_code or not result.committed() or result.committed()[-1][1] != 100:
        raise RuntimeError(f"{method} failed: {result.prepared} {result.exit_report}")
    return result.committed()[-1][2]


@torch.inference_mode()
def score(base: Path, checkpoint: Path, method: str, held: list[dict[str, str]]) -> dict:
    """Compare the two held-out answers using policy likelihood or the scalar reward head."""
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    rm = method == "reward_model"
    loader = AutoModelForSequenceClassification if rm else AutoModelForCausalLM
    model = loader.from_pretrained(
        base,
        local_files_only=True,
        use_safetensors=True,
        dtype=torch.float16,
        **({"num_labels": 1} if rm else {}),
    )
    model = PeftModel.from_pretrained(model, checkpoint, local_files_only=True).cuda().eval()

    def value(prompt: str, answer: str) -> float:
        prefix = tokenizer.encode(prompt, add_special_tokens=False)
        tokens = tokenizer.encode(prompt + answer + tokenizer.eos_token, add_special_tokens=False)
        if tokens[: len(prefix)] != prefix:
            raise ValueError("Choose a tokenizer that preserves the prompt boundary.")
        ids = torch.tensor([tokens], device="cuda")
        logits = model(ids).logits.float()
        if rm:
            return logits.item()
        following = logits[0, len(prefix) - 1 : -1].log_softmax(-1)
        return following.gather(1, ids[0, len(prefix) :, None]).sum().item()

    def wins() -> list[int]:
        return [
            int(value(r["prompt"], r["chosen"]) > value(r["prompt"], r["rejected"])) for r in held
        ]

    tuned = wins()
    if rm:
        majority = max(sum(r["chosen"] == letter for r in held) for letter in (" A", " B")) / len(
            held
        )
        return {"accuracy": statistics.fmean(tuned), "majority": majority}
    with model.disable_adapter():
        original = wins()
    deltas = [a - b for a, b in zip(tuned, original, strict=True)]
    return {
        "before": statistics.fmean(original),
        "after": statistics.fmean(tuned),
        "win_rate_change": statistics.fmean(deltas),
        "ci95": paired_interval(deltas),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--gb", type=int, choices=(4, 6), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("S13 requires the assigned NVIDIA laptop.")
    held = examples(10000, 256)
    report: dict = {
        "device": torch.cuda.get_device_name(),
        "profile_gb": args.gb,
        "model": args.model.name,
        "seed": SEED,
        "held_out": len(held),
    }
    for method in ("dpo", "reward_model"):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = train(Path(tmp), args.model.resolve(), method, args.gb)
            report[method] = score(args.model.resolve(), checkpoint, method, held)
            args.output.write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
        gc.collect()
        torch.cuda.empty_cache()
    print(json.dumps(report, indent=2))
    if (
        report["dpo"]["ci95"][0] <= 0
        or report["reward_model"]["accuracy"] <= report["reward_model"]["majority"]
    ):
        raise SystemExit("S13 did not clear both held-out thresholds.")


if __name__ == "__main__":
    main()
