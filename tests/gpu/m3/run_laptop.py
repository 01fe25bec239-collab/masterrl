"""Run on the assigned CUDA laptop with a staged decoder and the TRL dev environment."""

# pyright: reportMissingImports=false

import argparse
import asyncio
import gc
import json
import sys
import tempfile
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import GRPOConfig, GRPOTrainer

from mrl_runtime.testkit.agent import AgentScript
from mrl_runtime.testkit.runner import job_spec, run_subprocess

TESTS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TESTS / "gpu/s13"))
sys.path.insert(0, str(TESTS / "e2e"))

from m3.test_pipeline import probabilities, reward_values, scorer  # noqa: E402
from readiness import examples, score, train  # noqa: E402


def export(work: Path, base: Path, checkpoint: Path) -> Path:
    """Export the reward adapter before releasing GPU memory to the policy."""
    work.mkdir()
    spec = job_spec("reward_model", {}, job_kind="EXPORT", export={"format": "merged-safetensors"})
    script = AgentScript(spec, work, {"checkpoint": str(checkpoint), "model": str(base)})
    result = asyncio.run(run_subprocess("trl", script, timeout=1800))
    if result.exit_code:
        raise RuntimeError(f"Export failed: {result.exit_report}")
    return work / "outputs"


def optimize(base: Path, model: Path, work: Path, held: list[dict[str, str]]) -> dict:
    """Use a CPU reward process and a single LoRA policy with binary generation."""
    set_seed(17)
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tokens = [tok.encode(a, add_special_tokens=False) for a in (" A", " B")]
    if any(len(t) != 1 for t in tokens) or tokens[0] == tokens[1]:
        raise ValueError("Use a tokenizer with distinct single tokens for space-A and space-B.")
    ids = [t[0] for t in tokens]
    bf16 = torch.cuda.is_bf16_supported()
    policy = AutoModelForCausalLM.from_pretrained(
        base,
        local_files_only=True,
        use_safetensors=True,
        dtype=torch.bfloat16 if bf16 else torch.float16,
    ).cuda()
    vocab = policy.config.vocab_size
    prompts = [r["prompt"] for r in held]
    expected = torch.tensor([r["chosen"] == " A" for r in held])

    def distribution():
        return torch.cat(
            [probabilities(policy, tok, prompts[i : i + 4], ids) for i in range(0, len(held), 4)]
        )

    before = distribution()
    with scorer(work, model) as client:

        def scores(answer):
            return torch.cat(
                [
                    reward_values(client, prompts[i : i + 4], [answer] * len(prompts[i : i + 4]))
                    for i in range(0, len(held), 4)
                ]
            )

        a, b = scores(" A"), scores(" B")

        def reward(prompts, completions, **_):
            return reward_values(client, prompts, completions).tolist()

        cfg = GRPOConfig(
            output_dir=str(work / "grpo"),
            max_steps=100,
            seed=17,
            gradient_checkpointing=True,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            max_completion_length=1,
            num_generations=2,
            learning_rate=0.00005,
            beta=0.04,
            bf16=bf16,
            fp16=not bf16,
            report_to="none",
            save_strategy="no",
            generation_kwargs={"suppress_tokens": [i for i in range(vocab) if i not in ids]},
        )
        trainer = GRPOTrainer(
            model=policy,
            args=cfg,
            processing_class=tok,
            peft_config=LoraConfig(
                task_type="CAUSAL_LM", r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"]
            ),
            reward_funcs=reward,
            train_dataset=Dataset.from_dict({"prompt": [r["prompt"] for r in examples(0, 512)]}),
        )
        trainer.train()
        after = distribution()
    return {
        key: {
            "reward": (p * a + (1 - p) * b).mean().item(),
            "exact": ((p > 0.5) == expected).float().mean().item(),
        }
        for key, p in (("before", before), ("after", after))
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--gb", type=int, choices=(4, 6), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("Use the assigned CUDA laptop.")
    base = args.model.resolve()
    held = examples(10000, 128)
    report = {
        "device": torch.cuda.get_device_name(),
        "model": base.name,
        "gb": args.gb,
        "held_out": len(held),
    }

    def save():
        args.output.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )

    for method in ("dpo", "reward_model"):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            ckpt = train(work, base, method, args.gb)
            report[method] = score(base, ckpt, method, held)
            save()
            gc.collect()
            torch.cuda.empty_cache()
            if method == "reward_model":
                model = export(work / "export", base, ckpt)
                with tempfile.TemporaryDirectory() as sockets:
                    report["grpo"] = optimize(base, model, Path(sockets), held)
    save()
    print(json.dumps(report, indent=2))
    grpo = report["grpo"]
    if (
        report["dpo"]["ci95"][0] <= 0
        or report["reward_model"]["accuracy"] <= report["reward_model"]["majority"]
        or grpo["after"]["reward"] <= grpo["before"]["reward"]
        or grpo["after"]["exact"] < grpo["before"]["exact"]
    ):
        raise SystemExit("M3 quality gates failed.")


if __name__ == "__main__":
    main()
