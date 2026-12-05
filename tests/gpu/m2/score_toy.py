"""Score the base and committed TRL checkpoint on the same toy prompts."""

# pyright: reportMissingImports=false

import argparse
import json
from pathlib import Path
from statistics import mean

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from mrl_rewards.exec.testkit import score_policy
from mrl_rewards.types import RewardSample


def score(base_path, checkpoint, rows, policy, max_tokens):
    """Return paired rewards and base-to-checkpoint KL on the base completions."""
    if not (checkpoint / "checkpoint-manifest.json").is_file():
        raise ValueError("Use the files from a committed checkpoint.")
    tokenizer = AutoTokenizer.from_pretrained(base_path, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(base_path, local_files_only=True).eval()
    adapter = (checkpoint / "adapter_config.json").is_file()
    trained = (
        PeftModel.from_pretrained(base, checkpoint, local_files_only=True)
        if adapter
        else AutoModelForCausalLM.from_pretrained(checkpoint, local_files_only=True)
    ).eval()
    before, after, divergences = [], [], []
    eos = tokenizer.eos_token_id
    with torch.inference_mode():
        for index, row in enumerate(rows):
            prompt = row["prompt"]
            ids = tokenizer(prompt, return_tensors="pt")["input_ids"]
            prompt_len = ids.shape[1]

            def generate(model, ids):
                return model.generate(
                    input_ids=ids,
                    attention_mask=torch.ones_like(ids),
                    do_sample=False,
                    max_new_tokens=max_tokens,
                    pad_token_id=eos if tokenizer.pad_token_id is None else tokenizer.pad_token_id,
                )

            with trained.disable_adapter() if adapter else torch.no_grad():
                original = generate(base, ids)
                reference = base(original).logits[0, prompt_len - 1 : -1].float().log_softmax(-1)
            updated = generate(trained, ids)
            compared = trained(original).logits[0, prompt_len - 1 : -1].float().log_softmax(-1)
            divergences.append((reference.exp() * (reference - compared)).sum(-1).mean().item())

            for output, samples in ((original, before), (updated, after)):
                tokens = output[0, prompt_len:]
                samples.append(
                    RewardSample(
                        str(index),
                        str(index),
                        prompt,
                        tokenizer.decode(tokens, skip_special_tokens=True),
                        len(tokens),
                        "stop" if tokens[-1].item() == eos else "length",
                        reference=row.get("reference"),
                    )
                )
    scores = [[row.total for row in score_policy(policy, samples)] for samples in (before, after)]
    if any(total is None for totals in scores for total in totals):
        raise ValueError("The scoring policy masked a comparison prompt.")
    return {"before": scores[0], "after": scores[1], "held_out_kl": max(0.0, mean(divergences))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("policy", type=Path)
    parser.add_argument("--max-tokens", type=int, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.prompts.read_text(encoding="utf-8").splitlines()]
    if len(rows) < 20 or args.max_tokens < 1:
        parser.error("Supply at least 20 comparison prompts and a positive token limit.")
    policy = json.loads(args.policy.read_text(encoding="utf-8"))
    print(json.dumps(score(args.base, args.checkpoint, rows, policy, args.max_tokens)))


if __name__ == "__main__":
    main()
