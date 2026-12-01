"""Benchmark a staged L1 model. Run each mode in a fresh process on the target laptop."""

import argparse
import json
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor


def gpu_used():
    result = subprocess.run(
        ["nvidia-smi", "-i", "0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
        timeout=5,
    )
    return int(result.stdout.strip())


def measure(args):
    import torch  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    # Keep the trainer weights resident for the entire colocated measurement.
    trainer = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=torch.float16
    ).to("cuda")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    prompt = "List three prime numbers."
    if args.mode == "colocate":
        from vllm import LLM, SamplingParams  # noqa: PLC0415

        engine = LLM(
            model=args.model,
            dtype="float16",
            enforce_eager=True,
            max_model_len=512,
            gpu_memory_utilization=args.memory_share,
        )
        params = SamplingParams(max_tokens=32, temperature=0)

        def generate():
            return len(engine.generate([prompt], params, use_tqdm=False)[0].outputs[0].token_ids)
    elif args.mode == "server":
        import requests  # noqa: PLC0415

        def generate():
            response = requests.post(
                f"{args.server}/v1/completions",
                json={
                    "model": args.served_model,
                    "prompt": prompt,
                    "max_tokens": 32,
                    "temperature": 0,
                },
                timeout=60,
                allow_redirects=False,
            )
            response.raise_for_status()
            return response.json()["usage"]["completion_tokens"]
    else:
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

        def generate():
            with torch.inference_mode():
                output = trainer.generate(**inputs, max_new_tokens=32, do_sample=False)
            return output.shape[1] - inputs["input_ids"].shape[1]

    generate()
    start = time.monotonic()
    tokens = sum(generate() for _ in range(args.repeats))
    seconds = time.monotonic() - start
    return {
        "runs": args.repeats,
        "tokens": tokens,
        "seconds": seconds,
        "tokens_per_second": tokens / seconds,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("mode", choices=["colocate", "hf", "server"])
    parser.add_argument("--server")
    parser.add_argument("--served-model", default="/model")
    parser.add_argument("--memory-share", type=float, default=0.45)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if args.repeats < 1 or not 0 < args.memory_share <= 1:
        parser.error("Use a positive repeat count and a memory share in (0, 1].")
    if args.mode == "server" and not args.server:
        parser.error("Supply the peer-scoped server endpoint with --server.")
    measured = [gpu_used()]
    stop = threading.Event()

    def sample():
        while not stop.wait(0.25):
            measured.append(gpu_used())

    with ThreadPoolExecutor(max_workers=1) as pool:
        sampler = pool.submit(sample)
        try:
            result = measure(args)
        finally:
            stop.set()
            sampler.result()
            print(
                json.dumps(
                    {"mode": args.mode, "baseline_mib": measured[0], "peak_mib": max(measured)}
                )
            )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
