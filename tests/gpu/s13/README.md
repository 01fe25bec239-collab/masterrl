# S13 laptop readiness

Run only on laptop day, on a single NVIDIA GPU under Linux or WSL2. Stage an approved, full safetensors copy of Qwen2.5-0.5B-Instruct locally. From the checkout root run the matching command on each laptop. Budget 30–60 minutes per laptop after installation.

```sh
uv sync --locked --project python/adapters/mrl-adapter-trl
python/adapters/mrl-adapter-trl/.venv/bin/python tests/gpu/s13/readiness.py --model "$MODEL" --gb 4 --output /tmp/s13-4gb.json
python/adapters/mrl-adapter-trl/.venv/bin/python tests/gpu/s13/readiness.py --model "$MODEL" --gb 6 --output /tmp/s13-6gb.json
```

The worker trains DPO and a scalar reward model for 100 steps each. Both use the matching QLoRA preset and a learning rate of 0.0002. Each run sees 512 training tickets. A separate set of 256 balanced ticket IDs tests the same routing rule.

A DPO win means the correct answer has higher completion log probability than the other answer. Compare wins to the base model with the adapter disabled. The paired 95% bootstrap interval for the win-rate gain must lie above zero. The reward model must rank the correct answer first more often than the majority answer baseline (50%). Ties count as misses. The script saves both results and exits with an error on a missed threshold.
