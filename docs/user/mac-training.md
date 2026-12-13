# Training on a Mac

MasterRL can fine-tune models on a Mac with an Apple Silicon chip (M1 or later). It uses
Apple's MLX, which runs training on the Mac's own GPU. This page covers what works, which
settings to pick for your Mac, and what to do when something goes wrong.

## What you need

- A Mac with Apple Silicon (M1, M2, M3, M4 or later). Intel Macs can't run MLX.
- macOS 14 (Sonoma) or later.
- The MasterRL agent running on the Mac as a normal Apple Silicon program, not under Rosetta.

To check your Mac, run `mrl-agent doctor` on it. The "Apple Silicon" line shows the chip, the
memory and whether MLX can run there.

## What you can train

| Method | Supported | Notes |
| --- | --- | --- |
| Teach by example (SFT) with LoRA | Yes | The usual choice. Trains a small adapter. |
| SFT with QLoRA | Yes | Trains on a 4-bit copy of the model, so it needs less memory. |
| SFT, full fine-tuning | Yes, up to 3 billion parameters | Updates every weight. Needs the most memory. |
| Preference methods (DPO, ORPO, KTO and others) | No | MLX has no support for them yet. Use an NVIDIA machine. |
| Reinforcement learning (GRPO and others) | No | Use an NVIDIA machine. |

This release still refuses QLoRA runs on a Mac when you submit them, because it expects QLoRA
to need an NVIDIA GPU. Use LoRA (the `mlx-24gb` preset or larger) until an update fixes this.

The Mac trains plain text models such as Llama, Qwen, Mistral, Gemma and Phi. It doesn't
train vision models or mixture-of-experts models.

## Pick the preset for your Mac's memory

Each preset fits a Mac's memory size. Only the 24 GB preset was tested on a real Mac (an
M4 Pro). The others are worked out from it with the app's memory estimate, so their title
says "estimated".

| Mac memory | Preset | Method | Model size that fits |
| --- | --- | --- | --- |
| 16 GB | `mlx-16gb` | QLoRA | 1–7 billion parameters (estimated) |
| 24 GB | `mlx-24gb` | LoRA | 1–7 billion parameters (tested) |
| 32 GB | `mlx-32gb` | LoRA | 3–8 billion parameters (estimated) |
| 64 GB | `mlx-64gb` | LoRA | 7–14 billion parameters (estimated) |
| 128 GB | `mlx-128gb` | LoRA | 14–32 billion parameters (estimated) |
| 192 GB or more | `mlx-192gb` | LoRA | 14–40 billion parameters (estimated) |
| Any | `mlx-full-small` | Full | Up to 3 billion parameters |

The app always keeps a quarter of the Mac's memory free for macOS and your other apps. Before
a run starts, it estimates the memory the run needs. If the run won't fit, the app tells you
before anything starts (error `MRL-CAP-402`).

### Tested numbers (24 GB M4 Pro)

Qwen2.5-0.5B-Instruct, LoRA with the `mlx-24gb` preset, examples of up to 256 tokens, a
batch of 2 with 4 accumulation steps, 160 steps:

| Peak memory MLX used | Time per step | Tokens per second |
| --- | --- | --- |
| 1.3 GB | 0.44–0.45 seconds | 725–745 |

Bigger models and longer examples use more memory and take longer per step.

## Start a run

Choose the MLX engine and a preset in the run's settings:

```json
{
  "algorithm_id": "sft",
  "config": {
    "preset": "mlx-24gb",
    "common": { "engine": "mlx", "seed": 1 },
    "engine": { "max_steps": 500 }
  },
  "resources": {
    "roles": [
      { "role": "trainer", "replicas": 1, "gpu_count": 1, "gpu": { "vendor": "apple" },
        "cpu_millis": 2000, "mem_bytes": 8589934592 }
    ]
  }
}
```

Your dataset can hold conversations (`sft.messages.v1`) or prompt and completion pairs
(`sft.prompt_completion.v1`). By default the model learns only the assistant's answers.

## Pause, stop and resume

- **Pause** saves a checkpoint at the next step and stops. Resume continues from that exact
  step, and the loss curve carries on as if the run never stopped.
- **Stop** ends the run at the next step without saving.
- **Save a checkpoint now** saves one at the next step, and training goes on.

The run also saves a checkpoint every `save_steps` steps (100 by default).

A run can only resume with the settings it started with. If you change the method, the LoRA
rank, the batch size or the precision, the app refuses to resume (`MRL-CAP-251`). Start a new
run instead.

## Use the trained model

A LoRA or QLoRA run saves a standard Hugging Face adapter (PEFT). A full fine-tune saves
standard Hugging Face weights. So everything else in the app works with Mac checkpoints as
with any other: evaluation, promotion to the model registry, merging an adapter into its base
model, and export.

The MLX engine can also export a checkpoint in these formats:

- `hf-safetensors` or `merged-safetensors`: the full model in Hugging Face format. An adapter
  is first merged into its base model. Loads in plain Transformers on any computer.
- `hf-peft-adapter`: only the adapter, for LoRA and QLoRA runs.
- `mlx`: the merged model at 4 bits, in MLX's own format. It answers prompts on a Mac with
  `mlx_lm`, but you can't train it again. Use it to run the model, not to train it.

A QLoRA adapter is merged into the full-precision base model, as on other machines.

## When something goes wrong

| Code | What it means | What to do |
| --- | --- | --- |
| `MRL-ENV-400` | MLX can't train on this machine. | Use an Apple Silicon Mac with macOS 14 or later. |
| `MRL-CAP-400` | MLX can't train this kind of model. | Pick Llama, Qwen, Mistral, Gemma or Phi. |
| `MRL-CAP-401` | The model is too big for full fine-tuning on a Mac. | Use LoRA or QLoRA. |
| `MRL-CAP-402` | The run needs more memory than the Mac can give it. | Use QLoRA, a smaller batch or `max_length`, or the preset for your Mac. |
| `OOM_GPU` | The Mac ran out of memory during training. | Lower the batch size or `max_length`, turn on gradient checkpointing, or use QLoRA. |
| No code: the loss jumps up and down or climbs | The learning rate is too high for training in bf16. | Keep `learning_rate` at 0.00005 (the presets' value) or lower, or set `precision` to `fp32` if memory allows. |

While a run trains, close large apps you don't need. MLX shares memory with everything else
on the Mac, so a busy Mac leaves less room for training.
