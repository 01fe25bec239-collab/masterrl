# The two engines live in separate environments.
# ruff: noqa: PLC0415
"""An offline, one-model service. The only transport is the agent's private pipes."""

import hashlib
import json
import os
import sys
import threading
from pathlib import Path

ROOT = Path.cwd()
MODEL = ROOT / "model"
ADAPTER = ROOT / "adapter"


def check_files(folder):
    """Only local safetensor shards. Never follow a path from a model's index."""
    for index in folder.glob("*.index.json"):
        for name in json.loads(index.read_text(encoding="utf-8"))["weight_map"].values():
            if (
                not name.endswith(".safetensors")
                or Path(name).name != name
                or not (folder / name).is_file()
            ):
                raise ValueError("Invalid weight shard")
    for name in ("config.json", "tokenizer_config.json"):
        path = folder / name
        if path.exists():
            config = json.loads(path.read_text(encoding="utf-8"))
            if any(
                config.get(k) for k in ("auto_map", "model_file", "tokenizer_file", "vocab_file")
            ):
                raise ValueError("Only built-in models and tokenizers are supported")


def load_hf():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

    torch.set_num_threads(1)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, use_safetensors=True, trust_remote_code=False
    )
    if ADAPTER.exists():
        from peft import PeftModel

        model = PeftModel.from_pretrained(
            model, ADAPTER, local_files_only=True, use_safetensors=True
        )
    model.eval()
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)

    def generate(ids, request):
        streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True, timeout=60)
        tokens = torch.tensor([ids])
        sample = request["temperature"] > 0
        options = (
            {"temperature": request["temperature"], "top_p": request["top_p"]} if sample else {}
        )
        result = []

        def run():
            with torch.inference_mode():
                generated = model.generate(
                    input_ids=tokens,
                    attention_mask=torch.ones_like(tokens),
                    max_new_tokens=request["max_tokens"],
                    do_sample=sample,
                    streamer=streamer,
                    pad_token_id=tok.eos_token_id,
                    **options,
                )
                result.append(generated.shape[-1] - len(ids))

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        for piece in streamer:
            if piece:
                send(text=piece)
        thread.join()
        return result[0]

    return tok, generate, getattr(model.config, "max_position_embeddings", 2048)


def load_mlx():
    import mlx.core as mx
    from mlx_lm import stream_generate
    from mlx_lm.sample_utils import make_sampler

    from mrl_adapter_mlx.export import _fused

    model, tok, config, _ = _fused(ADAPTER, MODEL) if ADAPTER.exists() else _fused(MODEL, None)
    mx.eval(model.parameters())

    def generate(ids, request):
        sampler = make_sampler(temp=request["temperature"], top_p=request["top_p"])
        count = 0
        for response in stream_generate(
            model, tok, prompt=ids, max_tokens=request["max_tokens"], sampler=sampler
        ):
            count = response.generation_tokens
            if response.text:
                send(text=response.text)
        return count

    return tok, generate, config.get("max_position_embeddings", 2048)


def send(**frame):
    print(json.dumps(frame), flush=True)


def watch_parent(parent):
    """An agent killed during loading or generation also takes its worker down."""
    while os.getppid() == parent:
        threading.Event().wait(0.5)
    os._exit(1)


def serve():
    threading.Thread(target=watch_parent, args=(int(sys.argv[2]),), daemon=True).start()
    check_files(MODEL)
    check_files(ADAPTER)
    tok, generate, context = load_mlx() if sys.argv[1] == "mlx" else load_hf()
    template = getattr(tok, "chat_template", None)
    digest = hashlib.sha256(template.encode()).hexdigest() if isinstance(template, str) else None
    send(ready=True, template=digest)
    for line in sys.stdin:
        request = json.loads(line)
        try:
            if request["prompt"] is not None:
                ids = tok.encode(request["prompt"])
            elif template:
                rendered = tok.apply_chat_template(
                    request["messages"], tokenize=False, add_generation_prompt=True
                )
                ids = tok.encode(rendered, add_special_tokens=False)
            else:
                plain = "".join(f"{m['role']}: {m['content']}\n" for m in request["messages"])
                ids = tok.encode(plain + "assistant: ")
        except Exception:
            # Tokenizer templates may require a particular order of roles.
            send(error="The model cannot format this message. Check the conversation.")
            continue
        if not ids or len(ids) + request["max_tokens"] > min(context or 2048, 8192):
            send(error="This prompt is too long or empty. Try a shorter message.")
            continue
        count = generate(ids, request)
        send(prompt_tokens=len(ids), completion_tokens=count)


if __name__ == "__main__":
    serve()
