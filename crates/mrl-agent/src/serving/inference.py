# The two engines live in separate environments.
# ruff: noqa: PLC0415
"""An offline, one-model service. The only transport is the agent's private socket."""

import hashlib
import json
import os
import socket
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
    from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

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

    def generate(ids, request, emit):
        class Stream(TextStreamer):
            def on_finalized_text(self, text, stream_end=False):
                if text:
                    emit(text)

        tokens = torch.tensor([ids])
        sample = request["temperature"] > 0
        options = (
            {"temperature": request["temperature"], "top_p": request["top_p"]} if sample else {}
        )
        # Generate synchronously so failures propagate directly to this request.
        with torch.inference_mode():
            generated = model.generate(
                input_ids=tokens,
                attention_mask=torch.ones_like(tokens),
                max_new_tokens=request["max_tokens"],
                do_sample=sample,
                num_beams=1,
                num_return_sequences=1,
                return_dict_in_generate=False,
                streamer=Stream(tok, skip_prompt=True, skip_special_tokens=True),
                pad_token_id=tok.eos_token_id,
                **options,
            )
        return generated.shape[-1] - len(ids)

    return tok, generate, getattr(model.config, "max_position_embeddings", 2048)


def load_mlx():
    import mlx.core as mx
    from mlx_lm import stream_generate
    from mlx_lm.sample_utils import make_sampler

    from mrl_adapter_mlx.export import _fused

    model, tok, config, _ = _fused(ADAPTER, MODEL) if ADAPTER.exists() else _fused(MODEL, None)
    mx.eval(model.parameters())

    def generate(ids, request, emit):
        sampler = make_sampler(temp=request["temperature"], top_p=request["top_p"])
        count = 0
        for response in stream_generate(
            model, tok, prompt=ids, max_tokens=request["max_tokens"], sampler=sampler
        ):
            count = response.generation_tokens
            if response.text:
                emit(response.text)
        return count

    return tok, generate, config.get("max_position_embeddings", 2048)


def watch_parent(parent):
    """An agent killed during loading or generation also takes its worker down."""
    while os.getppid() == parent:
        threading.Event().wait(0.5)
    os._exit(1)


def respond(tok, generate, context, requests, output):
    def send(**frame):
        print(json.dumps(frame, ensure_ascii=False), file=output, flush=True)

    try:
        template = tok.get_chat_template()
    except (AttributeError, ValueError):
        template = getattr(tok, "chat_template", None)
    digest = hashlib.sha256(template.encode()).hexdigest() if isinstance(template, str) else None
    send(ready=True, template=digest, nonce=os.environ.pop("MRL_SERVICE_NONCE", ""))

    def emit(text):
        nonlocal size
        size += len(text.encode())
        if (
            "\0" in text
            or size > 262144
            or len(json.dumps(text, ensure_ascii=False).encode()) > 65000
        ):
            raise ValueError("Invalid model output")
        send(text=text)

    for line in requests:
        size = 0
        try:
            request = json.loads(line)
            temp = request["temperature"]
            if (
                (temp != 0 and not 0.0001 <= temp <= 2)
                or not 0.0001 <= request["top_p"] <= 1
                or not 1 <= request["max_tokens"] <= 1024
            ):
                raise ValueError("Invalid sampling settings")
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
            if not ids or len(ids) + request["max_tokens"] > min(context or 2048, 8192):
                raise ValueError("Prompt too long or empty")
            count = generate(ids, request, emit)
            send(prompt_tokens=len(ids), completion_tokens=count)
        except Exception:
            send(error="Generation failed. Check the prompt and sampling settings.")


def serve():
    parent = int(sys.argv[2])
    if parent:
        threading.Thread(target=watch_parent, args=(parent,), daemon=True).start()
    address = sys.argv[3]
    if os.name == "nt":
        channel = socket.create_connection(("127.0.0.1", int(address)))
    else:
        channel = socket.socket(socket.AF_UNIX)
        channel.connect(address)
    with (
        channel,
        channel.makefile("r", encoding="utf-8") as requests,
        channel.makefile("w", encoding="utf-8") as output,
    ):
        if sys.argv[1] == "llama_cpp":
            import runpy

            service = runpy.run_path(str(Path(sys.prefix) / "share/mrl-llama-b9000/service.py"))
            service["respond"](MODEL / "model.gguf", requests, output, Path.home(), channel)
            return
        check_files(MODEL)
        check_files(ADAPTER)
        engine = load_mlx() if sys.argv[1] == "mlx" else load_hf()
        respond(*engine, requests, output)


if __name__ == "__main__":
    serve()
