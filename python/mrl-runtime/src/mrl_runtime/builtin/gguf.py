"""Offline Llama conversion. Only the administrator installs the upstream toolchain."""

import json
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from mrl_runtime.adapter import Issue, Progress
from mrl_runtime.builtin.tasks import BuiltinTask, TaskContext, TaskEvent, TaskOutput
from mrl_runtime.checkpoint.files import sha256_file
from mrl_runtime.errors import TASK_INPUT_INVALID, MrlError
from mrl_runtime.model import MrlError as ModelError
from mrl_runtime.model import inspect_model
from mrl_runtime.model.headers import read_gguf_header
from mrl_runtime.model.inspection import read_json

TOOLS = Path(sys.prefix) / "share" / "mrl-llama-b9000"
FILES = {
    "model.safetensors",
    "config.json",
    "generation_config.json",
    "tokenizer.model",
    "tokenizer.json",
    "tokenizer_config.json",
    "added_tokens.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "chat_template.json",
}
CONVERTER = (
    "import runpy,sys;sys.path.insert(0,sys.argv.pop(1));"
    "sys.argv.pop(0);runpy.run_path(sys.argv[0],run_name='__main__')"
)


def validate(
    inputs: Mapping[str, Any], staged: Mapping[str, Path], *, quantized: bool = False
) -> list[Issue]:
    """Only one full, non-executable Llama checkpoint can reach the converter."""
    allowed = ("q8_0", "q4_0") if quantized else ("f16",)
    if set(inputs) != {"format"} or inputs["format"] not in allowed:
        return [Issue(TASK_INPUT_INVALID, "Choose " + " or ".join(allowed) + ".")]
    folder = staged.get("model")
    try:
        if folder is None or folder.is_symlink() or not folder.is_dir():
            raise ValueError
        names: set[str] = set()
        for file in folder.iterdir():
            if file.name not in FILES or file.is_symlink() or not file.is_file():
                raise ValueError
            names.add(file.name)
        if not {"config.json", "model.safetensors"} <= names or not names.intersection(
            {"tokenizer.model", "tokenizer.json"}
        ):
            raise ValueError
        for name in ("config.json", "tokenizer_config.json"):
            if name in names:
                doc = read_json(folder / name)
                if any(
                    doc.get(key)
                    for key in (
                        "auto_map",
                        "model_file",
                        "tokenizer_file",
                        "vocab_file",
                        "merges_file",
                        "_name_or_path",
                    )
                ):
                    raise ValueError
        model = inspect_model(folder)
        if (
            model.architectures != ("LlamaForCausalLM",)
            or model.model_type != "llama"
            or model.kind != "full_weights"
            or model.refusal
            or model.requires_remote_code
            or model.quantization
            or not model.tensors
        ):
            raise ValueError
    except (OSError, ValueError, ModelError):
        return [
            Issue(
                TASK_INPUT_INVALID,
                "Stage one full Llama safetensors file with its local config and tokenizer.",
            )
        ]
    return []


def _call(args: list[str], ctx: TaskContext) -> bool:
    env = {
        "HF_HUB_OFFLINE": "1",
        "LD_LIBRARY_PATH": str(TOOLS),
        "TOKENIZERS_PARALLELISM": "false",
        "OMP_NUM_THREADS": "1",
        "HOME": str(ctx.output_dir),
    }
    deadline = time.monotonic() + 3600
    try:
        with subprocess.Popen(
            args,
            cwd=ctx.output_dir,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
        ) as proc:
            try:
                while proc.poll() is None:
                    if ctx.cancelled():
                        return False
                    if time.monotonic() > deadline:
                        raise MrlError(
                            "MRL-ENV-202", "The GGUF tool took over an hour. Try a smaller model."
                        )
                    time.sleep(0.1)
                if proc.returncode:
                    raise MrlError(
                        TASK_INPUT_INVALID,
                        "llama.cpp could not convert these weights. Check the model and tokenizer.",
                    )
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
    except OSError as exc:
        raise MrlError("MRL-ENV-202", "Install the pinned llama.cpp tools in this worker.") from exc
    return True


def convert(ctx: TaskContext, *, quantized: bool = False) -> Iterator[TaskEvent]:
    """Build in a private scratch directory. Publish only a checked model and its provenance."""
    if errors := validate(ctx.inputs, ctx.staged_paths, quantized=quantized):
        raise MrlError(errors[0].code, errors[0].message)
    if ctx.cancelled():
        return
    folder = ctx.staged_paths["model"].resolve()
    converter = TOOLS / "convert_hf_to_gguf.py"
    if not converter.is_file():
        raise MrlError("MRL-ENV-202", "Install the pinned llama.cpp tools in this worker.")
    fmt = str(ctx.inputs["format"])
    total = 2 if quantized else 1
    with tempfile.TemporaryDirectory(dir=ctx.output_dir) as scratch:
        root = Path(scratch).resolve()
        dest = root / "model.gguf"
        args = [
            sys.executable,
            "-I",
            "-c",
            CONVERTER,
            str(TOOLS / "lib"),
            str(converter),
            str(folder),
            "--outfile",
            str(dest),
            "--outtype",
            "f16",
        ]
        if not _call(args, ctx):
            return
        yield Progress(step=1, total_steps=total, phase="convert")
        if quantized:
            result = root / "quantized.gguf"
            if ctx.cancelled() or not _call(
                [str(TOOLS / "llama-quantize"), str(dest), str(result), fmt.upper(), "1"], ctx
            ):
                return
            dest = result
            yield Progress(step=2, total_steps=total, phase="quantize")
        if ctx.cancelled():
            return
        # A valid GGUF header alone does not mean llama.cpp can load every layer.
        if not _call(
            [
                str(TOOLS / "llama-completion"),
                "-m",
                str(dest),
                "--offline",
                "--no-conversation",
                "--check-tensors",
                "--no-warmup",
                "--device",
                "none",
                "-ngl",
                "0",
                "-t",
                "1",
                "-c",
                "128",
                "-p",
                "Hello",
                "-n",
                "1",
            ],
            ctx,
        ):
            return
        info = inspect_model(dest)
        source = inspect_model(folder)
        if (
            info.kind != "inference_only"
            or info.format != "gguf"
            or info.chat_template_sha256 != source.chat_template_sha256
            or read_gguf_header(dest).metadata.get("general.file_type")
            != {"f16": 1, "q4_0": 2, "q8_0": 7}[fmt]
            or not any(t.dtype == fmt.upper() for t in info.tensors)
        ):
            raise MrlError(
                TASK_INPUT_INVALID, "The converted model failed its format or chat template check."
            )
        metadata = {
            "kind": "inference_only",
            "format": "gguf",
            "quantization": fmt,
            "llama_cpp": "b9000",
            "sha256": sha256_file(dest),
            "chat_template_sha256": info.chat_template_sha256,
            "source_files": {f.name: sha256_file(f) for f in sorted(folder.iterdir())},
        }
        record = root / "inference.json"
        record.write_text(json.dumps(metadata, sort_keys=True) + "\n", encoding="utf-8")
        dest.replace(ctx.output_dir / "model.gguf")
        record.replace(ctx.output_dir / record.name)
    yield TaskOutput("model.gguf", "weights", "gguf")
    yield TaskOutput("inference.json", "config", "json")


CONVERT = BuiltinTask("gguf", "CONVERT", "model", validate, convert)
