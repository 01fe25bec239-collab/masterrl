"""Pair tiny-llama's random weights with a tiny SentencePiece vocabulary."""

# pyright: reportMissingImports=false
import json
import shutil
from pathlib import Path

import sentencepiece


def build(base: Path, out: Path) -> None:
    """Build locally. The usual synthetic BPE vocabulary is unknown to llama.cpp."""
    out.mkdir()
    for name in ("config.json", "model.safetensors"):
        shutil.copyfile(base / name, out / name)
    corpus = (
        f"user assistant system hello what is the color of the sky today blue {i}"
        for i in range(500)
    )
    sentencepiece.SentencePieceTrainer.train(
        sentence_iterator=corpus,
        model_prefix=str(out / "tokenizer"),
        vocab_size=384,
        model_type="bpe",
        byte_fallback=True,
        unk_id=0,
        bos_id=1,
        eos_id=2,
        minloglevel=2,
    )
    (out / "tokenizer.vocab").unlink()
    template = (
        "{% for message in messages %}"
        "{{ message['role'] + ': ' + message['content'] + '\\n' }}{% endfor %}"
        "{% if add_generation_prompt %}{{ 'assistant: ' }}{% endif %}"
    )
    (out / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "LlamaTokenizer",
                "chat_template": template,
                "bos_token": "<s>",
                "eos_token": "</s>",
                "unk_token": "<unk>",
            }
        ),
        encoding="utf-8",
    )
