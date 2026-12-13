"""Quantize the same verified Llama input as the GGUF converter."""

from functools import partial

from mrl_runtime.builtin.gguf import convert, validate
from mrl_runtime.builtin.tasks import BuiltinTask

QUANTIZE = BuiltinTask(
    "quantize",
    "QUANTIZE",
    "model",
    partial(validate, quantized=True),
    partial(convert, quantized=True),
)
