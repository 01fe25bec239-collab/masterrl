"""MasterRL adapter for lm-evaluation-harness: the `lmeval` engine (method `eval`)."""

from pathlib import Path

from mrl_adapter_lmeval.version import __version__
from mrl_runtime.adapter import EngineManifest, load_manifest

MANIFEST_DIR = Path(__file__).parent


def manifest() -> EngineManifest:
    """The `lmeval` engine manifest (mrl-engine.yaml)."""
    return load_manifest(MANIFEST_DIR)


__all__ = ["MANIFEST_DIR", "__version__", "manifest"]
