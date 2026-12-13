"""Experimental verl engine entry point."""

from pathlib import Path

from mrl_runtime.adapter import EngineManifest, load_manifest


def manifest() -> EngineManifest:
    return load_manifest(Path(__file__).parent)
