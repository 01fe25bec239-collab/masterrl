"""Rebuild a signed installation from the local package before using its entry point."""

import hashlib
import importlib.util
import json
import platform
import sys
from importlib import metadata
from pathlib import Path


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def source_digest(root):
    files = []
    for path in sorted(root.rglob("*"), key=lambda p: p.relative_to(root).as_posix()):
        rel = path.relative_to(root)
        if path.is_symlink():
            raise ValueError("Supply regular files in the adapter package.")
        if "__pycache__" not in rel.parts and path.is_file():
            files.append([rel.as_posix(), hashlib.sha256(path.read_bytes()).hexdigest()])
    return "sha256:" + hashlib.sha256(canonical(files)).hexdigest()


def verify(package, digest, lock, *launch):
    from mrl_runtime.adapter import (  # noqa: PLC0415
        EnvInfo,
        HardwareProfile,
        ResolvedConfig,
        ValidationRequest,
        load_engine,
        load_manifest,
    )
    from mrl_runtime.adapter.manifest import resolve_engine  # noqa: PLC0415

    engine, version, method = launch or ("", "", "")
    dist = metadata.distribution(package)
    (entry,) = [e for e in dist.entry_points if e.group == "mrl_runtime.engines"]
    (installed,) = metadata.entry_points(group=entry.group, name=entry.name)
    module = entry.module.split(".")[0]
    root = Path(dist.locate_file(module))
    spec = importlib.util.find_spec(module)
    if (
        installed.value != entry.value
        or entry.value != f"{module}:manifest"
        or spec is None
        or spec.origin != str(root / "__init__.py")
    ):
        raise ValueError("The adapter entry point does not match its package.")
    manifest = load_manifest(root)
    raw = dict(manifest.raw)
    schemas = {}
    for algo in raw["spec"]["algorithms"]:
        form = algo.get("config", {})
        for key in ("schema", "uiSchema"):
            if path := form.get(key):
                file = (root / path).resolve()
                if not file.is_relative_to(root):
                    raise ValueError("Keep adapter settings inside the package.")
                schemas[path] = json.loads(file.read_text(encoding="utf-8"))
    bundle = {
        "kind": "engine",
        "dev_only": False,
        "manifest": raw,
        "source": source_digest(root),
        "schemas": schemas,
    }
    if (
        hashlib.sha256(canonical(bundle)).hexdigest() != digest
        or raw["metadata"]["name"] != entry.name
        or raw["metadata"]["version"] != dist.version
        or raw["spec"]["runtime"]["environments"][0]["lockSha256"] != lock
        or manifest.entrypoint.partition(":")[0].split(".")[0] != module
        or (
            engine
            and (
                engine != entry.name or version != dist.version or method not in manifest.algorithms
            )
        )
    ):
        raise ValueError("The installed adapter differs from its signed bundle.")
    if resolve_engine(entry.name).raw != raw:
        raise ValueError("The entry point returned a different manifest.")
    env = EnvInfo(sys.platform, platform.python_version(), metadata.version("mrl-runtime"))
    hw = HardwareProfile()
    for algo in raw["spec"]["algorithms"]:
        adapter = load_engine(manifest)
        cfg = ResolvedConfig(algo["id"], {}, algo.get("defaults", {}), algo.get("switch", {}), {})
        if not adapter.probe(env).ok or not adapter.validate(ValidationRequest(cfg, {}, hw)).ok:
            raise ValueError("The installed adapter failed its method check.")
        adapter.estimate(cfg, hw)


if __name__ == "__main__":
    verify(*sys.argv[1:])
