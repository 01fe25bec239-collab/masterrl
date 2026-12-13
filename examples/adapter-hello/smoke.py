"""Run with the installed adapter's interpreter. Does not import the source checkout."""

import json
import logging
import platform
import tempfile
from pathlib import Path

from mrl_runtime.adapter import (
    Allocation,
    CheckpointReady,
    EnvInfo,
    HardwareProfile,
    JobContext,
    ResolvedConfig,
    ValidationRequest,
    load_engine,
    resolve_engine,
)
from mrl_runtime.data.adapter import ShardWriter, write_manifest

engine = load_engine(resolve_engine("ext-hello"))
assert engine.probe(EnvInfo(platform.system(), platform.python_version(), "0.1.0")).ok
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    writer = ShardWriter(root)
    writer.add({"prompt": "hello hello world"})
    write_manifest(root, "rl.prompt.v1", writer.close())
    cfg = ResolvedConfig("x-ext-hello.unigram", {}, {}, {}, {})
    ctx = JobContext(
        "hello",
        "hello",
        "trainer",
        True,
        cfg,
        {"dataset_0": root},
        None,
        Allocation(),
        root,
        root,
        root,
        False,
        0,
        "",
        logging.getLogger(),
    )
    try:
        assert engine.validate(ValidationRequest(cfg, ctx.staged_paths, HardwareProfile())).ok
        assert (
            engine.estimate(cfg, HardwareProfile()).total_steps == engine.prepare(ctx).total_steps
        )
        checkpoint = next(e for e in engine.run(ctx) if isinstance(e, CheckpointReady))
        assert checkpoint.is_final
        model = json.loads((checkpoint.path / "model.json").read_text(encoding="utf-8"))
        assert model == {"hello": 2 / 3, "world": 1 / 3}
    finally:
        engine.cleanup(ctx)
