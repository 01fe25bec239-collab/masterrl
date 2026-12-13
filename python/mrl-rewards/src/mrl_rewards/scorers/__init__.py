"""Managed scoring for tests, previews and training. No custom code in this process."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping
from pathlib import Path

from mrl_rewards.builtin.ai_judge import AIJudge, Judge
from mrl_rewards.builtin.learned_rm import LearnedRM
from mrl_rewards.exec.bundle import LoadedBundle, bundle_hash, read_policy
from mrl_rewards.exec.server import Audit, ExecLimits
from mrl_rewards.policy.model import load_policy
from mrl_rewards.policy.runtime import PolicyRuntime
from mrl_rewards.registry import Registry, builtin_registry
from mrl_rewards.server_bundle.serve import CheckpointedService
from mrl_rewards.types import BUNDLE_INVALID, RewardError, RewardSample


def managed_registry() -> Registry:
    """Tier-one rules plus the two managed components."""
    reg = builtin_registry()
    reg.register(AIJudge, "judge")
    reg.register(LearnedRM)
    return reg


def service(  # noqa: PLR0913 - preview disables the training cache
    root: Path,
    version: str,
    nonce: str,
    *,
    models: Mapping[tuple[str, str], Callable[[RewardSample], float]],
    judges: Mapping[str, Judge],
    preview: bool = False,
) -> CheckpointedService:
    """Bind only the exact models and provider clients granted for this attempt."""
    if (root / "code").exists():
        raise RewardError(BUNDLE_INVALID, "Managed scoring cannot load custom code.")
    doc = read_policy(root)
    policy = load_policy(doc)
    registry = managed_registry()
    content = bundle_hash(root, doc, registry.digest())
    h = hashlib.sha256(content.encode())
    for source in ("seqcls.py", "__init__.py"):
        h.update(Path(__file__).with_name(source).read_bytes())
    bundle = LoadedBundle(root, policy, registry, h.hexdigest(), False)
    runtime = PolicyRuntime.build(policy, registry)
    for provider in runtime.providers.values():
        if isinstance(provider, LearnedRM):
            key = (provider.p_str("model_version_id", ""), provider.p_str("manifest_sha256", ""))
            if key not in models:
                raise RewardError(BUNDLE_INVALID, "The pinned reward model is missing.")
            provider.predict = models[key]
        if isinstance(provider, AIJudge):
            pid = provider.p_str("provider_id", "")
            if pid not in judges:
                raise RewardError(BUNDLE_INVALID, "The judge has no provider grant.")
            provider.client = judges[pid]
    return CheckpointedService(
        bundle,
        runtime,
        nonce=nonce,
        reward_version_id=version,
        limits=ExecLimits(
            per_sample_timeout_ms=30000, result_cache_entries=0 if preview else 65536
        ),
        audit=Audit(),
    )
