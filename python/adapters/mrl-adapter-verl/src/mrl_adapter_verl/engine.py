"""HF reference trainer. The upstream GPU trainer is not advertised by this profile."""

# pyright: reportMissingImports=false
import hashlib
import json
import os
import statistics
import threading
from collections.abc import Iterator
from importlib.metadata import version

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from mrl_runtime._generated.mrl.common.v1 import common_pb2 as common
from mrl_runtime._generated.mrl.worker.v1 import worker_control_pb2 as pb
from mrl_runtime.adapter import (
    BaseEngine,
    CheckpointReady,
    EngineEvent,
    ExportResult,
    FailureInfo,
    Issue,
    JobContext,
    Metrics,
    PreparedJob,
    ProbeReport,
    Progress,
    ResourceEstimate,
    ValidationReport,
)
from mrl_runtime.adapter.events import RolloutBatch
from mrl_runtime.checkpoint import sharded
from mrl_runtime.data.adapter import DatasetAdapter
from mrl_runtime.errors import FIELD_INVALID, MrlError
from mrl_runtime.rewards_client import RewardClient, Sample
from mrl_runtime.rl import PolicySync, reward_policy_requirements

from .cluster import Completion, RayConnectionError, addresses, cluster, release, wait_for_head
from .config import SAMPLE_STRIDE, SAMPLE_TRIES, LagError, global_seed, parse, pins
from .training import CriticError, Peer, Sampler, Trainer, distributions


def prompts(paths):
    data = DatasetAdapter(paths["dataset_0"])
    if data.schema_id != "rl.prompt.v1":
        raise ValueError("Choose a training dataset of prompts.")
    for row in data.records("train"):
        prompt = row.get("prompt")
        if isinstance(prompt, list):
            prompt = "\n".join(m["content"] for m in prompt)
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Each training row needs a non-empty prompt.")
        yield prompt, row.get("reference")


def reward_pin(cfg):
    pin = cfg.raw.get("reward")
    if not isinstance(pin, dict) or not pin.get("version_id") or len(pin["exec_sha256"]) != 64:
        raise ValueError("Choose a pinned reward before training.")
    return pin["version_id"], pin["exec_sha256"]


def fingerprint(model):
    digest = hashlib.sha256()
    for name, tensor in sorted(model.named_parameters()):
        digest.update(name.encode())
        digest.update(tensor.detach().contiguous().numpy().tobytes())
    return "fp1-sha256:" + digest.hexdigest()


def load_model(path):
    return AutoModelForCausalLM.from_pretrained(
        path, trust_remote_code=False, local_files_only=True, use_safetensors=True, dtype="float32"
    ).eval()


class VerlEngine(BaseEngine):
    """Run a small language model with a Ray sampler inside this job's reservation."""

    def classify_failure(self, exc, exit_code, log_tail):
        if isinstance(exc, RayConnectionError):
            return FailureInfo(
                common.FAILURE_CLASS_INFRA_TRANSIENT, "CONNECTION", str(exc), retryable=True
            )
        return None

    def probe(self, env):
        versions = {k: version(k) for k in ("torch", "ray", "transformers")}
        return ProbeReport(versions["ray"] == "2.61.0", versions, {"hf-generate": True})

    def validate(self, req):
        try:
            parse(req.config)
            global_seed(req.config)
            reward_pin(req.config)
            if req.hardware.gpu_indices:
                raise ValueError("This engine profile runs on CPU only.")
            if not req.staged_paths["model"].is_dir():
                raise ValueError("Stage the base model first.")
            if next(prompts(req.staged_paths), None) is None:
                raise ValueError("Add at least one training prompt.")
        except LagError as exc:
            return ValidationReport((Issue("MRL-MODEL-471", str(exc)),))
        except (KeyError, TypeError, ValueError, MrlError) as exc:
            return ValidationReport((Issue(FIELD_INVALID, str(exc)),))
        return ValidationReport()

    def estimate(self, cfg, hw):
        s = parse(cfg)
        extra = " and a trainable value head" if cfg.algorithm == "ppo" else ""
        return ResourceEstimate(
            total_steps=s.max_steps,
            assumptions=(
                f"CPU only. Two full precision model copies, Adam state{extra}.",
                f"At most {s.num_generations * s.max_completion_length} tokens per group.",
            ),
        )

    def prepare(self, ctx: JobContext):
        # As in TRL, keep tqdm from spawning a multiprocessing tracker that
        # inherits the worker log pipes and outlives cancellation on macOS.
        tqdm.set_lock(threading.RLock())
        addresses(ctx.allocation)
        if ctx.allocation.gpu_indices or ctx.primary != (ctx.allocation.node_rank == 0):
            raise ValueError("The CPU trainer must be the first member of its group.")
        cfg = ctx.config
        self.settings = parse(cfg)
        self.total = min(ctx.smoke_steps or self.settings.max_steps, self.settings.max_steps)
        self.seed = global_seed(cfg)
        self.start = 0
        self.parent = None
        self.rows = []
        if ctx.primary:
            self.rows = list(prompts(ctx.staged_paths))
            if not self.rows:
                raise ValueError("Add at least one training prompt.")
            self.version, digest = reward_pin(cfg)
            self.signature = {
                "algorithm": cfg.algorithm,
                "reward": digest,
                "seed": self.seed,
                "model": cfg.raw.get("base_model_sha256"),
                "settings": self.settings.model_dump(exclude={"max_steps", "checkpoint_every"}),
            }
            torch.set_num_threads(1)
            torch.manual_seed(self.seed)
            base = ctx.staged_paths["model"]
            self.tokenizer = AutoTokenizer.from_pretrained(
                base, local_files_only=True, trust_remote_code=False
            )
            resume = ctx.resume_from
            if resume and ctx.allocation.world_size > 1:
                restored = ctx.scratch_dir / "restored"
                sharded.materialize(
                    resume, restored, resume=(ctx.allocation.world_size, "ddp"), fp16=False
                )
                resume = restored
            self.trainer = Trainer(load_model(resume or base), cfg.algorithm, self.settings)
            self.reward_metrics = {}
            policy = cfg.raw["reward"].get("policy")
            self.components = reward_policy_requirements(policy)[1].components if policy else ()
            self.client = RewardClient(
                ctx.reward_socket,
                nonce=os.environ["MRL_WORKER_NONCE"],
                reward_version_id=self.version,
                attempt_id=ctx.attempt_id,
                expected_sha256=digest,
                emit=self.reward_metrics.update,
            )
            self.client.describe()
            if resume:
                self._restore(ctx, resume)
        effective = {**self.settings.model_dump(), **pins(cfg.algorithm)}
        return PreparedJob({"algorithm": cfg.algorithm, "engine": effective}, self.total)

    def _restore(self, ctx, root):
        state = json.loads((root / "trainer_state.json").read_text(encoding="utf-8"))
        self.start, self.parent = state["global_step"], state["policy_version"]
        # A branch gets a new global seed and may mitigate either optimizer rate.
        # Restore the committed RNG state, then seed new samples from this branch.
        state["signature"]["seed"] = self.seed
        for name in ("learning_rate", "critic_lr"):
            state["signature"]["settings"][name] = self.signature["settings"][name]
        if (
            state["signature"] != self.signature
            or type(self.start) is not int
            or not 0 < self.start <= self.total
            or type(self.parent) is not int
            or ctx.config.raw.get("parent_policy_version") != self.parent
        ):
            raise ValueError("Resume from the same policy, model, reward and training settings.")
        self.restored_metrics = state.get("metrics", {})
        saved = torch.load(root / "optimizer.pt", map_location="cpu", weights_only=True)
        trainer = self.trainer
        trainer.optimizer.load_state_dict(saved["actor"])
        if trainer.critic is not None:
            trainer.critic.load_state_dict(saved["critic"])
            trainer.critic_optimizer.load_state_dict(saved["critic_optimizer"])
        self.client.load_state_dict(state["reward_client"])
        trainer.scheduler.load_state_dict(
            torch.load(root / "scheduler.pt", map_location="cpu", weights_only=True)
        )
        rate = self.settings.learning_rate
        trainer.optimizer.param_groups[0].update(lr=rate, initial_lr=rate)
        trainer.scheduler.base_lrs = [rate]
        if trainer.critic is not None:
            trainer.critic_optimizer.param_groups[0]["lr"] = self.settings.critic_lr
        rng_name = "rng_state_0.pth" if ctx.allocation.world_size > 1 else "rng_state.pth"
        torch.set_rng_state(torch.load(root / rng_name, map_location="cpu", weights_only=True))
        if ctx.allocation.world_size > 1:
            self.peer_rng = torch.load(
                root / "rng_state_1.pth", map_location="cpu", weights_only=True
            )

    def _save(self, ctx, step, policy, stats, peer):
        root = ctx.work_dir / f"checkpoint-{step}"
        root.mkdir()
        trainer = self.trainer
        trainer.model.save_pretrained(root)
        self.tokenizer.save_pretrained(root)
        saved = {"actor": trainer.optimizer.state_dict()}
        if trainer.critic is not None:
            saved.update(
                critic=trainer.critic.state_dict(),
                critic_optimizer=trainer.critic_optimizer.state_dict(),
            )
        torch.save(saved, root / "optimizer.pt")
        state = {
            "signature": self.signature,
            "global_step": step,
            "policy_version": policy,
            "metrics": stats,
            "reward_client": self.client.state_dict(),
        }
        (root / "trainer_state.json").write_text(
            json.dumps(state, allow_nan=False), encoding="utf-8"
        )
        torch.save(trainer.scheduler.state_dict(), root / "scheduler.pt")
        if ctx.allocation.world_size > 1:
            torch.save(torch.get_rng_state(), root / "rng_state_0.pth")
            torch.save(
                peer.ray.get(peer.worker.rng_state.remote(), timeout=30), root / "rng_state_1.pth"
            )
            sharded.seal(root, ctx.allocation.world_size, step, "ddp")
        else:
            torch.save(torch.get_rng_state(), root / "rng_state.pth")
        return CheckpointReady(
            step, root, is_final=step == self.total, metrics=stats, policy_version=policy
        )

    def _prompt(self, step):
        prompt, reference = self.rows[(step - 1) % len(self.rows)]
        ids = self.tokenizer.encode(prompt)
        if not ids or len(ids) + self.settings.max_completion_length > (
            self.trainer.model.config.max_position_embeddings
        ):
            raise ValueError("Shorten the prompt or the completion to fit the model.")
        return prompt, reference, ids

    def _sample(self, worker, step, retry=0):
        prompt, reference, tokens = self._prompt(step + retry)
        s = self.settings
        future = worker.sample.remote(
            tokens,
            s.num_generations,
            s.max_completion_length,
            self.seed + step * SAMPLE_STRIDE + retry,
        )
        return future, prompt, reference, len(tokens)

    def _score(self, ray, pending, sync, step):
        future, prompt, reference, start = pending
        label, ids, old = ray.get(future, timeout=120)
        s = self.settings
        allowed = 0 if s.mode == "on_policy_sync" else min(1, s.max_policy_lag)
        if sync.count_stale([label], allowed):
            raise ValueError("The sampler returned a stale or foreign policy.")
        version_id = int(label.rsplit(":", 1)[1])
        lag = sync.active - version_id
        generated = ids[:, start:]
        eos = generated == self.tokenizer.eos_token_id
        mask = (eos.cumsum(1) - eos.long()) == 0
        truncated = ~eos.any(1)
        samples = [
            Sample(
                prompt,
                self.tokenizer.decode(row[valid], skip_special_tokens=True),
                group_id=str(step),
                reference=reference,
                completion_token_count=int(valid.sum()),
                finish_reason="length" if cut else "stop",
                policy_version=version_id,
            )
            for row, valid, cut in zip(generated, mask, truncated, strict=True)
        ]
        outcomes = self.client.score(samples, trainer_step=step - 1)
        if len(outcomes) != len(samples):
            raise ValueError("The reward service did not score the full group.")
        keep = [i for i, outcome in enumerate(outcomes) if not outcome.masked]
        values = [v for i in keep if (v := outcomes[i].value) is not None]
        if len(values) != len(keep):
            raise ValueError("The reward service omitted an unmasked score.")
        if values:
            evidence = self.reward_metrics
            evidence["rl/reward/std"] = statistics.pstdev(values)
            if self.signature["algorithm"] != "ppo" and len(values) >= 2:
                evidence["rl/reward/frac_zero_std_groups"] = float(min(values) == max(values))
            if self.components and all(o.resolution == "SCORED" and not o.failed for o in outcomes):
                for component in self.components:
                    prefix = f"rl/reward/component/{component.id}"
                    evidence[f"{prefix}/weight_share"] = component.weight_share
                    evidence[f"{prefix}/primary"] = float(component.primary)
                evidence["rl/reward/normalized_mean"] = evidence["rl/reward/mean"] / sum(
                    c.weight for c in self.components
                )
        rewards = torch.tensor(values)
        rewards -= truncated[keep].float() * s.overlong_penalty
        summary = pb.RolloutBatchSummary(
            batch_no=self.client.state_dict()["batches"],
            trainer_step=step - 1,
            policy_version_min=version_id,
            policy_version_max=version_id,
            lag_histogram={lag: len(samples)},
            n_prompts=1,
            n_samples=len(samples),
            tokens_generated=int(mask.sum()),
            truncated_frac=truncated.float().mean().item(),
            reward_version_id=self.version,
        )
        return (ids[keep], start, old[keep], mask[keep]), rewards, RolloutBatch(summary), lag

    def _batch(self, ray, worker, sync, step, pending):
        s = self.settings
        for retry in range(SAMPLE_TRIES):
            batch, rewards, rollout, lag = self._score(
                ray, pending or self._sample(worker, step, retry), sync, step
            )
            yield rollout
            pending = None
            # Reward evidence describes the entire sampled group, including fallbacks.
            evidence = self.reward_metrics.copy()
            self.reward_metrics.clear()
            yield Metrics(step, evidence)
            minimum = 1 if self.signature["algorithm"] == "ppo" else 2
            if len(rewards) >= minimum and (not s.dynamic_sampling or rewards.std() > 0):
                return batch, rewards, lag, evidence
        raise ValueError("Eight groups had too few usable rewards. Check the reward rule.")

    def _peer(self, ctx, ray, model):
        tokens = self._prompt(1)[2][:8]
        if len(tokens) == 1:
            tokens *= 2
        actor = ray.remote(num_cpus=1, max_restarts=0)(Sampler)
        if ctx.allocation.world_size > 1:
            # Reserve the peer for sampling and keep the optimizer on the head.
            from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy  # noqa: PLC0415

            head = ray.get_runtime_context().get_node_id()
            peer_id = next(n["NodeID"] for n in ray.nodes() if n["Alive"] and n["NodeID"] != head)
            actor = actor.options(
                scheduling_strategy=NodeAffinitySchedulingStrategy(peer_id, False)
            )
        worker = actor.remote(model.config)
        if ctx.resume_from and ctx.allocation.world_size > 1:
            ray.get(worker.restore_rng.remote(self.peer_rng), timeout=30)
        return Peer(ray, worker, model, tokens), worker, tokens

    def _train(self, ctx, ray):
        cfg, s = ctx.config, self.settings
        model = self.trainer.model
        events = []
        base = cfg.raw.get("policy_version_base", 0)
        limit = cfg.raw.get("policy_version_limit", 2**63 - 1)
        if (
            type(base) is not int
            or type(limit) is not int
            or not 0 <= base <= limit < 2**63
            or (self.parent is not None and base <= self.parent)
        ):
            raise ValueError("The attempt needs a fresh range of policy versions.")
        sync = PolicySync(ctx.run_id, base, self.parent, events.append, last_version=limit)
        sync.emit_metrics = events.append
        peer, worker, tokens = self._peer(ctx, ray, model)

        def publish(step):
            with torch.no_grad():
                expected = distributions(model, torch.tensor([tokens]), 1)[0][0].tolist()
            return sync.synchronize(peer, step, fingerprint(model), tokens, expected)

        policy = publish(self.start)
        yield from events
        events.clear()
        if self.start == self.total:
            # The agent requires a final commit owned by this attempt, even
            # when the previous attempt already performed the last update.
            yield Progress(self.start, self.total)
            yield self._save(ctx, self.start, policy, self.restored_metrics, peer)
            return
        pending = None
        for step in range(self.start + 1, self.total + 1):
            if self.cancel_requested.is_set():
                return
            batch, rewards, lag, evidence = yield from self._batch(ray, worker, sync, step, pending)
            pending = None
            if s.mode != "on_policy_sync" and step < self.total:
                pending = self._sample(worker, step + 1)
            try:
                stats = self.trainer.update(batch, rewards)
            except CriticError:
                yield Metrics(step, {"rl/critic_nonfinite": 1.0})
                raise
            stats["rl/policy_lag/max"] = stats["rl/policy_lag/p99"] = float(lag)
            policy = publish(step)
            yield from events
            events.clear()
            yield Metrics(step, stats)
            yield Progress(step, self.total)
            pause = self.pause_requested.is_set()
            if (
                pause
                or step == self.total
                or step % s.checkpoint_every == 0
                or self.checkpoint_requested.is_set()
            ):
                self.checkpoint_requested.clear()
                yield self._save(ctx, step, policy, {**stats, **evidence}, peer)
            if pause:
                return

    def run(self, ctx: JobContext) -> Iterator[EngineEvent]:
        with cluster(ctx.allocation, ctx.scratch_dir, ctx.attempt_id) as ray:
            if not ctx.primary:
                yield from wait_for_head(ray, ctx.allocation, self.cancel_requested)
                return
            if ctx.allocation.world_size == 1:
                yield from self._train(ctx, ray)
                return
            control = Completion.on_head(ray)
            for event in self._train(ctx, ray):
                if isinstance(event, Progress):
                    ray.get(control.advance.remote(event.step, event.total_steps), timeout=10)
                yield event
            release(ray, control, ctx.allocation.world_size - 1)

    def cleanup(self, ctx):
        if hasattr(self, "client"):
            self.client.close()

    def export(self, ctx):
        if ctx.format != "hf-safetensors":
            raise ValueError("Choose Hugging Face safetensors for export.")
        load_model(ctx.checkpoint_path).save_pretrained(ctx.output_dir)
        return ExportResult(
            ctx.format,
            tuple(
                (p.name, "weights" if p.suffix == ".safetensors" else "config")
                for p in ctx.output_dir.iterdir()
                if p.is_file()
            ),
        )
