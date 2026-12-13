"""Small CPU reference objectives for the HF rollout profile."""

# pyright: reportMissingImports=false
from typing import Any

import torch
from transformers import AutoModelForCausalLM

from .config import Settings


def distributions(model, sequences, start):
    logits = model(sequences, use_cache=False).logits[:, start - 1 : -1]
    log_probs = logits.log_softmax(-1)
    selected = log_probs.gather(2, sequences[:, start:, None]).squeeze(2)
    entropy = -(log_probs.exp() * log_probs).sum(-1)
    return selected, entropy


class Sampler:
    """The remote policy is tagged only once the complete state has loaded."""

    def __init__(self, config):
        torch.set_num_threads(1)
        self.model = AutoModelForCausalLM.from_config(config, trust_remote_code=False).eval()
        self.label = ""

    def install(self, state, label, tokens):
        self.model.load_state_dict(state, strict=True)
        with torch.no_grad():
            scores = distributions(self.model, torch.tensor([tokens]), 1)[0][0].tolist()
        self.label = label
        return self.label, scores

    def rng_state(self):
        return torch.get_rng_state()

    def restore_rng(self, state):
        torch.set_rng_state(state)

    def sample(self, prompt, count, limit, seed):
        torch.manual_seed(seed)
        ids = torch.tensor([prompt] * count)
        with torch.no_grad():
            for _ in range(limit):
                logits = self.model(ids, use_cache=False).logits[:, -1, :]
                token = torch.multinomial(logits.softmax(-1), 1)
                ids = torch.cat([ids, token], dim=1)
            scores = distributions(self.model, ids, len(prompt))[0]
        return self.label, ids, scores


class Peer:
    """A single independent Ray sampler, checked by the shared policy sync protocol."""

    def __init__(self, ray, worker, model, tokens):
        self.ray, self.worker, self.model, self.tokens = ray, worker, model, tokens
        self.proof: tuple[str, list[float]] = ("", [])

    def transfer(self, label):
        self.proof = self.ray.get(
            self.worker.install.remote(self.model.state_dict(), label, self.tokens), timeout=90
        )

    def label(self):
        return self.proof[0]

    def score(self, tokens):
        if tokens != self.tokens:
            raise ValueError("The sampler used a different test sequence.")
        return self.proof[1]


def advantages(method: str, rewards: Any, mask: Any, values: Any, cfg: Settings):
    """Returns detached advantages and, for GAE, target values at each generated token."""
    centered = rewards - rewards.mean()
    if method == "ppo":
        running = torch.zeros_like(rewards)
        next_value = torch.zeros_like(rewards)
        result = torch.zeros_like(values)
        for i in reversed(range(mask.size(1))):
            valid = mask[:, i]
            done = ~mask[:, i + 1] if i + 1 < mask.size(1) else valid
            delta = done * rewards + cfg.gamma * next_value - values[:, i]
            running = valid * (delta + cfg.gamma * cfg.lam * running)
            result[:, i] = running
            next_value = valid * values[:, i]
        return result, values + result
    if method == "reinforce_pp":
        powers = (mask.sum(1, keepdim=True) - 1 - torch.arange(mask.size(1))).clamp_min(0)
        returns = rewards[:, None] * cfg.gamma**powers
        return (returns - returns[mask].mean()) / (returns[mask].std() + 1e-6), None
    if method == "rloo":
        centered *= len(rewards) / (len(rewards) - 1)
    elif method != "dr_grpo":
        centered /= rewards.std() + 1e-6
    return centered[:, None], None


class CriticError(FloatingPointError):
    """A non-finite loss or gradient must reach the safety monitor."""


class Trainer:
    def __init__(self, model, method: str, cfg: Settings):
        self.model, self.method, self.cfg = model, method, cfg
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lambda _: 1.0)
        self.critic = None
        if method == "ppo":
            self.critic = torch.nn.Linear(model.config.hidden_size, 1)
            self.critic_optimizer = torch.optim.AdamW(self.critic.parameters(), lr=cfg.critic_lr)

    def update(self, batch, rewards):
        ids, start, old, mask = batch
        cfg, method = self.cfg, self.method
        stats = {}
        features = None
        values = None
        if self.critic is not None:
            with torch.no_grad():
                features = self.model.base_model(ids, use_cache=False).last_hidden_state
                features = features[:, start - 1 : -1]
                values = self.critic(features).squeeze(-1)
        adv, target = advantages(method, rewards, mask, values, cfg)
        for _ in range(cfg.epochs):
            if self.critic is not None:
                self.critic_optimizer.zero_grad()
                error = self.critic(features).squeeze(-1) - target
                value_loss = error[mask].square().mean()
                if not torch.isfinite(value_loss):
                    raise CriticError("The critic loss is not finite.")
                value_loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
                if not torch.isfinite(norm):
                    raise CriticError("The critic gradient is not finite.")
                self.critic_optimizer.step()
                stats["rl/value_loss"] = value_loss.item()
            self.optimizer.zero_grad()
            logp, entropy = distributions(self.model, ids, start)
            delta = logp - old
            lengths = mask.sum(1)
            if method == "gspo":
                delta = ((delta * mask).sum(1) / lengths)[:, None].expand_as(logp)
            ratio = delta.exp()
            high = cfg.clip_high if method == "dapo" else cfg.clip
            clipped = ratio.clamp(1 - cfg.clip, 1 + high)
            losses = -torch.minimum(ratio * adv, clipped * adv) * mask
            if method in ("dapo", "ppo"):
                loss = losses.sum() / lengths.sum()
            elif method == "dr_grpo":
                loss = losses.mean()
            else:
                loss = (losses.sum(1) / lengths).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0, error_if_nonfinite=True)
            self.optimizer.step()
            self.scheduler.step()
            stats.update(
                {
                    "train/loss": loss.item(),
                    "rl/policy_loss": loss.item(),
                    "rl/entropy": entropy[mask].mean().item(),
                    "rl/clip_fraction": (ratio != clipped)[mask].float().mean().item(),
                    "rl/reward/mean": rewards.mean().item(),
                }
            )
        return stats
