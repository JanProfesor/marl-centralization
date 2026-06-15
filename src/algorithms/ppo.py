from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    last_value: float,
    gamma: float,
    gae_lambda: float,
) -> Tuple[np.ndarray, np.ndarray]:
    T = len(rewards)
    advantages = np.zeros(T, dtype=np.float32)
    gae = 0.0

    for t in reversed(range(T)):
        next_val = last_value if t == T - 1 else values[t + 1]
        non_terminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_val * non_terminal - values[t]
        gae = delta + gamma * gae_lambda * non_terminal * gae
        advantages[t] = gae

    returns = advantages + values
    return advantages, returns


def compute_gae_per_agent(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    last_values: np.ndarray,
    gamma: float,
    gae_lambda: float,
) -> Tuple[np.ndarray, np.ndarray]:
    T, n_agents = values.shape
    advantages = np.zeros((T, n_agents), dtype=np.float32)

    for i in range(n_agents):
        adv, _ = compute_gae(
            rewards, values[:, i], dones, float(last_values[i]), gamma, gae_lambda
        )
        advantages[:, i] = adv

    returns = advantages + values
    return advantages, returns


def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (x * mask).sum() / mask.sum().clamp(min=1.0)


def ppo_actor_loss(
    new_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    entropy: torch.Tensor,
    clip_eps: float,
    entropy_coef: float,
    mask: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    ratio = (new_log_probs - old_log_probs).exp()
    surr1 = ratio * advantages
    surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * advantages
    policy_loss = -_masked_mean(torch.min(surr1, surr2), mask)
    ent_bonus = _masked_mean(entropy, mask)
    total = policy_loss - entropy_coef * ent_bonus

    with torch.no_grad():
        clip_frac = _masked_mean(((ratio - 1.0).abs() > clip_eps).float(), mask).item()
        approx_kl = _masked_mean(old_log_probs - new_log_probs, mask).item()

    return total, {
        "policy_loss": policy_loss.item(),
        "entropy": ent_bonus.item(),
        "clip_frac": clip_frac,
        "approx_kl": approx_kl,
    }


def ppo_critic_loss(
    new_values: torch.Tensor,
    returns: torch.Tensor,
    huber_delta: float,
    mask: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    per = F.huber_loss(new_values, returns, delta=huber_delta, reduction="none")
    loss = _masked_mean(per, mask)
    return loss, {"value_loss": loss.item()}


def minibatch_iter(batch_size: int, num_minibatches: int, rng: np.random.Generator):
    indices = rng.permutation(batch_size)
    size = max(1, -(-batch_size // num_minibatches))
    for start in range(0, batch_size, size):
        yield indices[start : start + size]
