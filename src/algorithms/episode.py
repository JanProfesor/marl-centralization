from __future__ import annotations

from typing import TYPE_CHECKING, Union

import numpy as np
import torch

from src.algorithms.networks import ActorNet, CriticNet, JointActorNet
from src.algorithms.transformer import (
    TransformerActorNet,
    TransformerASCriticNet,
    TransformerJointActorNet,
    TransformerLocalCriticNet,
)
from src.buffers.rollout import EpisodeData

if TYPE_CHECKING:
    from src.env.wrapper import SMACv2Wrapper

Actor = Union[ActorNet, JointActorNet, TransformerActorNet, TransformerJointActorNet]
Critic = Union[CriticNet, TransformerASCriticNet, TransformerLocalCriticNet]


def _critic_input(
    paradigm: str, obs_t: torch.Tensor, state_t: torch.Tensor
) -> torch.Tensor:
    if paradigm == "dtde":
        return obs_t
    n = obs_t.shape[0]
    return torch.cat([state_t.unsqueeze(0).expand(n, -1), obs_t], dim=-1)


def collect_one_episode(
    env: "SMACv2Wrapper",
    actor: Actor,
    critic: Critic,
    paradigm: str,
    device: torch.device,
    deterministic: bool = False,
) -> EpisodeData:
    obs_buf, state_buf, avail_buf, alive_buf = [], [], [], []
    action_buf, logp_buf, value_buf = [], [], []
    reward_buf, done_buf = [], []

    n_agents = env.n_agents
    obs, state, avail = env.reset()
    ep_return = 0.0
    truncated = False
    last_values: np.ndarray = np.zeros(n_agents, dtype=np.float32)

    actor_h = actor.init_hidden(1 if paradigm == "ctce" else n_agents, device)
    is_tx_as_critic = isinstance(critic, TransformerASCriticNet)
    critic_h = critic.init_hidden(1 if is_tx_as_critic else n_agents, device)

    def _critic_step(obs_t, state_t, critic_h):
        if is_tx_as_critic:
            v, h = critic(state_t.unsqueeze(0), critic_h)
            return v.squeeze(0), h
        return critic(_critic_input(paradigm, obs_t, state_t), critic_h)

    while True:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
        state_t = torch.as_tensor(state, dtype=torch.float32, device=device)
        avail_t = torch.as_tensor(avail, dtype=torch.float32, device=device)

        with torch.no_grad():
            actions, log_probs, actor_h = actor.act(
                obs_t, avail_t, actor_h, deterministic
            )
            values, critic_h = _critic_step(obs_t, state_t, critic_h)
            value_buf.append(values.cpu().numpy())

        obs_buf.append(obs)
        state_buf.append(state)
        avail_buf.append(avail)
        alive_buf.append(env.alive())
        action_buf.append(actions.cpu().numpy())
        logp_buf.append(log_probs.cpu().numpy())

        obs_new, state_new, avail_new, reward, terminated, truncated, info = env.step(
            actions.cpu().tolist()
        )
        reward_buf.append(reward)
        done_buf.append(float(terminated))
        ep_return += reward

        if terminated or truncated:
            if truncated:
                with torch.no_grad():
                    obs_n = torch.as_tensor(obs_new, dtype=torch.float32, device=device)
                    state_n = torch.as_tensor(
                        state_new, dtype=torch.float32, device=device
                    )
                    boot_v, _ = _critic_step(obs_n, state_n, critic_h)
                    last_values = boot_v.cpu().numpy().astype(np.float32)
            break
        obs, state, avail = obs_new, state_new, avail_new

    return EpisodeData(
        obs=np.array(obs_buf, dtype=np.float32),
        state=np.array(state_buf, dtype=np.float32),
        avail_actions=np.array(avail_buf, dtype=np.float32),
        actions=np.array(action_buf, dtype=np.int64),
        log_probs=np.array(logp_buf, dtype=np.float32),
        values=np.array(value_buf, dtype=np.float32),
        rewards=np.array(reward_buf, dtype=np.float32),
        dones=np.array(done_buf, dtype=np.float32),
        alive=np.array(alive_buf, dtype=np.float32),
        win=bool(info.get("battle_won", False)),
        ep_return=ep_return,
        ep_length=len(reward_buf),
        truncated=bool(truncated),
        last_values=last_values,
    )
