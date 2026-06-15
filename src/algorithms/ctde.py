from __future__ import annotations

from typing import Dict, Tuple

import torch

from src.algorithms.base import BaseTrainer
from src.algorithms.networks import ActorNet, CriticNet
from src.algorithms.transformer import (
    TransformerActorNet,
    TransformerASCriticNet,
)
from src.env.wrapper import EnvInfo


class CTDETrainer(BaseTrainer):
    PARADIGM = "ctde"

    def _build_networks(self, env_info: EnvInfo) -> None:
        h = self.train_cfg.hidden_dim
        L = self.train_cfg.n_layers
        cl = self.ppo_cfg.recurrent_chunk_length
        if self.use_transformer:
            self.actor = TransformerActorNet(
                env_info.entity,
                env_info.n_actions,
                h,
                self.ppo_cfg.n_attention_blocks,
                self.ppo_cfg.n_attention_heads,
                cl,
            )
            self.critic = TransformerASCriticNet(
                env_info.n_agents,
                env_info.entity,
                h,
                self.ppo_cfg.n_attention_blocks,
                self.ppo_cfg.n_attention_heads,
                cl,
            )
        else:
            self.actor = ActorNet(env_info.obs_dim, env_info.n_actions, h, L, cl)
            self.critic = CriticNet(env_info.state_dim + env_info.obs_dim, h, L, cl)

    def _actor_forward(
        self, sub: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        obs = sub["obs"]
        T, B, n, od = obs.shape
        h0 = self.actor.init_hidden(B * n, self.device)
        logp, ent = self.actor.evaluate(
            obs.reshape(T, B * n, od),
            sub["avail"].reshape(T, B * n, -1),
            sub["actions"].reshape(T, B * n),
            h0,
        )
        return logp.reshape(T, B, n), ent.reshape(T, B, n)

    def _critic_forward(self, sub: Dict[str, torch.Tensor]) -> torch.Tensor:
        obs = sub["obs"]
        state = sub["state"]
        if isinstance(self.critic, TransformerASCriticNet):
            B = obs.shape[1]
            h0 = self.critic.init_hidden(B, self.device)
            return self.critic.forward_seq(state, h0)
        T, B, n, od = obs.shape
        state_exp = state.unsqueeze(2).expand(T, B, n, state.shape[-1])
        critic_in = torch.cat([state_exp, obs], dim=-1).reshape(T, B * n, -1)
        h0 = self.critic.init_hidden(B * n, self.device)
        v = self.critic.forward_seq(critic_in, h0)
        return v.reshape(T, B, n)
