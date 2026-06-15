from __future__ import annotations

from typing import Dict, Tuple

import torch

from src.algorithms.base import BaseTrainer
from src.algorithms.networks import ActorNet, CriticNet
from src.algorithms.transformer import (
    TransformerActorNet,
    TransformerLocalCriticNet,
)
from src.env.wrapper import EnvInfo


class DTDETrainer(BaseTrainer):
    PARADIGM = "dtde"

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
            self.critic = TransformerLocalCriticNet(
                env_info.entity,
                h,
                self.ppo_cfg.n_attention_blocks,
                self.ppo_cfg.n_attention_heads,
                cl,
            )
        else:
            self.actor = ActorNet(env_info.obs_dim, env_info.n_actions, h, L, cl)
            self.critic = CriticNet(env_info.obs_dim, h, L, cl)

    def _actor_forward(
        self, sub: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        obs = sub["obs"]
        T, B, n, od = obs.shape
        obs_flat = obs.reshape(T, B * n, od)
        avail_flat = sub["avail"].reshape(T, B * n, -1)
        actions_flat = sub["actions"].reshape(T, B * n)
        h0 = self.actor.init_hidden(B * n, self.device)
        logp, ent = self.actor.evaluate(obs_flat, avail_flat, actions_flat, h0)
        return logp.reshape(T, B, n), ent.reshape(T, B, n)

    def _critic_forward(self, sub: Dict[str, torch.Tensor]) -> torch.Tensor:
        obs = sub["obs"]
        T, B, n, od = obs.shape
        h0 = self.critic.init_hidden(B * n, self.device)
        v = self.critic.forward_seq(obs.reshape(T, B * n, od), h0)
        return v.reshape(T, B, n)
