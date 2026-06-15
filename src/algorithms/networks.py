from __future__ import annotations

import math
from typing import List, Tuple

import torch
import torch.nn as nn
from torch.distributions import Categorical


def ortho_init(layer: nn.Linear, gain: float = math.sqrt(2)) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0.0)
    return layer


def _init_gru(gru: nn.GRU) -> nn.GRU:
    for name, p in gru.named_parameters():
        if "weight" in name:
            nn.init.orthogonal_(p)
        elif "bias" in name:
            nn.init.constant_(p, 0.0)
    return gru


def _gru_chunked(
    gru: nn.GRU, feat: torch.Tensor, hidden: torch.Tensor, chunk_length: int | None
) -> torch.Tensor:
    h = hidden.unsqueeze(0)
    T = feat.shape[0]
    if chunk_length is None or chunk_length >= T:
        out, _ = gru(feat, h)
        return out
    outs = []
    for start in range(0, T, chunk_length):
        end = min(start + chunk_length, T)
        chunk_out, h = gru(feat[start:end], h.detach())
        outs.append(chunk_out)
    return torch.cat(outs, dim=0)


def build_trunk(
    input_dim: int,
    hidden_dim: int,
    n_layers: int,
    use_feature_norm: bool = True,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    if use_feature_norm:
        layers.append(nn.LayerNorm(input_dim))
    in_dim = input_dim
    for _ in range(n_layers):
        layers.append(ortho_init(nn.Linear(in_dim, hidden_dim)))
        layers.append(nn.ReLU())
        layers.append(nn.LayerNorm(hidden_dim))
        in_dim = hidden_dim
    return nn.Sequential(*layers)


class ActorNet(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        hidden_dim: int,
        n_layers: int,
        chunk_length: int | None = None,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.chunk_length = chunk_length
        self.trunk = build_trunk(obs_dim, hidden_dim, n_layers)
        self.gru = _init_gru(nn.GRU(hidden_dim, hidden_dim))
        self.head = ortho_init(nn.Linear(hidden_dim, n_actions), gain=0.01)

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(batch_size, self.hidden_dim, device=device)

    @torch.no_grad()
    def act(
        self,
        obs: torch.Tensor,
        avail_actions: torch.Tensor,
        hidden: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.trunk(obs)
        out, h_new = self.gru(x.unsqueeze(0), hidden.unsqueeze(0))
        out = out.squeeze(0)
        h_new = h_new.squeeze(0)
        logits = self.head(out) + (avail_actions - 1) * 1e9
        dist = Categorical(logits=logits)
        actions = dist.mode if deterministic else dist.sample()
        return actions, dist.log_prob(actions), h_new

    def evaluate(
        self,
        obs_seq: torch.Tensor,
        avail_seq: torch.Tensor,
        actions_seq: torch.Tensor,
        hidden_init: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        T, B = obs_seq.shape[:2]
        features = self.trunk(obs_seq.reshape(T * B, -1)).reshape(T, B, -1)
        gru_out = _gru_chunked(self.gru, features, hidden_init, self.chunk_length)
        logits = self.head(gru_out.reshape(T * B, -1)).reshape(T, B, -1)
        logits = logits + (avail_seq - 1) * 1e9
        dist = Categorical(logits=logits)
        return dist.log_prob(actions_seq), dist.entropy()


class JointActorNet(nn.Module):
    def __init__(
        self,
        n_agents: int,
        obs_dim: int,
        n_actions: int,
        hidden_dim: int,
        n_layers: int,
        chunk_length: int | None = None,
    ) -> None:
        super().__init__()
        self.n_agents = n_agents
        self.n_actions = n_actions
        self.hidden_dim = hidden_dim
        self.chunk_length = chunk_length
        self.trunk = build_trunk(n_agents * obs_dim, hidden_dim, n_layers)
        self.gru = _init_gru(nn.GRU(hidden_dim, hidden_dim))
        self.heads = nn.ModuleList(
            [
                ortho_init(nn.Linear(hidden_dim, n_actions), gain=0.01)
                for _ in range(n_agents)
            ]
        )

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(batch_size, self.hidden_dim, device=device)

    @torch.no_grad()
    def act(
        self,
        all_obs: torch.Tensor,
        avail_actions: torch.Tensor,
        hidden: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.trunk(all_obs.reshape(1, -1))
        out, h_new = self.gru(x.unsqueeze(0), hidden.unsqueeze(0))
        out = out.squeeze(0)
        h_new = h_new.squeeze(0)
        actions, log_probs = [], []
        for i, head in enumerate(self.heads):
            logits = head(out) + (avail_actions[i : i + 1] - 1) * 1e9
            dist = Categorical(logits=logits)
            a = dist.mode if deterministic else dist.sample()
            actions.append(a.squeeze(0))
            log_probs.append(dist.log_prob(a).squeeze(0))
        return torch.stack(actions), torch.stack(log_probs), h_new

    def evaluate(
        self,
        all_obs_seq: torch.Tensor,
        avail_seq: torch.Tensor,
        actions_seq: torch.Tensor,
        hidden_init: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        T, B = all_obs_seq.shape[:2]
        flat_obs = all_obs_seq.reshape(T, B, -1)
        features = self.trunk(flat_obs.reshape(T * B, -1)).reshape(T, B, -1)
        gru_out = _gru_chunked(self.gru, features, hidden_init, self.chunk_length)
        gru_flat = gru_out.reshape(T * B, -1)
        log_probs_per_agent: List[torch.Tensor] = []
        entropies_per_agent: List[torch.Tensor] = []
        for i, head in enumerate(self.heads):
            logits = head(gru_flat) + (avail_seq[:, :, i].reshape(T * B, -1) - 1) * 1e9
            dist = Categorical(logits=logits)
            actions_i = actions_seq[:, :, i].reshape(T * B)
            log_probs_per_agent.append(dist.log_prob(actions_i).reshape(T, B))
            entropies_per_agent.append(dist.entropy().reshape(T, B))
        return (
            torch.stack(log_probs_per_agent, dim=-1),
            torch.stack(entropies_per_agent, dim=-1),
        )


class CriticNet(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        n_layers: int,
        chunk_length: int | None = None,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.chunk_length = chunk_length
        self.trunk = build_trunk(input_dim, hidden_dim, n_layers)
        self.gru = _init_gru(nn.GRU(hidden_dim, hidden_dim))
        self.head = ortho_init(nn.Linear(hidden_dim, 1), gain=1.0)

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(batch_size, self.hidden_dim, device=device)

    def forward(
        self, x: torch.Tensor, hidden: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.trunk(x)
        out, h_new = self.gru(feat.unsqueeze(0), hidden.unsqueeze(0))
        out = out.squeeze(0)
        h_new = h_new.squeeze(0)
        return self.head(out).squeeze(-1), h_new

    def forward_seq(
        self, x_seq: torch.Tensor, hidden_init: torch.Tensor
    ) -> torch.Tensor:
        T, B = x_seq.shape[:2]
        feat = self.trunk(x_seq.reshape(T * B, -1)).reshape(T, B, -1)
        gru_out = _gru_chunked(self.gru, feat, hidden_init, self.chunk_length)
        return self.head(gru_out.reshape(T * B, -1)).reshape(T, B)
