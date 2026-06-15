from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
from torch.distributions import Categorical

from src.env.wrapper import EntityWidths


def _init_gru(gru: nn.GRU) -> None:
    for name, p in gru.named_parameters():
        if "weight_ih" in name or "weight_hh" in name:
            nn.init.orthogonal_(p)
        elif "bias" in name:
            nn.init.zeros_(p)


def _orth(m: nn.Linear, gain: float = 1.0) -> nn.Linear:
    nn.init.orthogonal_(m.weight, gain=gain)
    nn.init.zeros_(m.bias)
    return m


def _gru_chunked(
    gru: nn.GRU, x: torch.Tensor, h0: torch.Tensor, chunk_length: int
) -> torch.Tensor:
    T = x.shape[0]
    outs = []
    h = h0.unsqueeze(0)
    for s in range(0, T, chunk_length):
        e = min(s + chunk_length, T)
        out, h = gru(x[s:e], h)
        outs.append(out)
        h = h.detach()
    return torch.cat(outs, dim=0)


class TransformerBlock(nn.Module):
    def __init__(self, hidden_dim: int, n_heads: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.attn = nn.MultiheadAttention(
            hidden_dim, n_heads, batch_first=True, bias=True
        )
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.mlp = nn.Sequential(
            _orth(nn.Linear(hidden_dim, hidden_dim), gain=1.41),
            nn.ReLU(),
            _orth(nn.Linear(hidden_dim, hidden_dim)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        h, _ = self.attn(h, h, h, need_weights=False)
        x = x + h
        x = x + self.mlp(self.norm2(x))
        return x


class TransformerEncoder(nn.Module):
    def __init__(self, hidden_dim: int, n_blocks: int, n_heads: int) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            TransformerBlock(hidden_dim, n_heads) for _ in range(n_blocks)
        )
        self.out_norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lead = x.shape[:-2]
        seq, h = x.shape[-2], x.shape[-1]
        flat = x.reshape(-1, seq, h)
        for b in self.blocks:
            flat = b(flat)
        flat = self.out_norm(flat)
        return flat.reshape(*lead, seq, h)


class ActorEntityEncoder(nn.Module):
    def __init__(
        self, entity: EntityWidths, hidden_dim: int, n_blocks: int, n_heads: int
    ) -> None:
        super().__init__()
        self.entity = entity
        self.embed_own = _orth(nn.Linear(entity.nf_own, hidden_dim))
        self.embed_move = _orth(nn.Linear(entity.nf_move, hidden_dim))
        self.embed_ally = _orth(nn.Linear(entity.nf_ally, hidden_dim))
        self.embed_enemy = _orth(nn.Linear(entity.nf_enemy, hidden_dim))
        self.encoder = TransformerEncoder(hidden_dim, n_blocks, n_heads)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        e = self.entity
        i = 0
        move = obs[..., i : i + e.nf_move]
        i += e.nf_move
        enemies = obs[..., i : i + e.n_enemies * e.nf_enemy].reshape(
            *obs.shape[:-1], e.n_enemies, e.nf_enemy
        )
        i += e.n_enemies * e.nf_enemy
        allies = obs[..., i : i + e.n_allies * e.nf_ally].reshape(
            *obs.shape[:-1], e.n_allies, e.nf_ally
        )
        i += e.n_allies * e.nf_ally
        own = obs[..., i : i + e.nf_own]

        own_tok = self.embed_own(own).unsqueeze(-2)
        move_tok = self.embed_move(move).unsqueeze(-2)
        ally_tok = self.embed_ally(allies)
        enemy_tok = self.embed_enemy(enemies)
        tokens = torch.cat([own_tok, move_tok, ally_tok, enemy_tok], dim=-2)
        encoded = self.encoder(tokens)
        return encoded[..., 0, :]


class CriticEntityEncoder(nn.Module):
    def __init__(
        self, entity: EntityWidths, hidden_dim: int, n_blocks: int, n_heads: int
    ) -> None:
        super().__init__()
        self.entity = entity
        self.embed_ally = _orth(nn.Linear(entity.nf_state_ally, hidden_dim))
        self.embed_enemy = _orth(nn.Linear(entity.nf_state_enemy, hidden_dim))
        self.self_marker = nn.Parameter(torch.zeros(hidden_dim))
        self.encoder = TransformerEncoder(hidden_dim, n_blocks, n_heads)

    def forward(self, state: torch.Tensor, agent_id: int) -> torch.Tensor:
        e = self.entity
        allies = state[..., : e.n_state_allies * e.nf_state_ally].reshape(
            *state.shape[:-1], e.n_state_allies, e.nf_state_ally
        )
        enemies_off = e.n_state_allies * e.nf_state_ally
        enemies = state[
            ..., enemies_off : enemies_off + e.n_state_enemies * e.nf_state_enemy
        ].reshape(*state.shape[:-1], e.n_state_enemies, e.nf_state_enemy)

        ally_tok = self.embed_ally(allies).clone()
        enemy_tok = self.embed_enemy(enemies)
        ally_tok[..., agent_id, :] = ally_tok[..., agent_id, :] + self.self_marker
        tokens = torch.cat([ally_tok, enemy_tok], dim=-2)
        encoded = self.encoder(tokens)
        return encoded[..., agent_id, :]


class TransformerActorNet(nn.Module):
    def __init__(
        self,
        entity: EntityWidths,
        n_actions: int,
        hidden_dim: int,
        n_blocks: int,
        n_heads: int,
        chunk_length: int,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.chunk_length = chunk_length
        self.encoder = ActorEntityEncoder(entity, hidden_dim, n_blocks, n_heads)
        self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=1, batch_first=False)
        _init_gru(self.gru)
        self.head = _orth(nn.Linear(hidden_dim, n_actions), gain=0.01)

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(batch_size, self.hidden_dim, device=device)

    @torch.no_grad()
    def act(
        self,
        obs: torch.Tensor,
        avail: torch.Tensor,
        hidden: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.encoder(obs)
        gru_in = z.unsqueeze(0)
        out, h_new = self.gru(gru_in, hidden.unsqueeze(0))
        logits = self.head(out.squeeze(0)) + (avail - 1) * 1e9
        dist = Categorical(logits=logits)
        a = dist.mode if deterministic else dist.sample()
        return a, dist.log_prob(a), h_new.squeeze(0)

    def evaluate(
        self,
        obs_seq: torch.Tensor,
        avail_seq: torch.Tensor,
        actions_seq: torch.Tensor,
        hidden_init: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        T, B = obs_seq.shape[:2]
        z = self.encoder(obs_seq.reshape(T * B, -1)).reshape(T, B, -1)
        gru_out = _gru_chunked(self.gru, z, hidden_init, self.chunk_length)
        logits = self.head(gru_out.reshape(T * B, -1)).reshape(T, B, -1)
        logits = logits + (avail_seq - 1) * 1e9
        dist = Categorical(logits=logits)
        return dist.log_prob(actions_seq), dist.entropy()


class TransformerJointActorNet(nn.Module):
    def __init__(
        self,
        n_agents: int,
        entity: EntityWidths,
        n_actions: int,
        hidden_dim: int,
        n_blocks: int,
        n_heads: int,
        chunk_length: int,
    ) -> None:
        super().__init__()
        self.n_agents = n_agents
        self.hidden_dim = hidden_dim
        self.chunk_length = chunk_length
        self.entity_encoder = ActorEntityEncoder(entity, hidden_dim, n_blocks, n_heads)
        self.cross_agent = TransformerEncoder(hidden_dim, n_blocks, n_heads)
        self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=1, batch_first=False)
        _init_gru(self.gru)
        self.heads = nn.ModuleList(
            _orth(nn.Linear(hidden_dim, n_actions), gain=0.01) for _ in range(n_agents)
        )

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(batch_size * self.n_agents, self.hidden_dim, device=device)

    def _encode_step(self, all_obs: torch.Tensor) -> torch.Tensor:
        z = self.entity_encoder(all_obs)
        z = self.cross_agent(z)
        return z

    @torch.no_grad()
    def act(
        self,
        all_obs: torch.Tensor,
        avail: torch.Tensor,
        hidden: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self._encode_step(all_obs)
        gru_in = z.unsqueeze(0)
        out, h_new = self.gru(gru_in, hidden.unsqueeze(0))
        out = out.squeeze(0)
        actions, log_probs = [], []
        for i, head in enumerate(self.heads):
            logits = head(out[i : i + 1]) + (avail[i : i + 1] - 1) * 1e9
            dist = Categorical(logits=logits)
            a = dist.mode if deterministic else dist.sample()
            actions.append(a.squeeze(0))
            log_probs.append(dist.log_prob(a).squeeze(0))
        return torch.stack(actions), torch.stack(log_probs), h_new.squeeze(0)

    def evaluate(
        self,
        all_obs_seq: torch.Tensor,
        avail_seq: torch.Tensor,
        actions_seq: torch.Tensor,
        hidden_init: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        T, B, n, od = all_obs_seq.shape
        flat = all_obs_seq.reshape(T * B, n, od)
        z = self._encode_step(flat)
        z = z.reshape(T, B * n, -1)
        gru_out = _gru_chunked(self.gru, z, hidden_init, self.chunk_length)
        gru_flat = gru_out.reshape(T * B, n, -1)
        log_probs_per_agent: List[torch.Tensor] = []
        entropies_per_agent: List[torch.Tensor] = []
        for i, head in enumerate(self.heads):
            logits = (
                head(gru_flat[:, i]) + (avail_seq[:, :, i].reshape(T * B, -1) - 1) * 1e9
            )
            dist = Categorical(logits=logits)
            log_probs_per_agent.append(
                dist.log_prob(actions_seq[:, :, i].reshape(T * B)).reshape(T, B)
            )
            entropies_per_agent.append(dist.entropy().reshape(T, B))
        log_probs = torch.stack(log_probs_per_agent, dim=-1)
        entropy = torch.stack(entropies_per_agent, dim=-1)
        return log_probs, entropy


class TransformerASCriticNet(nn.Module):
    def __init__(
        self,
        n_agents: int,
        entity: EntityWidths,
        hidden_dim: int,
        n_blocks: int,
        n_heads: int,
        chunk_length: int,
    ) -> None:
        super().__init__()
        self.n_agents = n_agents
        self.hidden_dim = hidden_dim
        self.chunk_length = chunk_length
        self.encoder = CriticEntityEncoder(entity, hidden_dim, n_blocks, n_heads)
        self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=1, batch_first=False)
        _init_gru(self.gru)
        self.head = _orth(nn.Linear(hidden_dim, 1))

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(batch_size * self.n_agents, self.hidden_dim, device=device)

    def _encode_all(self, state: torch.Tensor) -> torch.Tensor:
        per_agent = []
        for i in range(self.n_agents):
            per_agent.append(self.encoder(state, i))
        return torch.stack(per_agent, dim=-2)

    def forward(
        self, state: torch.Tensor, hidden: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self._encode_all(state)
        gru_in = z.reshape(1, -1, self.hidden_dim)
        out, h_new = self.gru(gru_in, hidden.unsqueeze(0))
        out = out.squeeze(0)
        v = self.head(out).squeeze(-1)
        v = v.reshape(*state.shape[:-1], self.n_agents)
        return v, h_new.squeeze(0)

    def forward_seq(
        self, state: torch.Tensor, hidden_init: torch.Tensor
    ) -> torch.Tensor:
        T, B = state.shape[:2]
        z = self._encode_all(state.reshape(T * B, -1)).reshape(T, B * self.n_agents, -1)
        gru_out = _gru_chunked(self.gru, z, hidden_init, self.chunk_length)
        v = self.head(gru_out.reshape(T * B * self.n_agents, -1)).reshape(
            T, B, self.n_agents
        )
        return v


class TransformerLocalCriticNet(nn.Module):
    def __init__(
        self,
        entity: EntityWidths,
        hidden_dim: int,
        n_blocks: int,
        n_heads: int,
        chunk_length: int,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.chunk_length = chunk_length
        self.encoder = ActorEntityEncoder(entity, hidden_dim, n_blocks, n_heads)
        self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=1, batch_first=False)
        _init_gru(self.gru)
        self.head = _orth(nn.Linear(hidden_dim, 1))

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(batch_size, self.hidden_dim, device=device)

    def forward(
        self, obs: torch.Tensor, hidden: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(obs)
        gru_in = z.unsqueeze(0)
        out, h_new = self.gru(gru_in, hidden.unsqueeze(0))
        return self.head(out.squeeze(0)).squeeze(-1), h_new.squeeze(0)

    def forward_seq(
        self, obs_seq: torch.Tensor, hidden_init: torch.Tensor
    ) -> torch.Tensor:
        T, B = obs_seq.shape[:2]
        z = self.encoder(obs_seq.reshape(T * B, -1)).reshape(T, B, -1)
        gru_out = _gru_chunked(self.gru, z, hidden_init, self.chunk_length)
        return self.head(gru_out.reshape(T * B, -1)).reshape(T, B)
