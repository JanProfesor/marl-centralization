from __future__ import annotations

import json
import sys
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from src.algorithms.episode import collect_one_episode
from src.algorithms.normalization import ValueNorm
from src.algorithms.ppo import (
    compute_gae_per_agent,
    minibatch_iter,
    ppo_actor_loss,
    ppo_critic_loss,
)
from src.buffers.rollout import EpisodeBuffer, EpisodeData
from src.config import Config
from src.env.wrapper import EnvInfo, SMACv2Wrapper


class BaseTrainer(ABC):
    PARADIGM: str = "base"

    def __init__(
        self,
        cfg: Config,
        env_info: EnvInfo,
        seed: int,
        device: torch.device,
        use_transformer: bool,
    ) -> None:
        self.ppo_cfg = cfg.ppo
        self.train_cfg = cfg.train
        self.seed = seed
        self.device = device
        self.use_transformer = use_transformer
        self._n_agents = env_info.n_agents
        self._obs_dim = env_info.obs_dim
        self._state_dim = env_info.state_dim
        self._n_actions = env_info.n_actions
        self._rng = np.random.default_rng(seed)

        self._build_networks(env_info)
        self.actor = self.actor.to(self.device)
        self.critic = self.critic.to(self.device)
        self.actor_opt = torch.optim.Adam(
            self.actor.parameters(), lr=self.ppo_cfg.lr_actor, eps=self.ppo_cfg.adam_eps
        )
        self.critic_opt = torch.optim.Adam(
            self.critic.parameters(),
            lr=self.ppo_cfg.lr_critic,
            eps=self.ppo_cfg.adam_eps,
        )
        self.value_norm = ValueNorm().to(self.device)

    def _denorm_values(self, values):
        t = torch.as_tensor(np.asarray(values, dtype=np.float32), device=self.device)
        return self.value_norm.denormalize(t).cpu().numpy()

    @abstractmethod
    def _build_networks(self, env_info: EnvInfo) -> None: ...

    @abstractmethod
    def _actor_forward(
        self, sub: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]: ...

    @abstractmethod
    def _critic_forward(self, sub: Dict[str, torch.Tensor]) -> torch.Tensor: ...

    def collect_episode(
        self, env: SMACv2Wrapper, deterministic: bool = False
    ) -> EpisodeData:
        return collect_one_episode(
            env, self.actor, self.critic, self.PARADIGM, self.device, deterministic
        )

    def evaluate(
        self,
        env: SMACv2Wrapper,
        n_episodes: int,
        progress: bool = False,
        desc: str = "eval",
    ) -> Dict[str, float]:
        wins, returns, lengths = [], [], []
        self.actor.eval()
        bar = tqdm(
            range(n_episodes),
            desc=f"  {desc}",
            unit="ep",
            dynamic_ncols=True,
            file=sys.stdout,
            leave=False,
            disable=not progress,
        )
        for _ in bar:
            ep = self.collect_episode(env, deterministic=True)
            wins.append(ep.win)
            returns.append(ep.ep_return)
            lengths.append(ep.ep_length)
            bar.set_postfix(
                {
                    "win": f"{int(np.sum(wins))}/{len(wins)}",
                    "ret": f"{float(np.mean(returns)):.1f}",
                }
            )
        bar.close()
        self.actor.train()
        return {
            "eval/win_rate": float(np.mean(wins)),
            "eval/mean_return": float(np.mean(returns)),
            "eval/mean_length": float(np.mean(lengths)),
        }

    def _build_batch(self, buffer: EpisodeBuffer) -> Dict[str, torch.Tensor]:
        episodes = list(buffer)
        n = self._n_agents
        T_max = max(ep.ep_length for ep in episodes)
        B = len(episodes)

        obs = np.zeros((T_max, B, n, self._obs_dim), dtype=np.float32)
        state = np.zeros((T_max, B, self._state_dim), dtype=np.float32)
        avail = np.zeros((T_max, B, n, self._n_actions), dtype=np.float32)
        actions = np.zeros((T_max, B, n), dtype=np.int64)
        old_logp = np.zeros((T_max, B, n), dtype=np.float32)
        adv = np.zeros((T_max, B, n), dtype=np.float32)
        ret = np.zeros((T_max, B, n), dtype=np.float32)
        alive = np.zeros((T_max, B, n), dtype=np.float32)

        for j, ep in enumerate(episodes):
            T = ep.ep_length
            v_real = self._denorm_values(ep.values)
            if ep.truncated and ep.last_values.size == n:
                last_v = self._denorm_values(ep.last_values)
            else:
                last_v = np.zeros(n, dtype=np.float32)
            ep_adv, ep_ret = compute_gae_per_agent(
                ep.rewards,
                v_real,
                ep.dones,
                last_v,
                self.ppo_cfg.gamma,
                self.ppo_cfg.gae_lambda,
            )
            obs[:T, j] = ep.obs
            state[:T, j] = ep.state
            avail[:T, j] = ep.avail_actions
            actions[:T, j] = ep.actions
            old_logp[:T, j] = ep.log_probs
            adv[:T, j] = ep_adv
            ret[:T, j] = ep_ret
            alive[:T, j] = ep.alive

        d = self.device
        as_t = lambda x, dt: torch.as_tensor(x, dtype=dt, device=d)
        return {
            "obs": as_t(obs, torch.float32),
            "state": as_t(state, torch.float32),
            "avail": as_t(avail, torch.float32),
            "actions": as_t(actions, torch.long),
            "old_logp": as_t(old_logp, torch.float32),
            "adv": as_t(adv, torch.float32),
            "ret": as_t(ret, torch.float32),
            "mask": as_t(alive, torch.float32),
        }

    def update(self, buffer: EpisodeBuffer) -> Dict[str, float]:
        batch = self._build_batch(buffer)
        mask = batch["mask"]
        valid_ret = batch["ret"][mask > 0]
        if valid_ret.numel() > 0:
            self.value_norm.update(valid_ret)
        batch["ret"] = self.value_norm.normalize(batch["ret"])
        adv, m = batch["adv"], mask
        mean = (adv * m).sum() / m.sum().clamp(min=1.0)
        var = ((adv - mean) ** 2 * m).sum() / m.sum().clamp(min=1.0)
        batch["adv"] = (adv - mean) / (var.sqrt() + 1e-8)

        metrics: Dict[str, List[float]] = {}
        for _ in range(self.ppo_cfg.ppo_epochs):
            self._run_epoch(batch, metrics)
        return {k: float(np.mean(v)) for k, v in metrics.items()}

    def _run_epoch(
        self, batch: Dict[str, torch.Tensor], metrics: Dict[str, List[float]]
    ) -> None:
        B = batch["obs"].shape[1]
        for idx in minibatch_iter(B, self.ppo_cfg.num_minibatches, self._rng):
            idx_t = torch.as_tensor(idx, dtype=torch.long, device=self.device)
            sub = {k: v.index_select(1, idx_t) for k, v in batch.items()}
            self._record(metrics, self._actor_step(sub))
            self._record(metrics, self._critic_step(sub))

    def _actor_step(self, sub: Dict[str, torch.Tensor]) -> Dict[str, float]:
        new_logp, entropy = self._actor_forward(sub)
        return self._apply_actor_grad(
            new_logp, sub["old_logp"], sub["adv"], entropy, sub["mask"]
        )

    def _critic_step(self, sub: Dict[str, torch.Tensor]) -> Dict[str, float]:
        new_v = self._critic_forward(sub)
        return self._apply_critic_grad(new_v, sub["ret"], sub["mask"])

    @staticmethod
    def _record(metrics: Dict[str, List[float]], info: Dict[str, float]) -> None:
        for k, v in info.items():
            metrics.setdefault(k, []).append(float(v))

    def _apply_actor_grad(
        self,
        new_logp: torch.Tensor,
        old_logp: torch.Tensor,
        adv: torch.Tensor,
        entropy: torch.Tensor,
        mask: torch.Tensor,
    ) -> Dict[str, float]:
        loss, info = ppo_actor_loss(
            new_logp,
            old_logp,
            adv,
            entropy,
            self.ppo_cfg.clip_eps,
            self.ppo_cfg.entropy_coef,
            mask,
        )
        self.actor_opt.zero_grad()
        loss.backward()
        gn = nn.utils.clip_grad_norm_(
            self.actor.parameters(), self.ppo_cfg.max_grad_norm
        )
        self.actor_opt.step()
        info["actor_grad_norm"] = float(gn)
        return info

    def _apply_critic_grad(
        self,
        new_values: torch.Tensor,
        returns: torch.Tensor,
        mask: torch.Tensor,
    ) -> Dict[str, float]:
        loss, info = ppo_critic_loss(
            new_values, returns, self.ppo_cfg.huber_delta, mask
        )
        self.critic_opt.zero_grad()
        loss.backward()
        gn = nn.utils.clip_grad_norm_(
            self.critic.parameters(), self.ppo_cfg.max_grad_norm
        )
        self.critic_opt.step()
        info["critic_grad_norm"] = float(gn)
        return info

    def save(self, path: Path, training_state: dict | None = None) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.actor.state_dict(), path / "actor.pt")
        torch.save(self.critic.state_dict(), path / "critic.pt")
        torch.save(self.actor_opt.state_dict(), path / "actor_opt.pt")
        torch.save(self.critic_opt.state_dict(), path / "critic_opt.pt")
        torch.save(self.value_norm.state_dict(), path / "value_norm.pt")
        if training_state is not None:
            (path / "training_state.json").write_text(json.dumps(training_state))

    def load(self, path: Path) -> dict:
        path = Path(path)
        self.actor.load_state_dict(
            torch.load(path / "actor.pt", map_location=self.device)
        )
        self.critic.load_state_dict(
            torch.load(path / "critic.pt", map_location=self.device)
        )
        if (path / "actor_opt.pt").exists():
            self.actor_opt.load_state_dict(
                torch.load(path / "actor_opt.pt", map_location=self.device)
            )
        if (path / "critic_opt.pt").exists():
            self.critic_opt.load_state_dict(
                torch.load(path / "critic_opt.pt", map_location=self.device)
            )
        if (path / "value_norm.pt").exists():
            self.value_norm.load_state_dict(
                torch.load(path / "value_norm.pt", map_location=self.device)
            )
        state_file = path / "training_state.json"
        if state_file.exists():
            return json.loads(state_file.read_text())
        return {}
