from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from smacv2.env.starcraft2.wrapper import StarCraftCapabilityEnvWrapper

from src.config import EnvConfig


@dataclass(frozen=True)
class EntityWidths:
    nf_move: int
    n_enemies: int
    nf_enemy: int
    n_allies: int
    nf_ally: int
    nf_own: int
    n_state_allies: int
    nf_state_ally: int
    n_state_enemies: int
    nf_state_enemy: int


@dataclass(frozen=True)
class EnvInfo:
    n_agents: int
    n_actions: int
    obs_dim: int
    state_dim: int
    episode_limit: int
    entity: EntityWidths


class SMACv2Wrapper:
    def __init__(self, cfg: EnvConfig) -> None:
        distribution_config = {
            "n_units": cfg.n_units,
            "n_enemies": cfg.n_enemies,
            "team_gen": {
                "dist_type": cfg.team_gen.dist_type,
                "unit_types": cfg.team_gen.unit_types,
                "exception_unit_types": cfg.team_gen.exception_unit_types,
                "weights": cfg.team_gen.weights,
                "observe": cfg.team_gen.observe,
            },
            "start_positions": {
                "dist_type": cfg.start_positions.dist_type,
                "p": cfg.start_positions.p,
                "n_enemies": cfg.start_positions.n_enemies,
                "map_x": cfg.start_positions.map_x,
                "map_y": cfg.start_positions.map_y,
            },
        }
        self._env = StarCraftCapabilityEnvWrapper(
            capability_config=distribution_config,
            map_name=cfg.map_name,
            debug=cfg.debug,
            conic_fov=cfg.conic_fov,
            obs_own_pos=cfg.obs_own_pos,
            use_unit_ranges=cfg.use_unit_ranges,
            min_attack_range=cfg.min_attack_range,
            step_mul=cfg.step_mul,
        )
        raw = self._env.get_env_info()
        inner = self._env.env
        n_enemies_obs, nf_enemy_obs = inner.get_obs_enemy_feats_size()
        n_allies_obs, nf_ally_obs = inner.get_obs_ally_feats_size()
        state_dict_template = {
            "allies": (raw["n_agents"], 7),
            "enemies": (n_enemies_obs, 6),
        }
        entity = EntityWidths(
            nf_move=inner.get_obs_move_feats_size(),
            n_enemies=n_enemies_obs,
            nf_enemy=nf_enemy_obs,
            n_allies=n_allies_obs,
            nf_ally=nf_ally_obs,
            nf_own=inner.get_obs_own_feats_size(),
            n_state_allies=state_dict_template["allies"][0],
            nf_state_ally=state_dict_template["allies"][1],
            n_state_enemies=state_dict_template["enemies"][0],
            nf_state_enemy=state_dict_template["enemies"][1],
        )
        self.info = EnvInfo(
            n_agents=raw["n_agents"],
            n_actions=raw["n_actions"],
            obs_dim=raw["obs_shape"],
            state_dim=raw["state_shape"],
            episode_limit=raw["episode_limit"],
            entity=entity,
        )
        self._step_count = 0

    def reset(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        self._env.reset()
        self._step_count = 0
        return self._observe()

    def step(
        self, actions: List[int]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, bool, bool, Dict]:
        reward, terminated_smac, info = self._env.step(actions)
        self._step_count += 1
        obs, state, avail = self._observe()

        if not terminated_smac:
            return obs, state, avail, float(reward), False, False, dict(info)

        truncated = self._step_count >= self.info.episode_limit and not info.get(
            "battle_won", False
        )
        terminated = not truncated
        return obs, state, avail, float(reward), terminated, truncated, dict(info)

    def close(self) -> None:
        self._env.close()

    @property
    def n_agents(self) -> int:
        return self.info.n_agents

    @property
    def n_actions(self) -> int:
        return self.info.n_actions

    @property
    def obs_dim(self) -> int:
        return self.info.obs_dim

    @property
    def state_dim(self) -> int:
        return self.info.state_dim

    def alive(self) -> np.ndarray:
        agents = self._env.env.agents
        return np.array(
            [float(agents[i].health > 0) for i in range(self.n_agents)],
            dtype=np.float32,
        )

    def _observe(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        obs = np.array(self._env.get_obs(), dtype=np.float32)
        state = np.array(self._env.get_state(), dtype=np.float32)
        avail = np.array(
            [self._env.get_avail_agent_actions(i) for i in range(self.n_agents)],
            dtype=np.float32,
        )
        return obs, state, avail
