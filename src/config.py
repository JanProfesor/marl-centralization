from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import (
    Callable,
    List,
    Mapping,
    Type,
    TypeVar,
    cast,
    get_type_hints,
)

import yaml

T = TypeVar("T")


def _from_dict(cls: Type[T], data: object) -> T:
    if not is_dataclass(cls):
        return cast(T, data)
    ctor = cast(Callable[..., T], cls)
    if data is None:
        return ctor()
    if not isinstance(data, Mapping):
        raise TypeError(
            f"Expected mapping for {cls.__name__}, got {type(data).__name__}"
        )

    hints = get_type_hints(cls)
    init_kwargs: dict[str, object] = {}
    for f in fields(cls):
        if f.name not in data:
            continue
        v = data[f.name]
        ftype = hints.get(f.name, f.type)
        if is_dataclass(ftype):
            v = _from_dict(cast(type, ftype), v)
        init_kwargs[f.name] = v
    return ctor(**init_kwargs)


@dataclass
class TeamGenConfig:
    dist_type: str
    unit_types: List[str]
    exception_unit_types: List[str]
    weights: List[float]
    observe: bool


@dataclass
class StartPositionConfig:
    dist_type: str
    p: float
    n_enemies: int
    map_x: int
    map_y: int


@dataclass
class EnvConfig:
    map_name: str
    n_units: int
    n_enemies: int
    team_gen: TeamGenConfig
    start_positions: StartPositionConfig
    obs_own_pos: bool
    use_unit_ranges: bool
    conic_fov: bool
    min_attack_range: int
    step_mul: int
    debug: bool


@dataclass
class PPOConfig:
    lr_actor: float
    lr_critic: float
    gamma: float
    gae_lambda: float
    clip_eps: float
    entropy_coef: float
    huber_delta: float
    adam_eps: float
    max_grad_norm: float
    ppo_epochs: int
    num_minibatches: int
    recurrent_chunk_length: int
    n_attention_blocks: int
    n_attention_heads: int


@dataclass
class TrainConfig:
    total_steps: int
    episode_length: int
    hidden_dim: int
    n_layers: int
    log_interval: int
    eval_interval: int
    eval_episodes: int
    final_eval_episodes: int
    n_envs: int


@dataclass
class Config:
    env: EnvConfig
    ppo: PPOConfig
    train: TrainConfig

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        with open(path) as f:
            raw = yaml.safe_load(f)
        return _from_dict(cls, raw or {})

    def to_dict(self) -> dict:
        import dataclasses

        return dataclasses.asdict(self)

    def save_yaml(self, path: str | Path, extra: dict | None = None) -> None:
        data = self.to_dict()
        if extra:
            data.update(extra)
        with open(path, "w") as f:
            yaml.dump(data, f, default_flow_style=False, sort_keys=False)
