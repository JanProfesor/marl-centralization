from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np


@dataclass
class EpisodeData:
    obs: np.ndarray
    state: np.ndarray
    avail_actions: np.ndarray
    actions: np.ndarray
    log_probs: np.ndarray
    values: np.ndarray
    rewards: np.ndarray
    dones: np.ndarray
    alive: np.ndarray
    win: bool
    ep_return: float
    ep_length: int
    truncated: bool = False
    last_values: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.float32)
    )


class EpisodeBuffer:
    def __init__(self) -> None:
        self._episodes: List[EpisodeData] = []

    def add(self, episode: EpisodeData) -> None:
        self._episodes.append(episode)

    def clear(self) -> None:
        self._episodes = []

    def __len__(self) -> int:
        return len(self._episodes)

    def __iter__(self):
        return iter(self._episodes)

    def total_steps(self) -> int:
        return sum(ep.ep_length for ep in self._episodes)

    def win_rate(self) -> float:
        if not self._episodes:
            return 0.0
        return sum(ep.win for ep in self._episodes) / len(self._episodes)

    def mean_return(self) -> float:
        if not self._episodes:
            return 0.0
        return float(np.mean([ep.ep_return for ep in self._episodes]))

    def mean_length(self) -> float:
        if not self._episodes:
            return 0.0
        return float(np.mean([ep.ep_length for ep in self._episodes]))
