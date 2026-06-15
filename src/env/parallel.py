from __future__ import annotations

import queue as _queue
import time
from typing import List

import torch
import torch.multiprocessing as mp

from src.algorithms.episode import collect_one_episode
from src.buffers.rollout import EpisodeData
from src.config import Config
from src.env.wrapper import SMACv2Wrapper


def _build_networks(paradigm: str, env_info, cfg, device, use_transformer: bool):
    from src.algorithms.networks import ActorNet, CriticNet, JointActorNet
    from src.algorithms.transformer import (
        TransformerActorNet,
        TransformerASCriticNet,
        TransformerJointActorNet,
        TransformerLocalCriticNet,
    )

    h = cfg.train.hidden_dim
    L = cfg.train.n_layers
    cl = cfg.ppo.recurrent_chunk_length
    nb = cfg.ppo.n_attention_blocks
    nh = cfg.ppo.n_attention_heads

    if paradigm == "ctce":
        if use_transformer:
            actor = TransformerJointActorNet(
                env_info.n_agents, env_info.entity, env_info.n_actions, h, nb, nh, cl
            ).to(device)
        else:
            actor = JointActorNet(
                env_info.n_agents, env_info.obs_dim, env_info.n_actions, h, L, cl
            ).to(device)
    else:
        if use_transformer:
            actor = TransformerActorNet(
                env_info.entity, env_info.n_actions, h, nb, nh, cl
            ).to(device)
        else:
            actor = ActorNet(env_info.obs_dim, env_info.n_actions, h, L, cl).to(device)

    if paradigm == "dtde":
        if use_transformer:
            critic = TransformerLocalCriticNet(env_info.entity, h, nb, nh, cl).to(
                device
            )
        else:
            critic = CriticNet(env_info.obs_dim, h, L, cl).to(device)
    elif use_transformer:
        critic = TransformerASCriticNet(
            env_info.n_agents, env_info.entity, h, nb, nh, cl
        ).to(device)
    else:
        critic = CriticNet(env_info.state_dim + env_info.obs_dim, h, L, cl).to(device)
    return actor, critic


def _worker_loop(
    cfg: Config,
    paradigm: str,
    use_transformer: bool,
    weight_queue: mp.Queue,
    result_queue: mp.Queue,
    worker_id: int = 0,
) -> None:
    time.sleep(worker_id * 3.0)
    device = torch.device("cpu")
    env = SMACv2Wrapper(cfg.env)
    actor, critic = _build_networks(paradigm, env.info, cfg, device, use_transformer)
    actor.eval()
    critic.eval()

    msg = weight_queue.get()
    if msg is None or msg[0] is None:
        env.close()
        return
    actor.load_state_dict(msg[0])
    critic.load_state_dict(msg[1])

    while True:
        latest = None
        while True:
            try:
                latest = weight_queue.get_nowait()
            except _queue.Empty:
                break
        if latest is not None:
            if latest[0] is None:
                env.close()
                return
            actor.load_state_dict(latest[0])
            critic.load_state_dict(latest[1])

        ep = collect_one_episode(
            env, actor, critic, paradigm, device, deterministic=False
        )
        result_queue.put(ep)


class ParallelCollector:
    def __init__(
        self, n_workers: int, cfg: Config, paradigm: str, use_transformer: bool
    ) -> None:
        self.n_workers = n_workers
        ctx = mp.get_context("spawn")
        self._weight_queues: List[mp.Queue] = [
            ctx.Queue(maxsize=2) for _ in range(n_workers)
        ]
        self._result_queue: mp.Queue = ctx.Queue(maxsize=n_workers * 4)
        self._procs = []
        for i in range(n_workers):
            p = ctx.Process(
                target=_worker_loop,
                args=(
                    cfg,
                    paradigm,
                    use_transformer,
                    self._weight_queues[i],
                    self._result_queue,
                    i,
                ),
                daemon=True,
            )
            p.start()
            self._procs.append(p)
        print(f"  Workers  : {n_workers} parallel SC2 environments started")

    def start(self, actor: torch.nn.Module, critic: torch.nn.Module) -> None:
        msg = self._snapshot(actor, critic)
        for q in self._weight_queues:
            q.put(msg)

    def sync_weights(self, actor: torch.nn.Module, critic: torch.nn.Module) -> None:
        msg = self._snapshot(actor, critic)
        for q in self._weight_queues:
            while not q.empty():
                try:
                    q.get_nowait()
                except _queue.Empty:
                    break
            q.put(msg)

    def collect(self, n: int) -> List[EpisodeData]:
        return [self._result_queue.get() for _ in range(n)]

    def close(self) -> None:
        stop = (None, None)
        for q in self._weight_queues:
            try:
                q.get_nowait()
            except _queue.Empty:
                pass
            q.put(stop)
        for p in self._procs:
            p.join(timeout=30)

    @staticmethod
    def _snapshot(actor: torch.nn.Module, critic: torch.nn.Module):
        return (
            {k: v.cpu() for k, v in actor.state_dict().items()},
            {k: v.cpu() for k, v in critic.state_dict().items()},
        )
