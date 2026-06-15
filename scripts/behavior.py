from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List
import numpy as np
import torch
from tqdm import tqdm
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))


from src.algorithms import TRAINERS
from src.config import Config
from src.discovery import (
    PARADIGMS,
    arch_of,
    eval_seed,
    find_run,
    group_dirs,
    has_final,
    paradigm_of,
    seed_of,
    variant_of,
)
from src.env.wrapper import SMACv2Wrapper
from src.runner import seed_everything

ATTACK_BASE = 6
MOVE_DELTA = {2: (0.0, 1.0), 3: (0.0, -1.0), 4: (1.0, 0.0), 5: (-1.0, 0.0)}
METRIC_KEYS = [
    # good / neutral tactics
    "focus_fire",
    "lowhp_target",
    # poor tactics (higher = worse; "moves that lead to losing")
    "passive",  # in range but did not attack (moved or stopped instead)
    "flee_when_healthy",
    "overcommit",
    "target_switch",
    # rates / distances
    "attack_rate",
    "move_rate",
    "wounded_retreat",
    "engage_dist",
    "ally_spread",
]

HP_LOW_FRACTION = 0.5


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Tactical behavior analysis.")
    p.add_argument("--results_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--episodes", type=int, required=True)
    p.add_argument("--device", required=True)
    p.add_argument(
        "--groups",
        nargs="*",
        default=None,
        help="only scan group dirs whose name contains one of these substrings",
    )
    p.add_argument(
        "--arch",
        default=None,
        choices=("gru", "tx"),
        help="only include runs of this architecture",
    )
    return p.parse_args()


def _alive(unit) -> bool:
    return getattr(unit, "health", 0) > 0


def _pos(unit):
    return float(unit.pos.x), float(unit.pos.y)


def _step_metrics(
    inner,
    acts,
    avail,
    medivac_ids,
    n_enemies,
    acc: Dict[str, List[float]],
    prev_target: Dict[int, int],
) -> None:
    agents, enemies = inner.agents, inner.enemies
    combat = [
        a
        for a in range(len(agents))
        if a in agents and _alive(agents[a]) and a not in medivac_ids
    ]

    attackers, targets = [], []
    can_attack_n = passive_n = n_attack = n_move = n_dec = 0
    wounded_threat_n = wounded_retreat_n = 0
    healthy_threat_n = flee_healthy_n = 0

    for a in combat:
        act = int(acts[a])
        n_dec += 1
        in_range = [
            j
            for j in range(n_enemies)
            if avail[a, ATTACK_BASE + j] > 0 and j in enemies and _alive(enemies[j])
        ]

        if act >= ATTACK_BASE:
            n_attack += 1
            tgt = act - ATTACK_BASE
            if tgt in enemies and _alive(enemies[tgt]):
                attackers.append(a)
                targets.append(tgt)
        elif act in MOVE_DELTA:
            n_move += 1

        if in_range:
            can_attack_n += 1
            if act < ATTACK_BASE:  # in range but did not attack (moved or stopped)
                passive_n += 1

            unit = agents[a]
            hp_max = getattr(unit, "health_max", 0)
            hp_frac = unit.health / hp_max if hp_max > 0 else 1.0
            # does this move step take the unit away from its nearest in-range foe?
            moves_away = False
            if act in MOVE_DELTA:
                ax, ay = _pos(unit)
                near = min(
                    in_range, key=lambda j: math.dist((ax, ay), _pos(enemies[j]))
                )
                ex, ey = _pos(enemies[near])
                dx, dy = MOVE_DELTA[act]
                moves_away = dx * (ex - ax) + dy * (ey - ay) < 0
            if hp_frac < HP_LOW_FRACTION:
                wounded_threat_n += 1
                if moves_away:  # good: pull a damaged unit out of fire
                    wounded_retreat_n += 1
            else:
                healthy_threat_n += 1
                if moves_away:  # poor: a healthy unit fleeing instead of fighting
                    flee_healthy_n += 1

    if len(attackers) >= 2:
        acc["focus_fire"].append(max(Counter(targets).values()) / len(attackers))

    attackers_on = Counter(targets)
    for a, tgt in zip(attackers, targets):
        in_range = [
            j
            for j in range(n_enemies)
            if avail[a, ATTACK_BASE + j] > 0 and j in enemies and _alive(enemies[j])
        ]
        if len(in_range) >= 2:
            min_hp = min(enemies[j].health for j in in_range)
            acc["lowhp_target"].append(
                1.0 if enemies[tgt].health <= min_hp + 1e-6 else 0.0
            )
        acc["engage_dist"].append(math.dist(_pos(agents[a]), _pos(enemies[tgt])))

        # overcommit: pile (>=3 allies) onto one target while another in-range
        # enemy is left entirely unattacked -> wasted concentration.
        free_in_range = any(attackers_on.get(j, 0) == 0 for j in in_range)
        acc["overcommit"].append(
            1.0 if attackers_on[tgt] >= 3 and free_in_range else 0.0
        )

        # target_switch: a repeat attacker abandons last step's target while it
        # is still alive -> breaks focus and wastes weapon progress.
        prev = prev_target.get(a)
        if prev is not None and prev in enemies and _alive(enemies[prev]):
            acc["target_switch"].append(1.0 if prev != tgt else 0.0)

    # remember this step's targets so the next step can detect switches
    prev_target.clear()
    prev_target.update(dict(zip(attackers, targets)))

    living = [a for a in range(len(agents)) if a in agents and _alive(agents[a])]
    if len(living) >= 2:
        acc["ally_spread"].append(
            float(
                np.mean(
                    [
                        math.dist(_pos(agents[i]), _pos(agents[j]))
                        for ii, i in enumerate(living)
                        for j in living[ii + 1 :]
                    ]
                )
            )
        )

    if can_attack_n:
        acc["passive"].append(passive_n / can_attack_n)
    if healthy_threat_n:
        acc["flee_when_healthy"].append(flee_healthy_n / healthy_threat_n)
    if wounded_threat_n:
        acc["wounded_retreat"].append(wounded_retreat_n / wounded_threat_n)
    if n_dec:
        acc["attack_rate"].append(n_attack / n_dec)
        acc["move_rate"].append(n_move / n_dec)


def run_episodes(
    run_dir: Path, episodes: int, device: torch.device
) -> Dict[str, float]:
    cfg = Config.from_yaml(run_dir / "config.yaml")
    train_seed = seed_of(run_dir)
    seed = eval_seed(train_seed)
    n_enemies = cfg.env.n_enemies

    env = SMACv2Wrapper(cfg.env)
    inner = env._env.env
    paradigm = paradigm_of(run_dir)
    use_transformer = arch_of(run_dir) == "tx"
    trainer = TRAINERS[paradigm](cfg, env.info, train_seed, device, use_transformer)
    trainer.load(run_dir / "checkpoints" / "final")
    trainer.actor.eval()

    seed_everything(seed)
    dev = device
    n_agents = env.n_agents
    ep_means: Dict[str, List[float]] = defaultdict(list)

    pbar = tqdm(
        range(episodes),
        desc=f"  {paradigm}",
        unit="ep",
        dynamic_ncols=True,
        leave=False,
        file=sys.stdout,
    )
    for _ in pbar:
        obs, _, avail = env.reset()
        medivac_id = getattr(inner, "medivac_id", None)
        medivac_ids = (
            {
                a
                for a, u in inner.agents.items()
                if getattr(u, "unit_type", None) == medivac_id
            }
            if medivac_id
            else set()
        )
        actor_h = trainer.actor.init_hidden(1 if paradigm == "ctce" else n_agents, dev)
        step_acc: Dict[str, List[float]] = defaultdict(list)
        prev_target: Dict[int, int] = {}  # agent -> enemy idx, last attack step
        while True:
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=dev)
            avail_t = torch.as_tensor(avail, dtype=torch.float32, device=dev)
            with torch.no_grad():
                actions, _, actor_h = trainer.actor.act(
                    obs_t, avail_t, actor_h, deterministic=True
                )
            acts = actions.cpu().numpy().reshape(-1)
            _step_metrics(
                inner, acts, avail, medivac_ids, n_enemies, step_acc, prev_target
            )
            obs, _, avail, _, term, trunc, _ = env.step(acts.tolist())
            if term or trunc:
                break
        for k, v in step_acc.items():
            if v:
                ep_means[k].append(float(np.mean(v)))
        pbar.set_postfix(
            {
                k: f"{np.mean(ep_means[k]):.2f}"
                for k in ("focus_fire", "attack_rate")
                if ep_means[k]
            }
        )

    pbar.close()
    env.close()
    return {
        k: float(np.mean(ep_means[k])) if ep_means[k] else float("nan")
        for k in METRIC_KEYS
    }


def main() -> None:
    args = parse_args()
    results_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    groups = group_dirs(results_dir)
    if args.groups:
        groups = [g for g in groups if any(s in g.name for s in args.groups)]

    pooled: Dict[str, List[Dict[str, float]]] = defaultdict(list)
    seeds_by_variant: Dict[str, List[int]] = defaultdict(list)
    for group in groups:
        for paradigm in PARADIGMS:
            rd = find_run(group, paradigm)
            if rd is None or not has_final(rd):
                continue
            if args.arch and arch_of(rd) != args.arch:
                continue
            variant = variant_of(rd)
            print(
                f"  {group.name}/{rd.name} [{variant}]: {args.episodes} episodes ..."
            )
            pooled[variant].append(run_episodes(rd, args.episodes, device))
            seeds_by_variant[variant].append(seed_of(rd))

    if not pooled:
        print("No runs found.")
        return
    variants = sorted(pooled)

    print(f"\n{'='*96}")
    print(f"  tactical behavior (mean over seeds; {args.episodes} eps/run)")
    print(f"{'='*96}")
    hdr = f"{'variant':<10}" + "".join(f"{k:>13}" for k in METRIC_KEYS)
    print(hdr)
    print("-" * len(hdr))
    agg: Dict[str, Dict[str, float]] = {}
    for v in variants:
        agg[v] = {k: float(np.nanmean([r[k] for r in pooled[v]])) for k in METRIC_KEYS}
        print(f"{v.upper():<10}" + "".join(f"{agg[v][k]:>13.3f}" for k in METRIC_KEYS))
    print("-" * len(hdr))

    csv_path = out_dir / "behavior.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["variant", "n_seeds"]
            + [f"{k}_mean" for k in METRIC_KEYS]
            + [f"{k}_std" for k in METRIC_KEYS]
        )
        for v in variants:
            n = len(pooled[v])
            means = [agg[v][k] for k in METRIC_KEYS]
            stds = [
                float(np.nanstd([r[k] for r in pooled[v]], ddof=1)) if n > 1 else 0.0
                for k in METRIC_KEYS
            ]
            w.writerow([v, n] + means + stds)
    print(f"\n  saved {csv_path}")

    seeds_path = out_dir / "behavior_seeds.csv"
    with open(seeds_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "seed"] + METRIC_KEYS)
        for v in variants:
            for seed, r in zip(seeds_by_variant[v], pooled[v]):
                w.writerow([v, seed] + [r[k] for k in METRIC_KEYS])
    print(f"  saved {seeds_path}")

    # All metrics are plotted: ratio-valued ones share a [0,1] axis (left panel),
    # distance-valued ones (different scale) get their own axis (right panel).
    ratio_keys = [
        "focus_fire",
        "lowhp_target",
        "passive",
        "flee_when_healthy",
        "overcommit",
        "target_switch",
        "attack_rate",
        "move_rate",
        "wounded_retreat",
    ]
    dist_keys = ["engage_dist", "ally_spread"]
    base_colors = {"dtde": "#4C72B0", "ctde": "#55A868", "ctce": "#C44E52"}
    tx_colors = {"dtde": "#1F3D66", "ctde": "#2E6B3D", "ctce": "#7A2B30"}

    def _grouped_bars(axis, keys):
        xx = np.arange(len(keys))
        wbar = 0.8 / len(variants)
        for i, v in enumerate(variants):
            base = v.split("_")[0]
            color = tx_colors[base] if v.endswith("_tx") else base_colors[base]
            axis.bar(
                xx + i * wbar,
                [agg[v][k] for k in keys],
                wbar,
                label=v.upper(),
                color=color,
                alpha=0.85,
            )
        axis.set_xticks(xx + wbar * (len(variants) - 1) / 2)
        axis.set_xticklabels(keys, rotation=20)
        axis.grid(axis="y", alpha=0.3)

    fig, (ax, ax2) = plt.subplots(
        1, 2, figsize=(15, 5),
        gridspec_kw={"width_ratios": [len(ratio_keys), len(dist_keys)]},
    )
    _grouped_bars(ax, ratio_keys)
    ax.set_ylabel("ratio")
    ax.set_title("ratio metrics")
    ax.legend()
    _grouped_bars(ax2, dist_keys)
    ax2.set_ylabel("distance (map units)")
    ax2.set_title("distance metrics")
    fig.suptitle("tactical behavior by paradigm x arch")
    fig.tight_layout()
    fig.savefig(out_dir / "behavior.png", dpi=150)
    print(f"  saved {out_dir / 'behavior.png'}")


if __name__ == "__main__":
    main()
