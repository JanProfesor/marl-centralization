from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from tqdm import tqdm

from src.algorithms import TRAINERS
from src.buffers.rollout import EpisodeBuffer
from src.config import Config
from src.discovery import PARADIGMS, arch_of, eval_seed, paradigm_of, seed_of
from src.env.parallel import ParallelCollector
from src.env.wrapper import SMACv2Wrapper
from src.utils.logger import MetricsLogger


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _save_rng_state(path: Path, trainer) -> None:
    state = {
        "python_random": random.getstate(),
        "numpy_legacy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "torch_cuda": (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        ),
        "trainer_rng": trainer._rng.bit_generator.state,
    }
    torch.save(state, path / "rng_state.pt")


def _load_rng_state(path: Path, trainer) -> None:
    rng_path = path / "rng_state.pt"
    if not rng_path.exists():
        return
    state = torch.load(rng_path, map_location="cpu", weights_only=False)
    random.setstate(state["python_random"])
    np.random.set_state(state["numpy_legacy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and state.get("torch_cuda") is not None:
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    trainer._rng.bit_generator.state = state["trainer_rng"]


def _find_latest_checkpoint(run_dir: Path) -> Optional[Path]:
    ckpt_root = run_dir / "checkpoints"
    if not ckpt_root.exists():
        return None
    numbered = sorted(
        [d for d in ckpt_root.iterdir() if d.is_dir() and d.name.startswith("step")],
        key=lambda d: int(d.name[4:]),
    )
    return numbered[-1] if numbered else None


def train(
    cfg: Config,
    paradigm: str,
    seed: int,
    device: torch.device,
    save_dir: Path,
    use_transformer: bool,
    resume: Optional[str] = None,
) -> Path:
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "device='cuda' requested but torch.cuda.is_available() is False. "
            "Install a CUDA-enabled PyTorch wheel (uv sync after updating pyproject.toml)."
        )

    seed_everything(seed)

    run_name = f"{paradigm}_seed{seed}"

    env = SMACv2Wrapper(cfg.env)
    trainer_cls = TRAINERS[paradigm]
    trainer = trainer_cls(cfg, env.info, seed, device, use_transformer)

    logger = MetricsLogger(str(save_dir), run_name, paradigm, resume=bool(resume))
    arch = "tx" if use_transformer else "gru"
    cfg.save_yaml(
        logger.run_dir_path / "config.yaml",
        extra={"meta": {"paradigm": paradigm, "arch": arch, "seed": seed}},
    )

    buffer = EpisodeBuffer()
    total_steps = 0
    update_count = 0
    episode_idx = 0
    last_update_step = 0
    last_eval_step = 0
    last_log_step = 0

    if resume:
        resume_dir = Path(resume)
        if not resume_dir.is_absolute():
            resume_dir = save_dir / resume
        ckpt_dir = _find_latest_checkpoint(resume_dir)
        if ckpt_dir is None:
            raise FileNotFoundError(f"No checkpoints found in {resume_dir}")
        state = trainer.load(ckpt_dir)
        _load_rng_state(ckpt_dir, trainer)
        total_steps = state.get("total_steps", 0)
        episode_idx = state.get("episode", 0)
        update_count = state.get("update_count", 0)
        last_update_step = state.get("last_update_step", total_steps)
        last_eval_step = state.get("last_eval_step", total_steps)
        last_log_step = state.get("last_log_step", total_steps)
        print(f"  Resumed  : {ckpt_dir}  (step {total_steps})")

    print(f"\n{'='*60}")
    print(f"  Paradigm : {paradigm.upper()}")
    print(f"  Map      : {cfg.env.map_name}  ({cfg.env.n_units}v{cfg.env.n_enemies})")
    print(
        f"  Agents   : {env.n_agents}  |  obs_dim={env.obs_dim}  |  state_dim={env.state_dim}"
    )
    print(f"  Device   : {device}")
    print(f"  Run name : {run_name}")
    print(f"  Target   : {cfg.train.total_steps:,} steps")
    print(f"  Envs     : {cfg.train.n_envs}")
    print(f"{'='*60}\n")

    collector = None
    if cfg.train.n_envs > 1:
        collector = ParallelCollector(cfg.train.n_envs, cfg, paradigm, use_transformer)
        collector.start(trainer.actor, trainer.critic)

    pbar = tqdm(
        total=cfg.train.total_steps,
        desc=paradigm.upper(),
        unit="step",
        dynamic_ncols=True,
        initial=total_steps,
    )

    while total_steps < cfg.train.total_steps:
        if collector is not None:
            episodes = collector.collect(cfg.train.n_envs)
        else:
            episodes = [trainer.collect_episode(env)]

        step_delta = 0
        for ep in episodes:
            buffer.add(ep)
            total_steps += ep.ep_length
            episode_idx += 1
            step_delta += ep.ep_length
        pbar.update(step_delta)

        if (
            total_steps - last_update_step
            >= cfg.train.episode_length * cfg.train.n_envs
        ):
            last_update_step = total_steps
            update_count += 1
            train_win_rate = buffer.win_rate()
            train_return = buffer.mean_return()
            train_length = buffer.mean_length()
            loss_metrics = trainer.update(buffer)
            buffer.clear()

            if collector is not None:
                collector.sync_weights(trainer.actor, trainer.critic)

            pbar.set_postfix(
                {
                    "win": f"{train_win_rate:.2f}",
                    "ret": f"{train_return:.1f}",
                    "ent": f"{loss_metrics.get('entropy', 0):.3f}",
                }
            )

            if total_steps - last_log_step >= cfg.train.log_interval:
                last_log_step = total_steps
                metrics = {
                    "episode": episode_idx,
                    "update": update_count,
                    "train/win_rate": train_win_rate,
                    "train/mean_return": train_return,
                    "train/mean_length": train_length,
                    **loss_metrics,
                }
                logger.log(total_steps, metrics)

        if total_steps - last_eval_step >= cfg.train.eval_interval:
            last_eval_step = total_steps
            eval_metrics = trainer.evaluate(env, cfg.train.eval_episodes)
            logger.log(total_steps, {"episode": episode_idx, **eval_metrics})
            ckpt_dir = logger.run_dir_path / "checkpoints" / f"step{total_steps}"
            trainer.save(
                ckpt_dir,
                training_state={
                    "episode": episode_idx,
                    "total_steps": total_steps,
                    "update_count": update_count,
                    "last_update_step": last_update_step,
                    "last_eval_step": last_eval_step,
                    "last_log_step": last_log_step,
                },
            )
            _save_rng_state(ckpt_dir, trainer)

    pbar.close()

    final_dir = logger.run_dir_path / "checkpoints" / "final"
    trainer.save(
        final_dir,
        training_state={
            "episode": episode_idx,
            "total_steps": total_steps,
            "update_count": update_count,
            "last_update_step": last_update_step,
            "last_eval_step": last_eval_step,
            "last_log_step": last_log_step,
        },
    )
    _save_rng_state(final_dir, trainer)

    if collector is not None:
        collector.close()
    env.close()
    logger.close()
    print(f"\nResults saved to: {logger.run_dir_path}")
    return logger.run_dir_path


def format_comparison(results: Dict[str, Dict]) -> str:
    keys = ["eval/win_rate", "eval/mean_return", "eval/mean_length"]
    header = f"{'Paradigm':<10}" + "".join(f"  {k:<25}" for k in keys)
    sep = "-" * len(header)
    lines = [sep, header, sep]
    for paradigm, metrics in results.items():
        row = f"{paradigm.upper():<10}"
        for k in keys:
            val = metrics.get(k, float("nan"))
            row += f"  {val:<25.4f}"
        lines.append(row)
    lines.append(sep)
    return "\n".join(lines)


def final_evaluate(
    cfg: Config,
    run_dir: Path,
    device: torch.device,
    n_episodes: Optional[int] = None,
) -> Dict[str, float]:
    paradigm = paradigm_of(run_dir)
    train_seed = seed_of(run_dir)
    n_eps = n_episodes or cfg.train.final_eval_episodes or cfg.train.eval_episodes
    eseed = eval_seed(train_seed)

    print(f"\n  Final eval : {paradigm.upper()}  " f"({n_eps} episodes, seed={eseed})")

    env = SMACv2Wrapper(cfg.env)
    trainer_cls = TRAINERS[paradigm]
    use_transformer = arch_of(run_dir) == "tx"
    trainer = trainer_cls(cfg, env.info, train_seed, device, use_transformer)
    trainer.load(run_dir / "checkpoints" / "final")
    trainer.actor.eval()
    trainer.critic.eval()

    seed_everything(eseed)
    metrics = trainer.evaluate(env, n_eps, progress=True, desc=paradigm)
    env.close()

    out_path = run_dir / "final_eval.json"
    out_path.write_text(
        json.dumps({"episodes": n_eps, "seed": eseed, **metrics}, indent=2)
    )
    print(f"  Saved      : {out_path}")
    for k, v in metrics.items():
        print(f"    {k} = {v:.4f}")
    return metrics


def _load_final_eval(run_dir: Path) -> Dict[str, float]:
    path = run_dir / "final_eval.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Re-run train.py for this run.")
    data = json.loads(path.read_text())
    return {
        k: float(data[k])
        for k in ("eval/win_rate", "eval/mean_return", "eval/mean_length")
    }


def write_comparison(save_dir: Path, results: Dict[str, Dict]) -> None:
    table_str = format_comparison(results)
    print(f"\n{'='*60}")
    print("  BENCHMARK RESULTS")
    print(f"{'='*60}")
    print(table_str)

    (save_dir / "comparison.txt").write_text(table_str)

    csv_path = save_dir / "comparison.csv"
    rows = [{"paradigm": p, **m} for p, m in results.items()]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nReports saved: {save_dir}/comparison.{{txt,csv}}")


def run_benchmark(
    cfg: Config,
    save_dir: Path,
    seed: int,
    device: torch.device,
    use_transformer: bool,
) -> None:
    save_dir.mkdir(parents=True, exist_ok=True)

    all_results: Dict[str, Dict] = {}
    for paradigm in PARADIGMS:
        run_dir = save_dir / f"{paradigm}_seed{seed}"
        final_ckpt = run_dir / "checkpoints" / "final"
        final_eval_json = run_dir / "final_eval.json"

        if final_ckpt.exists() and final_eval_json.exists():
            print(f"\n{'#'*60}")
            print(f"#  SKIP  {paradigm.upper()}  (final_eval.json exists)")
            print(f"{'#'*60}")
            all_results[paradigm] = _load_final_eval(run_dir)
            continue

        print(f"\n{'#'*60}")
        print(f"#  Running  {paradigm.upper()}")
        print(f"{'#'*60}")

        if not final_ckpt.exists():
            resume = run_dir.name if _find_latest_checkpoint(run_dir) else None
            train(cfg, paradigm, seed, device, save_dir, use_transformer, resume=resume)
        else:
            print("  Checkpoint exists, skipping training. Running final eval only.")

        all_results[paradigm] = final_evaluate(cfg, run_dir, device)

    write_comparison(save_dir, all_results)
