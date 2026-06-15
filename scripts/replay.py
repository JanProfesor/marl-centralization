from __future__ import annotations

import argparse
import sys
from pathlib import Path
import numpy as np
import torch
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))


from src.algorithms import TRAINERS
from src.config import Config
from src.discovery import arch_of, eval_seed, paradigm_of, seed_of
from src.env.wrapper import SMACv2Wrapper
from src.runner import seed_everything


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Replay-record a trained policy.")
    p.add_argument(
        "--run_dir",
        required=True,
        help="Path to single run, e.g. results/bench_seed1/ctde_seed1.",
    )
    p.add_argument("--out_dir", required=True, help="Where to write .SC2Replay files.")
    p.add_argument("--episodes", type=int, required=True)
    p.add_argument("--device", required=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    cfg = Config.from_yaml(run_dir / "config.yaml")
    device = torch.device(args.device)

    paradigm = paradigm_of(run_dir)
    train_seed = seed_of(run_dir)
    seed = eval_seed(train_seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{paradigm}_seed{train_seed}"

    print(f"\n  Run dir  : {run_dir}")
    print(f"  Paradigm : {paradigm}")
    print(f"  Eval seed: {seed}  (matches final_eval)")
    print(f"  Episodes : {args.episodes}")
    print(f"  Replays  : {out_dir}/{prefix}_*.SC2Replay\n")

    env = SMACv2Wrapper(cfg.env)
    inner = env._env.env
    inner.replay_dir = str(out_dir)
    inner.replay_prefix = prefix

    use_transformer = arch_of(run_dir) == "tx"
    trainer = TRAINERS[paradigm](cfg, env.info, train_seed, device, use_transformer)
    trainer.load(run_dir / "checkpoints" / "final")
    trainer.actor.eval()
    trainer.critic.eval()

    seed_everything(seed)
    wins, returns = 0, []
    pbar = tqdm(
        range(args.episodes),
        desc=f"  {paradigm}",
        unit="ep",
        dynamic_ncols=True,
        file=sys.stdout,
    )
    for _ in pbar:
        data = trainer.collect_episode(env, deterministic=True)
        wins += int(data.win)
        returns.append(data.ep_return)
        pbar.set_postfix(
            {
                "win": f"{wins}/{len(returns)}",
                "ret": f"{float(np.mean(returns)):.1f}",
                "len": data.ep_length,
            }
        )
    pbar.close()

    inner.save_replay()
    env.close()

    print(f"\n  Win rate : {wins}/{args.episodes}")
    print(f"  Mean ret : {float(np.mean(returns)):.2f}")
    print("\nOpen in Windows SC2 client (Battle.net) -> Replays -> Browse.")


if __name__ == "__main__":
    main()
