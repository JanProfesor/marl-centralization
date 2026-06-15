from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.config import Config
from src.discovery import arch_of, paradigm_of, seed_of
from src.runner import _find_latest_checkpoint, final_evaluate, train


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Pick the best finished run (by final-eval metric) for an arch "
        "and continue training it to a larger step budget, in a NEW save_dir so "
        "the original benchmark runs stay intact."
    )
    p.add_argument("--results", required=True, help="results/ root to scan for the best run")
    p.add_argument("--arch", default="gru", choices=("gru", "tx"))
    p.add_argument("--config", required=True, help="hyperparam config (must match arch)")
    p.add_argument("--device", required=True)
    p.add_argument("--save_dir", required=True, help="NEW parent dir for the continued run")
    p.add_argument("--total_steps", type=int, required=True)
    p.add_argument("--metric", default="eval/win_rate")
    return p.parse_args()


def pick_best(results: Path, arch: str, metric: str) -> Path:
    best_dir: Path | None = None
    best_val = float("-inf")
    for cfg_path in sorted(results.glob("*/*/config.yaml")):
        run_dir = cfg_path.parent
        if not (run_dir / "final_eval.json").exists() or arch_of(run_dir) != arch:
            continue
        val = json.loads((run_dir / "final_eval.json").read_text()).get(metric)
        if val is None:
            continue
        print(f"  {run_dir}  {metric}={float(val):.4f}")
        if float(val) > best_val:
            best_val, best_dir = float(val), run_dir
    if best_dir is None:
        print(f"ERROR: no {arch} runs with final_eval.json under {results}", file=sys.stderr)
        sys.exit(1)
    print(f"  -> BEST {arch}: {best_dir}  {metric}={best_val:.4f}")
    return best_dir


def _ckpt_steps(ckpt_dir: Path) -> int:
    return int(json.loads((ckpt_dir / "training_state.json").read_text())["total_steps"])


def main() -> None:
    args = parse_args()
    results = Path(args.results)
    save_dir = Path(args.save_dir)
    device = torch.device(args.device)

    cfg = Config.from_yaml(args.config)
    cfg.train.total_steps = args.total_steps

    src = pick_best(results, args.arch, args.metric)
    paradigm = paradigm_of(src)
    seed = seed_of(src)
    use_transformer = arch_of(src) == "tx"
    run_name = f"{paradigm}_seed{seed}"
    dest = save_dir / run_name

    print(f"\n{'='*60}")
    print("  CONTINUE BEST")
    print(f"  Source   : {src}")
    print(f"  Dest     : {dest}")
    print(f"  Paradigm : {paradigm.upper()}  arch={'tx' if use_transformer else 'gru'}  seed={seed}")
    print(f"  Target   : {args.total_steps:,} steps")
    print(f"{'='*60}\n")

    # Seed the new dir from the source's end state, unless a checkpoint already
    # lives here (idempotent re-run / crash recovery -> just resume).
    if _find_latest_checkpoint(dest) is None:
        src_final = src / "checkpoints" / "final"
        src_ckpt = src_final if src_final.exists() else _find_latest_checkpoint(src)
        if src_ckpt is None:
            print(f"ERROR: no checkpoints found in {src}", file=sys.stderr)
            sys.exit(1)
        tot = _ckpt_steps(src_ckpt)
        if tot >= args.total_steps:
            print(f"  Source already at {tot:,} >= target; nothing to do.")
            return
        (dest / "checkpoints").mkdir(parents=True, exist_ok=True)
        # _find_latest_checkpoint only sees step* dirs, so name it step<tot>.
        shutil.copytree(src_ckpt, dest / "checkpoints" / f"step{tot}")
        for fname in ("config.yaml", "metrics.csv"):
            if (src / fname).exists():
                shutil.copy2(src / fname, dest / fname)
        print(f"  Seeded   : {dest} from {src_ckpt} (step {tot:,})\n")

    # train() reseeds internally, then resume-loads RNG state from the checkpoint.
    train(cfg, paradigm, seed, device, save_dir, use_transformer, resume=run_name)
    final_evaluate(cfg, dest, device)


if __name__ == "__main__":
    main()
