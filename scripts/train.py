from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))


from src.config import Config
from src.runner import run_benchmark, seed_everything


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark all paradigms for one seed.")
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--device", required=True)
    p.add_argument("--save_dir", required=True)
    p.add_argument("--use_transformer", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Config.from_yaml(args.config)
    device = torch.device(args.device)
    seed_everything(args.seed)
    run_benchmark(cfg, Path(args.save_dir), args.seed, device, args.use_transformer)


if __name__ == "__main__":
    main()
