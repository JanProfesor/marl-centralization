from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import yaml

PARADIGMS: Tuple[str, ...] = ("dtde", "ctde", "ctce")
ARCHS: Tuple[str, ...] = ("gru", "tx")
EVAL_SEED_OFFSET = 100_000


def eval_seed(train_seed: int) -> int:
    return train_seed + EVAL_SEED_OFFSET


def _read_cfg(run_dir: Path) -> dict:
    p = run_dir / "config.yaml"
    if not p.exists():
        return {}
    with open(p) as f:
        return yaml.safe_load(f) or {}


def seed_of(run_dir: Path) -> int:
    cfg = _read_cfg(run_dir)
    meta = cfg.get("meta", {})
    if "seed" in meta:
        return int(meta["seed"])
    if "train" in cfg and "seed" in cfg["train"]:
        return int(cfg["train"]["seed"])
    raise FileNotFoundError(f"no seed in config.yaml of {run_dir}")


def paradigm_of(run_dir: Path) -> str:
    cfg = _read_cfg(run_dir)
    meta = cfg.get("meta", {})
    if "paradigm" in meta:
        return str(meta["paradigm"])
    legacy = run_dir.name.split("_")[0]
    if legacy in PARADIGMS:
        return legacy
    raise FileNotFoundError(
        f"cannot determine paradigm for {run_dir}: missing meta.paradigm "
        f"in config.yaml and dir name does not start with a known paradigm"
    )


def arch_of(run_dir: Path) -> str:
    meta = _read_cfg(run_dir).get("meta", {})
    return str(meta.get("arch", "gru"))


def variant_of(run_dir: Path) -> str:
    p, a = paradigm_of(run_dir), arch_of(run_dir)
    return f"{p}_{a}" if a == "tx" else p


def group_dirs(results_dir: Path) -> List[Path]:
    return sorted(
        d
        for d in results_dir.iterdir()
        if d.is_dir()
        and any((c / "config.yaml").exists() for c in d.iterdir() if c.is_dir())
    )


def _run_dirs(group_dir: Path) -> List[Path]:
    return sorted(
        d for d in group_dir.iterdir() if d.is_dir() and (d / "config.yaml").exists()
    )


def find_run(group_dir: Path, paradigm: str) -> Optional[Path]:
    for d in _run_dirs(group_dir):
        if paradigm_of(d) == paradigm:
            return d
    return None


def has_final(run_dir: Path) -> bool:
    return (run_dir / "checkpoints" / "final").exists()
