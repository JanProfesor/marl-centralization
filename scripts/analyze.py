from __future__ import annotations

import argparse
import csv
import json
import yaml
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple
from scipy import stats
import numpy as np
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))


from src.discovery import PARADIGMS, arch_of, group_dirs, find_run, seed_of, variant_of

METRICS = ["eval/win_rate", "eval/mean_return", "eval/mean_length"]
SHORT = {
    "eval/win_rate": "win_rate",
    "eval/mean_return": "mean_return",
    "eval/mean_length": "mean_length",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Aggregate + stats for a sweep.")
    p.add_argument("--results_dir", required=True)
    p.add_argument("--out_dir", required=True)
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


def _eval_interval_from_runs(runs: Dict[str, Dict[int, Path]]) -> int:
    intervals = set()
    for seed_map in runs.values():
        for rd in seed_map.values():
            cfg = yaml.safe_load((rd / "config.yaml").read_text()) or {}
            intervals.add(int(cfg["train"]["eval_interval"]))
    if len(intervals) > 1:
        print(f"  WARN: mixed eval_intervals across runs: {sorted(intervals)}")
    return min(intervals)


def load_final(run_dir: Path) -> Dict[str, float]:
    data = json.loads((run_dir / "final_eval.json").read_text())
    return {m: float(data[m]) for m in METRICS}


def load_curve(run_dir: Path) -> List[Tuple[int, float]]:
    path = run_dir / "metrics.csv"
    if not path.exists():
        return []
    pts: List[Tuple[int, float]] = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            wr = row.get("eval/win_rate", "")
            if wr not in ("", None):
                pts.append((int(row["step"]), float(wr)))
    return pts


def welch(a: np.ndarray, b: np.ndarray) -> tuple:
    res: Any = stats.ttest_ind(a, b, equal_var=False)
    va, vb, na, nb = a.var(ddof=1), b.var(ddof=1), len(a), len(b)
    den = (va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1)
    df = (va / na + vb / nb) ** 2 / den if den > 0 else float("nan")
    return float(res.statistic), float(res.pvalue), float(df)


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return float((a.mean() - b.mean()) / sp) if sp > 0 else float("nan")


def _variant_color(variant: str) -> str:
    base = {"dtde": "#4C72B0", "ctde": "#55A868", "ctce": "#C44E52"}
    tx = {"dtde": "#1F3D66", "ctde": "#2E6B3D", "ctce": "#7A2B30"}
    head = variant.split("_")[0]
    return tx[head] if variant.endswith("_tx") else base[head]


def plot_bars(agg: Dict[str, Dict[str, np.ndarray]], out: Path) -> None:
    variants = sorted(agg)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, metric in zip(axes, METRICS):
        labels, means, stds, cols = [], [], [], []
        for v in variants:
            vals = agg[v][metric]
            labels.append(v.upper())
            means.append(vals.mean())
            stds.append(vals.std(ddof=1) if len(vals) > 1 else 0.0)
            cols.append(_variant_color(v))
        x = np.arange(len(labels))
        ax.bar(x, means, yerr=stds, capsize=6, color=cols, alpha=0.85)
        for xi, m, s in zip(x, means, stds):
            ax.text(xi, m + s, f"{m:.3f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20)
        ax.set_title(SHORT[metric])
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("final eval (mean +/- std over seeds)", fontsize=13)
    fig.tight_layout()
    fig.savefig(out / "bars.png", dpi=150)
    print(f"  saved {out / 'bars.png'}")


def plot_curves(
    curves: Dict[str, List[List[Tuple[int, float]]]], eval_interval: int, out: Path
) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    for variant in sorted(curves):
        seed_curves = curves[variant]
        if not seed_curves:
            continue
        binned: Dict[int, List[float]] = defaultdict(list)
        for pts in seed_curves:
            for step, wr in pts:
                binned[round(step / eval_interval) * eval_interval].append(wr)
        xs = sorted(binned)
        mean = np.array([np.mean(binned[b]) for b in xs])
        std = np.array(
            [np.std(binned[b], ddof=1) if len(binned[b]) > 1 else 0.0 for b in xs]
        )
        x = np.array(xs) / 1e6
        color = _variant_color(variant)
        ls = "--" if variant.endswith("_tx") else "-"
        ax.plot(x, mean, label=variant.upper(), color=color, lw=2, linestyle=ls)
        ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.18)
    ax.set_xlabel("env steps (millions)")
    ax.set_ylabel("eval win-rate")
    ax.set_title("training win-rate (mean +/- std over seeds)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=150)
    print(f"  saved {out / 'curves.png'}")


def main() -> None:
    args = parse_args()
    results_dir = Path(args.results_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    groups = group_dirs(results_dir)
    if args.groups:
        groups = [g for g in groups if any(s in g.name for s in args.groups)]

    runs: Dict[str, Dict[int, Path]] = defaultdict(dict)
    for group in groups:
        for paradigm in PARADIGMS:
            rd = find_run(group, paradigm)
            if rd is None or not (rd / "final_eval.json").exists():
                continue
            if args.arch and arch_of(rd) != args.arch:
                continue
            runs[variant_of(rd)][seed_of(rd)] = rd

    agg: Dict[str, Dict[str, np.ndarray]] = {}
    curves: Dict[str, List[List[Tuple[int, float]]]] = {}
    seeds_used: Dict[str, List[int]] = {}
    for variant in sorted(runs):
        seed_map = runs[variant]
        if not seed_map:
            continue
        seeds_used[variant] = sorted(seed_map)
        per_metric: Dict[str, List[float]] = {m: [] for m in METRICS}
        curves[variant] = []
        for seed in sorted(seed_map):
            final = load_final(seed_map[seed])
            for m in METRICS:
                per_metric[m].append(final[m])
            curves[variant].append(load_curve(seed_map[seed]))
        agg[variant] = {m: np.array(per_metric[m]) for m in METRICS}

    if not agg:
        print(f"No runs with final_eval.json in {results_dir}.")
        return

    variants = sorted(agg)
    n_per = {v: len(seeds_used[v]) for v in variants}
    print(f"\n{'='*72}")
    print(f"  final eval (pinned seed) over seeds  |  seeds: {seeds_used}")
    print(f"{'='*72}")
    hdr = f"{'variant':<10}" + "".join(f"{SHORT[m]:>22}" for m in METRICS)
    print(hdr)
    print("-" * len(hdr))
    for v in variants:
        row = f"{v.upper():<10}"
        for m in METRICS:
            vals = agg[v][m]
            sd = vals.std(ddof=1) if len(vals) > 1 else 0.0
            row += f"{vals.mean():>10.4f} +/-{sd:>7.4f}"
        print(row)

    print(f"\n{'='*78}")
    print(f"  Pairwise Welch's t-test on eval/win_rate")
    print(f"{'='*78}")
    print(f"{'pair':<24}{'t':>10}{'p':>10}{'df':>8}{'cohen_d':>10}  verdict")
    print("-" * 78)
    ttest_rows = []
    for metric in METRICS:
        for i in range(len(variants)):
            for j in range(i + 1, len(variants)):
                a = agg[variants[i]][metric]
                b = agg[variants[j]][metric]
                if len(a) < 2 or len(b) < 2:
                    continue
                t, pval, df = welch(a, b)
                d = cohens_d(a, b)
                verdict = (
                    "** p<0.01" if pval < 0.01 else "* p<0.05" if pval < 0.05 else "n.s."
                )
                ttest_rows.append(
                    {
                        "metric": SHORT[metric],
                        "pair": f"{variants[i]}_vs_{variants[j]}",
                        "var_a": variants[i],
                        "var_b": variants[j],
                        "n_a": len(a),
                        "n_b": len(b),
                        "t": t,
                        "p": pval,
                        "df": df,
                        "cohen_d": d,
                        "verdict": verdict,
                    }
                )
                if metric == "eval/win_rate":
                    print(
                        f"{variants[i].upper()+' vs '+variants[j].upper():<24}"
                        f"{t:>10.3f}{pval:>10.4f}{df:>8.2f}{d:>10.3f}  {verdict}"
                    )
    print("-" * 78)
    print(f"  n per variant: {n_per}  => low power; n.s. is not proof of equality.\n")

    ttest_path = out / "ttests.csv"
    with open(ttest_path, "w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "metric", "pair", "var_a", "var_b", "n_a", "n_b",
                "t", "p", "df", "cohen_d", "verdict",
            ],
        )
        w.writeheader()
        w.writerows(ttest_rows)
    note = "" if ttest_rows else "  (no pair has n>=2 seeds; single-seed set)"
    print(f"  saved {ttest_path}{note}")

    csv_path = out / "summary.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["variant", "n_seeds"]
            + [f"{SHORT[m]}_mean" for m in METRICS]
            + [f"{SHORT[m]}_std" for m in METRICS]
        )
        for v in variants:
            means = [agg[v][m].mean() for m in METRICS]
            stds = [
                agg[v][m].std(ddof=1) if len(agg[v][m]) > 1 else 0.0 for m in METRICS
            ]
            w.writerow([v, len(agg[v][METRICS[0]])] + means + stds)
    print(f"  saved {csv_path}")

    seeds_path = out / "summary_seeds.csv"
    with open(seeds_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "seed"] + [SHORT[m] for m in METRICS])
        for v in variants:
            for idx, seed in enumerate(seeds_used[v]):
                w.writerow([v, seed] + [float(agg[v][m][idx]) for m in METRICS])
    print(f"  saved {seeds_path}")

    eval_interval = _eval_interval_from_runs(runs)

    plot_bars(agg, out)
    plot_curves(curves, eval_interval, out)


if __name__ == "__main__":
    main()
