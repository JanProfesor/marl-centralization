# MARL Paradigm Benchmark on SMACv2

Reproducible benchmark comparing three multi-agent reinforcement learning paradigms on [SMACv2](https://github.com/oxwhirl/smacv2). The goal is to isolate how the **degree of centralization** affects win rate, sample efficiency, training stability, and coordination behavior — holding the algorithm and all hyperparameters fixed so the only variable is information access.

Two architecture phases:

1. **GRU MAPPO** — recurrent per-agent policy + Agent-Specific (AS) critic, paper-faithful baseline
2. **Entity Transformer + GRU** — per-entity-type tokenization of each agent's observation (own / move / per-ally / per-enemy tokens), self-attention encoder, then per-agent GRU temporal memory and per-agent action heads (inspired by [MAT, arXiv:2205.14953](https://arxiv.org/abs/2205.14953)). Applied to all three paradigms: DTDE attends over its own visible entities, CTDE attends over visible entities for the actor and over global-state entities for the AS critic, and CTCE adds a second cross-agent attention layer over the per-agent summaries.

## Paradigms

| Paradigm                                                 | Actor input         | Critic input        | Execution     | Algorithm |
| -------------------------------------------------------- | ------------------- | ------------------- | ------------- | --------- |
| **DTDE** — Decentralized Training & Execution            | Local obs `o_i`     | Local obs `o_i`     | Decentralized | IPPO      |
| **CTDE** — Centralized Training, Decentralized Execution | Local obs `o_i`     | AS state `[s, o_i]` | Decentralized | MAPPO     |
| **CTCE** — Centralized Training & Execution              | All obs `[o_0…o_n]` | AS state `[s, o_i]` | Centralized   | Joint PPO |

CTDE/CTCE use the **Agent-Specific (AS) global state** critic from MAPPO Table 7: per-agent value `V_i = V([s, o_i])`, not a single shared scalar. Matches the on-policy reference implementation.

The gaps between paradigms answer two questions:

- **CTDE − DTDE**: value of a centralized critic during training alone
- **CTCE − CTDE**: additional value of execution-time joint observation

## Hyperparameters (MAPPO)

PPO settings follow the official MAPPO SMACv2 reference ([marlbenchmark/on-policy](https://github.com/marlbenchmark/on-policy/blob/main/onpolicy/scripts/train_smacv2_scripts/train_terran_10v10.sh)) and [Yu et al. 2021 (arXiv:2103.01955)](https://arxiv.org/abs/2103.01955), Tables 7/10/17, applied identically to all paradigms:

| Parameter                 | Value  | Source                                                       |
| ------------------------- | ------ | ------------------------------------------------------------ |
| `lr_actor`/`lr_critic`    | 5e-4   | Table 17                                                     |
| `ppo_epochs`              | 5      | on-policy `train_terran_10v10.sh`                            |
| `num_minibatches`         | 1      | on-policy (`--num_mini_batch 1`)                             |
| `episode_length`          | 400    | on-policy (per env; total batch = `episode_length × n_envs`) |
| `clip_eps`                | 0.2    | Table 17                                                     |
| `entropy_coef`            | 0.01   | Table 13                                                     |
| `gamma`                   | 0.99   | Table 7                                                      |
| `gae_lambda`              | 0.95   | Table 7                                                      |
| `max_grad_norm`           | 10.0   | Table 7                                                      |
| `huber_delta`             | 10.0   | Table 7 (Huber value loss)                                   |
| `adam_eps`                | 1e-5   | Table 7                                                      |
| `hidden_dim` / `n_layers` | 64 / 2 | Table 10 (fc dim 64, 2 fc)                                   |
| `recurrent_chunk_length`  | 10     | Table 10 (chunked BPTT length)                               |

### Recurrence

Policy and AS critic are **GRU-based** (Table 10). Trunk: input `LayerNorm` → `[Linear→ReLU→LayerNorm]×n_layers` → GRU → head. Training uses **chunked BPTT** with `recurrent_chunk_length=10`: trajectories split into chunks of length 10, hidden state flows forward but is detached at chunk boundaries (truncated gradient).

### Transformer phase

- **Entity tokenization**: each agent's observation is sliced into its semantic blocks — `own` (self features), `move` (movement availability), `n_allies` ally tokens, `n_enemies` enemy tokens — using SMACv2's block sizes. Each token type has its own `Linear → hidden_dim` projection (heterogeneous feature dims).
- **Encoder**: pre-norm multi-head self-attention over the resulting token sequence (`n_attention_blocks`, `n_attention_heads`).
- **Per-agent GRU**: the encoded `own` token is passed through a GRU for temporal memory; the action head reads the GRU output.
- **AS critic**: state is sliced into `n_state_allies` ally tokens and `n_state_enemies` enemy tokens; for the value of agent \(i\) the self ally token is marked with a learned `self_marker` parameter, the same encoder attends over the entity set, and the self token feeds a per-agent GRU and value head.
- **CTCE actor**: per-agent entity encoder produces one summary per agent; a second cross-agent attention layer mixes the \(n\) summaries; per-agent GRU + per-agent heads on top.
- **DTDE / CTDE actor**: same per-agent entity encoder; DTDE attends over the agent's own visible entities, CTDE actor is identical (decentralized) and pairs with a centralized entity AS critic.

Hyperparameters that differ from the GRU baseline come from the MAT paper's SMAC settings (Tables 4–5): `ppo_epochs: 10`, `clip_eps: 0.05`. Everything else is shared. The transformer phase uses `configs/terran10_tx.yaml`; the GRU baseline uses `configs/terran10.yaml`.

### Normalization

- **Value normalization** — running mean/std of value targets. Critic predicts in normalized space; GAE and bootstrap targets denormalize first.
- **Feature normalization** — input `LayerNorm` on observations, then `[Linear → ReLU → LayerNorm]` blocks (orthogonal init).
- **Advantage normalization** — `(adv - mean) / (std + 1e-8)` per PPO batch.

## Environment

SMACv2 fixes shortcomings of the original SMAC through procedural generation, random team compositions, and random start positions. Scenario: `10gen_terran` 10v10, weighted team sampling over marine / marauder / medivac (`configs/terran10.yaml`).

## Project structure

```
marl-transformer-smac/
├── sweep.sh                    # multi-seed driver (tmux-friendly)
├── configs/terran10.yaml       # GRU hyperparameters
├── configs/terran10_tx.yaml    # transformer hyperparameters (MAT-style ppo_epochs=10, clip=0.05)
├── scripts/
│   ├── train.py                # benchmark all 3 paradigms for one seed
│   ├── continue_best.py        # resume best run to a larger step budget (new dir)
│   ├── replay.py               # record a .SC2Replay
│   ├── analyze.py              # aggregate + per-seed + Welch t-test + plots (file-only)
│   └── behavior.py             # tactical metrics from rollouts (slow, needs SC2)
└── src/
    ├── config.py               # Config dataclasses (Env / PPO / Train)
    ├── discovery.py            # paradigm / arch / seed extraction from saved configs
    ├── runner.py               # train() + run_benchmark() + final_evaluate()
    ├── env/{wrapper,parallel}.py
    ├── algorithms/
    │   ├── base.py             # BaseTrainer (shared PPO skeleton + value norm)
    │   ├── episode.py          # collect_one_episode
    │   ├── networks.py         # GRU ActorNet, JointActorNet, CriticNet
    │   ├── transformer.py      # TransformerEncoder + transformer actor/critic
    │   ├── normalization.py    # ValueNorm
    │   ├── ppo.py              # GAE, clipped-surrogate + Huber loss, minibatch iter
    │   └── {dtde,ctde,ctce}.py # the three trainers
    ├── buffers/rollout.py      # EpisodeData, EpisodeBuffer
    └── utils/logger.py         # CSV + console MetricsLogger
```

## Prerequisites

- Python 3.13+, [uv](https://github.com/astral-sh/uv)
- StarCraft II + SMACv2 maps — [SMACv2 setup](https://github.com/oxwhirl/smacv2#getting-started)
- Linux / WSL2 strongly recommended (SC2 headless is flaky on Windows)
- Optional CUDA GPU for `--device cuda`

```bash
uv sync                     # creates .venv, installs from pyproject + uv.lock
export SC2PATH=~/StarCraftII
```

## Usage

### Train

`train.py` benchmarks all paradigms for one seed into a single group directory. With `--use_transformer`, DTDE is skipped (no cross-agent attention to do).

```bash
# GRU baseline (DTDE + CTDE + CTCE) -> results/bench_seed1/
uv run python scripts/train.py \
    --config configs/terran10.yaml --seed 1 --device cuda \
    --save_dir results/bench_seed1

# Transformer phase (DTDE + CTDE + CTCE) -> results/bench_seed1_tx/
uv run python scripts/train.py \
    --config configs/terran10_tx.yaml --seed 1 --device cuda \
    --save_dir results/bench_seed1_tx --use_transformer
```

If a run is killed mid-training, re-running the same command auto-resumes from the latest step checkpoint. Finished paradigms (final checkpoint + `final_eval.json` present) are skipped.

### Multi-seed sweep

```bash
tmux new -s sweep
./sweep.sh 2>&1 | tee sweep.log     # Ctrl+b d to detach
```

`sweep.sh` runs six phases (knobs at the top: `SEEDS`, `TX_SEEDS`, `EXTEND_STEPS`, `BEHAVIOR_EPISODES`):

1. GRU baseline for every seed in `SEEDS` → `bench_seed<N>/`
2. Transformer for every seed in `TX_SEEDS` (single seed by default) → `bench_seed<N>_tx/`
3. GRU benchmark analysis → `results/analysis_gru/`
4. Transformer benchmark analysis → `results/analysis_tx/`
5. Continue the best GRU run (highest final win rate) to `EXTEND_STEPS` total steps → `results/gru_best_10M/`
6. Analysis of the extended run → `results/gru_best_10M/analysis/`

Phases 3–4 run **before** the extend so the benchmark aggregates are not contaminated by the longer run. Analysis steps are skipped when their `png`/`csv` artifacts already exist; finished training runs (final checkpoint + `final_eval.json`) are skipped too. Safe to re-run.

### Continue the best run

`continue_best.py` picks the best finished run for an architecture (by final `eval/win_rate`) and resumes it to a larger step budget in a **new** directory, leaving the original benchmark run intact. The best 3M run is seeded from its `final/` checkpoint (weights, optimizer, value-norm, RNG) and trained on.

```bash
uv run python scripts/continue_best.py \
    --results results --arch gru \
    --config configs/terran10.yaml --device cuda \
    --save_dir results/gru_best_10M --total_steps 10000000
```

### Analysis

`analyze.py` reads `final_eval.json` + `metrics.csv` across all groups in `--results_dir`; variants are detected from each run's `config.yaml → meta.arch`. `--arch gru|tx` and `--groups <substr…>` scope which runs are included (e.g. keep the GRU/TX benchmark aggregates separate, or analyze only the extended run).

```bash
uv run python scripts/analyze.py \
    --results_dir results --out_dir results/analysis_gru --arch gru --groups bench
uv run python scripts/behavior.py \
    --results_dir results --out_dir results/analysis_gru --arch gru --groups bench \
    --episodes 32 --device cuda
```

`analyze.py` writes `summary.csv` (mean ± std), `summary_seeds.csv` (per-seed finals), `ttests.csv` (pairwise Welch t-test + Cohen's d, all metrics), `bars.png`, `curves.png`. `behavior.py` re-runs SC2 rollouts (slow) for tactical metrics — including poor-move metrics (`passive`, `flee_when_healthy`, `overcommit`, `target_switch`) alongside the good/neutral ones — and writes `behavior.csv` (mean + std), `behavior_seeds.csv` (per-seed), `behavior.png` (ratio + distance panels).

### Replay

```bash
uv run python scripts/replay.py \
    --run_dir results/bench_seed1/ctde_seed1 \
    --out_dir /mnt/c/Users/janpr/Desktop/replays --episodes 5 --device cpu
```

### Silencing SC2 logs

SC2 prints noise to stderr. All scripts use tqdm on stdout, so:

```bash
uv run python scripts/behavior.py ... 2>/dev/null
```

## Output layout

Per run dir `results/<group>/<paradigm>_seed<N>/`:

- `metrics.csv` — per-update train losses + periodic eval
- `final_eval.json` — pinned-seed final evaluation
- `config.yaml` — full config + `meta:` block (`paradigm`, `arch`, `seed`)
- `checkpoints/step<N>/`, `checkpoints/final/` — weights, optimizer, value-norm, RNG state

Per group: `comparison.{csv,txt}` (per-paradigm final eval table).

Analysis outputs (per `--out_dir`, e.g. `results/analysis_gru/`): `summary.csv`, `summary_seeds.csv`, `ttests.csv`, `bars.png`, `curves.png`, and from `behavior.py` `behavior.csv`, `behavior_seeds.csv`, `behavior.png`.

## Evaluation methodology

Periodic eval (`eval_episodes`) during training is for monitoring only. Headline numbers come from `final_eval.json`: `final_eval_episodes` episodes at a **pinned seed** (`train_seed + 100_000`), identical across paradigms and seeds, so comparisons control for SMACv2's procedural randomness. `analyze.py` aggregates these across seeds (mean ± std) and runs pairwise Welch's t-tests with Cohen's d (saved to `ttests.csv`). With a single seed (e.g. the transformer phase) no significance test is possible — the t-test rows are empty and results are descriptive only.

## Parallel environments

Training uses persistent worker subprocesses, each owning one SC2 instance (staggered startup to avoid launch races). Workers collect episodes on CPU; the main process runs PPO updates on GPU and broadcasts weights once per update. Set `n_envs` in the config up to ~`nproc − 2`; each SC2 instance uses ~1–2 GB RAM.

## Maintenance

```bash
uv lock          # after editing pyproject.toml
uv sync
uv add <package>
```
