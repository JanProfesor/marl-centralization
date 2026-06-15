#!/usr/bin/env bash
# Multi-seed paradigm sweep on terran10.
#
# Phases:
#   1. GRU baseline (seeds 1-5)      -> results/bench_seed<N>/
#   2. Transformer (single seed)     -> results/bench_seed<N>_tx/
#   3. GRU benchmark analysis        -> results/analysis_gru/
#   4. TX  benchmark analysis        -> results/analysis_tx/
#   5. Extend best GRU to 10M        -> results/gru_best_10M/
#      (best run picked programmatically by final eval/win_rate)
#   6. Extended-run analysis         -> results/gru_best_10M/analysis/
# Analysis (3/4/6) = aggregate + behavior; each step skipped if its artifacts exist.
# GRU/TX analyses run BEFORE the extend so the benchmark aggregates stay clean.
# Finished paradigms (final_eval.json present) are skipped, safe to re-run.
#
# Usage:
#   tmux new -s sweep
#   ./sweep.sh 2>&1 | tee sweep.log

set -u
export PYTHONUNBUFFERED=1

CONFIG_GRU=configs/terran10.yaml
CONFIG_TX=configs/terran10_tx.yaml
SEEDS=(1 2 3 4 5)         # GRU baseline seeds
TX_SEEDS=(1)              # transformer: single seed only
EXTEND_STEPS=10000000     # best GRU continued to this many total steps
BEHAVIOR_EPISODES=32      # episodes/run for behavior analysis
DEVICE=cuda
RESULTS=results

# ----------------------------------------------------------------------- #
# Pre-flight                                                              #
# ----------------------------------------------------------------------- #

if [ -z "${SC2PATH:-}" ]; then
    echo "ERROR: SC2PATH not set. export SC2PATH=~/StarCraftII before running."
    exit 1
fi
if ! command -v uv >/dev/null; then
    echo "ERROR: uv not found on PATH."
    exit 1
fi
if ! uv run python -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    echo "WARN: CUDA not available; falling back to CPU."
    DEVICE=cpu
fi

# ----------------------------------------------------------------------- #
# Sweep                                                                   #
# ----------------------------------------------------------------------- #

FAILED=()

run_one() {
    local label=$1; shift
    if uv run python scripts/train.py "$@"; then
        echo "  OK  : $label"
    else
        echo "  FAIL: $label  (exit $?)"
        FAILED+=("$label")
    fi
}

# run_if_missing LABEL CMD...  SENTINEL  -- run CMD only if SENTINEL file absent.
run_if_missing() {
    local label=$1; shift
    local last="${!#}"          # last arg = sentinel artifact to check
    set -- "${@:1:$(($#-1))}"   # drop sentinel; rest is the command
    if [ -f "$last" ]; then
        echo "  SKIP: $label  ($last exists)"
        return
    fi
    if "$@"; then
        echo "  OK  : $label"
    else
        echo "  FAIL: $label  (exit $?)"
        FAILED+=("$label")
    fi
}

# analysis_set LABEL OUT_DIR [filter args...]  -- analyze + behavior for a scoped
# set; each guarded by its own png. Filter args forwarded to both scripts
# (e.g. --arch gru --groups bench).
analysis_set() {
    local label=$1 out=$2; shift 2
    run_if_missing "analyze:$label" \
        uv run python scripts/analyze.py \
            --results_dir "$RESULTS" --out_dir "$out" "$@" \
        "$out/curves.png"
    run_if_missing "behavior:$label" \
        uv run python scripts/behavior.py \
            --results_dir "$RESULTS" --out_dir "$out" \
            --episodes "$BEHAVIOR_EPISODES" --device "$DEVICE" "$@" \
        "$out/behavior.png"
}

echo "============================================================"
echo "  SWEEP   gru_seeds=${SEEDS[*]}  tx_seeds=${TX_SEEDS[*]}  device=$DEVICE"
echo "  phases: gru + tx + analysis(gru,tx) + extend-gru-to-${EXTEND_STEPS} + analysis(ext)   Started: $(date)"
echo "============================================================"

echo
echo "############################################################"
echo "#  PHASE 1: GRU   ($CONFIG_GRU)   $(date)"
echo "############################################################"
for seed in "${SEEDS[@]}"; do
    run_one "bench_seed${seed}" \
        --config "$CONFIG_GRU" --seed "$seed" --device "$DEVICE" \
        --save_dir "$RESULTS/bench_seed${seed}"
done

echo
echo "############################################################"
echo "#  PHASE 2: TRANSFORMER   ($CONFIG_TX)   $(date)"
echo "############################################################"
for seed in "${TX_SEEDS[@]}"; do
    run_one "bench_seed${seed}_tx" \
        --config "$CONFIG_TX" --seed "$seed" --device "$DEVICE" \
        --save_dir "$RESULTS/bench_seed${seed}_tx" --use_transformer
done

echo
echo "############################################################"
echo "#  PHASE 3: GRU BENCHMARK ANALYSIS   $(date)"
echo "############################################################"
analysis_set "gru" "$RESULTS/analysis_gru" --arch gru --groups bench

echo
echo "############################################################"
echo "#  PHASE 4: TX BENCHMARK ANALYSIS   $(date)"
echo "############################################################"
analysis_set "tx" "$RESULTS/analysis_tx" --arch tx --groups bench

echo
echo "############################################################"
echo "#  PHASE 5: EXTEND BEST GRU TO ${EXTEND_STEPS}   $(date)"
echo "############################################################"
if uv run python scripts/continue_best.py \
    --results "$RESULTS" --arch gru \
    --config "$CONFIG_GRU" --device "$DEVICE" \
    --save_dir "$RESULTS/gru_best_10M" --total_steps "$EXTEND_STEPS"; then
    echo "  OK  : gru_best_10M"
else
    echo "  FAIL: gru_best_10M  (exit $?)"
    FAILED+=("gru_best_10M")
fi

echo
echo "############################################################"
echo "#  PHASE 6: EXTENDED-RUN ANALYSIS   $(date)"
echo "############################################################"
analysis_set "gru_10M" "$RESULTS/gru_best_10M/analysis" --groups gru_best_10M

# ----------------------------------------------------------------------- #
# Summary                                                                 #
# ----------------------------------------------------------------------- #

echo
echo "============================================================"
echo "  SWEEP COMPLETE   $(date)"
if [ ${#FAILED[@]} -eq 0 ]; then
    echo "  Result : all phases succeeded"
else
    echo "  Result : ${#FAILED[@]} failed"
    for r in "${FAILED[@]}"; do echo "    - $r"; done
fi
echo "============================================================"
