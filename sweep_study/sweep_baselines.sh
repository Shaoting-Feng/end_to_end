#!/bin/bash
# Baseline workload sweep against a single vLLM server.
#
#   Usage: ./sweep_baselines.sh [PORT]   (default 8177)
#
# Runs prefill and keydiff 0p4 at the QPS points consumed by
# plot_with_Ns.py. The ours baseline (no updates) is run by
# sweep_updates.sh alongside the update workloads. All runs are
# n=1000 to match the update sweep's per-point sample size.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"
PORT="${1:-8177}"
MODEL="${MODEL:-meta-llama/Llama-3.1-8B-Instruct}"
WDIR=/home/shaoting/openai_generated_questions/intermediate_results/Llama-3p1-8B-Instruct/workload
OUT="$SCRIPT_DIR/results/baselines"
mkdir -p "$OUT"

run() {
    local label="$1"; local csv="$2"; local out="$3"; local qps="$4"
    echo ">>> [port $PORT] $label @ qps=$qps -> $out"
    python3 "$REPO_DIR/run.py" \
        --in "$csv" --out "$out" --qps "$qps" \
        --port "$PORT" --model "$MODEL" --n_rows 1000
}

for q in 2 3; do
    run prefill "$WDIR/prefill.csv" "$OUT/prefill_qps${q}.csv" "$q"
done
for q in 3 5 7; do
    run keydiff0p4 "$WDIR/keydiff/0p4.csv" "$OUT/keydiff0p4_qps${q}.csv" "$q"
done

echo "baselines done (port $PORT)"
