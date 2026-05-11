#!/bin/bash
# Update-workload sweep (n=1000) against a single vLLM server.
#
#   Usage: ./sweep_updates.sh [PORT]   (default 8177)
#
# Runs the ours baseline (no updates) plus w1..w4 update workloads at
# N ∈ {3, 4, 5}, at every QPS point we have w1..w4 data for. Writes
# into results/update_sweep/.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"
PORT="${1:-8177}"
MODEL="${MODEL:-meta-llama/Llama-3.1-8B-Instruct}"
WDIR="$SCRIPT_DIR/workloads_with_updates"
OURS_BASE=/home/shaoting/openai_generated_questions/intermediate_results/Llama-3p1-8B-Instruct/workload/ours/0p5.csv
OUT="$SCRIPT_DIR/results/update_sweep"
mkdir -p "$OUT"

# n_base=1000 base + injected update rows per workload:
#   w1, w2 (1 update per cycle):                 1000 + 1000/N rows
#   w3, w4 (16 updates per cycle, 1 + 15 comp):  1000 + 16*1000/N rows
declare -A ROWS_W12=(  [3]=1144  [4]=1064  [5]=1016 )
declare -A ROWS_W34=(  [3]=3304  [4]=2024  [5]=1256 )

run() {
    local name="$1"; local csv="$2"; local qps="$3"; local rows="$4"
    local out="$OUT/${name}_qps${qps}.csv"
    echo ">>> [port $PORT] $name @ qps=$qps rows=$rows -> $out"
    python3 "$REPO_DIR/run.py" \
        --in "$csv" --out "$out" --qps "$qps" \
        --port "$PORT" --model "$MODEL" --n_rows "$rows"
}

# --- ours baseline (no updates) at every plotted QPS point ---
for q in 1 2 3 6 9 13; do
    run ours_base_n1000 "$OURS_BASE" "$q" 1000
done

# --- low-QPS (N=3 only): w1/w2 at 3, w3/w4 at 2 and 3 ---
for q in 3; do
    run w1_prefill_N3_n1000 "$WDIR/w1_prefill_N3_n1000.csv" "$q" "${ROWS_W12[3]}"
    run w2_remote_N3_n1000  "$WDIR/w2_remote_N3_n1000.csv"  "$q" "${ROWS_W12[3]}"
done
for q in 2 3; do
    run w3_prefill_comp_N3_n1000 "$WDIR/w3_prefill_comp_N3_n1000.csv" "$q" "${ROWS_W34[3]}"
    run w4_remote_comp_N3_n1000  "$WDIR/w4_remote_comp_N3_n1000.csv"  "$q" "${ROWS_W34[3]}"
done

# --- N=3, 4, 5 sweep at QPS 6, 9, 13 ---
for q in 6 9 13; do
    for n in 3 4 5; do
        run "w1_prefill_N${n}_n1000"      "$WDIR/w1_prefill_N${n}_n1000.csv"      "$q" "${ROWS_W12[$n]}"
        run "w2_remote_N${n}_n1000"       "$WDIR/w2_remote_N${n}_n1000.csv"       "$q" "${ROWS_W12[$n]}"
        run "w3_prefill_comp_N${n}_n1000" "$WDIR/w3_prefill_comp_N${n}_n1000.csv" "$q" "${ROWS_W34[$n]}"
        run "w4_remote_comp_N${n}_n1000"  "$WDIR/w4_remote_comp_N${n}_n1000.csv"  "$q" "${ROWS_W34[$n]}"
    done
done

echo "updates done (port $PORT)"
