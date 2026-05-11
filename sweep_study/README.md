# sweep_study — baseline vs periodic-update QPS sweeps

A QPS sweep on Llama-3.1-8B-Instruct (H200, dummy weights) comparing the
baseline workloads (`prefill`, `keydiff 0p4`, `ours 0p5`) against four
periodic-update variants of `ours 0p5` at update period N ∈ {3, 4, 5}.

The two sweep scripts each target a single vLLM server (specified by
`--port`), so the same scripts can run independently on different
machines. All paths are script-relative — the directory is relocatable.

## Layout

| Path | What it is |
|---|---|
| `make_update_workloads.py` | Generates the 4 update-workload variants from `ours/0p5.csv` |
| `sweep_baselines.sh [PORT]` | Baseline sweep: prefill + keydiff 0p4 at the plotted QPS points |
| `sweep_updates.sh [PORT]` | ours-baseline + w1..w4 update workloads at N ∈ {3, 4, 5} |
| `analyze.py` | Per-CSV decode-speed stats (mean / p50 / p90 / p99) and output throughput |
| `plot_with_Ns.py` | Produces both final plots (decode-speed + TTFT, all Ns) |
| `workloads_with_updates/` | 12 input CSVs (w1..w4 × N∈{3,4,5}) |
| `results/baselines/` | Baseline outputs (prefill, keydiff 0p4) — consumed by `plot_with_Ns.py` |
| `results/update_sweep/` | Update-workload + ours-baseline outputs — consumed by `plot_with_Ns.py` |
| `plots/decode_speed_vs_qps_with_updates.png` | Final decode-speed plot |
| `plots/ttft_vs_qps.png` | Final TTFT plot |

The four update workloads (all `is_update_entry=True` for the injected
rows, which `analyze.py` and `plot_with_Ns.py` filter out):

- **w1_prefill** — every Nth context access: 1 prefill-update row
- **w2_remote** — every Nth context access: 1 remote-update row
- **w3_prefill_comp** — every Nth: 1 prefill-update + 15 compressed-method rows (3 methods × 5 rates)
- **w4_remote_comp** — every Nth: 1 remote-update + 15 compressed-method rows

## How to run

External dependency: scripts read base workloads from
`/home/shaoting/openai_generated_questions/intermediate_results/Llama-3p1-8B-Instruct/workload/`
(`ours/0p5.csv`, `prefill.csv`, `keydiff/0p4.csv`, plus the compressed-method
CSVs needed by `make_update_workloads.py`).

1. Generate the update workloads (once, locally):
   ```bash
   python3 make_update_workloads.py --N 3
   python3 make_update_workloads.py --N 4
   python3 make_update_workloads.py --N 5
   ```

2. On each target server, start a vLLM instance with an LMCache config
   (see `../three_tier.yaml` for the reference three-tier setup; copy
   and edit `local_disk` / `remote_url` per machine):
   ```bash
   LMCACHE_CONFIG_FILE=/path/to/three_tier.yaml \
     vllm serve meta-llama/Llama-3.1-8B-Instruct --port 8177 ...
   ```

3. Run the sweeps against that port:
   ```bash
   ./sweep_baselines.sh 8177
   ./sweep_updates.sh   8177
   ```
   Repeat with a different port (and a separately-tagged disk path in
   the LMCache config) for a second server.

4. Once all sweeps are done, plot:
   ```bash
   python3 plot_with_Ns.py --Ns 3 4 5
   ```
   → writes `plots/decode_speed_vs_qps_with_updates.png` and `plots/ttft_vs_qps.png`.

5. Per-CSV stats (optional):
   ```bash
   python3 analyze.py --in results/update_sweep/ours_base_n1000_qps9.csv
   ```
