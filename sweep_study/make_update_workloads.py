#!/usr/bin/env python3
"""Generate 4 workloads based on ours/0p5.csv with periodic update injection.

For every Nth access to a context (dataset, index_in_dataset), insert an
"update cycle" AFTER that row.

Workloads:
  w1_prefill      : update cycle = 1 row (prefill_token = raw, is_update_entry=True)
  w2_remote       : update cycle = 1 row (remote_token  = raw, is_update_entry=True)
  w3_prefill_comp : update cycle = 1 prefill-update + 15 compressed-method rows
                    (3 methods × 5 rates), all is_update_entry=True
  w4_remote_comp  : update cycle = 1 remote-update  + 15 compressed-method rows

All injected rows carry is_update_entry=True (analysis filters them out).
Compressed-method rows come from the SAME context_id in each
(method, rate).csv file.
"""

import argparse
import os
import pandas as pd

BASE_DIR = "/home/shaoting/openai_generated_questions/intermediate_results/Llama-3p1-8B-Instruct/workload"
OURS = f"{BASE_DIR}/ours/0p5.csv"
PREFILL = f"{BASE_DIR}/prefill.csv"
METHODS = ["keydiff", "knorm", "snapkv"]
RATES = ["0p1", "0p2", "0p4", "0p6", "0p9"]

COLS = ["dataset", "index_in_dataset", "q_id",
        "prefill_token", "cpu_token", "ssd_token", "remote_token",
        "score", "is_update_entry"]


def load_context_lookup(method: str, rate: str) -> dict:
    """Return {context_id: (prefill, cpu, ssd, remote)} from a method/rate CSV.
    If a context appears multiple times, use the first occurrence."""
    df = pd.read_csv(f"{BASE_DIR}/{method}/{rate}.csv")
    seen = {}
    for _, r in df.iterrows():
        k = (r["dataset"], r["index_in_dataset"])
        if k not in seen:
            seen[k] = (int(r["prefill_token"]), int(r["cpu_token"]),
                       int(r["ssd_token"]), int(r["remote_token"]))
    return seen


def make_row(base_row, prefill=0, cpu=0, ssd=0, remote=0, is_update=False):
    return {
        "dataset":          base_row["dataset"],
        "index_in_dataset": base_row["index_in_dataset"],
        "q_id":             base_row["q_id"],
        "prefill_token":    prefill,
        "cpu_token":        cpu,
        "ssd_token":        ssd,
        "remote_token":     remote,
        "score":            base_row.get("score", 0.0),
        "is_update_entry":  is_update,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=3,
                    help="Insert an update after every Nth access to a context")
    ap.add_argument("--n_base", type=int, default=1000,
                    help="How many rows from ours/0p5.csv to consume")
    ap.add_argument("--out_dir",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         "workloads_with_updates"))
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    ours = pd.read_csv(OURS).head(args.n_base).reset_index(drop=True)
    prefill = pd.read_csv(PREFILL)[["dataset", "index_in_dataset", "prefill_token"]]
    raw_map = {(r["dataset"], r["index_in_dataset"]): int(r["prefill_token"])
               for _, r in prefill.iterrows()}

    # Preload compressed lookups for workload 3/4
    comp_lookups = {}
    for m in METHODS:
        for r in RATES:
            comp_lookups[(m, r)] = load_context_lookup(m, r)

    out_w1, out_w2, out_w3, out_w4 = [], [], [], []
    counts = {}
    update_cycles = 0

    for _, row in ours.iterrows():
        base = make_row(row, prefill=int(row["prefill_token"]),
                        cpu=int(row["cpu_token"]), ssd=int(row["ssd_token"]),
                        remote=int(row["remote_token"]), is_update=False)
        for sink in (out_w1, out_w2, out_w3, out_w4):
            sink.append(base)

        cid = (row["dataset"], row["index_in_dataset"])
        counts[cid] = counts.get(cid, 0) + 1
        if counts[cid] % args.N != 0:
            continue

        update_cycles += 1
        raw = raw_map.get(cid, int(row["prefill_token"]))  # fallback

        # w1: 1 prefill-update
        out_w1.append(make_row(row, prefill=raw, is_update=True))

        # w2: 1 remote-update
        out_w2.append(make_row(row, remote=raw, is_update=True))

        # w3: prefill-update + 15 compressed updates
        out_w3.append(make_row(row, prefill=raw, is_update=True))
        for m in METHODS:
            for rate in RATES:
                pref, cpu, ssd, rem = comp_lookups[(m, rate)].get(
                    cid, (int(row["prefill_token"]), int(row["cpu_token"]),
                          int(row["ssd_token"]), int(row["remote_token"])))
                out_w3.append(make_row(row, prefill=pref, cpu=cpu,
                                       ssd=ssd, remote=rem, is_update=True))

        # w4: remote-update + 15 compressed updates (same 15 as w3)
        out_w4.append(make_row(row, remote=raw, is_update=True))
        for m in METHODS:
            for rate in RATES:
                pref, cpu, ssd, rem = comp_lookups[(m, rate)].get(
                    cid, (int(row["prefill_token"]), int(row["cpu_token"]),
                          int(row["ssd_token"]), int(row["remote_token"])))
                out_w4.append(make_row(row, prefill=pref, cpu=cpu,
                                       ssd=ssd, remote=rem, is_update=True))

    tag = f"N{args.N}_n{args.n_base}"
    for name, rows in [
        ("w1_prefill",      out_w1),
        ("w2_remote",       out_w2),
        ("w3_prefill_comp", out_w3),
        ("w4_remote_comp",  out_w4),
    ]:
        path = f"{args.out_dir}/{name}_{tag}.csv"
        pd.DataFrame(rows, columns=COLS).to_csv(path, index=False)
        print(f"  {name:18} rows={len(rows):6}  → {path}")

    print(f"\n{args.n_base} base rows  +  {update_cycles} update cycles  "
          f"({update_cycles/args.n_base*100:.0f}% insertion)")
    print(f"cycle size: w1/w2 = 1 row, w3/w4 = 16 rows "
          f"(1 update + {len(METHODS)}×{len(RATES)}={len(METHODS)*len(RATES)} compressed)")


if __name__ == "__main__":
    main()
