#!/usr/bin/env python3
"""Compute decode-speed stats from run.py output CSV.

decode_speed per request (matches upstream `lmcache bench engine`):
    decode_speed = num_output_tokens / (finish_time - first_token_time)
                 = n / ((n - 1) * itl)

Filters to successful requests with is_update_entry=False. If the workload
CSV (joined on q_id) has no `is_update_entry` column, every row is treated
as False.
"""

import argparse
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="out_csv", required=True,
                        help="run.py output CSV")
    parser.add_argument("--workload", default=None,
                        help="Optional input CSV; used only to join "
                             "is_update_entry when present")
    args = parser.parse_args()

    df = pd.read_csv(args.out_csv)

    if args.workload:
        w = pd.read_csv(args.workload)
        if "is_update_entry" in w.columns:
            df = df.merge(w[["q_id", "is_update_entry"]],
                          left_on="question_id", right_on="q_id", how="left")
            df["is_update_entry"] = df["is_update_entry"].fillna(False)
        else:
            df["is_update_entry"] = False
    else:
        df["is_update_entry"] = False

    ok = (df["itl"] > 0) & (df["num_decoding_tokens"] > 1)
    non_update = df["is_update_entry"] == False
    sub = df[ok & non_update].copy()

    n = sub["num_decoding_tokens"].astype(float)
    itl = sub["itl"].astype(float)
    sub["decode_speed"] = n / ((n - 1.0) * itl)

    total = len(df)
    kept = len(sub)
    mean = sub["decode_speed"].mean()
    p50, p90, p99 = np.percentile(sub["decode_speed"], [50, 90, 99])

    # Output throughput (wall-clock), like upstream:
    #   total_output_tokens / elapsed
    # where elapsed = last request finish time, since run.py's `timestamp`
    # is already relative to benchmark start (t=0).
    finish_time = sub["timestamp"] + sub["ttft"] + (n - 1.0) * itl
    elapsed = finish_time.max()
    total_output_tokens = n.sum()
    output_throughput = total_output_tokens / elapsed if elapsed > 0 else 0.0

    print(f"rows total:        {total}")
    print(f"rows kept (ok & !update): {kept}  ({kept / max(total,1) * 100:.1f}%)")
    print()
    print("Decode speed (tok/s), per upstream definition: n / ((n-1) * itl)")
    print(f"  mean : {mean:.2f}")
    print(f"  p50  : {p50:.2f}")
    print(f"  p90  : {p90:.2f}")
    print(f"  p99  : {p99:.2f}")
    print()
    print(f"Output throughput (tok/s): {output_throughput:.2f}  "
          f"(tokens={int(total_output_tokens)}, elapsed={elapsed:.2f}s)")


if __name__ == "__main__":
    main()
