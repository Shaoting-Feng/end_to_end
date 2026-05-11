#!/usr/bin/env python3
"""Plot decode speed and TTFT vs QPS, including all available Ns.

Auto-discovers w{1..4}_*_N{N}_n1000 files; plots the Ns provided.
Saves both decode-speed and TTFT figures.
"""

import argparse
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
UPD_DIR = os.path.join(HERE, "results", "update_sweep")
BASE_DIR = os.path.join(HERE, "results", "baselines")

# Workload color map (consistent across plots)
WCOLORS = {
    "prefill":  "#1f77b4",
    "keydiff":  "#ff7f0e",
    "ours":     "#2ca02c",
    "w1":       "#d62728",
    "w2":       "#9467bd",
    "w3":       "#8c564b",
    "w4":       "#e377c2",
}
N_STYLES = {3: ":", 4: "-", 5: "--", 7: "-."}

# Marker is keyed by workload (consistent across Ns), not by N.
WMARKERS = {
    "prefill":  "P",
    "keydiff":  "X",
    "ours":     "o",
    "w1":       "s",
    "w2":       "D",
    "w3":       "^",
    "w4":       "v",
}


def filter_ok(df):
    if "is_update_entry" in df.columns:
        df = df[df["is_update_entry"] != True]  # noqa: E712
    return df[(df["itl"] > 0) & (df["num_decoding_tokens"] > 1)]


def mean_decode(csv):
    df = filter_ok(pd.read_csv(csv))
    if len(df) == 0:
        return float("nan")
    n = df["num_decoding_tokens"].astype(float)
    itl = df["itl"].astype(float)
    return float((n / ((n - 1.0) * itl)).mean())


def mean_ttft_ms(csv):
    df = pd.read_csv(csv)
    if "is_update_entry" in df.columns:
        df = df[df["is_update_entry"] != True]  # noqa: E712
    sub = df[df["ttft"] > 0]
    if len(sub) == 0:
        return float("nan")
    return float(sub["ttft"].mean() * 1000.0)


# Restrict prefill / keydiff / ours-baseline to qps values that were
# actually run at n_rows=1000. Other prefixes (w1..w4) are always n=1000 base.
ALLOWED_QPS = {
    "prefill":         {2, 3},
    "keydiff0p4":      {3, 5, 7},
    "ours_base_n1000": {6, 9, 13},
}


def collect(directory, prefix, agg):
    allowed = ALLOWED_QPS.get(prefix)
    rows = []
    for f in sorted(glob.glob(f"{directory}/{prefix}_qps*.csv")):
        m = re.search(r"_qps([\d.]+)\.csv$", f)
        if not m:
            continue
        qps = float(m.group(1))
        if allowed is not None and int(qps) not in allowed:
            continue
        rows.append((qps, agg(f)))
    rows.sort()
    return rows


def build_workloads(Ns):
    """Return list of (dir, prefix, label, color, linestyle, marker)."""
    items = [
        (BASE_DIR, "prefill",         "prefill (no cache)",
            WCOLORS["prefill"], "-", WMARKERS["prefill"]),
        (BASE_DIR, "keydiff0p4",      "keydiff 0p4",
            WCOLORS["keydiff"], "-", WMARKERS["keydiff"]),
        (UPD_DIR,  "ours_base_n1000", "ours baseline",
            WCOLORS["ours"],    "-", WMARKERS["ours"]),
    ]
    base_by_w = {
        "w1": ("w1_prefill",      "+prefill-update"),
        "w2": ("w2_remote",       "+remote-update"),
        "w3": ("w3_prefill_comp", "+prefill-update +15 compressed"),
        "w4": ("w4_remote_comp",  "+remote-update +15 compressed"),
    }
    for w, (stem, suffix) in base_by_w.items():
        for N in Ns:
            prefix = f"{stem}_N{N}_n1000"
            label = f"{w} N={N}: {suffix}"
            items.append((UPD_DIR, prefix, label,
                          WCOLORS[w], N_STYLES.get(N, "-"), WMARKERS[w]))
    return items


def render(out_png, ylabel, agg, log_y, title, Ns):
    plt.figure(figsize=(11, 7))
    for directory, prefix, label, color, ls, marker in build_workloads(Ns):
        rows = collect(directory, prefix, agg)
        if not rows:
            continue
        xs = [r[0] for r in rows]
        ys = [r[1] for r in rows]
        plt.plot(xs, ys, color=color, linestyle=ls, marker=marker,
                 markersize=7, label=label)
        print(f"  {label:50s} {[(x, round(y,2)) for x,y in zip(xs,ys)]}")
    plt.xlabel("QPS")
    plt.ylabel(ylabel)
    if log_y:
        plt.yscale("log")
    plt.title(title)
    plt.grid(True, alpha=0.3, which="both")
    plt.legend(fontsize=8, loc="best", ncol=2)
    plt.tight_layout()
    plt.savefig(out_png, dpi=120)
    print(f"saved: {out_png}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--Ns", type=int, nargs="+", default=[3, 4, 5])
    ap.add_argument("--tag", default="")  # appended to filenames
    args = ap.parse_args()

    suffix = f"_{args.tag}" if args.tag else ""
    title_n = ", ".join(f"N={n}" for n in args.Ns)

    plots_dir = os.path.join(HERE, "plots")
    render(os.path.join(plots_dir, f"decode_speed_vs_qps_with_updates{suffix}.png"),
           "Mean decode speed (tok/s)  [non-update requests only]",
           mean_decode, log_y=False,
           title=f"Decode speed vs QPS — ours + update variants ({title_n})\n"
                 f"H200, dummy weights, Llama-3.1-8B-Instruct, n_base=1000",
           Ns=args.Ns)

    render(os.path.join(plots_dir, f"ttft_vs_qps{suffix}.png"),
           "Mean TTFT (ms)  [non-update requests only]",
           mean_ttft_ms, log_y=True,
           title=f"TTFT vs QPS — ours + update variants ({title_n})\n"
                 f"H200, dummy weights, Llama-3.1-8B-Instruct, n_base=1000",
           Ns=args.Ns)


if __name__ == "__main__":
    main()
