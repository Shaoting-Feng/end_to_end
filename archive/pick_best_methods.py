#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import pandas as pd
import numpy as np

METHODS = ["snapkv", "kvzip", "knorm", "keydiff"]
RATES = [i / 10.0 for i in range(1, 10)]           # 0.1 .. 0.9
RATE_SUFFIXES = [f"0p{i}" for i in range(1, 10)]   # "0p1" .. "0p9"


def numeric_mean(df: pd.DataFrame, cols):
    """
    Row-wise mean of given columns, coercing to numeric (ignores non-numeric).
    If none of the columns exist, return all-NaN.
    """
    present = [c for c in cols if c in df.columns]
    if not present:
        return pd.Series(np.nan, index=df.index)
    sub = df[present].apply(pd.to_numeric, errors="coerce")
    return sub.mean(axis=1)


def main():
    parser = argparse.ArgumentParser(
        description="Compute best score and method per compression rate."
    )
    parser.add_argument("--in", dest="input_csv", required=True,
                        help="Input CSV file (e.g., relative_scores_all100.csv)")
    parser.add_argument("--out", dest="output_csv", required=True,
                        help="Output CSV file")
    parser.add_argument("--num-training-questions", type=int, required=True,
                        help="Number of question-answer columns per method (e.g., 50)")

    args = parser.parse_args()
    NUM_QUESTIONS = args.num_training_questions

    # Load
    df = pd.read_csv(args.input_csv)

    # Basic structure check
    required_cols = {"dataset", "index_in_dataset"}
    missing_req = required_cols - set(df.columns)
    if missing_req:
        raise ValueError(f"Missing required columns: {missing_req}")

    # For each rate, compute best score and method across METHODS
    for rate, suffix in zip(RATES, RATE_SUFFIXES):
        method_means = []

        for method in METHODS:
            cols = [f"{method}_{suffix}_answer{i}" for i in range(1, NUM_QUESTIONS + 1)]
            mean_series = numeric_mean(df, cols)
            method_means.append(mean_series)

        if method_means:
            stacked = pd.concat(method_means, axis=1)
            stacked.columns = METHODS  # label columns by method

            best_scores = stacked.max(axis=1)        # best score over methods
            best_methods = stacked.idxmax(axis=1)    # method achieving that score
            best_methods = best_methods.where(best_scores.notna(), np.nan)

            df[f"{suffix}_score"] = best_scores
            df[f"{suffix}_method"] = best_methods
        else:
            df[f"{suffix}_score"] = np.nan
            df[f"{suffix}_method"] = np.nan

    # Build output DataFrame
    out_cols = ["dataset", "index_in_dataset"]
    for suffix in RATE_SUFFIXES:
        out_cols += [f"{suffix}_score", f"{suffix}_method"]

    out_cols = [c for c in out_cols if c in df.columns]
    out_df = df[out_cols].copy()

    # Save
    out_df.to_csv(args.output_csv, index=False)
    print("Wrote:", args.output_csv)
    print("Shape:", out_df.shape)


if __name__ == "__main__":
    main()
