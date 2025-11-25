#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Build per-question CSV from:
  - CSV1: dataset, index_in_dataset, num_context_tokens
  - CSV2: dataset, index_in_dataset,
          0p1_score, 0p1_method, ..., 0p9_score, 0p9_method

Output CSV schema:
    dataset,index_in_dataset,question_id,num_context_tokens,
    0p1_score,0p2_score,0p3_score,0p4_score,0p5_score,0p6_score,0p7_score,0p8_score,0p9_score,
    num_question_tokens,num_answer_tokens

num_question_tokens is fixed to 15
num_answer_tokens is fixed to 10

For each (dataset, index_in_dataset) "context":
- You generate question IDs:
    [num_training_questions + 1, ..., num_training_questions + num_testing_questions]
- Shuffle that list
- Emit one row per question_id.
- Then globally shuffle all rows so questions from the same context are not grouped.
"""

import argparse
import csv
import random
from typing import Dict, Tuple


NUM_QUESTION_TOKENS = 15
NUM_ANSWER_TOKENS = 10

SCORE_KEYS = [
    "0p1_score", "0p2_score", "0p3_score",
    "0p4_score", "0p5_score", "0p6_score",
    "0p7_score", "0p8_score", "0p9_score",
]


def load_context_tokens(path: str) -> Dict[Tuple[str, str], str]:
    """
    Load CSV1: dataset, index_in_dataset, num_context_tokens
    Returns a dict keyed by (dataset, index_in_dataset) -> num_context_tokens (as string).
    """
    mapping: Dict[Tuple[str, str], str] = {}
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        required = {"dataset", "index_in_dataset", "num_context_tokens"}
        if not required.issubset(reader.fieldnames or []):
            raise SystemExit(
                f"ERROR: {path} must contain columns: {', '.join(sorted(required))}. "
                f"Found: {reader.fieldnames}"
            )

        for row in reader:
            dataset = row["dataset"]
            idx = row["index_in_dataset"]
            num_ctx = row["num_context_tokens"]
            mapping[(dataset, idx)] = num_ctx

    return mapping


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Join context tokens and scores, then expand into per-question rows."
    )
    parser.add_argument("--csv1", required=True, help="Input CSV1: context tokens")
    parser.add_argument("--csv2", required=True, help="Input CSV2: scores + methods")
    parser.add_argument("--out", required=True, help="Output CSV path")
    parser.add_argument(
        "--num-training-questions",
        type=int,
        required=True,
        help="Number of training questions per context (these IDs are skipped).",
    )
    parser.add_argument(
        "--num-testing-questions",
        type=int,
        required=True,
        help="Number of testing questions per context (these IDs are used).",
    )
    args = parser.parse_args()

    # Fixed seed so shuffling is deterministic; change if you want variability.
    random.seed(42)

    # Load (dataset, index_in_dataset) -> num_context_tokens
    context_tokens = load_context_tokens(args.csv1)

    # Precompute question IDs (before shuffling per context)
    start_qid = args.num_training_questions + 1
    end_qid = args.num_training_questions + args.num_testing_questions
    if end_qid < start_qid:
        raise SystemExit("ERROR: num_testing_questions must be positive.")

    base_question_ids = list(range(start_qid, end_qid + 1))

    with open(args.csv2, "r", encoding="utf-8", newline="") as f_in, \
         open(args.out, "w", encoding="utf-8", newline="") as f_out:

        reader = csv.DictReader(f_in)

        # Sanity check: score columns exist
        required = {"dataset", "index_in_dataset", *SCORE_KEYS}
        if not required.issubset(reader.fieldnames or []):
            raise SystemExit(
                f"ERROR: {args.csv2} must contain columns: {', '.join(sorted(required))}. "
                f"Found: {reader.fieldnames}"
            )

        fieldnames = [
            "dataset",
            "index_in_dataset",
            "question_id",
            "num_context_tokens",
            *SCORE_KEYS,
            "num_question_tokens",
            "num_answer_tokens",
        ]
        writer = csv.writer(f_out)
        writer.writerow(fieldnames)

        # Collect all rows first so we can globally shuffle at the end.
        all_rows = []

        for row in reader:
            dataset = row["dataset"]
            idx = row["index_in_dataset"]
            key = (dataset, idx)

            if key not in context_tokens:
                raise SystemExit(
                    f"ERROR: No num_context_tokens found for "
                    f"(dataset={dataset!r}, index_in_dataset={idx!r}) in {args.csv1}"
                )

            num_ctx = context_tokens[key]
            scores = [row[k] for k in SCORE_KEYS]

            # Copy and shuffle question IDs per context
            qids = list(base_question_ids)
            random.shuffle(qids)

            for qid in qids:
                all_rows.append(
                    [
                        dataset,
                        idx,
                        qid,
                        num_ctx,
                        *scores,
                        NUM_QUESTION_TOKENS,
                        NUM_ANSWER_TOKENS,
                    ]
                )

        # Global shuffle so that questions from the same context are not grouped
        random.shuffle(all_rows)

        # Write all rows
        for r in all_rows:
            writer.writerow(r)


if __name__ == "__main__":
    main()
