#!/usr/bin/env python3

"""
This script counts context tokens for each row in a CSV by sending the context
field to a running vLLM server’s /tokenize endpoint. It outputs a new CSV with:

  dataset, index_in_dataset, num_context_tokens

Arguments
---------
--in (required)
    Input CSV containing 'dataset', 'index_in_dataset', and 'context'.

--out (required)
    Output CSV path.

--model (default: meta-llama/Llama-3.1-8B-Instruct)
    Model name to send to vLLM /tokenize.

--port (default: 8000)
    Port of the local vLLM server.

Example
-------
python3 ../end_to_end/pre_process/count_tokens.py \
    --in ../openai_generated_questions/models/cleaned.csv \
    --out ../openai_generated_questions/models/tokens_qwen14b.csv \
    --model "Qwen/Qwen2.5-14B-Instruct"
"""

import csv
import requests
import argparse
import sys

csv.field_size_limit(sys.maxsize)

def tokenize(prompt: str, model: str, port: int) -> int:
    """Send prompt to vLLM /tokenize and return token count."""
    url = f"http://localhost:{port}/tokenize"
    payload = {"model": model, "prompt": prompt}
    resp = requests.post(url, json=payload)
    resp.raise_for_status()
    data = resp.json()
    return len(data["tokens"])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="input_csv", required=True)
    parser.add_argument("--out", dest="output_csv", required=True)
    parser.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    with open(args.input_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    out_rows = []
    for row in rows:
        dataset = row["dataset"]
        index = row["index_in_dataset"]
        context = row["context"]

        num_tokens = tokenize(context, args.model, args.port)

        out_rows.append({
            "dataset": dataset,
            "index_in_dataset": index,
            "num_context_tokens": num_tokens,
        })

    with open(args.output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["dataset", "index_in_dataset", "num_context_tokens"]
        )
        writer.writeheader()
        writer.writerows(out_rows)

if __name__ == "__main__":
    main()
