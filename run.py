#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
run.py — Async pipeline for sending requests to vLLM and recording TTFT/ITL.
Updates: Writes to CSV row-by-row for data safety.
"""

import argparse
import asyncio
import time
import csv
import os
from typing import Tuple, List
import numpy as np
import pandas as pd
import aiohttp

# =====================================================================
# Async vLLM streaming request
# =====================================================================

async def send_to_vllm(
    prefill_token: int,
    cpu_token: int,
    ssd_token: int,
    remote_token: int,
    num_answers: int,
    port: str,
    model: str,
) -> Tuple[float, float]:

    url = f"http://localhost:{port}/v1/completions"
    prompt = build_request(prefill_token, cpu_token, ssd_token, remote_token)

    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": num_answers,
        "stream": True,
        "kv_transfer_params": {"lmcache.skip_save": True},
    }

    start = time.perf_counter()
    first = None
    last = None
    count = 0
    total_gap = 0.0

    timeout = aiohttp.ClientTimeout(total=None)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.post(url, json=payload) as resp:
            resp.raise_for_status()

            async for raw_line in resp.content:
                if not raw_line:
                    continue
                line = raw_line.strip()
                if not line.startswith(b"data: "):
                    continue

                data = line[6:]
                if data == b"[DONE]":
                    break

                now = time.perf_counter()
                if first is None:
                    first = now
                else:
                    total_gap += now - last
                last = now
                count += 1

    ttft = (first - start) if first is not None else 0.0
    itl = (total_gap / (count - 1)) if count > 1 else 0.0
    return ttft, itl, count


# =====================================================================
# Build synthetic prompt
# =====================================================================

def build_request(
    prefill_token: int,
    cpu_token: int,
    ssd_token: int,
    remote_token: int,
    num_questions: int = 10,
) -> List[int]:

    prompt: List[int] = []
    prompt += [8277] * (round(cpu_token / 256) * 256)
    prompt += [8377] * (round(ssd_token / 256) * 256)
    prompt += [8477] * (round(remote_token / 256) * 256)
    prompt += [8177] * prefill_token
    prompt += [8000] * num_questions
    return prompt


# =====================================================================
# Per-row async worker (Writes immediately)
# =====================================================================

async def process_row(
    row: pd.Series,
    target_ts: float,
    args: argparse.Namespace,
    start_time: float,
    file_lock: asyncio.Lock,
    fieldnames: List[str]
) -> None:

    # Wait until the target timestamp is reached
    now = time.perf_counter()
    elapsed = now - start_time
    delay = target_ts - elapsed
    if delay > 0:
        await asyncio.sleep(delay)

    dataset = row["dataset"]
    index_in_dataset = row["index_in_dataset"]
    question_id = row["q_id"]
    prefill_token = int(row["prefill_token"])
    cpu_token = int(row["cpu_token"])
    ssd_token = int(row["ssd_token"])
    remote_token = int(row["remote_token"])
    is_update_entry = bool(row.get("is_update_entry", False))

    cpu_chunks_served = round(cpu_token / 256)
    ssd_chunks_served = round(ssd_token / 256)
    remote_chunks_served = round(remote_token / 256)

    num_answers = 10

    try:
        ttft, itl, num_decoding_tokens = await send_to_vllm(
            prefill_token=prefill_token,
            cpu_token=cpu_token,
            ssd_token=ssd_token,
            remote_token=remote_token,
            num_answers=num_answers,
            port=args.port,
            model=args.model,
        )
    except Exception as e:
        print(f"Error processing question_id {question_id}: {e}")
        ttft, itl, num_decoding_tokens = -1.0, -1.0, -1

    result_row = {
        "dataset": dataset,
        "index_in_dataset": index_in_dataset,
        "question_id": question_id,
        "timestamp": target_ts,
        "ttft": ttft,
        "itl": itl,
        "num_decoding_tokens": num_decoding_tokens,
        "cpu_chunks_served": cpu_chunks_served,
        "ssd_chunks_served": ssd_chunks_served,
        "remote_chunks_served": remote_chunks_served,
        "is_update_entry": is_update_entry,
    }

    # --- Write Row Safely ---
    # We use a lock to ensure lines don't get mixed up if two requests finish simultaneously
    async with file_lock:
        with open(args.output_csv, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writerow(result_row)


# =====================================================================
# Async runner
# =====================================================================

async def async_main(args: argparse.Namespace) -> None:

    df = pd.read_csv(args.input_csv)

    if args.n_rows is not None:
        df = df.head(args.n_rows)

    # --- Determine Scheduling Strategy ---
    if args.time_csv:
        time_df = pd.read_csv(args.time_csv)
        if "relative_seconds" not in time_df.columns:
            raise ValueError("time_csv must contain a 'relative_seconds' column.")
        
        if args.n_rows is not None:
            time_df = time_df.head(args.n_rows)

        if len(time_df) < len(df):
            raise ValueError(f"time_csv rows ({len(time_df)}) < input_csv rows ({len(df)}).")
        target_timestamps = time_df["relative_seconds"].tolist()
    else:
        if args.qps <= 0:
            raise ValueError("QPS must be > 0")
        rng = np.random.default_rng(args.seed)
        gaps = rng.exponential(scale=1.0 / args.qps, size=len(df))
        target_timestamps = np.cumsum(gaps).tolist()

    # --- Initialize Output File ---
    out_dir = os.path.dirname(args.output_csv)
    if out_dir != "":
        os.makedirs(out_dir, exist_ok=True)

    fieldnames = ["dataset", "index_in_dataset", "question_id", "timestamp", "ttft", "itl", "num_decoding_tokens", "cpu_chunks_served", "ssd_chunks_served", "remote_chunks_served", "is_update_entry"]
    
    # Create file and write header immediately
    with open(args.output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

    # Lock to control file writing concurrency
    file_lock = asyncio.Lock()
    start_time = time.perf_counter()
    tasks = []
    for i, (_, row) in enumerate(df.iterrows()):
        target_ts = float(target_timestamps[i])
        tasks.append(
            asyncio.create_task(
                process_row(row, target_ts, args, start_time, file_lock, fieldnames)
            )
        )

    await asyncio.gather(*tasks)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="input_csv", required=True)
    parser.add_argument("--out", dest="output_csv", required=True)
    
    parser.add_argument(
        "--time_csv",
        type=str,
        default=None,
        help="Optional CSV with 'relative_seconds' for scheduling.",
    )
    
    parser.add_argument("--qps", type=float, default=1.0)
    parser.add_argument("--port", type=str, default="8000")
    parser.add_argument("--model", type=str, default="meta-llama/Llama-3.1-8B-Instruct")

    parser.add_argument(
        "--n_rows",
        type=int,
        default=None,
        help="Only run first N rows from CSV",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed for Poisson arrival sampling (fixed default for reproducibility).",
    )

    args = parser.parse_args()
    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()