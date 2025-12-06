#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
run.py — Async pipeline for sending requests to vLLM and recording TTFT/ITL.

Usage:
    python run.py --in input.csv --out output.csv [--qps 1.0] [--port 8000] [--model MODEL] [--n_rows N]
"""

import argparse
import asyncio
import time
from typing import Tuple, List
import pandas as pd
import aiohttp
import os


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
    return ttft, itl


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
    prompt += [8177] * prefill_token
    prompt += [8277] * (round(cpu_token / 256) * 256)
    prompt += [8377] * (round(ssd_token / 256) * 256)
    prompt += [8477] * (round(remote_token / 256) * 256)
    prompt += [8000] * num_questions
    return prompt


# =====================================================================
# Per-row async worker
# =====================================================================

async def process_row(
    i: int,
    row: pd.Series,
    args: argparse.Namespace,
    start_time: float,
    results: list,
) -> None:

    target_ts = i / args.qps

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

    ttft, itl = await send_to_vllm(
        prefill_token=prefill_token,
        cpu_token=cpu_token,
        ssd_token=ssd_token,
        remote_token=remote_token,
        num_answers=10,
        port=args.port,
        model=args.model,
    )

    results.append(
        {
            "dataset": dataset,
            "index_in_dataset": index_in_dataset,
            "question_id": question_id,
            "timestamp": target_ts,
            "ttft": ttft,
            "itl": itl,
        }
    )


# =====================================================================
# Async runner
# =====================================================================

async def async_main(args: argparse.Namespace) -> None:

    df = pd.read_csv(args.input_csv)

    # NEW: limit number of rows
    if args.n_rows is not None:
        df = df.head(args.n_rows)

    results = [];
    start_time = time.perf_counter()

    tasks = []
    for i, (_, row) in enumerate(df.iterrows()):
        tasks.append(
            asyncio.create_task(process_row(i, row, args, start_time, results))
        )

    await asyncio.gather(*tasks)

    # --- Create directory if not exists ---
    out_dir = os.path.dirname(args.output_csv)
    if out_dir != "":
        os.makedirs(out_dir, exist_ok=True)

    pd.DataFrame(results).to_csv(args.output_csv, index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="input_csv", required=True)
    parser.add_argument("--out", dest="output_csv", required=True)
    parser.add_argument("--qps", type=float, default=1.0)
    parser.add_argument("--port", type=str, default="8000")
    parser.add_argument("--model", type=str, default="meta-llama/Llama-3.1-8B-Instruct")

    # NEW ARGUMENT
    parser.add_argument(
        "--n_rows",
        type=int,
        default=None,
        help="Only run first N rows from CSV (default: all rows)",
    )

    args = parser.parse_args()
    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
