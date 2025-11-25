#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
run.py — Async pipeline for sending requests to vLLM and recording TTFT/ITL.

Usage:
    python run.py --in input.csv --out output.csv

Input CSV schema:
    dataset, index_in_dataset, context,
    0p1_score ... 0p9_score,
    question, timestamp (optional; ignored)

Pipeline summary:
    • Load the CSV.
    • For each row i, schedule execution time t = i / qps.
    • At time t:
         - name = f"{dataset}:{index_in_dataset}"
         - hit, data = StorageManager.check(name)

      If MISS:
         - Call send_to_vllm() with full uncompressed token counts.
         - Insert entry via create_and_place() using the rate–score profile.

      If HIT:
         - Extract (rate, device)
         - Compute:
               effective_tokens = num_context_tokens * (1 - rate)
                                   + num_question_tokens
         - Call send_to_vllm() using this effective token count.

      Always record:
         - timestamp (i / qps)
         - hit / miss
         - selected rate + device
         - TTFT and ITL

    • Save all results to output CSV.
"""

import argparse
import asyncio
import time
from typing import Tuple, Any, Dict
import os
import pandas as pd
import aiohttp

from components import StorageManager  # Ensure components.py is in the same directory


# =====================================================================
# Async vLLM streaming request
# =====================================================================

async def send_to_vllm(effective_context_tokens: int, num_question_tokens: int, device: str, max_tokens: int, dummy_run: bool) -> Tuple[float, float]:
    """
    Send a streaming request to vLLM and compute:
        - TTFT: time from request to first token
        - ITL:  mean inter-token latency
    """
    port = os.getenv("PORT", "8000")
    url = f"http://localhost:{port}/v1/completions"
    model = os.getenv("MODEL", "meta-llama/Llama-3.1-8B-Instruct")

    prompt = build_request(effective_context_tokens, num_question_tokens, device)

    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "stream": True,
        "kv_transfer_params": {
            "lmcache.skip_save": True
        }
    }

    start = time.perf_counter()
    first = None
    last = None
    count = 0
    total_gap = 0.0

    timeout = aiohttp.ClientTimeout(total=None)
    if not dummy_run:
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(url, json=payload) as resp:
                resp.raise_for_status()

                # Parse SSE-like streaming responses: lines begin with "data: "
                async for raw_line in resp.content:
                    if not raw_line:
                        continue
                    line = raw_line.strip()
                    if not line or not line.startswith(b"data: "):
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
# Utility helpers
# =====================================================================

def build_request(effective_context_tokens: int, num_questions: int, device: str) -> list[int]:
    """
    Build a synthetic prompt represented as token IDs.
    """
    if device == None:
        return [128000] + [8177] * (effective_context_tokens - 1) + [8000] * num_questions
    elif device == "cpu":
        return [128000] + [8277] * (effective_context_tokens - 1) + [8000] * num_questions
    elif device == "ssd":
        return [128000] + [8377] * (effective_context_tokens - 1) + [8000] * num_questions
    elif device == "remote":
        return [128000] + [8477] * (effective_context_tokens - 1) + [8000] * num_questions


def build_rate_score(row: pd.Series) -> Dict[float, float]:
    """
    Extract compression-rate → score mapping from row:
        0p1_score → 0.1
        ...
        0p9_score → 0.9
    Also inject:
        rate 0.0 → score 1.0
    """
    mapping = [
        ("0p1_score", 0.1),
        ("0p2_score", 0.2),
        ("0p3_score", 0.3),
        ("0p4_score", 0.4),
        ("0p5_score", 0.5),
        ("0p6_score", 0.6),
        ("0p7_score", 0.7),
        ("0p8_score", 0.8),
        ("0p9_score", 0.9),
    ]
    rate_score: Dict[float, float] = {}

    for col, r in mapping:
        if col in row and pd.notna(row[col]):
            rate_score[r] = float(row[col])

    rate_score[0] = 1.0
    return rate_score


# =====================================================================
# Per-row async worker
# =====================================================================

async def process_row(
    i: int,
    row: pd.Series,
    args: argparse.Namespace,
    mgr: StorageManager,
    start_time: float,
    results: list,
) -> None:
    """
    Execute one scheduled request:
        • sleep until time t = i / qps
        • check cache
        • compute effective tokens
        • call vLLM
        • write result entry
    """

    target_ts = i / args.qps

    # Wait until scheduled time
    now = time.perf_counter()
    elapsed = now - start_time
    delay = target_ts - elapsed
    if delay > 0:
        await asyncio.sleep(delay)

    dataset = row["dataset"]
    index_in_dataset = row["index_in_dataset"]
    question_id = row["question_id"]
    num_context_tokens = row.get("num_context_tokens", None)
    num_question_tokens = row.get("num_question_tokens", None)
    num_answer_tokens = row.get("num_answer_tokens", None)

    rate = 0
    device = None

    name = f"{dataset}:{index_in_dataset}"
    rate_score = build_rate_score(row)

    hit, data = await mgr.get_or_create(name, num_context_tokens, rate_score)

    if hit:
        rate, device = data

    ttft, itl = await send_to_vllm(
        effective_context_tokens=int(num_context_tokens*(1-rate)),
        num_question_tokens=num_question_tokens,
        device=device,
        max_tokens=num_answer_tokens,
        dummy_run=args.dummy_run,
    )

    results.append(
        {
            "dataset": dataset,
            "index_in_dataset": index_in_dataset,
            "question_id": question_id,
            "timestamp": target_ts,
            "hit": bool(hit),
            "rate": rate,
            "device": device,
            "ttft": ttft,
            "itl": itl,
        }
    )


# =====================================================================
# Async runner
# =====================================================================

async def async_main(args: argparse.Namespace) -> None:
    """
    Load CSV, schedule one async task per row, gather results, and save output.
    """
    df = pd.read_csv(args.input_csv)

    mgr = StorageManager()
    results = []
    start_time = time.perf_counter()

    tasks = []
    for i, (_, row) in enumerate(df.iterrows()):
        tasks.append(
            asyncio.create_task(process_row(i, row, args, mgr, start_time, results))
        )

    await asyncio.gather(*tasks)

    pd.DataFrame(results).to_csv(args.output_csv, index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="input_csv", required=True)
    parser.add_argument("--out", dest="output_csv", required=True)
    parser.add_argument("--qps", type=float, default=1.0)
    parser.add_argument("--dummy-run", action="store_true")
    args = parser.parse_args()

    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
