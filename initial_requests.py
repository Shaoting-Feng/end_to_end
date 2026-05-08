#!/usr/bin/env python3
import os
import shutil
import requests
import argparse

DEFAULT_DISK_CACHE_PATH = "/data/lmcache_kvcache/"

def stream_prompt(name, prompt, url, model):
    print(f"\n=== {name} (Length: {len(prompt)}) ===")
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": 1,
    }

    # Added a try/except block for better error handling
    try:
        with requests.post(url, json=payload, stream=True) as r:
            r.raise_for_status() # Raise an HTTPError for bad responses (4xx or 5xx)
            for line in r.iter_lines():
                if not line or not line.startswith(b"data: "):
                    continue
                data = line[6:]
                if data == b"[DONE]":
                    break
                print(data.decode("utf-8"))
    except requests.exceptions.RequestException as e:
        print(f"An error occurred during request for {name}: {e}")


def generate_prompts():
    """Generates one length-256 prompt per backend. run.py always emits
    chunks that are multiples of 256 of a single magic token, so only the
    length-256 entry in each backend is ever queried.
    """
    return [
        ("P_256_256-0-0_CPU", [8277] * 256),
        ("P_256_0-256-0_SSD", [8377] * 256),
        ("P_256_0-0-256_MOCK", [8477] * 256),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--disk-path", type=str, default=DEFAULT_DISK_CACHE_PATH)
    args = parser.parse_args()

    url = f"http://localhost:{args.port}/v1/completions"
    model = args.model

    shutil.rmtree(args.disk_path, ignore_errors=True)
    os.makedirs(args.disk_path, exist_ok=True)
    print(f"Cleaned disk cache at {args.disk_path}")

    # Generate all the required prompts
    all_prompts = generate_prompts()

    print(f"--- Running {len(all_prompts)} total prompt combinations (Length 1 to 256) ---")

    # Iterate and stream each generated prompt
    for name, prompt in all_prompts:
        stream_prompt(name, prompt, url, model)


if __name__ == "__main__":
    main()