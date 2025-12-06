#!/usr/bin/env python3
import requests
import argparse
import random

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
    """Generates prompts of length X=1 to 256, containing only one type of token 
       (8277, 8377, or 8477) per prompt.
    """
    prompts = []
    
    # Iterate over total length X from 1 to 256
    for total_len in range(1, 257):
        
        # 1. Pure 8277 Prompts
        N_8277, N_8377, N_8477 = total_len, 0, 0
        prompt_8277 = ([8277] * total_len)
        name_8277 = f"P_{total_len:03d}_{N_8277}-{N_8377}-{N_8477}_CPU"
        prompts.append((name_8277, prompt_8277))
        
        # 2. Pure 8377 Prompts
        N_8277, N_8377, N_8477 = 0, total_len, 0
        prompt_8377 = ([8377] * total_len)
        name_8377 = f"P_{total_len:03d}_{N_8277}-{N_8377}-{N_8477}_SSD"
        prompts.append((name_8377, prompt_8377))
        
        # 3. Pure 8477 Prompts
        N_8277, N_8377, N_8477 = 0, 0, total_len
        prompt_8477 = ([8477] * total_len)
        name_8477 = f"P_{total_len:03d}_{N_8277}-{N_8377}-{N_8477}_MOCK"
        prompts.append((name_8477, prompt_8477))
                    
    return prompts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", type=str, required=True)
    args = parser.parse_args()

    url = f"http://localhost:{args.port}/v1/completions"
    model = args.model
    
    # Generate all the required prompts
    all_prompts = generate_prompts()

    print(f"--- Running {len(all_prompts)} total prompt combinations (Length 1 to 256) ---")

    # Iterate and stream each generated prompt
    for name, prompt in all_prompts:
        stream_prompt(name, prompt, url, model)


if __name__ == "__main__":
    main()