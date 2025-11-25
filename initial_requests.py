#!/usr/bin/env python3
import requests

PROMPT_CPU  = [128000] + [8277] * 70000
PROMPT_SSD  = [128000] + [8377] * 70000
PROMPT_MOCK = [128000] + [8477] * 70000

url = "http://localhost:8000/v1/completions"

def stream_prompt(name, prompt):
    print(f"\n=== {name} ===")
    payload = {
        "model": "meta-llama/Llama-3.1-8B-Instruct",
        "prompt": prompt,
        "max_tokens": 1,
    }

    with requests.post(url, json=payload, stream=True) as r:
        for line in r.iter_lines():
            if not line or not line.startswith(b"data: "):
                continue
            data = line[6:]
            if data == b"[DONE]":
                break
            print(data.decode("utf-8"))

def main():
    stream_prompt("CPU", PROMPT_CPU)
    stream_prompt("SSD", PROMPT_SSD)
    stream_prompt("MOCK", PROMPT_MOCK)

if __name__ == "__main__":
    main()
