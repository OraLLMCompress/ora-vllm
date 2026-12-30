"""Measure single-user decode speed on code, math, and prose prompts.

Usage:
    python3 speed.py          # run all 18 prompts from prompts.jsonl
    python3 speed.py 3        # run the first 3 prompts (one per category)
    python3 speed.py --url http://127.0.0.1:8000/v1 3

Decode speed starts at the first streamed token so prompt processing is excluded.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from collections import defaultdict
from pathlib import Path


def _checked_url(url: str) -> str:
    clean = url.rstrip("/")
    if not clean.startswith(("http://", "https://")):
        raise ValueError(f"--url must start with http:// or https://, got {url!r}")
    return clean


def ask(base_url: str, model: str, prompt: str) -> tuple[int, float, float]:
    """Return ``(completion_tokens, ttft_s, decode_s)`` for one streamed request."""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": 8192,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 64,
        "reasoning_effort": "xhigh",
    }
    request = urllib.request.Request(
        f"{base_url}/chat/completions",
        json.dumps(body).encode("utf-8"),
        {"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    first: float | None = None
    tokens = 0
    with urllib.request.urlopen(request, timeout=900) as response:
        for line in response:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            if first is None and any(
                any(value for key, value in choice["delta"].items() if key != "role")
                for choice in chunk["choices"]
            ):
                first = time.perf_counter()
            tokens = (chunk.get("usage") or {}).get("completion_tokens", tokens)
    end = time.perf_counter()
    if first is None or tokens < 2:
        raise RuntimeError("the server sent no answer or no token count")
    return tokens, first - start, end - first


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure single-user decode speed on prompts.jsonl.")
    parser.add_argument("count", nargs="?", type=int, default=None, help="Optional number of prompts to run")
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8000/v1",
        help="OpenAI-compatible server base URL (default: http://127.0.0.1:8000/v1)",
    )
    args = parser.parse_args(argv)
    base_url = _checked_url(args.url)

    with urllib.request.urlopen(f"{base_url}/models", timeout=10) as response:
        model = json.load(response)["data"][0]["id"]

    with Path(__file__).with_name("prompts.jsonl").open(encoding="utf-8") as f:
        prompts = [json.loads(line) for line in f if line.strip()]
    if args.count is not None:
        if args.count < 1:
            parser.error("count must be >= 1")
        prompts = prompts[: args.count]

    ask(base_url, model, prompts[0]["prompt"])  # warm-up, not counted
    totals: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for item in prompts:
        tokens, wait_s, decode_s = ask(base_url, model, item["prompt"])
        speed = (tokens - 1) / decode_s
        print(
            f"{item['category']:6} {tokens:5} tokens  first token {wait_s * 1000:4.0f} ms  {speed:6.1f} tok/s",
            flush=True,
        )
        totals[item["category"]][0] += tokens - 1
        totals[item["category"]][1] += decode_s

    speeds = {cat: tok / sec for cat, (tok, sec) in totals.items()}
    print("\n" + "  ".join(f"{cat} {spd:.0f}" for cat, spd in speeds.items()))
    harmonic = len(speeds) / sum(1.0 / spd for spd in speeds.values())
    print(f"average {harmonic:.0f} tok/s (each category counts the same)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
