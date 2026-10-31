#!/usr/bin/env python3
"""Smoke test of the audited DeepInfer-Mac runtime against our build. See ../AUDIT.md.

Runs a few short greedy prompts, formatted by DeepSeek's own encoding.py, and prints the
generated text plus speed and memory. Run it through run-smoke.sh, which applies the sandbox.

    smoke.py --code DIR --model DIR [--cache-gb 32] [--max-tokens 64]
"""

import argparse
import json
import resource
import sys
import time
from pathlib import Path

PROMPTS = [
    "What is the capital of France? Answer in one sentence.",
    "Write a Python function that reverses a string. Reply with only the code.",
    "A train leaves at 3:15 pm and the trip takes 2 hours 50 minutes. When does it arrive?",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", type=Path, required=True, help="folder holding the reduced deepinfer_mac copy")
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--cache-gb", type=float, default=32.0)
    ap.add_argument("--max-tokens", type=int, default=64)
    a = ap.parse_args()
    sys.path[:0] = [str(a.code), str(a.model)]  # the build folder holds DeepSeek's encoding.py

    import mlx.core as mx
    from deepinfer_mac.engine import EOS_ID, LLM, SamplingParams
    from encoding import encode_messages

    def memory():
        return {
            "peak_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30, 2),
            "mlx_active_gib": round(mx.get_active_memory() / 2**30, 2),
            "mlx_peak_gib": round(mx.get_peak_memory() / 2**30, 2),
        }

    t0 = time.perf_counter()
    llm = LLM(a.model, expert_cache_gb=a.cache_gb)
    print(json.dumps({"event": "loaded", "load_s": round(time.perf_counter() - t0, 1), **memory()}), flush=True)

    for question in PROMPTS:
        llm.reset()  # no prefix reuse: each prompt starts cold in the model, warm in the cache
        text = encode_messages([{"role": "user", "content": question}], thinking_mode="chat")
        ids = llm.tokenizer.encode(text, add_special_tokens=False).ids
        print(f"\n=== {question}\nprompt tokens: {len(ids)}, first id: {ids[0]}", flush=True)
        out, shown = [], ""
        t = time.perf_counter()
        first = None
        for o in llm.stream(ids, SamplingParams(temperature=0, max_tokens=a.max_tokens)):
            if first is None:
                first = time.perf_counter() - t
            if o.token_id == EOS_ID:
                break
            out.append(o.token_id)
            decoded = llm.tokenizer.decode(out, skip_special_tokens=False)
            if not decoded.endswith("\N{REPLACEMENT CHARACTER}"):
                print(decoded[len(shown):], end="", flush=True)
                shown = decoded
        print(flush=True)
        print(json.dumps({"event": "stats", "first_token_s": round(first, 1), **llm.last_stats, **memory()}), flush=True)


if __name__ == "__main__":
    main()
