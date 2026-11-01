#!/usr/bin/env python3
"""Collects fresh continuations from Fireworks for the test prompts in a test set. See ../QUALITY.md.

Writes a set that score_official.py can read: prompts/, continuations/ and responses/. Standard
library only. The API key comes from FW_KEY and is never written anywhere.

    FW_KEY=... collect_fireworks.py --prompts DIR --out DIR --model NAME --max-tokens 32
"""

import argparse
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = "https://api.fireworks.ai/inference/v1/chat/completions"


def collect(case, a, key):
    prompt = (a.prompts / f"{case}.txt").read_text()
    body = {
        "model": f"accounts/fireworks/models/{a.model}",
        "messages": [{"role": "user", "content": prompt}],
        "thinking": {"type": "disabled"},
        "temperature": 1,
        "max_tokens": a.max_tokens,
        "logprobs": True,
        "top_logprobs": 5,
    }
    req = urllib.request.Request(URL, json.dumps(body).encode(), {
        "Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "curl/8",
    })
    last = None
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                resp = json.load(r)
            choice = resp["choices"][0]
            if not choice["logprobs"]["content"] or choice["message"].get("reasoning_content"):
                raise ValueError("response has no logprobs, or it has reasoning")
            shutil.copy(a.prompts / f"{case}.txt", a.out / "prompts" / f"{case}.txt")
            (a.out / "continuations" / f"{case}.txt").write_text(choice["message"]["content"])
            (a.out / "responses" / f"{case}.json").write_text(json.dumps(resp, indent=1))
            return case, resp["usage"]["prompt_tokens"], len(choice["logprobs"]["content"]), None
        except (urllib.error.URLError, ValueError, KeyError, TimeoutError) as e:
            last = str(e)[:200]
            time.sleep(5 * (attempt + 1))
    return case, 0, 0, last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-tokens", type=int, required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    key = os.environ["FW_KEY"]
    for d in ("prompts", "continuations", "responses"):
        (a.out / d).mkdir(parents=True, exist_ok=True)
    cases = sorted(p.stem for p in a.prompts.glob("case_*.txt"))
    with ThreadPoolExecutor(a.workers) as pool:
        rows = list(pool.map(lambda c: collect(c, a, key), cases))
    failed = [r for r in rows if r[3]]
    for r in failed:
        print("failed", r[0], r[3], file=sys.stderr)
    print(json.dumps({
        "model": a.model, "cases": len(cases), "failed": len(failed), "prompt_tokens": sum(r[1] for r in rows),
        "output_tokens": sum(r[2] for r in rows), "collected_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }))
    (a.out / "collection.json").write_text(json.dumps({
        "provider": "fireworks", "model": a.model, "temperature": 1, "thinking": "disabled", "max_tokens": a.max_tokens,
        "top_logprobs": 5, "collected_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }, indent=1))


if __name__ == "__main__":
    main()
