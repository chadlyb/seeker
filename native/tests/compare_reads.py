#!/usr/bin/env python3
"""Compares expert reads per token between the reference runtime and dsnative, span by span.

Takes a timing dump from smoke/dump_reference.py (its steps.jsonl carries the expert store's running
counts) and dsn_run's output on the same dump. The two count misses differently: the reference
counts a guessed expert whose read hasn't landed as a miss, and dsnative counts it as a hit. So
"reads" (every record read, guesses included) is the measure that compares directly.

    compare_reads.py DUMP_DIR DSN_RUN_JSONL [--span 200]
"""

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump", type=Path)
    ap.add_argument("run", type=Path)
    ap.add_argument("--span", type=int, default=200)
    a = ap.parse_args()

    meta = json.loads((a.dump / "meta.json").read_text())
    slots = meta.get("expert_slots", {})
    print("reference slots per slab:", {v: sorted(k for k, s in slots.items() if s == v)[:3] + ["..."] for v in set(slots.values())})
    ref = [json.loads(line) for line in open(a.dump / "steps.jsonl")]
    run = [json.loads(line) for line in open(a.run) if '"event": "step"' in line]
    run_total = next((json.loads(line) for line in open(a.run) if '"event": "run"' in line), {})
    # one main-layer record; the reference's byte counts are divided by it
    rec = 18808832

    n_steps = min(len(ref), len(run))
    edges = list(range(0, n_steps - 1, a.span)) + [n_steps - 1]
    for lo, hi in zip(edges, edges[1:]):
        n = hi - lo
        r0, r1, s0, s1 = ref[lo], ref[hi], run[lo], run[hi]
        print(json.dumps({
            "steps": f"{r0['step']}-{r1['step']}",
            "ref_ms": round((r1["t"] - r0["t"]) / n * 1e3, 1),
            "ref_misses": round((r1["misses"] - r0["misses"]) / n, 1),
            "ref_guess_hits": round((r1["prefetch_hits"] - r0["prefetch_hits"]) / n, 1),
            "ref_reads": round((r1["read_bytes"] - r0["read_bytes"]) / n / rec, 1),
            "ref_guess_reads": round((r1["spec_bytes"] - r0["spec_bytes"]) / n / rec, 1),
            "ref_wait_ms": round((r1["read_wait"] - r0["read_wait"]) / n * 1e3, 1),
            "dsn_ms": round((s1["t"] - s0["t"]) / n * 1e3, 1),
            "dsn_misses": round((s1["misses"] - s0["misses"]) / n, 1),
            "dsn_wait_ms": round((s1["read_wait"] - s0["read_wait"]) / n * 1e3, 1),
        }))
    if run_total:
        print(json.dumps({"dsn_whole_run": {k: run_total[k] for k in ("misses_per_token", "spec_reads_per_token", "spec_used_per_token")},
                          "dsn_reads_per_token": round(run_total["misses_per_token"] + run_total["spec_reads_per_token"], 1)}))


if __name__ == "__main__":
    main()
