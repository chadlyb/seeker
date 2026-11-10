#!/usr/bin/env python3
"""Summarizes a dsn_run over a real agent session, split by turn kind.

The dump comes from smoke/dump_reference.py --trajectory --no-decode: the reference prefills the
session's first turn, and dsn_run decodes every later token. Reply tokens are what the session
decoded, so their figures are the benchmark. Prompt tokens (tool results) are decoded one at a
time here, where a real session would prefill them; they matter only for what they leave in the
expert cache.

Reads are misses plus guessed reads: every record read from the SSD. NLL is the mean over the
kind's steps of the next text token's NLL, which dsn_run prints per step.

    session_bench.py DUMP_DIR DSN_RUN_JSONL
"""

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump", type=Path)
    ap.add_argument("run", type=Path)
    a = ap.parse_args()

    meta = json.loads((a.dump / "meta.json").read_text())
    kind = []
    for k, n in meta["turns"]:
        kind += [k] * n
    steps = [json.loads(line) for line in open(a.run) if '"event": "step"' in line]

    tot = {k: {"tokens": 0, "s": 0.0, "misses": 0, "reads": 0, "wait": 0.0, "nll": 0.0, "nll_n": 0} for k in ("prompt", "reply")}
    turns, prev = [], None
    for s in steps:
        k = kind[s["step"]]
        d = {"s": s["t"], "misses": s["misses"], "reads": s["misses"] + s["spec_reads"], "wait": s["read_wait"]}
        if prev is not None:
            row = tot[k]
            row["tokens"] += 1
            for f in ("s", "misses", "reads", "wait"):
                row[f] += d[f] - prev[f]
            if s.get("nll") is not None:
                row["nll"] += s["nll"]
                row["nll_n"] += 1
            if not turns or turns[-1]["kind"] != k or s["step"] != turns[-1]["last"] + 1:
                turns.append({"kind": k, "first": s["step"], "tokens": 0, "s": 0.0, "reads": 0})
            t = turns[-1]
            t["last"], t["tokens"], t["s"], t["reads"] = s["step"], t["tokens"] + 1, t["s"] + d["s"] - prev["s"], t["reads"] + d["reads"] - prev["reads"]
        prev = d

    for k, row in tot.items():
        n = max(row["tokens"], 1)
        print(json.dumps({"kind": k, "tokens": row["tokens"], "ms_per_token": round(row["s"] / n * 1e3, 1), "tok_s": round(n / row["s"], 2) if row["s"] else 0,
                          "misses_per_token": round(row["misses"] / n, 1), "reads_per_token": round(row["reads"] / n, 1),
                          "read_wait_ms": round(row["wait"] / n * 1e3, 1),
                          "nll": round(row["nll"] / row["nll_n"], 5) if row["nll_n"] else None}))
    for t in turns:
        if t["kind"] == "reply":
            n = t["tokens"]
            print(json.dumps({"reply_from": t["first"], "tokens": n, "ms_per_token": round(t["s"] / n * 1e3, 1),
                              "reads_per_token": round(t["reads"] / n, 1)}))


if __name__ == "__main__":
    main()
