#!/usr/bin/env python3
"""What a prefill of the session's prompt turns would read: per turn, the experts its tokens route
to, and how many an LRU expert cache already holds when the turn starts.

The routes come from `dsn_run --dump-routes` over a session dump (one-row steps from the dump's
prefill position on), so they are the routes a prefill of the same tokens would take. The cache is
simulated: an LRU over every routed expert, in step order, as decoding one token at a time fills
it (no guesses). With bounded replay, layers 0..last_source see the whole turn and the later
layers only its last `keep` tokens.

    prefill_union.py DUMP_DIR ROUTES_FILE [--layers 40] [--k 6] [--slots 5425] [--last-source 20] [--keep 140]
"""

import argparse
import json
import random
from collections import OrderedDict
from pathlib import Path

RECORD_MB = 18.8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump", type=Path)
    ap.add_argument("routes", type=Path)
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--slots", type=int, default=5425, help="cache slots: 95 GiB of 18.8 MB records")
    ap.add_argument("--last-source", type=int, default=20)
    ap.add_argument("--keep", type=int, default=140)
    a = ap.parse_args()

    meta = json.loads((a.dump / "meta.json").read_text())
    kind = []
    for k, n in meta["turns"]:
        kind += [k] * n
    raw = a.routes.read_bytes()
    per = a.layers * a.k
    steps = len(raw) // (2 * per)
    first = meta["prefill"]
    vals = memoryview(raw).cast("H")
    route = [[tuple(vals[(s * a.layers + l) * a.k : (s * a.layers + l + 1) * a.k]) for l in range(a.layers)] for s in range(steps)]
    enc = range(a.last_source + 1)
    dec = range(a.last_source + 1, a.layers)

    # the session's prompt turns: runs of prompt-kind steps
    turns, s = [], 0
    while s < steps:
        if kind[first + s] != "prompt":
            s += 1
            continue
        e = s
        while e < steps and kind[first + e] == "prompt":
            e += 1
        turns.append((s, e))
        s = e

    def records(s0, s1, layers):
        return {(l, x) for t in range(s0, s1) for l in layers for x in route[t][l]}

    # LRU over the steps; the cache's contents at each turn's start
    lru, at_start, nt = OrderedDict(), {}, 0
    starts = {s0 for s0, _ in turns}
    for t in range(steps):
        if t in starts:
            at_start[t] = set(lru)
        for l in range(a.layers):
            for x in route[t][l]:
                key = (l, x)
                lru.pop(key, None)
                lru[key] = None
                if len(lru) > a.slots:
                    lru.popitem(last=False)

    tot = {"tokens": 0, "enc": 0, "dec": 0, "hit": 0}
    for s0, s1 in turns:
        n = s1 - s0
        e_rec = records(s0, s1, enc)
        d_rec = records(max(s0, s1 - a.keep), s1, dec)
        need = e_rec | d_rec
        hit = len(need & at_start[s0])
        miss = len(need) - hit
        tot["tokens"] += n
        tot["enc"] += len(e_rec)
        tot["dec"] += len(d_rec)
        tot["hit"] += hit
        print(json.dumps({"turn_from": first + s0, "tokens": n, "enc_experts_per_layer": round(len(e_rec) / len(enc), 1),
                          "dec_experts_per_layer": round(len(d_rec) / len(dec), 1), "records": len(need), "cached": hit,
                          "read_gb": round(miss * RECORD_MB / 1000, 1), "all_gb": round(len(need) * RECORD_MB / 1000, 1)}))

    # chunks of fixed size from the prompt steps: mean experts per encoder layer
    prompt_steps = [t for s0, s1 in turns for t in range(s0, s1)]
    rng = random.Random(1)
    for size in (8, 32, 100, 300, 1000, 3000):
        if size > len(prompt_steps):
            break
        vals_ = []
        for _ in range(20):
            i = rng.randrange(0, len(prompt_steps) - size + 1)
            ts = prompt_steps[i : i + size]
            vals_.append(sum(len({x for t in ts for x in route[t][l]}) for l in enc) / len(enc))
        print(json.dumps({"chunk": size, "enc_experts_per_layer": round(sum(vals_) / len(vals_), 1)}))
    print(json.dumps({"summary": tot}))


if __name__ == "__main__":
    main()
