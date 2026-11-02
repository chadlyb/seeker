#!/usr/bin/env python3
"""Checks how well a layer's FFN input predicts experts further ahead, using each target layer's gate.

The runtime guesses one layer ahead, which leaves about one read's time for the guess to land. This
measures what guessing H layers ahead catches, on cache misses under a simulated LRU. Input comes
from predictor_data.py.

    horizon_check.py DATA_DIR [--slots 4893] [--warm 0.7]
"""

import argparse
import json
from collections import OrderedDict
from pathlib import Path

import numpy as np

DIM = 5120


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("--slots", type=int, default=4893)
    ap.add_argument("--warm", type=float, default=0.7)
    a = ap.parse_args()
    routes = [json.loads(x) for x in (a.data / "routes.jsonl").read_text().splitlines()]
    routes = [r for r in routes if len(r) == 40]
    idx = np.array(routes, dtype=np.int32)
    n, start = len(routes), int(len(routes) * a.warm)
    K = 6
    hs = [np.memmap(a.data / f"h{i:02d}.bin", dtype=np.float16, mode="r").reshape(-1, DIM)[start:n].astype(np.float32) for i in range(40)]
    gates = [(np.load(a.data / f"gate{i:02d}.npy"), np.load(a.data / f"bias{i:02d}.npy")) for i in range(40)]
    for horizon in (1, 2, 3, 5, 8):
        guess = {}
        for layer in range(horizon, 40):
            gate, bias = gates[layer]
            score = np.sqrt(np.logaddexp(hs[layer - horizon] @ gate.T, 0.0)) + bias
            guess[layer] = np.argsort(-score, axis=1)[:, :K]
        for k in (3, 6):
            lru = OrderedDict()

            def touch(key):
                if key in lru:
                    lru.move_to_end(key)
                    return
                while len(lru) >= a.slots:
                    lru.popitem(last=False)
                lru[key] = 1

            for t in range(start):
                for layer in range(40):
                    for e in idx[t, layer].tolist():
                        touch((layer, e))
            routed = recalled = misses = caught = wasted = 0
            for t in range(n - start):
                row = idx[start + t]
                for layer in range(40):
                    want = set(row[layer].tolist())
                    missed = {e for e in want if (layer, e) not in lru}
                    if layer in guess:
                        g = set(guess[layer][t, :k].tolist())
                        routed += len(want)
                        recalled += len(want & g)
                        misses += len(missed)
                        caught += len(missed & g)
                        wasted += sum(1 for e in g - want if (layer, e) not in lru)
                    for e in want:
                        touch((layer, e))
            print(json.dumps({
                "horizon": horizon, "k": k, "recall_all": round(recalled / routed, 3), "misses_per_token": round(misses / (n - start), 2),
                "caught_per_token": round(caught / (n - start), 2), "miss_recall": round(caught / max(misses, 1), 3),
                "wasted_per_token": round(wasted / (n - start), 2),
            }), flush=True)


if __name__ == "__main__":
    main()
