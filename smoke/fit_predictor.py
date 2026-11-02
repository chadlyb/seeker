#!/usr/bin/env python3
"""Tests whether a learned map predicts the next layer's experts better than the runtime's guess.

The runtime guesses layer L+1's experts by running L+1's gate on layer L's FFN input. This fits a
ridge regression per layer from that same input to L+1's routed experts, on the first part of a
session, and compares both on the rest. It reports recall on all routed experts, and on cache misses
under a simulated LRU, which are the only guesses that save a read.

    fit_predictor.py DATA_DIR [--slots 4893] [--train 0.7]
"""

import argparse
import json
from collections import OrderedDict
from pathlib import Path

import numpy as np

DIM = 5120
ROUTED = 384


def topk(scores, k):
    return np.argpartition(-scores, k - 1, axis=1)[:, :k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("--slots", type=int, default=4893)
    ap.add_argument("--train", type=float, default=0.7)
    ap.add_argument("--lambdas", default="1,10,100,1000")
    a = ap.parse_args()

    routes = [json.loads(line) for line in (a.data / "routes.jsonl").read_text().splitlines()]
    routes = [r for r in routes if len(r) == 40]
    n = len(routes)
    split = int(n * a.train)
    idx = np.array(routes, dtype=np.int32)  # [tokens, layers, 6]
    print(json.dumps({"event": "data", "tokens": n, "train": split}), flush=True)

    lambdas = [float(x) for x in a.lambdas.split(",")]
    guesses = {}  # name -> [test tokens, layers-1, K] of ranked experts
    K = 12
    gate_guess = np.zeros((n - split, 39, K), dtype=np.int32)
    ridge_guess = np.zeros((n - split, 39, K), dtype=np.int32)
    picked = []
    for layer in range(39):
        h = np.memmap(a.data / f"h{layer:02d}.bin", dtype=np.float16, mode="r").reshape(-1, DIM)[:n].astype(np.float32)
        gate = np.load(a.data / f"gate{layer + 1:02d}.npy")
        bias = np.load(a.data / f"bias{layer + 1:02d}.npy")
        test = h[split:]
        score = np.sqrt(np.logaddexp(test @ gate.T, 0.0)) + bias
        gate_guess[:, layer] = np.argsort(-score, axis=1)[:, :K]

        fit_end = int(split * 0.8)
        y = np.zeros((split, ROUTED), dtype=np.float32)
        np.put_along_axis(y, idx[:split, layer + 1], 1.0, axis=1)
        mean_x, mean_y = h[:fit_end].mean(0), y[:fit_end].mean(0)
        xtx = (h[:fit_end] - mean_x).T @ (h[:fit_end] - mean_x)
        xty = (h[:fit_end] - mean_x).T @ (y[:fit_end] - mean_y)
        eye = np.eye(DIM, dtype=np.float32)
        scale = np.trace(xtx) / DIM
        best = (-1.0, None, None)
        for lam in lambdas:
            w = np.linalg.solve(xtx + lam * scale * eye, xty)
            val = (h[fit_end:split] - mean_x) @ w + mean_y
            hit = np.take_along_axis(y[fit_end:split], topk(val, 6), axis=1).mean()
            if hit > best[0]:
                best = (float(hit), lam, w)
        picked.append(best[1])
        ridge = (test - mean_x) @ best[2] + mean_y
        ridge_guess[:, layer] = np.argsort(-ridge, axis=1)[:, :K]
        del h
        print(json.dumps({"event": "layer", "layer": layer, "val_precision_top6": round(best[0], 3), "lambda": best[1]}), flush=True)
    guesses = {"gate": gate_guess, "ridge": ridge_guess}

    # Warm an LRU on the training tokens, then score the guesses on the test tokens.
    for name, guess in guesses.items():
        for k in (3, 6, 12):
            lru = OrderedDict()

            def touch(key):
                if key in lru:
                    lru.move_to_end(key)
                    return True
                while len(lru) >= a.slots:
                    lru.popitem(last=False)
                lru[key] = 1
                return False

            for t in range(split):
                for layer in range(40):
                    for e in idx[t, layer].tolist():
                        touch((layer, e))
            routed = recalled = misses = caught = wasted = 0
            for t in range(n - split):
                row = idx[split + t]
                for layer in range(40):
                    want = set(row[layer].tolist())
                    guessed = set(guess[t, layer - 1, :k].tolist()) if layer else set()
                    if layer:
                        routed += len(want)
                        recalled += len(want & guessed)
                    missed = {e for e in want if (layer, e) not in lru}
                    misses += len(missed)
                    caught += len(missed & guessed)
                    wasted += sum(1 for e in guessed - want if (layer, e) not in lru)
                    for e in want:
                        touch((layer, e))
            print(json.dumps({
                "predictor": name, "k": k, "recall_all": round(recalled / routed, 3), "misses_per_token": round(misses / (n - split), 2),
                "misses_caught_per_token": round(caught / (n - split), 2), "miss_recall": round(caught / max(misses, 1), 3),
                "wasted_reads_per_token": round(wasted / (n - split), 2),
            }), flush=True)


if __name__ == "__main__":
    main()
