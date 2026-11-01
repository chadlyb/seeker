#!/usr/bin/env python3
"""Times MLX's quantized multiply on random weights: FP4 (mxfp4) against affine. See ../PERFORMANCE.md.

Mirrors the runtime's decode step: gate, up and down projections of routed experts, through gather_qmm
over a slab of slots. Random numbers stand in for weights, so this measures the math and nothing about
quality. It needs only MLX.

    bench_qmm.py [--slots 64] [--rounds 12] [--iters 40]
"""

import argparse
import json
import random
import time

import mlx.core as mx
import numpy as np

DIM, INTER = 5120, 2304
MODES = {
    "affine-2": dict(group_size=64, bits=2, mode="affine"),
    "affine-3": dict(group_size=64, bits=3, mode="affine"),
    "affine-4": dict(group_size=64, bits=4, mode="affine"),
    "mxfp4": dict(group_size=32, bits=4, mode="mxfp4"),
}


def make_slab(slots, rows, cols, kw):
    """Random weights, quantized one expert at a time and stacked: (q, scales, biases or None)."""
    parts = []
    for _ in range(slots):
        w = (mx.random.normal((rows, cols)) * 0.02).astype(mx.bfloat16)
        out = mx.quantize(w, **kw)
        mx.eval(out)
        parts.append(out)
    q = mx.stack([p[0] for p in parts])
    s = mx.stack([p[1] for p in parts])
    b = mx.stack([p[2] for p in parts]) if len(parts[0]) > 2 else None  # mxfp4 has no biases
    mx.eval(q, s, *(() if b is None else (b,)))
    return q, s, b


def nbytes(slab):
    return sum(a.nbytes for a in slab if a is not None)


def qmm(x, slab, rhs, kw):
    return mx.gather_qmm(x, slab[0], slab[1], slab[2], rhs_indices=rhs, transpose=True, sorted_indices=True, **kw)


def ffn(xr, rhs1, rhs3, rhs2, wide, narrow, kw):
    """Gate and up, the activation, then down. Leaves out the runtime's activation fake-quantization."""
    g = qmm(xr, wide, rhs1, kw).astype(mx.float32)
    u = qmm(xr, wide, rhs3, kw).astype(mx.float32)
    h = (g * mx.sigmoid(g) * u).astype(xr.dtype)
    return qmm(h, narrow, rhs2, kw)


def accuracy(wide, kw):
    """Checks the kernel against a plain matmul of the dequantized weights."""
    x = (mx.random.normal((1, 1, 1, DIM)) * 0.02).astype(mx.bfloat16)
    got = qmm(x, wide, mx.array([[0]], dtype=mx.uint32), kw).astype(mx.float32)
    w = mx.dequantize(wide[0][0], wide[1][0], None if wide[2] is None else wide[2][0], **kw).astype(mx.float32)
    want = x.astype(mx.float32) @ w.T
    return float(mx.max(mx.abs(got.reshape(-1) - want.reshape(-1))) / mx.max(mx.abs(want)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slots", type=int, default=64)
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--iters", type=int, default=40)
    a = ap.parse_args()
    mx.random.seed(1)
    rng = random.Random(1)

    slabs = {}
    for name, kw in MODES.items():
        t = time.perf_counter()
        wide, narrow = make_slab(a.slots, INTER, DIM, kw), make_slab(a.slots, DIM, INTER, kw)
        slabs[name] = (wide, narrow)
        print(json.dumps({
            "event": "slab", "mode": name, "MB_per_expert": round((2 * nbytes(wide) + nbytes(narrow)) / a.slots / 1e6, 2),
            "relative_error": round(accuracy(wide, kw), 6), "build_s": round(time.perf_counter() - t, 1),
        }), flush=True)

    rows_cases = (1, 6, 48)
    times = {(m, n): [] for m in MODES for n in rows_cases}
    xs = {n: (mx.random.normal((n, 1, 1, DIM)) * 0.02).astype(mx.bfloat16) for n in rows_cases}
    mx.eval(list(xs.values()))
    names = list(MODES)
    for r in range(a.rounds):
        rng.shuffle(names)  # interleaved, so drift and heat affect every mode alike
        for name in names:
            kw, (wide, narrow) = MODES[name], slabs[name]
            for n in rows_cases:
                for i in range(a.iters + 2):
                    slots = sorted(rng.randrange(a.slots) for _ in range(n))
                    rhs = mx.array(slots, dtype=mx.uint32)[:, None]
                    t = time.perf_counter()
                    mx.eval(ffn(xs[n], rhs, rhs, rhs, wide, narrow, kw))
                    if i >= 2:
                        times[(name, n)].append(time.perf_counter() - t)
    base = {n: np.median(times[("affine-4", n)]) for n in rows_cases}
    for name in MODES:
        for n in rows_cases:
            v = np.array(times[(name, n)]) * 1e3
            per_round = np.array_split(v, a.rounds)
            print(json.dumps({
                "event": "timing", "mode": name, "rows": n, "ms_median": round(float(np.median(v)), 3),
                "ms_p10": round(float(np.percentile(v, 10)), 3), "ms_p90": round(float(np.percentile(v, 90)), 3),
                "round_median_spread_ms": round(float(np.ptp([np.median(p) for p in per_round])), 3),
                "vs_affine4": round(float(np.median(v) / (base[n] * 1e3)), 3), "samples": len(v),
            }), flush=True)


if __name__ == "__main__":
    main()
