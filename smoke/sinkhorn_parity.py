#!/usr/bin/env python3
"""Compares the one-kernel hc Sinkhorn with the op-by-op version on random inputs, and times both.

    sinkhorn_parity.py --code DIR --model DIR
"""
import argparse
import importlib.util
import sys
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("-n", type=int, default=20000)
    a = ap.parse_args()
    sys.path[:0] = [str(a.code), str(a.model)]

    import mlx.core as mx
    import numpy as np
    from deepinfer_mac.model import ops

    spec = importlib.util.spec_from_file_location("hc_kernel", a.code / "hc_kernel.py")
    pc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pc)
    kernel = mx.fast.metal_kernel(name="hc_sinkhorn", input_names=["mixes", "scale", "base"], output_names=["pre", "post", "comb"], source=pc.SINKHORN_MSL)

    rng = np.random.default_rng(1)
    mixes = mx.array(rng.normal(0, 3, (a.n, 24)).astype(np.float32))
    scale = mx.array(rng.normal(1, 0.5, 3).astype(np.float32))
    base = mx.array(rng.normal(0, 2, 24).astype(np.float32))
    L = a.n
    new = kernel(inputs=[mixes, scale, base], grid=(L, 1, 1), threadgroup=(1, 1, 1), output_shapes=[(L, 4), (L, 4), (L, 4, 4)], output_dtypes=[mx.float32] * 3)
    old = ops._hc_split_sinkhorn(mixes, scale, base, 4, 20, 1e-6)
    mx.eval(*new, *old)
    for name, u, v in zip(("pre", "post", "comb"), new, old):
        u, v = np.array(u), np.array(v)
        ulps = np.abs(u.view(np.int32).astype(np.int64) - v.view(np.int32).astype(np.int64))
        print(name, "rows_identical", float((u == v).reshape(L, -1).all(axis=1).mean()), "max_ulps", int(ulps.max()), "mean_ulps", float(ulps.mean()), "max_abs", float(np.abs(u - v).max()))

    one = mixes[:1]
    compiled = mx.compile(lambda m, s, b: ops._hc_split_sinkhorn(m, s, b, 4, 20, 1e-6))
    for label, run in (("op_by_op", lambda: compiled(one, scale, base)),
                       ("kernel", lambda: kernel(inputs=[one, scale, base], grid=(1, 1, 1), threadgroup=(1, 1, 1), output_shapes=[(1, 4), (1, 4), (1, 4, 4)], output_dtypes=[mx.float32] * 3))):
        mx.eval(*run())
        t = time.perf_counter()
        for _ in range(1000):
            mx.eval(*run())
        print(label, "us_per_call", round((time.perf_counter() - t) / 1000 * 1e6, 1))
    op_costs(mx, np, ops)


def op_costs(mx, np, ops):
    """Time of one eval per op on single-token shapes, to compare with the cost of an empty job."""
    rng = np.random.default_rng(2)
    x = mx.array(rng.normal(0, 1, (1, 5120)).astype(np.float32))
    done = mx.zeros(1)
    jobs = {
        "small_job": lambda: done + 1,
        "act_quant_5120": lambda: ops.act_quant(x),
        "rms_norm_5120": lambda: ops.rms_norm(x, x[0], 1e-20),
        "sum_4x4": lambda: mx.ones((1, 4, 4)).sum(-1),
    }
    for label, run in jobs.items():
        mx.eval(run())
        t = time.perf_counter()
        for _ in range(1000):
            mx.eval(run())
        print(label, "us_per_eval", round((time.perf_counter() - t) / 1000 * 1e6, 1))


if __name__ == "__main__":
    main()
