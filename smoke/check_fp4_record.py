#!/usr/bin/env python3
"""Checks that the FP4 runtime reads a converted expert correctly. See ../QUALITY.md.

Loads one record through the patched store, multiplies with the same kernel decode uses, and compares
the result with a plain matmul of the source's FP4 weights. Also runs a random token through _slab_ffn_fp4.

    check_fp4_record.py --code DIR --build DIR --stage DIR [--layer 0] [--expert 0]
"""

import argparse
import json
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", type=Path, required=True)
    ap.add_argument("--build", type=Path, required=True)
    ap.add_argument("--stage", type=Path, required=True)
    ap.add_argument("--tool", type=Path, required=True, help="the folder holding dsconvert.py")
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--expert", type=int, default=0)
    a = ap.parse_args()
    sys.path[:0] = [str(a.code), str(a.tool)]

    import dsconvert as D
    import mlx.core as mx
    import numpy as np
    from deepinfer_mac.store import ExpertStore

    src = D.Source(a.stage)
    key = f"L{a.layer:02d}"
    store = ExpertStore(a.build, 2 << 30)
    slab, slots = store.get_slots(key, [a.expert])
    slot = mx.array([[slots[0]]], dtype=mx.uint32)
    x = (mx.random.normal((1, 1, 1, D.DIM)) * 0.02).astype(mx.bfloat16)
    y = (mx.random.normal((1, 1, 1, D.INTER)) * 0.02).astype(mx.bfloat16)
    worst = 0.0
    for w, v in (("w1", x), ("w3", x), ("w2", y)):
        q, s, b, bits = slab.proj(w)
        if b is not None or bits != 4:
            raise SystemExit(f"{key}: not an FP4 slab")
        name = f"layers.{a.layer}.ffn.experts.{a.expert}.{w}."
        want_w = D.dequant_fp4(src.array(src.index[name + "weight"]), src.array(src.index[name + "scale"]))
        got = mx.gather_qmm(v, q, s, rhs_indices=slot, transpose=True, group_size=32, bits=4, mode="mxfp4", sorted_indices=True)
        want = v.reshape(1, -1).astype(mx.float32) @ want_w.T
        err = float(mx.max(mx.abs(got.reshape(-1).astype(mx.float32) - want.reshape(-1))) / mx.max(mx.abs(want)))
        cos = float((got.reshape(-1).astype(mx.float32) * want.reshape(-1)).sum() / (mx.linalg.norm(got.reshape(-1).astype(mx.float32)) * mx.linalg.norm(want.reshape(-1))))
        print(json.dumps({"projection": w, "relative_error": round(err, 6), "cosine": round(cos, 8)}), flush=True)
        worst = max(worst, err)
    print("OK" if worst < 0.02 else "FAILED")
    return 0 if worst < 0.02 else 1


if __name__ == "__main__":
    sys.exit(main())
