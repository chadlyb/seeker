#!/usr/bin/env python3
"""Checks dsn_kernels' outputs against MLX's quantized_matmul. See ../TODO.md, milestone 2.

dsn_kernels saves each case's random inputs and its outputs. This recomputes every output row
with mx.quantized_matmul on the same weights, one row at a time, so MLX takes its own qmv path,
whose arithmetic our kernels copy. The outputs should be identical bit for bit.

Run on the Mac with the reference runtime's Python:

    ~/vllm-metal/venv/bin/python -I check_kernels.py --model ~/models/dsv41-mac \
        --runtime ~/deepinfer-smoke --cases OUT_DIR
"""

import argparse
import json
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--runtime", type=Path, required=True, help="folder holding the reference runtime's deepinfer_mac/")
    ap.add_argument("--cases", type=Path, required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(a.runtime))

    import mlx.core as mx
    import numpy as np
    from deepinfer_mac import format as F

    def load(name, dtype, shape):
        raw = np.fromfile(a.cases / name, dtype=np.uint16 if dtype == "bf16" else np.float32).reshape(shape)
        arr = mx.array(raw)
        return arr.view(mx.bfloat16) if dtype == "bf16" else arr

    def bits_of(arr):
        return np.array(arr.view(mx.uint16) if arr.dtype == mx.bfloat16 else arr.view(mx.uint32))

    layout = json.loads((a.model / "layout.json").read_text())["experts"]
    dense = {}
    failed = 0
    for line in (a.cases / "cases.jsonl").read_text().splitlines():
        c = json.loads(line)
        N, K, dt = c["N"], c["K"], c["dtype"]
        if c["kind"] in ("dense", "head"):
            if c["file"] not in dense:
                dense[c["file"]] = mx.load(str(a.model / "dense" / f"{c['file']}.safetensors"))
            d = dense[c["file"]]
            x = load(c["x"], dt, (c["rows"], K))
            y = load(c["y"], dt, (c["rows"], N))
            t = c["tensor"]
            if c["kind"] == "head":
                ref = [mx.quantized_matmul(x[i : i + 1], d["head.weight"], d["head.scales"], d["head.biases"], transpose=True,
                                           group_size=64, bits=8) for i in range(c["rows"])]
            else:
                ref = [mx.quantized_matmul(x[i : i + 1], d[t + ".weight"], d[t + ".scales"], None, transpose=True,
                                           group_size=32, bits=8, mode="mxfp8") for i in range(c["rows"])]
            name = f"{c['file']} {t}"
        else:
            v = layout[c["file"]]
            lay = F.ExpertLayout(v["bits_w1"], v["bits_w3"], v["bits_w2"], v["dim"], v["inter"], v.get("mode", "affine"))
            parts = {n: (off, nb, shape) for n, shape, _, off, nb in lay.parts()}
            x = load(c["x"], dt, (len(c["experts"]), K))
            y = load(c["y"], dt, (len(c["experts"]), N))
            ref = []
            with open(a.model / "experts" / f"{c['file']}.bin", "rb") as fh:
                for i, e in enumerate(c["experts"]):
                    def part(suffix, np_dtype):
                        off, nb, shape = parts[f"{c['proj']}.{suffix}"]
                        fh.seek(e * v["stride"] + off)
                        return mx.array(np.frombuffer(fh.read(nb), dtype=np_dtype).reshape(shape))
                    ref.append(mx.quantized_matmul(x[i : i + 1], part("q", np.uint32), part("s", np.uint8), None,
                                                   transpose=True, group_size=32, bits=4, mode="mxfp4"))
            name = f"{c['file']} experts.{c['proj']}"
        ref = mx.concatenate(ref)
        mx.eval(ref)
        same = int((bits_of(ref) == bits_of(y)).sum())
        total = ref.size
        diff = float(mx.max(mx.abs(ref.astype(mx.float32) - y.astype(mx.float32))))
        scale = float(mx.max(mx.abs(ref.astype(mx.float32))))
        ok = same == total
        failed += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {name:34s} {dt:4s} {c['kernel']:28s} N={N:6d} K={K:5d} "
              f"identical {same}/{total}, max |diff| {diff:.3g} of {scale:.3g}, {c['gpu_ms']:.3f} ms, {c['GB_s']:.0f} GB/s")
    print("PASS" if not failed else f"FAIL: {failed} cases differ")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
