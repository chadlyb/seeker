#!/usr/bin/env python3
"""Checks dsn_kernels' outputs against MLX's quantized_matmul. See ../TODO.md, milestone 2.

dsn_kernels saves each case's random inputs and its outputs. This recomputes every output row
with mx.quantized_matmul on the same weights, one row at a time, so MLX takes its own qmv path,
whose arithmetic our kernels copy. The outputs should be identical bit for bit.

The affine expert cases (the draft layers' 2- and 3-bit experts) go through mx.gather_qmm
instead, one pair per batch entry with M = 1 and unsorted indices, so MLX dispatches its
affine_gather_qmv_fast or affine_gather_qmv kernel, the ones our gather_qmv_*affine* kernels
copy. Each is also checked against per-row mx.quantized_matmul (MLX's plain qmv kernels, with
the same arithmetic).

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
        elif c["kind"] == "affine":
            bits, P = c["bits"], len(c["experts"])
            if c["proj"] in ("w1", "w3", "w2"):  # the real projections: offsets must match format.py's
                v = layout[c["file"]]
                lay = F.ExpertLayout(v["bits_w1"], v["bits_w3"], v["bits_w2"], v["dim"], v["inter"], v.get("mode", "affine"))
                parts = {n: (off, shape) for n, shape, _, off, _ in lay.parts()}
                want = [parts[f"{c['proj']}.{s}"][0] for s in ("q", "s", "b")]
                if want != [c["q_off"], c["s_off"], c["b_off"]] or parts[f"{c['proj']}.q"][1] != (N, K * bits // 32):
                    sys.exit(f"{c['file']} {c['proj']}: offsets {c['q_off']}, {c['s_off']}, {c['b_off']} against format.py's {want}")
            x = load(c["x"], dt, (P, K))
            y = load(c["y"], dt, (P, N))
            qs, ss, bs = [], [], []
            with open(a.model / "experts" / f"{c['file']}.bin", "rb") as fh:
                def part(e, off, nb, np_dtype, shape):
                    fh.seek(e * c["stride"] + off)
                    return np.frombuffer(fh.read(nb), dtype=np_dtype).reshape(shape)
                for e in c["experts"]:
                    qs.append(part(e, c["q_off"], N * K * bits // 8, np.uint32, (N, K * bits // 32)))
                    ss.append(part(e, c["s_off"], N * (K // 64) * 2, np.uint16, (N, K // 64)))
                    bs.append(part(e, c["b_off"], N * (K // 64) * 2, np.uint16, (N, K // 64)))
            w = mx.array(np.stack(qs))
            s = mx.array(np.stack(ss)).view(mx.bfloat16)
            b = mx.array(np.stack(bs)).view(mx.bfloat16)
            # B = P < 16 and unsorted, M = 1: GatherQMM::eval_gpu takes gather_qmv
            ref = mx.gather_qmm(x[:, None, :], w, s, b, rhs_indices=mx.arange(P, dtype=mx.uint32), transpose=True,
                                group_size=64, bits=bits, mode="affine", sorted_indices=False).reshape(P, N)
            plain = mx.concatenate([mx.quantized_matmul(x[i : i + 1], w[i], s[i], b[i], transpose=True, group_size=64,
                                                        bits=bits, mode="affine") for i in range(P)])
            mx.eval(ref, plain)
            if not (bits_of(ref) == bits_of(plain)).all():
                print(f"note: {c['file']} {c['proj']}: MLX's gather_qmv and qmv disagree")
            name = f"{c['file']} experts.{c['proj']} ({bits}-bit)"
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
        if isinstance(ref, list):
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
