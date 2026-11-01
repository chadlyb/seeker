#!/usr/bin/env python3
"""Makes a copy of the reduced runtime that can read FP4 (mxfp4) expert records. See ../QUALITY.md.

Each change is an exact text replacement, so a change in the source stops this script instead of
applying wrongly. The reference code itself stays untouched.

    apply_fp4_runtime.py SRC_DIR DST_DIR     # folders that hold deepinfer_mac/; they may be the same
"""

import shutil
import sys
from pathlib import Path

CHANGES = {
    "deepinfer_mac/format.py": [
        ('    inter: int = INTER\n\n    def parts(self)', '    inter: int = INTER\n    mode: str = "affine"\n\n    def parts(self)'),
        (
            "            qb, sb = affine_sizes(o, i, bits)\n",
            '            if self.mode == "mxfp4":\n'
            '                out.append((f"{w}.q", (o, i // 8), "uint32", off, o * i // 2))\n'
            "                off += o * i // 2\n"
            '                out.append((f"{w}.s", (o, i // 32), "uint8", off, o * i // 32))\n'
            "                off += o * i // 32\n"
            "                continue\n"
            "            qb, sb = affine_sizes(o, i, bits)\n",
        ),
    ],
    "deepinfer_mac/store.py": [
        ('_DT = {"uint32": mx.uint32, "bfloat16": mx.uint16}', '_DT = {"uint32": mx.uint32, "bfloat16": mx.uint16, "uint8": mx.uint8}'),
        (
            'v.get("dim", F.DIM), v.get("inter", F.INTER))',
            'v.get("dim", F.DIM), v.get("inter", F.INTER), v.get("mode", "affine"))',
        ),
        (
            '        return self.parts[f"{w}.q"], self.bf16[f"{w}.s"]',
            '        if self.layout.mode == "mxfp4":\n'
            '            return self.parts[f"{w}.q"], self.parts[f"{w}.s"], None, bits\n'
            '        return self.parts[f"{w}.q"], self.bf16[f"{w}.s"]',
        ),
    ],
    "deepinfer_mac/model/model.py": [
        (
            "        mm = lambda v, p: mx.quantized_matmul(v, p[0][sl], p[1][sl], p[2][sl], transpose=True, group_size=64, bits=p[3])\n",
            "        mm = lambda v, p: (\n"
            '            mx.quantized_matmul(v, p[0][sl], p[1][sl], None, transpose=True, group_size=32, bits=4, mode="mxfp4")\n'
            "            if p[2] is None else\n"
            "            mx.quantized_matmul(v, p[0][sl], p[1][sl], p[2][sl], transpose=True, group_size=64, bits=p[3]))\n",
        ),
        (
            "def _expert(xq, w, limit, p1, p3, p2):",
            "def _slab_ffn_fp4(xr, rhs, wk, limit, p1, p3, p2):\n"
            '    """_slab_ffn for FP4 records: group 32, and no biases."""\n'
            '    mm = lambda v, p: mx.gather_qmm(v, *p, rhs_indices=rhs, transpose=True, group_size=32, bits=4, mode="mxfp4", sorted_indices=True)\n'
            "    g, u = mm(xr, p1), mm(xr, p3)\n"
            "    h = act_quant((wk * _swiglu_c(g, u, limit)).astype(xr.dtype))\n"
            "    return mm(h, p2).reshape(-1, xr.shape[-1]).astype(mx.float32)\n"
            "\n\n"
            "def _expert(xq, w, limit, p1, p3, p2):",
        ),
        (
            "        key = (q1[3], q3[3], q2[3])\n",
            "        if q1[2] is None:\n"
            '            f = _ffn_fns.get("fp4")\n'
            "            if f is None:\n"
            '                f = _ffn_fns["fp4"] = mx.compile(lambda xr, rhs, wk, lim, a1, b1, a3, b3, a2, b2: _slab_ffn_fp4(\n'
            "                    xr, rhs, wk, lim, (a1, b1), (a3, b3), (a2, b2)))\n"
            "            o = f(xr, rhs, wk, mx.array(self.a.swiglu_limit, dtype=mx.float32), q1[0], q1[1], q3[0], q3[1], q2[0], q2[1])\n"
            "            return y + o.sum(axis=0, keepdims=True) if x.shape[0] == 1 else y.at[r].add(o)\n"
            "        key = (q1[3], q3[3], q2[3])\n",
        ),
    ],
}


def main():
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    if src.resolve() != dst.resolve():
        shutil.copytree(src / "deepinfer_mac", dst / "deepinfer_mac", dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    for rel, changes in CHANGES.items():
        text = (src / rel).read_text()
        for old, new in changes:
            if text.count(old) != 1:
                raise SystemExit(f"{rel}: expected one match, found {text.count(old)}: {old[:60]!r}")
            text = text.replace(old, new)
        (dst / rel).write_text(text)
        print("patched", rel)


if __name__ == "__main__":
    main()
