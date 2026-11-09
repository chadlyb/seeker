#!/usr/bin/env python3
"""Checks dsn_inspect's output against MLX and the reference runtime. See ../TODO.md, milestone 1.

  - Dense tensors: each file is loaded with mx.load. Every tensor must appear in dsn_inspect's
    output with the same dtype, shape and SHA-256 of its bytes, and none may be extra.
  - Expert records: part offsets come from the reference runtime's format.py (with the mxfp4
    change that deploy.sh applies). Each part dsn_inspect hashed must match in offset, size and
    SHA-256 of the bytes read from the file.
  - The GPU's checksum of every dense tensor must have matched the CPU's.

Run on the Mac with the reference runtime's Python:

    ~/vllm-metal/venv/bin/python -I check_loaders.py --model ~/models/dsv41-mac \
        --runtime ~/deepinfer-smoke --inspect inspect.jsonl
"""

import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

MLX_DTYPES = {"uint32": "U32", "uint8": "U8", "bfloat16": "BF16", "float32": "F32", "float16": "F16", "int32": "I32"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--runtime", type=Path, required=True, help="folder holding the reference runtime's deepinfer_mac/")
    ap.add_argument("--inspect", type=Path, required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(a.runtime))

    import mlx.core as mx
    import numpy as np
    from deepinfer_mac import format as F

    lines = [json.loads(s) for s in a.inspect.read_text().splitlines() if s.strip()]
    tensors = defaultdict(dict)
    experts = []
    done = None
    for e in lines:
        if e["event"] == "tensor":
            tensors[e["file"]][e["name"]] = e
        elif e["event"] == "expert":
            experts.append(e)
        elif e["event"] == "done":
            done = e
    problems = []

    # dense tensors, through MLX
    n_tensors = 0
    for path in sorted((a.model / "dense").glob("*.safetensors")):
        label = path.stem
        got = tensors.pop(label, {})
        for name, arr in mx.load(str(path)).items():
            n_tensors += 1
            e = got.pop(name, None)
            if e is None:
                problems.append(f"{label}/{name}: missing from dsn_inspect")
                continue
            want_dtype = MLX_DTYPES.get(str(arr.dtype).replace("mlx.core.", ""), str(arr.dtype))
            if e["dtype"] != want_dtype or e["shape"] != list(arr.shape):
                problems.append(f"{label}/{name}: dsn_inspect says {e['dtype']} {e['shape']}, MLX {want_dtype} {list(arr.shape)}")
            raw = np.array(arr.view(mx.uint16) if arr.dtype == mx.bfloat16 else arr)
            if hashlib.sha256(raw.tobytes()).hexdigest() != e["sha256"]:
                problems.append(f"{label}/{name}: SHA-256 differs")
            if not e["gpu_matches_cpu"]:
                problems.append(f"{label}/{name}: GPU checksum differs from CPU")
        problems += [f"{label}/{n}: in dsn_inspect but not in the file" for n in got]
    problems += [f"{label}: file in dsn_inspect but not on disk" for label in tensors]

    # expert records, through the reference runtime's layout
    layout = json.loads((a.model / "layout.json").read_text())["experts"]
    for e in experts:
        v = layout[e["file"]]
        lay = F.ExpertLayout(v["bits_w1"], v["bits_w3"], v["bits_w2"], v["dim"], v["inter"], v.get("mode", "affine"))
        parts = {name: (off, n) for name, _, _, off, n in lay.parts()}
        if e["part"] not in parts:
            problems.append(f"{e['file']}[{e['expert']}].{e['part']}: not a part in format.py")
            continue
        off, n = parts[e["part"]]
        if (off, n) != (e["offset"], e["nbytes"]):
            problems.append(f"{e['file']}[{e['expert']}].{e['part']}: at {e['offset']}+{e['nbytes']}, format.py says {off}+{n}")
            continue
        fd = os.open(a.model / "experts" / f"{e['file']}.bin", os.O_RDONLY)
        try:
            data = os.pread(fd, n, e["expert"] * v["stride"] + off)
        finally:
            os.close(fd)
        if hashlib.sha256(data).hexdigest() != e["sha256"]:
            problems.append(f"{e['file']}[{e['expert']}].{e['part']}: SHA-256 differs")

    for p in problems[:50]:
        print("PROBLEM", p)
    print(json.dumps({"dense_tensors": n_tensors, "expert_parts": len(experts), "problems": len(problems),
                      "inspect_ok": bool(done and done["ok"])}))
    ok = not problems and done and done["ok"]
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
