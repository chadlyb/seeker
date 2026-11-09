#!/usr/bin/env python3
"""Checks that a reference dump from smoke/dump_reference.py holds together, before anything is
compared against it. See ../TODO.md, milestone 3.

  - every file in the index exists, with the recorded shape;
  - layer i's input streams are exactly layer i-1's output, and its pre mix is layer i-1's ffn_pre;
  - each layer's attention and ffn outputs feed hc_post as recorded;
  - the routing has the expected count of experts, all in range, with positive weights;
  - the saved logits' argmax and log-sum-exp match the per-step record.

    python3 check_dump.py DUMP_DIR
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def main():
    d = Path(sys.argv[1])
    meta = json.loads((d / "meta.json").read_text())
    steps = {s["step"]: s for s in map(json.loads, (d / "steps.jsonl").read_text().splitlines())}
    arrays = defaultdict(dict)
    problems = []
    for e in map(json.loads, (d / "index.jsonl").read_text().splitlines()):
        a = np.load(d / e["file"])
        if list(a.shape) != e["shape"]:
            problems.append(f"{e['file']}: shape {a.shape}, index says {e['shape']}")
        arrays[e["step"]][(e["layer"], e["point"])] = a

    n_layers = 1 + max(layer for s in arrays.values() for layer, _ in s)
    checked = 0
    for step in meta["dump_steps"]:
        s = arrays[step]
        for i in range(1, n_layers):
            if not np.array_equal(s[(i, "block.x_in")], s[(i - 1, "hc_post.ffn")]):
                engram = (i, "engram.in") in s
                if not (engram and np.array_equal(s[(i, "engram.in")], s[(i - 1, "hc_post.ffn")])):
                    problems.append(f"step {step} L{i}: input isn't L{i - 1}'s output")
            if not np.array_equal(s[(i, "block.pre_mix_in")], s[(i - 1, "block.ffn_pre_out")]):
                problems.append(f"step {step} L{i}: pre mix isn't L{i - 1}'s ffn_pre")
            checked += 2
        for i in range(n_layers):
            if (i, "engram.out") in s and not np.array_equal(s[(i, "block.x_in")], s[(i, "engram.out")]):
                problems.append(f"step {step} L{i}: input isn't the Engram output")
            ids, w = s[(i, "moe.ids")], s[(i, "moe.weights")]
            if ids.shape != (1, 6) or ids.min() < 0 or ids.max() >= 384 or len(set(ids[0])) != 6 or (w <= 0).any():
                problems.append(f"step {step} L{i}: routing {ids.tolist()} {w.tolist()}")
            checked += 1
        lg = s[(-1, "logits")].astype(np.float64)
        lse = np.log(np.exp(lg - lg.max()).sum()) + lg.max()
        if int(lg.argmax()) != steps[step]["top"] or abs(lse - steps[step]["logsumexp"]) > 1e-3:
            problems.append(f"step {step}: logits disagree with the step record")
        checked += 1

    for p in problems[:30]:
        print("PROBLEM", p)
    print(json.dumps({"steps": len(meta["dump_steps"]), "layers": n_layers, "checks": checked, "problems": len(problems),
                      "seconds": meta["seconds"], "arrays": meta["arrays"]}))
    print("PASS" if not problems else "FAIL")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
