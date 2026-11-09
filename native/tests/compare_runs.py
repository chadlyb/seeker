#!/usr/bin/env python3
"""Measures how far runs drift from a reference dump, so dsnative's drift can be read against the
reference's own. See ../TODO.md.

Each other run is either a dump from smoke/dump_reference.py (for example one made with
--perturb) or a dsn_run log. For each it reports, over the steps both cover:
  - top-token agreement with the base dump at every step;
  - KL(base || run) at the dumped steps, from the full logits.

    python3 compare_runs.py BASE_DUMP OTHER [OTHER...]
"""

import json
import sys
from pathlib import Path

import numpy as np


def log_softmax(x):
    x = x.astype(np.float64)
    m = x.max()
    return x - m - np.log(np.exp(x - m).sum())


def main():
    base = Path(sys.argv[1])
    meta = json.loads((base / "meta.json").read_text())
    base_top = {s["step"]: s["top"] for s in map(json.loads, (base / "steps.jsonl").read_text().splitlines())}
    for other in map(Path, sys.argv[2:]):
        kls, agree, n = [], 0, 0
        if other.is_dir():
            tops = {s["step"]: s["top"] for s in map(json.loads, (other / "steps.jsonl").read_text().splitlines())}
            for s in meta["dump_steps"]:
                b = log_softmax(np.load(base / f"step{s:03d}/model.logits.npy"))
                o = log_softmax(np.load(other / f"step{s:03d}/model.logits.npy"))
                kls.append(float(np.sum(np.exp(b) * (b - o))))
            label = f"{other.name} (perturb {json.loads((other / 'meta.json').read_text()).get('perturb')})"
        else:
            tops = {}
            for e in map(json.loads, other.read_text().splitlines()):
                if e.get("event") == "step":
                    tops[e["step"]] = e["top"]
                elif e.get("event") == "logits":
                    kls.append(e["kl"])
            label = other.name
        for s, t in tops.items():
            if s in base_top:
                n += 1
                agree += t == base_top[s]
        kl = np.array(kls)
        print(json.dumps({"run": label, "steps": n, "top_agree": agree, "top_agree_pct": round(100 * agree / max(n, 1), 1),
                          "kl_mean": float(kl.mean()) if kl.size else None, "kl_median": float(np.median(kl)) if kl.size else None,
                          "kl_max": float(kl.max()) if kl.size else None, "kl": [round(k, 5) for k in kls]}))


if __name__ == "__main__":
    main()
