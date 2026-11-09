#!/usr/bin/env python3
"""Writes the Engram hash constants of a build to engram_hash.json, for dsnative. See
../native/ARCHITECTURE.md.

The reference runtime builds them at load (model/engram.py NgramHasher): prime bucket sizes from a
deterministic search, and per-layer multipliers from NumPy's seeded generator, which a C engine
can't reproduce simply. They're constants of the model, so this saves them once, next to the
token map the runtime already caches in the build folder.

    ~/vllm-metal/venv/bin/python -I export_engram_hash.py --code DIR --model DIR
"""

import argparse
import json
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    a = ap.parse_args()
    sys.path[:0] = [str(a.code)]

    from deepinfer_mac.model.engram import NgramHasher
    from deepinfer_mac.model.model import Args

    cfg = json.loads((a.model / "inference_config.json").read_text())
    args = Args.from_dict(cfg)
    h = NgramHasher.load(args, a.model, cfg["engram_vocab_size"])
    out = {
        "layer_ids": list(args.engram_layer_ids),
        "max_ngram_size": h.n,
        "n_heads": args.engram_n_heads,
        "pad": h.pad,
        "multipliers": h.mult.tolist(),       # [layers][n], int64
        "primes": h.primes.tolist(),          # [layers][n - 1][heads]
        "offsets": h.offsets.tolist(),        # [layers][(n - 1) * heads]
        "token_map": "engram_token_map.npy",  # token id -> compressed id, int64
    }
    path = a.model / "engram_hash.json"
    path.write_text(json.dumps(out))
    print(f"wrote {path}: multipliers {out['multipliers']}")


if __name__ == "__main__":
    main()
