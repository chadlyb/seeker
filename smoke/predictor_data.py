#!/usr/bin/env python3
"""Dumps each decode token's FFN inputs and routed experts, for fit_predictor.py.

Replays a Harbor trajectory as trace_routes.py does. For every decoded token and layer it stores the
FFN input (fp16) and the routed experts, plus each layer's gate weights once. Run through run-smoke.sh.

    predictor_data.py --code DIR --model DIR --trajectory FILE --out DIR [--max-decode 12000]
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python3 -I leaves this folder out

from trace_routes import turns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--trajectory", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-decode", type=int, default=12000)
    ap.add_argument("--cache-gb", type=float, default=90.0)
    a = ap.parse_args()
    sys.path[:0] = [str(a.code), str(a.model)]

    import mlx.core as mx
    import numpy as np
    from deepinfer_mac.engine import LLM
    from deepinfer_mac.model import model as M

    llm = LLM(a.model, expert_cache_gb=a.cache_gb)
    a.out.mkdir(parents=True, exist_ok=True)
    model = llm.model
    n_layers = len(model.layers)
    for i, layer in enumerate(model.layers):
        np.save(a.out / f"gate{i:02d}.npy", np.array(layer.ffn.gate_w, dtype=np.float32))
        np.save(a.out / f"bias{i:02d}.npy", np.array(layer.ffn.bias, dtype=np.float32))
    files = [open(a.out / f"h{i:02d}.bin", "wb") for i in range(n_layers)]
    routes = open(a.out / "routes.jsonl", "w")
    index = {id(layer.ffn): i for i, layer in enumerate(model.layers)}
    recording = {"on": False, "row": []}
    moe_call = M.MoE.__call__

    def moe(self, x, image_mask=None):
        if recording["on"] and x.shape[0] == 1:
            files[index[id(self)]].write(np.array(x.astype(mx.float16), copy=False).tobytes())
        return moe_call(self, x, image_mask)

    M.MoE.__call__ = moe
    slab_moe = M.MoE._slab_moe

    def traced(self, x, xq, w, idx_np, y):
        if recording["on"] and x.shape[0] == 1:
            recording["row"].append([e for e in idx_np[0].tolist()])
        return slab_moe(self, x, xq, w, idx_np, y)

    M.MoE._slab_moe = traced
    M.MoE.SPEC_K = 0
    t0 = time.perf_counter()
    decoded = 0
    st = None
    for kind, text in turns(a.trajectory):
        ids = llm.tokenizer.encode(text, add_special_tokens=False).ids
        if not ids:
            continue
        if kind == "prompt":
            prompt = (list(st.tokens) if st is not None else []) + ids
            st, logits, _, _ = llm._prefill(prompt, False)
            llm._state = st
            np.array(logits[-1], dtype=np.float32)
            continue
        for tok in ids:
            recording["on"], recording["row"] = True, []
            np.array(model.forward(st, [tok])[-1], dtype=np.float32)
            recording["on"] = False
            routes.write(json.dumps(recording["row"]) + "\n")
            decoded += 1
            if decoded >= a.max_decode:
                break
        print(json.dumps({"event": "turn", "decoded": decoded, "s": round(time.perf_counter() - t0)}), flush=True)
        if decoded >= a.max_decode:
            break
    routes.close()
    for f in files:
        f.close()
    print(json.dumps({"event": "end", "decoded": decoded, "s": round(time.perf_counter() - t0)}), flush=True)


if __name__ == "__main__":
    main()
