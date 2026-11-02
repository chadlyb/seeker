#!/usr/bin/env python3
"""Records which experts a real agent session routes to, for simulate_cache.py.

Feeds a Harbor trajectory through the model in order. New prompt text goes through the usual
prefill, and each assistant token goes through decode, as in the original session. Template tokens
differ from the real session, since the trajectory holds text only. Run through run-smoke.sh.

    trace_routes.py --code DIR --model DIR --trajectory FILE --out FILE.jsonl [--cache-gb 90]
"""

import argparse
import json
import sys
import time
from pathlib import Path


def turns(path):
    """Yields ("prompt" or "reply", text) in the session's order."""
    for step in json.loads(Path(path).read_text())["steps"]:
        if step["source"] != "agent":
            yield "prompt", step.get("message") or ""
            continue
        calls = [c.get("arguments") for c in step.get("tool_calls") or []]
        yield "reply", (step.get("message") or "") + ("\n" + json.dumps(calls) if calls else "")
        results = (step.get("observation") or {}).get("results") or []
        text = "\n".join(str(r.get("content") or "") for r in results)
        if text:
            yield "prompt", text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--trajectory", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache-gb", type=float, default=90.0)
    a = ap.parse_args()
    sys.path[:0] = [str(a.code), str(a.model)]

    import numpy as np
    from deepinfer_mac.engine import LLM
    from deepinfer_mac.model import model as M

    llm = LLM(a.model, expert_cache_gb=a.cache_gb)
    store = llm.weights.experts
    out = a.out.open("w")

    def record(kind, key, ids):
        out.write(json.dumps([kind, key, [int(e) for e in ids]]) + "\n")

    slab_moe = M.MoE._slab_moe

    def traced(self, x, xq, w, idx_np, y):
        record("D" if x.shape[0] == 1 else "P", self.key, [e for e in np.unique(idx_np).tolist() if e >= 0])
        return slab_moe(self, x, xq, w, idx_np, y)

    M.MoE._slab_moe = traced
    speculate = store.speculate

    def traced_spec(key, ids, after):
        record("S", key, ids)
        return speculate(key, ids, after)

    store.speculate = traced_spec

    slabs = {id(s): s for s in store.slabs.values()}
    print(json.dumps({"event": "setup", "slabs": [{"slots": s.slots, "keys": sum(1 for k in store.slabs.values() if k is s)} for s in slabs.values()]}), flush=True)
    t0 = time.perf_counter()
    decoded = prompt_tokens = 0
    st = None
    for kind, text in turns(a.trajectory):
        ids = llm.tokenizer.encode(text, add_special_tokens=False).ids
        if not ids:
            continue
        if kind == "prompt":
            prompt_tokens += len(ids)
            prompt = (list(st.tokens) if st is not None else []) + ids
            st, logits, _, _ = llm._prefill(prompt, False)
            llm._state = st
            np.array(logits[-1], dtype=np.float32)
            out.write(json.dumps(["T", "prompt", len(ids)]) + "\n")
        else:
            for tok in ids:
                np.array(llm.model.forward(st, [tok])[-1], dtype=np.float32)
            decoded += len(ids)
            out.write(json.dumps(["T", "reply", len(ids)]) + "\n")
        out.flush()
        print(json.dumps({"event": "turn", "kind": kind, "tokens": len(ids), "pos": st.pos, "s": round(time.perf_counter() - t0), **store.stats}), flush=True)
    out.close()
    print(json.dumps({"event": "end", "decoded": decoded, "prompt_tokens": prompt_tokens, "s": round(time.perf_counter() - t0), **store.stats}), flush=True)


if __name__ == "__main__":
    main()
