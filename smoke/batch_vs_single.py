#!/usr/bin/env python3
"""Checks whether feeding tokens in a batch matches feeding them one at a time. See ../PERFORMANCE.md.

DSpark verifies its drafts with a batched forward. If that differs from single-token decoding, then
it can change greedy output, and its speed depends on how much a batch saves. Prompts run in batches
too, so this also bears on prefill.

    batch_vs_single.py --code DIR --model DIR --corpus FILE --tokens-in FILE
"""

import argparse
import json
import sys
import time
from pathlib import Path

QUESTION = "\n\nExplain in great detail what the text above does, section by section."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--tokens-in", type=Path, required=True, help="decoded tokens to feed, as a JSON list")
    ap.add_argument("--prompt-tokens", type=int, default=8000)
    ap.add_argument("--count", type=int, default=120)
    ap.add_argument("--cache-gb", type=float, default=90.0)
    a = ap.parse_args()
    sys.path[:0] = [str(a.code), str(a.model)]

    import numpy as np
    from deepinfer_mac.engine import LLM
    from deepinfer_mac.model import model as M
    from encoding import encode_messages

    import hc_kernel
    import speed_patches

    hc_kernel.install_from_env(M)
    speed_patches.install_from_env(M)

    llm = LLM(a.model, expert_cache_gb=a.cache_gb)
    corpus = a.corpus.read_text().replace("｜", "|")
    ids = llm.tokenizer.encode(corpus, add_special_tokens=False).ids
    body = llm.tokenizer.decode(ids[: a.prompt_tokens], skip_special_tokens=False)
    text = encode_messages([{"role": "user", "content": body + QUESTION}], thinking_mode="chat")
    prompt = llm.tokenizer.encode(text, add_special_tokens=False).ids
    fed = json.loads(a.tokens_in.read_text())[: a.count]

    st, _, _, _ = llm._prefill(prompt, False)
    snap = st.snapshot()

    def single():
        st.restore(snap)
        out = [np.array(llm.model.forward(st, [t])[-1], dtype=np.float64) for t in fed]
        return np.stack(out)

    def batched(size):
        st.restore(snap)
        out = []
        for i in range(0, len(fed), size):
            lg = llm.model.forward(st, fed[i : i + size], all_logits=True)
            out.append(np.array(lg, dtype=np.float64))
        return np.concatenate(out)

    def compare(x, y):
        def logp(v):
            return v - v.max(-1, keepdims=True) - np.log(np.exp(v - v.max(-1, keepdims=True)).sum(-1, keepdims=True))

        lx, ly = logp(x), logp(y)
        kl = (np.exp(lx) * (lx - ly)).sum(-1)
        return {
            "top1_agree": round(float((x.argmax(-1) == y.argmax(-1)).mean()), 4), "kl_mean": round(float(kl.mean()), 6),
            "kl_max": round(float(kl.max()), 5), "abs_logit_max": round(float(np.abs(x - y).max()), 4),
        }

    single()  # loads the experts, so the timed runs compare compute
    t = time.perf_counter()
    base = single()
    per_token = (time.perf_counter() - t) / len(fed)
    print(json.dumps({"event": "single", "ms_token": round(per_token * 1e3, 1), "repeat": compare(base, single())}), flush=True)
    for size in (2, 4, 6):
        batched(size)
        t = time.perf_counter()
        y = batched(size)
        ms = (time.perf_counter() - t) / len(fed) * 1e3
        print(json.dumps({"event": "batch", "size": size, "ms_token": round(ms, 1), "vs_single": compare(base, y)}), flush=True)


if __name__ == "__main__":
    main()
