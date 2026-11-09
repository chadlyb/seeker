#!/usr/bin/env python3
"""Compares DSpark speculative decoding with plain decoding on our build. See ../PERFORMANCE.md.

Run one configuration per process through run-smoke.sh, so each starts with an empty cache. With
temperature 0, the two modes should produce the same tokens: compare the files --tokens-out writes.

    dspark_speed.py --code DIR --model DIR --corpus FILE --spec [--adaptive] [--threshold 0.5]
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

QUESTIONS = {
    "prose": "\n\nExplain in great detail what the text above does, section by section.",
    "code": "\n\nRewrite the first three Python functions above in full, adding type hints and docstrings. Output only code.",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--prompt-tokens", type=int, default=8000)
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--warmup", type=int, default=100, help="tokens left out of the steady figures")
    ap.add_argument("--cache-gb", type=float, default=90.0)
    ap.add_argument("--question", choices=QUESTIONS, default="prose")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--spec", action="store_true")
    ap.add_argument("--adaptive", action="store_true", help="let the runtime fall back to plain decoding")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--draft-len", type=int)
    ap.add_argument("--tokens-out", type=Path)
    a = ap.parse_args()
    sys.path[:0] = [str(a.code), str(a.model)]

    import mlx.core as mx
    import hc_kernel
    import speed_patches
    from deepinfer_mac.engine import LLM, SamplingParams
    from deepinfer_mac.model import model as M
    from encoding import encode_messages

    from deepinfer_mac import dspark as D
    from deepinfer_mac import engine as E

    hc_kernel.install_from_env(M)
    patches = speed_patches.install_from_env(M)

    # host time inside sampling, which doesn't depend on which experts the output reads
    sampling_s = [0.0]

    def timed(f):
        def g(*args, **kw):
            t = time.perf_counter()
            try:
                return f(*args, **kw)
            finally:
                sampling_s[0] += time.perf_counter() - t
        return g

    E.sample_lp, D.accept, E.log_softmax = timed(E.sample_lp), timed(D.accept), timed(E.log_softmax)
    llm = LLM(a.model, expert_cache_gb=a.cache_gb, speculative=a.spec, draft_len=a.draft_len)
    if a.spec:
        llm.dspark.ADAPTIVE = a.adaptive
        llm.dspark.threshold = a.threshold
    store = llm.weights.experts

    corpus = a.corpus.read_text().replace("｜", "|")
    ids = llm.tokenizer.encode(corpus, add_special_tokens=False).ids
    body = llm.tokenizer.decode(ids[: a.prompt_tokens], skip_special_tokens=False)
    text = encode_messages([{"role": "user", "content": body + QUESTIONS[a.question]}], thinking_mode="chat")
    prompt = llm.tokenizer.encode(text, add_special_tokens=False).ids

    tokens, rounds, drafted, accepted = [], 0, 0, 0
    t_start = time.perf_counter()
    t_first = t_warm = s_warm = None
    for o in llm.stream(prompt, SamplingParams(temperature=a.temperature, max_tokens=a.max_tokens, seed=a.seed)):
        now = time.perf_counter()
        if t_first is None:
            t_first = now - t_start
        tokens.append(o.token_id)
        if len(tokens) == a.warmup:
            t_warm, s_warm, samp_warm = now, dict(store.stats), sampling_s[0]
        if o.draft_tok:
            rounds += 1
            drafted += o.draft_tok - 1
            accepted += o.accept_tok - 1
    end = time.perf_counter()

    steady = len(tokens) - a.warmup
    s = store.stats
    result = {
        "event": "result", "mlx": mx.__version__, "spec": a.spec, "adaptive": a.adaptive, "temperature": a.temperature,
        "question": a.question, "threshold": a.threshold, "cache_gb": a.cache_gb, "prompt_tokens": len(prompt),
        "first_token_s": round(t_first, 1), "tokens": len(tokens), "overall_tok_s": round((len(tokens) - 1) / (end - t_start - t_first), 2),
        "rounds": rounds, "drafted": drafted, "accepted": accepted, "accept_rate": round(accepted / max(drafted, 1), 3),
        "tokens_per_round": round((accepted + rounds) / max(rounds, 1), 2),
        "hit_rate": round(store.hit_rate(), 3), "mlx_peak_GiB": round(mx.get_peak_memory() / 2**30, 1),
        "tokens_sha": hashlib.sha256(json.dumps(tokens).encode()).hexdigest()[:16],
    }
    if steady > 0:
        result |= {
            "steady_tok_s": round(steady / (end - t_warm), 2),
            "GB_token": round((s["bytes"] - s_warm["bytes"]) / steady / 1e9, 3),
            "ssd_wait_ms": round((s["wait_s"] - s_warm["wait_s"]) / steady * 1e3, 1),
            "sampling_ms": round((sampling_s[0] - samp_warm) / steady * 1e3, 2),
        }
    result["patches"] = patches
    print(json.dumps(result), flush=True)
    print(json.dumps({"event": "text", "start": llm.tokenizer.decode(tokens[:60], skip_special_tokens=False)}), flush=True)
    if a.tokens_out:
        a.tokens_out.write_text(json.dumps(tokens))


if __name__ == "__main__":
    main()
