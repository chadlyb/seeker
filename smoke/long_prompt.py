#!/usr/bin/env python3
"""Long-prompt test of the audited DeepInfer-Mac runtime. See ../RESULTS.md.

Feeds one prompt of about N tokens, cut from real text, then asks a follow-up turn to measure
prefix reuse. Run one size per process through run-smoke.sh, so each run starts with an empty cache.

    long_prompt.py --code DIR --model DIR --corpus FILE --prompt-tokens N [--cache-gb 32]
"""

import argparse
import json
import resource
import sys
import time
from pathlib import Path

QUESTION = "\n\nSummarize what the text above does in three short bullet points."
FOLLOW_UP = "Which of those points matters most, in one sentence?"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--prompt-tokens", type=int, required=True)
    ap.add_argument("--cache-gb", type=float, default=32.0)
    ap.add_argument("--max-tokens", type=int, default=64)
    a = ap.parse_args()
    sys.path[:0] = [str(a.code), str(a.model)]

    import mlx.core as mx
    from deepinfer_mac.engine import EOS_ID, LLM, SamplingParams
    from encoding import encode_messages

    def memory():
        return {
            "peak_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30, 2),
            "mlx_peak_gib": round(mx.get_peak_memory() / 2**30, 2),
        }

    llm = LLM(a.model, expert_cache_gb=a.cache_gb)
    # The corpus quotes special tokens, which encode_messages rightly rejects in user text.
    corpus = a.corpus.read_text().replace("｜", "|")
    corpus_ids = llm.tokenizer.encode(corpus, add_special_tokens=False).ids
    if len(corpus_ids) < a.prompt_tokens:
        raise SystemExit(f"corpus has {len(corpus_ids)} tokens, need {a.prompt_tokens}")
    body = llm.tokenizer.decode(corpus_ids[: a.prompt_tokens], skip_special_tokens=False)
    messages = [{"role": "user", "content": body + QUESTION}]

    def turn(label, max_tokens):
        text = encode_messages(messages, thinking_mode="chat")
        ids = llm.tokenizer.encode(text, add_special_tokens=False).ids
        out, first = [], None
        t = time.perf_counter()
        for o in llm.stream(ids, SamplingParams(temperature=0, max_tokens=max_tokens)):
            if first is None:
                first = time.perf_counter() - t
            if o.token_id == EOS_ID:
                break
            out.append(o.token_id)
        reply = llm.tokenizer.decode(out, skip_special_tokens=False)
        print(json.dumps({"event": "stats", "turn": label, "cache_gb": a.cache_gb, "first_token_s": round(first, 1), **llm.last_stats, **memory()}), flush=True)
        print(reply, flush=True)
        return reply

    reply = turn("first", a.max_tokens)
    messages += [{"role": "assistant", "content": reply}, {"role": "user", "content": FOLLOW_UP}]
    turn("follow_up", a.max_tokens // 2)


if __name__ == "__main__":
    main()
