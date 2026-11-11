#!/usr/bin/env python3
"""Checks NativeLLM (dsnative behind dsserve's engine interface) on the Mac, without HTTP.

Greedy decoding of a short chat, then a follow-up turn that extends it, so that the second
request reuses the live sequence. Prints the replies and each request's stats. The reference
engine isn't loaded: the two together don't fit in memory.

    python -I test_native.py --code DIR --model DIR --native DIR [--cache-gb 95]
"""

import argparse
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", type=Path, required=True, help="folder holding the reduced deepinfer_mac copy")
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--native", type=Path, required=True)
    ap.add_argument("--cache-gb", type=float, default=95.0)
    ap.add_argument("--nowait-mass", type=float, default=0.0, help="lossy: see dsserve.py --native-nowait-mass")
    ap.add_argument("--prefill-keep", type=int, default=0, help="lossy: see dsserve.py --native-prefill-keep")
    a = ap.parse_args()
    sys.path[:0] = [str(Path(__file__).resolve().parent), str(a.code), str(a.model)]
    import encoding as enc
    from deepinfer_mac.engine import EOS_ID, SamplingParams
    from native_llm import NativeLLM

    llm = NativeLLM(a.model, a.native, a.cache_gb, a.nowait_mass, a.prefill_keep)
    messages = [{"role": "user", "content": "In two sentences: why do Mixture-of-Experts models need fast storage when the experts don't fit in memory?"}]
    for turn in range(2):
        prompt = enc.encode_messages(messages, thinking_mode="chat")
        ids = llm.tokenizer.encode(prompt, add_special_tokens=False).ids
        out = []
        for o in llm.stream(ids, SamplingParams(temperature=0.0, max_tokens=80)):
            if o.token_id == EOS_ID:
                break
            out.append(o.token_id)
        reply = llm.tokenizer.decode(out, skip_special_tokens=True)
        print(f"--- turn {turn + 1}: {len(ids)} prompt tokens")
        print(reply)
        print(llm.last_stats, flush=True)
        messages += [{"role": "assistant", "content": reply}, {"role": "user", "content": "Now in one sentence."}]


if __name__ == "__main__":
    main()
