#!/usr/bin/env python3
"""Scores our build against official DeepSeek API continuations. See ../QUALITY.md.

The test sets come from ds4 (gguf-tools/quality-testing). Each case holds a prompt and a continuation
sampled from the official API, with the API's top-20 logprobs for each token. We feed the continuation
token by token and measure how much probability the model gives it (NLL), and how often the model's
top token equals the API's. This follows ds4's score_official.c, so the numbers can be compared.

Run through run-smoke.sh. --batch N also feeds each continuation in batches of N, from the same state.

    score_official.py --code DIR --model DIR --set DIR [--cache-gb 90] [--batch 4] [--max-cases N]
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--set", type=Path, required=True, help="a test set folder with prompts/, continuations/ and responses/")
    ap.add_argument("--cache-gb", type=float, default=90.0)
    ap.add_argument("--batch", type=int, default=0)
    ap.add_argument("--max-cases", type=int, default=0)
    ap.add_argument("--no-bounded-replay", action="store_true")
    ap.add_argument("--engram-fp8", nargs="+", help="checkpoint shards to read the original 8-bit Engram rows from")
    ap.add_argument("--head-bf16", help="the checkpoint shard to read the original output head from")
    a = ap.parse_args()
    sys.path[:0] = [str(a.code), str(a.model)]

    import mlx.core as mx
    import numpy as np
    import hc_kernel
    import speed_patches
    from deepinfer_mac.engine import LLM
    from deepinfer_mac.model import model as M

    hc_kernel.install_from_env(M)
    speed_patches.install_from_env(M)
    from encoding import encode_messages

    if a.engram_fp8:
        sys.path.insert(0, str(Path(__file__).parent))
        import engram_fp8

        engram_fp8.install(a.engram_fp8)
    llm = LLM(a.model, expert_cache_gb=a.cache_gb, bounded_replay=False if a.no_bounded_replay else None)
    if a.head_bf16:
        # The original output head, in place of the build's affine 8-bit copy.
        head = llm.model.head
        original = mx.load(a.head_bf16)["head.weight"].astype(mx.float32)
        approx = mx.dequantize(head.w, head.scales, head.biases, group_size=head.group, bits=head.bits).astype(mx.float32)
        cos = (original * approx).sum() / (mx.linalg.norm(original.reshape(-1)) * mx.linalg.norm(approx.reshape(-1)))
        print(json.dumps({"event": "head", "shape": original.shape, "cosine_to_8bit": round(float(cos), 7)}), flush=True)
        head.w, head.scales, head.biases = original, None, None
        mx.eval(head.w)
    tok = llm.tokenizer

    def encode(text):
        return tok.encode(text, add_special_tokens=False).ids

    def token_id(alt):
        """The token whose bytes are this API alternative's, or None. Lost bytes can't be mapped."""
        text = bytes(alt.get("bytes") or []).decode("utf-8", errors="replace")
        if not text or "�" in text or "\x00" in text:
            return None
        ids = encode(text)
        return ids[0] if len(ids) == 1 and tok.decode(ids, skip_special_tokens=False) == text else None

    def aligned(target, api):
        if len(target) != len(api):
            return False
        for t, pos in zip(target, api):
            mine = tok.decode([t], skip_special_tokens=False)
            theirs = bytes(pos.get("bytes") or []).decode("utf-8", errors="replace")
            if mine != theirs and not ("�" in mine and "�" in theirs):
                return False
        return True

    def score(rows, target, api, is_aligned):
        """rows[i] holds the logits that predict target[i]."""
        out = {"tokens": 0, "nll": 0.0, "top1_count": 0, "top1_match": 0, "api_abs": 0.0, "api_n": 0}
        for i, t in enumerate(target):
            x = rows[i].astype(np.float64)
            m = x.max()
            lp = x - m - math.log(np.exp(x - m).sum())
            greedy = int(np.argmax(x))
            out["tokens"] += 1
            out["nll"] -= float(lp[t])
            if not is_aligned:
                continue
            pos = api[i]
            out["api_abs"] += abs(float(lp[t]) - pos["logprob"])
            out["api_n"] += 1
            alts = pos.get("top_logprobs") or []
            if alts:
                best = max(alt["logprob"] for alt in alts)
                ids = [token_id(alt) for alt in alts if alt["logprob"] == best]
                ids = [i for i in ids if i is not None]
                if ids:
                    out["top1_count"] += 1
                    out["top1_match"] += greedy in ids
        return out

    def add(total, one):
        for k, v in one.items():
            total[k] = total.get(k, 0) + v

    def report(label, t, api_nll, cases, skipped):
        print(json.dumps({
            "event": "summary", "mode": label, "cases": cases, "skipped": skipped, "tokens": t.get("tokens", 0),
            "avg_nll": round(t.get("nll", 0) / max(t.get("tokens", 0), 1), 6),
            "api_avg_nll": round(api_nll[0] / max(api_nll[1], 1), 6),
            "top1": f'{t.get("top1_match", 0)}/{t.get("top1_count", 0)}',
            "top1_pct": round(100 * t.get("top1_match", 0) / max(t.get("top1_count", 0), 1), 2),
            "mean_abs_logprob_gap": round(t.get("api_abs", 0) / max(t.get("api_n", 0), 1), 4),
        }), flush=True)

    totals = {"single": {}, f"batch{a.batch}": {}}
    api_nll = [0.0, 0]
    skipped = cases = 0
    ids = sorted(p.stem for p in (a.set / "prompts").glob("case_*.txt"))
    for cid in ids[: a.max_cases or None]:
        t0 = time.perf_counter()
        prompt_text = (a.set / "prompts" / f"{cid}.txt").read_text()
        target = encode((a.set / "continuations" / f"{cid}.txt").read_text())
        resp = json.loads((a.set / "responses" / f"{cid}.json").read_text())
        api = resp["choices"][0]["logprobs"]["content"]
        try:
            text = encode_messages([{"role": "user", "content": prompt_text}], thinking_mode="chat")
        except (ValueError, AssertionError) as e:
            skipped += 1
            print(json.dumps({"event": "skip", "case": cid, "why": str(e)[:200]}), flush=True)
            continue
        prompt = encode(text)
        llm.reset()
        st, logits, _, _ = llm._prefill(prompt, False)
        first = np.array(logits[-1], dtype=np.float32)
        snap = st.snapshot()
        is_aligned = aligned(target, api)
        api_nll[0] -= sum(p["logprob"] for p in api)
        api_nll[1] += len(api)

        rows = [first]
        for t in target[:-1]:
            rows.append(np.array(llm.model.forward(st, [t])[-1], dtype=np.float32))
        one = score(rows, target, api, is_aligned)
        add(totals["single"], one)
        line = {"event": "case", "case": cid, "prompt": len(prompt), "target": len(target), "aligned": is_aligned,
                "single_nll": round(one["nll"] / max(one["tokens"], 1), 4), "single_top1": f'{one["top1_match"]}/{one["top1_count"]}'}

        if a.batch:
            st.restore(snap)
            rows = [first]
            feed = target[:-1]
            for i in range(0, len(feed), a.batch):
                lg = np.array(llm.model.forward(st, feed[i : i + a.batch], all_logits=True), dtype=np.float32)
                rows.extend(lg)
            one = score(rows, target, api, is_aligned)
            add(totals[f"batch{a.batch}"], one)
            line |= {"batch_nll": round(one["nll"] / max(one["tokens"], 1), 4), "batch_top1": f'{one["top1_match"]}/{one["top1_count"]}'}
        cases += 1
        line["s"] = round(time.perf_counter() - t0, 1)
        print(json.dumps(line), flush=True)

    report("single", totals["single"], api_nll, cases, skipped)
    if a.batch:
        report(f"batch{a.batch}", totals[f"batch{a.batch}"], api_nll, cases, skipped)


if __name__ == "__main__":
    main()
