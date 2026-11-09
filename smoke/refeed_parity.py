#!/usr/bin/env python3
"""Checks DEEPINFER_NO_REFEED's state repair against the runtime's re-feed. See ../PERFORMANCE.md.

From the same state, each trial feeds t and K drafts as one verify batch, keeps the first `kept`
tokens, and then feeds the next token. The runtime's way restores a snapshot and feeds the kept
tokens again; the repair trims the state instead. The trial compares:

  - the state's shape: ring positions, compressor counts and tails, token histories, position.
    These must match exactly.
  - the next token's logits from both states, as top-1 agreement and KL.
  - the noise floor: the kept tokens' logits from the verify batch against the re-feed's, which
    differ only by batch size.

Kept counts cycle through 1..K, at bases that cross compressor group edges.

    run-smoke.sh refeed_parity.py --corpus corpus.txt [--trials 24]
"""

import argparse
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--prompt-tokens", type=int, default=2000)
    ap.add_argument("--drafts", type=int, default=4)
    ap.add_argument("--trials", type=int, default=24)
    ap.add_argument("--cache-gb", type=float, default=90.0)
    a = ap.parse_args()
    sys.path[:0] = [str(a.code), str(a.model), str(Path(__file__).resolve().parent)]

    import numpy as np
    import hc_kernel
    import speed_patches
    from deepinfer_mac.engine import LLM
    from deepinfer_mac.model import model as M
    from encoding import encode_messages

    hc_kernel.install_from_env(M)
    speed_patches.install_from_env(M)
    speed_patches.keep_compress_rows(M)
    mx = M.mx
    llm = LLM(a.model, expert_cache_gb=a.cache_gb)
    m = llm.model

    corpus = a.corpus.read_text().replace("｜", "|")
    ids = llm.tokenizer.encode(corpus, add_special_tokens=False).ids
    body = llm.tokenizer.decode(ids[: a.prompt_tokens], skip_special_tokens=False)
    text = encode_messages([{"role": "user", "content": body + "\n\nSummarize the text above."}], thinking_mode="chat")
    prompt = llm.tokenizer.encode(text, add_special_tokens=False).ids

    K = a.drafts
    st = m.new_state()
    lg = m.forward(st, prompt)
    # a greedy continuation supplies realistic tokens for t, the drafts, and the next token
    cont = [int(mx.argmax(lg[-1]))]
    probe = st.snapshot()
    for _ in range(a.trials * (K + 2)):
        cont.append(int(mx.argmax(m.forward(st, [cont[-1]])[-1])))
    st.restore(probe)
    print(f"prompt {len(prompt)} tokens, continuation {len(cont)}: {llm.tokenizer.decode(cont[:40])!r}")

    def lsm(x):
        x = np.asarray(x, dtype=np.float64)
        return x - x.max() - np.log(np.exp(x - x.max()).sum())

    def kl(p_log, q_log):
        return float(np.sum(np.exp(p_log) * (p_log - q_log)))

    def shape(s):
        return {
            "ring_pos": [r.pos.copy() for r in s.rings],
            "comp": {k: (c.kv.n, None if c.index_k is None else c.index_k.n,
                         None if c.tail_kv is None else c.tail_kv.shape[0]) for k, c in s.comp.items()},
            "tokens": list(s.tokens), "compressed": list(s.compressed_ids), "pos": s.pos,
        }

    def values(s):
        return [r.kv for r in s.rings], {k: (c.kv.view(), c.tail_kv) for k, c in s.comp.items()}

    def maxdiff(x, y):
        if x is None or y is None:
            return 0.0 if x is None and y is None else float("inf")
        return float(mx.max(mx.abs(x.astype(mx.float32) - y.astype(mx.float32))))

    j, fails, kls, floor, top1 = 0, 0, [], [], 0
    for trial in range(a.trials):
        kept = trial % K + 1
        T = cont[j : j + K + 1]
        after = cont[j + kept]
        snap_a, snap_b = st.snapshot(), st.snapshot()

        # the runtime: verify, restore, feed the kept tokens again
        vlog = np.array(m.forward(st, T, all_logits=True), dtype=np.float32)
        st.restore(snap_a)
        rlog = np.array(m.forward(st, T[:kept], all_logits=True), dtype=np.float32)
        shape_a, vals_a = shape(st), values(st)
        snap_next = st.snapshot()
        next_a = np.array(m.forward(st, [after])[-1], dtype=np.float32)

        # the repair: verify, then trim
        st.restore(snap_b)
        snap_c = st.snapshot()
        m.forward(st, T, all_logits=True)
        speed_patches.trim_state(M, st, snap_c, kept)
        shape_b, vals_b = shape(st), values(st)
        next_b = np.array(m.forward(st, [after])[-1], dtype=np.float32)

        same = (all(np.array_equal(x, y) for x, y in zip(shape_a["ring_pos"], shape_b["ring_pos"]))
                and all(shape_a[k] == shape_b[k] for k in ("comp", "tokens", "compressed", "pos")))
        ring_d = max(maxdiff(x, y) for x, y in zip(vals_a[0], vals_b[0]))
        comp_d = max(max(maxdiff(x[0], y[0]), maxdiff(x[1], y[1])) for x, y in zip(vals_a[1].values(), vals_b[1].values()))
        la, lb = lsm(next_a), lsm(next_b)
        d = kl(la, lb)
        f = max(kl(lsm(rlog[i]), lsm(vlog[i])) for i in range(kept))
        agree = int(np.argmax(la) == np.argmax(lb))
        fails += not same
        kls.append(d)
        floor.append(f)
        top1 += agree
        print(f"  trial {trial:2d} base {snap_c['pos']} kept {kept}: shape {'same' if same else 'DIFFERS'}, "
              f"ring |d| {ring_d:.3g}, compressor |d| {comp_d:.3g}, next KL {d:.2e}, top-1 {'same' if agree else 'differs'}, "
              f"batch floor KL {f:.2e}")

        # continue from the re-feed's state, so the next trial starts from the runtime's path
        st.restore(snap_next)
        m.forward(st, [after])
        j += kept + 1

    print(f"shape mismatches {fails} of {a.trials}; next-token KL mean {np.mean(kls):.2e} max {np.max(kls):.2e}; "
          f"top-1 same {top1}/{a.trials}; batch floor KL mean {np.mean(floor):.2e} max {np.max(floor):.2e}")
    ok = fails == 0 and np.max(kls) < 10 * max(np.max(floor), 1e-4)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
