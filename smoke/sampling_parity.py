#!/usr/bin/env python3
"""Checks DEEPINFER_FAST_SAMPLING against the runtime's own sampling. See ../PERFORMANCE.md.

  1. Distributions: the same support, and probabilities and logprobs within float32 rounding of
     engine._distribution and dspark._probs.
  2. Draws: token frequencies match the distribution, and no draw lands on a filtered token.
  3. Acceptance: the first token out of speculative sampling follows the target distribution, for
     both the runtime's accept and the fast one.

Frequencies are scored as z = (count - N p) / sqrt(N p (1 - p)) over tokens with p > 1e-3. With
about 30 such tokens, a max |z| under about 4 is normal.

    run-smoke.sh sampling_parity.py [--draws 100000]
"""

import argparse
import dataclasses
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--draws", type=int, default=100000)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    sys.path[:0] = [str(a.code), str(Path(__file__).resolve().parent)]

    import numpy as np
    import speed_patches as S
    from deepinfer_mac import dspark as D
    from deepinfer_mac import engine as E

    ref_sample_lp, ref_accept = E.sample_lp, D.accept
    S.fast_sampling()
    fast_sample_lp, fast_accept = E.sample_lp, D.accept
    gen = np.random.default_rng(a.seed)
    worst = {"prob": 0.0, "logprob": 0.0, "z": 0.0, "support": 0, "filtered draws": 0}

    def params(vocab, **kw):
        # the default blacklist names ids of the full vocabulary
        return E.SamplingParams(**kw) if vocab == 129280 else E.SamplingParams(blacklist=(), **kw)

    def logits(vocab, peak, spread=2.0):
        x = (gen.standard_normal(vocab) * spread).astype(np.float32)
        x[gen.choice(vocab, 30, replace=False)] += peak * gen.random(30).astype(np.float32)
        return x

    def zmax(counts, p, n):
        if not np.any((p > 1e-3) & (p < 1)):
            return 0.0
        big = (p > 1e-3) & (p < 1)  # a token with p = 1 can't deviate
        return float(np.max(np.abs(counts[big] - n * p[big]) / np.sqrt(n * p[big] * (1 - p[big]))))

    print("1. distributions")
    for vocab in (129280, 1000):
        for peak, spread in ((12.0, 2.0), (4.0, 1.0)):
            for temp in (1.0, 0.7):
                for top_p in (1.0, 0.95, 0.5):
                    for masked in (False, True):
                        x = logits(vocab, peak, spread)
                        mask = gen.random(vocab) > 0.3 if masked else None
                        sp = params(vocab, temperature=temp, top_p=top_p)
                        d = S._dist(np, x, sp, mask)
                        new = d.w / d.s
                        ref = np.exp(E._distribution(x, sp, mask))
                        sup = int(np.sum((new > 0) != (ref > 0)))
                        dp = float(np.max(np.abs(new - ref)))
                        if not masked:
                            # dspark._probs leaves out the blacklist, so compare it without one
                            nb = dataclasses.replace(sp, blacklist=())
                            d_nb = S._dist(np, x, nb)
                            dp = max(dp, float(np.max(np.abs(d_nb.w / d_nb.s - D._probs(x, nb)))))
                        lp_ref = E._distribution(x, sp, mask)
                        top = [t for t in np.argsort(-lp_ref)[:20] if lp_ref[t] > -np.inf]
                        dl = max(abs(d.logprob(t) - lp_ref[t]) for t in top)
                        print(f"   vocab {vocab:6d} peak {peak:4.1f} T {temp} top_p {top_p:4.2f} mask {masked!s:5}: "
                              f"support differs {sup}, max |dp| {dp:.2e}, max |dlogprob| {dl:.2e}, nucleus {int(np.sum(new > 0))}")
                        worst["support"] = max(worst["support"], sup)
                        worst["prob"] = max(worst["prob"], dp)
                        worst["logprob"] = max(worst["logprob"], dl)

    print(f"2. draws, {a.draws} each")
    for vocab in (129280, 1000):
        for top_p, masked in ((1.0, False), (0.95, True), (0.5, False)):
            x = logits(vocab, 10.0)
            mask = gen.random(vocab) > 0.3 if masked else None
            sp = params(vocab, temperature=1.0, top_p=top_p)
            p = np.exp(E._distribution(x, sp, mask))
            rng = np.random.default_rng(a.seed)
            counts = np.bincount([fast_sample_lp(x, sp, rng, mask)[0] for _ in range(a.draws)], minlength=vocab)
            bad = int(counts[p == 0].sum())
            z = zmax(counts, p, a.draws)
            print(f"   vocab {vocab:6d} top_p {top_p:4.2f} mask {masked!s:5}: max |z| {z:.2f}, draws on filtered tokens {bad}")
            worst["z"] = max(worst["z"], z)
            worst["filtered draws"] += bad

    print(f"3. acceptance, {a.draws} rounds each")
    for vocab in (512, 300):
        for top_p in (1.0, 0.9):
            # no blacklist: the runtime's accept leaves it out, so both sides compare like for like
            sp = E.SamplingParams(temperature=1.0, top_p=top_p, blacklist=())
            vlog = np.stack([logits(vocab, 6.0), logits(vocab, 6.0)])
            dlog = logits(vocab, 6.0)[None]
            p = np.exp(E._distribution(vlog[0], sp, None))
            q = np.exp(E._distribution(dlog[0], sp, None))
            for name, fn in (("runtime", ref_accept), ("fast", fast_accept)):
                rng = np.random.default_rng(a.seed)
                firsts = []
                for _ in range(a.draws):
                    d = int(rng.choice(vocab, p=q))
                    acc, nxt = fn(vlog, dlog, [d], sp, rng)
                    firsts.append(d if acc else nxt)
                counts = np.bincount(firsts, minlength=vocab)
                z = zmax(counts, p, a.draws)
                bad = int(counts[p == 0].sum())
                print(f"   vocab {vocab:4d} top_p {top_p:3.1f} {name:7s}: max |z| {z:.2f}, outside the nucleus {bad}")
                if name == "fast":
                    worst["z"] = max(worst["z"], z)
                    worst["filtered draws"] += bad

    print("worst:", ", ".join(f"{k} {v:.3g}" if isinstance(v, float) else f"{k} {v}" for k, v in worst.items()))
    ok = worst["support"] == 0 and worst["filtered draws"] == 0 and worst["prob"] < 1e-5 and worst["z"] < 5
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
