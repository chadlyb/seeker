#!/usr/bin/env python3
"""Times the host-side sampling work of one DSpark round, with no model loaded. See ../PERFORMANCE.md.

A round at temperature above 0 copies each of the draft's Markov rows to the host and samples it
(dspark.py draft), copies the verify logits, runs speculative acceptance over them (dspark.py
accept), and takes a log-softmax per emitted token (dspark.py generate). This replays that work on
random logits of the model's vocabulary size, through the runtime's own functions. Values barely
matter to the cost, which is set by the vocabulary size.

    run-smoke.sh time_sampling.py [--fast] [--rounds 200] [--drafts 4] [--top-p 1.0 0.95]
"""

import argparse
import sys
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--vocab", type=int, default=129280)
    ap.add_argument("--block", type=int, default=5, help="Markov rows the draft samples (dspark_block_size)")
    ap.add_argument("--drafts", type=int, default=4, help="drafts verified per round, all accepted")
    ap.add_argument("--rounds", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, nargs="+", default=[1.0, 0.95])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--fast", action="store_true", help="time DEEPINFER_FAST_SAMPLING instead of the runtime's own")
    a = ap.parse_args()
    sys.path[:0] = [str(a.code), str(Path(__file__).resolve().parent)]

    import mlx.core as mx
    import numpy as np
    from deepinfer_mac import engine as E
    from deepinfer_mac import dspark as D

    if a.fast:
        import speed_patches

        speed_patches.fast_sampling()

    gen = np.random.default_rng(a.seed)
    k = a.drafts

    def logits(rows):
        # peaked like a real next-token distribution: one strong token per row over a broad tail
        x = (gen.standard_normal((rows, a.vocab)) * 2.0).astype(np.float32)
        x[np.arange(rows), gen.integers(0, a.vocab, rows)] += 18.0
        return x

    print(f"{'fast' if a.fast else 'runtime'} sampling: vocab {a.vocab}, block {a.block}, drafts {k}, rounds {a.rounds}, temperature {a.temperature}")
    for top_p in a.top_p:
        sp = E.SamplingParams(temperature=a.temperature, top_p=top_p)
        rng = np.random.default_rng(a.seed)
        parts = {"draft copy": 0.0, "draft sample": 0.0, "verify copy": 0.0, "accept": 0.0, "log_softmax": 0.0}
        plain = 0.0
        for _ in range(a.rounds):
            dl = mx.array(logits(a.block))
            vl = mx.array(logits(k + 1))
            mx.eval(dl, vl)

            t0 = time.perf_counter()
            rows = []
            for i in range(a.block):
                rows.append(np.array(dl[i], dtype=np.float32))
            t1 = time.perf_counter()
            drafts = [E.sample(r, sp, rng) for r in rows]
            t2 = time.perf_counter()
            vlog = np.array(vl, dtype=np.float32)
            # make every draft the target's top token, so accept runs its full k-step path
            vlog[np.arange(k), drafts[:k]] = vlog[:k].max(axis=1) + 30.0
            t3 = time.perf_counter()
            acc, nxt = D.accept(vlog, np.stack(rows)[:k], drafts[:k], sp, rng)
            t4 = time.perf_counter()
            for j, tok in enumerate(drafts[:acc] + [nxt]):
                float(E.log_softmax(vlog[j])[tok])
            t5 = time.perf_counter()
            E.sample_lp(np.array(vl[0], dtype=np.float32), sp, rng)
            t6 = time.perf_counter()

            for name, dt in zip(parts, (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4)):
                parts[name] += dt
            plain += t6 - t5

        total = sum(parts.values()) / a.rounds * 1e3
        print(f"\ntop_p {top_p}: {total:.2f} ms per round, {total / (k + 1):.2f} ms per emitted token at {k + 1} tokens per round")
        for name, s in parts.items():
            print(f"  {name:13s} {s / a.rounds * 1e3:7.2f} ms")
        print(f"  plain decode sample_lp, one token: {plain / a.rounds * 1e3:.2f} ms")


if __name__ == "__main__":
    main()
