#!/usr/bin/env python3
"""Splits a decode token's compute by model part, with every expert already in memory.

Replays the same tokens from the same state, alternating two kinds of pass:

  native:  the runtime as it is. Times each host sync, so the rest is host-side graph building.
  forced:  evaluates after each model part. It adds syncs, but it attributes GPU time to each part,
           and splits each part into host time (building the graph) and eval time (GPU and waiting).

Forced passes must return the same logits as native ones. The script checks this. Run through
run-smoke.sh. See ../PERFORMANCE.md.

    profile_compute.py --code DIR --model DIR --corpus FILE [--cache-gb 90] [--prompt-tokens 8000]
"""

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

QUESTION = "\n\nExplain in great detail what the text above does, section by section."


class Clock:
    """Attributes time to segments. mark() closes the current segment by evaluating its arrays."""

    def __init__(self, mx):
        self.mx = mx
        self.on = False
        self.layer = -1
        self.reset()

    def reset(self):
        self.build = defaultdict(float)
        self.eval = defaultdict(float)
        self.by_layer = defaultdict(float)
        self.last = time.perf_counter()

    def mark(self, seg, *arrays):
        if not self.on:
            return
        t = time.perf_counter()
        self.build[seg] += t - self.last
        arrays = [a for a in arrays if isinstance(a, self.mx.array)]
        if arrays:
            self.mx.eval(*arrays)
        self.last = time.perf_counter()
        self.eval[seg] += self.last - t
        self.by_layer[self.layer] += self.last - t


def flatten(*items):
    out = []
    for x in items:
        if isinstance(x, (tuple, list)):
            out += flatten(*x)
        elif x is not None:
            out.append(x)
    return out


def instrument(M, model, clock):
    """Wraps model parts in place. With clock.on False, each wrapper only passes through."""

    def after(seg, fn):
        def wrapped(*args, **kw):
            result = fn(*args, **kw)
            clock.mark(seg, *flatten(result))
            return result

        return wrapped

    for name, seg in (("_hc_mixes_c", "hc_mixes"), ("_hc_pre_c", "hc_pre"), ("_hc_post_c", "hc_post")):
        setattr(M, name, after(seg, getattr(M, name)))

    block_call = M.Block.__call__

    def block(self, *args, **kw):
        clock.layer = self.layer_id
        return block_call(self, *args, **kw)

    M.Block.__call__ = block
    M.Engram.__call__ = after("engram", M.Engram.__call__)
    M.Attention._compress = after("attn_compress", M.Attention._compress)
    M.Attention._indexer = after("attn_indexer", M.Attention._indexer)

    compiled = M.Attention._compiled

    def compiled_wrapped(self):
        if not hasattr(self, "_marked"):
            proj, core = compiled(self)
            self._marked = (after("attn_proj", proj), after("attn_core", core))
        return self._marked

    M.Attention._compiled = compiled_wrapped
    attn_call = M.Attention.__call__

    def attn(self, x, positions, st, ring, sh, start, floor=0):
        out = attn_call(self, x, positions, st, ring, sh, start, floor)
        clock.mark("attn_ring", out, ring.kv)
        return out

    M.Attention.__call__ = attn
    moe_call = M.MoE.__call__

    def moe(self, *args, **kw):
        if not hasattr(self, "_rs_c"):
            self._rs_c = after("route_shared", M.mx.compile(self._route_shared))
        return moe_call(self, *args, **kw)

    M.MoE.__call__ = moe
    M.MoE._slab_moe = after("experts", M.MoE._slab_moe)
    model.embed_tokens = after("embed", model.embed_tokens)
    model.head = after("head", model.head)


class NumpyShim:
    """Times np.array() on MLX arrays, each of which forces a host sync."""

    def __init__(self, np, mx, syncs):
        self._np, self._mx, self._syncs = np, mx, syncs

    def __getattr__(self, name):
        return getattr(self._np, name)

    def array(self, a, *args, **kw):
        if not isinstance(a, self._mx.array):
            return self._np.array(a, *args, **kw)
        t = time.perf_counter()
        out = self._np.array(a, *args, **kw)
        self._syncs["np.array", 0] += 1
        self._syncs["np.array", 1] += time.perf_counter() - t
        return out


class MlxShim:
    """Times mx.eval and mx.async_eval."""

    def __init__(self, mx, syncs):
        self._mx, self._syncs = mx, syncs

    def __getattr__(self, name):
        return getattr(self._mx, name)

    def eval(self, *args):
        t = time.perf_counter()
        self._mx.eval(*args)
        self._syncs["mx.eval", 0] += 1
        self._syncs["mx.eval", 1] += time.perf_counter() - t

    def async_eval(self, *args):
        t = time.perf_counter()
        self._mx.async_eval(*args)
        self._syncs["mx.async_eval", 0] += 1
        self._syncs["mx.async_eval", 1] += time.perf_counter() - t




def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--prompt-tokens", type=int, default=8000)
    ap.add_argument("--tokens", type=int, default=140)
    ap.add_argument("--replay", type=int, default=20)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--cache-gb", type=float, default=90.0)
    ap.add_argument("--sinkhorn-kernel", action="store_true", help="run the hc Sinkhorn as one Metal kernel")
    ap.add_argument("--native-only", action="store_true", help="skip the forced passes")
    a = ap.parse_args()
    sys.path[:0] = [str(a.code), str(a.model)]

    import mlx.core as mx
    import numpy as np
    from deepinfer_mac.engine import LLM
    from deepinfer_mac.model import model as M
    from encoding import encode_messages

    import hc_kernel
    import speed_patches

    hc_kernel.install_from_env(M)
    patches = speed_patches.install_from_env(M)
    llm = LLM(a.model, expert_cache_gb=a.cache_gb)
    if a.sinkhorn_kernel:
        import hc_kernel

        hc_kernel.install(M)
    model = llm.model
    syncs = defaultdict(float)
    M.np = NumpyShim(np, mx, syncs)
    M.mx = MlxShim(M.mx, syncs)
    clock = Clock(mx)
    instrument(M, model, clock)
    largs = model.a
    print(json.dumps({
        "event": "setup", "patches": patches, "hc_kernel": bool(__import__("os").environ.get("DEEPINFER_HC_KERNEL")), "mlx": mx.__version__, "prompt_tokens": a.prompt_tokens, "replay": a.replay, "cache_gb": a.cache_gb,
        "n_layers": largs.n_layers, "dim": largs.dim, "hc_mult": largs.hc_mult, "n_heads": largs.n_heads, "head_dim": largs.head_dim,
        "window": largs.window_size, "index_topk": largs.index_topk, "kv_source": list(largs.kv_source_layers),
        "index_source": list(largs.index_source_layers), "ratios": list(largs.compress_ratios),
    }), flush=True)

    corpus = a.corpus.read_text().replace("｜", "|")
    ids = llm.tokenizer.encode(corpus, add_special_tokens=False).ids
    body = llm.tokenizer.decode(ids[: a.prompt_tokens], skip_special_tokens=False)
    text = encode_messages([{"role": "user", "content": body + QUESTION}], thinking_mode="chat")
    prompt = llm.tokenizer.encode(text, add_special_tokens=False).ids
    t = time.perf_counter()
    st, logits, _, _ = llm._prefill(prompt, False)
    tok = int(np.argmax(np.array(logits[-1], dtype=np.float32)))
    print(json.dumps({"event": "prefill", "tokens": len(prompt), "s": round(time.perf_counter() - t, 1)}), flush=True)

    M.MoE.SPEC_K = 0
    fed = []
    for _ in range(a.tokens):
        fed.append(tok)
        tok = int(np.argmax(np.array(model.forward(st, [tok])[-1], dtype=np.float32)))
    # Rewind by replaying is not possible here, so take the snapshot before a fresh tail of tokens.
    snap = st.snapshot()
    tail = []
    for _ in range(a.replay):
        tail.append(tok)
        tok = int(np.argmax(np.array(model.forward(st, [tok])[-1], dtype=np.float32)))

    def run_pass():
        st.restore(snap)
        out = None
        times = []
        for k in tail:
            t = time.perf_counter()
            logits = model.forward(st, [k])
            out = np.array(logits[-1], dtype=np.float32)
            times.append(time.perf_counter() - t)
        return times, out

    for _ in range(2):  # loads anything the tail evicted
        run_pass()

    # The cost of one eval with nothing to do, and of one small GPU job.
    done = mx.zeros(1)
    mx.eval(done)
    t = time.perf_counter()
    for _ in range(500):
        mx.eval(done)
    idle_eval_us = (time.perf_counter() - t) / 500 * 1e6
    t = time.perf_counter()
    for _ in range(500):
        mx.eval(done + 1)
    small_eval_us = (time.perf_counter() - t) / 500 * 1e6
    print(json.dumps({"event": "sync_cost", "idle_eval_us": round(idle_eval_us, 1), "small_job_us": round(small_eval_us, 1)}), flush=True)

    n = len(tail)
    reference = None
    totals = defaultdict(list)
    build_all, eval_all, layer_all = defaultdict(list), defaultdict(list), defaultdict(list)
    for r in range(a.rounds):
        clock.on = False
        syncs.clear()
        times, out = run_pass()
        reference = out if reference is None else reference
        print(json.dumps({"event": "logits_sha", "round": r, "sha": __import__("hashlib").sha256(out.tobytes()).hexdigest()[:16]}), flush=True)
        counts = {k[0]: syncs[k] / n for k in syncs if k[1] == 0}
        waits = {k[0]: round(syncs[k] / n * 1e3, 2) for k in syncs if k[1] == 1}
        native_ms = sum(times) / n * 1e3
        wait_ms = sum(syncs[k] for k in syncs if k[1] == 1) / n * 1e3
        totals["native"].append(native_ms)
        print(json.dumps({
            "event": "native", "round": r, "ms_token": round(native_ms, 1), "ms_median": round(sorted(times)[n // 2] * 1e3, 1),
            "sync_wait_ms": round(wait_ms, 1), "host_ms": round(native_ms - wait_ms, 1), "syncs_per_token": counts, "wait_ms_by_kind": waits,
        }), flush=True)

        if a.native_only:
            continue
        clock.on = True
        clock.reset()
        syncs.clear()
        t0 = time.perf_counter()
        times, out = run_pass()
        forced_ms = (time.perf_counter() - t0) / n * 1e3
        clock.on = False
        totals["forced"].append(forced_ms)
        same = bool(np.array_equal(out, reference))
        print(json.dumps({"event": "forced", "round": r, "ms_token": round(forced_ms, 1), "logits_identical": same}), flush=True)
        for seg in set(clock.build) | set(clock.eval):
            build_all[seg].append(clock.build[seg] / n * 1e3)
            eval_all[seg].append(clock.eval[seg] / n * 1e3)
        for layer, v in clock.by_layer.items():
            layer_all[layer].append(v / n * 1e3)

    def mid(xs):
        return sorted(xs)[len(xs) // 2]

    if a.native_only:
        print(json.dumps({"event": "end", "mlx_peak_GiB": round(mx.get_peak_memory() / 2**30, 1)}), flush=True)
        return
    rows = sorted(((mid(eval_all[s]), mid(build_all[s]), s) for s in eval_all), reverse=True)
    print(json.dumps({
        "event": "summary", "native_ms": round(mid(totals["native"]), 1), "forced_ms": round(mid(totals["forced"]), 1),
        "eval_ms_total": round(sum(r[0] for r in rows), 1), "host_ms_total": round(sum(r[1] for r in rows), 1),
    }), flush=True)
    for e, b, s in rows:
        print(json.dumps({"event": "segment", "seg": s, "eval_ms": round(e, 2), "host_ms": round(b, 2)}), flush=True)
    print(json.dumps({"event": "by_layer", "eval_ms": {str(k): round(mid(v), 2) for k, v in sorted(layer_all.items())}}), flush=True)
    print(json.dumps({"event": "end", "mlx_peak_GiB": round(mx.get_peak_memory() / 2**30, 1)}), flush=True)


if __name__ == "__main__":
    main()
