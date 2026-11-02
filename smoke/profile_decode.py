#!/usr/bin/env python3
"""Shows where decode time goes: SSD reads, or compute. See ../PERFORMANCE.md.

Decodes greedily after a real prompt, then replays the same tokens from the same state. The replay
routes to the same experts, so they are already in memory: its speed is the compute ceiling. The gap
between the two passes is the cost of reading experts. Run through run-smoke.sh.

    profile_decode.py --code DIR --model DIR --corpus FILE [--cache-gb 64] [--tokens 300]
    profile_decode.py --code DIR --model DIR --bench-io

DEEPINFER_PAGE_CACHE and DEEPINFER_IO_SPLIT reach the store through the environment.
"""

import argparse
import cProfile
import json
import os
import pstats
import random
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

QUESTION = "\n\nExplain in great detail what the text above does, section by section."


class GpuSampler(threading.Thread):
    """Samples the GPU's utilization once a second. It needs no root, unlike powermetrics."""

    def __init__(self):
        super().__init__(daemon=True)
        self.samples = []

    def run(self):
        while True:
            out = subprocess.run(
                ["ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"], capture_output=True, text=True
            ).stdout
            m = re.search(r'"Device Utilization %"=(\d+)', out)
            if m:
                self.samples.append(int(m[1]))
            time.sleep(1)

    def mean_since(self, start):
        s = self.samples[start:]
        return round(sum(s) / len(s), 1) if s else None


def median(xs):
    return sorted(xs)[len(xs) // 2] if xs else 0.0


def bench_io(store):
    """Raw read rate of expert records at several thread counts, with the store's read settings."""
    keys = sorted(store.paths)
    for threads in (1, 2, 4, 8, 12, 16, 24):
        stop = time.perf_counter() + 5
        latencies = [[] for _ in range(threads)]

        def worker(i):
            rng = random.Random(i)
            total = 0
            buf = bytearray(max(store.layouts[k].stride for k in keys))
            view = memoryview(buf)
            while time.perf_counter() < stop:
                k = rng.choice(keys)
                stride = store.layouts[k].stride
                t = time.perf_counter()
                total += os.preadv(store._fd(k), [view[:stride]], rng.randrange(384) * stride)
                latencies[i].append(time.perf_counter() - t)
            return total

        t0 = time.perf_counter()
        with ThreadPoolExecutor(threads) as pool:
            got = sum(pool.map(worker, range(threads)))
        dt = time.perf_counter() - t0
        lat = sorted(x for ls in latencies for x in ls)
        print(json.dumps({
            "event": "bench_io", "threads": threads, "GB_s": round(got / dt / 1e9, 2),
            "record_MB": round(got / len(lat) / 1e6, 1), "lat_ms_p50": round(lat[len(lat) // 2] * 1e3, 1),
            "lat_ms_p99": round(lat[int(len(lat) * 0.99)] * 1e3, 1),
        }), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--corpus", type=Path)
    ap.add_argument("--prompt-tokens", type=int, default=8000)
    ap.add_argument("--tokens", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=100, help="decode tokens left out of the steady figures")
    ap.add_argument("--replay", type=int, default=100, help="tokens to replay for the compute ceiling")
    ap.add_argument("--cache-gb", type=float, default=64.0)
    ap.add_argument("--spec-k", type=int, default=3)
    ap.add_argument("--io-threads", type=int, default=8)
    ap.add_argument("--skip-miss", type=float, default=0.0)
    ap.add_argument("--spec-threads", type=int, default=1, help="threads for speculative reads")
    ap.add_argument("--bench-io", action="store_true")
    ap.add_argument("--cprofile", action="store_true", help="profile one more replay, to split Python from GPU time")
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
    speed_patches.install_from_env(M)
    M.MoE.SPEC_K = a.spec_k
    M.MoE.SKIP_MISS_BELOW = a.skip_miss
    llm = LLM(a.model, expert_cache_gb=8.0 if a.bench_io else a.cache_gb)
    store = llm.weights.experts
    store.pool = ThreadPoolExecutor(a.io_threads, thread_name_prefix="expert-io")
    store.spec_pool = ThreadPoolExecutor(a.spec_threads, thread_name_prefix="expert-spec")
    print(json.dumps({"event": "setup", "mlx": mx.__version__, "python": sys.version.split()[0], **vars(a) | {
        "code": str(a.code), "model": str(a.model), "corpus": str(a.corpus)},
        "page_cache": store.PAGE_CACHE, "io_split": store.IO_SPLIT, "slab_GiB": round(store.used / 2**30, 1)}), flush=True)
    if a.bench_io:
        bench_io(store)
        return

    gpu = GpuSampler()
    gpu.start()

    def run(label, tokens, skip=0):
        """Feeds `tokens`, or decodes greedily when it is an int, and reports the tokens after `skip`."""
        nonlocal tok
        rows, fed = [], []
        n = tokens if isinstance(tokens, int) else len(tokens)
        for i in range(n):
            if i == skip:
                g0, s0, c0, t0 = len(gpu.samples), dict(store.stats), time.process_time(), time.perf_counter()
            if not isinstance(tokens, int):
                tok = tokens[i]
            fed.append(tok)
            t = time.perf_counter()
            logits = llm.model.forward(st, [tok])
            next_tok = int(np.argmax(np.array(logits[-1], dtype=np.float32)))
            rows.append(time.perf_counter() - t)
            if isinstance(tokens, int):
                tok = next_tok
        wall = time.perf_counter() - t0
        s, m = store.stats, n - skip
        d = {k: s[k] - s0[k] for k in s}
        print(json.dumps({
            "event": "phase", "label": label, "tokens": m, "tok_s": round(m / wall, 2),
            "ms_median": round(median(rows[skip:]) * 1e3, 1), "ms_mean": round(wall / m * 1e3, 1),
            "ssd_wait_ms": round(d["wait_s"] / m * 1e3, 1), "misses": round(d["misses"] / m, 1),
            "hits": round(d["hits"] / m, 1), "spec_hits": round(d["prefetch_hits"] / m, 1),
            "GB_token": round(d["bytes"] / m / 1e9, 3), "spec_GB_token": round(d["spec_bytes"] / m / 1e9, 3),
            "read_GB_s": round(d["bytes"] / wall / 1e9, 2), "gpu_util": gpu.mean_since(g0),
            "cpu_cores": round((time.process_time() - c0) / wall, 2),
        }), flush=True)
        return fed

    corpus = a.corpus.read_text().replace("｜", "|")
    ids = llm.tokenizer.encode(corpus, add_special_tokens=False).ids
    body = llm.tokenizer.decode(ids[: a.prompt_tokens], skip_special_tokens=False)
    text = encode_messages([{"role": "user", "content": body + QUESTION}], thinking_mode="chat")
    prompt = llm.tokenizer.encode(text, add_special_tokens=False).ids

    t = time.perf_counter()
    s0 = dict(store.stats)
    st, logits, _, _ = llm._prefill(prompt, False)
    tok = int(np.argmax(np.array(logits[-1], dtype=np.float32)))
    print(json.dumps({
        "event": "prefill", "tokens": len(prompt), "s": round(time.perf_counter() - t, 1),
        "GB_read": round((store.stats["bytes"] - s0["bytes"]) / 1e9, 1), "ssd_wait_s": round(store.stats["wait_s"] - s0["wait_s"], 1),
    }), flush=True)

    snap = st.snapshot()
    fed = run("decode", a.tokens, skip=a.warmup)
    if a.replay:
        last = fed[-a.replay:]
        # Bring the state to where the tail began, so the replay routes as the decode did.
        st.restore(snap)
        M.MoE.SPEC_K = 0
        run("catch-up", fed[: -a.replay])
        snap = st.snapshot()
        for label in ("replay-load", "replay-compute"):  # the first pass loads anything evicted since
            st.restore(snap)
            run(label, last)
        if a.cprofile:
            # Blocking on the GPU shows up as time inside the C calls that force evaluation.
            st.restore(snap)
            prof = cProfile.Profile()
            prof.enable()
            run("replay-cprofile", last)
            prof.disable()
            pstats.Stats(prof).sort_stats("tottime").print_stats(18)

    print(json.dumps({
        "event": "end", "mlx_peak_GiB": round(mx.get_peak_memory() / 2**30, 1), "hit_rate": round(store.hit_rate(), 3),
    }), flush=True)


if __name__ == "__main__":
    main()
