#!/usr/bin/env python3
"""Replays a routing trace from trace_routes.py through expert cache policies.

Reports decode misses per token, the number that sets read time. Policies:

  lru:     the store's policy, with speculative reads inserted at the cold end.
  lru-nospec: the same without speculation.
  decay-H: evicts the lowest routing count, with counts halving every H accesses of that expert's
           clock. It's the shape of Basalt's adaptive tier.
  slru-P:  segmented LRU: new experts go to a probation segment that holds a share P of the slots.
  lru2:    evicts the oldest second-to-last use.
  slru-P+spec: the same, with speculative reads inserted cold in probation.
  opt:     Belady's perfect foresight. No real policy can beat it.

The simulation has no timing. It treats each layer's experts as one group that can't evict itself.

    simulate_cache.py TRACE.jsonl --slots N
"""

import argparse
import heapq
import json
from collections import OrderedDict, defaultdict
from pathlib import Path


def load(path):
    events = []
    for line in Path(path).read_text().splitlines():
        kind, key, ids = json.loads(line)
        if kind in "DPS":
            events.append((kind, key, ids))
    return events


class Stats:
    def __init__(self):
        self.miss = defaultdict(int)
        self.access = defaultdict(int)
        self.spec_reads = 0


class LRU:
    def __init__(self, slots):
        self.slots, self.d = slots, OrderedDict()

    def touch(self, k, group):
        if k in self.d:
            self.d.move_to_end(k)
            return True
        self._make_room(group)
        self.d[k] = 1
        return False

    def _make_room(self, group):
        while len(self.d) >= self.slots:
            for v in self.d:
                if v not in group:
                    del self.d[v]
                    break
            else:
                return

    def speculate(self, k, group):
        if k in self.d:
            return False
        self._make_room(group)
        self.d[k] = 1
        self.d.move_to_end(k, last=False)
        return True


class SLRU(LRU):
    def __init__(self, slots, share):
        super().__init__(slots)
        self.limit = max(1, int(slots * (1 - share)))
        self.hot = OrderedDict()

    def touch(self, k, group):
        if k in self.hot:
            self.hot.move_to_end(k)
            return True
        if k in self.d:
            del self.d[k]
            self.hot[k] = 1
            while len(self.hot) > self.limit:
                v, _ = self.hot.popitem(last=False)
                self.d[v] = 1
            return True
        while len(self.d) + len(self.hot) >= self.slots:
            pool = self.d if self.d else self.hot
            for v in pool:
                if v not in group:
                    del pool[v]
                    break
            else:
                break
        self.d[k] = 1
        return False

    def speculate(self, k, group):
        if k in self.d or k in self.hot:
            return False
        while len(self.d) + len(self.hot) >= self.slots:
            pool = self.d if self.d else self.hot
            for v in pool:
                if v not in group:
                    del pool[v]
                    break
            else:
                break
        self.d[k] = 1
        self.d.move_to_end(k, last=False)
        return True


class Decay:
    """Scores are stored as log-free counts relative to a growing weight, so old entries needn't change."""

    def __init__(self, slots, half_life):
        self.slots, self.grow = slots, 2 ** (1 / half_life)
        self.w, self.score, self.heap = 1.0, {}, []
        self.seen = {}

    def touch(self, k, group):
        self.w *= self.grow
        if self.w > 1e200:
            f = 1 / self.w
            self.score = {q: s * f for q, s in self.score.items()}
            self.seen = {q: s * f for q, s in self.seen.items()}
            self.heap = [(s, q) for q, s in self.score.items()]
            heapq.heapify(self.heap)
            self.w = 1.0
        hit = k in self.score
        new = self.seen.get(k, 0.0) + self.w
        self.seen[k] = new
        if not hit:
            self._make_room(group)
        self.score[k] = new
        heapq.heappush(self.heap, (new, k))
        return hit

    def _make_room(self, group):
        kept = []
        while len(self.score) >= self.slots and self.heap:
            s, v = heapq.heappop(self.heap)
            if self.score.get(v) != s:
                continue
            if v in group:
                kept.append((s, v))
                continue
            del self.score[v]
        for item in kept:
            heapq.heappush(self.heap, item)

    def speculate(self, k, group):
        return False


class LRU2:
    def __init__(self, slots):
        self.slots, self.t = slots, 0
        self.prev, self.last, self.heap, self.in_cache = {}, {}, [], set()

    def touch(self, k, group):
        self.t += 1
        hit = k in self.in_cache
        self.prev[k] = self.last.get(k, 0)
        self.last[k] = self.t
        if not hit:
            kept = []
            while len(self.in_cache) >= self.slots and self.heap:
                p, v = heapq.heappop(self.heap)
                if v not in self.in_cache or self.prev[v] != p:
                    continue
                if v in group:
                    kept.append((p, v))
                    continue
                self.in_cache.discard(v)
            for item in kept:
                heapq.heappush(self.heap, item)
            self.in_cache.add(k)
        heapq.heappush(self.heap, (self.prev[k], k))
        return hit

    def speculate(self, k, group):
        return False


def run_online(events, cache, use_spec):
    st = Stats()
    for kind, key, ids in events:
        group = {(key, e) for e in ids}
        if kind == "S":
            if use_spec:
                for e in ids:
                    st.spec_reads += bool(cache.speculate((key, e), {(key, e)}))
            continue
        for k in group:
            st.access[kind] += 1
            if not cache.touch(k, group):
                st.miss[kind] += 1
    return st


def run_opt(events, slots):
    demand = [(kind, key, ids) for kind, key, ids in events if kind != "S"]
    next_use = [None] * len(demand)
    seen = {}
    for i in range(len(demand) - 1, -1, -1):
        _, key, ids = demand[i]
        d = {}
        for e in ids:
            d[e] = seen.get((key, e), float("inf"))
            seen[(key, e)] = i
        next_use[i] = d
    st = Stats()
    current, heap = {}, []
    for i, (kind, key, ids) in enumerate(demand):
        group = {(key, e) for e in ids}
        for e in ids:
            k = (key, e)
            st.access[kind] += 1
            nu = next_use[i][e]
            if k in current:
                current[k] = nu
                heapq.heappush(heap, (-nu, k))
                continue
            st.miss[kind] += 1
            kept = []
            while len(current) >= slots and heap:
                n, v = heapq.heappop(heap)
                if current.get(v) != -n:
                    continue
                if v in group:
                    kept.append((n, v))
                    continue
                del current[v]
            for item in kept:
                heapq.heappush(heap, item)
            current[k] = nu
            heapq.heappush(heap, (-nu, k))
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace", type=Path)
    ap.add_argument("--slots", type=int, required=True)
    ap.add_argument("--only", help="comma-separated policy names")
    a = ap.parse_args()
    events = load(a.trace)
    tokens = sum(1 for k, key, _ in events if k == "D" and key == "L00")
    policies = {
        "lru": lambda: run_online(events, LRU(a.slots), True),
        "lru-nospec": lambda: run_online(events, LRU(a.slots), False),
        "lru2": lambda: run_online(events, LRU2(a.slots), False),
        "opt": lambda: run_opt(events, a.slots),
    }
    for share in (0.1, 0.2, 0.5):
        policies[f"slru-{share}"] = lambda s=share: run_online(events, SLRU(a.slots, s), False)
    policies["slru-0.2+spec"] = lambda: run_online(events, SLRU(a.slots, 0.2), True)
    for half_life in (2000, 20000, 200000, 2000000):
        policies[f"decay-{half_life}"] = lambda h=half_life: run_online(events, Decay(a.slots, h), False)
    print(json.dumps({"event": "trace", "file": a.trace.name, "slots": a.slots, "decode_tokens": tokens, "events": len(events)}), flush=True)
    wanted = a.only.split(",") if a.only else None
    for name, run in policies.items():
        if wanted and name not in wanted:
            continue
        s = run()
        print(json.dumps({
            "policy": name, "decode_miss_per_token": round(s.miss["D"] / max(tokens, 1), 2), "decode_misses": s.miss["D"],
            "prefill_misses": s.miss["P"], "spec_reads": s.spec_reads, "decode_hit_rate": round(1 - s.miss["D"] / max(s.access["D"], 1), 4),
        }), flush=True)


if __name__ == "__main__":
    main()
