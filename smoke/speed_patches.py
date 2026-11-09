#!/usr/bin/env python3
"""Optional runtime changes under test, each turned on by an environment variable. See ../PERFORMANCE.md.

  DEEPINFER_ASYNC_EXPERTS=1: start the GPU once a decode layer's expert graph exists, even when every
      expert was a hit. The runtime otherwise leaves the GPU idle until the next layer's routing sync.
  DEEPINFER_NO_INDEX_EVAL=1: skip the indexer's eval on single-token forwards. It exists to bound
      memory during prefill.
  DEEPINFER_SMALL_BATCH=N: give forwards of up to N tokens the decode path: one gather_qmm over the
      slab, hits first, and no blocking evals between expert groups.
  DEEPINFER_SPEC_BATCH=1: with DEEPINFER_SMALL_BATCH, also guess a later layer's experts during small
      batches, from the last token. The runtime guesses only on single-token forwards.
  DEEPINFER_SPEC_HORIZON=H: guess the experts of the layer H ahead instead of the next layer, which
      gives the read more time to land. Layers before H get no guess.
  DEEPINFER_FAST_SAMPLING=1: cheaper host sampling at temperature above 0, for plain decoding and for
      DSpark's drafts and acceptance. The same distribution, computed in float32 with float64 sums;
      top-p sorts only the tokens that can be in the nucleus. Greedy decoding and top-k keep the
      runtime's own code.
"""

import math
import os


class _SkippableEval:
    """Stands in for the mlx module inside model.py, so that eval can be skipped in one place."""

    def __init__(self, mx):
        self._mx = mx
        self.skip = False

    def __getattr__(self, name):
        return getattr(self._mx, name)

    def eval(self, *args):
        if not self.skip:
            self._mx.eval(*args)


def async_experts(M):
    slab_moe = M.MoE._slab_moe
    mx = M.mx

    def wrapped(self, x, xq, w, idx_np, y):
        out = slab_moe(self, x, xq, w, idx_np, y)
        if x.shape[0] == 1:
            mx.async_eval(out)
        return out

    M.MoE._slab_moe = wrapped


def no_index_eval(M):
    proxy = _SkippableEval(M.mx)
    M.mx = proxy
    index_block = M.Attention._index_block

    def wrapped(self, q, *args, **kw):
        proxy.skip = q.shape[0] == 1
        try:
            return index_block(self, q, *args, **kw)
        finally:
            proxy.skip = False

    M.Attention._index_block = wrapped


def spec_horizon(M, horizon):
    init = M.Transformer.__init__

    def wrapped(self, *args, **kw):
        init(self, *args, **kw)
        for i, layer in enumerate(self.layers):
            j = i + horizon
            layer.ffn.next_moe = self.layers[j].ffn if j < len(self.layers) else None

    M.Transformer.__init__ = wrapped


def small_batch(M, limit, guess=False):
    np, mx = M.np, M.mx
    slab_moe = M.MoE._slab_moe
    experts_into = M.MoE._experts_into

    def into(self, y, x, xq, w, idx_np, group):
        slab, slots = self.experts.get_slots(self.key, group)
        slot_of = dict(zip(group, slots))
        rows, cols = np.nonzero(np.isin(idx_np, group))
        order = np.argsort(np.array([slot_of[e] for e in idx_np[rows, cols]]), kind="stable")
        rows, cols = rows[order], cols[order]
        rhs = mx.array(np.array([slot_of[e] for e in idx_np[rows, cols]], dtype=np.uint32))[:, None]
        r = mx.array(rows.astype(np.int32))
        xr = xq[r][:, None, None, :]
        q1, q3, q2 = slab.proj("w1"), slab.proj("w3"), slab.proj("w2")
        wk = w[r, mx.array(cols.astype(np.int32))].astype(mx.float32)[:, None, None, None]
        lim = mx.array(self.a.swiglu_limit, dtype=mx.float32)
        if q1[2] is None:
            f = M._ffn_fns.get("fp4")
            if f is None:
                f = M._ffn_fns["fp4"] = mx.compile(lambda xr, rhs, wk, lim, a1, b1, a3, b3, a2, b2: M._slab_ffn_fp4(
                    xr, rhs, wk, lim, (a1, b1), (a3, b3), (a2, b2)))
            o = f(xr, rhs, wk, lim, q1[0], q1[1], q3[0], q3[1], q2[0], q2[1])
        else:
            key = (q1[3], q3[3], q2[3])
            f = M._ffn_fns.get(key)
            if f is None:
                f = M._ffn_fns[key] = mx.compile(lambda xr, rhs, wk, lim, a1, b1, c1, a3, b3, c3, a2, b2, c2: M._slab_ffn(
                    xr, rhs, wk, lim, (a1, b1, c1, key[0]), (a3, b3, c3, key[1]), (a2, b2, c2, key[2])))
            o = f(xr, rhs, wk, lim, *q1[:3], *q3[:3], *q2[:3])
        return y.at[r].add(o)

    def moe(self, x, xq, w, idx_np, y):
        if not 1 < x.shape[0] <= limit:
            return slab_moe(self, x, xq, w, idx_np, y)
        ids = [e for e in np.unique(idx_np).tolist() if e >= 0]
        self.experts.prefetch(self.key, ids)
        nxt = self.next_moe
        if guess and nxt is not None and self.SPEC_K:
            sc = mx.sqrt(mx.logaddexp(x[-1:].astype(mx.float32) @ nxt.gate_w.T, 0.0)) + nxt.bias
            pred = np.array(mx.argpartition(-sc, kth=self.SPEC_K - 1, axis=-1)[:, : self.SPEC_K])
            self.experts.speculate(nxt.key, pred[0].tolist(), [self.experts.inflight.get((self.key, e)) for e in ids])
        hits = [e for e in ids if self.experts.resident(self.key, e)]
        groups = [g for g in (hits, [e for e in ids if e not in hits]) if g]
        for gi, group in enumerate(groups):
            y = into(self, y, x, xq, w, idx_np, group)
            if gi + 1 < len(groups):
                mx.async_eval(y)
        return y.astype(x.dtype)

    M.MoE._slab_moe = moe
    M.MoE._experts_into = experts_into


_BLOCK = 256  # tokens per block in a two-level draw


class _Dist:
    """A sampling distribution: x holds the filtered logits after temperature (-inf where filtered),
    w = exp(x - m) the unnormalized weights in float32, and s their sum in float64."""

    __slots__ = ("x", "m", "w", "s")

    def __init__(self, x, m, w, s):
        self.x, self.m, self.w, self.s = x, m, w, s

    def prob(self, t):
        return float(self.w[t]) / self.s

    def logprob(self, t):
        return float(self.x[t]) - float(self.m) - math.log(self.s)


def _dist(np, logits, sp, mask=None):
    """The runtime's order: mask, blacklist, temperature, softmax, then top-p."""
    x = np.array(logits, dtype=np.float32)
    if mask is not None:
        x[~mask] = -np.inf
    if sp.blacklist:
        x[list(sp.blacklist)] = -np.inf
    x /= sp.temperature
    m = x.max()
    w = np.exp(x - m)
    s = float(w.sum(dtype=np.float64))
    if sp.top_p < 1.0:
        # tokens at or below this weight hold at most half of 1 - top_p together, so the nucleus
        # lies among the rest
        cand = np.flatnonzero(w > (1.0 - sp.top_p) * s / (2 * w.size))
        order = cand[np.argsort(-w[cand], kind="stable")]
        c = np.cumsum(w[order], dtype=np.float64)
        n = min(int(np.searchsorted(c, sp.top_p * s)), c.size - 1) + 1
        keep = order[:n]
        x2, w2 = np.full_like(x, -np.inf), np.zeros_like(w)
        x2[keep], w2[keep] = x[keep], w[keep]
        x, w, s = x2, w2, float(c[n - 1])
    return _Dist(x, m, w, s)


def _settle(np, w, i):
    """i, or the nearest earlier index with weight when rounding carried a draw past the last one."""
    if i < w.size and w[i] > 0:
        return i
    return int(np.flatnonzero(w[: i + 1])[-1])


def _pick(np, w, u):
    """An inverse-CDF draw from nonnegative weights w, with u uniform on [0, 1). Blocks are summed
    first, so only the chosen block needs a running sum."""
    if w.size % _BLOCK:
        c = np.cumsum(w, dtype=np.float64)
        return _settle(np, w, int(np.searchsorted(c, u * c[-1], side="right")))
    bs = w.reshape(-1, _BLOCK).sum(axis=1, dtype=np.float64)
    c = np.cumsum(bs)
    t = u * c[-1]
    i = _settle(np, bs, int(np.searchsorted(c, t, side="right")))
    blk = w[i * _BLOCK : (i + 1) * _BLOCK]
    cw = np.cumsum(blk, dtype=np.float64)
    t = (t - (c[i - 1] if i else 0.0)) / bs[i] * cw[-1]  # into the block's own running sum
    return i * _BLOCK + _settle(np, blk, int(np.searchsorted(cw, t, side="right")))


def fast_sampling():
    import numpy as np
    from deepinfer_mac import dspark as D
    from deepinfer_mac import engine as E

    sample_lp, accept = E.sample_lp, D.accept

    def fast_sample_lp(logits, sp, rng, mask=None):
        if sp.temperature <= 0 or sp.top_k:
            return sample_lp(logits, sp, rng, mask)
        d = _dist(np, logits, sp, mask)
        tok = _pick(np, d.w, rng.random())
        top = []
        if sp.top_logprobs:
            ids = np.argpartition(-d.x, sp.top_logprobs)[: sp.top_logprobs]
            ids = ids[np.argsort(-d.x[ids])]
            top = [(int(i), d.logprob(i)) for i in ids]
        return tok, d.logprob(tok), top

    def fast_accept(vlog, dlog, drafts, sp, rng):
        if sp.temperature <= 0 or sp.top_k:
            return accept(vlog, dlog, drafts, sp, rng)
        for j, d in enumerate(drafts):
            p, q = _dist(np, vlog[j], sp), _dist(np, dlog[j], sp)
            if rng.random() * q.prob(d) > p.prob(d):  # reject with prob 1 - p/q
                r = np.maximum(p.w / p.s - q.w / q.s, 0)
                return j, _pick(np, r if r.any() else p.w, rng.random())
        return len(drafts), _pick(np, _dist(np, vlog[len(drafts)], sp).w, rng.random())

    # sample() and the decode loops look these up by module attribute at call time
    E.sample_lp = fast_sample_lp
    D.accept = fast_accept


def install_from_env(M):
    on = {}
    if os.environ.get("DEEPINFER_FAST_SAMPLING"):
        fast_sampling()
        on["fast_sampling"] = True
    n = os.environ.get("DEEPINFER_SMALL_BATCH")
    if n:
        guess = bool(os.environ.get("DEEPINFER_SPEC_BATCH"))
        small_batch(M, int(n), guess)
        on["small_batch"] = int(n)
        on["spec_batch"] = guess
    h = os.environ.get("DEEPINFER_SPEC_HORIZON")
    if h:
        spec_horizon(M, int(h))
        on["spec_horizon"] = int(h)
    if os.environ.get("DEEPINFER_ASYNC_EXPERTS"):
        async_experts(M)
        on["async_experts"] = True
    if os.environ.get("DEEPINFER_NO_INDEX_EVAL"):
        no_index_eval(M)
        on["no_index_eval"] = True
    return on
