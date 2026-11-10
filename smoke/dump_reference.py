#!/usr/bin/env python3
"""Saves the reference runtime's activations, for dsnative to check against. See ../native/TODO.md.

Prefills the first --prefill tokens of a fixed prompt in one forward, saves the sequence state,
then feeds the rest one token at a time, as decoding does. (The runtime can't decode from an
empty state: at position 0 the compressing layers have no rows to gather.) The saved state lets a
port start decoding from the same point:

  state.ring_kv, state.ring_pos  each layer's window [window, head_dim] and the position per slot
  state.comp_kv, state.index_k   each compressing source layer's pooled rows and indexer keys
  state.tail_kv, state.tail_score  its unfinished group, when there is one
  meta.json                      tokens fed, Engram ids history (compressed_ids), position

For every step it records the top token, the logits' log-sum-exp and the seconds since decoding
began, and the expert store's running counts (misses, guesses used, bytes read, read wait), so
`--steps ""` gives a timing-only run. --body-tokens sets the prompt's length. At the chosen --steps it
also records, per layer:

  block.x_in, block.pre_mix_in   the layer's input streams [1, 4, dim] and the previous ffn_pre
  hc_attn.pre/post/comb          the attention-side hc mix
  attn.in, attn.out              attention's input (after hc_pre and the norm) and output
  attn.topk                      compressed positions the layer attends to, on compressing layers
  hc_post.attn                   the streams after attention
  hc_ffn.pre/post/comb           the ffn-side hc mix
  moe.in, moe.weights, moe.ids   the ffn's input, and the routing (weights include route_scale)
  moe.shared                     the shared expert's output, before the routed experts are added
  moe.out                        shared plus routed
  hc_post.ffn                    the streams after the ffn: the block's output
  block.ffn_pre_out              the pre mix the next layer's attention uses
  engram.in, engram.out          on Engram layers, around the Engram add

plus the full logits. Arrays are saved as .npy, in float32 (exact for bf16) or int32, with an
index of what each holds and its original dtype.

Runs the runtime without speed patches, so the values follow MLX's plain ops. Run through
run-smoke.sh; the output folder must be under /tmp.

--perturb SEED measures this test's noise floor: every hc mix weight (pre, post, comb) is moved
by a random -1, 0 or +1 units in the last place of its f32 value, a difference far below what
any port's summation order makes. Comparing such a run with an unperturbed one shows how far the
reference drifts from itself.

--draft-state seeds DSpark's draft windows with every position's hidden state (saved in the state
as M{j}.state.ring_kv/pos), for a generation benchmark. --draft-steps S,... does too (saved in
the state as M{j}.state.ring_kv/pos), and after each listed step runs a greedy draft of the next
5 positions from the next token, saving into draft{S}/: the draft windows before it, the hidden
state and main_x, each stage's output streams and pre mix, h (after hc_pre, before the norm), the
head's logits, the logits with the Markov bias, the confidences and the draft tokens.

--trajectory FILE takes the tokens from a real agent session instead, turn by turn as
trace_routes.py builds them, and records the turns in meta.json. --prefill 0 then prefills the
first turn. With --no-decode it saves the state and stops, for a benchmark whose later tokens only
dsnative decodes.

    dump_reference.py --code DIR --model DIR --corpus FILE --out /tmp/dsn-ref [--tokens 160] [--perturb SEED]
    dump_reference.py --code DIR --model DIR --trajectory FILE --out /tmp/dsn-sess --prefill 0 --no-decode
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

DEFAULT_STEPS = "8,9,10,11,64,127,128,129,159"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--corpus", type=Path)
    src.add_argument("--trajectory", type=Path, help="a Harbor trajectory, as trace_routes.py reads")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tokens", type=int, default=160, help="tokens to use; 0 for a trajectory's whole session")
    ap.add_argument("--prefill", type=int, default=8, help="0 with --trajectory: the first turn")
    ap.add_argument("--no-decode", action="store_true", help="save the state after the prefill and stop")
    ap.add_argument("--draft-steps", default="", help="steps after which to dump a greedy DSpark draft of the next positions")
    ap.add_argument("--draft-state", action="store_true", help="seed and save the draft windows, without dumping drafts")
    ap.add_argument("--body-tokens", type=int, default=400, help="corpus tokens in the prompt, before the question")
    ap.add_argument("--steps", default=DEFAULT_STEPS, help="steps that get full per-layer dumps")
    ap.add_argument("--cache-gb", type=float, default=32.0)
    ap.add_argument("--perturb", type=int, default=0, help="seed for one-ULP noise on the hc mixes; 0 for none")
    a = ap.parse_args()
    sys.path[:0] = [str(a.code), str(a.model)]

    import mlx.core as mx
    import numpy as np
    from deepinfer_mac.engine import LLM
    from deepinfer_mac.model import model as M
    from encoding import encode_messages

    steps = sorted({int(s) for s in a.steps.split(",") if s.strip()})
    a.out.mkdir(parents=True, exist_ok=True)
    index = open(a.out / "index.jsonl", "w")
    ctx = {"step": -1, "dump": False}

    def save(layer, point, arr):
        if not ctx["dump"]:
            return
        dtype = str(arr.dtype).replace("mlx.core.", "")
        if isinstance(arr, np.ndarray):
            data = arr.astype(np.int32) if arr.dtype.kind in "iu" else arr.astype(np.float32)
        elif arr.dtype in (mx.int32, mx.uint32, mx.int64):
            data = np.array(arr.astype(mx.int32))
        else:
            data = np.array(arr.astype(mx.float32))
        folder = "state" if ctx["step"] < 0 else f"step{ctx['step']:03d}"
        name = f"{folder}/{'L%02d' % layer if layer >= 0 else 'model'}.{point}.npy"
        (a.out / name).parent.mkdir(exist_ok=True)
        np.save(a.out / name, data)
        index.write(json.dumps({"step": ctx["step"], "layer": layer, "point": point, "file": name, "dtype": dtype,
                                "shape": list(data.shape)}) + "\n")

    # ---- hooks: each wraps a runtime method and records around it

    block_call, hc_mixes, attn_call = M.Block.__call__, M.Block.hc_mixes, M.Attention.__call__
    moe_call, moe_prune, moe_slab, engram_call = M.MoE.__call__, M.MoE._prune, M.MoE._slab_moe, M.Engram.__call__
    hc_post = M.Block.__dict__["hc_post"].__func__
    current = {"layer": -1, "hc_post": 0}

    def block_hook(self, x, positions, pre_mix, st, ring, sh, *args, **kw):
        current["layer"], current["hc_post"] = self.layer_id, 0
        save(self.layer_id, "block.x_in", x)
        save(self.layer_id, "block.pre_mix_in", pre_mix)
        out, ffn_pre = block_call(self, x, positions, pre_mix, st, ring, sh, *args, **kw)
        save(self.layer_id, "block.ffn_pre_out", ffn_pre)
        return out, ffn_pre

    noise = np.random.default_rng(a.perturb) if a.perturb else None

    def ulp_noise(v):
        # each value moved by -1, 0 or +1 in the last place of its f32 bits
        bits = np.array(v.astype(mx.float32)).view(np.int32)
        bits = bits + noise.integers(-1, 2, size=bits.shape, dtype=np.int32)
        return mx.array(bits.view(np.float32))

    def hc_mixes_hook(self, x, kind):
        pre, post, comb = hc_mixes(self, x, kind)
        if noise is not None and ctx["step"] >= 0:  # decode steps only: the saved state stays the same
            pre, post, comb = ulp_noise(pre), ulp_noise(post), ulp_noise(comb)
        for n, v in (("pre", pre), ("post", post), ("comb", comb)):
            save(self.layer_id, f"hc_{kind}.{n}", v)
        return pre, post, comb

    def hc_post_hook(x, residual, post, comb):
        y = hc_post(x, residual, post, comb)
        save(current["layer"], "hc_post.attn" if current["hc_post"] == 0 else "hc_post.ffn", y)
        current["hc_post"] += 1
        return y

    def attn_hook(self, x, positions, st, ring, sh, *args, **kw):
        save(self.layer_id, "attn.in", x)
        y = attn_call(self, x, positions, st, ring, sh, *args, **kw)
        save(self.layer_id, "attn.out", y)
        if self.ratio and sh.topk is not None:
            save(self.layer_id, "attn.topk", sh.topk)
        return y

    def moe_hook(self, x, *args, **kw):
        layer = int(self.key[1:])
        save(layer, "moe.in", x)
        y = moe_call(self, x, *args, **kw)
        save(layer, "moe.out", y)
        return y

    def prune_hook(self, x, w, idx_np):
        w2, idx2 = moe_prune(self, x, w, idx_np)
        layer = int(self.key[1:])
        save(layer, "moe.weights", w2)
        save(layer, "moe.ids", np.asarray(idx2))
        return w2, idx2

    def slab_hook(self, x, xq, w, idx_np, y):
        save(int(self.key[1:]), "moe.shared", y)
        return moe_slab(self, x, xq, w, idx_np, y)

    def engram_hook(self, h, hash_ids, token_mask):
        save(self.layer_id, "engram.in", h)
        y = engram_call(self, h, hash_ids, token_mask)
        save(self.layer_id, "engram.out", y)
        return y

    M.Block.__call__, M.Block.hc_mixes, M.Block.hc_post = block_hook, hc_mixes_hook, staticmethod(hc_post_hook)
    M.Attention.__call__, M.MoE.__call__, M.MoE._prune, M.MoE._slab_moe = attn_hook, moe_hook, prune_hook, slab_hook
    M.Engram.__call__ = engram_hook

    llm = LLM(a.model, expert_cache_gb=a.cache_gb)
    m = llm.model
    turn_list = []  # [kind, tokens] per turn, for a trajectory
    if a.trajectory:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from trace_routes import turns

        tokens = []
        for kind, text in turns(a.trajectory):
            ids = llm.tokenizer.encode(text, add_special_tokens=False).ids
            if ids:
                turn_list.append([kind, len(ids)])
                tokens += ids
        if a.tokens:
            tokens = tokens[: a.tokens]
        if a.prefill == 0:
            a.prefill = turn_list[0][1]
    else:
        corpus = a.corpus.read_text().replace("｜", "|")
        ids = llm.tokenizer.encode(corpus, add_special_tokens=False).ids
        body = llm.tokenizer.decode(ids[: a.body_tokens], skip_special_tokens=False)
        text = encode_messages([{"role": "user", "content": body + "\n\nSummarize the text above."}], thinking_mode="chat")
        tokens = llm.tokenizer.encode(text, add_special_tokens=False).ids[: a.tokens]

    # DSpark's draft layers, when drafts are dumped: their windows are seeded with every position's
    # hidden state, as the runtime's prefill and accepted tokens do
    draft_steps = sorted({int(s) for s in a.draft_steps.split(",") if s.strip()})
    ds = None
    if draft_steps or a.draft_state:
        from deepinfer_mac.dspark import DSpark, DSparkBlock
        from deepinfer_mac.engine import SamplingParams
        from deepinfer_mac.model.model import Block, rms_norm

        ds = DSpark(m.a, llm.weights, m)
        greedy, draft_rng = SamplingParams(temperature=0.0), np.random.default_rng(0)
        stage_out = []
        step_call = DSparkBlock.step

        def step_hook(self, x, p, pre_mix, main_x, ring):
            y, pm = step_call(self, x, p, pre_mix, main_x, ring)
            stage_out.append((y, pm))
            return y, pm

        DSparkBlock.step = step_hook

    def save_to(folder, name, arr):
        # an array outside the per-layer scheme, into folder/name.npy
        dtype = str(arr.dtype).replace("mlx.core.", "")
        if isinstance(arr, np.ndarray):
            data = arr.astype(np.int32) if arr.dtype.kind in "iu" else arr.astype(np.float32)
        elif arr.dtype in (mx.int32, mx.uint32, mx.int64):
            data = np.array(arr.astype(mx.int32))
        else:
            data = np.array(arr.astype(mx.float32))
        (a.out / folder).mkdir(exist_ok=True)
        np.save(a.out / folder / f"{name}.npy", data)
        index.write(json.dumps({"step": ctx["step"], "layer": -1, "point": name, "file": f"{folder}/{name}.npy", "dtype": dtype,
                                "shape": list(data.shape)}) + "\n")

    st = m.new_state()
    if ds:
        lg0, hid0 = m.forward(st, tokens[: a.prefill], want_hidden=True)
        mx.eval(lg0, hid0)
        ds.seed(st, hid0, list(range(a.prefill)))
    else:
        mx.eval(m.forward(st, tokens[: a.prefill]))
    ctx["step"], ctx["dump"] = -1, True
    for i, ring in enumerate(st.rings):
        save(i, "state.ring_kv", ring.kv)
        save(i, "state.ring_pos", np.asarray(ring.pos))
    for j, ring in enumerate(st.mtp_rings):
        save_to("state", f"M{j}.state.ring_kv", ring.kv)
        save_to("state", f"M{j}.state.ring_pos", np.asarray(ring.pos))
    for i, c in st.comp.items():
        save(i, "state.comp_kv", c.kv.view())
        if c.index_k is not None:
            save(i, "state.index_k", c.index_k.view())
        if c.tail_kv is not None:
            save(i, "state.tail_kv", c.tail_kv)
            save(i, "state.tail_score", c.tail_score)
    state_meta = {"pos": st.pos, "tokens": list(st.tokens), "compressed_ids": list(st.compressed_ids)}

    per_step = []
    t0 = time.perf_counter()
    for i in range(a.prefill, a.prefill if a.no_decode else len(tokens)):
        t = tokens[i]
        ctx["step"], ctx["dump"] = i, i in steps
        if ds:
            lgs, hid = m.forward(st, [t], want_hidden=True)
            lg = lgs[-1].astype(mx.float32)
            ds.seed(st, hid, [i])
        else:
            lg = m.forward(st, [t])[-1].astype(mx.float32)
        lse = mx.logsumexp(lg)
        top = mx.argmax(lg)
        mx.eval(lg, lse, top)
        if ctx["dump"]:
            save(-1, "logits", lg)
        if ds and i in draft_steps and i + 1 < len(tokens):
            # a greedy draft of positions i+1..i+5 from the next token and this position's hidden
            # state, with the draft windows as they stand; saved per stage, without the per-layer hooks
            folder, was = f"draft{i:03d}", ctx["dump"]
            ctx["dump"] = False
            for j, ring in enumerate(st.mtp_rings):
                save_to(folder, f"M{j}.ring_kv", ring.kv)
                save_to(folder, f"M{j}.ring_pos", np.asarray(ring.pos))
            save_to(folder, "hidden", hid[-1])
            save_to(folder, "main_x", ds._main_x(hid[-1][None]))
            stage_out.clear()
            ids_d, lg_d, conf_d = ds.draft(st, tokens[i + 1], hid[-1], i, greedy, draft_rng)
            for j, (y, pm) in enumerate(stage_out):
                save_to(folder, f"M{j}.x_out", y)
                save_to(folder, f"M{j}.pre_mix_out", pm)
            y, pm = stage_out[-1]
            h = Block.hc_pre(y, pm)
            save_to(folder, "h", h)
            save_to(folder, "logits_head", m.head(rms_norm(h, ds.norm, m.a.norm_eps)).astype(mx.float32))
            save_to(folder, "logits", np.asarray(lg_d))
            save_to(folder, "confidence", np.asarray(conf_d))
            save_to(folder, "ids", np.asarray(ids_d, dtype=np.int32))
            save_to(folder, "token", np.asarray([tokens[i + 1]], dtype=np.int32))
            ctx["dump"] = was
        io = llm.weights.experts.stats
        per_step.append({"step": i, "token": int(t), "top": int(top), "logsumexp": float(lse), "t": round(time.perf_counter() - t0, 4),
                         "top_logprob": float(lg[top] - lse), "misses": io["misses"], "prefetch_hits": io["prefetch_hits"],
                         "read_bytes": io["bytes"], "spec_bytes": io["spec_bytes"], "read_wait": round(io["wait_s"], 4)})
    index.close()
    elapsed = time.perf_counter() - t0

    digest = hashlib.sha256()
    for p in sorted(a.out.rglob("*.npy")):
        digest.update(p.read_bytes())
    meta = {"tokens": tokens, "prefill": a.prefill, "perturb": a.perturb, "state": state_meta, "dump_steps": steps, "model": str(a.model), "mlx": mx.__version__, "seconds": round(elapsed, 1),
            "arrays": sum(1 for _ in a.out.rglob("*.npy")), "npy_sha256": digest.hexdigest(),
            "expert_slots": {k: s.slots for k, s in llm.weights.experts.slabs.items()}, "turns": turn_list}
    (a.out / "meta.json").write_text(json.dumps(meta, indent=1))
    (a.out / "steps.jsonl").write_text("".join(json.dumps(s) + "\n" for s in per_step))
    print(json.dumps({k: v for k, v in meta.items() if k not in ("tokens", "state", "expert_slots")}))
    print("top tokens:", llm.tokenizer.decode([s["top"] for s in per_step[-20:]], skip_special_tokens=False)[:200])


if __name__ == "__main__":
    main()
