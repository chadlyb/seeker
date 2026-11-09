#!/usr/bin/env python3
"""Compares one layer's attention internals between dsnative and the reference runtime, at the
first step after a dump's saved state. See ../TODO.md.

dsn_layer_test --attn with DSN_DEBUG_LAYER=n saves our internals to /tmp/dsn-attn-debug/. This
rebuilds the same layer's Attention from the runtime's code, with the dump's window and the source
layer's compressed rows and chosen positions, and computes:
  - the full call, which must reproduce the dump's attn.out, as a check of this setup;
  - q, the new kv row, the core's output (through the compiled _core's own steps, and step by
    step), the output after inverse RoPE and fp8 fake-quant, wo_a's output, and the final output.
Then it reports, for each, how many values differ from ours and where the first ones are.

    ~/vllm-metal/venv/bin/python -I debug_attention.py --runtime ~/deepinfer-smoke --model ~/models/dsv41-mac \
        --dump ~/dsnative-ref/decode160 --layer 3 --source 2
"""

import argparse
import json
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runtime", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--dump", type=Path, required=True)
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--source", type=int, required=True, help="the compressing source layer this layer reads")
    ap.add_argument("--ours", type=Path, default=Path("/tmp/dsn-attn-debug"))
    a = ap.parse_args()
    sys.path.insert(0, str(a.runtime))

    import mlx.core as mx
    import numpy as np
    from deepinfer_mac.model import model as M
    from deepinfer_mac.model.ops import act_quant, rope_tail

    meta = json.loads((a.dump / "meta.json").read_text())
    P = meta["prefill"]
    args = M.Args.from_dict(json.loads((a.model / "inference_config.json").read_text()))
    d = mx.load(str(a.model / "dense" / f"L{a.layer:02d}.safetensors"))
    att = M.Attention(args, a.layer, d)

    def dump(rel, dtype=mx.bfloat16):
        x = mx.array(np.load(a.dump / rel))
        return x.astype(dtype)

    ring = M.Ring(args.window_size, args.head_dim)
    ring.kv = dump(f"state/L{a.layer:02d}.state.ring_kv.npy")
    ring.pos = np.load(a.dump / f"state/L{a.layer:02d}.state.ring_pos.npy").astype(np.int64)
    c = M.CompressorState(args.compress_ratios[a.source], M.Growable(args.head_dim), M.Growable(args.index_head_dim))
    c.kv.append(dump(f"state/L{a.source:02d}.state.comp_kv.npy"))
    c.index_k.append(dump(f"state/L{a.source:02d}.state.index_k.npy"))
    sh = M.Shared()
    sh.comp = c
    sh.topk = mx.array(np.load(a.dump / f"step{P:03d}/L{a.source:02d}.attn.topk.npy").astype(np.int32))
    st = M.SeqState(rings=[], comp={})
    x = dump(f"step{P:03d}/L{a.layer:02d}.attn.in.npy")
    positions = mx.arange(P, P + 1)

    # the full call, as the reference runs it
    ring_copy = ring.copy()
    full = att(x, positions, st, ring_copy, sh, P)
    ref_out = dump(f"step{P:03d}/L{a.layer:02d}.attn.out.npy")
    mx.eval(full)
    print("setup check, full call against the dump's attn.out:",
          "identical" if bool(mx.array_equal(full, ref_out)) else "DIFFERENT")

    # the same, step by step
    cos, sin = att.rope.cos_sin(positions)
    proj, core = att._compiled()
    qr, q, kv = proj(x, cos, sin)
    win = args.window_size
    pos_np = np.arange(P, P + 1)
    wpos = pos_np[:, None] - win + 1 + np.arange(win)[None, :]
    slot = wpos % win
    in_ring = (wpos >= 0) & (wpos < P) & (ring.pos[slot] == wpos)
    widx = mx.array(np.where(wpos >= P, win + wpos - P, np.where(in_ring, slot, -1)).astype(np.int32))
    wsrc = mx.concatenate([ring.kv, kv])
    ci = sh.topk
    g = mx.concatenate([wsrc[mx.maximum(widx, 0)], c.kv.buf[mx.maximum(ci, 0)]], axis=1)
    valid = mx.concatenate([widx >= 0, ci >= 0], axis=1)

    # _core's steps, uncompiled
    s = (q.astype(mx.float32) @ g.astype(mx.float32).swapaxes(-1, -2)) * att.scale
    s = mx.where(valid[:, None, :], s, -mx.inf)
    m = mx.maximum(s.max(-1, keepdims=True), -1e30)
    p = mx.exp(s - m)
    denom = p.sum(-1, keepdims=True) + mx.exp(att.sink[None, :, None] - m)
    o_core = ((p.astype(mx.bfloat16).astype(mx.float32) @ g.astype(mx.float32)) / denom).astype(q.dtype)
    o_rot = rope_tail(o_core, (cos, sin), args.rope_head_dim, inverse=True)
    oq = act_quant(o_rot.reshape(o_rot.shape[0], args.o_groups, -1))
    oa = att.wo_a(oq)
    out_steps = att.wo_b(oa)
    out_compiled = core(q, g, valid, cos, sin)
    mx.eval(q, kv, o_core, oq, oa, out_steps, out_compiled)
    print("compiled _core against its steps run one by one:",
          "identical" if bool(mx.array_equal(out_compiled, out_steps)) else "DIFFERENT",
          "| compiled against the full call:", "identical" if bool(mx.array_equal(out_compiled, full)) else "DIFFERENT")

    def ours(name, shape):
        raw = np.fromfile(a.ours / f"L{a.layer:02d}.{name}.bin", dtype=np.uint16)
        return raw.reshape(shape)

    def bits(arr):
        return np.array(arr.astype(mx.bfloat16).view(mx.uint16)).reshape(-1)

    H, HD = args.n_heads, args.head_dim
    for name, ref, shape in (
        ("qr", qr, (-1,)),
        ("q", q, (H * HD,)),
        ("kv", kv, (HD,)),
        ("core", o_core, (H * HD,)),
        ("oq", oq, (H * HD,)),
        ("oa", oa, (-1,)),
        ("out", out_steps, (-1,)),
    ):
        r = bits(ref)
        o = ours(name, shape).reshape(-1)[: r.size]
        diff = np.flatnonzero(r != o)
        rf = np.array(ref.astype(mx.float32)).reshape(-1)
        of = np.frombuffer((o.astype(np.uint32) << 16).tobytes(), dtype=np.float32)
        where = ", ".join(f"[{i}] ref {rf[i]:.6g} ours {of[i]:.6g}" for i in diff[:4])
        print(f"{name:5s} differ {len(diff):6d} of {r.size:6d}  {where}")
        if name == "core" and len(diff):
            # for the first differing value of the core, the f32 value before bf16 rounding
            i = int(diff[0])
            h, dd = divmod(i, HD)
            pre = ((p.astype(mx.bfloat16).astype(mx.float32) @ g.astype(mx.float32)) / denom)[0, h, dd]
            print(f"      head {h} dim {dd}: the reference's f32 value before rounding is {float(pre):.9g}")


if __name__ == "__main__":
    main()
