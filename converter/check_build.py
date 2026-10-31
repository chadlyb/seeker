"""Whole-build checks that need no source shards."""
import json, os, statistics as st, sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path.home() / "dsconvert"))
import numpy as np, mlx.core as mx, dsconvert as D
root = Path(sys.argv[1])
lay = json.loads((root / "layout.json").read_text())
cfg = json.loads((root / "inference_config.json").read_text())
man = [json.loads(l) for l in open(root / "manifest.jsonl")]
ids = [e["task"] for e in man]
print("manifest", len(ids), "unique", len(set(ids)))
bad = 0; total = 0
for k, v in lay["experts"].items():
    n = cfg["dspark_n_routed_experts" if k[0] == "M" else "n_routed_experts"]
    p = root / "experts" / f"{k}.bin"; sz = p.stat().st_size; total += sz
    regs = sorted((e["offset"], e["size"]) for e in man if e["path"] == f"experts/{k}.bin")
    pos = 0
    for o, s in regs:
        if o != pos: bad += 1; print("gap", k, o, pos)
        pos = o + s
    if sz != n * v["stride"] or pos != sz: bad += 1; print("size", k, sz, n * v["stride"], pos)
print("experts total GiB", round(total / 2**30, 1), "problems", bad)
for l, rows in zip(lay["engram"]["layers"], lay["engram"]["rows"]):
    p = root / "engram" / f"L{l:02d}.bin"; regs = sorted((e["offset"], e["size"]) for e in man if e["path"] == f"engram/L{l:02d}.bin")
    pos = 0; ok = True
    for o, s in regs:
        ok &= o == pos; pos = o + s
    print("engram", l, "GiB", round(p.stat().st_size / 2**30, 1), "contiguous", ok, "complete", pos == rows * 160 == p.stat().st_size)
print("dense files", len(list((root / "dense").glob("*.safetensors"))), "tmp left", len(list(root.rglob("*.tmp.*"))))
nf = 0; narr = 0
for p in sorted((root / "dense").glob("*.safetensors")) + [root / "vision.safetensors"]:
    for k, a in mx.load(str(p)).items():
        narr += 1
        if mx.issubdtype(a.dtype, mx.floating):
            if a.dtype == mx.bfloat16: a = a.astype(mx.float32)
            if not mx.all(mx.isfinite(a)).item(): nf += 1; print("nonfinite", p.name, k)
print("dense+vision arrays", narr, "with non-finite", nf, "embed.bf16 bytes ok", (root / "embed.bf16").stat().st_size == 129280 * 5120 * 2)
q = [json.loads(l) for l in open(root / "quality.jsonl")]
seen = {}
for r in q: seen[(r["task"], r["item"])] = r
groups = defaultdict(list); eg = defaultdict(list); nan = 0
for (t, _), r in seen.items():
    if t.startswith("EG"):
        eg[t.split("-")[1]].append(r["cos"]); nan += r.get("nan_codes", 0)
    else:
        kind, l, _ = t.split("-")
        key = f"M{l}" if kind == "XM" else f"L{int(l):02d}"
        v = lay["experts"][key]; b = (v["bits_w1"], v["bits_w3"], v["bits_w2"])
        for w in ("w1", "w3", "w2"):
            groups[("mtp" if kind == "XM" else "backbone", b, w, )].append(r[w]["cos"])
print("expert samples", len(seen) - sum(map(len, eg.values())))
for k in sorted(groups, key=str):
    c = groups[k]; print(k, "n", len(c), "cos mean %.4f min %.4f" % (st.mean(c), min(c)), "nan" if any(x != x for x in c) else "")
for k, c in eg.items(): print("engram", k, "chunks", len(c), "cos mean %.4f min %.4f" % (st.mean(c), min(c)))
print("engram nan codes in sampled batches", nan)
rng = np.random.default_rng(0); fails = 0; checked = 0
for k, v in lay["experts"].items():
    L = D.ExpertLayout(v["bits_w1"], v["bits_w3"], v["bits_w2"]); n = (root / "experts" / f"{k}.bin").stat().st_size // L.stride
    for e in rng.integers(0, n, 4):
        rec = np.fromfile(root / "experts" / f"{k}.bin", np.uint8, L.stride, offset=int(e) * L.stride); checked += 1
        for name, sh, dt, off, nb in L.parts():
            if dt == "bfloat16":
                a = mx.array(np.frombuffer(rec, np.uint16, nb // 2, off).copy()).view(mx.bfloat16).astype(mx.float32)
                if not mx.all(mx.isfinite(a)).item(): fails += 1
        if not rec.any(): fails += 1
print("random expert records", checked, "bad", fails)
