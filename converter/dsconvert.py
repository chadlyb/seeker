#!/usr/bin/env python3
"""Convert DeepSeek V4.1 Flash from local FP8 safetensors shards to an SSD streaming build.

Reads only local files and makes no network calls. See README.md for usage and
ARCHITECTURE.md for the on-disk format and where each piece comes from.

    dsconvert.py plan    --stage DIR --out DIR
    dsconvert.py next    --stage DIR --out DIR
    dsconvert.py convert --stage DIR --out DIR [--only REGEX] [--limit N]
    dsconvert.py prune   --stage DIR --out DIR
    dsconvert.py verify  --out DIR
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

NET_EVENTS = {
    "socket.connect", "socket.bind", "socket.getaddrinfo", "socket.gethostbyname",
    "socket.sendto", "socket.sendmsg", "urllib.Request",
}


def _block_network(event, args):
    if event in NET_EVENTS:
        raise PermissionError(f"dsconvert makes no network calls (blocked {event})")


sys.addaudithook(_block_network)

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402

ALIGN = 16384  # Apple Silicon page size; records start page-aligned for F_NOCACHE reads
GROUP = 64
DIM = 5120
INTER = 2304
EXPERT_CHUNK = 8  # experts per task
ENGRAM_CHUNK = 1 << 20  # rows per task
ENGRAM_BATCH = 1 << 17  # rows quantized at once, to bound GPU memory
ENGRAM_DIM = 256
ENGRAM_BITS = 4
ENGRAM_GROUP = 32
ENGRAM_ROW = ENGRAM_DIM * ENGRAM_BITS // 8 + 2 * (ENGRAM_DIM // ENGRAM_GROUP) * 2  # 160 bytes
EXPERT_RATIOS = (1.0, 0.9, 0.8, 0.7, 0.6)
ENGRAM_RATIOS = (1.0, 0.95, 0.9, 0.85)
HIGH_LAYERS = {8, 14} | set(range(20, 39))  # index sources and the decoder band
MIN_FREE = 20 << 30
FORMAT = "deepinfer-mac/1"  # the reference's layout, kept so its docs and tools still apply

NP_TYPES = {
    "BF16": np.uint16, "F32": np.float32, "F16": np.float16, "I8": np.uint8,
    "F8_E4M3": np.uint8, "F8_E8M0": np.uint8, "I32": np.int32, "I64": np.int64,
}
SHARD_RE = re.compile(r"^model-\d{5}-of-\d{5}\.safetensors$")


# ------------------------------------------------------------------------------ layout


@dataclass(frozen=True)
class ExpertLayout:
    """One routed expert: w1 | w3 | w2, each as (q, scales, biases), back to back."""

    bits_w1: int
    bits_w3: int
    bits_w2: int
    dim: int = DIM
    inter: int = INTER
    mode: str = "affine"

    def parts(self):
        """(name, shape, dtype, offset, nbytes) for each array inside a record."""
        out, off = [], 0
        for w, (o, i), bits in (
            ("w1", (self.inter, self.dim), self.bits_w1),
            ("w3", (self.inter, self.dim), self.bits_w3),
            ("w2", (self.dim, self.inter), self.bits_w2),
        ):
            if self.mode == "mxfp4":  # the source's own bytes: 8 e2m1 codes per word, one e8m0 per 32
                out.append((f"{w}.q", (o, i // 8), "uint32", off, o * i // 2))
                off += o * i // 2
                out.append((f"{w}.s", (o, i // 32), "uint8", off, o * i // 32))
                off += o * i // 32
                continue
            qb, sb = o * i * bits // 8, o * (i // GROUP) * 2
            out.append((f"{w}.q", (o, i * bits // 32), "uint32", off, qb))
            off += qb
            out.append((f"{w}.s", (o, i // GROUP), "bfloat16", off, sb))
            off += sb
            out.append((f"{w}.b", (o, i // GROUP), "bfloat16", off, sb))
            off += sb
        return out

    @property
    def nbytes(self):
        _, _, _, off, n = self.parts()[-1]
        return off + n

    @property
    def stride(self):
        return -(-self.nbytes // ALIGN) * ALIGN

    def to_json(self):
        fields = asdict(self)
        if self.mode == "affine":  # keeps earlier builds' layout.json valid
            del fields["mode"]
        return {**fields, "stride": self.stride, "nbytes": self.nbytes}


def expert_layout_for(layer, n_layers=40, is_mtp=False, layer_bits=None):
    """The paper's mixed 2/3/4-bit scheme by default. layer_bits overrides it: {layer: (w1, w3, w2)}."""
    if is_mtp:
        return ExpertLayout(2, 2, 3)
    if layer_bits and layer in layer_bits:
        return ExpertLayout(*layer_bits[layer])
    if layer == n_layers - 1:
        return ExpertLayout(4, 4, 4)
    if layer < 4 or layer in HIGH_LAYERS:
        return ExpertLayout(3, 3, 3)
    return ExpertLayout(2, 2, 3)


def parse_layer_bits(spec):
    """'4-7,9=3,3,3;0-3=fp4' -> {layer: ExpertLayout arguments}. A later group wins."""
    out = {}
    for group in filter(None, spec.split(";")):
        layers, bits = group.split("=")
        bits = (4, 4, 4, DIM, INTER, "mxfp4") if bits == "fp4" else tuple(int(b) for b in bits.split(","))
        for part in layers.split(","):
            a, _, b = part.partition("-")
            for layer in range(int(a), int(b or a) + 1):
                out[layer] = bits
    return out


# ------------------------------------------------------------------------------ codecs

FP4_TABLE = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)


def _e4m3_table():
    t = np.zeros(256, dtype=np.float32)
    for code in range(256):
        sign, exp, man = code >> 7, (code >> 3) & 0xF, code & 0x7
        if exp == 0xF and man == 0x7:
            v = 0.0  # NaN codes read as zero; convert_engram counts them
        elif exp == 0:
            v = man / 8 * 2.0**-6
        else:
            v = (1 + man / 8) * 2.0 ** (exp - 7)
        t[code] = -v if sign else v
    return t


E4M3_MX = mx.array(_e4m3_table())
FP4_MX = mx.array(FP4_TABLE)
with np.errstate(over="ignore"):  # code 255 becomes inf; check_scale rejects it
    E8M0_MX = mx.array(np.ldexp(np.float32(1.0), np.arange(256) - 127).astype(np.float32))


def check_scale(scale, name):
    """E8M0 code 255 is NaN in the format and would turn zero weights into NaN."""
    if np.any(scale == 255):
        raise ValueError(f"{name}: scale holds invalid e8m0 code 255")


def dequant_fp4(packed, scale):
    """[out, in/2] uint8 nibbles, low first, + [out, in/32] e8m0 -> [out, in] float32."""
    packed = mx.array(packed)
    lo = FP4_MX[(packed & 0x0F).astype(mx.uint32)]
    hi = FP4_MX[(packed >> 4).astype(mx.uint32)]
    out, half = packed.shape
    w = mx.stack([lo, hi], axis=-1).reshape(out, half * 2)
    s = E8M0_MX[mx.array(scale).astype(mx.uint32)]
    return (w.reshape(out, -1, 32) * s[..., None]).reshape(out, half * 2)


def dequant_fp8_rows(codes, scale):
    """[rows, d] e4m3 + [rows, d/32] e8m0 -> [rows, d] float32 (Engram tables)."""
    v = E4M3_MX[mx.array(codes).astype(mx.uint32)]
    rows, d = codes.shape
    s = E8M0_MX[mx.array(scale).astype(mx.uint32)]
    return (v.reshape(rows, -1, 32) * s[..., None]).reshape(rows, d)


def fp8_block_to_mxfp8(codes, scale, name="tensor"):
    """Lossless: [out, in] e4m3 + [out/32, in/32] e8m0 -> mxfp8 (uint32 words, per-row uint8 scales)."""
    out, inn = codes.shape
    srows, scols = scale.shape
    if inn % 32 or srows != -(-out // 32) or scols != inn // 32:
        raise ValueError(f"{name}: expected 32x32 scale blocks, got {codes.shape} with scale {scale.shape}")
    words = np.ascontiguousarray(codes).view(np.uint32).reshape(out, inn // 4)
    rows = np.repeat(scale, 32, axis=0)[:out]
    return words, np.ascontiguousarray(rows)


def quantize_mse(w, bits, group_size=GROUP, ratios=EXPERT_RATIOS):
    """MLX affine quantization with a per-group clipping search.

    Each candidate ratio shrinks a group about its midpoint before quantizing. Each group keeps
    the candidate with the lowest squared error. Groups are whole uint32 words in MLX's packing,
    so the winners stitch together without repacking.
    """
    out, inn = w.shape
    ng = inn // group_size
    wg = w.reshape(out, ng, group_size)
    lo, hi = wg.min(axis=-1, keepdims=True), wg.max(axis=-1, keepdims=True)
    mid, half = (lo + hi) / 2, (hi - lo) / 2
    best = None
    for r in ratios:
        wc = mx.clip(wg, mid - half * r, mid + half * r).reshape(out, inn).astype(mx.bfloat16)
        q, s, b = mx.quantize(wc, group_size=group_size, bits=bits)
        back = mx.dequantize(q, s, b, group_size=group_size, bits=bits).astype(mx.float32)
        err = mx.square(back.reshape(out, ng, group_size) - wg).sum(-1)
        if best is None:
            best = [q.reshape(out, ng, -1), s, b, err]
            continue
        better = err < best[3]
        best[0] = mx.where(better[..., None], q.reshape(out, ng, -1), best[0])
        best[1] = mx.where(better, s, best[1])
        best[2] = mx.where(better, b, best[2])
        best[3] = mx.minimum(err, best[3])
        mx.eval(best)
    return best[0].reshape(out, -1), best[1], best[2]


def error_stats(src, q, s, b, group_size, bits):
    """Compare a dequantized array with its float32 source."""
    back = mx.dequantize(q, s, b, group_size=group_size, bits=bits).astype(mx.float32)
    rmse = mx.sqrt(mx.mean(mx.square(back - src)))
    norm = mx.sqrt(mx.mean(mx.square(src)))
    cos = mx.sum(back * src) / (mx.sqrt(mx.sum(back * back)) * mx.sqrt(mx.sum(src * src)))
    mx.eval(rmse, norm, cos)
    return {"rmse": rmse.item(), "rel_rmse": (rmse / norm).item() if norm.item() else 0.0, "cos": cos.item()}


def to_mx(a, dtype):
    if dtype == "BF16":
        return mx.array(a).view(mx.bfloat16)
    return mx.array(a)


def raw_bytes(a):
    """Little-endian bytes of an MLX array; bf16 goes through its uint16 bits."""
    if a.dtype == mx.bfloat16:
        a = a.view(mx.uint16)
    return np.array(a).tobytes()


def convert_dense(arrays, metas, strip):
    """FP8 Linears -> mxfp8 (bit-exact); head -> affine 8-bit; the rest as shipped."""
    out = {}
    for name, a in arrays.items():
        m = metas[name]
        key = name[len(strip):]
        if name.endswith(".scale") and name[: -len(".scale")] + ".weight" in arrays:
            continue  # consumed with its weight
        if m["dtype"] == "F8_E4M3":
            if not name.endswith(".weight"):
                raise ValueError(f"{name}: FP8 tensor without a .weight name")
            base = key[: -len(".weight")]
            scale = arrays[name[: -len(".weight")] + ".scale"]
            check_scale(scale, name)
            q, s = fp8_block_to_mxfp8(a, scale, name)
            out[base + ".weight"], out[base + ".scales"] = mx.array(q), mx.array(s)
        elif key == "head.weight":
            q, s, b = mx.quantize(to_mx(a, m["dtype"]), group_size=GROUP, bits=8)
            out["head.weight"], out["head.scales"], out["head.biases"] = q, s, b
        else:
            out[key] = to_mx(a, m["dtype"])
    return out


def convert_expert_fp4(w, layout, want_stats=False):
    """The source's FP4 bytes, unchanged, as one mxfp4 record. Stats check MLX reads them exactly."""
    buf = bytearray(layout.stride)
    stats = {}
    for k in ("w1", "w3", "w2"):
        check_scale(w[k + ".scale"], k)
        codes, scale = np.ascontiguousarray(w[k + ".weight"]), np.ascontiguousarray(w[k + ".scale"])
        if want_stats:
            words = mx.array(codes.view(np.uint32).reshape(codes.shape[0], -1))
            back = mx.dequantize(words, mx.array(scale), None, group_size=32, bits=4, mode="mxfp4").astype(mx.float32)
            stats[k] = {"max_abs_diff": float(mx.max(mx.abs(back - dequant_fp4(codes, scale))))}
        for name, raw in ((k + ".q", codes.tobytes()), (k + ".s", scale.tobytes())):
            _, _, _, off, nbytes = next(p for p in layout.parts() if p[0] == name)
            if len(raw) != nbytes:
                raise ValueError(f"{name}: got {len(raw)} bytes, want {nbytes}")
            buf[off:off + nbytes] = raw
    return bytes(buf), stats


def convert_expert(w, layout, want_stats=False):
    """{w1.weight, w1.scale, ...} -> one record's bytes, plus error stats when asked."""
    if layout.mode == "mxfp4":
        return convert_expert_fp4(w, layout, want_stats)
    buf = bytearray(layout.stride)
    bits = {"w1": layout.bits_w1, "w3": layout.bits_w3, "w2": layout.bits_w2}
    parts, stats = {}, {}
    for k in ("w1", "w3", "w2"):
        check_scale(w[k + ".scale"], k)
        deq = dequant_fp4(w[k + ".weight"], w[k + ".scale"])
        q, s, b = quantize_mse(deq, bits[k])
        mx.eval(q, s, b)
        parts[k + ".q"], parts[k + ".s"], parts[k + ".b"] = q, s, b
        if want_stats:
            stats[k] = error_stats(deq, q, s, b, GROUP, bits[k])
    for name, shape, dtype, off, nbytes in layout.parts():
        a = parts[name]
        if tuple(a.shape) != shape or not str(a.dtype).endswith(dtype):
            raise ValueError(f"{name}: got {a.shape} {a.dtype}, want {shape} {dtype}")
        raw = raw_bytes(a)
        if len(raw) != nbytes:
            raise ValueError(f"{name}: got {len(raw)} bytes, want {nbytes}")
        buf[off:off + nbytes] = raw
    return bytes(buf), stats


def convert_engram_rows(codes, scale, want_stats=False):
    """[R, 256] e4m3 + [R, 8] e8m0 -> [R, 160] bytes: 4-bit q, then bf16 scales, then bf16 biases."""
    check_scale(scale, "engram")
    out, stats = [], {}
    for a in range(0, codes.shape[0], ENGRAM_BATCH):
        c, sc = codes[a:a + ENGRAM_BATCH], scale[a:a + ENGRAM_BATCH]
        deq = dequant_fp8_rows(c, sc)
        q, s, b = quantize_mse(deq, ENGRAM_BITS, group_size=ENGRAM_GROUP, ratios=ENGRAM_RATIOS)
        rows = mx.concatenate([q.view(mx.uint8), s.view(mx.uint8), b.view(mx.uint8)], axis=1)
        if rows.shape[1] != ENGRAM_ROW:
            raise ValueError(f"engram row is {rows.shape[1]} bytes, want {ENGRAM_ROW}")
        out.append(np.array(rows).tobytes())
        if want_stats and a == 0:
            stats = error_stats(deq, q, s, b, ENGRAM_GROUP, ENGRAM_BITS)
            stats["nan_codes"] = int(np.count_nonzero((np.asarray(codes) & 0x7F) == 0x7F))
        mx.clear_cache()
    return b"".join(out), stats


# ------------------------------------------------------------------------------ source


def parse_header(prefix, shard):
    """{tensor: meta} from the first bytes of a safetensors file, with absolute file offsets."""
    n = struct.unpack("<Q", prefix[:8])[0]
    if 8 + n > len(prefix):
        raise ValueError(f"{shard}: header needs {8 + n} bytes, have {len(prefix)}")
    h = json.loads(prefix[8:8 + n])
    h.pop("__metadata__", None)
    out = {}
    for name, v in h.items():
        a, b = v["data_offsets"]
        size = int(np.prod(v["shape"], dtype=np.int64)) * np.dtype(NP_TYPES[v["dtype"]]).itemsize
        if b - a != size:
            raise ValueError(f"{name}: {b - a} bytes for {v['dtype']} {v['shape']}")
        out[name] = {"dtype": v["dtype"], "shape": v["shape"], "shard": shard, "start": 8 + n + a, "end": 8 + n + b}
    return out


class Source:
    """The staged checkpoint: meta/ (small files), headers/ (shard prefixes), shards/ (weights)."""

    def __init__(self, stage):
        self.stage = Path(stage)
        self.shards_dir = self.stage / "shards"
        self.meta = self.stage / "meta"
        self.index = {}
        self.sizes = {}
        weight_map = json.loads((self.meta / "model.safetensors.index.json").read_text())["weight_map"]
        for shard in sorted(set(weight_map.values())):
            metas = parse_header((self.stage / "headers" / shard).read_bytes(), shard)
            self.index.update(metas)
            self.sizes[shard] = max(m["end"] for m in metas.values())
        if set(self.index) != set(weight_map):
            missing, extra = set(weight_map) - set(self.index), set(self.index) - set(weight_map)
            raise ValueError(f"headers and index differ: {len(missing)} missing, {len(extra)} extra")
        wrong = [k for k, m in self.index.items() if weight_map[k] != m["shard"]]
        if wrong:
            raise ValueError(f"{len(wrong)} tensors sit in another shard than the index says, e.g. {wrong[0]}")
        self.config = json.loads((self.meta / "inference" / "config.json").read_text())
        self._maps = {}

    def staged(self, shard):
        p = self.shards_dir / shard
        return p.exists() and p.stat().st_size == self.sizes[shard]

    def _map(self, shard):
        if shard not in self._maps:
            self._maps[shard] = np.memmap(self.shards_dir / shard, dtype=np.uint8, mode="r")
        return self._maps[shard]

    def array(self, m):
        raw = self._map(m["shard"])[m["start"]:m["end"]]
        return np.frombuffer(raw, dtype=NP_TYPES[m["dtype"]]).reshape(m["shape"])

    def rows(self, m, r0, r1):
        row = (m["end"] - m["start"]) // m["shape"][0]
        raw = self._map(m["shard"])[m["start"] + r0 * row:m["start"] + r1 * row]
        return np.frombuffer(raw, dtype=NP_TYPES[m["dtype"]]).reshape(r1 - r0, *m["shape"][1:])


# ------------------------------------------------------------------------------ tasks


def build_tasks(index, config):
    """[(task id, kind, payload, shards)], ordered so each shard's work finishes early."""
    by = defaultdict(dict)
    for name, m in index.items():
        if (mm := re.match(r"(layers|mtp)\.(\d+)\.ffn\.experts\.(\d+)\.", name)):
            kind = "XL" if mm[1] == "layers" else "XM"
            by[(kind, int(mm[2]), int(mm[3]) // EXPERT_CHUNK)][name] = m
        elif ".engram.embed." in name:
            continue
        elif (mm := re.match(r"(layers|mtp)\.(\d+)\.", name)):
            by[("L" if mm[1] == "layers" else "M", int(mm[2]))][name] = m
        elif name.startswith(("vision.", "aligner.", "image_")):
            by[("vision",)][name] = m
        elif name == "embed.weight":
            by[("embed",)][name] = m
        else:
            by[("globals",)][name] = m
    tasks = []
    for key, payload in by.items():
        shards = sorted({m["shard"] for m in payload.values()})
        tasks.append(("-".join(map(str, key)), key[0], payload, shards))
    for layer in config["engram_layer_ids"]:
        w, s = index[f"layers.{layer}.engram.embed.weight"], index[f"layers.{layer}.engram.embed.scale"]
        rows = w["shape"][0]
        shards = sorted({w["shard"], s["shard"]})
        for c in range(-(-rows // ENGRAM_CHUNK)):
            r0, r1 = c * ENGRAM_CHUNK, min(rows, (c + 1) * ENGRAM_CHUNK)
            tasks.append((f"EG-{layer}-{c}", "EG", {"w": w, "s": s, "layer": layer, "r0": r0, "r1": r1, "rows": rows}, shards))
    tasks.sort(key=lambda t: (t[3][-1], t[3], t[1], _natural(t[0])))
    return tasks


def _natural(s):
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", s)]


class Converter:
    def __init__(self, stage, out, layer_bits=None):
        self.src = Source(stage)
        self.out = Path(out)
        self.tasks = build_tasks(self.src.index, self.src.config)
        self.manifest = self.out / "manifest.jsonl"
        self.done = set()
        if self.manifest.exists():
            with open(self.manifest) as f:
                self.done = {json.loads(line)["task"] for line in f}
        cfg = self.src.config
        self.expert_layouts = {f"L{i:02d}": expert_layout_for(i, layer_bits=layer_bits) for i in range(cfg["n_layers"])}
        self.expert_layouts |= {f"M{i}": expert_layout_for(i, is_mtp=True) for i in range(cfg["n_mtp_layers"])}

    def layout(self):
        cfg = self.src.config
        return {
            "format": FORMAT,
            "group_size": GROUP,
            "dense": "mxfp8 (bit-exact from fp8 32x32 blocks); head affine 8-bit",
            "experts": {k: v.to_json() for k, v in self.expert_layouts.items()},
            "engram": {
                "bits": ENGRAM_BITS, "group": ENGRAM_GROUP, "dim": ENGRAM_DIM, "row_bytes": ENGRAM_ROW,
                "layers": cfg["engram_layer_ids"], "rows": cfg["engram_num_embeddings"],
            },
        }

    def write_meta(self):
        self.out.mkdir(parents=True, exist_ok=True)
        path = self.out / "layout.json"
        layout = self.layout()
        if path.exists():
            if json.loads(path.read_text()) != layout:
                raise SystemExit(f"{path} differs from this converter's scheme; refusing to mix formats")
        else:
            path.write_text(json.dumps(layout, indent=1))
        for rel in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "encoding/encoding.py"):
            shutil.copyfile(self.src.meta / rel, self.out / Path(rel).name)
        shutil.copyfile(self.src.meta / "inference" / "config.json", self.out / "inference_config.json")

    def _record(self, task, rel, offset, data, sha=None, secs=0.0):
        line = {"task": task, "path": rel, "offset": offset, "size": len(data) if data is not None else (self.out / rel).stat().st_size,
                "sha256": sha or hashlib.sha256(data).hexdigest(), "secs": round(secs, 2)}
        with open(self.manifest, "a") as f:
            f.write(json.dumps(line) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.done.add(task)

    def _quality(self, task, item, stats):
        with open(self.out / "quality.jsonl", "a") as f:
            f.write(json.dumps({"task": task, "item": item, **stats}) + "\n")

    def _write_region(self, rel, size, offset, data):
        path = self.out / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            if os.fstat(fd).st_size < size:
                os.ftruncate(fd, size)
            if os.pwrite(fd, data, offset) != len(data):
                raise OSError(f"short write to {path}")
            os.fsync(fd)
        finally:
            os.close(fd)

    def _write_safetensors(self, rel, arrays):
        path = self.out / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + ".tmp.safetensors")
        mx.save_safetensors(str(tmp), arrays, metadata={"format": "mlx"})
        sha = hashlib.sha256()
        with open(tmp, "rb") as f:
            while chunk := f.read(1 << 24):
                sha.update(chunk)
        os.replace(tmp, path)
        return sha.hexdigest()

    def run_task(self, tid, kind, payload):
        t0 = time.time()
        src = self.src
        if kind in ("globals", "L", "M"):
            data = {name: src.array(m) for name, m in payload.items()}
            strip = "" if kind == "globals" else re.match(r"(layers|mtp)\.\d+\.", next(iter(payload)))[0]
            n = tid.split("-")[-1]
            fname = "globals" if kind == "globals" else f"L{int(n):02d}" if kind == "L" else f"M{n}"
            rel = f"dense/{fname}.safetensors"
            sha = self._write_safetensors(rel, convert_dense(data, payload, strip))
            self._record(tid, rel, 0, None, sha, time.time() - t0)
        elif kind == "vision":
            arrays = {name: to_mx(src.array(m), m["dtype"]) for name, m in payload.items()}
            sha = self._write_safetensors("vision.safetensors", arrays)
            self._record(tid, "vision.safetensors", 0, None, sha, time.time() - t0)
        elif kind == "embed":
            raw = np.ascontiguousarray(src.array(payload["embed.weight"])).tobytes()
            self._write_region("embed.bf16", len(raw), 0, raw)
            self._record(tid, "embed.bf16", 0, raw, None, time.time() - t0)
        elif kind in ("XL", "XM"):
            _, layer, chunk = tid.split("-")
            layer, chunk = int(layer), int(chunk)
            is_mtp = kind == "XM"
            key = f"M{layer}" if is_mtp else f"L{layer:02d}"
            layout = self.expert_layouts[key]
            n_exp = src.config["dspark_n_routed_experts" if is_mtp else "n_routed_experts"]
            experts = defaultdict(dict)
            for name, m in payload.items():
                mm = re.search(r"experts\.(\d+)\.(w\d\.(?:weight|scale))$", name)
                experts[int(mm[1])][mm[2]] = src.array(m)
            first = chunk * EXPERT_CHUNK
            ids = sorted(experts)
            if ids != list(range(first, first + len(ids))):
                raise ValueError(f"{tid}: experts are not contiguous: {ids}")
            blob = bytearray()
            for e in ids:
                rec, stats = convert_expert(experts[e], layout, want_stats=e == first)
                blob += rec
                if stats:
                    self._quality(tid, f"expert-{e}", stats)
                mx.clear_cache()
            rel = f"experts/{key}.bin"
            self._write_region(rel, n_exp * layout.stride, first * layout.stride, blob)
            self._record(tid, rel, first * layout.stride, blob, None, time.time() - t0)
        elif kind == "EG":
            layer, r0, r1 = payload["layer"], payload["r0"], payload["r1"]
            codes, scale = src.rows(payload["w"], r0, r1), src.rows(payload["s"], r0, r1)
            blob, stats = convert_engram_rows(codes, scale, want_stats=True)
            self._quality(tid, f"rows-{r0}", stats)
            rel = f"engram/L{layer:02d}.bin"
            self._write_region(rel, payload["rows"] * ENGRAM_ROW, r0 * ENGRAM_ROW, blob)
            self._record(tid, rel, r0 * ENGRAM_ROW, blob, None, time.time() - t0)
        else:
            raise ValueError(f"unknown task kind {kind}")
        mx.clear_cache()

    def pending(self, only=None):
        return [t for t in self.tasks if t[0] not in self.done and (only is None or re.fullmatch(only, t[0]))]

    def convert(self, only=None, limit=None):
        self.write_meta()
        todo = [t for t in self.pending(only) if all(self.src.staged(s) for s in t[3])]
        if limit:
            todo = todo[:limit]
        print(f"[convert] {len(self.done)} done, {len(todo)} ready", flush=True)
        for i, (tid, kind, payload, _) in enumerate(todo):
            free = shutil.disk_usage(self.out).free
            if free < MIN_FREE:
                raise SystemExit(f"stopping: {free >> 30} GiB free on disk")
            t0 = time.time()
            self.run_task(tid, kind, payload)
            print(f"[convert] {i + 1}/{len(todo)} {tid} {time.time() - t0:.1f}s, disk free {free >> 30} GiB", flush=True)

    def next_shards(self, only=None):
        """Shards to stage for the first pending task, or None when nothing is pending."""
        todo = self.pending(only)
        if not todo:
            return None
        return [s for s in todo[0][3] if not self.src.staged(s)]

    def prune(self, only=None):
        """Delete staged shards that no pending task needs. Touches only stage/shards/model-*."""
        needed = {s for t in self.pending(only) for s in t[3]}
        for p in sorted(self.src.shards_dir.iterdir()) if self.src.shards_dir.exists() else []:
            if SHARD_RE.match(p.name) and p.name not in needed:
                print(f"[prune] {p.name} ({p.stat().st_size >> 20} MiB)", flush=True)
                p.unlink()

    def plan(self):
        experts = sum(layout.stride * self.src.config["dspark_n_routed_experts" if k[0] == "M" else "n_routed_experts"] for k, layout in self.expert_layouts.items())
        experts_l = sum(layout.stride * self.src.config["n_routed_experts"] for k, layout in self.expert_layouts.items() if k[0] == "L")
        engram = sum(self.src.config["engram_num_embeddings"]) * ENGRAM_ROW
        print(f"tasks: {len(self.tasks)}, done: {len(self.done)}")
        print(f"routed experts: backbone {experts_l / 2**30:.1f} GiB, with MTP {experts / 2**30:.1f} GiB")
        print(f"engram: {engram / 2**30:.1f} GiB")
        print(f"source shards: {len(self.src.sizes)}, {sum(self.src.sizes.values()) / 2**30:.1f} GiB, staged: {sum(self.src.staged(s) for s in self.src.sizes)}")


def verify(out):
    """Re-hash every manifest entry against the build on disk."""
    out = Path(out)
    bad = n = 0
    with open(out / "manifest.jsonl") as f:
        for line in f:
            e = json.loads(line)
            sha = hashlib.sha256()
            with open(out / e["path"], "rb") as g:
                g.seek(e["offset"])
                left = e["size"]
                while left:
                    chunk = g.read(min(left, 1 << 24))
                    if not chunk:
                        break
                    sha.update(chunk)
                    left -= len(chunk)
            n += 1
            if left or sha.hexdigest() != e["sha256"]:
                bad += 1
                print(f"[verify] MISMATCH {e['task']} {e['path']}@{e['offset']}", flush=True)
    print(f"[verify] {n} regions, {bad} mismatched", flush=True)
    return bad == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["plan", "next", "convert", "prune", "verify"])
    ap.add_argument("--stage", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", help="full-match regex over task ids, e.g. 'globals|L-0|XL-0-0'")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--layer-bits", default="", help="override the scheme, e.g. '4-7,9=3,3,3;0-3=4,4,4'")
    a = ap.parse_args()
    if a.command == "verify":
        sys.exit(0 if verify(a.out) else 1)
    if a.stage is None:
        ap.error("--stage is required for this command")
    c = Converter(a.stage, a.out, parse_layer_bits(a.layer_bits))
    if a.command == "plan":
        c.plan()
    elif a.command == "next":
        shards = c.next_shards(a.only)
        print("DONE" if shards is None else " ".join(shards))
    elif a.command == "convert":
        c.convert(a.only, a.limit)
    elif a.command == "prune":
        c.prune(a.only)


if __name__ == "__main__":
    main()
