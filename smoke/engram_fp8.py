"""Reads Engram rows straight from the checkpoint's shards, at their original 8-bit precision.

Our build stores these tables as 4-bit affine rows. This table reads the original FP8 codes and
scales instead, so a test can show what those lost bits cost. Call install() before creating LLM.
See ../QUALITY.md.
"""

import fcntl
import json
import os
import struct
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mlx.core as mx
import numpy as np

F_NOCACHE = 48
DIM = 256
SCALES = DIM // 32


def e4m3_table():
    """Every FP8 e4m3 code as a float. NaN codes read as zero, as in the converter."""
    out = np.zeros(256, dtype=np.float32)
    for code in range(256):
        sign = -1.0 if code & 0x80 else 1.0
        exp, mant = (code >> 3) & 0xF, code & 0x7
        if exp == 0xF and mant == 0x7:
            value = 0.0
        elif exp == 0:
            value = mant / 8.0 * 2.0**-6
        else:
            value = (1.0 + mant / 8.0) * 2.0 ** (exp - 7)
        out[code] = sign * value
    return out


def e8m0_table():
    """Every E8M0 scale as a power of two. Code 255 is NaN, and it reads as zero."""
    out = np.zeros(256, dtype=np.float32)
    out[:255] = 2.0 ** (np.arange(255, dtype=np.float64) - 127)
    return out


def tensor_ranges(shard):
    with open(shard, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    return {k: (8 + n + v["data_offsets"][0], v["shape"]) for k, v in header.items() if k != "__metadata__"}


class Fp8EngramTable:
    """Same lookup as the runtime's SSDEngramTable, over the original rows."""

    def __init__(self, shards, layer_ids, threads=16, cache_rows=1 << 20):
        self.tables = {}
        for layer in layer_ids:
            for shard in shards:
                ranges = tensor_ranges(shard)
                name = f"layers.{layer}.engram.embed."
                if name + "weight" not in ranges:
                    continue
                fd = os.open(shard, os.O_RDONLY)
                fcntl.fcntl(fd, F_NOCACHE, 1)
                w, ws = ranges[name + "weight"]
                s, ss = ranges[name + "scale"]
                if ws[1] != DIM or ss[1] != SCALES or ws[0] != ss[0]:
                    raise ValueError(f"unexpected Engram shapes: {ws}, {ss}")
                self.tables[layer] = (fd, w, s)
        if set(self.tables) != set(layer_ids):
            raise ValueError(f"found layers {sorted(self.tables)}, want {sorted(layer_ids)}")
        self.pool = ThreadPoolExecutor(threads, thread_name_prefix="engram-io")
        self.cache = OrderedDict()
        self.cache_rows = cache_rows
        self.e4m3, self.e8m0 = mx.array(e4m3_table()), mx.array(e8m0_table())

    def _read(self, layer, rows):
        fd, w, s = self.tables[layer]
        out = np.empty((len(rows), DIM + SCALES), dtype=np.uint8)
        for i, r in enumerate(rows):
            r = int(r)
            out[i, :DIM] = np.frombuffer(os.pread(fd, DIM, w + r * DIM), dtype=np.uint8)
            out[i, DIM:] = np.frombuffer(os.pread(fd, SCALES, s + r * SCALES), dtype=np.uint8)
        return out

    def lookup(self, layer_id, ids):
        uniq, inv = np.unique(ids.reshape(-1), return_inverse=True)
        raw = np.empty((len(uniq), DIM + SCALES), dtype=np.uint8)
        miss = []
        for i, r in enumerate(uniq.tolist()):
            hit = self.cache.get((layer_id, r))
            if hit is None:
                miss.append(i)
            else:
                self.cache.move_to_end((layer_id, r))
                raw[i] = hit
        if miss:
            miss = np.array(miss)
            parts = np.array_split(miss, max(1, min(16, len(miss) // 16)))
            futures = [(p, self.pool.submit(self._read, layer_id, uniq[p])) for p in parts]
            for p, f in futures:
                raw[p] = f.result()
            for i in miss.tolist():
                self.cache[(layer_id, int(uniq[i]))] = raw[i].copy()
            while len(self.cache) > self.cache_rows:
                self.cache.popitem(last=False)
        codes = self.e4m3[mx.array(raw[:, :DIM].copy()).astype(mx.uint32)]
        scales = self.e8m0[mx.array(raw[:, DIM:].copy()).astype(mx.uint32)]
        rows = (codes.reshape(len(uniq), SCALES, 32) * scales[..., None]).reshape(len(uniq), DIM).astype(mx.bfloat16)
        return rows[mx.array(inv.astype(np.int32))].reshape(*ids.shape, DIM)


def install(shards):
    """Makes the runtime build this table in place of its 4-bit one."""
    from deepinfer_mac import weights

    weights.SSDEngramTable = lambda root, layer_ids, **_: Fp8EngramTable(shards, layer_ids)
