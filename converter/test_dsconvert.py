"""Unit tests for dsconvert.py. Needs mlx and numpy, no model files:

    python -I test_dsconvert.py
"""

import json
import socket
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import mlx.core as mx
import numpy as np

import dsconvert as D


def fake_header(tensors):
    """Safetensors prefix for {name: (dtype, shape)}, with tensors packed in order."""
    h, off = {}, 0
    for name, (dtype, shape) in tensors.items():
        size = int(np.prod(shape)) * np.dtype(D.NP_TYPES[dtype]).itemsize
        h[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + size]}
        off += size
    raw = json.dumps(h).encode()
    return struct.pack("<Q", len(raw)) + raw


class Layout(unittest.TestCase):
    def test_paper_sizes(self):
        """The paper reports 208.3 GiB of routed experts and 114.4 GiB of Engram."""
        experts = sum(D.expert_layout_for(i).stride * 384 for i in range(40))
        experts += sum(D.expert_layout_for(i, is_mtp=True).stride * 128 for i in range(3))
        self.assertAlmostEqual(experts / 2**30, 208.3, delta=5.0)
        self.assertAlmostEqual((384006168 + 384016682) * D.ENGRAM_ROW / 2**30, 114.4, delta=0.1)

    def test_records_page_aligned(self):
        for bits in ((2, 2, 3), (3, 3, 3), (4, 4, 4)):
            lay = D.ExpertLayout(*bits)
            self.assertEqual(lay.stride % D.ALIGN, 0)
            self.assertGreaterEqual(lay.stride, lay.nbytes)

    def test_scheme(self):
        self.assertEqual(D.expert_layout_for(39), D.ExpertLayout(4, 4, 4))
        self.assertEqual(D.expert_layout_for(14), D.ExpertLayout(3, 3, 3))
        self.assertEqual(D.expert_layout_for(5), D.ExpertLayout(2, 2, 3))
        self.assertEqual(D.expert_layout_for(0, is_mtp=True), D.ExpertLayout(2, 2, 3))
        bits = D.parse_layer_bits("4-5,9=3,3,3;5=4,4,4")
        self.assertEqual(bits, {4: (3, 3, 3), 5: (4, 4, 4), 9: (3, 3, 3)})
        self.assertEqual(D.expert_layout_for(4, layer_bits=bits), D.ExpertLayout(3, 3, 3))
        self.assertEqual(D.expert_layout_for(5, layer_bits=bits), D.ExpertLayout(4, 4, 4))
        self.assertEqual(D.expert_layout_for(6, layer_bits=bits), D.ExpertLayout(2, 2, 3))
        self.assertEqual(D.expert_layout_for(0, is_mtp=True, layer_bits=bits), D.ExpertLayout(2, 2, 3))
        fp4 = D.expert_layout_for(1, layer_bits=D.parse_layer_bits("1=fp4"))
        self.assertEqual(fp4.mode, "mxfp4")
        self.assertEqual(fp4.nbytes, 3 * (2304 * 5120 // 2 + 2304 * 5120 // 32))
        self.assertNotIn("mode", D.ExpertLayout(3, 3, 3).to_json())

    def test_fp4_record_keeps_source_bytes_and_decodes_exactly(self):
        layout = D.ExpertLayout(4, 4, 4, 64, 32, "mxfp4")
        rng = np.random.default_rng(1)
        w = {}
        for k, (o, i) in {"w1": (32, 64), "w3": (32, 64), "w2": (64, 32)}.items():
            w[k + ".weight"] = rng.integers(0, 256, (o, i // 2), dtype=np.uint8)
            w[k + ".scale"] = rng.integers(100, 140, (o, i // 32), dtype=np.uint8)
        blob, stats = D.convert_expert(w, layout, want_stats=True)
        self.assertEqual(len(blob), layout.stride)
        for k in ("w1", "w3", "w2"):
            self.assertEqual(stats[k]["max_abs_diff"], 0.0)
            _, _, _, off, n = next(p for p in layout.parts() if p[0] == k + ".q")
            self.assertEqual(blob[off:off + n], w[k + ".weight"].tobytes())


class Codecs(unittest.TestCase):
    def test_e4m3_known_values(self):
        t = D._e4m3_table()
        self.assertEqual(t[0x00], 0.0)
        self.assertEqual(t[0x38], 1.0)  # exponent 7, mantissa 0
        self.assertEqual(t[0xB8], -1.0)
        self.assertEqual(t[0x7E], 448.0)  # the format's largest value
        self.assertEqual(t[0x7F], 0.0)  # NaN reads as zero

    def test_fp4_nibble_order_and_scale(self):
        # Code 0x2 is 1.0 and code 0x4 is 2.0. The low nibble comes first.
        packed = np.full((1, 16), 0x42, dtype=np.uint8)
        scale = np.full((1, 1), 128, dtype=np.uint8)  # 2**1
        w = np.array(D.dequant_fp4(packed, scale))
        self.assertEqual(w[0, 0], 2.0)
        self.assertEqual(w[0, 1], 4.0)

    def test_mxfp8_repack_is_lossless(self):
        rng = np.random.default_rng(0)
        codes = rng.integers(0, 255, (64, 64), dtype=np.uint8)
        scale = rng.integers(100, 140, (2, 2), dtype=np.uint8)
        words, rows = D.fp8_block_to_mxfp8(codes, scale)
        self.assertEqual(words.shape, (64, 16))
        self.assertEqual(words.tobytes(), codes.tobytes())
        self.assertEqual(rows.shape, (64, 2))
        self.assertTrue((rows[31] == scale[0]).all() and (rows[32] == scale[1]).all())

    def test_mxfp8_rejects_other_block_sizes(self):
        with self.assertRaises(ValueError):
            D.fp8_block_to_mxfp8(np.zeros((128, 128), np.uint8), np.zeros((1, 1), np.uint8))

    def test_invalid_scale_rejected(self):
        with self.assertRaises(ValueError):
            D.check_scale(np.array([255], np.uint8), "x")

    def test_clip_search_beats_plain_quantize(self):
        rng = np.random.default_rng(1)
        w = rng.standard_normal((32, 640)).astype(np.float32)
        w[0, 0] = 40.0  # an outlier that a plain min/max range wastes bits on
        w = mx.array(w)
        q, s, b = D.quantize_mse(w, 3)
        pq, ps, pb = mx.quantize(w.astype(mx.bfloat16), group_size=64, bits=3)
        ours = D.error_stats(w, q, s, b, 64, 3)
        plain = D.error_stats(w, pq, ps, pb, 64, 3)
        self.assertLess(ours["rmse"], plain["rmse"])

    def test_expert_record_round_trip(self):
        rng = np.random.default_rng(2)
        lay = D.ExpertLayout(3, 3, 3)
        w = {}
        for k, (o, i) in {"w1": (2304, 5120), "w3": (2304, 5120), "w2": (5120, 2304)}.items():
            w[k + ".weight"] = rng.integers(0, 255, (o, i // 2), dtype=np.uint8)
            w[k + ".scale"] = np.full((o, i // 32), 120, dtype=np.uint8)
        rec, stats = D.convert_expert(w, lay, want_stats=True)
        self.assertEqual(len(rec), lay.stride)
        # Read w1 back out of the record the way the runtime will.
        name, shape, _, off, n = lay.parts()[0]
        self.assertEqual(name, "w1.q")
        q = mx.array(np.frombuffer(rec, np.uint32, count=n // 4, offset=off).reshape(shape))
        _, sshape, _, soff, sn = lay.parts()[1]
        s = mx.array(np.frombuffer(rec, np.uint16, count=sn // 2, offset=soff).reshape(sshape)).view(mx.bfloat16)
        _, _, _, boff, _ = lay.parts()[2]
        b = mx.array(np.frombuffer(rec, np.uint16, count=sn // 2, offset=boff).reshape(sshape)).view(mx.bfloat16)
        src = D.dequant_fp4(w["w1.weight"], w["w1.scale"])
        got = D.error_stats(src, q, s, b, 64, 3)
        self.assertAlmostEqual(got["rmse"], stats["w1"]["rmse"], places=6)
        self.assertGreater(got["cos"], 0.9)

    def test_engram_row_layout(self):
        rng = np.random.default_rng(3)
        codes = rng.integers(0, 120, (10, 256), dtype=np.uint8)
        scale = np.full((10, 8), 127, dtype=np.uint8)
        blob, stats = D.convert_engram_rows(codes, scale, want_stats=True)
        self.assertEqual(len(blob), 10 * 160)
        raw = np.frombuffer(blob, np.uint8).reshape(10, 160)
        q = mx.array(raw[:, :128].copy()).view(mx.uint32)
        s = mx.array(raw[:, 128:144].copy()).view(mx.bfloat16)
        b = mx.array(raw[:, 144:].copy()).view(mx.bfloat16)
        src = D.dequant_fp8_rows(codes, scale)
        got = D.error_stats(src, q, s, b, 32, 4)
        self.assertAlmostEqual(got["rmse"], stats["rmse"], places=6)
        self.assertEqual(stats["nan_codes"], 0)


class Source(unittest.TestCase):
    def test_parse_header_offsets(self):
        prefix = fake_header({"a.weight": ("F8_E4M3", [2, 32]), "a.scale": ("F8_E8M0", [1, 1])})
        n = struct.unpack("<Q", prefix[:8])[0]
        m = D.parse_header(prefix, "s")
        self.assertEqual(m["a.weight"]["start"], 8 + n)
        self.assertEqual(m["a.scale"]["end"], 8 + n + 65)

    def test_parse_header_rejects_truncated_prefix(self):
        with self.assertRaises(ValueError):
            D.parse_header(fake_header({"a": ("F32", [1])})[:12], "s")

    def test_task_order_keeps_shards_together(self):
        cfg = {"engram_layer_ids": [1]}
        m = lambda shard, dtype, shape: {"dtype": dtype, "shape": shape, "shard": shard, "start": 0, "end": 1}
        index = {
            "layers.1.attn.wo.weight": m("s4", "BF16", [1]),
            "layers.1.engram.q_weight": m("s47", "BF16", [1]),
            "layers.1.engram.embed.weight": m("s47", "F8_E4M3", [3, 256]),
            "layers.1.engram.embed.scale": m("s47", "F8_E8M0", [3, 8]),
            "layers.1.ffn.experts.0.w1.weight": m("s4", "I8", [1]),
        }
        order = [t[0] for t in D.build_tasks(index, cfg)]
        self.assertEqual(order[0], "XL-1-0")  # finishes with s4 alone
        self.assertEqual(set(order), {"XL-1-0", "L-1", "EG-1-0"})


class Network(unittest.TestCase):
    def test_sockets_are_blocked(self):
        with socket.socket() as s:
            with self.assertRaises(PermissionError):
                s.connect(("127.0.0.1", 9))
        with self.assertRaises(PermissionError):
            socket.getaddrinfo("example.com", 443)


class Prune(unittest.TestCase):
    def test_prune_only_touches_finished_shards(self):
        with tempfile.TemporaryDirectory() as td:
            shards = Path(td) / "shards"
            shards.mkdir()
            names = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "keep-me.txt"]
            for n in names:
                (shards / n).write_bytes(b"x")
            c = D.Converter.__new__(D.Converter)
            c.src = type("S", (), {"shards_dir": shards})()
            c.tasks = [("t", "L", {}, [names[1]])]
            c.done = set()
            c.prune()
            self.assertEqual(sorted(p.name for p in shards.iterdir()), sorted(names[1:]))


if __name__ == "__main__":
    unittest.main(verbosity=1)
