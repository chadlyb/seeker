# dsconvert architecture

## Data flow

1. `stage.sh` on the PC reads the checkpoint from the NAS and pipes files to `~/models/dsv41-stage/` on the Mac.
2. `dsconvert.py` on the Mac parses the shard headers, builds a task list, and runs each task whose shards are present.
3. Each task writes its output, fsyncs it, then appends one line to `manifest.jsonl`. A task with no line runs again on the next pass.

Source and build don't fit on the Mac together (475 GiB + 338 GiB, with 618 GiB free). So `stage.sh` holds only the shards that pending tasks need. Task order sorts by highest shard number, which finishes each shard's work early. Dense layers 1 and 14 also need Engram shards 47 and 48, so shards 4 and 17 (7 GiB each) stay staged until then.

## Stage layout

```
stage/meta/       config, tokenizer, index, inference/config.json, encoding/
stage/headers/    first 4 MiB of each shard; enough for the safetensors header
stage/shards/     whole shards, only while needed
```

The headers let the converter plan all tasks with no weights present. On load, it checks them against `model.safetensors.index.json`. A staged shard counts as present only when its size matches what its header implies, so a partial copy gets copied again.

## Build layout

This matches the reference's `deepinfer-mac/1` layout ([format.py](../reference/src/DeepInfer-Mac-a4df33c552591f4562e9d584f4faff641697b58a/deepinfer_mac/format.py)).

| Path | Contents |
|---|---|
| `layout.json` | Every expert layout and the Engram row format. A rerun refuses to mix schemes |
| `dense/globals.safetensors` | Final norm, and the head at 8-bit affine |
| `dense/L{nn}.safetensors`, `dense/M{n}.safetensors` | One per backbone or MTP layer: attention, shared experts, gate, Hyper-Connections, Engram projections |
| `embed.bf16` | Raw `[vocab, dim]` bf16 |
| `experts/L{nn}.bin`, `experts/M{n}.bin` | Fixed-stride records, one per routed expert |
| `engram/L{nn}.bin` | Fixed 160-byte rows |
| `vision.safetensors` | ViT and aligner, as shipped |
| `manifest.jsonl`, `quality.jsonl` | Per-region hashes and error statistics |

### Expert record

A record holds `w1 | w3 | w2`. Each projection is `q (uint32) | scales (bf16) | biases (bf16)`, packed back to back and padded to 16 KiB. One read loads a whole expert.

| Layers | Bits (w1, w3, w2) | Stride |
|---|---|---|
| 0–3, 8, 14, 20–38 | 3, 3, 3 | 15.48 MB |
| The other backbone layers | 2, 2, 3 | smaller |
| 39 | 4, 4, 4 | larger |
| MTP | 2, 2, 3 | smaller |

This table is the converter's default, the paper's scheme. `--layer-bits` overrides it per layer. `--layer-bits 0-39=fp4` builds what the Mac's main build uses now: each record holds the source's own FP4 bytes, in MLX's `mxfp4` layout (`q | scales (uint8)`, no biases), with a stride of 18.81 MB. That scored best against the model's real output ([QUALITY.md](../QUALITY.md)). Reading it needs the runtime patch in `smoke/apply_fp4_runtime.py`, which `deploy.sh` applies.

### Engram row

A row is `128 bytes of 4-bit q | 16 bytes bf16 scales | 16 bytes bf16 biases`, with group size 32.

## Conversions

Source formats come from the official `inference/convert.py`. MLX's packing comes from `pack_and_quantize` and `affine_quantize` in `mlx/ops.cpp` (v0.32.2).

| Source | Build | Exact? |
|---|---|---|
| FP8 Linear (e4m3 + 32x32 e8m0 blocks) | mxfp8 | Bit-exact. Scales repeat over 32 rows |
| FP4 expert (e2m1 nibbles + e8m0) | Affine, group 64, clipping search | Lossy |
| Engram (e4m3 + per-row e8m0) | Affine 4-bit, group 32, clipping search | Lossy |
| Head (bf16) | Affine 8-bit, group 64 | Lossy |
| Everything else | As shipped | Bit-exact |

**Clipping search:** for each candidate ratio, shrink a group about its midpoint and quantize. Each group keeps the candidate with the lowest squared error. Outliers then stop wasting range.

## Where it differs from the reference

- **No network code.** An audit hook also raises on Python socket calls. The hook covers the Python layer, not native code inside MLX or numpy.
- **Local source only**, with header checks against the index.
- **Hard errors for bad input:** scale blocks other than 32x32, and e8m0 code 255. The reference assumes the first and doesn't check the second.
- **A hashed manifest** replaces its `progress.log`.
- **Layer 0–3 scheme kept.** The reference keeps those layers at 3-bit for historical reasons. We keep that so sizes match the paper.

## Measured on real data

### Full build

Run on 2026-10-30 in 88.5 minutes, with MLX 0.32.2. Raw logs: [convert](logs/convert-20261030.log), [verify](logs/verify-20261030.log). [check_build.py](check_build.py) produced the whole-build checks.

| Check | Result |
|---|---|
| Tasks | 2,748 of 2,748 done |
| Build size | 338 GiB: experts 212.8 GiB, Engram 114.4 GiB |
| `verify`, re-hashing every region | 0 of 2,748 mismatched |
| File sizes and region coverage | No gaps in any expert or Engram file |
| Dense and vision arrays through `mx.load` | 1,618 loaded, none with non-finite values |
| Random expert records, 4 per layer | 172 checked: no non-finite scales or biases, none empty |
| Engram NaN codes, all rows | 0 |

Cosine similarity against the source, sampled from one expert per task and 131,072 rows per Engram task:

| Part | Bits | w1, w3 mean | w2 mean | Lowest |
|---|---|---|---|---|
| Backbone | 2, 2, 3 | 0.934 | 0.983 | 0.931 |
| Backbone | 3, 3, 3 | 0.983 | 0.983 | 0.980 |
| Backbone (layer 39) | 4, 4, 4 | 0.9955 | 0.9954 | 0.995 |
| MTP | 2, 2, 3 | 0.932 | 0.985 | 0.931 |
| Engram | 4 | 0.9968 | n/a | 0.9968 |

These numbers measure weight error, not model quality. The parity checks in [PLAN.md](../PLAN.md) Phase 4 test the model itself. The 2-bit layers are the likeliest place for quality loss.

### Sample details

Run on the Mac on 2026-10-30, with MLX 0.32.2, over layer 0's dense weights, experts 0–7 and the globals.

| Check | Result |
|---|---|
| `wo_a` mxfp8 codes vs source | Byte-identical |
| `wo_a` via `mx.dequantize(mode="mxfp8")` vs the official block formula | Exactly equal |
| Layer 0 expert (3-bit), cosine against FP4 source | 0.983 (relative RMSE 18%) |
| Head (8-bit), cosine against source | 0.99998 |
| Build size from `plan` | Backbone experts 208.3 GiB and Engram 114.4 GiB, matching the paper; MTP experts add 4.5 GiB |
| GPU time | 0.04 s per expert, about 10 min for all |
| Engram, on **synthetic** rows | 0.4 s per million rows, about 5 min for both tables |

The SSH copy ran at about 115 MiB/s, so copying dominated the full run.
