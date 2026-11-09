# dsnative architecture

dsnative is our own inference engine for DeepSeek V4.1 Flash on the Mac: C for the engine, Objective-C for the Metal glue, and Metal shaders compiled at runtime. It reads the build that [dsconvert](../converter/README.md) wrote, and streams routed experts from the SSD.

This is the design. [TODO.md](TODO.md) tracks which parts exist.

## Why a native engine

The reference runtime spends about 49 ms of compute per token with everything in memory, against a bandwidth floor of about 23 ms ([PERFORMANCE.md](../PERFORMANCE.md#where-compute-goes), [speed brainstorm](../docs/speed-brainstorm-fable.md#21-the-bytes-a-token-must-move)). Most of the gap is control: about 7,500 small kernels, 48 host syncs per token, and the GPU idling while Python builds the next graph. MLX's per-op model can't remove that. A native engine encodes whole layers ahead, fuses small ops, and syncs only when it must.

## Sources we borrow from

| Source | What we take | Notes |
|---|---|---|
| The reference runtime ([reference/](../reference/), [smoke/](../smoke/)) | Values to check against: per-layer activations and logits to compare against | Already scored against the hosted model ([QUALITY.md](../QUALITY.md)) |
| MLX v0.32.2 (MIT) | Quantized kernels that read our `mxfp4` and `mxfp8` layouts: `qmv`, `qmv_wide`, `gather_qmv` | The version that wrote our build. [Notes](docs/mlx-kernels.md) |
| ds4 `b3f5018` (MIT) | Engine structure, the per-token command stream, fused DeepSeek V4.1 kernels (hc mix, router, attention) | Its MXFP4 layout differs from ours. [Notes](docs/ds4-survey.md) |
| DeepSeek's `inference/model.py` (on the NAS) | The model's definition, when the others disagree | |

Borrowed code keeps its license header and a line naming its source file and commit.

## Weights

The build at `~/models/dsv41-mac`, unchanged ([converter/ARCHITECTURE.md](../converter/ARCHITECTURE.md#build-layout)):

| Part | Format | Where it lives |
|---|---|---|
| Dense layers `dense/L{nn}.safetensors`, `dense/M{n}.safetensors` | `mxfp8` (uint32 codes, uint8 e8m0 scales, group 32), plus bf16 and fp32 small tensors | Resident, about 8 GB |
| Head `dense/globals.safetensors` | 8-bit affine, group 64 | Resident |
| Embeddings `embed.bf16` | Raw bf16 | Resident, or read by row |
| Routed experts `experts/L{nn}.bin` | Fixed-stride records `w1 | w3 | w2`, each `q | scales` in `mxfp4`, padded to 16 KiB; 18.8 MB per record | Streamed into the expert cache |
| Engram `engram/L{nn}.bin` | 160-byte rows, 4-bit affine, group 32 | Read by row |

The kernels read MLX's layouts directly, so the build needs no repack.

## Memory

- **Resident set:** dense weights, head, embeddings, KV state. About 10 GB.
- **Expert cache:** most of the remaining GPU budget, about 90 GiB of 112. Metal caps one buffer at 80.6 GiB, so the cache is several slabs of fixed-size slots. Kernels take a slot index into a slab.
- **Reads:** `preadv` with `F_NOCACHE` straight into slots, from a pool of IO threads, as in the reference runtime's store. ds4 reads through the page cache, and our tests found the page cache slightly slower ([PERFORMANCE.md](../PERFORMANCE.md#settings-tried)).

## The decode step

One token, all 40 layers, as few host syncs as the routing allows:

1. **Encode ahead.** The host encodes a layer's work into a command buffer and commits it without waiting, as ds4 does in resident mode. The GPU runs while the host encodes the next part.
2. **Routing is the one sync per layer.** A layer can't run its routed experts until the host knows which experts to read. The router kernel writes the ids to a shared buffer and signals an `MTLSharedEvent`. The host waits on that event alone, not on the whole command buffer, so the GPU carries on with the shared expert meanwhile. ds4 ends the command buffer here instead.
3. **Hits first, misses as they land.** Experts already in the cache run at once. Missing ones are read in parallel, and their part of the expert sum runs when their reads complete.
4. **Guesses.** The next layer's likely experts are read while this layer computes, as the reference runtime does today.
5. **One sync at the end** for the logits.

A layer with every expert in the cache doesn't strictly need its ids on the host. Skipping that sync when the cache is warm is a later optimization.

## Speculative decoding

DSpark verifies up to 6 tokens in one batch. Verification uses the batch kernels (`qmv_wide`, `gather_qmv` over more rows), and a partial accept repairs the state from the verify pass, as `DEEPINFER_NO_REFEED` and ds4's `ds41_dspark_commit` both do.

## Correctness

The reference runtime is what dsnative checks against. A script dumps its activations at fixed points for fixed tokens: after each hc mix, attention, the router's ids and weights, the expert sum, and the final logits. The engine compares its own values at the same points.

Bit-identity isn't the bar. The reference runtime moves by about the same amount between batched and single-token paths ([PERFORMANCE.md](../PERFORMANCE.md#batches-dont-match-single-tokens)). The bar is:
- the same routed experts, where the router's margins aren't ties;
- small per-layer differences, of the size our noise-floor tests found;
- next-token agreement and NLL on the scoring sets within noise ([QUALITY.md](../QUALITY.md)).

## Build and deploy

The engine builds on the Mac with the Command Line Tools' `clang`; Xcode isn't installed or needed. Shaders compile at runtime from `.metal` files with `newLibraryWithSource`, as in ds4. On the Mac that took about 100 ms for a small shader ([TODO.md](TODO.md#done)). The PC holds the source, and `deploy.sh` copies it to `~/dsnative` on the Mac.
