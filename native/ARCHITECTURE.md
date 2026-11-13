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

The kernels read MLX's layouts directly, so the build needs no repack. The DSpark layers' experts (`experts/M{n}.bin`) are 2/2/3-bit affine instead, with 128 per layer; they'll need affine kernels when DSpark comes.

## Memory

- **Resident set:** dense weights, head, embeddings, KV state. About 10 GB. The dense tensors are copied at load into GPU buffers, each tensor at a 256-byte boundary ([resident.c](src/resident.c)). Mapping the files instead doesn't work: MLX's safetensors writer packs tensors after a header of any length, so only 19 of 1,352 tensors start on a 16-byte boundary, and the head's data starts at an odd byte. Bound at such an offset, the bf16 head gave NaNs; aligned, it matched MLX.
- **Expert cache:** most of the remaining GPU budget: 95 GiB on the Mac, so the whole engine stays just under the GPU's 112 GiB recommended working set. Past it, GPU time nearly doubles ([TODO.md](TODO.md#done)). Metal caps one buffer at 80.6 GiB, so the cache's fixed-size slots span two slabs. Slots below `slots0` live in the first, the rest in the second. The gather kernel binds both and takes a slot number; the host's reads use the same mapping.
- **Reads:** `pread` with `F_NOCACHE` straight into slots, through the read queue ([src/readq.c](src/readq.c)): 8 worker threads take 1 MiB chunks, demand reads before guesses, and a record's chunks in order, so records land one after another. All of a layer's misses are queued at once. Cached experts compute first, in a command buffer committed before the reads are waited for. Guesses for the next layer come from its router run on this layer's input (`spec_k` of them, read once this layer's misses land) or from provisional routing (the probe). A guess goes in at the cold end of the LRU, protected only until its layer has routed, so a wrong one is evicted first. When that layer routes, a guess it uses moves up to demand if still being read, and a guess it doesn't use drops its unread chunks and leaves its slot empty. Nothing waits for a wrong guess's read. A claim takes an empty slot before any record. Prefill reads differently, since one prompt's layers need more records than the cache holds ([docs/prefill.md](docs/prefill.md#status)): it reads ahead only experts that several rows guessed, and it leaves the records it read at the cold end, so they replace each other and not what decoding used. ds4 reads through the page cache, and our tests found the page cache slightly slower ([PERFORMANCE.md](../PERFORMANCE.md#settings-tried)). With a mirror (a copy of the experts on a second drive, `dsn_engine_opts.mirror_dir`), each read splits in two: its first 70% from the internal drive and the rest from the mirror, each drive with its own 8 workers and its own demand-first order. A record lands when both parts have ([TODO.md](TODO.md) item 7).

## Kernels

[metal/quantized.metal](metal/quantized.metal) holds the matrix-vector kernels. Their arithmetic is copied from MLX v0.32.2, and the library compiles with fast math off, as MLX's does, so outputs match the reference runtime bit for bit. The entry points are ours:

| Kernel | Use | Grid |
|---|---|---|
| `qmv_fast_mxfp8_*`, `qmv_mxfp8_*` | Dense projections: `y[M, N] = x[M, K] · Wᵀ` | (M, N/8, 1) |
| `qmv2_fast_mxfp8_bf16` | Two dense projections of one input in one dispatch, so small ones fill the GPU together: the shared expert's w1 and w3, attention's `wq_a` and `wkv` | (1, max N/8, 2) |
| `gather_qmv_fast_mxfp4_*`, `gather_qmv_mxfp4_*` | Routed experts: a list of (input row, cache slot) pairs, one output row each, reading weights straight from the slot's record | (1, N/8, pairs) |
| `gather2_qmv_fast_mxfp4_bf16` | The routed experts' w1 and w3 in one dispatch | (1, N/8, 2 × pairs) |
| `qmv_rows{2..8}_fast_mxfp8_bf16` | A forward's rows through a dense projection, weights read once, each row bit-identical to `qmv_fast` | (1, N/8, 1) |
| `gather_qmv_fast_affine{2,3}_bf16`, `gather_qmv_affine{2,3}_bf16` | The draft layers' experts: affine, group 64, bf16 scales and biases (w1/w3 2-bit, w2 3-bit); MLX's `qmv_fast_impl` and `qmv_impl` | (1, N/8, pairs) |
| `qmv_affine8_bf16` | The head | (M, N/8, 1) |

`_fast` needs N a multiple of 8 and K a multiple of 512 (`mxfp4`) or 256 (`mxfp8`, 8-bit). That's MLX's own rule, and the host must follow it, or the sums run in a different order. Expert `w2`, with K = 2304, takes the general kernel; everything else here is fast. Threadgroups are (32, 2, 1) throughout.

[metal/ops.metal](metal/ops.metal) holds the rest of a decode step. Each kernel mirrors one function of the reference's `model.py` or `ops.py`, with bf16 roundings at the same points and f32 in between:

| Part | Kernels |
|---|---|
| Hyper-Connections | `hc_mix_partial` and `hc_mix_finish` (the mix, then its 20-step Sinkhorn on one simdgroup), `hc_pre`, `hc_post` |
| Norms and fake-quant | `rms_norm_bf16`, `act_quant_bf16` (fp8, before every `mxfp8` projection), `fp4_act_quant_bf16` |
| Attention | `rope_tail_bf16`, `compress_pool2`, `index_score_keys` (the indexer's score, each key read once; bit-identical to the older `index_score`), `index_select`, `attn_core` |
| MoE | `matvec_*` (the gate and other unquantized weights), `router_topk`, `swiglu_bf16`, `moe_sum` |
| Attention output | `grouped_qmv_fast_mxfp8_bf16` in `quantized.metal`: `wo_a`'s eight groups in one dispatch |
| Engram | `engram_dequant`, `engram_gate` |

Where the reference sums in an order we don't control (MLX's reductions and matmuls), results can differ from it in the last bit. In practice most outputs match exactly ([TODO.md](TODO.md#done), milestone 4).

`index_select` picks the indexer's best 512 positions in the reference's total order: higher bf16 score first, then the earlier position. It maps each score to a 16-bit key that sorts in that order. Then one threadgroup runs a radix select: a histogram of the keys' high byte, then of the low byte, gives the threshold key and how many ties to take. Each thread then scans a contiguous chunk, so ties go to the earliest positions, and a prefix sum writes the picks in ascending order.

The indexer scores every earlier compressed position, so its cost grows with the context. With the matrix units, `index_score_mma` in [metal/nax.metal](metal/nax.metal) computes the head-by-key dot products as a matrix product over blocks of 32 keys: 16 times faster at 20K tokens, and equal to the exact kernel to rounding ([log](logs/index-mma-20261111.txt)).

At the candidate source layer (20), it first picks candidate blocks, as the reference's `select_candidate_blocks` does. Each block of 8 positions scores its best position, and the query's own last block scores +inf. The same radix select, over the block scores, keeps the best 2,048 blocks. Later layers then see only positions in those blocks. With 2,048 blocks or fewer, that is every block with a visible position. The engine holds up to 131,072 compressed rows per source layer (`COMP_CAP`), so 128K tokens: the ratio-1 layers compress every token.

## Engram hashing

Each token's Engram rows come from hashing its last four compressed token ids. The hash multipliers come from NumPy's seeded generator in the reference, which C can't reproduce simply. [smoke/export_engram_hash.py](../smoke/export_engram_hash.py) saves them once, with the primes and offsets, to `engram_hash.json` in the build folder, next to `engram_token_map.npy`, which the reference runtime already caches there.

## The decode step

One token, all 40 layers, as few host syncs as the routing allows:

1. **Encode ahead.** The host commits a command buffer every few dispatches without waiting (8 by default), as ds4 does every two layers in resident mode. The GPU runs while the host encodes the next part. Committing only at each layer's sync left the GPU idle during encoding: 62.5 ms per token against 53.9 with these commits ([TODO.md](TODO.md#done)).
2. **Routing is the one sync per layer.** A layer can't run its routed experts until the host knows which experts to read. The routers write the ids to a shared buffer, and a mark follows them (`dsn_batch_mark`: the command buffer signals an `MTLSharedEvent`). The host spins on that mark alone (`dsn_gpu_wait_mark`), while the GPU carries on with the shared expert, then queues the routed experts behind it. So the queue never drains mid-step. ds4 ends the command buffer here instead. So did dsnative at first: a full drain per layer left the GPU idle about 6 ms per token.
3. **Hits first, misses as they land.** Experts already in the cache run at once. Missing ones are read in parallel, and their part of the expert sum runs when their reads complete.
   - **Filler while waiting.** A GPU that idles for read waits drops to a slower clock state and stays there for a while: its kernels then took up to twice as long. So while the CPU waits on a read, the GPU runs a tiny busy kernel (`gpu_fill`, one simdgroup), one command buffer at a time, each committing the next as it completes (`dsn_gpu_fill_start`/`_stop`). Work queued meanwhile waits behind at most one of them.
4. **Guesses.** The next layer's likely experts are read while this layer computes, as the reference runtime does today.
5. **One sync at the end** for the logits.

A layer with every expert in the cache doesn't strictly need its ids on the host. Skipping that sync when the cache is warm is a later optimization.

## Speculative decoding

DSpark drafts up to 5 tokens with three small draft layers (`M0`–`M2`), then the full model checks the current token and the drafts in one batch of up to 6. Acceptance keeps drafts up to the first one the full model disagrees with, by argmax at temperature 0 and by rejection sampling otherwise, so the output follows the full model. A partial accept trims the state back to the kept tokens, as the reference's `DEEPINFER_NO_REFEED` and ds4's `ds41_dspark_commit` do. The reference's code is summarized in [docs/dspark-reference.md](docs/dspark-reference.md).

**Batch rows are bit-identical to single tokens.** The reference's batch kernels (`qmv_wide`, and other summation orders) make a verify row differ slightly from the same token decoded alone, so its "lossless" output drifted from plain decoding. dsnative's batched forward instead runs every row through exactly the single-token arithmetic: each kernel reads its weights once for all rows, but adds each row's terms in the single-token order. So:
- DSpark's output equals dsnative's plain decoding exactly, at temperature 0;
- each batch piece is checked against the single-token path, with no reference batch dumps;
- prefill runs the same per-row arithmetic layer by layer (each layer over every token before the next), so a prompt's state matches decoding it token by token ([docs/prefill.md](docs/prefill.md)).

Within a batch, row i attends to the window, the compressed rows, and rows 0..i of the batch, as decoding them in turn would. The draft layers take their own route (no compressor or indexer, a 128-slot window seeded from the full model's hidden states, and the batch attending to itself in both directions) and are checked against the reference.

## Prefill

A prompt goes through layer by layer, not token by token ([docs/prefill.md](docs/prefill.md)):
- **A span** of up to 8,192 tokens runs each layer over all its rows before the next layer, so each expert is read once for the span. What a row carries between layers sits in buffers allocated for the span.
- **A chunk** of 2,048 rows is what a layer's working buffers hold at once.
- **A block** of rows goes through attention together: 8 rows as in a forward, or 32 when the projections ran over all rows first (`prefill_fast`). The compressor and indexer still go row by row, in token order, and the core takes the block's rows in one dispatch.
- **The MoE** runs once per chunk, expert by expert, over the rows that routed to each.

Each row's arithmetic is a decoding step's, so the exact path leaves the state that decoding the prompt token by token would. `prefill_fast` puts the dense and expert products through matmul kernels, equal to that to rounding.

## Correctness

The reference runtime is what dsnative checks against. [smoke/dump_reference.py](../smoke/dump_reference.py) prefills a few fixed tokens, saves the whole sequence state, then decodes one token at a time, saving each layer's activations at chosen steps: the hc mixes, attention's input and output, the routing, the shared expert, the ffn output, each block's output, and the logits. The engine loads that state, runs the same steps, and compares at the same points. The dump is deterministic: two runs give identical arrays.

Bit-identity isn't the bar. The reference runtime moves by about the same amount between batched and single-token paths ([PERFORMANCE.md](../PERFORMANCE.md#batches-dont-match-single-tokens)). The bar is:
- the same routed experts, where the router's margins aren't ties;
- small per-layer differences, of the size our noise-floor tests found;
- next-token agreement and NLL on the scoring sets within noise ([QUALITY.md](../QUALITY.md)).

## Build and deploy

The engine builds on the Mac with the Command Line Tools' `clang`; Xcode isn't installed or needed. Shaders compile at runtime from `.metal` files with `newLibraryWithSource`, as in ds4. On the Mac that took about 100 ms for a small shader ([TODO.md](TODO.md#done)). The PC holds the source, and `deploy.sh` copies it to `~/dsnative` on the Mac.
