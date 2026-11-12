# Prefill: design

How dsnative will process a prompt before decoding, so that it can serve real requests. TODO milestone 8; serving is milestone 9. Terms are in [GLOSSARY.md](../../GLOSSARY.md).

## Why it matters

dsnative can't take a prompt yet. It starts from a reference dump's saved state, and the session benchmark decodes tool results one token at a time, at about 19 tok/s. A real agent turn brings 500–5,000 new prompt tokens, so prefill speed decides how long each turn waits before the first reply token. For scale, the reference runtime (dsserve today) takes about 2 minutes for 30K tokens, about 250 tok/s ([server/README.md](../../server/README.md)).

Prefill also unblocks two other things: the quality scoring sets, which need each case's prompt prefilled (TODO, "Other"), and dsnative behind dsserve.

## What the model asks for

### Bounded replay

The reference prefills as DeepSeek's own serving stack does ([engine.py](../../reference/src/DeepInfer-Mac-a4df33c552591f4562e9d584f4faff641697b58a/deepinfer_mac/engine.py) `_prefill`, [model.py](../../reference/src/DeepInfer-Mac-a4df33c552591f4562e9d584f4faff641697b58a/deepinfer_mac/model/model.py) `forward`):

- **The "encoder", layers 0–20, sees every prompt token.** Layer 20 is the last KV source. Layers 2, 8, 14 and 20 write the compressed KV, and 2, 8, 14 and 20 also own the indexer keys.
- **The "decoder", layers 21–39, sees only the last 140 tokens** (`keep_tokens`). These layers read the prompt only through the shared compressed KV and indexer keys, plus their own 128-token window. Layers 24, 28, 32 and 36 compute indexer queries only, against layer 20's keys. Window keys before the replay start are invisible to the replayed queries (`floor`).

So the decoder needs nothing from earlier prompt positions, and prefill runs 21 layers over the prompt, not 40.

It is an approximation. The first replayed tokens see a truncated window, and errors flow into deeper layers. PAPER.md lists its quality cost on long prompts as unmeasured. We will follow the reference, keep a switch to replay everything, and measure the difference.

### Expert reads decide the speed

A token picks 6 of 384 experts per layer. Spread evenly, 300 tokens touch about 380 of them, nearly all. So any prompt beyond a few hundred tokens needs nearly every expert of every encoder layer:

- 21 layers × 384 experts × 18.8 MB = **about 152 GB**;
- at the drive's 12–14 GB/s, **about 12 seconds**, minus whatever the 95 GiB cache already holds.

Two consequences:

1. **Prefill must run layer by layer** (the reference's "expert-major" MoE). Each layer processes the whole chunk, and reads each expert once for all its tokens. The current forward runs all 40 layers for each group of up to 8 tokens, so it would read the same expert again for every group.
2. **Short prefills are read-bound.** Their cost is mostly reads, not compute, so cache hits and the second drive (TODO item 7) matter as much as kernels.

**Measured on the session's real routes** ([log](../logs/prefill-union-20261110.txt), [tests/prefill_union.py](../tests/prefill_union.py)). Routing is skewed, so the union is well below the uniform estimate: per encoder layer, 121 experts for 100 tokens, 172 for 300, 239 for 1,000, 280 for 3,000. Layers 21–39 over the last 140 tokens touch about 120 each. Against a 95 GiB cache as decoding leaves it (LRU):

| Turn | Records needed | Already cached | To read | At 13 GB/s |
|---:|---:|---:|---:|---:|
| 1,731 tokens | 7,505 (141 GB) | 58% | 60 GB | about 4.6 s |
| 874 | 7,176 | 53% | 63 GB | about 4.9 s |
| 321 | 6,340 | 58% | 50 GB | about 3.8 s |
| 48 | about 3,150 | 63–75% | 15–22 GB | about 1.4 s |

So a typical tool result costs 3–5 s of reads. The reference took 14 s for the 1,731-token turn ([trace](../../smoke/trace_routes.py) log on the Mac, `logs/trace-tagrle-codec.log`). Even a 48-token turn reads faster than decoding it one token at a time (about 2.5 s), so prefill should take every prompt of more than a few tokens.

## Status

**Phase A works and is exact** ([log](../logs/prefill-phaseA-20261110.txt)). `dsn_engine_prefill` feeds up to 1,024 tokens layer by layer. Each row's logits and the state it leaves are bit-identical to decoding the tokens one at a time: `decode160` with 32 tokens prefilled (0 of 152 logits hashes differ), `decode700p600` with 100 (0 of 100), `long1200` with 1,024 (0 of 1,200). `dsn_run --prefill N` tests it.

- **How:** the forward's layer is split into `layer_front` (up to the routers) and `layer_back` (after the experts), which decoding calls in the same order as before. Prefill keeps every row's streams, ffn mixes, top-k and candidate mask in its own buffers. It copies each block of 8 rows in and out around `layer_front`, then runs the layer's MoE once over all rows (`pf_moe`). The experts run through `gather_rows4`, 4 rows per weight read, checked bit for bit in `dsn_batch_test`.
- **Speed:** 1,024 tokens of `long1200` from a cold cache take 25.3 s, about 41 tok/s, against about 66 s token by token. The GPU is busy 15.1 s (about 0.37 ms per token and layer), reads wait 5.7 s after starting as each block routes (`pf_fetch`; 15.9 s when started after all blocks), and about 4.5 s goes to syncing after every block, since the CPU writes each block's window keys and positions while encoding.
- **Bounded replay** (`keep`, `--prefill-keep 140`) is built and **measurably lossy**: on the 176 steps decoded after a 1,024-token prefill, KL 0.023 against the exact prefill (max 1.06), the same top token at 165 of 176, NLL 1.212 against 1.151; on the 140 replayed rows, KL 0.056. That is about the cost of the no-wait mode keeping 85% of the routing weight, for 20% less time (20.3 s): the decoder layers need fewer reads and less GPU, but reads and syncs dominate. So prefill stays exact by default.

**Where the time goes now** (same log): the layers' fronts 12.6 s, the MoE 12.0 s (5.8 s of it waiting for reads), the backs 0.1 s. Pipelining the blocks (two halves of the CPU-written values, so block i + 1 is encoded while block i runs) stayed exact but gained nothing: the syncs weren't the cost. Per kernel, a 256-token prefill spends most in per-row work: the routed experts (4.3 ms per token), `wo_a`'s grouped matvec per row (1.9), the shared expert (2.2), `hc_mix` (1.7), `attn_core` (2.1).

**Phase B, first kernels.** `qmm_mxfp8_bf16` and `gather_qmm_mxfp4_bf16` (32 × 32 tiles on `simdgroup_matrix`) agree with the one-row kernel to rounding, and are about 4 times faster on dense weights at 512 rows (`wq_b`: 4.1 ms against 16.1). `prefill_fast` routes the MoE through them: KL 0.025 against the exact prefill, but no faster, since at 1,024 tokens an expert gets about 25 rows per layer, one partly filled tile, where these kernels are no faster than 4 rows at a time. bf16 tiles with 64-wide K steps gave only 2–8%. **The M5's matrix units** ([metal/nax.metal](../metal/nax.metal), MetalPerformancePrimitives' `matmul2d`, used when Metal 4 compiles it) are about twice as fast again: `wq_b` at 512 rows in 1.86 ms, about 23 TFLOPS; one expert's `w1` on 48 rows in 0.13 ms against 0.24 one row at a time. With them `prefill_fast` takes 22.6 s for 1,024 tokens against 24.9 exact (KL 0.024). The front now runs its per-row ops over all rows at once (the kernels take row strides; attention still goes block by block): GPU time 12.8 s exact and 10.2 s fast, down from 15.1 and 12.4. But from a cold cache the reads, about 16 s for 1,024 tokens, now set the pace, and the faster front hides less of them, so the wall time stays near 25 s exact and 22.6 s fast. With a warm cache, as in agent turns, the GPU savings should show; reads ahead of the next layer and the second drive are the levers for cold prompts. **Attention split** ([log](../logs/prefill-split-20261111.txt)): with `prefill_fast`, attention's projections run once over all rows on the matrix units (`pf_attn_pre`), and its output side (`wo_a` as 8 group matmuls, `wo_b`) per routed stretch (`pf_attn_post`); each block of 8 rows runs only its core, compression and indexer. Cold, 1,024 tokens: GPU 8.0 s against 11.5 exact, but 22.9 s against 25.2 wall, since the reads set the pace. In the realistic session: prefill 163.6 s against 183.2 exact, KL 0.021 and the same reply NLL; big turns now spend about half their time waiting on reads. So the next lever was reads ahead of the next layer. **Read-ahead** (`prefill_ahead`, [log](../logs/prefill-ahead-20261111.txt)): after each routed stretch of layer l, layer l + 1's router runs on the same rows, and the experts it picks are read as guesses behind the demand reads. It changes no arithmetic (exact stays bit-identical). It guesses well: cold, demand misses fall from about 11,400 to 1,450 per 1,024 tokens, and about 7% of guesses go unused. Cold 1,024 tokens: 22.8 s exact (25.2), 21.7 s fast (22.9), against about 16 s of reads. The realistic session's prefill: 151.6 s fast (54 tok/s). The library (`dsnative.c`) turns it on, together with `prefill_fast`.

A cold 1,024-token prefill reads about 214 GB; the session's turns, with a warm cache, need 15–63 GB.

**Reading less** ([log](../logs/prefill-reads-20261111.txt)). Measured by turn, a 1,731-token tool result read 302 GB, not the 60 GB the union predicted, and the drive was busy 85% of the turn. Each 1,024-row chunk scans all 40 layers, and a chunk's layers read more records than the cache's 5,423 slots. So the next chunk, and the reply after, found nothing cached. Four changes, with outputs unchanged:

- **Chunks hold 2,048 rows** (`DSN_PF_ROWS`, up to 4,096; about 0.56 MB of working buffers per row), so most tool results are one chunk.
- **Read-ahead needs 3 votes** (`DSN_PF_VOTES`): an expert of the next layer is read ahead once 3 rows guessed it. Over many rows the wrong guesses name nearly every expert, each by few rows. At 3 votes, 92% of the guesses read are used.
- **Prefill's records stay cold** (`DSN_PF_COLD=0` turns it off): after a layer's MoE, the records it read go to the cold end of the cache. The next layers' reads then replace them, and what decoding last used stays.
- **A claim takes an empty slot first,** so cold records aren't replaced while the cache has room.
- **A long prompt runs each layer over all its rows** before the next layer, in chunks of 2,048 rows: a span of up to 8,192 rows (`DSN_PF_SPAN`). Each expert is then read once for the span, not once per chunk. What a row carries between layers (its streams, ffn mixes, top-k and candidate mask, about 178 KB) sits in buffers allocated for the span and freed after it. The first 6,144 tokens of `long20k` from a cold cache: 52.3 s and 267 GB read, against 62.4 s and 556 GB chunk by chunk.

That turn now takes 14.7 s (118 tok/s) and reads 98 GB. The realistic session's prefill takes 92.6 s against 151.6, and its decoding 299.3 s against 310.2. Big turns are GPU-bound again. Per token, with each dispatch timed alone: attention's core 2.0 ms (row by row), attention's output projections 1.5, the routed experts 1.2, Engram's projection 0.7 (one 157 MB matvec per row).

**Fuller dispatches.** Attention's core then got a row dimension: one dispatch runs a block's rows, where a row alone left most of the GPU idle. And with the projections run outside the block (`prefill_fast`), a block holds 32 rows where it held 8, a quarter of the sync points. The 1,731-token turn takes 12.2 s (142 tok/s), a 6,144-token prompt from a cold cache 40.9 s (150 tok/s), and the realistic session's prefill 86.1 s. Each row's arithmetic is unchanged: the session slice's logits match the 8-row-block run at every step.

## The plan, in phases

### Phase A: a layer-major prefill from today's kernels (exact)

A new driver, `dsn_engine_prefill(e, tokens, n)`:

- **For each encoder layer, all n tokens:**
  - Engram, hc and norms over all rows.
  - Attention row by row, in groups of up to 8, exactly as the batched forward does: the compressor, indexer and window update stay in token order.
  - The router for all rows, then the MoE **expert by expert**: each expert's record is read once, and its tokens run through it in groups of 8.
- **Then layers 21–39 for the last 140 tokens only**, as a batched forward over those rows.

Kernels: the dense matvecs already have bit-identical 8-row versions. The experts need one new kernel, a gather that runs up to 8 rows of the same expert per weight read, bit-identical per row as `qmv_rows` is for dense.

Check: with bounded replay off, the state and logits must be **bit-identical to decoding the prompt token by token**. That's the same rule the batched forward meets. With it on, compare against the reference's prefill of the same prompt: `sess-tagrle` holds the reference's state after prefilling its first turn (1,794 tokens).

Expected speed, per token and encoder layer: `attn_core` about 84 µs and the small kernels about 75 µs, since both run once per row (measured, [gpu-trims log](../logs/gpu-trims-20261110.txt)); the dense weights about 40 µs and the experts about 30 µs, read once per 8 rows. That's about 230 µs, or about 5 ms per token over 21 layers: about 200 tok/s before reads. Not fast, but correct. It builds the whole driver, and it is the baseline Phase B is checked against.

### Phase B: matmul kernels (fast, not bit-identical)

- **Dense mxfp8 and expert mxfp4 matmuls** with simdgroup matrix tiles of 32–64 rows, as MLX's `qmm` does ([mlx-kernels.md](mlx-kernels.md)). Weights are read once per tile, and compute becomes the limit: about 16 GFLOP per token over the 21 encoder layers (about 7 dense and 9 for the experts), so about 1 ms per token at 15–25 TFLOPS.
- **Attention for many queries at once:** the window and compressed keys loaded once per block of queries.
- **The indexer's scores as a matmul** over a block of queries, as the reference does (`_index_block`).

These change summation order. So Phase B is checked against Phase A by KL and top-token agreement against the noise floor, the same way the reference was checked against itself.

Expected: compute about 1 ms per token, so prefill becomes read-bound: up to about 12 s per prompt for the experts no cache holds, plus about 1 s per 1,000 tokens.

### Phase C: reads for prefill

- **Cache policy across chunks (built; see Status, "Reading less").** A long prompt scanned the layers chunk after chunk, and LRU evicted everything before it was used again. Now each layer runs over the whole span, and prefill's records stay cold.
- **Reads ahead (built: `prefill_ahead`):** layer l + 1's experts are read while layer l computes, guessed by layer l + 1's router on layer l's rows.
- **Span size:** a span reads each expert once for all its tokens. A row carries about 178 KB between layers, most of it the candidate mask (131 KB); a mask of blocks, not positions, would let spans grow past 8,192 rows.
- **The second drive:** prefill is where striping helps most.

### Phase D: serving

Two routes:

- **dsnative as a library** (`libdsnative.dylib`) called from dsserve through `ctypes`. This keeps dsserve's encoding, tools, grammar, sampling and sandbox as they are. The engine needs a small API: open, prefill, step (with logits), snapshot and restore for prefix reuse, close.
- **A C server** modeled on ds4's. That's more work, and it duplicates dsserve's features.

The library route looks better. Decide when Phase A works.

## First steps

1. **Measure the real expert union** per layer for prompt chunks of 100–5,000 tokens, from the session's routing, together with the 95 GiB cache's hit rate. That gives the read cost a prefill actually pays, which sets the targets for B and C.
2. **The 8-row expert gather kernel,** checked bit for bit against one row at a time, as `dsn_batch_test` checks the dense ones.
3. **The layer-major driver,** first with bounded replay off: prefill `decode160`'s 8 prompt tokens, or a few hundred tokens of `long1200`, and compare with decoding them token by token.
4. **Bounded replay,** checked against the reference's prefilled state of `sess-tagrle`'s first turn.

## Open questions

- How much of the 152 GB does a typical tool result really need, given skewed routing and the cache?
- What does bounded replay cost in quality on long prompts? It can be measured with Phase A by comparing replay on and off.
- Does Engram need the whole prompt's n-gram hashes before the first chunk? It hashes from tokens only, so yes, and that is cheap.
- How should DSpark's draft windows be seeded after a prefill? The reference seeds them from the replayed rows' hidden states (`want_hidden`).
