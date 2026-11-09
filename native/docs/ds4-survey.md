# ds4: how it runs DeepSeek V4.1 Flash on Metal

Raw notes from a read-only survey of ds4 at commit `b3f5018` (2026-11-03, MIT), pinned in [SHA256SUMS](../../SHA256SUMS). Nothing was built or run. Paths are relative to `reference/src/ds4-b3f50180ec2c7324892be1f50bc83555ccb8d5e7/`. [ARCHITECTURE.md](../ARCHITECTURE.md) draws the conclusions.

## Model shape

`ds4.c:640-675`: 40 layers, n_embd 5120, 384 experts with top-6 plus 1 shared, n_ff_exp 2304, n_hc 4, 20 Sinkhorn iterations, SWA 128, indexer top-k 512. Compression ratio is 0 for layers 0–1, 2 below layer 20, and 1 from layer 20 (`ds4.c:1471`). Index-source layers are 2, 8, 14, 20, 24, 28, 32, 36 (`ds4.c:1483`). Engram runs on layers 1 and 14 (`ds4.c:1487`).

ds4's own V4.1 GGUF ships routed experts as OCP MXFP4, plus 189 GiB of Engram tables read from disk (`docs/MODELS.md:54-64`).

## Decode forward

- **Per token:** `ds41_graph_step` (`ds4.c:43320-43438`) hashes tokens for Engram, starts the Engram row reads, embeds, loops the layers through `ds41_graph_layer` (`ds4.c:43115`), then runs the head in `ds41_graph_encode_logits` (`ds4.c:42494`).
- **Layer:** `ds41_graph_before_moe` (`ds4.c:42736`), `ds41_moe`, `ds41_graph_after_moe` (`ds4.c:43097`).
- **Engram:** a matmul, then `kernel_dsv41_engram_add` (`metal/dsv41.metal:318`).
- **HC mix and Sinkhorn:** `ds41_hc_mix` (`ds4.c:41782`). The preferred path is one fused `kernel_dsv41_hc_block_input` (`metal/dsv4_hc.metal:1493`). The expand uses `kernel_dsv4_hc_expand4*` (`dsv4_hc.metal:710,755`). When resident, the work is deferred into `kernel_dsv41_deferred_collapse` and `kernel_dsv41_query_deferred_hc` (`metal/dsv41.metal:657,785`).
- **Attention:** `ds41_attention` (`ds4.c:42115`).
  - Projection (`ds4.c:42071`): paired Q8 q_a/kv matvec, `kernel_dsv41_norm_pair`, then q_b with RoPE folded in. The new KV row goes into a 128-slot window as FP8.
  - Indexer on index-source layers (`ds4.c:42022-42062`): q projection, `rope_quantize` to FP4, index weights, scoring, top-k (`ds4.c:41985`). From layer 20, a block-candidate prefilter (`ds4.c:41965`).
  - The attention itself, `ds4_gpu_dsv41_attention_decode` (`ds4_metal.m:32516`), is gathered flash attention over the window plus the selected compressed rows: `kernel_dsv41_flash_kv_stage` (`metal/cpy.metal:278`), `kernel_flash_attn_ext_vec_f16_dk512_dv512`, `kernel_dsv41_flash_attn_vec_reduce_heads` (`dsv41.metal:830`).
- **MoE:** `ds41_moe_partial` (`ds4.c:42289`).
  - The router matvec, then `kernel_dsv41_router_one` for probabilities, biased top-k and normalization in one dispatch (`dsv41.metal:55`).
  - The shared expert: fused Q8 SwiGLU, then down, which can fuse into the expand (`ds4.c:43104`).
  - Routed experts: `ds4_gpu_routed_moe_one_tensor` (`ds4_metal.m:42210`), two kernels, pair-SwiGLU and sum6.
- **Dispatches per layer:** not documented. The survey estimated 15–25 from the host calls.

## Command buffers and syncs

- **Resident:** the whole token goes into one command stream. `ds4_gpu_flush_commands` commits without waiting after layer 0 and then every 2 layers (`DS4_METAL_V41_DECODE_FLUSH_LAYERS`, `ds4.c:43310-43318, 43405-43414`; flush at `ds4_metal.m:9729`). One drain at layer 39, with the head encoded first, then a logits read: **one sync per token.**
- **Streaming MXFP4:** expert ids reach the CPU by ending the batch with a commit and wait, reading `selected`, and starting a new batch (`ds4_metal.m:43400-43436`). That's **about one full sync per layer.** A shared-event variant exists (`ds4_metal.m:11816`) but only for Q4, behind an environment variable (`:42965`). Several resident fast paths are off while streaming: deferred HC, concurrent FFN, the RoPE table (`ds4.c:41792, 42367, 43358`).

## SSD streaming

- `ds4_ssd.c` only plans budgets and parses arguments (`ds4_ssd.c:108-140`). The logic lives in `ds4_metal.m`.
- **Reads:** `pread` on a plain `O_RDONLY` fd, with no `F_NOCACHE`. The model is also `mmap`ed `MAP_SHARED` (`ds4.c:2957-2980`). `F_RDADVISE` is issued per expert before reading (`ds4_metal.m:13641-13673`). Engram fds do use `F_NOCACHE` with `F_RDAHEAD 0` (`ds4_engram.c:110`, `ds4.c:2932`), and Engram reads overlap layer 0's encoding (`ds4.c:43326-43339`).
- **Threads:** a persistent pool, 9 by default, up to 18 (`ds4_metal.m:13760-13770, 13913`).
- **Cache:** a `[layer][expert]` table of slab-backed buffers (`ds4_metal.m:999-1045`). Eviction takes the lowest route hotness, ties to the oldest use, skipping in-flight and selected entries (`:15796-15862`). Hotness halves every 16 tokens (`:1008`, `:14697-14727`).
- **Misses:** for MXFP4, misses load synchronously after the id readback (`:43644`). The resident-first split exists only for IQ2 (`:43305-43311, 43615`). **No overlap of misses with compute for V4.1.**
- **Prediction:** none for DeepSeek. Next-layer prefetch is GLM-only (`:17757`, `:43365`). Startup hotlists exist for V4 Flash, V4 Pro and GLM, not V4.1 (`ds4.c:23020-23031`). Prefill seeds the cache from the prompt's routing counts (`ds4.c:43442`).

## MXFP4 kernels and layout

- Routed kernels cover IQ2_XXS, Q2_K, Q4_K, Q5_K, Q6_K and MXFP4 (`metal/moe.metal`). The streaming MXFP4 path is `kernel_mul_mv_slots6_mxfp4_pair_swiglu_f32` (`moe.metal:5153`) and `kernel_mul_mv_slots6_mxfp4_sum6_f32` (`:7003`), taking six per-expert buffer pointers (`ds4_metal.m:42911-42923`).
- **Layout:** `struct block_mxfp4 { uchar e; uchar qs[16]; }`, 17 bytes per 32 values, scale interleaved (`moe.metal:412-415`). The low nibble of `qs[i]` is element i and the high nibble is element i+16 (`moe.metal:2424-2431`).
- **Against MLX's layout:** the values mean the same (E2M1, E8M0 as 2^(e−127), e=0 as 2^−127, `moe.metal:19-27`), but MLX keeps scales in a separate array and packs 8 consecutive elements per uint32. Reading our build needs a repack or a kernel variant.

## DSpark

Up to 5 drafts, verify width 6 (`ds4_deepseek41_dspark.h:5-7`). `ds41_dspark_verify` (`:352-433`) saves the window slots and pooling carries it will overwrite, runs all rows in one `ds41_graph_step_batch` (`ds4.c:44232`), and reads all logits. `ds41_dspark_commit` (`:435-469`) restores rejected slots: a state repair, as in our `DEEPINFER_NO_REFEED`. The docs say DSpark works with streaming and "can still be slower than ordinary decoding" (`docs/SPECULATIVE_DECODING.md:54-78`).

## Measured numbers

- V4 Flash Q2 on M5 Max, resident (`docs/PERFORMANCE.md:44-47`): 39.35 tok/s decode at 2K context, 34.36 at 32K.
- Streaming on M5 Max (`docs/SSD_STREAMING.md:96-103`): "DeepSeek Flash Vision Exp MXFP4, 145.26 GiB", 11.9 / 19.3 tok/s, with an 86.2 GiB expert cache.
- No V4.1 decode figure on M5 Max anywhere in `docs/`. V4.1 Q4 fully resident on an M3 Ultra, 512 GB: 18.11–18.69 tok/s at 4K–32K (`QA_BEFORE_RELEASES.md:1787-1797`).

## Build

`docs/METAL.md:7-11` asks only for the command-line developer tools. Shaders compile at runtime from `metal/*.metal` through `newLibraryWithSource` (`ds4_metal.m:4875-4930, 7080`). V4.1 needs `--power 100` (`docs/METAL.md:70-71`).

## Licenses

Engine code is MIT. `licenses/Apache-2.0.txt` covers embedded eval data (MMLU-Pro, OlympiadBench, LiveBench; NIST Juliet is CC0), not code (`EVAL_DATA.md:12-17, 46-48`). `third_party/iris` is MIT.
