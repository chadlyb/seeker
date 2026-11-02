# Decode speed: an outside reading of the profile, and ideas

*Written 2026-11-01 by Claude (Fable 5.1) from the repository alone. No experiment here was run. Each claim carries a tag: [code] means it follows from reading the runtime, [log] from a file in `smoke/logs/`, [estimate] from arithmetic on those two, and [memory] from what I remember of MLX and Metal, which can be wrong.*

Paths below are relative to the repository root. `model.py`, `ops.py`, `store.py`, `engine.py` and `dspark.py` live under `reference/src/DeepInfer-Mac-a4df33c552591f4562e9d584f4faff641697b58a/deepinfer_mac/`.

## 1. Summary

- A decode token moves about 13 GB through memory. At the bandwidth the expert kernels reach, that is a floor of about 23 ms. Compute takes 55 ms with the Sinkhorn kernel, so about 32 ms is overhead, not math. The overhead is three things in about equal parts: the GPU sits idle while Python builds the next layer's graph, the per-kernel cost of about 7,500 small kernels, and sync round trips.
- The forced-evaluation profile overstates every part by about 0.16 ms per eval it adds. After that correction, `hc_pre`, `hc_post` and `attn_ring` cost nothing, and the expert math sits near its bandwidth floor. The excess is in attention and the shared path, and most of it is kernel count, not slow kernels.
- Two cheap, exact changes should give 5 to 7 ms: start the GPU on each layer's experts with `mx.async_eval` even when every expert is a hit, and stop evaluating inside the indexer during decode.
- The largest lever is speculative decoding, which lost for implementation reasons, not machine reasons. A batched forward runs through the prefill path, with one quantized matmul per expert and extra blocking evals, and a partial accept re-runs a whole forward. Fix those and a round of 3 tokens should cost about 150 ms against about 300 ms today, with the SSD latency amortized across the batch. I expect 15 to 20 tok/s on real decode, from 11 today.
- Bit-exactness is the wrong bar. The model is chaotic at the ULP level: your own batched-versus-single and kernel-versus-op-by-op comparisons move individual cases by 0.1 to 0.3 nats while the mean stays within noise. Judge kernels by paired NLL against the noise floor you are measuring now, and the design space opens up.

## 2. Where the time goes

### 2.1 The bytes a token must move

| Part | Bytes per token | Source |
|---|---:|---|
| Dense weights, mxfp8, 40 layers | about 7.7 GB | the reference's `docs/architecture.md` [code]; our dense weights are also mxfp8 (PAPER.md section 1) |
| Output head, 8-bit | about 0.7 GB | same |
| Router gates, kept in fp32 | about 0.3 GB | `model.py:587` casts `gate_w` to fp32: 384 x 5120 x 4 bytes x 40 layers [code] |
| Routed experts, 240 x 18.8 MB | 4.5 GB | PAPER.md section 5 |
| KV, Engram rows, activations | under 0.1 GB | [estimate] |
| **Total** | **about 13.2 GB** | |

What bandwidth do we get? `bench-qmm.log` times 6 experts in 0.331 ms, and that figure includes one eval round trip of about 0.13 ms (`profile-compute-8k-1.log`, `sync_cost`). The 48-row case draws 48 slots from 64 with replacement, so about 34 are distinct: 640 MB in about 1.33 ms. Both give about 500 to 550 GB/s [estimate]. So the floor for one token is **about 23 to 26 ms**, or about 40 tok/s. ds4 reports 39 tok/s on a smaller build of the older model on the same machine (PERFORMANCE.md), which says a runtime can get close to this floor.

Compute today is 55 ms with the Sinkhorn kernel (`profile-compute-kernel.log`). The gap to the floor, about 30 ms, is where the ideas below live.

### 2.2 What a sync costs, and what a kernel costs

Three calibration points from the logs:

1. **One eval round trip is about 130 us** (`sync_cost.small_job_us`). An eval of nothing is 0.1 us, so the cost is the Metal commit and completion, not Python.
2. **One added eval in the forced pass costs about 0.16 ms.** The forced pass runs 480 evals against the native pass's 48 (80 each for `hc_mixes`, `hc_pre`, `hc_post`, 40 each for six other parts), and takes 131.6 ms against 63.2 (`profile-compute-8k-1.log`). That is 68.4 ms over 432 added evals.
3. **One tiny kernel costs about 1.2 us.** The op-by-op Sinkhorn in `ops.py:152-164` runs 20 iterations of two reductions and two divides. `mx.compile` fuses elementwise chains but every reduction is its own kernel [memory], so each call is about 85 kernels and the kernel version is about 6. Removing about 80 kernels on 80 calls per token removed about 6,400 kernels and saved 7.9 ms (63.2 to 55.3 in `sweep-compute.log`). That is 1.2 us each. The `MLX_MAX_OPS_PER_BUFFER` runs agree: 1000 ops per buffer cost 6 ms more than the default, which means encoding is CPU work that the default's small buffers overlap with GPU execution, and a huge buffer serializes it [log, memory].

So the Sinkhorn fix did not remove math. It removed 6,400 dispatches whose arithmetic was microseconds.

### 2.3 Kernel count per layer

Counting from the code, with `mx.compile`'s fusion rule (elementwise fuses, every reduction, matmul, gather, concatenate, sort and cast to a new buffer is its own kernel) [memory]:

| Part of one layer | Kernels (estimate) | Why |
|---|---:|---|
| `act_quant`, about 12 calls | about 70 | each is abs-max reduce, scale bits, divide and clip, `to_fp8`, `from_fp8`, multiply: about 6 kernels (`ops.py:49-57`). Called by every mxfp8 `Linear` (`model.py:117-118`), plus explicit calls |
| `rms_norm`, about 5 calls | about 15 | square, mean, scale and cast (`ops.py:84-88`) |
| `rope_tail`, 4 calls | about 16 | slice, stack, concatenate, plus the rotation (`ops.py:120-136`) |
| `cos_sin` | 3 | `ops.py:114-117`, recomputed every layer |
| `hc_mixes` x2 with the kernel | 12 | |
| `hc_pre`, `hc_post` x2 each | about 12 | |
| attention matmuls, softmax, gathers, concatenates, swapaxes copies | about 25 | `model.py:456-468`, `494`, `518-523`, `532` |
| routing: gate matmul, logaddexp, argpartition, take, normalize | about 8 | `model.py:594-598` |
| shared expert and routed experts: 3 + 3 matmuls, swiglu, sums | about 15 | `model.py:601`, `220-226` |
| **Per layer** | **about 180** | |
| **Per token** | **about 7,500** | plus the indexer at 8 layers and Engram at 2 |

Before the Sinkhorn kernel the count was about 14,000. At 1.2 us each, the remaining kernels cost **about 9 ms** of a token. `act_quant` alone is about 2,800 kernels, the largest single contributor, and two of the twelve calls per layer are redundant: `_route_shared` quantizes `x` once for `xq` (`model.py:600`) and then `w1(x)` and `w3(x)` each quantize it again inside `Linear.__call__` (`model.py:601`, `117-118`). `act_quant` is idempotent, so passing `xq` is exact.

I have not verified this count with a Metal capture. If Xcode is on the Mac, `mx.metal.start_capture` around one `forward` and a look at the GPU timeline in Xcode would replace this estimate with the real kernel list and per-kernel durations [memory]. That single measurement would settle most of section 2.

### 2.4 The sync pattern, layer by layer

MLX is lazy. Nothing runs on the GPU until an eval, an `async_eval`, or a host read like `np.array` [code, memory]. That shapes each layer like this, reading `MoE.__call__` (`model.py:693-718`), `_slab_moe` (`634-659`) and `_experts_into` (`661-682`):

1. `np.array(idx)` at `model.py:715` returns. The GPU is now idle.
2. Python builds the expert graph: `np.unique`, `prefetch`, six `resident` checks, `get_slots` with its locks, `np.isin`, `argsort`, three `mx.array` copies, two gathers, the compiled `_slab_ffn` call. About 0.08 ms [estimate from `profile-fp4full-c90.log`'s cProfile, where everything except `numpy.array` and `_index_block` sums to about 7.5 ms per token].
3. If there were misses, `mx.async_eval(y)` runs after the hits group (`model.py:658`) and the GPU starts. **If every expert was a hit, nothing starts.** In the all-in-memory profile that is every layer. In real decode it is about 60% of layers (about 0.5 misses per layer, so e^-0.5).
4. Python builds the rest: `hc_post`, next layer's `hc_mixes`, `hc_pre`, `rms_norm`, attention (including the numpy window arithmetic at `model.py:489-493` and the ring update at `528-534`), `hc_post`, `hc_mixes`, `hc_pre`, `rms_norm`, `_route_shared`, the `SPEC_K` gate. About 0.11 ms. The GPU is still idle.
5. `np.array(idx)` for the new layer. MLX now encodes about 180 kernels, committing every few ops so the GPU starts while the rest is encoded [memory, and the ops-per-buffer result]. The GPU runs about 1.1 ms. The host waits.
6. Completion costs about 0.13 ms of round trip.

Per layer: 0.19 ms of host build with the GPU idle, 1.1 ms of GPU, 0.13 ms of round trip. Times 40 is 57 ms, which is what the kernel run measures as 55 ms. The GPU utilization of 74 to 79% (PERFORMANCE.md) agrees: 21 to 26% of 55 to 64 ms is 13 to 16 ms, which is 40 x 0.19 plus 48 x 0.13.

The eight `mx.eval` calls in `_index_block` (`model.py:444`) add eight round trips in the middle of a layer, and after each one Python goes on building with the GPU idle again. They are there to bound the `[rows, heads, T]` score tensor during prefill (`model.py:333`, `407-408`). In decode there is one row, so the eval buys nothing.

### 2.5 Correcting the forced attribution

Subtract 0.16 ms per eval from the forced figures in `profile-compute-8k-1.log`:

| Part | Forced eval ms | Evals | Corrected ms | Bandwidth floor | Note |
|---|---:|---:|---:|---:|---|
| `hc_mixes` | 29.2 | 80 | 16.4 | about 0.3 | the op-by-op version also paid about 0.1 ms per eval to encode 85 kernels, so its real cost was about 8 ms, which is what the kernel saved |
| `attn_core` | 18.3 | 40 | 11.9 | about 5.5 | wo_a and wo_b are 75 MB per layer |
| `experts` | 15.4 | 40 | 9.0 | 8.2 | near the floor |
| `attn_proj` | 14.2 | 40 | 7.8 | 3.6 | wq_a, wq_b, wkv about 51 MB per layer |
| `route_shared` | 12.8 | 40 | 6.4 | 3.0 | shared expert 35 MB, gate 8 MB |
| `hc_post` | 11.4 | 80 | about 0 | | |
| `hc_pre` | 10.5 | 80 | about 0 | | |
| `attn_ring` | 5.4 | 40 | about 0 | | |
| `head` | 1.35 | 1 | 1.2 | 1.2 | at the floor |
| `engram` | 1.06 | 2 | 0.7 | 0.6 | at the floor |

The sum of the corrected column is about 54 ms, which matches the native wait of 54.6 ms. So the attribution misled in two ways. It said `hc_pre`, `hc_post` and `attn_ring` cost 27 ms together, and they cost about nothing. And it said `hc_mixes` cost 29 ms, when its true cost was 8 ms of dispatch for arithmetic worth microseconds. What remains above the floor, about 15 ms across attention and the shared path, is mostly kernel count and the tails of small kernels, not any one slow operation.

### 2.6 Real decode: 101 ms against 63

`profile-hc-base-a.log` gives 101 ms per token in decode, 68 ms in `replay-compute`, 26.9 ms blocked on reads, 19.7 misses, GPU utilization 60%. The 33 ms gap splits as about 27 ms blocked plus about 6 ms of two-group expert graphs and cache bookkeeping.

The blocked time per miss is about 1.35 ms. `profile-bench-io.log` reads 13.8 MB records in 1.2 ms on one thread, so an 18.8 MB FP4 record takes about 1.6 ms on one thread and about 1.35 ms at the two-thread rate of 14 GB/s. The hits group's compute, about 0.25 ms, overlaps the read. So each miss costs about its full read time, and misses in the same layer run in parallel on the 8 IO threads. That last fact matters for speculative decoding: a layer with 2 misses waits about as long as a layer with 1.

Speculation at `SPEC_K = 3` (`model.py:708-713`) reads about 10 records per token (0.187 GB) and lands 1.8 useful hits. Turning it off raises misses from 19.7 to about 24 (the `catch-up` phase runs with `SPEC_K = 0`, `profile_decode.py:183`), so it saves about 4 misses, or about 5 ms, at an 18% precision. The predictor is the next layer's gate on this layer's FFN input. That is one full layer stale.

### 2.7 Why a batch costs so much, and why DSpark lost

`batch-vs-single.log`: 72 ms per token alone, 52.6 per token in a batch of 4, 43.4 in a batch of 6. A batch of 4 costs 210 ms for work whose floor is 72 plus three more tokens' experts, about 21 ms. Reading `_slab_moe` and `_experts_into` for `x.shape[0] > 1`:

- Experts go through `_per_expert_ffn` (`model.py:204-217`, `672-675`): one `quantized_matmul` per expert per projection, a `swiglu` and an `act_quant` per expert, then `y.at[r].add(o)`. For about 22 distinct experts that is about 250 kernels per layer against about 15 on the slab path, and each small matmul carries its own launch tail.
- Experts are split into groups of `EXPERT_BATCH = 16` (`model.py:574`, `651-652`), and every group but the last ends in a blocking `mx.eval(y)` (`model.py:658`). With 22 to 32 distinct experts that is one extra full sync per layer, 40 per forward.

Those two things explain the 140 ms, and they are the prefill path doing a job it was not written for. The slab path already handles any number of rows: `_slab_ffn` takes `[n, 1, 1, dim]` and the FP4 patch returns `y.at[r].add(o)` for `x.shape[0] > 1` (`smoke/apply_fp4_runtime.py:68`).

DSpark adds two more costs (`dspark.py:196-209`):

- On a partial accept, `st.restore(snap)` and then a **second full forward** of the accepted tokens (`dspark.py:207-208`). With 87% acceptance and 3 to 4 drafts, about 40% of rounds pay this: about 90 ms each.
- The draft samples 5 Markov-head tokens one by one, each with its own `np.array` sync (`dspark.py:124-130`): 5 round trips and 5 head-sized matmuls of 132 MB.

I checked whether the draft layers' experts miss the cache. The MTP slab is sized by byte share (`store.py:85`): 3 layers x 128 experts x 11.06 MB is 4.2% of the bytes, so about 3.8 GiB of the 90 GiB cache, or about 365 of 384 slots. Drafts rarely read. That is not the problem.

So DSpark lost at 10.5 against 11.3 tok/s (`dspark-spec-t1.log`) while accepting 87% of drafts. Its verify step costs about 210 ms where it should cost about 100, and 40% of its rounds pay a second forward.

### 2.8 The ULP question

`score-fw1017-general-hckernel.log` against `score-fw1017-general-fp4full.log`: the means are 0.2390 against 0.2418 NLL and 97.48% against 97.55% agreement, within noise. But individual cases swing: `case_095` 0.4132 against 0.1262, `case_080` 0.132 against 0.124, long `case_008` 0.377 against 0.299, `case_001` 0.549 against 0.488. The same holds for batched against single feeding (`batch-vs-single.log`): top-1 agreement 92 to 97%, max KL 0.16, while single feeding repeats exactly.

A few ULPs in the mixing weights, or a different summation order over six experts, flips top-6 routing decisions and fp8 rounding bins somewhere in 40 layers, and the output token changes a few percent of the time. The average quality does not. So:

- The batched-versus-single difference is most likely this chaos, not a bug. Both paths are "correct".
- No custom kernel will be bit-identical unless it reproduces MLX's reduction order, which is not documented. The useful bar is the one you are building now: paired NLL change within the noise floor of random ULP perturbations.
- The long-prompt result for the kernel, +0.0165 +/- 0.0115 on 9 cases, is 1.4 standard errors. The noise-floor runs will tell whether that size of swing is normal. I expect it is.

## 3. Ideas

Gains are ms per token. "Compute" means the all-in-memory 55 ms with the Sinkhorn kernel; "real" means the 91 ms decode of `profile-hc-kernel-a.log`. Effort: S is under a day, M is a few days, L is a week or more.

### 3.1 Exact: the same logits

**E1. Start the GPU as soon as the expert graph exists.** Add `mx.async_eval(y)` after `_experts_into` in `_slab_moe` even when there is one group (`model.py:653-658`). Then the GPU runs the experts and the previous `hc_post` while Python builds the next layer's front half. Mechanism: section 2.4, step 3. Gain: about 0.1 ms per layer, **3 to 5 ms compute**, a little less on real decode where 40% of layers already have the boundary. Risk: none to logits. One caveat: an `async_eval` commits a command buffer, which costs tens of microseconds [memory]; if the saving does not appear, that is why. Test: `profile_compute.py --native-only` before and after, watching `host_ms` and `sync_wait_ms`; `gpu_util` in `profile_decode.py` should rise toward 90% in `replay-compute`. Variant: also `async_eval` the attention projection output before the numpy window arithmetic at `model.py:489`; smaller gain, same test. Effort: S.

**E2. Do not eval inside the indexer during decode.** Make `model.py:444` conditional on `b1 - b0 > 1`, or on `L > 1`. Gain: 8 round trips plus the idle build after each, **1.5 to 2 ms compute and real**. Risk: none; the eval exists to bound prefill memory. Test: `syncs_per_token.mx.eval` should fall from 8 to 0 in `profile_compute.py`, with identical logits (the script checks). Effort: S.

**E3. Give speculative decoding the decode-shaped expert path, and stop re-feeding.** Three changes, in order of value:

1. For small `L` (up to 8, say), route `_experts_into` through the slab path instead of `_per_expert_ffn`, and make `_slab_moe` use the hits-and-misses grouping instead of `EXPERT_BATCH` groups with `mx.eval` between them. Expected: a 4-token forward at about 72 + 21 = about 95 ms instead of 210 [estimate]. **This is a one-hour experiment with `batch_vs_single.py`.** If the 4-token figure does not fall below about 110 ms, the rest of this item is dead.
2. Replace the re-feed on partial accept (`dspark.py:207-208`) with state surgery. The ring is functional, so `ring.kv = where(slot_position > b + acc, snapshot.kv, ring.kv)` restores exactly; `Growable` already truncates; the compressor tail needs the accepted tokens' `kv, score` rows kept from the verify pass (4 kv-source layers, a few rows each) so the pooled group can be recomputed. The accepted tokens' state is causal, so what the verify pass computed for them is exactly what a re-feed would compute. Saves about 90 ms on about 40% of rounds. Effort: M, and the fiddliest part.
3. Sample the 5 Markov tokens on the GPU in one graph (argmax when greedy, `mx.random.categorical` otherwise) instead of 5 `np.array` syncs (`dspark.py:124-130`). Saves about 1.5 ms per round.

Arithmetic for the whole bundle at 3.05 tokens per round: draft about 10 ms, verify of 4 tokens about 95 ms compute, reads for 4 tokens' misses about 50 ms with the per-layer parallelism of section 2.6, no re-feed. About 155 ms per round, **about 50 ms per token, against 91 today** [estimate, wide]. With a lower confidence threshold the rounds get longer once verification is cheap; `dspark-spec-t1-thr02.log` shows 3.4 tokens per round at 74% acceptance. Quality: speculative sampling is exact against the batched target, and the batched target differs from single feeding only at the chaos level of section 2.8. Score the result with `score_official.py` anyway; the scorer feeds tokens singly, so test the batched path with `batch_vs_single.py` first and then run a DSpark decode through the long set. Prompt-lookup drafting (basalt's `suffix-draft`) becomes attractive once verification is cheap, since code replies repeat their context and it needs no draft forward. Effort: S for step 1, M for the bundle.

**E4. Split each miss read across two threads.** `DEEPINFER_IO_SPLIT=2` exists (`store.py:66`, `128-155`) and every logged run used 1. One thread reads at 12 GB/s, two at 14 (`profile-bench-io.log`), so a record falls from about 1.6 to about 1.35 ms. Gain: 20 misses x 0.2 ms, **about 3 to 4 ms real**. Risk: none. Test: `profile_decode.py` with the env var set, compare `ssd_wait_ms`. Try 4 too; I expect no further gain because the drive is at its limit. Effort: zero.

**E5. Speculate on more next-layer experts.** `profile_decode.py --spec-k 6`. Speculative reads are issued after the demand misses land and inserted cold (`store.py:209-229`), so they cost SSD bandwidth that is otherwise idle, and they evict nothing that was used. Gain: if precision holds at 18%, about 2 more hits per token, **2 to 3 ms real**. Test: `misses` and `spec_hits` in the decode phase. Effort: zero.

**E6. A learned routing predictor for the read path.** At layer L's sync the host holds `h_L`. The current predictor is `gate_{L+1}(h_L)` at 18% precision on misses. Fit, offline from a trace, a linear map from `h_L` to layer L+1's gate logits (5120 x 384 per layer, least squares on a few hundred thousand tokens), or a small MLP. Read its top-6 that are not resident. Reads are the only thing this touches, so the logits never change. If precision reaches 60 to 70%, most of the 20 misses start one layer early, about 1.3 ms, which is about a record's read time. Gain: **up to 10 to 15 ms real**. Cost: wrong guesses read about 0.1 to 0.2 GB per token more; the drive has room (4.9 of 14 GB/s). Test: extend `trace_routes.py` to dump `h_L` and the true `idx_{L+1}` for a few hundred tokens, fit on half, measure top-6 recall on the other half. That offline test says yes or no before any runtime change. Effort: M.

**E7. Trim the host build.** Several per-layer costs repeat identical work: `mx.array(limit)` and `mx.array(eps)` allocate a fresh scalar on every call (`model.py:178`, `197`, `209`, `681`; `ops.py:81`), about 6 per layer; `cos_sin` recomputes the same tables for every layer of a rope type (`ops.py:114-117`); the window indices at `model.py:489-493` are the same for every layer once the ring is full; `_experts_into` uses dicts, `np.isin` and `argsort` where a per-slab `[layers, 384]` int32 slot table would make `rhs = table[layer][idx]` one vectorized lookup. Gain: perhaps 2 to 3 ms of the 7.5 ms host time, which E1 would otherwise partly hide, so **1 to 3 ms**. Risk: none. Test: `host_ms` in `profile_compute.py`. Effort: S.

**E8. One kernel for `act_quant`.** A `mx.fast.metal_kernel` with one thread per 32-element block: read, abs-max, power-of-two scale by the same bit trick, divide, clip, round to e4m3 with round-to-nearest-even and saturation, multiply back. Max is order-independent and every other step is elementwise, so this can be bit-identical if the rounding matches `mx.to_fp8`; a parity script over tens of millions of random and edge values settles that. Also pass `xq` to `w1` and `w3` instead of `x` (section 2.3). Gain: about 2,800 kernels fewer, **about 3 ms compute**, less under E1 because some of that encode overlaps. Effort: S to M.

**E9. Sample on the GPU in the server path.** `_plain_decode` copies 129,280 logits to the host (`engine.py:359`), then `_distribution` works in float64 with `np.exp`, `argsort` for top-p and `rng.choice` over the full vocabulary (`engine.py:76-109`). That is about 2 to 4 ms of numpy per token at temperature 1 that `profile_decode.py` never sees because it uses `argmax` [estimate]; the 10.0 against 9.7 tok/s gap between temperature 0 and 1 in QUALITY.md is of that size, though hit rates also differ. `mx.random.categorical` on the GPU and a one-int copy back removes it. Changes the random stream, not the distribution. Gain: **2 to 3 ms, server only**. Test: time `sample_lp` alone on a saved logit vector. Effort: S.

**E10. Keep the main thread on performance cores.** The main thread alternates short bursts of Python with blocking waits, which is the pattern macOS tends to schedule onto efficiency cores [memory]. Setting its QoS to user-interactive at startup (`pthread_set_qos_class_self_np` through ctypes) may speed up graph building and MLX encoding. Gain: **0 to 3 ms**, uncertain. Test: `host_ms` before and after. Effort: S.

**E11. Smaller command buffers.** 20 ops per buffer beat the default by 1 ms and 1000 lost 6 (`sweep-compute.log`). Try 5 and 10. Gain: **0 to 1.5 ms**. Effort: zero.

Not worth doing now, but exact: merging w1 and w3 into one gather_qmm (saves 80 kernels per token, needs a converter change); prefetching Engram rows at the top of `forward` (the hashes depend only on tokens, `engram.py:3-4`, but the lookup is small and mostly cached); a larger `mx.set_cache_limit` than the 1 GiB at `engine.py:231` (allocation does not show in the flat 8K-to-32K result).

### 3.2 Lossy at the ULP level: needs the noise-floor yardstick

**L1. Library kernels for norms and rope.** `mx.fast.rms_norm` for the five `rms_norm` calls per layer; the docstring at `ops.py:79-80` worries about eps 1e-20, but that eps is far below fp32 resolution for these activations, so the only difference is reduction order. `mx.fast.rope` with explicit `freqs` [memory: the argument exists in recent MLX] over the full head dimension, with zero frequency on the untouched dims, replaces the slice-rotate-concatenate of `rope_tail` with one kernel. One custom kernel each for `hc_pre` plus `rms_norm`, and for `hc_post`. Gain: about 2,200 kernels fewer, **about 2.5 ms compute**. Risk: ULP-level; score it. Effort: S to M.

**L2. One kernel for the attention core.** Scores, sink, softmax with bf16 probabilities, PV and inverse rope over 640 keys and 64 heads in one `metal_kernel`, replacing about 15 kernels including two small fp32 GEMMs that each carry a launch tail. `mx.fast.scaled_dot_product_attention` does not fit because of the sink term and the bf16 rounding of P. Gain: **2 to 4 ms compute**. Effort: M to L, and the gain is uncertain until a capture shows what those GEMMs actually cost. Do E1, E2, E8 and L1 first and re-measure.

### 3.3 Lossy in meaning: not recommended at your quality bar

`SKIP_MISS_BELOW`, routing toward resident experts, and relaxed drafting all trade output quality for reads. Basalt's numbers for the routing tricks (`D:\src\basalt\docs\precision\routing.md`) show KL mean rising from 0.07 to 0.35 on its NVFP4 pack for a small speed gain when most experts are resident. You spent the last week removing losses of that size. Leave these.

## 4. Where I would challenge the framing

- **"Compute is two-thirds, so compute is the limit."** The math is about 23 ms. The other 32 ms is the Python-to-Metal control path. That reframes the work: not faster kernels, but fewer kernels, fewer syncs, and overlap. Section 2.4's timeline is the model to design against.
- **"GPU utilization of 74 to 79% means about 50 ms of real work."** Busy is not useful. Most busy time is tiny kernels and their tails. The Sinkhorn result is the proof: 7.9 ms of "GPU time" vanished and the arithmetic was negligible.
- **"The forced profile tells us where the time goes."** It adds 0.16 ms per eval and more for kernel-heavy segments, and the per-token `by_layer` flatness at 2.93 ms is that overhead, not the layers. Use native timing with ablation instead: stub a part out (return zeros of the right shape) and read `native_ms`. The logits are wrong but the timing is right, and `profile_compute.py` already has the structure for it.
- **"DSpark loses on this machine."** It loses on this implementation. A batch of 4 costs 210 ms where the arithmetic says about 95, and 40% of rounds run a second forward. The machine's SSD latency per miss is the strongest argument *for* batching, because misses in one layer are read in parallel.
- **"The kernel isn't bit-identical, so it carries risk."** Single-token decoding is bit-identical to itself and to nothing else: a batch of 2 changes 3% of top tokens. Any change at the ULP level moves individual cases by tenths of a nat and the mean by nothing. The noise-floor runs will quantify that. Then treat the Sinkhorn kernel as done.
- **"Blind read-ahead hurt."** Blind, yes. An informed predictor (E6) is a different thing, and the drive has 9 GB/s of idle bandwidth to spend on guesses.
- **"Batches don't match single tokens" as an open question.** Worth one more test after E3 step 1, since the two paths will then share the `gather_qmm` kernels and differ only in summation order (`y + o.sum(0)` against `y.at[r].add(o)`). If agreement rises, the question closes as section 2.8 predicts.

## 5. One day

In order, each a fresh process through `run-smoke.sh`:

1. **E4, E5, E11, zero code:** `DEEPINFER_IO_SPLIT=2`, `--spec-k 6`, `MLX_MAX_OPS_PER_BUFFER=10`. Three `profile_decode.py` runs. Expected: 3 to 6 ms real.
2. **E1 and E2, ten lines:** `async_eval` after the expert graph; no indexer eval when `L == 1`. One `profile_compute.py` run with the logits check. Expected: 5 to 7 ms compute, 4 to 6 real.
3. **E3 step 1, about twenty lines:** slab path and no `EXPERT_BATCH` evals for `L <= 8`. Run `batch_vs_single.py`. The 4-token figure decides whether speculative decoding is this week's project. Expected: 210 to about 100 ms.
4. **E6's offline check:** dump `h_L` and `idx_{L+1}` in `trace_routes.py` for one trajectory, fit a linear predictor on half, report top-6 recall on the rest. An afternoon, and it decides a 10 ms question before any runtime change.
5. If time remains: E7, and the fused `act_quant` parity script for E8.

What I would not bother with: more MLX environment knobs beyond E11; a 98 GiB cache; bit-exact reproduction of MLX's reduction order in custom kernels; attention-core fusion before a capture shows what it costs; any lossy routing trick; a second cache-policy study beyond the one running, because the replay will show whether policy can beat LRU by more than a few misses per token, and I expect it to be close.

If everything in sections 3.1 and 3.2 lands, compute goes from 55 to about 40 ms, real decode from 91 to about 65 ms without speculation, and to about 45 to 55 ms with it: 18 to 22 tok/s against 11 today. The floor of section 2.1 says a native runtime could go further, to about 30 ms of compute, but that is the port in TODO.md, not a day's work.

## 6. Appendix: arithmetic I relied on

- Eval overhead: (131.6 − 63.2) / (480 − 48) = 0.158 ms per added eval. `profile-compute-8k-1.log`.
- Kernel cost: op-by-op Sinkhorn is 1 softmax, 1 sum, 1 divide, then 19 x (sum, divide, sum, divide) = 79 kernels for the iterations, plus about 6 for the sigmoid and affine parts; the kernel version keeps about 6 for the rms and matmul prefix (`smoke/hc_kernel.py:42-51`). About 80 x 80 = 6,400 removed, 7.9 ms saved, 1.2 us each.
- GPU idle: 40 layers x 0.19 ms build + 48 syncs x 0.13 ms = 13.8 ms; utilization 74 to 79% of 55 to 64 ms gives 13 to 16 ms idle.
- Record read: 13.8 MB in 1.2 ms (`profile-bench-io.log`) is 11.5 GB/s; 18.8 MB at that rate is 1.63 ms, at 14 GB/s is 1.34 ms.
- Expert bytes in a batch of 4: about 22 distinct experts per layer against 6, 16 x 18.8 MB x 40 = 12 GB, 22 ms at 550 GB/s.
- MTP slab: 3 x 128 x 11.06 MB = 4.25 GB; FP4 slab 40 x 384 x 18.84 MB = 289 GB; share 1.4% of slots by count but `store.py:85` sizes by bytes per key, 3 x 11.06 / (40 x 18.84 + 3 x 11.06) = 4.2% of 90 GiB = 3.8 GiB = 365 slots.
- Dense bandwidth floor: 8.7 GB / 550 GB/s = 15.8 ms; experts 4.5 GB / 550 GB/s = 8.2 ms.
