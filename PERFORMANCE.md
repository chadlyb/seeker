# Performance: where decode time goes

Measured on 2026-10-31 on the Mac (M5 Max, 128 GB, 1 TB internal SSD) with [profile_decode.py](smoke/profile_decode.py). Raw logs: `smoke/logs/profile-*.log`, and [sweep.sh](smoke/logs/sweep.sh) lists the runs.

## Summary

Compute is the main limit, and reads are the smaller part. At the 64 GiB cache the SWE-20 run used, a token takes 93 ms. About 64 ms is compute, and about 29 ms is the cost of reading experts.

So a perfect cache would reach about 15.5 tok/s, not more. That caps every SSD fix at about +45%.

Later work moved past that ceiling by changing compute, not reads. A one-kernel Sinkhorn, fewer syncs and a small-batch path made DSpark speculative decoding pay off. Real agent sessions now decode at about 15 tok/s ([Speed patches](#speed-patches)).

These figures use the paper's scheme. The final FP4 build at a 90 GiB cache decodes at 9.9 tok/s, or 101 ms per token, and takes 65 ms with everything in memory ([log](smoke/logs/profile-fp4full-c90.log)). So more bits barely changed compute, and reads now take about 36 ms per token. The ceiling stays near 15.5 tok/s, or about +56%. Affine 4-bit was slightly slower, at 103 ms ([log](smoke/logs/profile-final-c90.log)).

## Method

The profiler decodes 300 tokens greedily after an 8K-token prompt, and reports the last 200. It then replays the last 20 tokens from the same state, twice. A replay routes to the same experts, so the second pass has nearly all of them in memory. Its speed is the compute ceiling.

Each row is one fresh process and one run. The all-in-memory figure repeated well, at 64–65 ms across all seven processes. Treat decode differences under about 5% as noise.

## Results

| Measure at 64 GiB | Value |
|---|---|
| Decode | 10.7 tok/s, 93 ms per token |
| All in memory | 15.5 tok/s, 64 ms per token |
| Misses per token | 17 of 240 expert lookups |
| Expert reads | 4 GB/s, about 29% of the SSD's limit |
| GPU utilization, decode | 63% |
| GPU utilization, all in memory | 74–79% |

**The SSD.** Reads of whole expert records reach 14 GB/s with 2 or more threads, and 12 GB/s with one. A record takes 1.2 ms with one thread ([log](smoke/logs/profile-bench-io.log)). Bandwidth is not the limit. A layer can't finish until its misses land, so each miss costs about its read time, or about 1.7 ms in practice.

**The 64 ms of compute**, from `cProfile` on an all-in-memory replay ([log](smoke/logs/profile-clean64.log)):

- About 56 ms blocks on the GPU, in the 121 array reads per token and in the indexer.
- About 8 ms runs in Python.
- GPU utilization of 74–79% suggests about 50 ms of real GPU work. The remaining time is likely overhead from syncing with the GPU about three times per layer. This split is an estimate.

### Settings tried

| Setting | Decode tok/s | Misses per token | MLX peak |
|---|---:|---:|---:|
| 32 GiB cache | 8.7 | 36 | 44 GiB |
| **64 GiB cache (baseline)** | **10.7** | **17** | **76 GiB** |
| 90 GiB cache | 11.9 | 10 | 102 GiB |
| 64 GiB, read-ahead off (`spec-k 0`) | 11.1 | 21 | 76 GiB |
| 64 GiB, more read-ahead (`spec-k 8`) | 9.9 | 18 | 76 GiB |
| 64 GiB, OS page cache on | 10.2 | 17 | 76 GiB |
| 64 GiB, oMLX's Python and MLX 0.32.4 | 10.3 | 20 | 76 GiB |

Swap stayed flat in every run. The 90 GiB run also reached 13.1 tok/s while re-reading its own tokens. That suggests some gain as the cache warms, but it isn't a fair measure of new text.

## The backend

- **What runs:** MLX 0.32.2 on the Metal GPU, through the DeepInfer-Mac runtime. The Python comes from `~/vllm-metal/venv`, but vLLM's engine isn't involved, so its slower dense results don't apply.
- **The dense winner doesn't transfer:** oMLX's lead on dense models comes from its engine, not its MLX build. All-in-memory speed with oMLX's MLX 0.32.4 was 15.5 tok/s, the same as 0.32.2. oMLX's engine can't run this model's expert streaming.
- **M5 neural accelerators:** MLX's kernel library includes `affine_gather_qmm_rhs_nax`, covering 2-bit and larger weights. So the kernels for our format exist. Nothing here confirms that decode's small matmuls dispatch to them.
- **Neural Engine:** not used. MLX targets the GPU and CPU.

## Other people's numbers

These are self-reported, and they use different builds, so they only suggest what's possible.

| Project | Machine | Build | Decode |
|---|---|---|---|
| [ds4](https://github.com/antirez/ds4/blob/main/docs/PERFORMANCE.md) | M5 Max, 128 GB | V4 Flash Q2, about 81 GiB. This is the older, smaller model, not V4.1. | 39 tok/s at 2K context, 34 at 32K |
| [ArgoDrive](https://github.com/argonautlabsai/argodrive) | M5 Max, 128 GB | V4.1 Q4 | 10.2 on upstream ds4, 18.7 with its read changes, 22.3 on three drives |
| [patched llama.cpp](https://github.com/arnavprabhu/deepseek-v4-flash-mac) | M5 Pro, 64 GB | IQ2_XXS | About 16 tok/s |
| [mlx-node](https://github.com/mlx-node/mlx-node/pull/322) | M5 Max, 128 GB | 466 GiB GGUF | 2–3 tok/s, with a 6–24 GiB cache |

ArgoDrive at 18.7 tok/s and the M5 Pro at 16 tok/s both pass our 15.5 tok/s ceiling. [docs/argodrive-reads.md](docs/argodrive-reads.md) breaks down ArgoDrive's changes: most are already here, or are compute in a native engine. Extra drives are its one large read lever. Other runtimes may therefore compute faster than this one, though smaller builds also touch fewer bytes per token.

## Options, by expected value

1. **Raise the cache to 90 GiB.** Measured at +10%, with no quality cost and no swap. This machine is dedicated to inference, so the RAM is free to use. The GPU's limit is about 112 GiB, and 90 GiB peaks at 102 GiB.
2. **Try another runtime.** ds4 needs Command Line Tools installed, and neither of its V4.1 builds fits in the 279 GiB free: Q2 is 341 GiB and Q4 is 483 GiB. We don't have a fair quality comparison with either build yet ([QUALITY.md](QUALITY.md)).
3. **Reduce GPU syncs per layer.** Worth at most about 14 ms per token, or about +20%. This would be part of our own runtime port.
4. **Fall back to cached experts.** Keep this in reserve.
   - The runtime already has `SKIP_MISS_BELOW`, which skips a weak miss instead of substituting another expert. On the Air, `0.08` gave +19% decode, with top-1 agreement falling from 91.2% to 88.8% ([README](reference/src/DeepInfer-Mac-a4df33c552591f4562e9d584f4faff641697b58a/README.md)). Reads cost less here, so the gain would be smaller.
   - Rerouting to cached experts has more support in papers. [One preprint](https://tldr.takara.ai/p/2608.18261) reports about 80% fewer misses at up to 3.4% worse perplexity, on small models. [Another](https://arxiv.org/abs/2412.00099) reports the same kind of trade-off.
   - At 90 GiB, 80% fewer misses would give only about 14–15 tok/s. It also adds quality loss to a build that's already quantized hard.

## DSpark speculative decoding: slower on the old batch path

DSpark drafts a few tokens with three small layers, then has the full model check them in one batch. On the runtime's own batch path, it's slower than plain decoding, even though the full model accepts about 9 of every 10 checked drafts. With the small-batch path, it's faster: see [Speed patches](#speed-patches). Audit notes are in [AUDIT.md](AUDIT.md#dspark-audit).

The table below is the old path.

All runs use a 90 GiB cache, an 8K prompt and 400 tokens. Speed covers the last 300 tokens. Logs: `smoke/logs/dspark-*.log`.

| Temperature, task | Mode | Decode tok/s | Drafts accepted | Tokens per round |
|---|---|---:|---:|---:|
| 0, explain | Plain | 12.0 | | |
| 0, explain | DSpark | 11.0 | 88% | 3.3 |
| 1, explain | Plain | 11.3 | | |
| 1, explain | DSpark | 10.5 | 87% | 3.1 |
| 1, explain | DSpark, adaptive | 11.5 | 80% | 2.6 |
| 1, explain | DSpark, threshold 0.2 | 9.5 | 74% | 3.4 |
| 1, explain | DSpark, threshold 0.8 | 10.1 | 96% | 1.9 |
| 1, code | Plain | 11.3 | | |
| 1, code | DSpark | 10.1 | 93% | 4.0 |

- **Adaptive mode:** it ran only 5 speculative rounds in 400 tokens, so it settled on plain decoding. That's why it matches plain.
- **Why it loses:** a batch saves less than the draft costs. With everything in memory, a token takes 72 ms alone, 53 ms in a batch of 4, and 43 ms in a batch of 6. At about 3 tokens per round, those savings likely don't cover drafting and rollbacks. I didn't time the draft step on its own.

### Batches don't match single tokens

Greedy output with DSpark first differed from plain decoding at token 71 of 400. So on this runtime, DSpark can change the output, although its design says it shouldn't.

I fed the same 60 decoded tokens both ways ([log](smoke/logs/batch-vs-single.log)):

| Fed as | Same top token | Mean KL | Max KL |
|---|---:|---:|---:|
| Single, repeated | 100% | 0 | 0 |
| Batches of 2 | 96.7% | 0.0060 | 0.034 |
| Batches of 4 | 91.7% | 0.0063 | 0.055 |
| Batches of 6 | 96.7% | 0.0095 | 0.158 |

Single-token decoding repeats exactly, so this isn't noise between runs. The cause is unknown. ds4's docs say the same of their own paths: "Scalar, batched and tensor-parallel execution are not numerically identical." Against official API output, neither path is clearly closer ([QUALITY.md](QUALITY.md#which-is-closer-single-tokens-or-batches)).

## FP4 against affine: the math alone

[bench_qmm.py](smoke/bench_qmm.py) times MLX's quantized multiply on random weights, with no model involved. One call does what one layer's routed experts do: gate, up, the activation, then down, over a slab of 64 slots. It uses fresh random slots each time, with each mode interleaved across 12 rounds of 40 samples. [Log](smoke/logs/bench-qmm.log).

| Format | MB per expert | 1 row | 6 rows (a decode layer) | 48 rows |
|---|---:|---:|---:|---:|
| Affine 2-bit | 11.06 | 0.168 ms | 0.277 ms | 1.113 ms |
| Affine 3-bit | 15.48 | 0.171 ms | 0.306 ms | 1.296 ms |
| Affine 4-bit | 19.91 | 0.173 ms | 0.338 ms | 1.499 ms |
| **FP4 (`mxfp4`)** | **18.80** | **0.173 ms** | **0.331 ms** | **1.456 ms** |

- **FP4's kernels carry no speed penalty.** They're about 2% faster than affine 4-bit at 6 rows, and the same at 1 row.
- **Expert math is a small part of compute.** At 0.33 ms per layer across 40 layers, it comes to about 13 ms of the 65 ms per token. This suggests that most compute lies elsewhere, such as attention and shared weights, though we haven't timed those.
- **Bits cost little here.** Going from 2-bit to 4-bit adds about 2.4 ms per token across 40 layers, which fits the all-in-memory time barely changing.

**Limits:** this leaves out the runtime's activation fake-quantization, its compiled graphs and its per-layer syncs. The slab is small and random weights aren't real ones, though the math shouldn't depend on their values. FP4's speed gain in a real run would come mainly from its records being about 5.6% smaller, and that isn't measured.

## Where compute goes

Measured on 2026-11-01 with [profile_compute.py](smoke/profile_compute.py), on the final FP4 build at a 90 GiB cache, with every expert in memory. It replays 20 tokens from the same state. Logs: `smoke/logs/profile-compute-*.log`, [sweep-compute.log](smoke/logs/sweep-compute.log).

A token takes 63.2 ms, and 63.8 ms after a 32K prompt, so context barely matters. About 55 ms is spent waiting in 48 host syncs (40 for routing, 8 for the indexer). About 8.5 ms is Python building graphs.

Evaluating after each model part gives identical logits but takes 132 ms, because each eval costs about 130 us even for a trivial job. So the gross figures below overstate parts with many evals. The net column subtracts 130 us per eval, and it's an estimate.

| Part | Evals per token | Gross eval ms | Net ms, estimate |
|---|---:|---:|---:|
| hc mixes, including Sinkhorn | 80 | 29.2 | 19 |
| Attention core | 40 | 18.3 | 13 |
| Routed experts | 40 | 15.4 | 10 |
| Attention projections | 40 | 14.2 | 9 |
| Router and shared expert | 40 | 12.8 | 8 |
| hc post | 80 | 11.4 | 1 |
| hc pre | 80 | 10.5 | 0 |
| Attention ring | 40 | 5.4 | 0 |
| Head | 1 | 1.4 | 1 |
| Engram | 3 | 1.1 | 1 |

MLX buffer settings matter little. `MLX_MAX_OPS_PER_BUFFER=20` gives 62.2 ms and `1000` gives 69.2 ms. `MLX_MAX_MB_PER_BUFFER=4096` and `MLX_METAL_FAST_SYNCH=1` change nothing measurable.

### The one-kernel Sinkhorn

Each hc mix runs 20 Sinkhorn iterations on a 4x4 matrix, twice per layer. Done op by op, this is many small GPU jobs. [hc_kernel.py](smoke/hc_kernel.py) runs all of it as one Metal kernel. The server turns it on by default. Set `DEEPINFER_HC_KERNEL=` to turn it off.

| Measure | Op by op | One kernel |
|---|---:|---:|
| Compute, all in memory | 63.2 ms | 55.3 ms |
| Real decode, two fresh runs each | 9.87, 9.88 tok/s | 10.97, 10.84 tok/s |
| Short prompts: NLL, agreement | 0.2418, 97.55% | 0.2390, 97.48% |

The results aren't bit-identical. They differ by up to about 45 units in the last place on random inputs ([sinkhorn_parity.py](smoke/sinkhorn_parity.py)). So we measured how far long-prompt scores move under about one ULP of random noise:

| Build | Long-prompt NLL, four draws | Mean | Mean agreement |
|---|---|---:|---:|
| Op by op: unperturbed, then 3 noise seeds | 0.3316, 0.3230, 0.3438, 0.3422 | 0.3352 | 96.61% |
| One kernel: unperturbed, then 3 noise seeds | 0.3481, 0.3393, 0.3448, 0.3350 | 0.3418 | 96.48% |

The gap in means is 0.0066, with a standard error of about 0.0055 from the spread of four draws. So the kernel is within this test's noise, but the test can't rule out a small real cost. Short prompts show none: 0.0000 ± 0.0039 per case. We adopted it because the speed gain is measured and the quality difference isn't.

**This also resets how to read long-prompt scores.** One ULP of noise moves the 9-case NLL by about ±0.01. Earlier small differences, such as restoring the exact Engram and head (+0.012), sit inside that range.

Limits: the kernel hasn't run a coding benchmark, and the server test was a short check on a cold cache. The net-ms column and the idea that small jobs cause the cost are estimates. The kernel saved 8 ms, not the 15 ms or so the net figure suggested.

## Cache policies

[trace_routes.py](smoke/trace_routes.py) replays real agent sessions through the model and records routing. [simulate_cache.py](smoke/simulate_cache.py) replays that trace through eviction policies, at 4,893 slots (90 GiB). Sessions: `tagrle-codec` and `dagrun`, 26,000 decoded tokens in all. Raw: [simulate-cache.log](smoke/logs/simulate-cache.log), `smoke/logs/traces/`.

| Policy | Decode misses per token | Prefill misses, thousands |
|---|---:|---:|
| LRU with speculative reads (today) | 15.0, 16.0 | 51, 133 |
| Segmented LRU, 20% probation, with speculative reads | 14.2, 15.0 | 41, 102 |
| LRU, no speculation | 18.9, 20.4 | 51, 133 |
| Segmented LRU, 20% probation, no speculation | 17.8, 18.7 | 41, 102 |
| LRU-2, no speculation | 19.7, 20.7 | 39, 98 |
| Decayed count, half-life 2,000 accesses | 18.7, 20.1 | 49, 129 |
| Decayed count, half-life 20,000 accesses | 18.2, 18.7 | 40, 100 |
| Decayed count, half-life 200,000 accesses | 27.1, 26.8 | 37, 88 |
| Perfect foresight, no speculation | 7.7, 8.3 | 29, 70 |

- **The simulator is close on demand misses.** Simulated LRU totals are within 5.7% and 0.3% of the real store's. It's less close on speculation, at about 10 reads per token against about 18 in the real store, and it has no timing. So treat the speculation benefit as approximate.
- **Eviction policy is a small win.** Segmented LRU saves about 1 miss per token, or about 2 ms at about 1.8 ms per miss. It also cuts prefill misses by about a fifth.
- **Recency matters.** Long-memory counts are much worse.
- **Prediction has more room.** Perfect foresight halves misses, worth about 14 ms. No real policy reaches that.
- **Cache size has more effect than policy.** At 3,479 slots (64 GiB), LRU misses rise to 25.6 and 26.4.

## Speed patches

[docs/speed-brainstorm-fable.md](docs/speed-brainstorm-fable.md) is an independent analysis of this profile. It ran nothing, so its figures are estimates. We tested its ideas with [speed_patches.py](smoke/speed_patches.py), which turns each change on with an environment variable. The sweeps are `smoke/sweep-speed*.sh`, and their logs are `smoke/logs/speed-*.log`.

### Settings: no gain

Plain decode with the kernel on runs at 10.89 and 10.91 tok/s. None of the settings beat that ([sweep-speed1.log](smoke/logs/sweep-speed1.log)):

| Setting | tok/s, two runs |
|---|---|
| `DEEPINFER_IO_SPLIT=2` | 10.83, 10.82 |
| `DEEPINFER_IO_SPLIT=4` | 10.77, 10.76 |
| `--spec-k 6` | 10.47, 10.31 |
| `MLX_MAX_OPS_PER_BUFFER=10` | 10.81, 10.90 |
| `MLX_MAX_OPS_PER_BUFFER=20` | 10.90, 10.90 |

### Fewer syncs: +5%

- **`DEEPINFER_ASYNC_EXPERTS=1`** starts the GPU as soon as a layer's expert graph exists.
- **`DEEPINFER_NO_INDEX_EVAL=1`** skips the indexer's eval on single tokens.

Together they reach 11.45 and 11.44 tok/s, and compute drops from 54.9 to 48.8 ms. Greedy output is identical to the base. The indexer change alone changes the logits, and with both on it doesn't, which is unexplained.

### Small batches: speculative decoding now wins

`DEEPINFER_SMALL_BATCH=8` gives batches of up to 8 tokens the decode path: one `gather_qmm` over the slab, hits first, and no blocking evals. With everything in memory, the cost per token falls by about a third ([speed-batch-small.log](smoke/logs/speed-batch-small.log)):

| Batch | ms per token, old path | ms per token, new path |
|---:|---:|---:|
| 1 | 95.5 | 95.5 |
| 2 | 107 | 77.6 |
| 4 | 88.8 | 61.4 |
| 6 | 81.6 | 55.5 |

At temperature 1 with the kernel and both sync patches on, 8K prompt, 400 tokens:

| Workload | Plain | DSpark, old path | DSpark, new path |
|---|---:|---:|---:|
| Prose | 10.96, 10.82 | 8.61, 8.60 | 13.28, 13.26 |
| Code | 10.32, 10.31 | not run | 13.68, 13.68 |

Acceptance on the new path was 90% for prose and 94% for code, at 3.5 and 4.4 tokens per round. Thresholds of 0.2 and 0.3 were no better. The partial-accept re-feed is unchanged.

**Quality held.** Scoring with batches of 4 on the small path gave 0.2410 NLL and 97.34% agreement on short prompts. Four long-prompt draws averaged 0.3396 and 96.44%, within noise of single-token decoding ([score logs](smoke/logs/), `score-fw1017-*-small4*.log`). This scores the verify step, not the whole loop.

### In real agent sessions: 1.5x

The five Go tasks ran with DSpark and all three patches ([review](eval/results/custom-go/custom-deepseek-spec-r1/REVIEW.md)). Server decode rose from 9.9 to 15.3 tok/s on the hard tasks, and from 9.9 to 14.8 on the easy ones. Short prompts ran at about 17 tok/s, and prompts above 32K at about 13. All five tasks passed, and review scores matched the baseline within one point.

An overnight repeat confirmed the speed ([report](eval/results/custom-go/OVERNIGHT-2026-11-02.md)). Over all requests:
- **Baseline:** 9.93 tok/s.
- **Patches only:** 11.43 tok/s, +15%.
- **Patches and DSpark:** 15.19 and 15.85 tok/s in two runs, a further +39%.

DSpark helps most on short prompts (1.53x) and least above 40K (1.17x). Solve rates varied from 3/5 to 5/5 between runs, including two runs with identical settings, so one run per task can't separate the settings on quality.

### Expert guesses: little room left

The runtime guesses 3 of the next layer's experts and reads them once the current layer's misses land. Several ideas to make those guesses pay failed:

- **More read threads changed nothing.** With 1, 2 or 4 threads, decode stayed at about 11.5 tok/s, and 6 guesses dropped it to about 10.9 ([sweep-speed4.log](smoke/logs/sweep-speed4.log)).
- **A trained predictor lost to the runtime's own gate.** A ridge model on the hidden state caught 2.2 misses per token against the gate's 5.5 ([fit-predictor.log](smoke/logs/fit-predictor.log)).
- **Guessing further ahead cuts misses but not time.** Offline, guesses H layers ahead keep most of their accuracy ([horizon-check.log](smoke/logs/horizon-check.log)). `DEEPINFER_SPEC_HORIZON` tests this in the runtime ([sweep-speed6.log](smoke/logs/sweep-speed6.log)):

| Layers ahead | Offline: misses caught per token | Real: tok/s, two runs | Real: misses per token | Real: guesses that landed |
|---:|---:|---|---:|---:|
| 1 (today) | 5.5 | 11.38, 11.41 | 20.5 | 0.6 |
| 2 | 4.9 | 11.20, 11.30 | 17.9 | 3.0 |
| 3 | 4.4 | 10.69, 10.76 | 19.3 | 1.2 |
| 5 | 3.6 | 10.36, 10.31 | 20.7 | 0.4 |

Only 0.6 of 5.5 possible catches land in time today. Two layers ahead lands five times as many, but the extra reads compete with demand reads, so speed doesn't move.

**Guesses during batches may help a little.** The runtime makes no guesses on batched forwards, which is most of speculative decoding. `DEEPINFER_SPEC_BATCH=1` adds them, from the last token. Sampling at temperature 1 doesn't repeat exactly from run to run here, so only runs with the same output compare cleanly:

| Guesses | Steady tok/s, same output | Steady tok/s, other runs | SSD wait, ms per token |
|---|---|---|---:|
| None | 13.22, 13.11 | | 40.1, 40.8 |
| 1 layer ahead | 13.77 | 14.52 | 35.2, 31.9 |
| 2 layers ahead | 13.32 | 14.32 | 37.2, 32.3 |
| 3 layers ahead | | 13.97, 13.54 | 33.8, 36.3 |

One layer ahead gave about 4% on the same output, and cut SSD wait by 5–9 ms. A repeat with three runs each confirmed it: on code, 13.58–13.65 tok/s rose to 14.29–14.33 with identical output, about +5% ([sweep-speed7.log](smoke/logs/sweep-speed7.log), [report](eval/results/custom-go/OVERNIGHT-2026-11-02.md#spec_batch-repeat)).

### Host sampling

At temperature above 0, each DSpark round samples on the host in numpy, over the full 129,280-token vocabulary:
- The draft copies its 5 Markov rows to the host one at a time and samples each (`dspark.py:124-130`), even when the threshold keeps fewer.
- `accept()` builds the target and draft distributions in float64 for each draft (`dspark.py:237-253`).
- Each emitted token gets one more full log-softmax.

[time_sampling.py](smoke/time_sampling.py) replays that work through the runtime's own functions, with no model loaded, for a round of 4 accepted drafts. It ran twice on the Mac while the server sat idle ([log](smoke/logs/time-sampling.log)):

| `top_p` | ms per round | ms per emitted token | Largest parts |
|---:|---:|---:|---|
| 1.0 | 12.5, 12.6 | 2.5 | draft sampling 6.4, accept 3.1, draft copies 2.1 |
| 0.95 | 107.1, 106.4 | 21.3 | accept 64, draft sampling 40, both in full-vocabulary `argsort` |

A plain-decode sample costs 1.9 ms at `top_p` 1.0 and 8.7 ms at 0.95.

- **Today it costs about 4–5%.** The relay sets `top_p` 1.0 for this model ([models.json](tools/m5relay/models.json)), and the m5ctl page doesn't send it, so dsserve's default of 1.0 applies. A real round takes about 250–290 ms.
- **`top_p` below 1 is a trap.** A client that sends 0.95 adds about 21 ms per token, about a third of a token's time at 15 tok/s.
- **Limits:** random logits, and every draft accepted. A partial accept runs fewer `accept` steps. The GPU wasn't timed, since the server was live.

**`DEEPINFER_FAST_SAMPLING=1`** replaces `engine.sample_lp` and `dspark.accept` ([speed_patches.py](smoke/speed_patches.py)). It keeps the runtime's order of filters, and changes how the numbers are computed:
- **Float32 weights with float64 sums.** A float64 `exp` over the vocabulary takes 490 us, and a float32 one 127 us.
- **A smaller top-p sort.** Tokens whose weight is at most `(1 - top_p) / (2V)` of the total hold at most half of `1 - top_p` together, so the nucleus lies among the rest. Only those get sorted.
- **A two-level draw.** It sums 256-token blocks, picks a block, then runs a cumulative sum over that block alone. `rng.choice` validates and sums the whole vocabulary on every call.
- **Acceptance reads two probabilities.** It needs only `p[d]` and `q[d]` unless it rejects.

Greedy decoding and `top_k` keep the runtime's code, so greedy output is unchanged.

[sampling_parity.py](smoke/sampling_parity.py) passes ([log](smoke/logs/sampling-parity.log)):
- **Distributions:** the same support in all 48 cases, with probabilities within 2.6e-7 and logprobs within 1.1e-6 of the runtime's.
- **Draws:** 100,000 per case, at the right frequencies (max |z| 3.0), and none on a filtered token.
- **Acceptance:** the first token out of speculative sampling follows the target distribution. The fast and runtime versions give the same z-scores from the same seed, so they made the same decisions.

One behavior differs. The runtime's `accept` builds its distributions without the blacklist (BOS, pad, the image specials), so its bonus and residual draws could, rarely, emit those tokens. The fast version applies the blacklist everywhere, as plain sampling does.

Timed the same way, twice each ([log](smoke/logs/time-sampling-fast.log)):

| `top_p` | Runtime, ms per round | Fast, ms per round | Plain-decode sample, runtime → fast |
|---:|---:|---:|---:|
| 1.0 | 12.45, 12.42 | 5.02, 5.02 | 1.88 → 0.74 ms |
| 0.95 | 109.8, 109.7 | 18.8, 18.9 | 8.9 → 1.9 ms |

At `top_p` 1.0 this saves about 7.4 ms per round. What remains is the 5 draft copies with their syncs (1.2–1.7 ms), the draft's samples, `accept`, and the log-softmax per emitted token.

**In real decoding it gives about +2.5%.** [sweep-sampling.sh](smoke/sweep-sampling.sh) runs DSpark with the server's other defaults, temperature 1, an 8K prompt and 400 tokens, three times per setting ([log](smoke/logs/sweep-sampling.log), `smoke/logs/speed-fs-*.log`). `dspark_speed.py` now also reports host time inside sampling per steady token.

The fast draw often gives the same text as the runtime's. Both pick by inverse CDF in token order from the same uniform number, so they differ only at rounding edges. That allows like-for-like pairs:

| Workload, same text | Runtime tok/s | Fast tok/s | Sampling ms per token |
|---|---|---|---:|
| Prose (`a799…`) | 13.65, 13.68 | 14.12 | 2.65 → 0.84 |
| Code (`26ca…`) | 14.31, 14.07, 14.20 | 14.63, 14.58, 14.38 | 2.29 → 0.79 |

- **Prose:** +3.3% on the same text. Other prose texts ran at 14.52 (runtime) and 14.62–14.74 (fast), but they don't pair.
- **Code:** +2.4% on the mean, the same text in all six runs.
- **The saving matches the host time removed.** Sampling fell by 1.5–1.8 ms per token, about 2–2.5% of a 68–73 ms token.

### Partial accepts without a re-feed

When DSpark's verify pass accepts only some drafts, the runtime restores a snapshot and feeds the accepted tokens again in a second forward (`dspark.py:206-208`). The state is causal, so the verify pass already computed everything that second forward recomputes.

**`DEEPINFER_NO_REFEED=1`** repairs the state instead ([speed_patches.py](smoke/speed_patches.py), `trim_state`):
- **Window rings:** each slot that now holds a rejected position gets the snapshot's entry back.
- **Compressors** (layers 2, 8 and 14 pool pairs; layer 20 keeps every token): `kv` and `index_k` are truncated to the groups finished within the kept tokens. For pairs, the tail is rebuilt from the verify pass's pre-pool rows. A copy of `Attention._compress`, with the same math, keeps those rows.
- **Histories:** tokens, Engram ids and the position are truncated to the kept tokens.

[refeed_parity.py](smoke/refeed_parity.py) compares both ways over 24 trials, keeping 1 to 4 of 5 fed tokens, across compressor group edges ([log](smoke/logs/refeed-parity.log)):
- **The state's shape matched exactly** in every trial: ring positions, compressor counts and tails, histories.
- **With 2 or more tokens kept, the repaired state is bit-identical**, and so is the next token's distribution. The re-feed then runs a small batch, and that path gives the same values at any batch size.
- **With 1 token kept, the two differ at the batch-versus-single level.** That re-feed is a single-token forward with other kernels. Next-token KL was 0.6e-3 to 11e-3, against 0.08e-3 to 8e-3 between the same tokens' logits from the two batch sizes. Top-1 differed in 1 of 24 trials. This is the difference described in [Batches don't match single tokens](#batches-dont-match-single-tokens), not a new one.

[sweep-refeed.sh](smoke/sweep-refeed.sh) runs DSpark with the server's defaults, fast sampling included, at temperature 1, three times per setting ([log](smoke/logs/sweep-refeed.log), `smoke/logs/speed-rf-*.log`):

| Workload | Re-feed, tok/s | Repair, tok/s | Gain |
|---|---|---|---:|
| Prose | 13.86, 14.65, 13.84 | 16.08, 16.30, 16.09 | +14% |
| Code | 14.46, 14.45, 14.28 | 15.16, 15.14, 15.13 | +5% |

- **Prose gains more** because it accepts fewer drafts (85–90% against 94–95%), so more rounds paid for a re-feed.
- **SSD wait fell for prose,** from 33–36 to 30–31 ms per token. The re-feed also made expert guesses, whose reads competed with demand reads.
- **The text differs between settings,** because the one-token case differs at the batch-versus-single level. Each setting repeated its own text closely, so the gain isn't run-to-run noise.

### Suffix drafting: about 3% at best

Suffix drafting proposes the tokens that followed the last earlier occurrence of the text's longest recent n-gram. It needs no draft forward. [suffix_check.py](smoke/suffix_check.py) replays the 22 DeepSeek Go sessions as token streams, 258,576 reply tokens in all, and counts how many proposed tokens match what the model wrote ([log](smoke/logs/suffix-check.log)):

| Max draft | Match length | Share of reply tokens | Tokens per round | Rejected drafts per round |
|---:|---:|---:|---:|---:|
| 7 | ≥ 4 | 47.8% | 3.85 | 4.1 |
| 7 | ≥ 8 | 29.6% | 4.80 | 3.2 |
| 15 | ≥ 4 | 47.8% | 4.52 | 11.2 |
| 15 | ≥ 8 | 29.6% | 6.21 | 9.8 |

The rounds split in two: many accept nothing, and many accept everything, in long copies of earlier text. Matching real tokens stands in for acceptance, so these are upper estimates.

**Why it gains little here.** A verify round costs about 60 ms plus about 45 ms per token verified: 96, 155, 246 and 333 ms for 1, 2, 4 and 6 tokens ([speed-batch-small.log](smoke/logs/speed-batch-small.log)). The per-token part is mostly expert reads, which fits the 30–40 ms of SSD wait per token in speculative runs. Longer rounds only spread the fixed 60 ms more thinly, and a rejected draft wastes about 45 ms.
- **Copy runs** hold about 29% of reply tokens. There, 16-token rounds would cost about 49 ms per token against about 57 for DSpark's 6-token rounds. That's about 2 ms per token overall, or about 3%.
- **Failed rounds are costly.** 21% of rounds with a match of 8 or more accept nothing. With 15 drafts, each wastes about 675 ms. Suffix drafts would need DSpark's drafts to agree with them first, which shrinks the gain further.

So reads per emitted token, not draft length, limit speculative decoding on this machine. Cutting them needs fewer misses: a larger effective cache, or a second drive ([docs/argodrive-reads.md](docs/argodrive-reads.md#what-could-transfer)).

### Other CPU work slows decoding

One busy shell loop in a separate process cut DSpark decoding by 20% on prose and 15% on code, on the same text, with SSD wait unchanged ([details](docs/argodrive-reads.md#what-could-transfer), [log](smoke/logs/sweep-keepalive.log)). Keep the Mac otherwise idle during speed tests and real use.

### What's left

At 15 tok/s in real sessions, the target of 20–25 needs about 15–25 ms less per token. Reads still cost 32–41 ms per token in speculative runs, and compute about 49 ms per single token. The remaining ideas:
- Segmented LRU in the real store: about 1 fewer miss per token in simulation ([Cache policies](#cache-policies)).
- Guesses during batches: about +5% in short tests, now on by default, but not yet checked in a real session.
- Fewer per-op costs in compute, which likely needs work below MLX's op model.

## What this doesn't show

- **One prompt, greedy decoding, short runs.** A real agent session has a different and larger set of experts over time.
- **First-token time.** An 8K prompt takes 36 s, of which 6.5 s is waiting on reads. Prefill wasn't studied further.
- **Thermal behavior.** Each run lasted about 90 seconds.
