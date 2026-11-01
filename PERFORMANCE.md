# Performance: where decode time goes

Measured on 2026-10-31 on the Mac (M5 Max, 128 GB, 1 TB internal SSD) with [profile_decode.py](smoke/profile_decode.py). Raw logs: `smoke/logs/profile-*.log`, and [sweep.sh](smoke/logs/sweep.sh) lists the runs.

## Summary

Compute is the main limit, and reads are the smaller part. At the 64 GiB cache the SWE-20 run used, a token takes 93 ms. About 64 ms is compute, and about 29 ms is the cost of reading experts.

So a perfect cache would reach about 15.5 tok/s, not more. That caps every SSD fix at about +45%.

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

ArgoDrive at 18.7 tok/s and the M5 Pro at 16 tok/s both pass our 15.5 tok/s ceiling. Other runtimes may therefore compute faster than this one, though smaller builds also touch fewer bytes per token.

## Options, by expected value

1. **Raise the cache to 90 GiB.** Measured at +10%, with no quality cost and no swap. This machine is dedicated to inference, so the RAM is free to use. The GPU's limit is about 112 GiB, and 90 GiB peaks at 102 GiB.
2. **Try another runtime.** ds4 needs Command Line Tools installed, and neither of its V4.1 builds fits in the 279 GiB free: Q2 is 341 GiB and Q4 is 483 GiB. We don't have a fair quality comparison with either build yet ([QUALITY.md](QUALITY.md)).
3. **Reduce GPU syncs per layer.** Worth at most about 14 ms per token, or about +20%. This would be part of our own runtime port.
4. **Fall back to cached experts.** Keep this in reserve.
   - The runtime already has `SKIP_MISS_BELOW`, which skips a weak miss instead of substituting another expert. On the Air, `0.08` gave +19% decode, with top-1 agreement falling from 91.2% to 88.8% ([README](reference/src/DeepInfer-Mac-a4df33c552591f4562e9d584f4faff641697b58a/README.md)). Reads cost less here, so the gain would be smaller.
   - Rerouting to cached experts has more support in papers. [One preprint](https://tldr.takara.ai/p/2608.18261) reports about 80% fewer misses at up to 3.4% worse perplexity, on small models. [Another](https://arxiv.org/abs/2412.00099) reports the same kind of trade-off.
   - At 90 GiB, 80% fewer misses would give only about 14–15 tok/s. It also adds quality loss to a build that's already quantized hard.

## DSpark speculative decoding: slower here

DSpark drafts a few tokens with three small layers, then has the full model check them in one batch. It's slower than plain decoding on this machine, even though the full model accepts about 9 of every 10 checked drafts. Leave it off. Audit notes are in [AUDIT.md](AUDIT.md#dspark-audit).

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

## What this doesn't show

- **One prompt, greedy decoding, short runs.** A real agent session has a different and larger set of experts over time.
- **First-token time.** An 8K prompt takes 36 s, of which 6.5 s is waiting on reads. Prefill wasn't studied further.
- **Thermal behavior.** Each run lasted about 90 seconds.
