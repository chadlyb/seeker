# Quality: our build against the official API

Measured on 2026-10-31 with [score_official.py](smoke/score_official.py), at a 90 GiB cache. Logs: [general](smoke/logs/score-general.log), [long](smoke/logs/score-long.log).

## Summary

Against fresh answers from a hosted copy of the 1017 weights, the paper's scheme reaches 92.2% top-token agreement and NLL 0.326 on short prompts, and 87.5% and 0.488 on long ones. The answers' own NLL is 0.216 and 0.313. Moving the 14 layers with 2-bit gate and up projections to 3-bit raises that to 93.9% and 0.285, and 91.8% and 0.403. That costs about 15 GiB of disk and about 6% of decode speed. Going further, 4-bit in layers 0–19 reaches 95.0% and 0.266, and 92.9% and 0.382. In total, that costs about 12% of decode speed, against the paper's scheme. 4-bit in all layers reaches 95.9% and 0.255, and 95.0% and 0.374, at about 18% less speed. Original 8-bit Engram tables add nothing measurable.

**The main build now uses the original FP4 weights in all 40 layers**, reaching 97.6% and 0.242, and 96.4% and 0.332. That's more accurate than affine 4-bit, and no slower ([details](#original-fp4-in-layers-031)). The MTP layers stay at 2/2/3-bit, and nothing here uses them.

An earlier test used September answers from older weights. It scored us lower, and it can't be compared with these 1017 scores. ds4's published Q2 and Q4 scores come from that older test, so we have no fair comparison with ds4's builds yet.

## Against 1017 answers from Fireworks

Collected on 2026-10-31 with [collect_fireworks.py](smoke/collect_fireworks.py), using ds4's prompts, thinking off and temperature 1. The answers are in `reference/fireworks-20261031/`. Fireworks lists `deepseek-v4p1-flash-1017` as this Hugging Face checkpoint at FP8 precision. Logs: `smoke/logs/score-fw*.log`.

| Answers from | Prompts | Engram | NLL | The answers' own NLL | Top-token agreement |
|---|---|---|---:|---:|---:|
| **1017** | General 100 | 4-bit | **0.326** | 0.216 | **92.2%** (2595/2816) |
| 1017 | General 100 | Original 8-bit | 0.331 | 0.216 | 91.6% (2579/2816) |
| 1017 | Long 9 | 4-bit | **0.488** | 0.313 | **87.5%** (504/576) |
| 1017 | Long 9 | Original 8-bit | 0.488 | 0.313 | 87.5% (504/576) |
| Older model | General 100 | 4-bit | 0.378 | 0.201 | 90.6% (2579/2848) |

### 3-bit gate and up in the 14 lowest layers

Layers 4–7, 9–13 and 15–19 use 2-bit gate and up projections in the paper's scheme. This test moves them to 3-bit, and the other layers stay as they were. The test build is `~/models/dsv41-x3`, which links to the main build for everything else. Logs: `smoke/logs/score-fw1017-*-x3.log`, `smoke/logs/dspark-plain-*-x3.log`.

| Prompts | Scheme | NLL | The answers' own NLL | Top-token agreement |
|---|---|---:|---:|---:|
| General 100 | Paper's 2/2/3-bit | 0.326 | 0.216 | 92.2% |
| General 100 | **3/3/3-bit** | **0.285** | 0.216 | **93.9%** |
| Long 9 | Paper's 2/2/3-bit | 0.488 | 0.313 | 87.5% |
| Long 9 | **3/3/3-bit** | **0.403** | 0.313 | **91.8%** |

The paired per-case NLL change is -0.032 ± 0.009 on General 100 (66 cases better, 31 worse), and -0.086 ± 0.021 on Long 9 (8 better, 1 worse).

| Cost at a 90 GiB cache | Paper's scheme | 3/3/3-bit |
|---|---:|---:|
| Disk for those layers | 62.8 GiB | 77.5 GiB |
| Decode, temperature 0 | 12.0 tok/s | 11.3 tok/s |
| Decode, temperature 1 | 11.3 tok/s | 10.7 tok/s |
| Cumulative hit rate, temperature 1 | 0.898 | 0.873 |

Each speed figure comes from one run.

### 4-bit in layers 0–19

Layers 0–19 use affine 4-bit, and layers 20–38 stay at 3-bit. This format is close to lossless (cosine about 0.9955) and needs no runtime change. The test build is `~/models/dsv41-x4e`, which links to the main build for layers 20–39 and everything else. Logs: `smoke/logs/score-fw1017-*-x4e.log`, `smoke/logs/dspark-plain-*-x4e.log`.

| Measure, 90 GiB cache | Paper's scheme | 3-bit floor | **4-bit in layers 0–19** | The answers' own |
|---|---:|---:|---:|---:|
| General 100: NLL | 0.326 | 0.285 | **0.266** | 0.216 |
| General 100: agreement | 92.2% | 93.9% | **95.0%** | |
| Long 9: NLL | 0.488 | 0.403 | **0.382** | 0.313 |
| Long 9: agreement | 87.5% | 91.8% | **92.9%** | |
| Decode, temperature 0 | 12.0 tok/s | 11.3 tok/s | **10.4 tok/s** | |
| Decode, temperature 1 | 11.3 tok/s | 10.7 tok/s | **10.0 tok/s** | |
| First token, 8K prompt | 37 s | 36 s | **41–43 s** | |
| Cumulative hit rate, temperature 1 | 0.898 | 0.873 | **0.837** | |
| Size of all routed experts | 208 GiB | 223 GiB | **about 255 GiB** | |

Against the 3-bit floor, the paired per-case NLL change is -0.023 ± 0.007 on General 100 (61 better, 36 worse) and -0.020 ± 0.012 on Long 9 (6 better, 3 worse). Against the paper's scheme, it's -0.055 ± 0.009 (70 better, 26 worse) and -0.106 ± 0.024 (9 better, 0 worse).

### 4-bit in all layers

This adds layers 20–38 at affine 4-bit, so layers 0–39 are all 4-bit. This is now the main build. Logs: `smoke/logs/score-fw1017-*-x4.log`, `smoke/logs/dspark-plain-*-x4*.log`.

| Measure | 4-bit in layers 0–19 | **4-bit in all layers** | The answers' own |
|---|---:|---:|---:|
| General 100: NLL | 0.266 | **0.255** | 0.216 |
| General 100: agreement | 95.0% | **95.9%** | |
| Long 9: NLL | 0.382 | **0.374** | 0.313 |
| Long 9: agreement | 92.9% | **95.0%** | |
| Decode, temperature 0, 90 GiB | 10.4 tok/s | **9.7 tok/s** | |
| Decode, temperature 1, 90 GiB | 10.0 tok/s | **9.3 tok/s** | |
| Decode, temperature 1, 98 GiB | 10.5 tok/s | **9.5 tok/s** | |
| First token, 8K prompt, 90 GiB | 41–43 s | **42–43 s** | |
| First token, 8K prompt, 98 GiB | 52 s | **51 s** | |
| Hit rate, temperature 1, 90 GiB | 0.837 | **0.812** | |

Against 4-bit in layers 0–19, the paired per-case NLL change is -0.014 ± 0.005 on General 100 (54 better, 42 worse), and -0.009 ± 0.018 on Long 9 (6 better, 3 worse). So the long-prompt gain shows in agreement, but its NLL gain isn't conclusive.

**Repeatability:** after moving these layers into the main build, all 2,748 regions matched their hashes, and Long 9 scored NLL 0.3744 and 548/576, against 0.3738 and 547/576 before. The six 8K and 16K cases repeated exactly, but the three 32K cases didn't. The cause is unknown. So treat differences this small as noise.

A 98 GiB cache isn't worth it: it adds 2–5% to decode, and first token gets about 20% slower on both builds. Its peak memory is 109.6 GiB, against a GPU limit of about 112 GiB, so little room remains for long contexts.

### Original FP4 in layers 0–31

This test keeps the checkpoint's own FP4 bytes in layers 0–31, so those weights are lossless, and leaves layers 32–39 at affine 4-bit. The test build is `~/models/dsv41-fp4`, which links to the main build for everything else. It needs a patched runtime copy, made by [apply_fp4_runtime.py](smoke/apply_fp4_runtime.py) and kept in `~/deepinfer-fp4`. [check_fp4_record.py](smoke/check_fp4_record.py) confirmed its multiply on a real expert, at cosine 0.999998. All 1,536 regions matched their hashes, and every sampled expert decoded with zero difference from the source. Logs: `smoke/logs/score-fw1017-*-fp4.log`, `smoke/logs/dspark-plain-*-fp4.log`, `smoke/logs/profile-fp4-c90.log`.

| Measure, 90 GiB cache | 4-bit affine | **FP4 in layers 0–31** | The answers' own |
|---|---:|---:|---:|
| General 100: NLL | 0.255 | **0.246** | 0.216 |
| General 100: agreement | 95.9% (2700/2816) | **97.6%** (2748/2816) | |
| Long 9: NLL | 0.374 | **0.337** | 0.313 |
| Long 9: agreement | 95.1% (548/576) | **96.5%** (556/576) | |
| Decode, temperature 0 | 9.7 tok/s | **9.8 tok/s** | |
| Decode, temperature 1 | 9.3 tok/s | **9.7 tok/s** | |
| First token, 8K prompt | 42–43 s | **41–42 s** | |
| Hit rate, temperature 1 | 0.812 | **0.830** | |
| Peak MLX memory | 101.6 GiB | **101.6 GiB** | |

The paired per-case NLL change is -0.008 ± 0.004 on General 100 (63 better, 34 worse) and -0.037 ± 0.020 on Long 9 (7 better, 2 worse). Each speed figure comes from one run, and these speed gains are small enough to be partly noise.

So the lossless format gained quality and lost no speed, even though its weights differ from affine 4-bit only by a cosine of about 0.9955.

### Original FP4 in all layers: the main build

We then moved those layers into the main build and converted layers 32–39 too. All 2,748 regions match their hashes, and all 1,920 sampled FP4 experts decode with zero difference from the source. Logs: `smoke/logs/score-fw1017-*-fp4full.log`, `smoke/logs/dspark-plain-*-fp4full.log`, `smoke/logs/profile-fp4full-c90.log`, `smoke/logs/verify-fp4-final.log`, `smoke/logs/server-fp4-test.log`.

| Measure, 90 GiB cache | 4-bit affine | FP4, layers 0–31 | **FP4, all layers** | The answers' own |
|---|---:|---:|---:|---:|
| General 100: NLL | 0.255 | 0.246 | **0.242** | 0.216 |
| General 100: agreement | 95.9% | 97.6% | **97.6%** (2747/2816) | |
| Long 9: NLL | 0.374 | 0.337 | **0.332** | 0.313 |
| Long 9: agreement | 95.1% | 96.5% | **96.4%** (555/576) | |
| Decode, temperature 0 | 9.7 tok/s | 9.8 tok/s | **10.0 tok/s** | |
| Decode, temperature 1 | 9.3 tok/s | 9.7 tok/s | **9.7 tok/s** | |
| First token, 8K prompt | 42–43 s | 41–42 s | **42–43 s** | |
| Disk, whole build | 414 GiB | | **398 GiB** | |

Against affine 4-bit, the paired per-case NLL change is -0.012 ± 0.004 on General 100 (70 better, 26 worse) and -0.043 ± 0.020 on Long 9 (7 better, 2 worse). Against the paper's scheme, it's -0.081 ± 0.010 (81 better, 16 worse) and -0.157 ± 0.035 (8 better, 1 worse).

The server started on this build, answered a simple question correctly (17 × 23 = 391) and made a correct tool call. It hasn't run a long session.

### The last two lossy parts, on the FP4 build

With the experts exact, we retested the only lossy parts still in use: the output head at its original BF16, and Engram at its original 8 bits. Logs: `smoke/logs/score-fw1017-*-fp4-head.log`, `-eg8.log`, `-both.log`.

| Build | General 100: NLL | General 100: agreement | Long 9: NLL | Long 9: agreement |
|---|---:|---:|---:|---:|
| **Main: 8-bit head, 4-bit Engram** | **0.242** | **97.6%** | **0.332** | **96.4%** |
| Original head | 0.241 | 97.7% | 0.336 | 96.2% |
| Original 8-bit Engram | 0.239 | 97.4% | 0.340 | 96.4% |
| Both | 0.238 | 97.5% | 0.343 | 96.4% |

| Paired per-case NLL change, against the main build | General 100 | Long 9 |
|---|---:|---:|
| Original head | -0.001 ± 0.001 (59 better, 36 worse) | +0.004 ± 0.004 (3 better, 6 worse) |
| Original 8-bit Engram | +0.001 ± 0.005 (50 better, 47 worse) | +0.009 ± 0.006 (2 better, 7 worse) |
| Both | +0.001 ± 0.005 (51 better, 46 worse) | +0.012 ± 0.006 (1 better, 8 worse) |

Neither shows a gain. The long-prompt results lean slightly worse, even though these weights are closer to the checkpoint. That's on only 9 cases, and we don't know why. It may be noise, or something about how this test or the provider behaves at this level. So this test may not be able to resolve changes this small. We kept the main build as it is: the two upgrades would cost about 75 GiB of disk and 2 GiB of RAM for nothing we can measure.

### Results notes

- **8-bit Engram:** the paired per-case NLL change is +0.004 ± 0.004 on General 100 and 0.000 ± 0.020 on Long 9. That's no measurable effect. It covers both sets, so it replaces the older test below.
- **Weights matter:** our 1017 build matches the 1017 answers more closely than the older model's answers, on the same prompts.
- **Prompt rendering is right:** our prompt token counts equal Fireworks' exactly, at 1,867 and 172,074 in total.
- **Agreement covers fewer tokens than NLL:** in 12 general cases our tokenizing of the answer text differs from the API's tokens, as in a final `$$\n`, so agreement skips those cases. NLL still counts them.
- **Limits:** this is one sample from one provider, whose setup we can't inspect. Its logprobs also vary between identical requests, as in -0.0053 and -0.0042 for one first token.

## Method

The test sets come from ds4 at commit `c97964b`. A copy is in `reference/ds4-quality-c97964b/`. Each case holds a prompt and a continuation sampled from the official API at temperature 1, with thinking off and the API's top-20 logprobs.

The scorer feeds the continuation token by token, following ds4's `score_official.c`, and reports two numbers:

- **NLL:** how much probability the model gives the API's tokens, on average. Lower is better.
- **Top-token agreement:** how often the model's top token equals the API's.

All 109 cases aligned token for token with the API's output.

## Against September answers (older weights)

| Build | Size on disk | General 100: NLL | General 100: agreement | Long 9: NLL | Long 9: agreement |
|---|---:|---:|---:|---:|---:|
| **Ours** | 338 GiB | **0.429** | **90.1%** (2698/2994) | **0.579** | **86.3%** (497/576) |
| ds4 Q2 | 341 GiB | 0.365 | 90.1% (2697/2994) | 0.559 | 85.2% (491/576) |
| ds4 Q4 | 483 GiB | 0.247 | 96.7% (2896/2994) | 0.336 | 94.1% (542/576) |
| The API's own tokens | | 0.228 | | 0.295 | |

The last row is the NLL that the API reported for its own sampled tokens, so it's roughly the best possible score. The ds4 rows come from `QA_BEFORE_RELEASES.md`, at section 17. Its Long 9 row for Q2 is a reference from its NVIDIA path, and its other rows are from Metal.

### Which is closer: single tokens or batches?

[PERFORMANCE.md](PERFORMANCE.md#batches-dont-match-single-tokens) found that batched and single-token forwards differ. This test shows neither is clearly right:

| Feeding | General: NLL | General: agreement | Long: NLL | Long: agreement |
|---|---:|---:|---:|---:|
| One at a time | 0.429 | 90.1% | 0.579 | 86.3% |
| Batches of 4 | 0.424 | 90.1% | 0.614 | 84.9% |

Batches are slightly better on short prompts and slightly worse on long ones. Both gaps are small next to the gaps between builds. This only tests the continuation, though. Prompts themselves always ran in batches.

## How far to trust this

- **The weights differ.** The API responses are from September, before the 1017 release, and they match revision `df42c109`. Our build uses 1017. ds4 says its Q4 is still the previous release, so Q4 is scored against its own weights. That favors Q4, and it may hide some of our build's quality. ds4's table doesn't state which weights its Q2 row used.
- **ds4's scores are self-reported**, on other commits and machines. Our scorer is a reimplementation that hasn't been run side by side with theirs.
- **This isn't a coding test.** The same build solved 19 of 20 SWE-20 tasks ([results](RESULTS.md)).

## Original 8-bit Engram: no gain on this test

[engram_fp8.py](smoke/engram_fp8.py) reads the checkpoint's original FP8 rows in place of our 4-bit rows. Its rows match ours at cosine 0.9968, the figure the converter recorded. Logs: [general](smoke/logs/score-general-eg8.log), [long](smoke/logs/score-long-eg8.log).

| Test | Engram | NLL | Top-token agreement |
|---|---|---:|---:|
| General 100 | 4-bit | 0.429 | 90.1% |
| General 100 | Original 8-bit | 0.428 | 90.0% |
| Long 9 | 4-bit | 0.579 | 86.3% |
| Long 9 | Original 8-bit | 0.595 | 85.2% |

Per-case NLL changes by -0.018 ± 0.018 on General 100 (42 cases better, 53 worse) and by +0.016 ± 0.007 on Long 9. Time per case didn't change. So 8-bit Engram shows no measurable gain here. It costs about 75 GiB of disk, and its loss on Long 9 comes from only 9 cases.

## This test may be the wrong ruler for 1017

Our test answers come from the older weights, and 1017 differs from them a lot. Sampling 8 MiB windows from NAS copies of both releases:

| Part | Bytes that differ |
|---|---:|
| Engram (shards 47, 48) | 28–30% |
| Shards 12 and 25, by offset | 6% and 45–46% |

Some sampled windows in shards 1 and 43 match exactly, and others differ by 43–55%. So making our build more faithful to 1017 may not move it closer to these answers. The [Fireworks answers](#against-1017-answers-from-fireworks) replace this test for judging bit upgrades.

## Why isn't our build ahead of Q2?

Unknown. Candidates:

- **Weights:** see above. This may be the largest factor if ds4's Q2 row used the older weights.
- **Calibration:** Q2 tunes its experts on sample activations, while ours picks clipping by weight error alone.
- **The 2-bit layers:** [they cost real quality](#3-bit-gate-and-up-in-the-14-lowest-layers), so this may be a large part of it.
