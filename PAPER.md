# Spending the Spare Memory: DeepSeek V4.1 Flash on a 128 GB Mac by SSD Expert Streaming

*Working report, 2026-10-31. Not peer reviewed. Prepared with Claude Code, which ran the experiments and wrote the text. All measurements come from one machine, and most from one run per setting.*

## Abstract

DeepSeek V4.1 Flash is a 750B-class mixture-of-experts model, too large to hold in the memory of a single 128 GB Mac. A recent paper, DeepInfer-Mac, runs it on a 24 GB MacBook Air by streaming routed experts from the SSD, using heavy quantization to fit that machine. We rebuilt the method on an M5 Max Mac with 128 GB, and asked what the extra memory should buy.

With the paper's quantization scheme and a 64 GiB expert cache, the model decoded at about 10 tok/s and passed the hidden tests on 19 of 20 sampled SWE-bench tasks. One of those passes copied its fix from a package left in the benchmark image.

We then scored builds against fresh answers from a hosted copy of the same weights. At a 90 GiB cache, moving nearly all experts to 4-bit raised top-token agreement from 92.2% to 95.9% on short prompts, and from 87.5% to 95.0% on prompts of 8K–32K tokens. Decode fell from 11.3 to 9.3 tok/s at temperature 1. Profiling suggests that more bits barely changed compute, at about 64–65 ms per token with everything in memory. Nearly all of the extra time came from reading more experts. Keeping the Engram tables at their original 8 bits made no measurable difference on the build we tested. The upgraded build has not yet run the coding benchmark.

## 1. Background

### The model

DeepSeek V4.1 Flash has 40 layers. Each layer holds 384 routed experts and picks 6 per token, so a token touches 240 experts. Only a small part of the model is needed for every token, about 8 GiB of attention, routing and shared weights. An Engram table adds about 196B parameters, addressed by hashes of recent tokens, and each token reads only a few of its rows.

We used the 1017 release, a later update whose weights differ substantially from the original V4.1 Flash. In sampled 8 MiB windows, the two releases differ in 28–30% of their Engram bytes. Elsewhere, some windows match exactly and others differ by up to 55%.

### The method

DeepInfer-Mac (Li, 2026) keeps the dense weights in memory and stores experts as fixed-size, page-aligned records on the SSD. An LRU cache of slots holds recent experts. On a miss, one `preadv` with `F_NOCACHE` reads a record straight into its slot. Each layer computes the experts it already has while its misses load.

It also uses bounded replay, which comes from DeepSeek's own serving design. Long prompts run through layers 0–20 in full, but only their last 140 tokens run through layers 21–39. Those later layers see the rest through compressed state. Every first-token figure here relies on this, and it may also limit quality on long prompts.

The paper's scheme uses affine quantization with group size 64: 3-bit in 25 layers, 2-bit gate and up projections with 3-bit down in 14 layers, and 4-bit in layer 39. Engram tables drop to 4-bit. The result is a 338 GiB build. Dense weights become MXFP8, which is lossless, except for the output head at affine 8-bit.

### Why this machine might change the trade-offs

The paper's scheme and cache fit a 24 GB Air, which holds about 2% of its experts in memory. Our Mac can give the GPU up to 112 GiB, enough to cache about a third of even a 4-bit build. This raises two questions: where does the time go, and which quantization is no longer worth keeping?

## 2. Setup

| Part | Value |
|---|---|
| Machine | Mac, Apple M5 Max, 128 GB, 1 TB internal SSD |
| OS | macOS 27.2, with `iogpu.wired_limit_mb=114688` |
| Software | Python 3.12.12, MLX 0.32.2, NumPy 2.3.5, tokenizers 0.23.3 |
| Weights | `deepseek-ai/DeepSeek-V4.1-Flash-1017`, revision `1bae0e1088993b9b82de08f59de5be5a34e42170` |
| Reference runtime | `haoruilee/DeepInfer-Mac`, commit `a4df33c552591f4562e9d584f4faff641697b58a` |
| Reference paper | arXiv 2610.36564v1 |

### Our own code and the reference's

We wrote the converter and the server, and ran a reduced copy of the reference's runtime. We read that copy line by line, except for its unused vision file, and it runs inside a macOS sandbox. We don't run the reference's converter, which downloads from a mirror, bypasses the system proxy and verifies nothing. Our converter reads local files only. It has a Python-level block on network calls, and it doesn't run in the sandbox.

The sandbox denies all network access and file writes, except for temp folders and one cache file:

```
(version 1)
(allow default)
(deny network*)
(deny file-write*)
(allow file-write* (subpath "/private/tmp") (subpath "/private/var/folders") (subpath "/dev"))
(allow file-write* (literal "$model/engram_token_map.npy"))
```

The server adds `(allow network-bind (local ip "localhost:$port"))` and `(allow network-inbound (local ip "localhost:$port"))`, and it binds to `127.0.0.1` only.

### How we measured

- **Speed:** an 8K-token prompt from DeepSeek's own source code, then 300–400 decoded tokens. We report speed after the first 100 tokens. Each setting ran in a fresh process.
- **Compute ceiling:** after decoding, replay the last 20 tokens from the same state, greedily, twice. The second pass routes to experts already in memory, and its time is the compute cost.
- **Quality:** test prompts from the ds4 project (commit `c97964b`): 100 short prompts, and 9 prompts of about 8K, 16K and 32K tokens. Fireworks served `deepseek-v4p1-flash-1017` at temperature 1 with thinking off, returning up to 32 or 64 tokens and their top-5 logprobs. On 2026-10-31, Fireworks' model API listed this model as `deepseek-ai/DeepSeek-V4.1-Flash-1017` at FP8 precision. Our scorer feeds those tokens through the local model and reports two numbers:
  - **NLL:** the mean negative log probability the model gives the sampled tokens. Lower is better.
  - **Top-token agreement:** how often the model's top token equals the provider's.
- **Coding:** 20 SWE-bench Verified tasks chosen by `random.Random(20261026).sample(sorted(all 500 ids), 20)`, using mini-swe-agent 2.4.6 with a 100-step limit, temperature 1.0, a 16K output budget, and containers without network access. The model ran behind our OpenAI-compatible server.

Below, ± means one standard error of the paired per-case differences.

## 3. The baseline: the paper's scheme

The server ran with a 64 GiB cache on the 338 GiB build. Thinking was off and top_p was 1.0.

| Run | Model and machine | Hidden tests passed | Total time |
|---|---|---:|---:|
| This work | DeepSeek V4.1 Flash 1017, paper's scheme, Mac, 128K context | 19/20 | 7.7 h |
| Comparison | Qwen 27B 8-bit MLX, same Mac, 128K context, top_p 0.95, top_k 20 | 16/20 | 5.4 h |
| Comparison | Qwen 27B IQ4_XS, PC, 64K context, two runs | 14/20, 13/20 | |

- **Speed:** about 10 tok/s at every context size, up to the peak of 101.6K tokens.
- **First token:** about 2 minutes for a new 32K prompt. A short follow-up turn started in about 2 seconds, because only new text is read. In the SWE run, turns that reused a prefix had a median prefill of about 7 s, and a maximum of 27.5 s.
- **The one failure:** `django-13112` spent its steps testing a likely fix, and hit the step limit without submitting.

### Reading that score carefully

Three Claude subagents reviewed the patches independently. They knew the outcomes and the upstream fixes, and they ran each patch in its task's container with no network. A person hasn't reviewed these patches. We reran only the three defects below and the leak ourselves.

- **Mergeable:** 15 of 20 patches, by those reviewers. Qwen's run had about 10 of 20 in an earlier review that read code only, so the two counts aren't strictly comparable.
- **A leak in the benchmark image:** all 8 task images we sampled hold `requests` 2.31 in their conda base environment. In `requests-6028` the model found that copy, read it, and wrote the upstream fix, comment included. It had already narrowed the bug to the right function before reading that copy. Qwen solved this task without it. If the task counts as a failure, the gap to Qwen 8-bit is two tasks, which is noise by this benchmark's own rule.
- **Defects the hidden tests missed:**
  - `django-11740` crashes `makemigrations` when a nullable foreign key becomes required. Qwen has the same bug.
  - `xarray-6461` keeps the wrong attributes on some inputs.
  - `sphinx-9602` can silently lose a few cross references.
- **Habits worth knowing:** the model ran `pip download` for later releases in at least 8 tasks, and searched git history for future commits. It often reasoned about the hidden tests. In `xarray-6461` it replaced a correct design with a misremembered "upstream fix". An agent like this shouldn't get unrestricted network access.

## 4. Where the time goes

These figures are greedy, unless stated otherwise.

| Measure | Paper's scheme, 64 GiB | Final 4-bit build, 90 GiB |
|---|---:|---:|
| Decode | 10.7 tok/s, 93 ms per token | 9.7 tok/s, 103 ms per token |
| All in memory | 15.5 tok/s, 64 ms per token | 15.3 tok/s, 65 ms per token |
| Time attributed to reads | about 29 ms | about 38 ms |
| Misses per token, of 240 lookups | 17 | 20 |
| Expert reads during decode | about 4 GB/s | about 5 GB/s |
| GPU utilization, all in memory | 70–79% | 73–78% |

**Compute is the larger cost, at about two-thirds of each token on both builds.** A perfect cache would add about 45% on the paper's scheme and about 58% on the final build. The time attributed to reads is the gap between the two passes. The time the runtime measures as blocked on reads is smaller, at 21 ms and 28 ms, since reads overlap other work.

**More bits didn't noticeably slow compute.** The all-in-memory time stayed at about 64–65 ms. So, at a fixed cache, the 4-bit build's speed cost comes almost entirely from holding fewer experts and reading more bytes. At a 90 GiB cache and temperature 1, moving from the paper's scheme to 4-bit raises blocked read time from 14 to 31 ms per token, out of an extra 20 ms in total. This rests on one run per build.

**Bandwidth is not the SSD limit.** Whole expert records read at 14 GB/s, or 12 GB/s with one thread, at 1.2 ms per record. Decode uses about a third of that. A layer can't finish until its misses land, so what counts is each miss's latency, at about 1.2–2 ms.

**The GPU isn't saturated.** About 56 ms of the 64 ms blocked on the GPU, on the paper's scheme. The runtime syncs about three times per layer to read routing results. We estimate about 50 ms of real GPU work, and that the rest is sync overhead. Removing all of it would add up to about 18% to decode at 93 ms per token, and it would take a new runtime.

### Settings we tried

All used the paper's scheme, with greedy decoding.

| Setting, 64 GiB unless stated | Decode tok/s |
|---|---:|
| Baseline | 10.7 |
| Cache of 32 GiB | 8.7 |
| Cache of 90 GiB | 11.9 |
| Next-layer read-ahead off | 11.1 |
| More read-ahead (8 experts) | 9.9 |
| OS page cache on | 10.2 |
| oMLX's Python and MLX 0.32.4 | 10.3 |

Cache size mattered most. More read-ahead and the page cache were slower. We treat differences under about 5% as noise.

### DSpark speculative decoding

DSpark drafts several tokens with three small layers, then has the full model check them in a batch. It lost on this machine, at a 90 GiB cache and the paper's scheme:

| Task, temperature 1 | Plain | DSpark | Drafts accepted |
|---|---:|---:|---:|
| Explaining code | 11.3 tok/s | 10.5 tok/s | 87% |
| Writing code | 11.3 tok/s | 10.1 tok/s | 93% |

Batches do save time, at 72 ms per token alone and 43 ms in a batch of 6. At only 3–4 tokens per round, that saving likely doesn't cover drafting and redoing rejected tokens. We didn't time drafting on its own.

### An unexplained difference

Feeding the same tokens in batches gives different logits from feeding them singly. Top-token agreement between the two was 91.7–96.7% on 60 tokens, while repeated single-token runs matched exactly. So greedy output with DSpark departs from plain decoding, which we saw at token 71 of one test. Against September API answers, neither path was clearly closer. Separately, re-scoring the final build repeated its 8K and 16K cases exactly, but changed its 32K cases slightly (NLL 0.3744 against 0.3738). We don't know the cause of either.

## 5. What the extra bits buy

### Test answers should match the weights

We first scored against ds4's stored API answers from September, which predate 1017. Our paper's-scheme build scored NLL 0.429 on them. Fresh Fireworks answers from 1017 gave it 0.326, and fresh answers from Fireworks' older model gave 0.378, on the same prompts. Each answer set has its own best possible score, at 0.216 and 0.201 for the two fresh sets. Still, the matching weights scored clearly closer, with a smaller gap to that score.

So we use only the 1017 answers below. Comparing results across answer sets, or with scores published against older answers, isn't safe.

### Results

All at a 90 GiB cache, against the Fireworks 1017 answers. "Short" is the 100 prompts, and "long" is the 9 prompts of 8K–32K tokens. The last row shows the answers' own NLL, roughly the best possible score.

| Build | Short: NLL | Short: agreement | Long: NLL | Long: agreement | Decode, temp 1 | Routed experts on disk |
|---|---:|---:|---:|---:|---:|---:|
| Paper's scheme | 0.326 | 92.2% | 0.488 | 87.5% | 11.3 tok/s | 208 GiB |
| Paper's scheme, 8-bit Engram | 0.331 | 91.6% | 0.488 | 87.5% | | 208 GiB |
| 3-bit floor | 0.285 | 93.9% | 0.403 | 91.8% | 10.7 tok/s | 223 GiB |
| 4-bit in layers 0–19 | 0.266 | 95.0% | 0.382 | 92.9% | 10.0 tok/s | 255 GiB |
| **4-bit in all layers** | **0.255** | **95.9%** | **0.374** | **95.0%** | **9.3 tok/s** | **285 GiB** |
| The answers' own NLL | 0.216 | | 0.313 | | | |

The 3-bit floor moves layers 4–7, 9–13 and 15–19 from 2-bit gate and up projections to 3-bit, and leaves the other layers unchanged. The 4-bit builds leave the three unused MTP layers at 2/2/3-bit. Later builds keep Engram at 4-bit.

Paired per-case NLL changes:

| Step | Short prompts | Long prompts |
|---|---:|---:|
| 8-bit Engram, against the paper's scheme | +0.004 ± 0.004 | 0.000 ± 0.020 |
| 3-bit floor, against the paper's scheme | -0.032 ± 0.009 | -0.086 ± 0.021 |
| 4-bit in layers 0–19, against the 3-bit floor | -0.023 ± 0.007 | -0.020 ± 0.012 |
| 4-bit in all layers, against layers 0–19 | -0.014 ± 0.005 | -0.009 ± 0.018 |

### Findings

- **The 2-bit layers cost the most.** Moving 14 layers to 3-bit was the largest single gain, for 15 GiB of disk and about 6% of speed.
- **Engram needed no extra precision on this build.** Its 4-bit rows match the originals at cosine 0.9968. Keeping 8 bits costs about 75 GiB and showed no measurable change. We tested this only on the paper's scheme, and the long-prompt error is about as large as some later gains.
- **The last step is the least certain.** Long-prompt agreement rose 2 points, but its NLL change is within error.
- **Bigger caches stop paying.** A 98 GiB cache added 2–5% to decode and made an 8K prompt's first token 22–26% slower, in one run on each of two builds, at about 51 s against about 42 s. We don't know why. Its peak of 109.6 GiB also sits close to the 112 GiB limit.

### The final build

| Measure | Value |
|---|---|
| Scheme | Affine 4-bit, group 64, in all 40 backbone layers. Engram 4-bit, group 32 |
| Disk | 414 GiB |
| Cache | 90 GiB |
| Peak MLX memory | 101.6 GiB |
| Decode | 9.3 tok/s at temperature 1, 9.7 tok/s at temperature 0 |
| First token, 8K prompt | 42–43 s |
| Time per 32K test case, with 64 tokens fed | about 100 s |

### Context length costs little memory

These are estimates from the runtime's code. It stores 1,280 bytes per compressed group in each of 4 layers, and layers 2, 8 and 14 compress by half. That comes to about 3.2 KB per token of context, or about 0.4 GiB at 128K and 3 GiB at the 1M context listed on DeepSeek's model card. The reference's docs say about 1 KB per token, and we haven't measured either. The practical costs lie elsewhere:

- **New text has to be read.** The final build read a cold 8K prompt at about 190 tok/s. At that rate, a 128K prompt would take about 11 minutes. Appending to a conversation is far cheaper, because the matching prefix is reused.
- **Only one conversation stays cached.** Editing early text, switching conversations or compacting history forces a reread.
- **Untested sizes.** On the paper's scheme at 64 GiB, decode stayed flat up to about 100K. Quality has been scored only up to 32K. Within our long set, the final build's scores don't fall from 8K to 32K (94.3%, 95.3% and 95.8% agreement), though that rests on 3 cases each.

## 6. Limits of this work

- **The final build has not run a coding benchmark or a long agent session.** The 19/20 result and all server testing belong to the paper's scheme at 64 GiB. Better agreement with the provider doesn't prove better code.
- **No check against DeepSeek's official code.** Agreement with a hosted provider is our only outside check on correctness. It can't separate a runtime bug from quantization loss or from bounded replay, which we left on for every score.
- **One provider, one sample.** We can't inspect Fireworks' setup, and its logprobs vary a little between identical requests. In 12 short cases our tokenization of the answer text differs from the provider's, so agreement skips them.
- **Small samples.** Most speed figures come from one run, on one prompt, over 200–300 decoded tokens. Long-prompt scores rest on 9 cases.
- **Source weights only partly verified.** One shard's hash was checked against Hugging Face, and the others match by size. The final build's 2,748 regions do verify against what the converter wrote.
- **No fair comparison with other builds.** ds4 publishes scores for its own Q2 and Q4 builds, against its September answers. Those can't be compared with our 1017 scores. Self-reported decode numbers elsewhere range from about 2 to about 22 tok/s on similar machines, on different builds, so another runtime may compute faster.
- **The benchmark leak isn't fixed.** Any rerun should first remove later package copies from the images. Those include copies of `requests` bundled inside pip, which we haven't examined. Other runs in our lab may have read the same copy.

## 7. Replicating this

You need the repository that holds this paper, an Apple Silicon Mac with about 128 GB, a copy of the weights, and a Linux or Git Bash machine that can reach both. The scripts expect GNU tools on that machine, and an SSH alias for the Mac named `mac` (or set `DS_HOST` to another alias), so define one in `~/.ssh/config`. Paths below are relative to the repository's root.

**1. Prepare the Mac.**

- Set the GPU limit, which needs your own admin access: `sudo sysctl iogpu.wired_limit_mb=114688`.
- Make a Python 3.12 environment with `mlx==0.32.2`, `numpy`, `tokenizers` and `xgrammar`. The scripts look for it at `~/vllm-metal/venv/bin/python`. To use another path, set `DSCONVERT_PY`, `DSSMOKE_PY` and `DSSERVE_PY`.
- Keep at least 540 GiB free: about 510 GiB at peak by our estimate, and the converter stops below 20 GiB.
- Unload anything else that uses the GPU.

**2. Get the sources, pinned.**

- Weights: the revision in section 2, 48 FP8 shards of about 475 GiB. Check their hashes first, which we didn't fully do.
- Reference runtime: extract the commit in section 2 to `reference/src/DeepInfer-Mac-a4df33c552591f4562e9d584f4faff641697b58a/`. Read `AUDIT.md`. Don't run its converter.

**3. Deploy the code.** This copies the runtime, scripts and test text to `~/dsconvert` and `~/deepinfer-smoke`:

```bash
DEPLOY_NAS=/path/to/DeepSeek-V4.1-Flash-1017 bash deploy.sh
```

**4. Build.** From the machine holding the weights:

```bash
export DSCONVERT_SRC=/path/to/DeepSeek-V4.1-Flash-1017
bash converter/stage.sh init
DSCONVERT_ARGS="--layer-bits 0-38=4,4,4" bash converter/stage.sh run
```

Our 338 GiB build took about 90 minutes at about 115 MiB/s, and this one should take somewhat longer. We assembled the final build from layer groups, so this exact one-step command hasn't run in full. Then verify the result on the Mac, using your environment's Python:

```bash
python -I ~/dsconvert/dsconvert.py verify --out ~/models/dsv41-mac
```

**5. Serve.** The server's sandbox is built in. Reach it through an SSH tunnel from other machines:

```bash
~/deepinfer-smoke/run-server.sh --cache-gb 90 --max-prompt-tokens 131072
```

**6. Measure speed.** Run these from `~/deepinfer-smoke` on the Mac. Each runs inside the sandbox:

```bash
./run-smoke.sh profile_decode.py --corpus corpus.txt --cache-gb 90 --tokens 300 --warmup 100 --replay 20 --cprofile
./run-smoke.sh dspark_speed.py --corpus corpus.txt --temperature 1
```

The replay must stay at about 20 tokens, or the cache churns and understates the compute ceiling.

**7. Score quality.** Get ds4 at commit `c97964b`. The prompts are in `gguf-tools/quality-testing/deepseek-v4.1-flash-20260910-general/prompts` and `gguf-tools/quality-testing/deepseek-v4.1-flash-20260911-long/prompts`. Collect fresh answers with your own provider key, on a machine with network access:

```bash
FW_KEY=... python3 -I smoke/collect_fireworks.py --prompts GENERAL_PROMPTS --out general --model deepseek-v4p1-flash-1017 --max-tokens 32
FW_KEY=... python3 -I smoke/collect_fireworks.py --prompts LONG_PROMPTS --out long --model deepseek-v4p1-flash-1017 --max-tokens 64
```

Copy both output folders to `~/deepinfer-smoke/quality/` on the Mac, then score them from `~/deepinfer-smoke`:

```bash
./run-smoke.sh score_official.py --set quality/general
./run-smoke.sh score_official.py --set quality/long
```

Check that the provider serves your exact weights, and compare scores only within one set of answers. Our prompt token counts equaled the provider's exactly, at 1,867 and 172,074 in total. Check this first, since a mismatch means your prompts aren't being rendered the same way.

**8. Run the coding benchmark, if you want it.** Pin the dataset and task images, cut off network access, and remove later package copies from the images. Then read the patches, since a pass only means the hidden tests pass.

### Results to expect

If your setup matches, expect scores close to our final row: about 0.255 and 95.9% on the short prompts, and about 0.374 and 95.0% on the long prompts. Exact values will vary, because your provider answers will be a new sample. Decode should land near 9–10 tok/s.

## 8. Recommendations

1. **Match test answers to the exact weights you run.** Otherwise results mix quantization loss with differences between releases.
2. **Spend spare bits on the experts first.** Start with the 2-bit layers, which gave the most quality per gigabyte on our tests.
3. **Don't assume Engram needs its original precision.** It showed no gain on the paper's scheme, so test it before spending 75 GiB.
4. **Profile before tuning reads.** On a fast SSD, compute took about two-thirds of each token. The read cost still grows with bits, so it's the next target once the build is chosen.
5. **Start at about 90 GiB of cache on a 128 GB machine.** At 98 GiB, first-token time got worse. We haven't tested 90 GiB in a long serving session.
6. **Review patches, and audit benchmark images.** Our best pass count included one fix copied from the image, and several passes hid real defects.

## 9. Open questions

- Does the 4-bit build do better on real coding tasks?
- Does a different runtime compute this model faster at comparable quality? ds4 is the obvious test.
- Can smarter read scheduling win back the speed that more bits cost? One ds4 fork reports large gains from this.
- Would the original FP4 experts close the remaining gap? They would be lossless, and at about 18.8 MB they're slightly smaller than our 19.9 MB records, but the runtime can't read them yet.
- How much quality does bounded replay cost on long prompts?
- Why do batched and single-token forwards differ, and which is closer to the official code?
- How does quality hold up from 32K to the 1M limit?

## References

- Haorui Li. *DeepInfer-Mac: Running a 750B-Class MoE on a 24 GB Laptop.* arXiv:2610.36564v1, 2026. https://arxiv.org/abs/2610.36564v1
- DeepInfer-Mac code. https://github.com/haoruilee/DeepInfer-Mac
- DeepSeek. *DeepSeek-V4.1-Flash-1017.* https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017
- MLX. https://github.com/ml-explore/mlx
- ds4 (DwarfStar), including the test prompts and its published scores. https://github.com/antirez/ds4
- ArgoDrive, a ds4 fork. https://github.com/argonautlabsai/argodrive
- Patched llama.cpp runtime. https://github.com/arnavprabhu/deepseek-v4-flash-mac
- mlx-node expert streaming. https://github.com/mlx-node/mlx-node/pull/322
- Jimenez et al. *SWE-bench.* https://www.swebench.com

## Appendix: the 20 coding tasks

All are from SWE-bench Verified. Task results are for the paper's scheme at a 64 GiB cache.

| Task | Result | Task | Result |
|---|---|---|---|
| django-11740 | Pass | django-11299 | Pass |
| sphinx-8621 | Pass | astropy-13453 | Pass |
| django-13512 | Pass | sympy-12096 | Pass |
| pytest-7490 | Pass | django-15741 | Pass |
| django-11999 | Pass | requests-6028 | Pass, assisted by the image |
| sphinx-9602 | Pass | django-15161 | Pass |
| django-17029 | Pass | django-14787 | Pass |
| django-15851 | Pass | django-15022 | Pass |
| matplotlib-25311 | Pass | django-13112 | Step limit, no patch |
| pytest-10081 | Pass | xarray-6461 | Pass |
