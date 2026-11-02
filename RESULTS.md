# Results: DeepSeek V4.1 Flash on a 128 GB Mac

All runs use **the reference runtime** (DeepInfer-Mac at `a4df33c`, reduced and sandboxed as [AUDIT.md](AUDIT.md) describes). Only `deepseek-fp4-r1`, `custom-deepseek-fp4-r1` and `custom-deepseek-spec-r1` use the final build with lossless FP4 experts ([QUALITY.md](QUALITY.md)). The second ran two hard Go tasks, passing `dagrun` and missing one `rowql` test (results in `mac-eval/RESULTS-CODING.md`, logs: [server](server/logs/server-eval-fp4-go.log), [relay](server/logs/relay-deepseek-fp4-go.log)). The third repeated those Go tasks with speculative decoding and the speed patches. It passed all five, and decode ran 1.5x faster ([review](eval/results/custom-go/custom-deepseek-spec-r1/REVIEW.md), logs: [server](server/logs/server-eval-spec-go.log), [relay](server/logs/relay-deepseek-spec-go.log)). Overnight runs on 2026-11-02 repeated it, ran it with DSpark off, and added two harder tasks ([report](eval/results/custom-go/OVERNIGHT-2026-11-02.md)). Every other result here uses **the paper's quantization scheme** (the [converter](converter/README.md)'s 338 GiB output). Our own runtime doesn't exist yet.

## SWE-20 on the FP4 build: 17 of 20 resolved

Code review: 10 of 20 mergeable, against 15 for the baseline ([REVIEW-deepseek-fp4-r1.md](eval/results/swe-round1/REVIEW-deepseek-fp4-r1.md)).

**This run gives no evidence that the FP4 build writes better code.** The pass gap is noise, and the review scores lean toward the baseline. The clear gain is time, because the model wrote and tested less.

Run on 2026-11-01 as `deepseek-fp4-r1`, with the baseline's harness settings. Differences: FP4 experts, a 90 GiB cache, and later package copies removed from each task container. Raw results: `local-llm-eval/eval/results/swe-round1/deepseek-fp4-r1/`. Logs: [server](server/logs/server-eval-fp4.log), [relay](server/logs/relay-deepseek-fp4.log).

| Run | Build | Solved | Mergeable | Review mean | Total time | Median task |
|---|---|---|---|---|---|---|
| `deepseek-fp4-r1` | **FP4, 90 GiB cache** | **17/20** | 10 | 3.70 | 4.1 h | 10.7 min |
| `deepseek-1017-r1` | Paper's scheme, 64 GiB cache | 19/20, 1 assisted | 15 | 4.15 | 7.7 h | 22.8 min |
| `mac8-128k-r1` | Qwen 27B 8-bit | 16/20 | about 10, code reading only | 3.5 | 5.4 h | 6.6 min |

| Task | FP4 | steps | min | score | Baseline | steps | min | score |
|---|---|---|---|---:|---|---|---|---:|
| django-11740 | ✓ | 19 | 11 | 3 | ✓ | 27 | 14 | 2 |
| sphinx-8621 | ✓ | 27 | 12 | 3 | ✓ | 19 | 27 | 5 |
| django-13512 | ✗ | 17 | 5 | 2 | ✓ | 26 | 12 | 5 |
| pytest-7490 | ✓ | 19 | 11 | 5 | ✓ | 43 | 53 | 3 |
| django-11999 | ✓ | 19 | 6 | 3 | ✓ | 18 | 8 | 5 |
| sphinx-9602 | ✗ | 27 | 21 | 3 | ✓ | 46 | 39 | 3 |
| django-17029 | ✓ | 8 | 3 | 5 | ✓ | 16 | 6 | 5 |
| django-15851 | ✓ | 10 | 4 | 5 | ✓ | 16 | 5 | 5 |
| matplotlib-25311 | ✓ | 47 | 22 | 3 | ✓ | 49 | 31 | 4 |
| django-11299 | ✓ | 12 | 4 | 5 | ✓ | 19 | 9 | 5 |
| astropy-13453 | ✓ | 27 | 12 | 5 | ✓ | 46 | 21 | 5 |
| sympy-12096 | ✓ | 33 | 17 | 3 | ✓ | 47 | 36 | 4 |
| django-15741 | ✓ | 12 | 4 | 5 | ✓ | 10 | 5 | 5 |
| requests-6028 | ✓ | 74 | 31 | 5 | ✓ assisted | 36 | 23 | 5 |
| django-15161 | ✓ | 39 | 21 | 2 | ✓ | 38 | 26 | 4 |
| django-14787 | ✓ | 13 | 6 | 5 | ✓ | 10 | 5 | 5 |
| django-15022 | ✓ | 24 | 20 | 4 | ✓ | 46 | 33 | 5 |
| django-13112 | ✗ wrong patch | 22 | 8 | 1 | ✗ step limit | 100 | 71 | 1 |
| pytest-10081 | ✓ | 17 | 8 | 4 | ✓ | 29 | 15 | 5 |
| xarray-6461 | ✓ | 54 | 20 | 3 | ✓ | 25 | 24 | 2 |

- **Failures:** all three submitted a wrong or partial patch. `django-13512` fixes only the edit form. `sphinx-9602` fixes the issue but fails a test that pins plain text nodes, which is mostly the test's fault. `django-13112` breaks working projects, and is worse than the baseline's empty result.
- **Against Qwen 8-bit:** a tie. 2 tasks gained (sphinx-8621, matplotlib-25311) and 1 lost (django-13112).
- **The baseline's defects:** `django-11740` and `sphinx-9602` are gone, and `xarray-6461` is mostly gone. New defects replace them: `django-15161` breaks pickling, and `matplotlib-25311` keeps dragging after `disconnect()`.
- **The leak:** closed for this run, as far as we can tell. No trajectory read a later copy. The `requests-6028` patch still matches gold byte for byte, most likely from memory, and two pip wheels in that image still hold the fix ([review](eval/results/swe-round1/REVIEW-deepseek-fp4-r1.md#4-the-leak-in-the-benchmark-image)).
- **Why it was faster:** behavior, not speed. Decode fell from 10.13 to 9.15 tok/s, and median prefill held at about 7 s. API calls fell from 666 to 520. Output tokens fell from 221,734 to 96,248.
- **Less hunting for the answer:** `pip download` fell from 15 uses in 9 tasks to 2 in 2. "Hidden test" fell from 149 mentions in 11 tasks to 4 in 1.
- **Setup:** no setup faults, reruns, server errors or swap growth, with swap flat at 36.56 MiB. Cache hit rate averaged 0.849. Peak prompt was 39.2K, so the 120K watcher never fired.

### Limits of this result

- **One run, with several changes at once.** The build, cache and images all changed. This can't say whether the build caused the terser behavior, or whether a second run would repeat it.
- **Different reviewers.** Different subagents scored each run, and this review's brief told them to break each patch. Treat one point as noise.
- **Not verified:** see the [review's caveats](eval/results/swe-round1/REVIEW-deepseek-fp4-r1.md#7-caveats).

## SWE-20 on the paper's scheme: 19 of 20 resolved, one of them assisted

Code review: 15 of 20 mergeable, against about 10 for Qwen 8-bit ([REVIEW-deepseek-1017-r1.md](eval/results/swe-round1/REVIEW-deepseek-1017-r1.md)). The review ran the patches and found three problems the hidden tests missed. It also found that `requests-6028` copied its fix from a later `requests` in the benchmark image.

Run on 2026-10-31 as `deepseek-1017-r1`, in the eval VM through `m5relay` and [dsserve](server/README.md). Same harness settings as `mac8-128k-r1` (`mac-eval/RESULTS-CODING.md`): mini-swe-agent 2.4.6, step limit 100, temperature 1.0, 16K output budget, 128K context, swebench scoring. Differences: top_p 1.0, thinking mode off, and our quantized build at a 64 GiB cache. Raw results: `local-llm-eval/eval/results/swe-round1/deepseek-1017-r1/`.

| Run | Model and machine | Solved | Total time |
|---|---|---|---|
| `deepseek-1017-r1` | **Mac, DeepSeek V4.1 Flash 1017, this build** | **19/20** | 7.7 h |
| `mac8-128k-r1` | Mac, Qwen 27B 8-bit | 16/20 | 5.4 h |
| `qwen-r1`, `qwen-r2` | PC, Qwen 27B IQ4_XS | 14/20, 13/20 | See RESULTS-CODING.md |

| Task | DeepSeek | steps | min | Qwen 8-bit | min | PC r1, r2 |
|---|---|---|---|---|---|---|
| django-11740 | ✓ | 27 | 14 | ✓ | 5 | ✓ ✓ |
| sphinx-8621 | ✓ | 19 | 27 | ✗ | 17 | ✗ ✓ |
| django-13512 | ✓ | 26 | 12 | ✗ | 4 | ✗ ✗ |
| pytest-7490 | ✓ | 43 | 53 | ✓ | 6 | ✓ ✓ |
| django-11999 | ✓ | 18 | 8 | ✓ | 6 | ✓ ✓ |
| sphinx-9602 | ✓ | 46 | 39 | ✗ | 28 | ✗ ✗ |
| django-17029 | ✓ | 16 | 6 | ✓ | 2 | ✓ ✓ |
| django-15851 | ✓ | 16 | 5 | ✓ | 2 | ✓ ✓ |
| matplotlib-25311 | ✓ | 49 | 31 | ✗ step limit | 66 | ✓ ctx |
| django-11299 | ✓ | 19 | 9 | ✓ | 5 | ✓ ✓ |
| astropy-13453 | ✓ | 46 | 21 | ✓ | 6 | ✓ ✓ |
| sympy-12096 | ✓ | 47 | 36 | ✓ | 17 | ✓ ✓ |
| django-15741 | ✓ | 10 | 5 | ✓ | 3 | ✓ ✓ |
| requests-6028 | ✓ | 36 | 23 | ✓ | 27 | ✓ ✓ |
| django-15161 | ✓ | 38 | 26 | ✓ | 18 | ✗ ✗ |
| django-14787 | ✓ | 10 | 5 | ✓ | 10 | ✓ ✗ |
| django-15022 | ✓ | 46 | 33 | ✓ | 40 | ✓ ctx |
| django-13112 | ✗ step limit, no patch | 100 | 71 | ✓ | 50 | ctx ✓ |
| pytest-10081 | ✓ | 29 | 15 | ✓ | 7 | ✓ ✓ |
| xarray-6461 | ✓ | 25 | 24 | ✓ | 6 | ✗ ✗ |

- **Against Qwen 8-bit:** 4 tasks gained (sphinx-8621, django-13512, sphinx-9602, matplotlib-25311) and 1 lost (django-13112). No Qwen run solved django-13512 or sphinx-9602.
- **The one failure:** django-13112 spent its last steps testing edge cases of a working diff and hit the 100-step limit without submitting. It scores as no patch. A 250-step rerun might solve it, but the protocol here is 100.
- **Speed:** 1.4× Qwen 8-bit's total time. Peak context was 101.6K, and steps at about 88K still spent only 3–8 s on prefill, so context size wasn't the bottleneck.
- **Setup:** no setup faults, relay errors or swap growth. One "tunnel down" log line at 07:47 was a false alarm: the same SSH process stayed up, and requests kept flowing. The 120K watcher never fired, so it remains untested.

### Limits of this result

- **One run.** A gap of a task or two is noise by this benchmark's own rule. Without the assisted task, the gap to Qwen 8-bit is two.
- **Resolved means the hidden tests pass, nothing more.** `django-11740` passes but crashes `makemigrations` when a nullable foreign key becomes required, and Qwen has the same bug. `xarray-6461` passes but keeps the wrong attributes on some inputs. `sphinx-9602` passes but can silently lose a few cross references.
- **One fix came from the benchmark image.** Each image's conda base environment holds `requests` 2.31. In `requests-6028` the model found and read that copy, then wrote the same fix as gold, comment included. Qwen's runs didn't read it. Qwen 8-bit solved that task on its own.
- **It repeatedly tried to find the real fix.** It ran `pip download` for later releases in at least 8 tasks (for example `django==4.2`, `sphinx==4.3.0`), and `git fsck` or `git log --all` for later commits. It also tried a `curl` in requests-6028. No network and cleaned history stopped those attempts. On real work, some would succeed.
- **It reasons about the grader.** "Hidden test" appears in 11 of its 20 trajectories, 149 times. Qwen's stored text has none, but Qwen's reasoning isn't in that text, so that comparison isn't fair. The commands are fairer: Qwen shows `pip` attempts in 2 tasks and history searches in 3, against 11 and 12 here, on a broad search that also catches harmless uses.

## Through the server

Run on 2026-10-31 with `m5probe`, unchanged, through an SSH tunnel to [dsserve](server/README.md) at a 64 GiB cache. Raw output: [m5probe-20261031.txt](server/logs/m5probe-20261031.txt).

| Check | Result |
|---|---|
| Tools | Pass: `get_weather({"city": "Lisbon"})` |
| JSON schema | Pass, with correct facts about Go |
| Vision | Not run: this server handles text only |

| Prompt tokens | First token | Prefill | Decode |
|---|---|---|---|
| 824 | 12.4 s | 66 tok/s | 9.9 tok/s |
| 7,115 | 32.7 s | 218 tok/s | 9.6 tok/s |
| 29,328 | 113.6 s | 258 tok/s | 9.8 tok/s |

**Agent session** (a 27K fixed context, then one new question per turn):

| Turn | Prompt tokens | First token | Decode |
|---|---|---|---|
| 1 | 27,307 | 101.6 s | 9.6 tok/s |
| 2 | 27,435 | 2.2 s | 10.2 tok/s |
| 3 | 27,519 | 1.5 s | 10.4 tok/s |
| 4 | 27,597 | 1.7 s | 9.8 tok/s |

**Two requests at once** (1K tokens each): both succeeded, one after the other, in 37 s. Each still decoded at 9.6 tok/s, but total throughput fell to 3.4 tok/s, since most of the time went to prefill.

Swap stayed at 1.44 MiB. These numbers match the direct tests below, so the server adds no visible cost.

**Compared with the current baseline:** the oMLX engine runs Qwen 27B 8-bit at about 900 tok/s read and 18 tok/s write ([PLAN.md](PLAN.md)). This setup is about a third of that on prefill and about half on decode, and it runs a far larger model. Answer quality on real work is still unmeasured.

## Long prompts

Run on 2026-10-31 with [long_prompt.py](smoke/long_prompt.py). Raw log: [long-20261031.log](smoke/logs/long-20261031.log). It also holds the failed first attempts at 8K and 32K with a 32 GiB cache: our test text contained a special token, which we then replaced.

Each row is one fresh process with an empty cache, one greedy 64-token reply, then one follow-up turn of up to 32 tokens.

| Cache | Prompt tokens | First token | Prefill | Decode | Follow-up first token | Follow-up decode | MLX peak |
|---|---|---|---|---|---|---|---|
| 32 GiB | 1,018 | 15.3 s | 67 tok/s | 7.8 tok/s | 2.4 s | 7.8 tok/s | 42.1 GiB |
| 32 GiB | 8,018 | 34.5 s | 232 tok/s | 8.1 tok/s | 2.4 s | 7.9 tok/s | 44.4 GiB |
| 32 GiB | 32,018 | 123.2 s | 260 tok/s | 8.0 tok/s | 2.5 s | 8.1 tok/s | 44.5 GiB |
| 64 GiB | 1,018 | 14.6 s | 70 tok/s | 9.3 tok/s | 1.7 s | 11.2 tok/s | 73.4 GiB |
| 64 GiB | 8,018 | 36.1 s | 222 tok/s | 9.3 tok/s | 1.7 s | 11.0 tok/s | 75.7 GiB |
| 64 GiB | 32,018 | 119.7 s | 268 tok/s | 9.1 tok/s | 1.9 s | 10.3 tok/s | 75.8 GiB |

Swap stayed at 1.44 MiB throughout.

### What this shows

- **Decode doesn't slow with context**, at least up to 32K tokens.
- **Prefix reuse works.** Follow-ups reused all but 16 tokens and started in about 2 seconds at every size.
- **A bigger cache helps decode, not prefill.** Going from 32 to 64 GiB raised decode by about 15–40% and left prefill about the same.
- **The first prompt is the cost.** A new 32K prompt takes about 2 minutes. So does an edit near the start of a long prompt, because reuse only covers a matching prefix.
- **Compared with the paper's Air:** it reports 145 s at 1K tokens, 309 s at 3.8K, and 0.21–0.72 tok/s decode. The prompts differ, so this comparison is only rough.

### What this doesn't show

- **Bounded replay shapes the prefill number.** The runtime sends all prompt tokens through layers 0–20, but only the last 140 through layers 21–39 (`engine.py:4`). Those later layers see the rest of the prompt only through the compressed KV. DeepInfer does the same by default. Whether answers hold up on long prompts is an open quality question.
- **Reliability of the numbers:** one run per row, 64 output tokens, one body of text (DeepSeek's own code and docs).
- **Correctness:** the summaries read as accurate for that text, but nothing compares them with DeepSeek's official code.
- **Larger prompts:** nothing above 32K tokens was tested.
- **Other cache sizes:** the plan's 95 GiB case didn't run.

## Short prompts

See [AUDIT.md](AUDIT.md#smoke-test-result): sensible answers at 7–9 tok/s on three prompts of under 30 tokens.
