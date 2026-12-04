# DeepSeek V4.1 Flash on a 128 GB Mac, by SSD expert streaming

The goal: run **DeepSeek V4.1 Flash** on **a Mac with 128 GB of unified memory** at a useful speed. The model is too big to sit in memory. The approach: keep only the small dense part resident, and stream the routed experts from the internal SSD on demand.

The paper that inspired this, and its code, show this working on a 24 GB MacBook Air. We rebuilt the method for the Mac, with that code as a reference, and then wrote our own engine. The original handoff plan is in [PLAN.md](PLAN.md).

## Speed

Measured on the Mac (M5 Max, 128 GB, 1 TB internal SSD), one request at a time. Two engines can serve the model: **dsnative**, our own, and the **reference runtime** from the paper that inspired this, with our speed patches.

| Measure | dsnative | Reference runtime |
|---|---|---|
| **Decode**, replies in a real agent session | **19.5 tok/s** exact | about 15 tok/s with DSpark and our patches, about 10 without |
| Decode, with options | 21.4 tok/s with a second-drive mirror. About 22–23 tok/s in the optional no-wait mode, at +0.1–0.4% NLL | |
| Prefill, an agent session's prompt turns | 96 tok/s; 103–118 tok/s on large tool results | 81 tok/s |
| A recorded agent session, end to end | **386 s** | 673 s |
| First token, new prompt | about 15 s for a 1,700-token tool result, 52 s for 6,144 tokens from a cold cache | about 2 min for 32K tokens from a cold cache |
| First token, follow-up turn | a few seconds: both reuse the matching prefix | about 2 s |
| Context | 131,072 tokens | 131,072 tokens |

- **For comparison:** the paper that inspired this decoded at 0.21–0.72 tok/s on its 24 GB MacBook Air.
- **Target:** 20–25 tok/s with no loss of quality ([TODO.md](TODO.md#target)).
- **Sources:** [native/TODO.md](native/TODO.md#a-realistic-session) for dsnative and the session, [PERFORMANCE.md](PERFORMANCE.md) for the reference runtime, and [RESULTS.md](RESULTS.md) for first-token times.

## Where it stands

- **Two engines serve the same API.** The reference runtime is reduced and sandboxed ([AUDIT.md](AUDIT.md)). Our own engine, [dsnative](native/README.md), is the faster of the two.
- **The build** keeps the original FP4 experts, losslessly: 398 GiB on the Mac's SSD, with a 90–95 GiB expert cache.
- **Coding:** 17/20 on our SWE-20 set, and all seven custom Go tasks passed at least once ([RESULTS.md](RESULTS.md), [Go runs](eval/results/custom-go/OVERNIGHT-2026-11-02.md)).
- **Serving:** [dsserve](server/README.md) gives an OpenAI-compatible API on the Mac's loopback, used by agents in the eval VM through a relay on the PC.

## What's original here

Almost everything. The one exception is the reference runtime, which we run as a second engine with a few patches. Ours: about 19,000 lines of code (not counting logs or agent output), about 66,000 words of write-up, and the raw logs behind every figure.

**New code**
- **[dsnative](native/README.md)**, our own engine (about 11,300 lines of C, Objective-C and Metal, plus tests). It reads the same build as the reference runtime. Highlights:
  - It queues whole layers on the GPU and syncs about once per layer. The reference runtime is limited by MLX's per-op overhead, not by the GPU.
  - It routes provisionally two layers ahead, so expert reads start early.
  - Attention runs on the matrix units.
  - It prefills layer by layer, and the result is bit-identical to decoding one token at a time.
  - It can mirror the experts on a second drive and split each read 70/30 across both drives. Together they read at 19.7 GB/s, against 14.0 for the internal drive alone.
  - Every op is checked against the reference runtime. Top-token agreement sits at the reference's own noise floor.
- **[dsserve](server/README.md)** (about 1,300 lines), the server. It speaks the OpenAI chat API, with tool calls, JSON grammars and prefix reuse. It can run either engine, and it runs inside a macOS sandbox.
- **[A local converter](converter/README.md)** (about 1,000 lines). It makes no network calls, verifies the build against hashes, and can keep DeepSeek's FP4 experts exactly.
- **Measurement and eval tools** (about 5,400 lines in `smoke/`, `tools/` and `eval/`). They profile decode, score output against a hosted provider, relay agents to the Mac and run the coding harness.

**New findings** (details in [PAPER.md](PAPER.md), [PERFORMANCE.md](PERFORMANCE.md) and [native/](native/README.md))
- **Lossless FP4 experts give the best quality, at no cost in speed.** Agreement with the hosted model rose from 92.2% to 97.6% on short prompts, and from 87.5% to 96.4% on 8K–32K prompts.
- **Quality tests must use the same weights.** The paper that inspired this compared different model releases. We scored against fresh answers from the exact release we ran.
- **Per-op overhead, not the SSD, held the reference runtime back.** That finding led to dsnative.
- **The host process matters to Metal.** The same engine prefilled at 83 tok/s under the venv's Python, and at 133 under a main program built on the Mac. Under launchd, the servers also needed `ProcessType Interactive` to reach full speed.
- **Agent coding results:** patch review found real defects that the hidden tests missed. One pass copied its fix from a package left in the benchmark image.
- **Better scores didn't mean better code.** The FP4 build matched the hosted model more closely. Yet reviewers rated fewer of its patches mergeable, though one run can't separate that gap from chance.

## What's in this folder

| Path | What it is |
|---|---|
| [PAPER.md](PAPER.md) | **Start here to replicate this.** The full write-up: method, results, limits and steps |
| [PLAN.md](PLAN.md) | The handoff plan: phases, decisions, rules, and what done looks like |
| [AUDIT.md](AUDIT.md) | Audit of the reference runtime, and the sandboxed smoke test: our build generates sensible text at 7–9 tok/s on short prompts |
| [smoke/](smoke/smoke.py) | The test drivers, sandbox script and logs |
| [server/](server/README.md) | `dsserve`: a sandboxed OpenAI-compatible server on `127.0.0.1`, built on the reference runtime |
| [RESULTS.md](RESULTS.md) | Coding results, and measured speed and memory before the speed work: about 2 minutes to first token at 32K tokens, 2-second follow-ups, 8–11 tok/s decode |
| [PERFORMANCE.md](PERFORMANCE.md) | Where decode time goes, the speed patches and speculative decoding that brought it to about 15 tok/s, and what's left |
| [docs/speed-brainstorm-fable.md](docs/speed-brainstorm-fable.md) | An independent analysis of the compute profile, with speed ideas we then tested |
| [docs/argodrive-reads.md](docs/argodrive-reads.md) | What ArgoDrive changed to read experts faster, and what could transfer here |
| [eval/](eval/README.md) | Coding runs, reviews, tasks and harness scripts |
| [tools/](tools/) | Source of the relay (`m5relay`) and server probe (`m5probe`) |
| [QUALITY.md](QUALITY.md) | Our build scored against official API output, and compared with ds4's Q2 and Q4 builds |
| [native/](native/README.md) | dsnative, our own engine in C, Objective-C and Metal. It decodes, prefills, and serves through dsserve |
| [converter/](converter/README.md) | Our local converter (Plan Phase 2). No network calls. The current 398 GiB build, with lossless FP4 experts, is on the Mac at `~/models/dsv41-mac` |
| `paper/2610.36564v1.pdf`, `paper/2610.36564v1.html` | The paper that inspired this, downloaded 2026-10-29 |
| `reference/DeepInfer-Mac-a4df33c552591f4562e9d584f4faff641697b58a.tar.gz` | The reference code at commit `a4df33c`, as GitHub's archive tarball |
| `reference/src/DeepInfer-Mac-a4df33c…/` | The same tarball, extracted for reading. **Nothing in it has been run or installed.** |
| `SHA256SUMS` | Hashes of the three downloads |

## The paper that inspired this

**"DeepInfer-Mac: Running a 750B-Class MoE on a 24 GB Laptop"**, Haorui Li, arXiv **2610.36564v1** (2026-10-27).
- Abstract and HTML: https://arxiv.org/abs/2610.36564v1, https://arxiv.org/html/2610.36564v1
- PDF: https://arxiv.org/pdf/2610.36564v1

What it claims (from its text and tables, as read on 2026-10-29):
- **Hardware:** MacBook Air M4, 10-core GPU, 24 GB, 1 TB SSD.
- **Model:** DeepSeek V4.1 Flash. 748.5B text weights in 40 layers. Each layer has 384 routed experts, picks 6 of them per token, and adds a shared expert. A 196B-parameter **Engram** table is addressed by n-gram hashes of the tokens.
- **Conversion:** a mixed low-bit build of **337.6 GiB** on SSD: routed experts 208.3 GiB, Engram 114.4 GiB. Experts use 2/3/4-bit affine quantization, group size 64, chosen per layer: mostly 3-bit, some layers 2-bit, layer 39 at 4-bit. The dense FP8 weights become MXFP8.
- **Memory:** **7.6 GiB resident** (attention, routers, shared experts, output head), plus a 4.5 GiB LRU expert cache. Peak footprint 12.9–16.7 GiB.
- **Speed on the Air:** decode **0.21–0.72 tok/s** end to end; 0.77–1.11 tok/s in a matched-schedule test, where next-layer expert speculation added ~21% throughput for ~5% more data read. About 2.0–2.1 GiB of expert reads per token. Time to first token 26–65 s for short prompts, 145 s at 1K tokens, 309 s at 3.8K.
- **Quality evidence:** thin. 78 regression tests pass, and a token-agreement check (87.2%) compares different model revisions. There is no same-revision benchmark.

## The reference code

**DeepInfer-Mac**: https://github.com/haoruilee/DeepInfer-Mac. Apache-2.0. One author. 4 stars. Created 2026-10-20, last push 2026-10-25. Pinned here at commit `a4df33c552591f4562e9d584f4faff641697b58a`.

- **Stack:** Python 3.11+ on MLX (Apple Silicon only, no CUDA). About 3,800 lines in `deepinfer_mac/`. Runtime dependencies (`pyproject.toml`): `mlx>=0.30`, `numpy`, `safetensors`, `tokenizers`, `requests`, `xgrammar`, `deepseek-recipe`, `fastapi`, `uvicorn`. Tests also need `torch>=2.8`.
- **What it ports:** a port of DeepSeek's official reference model (`inference/model.py` in the model repo) and of model-side features from DeepSeek's DeepInfer (https://github.com/deepseek-ai/DeepInfer). Chat rendering uses https://github.com/deepseek-ai/deepseek-recipe.
- **Where things are:**

| File | Lines | Role |
|---|---|---|
| `deepinfer_mac/model/model.py` | 968 | The model: window + compressed sparse attention with a two-level indexer, cross-layer KV sharing, Hyper-Connections, the 384-expert MoE |
| `deepinfer_mac/model/engram.py` | 237 | Engram n-gram lookup |
| `deepinfer_mac/model/ops.py` | 218 | Ops, including a custom Metal kernel for the indexer reduction |
| `deepinfer_mac/store.py` | 284 | The expert store: page-aligned records, `preadv` with `F_NOCACHE` into preallocated slabs, the LRU cache |
| `deepinfer_mac/engine.py` | 412 | The decode loop, sampling, prefix reuse, chat rendering |
| `deepinfer_mac/dspark.py` | 253 | DSpark speculative decoding |
| `deepinfer_mac/convert/remote.py`, `convert/hf.py` | 340, 166 | The converter: range-reads the FP8 safetensors shards over HTTP and writes the build |
| `deepinfer_mac/format.py`, `quant.py`, `weights.py` | 92, 128, 80 | On-disk layout and quantization |
| `deepinfer_mac/server.py` | 215 | OpenAI / Anthropic / Responses-compatible HTTP server |
| `docs/architecture.md` | | A clear one-page overview, with a decode-step diagram |
| `scripts/`, `paper/logs/` | | Benchmarks, parity checks (`real_check.py`), scoring (`score_api.py`), raw logs |

- **Audit notes (read only, 2026-10-29). Read these before running any of it:**
  - **The converter downloads from ModelScope first**, a China-hosted mirror, and Hugging Face second (`ENDPOINTS` in `convert/hf.py`).
  - **For ModelScope hosts it bypasses the system proxy.** It resolves DNS through `223.5.5.5`, a public resolver, and binds sockets to the physical network interface (`IP_BOUND_IF`). The comment says this avoids metered proxies in China. It isn't hidden or malicious-looking, but it changes how traffic leaves the machine.
  - **Downloads aren't pinned or verified.** It reads `resolve/main` (or `master`), with no revision pin, and it never checks a sha256.
  - **It always downloads.** The converter has no local-source option. It reads repo `deepseek-ai/DeepSeek-V4.1-Flash-1017` over HTTP.
  - **Other subprocess calls** are `route -n get default` and `dig` (converter), and `ps` and `route` (`doctor.py`). No `eval`, `exec` or pickle loading was found.

## Our context

- **Evaluation material:** results, reviews, tasks, harness scripts and tools are indexed in [eval/README.md](eval/README.md).
- **The Mac:** Apple M5 Max, 128 GB, macOS 27.2, 1 TB internal SSD. Setup: the Mac setup notes in the separate `system-setup` project. Model evaluation: `mac-eval\README.md`.
- **Memory:** the GPU wired-memory limit is raised to 112 GB at every boot (`iogpu.wired_limit_mb=114688`).
- **Why not Unsloth's 1-bit GGUF:** its smallest build (UD-IQ1_S, 233 GB) needs about **122 GB resident**, which is over that limit (https://unsloth.ai/docs/models/deepseek-v4.1-flash). The streaming approach needs ~8 GB resident, plus a cache as big as we choose.
- **The weights we already have:** `\\nas\test\ai-models\DeepSeek-V4.1-Flash-1017` (mapped as `N:` on the PC; the NAS is 192.168.0.3). It holds 48 FP8 safetensors shards, ~475 GiB, plus `inference/` (the official `model.py`, `kernel.py`, `convert.py`, `engram.py`, `generate.py`) and `encoding/`.
  - This is the **-1017 release**, a minor update to V4.1 Flash with different weights. Shard 43's sha256 (`4ae12b94…`) matches `deepseek-ai/DeepSeek-V4.1-Flash-1017` at `1bae0e1088993b9b82de08f59de5be5a34e42170` (2026-10-17). The `old/` copy matches the original repo instead (`d762b688…`).
  - `N:\ai-models\notes.md` is wrong on this: it calls the weights the same and maps this folder to the original repo at `314113f8a7da`.
  - **Only that one shard has been hash-checked.** The rest match by size.
- **Why the Mac should beat the paper that inspired this:** with ~95 GB of the 112 GB budget left for the expert cache, about half of the 208 GiB of experts stay in memory, against ~2% on the Air.
  - A review agent's early estimate was 2–6 tok/s decode. Measured decode is about 10 tok/s plain, and about 15 tok/s with speculative decoding ([PERFORMANCE.md](PERFORMANCE.md)).

## Working on this repo

Code runs on the Mac, which has no working git. So this PC holds the repo, and [deploy.sh](deploy.sh) copies the code across. `./deploy.sh --check` compares the two. [reference/](reference/) and [paper/](paper/) are untracked third-party downloads, pinned by `SHA256SUMS`. The code and docs are licensed under [Apache-2.0](LICENSE). See [NOTICE](NOTICE) for credits, [TODO.md](TODO.md) for open work and [GLOSSARY.md](GLOSSARY.md) for terms.
