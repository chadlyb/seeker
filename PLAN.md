# Handoff plan: re-implement SSD expert streaming for DeepSeek V4.1 Flash on a 128 GB Mac

Read [README.md](README.md) first. It summarizes the paper, the reference code, the audit notes and our machine. This file is the plan.

## Goal and what done looks like

Run DeepSeek V4.1 Flash on the Mac from our own implementation, written with DeepInfer-Mac as a reference, not by running DeepInfer-Mac.

Done means all of these hold:
1. **Correct:** layer outputs match DeepSeek's official reference (`inference/model.py`) within stated tolerances, on random small configs and on real converted layers. A short generation is coherent and agrees with the reference on the same prompt.
2. **Measured:** decode tok/s, time to first token at 1K / 8K / 32K prompt tokens, expert hit rate, SSD bytes per token, and peak memory, at two or more cache sizes. All are recorded in a results doc with raw logs kept.
3. **Usable:** an OpenAI-compatible server on the Mac, bound to `127.0.0.1` only. `mac-eval/m5probe` (tools, JSON, speed, agent caching) should run against it unchanged.
4. **Documented:** README, TODO and GLOSSARY in the implementation's repo, kept current, plus an ARCHITECTURE doc.

Out of scope for now: images (the model's vision path), multi-machine setups, and anything that changes macOS security settings.

## Decisions for the user (ask before starting the affected phase)

1. **Language.** The user prefers Go for durable software. MLX has no Go binding, so the options are:
   - **Python + MLX** for the engine. This is MLX's main API and the reference's language, the quickest route to parity.
   - **Swift + mlx-swift**, more durable, but less tooling and the reference must be translated.
   - **C++ MLX**.
   - Go fits the parts that need no MLX: the converter, which writes MLX's affine-quantized layout (a simple, documented format), the SSD benchmark, and an HTTP front end.
   - Suggested split: Python + MLX engine, Go converter and tools. Ask.
2. **Weight source.** Convert from our NAS copy (no download, but hash-check it first), or download from Hugging Face (510 GB) at a **pinned revision** with sha256 checks. Recommendation: NAS, after hash-checking. The reference converter only downloads, so ours needs a local-source path either way.
3. **Quantization.** Start with the paper's scheme (mostly 3-bit experts, 2-bit in the layers it lists, 4-bit in layer 39, MXFP8 dense, 4-bit Engram) for comparability. With 128 GB, a higher-precision build (4-bit experts throughout, ~280 GB estimated) may be worth it later.
4. **Installs.** Every install needs approval (see Rules): `uv` and Python packages in a new venv, MLX version, and anything for the oracle (PyTorch, `deepseek-recipe`, `xgrammar`).

## Rules for this work (the user's, non-negotiable)

- **Installs:** propose every install first, with the exact version, the official source and how it will be verified (hash, signature). Install only after a yes. Don't use `curl | bash`. Read scripts before running them. Prefer the standard library and few dependencies.
- **Don't run the reference code** until its audit (Phase 1) is done and the user agrees. Don't run its converter at all, since it bypasses the proxy and doesn't verify downloads (README, audit notes). Read it, port it.
- **Security settings** (firewall, sshd, SIP, sudoers) are the user's to change. Draft the command, explain it, and let them run it.
- **Network:** the server binds to `127.0.0.1`. The PC reaches it through the SSH tunnel (`ssh -N -L 127.0.0.1:<port>:127.0.0.1:<port> mac`).
- **Docs:** keep README.md, TODO.md and GLOSSARY.md in the implementation's repo current, plus topical docs (ARCHITECTURE.md, a results doc). Short sentences, active voice, bullets for 3+ items, cite sources. Keep raw logs in separate files and link them.
- **Ask** when a decision is the user's, or when something has security implications.

## Machine facts you'll need

- **Access:** from the PC, `ssh mac` (user `rewt`, key-only, `BatchMode yes`). No `sudo` without the user. For one-off commands, use `ssh -n -o ClearAllForwardings=yes mac '…'`, since the config's `LocalForward 1234` otherwise binds a port.
- **No Command Line Tools on the Mac:** `/usr/bin/python3` and `/usr/bin/git` are stubs that fail. Use a venv Python. Fetch source as tarballs, not with `git`.
  - An approved uv 0.9.18 binary is at `~/vllm-metal/bin/uv`. Its venv, `~/vllm-metal/venv`, has Python 3.12 with mlx 0.32.2, mlx-lm 0.32.0 and mlx-vlm 0.7.6. Use it to look, but make a **new venv** for this project.
- **The user's shell is zsh:** unquoted variables don't word-split.
- **Memory:** the GPU wired limit is 112 GB, set at boot by the `gpu-wired-limit` LaunchDaemon. Keep ~16 GB for macOS.
- **llmster shares the box:** it starts at boot and serves `127.0.0.1:1234`. **Unload its models before every run** (`lms unload --all`), or they compete for memory.
- **The benchmark is paused** (2026-10-30), so the Mac is free for this work. Check `mac-eval/TODO.md` first anyway. The PC's port 8080 relay and tunnel are stopped.
- **Disk: 618 GiB free on 2026-10-30, after the user cleared the oMLX prompt cache.** A 338 GiB build needs ~360 GB free, so it fits, but staging the whole ~475 GiB FP8 source alongside it does not. So convert one shard at a time from the NAS copy, deleting each after use, or keep the build and the source from overlapping.
  - llmster's oMLX prompt cache regrows whenever llmster serves MLX models. It reached ~309 GB in a day, and its 192 GiB cache cap did not trim it. So avoid heavy llmster use during conversion.
  - More to free, each only with the user's explicit OK: `~/models-src/Nanbeige` (62 GB, also on the NAS), `~/Downloads/llmster-0.0.27-1-verify` (~1.5 GB). Check `df -h /` before converting.
  - The user runs permanent deletes themselves; the command is in `mac-eval/TODO.md`.
- **Copying from the NAS:** a push script in the separate `system-setup` project streams tar over SSH from the PC, at ~118 MiB/s, so ~475 GiB takes ~70 min. The Mac can't resolve the name `nas`, and has no NAS credentials.
- **Lessons from the benchmark** (`mac-eval/RESULTS-CODING.md`):
  - LiteLLM clients give up after 600 s without bytes, so a slow engine needs streaming or keep-alive bytes. `m5relay` does this for non-streaming requests. At 2–6 tok/s this will matter a lot.
  - Client-side token estimates run ~8% under real counts, so leave headroom when an agent harness manages context.
  - `m5probe` needs `-url`. Git Bash rewrites `/Users/...` arguments for Windows programs; set `MSYS_NO_PATHCONV=1`.
  - The oMLX engine (in llmster) is the speed baseline: Qwen 27B 8-bit reads ~900 tok/s and writes ~18 tok/s.
- **Background daemons:** `audiomxd` (~72% of a core) and `configd` (~42%) were spinning since boot on 2026-10-29. Uninvestigated. Note them if they skew measurements.

## Phases

### Phase 0: groundwork (no installs)
1. **Measure the SSD.** Sustained sequential reads and random 12–20 MB reads, the size of an expert record. Use `dd` on a fresh file of 20 GB or more, read back after the page cache is cold. A cold cache needs `sudo purge` (the user runs it) or a file larger than RAM. Also try parallel readers, since the reference uses several IO threads. This sets the I/O ceiling on tok/s.
2. **Hash-check the NAS copy** of `DeepSeek-V4.1-Flash-1017` against Hugging Face's per-file sha256 at a pinned revision: repo `deepseek-ai/DeepSeek-V4.1-Flash-1017`, `1bae0e1088993b9b82de08f59de5be5a34e42170`. (`notes.md` names the original repo's `314113f8a7da`, which holds different weights.) Get the hashes from the HF API, not by downloading the shards. Parked unless a problem calls for it; see [converter/TODO.md](converter/TODO.md).
3. **Back-of-envelope model:** with the measured SSD speed, estimate tok/s against cache size, for hit rates of 40–90%. This tells us how big a cache is worth.

### Phase 1: study and audit (read only)
1. **Read the paper and the reference.** Start with `docs/architecture.md`, then `store.py`, `model/model.py`, `model/engram.py`, `format.py`, `quant.py` and `convert/remote.py`.
2. **Read the official reference** on the NAS: `inference/model.py`, `kernel.py`, `engram.py`, `convert.py`, `config.json`. It's the oracle.
3. **Write ARCHITECTURE.md** for our implementation: the on-disk format, the resident set, the expert store, the decode loop, prefill, and where each piece comes from in the reference (file and line).
4. **Finish the audit** ([AUDIT.md](AUDIT.md) covers the text-only runtime; `server.py`, `dspark.py` and `deepseek-recipe` still need a full read): list every network call, subprocess call and native extension in the reference, plus its dependency tree. Vet `deepseek-recipe` (official DeepSeek GitHub, https://github.com/deepseek-ai/deepseek-recipe) and `xgrammar`.

### Phase 2: converter

**Status:** written in [converter/](converter/README.md), in Python on the Mac, because Smart App Control blocks Go on the PC. The full build is at `~/models/dsv41-mac` on the Mac, and its hashes verify ([results](converter/ARCHITECTURE.md#measured-on-real-data)). Step 3's byte comparison with the reference remains open. The NAS hash check is parked until a problem calls for it ([TODO](converter/TODO.md)).

1. **Read from local files.** Take the FP8 safetensors shards from local disk (staged on the Mac from the NAS) and write the build: dense MXFP8, expert records page-aligned in the paper's per-layer bit scheme, Engram rows at 4-bit, plus an index and metadata.
2. **Make it restartable and verifiable.** Write a manifest with per-file hashes, so a rerun skips finished parts.
3. **Check it:** dequantize a sample of experts and compare with the FP8 source (error statistics per layer). Compare a few records byte for byte with the reference converter's output for the same tensor, by porting its record-writing function, not by running its downloader.

### Phase 3: runtime

**Status:** started as [dsnative](native/README.md), in C, Objective-C and Metal. Its milestones are in [native/TODO.md](native/TODO.md).

1. **Resident set:** load the dense weights. Prove memory stays near ~8 GB.
2. **Expert store:** page-aligned reads straight into preallocated MLX buffers, bypassing the page cache (`F_NOCACHE`, `preadv`), an LRU over slots, and parallel IO threads. Benchmark it alone against the Phase 0 SSD numbers.
3. **The model forward pass,** ported op for op from the official reference: attention with the indexer, cross-layer KV, Hyper-Connections, the MoE with routing, and Engram lookups.
4. **Decode loop:** one sync per layer for the routing decision, misses read while hits compute, then next-layer speculation (`--spec-k`) and lookahead.
5. **Prefill:** chunked, with the reference's bounded replay for the decoder layers, and prefix reuse across turns.

### Phase 4: correctness
1. **Parity tests against the oracle** on small random configs (the reference's `tests/test_parity.py` approach). This needs the oracle runnable on CPU, which means PyTorch in its own venv, an install to propose.
2. **Real-layer checks** on converted layers (the reference's `scripts/real_check.py` approach).
3. **End to end:** greedy generations on fixed prompts, compared with the oracle where feasible. Then a small task eval, for example a few `mac-eval` probes and one coding task, before anyone trusts it.

### Phase 5: performance

**Status:** done on the reference runtime. Real agent sessions decode at about 15 tok/s with speculative decoding and our speed patches, against 0.21–0.72 on the paper's Air. The current target is 20–25 tok/s ([PERFORMANCE.md](PERFORMANCE.md), [TODO.md](TODO.md#target)).

1. **Sweep cache size** (for example 32 / 64 / 95 GB), lookahead and speculation. Record tok/s, hit rate, SSD bytes per token, time to first token and peak memory.
2. **Compare** with the paper's Air numbers and with the Phase 0 estimate. Explain any gap.
3. **Write a results doc** with raw logs kept separately.

### Phase 6: serving

**Status:** [dsserve](server/README.md) meets steps 1 and 2, on the sandboxed reference runtime rather than our own. Tools, JSON, speed and agent checks pass in `m5probe`.

1. **Build an OpenAI-compatible `/v1/chat/completions`** on `127.0.0.1`, with streaming, tool calls in DeepSeek's format, and JSON-schema output if feasible.
2. **Check it with `m5probe`** from the PC through a tunnel.
3. **Optional, only if the user asks:** a launchd job, and an `m5relay` alias for the eval VM.

## Risks and open questions

- **Quality:** the paper has no same-revision benchmark. Our own eval in Phase 4 is the first real check.
- **SSD speed** decides everything. If sustained random reads land well under ~5 GB/s, expect the low end of 2–6 tok/s, or below.
- **Swap:** the paper saw swap grow. Watch `sysctl vm.swapusage` and memory pressure during runs.
- **Prefill** may be slow with long prompts, even with most experts cached. Measure before promising agent use.
- **The reference is new** (one author, a week old). Expect bugs. The official `inference/model.py` is the source of truth, not the port.
- **Fallback:** DeepSeek **V4** Flash (284B, ~13B active) fits fully in memory at 2–3 bit in the existing llmster + oMLX stack, with no new engine.

## Pointers

- Paper: https://arxiv.org/abs/2610.36564v1 (local copies in `paper/`)
- Reference code: https://github.com/haoruilee/DeepInfer-Mac at `a4df33c552591f4562e9d584f4faff641697b58a` (local copy in `reference/`)
- DeepSeek DeepInfer: https://github.com/deepseek-ai/DeepInfer
- deepseek-recipe: https://github.com/deepseek-ai/deepseek-recipe
- Model on Hugging Face: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017
- Unsloth's GGUF guide, the alternative we ruled out: https://unsloth.ai/docs/models/deepseek-v4.1-flash
- MLX: https://github.com/ml-explore/mlx
- Our setup and evaluation docs: the Mac setup notes in the separate `system-setup` project, `mac-eval\README.md`, `TODO.md`, `GLOSSARY.md`
- The model library notes: `N:\ai-models\notes.md`
