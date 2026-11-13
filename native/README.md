# dsnative

Our own inference engine for DeepSeek V4.1 Flash on the Mac, written in C, Objective-C and Metal. It reads the same build as the reference runtime (`~/models/dsv41-mac`) and streams routed experts from the SSD.

**Status:** the engine decodes, starting from a reference dump's saved state, with every op checked against the reference runtime. It agrees with the reference's top token 91% of the time over 152 steps, which is the reference's own agreement with itself under one-ULP noise, and takes 39 ms per token with all experts cached at 700 tokens of context, against the reference runtime's 49 ms at 160. With experts read from the SSD and an 80 GiB cache, it decodes 1,200 tokens at 10.0 tok/s, against 8.2 for the reference runtime without its speed patches. Agreement stays at the noise floor over that run. On a real agent session's tokens with a 95 GiB cache, the best size on the Mac, replies decode at 19.5 tok/s and large tool results prefill at over 100 tok/s. It prefills prompts layer by layer, bit-identical to decoding them one at a time ([docs/prefill.md](docs/prefill.md)), and serves requests through dsserve ([docs/serving.md](docs/serving.md)). See [TODO.md](TODO.md).

**Why:** the reference runtime's speed is limited by MLX's per-op overhead, not by the GPU. A native engine can encode whole layers ahead and sync once per layer or less. The aim is the project's target of 20–25 tok/s ([TODO.md](../TODO.md#target)).

## Build

On the Mac, after `deploy.sh` copies the source to `~/dsnative`:

```bash
cd ~/dsnative && make
```

Only the Command Line Tools are needed. Shaders compile at runtime.

## Tools

| Command | What it does |
|---|---|
| `build/metal_smoke` | Checks the toolchain: compiles a kernel at runtime, runs it, times a GPU round trip |
| `build/dsn_inspect MODEL_DIR` | Opens and checks a build, and prints JSON lines: every dense tensor's SHA-256 with a GPU-against-CPU checksum, and sample expert parts |
| `tests/check_loaders.py` | Compares `dsn_inspect`'s output with MLX and the reference runtime's record layout. Usage is in its docstring |
| `build/dsn_kernels MODEL_DIR metal OUT_DIR [LAYER]` | Runs the quantized kernels on one layer's real weights and the head, and saves inputs and outputs |
| `tests/check_kernels.py` | Recomputes `dsn_kernels`' outputs with MLX and checks they're identical. Usage is in its docstring |
| `../smoke/dump_reference.py` | Saves the reference runtime's state and per-layer activations for fixed tokens, to check dsnative against |
| `tests/check_dump.py DUMP_DIR` | Checks that such a dump holds together |
| `tests/compare_runs.py BASE_DUMP OTHER...` | Top-token agreement and KL of other dumps (such as `--perturb` noise runs) or `dsn_run` logs against a base dump |
| `tests/debug_attention.py` | Compares one layer's attention internals with the reference's, from `dsn_layer_test --attn` with `DSN_DEBUG_LAYER` set |
| `build/dsn_layer_test MODEL_DIR metal DUMP_DIR STEP` | Checks each layer's block and MoE stages against the dump at one step; `--attn` and `--engram` check attention and Engram at the first step after the dump's prefill |
| `build/dsn_run MODEL_DIR metal DUMP_DIR [--cache-gib 48] [--replay 20] [--profile]` | Decodes a dump's tokens from its saved state with the engine, compares with the reference at every step it decoded, and times a replay with every expert cached; `--profile` adds GPU time by phase and kernel; `--fill 0` turns off the GPU filler during read waits; `--batch N` feeds N tokens per forward and `--trim` makes each keep a random part of them, as partial accepts do; both must match one at a time bit for bit (each step prints a `logits_hash`); `--read-workers`, `--read-chunk-kib` (`-1` for whole records) and `--read-fifo` change how expert reads are queued; `--mirror DIR [--mirror-share 0.3]` reads that share of each record from a copy of the experts on a second drive (DIR holds `experts/`); `--probe-prefetch [--probe-depth N]` turns on provisional routing, N layers ahead (default 2); `--probe-full N` runs only the first N dry layers in full and the rest lite (hc mixes and router only), `--probe-lite` all lite; `--probe-always` probes at every layer, not only at layers that wait; attention's core runs on the matrix units by default (`--attn-core` for the old kernel, which the old reference hashes came from); `DSN_DUP=kernel,...` in the environment runs those kernels twice, to time each by what it adds; `--dump-routes FILE` writes every step's routed experts; `--prefill N [--prefill-keep K] [--prefill-fast] [--prefill-ahead]` feeds the first N tokens through `dsn_engine_prefill` (`--prefill-ahead` reads the next layer's guessed experts while a layer computes) (with `--profile`, profiling it); `--from-scratch` prefills the dump's prompt from an empty sequence; `--session` prefills every prompt turn and decodes every reply turn, and reports each turn's time, expert reads and GB read; `--max-tokens N` stops the run at token N of the dump, for a short slice. It prints why experts weren't ready (`miss_causes`). In the environment, to compare against the defaults: `DSN_INDEX=old|keys|mma` picks the indexer's score kernel, and `--scratch-tokens N` prefills a prompt's first N tokens from a cold cache and stops; `DSN_PF_ROWS`, `DSN_PF_SPAN`, `DSN_PF_VOTES` and `DSN_PF_COLD=0` set prefill's chunk rows, its span rows, its read-ahead votes and whether its records stay cold ([docs/prefill.md](docs/prefill.md)). Use `--cache-gib 95` on the Mac for speed figures |
| `build/dsn_batch_test MODEL_DIR metal [LAYER]` | Checks the batch kernels (dense rows, and the 4-row expert kernel prefill uses) against one row at a time on a layer's real weights, bit for bit, and the matmul kernels to rounding; times them |
| `build/dsn_gen MODEL_DIR metal DUMP_DIR [--tokens 200] [--warmup 0] [--dspark] [--threshold 0.5]` | Generates greedily from a dump's state, plain or with DSpark, and times it; both must give the same tokens. The dump needs `--draft-state` or `--draft-steps` |
| `build/dsn_pread MODEL_DIR [MODEL_DIR2] [--rounds 12]` | How the drive serves expert reads: throughput and landing times by record count, chunk size and worker count, and how long demand reads wait behind guesses under whole, FIFO-chunk and demand-first queues. With `MODEL_DIR2`, a copy of the experts on a second drive, it measures both drives together instead: records striped across them by share, and guesses on their own drive. Unload dsserve first |
| `build/dsn_draft_test MODEL_DIR metal DUMP_DIR` | Checks DSpark's draft layers against a dump made with `dump_reference.py --draft-steps` |
| `tests/compare_reads.py DUMP_DIR DSN_RUN_LOG` | Expert reads per token, span by span, of the reference (from a timing dump) and `dsn_run` |
| `tests/session_bench.py DUMP_DIR DSN_RUN_LOG` | The session benchmark's figures, split into reply and prompt tokens, with each kind's mean NLL; the dump comes from `dump_reference.py --trajectory --no-decode` |
| `tests/prefill_union.py DUMP_DIR ROUTES` | What prefilling a session's prompt turns would read: experts per layer and cache hits, from `dsn_run --dump-routes` |
| `../smoke/export_engram_hash.py` | Saves the Engram hash constants to `engram_hash.json` in the build folder; needed once per build |

## Documents

| Document | What it covers |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | The design: weights, memory, the decode step, correctness checks |
| [TODO.md](TODO.md) | Milestones, what's done, open questions |
| [docs/handoff-20261110.md](docs/handoff-20261110.md) | Handoff for a new agent: environment, workflow, test recipes, state and next steps |
| [docs/ds4-survey.md](docs/ds4-survey.md) | How ds4 runs DeepSeek V4.1 on Metal |
| [docs/mlx-kernels.md](docs/mlx-kernels.md) | MLX's quantized kernels and layouts |
| [docs/speed-brainstorm-native.md](docs/speed-brainstorm-native.md) | Ideas for reaching 20–25 tok/s, with our checks of their premises |
| [docs/dspark-reference.md](docs/dspark-reference.md) | How the reference runtime does DSpark: drafts, verify, acceptance, state rollback |
| [docs/ghost-pass.md](docs/ghost-pass.md) | Design of the ghost pass: dry layers during read waits, to start reads earlier |
| [docs/prefill.md](docs/prefill.md) | Design of prefill: bounded replay, layer-major processing, the read cost, phases toward serving |
| [docs/serving.md](docs/serving.md) | Serving: the C API, the Python adapter dsserve loads with `--engine native`, what's missing |

Terms are in the project's [GLOSSARY.md](../GLOSSARY.md).

## Layout

| Path | What it is |
|---|---|
| `src/json.c` | A small JSON reader for safetensors headers and configs |
| `src/safetensors.c` | Maps safetensors files and validates every tensor's range |
| `src/build.c` | Opens a build: settings, layout, dense, expert, Engram and embedding files |
| `src/gpu.m` | The Metal device, buffers, runtime-compiled kernels, dispatch |
| `src/resident.c` | Copies dense tensors into GPU buffers at aligned offsets |
| `metal/quantized.metal` | Quantized matrix-vector kernels: dense `mxfp8`, expert `mxfp4`, the 8-bit head |
| `metal/ops.metal` | Every other op of a decode step: hc mixes, norms, fake-quant, RoPE, attention, routing, Engram |
| `src/engine.c` | The engine: weights on the GPU, the sequence state, the expert cache, decoding one token per step, and prefill |
| `src/readq.c` | The read queue: expert records read in chunks by worker threads, demand reads before guesses |
| `src/dsnative.c`, `src/dsnative.h` | The C API for other languages, built as `build/libdsnative.dylib` |
| `metal/nax.metal` | Kernels on the M5's matrix units: prefill's matmuls, attention's core, the indexer's score |
| `src/npy.c` | Reads the reference dumps' `.npy` files |
| `src/dsn_inspect.c`, `src/dsn_kernels.c`, `src/dsn_layer_test.c`, `src/dsn_run.c`, `src/metal_smoke.m` | The tools above |
| `tests/` | Checks against MLX and the reference runtime |
| `logs/` | Raw output of those checks |
| `Makefile` | Builds into `build/` |
| `docs/` | Notes on the engines we borrow from |
