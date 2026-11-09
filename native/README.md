# dsnative

Our own inference engine for DeepSeek V4.1 Flash on the Mac, written in C, Objective-C and Metal. It reads the same build as the reference runtime (`~/models/dsv41-mac`) and streams routed experts from the SSD.

**Status:** it loads and checks the whole build, and its quantized matrix-vector kernels match MLX's bit for bit on real weights. Nothing runs the model yet. See [TODO.md](TODO.md).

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

## Documents

| Document | What it covers |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | The design: weights, memory, the decode step, correctness checks |
| [TODO.md](TODO.md) | Milestones, what's done, open questions |
| [docs/ds4-survey.md](docs/ds4-survey.md) | How ds4 runs DeepSeek V4.1 on Metal |
| [docs/mlx-kernels.md](docs/mlx-kernels.md) | MLX's quantized kernels and layouts |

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
| `src/dsn_inspect.c`, `src/dsn_kernels.c`, `src/metal_smoke.m` | The tools above |
| `tests/` | Checks against MLX and the reference runtime |
| `logs/` | Raw output of those checks |
| `Makefile` | Builds into `build/` |
| `docs/` | Notes on the engines we borrow from |
