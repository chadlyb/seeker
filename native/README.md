# dsnative

Our own inference engine for DeepSeek V4.1 Flash on the Mac, written in C, Objective-C and Metal. It reads the same build as the reference runtime (`~/models/dsv41-mac`) and streams routed experts from the SSD.

**Status:** started. The toolchain works on the Mac; nothing runs the model yet. See [TODO.md](TODO.md).

**Why:** the reference runtime's speed is limited by MLX's per-op overhead, not by the GPU. A native engine can encode whole layers ahead and sync once per layer or less. The aim is the project's target of 20–25 tok/s ([TODO.md](../TODO.md#target)).

## Build

On the Mac, after `deploy.sh` copies the source to `~/dsnative`:

```bash
cd ~/dsnative && make && ./build/metal_smoke
```

Only the Command Line Tools are needed. Shaders compile at runtime.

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
| `src/` | Engine and test sources |
| `Makefile` | Builds into `build/` |
| `docs/` | Notes on the engines we borrow from |
