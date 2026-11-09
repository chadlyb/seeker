# dsnative TODO

Milestones in order, numbered so that other notes can name them. Each one ends with a check against the reference runtime or a measurement. Design: [ARCHITECTURE.md](ARCHITECTURE.md).

## Next

4. **One layer.** Start from the dump's saved state at position 8, then run one decode step: hc mix, attention with the window and compressed KV, router, shared and routed experts, Engram on layers 1 and 14. Feed each layer the dump's input, and check its points against the dump, layer by layer.
5. **One token, all in memory.** All 40 layers and the head, with every needed expert loaded. Check: logits against the reference runtime. Measure compute per token against its 49 ms.
6. **Expert store.** Slabs, `preadv` with `F_NOCACHE`, IO threads, LRU, hits first, the routing event. Measure decode tok/s with real reads.
7. **Prefill,** chunked, with bounded replay.
8. **DSpark** verify batches and the state repair.
9. **Serving.** Put the engine behind dsserve's API, or a C server modeled on ds4's. Decide when we get there.

## Done

- **3. Reference dumps,** 2026-11-09. [smoke/dump_reference.py](../smoke/dump_reference.py) runs the reference runtime without speed patches. It prefills the first 8 tokens of a fixed prompt, saves the sequence state, then decodes to 160 tokens one at a time, crossing the 128-slot window. At 9 steps it saves 18 points per layer, attention's compressed positions and the logits. That's 6,955 arrays, 165 MB, in `~/dsnative-ref/decode160` on the Mac ([meta and per-step record](logs/dump-decode160-20261109/)).
  - [tests/check_dump.py](tests/check_dump.py) checks that the dump holds together: each layer's input is the previous layer's output, the pre mix chains, the routing is well formed, and the logits match the per-step record. 1,071 checks, no problems ([result](logs/dump-decode160-20261109/check.txt)).
  - A second run gave the same hash over all arrays, so the reference is deterministic.
  - The runtime can't decode from an empty state: at position 0, the compressing layers' attention gathers from an empty buffer. Hence the prefill.
- **2. Kernels from MLX,** 2026-11-09. [metal/quantized.metal](metal/quantized.metal) holds MLX's `fp_qmv_fast`, `fp_qmv` and 8-bit affine `qmv_fast` arithmetic, with our own dense, gather and head entry points ([ARCHITECTURE.md](ARCHITECTURE.md#kernels)). `dsn_kernels` runs them on a layer's real weights with random inputs, and [tests/check_kernels.py](tests/check_kernels.py) recomputes each row with `mx.quantized_matmul`:
  - Layers 20 and 2: 25 of 25 cases bit-identical each. That covers every `mxfp8` projection, the three expert projections of six experts through the gather kernel, in bf16 and f32, and the head ([L20](logs/check-kernels-L20-20261109.txt), [L2](logs/check-kernels-L2-20261109.txt)).
  - The first run gave NaNs for the head: the mapped file left its tensors misaligned. The resident set now copies tensors to aligned buffers ([ARCHITECTURE.md](ARCHITECTURE.md#memory)).
  - The timings in those logs aren't speed figures: early cases ran before the GPU clocks rose, and the expert cases reread 113 MB that stays in the chip's cache.
- **1. Loaders,** 2026-11-09. `build.c` opens the build: settings, `layout.json`, 44 dense safetensors files, 43 expert files, 2 Engram files and the embeddings, checking every size, in 9 ms. `gpu.m` can wrap a mapped file in a Metal buffer without a copy, which the checksum uses; kernels need the aligned copies of `resident.c` instead (milestone 2). Checked with `dsn_inspect` and [tests/check_loaders.py](tests/check_loaders.py) ([inspect log](logs/inspect-20261109.jsonl), [result](logs/check-loaders-20261109.txt), [timing](logs/inspect-20261109.time.txt)):
  - All 1,352 dense tensors (8.23 GiB) match `mx.load` in dtype, shape and SHA-256, with none missing or extra.
  - All 801 expert parts sampled, 3 records per layer in both the `mxfp4` and affine layouts, match the offsets of the reference runtime's `format.py` and the bytes on disk.
  - A GPU checksum of every dense tensor, read through the mapped buffers, matches the CPU's.
  - The whole check took 13.2 s, with 8.9 GB peak resident, mostly the mapped dense files.
- **Toolchain:** `make` and `build/metal_smoke` on the Mac, 2026-11-09. `clang` from the Command Line Tools builds Objective-C against Metal. A shader compiled at runtime in 102.6 ms. The GPU reports a 112 GiB working set and an 80.6 GiB largest buffer. An empty commit-and-wait took 0.123 ms, close to the 0.13 ms per sync measured through MLX.
- **References pinned:** ds4 `b3f5018` and MLX v0.32.2 under `reference/src/`, hashed in [SHA256SUMS](../SHA256SUMS). Survey notes: [docs/ds4-survey.md](docs/ds4-survey.md), [docs/mlx-kernels.md](docs/mlx-kernels.md).

## Open questions

- Batches for DSpark verification: MLX switches to `qmv_wide` for 2 or more rows, with a different summation order. Port it when verify batches come (milestone 8), and compare against the same MLX path.

- Does the routing event keep the GPU busy across the id readback, as planned, or does it cost as much as a full sync? Measure in milestone 6.
- Can MLX's `gather_qmv` read experts from several slab buffers in one dispatch, or does each slab need its own dispatch? ds4 binds six per-expert buffers to one kernel, which is another option.
- How much do ds4's fused DeepSeek kernels need changing for our dense `mxfp8` weights? ds4's dense weights are Q8.
