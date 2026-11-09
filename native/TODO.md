# dsnative TODO

Milestones in order. Each one ends with a check against the reference runtime or a measurement. Design: [ARCHITECTURE.md](ARCHITECTURE.md).

## Next

1. **Loaders.** Parse `layout.json`, safetensors headers and the expert record layout. Map the dense weights into Metal buffers. Check: hashes of a few tensors match what MLX loads.
2. **Kernels from MLX.** Port `fp_qmv_fast` and `fp_qmv` (mxfp8, mxfp4), `fp_gather_qmv` (mxfp4) and `affine_qmv_fast` (8-bit head). Check: on real layer-0 weights and random inputs, outputs match `mx.quantized_matmul` and `mx.gather_qmm` within float rounding.
3. **Reference dumps.** A script in `smoke/` that runs the reference runtime on fixed tokens and saves activations at the points [ARCHITECTURE.md](ARCHITECTURE.md#correctness) lists.
4. **One layer.** Embedding, hc mix, attention with the window and compressed KV, router, shared and routed experts, Engram on layers 1 and 14. Check against the reference dumps, layer by layer.
5. **One token, all in memory.** All 40 layers and the head, with every needed expert loaded. Check: logits against the reference runtime. Measure compute per token against its 49 ms.
6. **Expert store.** Slabs, `preadv` with `F_NOCACHE`, IO threads, LRU, hits first, the routing event. Measure decode tok/s with real reads.
7. **Prefill,** chunked, with bounded replay.
8. **DSpark** verify batches and the state repair.
9. **Serving.** Put the engine behind dsserve's API, or a C server modeled on ds4's. Decide when we get there.

## Done

- **Toolchain:** `make` and `build/metal_smoke` on the Mac, 2026-11-09. `clang` from the Command Line Tools builds Objective-C against Metal. A shader compiled at runtime in 102.6 ms. The GPU reports a 112 GiB working set and an 80.6 GiB largest buffer. An empty commit-and-wait took 0.123 ms, close to the 0.13 ms per sync measured through MLX.
- **References pinned:** ds4 `b3f5018` and MLX v0.32.2 under `reference/src/`, hashed in [SHA256SUMS](../SHA256SUMS). Survey notes: [docs/ds4-survey.md](docs/ds4-survey.md), [docs/mlx-kernels.md](docs/mlx-kernels.md).

## Open questions

- Does the routing event keep the GPU busy across the id readback, as planned, or does it cost as much as a full sync? Measure in milestone 6.
- Can MLX's `gather_qmv` read experts from several slab buffers in one dispatch, or does each slab need its own dispatch? ds4 binds six per-expert buffers to one kernel, which is another option.
- How much do ds4's fused DeepSeek kernels need changing for our dense `mxfp8` weights? ds4's dense weights are Q8.
