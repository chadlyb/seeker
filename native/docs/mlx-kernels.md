# MLX's quantized kernels, for reading our build

Raw notes from a read-only survey of MLX v0.32.2 (commit `1f8e74e`, MIT), pinned in [SHA256SUMS](../../SHA256SUMS). This is the MLX version that wrote our build and that the reference runtime uses. Nothing was built or run. `ROOT` is `reference/src/mlx-1f8e74e3f12f31365464a6867c6579f0e9b29d85/`, `K` is `ROOT/mlx/backend/metal/kernels/`, and `Q` is `ROOT/mlx/backend/metal/quantized.cpp`. [ARCHITECTURE.md](../ARCHITECTURE.md) draws the conclusions.

## Layouts

Host quantizer: `fp_quantize`, `ROOT/mlx/ops.cpp:5101-5212`. mxfp4 and mxfp8 both use group size 32 (`ops.cpp:4690-4696`, enforced at 5108-5122).

| | mxfp4 | mxfp8 | affine 8-bit (head) |
|---|---|---|---|
| `q` | uint32 `[N, K/8]`; element k at bits `4*(k%8)` of word `k/8` | uint32 `[N, K/4]`; byte k is element k | uint32 `[N, K/4]`; byte k is element k |
| Element | e2m1, sign in bit 3, magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6} (`ops.cpp:5163-5180`) | e4m3fn, bias 7, with subnormals; the quantizer saturates at 448 and never emits NaN | uint8 |
| Scales | uint8 e8m0 `[N, K/32]`: 2^(s−127), s=0 decodes as 2^−127 (`K/fp8.h`) | same | bf16 `[N, K/64]` |
| Biases | none | none | bf16 `[N, K/64]` |
| Value | `2^(s−127) * elem` | `2^(s−127) * elem` | `s*q + b` |

Kernels apply the scale after the dot product: `scale * Σ x·elem`. Decode helpers: e2m1 is `half bits = (q&7)<<9`, times 16384, sign from bit 3 (`K/fp4.h`); e4m3 is `half bits = (q&127)<<7`, times 256, sign from bit 7 (`K/fp8.h`).

## Kernels

All fp-mode kernels are in `K/fp_quantized.h`, instantiated in `K/fp_quantized.metal`, named like `mxfp4_gather_qmv_fast_bfloat16_t_gs_32_b_4`. Helpers: `dequantize_scale` (line 30), `Dequantize<bits>` (51), `qdot` / `qdot_safe` (81-122).

| Kernel | Lines (impl / kernel) | Shape | Tiling |
|---|---|---|---|
| `fp_qmv_fast` | 331 / 1177 | M = 1, N%8 = 0, K%512 (fp4) or K%256 (fp8) = 0 | threadgroup (32, 2, 1); 8 rows per threadgroup; 2 packs per thread; `simd_sum` |
| `fp_qmv` | 401 / 1237 | M = 1, any N, K | as above, 1 pack per thread, bounds-checked |
| `fp_qmv_wide` | 562 / 1292 | 2 ≤ M < vector limit | 2–5 input vectors per threadgroup; 4 rows per threadgroup |
| `fp_gather_qmv_fast`, `fp_gather_qmv` | 1554, 1613 | MoE, small M | qmv tiling plus `lhs_indices` / `rhs_indices`, chosen by `tid.z` (`adjust_matrix_offsets`, 1082-1129) |
| `fp_qmm_t` | 794 / 1450 | M ≥ vector limit | 32×32 tiles, 128 threads, `steel` BlockMMA |
| `fp_gather_qmm_rhs` | 1924 | MoE, sorted expert ids | BM 16, BN 32, BK 32, 64 threads |
| `*_nax` | `K/fp_quantized_nax.h` 551–799 | qmm and gather_qmm only | needs MetalPerformancePrimitives and macOS 26.2; no qmv variant |

The 8-bit affine path for the head is `affine_qmv_fast` (`K/quantized.h:1608`), same tiling, with `qdot` computing `s*Σx·q + b*Σx` (192-290).

## Host dispatch

- **`QuantizedMatmul::eval_gpu`** (`Q:1782`): `vector_limit = get_qmv_batch_limit(K, N)` (`Q:85-143`), about 6–33 by GPU generation. Below it: `qmv_quad` for K of 64 or 128, `qmv_wide` for M ≥ 2, else `qmv`. At or above it: `qmm`, or `qmm_splitk` for batch 1 (`Q:1120`).
- **qmv** (`Q:461`): `fast` when N%8 = 0 and K is aligned (`Q:147`). Grid (M, ⌈N/8⌉, B), threadgroup (32, 2, 1). Buffers: 0 w, 1 scales, 2 global scale (unbound for mx modes), 3 x, 4 y, 5 K, 6 N; slots 7-13 hold batch strides when B > 1.
- **qmv_wide** (`Q:544`): `n_tiles = ⌈M/5⌉`, `vecs_per_tg = ⌈M/n_tiles⌉`. Grid (⌈M/vecs_per_tg⌉, ⌈N/4⌉, B). Buffers: 0 w, 1 scales, 2 x, 3 y, 4 K, 5 N, 6 M.
- **`GatherQMM::eval_gpu`** (`Q:1877`): `gather_qmm_rhs` when M = 1, B ≥ 16, the right side sorted and B/E ≥ 4; `gather_qmm` at or above the vector limit; else `gather_qmv` (`Q:1310`): grid (M, ⌈N/8⌉, B), buffers 0 w, 1 scales, 2 global scale, 3 x, 4 lhs, 5 rhs, 6 y, 7 K, 8 N, 9-15 strides, 16-19 gather strides. Index arrays are uint32.
- **NAX availability** (`ROOT/mlx/backend/metal/device.cpp:947-962`): macOS 26.2 and GPU generation ≥ 17.

## Other kernels

RMS norm `K/rms_norm.metal`; RoPE `K/rope.metal`; softmax `K/softmax.metal`; custom kernels `ROOT/mlx/fast.h:77` and `ROOT/mlx/backend/metal/custom_kernel.cpp`.

## Building and lifting

MLX ships a precompiled `mlx.metallib` by default (`ROOT/CMakeLists.txt:44`, JIT off). Include chain of `fp_quantized.metal`: `utils.h` (bf16, complex, defines, logging), `steel/gemm/gemm.h` (loader, mma, params, transforms), `quantized_utils.h`, `fp_quantized.h` (fp4.h, fp8.h).

- **Easy to lift:** `qmv`, `qmv_wide`, `gather_qmv`. They need only `fp4.h`, `fp8.h`, SIMD built-ins, and `elem_to_loc` from `utils.h`.
- **Moderate:** `qmm`, `gather_qmm`, `gather_qmm_rhs`, which need the self-contained `steel` headers.
- **Hard:** the NAX kernels, which need Metal 4's MetalPerformancePrimitives.
