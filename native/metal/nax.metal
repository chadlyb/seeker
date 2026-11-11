// Matrix-matrix kernels on the M5's matrix units, through Metal 4's MetalPerformancePrimitives
// (macOS 26.2 or later), for prefill: the same products as quantized.metal's qmm_mx, faster.
//
// y[m, n] = Σ_k x[m, k] · W[n, k] for mxfp8 or mxfp4 weights. A threadgroup of 4 simdgroups
// computes a 32 × 64 tile of y; each simdgroup a 16 × 32 block, one matmul2d of 16 × 32 × 16 per
// 16-wide step along K, accumulating in f32. Each 32-wide step loads the x tile and the weight
// tile dequantized as bf16 (exact for both) into threadgroup memory, the weights transposed to
// [k][n] so both operands load as stored. Register fragments follow MLX's NAX layout
// (steel/gemm/nax.h, BaseNAXFrag, MLX v0.32.2, MIT, Copyright © 2025 Apple Inc.): a 16 × 16
// fragment gives lane l the 8 elements at rows fm and fm + 8, columns fn .. fn + 3, with
// q = l / 4, fm = (q & 4) | ((l / 2) & 3), fn = ((q & 2) | (l & 1)) * 4.

#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;

typedef bfloat bfloat16_t;

// ---- element decoding, as quantized.metal (MLX's fp4.h, fp8.h)

inline float e2m1(uint8_t bits) {
    half v = as_type<half>(ushort((bits & 7) << 9)) * 16384.0h;
    return float(bits & 8 ? -v : v);
}

inline float e4m3(uint8_t bits) {
    half v = as_type<half>(ushort((bits & 127) << 7)) * 256.0h;
    return float(bits & 128 ? -v : v);
}

inline float e8m0(uint8_t bits) { return as_type<float>(bits == 0 ? 0x400000u : uint(bits) << 23); }

#define NX_BM 32
#define NX_BN 64
#define NX_BK 32

typedef vec<float, 8> frag_f;
typedef vec<bfloat, 8> frag_b;

// lane's (row, column) of element 0 in a 16 × 16 fragment; element i adds 8 rows for i >= 4, and i % 4 columns
inline short2 frag_coord(ushort lane) {
    const short q = lane >> 2;
    return short2(((q & 2) | (lane & 1)) * 4, (q & 4) | ((lane >> 1) & 3));  // (column, row)
}

inline void frag_load(thread frag_b &f, const threadgroup bfloat *src, int ld, short2 c) {
    for (short i = 0; i < 2; i++)
        for (short j = 0; j < 4; j++) f[i * 4 + j] = src[(c.y + 8 * i) * ld + c.x + j];
}

// C[16 × 32] += A[16 × 16] · B[16 × 32], B as two 16 × 16 halves
inline void mma_16x32x16(thread frag_f &c0, thread frag_f &c1, const thread frag_b &a, const thread frag_b &b0, const thread frag_b &b1) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, false, true,
                                                              mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ta = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto tb = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto tc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ta)>, metal::remove_addrspace_t<decltype(tb)>, float>();
    for (short i = 0; i < 8; i++) ta[i] = a[i];
    for (short i = 0; i < 8; i++) tb[i] = b0[i], tb[8 + i] = b1[i];
    for (short i = 0; i < 8; i++) tc[i] = c0[i], tc[8 + i] = c1[i];
    op.run(ta, tb, tc);
    for (short i = 0; i < 8; i++) c0[i] = tc[i], c1[i] = tc[8 + i];
}

// one tile: x rows (through xr if given) into y rows (through yr), outputs n0 .. n0 + 63
template <int bits>
METAL_FUNC void nax_tile(const device uint8_t *w, const device uint8_t *scales, const device bfloat16_t *x, const device uint *xr,
                         uint x0, device bfloat16_t *y, const device uint *yr, uint y0, uint count, int K, int N, uint n0,
                         threadgroup bfloat *Xs, threadgroup bfloat *Wt, uint sg, uint lane, uint lid) {
    // loading: x as 32 rows of 32 (8 per thread), W as 64 rows of 32 (16 per thread)
    const uint xr_ = lid / 4, xc = (lid % 4) * 8, wn = lid / 2, wc = (lid % 2) * 16;
    const ulong row_bytes = (ulong)K * bits / 8;
    const bool have_x = xr_ < count, have_w = n0 + wn < (uint)N;
    const device bfloat16_t *xp = x + (ulong)(xr ? xr[x0 + (have_x ? xr_ : 0)] : x0 + (have_x ? xr_ : 0)) * K + xc;
    const device uint8_t *wp = w + (ulong)(have_w ? n0 + wn : n0) * row_bytes + wc * bits / 8;
    const device uint8_t *sp = scales + (ulong)(have_w ? n0 + wn : n0) * (K / 32);
    const uint sr = (sg / 2) * 16, sc = (sg % 2) * 32;
    const short2 c = frag_coord((ushort)lane);
    frag_f acc0 = 0, acc1 = 0;
    for (int k0 = 0; k0 < K; k0 += NX_BK) {
        for (int i = 0; i < 8; i++) Xs[xr_ * NX_BK + xc + i] = have_x ? xp[k0 + i] : bfloat(0.0f);
        const float s = e8m0(sp[k0 / 32]);
        if (bits == 8) {
            for (int i = 0; i < 16; i++) Wt[(wc + i) * NX_BN + wn] = bfloat(have_w ? s * e4m3(wp[k0 + i]) : 0.0f);
        } else {
            for (int i = 0; i < 8; i++) {
                const uint8_t q = wp[k0 / 2 + i];
                Wt[(wc + 2 * i) * NX_BN + wn] = bfloat(have_w ? s * e2m1(q) : 0.0f);
                Wt[(wc + 2 * i + 1) * NX_BN + wn] = bfloat(have_w ? s * e2m1(q >> 4) : 0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < NX_BK; kk += 16) {
            frag_b a, b0, b1;
            frag_load(a, Xs + sr * NX_BK + kk, NX_BK, c);
            frag_load(b0, Wt + kk * NX_BN + sc, NX_BN, c);
            frag_load(b1, Wt + kk * NX_BN + sc + 16, NX_BN, c);
            mma_16x32x16(acc0, acc1, a, b0, b1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (short h = 0; h < 2; h++) {
        const thread frag_f &f = h ? acc1 : acc0;
        for (short i = 0; i < 2; i++) {
            const uint r = sr + c.y + 8 * i;
            if (r >= count) continue;
            device bfloat16_t *yp = y + (ulong)(yr ? yr[y0 + r] : y0 + r) * N;
            for (short j = 0; j < 4; j++) {
                const uint n = n0 + sc + 16 * h + c.x + j;
                if (n < (uint)N) yp[n] = bfloat16_t(f[i * 4 + j]);
            }
        }
    }
}

// Dense: x [M, K] into y [M, N]. Grid (⌈N/64⌉, ⌈M/32⌉), threadgroups of 128.
template <int bits>
[[kernel]] void nax_qmm(const device uint8_t *w [[buffer(0)]], const device uint8_t *scales [[buffer(1)]],
                        const device bfloat16_t *x [[buffer(2)]], device bfloat16_t *y [[buffer(3)]], const constant int &K [[buffer(4)]],
                        const constant int &N [[buffer(5)]], const constant int &M [[buffer(6)]], uint3 tid [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                        uint lid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat Xs[NX_BM * NX_BK], Wt[NX_BK * NX_BN];
    const uint m0 = tid.y * NX_BM;
    nax_tile<bits>(w, scales, x, nullptr, m0, y, nullptr, m0, min((uint)NX_BM, (uint)M - m0), K, N, tid.x * NX_BN, Xs, Wt, sg, lane, lid);
}

// Experts, as quantized.metal's gather_qmm_mx: tile t runs up to 32 rows through the expert in
// cache slot tiles[t].slot, with one or two projections. Grid (⌈N/64⌉, 1, n * projections).
struct nax_gather_args {
    ulong slot_stride;
    ulong q_off[2];
    ulong s_off[2];
    int K;
    int N;
    uint slots0;
    uint n;
};

struct nax_tile_t {
    uint slot;
    uint count;
    uint first;
    uint pad;
};

template <int bits>
[[kernel]] void nax_gather_qmm(const device uint8_t *slab0 [[buffer(0)]], const device bfloat16_t *x [[buffer(1)]],
                               device bfloat16_t *y0 [[buffer(2)]], const device nax_tile_t *tiles [[buffer(3)]],
                               const constant nax_gather_args &a [[buffer(4)]], const device uint8_t *slab1 [[buffer(5)]],
                               device bfloat16_t *y1 [[buffer(6)]], const device uint *xr [[buffer(7)]], const device uint *yr [[buffer(8)]],
                               uint3 tid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]], uint lid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat Xs[NX_BM * NX_BK], Wt[NX_BK * NX_BN];
    const uint j = tid.z >= a.n, ti = tid.z - j * a.n;
    const nax_tile_t t = tiles[ti];
    const device uint8_t *rec = t.slot < a.slots0 ? slab0 + (ulong)t.slot * a.slot_stride : slab1 + (ulong)(t.slot - a.slots0) * a.slot_stride;
    nax_tile<bits>(rec + a.q_off[j], rec + a.s_off[j], x, xr, t.first, j ? y1 : y0, yr, t.first, t.count, a.K, a.N, tid.x * NX_BN, Xs, Wt, sg,
                   lane, lid);
}

template [[host_name("nax_qmm_mxfp8_bf16")]] [[kernel]] void nax_qmm<8>(const device uint8_t *, const device uint8_t *, const device bfloat16_t *,
                                                                      device bfloat16_t *, const constant int &, const constant int &,
                                                                      const constant int &, uint3, uint, uint, uint);
template [[host_name("nax_gather_qmm_mxfp4_bf16")]] [[kernel]] void nax_gather_qmm<4>(
    const device uint8_t *, const device bfloat16_t *, device bfloat16_t *, const device nax_tile_t *, const constant nax_gather_args &,
    const device uint8_t *, device bfloat16_t *, const device uint *, const device uint *, uint3, uint, uint, uint);
