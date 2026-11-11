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

// one tile: x rows (through xr if given; row stride ldx) into y rows (through yr; row stride ldy), outputs n0 .. n0 + 63
template <int bits>
METAL_FUNC void nax_tile(const device uint8_t *w, const device uint8_t *scales, const device bfloat16_t *x, const device uint *xr,
                         uint x0, device bfloat16_t *y, const device uint *yr, uint y0, uint count, int K, int N, uint ldx, uint ldy, uint n0,
                         threadgroup bfloat *Xs, threadgroup bfloat *Wt, uint sg, uint lane, uint lid) {
    // loading: x as 32 rows of 32 (8 per thread), W as 64 rows of 32 (16 per thread)
    const uint xr_ = lid / 4, xc = (lid % 4) * 8, wn = lid / 2, wc = (lid % 2) * 16;
    const ulong row_bytes = (ulong)K * bits / 8;
    const bool have_x = xr_ < count, have_w = n0 + wn < (uint)N;
    const device bfloat16_t *xp = x + (ulong)(xr ? xr[x0 + (have_x ? xr_ : 0)] : x0 + (have_x ? xr_ : 0)) * ldx + xc;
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
            device bfloat16_t *yp = y + (ulong)(yr ? yr[y0 + r] : y0 + r) * ldy;
            for (short j = 0; j < 4; j++) {
                const uint n = n0 + sc + 16 * h + c.x + j;
                if (n < (uint)N) yp[n] = bfloat16_t(f[i * 4 + j]);
            }
        }
    }
}

// Dense: x [M, K] into y [M, N], row strides ld.x and ld.y (0 for K and N). Grid (⌈N/64⌉, ⌈M/32⌉), threadgroups of 128.
template <int bits>
[[kernel]] void nax_qmm(const device uint8_t *w [[buffer(0)]], const device uint8_t *scales [[buffer(1)]],
                        const device bfloat16_t *x [[buffer(2)]], device bfloat16_t *y [[buffer(3)]], const constant int &K [[buffer(4)]],
                        const constant int &N [[buffer(5)]], const constant int &M [[buffer(6)]], const constant uint4 &ld [[buffer(7)]], uint3 tid [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                        uint lid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat Xs[NX_BM * NX_BK], Wt[NX_BK * NX_BN];
    const uint m0 = tid.y * NX_BM;
    nax_tile<bits>(w, scales, x, nullptr, m0, y, nullptr, m0, min((uint)NX_BM, (uint)M - m0), K, N, ld.x ? ld.x : K, ld.y ? ld.y : N, tid.x * NX_BN, Xs, Wt, sg, lane, lid);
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
    nax_tile<bits>(rec + a.q_off[j], rec + a.s_off[j], x, xr, t.first, j ? y1 : y0, yr, t.first, t.count, a.K, a.N, a.K, a.N, tid.x * NX_BN, Xs, Wt, sg,
                   lane, lid);
}

template [[host_name("nax_qmm_mxfp8_bf16")]] [[kernel]] void nax_qmm<8>(const device uint8_t *, const device uint8_t *, const device bfloat16_t *,
                                                                      device bfloat16_t *, const constant int &, const constant int &,
                                                                      const constant int &, const constant uint4 &, uint3, uint, uint, uint);
template [[host_name("nax_gather_qmm_mxfp4_bf16")]] [[kernel]] void nax_gather_qmm<4>(
    const device uint8_t *, const device bfloat16_t *, device bfloat16_t *, const device nax_tile_t *, const constant nax_gather_args &,
    const device uint8_t *, device bfloat16_t *, const device uint *, const device uint *, uint3, uint, uint, uint);

// ---- attention's core on the matrix units: the same products as ops.metal's attn_core
//
// One query row: q [64 heads, 512] bf16. Its keys (which are also its values) are listed as in
// attn_core: wkeys [nw] index rows of wsrc (the window and the forward's new rows), ckeys [nc] rows
// of comp (compressed rows), -1 for none. With 64 heads sharing one key and value per position,
// the scores and the output are matrix products:
//   attn_scores:  S = q · Kᵀ · scale over blocks of 32 keys, -inf for a missing key;
//   attn_softmax: per head, m = max S, p = bf16(exp(S - m)), denom = Σ exp(S - m) + exp(sink - m);
//   attn_output:  o = (P · V) / denom, over blocks of 32 output dims.
// Each step's arithmetic is attn_core's but for the order of the sums.

#define ATT_H 64
#define ATT_D 512
#define ATT_KB 32  // keys per scores threadgroup, and per step of the output's loop

inline const device bfloat16_t *att_key(int j, uint nw, const device bfloat16_t *wsrc, const device int *wkeys, const device bfloat16_t *comp,
                                        const device int *ckeys) {
    const int k = (uint)j < nw ? wkeys[j] : ckeys[j - nw];
    return k < 0 ? nullptr : (uint)j < nw ? wsrc + (ulong)k * ATT_D : comp + (ulong)k * ATT_D;
}

// The three kernels take a forward's rows as the grid's second dimension: row r reads q, its keys'
// lists and its scratch at r times each one's row size, and writes o's row r. Rows don't depend on
// each other here, so one dispatch fills the GPU where a row alone leaves most of it idle.

// Grid (⌈n / 32⌉, rows), threadgroups of 128: 4 simdgroups of 16 heads × 32 keys
[[kernel]] void attn_scores(const device bfloat16_t *q [[buffer(0)]], const device bfloat16_t *wsrc [[buffer(1)]],
                            const device int *wkeys [[buffer(2)]], const device bfloat16_t *comp [[buffer(3)]],
                            const device int *ckeys [[buffer(4)]], device float *s [[buffer(5)]], const constant uint &nw [[buffer(6)]],
                            const constant uint &nc [[buffer(7)]], const constant float &scale [[buffer(8)]],
                            uint2 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]], uint lid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat Qs[ATT_H * 32], Kt[32 * ATT_KB];  // a 32-dim step of q, and of the keys transposed ([dim][key])
    const uint tg = tgp.x, row = tgp.y;
    q += (ulong)row * ATT_H * ATT_D, wkeys += row * nw, ckeys += row * nc, s += (ulong)row * ATT_H * 1024;
    const uint n = nw + nc, j0 = tg * ATT_KB;
    // loading: q as 64 heads × 32 dims (16 per thread); the keys as 32 keys × 32 dims (8 per thread)
    const uint qh = lid / 2, qc = (lid % 2) * 16, kj = lid / 4, kc = (lid % 4) * 8;
    const device bfloat16_t *kr = j0 + kj < n ? att_key((int)(j0 + kj), nw, wsrc, wkeys, comp, ckeys) : nullptr;
    const short2 c = frag_coord((ushort)lane);
    frag_f acc0 = 0, acc1 = 0;
    for (int d0 = 0; d0 < ATT_D; d0 += 32) {
        for (int i = 0; i < 16; i++) Qs[qh * 32 + qc + i] = q[qh * ATT_D + d0 + qc + i];
        for (int i = 0; i < 8; i++) Kt[(kc + i) * ATT_KB + kj] = kr ? kr[d0 + kc + i] : bfloat(0.0f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int dd = 0; dd < 32; dd += 16) {
            frag_b a, b0, b1;
            frag_load(a, Qs + sg * 16 * 32 + dd, 32, c);
            frag_load(b0, Kt + dd * ATT_KB, ATT_KB, c);
            frag_load(b1, Kt + dd * ATT_KB + 16, ATT_KB, c);
            mma_16x32x16(acc0, acc1, a, b0, b1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (short hf = 0; hf < 2; hf++) {
        const thread frag_f &f = hf ? acc1 : acc0;
        for (short i = 0; i < 2; i++) {
            const uint h = sg * 16 + c.y + 8 * i;
            for (short t = 0; t < 4; t++) {
                const uint j = j0 + 16 * hf + c.x + t;
                if (j >= n) continue;
                const bool have = att_key((int)j, nw, wsrc, wkeys, comp, ckeys) != nullptr;
                s[h * 1024 + j] = have ? f[i * 4 + t] * scale : -INFINITY;
            }
        }
    }
}

// ops.metal's tg_sum
inline float att_sum(float v, threadgroup float *scratch, uint lid, uint nt) {
    v = simd_sum(v);
    uint lane = lid % 32, sgi = lid / 32;
    if (lane == 0) scratch[sgi] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = (nt + 31) / 32;
    float t = lid < n_sg ? scratch[lid] : 0.0f;
    if (sgi == 0) t = simd_sum(t);
    if (lid == 0) scratch[0] = t;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = scratch[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

// Grid (64, rows): a threadgroup of 256 per head. p gets the probabilities as bf16, row stride 1024, zeros past n.
[[kernel]] void attn_softmax(const device float *s [[buffer(0)]], const device float *sink [[buffer(1)]], device bfloat *p [[buffer(2)]],
                             device float *denom [[buffer(3)]], const constant uint &n [[buffer(4)]], uint2 tgp [[threadgroup_position_in_grid]],
                             uint2 lid2 [[thread_position_in_threadgroup]], uint2 nt2 [[threads_per_threadgroup]]) {
    threadgroup float scratch[32];
    const uint h = tgp.x, row = tgp.y, lid = lid2.x, nt = nt2.x;
    s += (ulong)row * ATT_H * 1024, p += (ulong)row * ATT_H * 1024, denom += row * ATT_H;
    const device float *sh = s + h * 1024;
    float m = -INFINITY;
    for (uint j = lid; j < n; j += nt) m = max(m, sh[j]);
    m = simd_max(m);
    if (lid % 32 == 0) scratch[lid / 32] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mm = -INFINITY;
    for (uint i = 0; i < (nt + 31) / 32; i++) mm = max(mm, scratch[i]);
    mm = max(mm, -1e30f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float local = 0.0f;
    for (uint j = lid; j < 1024; j += nt) {
        const float e = j < n ? exp(sh[j] - mm) : 0.0f;
        local += e;
        p[h * 1024 + j] = bfloat(e);  // probabilities go through bf16 before the PV product
    }
    const float d = att_sum(local, scratch, lid, nt);
    if (lid == 0) denom[h] = d + exp(sink[h] - mm);
}

// Grid (512 / 32, rows), threadgroups of 128: 4 simdgroups of 16 heads × 32 dims
[[kernel]] void attn_output(const device bfloat *p [[buffer(0)]], const device float *denom [[buffer(1)]],
                            const device bfloat16_t *wsrc [[buffer(2)]], const device int *wkeys [[buffer(3)]],
                            const device bfloat16_t *comp [[buffer(4)]], const device int *ckeys [[buffer(5)]], device bfloat16_t *o [[buffer(6)]],
                            const constant uint &nw [[buffer(7)]], const constant uint &nc [[buffer(8)]],
                            uint2 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]], uint lid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat Ps[ATT_H * ATT_KB], Vs[ATT_KB * 32];  // probabilities [head][key], values [key][dim]
    const uint tg = tgp.x, row = tgp.y;
    p += (ulong)row * ATT_H * 1024, denom += row * ATT_H, wkeys += row * nw, ckeys += row * nc, o += (ulong)row * ATT_H * ATT_D;
    const uint n = nw + nc, d0 = tg * 32;
    const uint ph = lid / 2, pc = (lid % 2) * 16, vj = lid / 4, vc = (lid % 4) * 8;
    const short2 c = frag_coord((ushort)lane);
    frag_f acc0 = 0, acc1 = 0;
    for (uint j0 = 0; j0 < n; j0 += ATT_KB) {
        for (int i = 0; i < 16; i++) Ps[ph * ATT_KB + pc + i] = p[ph * 1024 + j0 + pc + i];
        const device bfloat16_t *vr = j0 + vj < n ? att_key((int)(j0 + vj), nw, wsrc, wkeys, comp, ckeys) : nullptr;
        for (int i = 0; i < 8; i++) Vs[vj * 32 + vc + i] = vr ? vr[d0 + vc + i] : bfloat(0.0f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int jj = 0; jj < ATT_KB; jj += 16) {
            frag_b a, b0, b1;
            frag_load(a, Ps + sg * 16 * ATT_KB + jj, ATT_KB, c);
            frag_load(b0, Vs + jj * 32, 32, c);
            frag_load(b1, Vs + jj * 32 + 16, 32, c);
            mma_16x32x16(acc0, acc1, a, b0, b1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (short t = 0; t < 2; t++)
        for (short i = 0; i < 2; i++) {
            const uint h = sg * 16 + c.y + 8 * i;
            const float dn = denom[h];
            const thread frag_f &f = t ? acc1 : acc0;
            for (short u = 0; u < 4; u++) o[h * ATT_D + d0 + 16 * t + c.x + u] = bfloat16_t(f[i * 4 + u] / dn);
        }
}

// ---- the indexer's score on the matrix units: the same products as ops.metal's index_score
//
// One query: q [32 heads, 128] bf16; keys [T, 128] bf16; w [32] bf16. The 32 heads share each key,
// so the head-by-key dot products are a matrix product, Q · Kᵀ, over blocks of 32 keys. Then, as
// index_score: score[t] = f32(bf16(Σ_h bf16(relu(bf16(q_h · k_t)) · w_h))), the head sum in head
// order, or -inf for t >= visible. Only the order of each dot product's sum differs. The cost
// grows with the context: every earlier compressed position is scored.

#define IDX_H 32
#define IDX_D 128
#define IDX_KB 32  // keys per threadgroup

// Grid (⌈T / 32⌉), threadgroups of 64: 2 simdgroups of 16 heads × 32 keys
[[kernel]] void index_score_mma(const device bfloat16_t *q [[buffer(0)]], const device bfloat16_t *keys [[buffer(1)]],
                                const device bfloat16_t *w [[buffer(2)]], device float *score [[buffer(3)]],
                                const constant uint &T [[buffer(4)]], const constant uint &visible [[buffer(5)]],
                                uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]], uint lid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat Qs[IDX_H * 32], Kt[32 * IDX_KB];  // a 32-dim step of q, and of the keys transposed ([dim][key])
    threadgroup float S[IDX_KB * IDX_H];                 // [key][head]
    const uint j0 = tg * IDX_KB;
    // loading: q as 32 heads × 32 dims, the keys as 32 keys × 32 dims, 16 values per thread each
    const uint row = lid / 2, col = (lid % 2) * 16;
    const bool have = j0 + row < T && j0 + row < visible;
    const device bfloat16_t *kr = keys + (ulong)(have ? j0 + row : 0) * IDX_D;
    const short2 c = frag_coord((ushort)lane);
    frag_f acc0 = 0, acc1 = 0;
    for (int d0 = 0; d0 < IDX_D; d0 += 32) {
        for (int i = 0; i < 16; i++) Qs[row * 32 + col + i] = q[row * IDX_D + d0 + col + i];
        for (int i = 0; i < 16; i++) Kt[(col + i) * IDX_KB + row] = have ? kr[d0 + col + i] : bfloat(0.0f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int dd = 0; dd < 32; dd += 16) {
            frag_b a, b0, b1;
            frag_load(a, Qs + sg * 16 * 32 + dd, 32, c);
            frag_load(b0, Kt + dd * IDX_KB, IDX_KB, c);
            frag_load(b1, Kt + dd * IDX_KB + 16, IDX_KB, c);
            mma_16x32x16(acc0, acc1, a, b0, b1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (short hf = 0; hf < 2; hf++) {
        const thread frag_f &f = hf ? acc1 : acc0;
        for (short i = 0; i < 2; i++) {
            const uint h = sg * 16 + c.y + 8 * i;
            for (short t = 0; t < 4; t++) S[(16 * hf + c.x + t) * IDX_H + h] = f[i * 4 + t];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // thread lid < 32 finishes key j0 + lid
    const uint t = j0 + lid;
    if (lid >= IDX_KB || t >= T) return;
    if (t >= visible) {
        score[t] = -INFINITY;
        return;
    }
    float acc = 0.0f;
    for (uint h = 0; h < IDX_H; h++) acc += float(bfloat16_t(max(float(bfloat16_t(S[lid * IDX_H + h])), 0.0f) * float(w[h])));
    score[t] = float(bfloat16_t(acc));
}
