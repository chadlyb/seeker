// The non-matmul ops of one decode step, each written to mirror the reference runtime's MLX
// code (reference/.../deepinfer_mac/model/ops.py and model.py) operation by operation: the same
// roundings to bf16 at the same points, f32 everywhere in between. Reductions may sum in a
// different order than MLX, so results can differ from it in the last bits.
//
// The fp8 rounding (fp8_e4m3 from fp8.h) is MLX v0.32.2's, MIT, Copyright © 2023-2026 Apple Inc.

#include <metal_simdgroup>
#include <metal_stdlib>

using namespace metal;

typedef bfloat bfloat16_t;

constant constexpr float FP8_MAX = 448.0f;

// mx.to_fp8: round to nearest e4m3, saturating (MLX's fp8_e4m3 constructor, after PyTorch)
inline uint8_t to_e4m3(float f) {
    uint32_t fp8_max = 543 << 21;
    uint32_t denorm_mask = 141 << 23;
    uint32_t f_bits = as_type<uint32_t>(f);
    uint32_t sign = f_bits & 0x80000000;
    f_bits ^= sign;
    uint8_t bits;
    if (f_bits >= fp8_max) {
        bits = 0x7E;
    } else if (f_bits < (121 << 23)) {
        f_bits = as_type<uint32_t>(as_type<float>(f_bits) + as_type<float>(denorm_mask));
        bits = static_cast<uint8_t>(f_bits - denorm_mask);
    } else {
        uint8_t mant_odd = (f_bits >> 20) & 1;
        f_bits += ((uint32_t)(7 - 127) << 23) + 0x7FFFF;
        f_bits += mant_odd;
        bits = static_cast<uint8_t>(f_bits >> 20);
    }
    return bits | static_cast<uint8_t>(sign >> 24);
}

// mx.from_fp8(..., float32)
inline float from_e4m3(uint8_t b) {
    half h = as_type<half>(ushort((b & 127) << 7));
    h *= 256.0h;
    return float(b & 128 ? -h : h);
}

// ops._pow2_ceil_log2: 2**ceil(log2(x)) for positive normal x
inline float pow2_ceil(float x) {
    uint32_t bits = as_type<uint32_t>(x);
    uint32_t e = (bits >> 23) & 0xFF;
    e += (bits & 0x7FFFFF) != 0;
    return as_type<float>(e << 23);
}

inline float sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

// MLX's log1p (utils.h, after Goldberg); Metal has none
inline float mlx_log1p(float x) {
    float xp1 = 1.0f + x;
    if (xp1 == FLT_MAX) return FLT_MAX;
    if (xp1 == 1.0f) return x;
    return x * (log(xp1) / (xp1 - 1.0f));
}

// mx.logaddexp (binary_ops.h LogAddExp)
inline float logaddexp(float x, float y) {
    if (isnan(x) || isnan(y)) return NAN;
    float maxval = max(x, y), minval = min(x, y);
    return (minval == -INFINITY || maxval == INFINITY) ? maxval : maxval + mlx_log1p(exp(minval - maxval));
}

// ---- reductions over a threadgroup of up to 1024 threads

inline float tg_sum(float v, threadgroup float *scratch, uint lid, uint n_threads) {
    v = simd_sum(v);
    uint lane = lid % 32, sg = lid / 32;
    if (lane == 0) scratch[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = (n_threads + 31) / 32;
    float t = lid < n_sg ? scratch[lid] : 0.0f;
    if (sg == 0) t = simd_sum(t);
    if (lid == 0) scratch[0] = t;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = scratch[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

// ---- act_quant: ops._act_quant, fp8 fake-quant on blocks of 32, power-of-two scales. One
// simdgroup per block, a lane per value; the block's max is exact in any order. Grid: 32 threads
// per block, in threadgroups of whole simdgroups. x and y are bf16; y may alias x.

[[kernel]] void act_quant_bf16(const device bfloat16_t *x [[buffer(0)]], device bfloat16_t *y [[buffer(1)]],
                               const constant uint &n_blocks [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    if (t / 32 >= n_blocks) return;  // whole simdgroups leave together
    float v = float(x[t]);
    float amax = simd_max(abs(v));
    float s = pow2_ceil(max(amax, 1e-4f) / FP8_MAX);
    y[t] = bfloat16_t(from_e4m3(to_e4m3(clamp(v / s, -FP8_MAX, FP8_MAX))) * s);
}

// ---- rms_norm: ops._rms_c, one row per threadgroup. y = bf16(w * x * rsqrt(mean(x^2) + eps))

[[kernel]] void rms_norm_bf16(const device bfloat16_t *x [[buffer(0)]], const device bfloat16_t *w [[buffer(1)]],
                              device bfloat16_t *y [[buffer(2)]], const constant uint &n [[buffer(3)]],
                              const constant float &eps [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                              uint lid [[thread_position_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
    threadgroup float scratch[32];
    x += row * n;
    y += row * n;
    float ss = 0.0f;
    for (uint i = lid; i < n; i += nt) {
        float v = float(x[i]);
        ss += v * v;
    }
    float r = rsqrt(tg_sum(ss, scratch, lid, nt) / float(n) + eps);
    for (uint i = lid; i < n; i += nt) y[i] = bfloat16_t(float(w[i]) * (float(x[i]) * r));
}

// ---- hc mix: Block._hc_mixes_c then ops._hc_split_sinkhorn, for hc = 4 and 20 iterations.
// x: the 4 streams [4 * dim] bf16; fn [24, 4 * dim] f32; scale [3]; base [24].
// out [24] f32: pre[4], post[4], comb[4][4] (comb[j][k]: from stream j into stream k).
// Two kernels: hc_mix_partial sums x^2 and the 24 dot products over chunks of x, one
// threadgroup per chunk; hc_mix_finish adds the chunks in order and runs the Sinkhorn.

// Several rows at once (prefill): rs holds the rows' strides in elements, and the row comes from
// the grid (rs.x: x's; rs.y: the partials' or out's, by kernel). Each row's arithmetic is one row's.
[[kernel]] void hc_mix_partial(const device bfloat16_t *x [[buffer(0)]], const device float *fn [[buffer(1)]],
                               device float *partial [[buffer(2)]], const constant uint &n [[buffer(3)]],
                               const constant uint &chunk [[buffer(4)]], const constant uint4 &rs [[buffer(5)]],
                               uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]],
                               uint nt [[threads_per_threadgroup]]) {
    threadgroup float scratch[32];
    const uint chunks = (n + chunk - 1) / chunk, g = tg % chunks, row = tg / chunks;  // the grid: chunks of row 0, then of row 1, ...
    x += row * rs.x;
    partial += row * rs.y;
    const uint start = g * chunk, end = min(n, start + chunk);
    float ss = 0.0f, dot[24] = {0};
    for (uint i = start + lid; i < end; i += nt) {
        float v = float(x[i]);
        ss += v * v;
        for (int r = 0; r < 24; r++) dot[r] += v * fn[r * n + i];
    }
    ss = tg_sum(ss, scratch, lid, nt);
    if (lid == 0) partial[g * 25] = ss;
    for (int r = 0; r < 24; r++) {
        float d = tg_sum(dot[r], scratch, lid, nt);
        if (lid == 0) partial[g * 25 + 1 + r] = d;
    }
}

[[kernel]] void hc_mix_finish(const device float *partial [[buffer(0)]], const device float *scale [[buffer(1)]],
                              const device float *base [[buffer(2)]], device float *out [[buffer(3)]],
                              const constant uint &n [[buffer(4)]], const constant uint &chunks [[buffer(5)]],
                              const constant float &norm_eps [[buffer(6)]], const constant float &hc_eps [[buffer(7)]],
                              const constant uint4 &rows [[buffer(8)]], uint tg [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    partial += tg * rows.x;  // the grid's x is the row; rows.x: the partials' row stride, rows.y: out's
    out += tg * rows.y;
    // one simdgroup. Lane r < 25 sums column r of the partials (x^2 first, then the 24 dots);
    // lanes 8..23 then hold comb[j][k] at lane 8 + 4j + k. Row and column sums gather their four
    // values by shuffle, in the same order a single thread would add them.
    float v = 0.0f;
    if (lane < 25)
        for (uint g = 0; g < chunks; g++) v += partial[g * 25 + lane];
    const float rs = rsqrt(simd_shuffle(v, 0) / float(n) + norm_eps);
    const uint r = min(lane, 23u);
    const float mix = simd_shuffle(v, (ushort)(r + 1)) * rs;
    if (lane < 4) out[lane] = sigmoid(mix * scale[0] + base[lane]) + hc_eps;
    else if (lane < 8) out[lane] = 2.0f * sigmoid(mix * scale[1] + base[lane]);
    const uint j = (r >= 8 ? r - 8 : 0) / 4, k = (r >= 8 ? r - 8 : 0) % 4;
    const ushort row0 = (ushort)(8 + 4 * j), col0 = (ushort)(8 + k);
    float c = mix * scale[2] + base[r];
    float m = max(max(simd_shuffle(c, row0), simd_shuffle(c, row0 + 1)), max(simd_shuffle(c, row0 + 2), simd_shuffle(c, row0 + 3)));
    c = exp(c - m);
    float s = simd_shuffle(c, row0) + simd_shuffle(c, row0 + 1) + simd_shuffle(c, row0 + 2) + simd_shuffle(c, row0 + 3);
    c = c * (1.0f / s) + hc_eps;  // MLX's softmax multiplies by 1/sum
    for (int it = 0; it < 20; it++) {
        if (it > 0) {  // the first pass normalizes columns only
            s = simd_shuffle(c, row0) + simd_shuffle(c, row0 + 1) + simd_shuffle(c, row0 + 2) + simd_shuffle(c, row0 + 3) + hc_eps;
            c = c / s;
        }
        s = simd_shuffle(c, col0) + simd_shuffle(c, col0 + 4) + simd_shuffle(c, col0 + 8) + simd_shuffle(c, col0 + 12) + hc_eps;
        c = c / s;
    }
    if (lane >= 8 && lane < 24) out[lane] = c;
}

// ---- hc_pre: Block._hc_pre_c. y[d] = bf16(sum_j pre[j] * x[j][d])

// rows: grid z, strides rs.x (x), rs.y (pre), rs.z (y)
[[kernel]] void hc_pre(const device bfloat16_t *x [[buffer(0)]], const device float *pre [[buffer(1)]],
                       device bfloat16_t *y [[buffer(2)]], const constant uint &n [[buffer(3)]], const constant uint4 &rs [[buffer(4)]],
                       uint3 p [[thread_position_in_grid]]) {
    const uint d = p.x;
    if (d >= n) return;
    x += p.z * rs.x, pre += p.z * rs.y, y += p.z * rs.z;
    float acc = pre[0] * float(x[d]);
    for (int j = 1; j < 4; j++) acc += pre[j] * float(x[j * n + d]);
    y[d] = bfloat16_t(acc);
}

// ---- hc_post: Block._hc_post. y[k][d] = bf16(post[k] * h[d] + sum_j comb[j][k] * residual[j][d]),
// the sum over j in order. mix holds pre[4], post[4], comb[16], as hc_mix writes them.

// rows: grid z, strides rs.x (h), rs.y (residual and y), rs.z (mix)
[[kernel]] void hc_post(const device bfloat16_t *h [[buffer(0)]], const device bfloat16_t *residual [[buffer(1)]],
                        const device float *mix [[buffer(2)]], device bfloat16_t *y [[buffer(3)]],
                        const constant uint &n [[buffer(4)]], const constant uint4 &rs [[buffer(5)]], uint3 p [[thread_position_in_grid]]) {
    uint d = p.x, k = p.y;
    if (d >= n || k >= 4) return;
    h += p.z * rs.x, residual += p.z * rs.y, y += p.z * rs.y, mix += p.z * rs.z;
    const device float *post = mix + 4, *comb = mix + 8;
    float acc = comb[0 * 4 + k] * float(residual[d]);
    for (int j = 1; j < 4; j++) acc = acc + comb[j * 4 + k] * float(residual[j * n + d]);
    y[k * n + d] = bfloat16_t(post[k] * float(h[d]) + acc);
}

// ---- matvec for plain (unquantized) weights: y[r] = sum_k x[k] * w[r][k], f32 accumulation.
// For the router gate (bf16 weights used as f32) and the small bf16 projections. Threadgroups of
// 256: eight simdgroups, one row each. Each lane takes 4 adjacent values per 128, so a simdgroup
// reads 256 contiguous bytes of bf16 at a time. K must be a multiple of 4. Grid ((N + 7) / 8).

template <typename TX, typename TW, typename TY>
[[kernel]] void matvec(const device TX *x [[buffer(0)]], const device TW *w [[buffer(1)]], device TY *y [[buffer(2)]],
                       const constant uint &K [[buffer(3)]], const constant uint &N [[buffer(4)]], const constant uint4 &rs [[buffer(5)]],
                       uint tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    const uint blocks = (N + 7) / 8, row = (tgp % blocks) * 8 + sg, z = tgp / blocks;  // the grid: row 0's blocks, then row 1's, ...
    x += z * rs.x, y += z * rs.y;  // strides rs.x (x), rs.y (y)
    if (row >= N) return;
    const device TW *wr = w + (ulong)row * K;
    float acc = 0.0f;
    for (uint k = lane * 4; k < K; k += 128)
        for (uint j = 0; j < 4; j++) acc += float(x[k + j]) * float(wr[k + j]);
    acc = simd_sum(acc);
    if (lane == 0) y[row] = TY(acc);
}

template [[host_name("matvec_bf16_bf16_f32")]] [[kernel]] void matvec<bfloat16_t, bfloat16_t, float>(
    const device bfloat16_t *, const device bfloat16_t *, device float *, const constant uint &, const constant uint &, const constant uint4 &, uint, uint, uint);
template [[host_name("matvec_bf16_bf16_bf16")]] [[kernel]] void matvec<bfloat16_t, bfloat16_t, bfloat16_t>(
    const device bfloat16_t *, const device bfloat16_t *, device bfloat16_t *, const constant uint &, const constant uint &, const constant uint4 &, uint, uint, uint);
template [[host_name("matvec_f32_f32_f32")]] [[kernel]] void matvec<float, float, float>(
    const device float *, const device float *, device float *, const constant uint &, const constant uint &, const constant uint4 &, uint, uint, uint);

// ---- router: MoE._route_shared's routing. logits [n_experts] f32 from the gate matvec.
// scores = sqrt(logaddexp(logits, 0)); pick the top k of scores + bias; weights are the picked
// scores, normalized to sum 1 and times route_scale. One threadgroup of up to 512; each pick is
// a parallel argmax, ties to the lower id. ids in descending order of score + bias (the
// reference's argpartition leaves them in no particular order).

[[kernel]] void router_topk(const device float *logits [[buffer(0)]], const device float *bias [[buffer(1)]],
                            device uint *ids [[buffer(2)]], device float *weights [[buffer(3)]],
                            const constant uint &n_experts [[buffer(4)]], const constant uint &k [[buffer(5)]],
                            const constant float &route_scale [[buffer(6)]], const constant uint4 &rs [[buffer(7)]],
                            uint tgp [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]],
                            uint nt [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    logits += tgp * rs.x, ids += tgp * rs.y, weights += tgp * rs.y;  // the grid's x is the row; strides rs.x, rs.y
    threadgroup float score[512], key[512], red_v[16];
    threadgroup uint picked[16], red_i[16];
    for (uint e = lid; e < n_experts; e += nt) {
        float s = sqrt(logaddexp(logits[e], 0.0f));
        score[e] = s;
        key[e] = s + bias[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n_sg = (nt + 31) / 32;
    for (uint j = 0; j < k; j++) {
        float v = -INFINITY;
        uint idx = 0xFFFFFFFF;
        for (uint e = lid; e < n_experts; e += nt)
            if (key[e] > v) v = key[e], idx = e;
        float mv = simd_max(v);
        uint mi = simd_min(v == mv ? idx : 0xFFFFFFFFu);
        if (lane == 0) red_v[sg] = mv, red_i[sg] = mi;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid == 0) {
            float bv = red_v[0];
            uint bi = red_i[0];
            for (uint s = 1; s < n_sg; s++)
                if (red_v[s] > bv || (red_v[s] == bv && red_i[s] < bi)) bv = red_v[s], bi = red_i[s];
            picked[j] = bi;
            key[bi] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid != 0) return;
    float sum = 0.0f;
    for (uint j = 0; j < k; j++) sum += score[picked[j]];
    for (uint j = 0; j < k; j++) {
        ids[j] = picked[j];
        weights[j] = score[picked[j]] / (sum + 1e-20f) * route_scale;
    }
}

// ---- swiglu: model._swiglu_c, on f32 values of bf16 inputs, times an optional routing weight,
// then rounded to bf16. g, u, y: [rows, n]; weight[row] scales row `row` (pass ones for none).

[[kernel]] void swiglu_bf16(const device bfloat16_t *g [[buffer(0)]], const device bfloat16_t *u [[buffer(1)]],
                            const device float *weight [[buffer(2)]], device bfloat16_t *y [[buffer(3)]],
                            const constant uint &n [[buffer(4)]], const constant float &limit [[buffer(5)]],
                            const constant uint &use_weight [[buffer(6)]], uint2 p [[thread_position_in_grid]]) {
    uint i = p.x, row = p.y;
    if (i >= n) return;
    float gate = float(g[row * n + i]), up = float(u[row * n + i]);
    if (limit > 0) {
        up = clamp(up, -limit, limit);
        gate = min(gate, limit);
    }
    float h = gate * sigmoid(gate) * up;
    if (use_weight) h = weight[row] * h;
    y[row * n + i] = bfloat16_t(h);
}

// ---- the MoE's sum: y = bf16(shared + sum_i o[i]), as MoE._experts_into's y + o.sum(axis=0):
// the routed rows are summed first, in the router's order: row at[i] of o holds the router's
// i-th expert, whatever order the experts ran in. So the sum doesn't depend on which experts were
// cached. shared and o [count, n] bf16. (The reference sums cache hits and misses as two groups,
// in cache-slot order, which a port can't reproduce.)

[[kernel]] void moe_sum(const device bfloat16_t *shared [[buffer(0)]], const device bfloat16_t *o [[buffer(1)]],
                        device bfloat16_t *y [[buffer(2)]], const constant uint &n [[buffer(3)]],
                        const constant uint &count [[buffer(4)]], const device uint *at [[buffer(5)]],
                        const constant uint4 &rs [[buffer(6)]], uint3 p [[thread_position_in_grid]]) {
    const uint d = p.x;
    if (d >= n) return;
    shared += p.z * rs.x, y += p.z * rs.x, at += p.z * rs.y;  // rows: grid z, strides rs.x (shared, y), rs.y (at)
    float acc = float(o[at[0] * n + d]);
    for (uint i = 1; i < count; i++) acc += float(o[at[i] * n + d]);
    y[d] = bfloat16_t(float(shared[d]) + acc);
}

// ---- RoPE on the last 64 dims of each row: ops.rope_tail with Rope.cos_sin. Adjacent pairs
// (x[2i], x[2i+1]) rotate by pos * inv[i]. x [rows, dim] bf16, rotated in place. pos[row / per]
// gives each row's position, so heads sharing a token can share one entry.

[[kernel]] void rope_tail_bf16(device bfloat16_t *x [[buffer(0)]], const device int *pos [[buffer(1)]],
                               const device float *inv [[buffer(2)]], const constant uint &dim [[buffer(3)]],
                               const constant uint &per [[buffer(4)]], const constant uint &inverse [[buffer(5)]],
                               uint2 p [[thread_position_in_grid]]) {
    uint i = p.x, row = p.y;  // i: the pair, 0..31
    if (i >= 32) return;
    float ang = float(pos[row / per]) * inv[i];
    float c = precise::cos(ang), s = precise::sin(ang);
    if (inverse) s = -s;
    device bfloat16_t *t = x + (ulong)row * dim + dim - 64 + 2 * i;
    float a = float(t[0]), b = float(t[1]);
    t[0] = bfloat16_t(a * c - b * s);
    t[1] = bfloat16_t(a * s + b * c);
}

// ---- fp4_act_quant: ops._fp4_act_quant, fp4 (e2m1) fake-quant per block. Power-of-two scales,
// or with e4m3_scale, scales rounded to e4m3. One thread per block; in place.

inline float round_e2m1(float x) {
    float a = abs(x);
    float q = a <= 0.25f ? 0.0f : a < 0.75f ? 0.5f : a <= 1.25f ? 1.0f : a < 1.75f ? 1.5f
            : a <= 2.5f ? 2.0f : a < 3.5f ? 3.0f : a <= 5.0f ? 4.0f : 6.0f;
    return x < 0 ? -q : q;
}

[[kernel]] void fp4_act_quant_bf16(device bfloat16_t *x [[buffer(0)]], const constant uint &n_blocks [[buffer(1)]],
                                   const constant uint &block [[buffer(2)]], const constant uint &e4m3_scale [[buffer(3)]],
                                   uint b [[thread_position_in_grid]]) {
    if (b >= n_blocks) return;
    device bfloat16_t *xb = x + b * block;
    float amax = 0.0f;
    for (uint i = 0; i < block; i++) amax = max(amax, abs(float(xb[i])));
    float s = e4m3_scale ? from_e4m3(to_e4m3(max(amax, 6.0f * 0.001953125f) / 6.0f)) : pow2_ceil(max(amax, 6.0f * 1.17549435e-38f) / 6.0f);
    for (uint i = 0; i < block; i++) xb[i] = bfloat16_t(round_e2m1(clamp(float(xb[i]) / s, -6.0f, 6.0f)) * s);
}

// ---- y = bf16(f32(x) * c)

[[kernel]] void scale_bf16(const device bfloat16_t *x [[buffer(0)]], device bfloat16_t *y [[buffer(1)]],
                           const constant float &c [[buffer(2)]], const constant uint &n [[buffer(3)]],
                           uint i [[thread_position_in_grid]]) {
    if (i < n) y[i] = bfloat16_t(float(x[i]) * c);
}

// ---- the indexer's score for one query: Attention._index_block up to the head sum.
// q [heads, hd] bf16, keys [T, hd] bf16, w [heads] bf16 -> score[t] = f32(bf16(sum_h
// bf16(relu(bf16(q_h . k_t)) * w_h))), or -inf for t >= visible. One threadgroup per key, one
// simdgroup per head (heads <= 32); the head sum runs in head order, as the reference's does.

[[kernel]] void index_score(const device bfloat16_t *q [[buffer(0)]], const device bfloat16_t *keys [[buffer(1)]],
                            const device bfloat16_t *w [[buffer(2)]], device float *score [[buffer(3)]],
                            const constant uint &heads [[buffer(4)]], const constant uint &hd [[buffer(5)]],
                            const constant uint &T [[buffer(6)]], const constant uint &visible [[buffer(7)]],
                            uint t [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float hs[32];
    if (t >= T) return;
    if (t >= visible) {
        if (sg == 0 && lane == 0) score[t] = -INFINITY;
        return;
    }
    if (sg < heads) {
        float d = 0.0f;
        for (uint i = lane; i < hd; i += 32) d += float(q[sg * hd + i]) * float(keys[(ulong)t * hd + i]);
        d = simd_sum(d);
        if (lane == 0) hs[sg] = float(bfloat16_t(max(float(bfloat16_t(d)), 0.0f) * float(w[sg])));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0) {
        float acc = 0.0f;
        for (uint h = 0; h < heads; h++) acc += hs[h];
        score[t] = float(bfloat16_t(acc));
    }
}

// The same score with each key read once: one simdgroup per key, looping over the heads, where
// index_score gives each head its own simdgroup and so reads every key `heads` times. Each
// (head, key) dot product keeps index_score's order (a lane's strided terms, then simd_sum), and
// the head sum runs in head order, so the scores are bit-identical. The cost grows with the
// context, and at 20K tokens the keys' traffic was what index_score spent its time on.
// INDEX_KEYS_PER_TG simdgroups per threadgroup; hd <= 32 * INDEX_LANE_MAX.

#define INDEX_KEYS_PER_TG 8
#define INDEX_LANE_MAX 8

[[kernel]] void index_score_keys(const device bfloat16_t *q [[buffer(0)]], const device bfloat16_t *keys [[buffer(1)]],
                                 const device bfloat16_t *w [[buffer(2)]], device float *score [[buffer(3)]],
                                 const constant uint &heads [[buffer(4)]], const constant uint &hd [[buffer(5)]],
                                 const constant uint &T [[buffer(6)]], const constant uint &visible [[buffer(7)]],
                                 uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    const uint t = tg * INDEX_KEYS_PER_TG + sg;
    if (t >= T) return;
    if (t >= visible) {
        if (lane == 0) score[t] = -INFINITY;
        return;
    }
    float kv[INDEX_LANE_MAX];
    uint n = 0;
    for (uint i = lane; i < hd; i += 32) kv[n++] = float(keys[(ulong)t * hd + i]);
    float acc = 0.0f;
    for (uint h = 0; h < heads; h++) {
        float d = 0.0f;
        uint j = 0;
        for (uint i = lane; i < hd; i += 32) d += float(q[h * hd + i]) * kv[j++];
        d = simd_sum(d);
        acc += float(bfloat16_t(max(float(bfloat16_t(d)), 0.0f) * float(w[h])));
    }
    if (lane == 0) score[t] = float(bfloat16_t(acc));
}

// ---- which compressed positions a query attends to: Attention._index_block from the score on.
//   mode 0: plain; 1: this layer is the candidate source (writes cand); 2: apply cand.
// Candidates (select_candidate_blocks): a block of `block` positions scores its best position,
// the query's own last block +inf; the best ctopk blocks under topk_positions' order are kept,
// unless all their scores are -inf. With ctopk blocks or fewer, every block with a score is.
// Then, when T <= topk, every position; otherwise topk_positions' best topk under its total
// order (the bf16 score, ties to the earlier position), found by radix select on a 16-bit key.
// Either way idx [topk] holds the chosen positions ascending, with -1 for any whose score is
// -inf or that lies at or past visible, then -1 to the end. One threadgroup of 1024; bscore holds
// the block scores.

// topk_positions' key: monotone in the bf16 value, -0 as +0, NaN as -inf
inline uint order_key(float s) {
    s = s == 0.0f ? 0.0f : isnan(s) ? -INFINITY : s;
    uint b = as_type<ushort>(bfloat16_t(s));
    return b >= 0x8000 ? 0xFFFF - b : b | 0x8000;
}

// exclusive prefix sum of v over the threadgroup; total gets the sum
inline uint tg_scan(uint v, threadgroup uint *scratch, uint lid, uint nt, thread uint &total) {
    uint lane = lid % 32, sg = lid / 32, n_sg = (nt + 31) / 32;
    uint pre = simd_prefix_exclusive_sum(v);
    if (lane == 31) scratch[sg] = pre + v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        uint t = lane < n_sg ? scratch[lane] : 0;
        uint p = simd_prefix_exclusive_sum(t);
        if (lane < n_sg) scratch[32 + lane] = p;
        if (lane == n_sg - 1) scratch[64] = p + t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint r = scratch[32 + sg] + pre;
    total = scratch[64];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

// the k best of s[0, n) under order_key, by radix select: the k-th largest key (x) and how many
// entries equal to it are taken, the earliest first (y). n > k.
inline uint2 select_threshold(const device float *s, uint n, uint k, threadgroup atomic_uint *hist, threadgroup uint *pick, uint lid,
                              uint nt) {
    // its high byte, then its low byte
    for (uint i = lid; i < 256; i += nt) atomic_store_explicit(&hist[i], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint t = lid; t < n; t += nt) atomic_fetch_add_explicit(&hist[order_key(s[t]) >> 8], 1, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        uint above = 0, hb = 255;
        for (;; hb--) {
            uint c = atomic_load_explicit(&hist[hb], memory_order_relaxed);
            if (above + c >= k || hb == 0) break;
            above += c;
        }
        pick[0] = hb, pick[2] = above;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint hb = pick[0];
    for (uint i = lid; i < 256; i += nt) atomic_store_explicit(&hist[i], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint t = lid; t < n; t += nt) {
        uint key = order_key(s[t]);
        if (key >> 8 == hb) atomic_fetch_add_explicit(&hist[key & 0xFF], 1, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        uint above = pick[2], lb = 255;
        for (;; lb--) {
            uint c = atomic_load_explicit(&hist[lb], memory_order_relaxed);
            if (above + c >= k || lb == 0) break;
            above += c;
        }
        pick[0] = hb << 8 | lb, pick[1] = k - above;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint2 r = uint2(pick[0], pick[1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

// each thread takes a contiguous run [t0, t1) of s[0, n); the rank among all entries equal to
// thresh of the run's first one, so ties go earliest first
inline uint tie_rank(const device float *s, uint n, uint thresh, threadgroup uint *scratch, uint lid, uint nt, thread uint &t0,
                     thread uint &t1) {
    const uint per = (n + nt - 1) / nt;
    t0 = min(n, lid * per), t1 = min(n, t0 + per);
    uint ties = 0;
    for (uint t = t0; t < t1; t++) ties += order_key(s[t]) == thresh;
    uint total;
    return tg_scan(ties, scratch, lid, nt, total);
}

[[kernel]] void index_select(device float *score [[buffer(0)]], device int *idx [[buffer(1)]],
                             device uchar *cand [[buffer(2)]], const constant uint &T [[buffer(3)]],
                             const constant uint &visible [[buffer(4)]], const constant uint &topk [[buffer(5)]],
                             const constant uint &mode [[buffer(6)]], const constant uint &block [[buffer(7)]],
                             const constant uint &ctopk [[buffer(8)]], device float *bscore [[buffer(9)]],
                             uint lid [[thread_position_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
    threadgroup atomic_uint hist[256];
    threadgroup uint scratch[72];
    threadgroup uint pick[3];  // the threshold key, how many ties to take, how many keys lie above
    if (mode == 1) {
        const uint nb = (T + block - 1) / block, last = (visible - 1) / block;
        for (uint b = lid; b < nb; b += nt) {
            float m = -INFINITY;
            for (uint t = b * block; t < min(T, (b + 1) * block); t++) m = max(m, score[t]);
            bscore[b] = b == last ? INFINITY : m;
        }
        threadgroup_barrier(mem_flags::mem_device);
        const bool all = nb <= ctopk;
        const uint2 th = all ? uint2(0, 0) : select_threshold(bscore, nb, ctopk, hist, pick, lid, nt);
        uint b0, b1, r = 0;
        if (all) b0 = min(nb, lid * ((nb + nt - 1) / nt)), b1 = min(nb, b0 + (nb + nt - 1) / nt);
        else r = tie_rank(bscore, nb, th.x, scratch, lid, nt, b0, b1);
        for (uint b = b0; b < b1; b++) {
            const uint key = order_key(bscore[b]);
            const bool keep = bscore[b] > -INFINITY && (all || key > th.x || (key == th.x && r++ < th.y));
            for (uint t = b * block; t < min(T, (b + 1) * block); t++) cand[t] = keep;
        }
    } else if (mode == 2) {
        for (uint t = lid; t < T; t += nt)
            if (!cand[t]) score[t] = -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (T <= topk) {
        for (uint t = lid; t < topk; t += nt) idx[t] = (t < T && t < visible && score[t] > -INFINITY) ? int(t) : -1;
        return;
    }
    const uint2 th = select_threshold(score, T, topk, hist, pick, lid, nt);
    const uint thresh = th.x, need = th.y;
    // every chosen position is written in ascending order
    uint t0, t1;
    const uint rank = tie_rank(score, T, thresh, scratch, lid, nt, t0, t1);
    uint chosen = 0;
    for (uint t = t0, r = rank; t < t1; t++) {
        uint k = order_key(score[t]);
        if (k > thresh) chosen++;
        else if (k == thresh) chosen += r++ < need;
    }
    uint total;
    uint out = tg_scan(chosen, scratch, lid, nt, total);
    for (uint t = t0, r = rank; t < t1; t++) {
        uint k = order_key(score[t]);
        bool take = k > thresh || (k == thresh && r++ < need);
        if (take) idx[out++] = (t < visible && score[t] > -INFINITY) ? int(t) : -1;
    }
}

// ---- the compressor's pooling for ratio 2 at decode: _compress with one new row. rows [2, dim]
// f32 kv and score: the carried tail, then the new row. out[d] = bf16(sum_r kv[r][d] * softmax_r).

[[kernel]] void compress_pool2(const device float *kv [[buffer(0)]], const device float *score [[buffer(1)]],
                               device bfloat16_t *out [[buffer(2)]], const constant uint &dim [[buffer(3)]],
                               uint d [[thread_position_in_grid]]) {
    if (d >= dim) return;
    float s0 = score[d], s1 = score[dim + d];
    float m = max(s0, s1);
    float e0 = exp(s0 - m), e1 = exp(s1 - m);
    float inv = 1.0f / (e0 + e1);  // MLX's softmax multiplies by 1/sum
    out[d] = bfloat16_t(kv[d] * (e0 * inv) + kv[dim + d] * (e1 * inv));
}

// ---- the attention core for one query: Attention._core (and ops.sparse_attn).
// q [heads, D] bf16. Keys (== values) come from two lists: wkeys [nw] index into wsrc (the
// window plus the new row), ckeys [nc] into comp (compressed rows); -1 marks an empty slot.
// s = q.k * scale over valid keys; p = exp(s - max); denom = sum p + exp(sink - max);
// o = sum bf16(p) * k / denom. o [heads, D] bf16. D <= 512, and up to 1024 keys.
// All heads share the keys, so one threadgroup of 1024 takes ATTN_HEADS heads and reads each key
// once for all of them. Grid: heads / ATTN_HEADS. Each simdgroup scores keys in turn, its 32 lanes
// splitting the dot product so that a key's row is read contiguously. For the output, eight
// groups of 128 threads each take a contiguous run of keys, every thread 4 dims of every head;
// the groups' sums are then added in order. Per head, every sum runs in the same order as with
// one head per threadgroup.

#define ATTN_GROUPS 8
#define ATTN_HEADS 2  // 2 measured fastest: 4 runs short of registers; the host's grid must match
#define COMP_ROW 0x40000000

[[kernel]] void attn_core(const device bfloat16_t *q [[buffer(0)]], const device bfloat16_t *wsrc [[buffer(1)]],
                          const device int *wkeys [[buffer(2)]], const device bfloat16_t *comp [[buffer(3)]],
                          const device int *ckeys [[buffer(4)]], const device float *sink [[buffer(5)]],
                          device bfloat16_t *o [[buffer(6)]], const constant uint &D [[buffer(7)]],
                          const constant uint &nw [[buffer(8)]], const constant uint &nc [[buffer(9)]],
                          const constant float &scale [[buffer(10)]], uint hb [[threadgroup_position_in_grid]],
                          uint lid [[thread_position_in_threadgroup]], uint nt [[threads_per_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float p[ATTN_HEADS][1024];
    threadgroup float qs[ATTN_HEADS * 512];  // the heads' q, then the output sums
    threadgroup int rows[1024];              // a key's row: in wsrc, or with COMP_ROW set, in comp; -1 for none
    threadgroup float red[32];
    const uint n = nw + nc, n_sg = nt / 32, h0 = hb * ATTN_HEADS;
    // each key's row, once; the heads' q
    for (uint j = lid; j < n; j += nt) {
        int k = j < nw ? wkeys[j] : ckeys[j - nw];
        rows[j] = k < 0 ? -1 : j < nw ? k : (k | COMP_ROW);
    }
    for (uint i = lid; i < ATTN_HEADS * D; i += nt) qs[(i / D) * 512 + i % D] = float(q[h0 * D + i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // scores: a simdgroup per key, for every head
    for (uint j = sg; j < n; j += n_sg) {
        const int rj = rows[j];
        const device bfloat16_t *kr = rj < 0 ? nullptr : (rj & COMP_ROW) ? comp + (ulong)(rj & ~COMP_ROW) * D : wsrc + (ulong)rj * D;
        if (kr) {
            float kv[16];
            for (uint i = 0; i < 16; i++) kv[i] = lane + 32 * i < D ? float(kr[lane + 32 * i]) : 0.0f;
            for (uint hh = 0; hh < ATTN_HEADS; hh++) {
                float acc = 0.0f;
                for (uint i = 0; i < 16 && lane + 32 * i < D; i++) acc += qs[hh * 512 + lane + 32 * i] * kv[i];
                float s = simd_sum(acc) * scale;
                if (lane == 0) p[hh][j] = s;
            }
        } else if (lane == 0) {
            for (uint hh = 0; hh < ATTN_HEADS; hh++) p[hh][j] = -INFINITY;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // softmax statistics, head by head
    float denom[ATTN_HEADS];
    for (uint hh = 0; hh < ATTN_HEADS; hh++) {
        float local_max = -INFINITY;
        for (uint j = lid; j < n; j += nt) local_max = max(local_max, p[hh][j]);
        local_max = simd_max(local_max);
        if (lid % 32 == 0) red[lid / 32] = local_max;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float m = -INFINITY;
        for (uint i = 0; i < (nt + 31) / 32; i++) m = max(m, red[i]);
        m = max(m, -1e30f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float local_sum = 0.0f;
        for (uint j = lid; j < n; j += nt) {
            float e = exp(p[hh][j] - m);
            local_sum += e;
            p[hh][j] = float(bfloat16_t(e));  // probabilities go through bf16 before the PV product
        }
        local_sum = simd_sum(local_sum);
        if (lid % 32 == 0) red[lid / 32] = local_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float d = 0.0f;
        for (uint i = 0; i < (nt + 31) / 32; i++) d += red[i];
        denom[hh] = d + exp(sink[h0 + hh] - m);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // output: group gr sums keys [gr * per, (gr + 1) * per) for dims d0..d0+3 of every head
    const uint gr = lid / 128, d0 = (lid % 128) * 4, per = (n + ATTN_GROUPS - 1) / ATTN_GROUPS;
    const bool mine = gr < ATTN_GROUPS && d0 < D;
    float acc[ATTN_HEADS][4];
    for (uint hh = 0; hh < ATTN_HEADS; hh++)
        for (uint i = 0; i < 4; i++) acc[hh][i] = 0.0f;
    if (mine) {
        for (uint j = gr * per; j < min(n, (gr + 1) * per); j++) {
            const int rj = rows[j];
            if (rj < 0) continue;  // its probability is 0 for every head
            const device bfloat16_t *kr = ((rj & COMP_ROW) ? comp + (ulong)(rj & ~COMP_ROW) * D : wsrc + (ulong)rj * D) + d0;
            float kv[4];
            for (uint i = 0; i < 4; i++) kv[i] = float(kr[i]);
            for (uint hh = 0; hh < ATTN_HEADS; hh++) {
                float pj = p[hh][j];
                if (pj == 0.0f) continue;
                for (uint i = 0; i < 4; i++) acc[hh][i] += pj * kv[i];
            }
        }
    }
    // the groups' sums, added in group order into qs
    for (uint g = 0; g < ATTN_GROUPS; g++) {
        if (mine && gr == g)
            for (uint hh = 0; hh < ATTN_HEADS; hh++)
                for (uint i = 0; i < 4; i++) qs[hh * 512 + d0 + i] = g == 0 ? acc[hh][i] : qs[hh * 512 + d0 + i] + acc[hh][i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = lid; i < ATTN_HEADS * D; i += nt) {
        const uint hh = i / D, d = i % D;
        o[(h0 + hh) * D + d] = bfloat16_t(qs[hh * 512 + d] / denom[hh]);
    }
}

// ---- Engram rows: 4-bit affine, group 32, as mx.dequantize decodes them (quantized.h
// affine_dequantize: out = scale * q + bias, in bf16 arithmetic). raw [rows, row_bytes]: 128 bytes
// of nibbles (element 2i in byte i's low nibble), 8 bf16 scales, 8 bf16 biases. One thread per byte.

[[kernel]] void engram_dequant(const device uint8_t *raw [[buffer(0)]], device bfloat16_t *out [[buffer(1)]],
                               const constant uint &rows [[buffer(2)]], const constant uint &row_bytes [[buffer(3)]],
                               uint2 p [[thread_position_in_grid]]) {
    uint byte = p.x, r = p.y;  // byte 0..127 of row r
    if (byte >= 128 || r >= rows) return;
    const device uint8_t *row = raw + (ulong)r * row_bytes;
    const device bfloat16_t *scales = (const device bfloat16_t *)(row + 128), *biases = scales + 8;
    uint8_t val = row[byte];
    uint g = (byte * 2) / 32;
    bfloat16_t scale = scales[g], bias = biases[g];
    for (int i = 0; i < 2; i++) {
        uint8_t d = (val >> (4 * i)) & 0x0f;
        out[(ulong)r * 256 + byte * 2 + i] = scale * d + bias;
    }
}

// ---- Engram's gated add: Engram.__call__ after the wkv projection. h [4, dim] bf16 streams,
// kv [5 * dim] bf16: four keys then the value; qw, kw [4, dim]. Per stream:
// dot = sum(h * (qw * kw) * key) * rsqrt(mean(h^2) + eps) * rsqrt(mean(key^2) + eps) * dim^-0.5,
// gate = sigmoid(sign(dot) * sqrt(max(|dot|, 1e-6))), out = bf16(h + gate * value).
// One threadgroup per stream.

[[kernel]] void engram_gate(const device bfloat16_t *h [[buffer(0)]], const device bfloat16_t *kv [[buffer(1)]],
                            const device bfloat16_t *qw [[buffer(2)]], const device bfloat16_t *kw [[buffer(3)]],
                            device bfloat16_t *out [[buffer(4)]], const constant uint &dim [[buffer(5)]],
                            const constant float &eps [[buffer(6)]], const constant float &inv_sqrt_dim [[buffer(7)]],
                            uint s [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]],
                            uint nt [[threads_per_threadgroup]]) {
    threadgroup float scratch[32];
    const device bfloat16_t *hs = h + s * dim, *key = kv + s * dim, *value = kv + 4 * dim;
    float hh = 0, kk = 0, dot = 0;
    for (uint d = lid; d < dim; d += nt) {
        float hf = float(hs[d]), k = float(key[d]);
        float qk = float(qw[s * dim + d]) * float(kw[s * dim + d]);
        hh += hf * hf;
        kk += k * k;
        dot += hf * qk * k;
    }
    hh = tg_sum(hh, scratch, lid, nt);
    kk = tg_sum(kk, scratch, lid, nt);
    dot = tg_sum(dot, scratch, lid, nt);
    float rstd = rsqrt(hh / float(dim) + eps) * rsqrt(kk / float(dim) + eps);
    float d = dot * rstd * inv_sqrt_dim;
    float gate = sigmoid(sign(d) * sqrt(max(abs(d), 1e-6f)));
    for (uint i = lid; i < dim; i += nt) out[s * dim + i] = bfloat16_t(float(hs[i]) + gate * float(value[i]));
}

// ---- copies

[[kernel]] void copy_bf16(const device bfloat16_t *x [[buffer(0)]], device bfloat16_t *y [[buffer(1)]],
                          const constant uint &n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) y[i] = x[i];
}

// the embedding into all four streams: Transformer.forward's mx.repeat(h[:, None, :], hc_mult)
[[kernel]] void repeat4_bf16(const device bfloat16_t *x [[buffer(0)]], device bfloat16_t *y [[buffer(1)]],
                             const constant uint &n [[buffer(2)]], uint2 p [[thread_position_in_grid]]) {
    if (p.x < n && p.y < 4) y[p.y * n + p.x] = x[p.x];
}

// ---- filler: busy work that keeps the GPU from dropping its clock while it waits for reads.
// One simdgroup, iters dependent multiply-adds; the result goes to sink so nothing is optimized out.

[[kernel]] void gpu_fill(device float *sink [[buffer(0)]], const constant uint &iters [[buffer(1)]],
                         uint lane [[thread_index_in_simdgroup]]) {
    float a = float(lane) * 1e-3f;
    for (uint i = 0; i < iters; i++) a = fma(a, 0.999f, 1e-4f);
    if (a == -1.0f) sink[lane] = a;  // never true; keeps the loop
}

// ---- the mean of the 4 hc streams, as MLX's mean over that axis: the sum rounded to bf16, then
// times 1/4 (exact). x [4, n] bf16; y [n] bf16. DSpark's input from the last layers.

[[kernel]] void hc_mean_bf16(const device bfloat16_t *x [[buffer(0)]], device bfloat16_t *y [[buffer(1)]],
                             const constant uint &n [[buffer(2)]], uint d [[thread_position_in_grid]]) {
    if (d >= n) return;
    float s = float(x[d]) + float(x[n + d]) + float(x[2 * n + d]) + float(x[3 * n + d]);
    y[d] = bfloat16_t(float(bfloat16_t(s)) * 0.25f);
}
