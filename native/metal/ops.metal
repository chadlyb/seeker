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

// ---- act_quant: ops._act_quant, fp8 fake-quant on blocks of 32, power-of-two scales. One thread
// per block. x and y are bf16; y may alias x.

[[kernel]] void act_quant_bf16(const device bfloat16_t *x [[buffer(0)]], device bfloat16_t *y [[buffer(1)]],
                               const constant uint &n_blocks [[buffer(2)]], uint b [[thread_position_in_grid]]) {
    if (b >= n_blocks) return;
    const device bfloat16_t *xb = x + b * 32;
    float v[32];
    float amax = 0.0f;
    for (int i = 0; i < 32; i++) {
        v[i] = float(xb[i]);
        amax = max(amax, abs(v[i]));
    }
    float s = pow2_ceil(max(amax, 1e-4f) / FP8_MAX);
    for (int i = 0; i < 32; i++) y[b * 32 + i] = bfloat16_t(from_e4m3(to_e4m3(clamp(v[i] / s, -FP8_MAX, FP8_MAX))) * s);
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

[[kernel]] void hc_mix(const device bfloat16_t *x [[buffer(0)]], const device float *fn [[buffer(1)]],
                       const device float *scale [[buffer(2)]], const device float *base [[buffer(3)]],
                       device float *out [[buffer(4)]], const constant uint &n [[buffer(5)]],
                       const constant float &norm_eps [[buffer(6)]], const constant float &hc_eps [[buffer(7)]],
                       uint lid [[thread_position_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
    threadgroup float scratch[32];
    threadgroup float mixes[24];
    float ss = 0.0f, dot[24] = {0};
    for (uint i = lid; i < n; i += nt) {
        float v = float(x[i]);
        ss += v * v;
        for (int r = 0; r < 24; r++) dot[r] += v * fn[r * n + i];
    }
    float rs = rsqrt(tg_sum(ss, scratch, lid, nt) / float(n) + norm_eps);
    for (int r = 0; r < 24; r++) {
        float d = tg_sum(dot[r], scratch, lid, nt);
        if (lid == 0) mixes[r] = d * rs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid != 0) return;
    for (int i = 0; i < 4; i++) {
        out[i] = sigmoid(mixes[i] * scale[0] + base[i]) + hc_eps;
        out[4 + i] = 2.0f * sigmoid(mixes[4 + i] * scale[1] + base[4 + i]);
    }
    float c[4][4];
    for (int j = 0; j < 4; j++) {
        float m = -INFINITY;
        for (int k = 0; k < 4; k++) {
            c[j][k] = mixes[8 + 4 * j + k] * scale[2] + base[8 + 4 * j + k];
            m = max(m, c[j][k]);
        }
        float s = 0.0f;
        for (int k = 0; k < 4; k++) {
            c[j][k] = exp(c[j][k] - m);
            s += c[j][k];
        }
        float inv = 1.0f / s;  // MLX's softmax multiplies by 1/sum
        for (int k = 0; k < 4; k++) c[j][k] = c[j][k] * inv + hc_eps;
    }
    for (int it = 0; it < 20; it++) {
        if (it > 0) {  // the first pass normalizes columns only
            for (int j = 0; j < 4; j++) {
                float s = c[j][0] + c[j][1] + c[j][2] + c[j][3] + hc_eps;
                for (int k = 0; k < 4; k++) c[j][k] = c[j][k] / s;
            }
        }
        for (int k = 0; k < 4; k++) {
            float s = c[0][k] + c[1][k] + c[2][k] + c[3][k] + hc_eps;
            for (int j = 0; j < 4; j++) c[j][k] = c[j][k] / s;
        }
    }
    for (int j = 0; j < 4; j++)
        for (int k = 0; k < 4; k++) out[8 + 4 * j + k] = c[j][k];
}

// ---- hc_pre: Block._hc_pre_c. y[d] = bf16(sum_j pre[j] * x[j][d])

[[kernel]] void hc_pre(const device bfloat16_t *x [[buffer(0)]], const device float *pre [[buffer(1)]],
                       device bfloat16_t *y [[buffer(2)]], const constant uint &n [[buffer(3)]],
                       uint d [[thread_position_in_grid]]) {
    if (d >= n) return;
    float acc = pre[0] * float(x[d]);
    for (int j = 1; j < 4; j++) acc += pre[j] * float(x[j * n + d]);
    y[d] = bfloat16_t(acc);
}

// ---- hc_post: Block._hc_post. y[k][d] = bf16(post[k] * h[d] + sum_j comb[j][k] * residual[j][d]),
// the sum over j in order. mix holds pre[4], post[4], comb[16], as hc_mix writes them.

[[kernel]] void hc_post(const device bfloat16_t *h [[buffer(0)]], const device bfloat16_t *residual [[buffer(1)]],
                        const device float *mix [[buffer(2)]], device bfloat16_t *y [[buffer(3)]],
                        const constant uint &n [[buffer(4)]], uint2 p [[thread_position_in_grid]]) {
    uint d = p.x, k = p.y;
    if (d >= n || k >= 4) return;
    const device float *post = mix + 4, *comb = mix + 8;
    float acc = comb[0 * 4 + k] * float(residual[d]);
    for (int j = 1; j < 4; j++) acc = acc + comb[j * 4 + k] * float(residual[j * n + d]);
    y[k * n + d] = bfloat16_t(post[k] * float(h[d]) + acc);
}

// ---- matvec for plain (unquantized) weights: y[r] = sum_k x[k] * w[r][k], f32 accumulation.
// One simdgroup per output row. For the router gate (bf16 weights used as f32, x as f32) and the
// small bf16 projections.

template <typename TX, typename TW, typename TY>
[[kernel]] void matvec(const device TX *x [[buffer(0)]], const device TW *w [[buffer(1)]], device TY *y [[buffer(2)]],
                       const constant uint &K [[buffer(3)]], const constant uint &N [[buffer(4)]],
                       uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    if (row >= N) return;
    const device TW *wr = w + (ulong)row * K;
    float acc = 0.0f;
    for (uint k = lane; k < K; k += 32) acc += float(x[k]) * float(wr[k]);
    acc = simd_sum(acc);
    if (lane == 0) y[row] = TY(acc);
}

template [[host_name("matvec_bf16_bf16_f32")]] [[kernel]] void matvec<bfloat16_t, bfloat16_t, float>(
    const device bfloat16_t *, const device bfloat16_t *, device float *, const constant uint &, const constant uint &, uint, uint);
template [[host_name("matvec_bf16_bf16_bf16")]] [[kernel]] void matvec<bfloat16_t, bfloat16_t, bfloat16_t>(
    const device bfloat16_t *, const device bfloat16_t *, device bfloat16_t *, const constant uint &, const constant uint &, uint, uint);
template [[host_name("matvec_f32_f32_f32")]] [[kernel]] void matvec<float, float, float>(
    const device float *, const device float *, device float *, const constant uint &, const constant uint &, uint, uint);

// ---- router: MoE._route_shared's routing. logits [n_experts] f32 from the gate matvec.
// scores = sqrt(logaddexp(logits, 0)); pick the top k of scores + bias; weights are the picked
// scores, normalized to sum 1 and times route_scale. One threadgroup; ids in descending order of
// score + bias (the reference's argpartition leaves them in no particular order).

[[kernel]] void router_topk(const device float *logits [[buffer(0)]], const device float *bias [[buffer(1)]],
                            device uint *ids [[buffer(2)]], device float *weights [[buffer(3)]],
                            const constant uint &n_experts [[buffer(4)]], const constant uint &k [[buffer(5)]],
                            const constant float &route_scale [[buffer(6)]], uint lid [[thread_position_in_threadgroup]],
                            uint nt [[threads_per_threadgroup]]) {
    threadgroup float score[512], key[512];
    threadgroup uint picked[16];
    for (uint e = lid; e < n_experts; e += nt) {
        float s = sqrt(logaddexp(logits[e], 0.0f));
        score[e] = s;
        key[e] = s + bias[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid != 0) return;
    float sum = 0.0f;
    for (uint j = 0; j < k; j++) {
        uint best = 0;
        float bk = -INFINITY;
        for (uint e = 0; e < n_experts; e++)
            if (key[e] > bk) {
                bk = key[e];
                best = e;
            }
        picked[j] = best;
        key[best] = -INFINITY;
        sum += score[best];
    }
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
// the routed rows are summed first, in row order. shared f32, o [count, n] bf16. (The reference
// sums cache hits and misses as two groups, in cache-slot order, which a port can't reproduce.)

[[kernel]] void moe_sum(const device float *shared [[buffer(0)]], const device bfloat16_t *o [[buffer(1)]],
                        device bfloat16_t *y [[buffer(2)]], const constant uint &n [[buffer(3)]],
                        const constant uint &count [[buffer(4)]], uint d [[thread_position_in_grid]]) {
    if (d >= n) return;
    float acc = float(o[d]);
    for (uint i = 1; i < count; i++) acc += float(o[i * n + d]);
    y[d] = bfloat16_t(shared[d] + acc);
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
// bf16(relu(bf16(q_h . k_t)) * w_h))), or -inf for t >= visible. One thread per key.

[[kernel]] void index_score(const device bfloat16_t *q [[buffer(0)]], const device bfloat16_t *keys [[buffer(1)]],
                            const device bfloat16_t *w [[buffer(2)]], device float *score [[buffer(3)]],
                            const constant uint &heads [[buffer(4)]], const constant uint &hd [[buffer(5)]],
                            const constant uint &T [[buffer(6)]], const constant uint &visible [[buffer(7)]],
                            uint t [[thread_position_in_grid]]) {
    if (t >= T) return;
    if (t >= visible) {
        score[t] = -INFINITY;
        return;
    }
    float acc = 0.0f;
    for (uint h = 0; h < heads; h++) {
        float d = 0.0f;
        for (uint i = 0; i < hd; i++) d += float(q[h * hd + i]) * float(keys[t * hd + i]);
        float s = float(bfloat16_t(d));
        acc += float(bfloat16_t(max(s, 0.0f) * float(w[h])));
    }
    score[t] = float(bfloat16_t(acc));
}

// ---- which compressed positions a query attends to, when every visible one fits (T <= topk):
// Attention._index_block's k == T path, with select_candidate_blocks when every block fits.
//   mode 0: plain; 1: this layer is the candidate source (writes cand); 2: apply cand.
// idx [topk]: ascending kept positions, then -1. One threadgroup, run by thread 0.

[[kernel]] void index_select_all(device float *score [[buffer(0)]], device int *idx [[buffer(1)]],
                                 device uchar *cand [[buffer(2)]], const constant uint &T [[buffer(3)]],
                                 const constant uint &visible [[buffer(4)]], const constant uint &topk [[buffer(5)]],
                                 const constant uint &mode [[buffer(6)]], const constant uint &block [[buffer(7)]],
                                 uint lid [[thread_position_in_threadgroup]]) {
    if (lid != 0) return;
    if (mode == 1) {
        // every block is a candidate when all fit, but a block whose scores are all -inf is
        // dropped, except the query's own last block
        uint nb = (T + block - 1) / block, last = (visible - 1) / block;
        for (uint b = 0; b < nb; b++) {
            bool keep = b == last;
            for (uint t = b * block; t < min(T, (b + 1) * block) && !keep; t++) keep = score[t] > -INFINITY;
            for (uint t = b * block; t < min(T, (b + 1) * block); t++) cand[t] = keep;
        }
    } else if (mode == 2) {
        for (uint t = 0; t < T; t++)
            if (!cand[t]) score[t] = -INFINITY;
    }
    for (uint t = 0; t < T; t++) idx[t] = (t < visible && score[t] > -INFINITY) ? int(t) : -1;
    for (uint t = T; t < topk; t++) idx[t] = -1;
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
// o = sum bf16(p) * k / denom. One threadgroup per head; o [heads, D] bf16.

[[kernel]] void attn_core(const device bfloat16_t *q [[buffer(0)]], const device bfloat16_t *wsrc [[buffer(1)]],
                          const device int *wkeys [[buffer(2)]], const device bfloat16_t *comp [[buffer(3)]],
                          const device int *ckeys [[buffer(4)]], const device float *sink [[buffer(5)]],
                          device bfloat16_t *o [[buffer(6)]], const constant uint &D [[buffer(7)]],
                          const constant uint &nw [[buffer(8)]], const constant uint &nc [[buffer(9)]],
                          const constant float &scale [[buffer(10)]], uint h [[threadgroup_position_in_grid]],
                          uint lid [[thread_position_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
    threadgroup float p[1024];
    threadgroup float red[32];
    const uint n = nw + nc;
    const device bfloat16_t *qh = q + h * D;
    // scores: one key per thread
    float local_max = -INFINITY;
    for (uint j = lid; j < n; j += nt) {
        int k = j < nw ? wkeys[j] : ckeys[j - nw];
        float s = -INFINITY;
        if (k >= 0) {
            const device bfloat16_t *kr = j < nw ? wsrc + (ulong)k * D : comp + (ulong)k * D;
            float acc = 0.0f;
            for (uint d = 0; d < D; d++) acc += float(qh[d]) * float(kr[d]);
            s = acc * scale;
        }
        p[j] = s;
        local_max = max(local_max, s);
    }
    local_max = simd_max(local_max);
    if (lid % 32 == 0) red[lid / 32] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m = -INFINITY;
    for (uint i = 0; i < (nt + 31) / 32; i++) m = max(m, red[i]);
    m = max(m, -1e30f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float local_sum = 0.0f;
    for (uint j = lid; j < n; j += nt) {
        float e = exp(p[j] - m);
        local_sum += e;
        p[j] = float(bfloat16_t(e));  // probabilities go through bf16 before the PV product
    }
    local_sum = simd_sum(local_sum);
    if (lid % 32 == 0) red[lid / 32] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float denom = 0.0f;
    for (uint i = 0; i < (nt + 31) / 32; i++) denom += red[i];
    denom += exp(sink[h] - m);
    // output: one dim per thread
    for (uint d = lid; d < D; d += nt) {
        float acc = 0.0f;
        for (uint j = 0; j < n; j++) {
            if (p[j] == 0.0f) continue;
            int k = j < nw ? wkeys[j] : ckeys[j - nw];
            const device bfloat16_t *kr = j < nw ? wsrc + (ulong)k * D : comp + (ulong)k * D;
            acc += p[j] * float(kr[d]);
        }
        o[h * D + d] = bfloat16_t(acc / denom);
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

// ---- conversions

[[kernel]] void bf16_to_f32(const device bfloat16_t *x [[buffer(0)]], device float *y [[buffer(1)]],
                            const constant uint &n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) y[i] = float(x[i]);
}
