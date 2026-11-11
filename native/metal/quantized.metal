// Quantized matrix-vector kernels for the build's formats: mxfp8 dense weights, mxfp4 routed
// experts, the 8-bit affine head, and the 2- and 3-bit affine routed experts of the DSpark draft
// layers. y = x · Wᵀ, one input row per grid column.
//
// The arithmetic is MLX v0.32.2's (commit 1f8e74e), copied so that results match the reference
// runtime bit for bit: fp4.h, fp8.h, fp_quantized.h (fp_qmv_fast_impl, fp_qmv_impl and their
// helpers) and quantized.h (qmv_fast_impl, qmv_impl and their helpers, for 2, 3 and 8 bits).
// MLX is Copyright © 2023-2026 Apple Inc.,
// MIT license. Only the entry points are ours: plain weights for dense layers, and a gather form
// that reads experts from cache slots.
//
// Every kernel runs threadgroups of (32, 2, 1): two simdgroups, four output rows each.

#include <metal_simdgroup>
#include <metal_stdlib>

using namespace metal;

typedef bfloat bfloat16_t;

constant constexpr int SIMD_SIZE = 32;

// ---- element types (fp4.h, fp8.h), decoding only

struct fp4_e2m1 {
    operator half() thread {
        half converted = as_type<half>(ushort((bits & 7) << 9));
        converted *= 16384.0;
        return bits & 8 ? -converted : converted;
    }
    operator float() thread { return static_cast<float>(this->operator half()); }
    uint8_t bits;
};

struct fp8_e4m3 {
    operator half() thread {
        uint16_t v = (bits & 127) << 7;
        half converted = as_type<half>(v);
        converted *= 256.0;
        auto sign = bits & 128;
        return (sign ? -converted : converted);
    }
    operator float() thread { return static_cast<float>(this->operator half()); }
    uint8_t bits;
};

struct fp8_e8m0 {
    operator float() thread {
        uint32_t out = (bits == 0 ? 0x400000 : (static_cast<uint16_t>(bits) << 23));
        return as_type<float>(out);
    }
    uint8_t bits;
};

// ---- fp helpers (fp_quantized.h)

template <int wsize = 8, int bits = 4>
inline constexpr short get_pack_factor() { return wsize / bits; }

template <int wsize = 8>
inline constexpr short get_bytes_per_pack() { return wsize / 8; }

template <typename T, int group_size>
static inline T dequantize_scale(uint8_t s) {
    static_assert(group_size == 32, "mx formats use e8m0 scales on groups of 32");
    return T(*(thread fp8_e8m0 *)(&s));
}

template <int bits, typename U = float>
struct Dequantize {
    U operator()(uint8_t x) thread {
        if constexpr (bits == 8) {
            return U(*(thread fp8_e4m3 *)(&x));
        } else {
            return U(*(thread fp4_e2m1 *)(&x));
        }
    }
};

template <typename T, typename U, int values_per_thread>
inline void load_vector(const device T *x, thread U *x_thread) {
#pragma unroll
    for (int i = 0; i < values_per_thread; i++) x_thread[i] = x[i];
}

template <typename T, typename U, int values_per_thread>
inline void load_vector_safe(const device T *x, thread U *x_thread, int N) {
    for (int i = 0; i < N; i++) x_thread[i] = x[i];
    for (int i = N; i < values_per_thread; i++) x_thread[i] = 0;
}

template <typename U, int values_per_thread, int bits>
inline U qdot(const device uint8_t *w, const thread U *x_thread, U scale) {
    U accum = 0;
    if constexpr (bits == 4) {
        const device uint16_t *ws = (const device uint16_t *)w;
        for (int i = 0; i < (values_per_thread / 4); i++) {
            accum += (x_thread[4 * i] * Dequantize<4>{}(ws[i]) + x_thread[4 * i + 1] * Dequantize<4>{}(ws[i] >> 4) +
                      x_thread[4 * i + 2] * Dequantize<4>{}(ws[i] >> 8) + x_thread[4 * i + 3] * Dequantize<4>{}(ws[i] >> 12));
        }
    } else {
        for (int i = 0; i < values_per_thread; i++) accum += x_thread[i] * Dequantize<8>{}(w[i]);
    }
    return scale * accum;
}

template <typename U, int values_per_thread, int bits>
inline U qdot_safe(const device uint8_t *w, const thread U *x_thread, U scale, int N) {
    U accum = 0;
    if constexpr (bits == 4) {
        const device uint16_t *ws = (const device uint16_t *)w;
        for (int i = 0; i < (N / 4); i++) {
            accum += (x_thread[4 * i] * Dequantize<4>{}(ws[i]) + x_thread[4 * i + 1] * Dequantize<4>{}(ws[i] >> 4) +
                      x_thread[4 * i + 2] * Dequantize<4>{}(ws[i] >> 8) + x_thread[4 * i + 3] * Dequantize<4>{}(ws[i] >> 12));
        }
    } else {
        for (int i = 0; i < N; i++) accum += x_thread[i] * Dequantize<8>{}(w[i]);
    }
    return scale * accum;
}

// fp_qmv_fast_impl: N % 8 == 0 and K a multiple of 512 (fp4) or 256 (fp8)
template <typename T, int group_size, int bits, int results_per_simdgroup = 4>
METAL_FUNC void fp_qmv_fast_impl(const device uint32_t *w, const device uint8_t *scales, const device T *x, device T *y,
                                 const constant int &in_vec_size, const constant int &out_vec_size, uint3 tid,
                                 uint simd_gid, uint simd_lid) {
    constexpr int packs_per_thread = 2;
    constexpr int num_simdgroups = 2;
    constexpr int pack_factor = get_pack_factor<32, bits>();
    constexpr int bytes_per_pack = get_bytes_per_pack<32>();
    constexpr int values_per_thread = pack_factor * packs_per_thread;
    constexpr int block_size = values_per_thread * SIMD_SIZE;
    constexpr int scale_step_per_thread = group_size / values_per_thread;

    const device uint8_t *ws = (const device uint8_t *)w;

    typedef float U;
    thread U x_thread[values_per_thread];
    thread U result[results_per_simdgroup] = {0};

    const int in_vec_size_w = in_vec_size * bytes_per_pack / pack_factor;
    const int in_vec_size_g = in_vec_size / group_size;
    const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) + simd_gid * results_per_simdgroup;

    ws += out_row * in_vec_size_w + simd_lid * packs_per_thread * bytes_per_pack;
    scales += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
    x += tid.x * in_vec_size + simd_lid * values_per_thread;
    y += tid.x * out_vec_size + out_row;

    for (int k = 0; k < in_vec_size; k += block_size) {
        load_vector<T, U, values_per_thread>(x, x_thread);
        for (int row = 0; row < results_per_simdgroup; row++) {
            auto wl = (const device uint8_t *)(ws + row * in_vec_size_w);
            const device auto *sl = scales + row * in_vec_size_g;
            U s = dequantize_scale<U, group_size>(sl[0]);
            result[row] += qdot<U, values_per_thread, bits>(wl, x_thread, s);
        }
        ws += block_size * bytes_per_pack / pack_factor;
        scales += block_size / group_size;
        x += block_size;
    }

    for (int row = 0; row < results_per_simdgroup; row++) {
        result[row] = simd_sum(result[row]);
        if (simd_lid == 0) y[row] = static_cast<T>(result[row]);
    }
}

// Ours: fp_qmv_fast_impl for M input rows at once (M fixed at compile time, so the per-row arrays
// stay in registers). Each weight slice's qdot runs once per row, the same call in the same order,
// so row m's output is bit-identical to fp_qmv_fast_impl on row m alone; the weights come from
// memory once. x [M, K], y [M, N].
template <typename T, int group_size, int bits, int M, int results_per_simdgroup = 4>
METAL_FUNC void fp_qmv_fast_rows_impl(const device uint32_t *w, const device uint8_t *scales, const device T *x, device T *y,
                                      const int in_vec_size, const int out_vec_size, uint3 tid, uint simd_gid, uint simd_lid) {
    constexpr int packs_per_thread = 2;
    constexpr int num_simdgroups = 2;
    constexpr int pack_factor = get_pack_factor<32, bits>();
    constexpr int bytes_per_pack = get_bytes_per_pack<32>();
    constexpr int values_per_thread = pack_factor * packs_per_thread;
    constexpr int block_size = values_per_thread * SIMD_SIZE;
    constexpr int scale_step_per_thread = group_size / values_per_thread;

    const device uint8_t *ws = (const device uint8_t *)w;

    typedef float U;
    thread U x_thread[M][values_per_thread];
    thread U result[M][results_per_simdgroup];
#pragma unroll
    for (int m = 0; m < M; m++)
#pragma unroll
        for (int r = 0; r < results_per_simdgroup; r++) result[m][r] = 0;

    const int in_vec_size_w = in_vec_size * bytes_per_pack / pack_factor;
    const int in_vec_size_g = in_vec_size / group_size;
    const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) + simd_gid * results_per_simdgroup;

    ws += out_row * in_vec_size_w + simd_lid * packs_per_thread * bytes_per_pack;
    scales += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
    x += simd_lid * values_per_thread;
    y += out_row;

    for (int k = 0; k < in_vec_size; k += block_size) {
#pragma unroll
        for (int m = 0; m < M; m++) load_vector<T, U, values_per_thread>(x + m * in_vec_size, x_thread[m]);
        for (int row = 0; row < results_per_simdgroup; row++) {
            auto wl = (const device uint8_t *)(ws + row * in_vec_size_w);
            const device auto *sl = scales + row * in_vec_size_g;
            U s = dequantize_scale<U, group_size>(sl[0]);
#pragma unroll
            for (int m = 0; m < M; m++) result[m][row] += qdot<U, values_per_thread, bits>(wl, x_thread[m], s);
        }
        ws += block_size * bytes_per_pack / pack_factor;
        scales += block_size / group_size;
        x += block_size;
    }

#pragma unroll
    for (int m = 0; m < M; m++)
        for (int row = 0; row < results_per_simdgroup; row++) {
            U r = simd_sum(result[m][row]);
            if (simd_lid == 0) y[m * out_vec_size + row] = static_cast<T>(r);
        }
}

// fp_qmv_impl: any N and K
template <typename T, int group_size, int bits>
METAL_FUNC void fp_qmv_impl(const device uint32_t *w, const device uint8_t *scales, const device T *x, device T *y,
                            const constant int &in_vec_size, const constant int &out_vec_size, uint3 tid,
                            uint simd_gid, uint simd_lid) {
    constexpr int num_simdgroups = 2;
    constexpr int results_per_simdgroup = 4;
    constexpr int packs_per_thread = 1;
    constexpr int pack_factor = get_pack_factor<32, bits>();
    constexpr int bytes_per_pack = get_bytes_per_pack<32>();
    constexpr int values_per_thread = pack_factor * packs_per_thread;
    constexpr int block_size = values_per_thread * SIMD_SIZE;
    constexpr int scale_step_per_thread = group_size / values_per_thread;

    const device uint8_t *ws = (const device uint8_t *)w;

    typedef float U;
    thread U x_thread[values_per_thread];
    thread U result[results_per_simdgroup] = {0};

    const int in_vec_size_w = in_vec_size * bytes_per_pack / pack_factor;
    const int in_vec_size_g = in_vec_size / group_size;
    const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) + simd_gid * results_per_simdgroup;
    const int used_out_row = min(out_vec_size - results_per_simdgroup, out_row);

    if (out_row >= out_vec_size) return;

    // not even one tile of rows: guard every read
    if (out_vec_size < (num_simdgroups * results_per_simdgroup)) {
        ws += out_row * in_vec_size_w + simd_lid * packs_per_thread * bytes_per_pack;
        scales += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
        x += tid.x * in_vec_size + simd_lid * values_per_thread;
        y += tid.x * out_vec_size + out_row;

        int k = 0;
        for (; k < in_vec_size - block_size; k += block_size) {
            load_vector<T, U, values_per_thread>(x, x_thread);
            for (int row = 0; row < results_per_simdgroup && out_row + row < out_vec_size; row++) {
                auto wl = (const device uint8_t *)(ws + row * in_vec_size_w);
                const device auto *sl = scales + row * in_vec_size_g;
                U s = dequantize_scale<U, group_size>(sl[0]);
                result[row] += qdot<U, values_per_thread, bits>(wl, x_thread, s);
            }
            ws += block_size * bytes_per_pack / pack_factor;
            scales += block_size / group_size;
            x += block_size;
        }
        const int remaining = clamp(static_cast<int>(in_vec_size - k - simd_lid * values_per_thread), 0, values_per_thread);
        if (remaining > 0) {
            load_vector_safe<T, U, values_per_thread>(x, x_thread, remaining);
            for (int row = 0; row < results_per_simdgroup && out_row + row < out_vec_size; row++) {
                auto wl = (const device uint8_t *)(ws + row * in_vec_size_w);
                const device auto *sl = scales + row * in_vec_size_g;
                U s = dequantize_scale<U, group_size>(sl[0]);
                result[row] += qdot<U, values_per_thread, bits>(wl, x_thread, s);
            }
        }
        for (int row = 0; row < results_per_simdgroup && out_row + row < out_vec_size; row++) {
            result[row] = simd_sum(result[row]);
            if (simd_lid == 0) y[row] = static_cast<T>(result[row]);
        }
    }

    // otherwise the last tile moves back and redoes some rows
    else {
        ws += used_out_row * in_vec_size_w + simd_lid * packs_per_thread * bytes_per_pack;
        scales += used_out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
        x += tid.x * in_vec_size + simd_lid * values_per_thread;
        y += tid.x * out_vec_size + used_out_row;

        int k = 0;
        for (; k < in_vec_size - block_size; k += block_size) {
            load_vector<T, U, values_per_thread>(x, x_thread);
            for (int row = 0; row < results_per_simdgroup; row++) {
                auto wl = (const device uint8_t *)(ws + row * in_vec_size_w);
                const device auto *sl = scales + row * in_vec_size_g;
                U s = dequantize_scale<U, group_size>(sl[0]);
                result[row] += qdot<U, values_per_thread, bits>(wl, x_thread, s);
            }
            ws += block_size * bytes_per_pack / pack_factor;
            scales += block_size / group_size;
            x += block_size;
        }
        const int remaining = clamp(static_cast<int>(in_vec_size - k - simd_lid * values_per_thread), 0, values_per_thread);
        if (remaining > 0) {
            load_vector_safe<T, U, values_per_thread>(x, x_thread, remaining);
            for (int row = 0; row < results_per_simdgroup; row++) {
                auto wl = (const device uint8_t *)(ws + row * in_vec_size_w);
                const device auto *sl = scales + row * in_vec_size_g;
                U s = dequantize_scale<U, group_size>(sl[0]);
                result[row] += qdot_safe<U, values_per_thread, bits>(wl, x_thread, s, remaining);
            }
        }
        for (int row = 0; row < results_per_simdgroup; row++) {
            result[row] = simd_sum(result[row]);
            if (simd_lid == 0) y[row] = static_cast<T>(result[row]);
        }
    }
}

// ---- affine (quantized.h: get_pack_factor, get_bytes_per_pack, load_vector, load_vector_safe,
// qdot, qdot_safe, qmv_fast_impl and qmv_impl), for the bit widths the build uses: 2, 3 and 8.
// Renamed with an affine_ prefix where the fp helpers above already use the name.

template <int bits, int wsize = 8>
inline constexpr short affine_pack_factor() {
    return (bits == 3 || bits == 5) ? 8 : (bits == 6 ? 4 : wsize / bits);
}

template <int bits, int wsize = 8>
inline constexpr short affine_bytes_per_pack() {
    constexpr int power_of_2_bits = (bits & (bits - 1)) == 0;
    return power_of_2_bits ? (wsize / 8) : (bits == 5 ? 5 : 3);
}

template <typename T, typename U, int values_per_thread, int bits>
inline U affine_load_vector(const device T *x, thread U *x_thread) {
    static_assert(bits == 2 || bits == 3 || bits == 8, "affine: bits 2, 3 or 8 only");
    U sum = 0;
    if (bits == 2) {
        for (int i = 0; i < values_per_thread; i += 4) {
            sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
            x_thread[i] = x[i];
            x_thread[i + 1] = x[i + 1] / 4.0f;
            x_thread[i + 2] = x[i + 2] / 16.0f;
            x_thread[i + 3] = x[i + 3] / 64.0f;
        }
    } else if (bits == 3) {
        for (int i = 0; i < values_per_thread; i += 8) {
            sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3] + x[i + 4] + x[i + 5] + x[i + 6] + x[i + 7];
            x_thread[i] = x[i];
            x_thread[i + 1] = x[i + 1] / 8.0f;
            x_thread[i + 2] = x[i + 2] / 64.0f;
            x_thread[i + 3] = x[i + 3] / 2.0f;
            x_thread[i + 4] = x[i + 4] / 16.0f;
            x_thread[i + 5] = x[i + 5] / 128.0f;
            x_thread[i + 6] = x[i + 6] / 4.0f;
            x_thread[i + 7] = x[i + 7] / 32.0f;
        }
    } else if (bits == 8) {
        for (int i = 0; i < values_per_thread; i++) {
            sum += x[i];
            x_thread[i] = x[i];
        }
    }
    return sum;
}

template <typename T, typename U, int values_per_thread, int bits>
inline U affine_load_vector_safe(const device T *x, thread U *x_thread, int N) {
    static_assert(bits == 2 || bits == 3 || bits == 8, "affine: bits 2, 3 or 8 only");
    U sum = 0;
    if (bits == 2) {
        for (int i = 0; i < N; i += 4) {
            sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
            x_thread[i] = x[i];
            x_thread[i + 1] = x[i + 1] / 4.0f;
            x_thread[i + 2] = x[i + 2] / 16.0f;
            x_thread[i + 3] = x[i + 3] / 64.0f;
        }
    } else if (bits == 3) {
        for (int i = 0; i < N; i += 8) {
            sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3] + x[i + 4] + x[i + 5] + x[i + 6] + x[i + 7];
            x_thread[i] = x[i];
            x_thread[i + 1] = x[i + 1] / 8.0f;
            x_thread[i + 2] = x[i + 2] / 64.0f;
            x_thread[i + 3] = x[i + 3] / 2.0f;
            x_thread[i + 4] = x[i + 4] / 16.0f;
            x_thread[i + 5] = x[i + 5] / 128.0f;
            x_thread[i + 6] = x[i + 6] / 4.0f;
            x_thread[i + 7] = x[i + 7] / 32.0f;
        }
    } else if (bits == 8) {
        for (int i = 0; i < N; i++) {
            sum += x[i];
            x_thread[i] = x[i];
        }
    }
    for (int i = N; i < values_per_thread; i++) x_thread[i] = 0;
    return sum;
}

// The codes stay shifted in place: load_vector divided x by the matching power of two.
template <typename U, int values_per_thread, int bits>
inline U affine_qdot(const device uint8_t *w, const thread U *x_thread, U scale, U bias, U sum) {
    static_assert(bits == 2 || bits == 3 || bits == 8, "affine: bits 2, 3 or 8 only");
    U accum = 0;
    if (bits == 2) {
        for (int i = 0; i < (values_per_thread / 4); i++) {
            accum += (x_thread[4 * i] * (w[i] & 0x03) + x_thread[4 * i + 1] * (w[i] & 0x0c) +
                      x_thread[4 * i + 2] * (w[i] & 0x30) + x_thread[4 * i + 3] * (w[i] & 0xc0));
        }
    } else if (bits == 3) {
        // MLX advances x_thread and w by 8 * i and 3 * i cumulatively; with at most two packs per
        // thread that is the same as by pack, so it is kept as written.
        for (int i = 0; i < (values_per_thread / 8); i++) {
            x_thread += 8 * i;
            w += 3 * i;

            accum += (w[0] & 0x07) * x_thread[0];
            accum += (w[0] & 0x38) * x_thread[1];
            accum += (w[0] & 0xc0) * x_thread[2];
            accum += (w[1] & 0x01) * (x_thread[2] * 256.0f);

            accum += (w[1] & 0x0e) * x_thread[3];
            accum += (w[1] & 0x70) * x_thread[4];
            accum += (w[1] & 0x80) * x_thread[5];
            accum += (w[2] & 0x03) * (x_thread[5] * 256.0f);

            accum += (w[2] & 0x1c) * x_thread[6];
            accum += (w[2] & 0xe0) * x_thread[7];
        }
    } else if (bits == 8) {
        for (int i = 0; i < values_per_thread; i++) accum += x_thread[i] * w[i];
    }
    return scale * accum + sum * bias;
}

template <typename U, int values_per_thread, int bits>
inline U affine_qdot_safe(const device uint8_t *w, const thread U *x_thread, U scale, U bias, U sum, int N) {
    static_assert(bits == 2 || bits == 3 || bits == 8, "affine: bits 2, 3 or 8 only");
    U accum = 0;
    if (bits == 2) {
        for (int i = 0; i < (N / 4); i++) {
            accum += (x_thread[4 * i] * (w[i] & 0x03) + x_thread[4 * i + 1] * (w[i] & 0x0c) +
                      x_thread[4 * i + 2] * (w[i] & 0x30) + x_thread[4 * i + 3] * (w[i] & 0xc0));
        }
    } else if (bits == 3) {
        for (int i = 0; i < (N / 8); i++) {
            x_thread += 8 * i;
            w += 3 * i;

            accum += (w[0] & 0x07) * x_thread[0];
            accum += (w[0] & 0x38) * x_thread[1];
            accum += (w[0] & 0xc0) * x_thread[2];
            accum += (w[1] & 0x01) * (x_thread[2] * 256.0f);

            accum += (w[1] & 0x0e) * x_thread[3];
            accum += (w[1] & 0x70) * x_thread[4];
            accum += (w[1] & 0x80) * x_thread[5];
            accum += (w[2] & 0x03) * (x_thread[5] * 256.0f);

            accum += (w[2] & 0x1c) * x_thread[6];
            accum += (w[2] & 0xe0) * x_thread[7];
        }
    } else if (bits == 8) {
        for (int i = 0; i < N; i++) accum += x_thread[i] * w[i];
    }
    return scale * accum + sum * bias;
}

// qmv_fast_impl: N % 8 == 0 and K % 512 == 0 (2 and 3 bits) or K % 256 == 0 (8 bits)
template <typename T, int group_size, int bits>
METAL_FUNC void affine_qmv_fast_impl(const device uint32_t *w, const device T *scales, const device T *biases,
                                     const device T *x, device T *y, const constant int &in_vec_size,
                                     const constant int &out_vec_size, uint3 tid, uint simd_gid, uint simd_lid) {
    constexpr int packs_per_thread = bits == 2 ? 1 : 2;
    constexpr int num_simdgroups = 2;
    constexpr int results_per_simdgroup = 4;
    constexpr int pack_factor = affine_pack_factor<bits, 32>();
    constexpr int bytes_per_pack = affine_bytes_per_pack<bits, 32>();
    constexpr int values_per_thread = pack_factor * packs_per_thread;
    constexpr int block_size = values_per_thread * SIMD_SIZE;
    constexpr int scale_step_per_thread = group_size / values_per_thread;

    const device uint8_t *ws = (const device uint8_t *)w;

    typedef float U;
    thread U x_thread[values_per_thread];
    thread U result[results_per_simdgroup] = {0};

    const int in_vec_size_w = in_vec_size * bytes_per_pack / pack_factor;
    const int in_vec_size_g = in_vec_size / group_size;
    const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) + simd_gid * results_per_simdgroup;

    ws += out_row * in_vec_size_w + simd_lid * packs_per_thread * bytes_per_pack;
    scales += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
    biases += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
    x += tid.x * in_vec_size + simd_lid * values_per_thread;
    y += tid.x * out_vec_size + out_row;

    for (int k = 0; k < in_vec_size; k += block_size) {
        U sum = affine_load_vector<T, U, values_per_thread, bits>(x, x_thread);
        for (int row = 0; row < results_per_simdgroup; row++) {
            auto wl = (const device uint8_t *)(ws + row * in_vec_size_w);
            const device T *sl = scales + row * in_vec_size_g;
            const device T *bl = biases + row * in_vec_size_g;
            U s = sl[0];
            U b = bl[0];
            result[row] += affine_qdot<U, values_per_thread, bits>(wl, x_thread, s, b, sum);
        }
        ws += block_size * bytes_per_pack / pack_factor;
        scales += block_size / group_size;
        biases += block_size / group_size;
        x += block_size;
    }

    for (int row = 0; row < results_per_simdgroup; row++) {
        result[row] = simd_sum(result[row]);
        if (simd_lid == 0) y[row] = static_cast<T>(result[row]);
    }
}

// qmv_impl: any N and K (K a multiple of the group)
template <typename T, int group_size, int bits>
METAL_FUNC void affine_qmv_impl(const device uint32_t *w, const device T *scales, const device T *biases,
                                const device T *x, device T *y, const constant int &in_vec_size,
                                const constant int &out_vec_size, uint3 tid, uint simd_gid, uint simd_lid) {
    constexpr int num_simdgroups = 2;
    constexpr int results_per_simdgroup = 4;
    constexpr int packs_per_thread = 1;
    constexpr int pack_factor = affine_pack_factor<bits, 32>();
    constexpr int bytes_per_pack = affine_bytes_per_pack<bits, 32>();
    constexpr int values_per_thread = pack_factor * packs_per_thread;
    constexpr int block_size = values_per_thread * SIMD_SIZE;
    constexpr int scale_step_per_thread = group_size / values_per_thread;

    const device uint8_t *ws = (const device uint8_t *)w;

    typedef float U;
    thread U x_thread[values_per_thread];
    thread U result[results_per_simdgroup] = {0};

    const int in_vec_size_w = in_vec_size * bytes_per_pack / pack_factor;
    const int in_vec_size_g = in_vec_size / group_size;
    const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) + simd_gid * results_per_simdgroup;
    const int used_out_row = min(out_vec_size - results_per_simdgroup, out_row);

    if (out_row >= out_vec_size) return;

    // not even one tile of rows: guard every read
    if (out_vec_size < (num_simdgroups * results_per_simdgroup)) {
        ws += out_row * in_vec_size_w + simd_lid * packs_per_thread * bytes_per_pack;
        scales += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
        biases += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
        x += tid.x * in_vec_size + simd_lid * values_per_thread;
        y += tid.x * out_vec_size + out_row;

        int k = 0;
        for (; k < in_vec_size - block_size; k += block_size) {
            U sum = affine_load_vector<T, U, values_per_thread, bits>(x, x_thread);
            for (int row = 0; row < results_per_simdgroup && out_row + row < out_vec_size; row++) {
                auto wl = (const device uint8_t *)(ws + row * in_vec_size_w);
                const device T *sl = scales + row * in_vec_size_g;
                const device T *bl = biases + row * in_vec_size_g;
                U s = sl[0];
                U b = bl[0];
                result[row] += affine_qdot<U, values_per_thread, bits>(wl, x_thread, s, b, sum);
            }
            ws += block_size * bytes_per_pack / pack_factor;
            scales += block_size / group_size;
            biases += block_size / group_size;
            x += block_size;
        }
        const int remaining = clamp(static_cast<int>(in_vec_size - k - simd_lid * values_per_thread), 0, values_per_thread);
        if (remaining > 0) {
            U sum = affine_load_vector_safe<T, U, values_per_thread, bits>(x, x_thread, remaining);
            for (int row = 0; row < results_per_simdgroup && out_row + row < out_vec_size; row++) {
                auto wl = (const device uint8_t *)(ws + row * in_vec_size_w);
                const device T *sl = scales + row * in_vec_size_g;
                const device T *bl = biases + row * in_vec_size_g;
                U s = sl[0];
                U b = bl[0];
                result[row] += affine_qdot_safe<U, values_per_thread, bits>(wl, x_thread, s, b, sum, remaining);
            }
        }
        for (int row = 0; row < results_per_simdgroup && out_row + row < out_vec_size; row++) {
            result[row] = simd_sum(result[row]);
            if (simd_lid == 0) y[row] = static_cast<T>(result[row]);
        }
    }

    // otherwise the last tile moves back and redoes some rows
    else {
        ws += used_out_row * in_vec_size_w + simd_lid * packs_per_thread * bytes_per_pack;
        scales += used_out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
        biases += used_out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
        x += tid.x * in_vec_size + simd_lid * values_per_thread;
        y += tid.x * out_vec_size + used_out_row;

        int k = 0;
        for (; k < in_vec_size - block_size; k += block_size) {
            U sum = affine_load_vector<T, U, values_per_thread, bits>(x, x_thread);
            for (int row = 0; row < results_per_simdgroup; row++) {
                auto wl = (const device uint8_t *)(ws + row * in_vec_size_w);
                const device T *sl = scales + row * in_vec_size_g;
                const device T *bl = biases + row * in_vec_size_g;
                U s = sl[0];
                U b = bl[0];
                result[row] += affine_qdot<U, values_per_thread, bits>(wl, x_thread, s, b, sum);
            }
            ws += block_size * bytes_per_pack / pack_factor;
            scales += block_size / group_size;
            biases += block_size / group_size;
            x += block_size;
        }
        const int remaining = clamp(static_cast<int>(in_vec_size - k - simd_lid * values_per_thread), 0, values_per_thread);
        if (remaining > 0) {
            U sum = affine_load_vector_safe<T, U, values_per_thread, bits>(x, x_thread, remaining);
            for (int row = 0; row < results_per_simdgroup; row++) {
                auto wl = (const device uint8_t *)(ws + row * in_vec_size_w);
                const device T *sl = scales + row * in_vec_size_g;
                const device T *bl = biases + row * in_vec_size_g;
                U s = sl[0];
                U b = bl[0];
                result[row] += affine_qdot_safe<U, values_per_thread, bits>(wl, x_thread, s, b, sum, remaining);
            }
        }
        for (int row = 0; row < results_per_simdgroup; row++) {
            result[row] = simd_sum(result[row]);
            if (simd_lid == 0) y[row] = static_cast<T>(result[row]);
        }
    }
}

// ---- entry points (ours)

// Dense: w [N, K] quantized, x [M, K], y [M, N]. Grid (M, N/8, 1).
template <typename T, int bits, bool fast>
[[kernel]] void qmv_fp(const device uint32_t *w [[buffer(0)]], const device uint8_t *scales [[buffer(1)]],
                       const device T *x [[buffer(2)]], device T *y [[buffer(3)]],
                       const constant int &K [[buffer(4)]], const constant int &N [[buffer(5)]],
                       uint3 tid [[threadgroup_position_in_grid]], uint simd_gid [[simdgroup_index_in_threadgroup]],
                       uint simd_lid [[thread_index_in_simdgroup]]) {
    if (fast) fp_qmv_fast_impl<T, 32, bits>(w, scales, x, y, K, N, tid, simd_gid, simd_lid);
    else fp_qmv_impl<T, 32, bits>(w, scales, x, y, K, N, tid, simd_gid, simd_lid);
}

// Dense, for a batch of M rows: x [M, K], y [M, N], each row bit-identical to qmv_fp's fast path,
// with the weights read once. Grid (1, N/8, 1).
template <typename T, int bits, int M>
[[kernel]] void qmv_rows_fast(const device uint32_t *w [[buffer(0)]], const device uint8_t *scales [[buffer(1)]],
                              const device T *x [[buffer(2)]], device T *y [[buffer(3)]], const constant int &K [[buffer(4)]],
                              const constant int &N [[buffer(5)]], uint3 tid [[threadgroup_position_in_grid]],
                              uint simd_gid [[simdgroup_index_in_threadgroup]], uint simd_lid [[thread_index_in_simdgroup]]) {
    fp_qmv_fast_rows_impl<T, 32, bits, M>(w, scales, x, y, K, N, tid, simd_gid, simd_lid);
}

#define QMV_ROWS(m)                                                                                                         \
    template [[host_name("qmv_rows" #m "_fast_mxfp8_bf16")]] [[kernel]] void qmv_rows_fast<bfloat16_t, 8, m>(               \
        const device uint32_t *, const device uint8_t *, const device bfloat16_t *, device bfloat16_t *, const constant int &, \
        const constant int &, uint3, uint, uint);
QMV_ROWS(2)
QMV_ROWS(3)
QMV_ROWS(4)
QMV_ROWS(5)
QMV_ROWS(6)
QMV_ROWS(7)
QMV_ROWS(8)

// Two dense projections of one input row in one dispatch, so that small ones fill the GPU
// together: z = 0 is (w0, s0) into y0 with N0 rows, z = 1 is (w1, s1) into y1 with N1. Grid
// (1, max(N0, N1)/8, 2); a threadgroup past its projection's rows returns. Each row's arithmetic
// is qmv_fp's, fast path only.
template <typename T, int bits>
[[kernel]] void qmv2_fast(const device uint32_t *w0 [[buffer(0)]], const device uint8_t *s0 [[buffer(1)]],
                          const device uint32_t *w1 [[buffer(2)]], const device uint8_t *s1 [[buffer(3)]],
                          const device T *x [[buffer(4)]], device T *y0 [[buffer(5)]], device T *y1 [[buffer(6)]],
                          const constant int &K [[buffer(7)]], const constant int &N0 [[buffer(8)]],
                          const constant int &N1 [[buffer(9)]], uint3 tid [[threadgroup_position_in_grid]],
                          uint simd_gid [[simdgroup_index_in_threadgroup]], uint simd_lid [[thread_index_in_simdgroup]]) {
    const uint3 t = uint3(0, tid.y, 0);
    if (tid.z == 0 && (int)tid.y * 8 < N0) fp_qmv_fast_impl<T, 32, bits>(w0, s0, x, y0, K, N0, t, simd_gid, simd_lid);
    if (tid.z == 1 && (int)tid.y * 8 < N1) fp_qmv_fast_impl<T, 32, bits>(w1, s1, x, y1, K, N1, t, simd_gid, simd_lid);
}

template [[host_name("qmv2_fast_mxfp8_bf16")]] [[kernel]] void qmv2_fast<bfloat16_t, 8>(
    const device uint32_t *, const device uint8_t *, const device uint32_t *, const device uint8_t *, const device bfloat16_t *,
    device bfloat16_t *, device bfloat16_t *, const constant int &, const constant int &, const constant int &, uint3, uint, uint);

// Experts: each pair (x row, cache slot) multiplies one input row by the projection stored at
// q_off and s_off inside that slot's record. y [P, N], one row per pair. Grid (1, N/8, P).
// The cache spans two slabs, since Metal caps one buffer's size: slots below slots0 are in slab0,
// the rest in slab1.
struct gather_args {
    ulong slot_stride;
    ulong q_off;
    ulong s_off;
    int K;
    int N;
    uint slots0;
};

template <typename T, int bits, bool fast>
[[kernel]] void gather_qmv_fp(const device uint8_t *slab0 [[buffer(0)]], const device T *x [[buffer(1)]],
                              device T *y [[buffer(2)]], const device uint2 *pairs [[buffer(3)]],
                              const constant gather_args &a [[buffer(4)]], const device uint8_t *slab1 [[buffer(5)]],
                              uint3 tid [[threadgroup_position_in_grid]], uint simd_gid [[simdgroup_index_in_threadgroup]],
                              uint simd_lid [[thread_index_in_simdgroup]]) {
    const uint2 p = pairs[tid.z];
    const device uint8_t *rec = p.y < a.slots0 ? slab0 + (ulong)p.y * a.slot_stride : slab1 + (ulong)(p.y - a.slots0) * a.slot_stride;
    const device uint32_t *w = (const device uint32_t *)(rec + a.q_off);
    const device uint8_t *scales = rec + a.s_off;
    x += (ulong)p.x * a.K;
    y += (ulong)tid.z * a.N;
    const uint3 t = uint3(0, tid.y, 0);
    if (fast) fp_qmv_fast_impl<T, 32, bits>(w, scales, x, y, a.K, a.N, t, simd_gid, simd_lid);
    else fp_qmv_impl<T, 32, bits>(w, scales, x, y, a.K, a.N, t, simd_gid, simd_lid);
}

// Two projections of the same shape over the same pairs in one dispatch: the experts' w1 and w3.
// Grid (1, N/8, 2 * n): z below n is projection 0 into y0, the rest projection 1 into y1. Each row's
// arithmetic is gather_qmv_fp's.
struct gather2_args {
    ulong slot_stride;
    ulong q_off[2];
    ulong s_off[2];
    int K;
    int N;
    uint slots0;
    uint n;
};

template <typename T, int bits>
[[kernel]] void gather2_qmv_fast(const device uint8_t *slab0 [[buffer(0)]], const device T *x [[buffer(1)]],
                                 device T *y0 [[buffer(2)]], const device uint2 *pairs [[buffer(3)]],
                                 const constant gather2_args &a [[buffer(4)]], const device uint8_t *slab1 [[buffer(5)]],
                                 device T *y1 [[buffer(6)]], uint3 tid [[threadgroup_position_in_grid]],
                                 uint simd_gid [[simdgroup_index_in_threadgroup]], uint simd_lid [[thread_index_in_simdgroup]]) {
    const uint j = tid.z >= a.n, row = tid.z - j * a.n;
    const uint2 p = pairs[row];
    const device uint8_t *rec = p.y < a.slots0 ? slab0 + (ulong)p.y * a.slot_stride : slab1 + (ulong)(p.y - a.slots0) * a.slot_stride;
    const device uint32_t *w = (const device uint32_t *)(rec + a.q_off[j]);
    const device uint8_t *scales = rec + a.s_off[j];
    x += (ulong)p.x * a.K;
    device T *y = (j ? y1 : y0) + (ulong)row * a.N;
    fp_qmv_fast_impl<T, 32, bits>(w, scales, x, y, a.K, a.N, uint3(0, tid.y, 0), simd_gid, simd_lid);
}

template [[host_name("gather2_qmv_fast_mxfp4_bf16")]] [[kernel]] void gather2_qmv_fast<bfloat16_t, 4>(
    const device uint8_t *, const device bfloat16_t *, device bfloat16_t *, const device uint2 *, const constant gather2_args &,
    const device uint8_t *, device bfloat16_t *, uint3, uint, uint);

// Ours, for prefill: a cached expert's projection on up to M rows that route to it, rows xr[m] of
// x into rows yr[m] of y, for m < count. Row m's arithmetic is the one-row kernel's, in the same
// order: fp_qmv_fast_impl when fast, else fp_qmv_impl's path for N a multiple of 8 (whole blocks,
// then a guarded last block). So each row is bit-identical to gather_qmv_fp on that row alone,
// and the weights come from memory once. Rows past count repeat row 0 and aren't stored.
template <typename T, int group_size, int bits, int M, bool fast>
METAL_FUNC void fp_qmv_rows_gather_impl(const device uint32_t *w, const device uint8_t *scales, const device T *x,
                                        const device uint *xr, device T *y, const device uint *yr, uint count,
                                        const int in_vec_size, const int out_vec_size, uint ty, uint simd_gid, uint simd_lid) {
    constexpr int num_simdgroups = 2;
    constexpr int results_per_simdgroup = 4;
    constexpr int packs_per_thread = fast ? 2 : 1;
    constexpr int pack_factor = get_pack_factor<32, bits>();
    constexpr int bytes_per_pack = get_bytes_per_pack<32>();
    constexpr int values_per_thread = pack_factor * packs_per_thread;
    constexpr int block_size = values_per_thread * SIMD_SIZE;
    constexpr int scale_step_per_thread = group_size / values_per_thread;

    const device uint8_t *ws = (const device uint8_t *)w;

    typedef float U;
    thread U x_thread[M][values_per_thread];
    thread U result[M][results_per_simdgroup];
#pragma unroll
    for (int m = 0; m < M; m++)
#pragma unroll
        for (int r = 0; r < results_per_simdgroup; r++) result[m][r] = 0;

    const int in_vec_size_w = in_vec_size * bytes_per_pack / pack_factor;
    const int in_vec_size_g = in_vec_size / group_size;
    const int out_row = ty * (num_simdgroups * results_per_simdgroup) + simd_gid * results_per_simdgroup;
    if (out_row >= out_vec_size) return;

    ws += out_row * in_vec_size_w + simd_lid * packs_per_thread * bytes_per_pack;
    scales += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
    const device T *xm[M];
#pragma unroll
    for (int m = 0; m < M; m++) xm[m] = x + (ulong)xr[(uint)m < count ? m : 0] * in_vec_size + simd_lid * values_per_thread;

    int k = 0;
    for (; k < (fast ? in_vec_size : in_vec_size - block_size); k += block_size) {
#pragma unroll
        for (int m = 0; m < M; m++) load_vector<T, U, values_per_thread>(xm[m], x_thread[m]);
        for (int row = 0; row < results_per_simdgroup; row++) {
            auto wl = (const device uint8_t *)(ws + row * in_vec_size_w);
            const device auto *sl = scales + row * in_vec_size_g;
            U s = dequantize_scale<U, group_size>(sl[0]);
#pragma unroll
            for (int m = 0; m < M; m++) result[m][row] += qdot<U, values_per_thread, bits>(wl, x_thread[m], s);
        }
        ws += block_size * bytes_per_pack / pack_factor;
        scales += block_size / group_size;
#pragma unroll
        for (int m = 0; m < M; m++) xm[m] += block_size;
    }
    if (!fast) {
        const int remaining = clamp(static_cast<int>(in_vec_size - k - simd_lid * values_per_thread), 0, values_per_thread);
        if (remaining > 0) {
#pragma unroll
            for (int m = 0; m < M; m++) load_vector_safe<T, U, values_per_thread>(xm[m], x_thread[m], remaining);
            for (int row = 0; row < results_per_simdgroup; row++) {
                auto wl = (const device uint8_t *)(ws + row * in_vec_size_w);
                const device auto *sl = scales + row * in_vec_size_g;
                U s = dequantize_scale<U, group_size>(sl[0]);
#pragma unroll
                for (int m = 0; m < M; m++) result[m][row] += qdot_safe<U, values_per_thread, bits>(wl, x_thread[m], s, remaining);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < M; m++)
        if ((uint)m < count)
            for (int row = 0; row < results_per_simdgroup; row++) {
                U r = simd_sum(result[m][row]);
                if (simd_lid == 0) y[(ulong)yr[m] * out_vec_size + out_row + row] = static_cast<T>(r);
            }
}

// Expert projections for prefill, a group of up to 4 rows per expert (8 measured 8 times slower, probably
// from the per-row arrays spilling): group g takes the record in slot
// groups[g].slot and its rows. With two projections (w1 and w3) the grid's z runs over the groups
// twice: z below n is projection 0 into y0, the rest projection 1 into y1. Grid (1, N/8, n * projections).
struct row_group {
    uint slot;
    uint count;
    uint x[8];
    uint y[8];
};

template <typename T, int bits, int M, bool fast>
[[kernel]] void gather_rows(const device uint8_t *slab0 [[buffer(0)]], const device T *x [[buffer(1)]],
                            device T *y0 [[buffer(2)]], const device row_group *groups [[buffer(3)]],
                            const constant gather2_args &a [[buffer(4)]], const device uint8_t *slab1 [[buffer(5)]],
                            device T *y1 [[buffer(6)]], uint3 tid [[threadgroup_position_in_grid]],
                            uint simd_gid [[simdgroup_index_in_threadgroup]], uint simd_lid [[thread_index_in_simdgroup]]) {
    const uint j = tid.z >= a.n, gi = tid.z - j * a.n;
    const device row_group &rg = groups[gi];
    const device uint8_t *rec = rg.slot < a.slots0 ? slab0 + (ulong)rg.slot * a.slot_stride : slab1 + (ulong)(rg.slot - a.slots0) * a.slot_stride;
    const device uint32_t *w = (const device uint32_t *)(rec + a.q_off[j]);
    const device uint8_t *scales = rec + a.s_off[j];
    fp_qmv_rows_gather_impl<T, 32, bits, M, fast>(w, scales, x, rg.x, j ? y1 : y0, rg.y, rg.count, a.K, a.N, tid.y, simd_gid, simd_lid);
}

#define GATHER_ROWS(name, m, fast)                                                                                          \
    template [[host_name(name)]] [[kernel]] void gather_rows<bfloat16_t, 4, m, fast>(                                       \
        const device uint8_t *, const device bfloat16_t *, device bfloat16_t *, const device row_group *,                   \
        const constant gather2_args &, const device uint8_t *, device bfloat16_t *, uint3, uint, uint);
GATHER_ROWS("gather_rows4_fast_mxfp4_bf16", 4, true)
GATHER_ROWS("gather_rows4_mxfp4_bf16", 4, false)

// A block-diagonal projection (attention's wo_a): group g multiplies x[g*K .. (g+1)*K) by rows
// [g*N, (g+1)*N) of w, into y[g*N ..). One dispatch for all groups. Grid (1, N/8, groups).
template <typename T, int bits>
[[kernel]] void grouped_qmv_fast(const device uint32_t *w [[buffer(0)]], const device uint8_t *scales [[buffer(1)]],
                                 const device T *x [[buffer(2)]], device T *y [[buffer(3)]],
                                 const constant int &K [[buffer(4)]], const constant int &N [[buffer(5)]],
                                 uint3 tid [[threadgroup_position_in_grid]], uint simd_gid [[simdgroup_index_in_threadgroup]],
                                 uint simd_lid [[thread_index_in_simdgroup]]) {
    const ulong gi = tid.z;
    w += gi * (ulong)N * (ulong)(K * bits / 32);
    scales += gi * (ulong)N * (ulong)(K / 32);
    x += gi * (ulong)K;
    y += gi * (ulong)N;
    fp_qmv_fast_impl<T, 32, bits>(w, scales, x, y, K, N, uint3(0, tid.y, 0), simd_gid, simd_lid);
}

template [[host_name("grouped_qmv_fast_mxfp8_bf16")]] [[kernel]] void grouped_qmv_fast<bfloat16_t, 8>(
    const device uint32_t *, const device uint8_t *, const device bfloat16_t *, device bfloat16_t *, const constant int &,
    const constant int &, uint3, uint, uint);

// The head: 8-bit affine, group 64. Grid (M, N/8, 1).
template <typename T>
[[kernel]] void qmv_affine8(const device uint32_t *w [[buffer(0)]], const device T *scales [[buffer(1)]],
                            const device T *biases [[buffer(2)]], const device T *x [[buffer(3)]], device T *y [[buffer(4)]],
                            const constant int &K [[buffer(5)]], const constant int &N [[buffer(6)]],
                            uint3 tid [[threadgroup_position_in_grid]], uint simd_gid [[simdgroup_index_in_threadgroup]],
                            uint simd_lid [[thread_index_in_simdgroup]]) {
    affine_qmv_fast_impl<T, 64, 8>(w, scales, biases, x, y, K, N, tid, simd_gid, simd_lid);
}

// Affine experts (the DSpark draft layers' w1, w3 and w2): gather_qmv_fp's pairs and slabs, with
// the record's bf16 biases at b_off. Group 64. Grid (1, ceil(N/8), P). MLX picks the fast form
// when N % 8 == 0 and K % 512 == 0 (2 and 3 bits); the general one handles any N and K.
struct gather_affine_args {
    ulong slot_stride;
    ulong q_off;
    ulong s_off;
    ulong b_off;
    int K;
    int N;
    uint slots0;
};

template <typename T, int bits, bool fast>
[[kernel]] void gather_qmv_affine(const device uint8_t *slab0 [[buffer(0)]], const device T *x [[buffer(1)]],
                                  device T *y [[buffer(2)]], const device uint2 *pairs [[buffer(3)]],
                                  const constant gather_affine_args &a [[buffer(4)]], const device uint8_t *slab1 [[buffer(5)]],
                                  uint3 tid [[threadgroup_position_in_grid]], uint simd_gid [[simdgroup_index_in_threadgroup]],
                                  uint simd_lid [[thread_index_in_simdgroup]]) {
    const uint2 p = pairs[tid.z];
    const device uint8_t *rec = p.y < a.slots0 ? slab0 + (ulong)p.y * a.slot_stride : slab1 + (ulong)(p.y - a.slots0) * a.slot_stride;
    const device uint32_t *w = (const device uint32_t *)(rec + a.q_off);
    const device T *scales = (const device T *)(rec + a.s_off);
    const device T *biases = (const device T *)(rec + a.b_off);
    x += (ulong)p.x * a.K;
    y += (ulong)tid.z * a.N;
    const uint3 t = uint3(0, tid.y, 0);
    if (fast) affine_qmv_fast_impl<T, 64, bits>(w, scales, biases, x, y, a.K, a.N, t, simd_gid, simd_lid);
    else affine_qmv_impl<T, 64, bits>(w, scales, biases, x, y, a.K, a.N, t, simd_gid, simd_lid);
}

#define QMV(name, T, bits, fast) template [[host_name(name)]] [[kernel]] void qmv_fp<T, bits, fast>( \
    const device uint32_t *, const device uint8_t *, const device T *, device T *, const constant int &, \
    const constant int &, uint3, uint, uint);
#define GATHER(name, T, bits, fast) template [[host_name(name)]] [[kernel]] void gather_qmv_fp<T, bits, fast>( \
    const device uint8_t *, const device T *, device T *, const device uint2 *, const constant gather_args &, \
    const device uint8_t *, uint3, uint, uint);

QMV("qmv_fast_mxfp8_bf16", bfloat16_t, 8, true)
QMV("qmv_mxfp8_bf16", bfloat16_t, 8, false)
QMV("qmv_fast_mxfp4_bf16", bfloat16_t, 4, true)
QMV("qmv_mxfp4_bf16", bfloat16_t, 4, false)
QMV("qmv_fast_mxfp8_f32", float, 8, true)
QMV("qmv_mxfp8_f32", float, 8, false)
QMV("qmv_fast_mxfp4_f32", float, 4, true)
QMV("qmv_mxfp4_f32", float, 4, false)
GATHER("gather_qmv_fast_mxfp4_bf16", bfloat16_t, 4, true)
GATHER("gather_qmv_mxfp4_bf16", bfloat16_t, 4, false)
GATHER("gather_qmv_fast_mxfp4_f32", float, 4, true)
GATHER("gather_qmv_mxfp4_f32", float, 4, false)

// the head's scales and biases are bf16, so only a bf16 variant
template [[host_name("qmv_affine8_bf16")]] [[kernel]] void qmv_affine8<bfloat16_t>(
    const device uint32_t *, const device bfloat16_t *, const device bfloat16_t *, const device bfloat16_t *,
    device bfloat16_t *, const constant int &, const constant int &, uint3, uint, uint);

// the affine experts' scales and biases are bf16 too
#define GATHER_AFFINE(name, bits, fast) template [[host_name(name)]] [[kernel]] void gather_qmv_affine<bfloat16_t, bits, fast>( \
    const device uint8_t *, const device bfloat16_t *, device bfloat16_t *, const device uint2 *, \
    const constant gather_affine_args &, const device uint8_t *, uint3, uint, uint);

GATHER_AFFINE("gather_qmv_fast_affine2_bf16", 2, true)
GATHER_AFFINE("gather_qmv_affine2_bf16", 2, false)
GATHER_AFFINE("gather_qmv_fast_affine3_bf16", 3, true)
GATHER_AFFINE("gather_qmv_affine3_bf16", 3, false)

// ---- matrix-matrix kernels, for prefill (ours)
//
// y[m, n] = Σ_k x[m, k] · W[n, k] over many rows at once, for mxfp8 and mxfp4 weights: a
// threadgroup of 4 simdgroups computes a 32 × 32 tile of y. Each 64-wide step along K loads the x
// tile and the weight tile dequantized (one e8m0 scale per row and group of 32), as bf16,
// then multiplies them with 8 × 8 simdgroup matrices. The weights are read once
// per 32 rows. The sums run in another order than qmv's, and each weight is scaled before the
// product rather than after a group's sum, so the results differ from qmv by rounding: these
// kernels are checked against it at the noise floor, not bit for bit.

#define QMM_BM 32
#define QMM_BN 32
#define QMM_BK 64

// one tile: x rows xrow(m) for m < count (row stride ldx) into y rows yrow(m) (row stride ldy),
// outputs n0 .. n0 + 31; rows past count are zeros and aren't stored. The tiles sit in
// threadgroup memory as bf16, which holds x and every dequantized weight exactly (an e4m3 or e2m1
// value times a power of two); the products accumulate in f32. K a multiple of 64.
template <int bits>
METAL_FUNC void qmm_mx_tile(const device uint8_t *w, const device uint8_t *scales, const device bfloat16_t *x,
                            const device uint *xr, uint x0, device bfloat16_t *y, const device uint *yr, uint y0, uint count,
                            int K, int N, uint ldx, uint ldy, uint n0, threadgroup bfloat *Xs, threadgroup bfloat *Ws, threadgroup float *Cs, uint sg,
                            uint lid) {
    const uint lr = lid / 4, lc = (lid % 4) * 16;  // this thread's row and first column in a 32 × 64 tile
    const ulong row_bytes = (ulong)K * bits / 8;
    const bool have_x = lr < count, have_w = n0 + lr < (uint)N;
    const device bfloat16_t *xp = x + (ulong)(xr ? xr[x0 + (have_x ? lr : 0)] : x0 + (have_x ? lr : 0)) * ldx + lc;
    const device uint8_t *wp = w + (ulong)(have_w ? n0 + lr : n0) * row_bytes + lc * bits / 8;
    const device uint8_t *sp = scales + (ulong)(have_w ? n0 + lr : n0) * (K / 32) + lc / 32;
    simdgroup_float8x8 acc[2][2];
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++) acc[i][j] = simdgroup_float8x8(0);
    const uint sr = (sg / 2) * 16, sc = (sg % 2) * 16;
    for (int k0 = 0; k0 < K; k0 += QMM_BK) {
        for (int i = 0; i < 16; i++) Xs[lr * QMM_BK + lc + i] = have_x ? xp[k0 + i] : bfloat(0.0f);
        const float s = dequantize_scale<float, 32>(sp[k0 / 32]);  // the thread's 16 values share a group
        if constexpr (bits == 8) {
            for (int i = 0; i < 16; i++) Ws[lr * QMM_BK + lc + i] = bfloat(have_w ? s * Dequantize<8>{}(wp[k0 + i]) : 0.0f);
        } else {
            for (int i = 0; i < 8; i++) {
                const uint8_t q = wp[k0 / 2 + i];
                Ws[lr * QMM_BK + lc + 2 * i] = bfloat(have_w ? s * Dequantize<4>{}(q) : 0.0f);
                Ws[lr * QMM_BK + lc + 2 * i + 1] = bfloat(have_w ? s * Dequantize<4>{}(q >> 4) : 0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < QMM_BK; kk += 8) {
            simdgroup_bfloat8x8 a[2], bt[2];
            for (int i = 0; i < 2; i++) simdgroup_load(a[i], Xs + (sr + 8 * i) * QMM_BK + kk, QMM_BK);
            for (int j = 0; j < 2; j++) simdgroup_load(bt[j], Ws + (sc + 8 * j) * QMM_BK + kk, QMM_BK, ulong2(0, 0), true);
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 2; j++) simdgroup_multiply_accumulate(acc[i][j], a[i], bt[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // through threadgroup memory, so each thread stores a run of a row
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++) simdgroup_store(acc[i][j], Cs + (sr + 8 * i) * QMM_BN + sc + 8 * j, QMM_BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint cr = lid / 4, cc = (lid % 4) * 8;
    if (cr < count) {
        device bfloat16_t *yp = y + (ulong)(yr ? yr[y0 + cr] : y0 + cr) * ldy + n0 + cc;
        for (int i = 0; i < 8; i++)
            if (n0 + cc + i < (uint)N) yp[i] = bfloat16_t(Cs[cr * QMM_BN + cc + i]);
    }
}

// Dense: x [M, K] into y [M, N], row strides ld.x and ld.y (0 for K and N). Grid (⌈N/32⌉, ⌈M/32⌉), threadgroups of 128.
template <int bits>
[[kernel]] void qmm_mx(const device uint32_t *w [[buffer(0)]], const device uint8_t *scales [[buffer(1)]],
                       const device bfloat16_t *x [[buffer(2)]], device bfloat16_t *y [[buffer(3)]], const constant int &K [[buffer(4)]],
                       const constant int &N [[buffer(5)]], const constant int &M [[buffer(6)]], const constant uint4 &ld [[buffer(7)]], uint3 tid [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat Xs[QMM_BM * QMM_BK], Ws[QMM_BN * QMM_BK];
    threadgroup float Cs[QMM_BM * QMM_BN];
    const uint m0 = tid.y * QMM_BM;
    qmm_mx_tile<bits>((const device uint8_t *)w, scales, x, nullptr, m0, y, nullptr, m0, min((uint)QMM_BM, (uint)M - m0), K, N, ld.x ? ld.x : K, ld.y ? ld.y : N,
                      tid.x * QMM_BN, Xs, Ws, Cs, sg, lid);
}

// Experts: tile t multiplies up to 32 rows that route to the expert in cache slot tiles[t].slot,
// x rows xr[first ..] into y rows yr[first ..], with one or two projections (w1 and w3: z below
// n is projection 0 into y0, the rest projection 1 into y1). Grid (⌈N/32⌉, 1, n * projections).
struct qmm_tile_t {
    uint slot;
    uint count;
    uint first;
    uint pad;
};

template <int bits>
[[kernel]] void gather_qmm_mx(const device uint8_t *slab0 [[buffer(0)]], const device bfloat16_t *x [[buffer(1)]],
                              device bfloat16_t *y0 [[buffer(2)]], const device qmm_tile_t *tiles [[buffer(3)]],
                              const constant gather2_args &a [[buffer(4)]], const device uint8_t *slab1 [[buffer(5)]],
                              device bfloat16_t *y1 [[buffer(6)]], const device uint *xr [[buffer(7)]], const device uint *yr [[buffer(8)]],
                              uint3 tid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                              uint lid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat Xs[QMM_BM * QMM_BK], Ws[QMM_BN * QMM_BK];
    threadgroup float Cs[QMM_BM * QMM_BN];
    const uint j = tid.z >= a.n, ti = tid.z - j * a.n;
    const qmm_tile_t t = tiles[ti];
    const device uint8_t *rec = t.slot < a.slots0 ? slab0 + (ulong)t.slot * a.slot_stride : slab1 + (ulong)(t.slot - a.slots0) * a.slot_stride;
    qmm_mx_tile<bits>(rec + a.q_off[j], rec + a.s_off[j], x, xr, t.first, j ? y1 : y0, yr, t.first, t.count, a.K, a.N, a.K, a.N,
                      tid.x * QMM_BN, Xs, Ws, Cs, sg, lid);
}

template [[host_name("qmm_mxfp8_bf16")]] [[kernel]] void qmm_mx<8>(const device uint32_t *, const device uint8_t *, const device bfloat16_t *,
                                                                  device bfloat16_t *, const constant int &, const constant int &,
                                                                  const constant int &, const constant uint4 &, uint3, uint, uint);
template [[host_name("gather_qmm_mxfp4_bf16")]] [[kernel]] void gather_qmm_mx<4>(
    const device uint8_t *, const device bfloat16_t *, device bfloat16_t *, const device qmm_tile_t *, const constant gather2_args &,
    const device uint8_t *, device bfloat16_t *, const device uint *, const device uint *, uint3, uint, uint);
