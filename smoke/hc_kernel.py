#!/usr/bin/env python3
"""Runs the hc Sinkhorn as one Metal kernel, instead of a separate GPU job per operation.

Not bit-identical with the op-by-op version: results differ by a few units in the last place. See
../PERFORMANCE.md. Scripts turn it on with DEEPINFER_HC_KERNEL=1, through install_from_env().
"""

import os

SINKHORN_MSL = """
    uint r = thread_position_in_grid.x;
    constexpr float eps = 1e-6f;
    float c[4][4];
    for (int i = 0; i < 4; i++) {
        float a = mixes[r * 24 + i] * scale[0] + base[i];
        float b = mixes[r * 24 + 4 + i] * scale[1] + base[4 + i];
        float ya = 1 / (1 + metal::precise::exp(metal::abs(a)));
        float yb = 1 / (1 + metal::precise::exp(metal::abs(b)));
        pre[r * 4 + i] = ((a < 0) ? ya : 1 - ya) + eps;
        post[r * 4 + i] = 2 * ((b < 0) ? yb : 1 - yb);
    }
    for (int i = 0; i < 4; i++) {
        float m = -INFINITY, s = 0;
        for (int j = 0; j < 4; j++) { c[i][j] = mixes[r * 24 + 8 + i * 4 + j] * scale[2] + base[8 + i * 4 + j]; m = metal::max(m, c[i][j]); }
        for (int j = 0; j < 4; j++) { c[i][j] = metal::fast::exp(c[i][j] - m); s += c[i][j]; }
        s = 1 / s;
        for (int j = 0; j < 4; j++) c[i][j] = c[i][j] * s + eps;
    }
    for (int it = 0; it < 20; it++) {
        if (it > 0) for (int i = 0; i < 4; i++) { float s = 0; for (int j = 0; j < 4; j++) s += c[i][j]; s += eps; for (int j = 0; j < 4; j++) c[i][j] /= s; }
        for (int j = 0; j < 4; j++) { float s = 0; for (int i = 0; i < 4; i++) s += c[i][j]; s += eps; for (int i = 0; i < 4; i++) c[i][j] /= s; }
    }
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) comb[r * 16 + i * 4 + j] = c[i][j];
"""


def install(M):
    """Replaces the model module's hc mixes function."""
    mx = M.mx
    kernel = mx.fast.metal_kernel(name="hc_sinkhorn", input_names=["mixes", "scale", "base"], output_names=["pre", "post", "comb"], source=SINKHORN_MSL)

    def _mixes(x, fn, eps):
        xf = x.reshape(x.shape[0], -1).astype(mx.float32)
        return (xf @ fn.T) * mx.rsqrt(mx.square(xf).mean(-1, keepdims=True) + eps)

    mixes_c = mx.compile(_mixes)

    def hc_mixes(x, fn, sc, base, eps):
        L = x.shape[0]
        return tuple(kernel(inputs=[mixes_c(x, fn, eps), sc, base], grid=(L, 1, 1), threadgroup=(1, 1, 1),
                            output_shapes=[(L, 4), (L, 4), (L, 4, 4)], output_dtypes=[mx.float32] * 3))

    M._hc_mixes_c = hc_mixes


def install_from_env(M):
    on = bool(os.environ.get("DEEPINFER_HC_KERNEL"))
    if on:
        install(M)
    seed = os.environ.get("DEEPINFER_HC_NOISE")
    if seed:
        install_noise(M, int(seed))
    return on


def install_noise(M, seed):
    """A control: the op-by-op Sinkhorn with about one ULP of random noise. It shows how far quality
    scores move when the hc mixes change by that little, so kernel differences have a yardstick."""
    mx = M.mx
    original = M._hc_mixes_c
    mx.random.seed(seed)

    def noisy(x, fn, sc, base, eps):
        pre, post, comb = original(x, fn, sc, base, eps)
        jitter = lambda a: a * (1 + mx.random.randint(-1, 2, a.shape).astype(mx.float32) * 2.0**-23)
        return jitter(pre), jitter(post), jitter(comb)

    M._hc_mixes_c = noisy
