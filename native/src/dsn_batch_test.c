// Checks batches of rows against single rows on one layer's real weights, and times them. Every
// row of a batch must be bit-identical to that row computed alone, so that a verify batch computes
// exactly what decoding its tokens one at a time would.
//
//     dsn_batch_test MODEL_DIR METAL_DIR [LAYER]
//
// Dense mxfp8 projections run a batch as the single-row kernel over a grid of M rows: rows that
// run together re-read the weights from the GPU's cache. (A kernel that dequantized each weight
// slice once for all rows was bit-identical too, but slower even at one row.) For each projection
// and each batch size 1..8 it prints one JSON line: how many output values differ from M
// separate one-row dispatches, and the batch's GPU time against one row's.

#include "build.h"
#include "gpu.h"
#include "resident.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ROWS_MAX 8
#define REPEATS 20

static char g_err[512];
static dsn_gpu *g;

static void die(const char *what) {
    fprintf(stderr, "%s: %s\n", what, g_err);
    exit(1);
}

static uint64_t rng = 0x9E3779B97F4A7C15ull;
static float randn(void) {
    // xorshift64*, then a sum of 4 uniforms: roughly normal, deterministic
    float s = 0;
    for (int i = 0; i < 4; i++) {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        s += (float)((rng * 0x2545F4914F6CDD1Dull) >> 40) / (float)(1 << 24);
    }
    return (s - 2.0f) * 1.732f;
}

static uint16_t to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    u += 0x7FFF + ((u >> 16) & 1);  // round to nearest even
    return (uint16_t)(u >> 16);
}

static void dense_rows(const st_file *f, const dsn_resident *r, int layer, const char *tensor) {
    char wn[256], sn[256];
    snprintf(wn, sizeof wn, "%s.weight", tensor);
    snprintf(sn, sizeof sn, "%s.scales", tensor);
    const st_tensor *w = st_find(f, wn), *s = st_find(f, sn);
    if (!w || !s || w->dtype != DT_U32 || s->dtype != DT_U8) return;  // not mxfp8
    int N = (int)w->shape[0], K = (int)w->shape[1] * 4;
    if (N % 8 || K % 256) return;  // fast path only
    const int pso = dsn_gpu_pipeline(g, "qmv_fast_mxfp8_bf16", g_err, sizeof g_err);
    if (pso < 0) die("pipeline");
    int x = dsn_gpu_alloc(g, (size_t)ROWS_MAX * K * 2, g_err, sizeof g_err);
    int y1 = dsn_gpu_alloc(g, (size_t)ROWS_MAX * N * 2, g_err, sizeof g_err);
    int ym = dsn_gpu_alloc(g, (size_t)ROWS_MAX * N * 2, g_err, sizeof g_err);
    if (x < 0 || y1 < 0 || ym < 0) die("alloc");
    uint16_t *xp = dsn_gpu_contents(g, x);
    for (size_t i = 0; i < (size_t)ROWS_MAX * K; i++) xp[i] = to_bf16(randn());
    const uint64_t wo = (uint64_t)dsn_resident_offset(r, f, wn), so = (uint64_t)dsn_resident_offset(r, f, sn);
    const uint32_t tg[3] = {32, 2, 1}, g1[3] = {1, (uint32_t)(N + 7) / 8, 1};
    // each row alone, then the time of one row
    double ms1 = 0;
    for (int i = 0; i < ROWS_MAX; i++) {
        dsn_arg a[] = {{r->buf, wo, 0, 0}, {r->buf, so, 0, 0}, {x, (uint64_t)i * K * 2, 0, 0}, {y1, (uint64_t)i * N * 2, 0, 0},
                       {-1, 0, &K, 4},     {-1, 0, &N, 4}};
        if (dsn_gpu_run(g, pso, a, 6, g1, tg, 1, NULL, g_err, sizeof g_err)) die(tensor);
        if (i == 0 && dsn_gpu_run(g, pso, a, 6, g1, tg, REPEATS, &ms1, g_err, sizeof g_err)) die(tensor);
    }
    for (int M = 1; M <= ROWS_MAX; M++) {
        dsn_arg a[] = {{r->buf, wo, 0, 0}, {r->buf, so, 0, 0}, {x, 0, 0, 0}, {ym, 0, 0, 0}, {-1, 0, &K, 4}, {-1, 0, &N, 4}};
        uint32_t gm[3] = {(uint32_t)M, (uint32_t)(N + 7) / 8, 1};
        double msm = 0;
        if (dsn_gpu_run(g, pso, a, 6, gm, tg, 1, NULL, g_err, sizeof g_err) || dsn_gpu_run(g, pso, a, 6, gm, tg, REPEATS, &msm, g_err, sizeof g_err))
            die(tensor);
        const uint16_t *p1 = dsn_gpu_contents(g, y1), *pm = dsn_gpu_contents(g, ym);
        int differ = 0;
        for (size_t i = 0; i < (size_t)M * N; i++) differ += p1[i] != pm[i];
        // the rows kernel: weights read once for all M rows
        int differ_rows = 0;
        double msr = 0;
        if (M >= 2) {
            char kn[64];
            snprintf(kn, sizeof kn, "qmv_rows%d_fast_mxfp8_bf16", M);
            const int pr = dsn_gpu_pipeline(g, kn, g_err, sizeof g_err);
            if (pr < 0) die("pipeline");
            memset(dsn_gpu_contents(g, ym), 0, (size_t)M * N * 2);
            if (dsn_gpu_run(g, pr, a, 6, g1, tg, 1, NULL, g_err, sizeof g_err) || dsn_gpu_run(g, pr, a, 6, g1, tg, REPEATS, &msr, g_err, sizeof g_err))
                die(tensor);
            for (size_t i = 0; i < (size_t)M * N; i++) differ_rows += p1[i] != pm[i];
        }
        printf("{\"layer\": %d, \"tensor\": \"%s\", \"N\": %d, \"K\": %d, \"rows\": %d, \"differ\": %d, \"one_row_ms\": %.4f, "
               "\"grid_ms\": %.4f, \"rows_kernel_differ\": %d, \"rows_kernel_ms\": %.4f}\n",
               layer, tensor, N, K, M, differ, ms1, msm, differ_rows, msr);
    }
    dsn_gpu_free(g, x);
    dsn_gpu_free(g, y1);
    dsn_gpu_free(g, ym);
}

// Expert projections for prefill: gather_rows runs up to M rows that route to one expert per
// weight read. Against gather_qmv on each row alone (one (row, slot) pair each), for w1 (the fast
// path) and w2 (the guarded one), with groups full and partial and rows scattered.
static void expert_rows(const dsn_expert_file *ef, int layer) {
    enum { R = 24 };
    int slab = dsn_gpu_alloc(g, ef->stride, g_err, sizeof g_err);
    if (slab < 0) die("alloc");
    if (dsn_expert_read(ef, 7, dsn_gpu_contents(g, slab))) {
        snprintf(g_err, sizeof g_err, "expert 7 of layer %d", layer);
        die("read");
    }
    for (int pj = 0; pj < 3; pj += 2) {
        const dsn_proj *pr = &ef->proj[pj];
        int K = (int)pr->in, N = (int)pr->out;
        const int fast = N % 8 == 0 && K % 512 == 0;
        int x = dsn_gpu_alloc(g, (size_t)R * K * 2, g_err, sizeof g_err), yr = dsn_gpu_alloc(g, (size_t)R * N * 2, g_err, sizeof g_err);
        int ym = dsn_gpu_alloc(g, (size_t)R * N * 2, g_err, sizeof g_err), pairs = dsn_gpu_alloc(g, R * 8, g_err, sizeof g_err);
        int groups = dsn_gpu_alloc(g, R * 72, g_err, sizeof g_err);
        if (x < 0 || yr < 0 || ym < 0 || pairs < 0 || groups < 0) die("alloc");
        uint16_t *xp = dsn_gpu_contents(g, x);
        for (size_t i = 0; i < (size_t)R * K; i++) xp[i] = to_bf16(randn());
        uint32_t *pp = dsn_gpu_contents(g, pairs);
        for (int i = 0; i < R; i++) pp[2 * i] = (uint32_t)i, pp[2 * i + 1] = 0;
        // each row alone: pair i is row i through slot 0, into row i
        struct {
            uint64_t slot_stride, q_off, s_off;
            int32_t K, N;
            uint32_t slots0;
        } ga = {ef->stride, pr->q_off, pr->s_off, K, N, 1};
        const int p1 = dsn_gpu_pipeline(g, fast ? "gather_qmv_fast_mxfp4_bf16" : "gather_qmv_mxfp4_bf16", g_err, sizeof g_err);
        if (p1 < 0) die("pipeline");
        const uint32_t tg[3] = {32, 2, 1}, g1[3] = {1, (uint32_t)(N + 7) / 8, R};
        dsn_arg a1[] = {{slab, 0, 0, 0}, {x, 0, 0, 0}, {yr, 0, 0, 0}, {pairs, 0, 0, 0}, {-1, 0, &ga, sizeof ga}, {slab, 0, 0, 0}};
        double ms1 = 0;
        if (dsn_gpu_run(g, p1, a1, 6, g1, tg, 1, NULL, g_err, sizeof g_err) || dsn_gpu_run(g, p1, a1, 6, g1, tg, REPEATS, &ms1, g_err, sizeof g_err))
            die("gather");
        for (int M = 4; M <= 4; M++) {
            // groups of M rows, the last one partial; row order scattered: group row i is row (5 i) mod R
            uint32_t *gp = dsn_gpu_contents(g, groups);
            int n = 0;
            for (int i0 = 0; i0 < R; i0 += M, n++) {
                uint32_t *gr = gp + n * 18;
                const int c = i0 + M > R - 2 ? R - 2 - i0 : M;  // leave out 2 rows, so the last group is partial
                if (c <= 0) break;
                gr[0] = 0, gr[1] = (uint32_t)c;
                for (int m = 0; m < c; m++) gr[2 + m] = gr[10 + m] = (uint32_t)((5 * (i0 + m)) % R);
            }
            struct {
                uint64_t slot_stride, q_off[2], s_off[2];
                int32_t K, N;
                uint32_t slots0, n;
            } g2 = {ef->stride, {pr->q_off, pr->q_off}, {pr->s_off, pr->s_off}, K, N, 1, (uint32_t)n};
            char kn[64];
            snprintf(kn, sizeof kn, "gather_rows%d%s_mxfp4_bf16", M, fast ? "_fast" : "");
            const int pm = dsn_gpu_pipeline(g, kn, g_err, sizeof g_err);
            if (pm < 0) die("pipeline");
            memset(dsn_gpu_contents(g, ym), 0xFF, (size_t)R * N * 2);
            const uint32_t gm[3] = {1, (uint32_t)(N + 7) / 8, (uint32_t)n};
            dsn_arg am[] = {{slab, 0, 0, 0}, {x, 0, 0, 0}, {ym, 0, 0, 0}, {groups, 0, 0, 0}, {-1, 0, &g2, sizeof g2}, {slab, 0, 0, 0}, {ym, 0, 0, 0}};
            double msm = 0;
            if (dsn_gpu_run(g, pm, am, 7, gm, tg, 1, NULL, g_err, sizeof g_err))
                die(kn);
            // rows the groups covered must match; the 2 left out must be untouched
            const uint16_t *r1 = dsn_gpu_contents(g, yr), *rm = dsn_gpu_contents(g, ym);
            int differ = 0, touched = 0;
            for (int i = 0; i < R; i++) {
                int covered = 0;
                for (int j = 0; j < R - 2; j++) covered |= (5 * j) % R == i;
                for (int o = 0; o < N; o++) {
                    if (covered) differ += r1[(size_t)i * N + o] != rm[(size_t)i * N + o];
                    else touched += rm[(size_t)i * N + o] != 0xFFFF;
                }
            }
            if (dsn_gpu_run(g, pm, am, 7, gm, tg, REPEATS, &msm, g_err, sizeof g_err)) die(kn);
            printf("{\"layer\": %d, \"proj\": %d, \"kernel\": \"%s\", \"N\": %d, \"K\": %d, \"rows\": %d, \"differ\": %d, \"touched\": %d, "
                   "\"one_row_each_ms\": %.4f, \"rows_ms\": %.4f}\n",
                   layer, pj, kn, N, K, R - 2, differ, touched, ms1 * (R - 2) / R, msm);
        }
        dsn_gpu_free(g, x);
        dsn_gpu_free(g, yr);
        dsn_gpu_free(g, ym);
        dsn_gpu_free(g, pairs);
        dsn_gpu_free(g, groups);
    }
    dsn_gpu_free(g, slab);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: dsn_batch_test MODEL_DIR METAL_DIR [LAYER]\n");
        return 2;
    }
    int layer = argc > 3 ? atoi(argv[3]) : 20;
    dsn_build b;
    if (dsn_build_open(&b, argv[1], g_err, sizeof g_err)) die("open");
    if (layer < 0 || layer >= b.args.n_layers) {
        snprintf(g_err, sizeof g_err, "layer %d", layer);
        die("args");
    }
    if (!(g = dsn_gpu_open(g_err, sizeof g_err))) die("gpu");
    char path[4096];
    snprintf(path, sizeof path, "%s/quantized.metal", argv[2]);
    if (dsn_gpu_library(g, path, g_err, sizeof g_err)) die("library");
    const st_file *f = &b.dense[layer];
    dsn_resident lr;
    if (dsn_resident_load(g, f, &lr, g_err, sizeof g_err)) die("resident");
    for (int i = 0; i < f->count; i++) {
        const char *n = f->tensors[i].name;
        size_t len = strlen(n);
        if (len < 8 || strcmp(n + len - 7, ".weight") || f->tensors[i].dtype != DT_U32) continue;
        char tensor[256];
        snprintf(tensor, sizeof tensor, "%.*s", (int)(len - 7), n);
        dense_rows(f, &lr, layer, tensor);
    }
    expert_rows(&b.experts[layer], layer);
    dsn_resident_free(&lr);
    dsn_gpu_close(g);
    dsn_build_close(&b);
    return 0;
}
