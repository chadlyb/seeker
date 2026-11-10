// Runs the quantized kernels on one layer's real weights and saves inputs and outputs, for
// tests/check_kernels.py to compare with MLX. Also times each kernel.
//
//     dsn_kernels MODEL_DIR METAL_DIR OUT_DIR [LAYER]
//
// Cases, for activations in bf16 and in f32:
//   - dense mxfp8 projections of the layer, 4 input rows each;
//   - six routed experts' w1, w3 and w2 through the gather kernel, read into a cache-like slab;
//   - the 8-bit head, bf16 only;
//   - each affine draft layer's (M0..) experts through the affine gather kernels, bf16 only.
// OUT_DIR gets cases.jsonl plus one .bin per input, output and pair list.

#include "build.h"
#include "gpu.h"
#include "resident.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ROWS 4
#define N_EXPERTS 6
#define REPEATS 20

static char g_err[512];
static dsn_gpu *g;
static const char *g_out;
static FILE *g_cases;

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

// Fills a new buffer with n random activations, in bf16 or f32.
static int make_input(size_t n, int bf16) {
    int b = dsn_gpu_alloc(g, n * (bf16 ? 2 : 4), g_err, sizeof g_err);
    if (b < 0) die("alloc");
    void *p = dsn_gpu_contents(g, b);
    for (size_t i = 0; i < n; i++) {
        float v = randn();
        if (bf16) ((uint16_t *)p)[i] = to_bf16(v);
        else ((float *)p)[i] = v;
    }
    return b;
}

static void save(const char *name, const void *p, size_t n) {
    char path[4096];
    snprintf(path, sizeof path, "%s/%s", g_out, name);
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(p, 1, n, f) != n) {
        snprintf(g_err, sizeof g_err, "%s", path);
        die("write");
    }
    fclose(f);
}

static const st_tensor *need(const st_file *f, const char *name) {
    const st_tensor *t = st_find(f, name);
    if (!t) {
        snprintf(g_err, sizeof g_err, "%s: no tensor %s", f->path, name);
        die("tensor");
    }
    return t;
}

static int fast_fp(int N, int K, int bits) { return N % 8 == 0 && K % (bits == 4 ? 512 : 256) == 0; }

static void dense_case(const st_file *f, const dsn_resident *r, const char *label, const char *tensor, int bf16) {
    char wn[256], sn[256];
    snprintf(wn, sizeof wn, "%s.weight", tensor);
    snprintf(sn, sizeof sn, "%s.scales", tensor);
    const st_tensor *w = need(f, wn), *s = need(f, sn);
    if (w->dtype != DT_U32 || s->dtype != DT_U8) return;  // not mxfp8
    int N = (int)w->shape[0], K = (int)w->shape[1] * 4;
    int fast = fast_fp(N, K, 8);
    char kname[64];
    snprintf(kname, sizeof kname, "qmv%s_mxfp8_%s", fast ? "_fast" : "", bf16 ? "bf16" : "f32");
    int pso = dsn_gpu_pipeline(g, kname, g_err, sizeof g_err);
    if (pso < 0) die("pipeline");
    size_t es = bf16 ? 2 : 4;
    int x = make_input((size_t)ROWS * K, bf16);
    int y = dsn_gpu_alloc(g, (size_t)ROWS * N * es, g_err, sizeof g_err);
    dsn_arg args[] = {{r->buf, (uint64_t)dsn_resident_offset(r, f, wn), 0, 0}, {r->buf, (uint64_t)dsn_resident_offset(r, f, sn), 0, 0}, {x, 0, 0, 0}, {y, 0, 0, 0},
                      {-1, 0, &K, 4}, {-1, 0, &N, 4}};
    uint32_t grid[3] = {ROWS, (uint32_t)(N + 7) / 8, 1}, tg[3] = {32, 2, 1};
    double ms = 0;
    if (dsn_gpu_run(g, pso, args, 6, grid, tg, 1, NULL, g_err, sizeof g_err) ||
        dsn_gpu_run(g, pso, args, 6, grid, tg, REPEATS, &ms, g_err, sizeof g_err))
        die(tensor);
    char xn[300], yn[300];
    snprintf(xn, sizeof xn, "%s.%s.%s.x.bin", label, tensor, bf16 ? "bf16" : "f32");
    snprintf(yn, sizeof yn, "%s.%s.%s.y.bin", label, tensor, bf16 ? "bf16" : "f32");
    save(xn, dsn_gpu_contents(g, x), (size_t)ROWS * K * es);
    save(yn, dsn_gpu_contents(g, y), (size_t)ROWS * N * es);
    double gb = (double)(w->nbytes + s->nbytes) / 1e9;
    fprintf(g_cases, "{\"kind\": \"dense\", \"file\": \"%s\", \"tensor\": \"%s\", \"dtype\": \"%s\", \"kernel\": \"%s\", \"rows\": %d, "
            "\"N\": %d, \"K\": %d, \"x\": \"%s\", \"y\": \"%s\", \"gpu_ms\": %.4f, \"GB_s\": %.0f}\n",
            label, tensor, bf16 ? "bf16" : "f32", kname, ROWS, N, K, xn, yn, ms, gb / (ms / 1e3));
}

static void expert_case(const dsn_expert_file *f, const char *label, int bf16) {
    static const int picks[N_EXPERTS] = {0, 17, 100, 191, 250, 383};
    static const char *const names[3] = {"w1", "w3", "w2"};
    int slab = dsn_gpu_alloc(g, f->stride * N_EXPERTS, g_err, sizeof g_err);
    if (slab < 0) die("slab");
    for (int i = 0; i < N_EXPERTS; i++)
        if (dsn_expert_read(f, picks[i], (char *)dsn_gpu_contents(g, slab) + f->stride * (uint64_t)i)) {
            snprintf(g_err, sizeof g_err, "%s expert %d", f->path, picks[i]);
            die("read");
        }
    // pair i: input row i through the expert in slot i
    uint32_t pairs[N_EXPERTS][2];
    for (int i = 0; i < N_EXPERTS; i++) pairs[i][0] = pairs[i][1] = (uint32_t)i;
    int pb = dsn_gpu_alloc(g, sizeof pairs, g_err, sizeof g_err);
    memcpy(dsn_gpu_contents(g, pb), pairs, sizeof pairs);
    size_t es = bf16 ? 2 : 4;
    for (int p = 0; p < 3; p++) {
        const dsn_proj *j = &f->proj[p];
        struct {
            uint64_t slot_stride, q_off, s_off;
            int32_t K, N;
            uint32_t slots0;  // every slot in the one slab
        } a = {f->stride, j->q_off, j->s_off, j->in, j->out, UINT32_MAX};
        int fast = fast_fp(j->out, j->in, 4);
        char kname[64];
        snprintf(kname, sizeof kname, "gather_qmv%s_mxfp4_%s", fast ? "_fast" : "", bf16 ? "bf16" : "f32");
        int pso = dsn_gpu_pipeline(g, kname, g_err, sizeof g_err);
        if (pso < 0) die("pipeline");
        int x = make_input((size_t)N_EXPERTS * j->in, bf16);
        int y = dsn_gpu_alloc(g, (size_t)N_EXPERTS * j->out * es, g_err, sizeof g_err);
        dsn_arg args[] = {{slab, 0, 0, 0}, {x, 0, 0, 0}, {y, 0, 0, 0}, {pb, 0, 0, 0}, {-1, 0, &a, sizeof a}, {slab, 0, 0, 0}};
        uint32_t grid[3] = {1, (uint32_t)(j->out + 7) / 8, N_EXPERTS}, tg[3] = {32, 2, 1};
        double ms = 0;
        if (dsn_gpu_run(g, pso, args, 6, grid, tg, 1, NULL, g_err, sizeof g_err) ||
            dsn_gpu_run(g, pso, args, 6, grid, tg, REPEATS, &ms, g_err, sizeof g_err))
            die(names[p]);
        char xn[300], yn[300];
        snprintf(xn, sizeof xn, "%s.experts.%s.%s.x.bin", label, names[p], bf16 ? "bf16" : "f32");
        snprintf(yn, sizeof yn, "%s.experts.%s.%s.y.bin", label, names[p], bf16 ? "bf16" : "f32");
        save(xn, dsn_gpu_contents(g, x), (size_t)N_EXPERTS * j->in * es);
        save(yn, dsn_gpu_contents(g, y), (size_t)N_EXPERTS * j->out * es);
        double gb = (double)(j->q_len + j->s_len) * N_EXPERTS / 1e9;
        fprintf(g_cases, "{\"kind\": \"expert\", \"file\": \"%s\", \"proj\": \"%s\", \"experts\": [%d, %d, %d, %d, %d, %d], "
                "\"dtype\": \"%s\", \"kernel\": \"%s\", \"N\": %d, \"K\": %d, \"x\": \"%s\", \"y\": \"%s\", \"gpu_ms\": %.4f, \"GB_s\": %.0f}\n",
                label, names[p], picks[0], picks[1], picks[2], picks[3], picks[4], picks[5], bf16 ? "bf16" : "f32", kname,
                j->out, j->in, xn, yn, ms, gb / (ms / 1e3));
    }
}

// One affine gather run: N_EXPERTS pairs through the arrays at (q_off, s_off, b_off) of each
// slot's record, read as [N, K] at `bits`. The real projections use their own shapes; the extra
// cases reuse a projection's bytes at other shapes to reach the kernels the real shapes don't.
static void affine_run(const dsn_expert_file *f, const char *label, const char *name, int slab, int pb,
                       const int picks[N_EXPERTS], uint64_t q_off, uint64_t s_off, uint64_t b_off, int bits, int N, int K) {
    struct {
        uint64_t slot_stride, q_off, s_off, b_off;
        int32_t K, N;
        uint32_t slots0;  // every slot in the one slab
    } a = {f->stride, q_off, s_off, b_off, K, N, UINT32_MAX};
    int fast = N % 8 == 0 && K % 512 == 0;
    char kname[64];
    snprintf(kname, sizeof kname, "gather_qmv%s_affine%d_bf16", fast ? "_fast" : "", bits);
    int pso = dsn_gpu_pipeline(g, kname, g_err, sizeof g_err);
    if (pso < 0) die("pipeline");
    int x = make_input((size_t)N_EXPERTS * K, 1);
    int y = dsn_gpu_alloc(g, (size_t)N_EXPERTS * N * 2, g_err, sizeof g_err);
    dsn_arg args[] = {{slab, 0, 0, 0}, {x, 0, 0, 0}, {y, 0, 0, 0}, {pb, 0, 0, 0}, {-1, 0, &a, sizeof a}, {slab, 0, 0, 0}};
    uint32_t grid[3] = {1, (uint32_t)(N + 7) / 8, N_EXPERTS}, tg[3] = {32, 2, 1};
    double ms = 0;
    if (dsn_gpu_run(g, pso, args, 6, grid, tg, 1, NULL, g_err, sizeof g_err) ||
        dsn_gpu_run(g, pso, args, 6, grid, tg, REPEATS, &ms, g_err, sizeof g_err))
        die(name);
    char xn[300], yn[300];
    snprintf(xn, sizeof xn, "%s.experts.%s.bf16.x.bin", label, name);
    snprintf(yn, sizeof yn, "%s.experts.%s.bf16.y.bin", label, name);
    save(xn, dsn_gpu_contents(g, x), (size_t)N_EXPERTS * K * 2);
    save(yn, dsn_gpu_contents(g, y), (size_t)N_EXPERTS * N * 2);
    double gb = ((double)N * K * bits / 8 + 2.0 * N * (K / 64) * 2) * N_EXPERTS / 1e9;
    fprintf(g_cases, "{\"kind\": \"affine\", \"file\": \"%s\", \"proj\": \"%s\", \"experts\": [%d, %d, %d, %d, %d, %d], "
            "\"stride\": %llu, \"q_off\": %llu, \"s_off\": %llu, \"b_off\": %llu, \"bits\": %d, "
            "\"dtype\": \"bf16\", \"kernel\": \"%s\", \"N\": %d, \"K\": %d, \"x\": \"%s\", \"y\": \"%s\", \"gpu_ms\": %.4f, \"GB_s\": %.0f}\n",
            label, name, picks[0], picks[1], picks[2], picks[3], picks[4], picks[5], (unsigned long long)f->stride,
            (unsigned long long)q_off, (unsigned long long)s_off, (unsigned long long)b_off, bits, kname, N, K, xn, yn, ms,
            gb / (ms / 1e3));
}

// An affine expert file (the DSpark draft layers): w1, w3 and w2 at their real shapes, plus
//   - w1's first N-1 rows, so 2 bits takes the general kernel;
//   - w2's first 5 rows, the general kernel's branch for fewer than 8 rows;
//   - w1's bytes read as 3 bits, [1536, 5120], so 3 bits takes the fast kernel.
// bf16 only: the scales and biases are bf16.
static void affine_case(const dsn_expert_file *f, const char *label) {
    static const int base[N_EXPERTS] = {0, 17, 100, 191, 250, 383};
    int picks[N_EXPERTS];
    for (int i = 0; i < N_EXPERTS; i++) picks[i] = (int)((int64_t)base[i] * f->count / 384);
    int slab = dsn_gpu_alloc(g, f->stride * N_EXPERTS, g_err, sizeof g_err);
    if (slab < 0) die("slab");
    for (int i = 0; i < N_EXPERTS; i++)
        if (dsn_expert_read(f, picks[i], (char *)dsn_gpu_contents(g, slab) + f->stride * (uint64_t)i)) {
            snprintf(g_err, sizeof g_err, "%s expert %d", f->path, picks[i]);
            die("read");
        }
    uint32_t pairs[N_EXPERTS][2];
    for (int i = 0; i < N_EXPERTS; i++) pairs[i][0] = pairs[i][1] = (uint32_t)i;
    int pb = dsn_gpu_alloc(g, sizeof pairs, g_err, sizeof g_err);
    memcpy(dsn_gpu_contents(g, pb), pairs, sizeof pairs);
    static const char *const names[3] = {"w1", "w3", "w2"};
    for (int p = 0; p < 3; p++) {
        const dsn_proj *j = &f->proj[p];
        affine_run(f, label, names[p], slab, pb, picks, j->q_off, j->s_off, j->b_off, j->bits, j->out, j->in);
    }
    const dsn_proj *w1 = &f->proj[0], *w2 = &f->proj[2];
    affine_run(f, label, "w1_rows-1", slab, pb, picks, w1->q_off, w1->s_off, w1->b_off, w1->bits, w1->out - 1, w1->in);
    affine_run(f, label, "w2_rows5", slab, pb, picks, w2->q_off, w2->s_off, w2->b_off, w2->bits, 5, w2->in);
    int n3 = (int)(w1->q_len / ((uint64_t)w1->in * 3 / 8));  // whole 3-bit rows in w1's codes
    n3 -= n3 % 8;
    if ((uint64_t)n3 * (w1->in / 64) * 2 <= w1->s_len)
        affine_run(f, label, "w1_as3bit", slab, pb, picks, w1->q_off, w1->s_off, w1->b_off, 3, n3, w1->in);
}

static void head_case(const st_file *f, const dsn_resident *r) {
    const st_tensor *w = need(f, "head.weight"), *s = need(f, "head.scales"), *b = need(f, "head.biases");
    int N = (int)w->shape[0], K = (int)w->shape[1] * 4;
    if (N % 8 || K % 256) {
        snprintf(g_err, sizeof g_err, "head shape %d x %d doesn't fit the fast kernel", N, K);
        die("head");
    }
    int pso = dsn_gpu_pipeline(g, "qmv_affine8_bf16", g_err, sizeof g_err);
    if (pso < 0) die("pipeline");
    int x = make_input((size_t)ROWS * K, 1);
    int y = dsn_gpu_alloc(g, (size_t)ROWS * N * 2, g_err, sizeof g_err);
    dsn_arg args[] = {{r->buf, (uint64_t)dsn_resident_offset(r, f, "head.weight"), 0, 0}, {r->buf, (uint64_t)dsn_resident_offset(r, f, "head.scales"), 0, 0},
                      {r->buf, (uint64_t)dsn_resident_offset(r, f, "head.biases"), 0, 0}, {x, 0, 0, 0},
                      {y, 0, 0, 0}, {-1, 0, &K, 4}, {-1, 0, &N, 4}};
    uint32_t grid[3] = {ROWS, (uint32_t)N / 8, 1}, tg[3] = {32, 2, 1};
    double ms = 0;
    if (dsn_gpu_run(g, pso, args, 7, grid, tg, 1, NULL, g_err, sizeof g_err) ||
        dsn_gpu_run(g, pso, args, 7, grid, tg, REPEATS, &ms, g_err, sizeof g_err))
        die("head");
    save("globals.head.bf16.x.bin", dsn_gpu_contents(g, x), (size_t)ROWS * K * 2);
    save("globals.head.bf16.y.bin", dsn_gpu_contents(g, y), (size_t)ROWS * N * 2);
    double gb = (double)(w->nbytes + s->nbytes + b->nbytes) / 1e9;
    fprintf(g_cases, "{\"kind\": \"head\", \"file\": \"globals\", \"tensor\": \"head\", \"dtype\": \"bf16\", \"kernel\": \"qmv_affine8_bf16\", "
            "\"rows\": %d, \"N\": %d, \"K\": %d, \"x\": \"globals.head.bf16.x.bin\", \"y\": \"globals.head.bf16.y.bin\", "
            "\"gpu_ms\": %.4f, \"GB_s\": %.0f}\n", ROWS, N, K, ms, gb / (ms / 1e3));
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: dsn_kernels MODEL_DIR METAL_DIR OUT_DIR [LAYER]\n");
        return 2;
    }
    int layer = argc > 4 ? atoi(argv[4]) : 20;
    g_out = argv[3];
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
    snprintf(path, sizeof path, "%s/cases.jsonl", g_out);
    if (!(g_cases = fopen(path, "w"))) {
        snprintf(g_err, sizeof g_err, "%s", path);
        die("open");
    }

    const st_file *f = &b.dense[layer];
    dsn_resident lr;
    if (dsn_resident_load(g, f, &lr, g_err, sizeof g_err)) die("resident");
    char label[16];
    snprintf(label, sizeof label, "L%02d", layer);
    for (int bf16 = 1; bf16 >= 0; bf16--) {
        // every mxfp8 projection in the layer file
        for (int i = 0; i < f->count; i++) {
            const char *n = f->tensors[i].name;
            size_t len = strlen(n);
            if (len < 8 || strcmp(n + len - 7, ".weight") || f->tensors[i].dtype != DT_U32) continue;
            char tensor[256];
            snprintf(tensor, sizeof tensor, "%.*s", (int)(len - 7), n);
            dense_case(f, &lr, label, tensor, bf16);
        }
        expert_case(&b.experts[layer], label, bf16);
    }
    for (int i = 0; i < b.args.n_mtp_layers; i++)
        if (b.mtp_experts[i].mode == DSN_EXPERT_AFFINE) {
            snprintf(label, sizeof label, "M%d", i);
            affine_case(&b.mtp_experts[i], label);
        }
    dsn_resident gr;
    if (dsn_resident_load(g, &b.globals, &gr, g_err, sizeof g_err)) die("resident");
    head_case(&b.globals, &gr);
    fclose(g_cases);
    dsn_resident_free(&lr);
    dsn_resident_free(&gr);
    dsn_gpu_close(g);
    dsn_build_close(&b);
    printf("wrote %s/cases.jsonl\n", g_out);
    return 0;
}
