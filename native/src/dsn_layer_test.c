// Checks one decode step of each layer against a reference dump (smoke/dump_reference.py), stage
// by stage. Every stage takes its inputs from the dump, so a difference points at that stage
// alone:
//   A  hc_attn       the attention-side hc mix of the block's input
//   B  attn.in       hc_pre with the previous layer's ffn_pre, then attn_norm
//   C  hc_post.attn  the streams after attention, from the dump's attention output
//   D  hc_ffn        the ffn-side hc mix
//   E  moe.in        hc_pre with this layer's attention pre, then ffn_norm
//   F  moe           routing ids and weights, the shared expert, the routed experts, their sum
//   G  hc_post.ffn   the block's output
//
// Attention and Engram read sequence state, which the dump saves only after its prefill, so they
// run for that one step: --attn goes through all layers in order (they hand each other the
// compressed KV, indexer keys and chosen positions), and --engram covers the Engram layers.
//
//     dsn_layer_test MODEL_DIR METAL_DIR DUMP_DIR STEP [LAYER...]
//     dsn_layer_test MODEL_DIR METAL_DIR DUMP_DIR --attn | --engram

#include "build.h"
#include "json.h"
#include "gpu.h"
#include "npy.h"
#include "resident.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static char err[512];
static dsn_gpu *g;
static const char *dump_dir;
static int step;

static void die(const char *what) {
    fprintf(stderr, "%s: %s\n", what, err);
    exit(1);
}

static int pso(const char *name) {
    int p = dsn_gpu_pipeline(g, name, err, sizeof err);
    if (p < 0) die("pipeline");
    return p;
}

// ---- dump arrays

static npy_array load_point(int layer, const char *point) {
    char path[4096];
    if (step < 0) snprintf(path, sizeof path, "%s/state/L%02d.%s.npy", dump_dir, layer, point);
    else snprintf(path, sizeof path, "%s/step%03d/L%02d.%s.npy", dump_dir, step, layer, point);
    npy_array a;
    if (npy_load(path, &a, err, sizeof err)) die("dump");
    return a;
}

static uint16_t f32_to_bf16_exact(float f) {  // the dump's floats hold bf16 values exactly
    uint32_t u;
    memcpy(&u, &f, 4);
    return (uint16_t)(u >> 16);
}

static float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static int owned[256], n_owned;

static int track(int b) {
    if (n_owned < 256) owned[n_owned++] = b;
    return b;
}

static void free_owned(void) {
    for (int i = 0; i < n_owned; i++) dsn_gpu_free(g, owned[i]);
    n_owned = 0;
}

static int upload(const npy_array *a, int as_bf16) {
    int b = dsn_gpu_alloc(g, a->count * (as_bf16 ? 2 : 4), err, sizeof err);
    if (b < 0) die("alloc");
    track(b);
    void *p = dsn_gpu_contents(g, b);
    if (as_bf16)
        for (size_t i = 0; i < a->count; i++) ((uint16_t *)p)[i] = f32_to_bf16_exact(((float *)a->data)[i]);
    else memcpy(p, a->data, a->count * 4);
    return b;
}

static int scratch(size_t bytes) {
    int b = dsn_gpu_alloc(g, bytes, err, sizeof err);
    if (b < 0) die("alloc");
    track(b);
    return b;
}

// ---- comparison

typedef struct {
    int n, differ;
    double max_abs, ref_max;
    int max_ulp;
} cmp_t;

static int ordered(uint16_t b) { return b & 0x8000 ? -(int)(b & 0x7FFF) : (int)b; }

static cmp_t compare_bf16(int buf, const npy_array *ref) {
    const uint16_t *p = dsn_gpu_contents(g, buf);
    cmp_t c = {(int)ref->count, 0, 0, 0, 0};
    for (size_t i = 0; i < ref->count; i++) {
        float r = ((float *)ref->data)[i];
        uint16_t rb = f32_to_bf16_exact(r);
        if (p[i] != rb) c.differ++;
        int u = abs(ordered(p[i]) - ordered(rb));
        if (u > c.max_ulp) c.max_ulp = u;
        double d = fabs((double)bf16_to_f32(p[i]) - r);
        if (d > c.max_abs) c.max_abs = d;
        if (fabs(r) > c.ref_max) c.ref_max = fabs(r);
    }
    return c;
}

static cmp_t compare_f32(const float *p, const float *ref, size_t n) {
    cmp_t c = {(int)n, 0, 0, 0, 0};
    for (size_t i = 0; i < n; i++) {
        if (p[i] != ref[i]) c.differ++;
        double d = fabs((double)p[i] - ref[i]);
        if (d > c.max_abs) c.max_abs = d;
        if (fabs(ref[i]) > c.ref_max) c.ref_max = fabs(ref[i]);
    }
    return c;
}

static void report(int layer, const char *stage, cmp_t c) {
    printf("{\"step\": %d, \"layer\": %d, \"stage\": \"%s\", \"n\": %d, \"differ\": %d, \"max_ulp\": %d, \"max_abs\": %.3g, "
           "\"ref_max\": %.3g}\n",
           step, layer, stage, c.n, c.differ, c.max_ulp, c.max_abs, c.ref_max);
}

// ---- dispatch helpers

typedef struct {
    const st_file *f;
    dsn_resident r;
} weights;

static uint64_t woff(const weights *w, const char *name) {
    int64_t o = dsn_resident_offset(&w->r, w->f, name);
    if (o < 0) {
        snprintf(err, sizeof err, "%s: no tensor %s", w->f->path, name);
        die("weights");
    }
    return (uint64_t)o;
}

static void run(dsn_batch *b, int p, const dsn_arg *a, int n, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t tx, uint32_t ty) {
    uint32_t grid[3] = {gx, gy, gz}, tg[3] = {tx, ty, 1};
    // after the arguments, zero row strides for the kernels that take several rows (see engine.c run)
    static const uint32_t one_row[4];
    dsn_arg args[24];
    memcpy(args, a, (size_t)n * sizeof *a);
    args[n] = (dsn_arg){-1, 0, one_row, sizeof one_row};
    if (dsn_batch_dispatch(b, p, args, n + 1, grid, tg, err, sizeof err)) die("dispatch");
}

#define BUF(b) {(b), 0, NULL, 0}
#define AT(b, o) {(b), (o), NULL, 0}
#define VAL(v) {-1, 0, &(v), sizeof(v)}

static void act_quant(dsn_batch *b, int x, int y, uint32_t n) {
    uint32_t nb = n / 32;
    dsn_arg a[] = {BUF(x), BUF(y), VAL(nb)};
    run(b, pso("act_quant_bf16"), a, 3, (nb + 7) / 8, 1, 1, 256, 1);  // a simdgroup per block
}

static void rms_norm(dsn_batch *b, int x, const weights *w, const char *name, int y, uint32_t n, float eps) {
    dsn_arg a[] = {BUF(x), AT(w->r.buf, woff(w, name)), BUF(y), VAL(n), VAL(eps)};
    run(b, pso("rms_norm_bf16"), a, 5, 1, 1, 1, 1024, 1);
}

// an mxfp8 Linear: act_quant on the input, then the quantized matvec (as model.Linear)
static void linear_mxfp8(dsn_batch *b, int x, int xq, const weights *w, const char *name, int y, int32_t K) {
    char wn[256], sn[256];
    snprintf(wn, sizeof wn, "%s.weight", name);
    snprintf(sn, sizeof sn, "%s.scales", name);
    const st_tensor *t = st_find(w->f, wn);
    int32_t N = (int32_t)t->shape[0];
    act_quant(b, x, xq, (uint32_t)K);
    int fast = N % 8 == 0 && K % 256 == 0;
    dsn_arg a[] = {AT(w->r.buf, woff(w, wn)), AT(w->r.buf, woff(w, sn)), BUF(xq), BUF(y), VAL(K), VAL(N)};
    run(b, pso(fast ? "qmv_fast_mxfp8_bf16" : "qmv_mxfp8_bf16"), a, 6, 1, (uint32_t)(N + 7) / 8, 1, 32, 2);
}

static void hc_mix(dsn_batch *b, int x, const weights *w, const char *kind, int out, uint32_t n, float norm_eps, float hc_eps) {
    char fn[64], sc[64], bs[64];
    snprintf(fn, sizeof fn, "hc_%s_fn", kind);
    snprintf(sc, sizeof sc, "hc_%s_scale", kind);
    snprintf(bs, sizeof bs, "hc_%s_base", kind);
    // as the engine runs it: partial sums over 16 chunks, then the Sinkhorn
    static int part = -1;
    if (part < 0) part = dsn_gpu_alloc(g, 16 * 25 * 4, err, sizeof err);
    uint32_t chunks = 16, chunk = (n + chunks - 1) / chunks;
    dsn_arg p[] = {BUF(x), AT(w->r.buf, woff(w, fn)), BUF(part), VAL(n), VAL(chunk)};
    run(b, pso("hc_mix_partial"), p, 5, chunks, 1, 1, 256, 1);
    dsn_arg f[] = {BUF(part), AT(w->r.buf, woff(w, sc)), AT(w->r.buf, woff(w, bs)), BUF(out), VAL(n), VAL(chunks), VAL(norm_eps),
                   VAL(hc_eps)};
    run(b, pso("hc_mix_finish"), f, 8, 1, 1, 1, 32, 1);
}

static void hc_pre(dsn_batch *b, int x, int pre, uint64_t pre_off, int y, uint32_t n) {
    dsn_arg a[] = {BUF(x), AT(pre, pre_off), BUF(y), VAL(n)};
    run(b, pso("hc_pre"), a, 4, (n + 255) / 256, 1, 1, 256, 1);
}

static void hc_post(dsn_batch *b, int h, int residual, int mix, int y, uint32_t n) {
    dsn_arg a[] = {BUF(h), BUF(residual), BUF(mix), BUF(y), VAL(n)};
    run(b, pso("hc_post"), a, 5, (n + 255) / 256, 4, 1, 256, 1);
}

// the dump's pre, post and comb as one [24] mix buffer
static int mix_from_dump(int layer, const char *kind) {
    char p[64];
    int buf = scratch(24 * 4);
    float *m = dsn_gpu_contents(g, buf);
    const char *parts[3] = {"pre", "post", "comb"};
    int at = 0;
    for (int i = 0; i < 3; i++) {
        snprintf(p, sizeof p, "hc_%s.%s", kind, parts[i]);
        npy_array a = load_point(layer, p);
        memcpy(m + at, a.data, a.count * 4);
        at += (int)a.count;
        npy_free(&a);
    }
    return buf;
}

static void check_mix(int layer, const char *stage, int buf, const char *kind) {
    const char *parts[3] = {"pre", "post", "comb"};
    const float *m = dsn_gpu_contents(g, buf);
    int at = 0;
    for (int i = 0; i < 3; i++) {
        char p[64], s[64];
        snprintf(p, sizeof p, "hc_%s.%s", kind, parts[i]);
        snprintf(s, sizeof s, "%s.%s", stage, parts[i]);
        npy_array a = load_point(layer, p);
        report(layer, s, compare_f32(m + at, a.data, a.count));
        at += (int)a.count;
        npy_free(&a);
    }
}

// ---- one layer

static void test_layer(const dsn_build *bd, int layer) {
    const dsn_args *A = &bd->args;
    const uint32_t D = (uint32_t)A->dim, I = (uint32_t)A->moe_inter_dim;
    const float eps = (float)A->norm_eps, hc_eps = (float)A->hc_eps;
    weights w = {&bd->dense[layer], {0}};
    if (dsn_resident_load(g, w.f, &w.r, err, sizeof err)) die("resident");

    npy_array x_in = load_point(layer, "block.x_in"), pre_in = load_point(layer, "block.pre_mix_in");
    npy_array attn_out = load_point(layer, "attn.out"), post_attn = load_point(layer, "hc_post.attn");
    npy_array moe_in = load_point(layer, "moe.in"), moe_out = load_point(layer, "moe.out");
    int bx = upload(&x_in, 1), bpre = upload(&pre_in, 0), battn = upload(&attn_out, 1);
    int bpost_attn = upload(&post_attn, 1), bmoe_in = upload(&moe_in, 1), bmoe_out = upload(&moe_out, 1);
    int mix_attn = mix_from_dump(layer, "attn"), mix_ffn = mix_from_dump(layer, "ffn");

    int mixA = scratch(96), mixF = scratch(96), t1 = scratch(D * 2), attn_in = scratch(D * 2), ffn_in = scratch(D * 2);
    int streams_a = scratch(4 * D * 2), streams_f = scratch(4 * D * 2);

    // A-E and G: the block's own ops
    dsn_batch *b = dsn_batch_begin(g);
    hc_mix(b, bx, &w, "attn", mixA, 4 * D, eps, hc_eps);
    hc_pre(b, bx, bpre, 0, t1, D);
    rms_norm(b, t1, &w, "attn_norm.weight", attn_in, D, eps);
    hc_post(b, battn, bx, mix_attn, streams_a, D);
    hc_mix(b, bpost_attn, &w, "ffn", mixF, 4 * D, eps, hc_eps);
    hc_pre(b, bpost_attn, mix_attn, 0, t1, D);  // pre is the first 4 floats of the mix
    rms_norm(b, t1, &w, "ffn_norm.weight", ffn_in, D, eps);
    hc_post(b, bmoe_out, bpost_attn, mix_ffn, streams_f, D);
    if (dsn_batch_end(b, NULL, err, sizeof err)) die("block");

    check_mix(layer, "A.hc_attn", mixA, "attn");
    npy_array ref = load_point(layer, "attn.in");
    report(layer, "B.attn.in", compare_bf16(attn_in, &ref));
    npy_free(&ref);
    report(layer, "C.hc_post.attn", compare_bf16(streams_a, &post_attn));
    check_mix(layer, "D.hc_ffn", mixF, "ffn");
    report(layer, "E.moe.in", compare_bf16(ffn_in, &moe_in));
    ref = load_point(layer, "hc_post.ffn");
    report(layer, "G.hc_post.ffn", compare_bf16(streams_f, &ref));
    npy_free(&ref);

    // F: the MoE, from the dump's moe.in
    const uint32_t n_exp = (uint32_t)A->n_routed_experts, k = (uint32_t)A->n_activated_experts;
    int logits = scratch(n_exp * 4), ids = scratch(16 * 4), wts = scratch(16 * 4);
    int xq = scratch(D * 2), gs = scratch(I * 2), us = scratch(I * 2), hs = scratch(I * 2), hq = scratch(I * 2);
    int shared_bf = scratch(D * 2);
    float route_scale = (float)A->route_scale, limit = (float)A->swiglu_limit;
    uint32_t zero = 0;
    b = dsn_batch_begin(g);
    {
        dsn_arg a[] = {BUF(bmoe_in), AT(w.r.buf, woff(&w, "ffn.gate.weight")), BUF(logits), VAL(D), VAL(n_exp)};
        run(b, pso("matvec_bf16_bf16_f32"), a, 5, (n_exp + 7) / 8, 1, 1, 256, 1);
        dsn_arg r[] = {BUF(logits), AT(w.r.buf, woff(&w, "ffn.gate.bias")), BUF(ids), BUF(wts), VAL(n_exp), VAL(k), VAL(route_scale)};
        run(b, pso("router_topk"), r, 7, 1, 1, 1, 512, 1);
    }
    linear_mxfp8(b, bmoe_in, xq, &w, "ffn.shared_experts.w1", gs, (int32_t)D);
    linear_mxfp8(b, bmoe_in, xq, &w, "ffn.shared_experts.w3", us, (int32_t)D);
    {
        dsn_arg a[] = {BUF(gs), BUF(us), BUF(wts), BUF(hs), VAL(I), VAL(limit), VAL(zero)};
        run(b, pso("swiglu_bf16"), a, 7, (I + 255) / 256, 1, 1, 256, 1);
    }
    linear_mxfp8(b, hs, hq, &w, "ffn.shared_experts.w2", shared_bf, (int32_t)I);
    if (dsn_batch_end(b, NULL, err, sizeof err)) die("moe shared");

    // routing: the same experts as the dump, with the same weights?
    npy_array rid = load_point(layer, "moe.ids"), rw = load_point(layer, "moe.weights");
    const uint32_t *got_ids = dsn_gpu_contents(g, ids);
    const float *got_w = dsn_gpu_contents(g, wts);
    int same = 0;
    float wd[16];
    for (uint32_t j = 0; j < k; j++) {
        wd[j] = NAN;
        for (uint32_t i = 0; i < k; i++)
            if ((uint32_t)((int32_t *)rid.data)[i] == got_ids[j]) {
                same++;
                wd[j] = got_w[j];
            }
    }
    // weights compared per expert id, in the dump's order
    float ours_in_ref_order[16];
    for (uint32_t i = 0; i < k; i++) {
        ours_in_ref_order[i] = NAN;
        for (uint32_t j = 0; j < k; j++)
            if (got_ids[j] == (uint32_t)((int32_t *)rid.data)[i]) ours_in_ref_order[i] = wd[j];
    }
    printf("{\"step\": %d, \"layer\": %d, \"stage\": \"F.moe.ids\", \"n\": %u, \"same\": %d}\n", step, layer, k, same);
    report(layer, "F.moe.weights", compare_f32(ours_in_ref_order, rw.data, k));
    npy_array rsh = load_point(layer, "moe.shared");
    report(layer, "F.moe.shared", compare_bf16(shared_bf, &rsh));

    // routed experts: the dump's ids and weights, so this stage is checked on its own
    const dsn_expert_file *ef = &bd->experts[layer];
    int slab = scratch(ef->stride * k);
    for (uint32_t i = 0; i < k; i++)
        if (dsn_expert_read(ef, ((int32_t *)rid.data)[i], (char *)dsn_gpu_contents(g, slab) + ef->stride * i)) {
            snprintf(err, sizeof err, "%s", ef->path);
            die("expert read");
        }
    int ref_w = scratch(16 * 4), shared_ref = upload(&rsh, 1);
    memcpy(dsn_gpu_contents(g, ref_w), rw.data, k * 4);
    uint32_t pairs1[16][2], pairs2[16][2];
    for (uint32_t i = 0; i < k; i++) {
        pairs1[i][0] = 0, pairs1[i][1] = i;  // the one input row through slot i
        pairs2[i][0] = i, pairs2[i][1] = i;  // row i through slot i
    }
    int p1 = scratch(sizeof pairs1), p2 = scratch(sizeof pairs2);
    memcpy(dsn_gpu_contents(g, p1), pairs1, sizeof pairs1);
    memcpy(dsn_gpu_contents(g, p2), pairs2, sizeof pairs2);
    int ge = scratch(k * I * 2), ue = scratch(k * I * 2), he = scratch(k * I * 2), oe = scratch(k * D * 2), out = scratch(D * 2);
    b = dsn_batch_begin(g);
    act_quant(b, bmoe_in, xq, D);
    for (int pj = 0; pj < 3; pj++) {
        const dsn_proj *pr = &ef->proj[pj];
        struct {
            uint64_t slot_stride, q_off, s_off;
            int32_t K, N;
            uint32_t slots0;  // every slot in the one slab
        } ga = {ef->stride, pr->q_off, pr->s_off, pr->in, pr->out, UINT32_MAX};
        int fast = pr->out % 8 == 0 && pr->in % 512 == 0;
        int xin = pj < 2 ? xq : he, yout = pj == 0 ? ge : pj == 1 ? ue : oe, pairs = pj < 2 ? p1 : p2;
        if (pj == 2) {
            dsn_arg s[] = {BUF(ge), BUF(ue), BUF(ref_w), BUF(he), VAL(I), VAL(limit), VAL(k)};
            uint32_t one = 1;
            s[6] = (dsn_arg)VAL(one);
            uint32_t grid[3] = {(I + 255) / 256, k, 1}, tg[3] = {256, 1, 1};
            if (dsn_batch_dispatch(b, pso("swiglu_bf16"), s, 7, grid, tg, err, sizeof err)) die("dispatch");
            act_quant(b, he, he, k * I);
        }
        dsn_arg a[] = {BUF(slab), BUF(xin), BUF(yout), BUF(pairs), VAL(ga), BUF(slab)};
        run(b, pso(fast ? "gather_qmv_fast_mxfp4_bf16" : "gather_qmv_mxfp4_bf16"), a, 6, 1, (uint32_t)(pr->out + 7) / 8, k, 32, 2);
    }
    {
        // the experts ran in the router's order
        int at = scratch(k * 4);
        for (uint32_t i = 0; i < k; i++) ((uint32_t *)dsn_gpu_contents(g, at))[i] = i;
        dsn_arg a[] = {BUF(shared_ref), BUF(oe), BUF(out), VAL(D), VAL(k), BUF(at)};
        run(b, pso("moe_sum"), a, 6, (D + 255) / 256, 1, 1, 256, 1);
    }
    if (dsn_batch_end(b, NULL, err, sizeof err)) die("moe routed");
    report(layer, "F.moe.out", compare_bf16(out, &moe_out));

    npy_free(&rid);
    npy_free(&rw);
    npy_free(&rsh);
    npy_free(&x_in);
    npy_free(&pre_in);
    npy_free(&attn_out);
    npy_free(&post_attn);
    npy_free(&moe_in);
    npy_free(&moe_out);
    dsn_gpu_free(g, w.r.buf);
    dsn_resident_free(&w.r);
    free_owned();
}

// ---- attention, all layers in order, one decode step from the dump's saved state.
// Layers hand each other the compressed KV, indexer keys, chosen positions and candidates within
// a step, so they run in order; each still takes its input from the dump's attn.in.

// rope_table in ops.py, in float32 as numpy computes it
static void rope_inv(float *inv, int dim, int original_seq_len, double base, double factor, int beta_fast, int beta_slow) {
    for (int i = 0; i < dim / 2; i++) inv[i] = 1.0f / powf((float)base, (float)(2 * i) / (float)dim);
    if (original_seq_len <= 0) return;
    double cd_fast = dim * log(original_seq_len / (beta_fast * 2 * M_PI)) / (2 * log(base));
    double cd_slow = dim * log(original_seq_len / (beta_slow * 2 * M_PI)) / (2 * log(base));
    int low = (int)fmax(floor(cd_fast), 0), high = (int)fmin(ceil(cd_slow), dim - 1);
    float span = high - low > 0 ? (float)(high - low) : 1e-3f;
    for (int i = 0; i < dim / 2; i++) {
        float ramp = ((float)i - (float)low) / span;
        ramp = ramp < 0 ? 0 : ramp > 1 ? 1 : ramp;
        float smooth = 1 - ramp;
        inv[i] = inv[i] / (float)factor * (1 - smooth) + inv[i] * smooth;
    }
}

static npy_array load_state(int layer, const char *point, int *found) {
    char path[4096];
    snprintf(path, sizeof path, "%s/state/L%02d.%s.npy", dump_dir, layer, point);
    npy_array a = {0};
    FILE *f = fopen(path, "rb");
    *found = f != NULL;
    if (!f) return a;
    fclose(f);
    if (npy_load(path, &a, err, sizeof err)) die("dump");
    return a;
}

#define CAP 1024  // compressed rows a source layer can hold in this test

typedef struct {
    int kv, index_k;  // buffers of CAP rows
    int n, n_index;   // rows used
    int has_tail;
    float tail_kv[512], tail_score[512];
} comp_state;

static void test_attention(const dsn_build *bd) {
    const dsn_args *A = &bd->args;
    const uint32_t D = (uint32_t)A->dim, HD = (uint32_t)A->head_dim, H = (uint32_t)A->n_heads, RD = (uint32_t)A->rope_head_dim;
    const uint32_t QL = (uint32_t)A->q_lora_rank, IH = (uint32_t)A->index_n_heads, IHD = (uint32_t)A->index_head_dim;
    const uint32_t WIN = (uint32_t)A->window_size, TOPK = (uint32_t)A->index_topk, OG = (uint32_t)A->o_groups;
    const float eps = (float)A->norm_eps;
    const float scale = 1.0f / sqrtf((float)HD);

    // the step: the first token after the saved state
    char path[4096];
    snprintf(path, sizeof path, "%s/meta.json", dump_dir);
    FILE *mf = fopen(path, "rb");
    if (!mf) die("meta.json");
    fseek(mf, 0, SEEK_END);
    long ml = ftell(mf);
    fseek(mf, 0, SEEK_SET);
    char *mtext = malloc((size_t)ml + 1);
    mtext[fread(mtext, 1, (size_t)ml, mf)] = 0;
    fclose(mf);
    const char *pp = strstr(mtext, "\"prefill\":");
    const int P = pp ? atoi(pp + 10) : 8;
    free(mtext);

    float inv_base[64], inv_comp[64];
    rope_inv(inv_base, (int)RD, 0, A->rope_theta, A->rope_factor, A->beta_fast, A->beta_slow);
    rope_inv(inv_comp, (int)RD, A->original_seq_len, A->compress_rope_theta, A->rope_factor, A->beta_fast, A->beta_slow);
    int b_inv_base = scratch(64 * 4), b_inv_comp = scratch(64 * 4);
    memcpy(dsn_gpu_contents(g, b_inv_base), inv_base, sizeof inv_base);
    memcpy(dsn_gpu_contents(g, b_inv_comp), inv_comp, sizeof inv_comp);
    n_owned = 0;  // keep these for the whole run

    comp_state comp[DSN_MAX_LAYERS] = {0};
    int is_source[DSN_MAX_LAYERS] = {0}, is_index[DSN_MAX_LAYERS] = {0};
    for (int i = 0; i < A->n_kv_source; i++) is_source[A->kv_source_layers[i]] = 1;
    for (int i = 0; i < A->n_index_source; i++) is_index[A->index_source_layers[i]] = 1;
    for (int s = 0; s < A->n_layers; s++) {
        if (!is_source[s]) continue;
        int found;
        comp[s].kv = dsn_gpu_alloc(g, CAP * HD * 2, err, sizeof err);
        comp[s].index_k = dsn_gpu_alloc(g, CAP * IHD * 2, err, sizeof err);
        npy_array a = load_state(s, "state.comp_kv", &found);
        for (size_t i = 0; i < a.count; i++) ((uint16_t *)dsn_gpu_contents(g, comp[s].kv))[i] = f32_to_bf16_exact(((float *)a.data)[i]);
        comp[s].n = found ? (int)a.shape[0] : 0;
        npy_free(&a);
        a = load_state(s, "state.index_k", &found);
        for (size_t i = 0; i < a.count; i++)
            ((uint16_t *)dsn_gpu_contents(g, comp[s].index_k))[i] = f32_to_bf16_exact(((float *)a.data)[i]);
        comp[s].n_index = found ? (int)a.shape[0] : 0;
        npy_free(&a);
        a = load_state(s, "state.tail_kv", &found);
        if (found) {
            comp[s].has_tail = 1;
            memcpy(comp[s].tail_kv, a.data, HD * 4);
            npy_free(&a);
            a = load_state(s, "state.tail_score", &found);
            memcpy(comp[s].tail_score, a.data, HD * 4);
        }
        npy_free(&a);
    }
    int topk = dsn_gpu_alloc(g, TOPK * 4, err, sizeof err), cand = dsn_gpu_alloc(g, CAP, err, sizeof err);
    int cur_source = -1, cur_index_k = -1;
    step = P;  // the dump's points for this step

    for (int layer = 0; layer < A->n_layers; layer++) {
        const int ratio = A->compress_ratios[layer];
        weights w = {&bd->dense[layer], {0}};
        if (dsn_resident_load(g, w.f, &w.r, err, sizeof err)) die("resident");
        npy_array x_in = load_point(layer, "attn.in"), ref_out = load_point(layer, "attn.out");
        int found;
        step = -1;
        npy_array ring_kv = load_state(layer, "state.ring_kv", &found), ring_pos = load_state(layer, "state.ring_pos", &found);
        step = P;
        int bx = upload(&x_in, 1);
        // the window's rows plus the new token's, which goes last
        int wsrc = scratch((WIN + 1) * HD * 2);
        for (size_t i = 0; i < ring_kv.count; i++) ((uint16_t *)dsn_gpu_contents(g, wsrc))[i] = f32_to_bf16_exact(((float *)ring_kv.data)[i]);
        int wkeys_buf = scratch(WIN * 4);
        int *wk = dsn_gpu_contents(g, wkeys_buf);
        for (uint32_t j = 0; j < WIN; j++) {
            int wpos = P - (int)WIN + 1 + (int)j, slot = ((wpos % (int)WIN) + (int)WIN) % (int)WIN;
            if (wpos >= P) wk[j] = (int)WIN;
            else wk[j] = wpos >= 0 && ((int32_t *)ring_pos.data)[slot] == wpos ? slot : -1;
        }
        int pos_buf = scratch(16);
        int32_t positions[4] = {P, 0, 0, 0};
        memcpy(dsn_gpu_contents(g, pos_buf), positions, sizeof positions);
        const int inv = ratio ? b_inv_comp : b_inv_base;

        int xq = scratch(D * 2), t1 = scratch(QL * 2), qr = scratch(QL * 2), qrq = scratch(QL * 2), q = scratch(H * HD * 2);
        int kvt = scratch(HD * 2), o = scratch(H * HD * 2), oa = scratch(OG * 1024 * 2), oaq = scratch(OG * 1024 * 2);
        int out = scratch(D * 2);
        uint32_t zero = 0, one = 1, per_q = H, per1 = 1;
        dsn_batch *b = dsn_batch_begin(g);
        // qr, q
        linear_mxfp8(b, bx, xq, &w, "attn.wq_a", t1, (int32_t)D);
        rms_norm(b, t1, &w, "attn.q_norm.weight", qr, QL, eps);
        linear_mxfp8(b, qr, qrq, &w, "attn.wq_b", q, (int32_t)QL);
        {
            dsn_arg a[] = {BUF(q), BUF(pos_buf), BUF(inv), VAL(HD), VAL(per_q), VAL(zero)};
            run(b, pso("rope_tail_bf16"), a, 6, 1, H, 1, 32, 1);
        }
        // the new kv row, written into the window source's last row
        linear_mxfp8(b, bx, xq, &w, "attn.wkv", kvt, (int32_t)D);
        {
            dsn_arg a[] = {BUF(kvt), AT(w.r.buf, woff(&w, "attn.kv_norm.weight")), AT(wsrc, WIN * HD * 2), VAL(HD), VAL(eps)};
            run(b, pso("rms_norm_bf16"), a, 5, 1, 1, 1, 1024, 1);
            dsn_arg r[] = {AT(wsrc, WIN * HD * 2), BUF(pos_buf), BUF(inv), VAL(HD), VAL(per1), VAL(zero)};
            run(b, pso("rope_tail_bf16"), r, 6, 1, 1, 1, 32, 1);
            uint32_t nb = HD / 32;
            dsn_arg q8[] = {AT(wsrc, WIN * HD * 2), AT(wsrc, WIN * HD * 2), VAL(nb)};
            run(b, pso("act_quant_bf16"), q8, 3, (nb + 7) / 8, 1, 1, 256, 1);
        }
        if (dsn_batch_end(b, NULL, err, sizeof err)) die("attn proj");

        uint32_t nc = 0;
        if (ratio) {
            if (is_source[layer]) cur_source = layer;
            comp_state *c = &comp[cur_source];
            const int first_group = c->n;
            int have_latent = 0, latent = scratch(HD * 2), new_tail_kv = -1, new_tail_score = -1;
            b = dsn_batch_begin(g);
            if (is_source[layer]) {
                if (ratio == 1) {
                    dsn_arg a[] = {BUF(bx), AT(w.r.buf, woff(&w, "attn.compressor.wkv.weight")), BUF(t1), VAL(D), VAL(HD)};
                    run(b, pso("matvec_bf16_bf16_bf16"), a, 5, (HD + 7) / 8, 1, 1, 256, 1);
                    rms_norm(b, t1, &w, "attn.compressor.norm.weight", latent, HD, eps);
                    have_latent = 1;
                } else {
                    // rows [tail?, new] of kv and score, f32
                    int kvr = scratch(2 * HD * 4), scr = scratch(2 * HD * 4);
                    int at = c->has_tail ? 1 : 0;
                    if (at) {
                        memcpy(dsn_gpu_contents(g, kvr), c->tail_kv, HD * 4);
                        memcpy(dsn_gpu_contents(g, scr), c->tail_score, HD * 4);
                    }
                    dsn_arg a[] = {BUF(bx), AT(w.r.buf, woff(&w, "attn.compressor.wkv.weight")), AT(kvr, at * HD * 4), VAL(D), VAL(HD)};
                    run(b, pso("matvec_bf16_bf16_f32"), a, 5, (HD + 7) / 8, 1, 1, 256, 1);
                    dsn_arg s[] = {BUF(bx), AT(w.r.buf, woff(&w, "attn.compressor.wgate.weight")), AT(scr, at * HD * 4), VAL(D), VAL(HD)};
                    run(b, pso("matvec_bf16_bf16_f32"), s, 5, (HD + 7) / 8, 1, 1, 256, 1);
                    if (at) {
                        int pooled = scratch(HD * 2);
                        dsn_arg p2[] = {BUF(kvr), BUF(scr), BUF(pooled), VAL(HD)};
                        run(b, pso("compress_pool2"), p2, 4, (HD + 255) / 256, 1, 1, 256, 1);
                        rms_norm(b, pooled, &w, "attn.compressor.norm.weight", latent, HD, eps);
                        have_latent = 1;
                        c->has_tail = 0;
                    } else {
                        // the new row becomes the tail, read back after this batch
                        new_tail_kv = kvr;
                        new_tail_score = scr;
                    }
                }
            }
            int32_t gpos[4] = {first_group * ratio, 0, 0, 0};
            int gpos_buf = scratch(16);
            memcpy(dsn_gpu_contents(g, gpos_buf), gpos, sizeof gpos);
            if (is_index[layer]) {
                const uint32_t visible = (uint32_t)((P + 1) / ratio), T = visible;
                if (is_source[layer]) {
                    cur_index_k = cur_source;
                    if (have_latent) {
                        int kk = comp[cur_source].index_k;
                        uint64_t row = (uint64_t)comp[cur_source].n_index * IHD * 2;
                        dsn_arg a[] = {BUF(latent), AT(w.r.buf, woff(&w, "attn.indexer.wk.weight")), BUF(t1), VAL(HD), VAL(IHD)};
                        run(b, pso("matvec_bf16_bf16_bf16"), a, 5, (IHD + 7) / 8, 1, 1, 256, 1);
                        dsn_arg n[] = {BUF(t1), AT(w.r.buf, woff(&w, "attn.indexer.k_norm.weight")), AT(kk, row), VAL(IHD), VAL(eps)};
                        run(b, pso("rms_norm_bf16"), n, 5, 1, 1, 1, 1024, 1);
                        dsn_arg r[] = {AT(kk, row), BUF(gpos_buf), BUF(inv), VAL(IHD), VAL(per1), VAL(zero)};
                        run(b, pso("rope_tail_bf16"), r, 6, 1, 1, 1, 32, 1);
                        uint32_t nb = IHD / 32, blk = 32;
                        dsn_arg f4[] = {AT(kk, row), VAL(nb), VAL(blk), VAL(zero)};
                        run(b, pso("fp4_act_quant_bf16"), f4, 4, 1, 1, 1, 32, 1);
                        comp[cur_source].n_index++;
                    }
                }
                if (T > CAP || (T + A->candidate_block_size - 1) / A->candidate_block_size > (uint32_t)A->candidate_topk_blocks) {
                    snprintf(err, sizeof err, "layer %d: %u compressed positions is more than this test handles", layer, T);
                    die("indexer");
                }
                int qi = scratch(IH * IHD * 2), wts = scratch(IH * 2), sc = scratch(CAP * 4);
                linear_mxfp8(b, qr, qrq, &w, "attn.indexer.wq_b", qi, (int32_t)QL);
                uint32_t per_i = IH, nbq = IH * IHD / 32, blk = 32;
                dsn_arg r[] = {BUF(qi), BUF(pos_buf), BUF(inv), VAL(IHD), VAL(per_i), VAL(zero)};
                run(b, pso("rope_tail_bf16"), r, 6, 1, IH, 1, 32, 1);
                dsn_arg f4[] = {BUF(qi), VAL(nbq), VAL(blk), VAL(zero)};
                run(b, pso("fp4_act_quant_bf16"), f4, 4, (nbq + 63) / 64, 1, 1, 64, 1);
                dsn_arg wp[] = {BUF(bx), AT(w.r.buf, woff(&w, "attn.indexer.weights_proj.weight")), BUF(wts), VAL(D), VAL(IH)};
                run(b, pso("matvec_bf16_bf16_bf16"), wp, 5, (IH + 7) / 8, 1, 1, 256, 1);
                float wscale = (float)(pow(IHD, -0.5) * pow(IH, -0.5));
                dsn_arg ws[] = {BUF(wts), BUF(wts), VAL(wscale), VAL(IH)};
                run(b, pso("scale_bf16"), ws, 4, 1, 1, 1, 32, 1);
                dsn_arg is[] = {BUF(qi), BUF(comp[cur_index_k].index_k), BUF(wts), BUF(sc), VAL(IH), VAL(IHD), VAL(T), VAL(visible)};
                run(b, pso("index_score"), is, 8, T, 1, 1, IH * 32, 1);
                uint32_t mode = layer == A->candidate_source_layer ? 1 : layer > A->candidate_source_layer ? 2 : 0;
                uint32_t cblk = (uint32_t)A->candidate_block_size;
                dsn_arg sel[] = {BUF(sc), BUF(topk), BUF(cand), VAL(T), VAL(visible), VAL(TOPK), VAL(mode), VAL(cblk)};
                run(b, pso("index_select"), sel, 8, 1, 1, 1, 1024, 1);
            }
            if (have_latent) {
                // rope and fp4 the latent in place; it is copied into the next compressed row below
                dsn_arg r1[] = {BUF(latent), BUF(gpos_buf), BUF(inv), VAL(HD), VAL(per1), VAL(zero)};
                run(b, pso("rope_tail_bf16"), r1, 6, 1, 1, 1, 32, 1);
                uint32_t nb = HD / 16, blk = 16;
                dsn_arg f4[] = {BUF(latent), VAL(nb), VAL(blk), VAL(one)};
                run(b, pso("fp4_act_quant_bf16"), f4, 4, 1, 1, 1, 64, 1);
            }
            if (dsn_batch_end(b, NULL, err, sizeof err)) die("attn compress");
            if (have_latent) {
                memcpy((char *)dsn_gpu_contents(g, c->kv) + (size_t)c->n * HD * 2, dsn_gpu_contents(g, latent), HD * 2);
                c->n++;
            }
            if (new_tail_kv >= 0) {
                memcpy(c->tail_kv, dsn_gpu_contents(g, new_tail_kv), HD * 4);
                memcpy(c->tail_score, dsn_gpu_contents(g, new_tail_score), HD * 4);
                c->has_tail = 1;
            }
            nc = TOPK;
            npy_array rt = load_point(layer, "attn.topk");
            const int32_t *ours = dsn_gpu_contents(g, topk);
            int differ = 0;
            for (uint32_t i = 0; i < TOPK; i++) differ += ours[i] != ((int32_t *)rt.data)[i];
            printf("{\"step\": %d, \"layer\": %d, \"stage\": \"attn.topk\", \"n\": %u, \"differ\": %d}\n", P, layer, TOPK, differ);
            npy_free(&rt);
        }

        // the core, then inverse rope, act_quant, wo_a by group, act_quant, wo_b
        // DSN_DEBUG_LAYER=n saves that layer's internals to /tmp/dsn-attn-debug/
        const char *dbg_env = getenv("DSN_DEBUG_LAYER");
        const int debug = dbg_env && atoi(dbg_env) == layer;
        int dbg_core = scratch(H * HD * 2), dbg_oq = scratch(H * HD * 2);
        b = dsn_batch_begin(g);
        {
            int compbuf = ratio ? comp[cur_source].kv : wsrc;
            int ckeys = ratio ? topk : wkeys_buf;
            dsn_arg a[] = {BUF(q), BUF(wsrc), BUF(wkeys_buf), BUF(compbuf), BUF(ckeys), AT(w.r.buf, woff(&w, "attn.attn_sink")),
                           BUF(o), VAL(HD), VAL(WIN), VAL(nc), VAL(scale)};
            run(b, pso("attn_core"), a, 11, H / 2, 1, 1, 1024, 1);  // ATTN_HEADS (2) heads per threadgroup, as in ops.metal
            uint32_t n_o = H * HD;
            dsn_arg c1[] = {BUF(o), BUF(dbg_core), VAL(n_o)};
            run(b, pso("copy_bf16"), c1, 3, (n_o + 255) / 256, 1, 1, 256, 1);
            uint32_t inverse = 1;
            dsn_arg r[] = {BUF(o), BUF(pos_buf), BUF(inv), VAL(HD), VAL(per_q), VAL(inverse)};
            run(b, pso("rope_tail_bf16"), r, 6, 1, H, 1, 32, 1);
            act_quant(b, o, o, H * HD);
            dsn_arg c2[] = {BUF(o), BUF(dbg_oq), VAL(n_o)};
            run(b, pso("copy_bf16"), c2, 3, (n_o + 255) / 256, 1, 1, 256, 1);
            const st_tensor *wt = st_find(w.f, "attn.wo_a.weight");
            const int32_t N = (int32_t)(wt->shape[0] / OG), K = (int32_t)(H * HD / OG);
            for (uint32_t gi = 0; gi < OG; gi++) {
                dsn_arg q8[] = {AT(w.r.buf, woff(&w, "attn.wo_a.weight") + (uint64_t)gi * N * K),
                                AT(w.r.buf, woff(&w, "attn.wo_a.scales") + (uint64_t)gi * N * (K / 32)),
                                AT(o, (uint64_t)gi * K * 2), AT(oa, (uint64_t)gi * N * 2), VAL(K), VAL(N)};
                run(b, pso("qmv_fast_mxfp8_bf16"), q8, 6, 1, (uint32_t)(N + 7) / 8, 1, 32, 2);
            }
            linear_mxfp8(b, oa, oaq, &w, "attn.wo_b", out, (int32_t)(OG * N));
        }
        if (dsn_batch_end(b, NULL, err, sizeof err)) die("attn core");
        report(layer, "attn.out", compare_bf16(out, &ref_out));
        if (debug) {
            const struct {
                const char *name;
                int buf;
                uint64_t off, bytes;
            } parts[] = {
                {"qr", qr, 0, (uint64_t)QL * 2},            {"q", q, 0, (uint64_t)H * HD * 2},
                {"kv", wsrc, (uint64_t)WIN * HD * 2, HD * 2},
                {"core", dbg_core, 0, (uint64_t)H * HD * 2}, {"oq", dbg_oq, 0, (uint64_t)H * HD * 2},
                {"oa", oa, 0, (uint64_t)OG * 1024 * 2},     {"out", out, 0, (uint64_t)D * 2},
                {"wkeys", wkeys_buf, 0, (uint64_t)WIN * 4}, {"topk", topk, 0, (uint64_t)TOPK * 4},
            };
            mkdir("/tmp/dsn-attn-debug", 0755);
            for (size_t i = 0; i < sizeof parts / sizeof parts[0]; i++) {
                char p[256];
                snprintf(p, sizeof p, "/tmp/dsn-attn-debug/L%02d.%s.bin", layer, parts[i].name);
                FILE *f = fopen(p, "wb");
                if (f) {
                    fwrite((char *)dsn_gpu_contents(g, parts[i].buf) + parts[i].off, 1, parts[i].bytes, f);
                    fclose(f);
                }
            }
        }

        npy_free(&x_in);
        npy_free(&ref_out);
        npy_free(&ring_kv);
        npy_free(&ring_pos);
        dsn_gpu_free(g, w.r.buf);
        dsn_resident_free(&w.r);
        free_owned();
    }
}

// ---- Engram, on its layers, for the first step after the saved state

static json_value read_json_file(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        snprintf(err, sizeof err, "%s", path);
        die("open");
    }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *t = malloc((size_t)n);
    size_t got = fread(t, 1, (size_t)n, f);
    fclose(f);
    json_value v;
    if (json_parse(t, got, &v, err, sizeof err)) die(path);
    free(t);
    return v;
}

static void test_engram(const dsn_build *bd) {
    const dsn_args *A = &bd->args;
    const uint32_t D = (uint32_t)A->dim;
    char path[4096];
    snprintf(path, sizeof path, "%s/meta.json", dump_dir);
    json_value meta = read_json_file(path);
    snprintf(path, sizeof path, "%s/engram_hash.json", bd->dir);
    json_value hj = read_json_file(path);
    snprintf(path, sizeof path, "%s/engram_token_map.npy", bd->dir);
    npy_array tmap;
    if (npy_load(path, &tmap, err, sizeof err)) die("token map");
    const int64_t *token_map = tmap.data;

    int64_t P64, n64, heads64, pad64;
    json_get_int(&meta, "prefill", &P64);
    json_get_int(&hj, "max_ngram_size", &n64);
    json_get_int(&hj, "n_heads", &heads64);
    json_get_int(&hj, "pad", &pad64);
    const int P = (int)P64, n = (int)n64, heads = (int)heads64;
    const json_value *tokens = json_get(&meta, "tokens");
    int64_t comp[4096];
    for (int i = 0; i <= P; i++) comp[i] = token_map[(int64_t)tokens->items[i].number];

    // our compressed ids against the reference's history after the prefill
    const json_value *hist_ref = json_get(json_get(&meta, "state"), "compressed_ids");
    int hist_differ = 0;
    for (int i = 0; i < P; i++) hist_differ += (int64_t)hist_ref->items[i].number != comp[i];
    printf("{\"step\": %d, \"layer\": -1, \"stage\": \"engram.compressed_ids\", \"n\": %d, \"differ\": %d}\n", P, P, hist_differ);

    step = P;
    const json_value *mult = json_get(&hj, "multipliers"), *primes = json_get(&hj, "primes"), *offs = json_get(&hj, "offsets");
    for (int li = 0; li < A->n_engram; li++) {
        const int layer = A->engram_layer_ids[li];
        // NgramHasher.__call__ for the one token at position P
        int64_t hist[8];
        int h0 = 0;
        for (int i = P - (n - 1); i < P; i++)
            if (i >= 0) hist[h0++] = comp[i];
        int64_t toks[8];
        int blocked = 0;
        for (int s = 0; s < n; s++) {
            int idx = h0 - s, pos = P - s;
            int64_t src = idx == h0 ? comp[P] : idx >= 0 ? hist[idx] : pad64;
            blocked |= pos < 0 || src == -1;
            toks[s] = blocked ? pad64 : src;
        }
        uint64_t prod[8];
        for (int s = 0; s < n; s++) prod[s] = (uint64_t)toks[s] * (uint64_t)(int64_t)mult->items[li].items[s].number;
        int64_t ids[64];
        uint64_t rolling = prod[0];
        for (int i = 1; i < n; i++) {
            rolling ^= prod[i];
            for (int h = 0; h < heads; h++) {
                int64_t p = (int64_t)primes->items[li].items[i - 1].items[h].number;
                int64_t m = (int64_t)rolling % p;
                if (m < 0) m += p;  // Python's modulo takes the divisor's sign
                ids[(i - 1) * heads + h] = m + (int64_t)offs->items[li].items[(i - 1) * heads + h].number;
            }
        }
        const int n_ids = (n - 1) * heads;

        // rows from the table, then the same ops as Engram.__call__
        const dsn_engram_file *ef = &bd->engram[li];
        int raw = scratch((size_t)n_ids * ef->row_bytes), rows = scratch((size_t)n_ids * 256 * 2);
        for (int r = 0; r < n_ids; r++)
            if (pread(ef->fd, (char *)dsn_gpu_contents(g, raw) + (size_t)r * ef->row_bytes, ef->row_bytes,
                      (off_t)((uint64_t)ids[r] * ef->row_bytes)) != (ssize_t)ef->row_bytes) {
                snprintf(err, sizeof err, "%s row %lld", ef->path, (long long)ids[r]);
                die("engram read");
            }
        weights w = {&bd->dense[layer], {0}};
        if (dsn_resident_load(g, w.f, &w.r, err, sizeof err)) die("resident");
        npy_array h_in = load_point(layer, "engram.in"), ref = load_point(layer, "engram.out");
        int bh = upload(&h_in, 1);
        const uint32_t K = (uint32_t)n_ids * 256;
        int rq = scratch(K * 2), kv = scratch(5 * D * 2), out = scratch(4 * D * 2);
        uint32_t nr = (uint32_t)n_ids, rb = (uint32_t)ef->row_bytes;
        float eps = (float)A->norm_eps, isd = (float)pow(D, -0.5);
        dsn_batch *b = dsn_batch_begin(g);
        dsn_arg dq[] = {BUF(raw), BUF(rows), VAL(nr), VAL(rb)};
        run(b, pso("engram_dequant"), dq, 4, 1, nr, 1, 128, 1);
        linear_mxfp8(b, rows, rq, &w, "engram.wkv", kv, (int32_t)K);
        dsn_arg ga[] = {BUF(bh), BUF(kv), AT(w.r.buf, woff(&w, "engram.q_weight")), AT(w.r.buf, woff(&w, "engram.k_weight")), BUF(out),
                        VAL(D), VAL(eps), VAL(isd)};
        run(b, pso("engram_gate"), ga, 8, 4, 1, 1, 1024, 1);
        if (dsn_batch_end(b, NULL, err, sizeof err)) die("engram");
        report(layer, "engram.out", compare_bf16(out, &ref));
        npy_free(&h_in);
        npy_free(&ref);
        dsn_gpu_free(g, w.r.buf);
        dsn_resident_free(&w.r);
        free_owned();
    }
    npy_free(&tmap);
    json_free(&hj);
    json_free(&meta);
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: dsn_layer_test MODEL_DIR METAL_DIR DUMP_DIR STEP [LAYER...]\n"
                        "       dsn_layer_test MODEL_DIR METAL_DIR DUMP_DIR --attn | --engram\n");
        return 2;
    }
    int attn_mode = !strcmp(argv[4], "--attn"), engram_mode = !strcmp(argv[4], "--engram");
    dump_dir = argv[3];
    step = attn_mode || engram_mode ? -1 : atoi(argv[4]);
    dsn_build bd;
    if (dsn_build_open(&bd, argv[1], err, sizeof err)) die("open");
    if (!(g = dsn_gpu_open(err, sizeof err))) die("gpu");
    const char *libs[] = {"quantized.metal", "ops.metal"};
    for (int i = 0; i < 2; i++) {
        char path[4096];
        snprintf(path, sizeof path, "%s/%s", argv[2], libs[i]);
        if (dsn_gpu_library(g, path, err, sizeof err)) die("library");
    }
    if (attn_mode) test_attention(&bd);
    else if (engram_mode) test_engram(&bd);
    else if (argc > 5)
        for (int i = 5; i < argc; i++) test_layer(&bd, atoi(argv[i]));
    else
        for (int i = 0; i < bd.args.n_layers; i++) test_layer(&bd, i);
    dsn_gpu_close(g);
    dsn_build_close(&bd);
    return 0;
}
