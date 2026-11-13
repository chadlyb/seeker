#include "engine.h"

#include "json.h"
#include "npy.h"
#include "readq.h"
#include "resident.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <dispatch/dispatch.h>

#define WIN_MAX 128
#define COMP_CAP 131072  // compressed rows per source layer: 128K tokens on the ratio-1 layers
#define MAX_K 16        // routed experts per token
#define FW_MAX 32       // rows attention takes at once: a forward's, or a block of a prefill
#define FW_ROWS 8       // tokens in one forward (a verify batch): what the dense rows kernels take
#define MAXP (FW_MAX * MAX_K)  // (row, expert) pairs in one layer of a forward
#define ATTN_HEADS 2    // heads per attn_core threadgroup, as in ops.metal
#define HC_CHUNKS 16   // hc_mix_partial threadgroups
#define GUESS_MAX 1024  // guesses tracked until their layer routes (a prefill makes hundreds per layer)

enum {
    P_QMV8F, P_QMV8, P_G4F, P_G4, P_AFF8, P_ACTQ, P_RMS, P_HCMIX, P_HCPRE, P_HCPOST, P_MV_F32, P_MV_BF16,
    P_ROUTER, P_SWIGLU, P_MOESUM, P_ROPE, P_FP4Q, P_SCALE, P_ISCORE, P_ISEL, P_POOL2, P_ATTN, P_EDQ, P_EGATE,
    P_COPY, P_REP4, P_GQMV8F, P_HCFIN, P_G4F2, P_QMV2F, P_FILL, P_QROWS2, P_QROWS3, P_QROWS4, P_QROWS5, P_QROWS6,
    P_QROWS7, P_QROWS8, P_HCMEAN, P_GA2F, P_GA3F, P_GA2, P_GA3, P_GROWS4F, P_GROWS4, P_QMM8, P_GQMM4, P_ISCOREK, P_NAXQMM8, P_NAXGQMM4, P_ATTSC, P_ATTSM, P_ATTOUT, P_ISCOREM, P_COUNT  // from P_NAXQMM8 on optional (nax.metal)
};
static const char *const pso_names[P_COUNT] = {
    "qmv_fast_mxfp8_bf16", "qmv_mxfp8_bf16", "gather_qmv_fast_mxfp4_bf16", "gather_qmv_mxfp4_bf16", "qmv_affine8_bf16",
    "act_quant_bf16", "rms_norm_bf16", "hc_mix_partial", "hc_pre", "hc_post", "matvec_bf16_bf16_f32", "matvec_bf16_bf16_bf16",
    "router_topk", "swiglu_bf16", "moe_sum", "rope_tail_bf16", "fp4_act_quant_bf16", "scale_bf16", "index_score",
    "index_select", "compress_pool2", "attn_core", "engram_dequant", "engram_gate", "copy_bf16", "repeat4_bf16", "grouped_qmv_fast_mxfp8_bf16", "hc_mix_finish",
    "gather2_qmv_fast_mxfp4_bf16", "qmv2_fast_mxfp8_bf16", "gpu_fill", "qmv_rows2_fast_mxfp8_bf16",
    "qmv_rows3_fast_mxfp8_bf16", "qmv_rows4_fast_mxfp8_bf16", "qmv_rows5_fast_mxfp8_bf16", "qmv_rows6_fast_mxfp8_bf16",
    "qmv_rows7_fast_mxfp8_bf16", "qmv_rows8_fast_mxfp8_bf16", "hc_mean_bf16", "gather_qmv_fast_affine2_bf16",
    "gather_qmv_fast_affine3_bf16", "gather_qmv_affine2_bf16", "gather_qmv_affine3_bf16", "gather_rows4_fast_mxfp4_bf16", "gather_rows4_mxfp4_bf16", "qmm_mxfp8_bf16",
    "gather_qmm_mxfp4_bf16", "index_score_keys", "nax_qmm_mxfp8_bf16", "nax_gather_qmm_mxfp4_bf16", "attn_scores", "attn_softmax", "attn_output",
    "index_score_mma",
};

typedef struct {
    int kv, index_k;  // COMP_CAP rows each
    int rows;         // f32 [2, head_dim] kv, then [2, head_dim] score: the carried tail and the new row
    int n, n_index, has_tail;
    // for dsn_engine_trim: the counts as each row of the last forward found them, and the tail
    // (kv then score, f32 [2, head_dim]) saved at the start of each row that found one
    int at_row[FW_MAX][3];
    int tails;
} comp_t;

struct dsn_engine {
    dsn_build bd;
    dsn_gpu *g;
    int pso[P_COUNT];
    dsn_resident w[DSN_MAX_LAYERS], gw;
    int is_source[DSN_MAX_LAYERS], is_index[DSN_MAX_LAYERS], engram_of[DSN_MAX_LAYERS];
    int inv_base, inv_comp;

    // sequence state
    int ring[DSN_MAX_LAYERS];  // [window + 2 * FW_MAX, head_dim] bf16: the window, a forward's new rows, the rows they replaced
    int32_t ring_pos[DSN_MAX_LAYERS][WIN_MAX];
    comp_t comp[DSN_MAX_LAYERS];
    int64_t *cids;
    size_t n_cids, cap_cids;
    int pos;
    // the last forward, for dsn_engine_trim: its rows, and the positions its new rows' slots held before
    int fw_rows;
    int32_t fw_ring_pos[DSN_MAX_LAYERS][FW_MAX];

    // DSpark's draft layers: each stage's window [window + FW_MAX, head_dim] (seeded rows, then the
    // block's rows), the forward's hidden states, and, from the first draft on, the stages' weights
    // (resident as layers n_layers + j) and every draft expert's record in one slab
    int mring[DSN_MAX_MTP];
    int32_t mring_pos[DSN_MAX_MTP][WIN_MAX];
    int hidden;  // [FW_MAX, 3, dim] bf16: each row's input to the last three layers, mean over the hc streams
    int draft_ready, mslab, main_x, dposb, dkeys, dpairs1, dpairs2, drw2, dat, dh, memb, mbias;
    uint16_t *dkeep;  // for tests: main_x, each stage's output streams and h, after a draft

    // Engram hashing
    int en, eheads;
    int64_t epad, emult[DSN_MAX_ENGRAM][8], eprimes[DSN_MAX_ENGRAM][8][16], eoffs[DSN_MAX_ENGRAM][128];
    uint64_t eraw_stride;  // one row's Engram rows in eraw
    npy_array tmap;

    // working buffers
    int x, s2, mix_a, mix_f, pre0, t1, attn_in, ffn_in, xq, qr, qrq, q, o, oa, oaq, attn_out, latent;
    int qi, wts, score, bscore, topk, cand, posb, gposb, wkeys;  // bscore: the candidate blocks' scores
    int logits, ids, rw, gs, us, hs, hq, shared_bf, ge, ue, he, oe, moe_out, pairs1, pairs2;
    int eraw, erows, erq, ekv, head_x, head_out, keepb, hcpart;

    // the expert cache: fixed-size slots, least recently used first out, over two slabs since
    // Metal caps one buffer's size. Slots below slots0 are in slab[0], the rest in slab[1].
    int slab[2], n_slots, slots0;
    int cur_source, cur_index_k;  // within a step: the latest compressing source layer, and indexer-key owner
    int probe_source, probe_index_k;  // the same, for the probe's dry passes
    uint64_t slot_stride, tick;
    int32_t *slot_of;   // [n_layers * n_routed] -> slot or -1
    int32_t *slot_key;  // slot -> key or -1
    uint64_t *slot_used;
    uint64_t pin_tick;             // slots used at or after this tick belong to the layer being routed
    uint64_t *slot_guess;          // the tick a guess read this slot, until it is used; 0 otherwise
    dsn_readq *rq;                 // expert reads, one id per slot
    // the mirror (dsn_engine_opts.mirror_dir): each layer's expert file on it, or -1, and the byte
    // of a record where its part from the mirror starts
    int mirror_fd[DSN_MAX_LAYERS];
    uint64_t mirror_split[DSN_MAX_LAYERS];
    // guesses started and not yet judged: the slot and key of each, judged when the key's layer routes
    int32_t guess_slot[GUESS_MAX], guess_key[GUESS_MAX];
    int n_guess;
    int spec_k, pred, plogits, pw, rw2;  // guesses per layer; their ids, scores, weights; reordered routing weights
    int moe_at;                          // per layer: the row each of the router's experts ran as
    uint32_t fill_iters;                 // filler work per pass while waiting for reads; 0 for none
    int nowait, nowait_max;              // the no-wait mode (dsn_engine_opts)
    // the provisional-routing probe (dsn_engine_opts.probe): its buffers, how many layers ahead it
    // runs, and for each layer whose routing it has guessed, how far ahead (0 for none)
    int probe_depth, probe_always, probe_full, probe_for[DSN_MAX_LAYERS], probe_topk, probe_cand;
    // probes at layers that didn't wait: marks the CPU hasn't seen passed yet, and the layers they guess
    uint64_t pend_mark[DSN_MAX_LAYERS];
    int pend_t[DSN_MAX_LAYERS], n_pend;
    int probe, probe_rows, probe_xq, probe_at, probe_moe, probe_x, probe_s2, probe_mix, probe_logits, probe_ids, probe_w;
    double nowait_mass;
    int index_mode;                      // DSN_INDEX: 1 old (index_score), 2 keys (index_score_keys), 3 mma (index_score_mma); 0: by attn_mma
    int pf_rows;                         // rows of one prefill chunk: 2048, or DSN_PF_ROWS up to PF_CAP
    int pf_span;                         // rows of one prefill span, each layer running over all of them: 8192, or DSN_PF_SPAN
    int pf_votes;                        // rows that must guess an expert before prefill reads it ahead: 3, or DSN_PF_VOTES
    int pf_cold;                         // prefill leaves the records it read at the cold end of the cache; DSN_PF_COLD=0 turns it off
    int pf_new[1024], n_pf_new;          // the slots this prefill layer read into
    uint16_t pf_vote[1024];              // the next layer's guesses so far, by expert
    int fill_sink;

    uint16_t *keep;
    uint16_t *keep_routes;  // dsn_engine_keep_routes: each layer's routed experts, one row
    // prefill (dsn_engine_prefill), for up to pf_cap rows, allocated at its first call: every row's
    // streams, ffn mixes, top-k and candidate mask between layers, and the MoE's buffers over all rows
    // Values the CPU writes for the GPU while encoding a forward (positions, window keys, group
    // positions, Engram rows) sit in half `half` of their buffers: decoding always uses half 0;
    // prefill alternates, so it can encode a block while the GPU still runs the one before.
    int half;
    int win_floor;  // window positions below this are invisible to attention (a prefill's bounded replay)
    int pf_cap, px, ps2, pmixf, ptopk, pcand, pffn, pxq, pids, prw, pgs, pus, phs, phq, psh, pge, pue, phe, poe, pmo, prw2, pat, pgroups;
    int ptiles, pxr, pyr, prefill_fast;  // prefill_fast: the MoE through matmuls (dsn_engine_opts.prefill_fast)
    int attn_mma, ascore, aprob, adenom;  // attention on the matrix units: scores, probabilities, denominators (one row)
    int pmixa, pai, pao, pt1, plog, phcpart;  // attention mixes, attention's input and output, scratch, router logits, hc partials
    // prefill_fast: attention's projections over all rows (pf_attn_pre, pf_attn_post), which attention()
    // then skips (attn_split): wq_a, wkv, the kv rows, the q rows as qrq, q (then the core's output),
    // wo_a's output, positions
    int attn_split, pqa, pkv, pkn, pqr, pq, poa, pposb;
    int pf_ahead, pnlog, pnids, pnrw;  // prefill_ahead: the next layer's router on each routed stretch (logits, ids, weights)
    dsn_engine_stats st;
    char err[512];
    int bad;
};

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec / 1e9;
}

static int fail(dsn_engine *e, const char *fmt, ...) {
    if (!e->bad) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(e->err, sizeof e->err, fmt, ap);
        va_end(ap);
    }
    e->bad = 1;
    return -1;
}

static int alloc(dsn_engine *e, size_t bytes) {
    char m[256];
    int b = dsn_gpu_alloc(e->g, bytes, m, sizeof m);
    if (b < 0) fail(e, "%s", m);
    return b;
}

#define C(b) dsn_gpu_contents(e->g, (b))
#define BUF(b) {(b), 0, NULL, 0}
#define AT(b, o) {(b), (uint64_t)(o), NULL, 0}
#define VAL(v) {-1, 0, &(v), sizeof(v)}
#define LABEL(s) dsn_gpu_profile_label(e->g, (s))

static void run(dsn_engine *e, dsn_batch *b, int p, const dsn_arg *a, int n, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t tx,
                uint32_t ty) {
    if (e->bad || !gx || !gy || !gz) return;
    uint32_t grid[3] = {gx, gy, gz}, tg[3] = {tx, ty, 1};
    char m[256];
    // after the arguments, a uint4 of zeros: the row strides of the kernels that take several rows
    // (hc mixes, matvec, router, moe_sum) as one row; kernels without it ignore it
    static const uint32_t one_row[4];
    dsn_arg args[24];
    if (n >= 24) {
        fail(e, "%s: %d arguments", pso_names[p], n);
        return;
    }
    memcpy(args, a, (size_t)n * sizeof *a);
    args[n] = (dsn_arg){-1, 0, one_row, sizeof one_row};
    if (dsn_batch_dispatch(b, e->pso[p], args, n + 1, grid, tg, m, sizeof m)) fail(e, "%s: %s", pso_names[p], m);
}

static int end_batch(dsn_engine *e, dsn_batch *b) {
    char m[256];
    double t = now_s();
    int rc = dsn_batch_end(b, NULL, m, sizeof m);
    e->st.gpu_wait_s += now_s() - t;
    e->st.gpu_syncs++;
    if (rc) return fail(e, "%s", m);
    return e->bad ? -1 : 0;
}

// layer n_layers + j is draft stage j
static const st_file *dfile(const dsn_engine *e, int layer) {
    return layer < e->bd.args.n_layers ? &e->bd.dense[layer] : &e->bd.mtp[layer - e->bd.args.n_layers];
}

static uint64_t woff(dsn_engine *e, int layer, const char *name) {
    const st_file *f = layer < 0 ? &e->bd.globals : dfile(e, layer);
    const dsn_resident *r = layer < 0 ? &e->gw : &e->w[layer];
    int64_t o = dsn_resident_offset(r, f, name);
    if (o < 0) fail(e, "%s: no tensor %s", f->path, name);
    return o < 0 ? 0 : (uint64_t)o;
}

static int wbuf(dsn_engine *e, int layer) { return layer < 0 ? e->gw.buf : e->w[layer].buf; }

// ---- op helpers, each encoding into a batch

static void act_quant(dsn_engine *e, dsn_batch *b, int x, uint64_t xo, int y, uint64_t yo, uint32_t n) {
    uint32_t nb = n / 32;
    dsn_arg a[] = {AT(x, xo), AT(y, yo), VAL(nb)};
    run(e, b, P_ACTQ, a, 3, (nb + 7) / 8, 1, 1, 256, 1);  // a simdgroup per block
}

static void rms_norm(dsn_engine *e, dsn_batch *b, int x, uint64_t xo, int layer, const char *wname, int y, uint64_t yo, uint32_t n) {
    float eps = (float)e->bd.args.norm_eps;
    dsn_arg a[] = {AT(x, xo), AT(wbuf(e, layer), woff(e, layer, wname)), AT(y, yo), VAL(n), VAL(eps)};
    run(e, b, P_RMS, a, 5, 1, 1, 1, 1024, 1);
}

// an mxfp8 matvec on an input already fp8 fake-quantized (xq)
static void qmv8(dsn_engine *e, dsn_batch *b, int xq, uint64_t xo, int layer, const char *name, int y, uint64_t yo, int32_t K) {
    char wn[160], sn[160];
    snprintf(wn, sizeof wn, "%s.weight", name);
    snprintf(sn, sizeof sn, "%s.scales", name);
    const st_tensor *t = st_find(dfile(e, layer), wn);
    if (!t) {
        fail(e, "no tensor %s", wn);
        return;
    }
    int32_t N = (int32_t)t->shape[0];
    int fast = N % 8 == 0 && K % 256 == 0;
    dsn_arg a[] = {AT(wbuf(e, layer), woff(e, layer, wn)), AT(wbuf(e, layer), woff(e, layer, sn)), AT(xq, xo), AT(y, yo), VAL(K), VAL(N)};
    run(e, b, fast ? P_QMV8F : P_QMV8, a, 6, 1, (uint32_t)(N + 7) / 8, 1, 32, 2);
}

// two mxfp8 projections of the same quantized input in one dispatch, when both take the fast
// kernel; otherwise one after the other. The same values either way.
static void qmv8_pair(dsn_engine *e, dsn_batch *b, int xq, uint64_t xo, int layer, const char *name0, int y0, uint64_t yo0, const char *name1,
                      int y1, uint64_t yo1, int32_t K) {
    char w0[160], s0[160], w1[160], s1[160];
    snprintf(w0, sizeof w0, "%s.weight", name0);
    snprintf(s0, sizeof s0, "%s.scales", name0);
    snprintf(w1, sizeof w1, "%s.weight", name1);
    snprintf(s1, sizeof s1, "%s.scales", name1);
    const st_tensor *t0 = st_find(dfile(e, layer), w0), *t1 = st_find(dfile(e, layer), w1);
    if (!t0 || !t1) {
        fail(e, "no tensor %s or %s", w0, w1);
        return;
    }
    const int32_t N0 = (int32_t)t0->shape[0], N1 = (int32_t)t1->shape[0];
    if (N0 % 8 || N1 % 8 || K % 256) {
        qmv8(e, b, xq, xo, layer, name0, y0, yo0, K);
        qmv8(e, b, xq, xo, layer, name1, y1, yo1, K);
        return;
    }
    const int wb = wbuf(e, layer);
    dsn_arg a[] = {AT(wb, woff(e, layer, w0)), AT(wb, woff(e, layer, s0)), AT(wb, woff(e, layer, w1)), AT(wb, woff(e, layer, s1)),
                   AT(xq, xo), AT(y0, yo0), AT(y1, yo1), VAL(K), VAL(N0), VAL(N1)};
    run(e, b, P_QMV2F, a, 10, 1, (uint32_t)((N0 > N1 ? N0 : N1) + 7) / 8, 2, 32, 2);
}

// model.Linear for mxfp8 weights: fp8 fake-quant of the input, then the matvec. Projections that
// share an input quantize it once and call qmv8 directly.
static void linear8(dsn_engine *e, dsn_batch *b, int x, uint64_t xo, int xq, int layer, const char *name, int y, uint64_t yo,
                    int32_t K) {
    act_quant(e, b, x, xo, xq, 0, (uint32_t)K);
    qmv8(e, b, xq, 0, layer, name, y, yo, K);
}

// an mxfp8 matvec on L quantized rows, xq [L, K] into y [L, N], every row bit-identical to qmv8 on
// it alone: the rows kernel (weights read once) from 1,024 outputs up, below that the one-row
// kernel over a grid of rows, which has more threadgroups
static void qmv8_rows_at(dsn_engine *e, dsn_batch *b, int xq, uint64_t xo, int layer, const char *name, int y, uint64_t yo, int32_t K,
                         int L) {
    if (L == 1) {
        qmv8(e, b, xq, xo, layer, name, y, yo, K);
        return;
    }
    char wn[160], sn[160];
    snprintf(wn, sizeof wn, "%s.weight", name);
    snprintf(sn, sizeof sn, "%s.scales", name);
    const st_tensor *t = st_find(dfile(e, layer), wn);
    if (!t) {
        fail(e, "no tensor %s", wn);
        return;
    }
    int32_t N = (int32_t)t->shape[0];
    int fast = N % 8 == 0 && K % 256 == 0;
    dsn_arg a[] = {AT(wbuf(e, layer), woff(e, layer, wn)), AT(wbuf(e, layer), woff(e, layer, sn)), AT(xq, xo), AT(y, yo), VAL(K), VAL(N)};
    if (fast && N >= 1024) run(e, b, P_QROWS2 + (L - 2), a, 6, 1, (uint32_t)(N + 7) / 8, 1, 32, 2);
    else run(e, b, fast ? P_QMV8F : P_QMV8, a, 6, (uint32_t)L, (uint32_t)(N + 7) / 8, 1, 32, 2);
}

static void qmv8_rows(dsn_engine *e, dsn_batch *b, int xq, int layer, const char *name, int y, uint64_t yo, int32_t K, int L) {
    qmv8_rows_at(e, b, xq, 0, layer, name, y, yo, K, L);
}

// rms_norm on L rows of n, x [L, n] into y [L, n]: the kernel takes a row per threadgroup
static void rms_rows(dsn_engine *e, dsn_batch *b, int x, uint64_t xo, int layer, const char *wname, int y, uint64_t yo, uint32_t n, int L) {
    float eps = (float)e->bd.args.norm_eps;
    dsn_arg a[] = {AT(x, xo), AT(wbuf(e, layer), woff(e, layer, wname)), AT(y, yo), VAL(n), VAL(eps)};
    run(e, b, P_RMS, a, 5, (uint32_t)L, 1, 1, 1024, 1);
}

static void matvec(dsn_engine *e, dsn_batch *b, int f32_out, int x, uint64_t xo, int layer, const char *wname, int y, uint64_t yo,
                   uint32_t K, uint32_t N) {
    dsn_arg a[] = {AT(x, xo), AT(wbuf(e, layer), woff(e, layer, wname)), AT(y, yo), VAL(K), VAL(N)};
    run(e, b, f32_out ? P_MV_F32 : P_MV_BF16, a, 5, (N + 7) / 8, 1, 1, 256, 1);
}

static void rope(dsn_engine *e, dsn_batch *b, int x, uint64_t xo, uint32_t rows, uint32_t dim, int posb, uint64_t po, int inv,
                 uint32_t per, uint32_t inverse) {
    dsn_arg a[] = {AT(x, xo), AT(posb, po), BUF(inv), VAL(dim), VAL(per), VAL(inverse)};
    run(e, b, P_ROPE, a, 6, 1, rows, 1, 32, 1);
}

static void fp4q(dsn_engine *e, dsn_batch *b, int x, uint64_t xo, uint32_t n, uint32_t block, uint32_t e4m3) {
    uint32_t nb = n / block;
    dsn_arg a[] = {AT(x, xo), VAL(nb), VAL(block), VAL(e4m3)};
    run(e, b, P_FP4Q, a, 4, (nb + 63) / 64, 1, 1, 64, 1);
}

static void copy(dsn_engine *e, dsn_batch *b, int x, uint64_t xo, int y, uint64_t yo, uint32_t n) {
    dsn_arg a[] = {AT(x, xo), AT(y, yo), VAL(n)};
    run(e, b, P_COPY, a, 3, (n + 255) / 256, 1, 1, 256, 1);
}

static void hc_mix(dsn_engine *e, dsn_batch *b, int x, uint64_t xo, int layer, const char *kind, int out, uint64_t oo) {
    const dsn_args *A = &e->bd.args;
    char fn[32], sc[32], bs[32];
    snprintf(fn, sizeof fn, "hc_%s_fn", kind);
    snprintf(sc, sizeof sc, "hc_%s_scale", kind);
    snprintf(bs, sizeof bs, "hc_%s_base", kind);
    uint32_t n = 4 * (uint32_t)A->dim, chunks = HC_CHUNKS, chunk = (n + chunks - 1) / chunks;
    float norm_eps = (float)A->norm_eps, hc_eps = (float)A->hc_eps;
    int wb = wbuf(e, layer);
    dsn_arg p[] = {AT(x, xo), AT(wb, woff(e, layer, fn)), BUF(e->hcpart), VAL(n), VAL(chunk)};
    run(e, b, P_HCMIX, p, 5, chunks, 1, 1, 256, 1);
    dsn_arg f[] = {BUF(e->hcpart), AT(wb, woff(e, layer, sc)), AT(wb, woff(e, layer, bs)), AT(out, oo), VAL(n), VAL(chunks),
                   VAL(norm_eps), VAL(hc_eps)};
    run(e, b, P_HCFIN, f, 8, 1, 1, 1, 32, 1);
}

static void hc_pre(dsn_engine *e, dsn_batch *b, int x, uint64_t xo, int pre, uint64_t po, int y, uint64_t yo) {
    uint32_t n = (uint32_t)e->bd.args.dim;
    dsn_arg a[] = {AT(x, xo), AT(pre, po), AT(y, yo), VAL(n)};
    run(e, b, P_HCPRE, a, 4, (n + 255) / 256, 1, 1, 256, 1);
}

static void hc_post(dsn_engine *e, dsn_batch *b, int h, uint64_t ho, int residual, uint64_t ro, int mix, uint64_t mo, int y, uint64_t yo) {
    uint32_t n = (uint32_t)e->bd.args.dim;
    dsn_arg a[] = {AT(h, ho), AT(residual, ro), AT(mix, mo), AT(y, yo), VAL(n)};
    run(e, b, P_HCPOST, a, 5, (n + 255) / 256, 4, 1, 256, 1);
}

// ---- the same ops on `rows` rows in one dispatch each (prefill): row i of each operand starts its
// stride (in bytes) after row i - 1's. Each row's arithmetic is the one-row op's.

static void hc_mix_rows(dsn_engine *e, dsn_batch *b, int x, uint64_t xo, uint64_t xs, int layer, const char *kind, int out, uint64_t oo,
                        uint64_t os, int part, int rows) {
    const dsn_args *A = &e->bd.args;
    char fn[32], sc[32], bs[32];
    snprintf(fn, sizeof fn, "hc_%s_fn", kind);
    snprintf(sc, sizeof sc, "hc_%s_scale", kind);
    snprintf(bs, sizeof bs, "hc_%s_base", kind);
    uint32_t n = 4 * (uint32_t)A->dim, chunks = HC_CHUNKS, chunk = (n + chunks - 1) / chunks;
    float norm_eps = (float)A->norm_eps, hc_eps = (float)A->hc_eps;
    int wb = wbuf(e, layer);
    const uint32_t rp[4] = {(uint32_t)(xs / 2), chunks * 25, 0, 0}, rf[4] = {chunks * 25, (uint32_t)(os / 4), 0, 0};
    dsn_arg p[] = {AT(x, xo), AT(wb, woff(e, layer, fn)), BUF(part), VAL(n), VAL(chunk), VAL(rp)};
    run(e, b, P_HCMIX, p, 6, chunks * (uint32_t)rows, 1, 1, 256, 1);
    dsn_arg f[] = {BUF(part), AT(wb, woff(e, layer, sc)), AT(wb, woff(e, layer, bs)), AT(out, oo), VAL(n), VAL(chunks), VAL(norm_eps), VAL(hc_eps), VAL(rf)};
    run(e, b, P_HCFIN, f, 9, (uint32_t)rows, 1, 1, 32, 1);
}

static void hc_pre_rows(dsn_engine *e, dsn_batch *b, int x, uint64_t xo, uint64_t xs, int pre, uint64_t po, uint64_t ps, int y, uint64_t yo,
                        uint64_t ys, int rows) {
    uint32_t n = (uint32_t)e->bd.args.dim;
    const uint32_t rs[4] = {(uint32_t)(xs / 2), (uint32_t)(ps / 4), (uint32_t)(ys / 2), 0};
    dsn_arg a[] = {AT(x, xo), AT(pre, po), AT(y, yo), VAL(n), VAL(rs)};
    run(e, b, P_HCPRE, a, 5, (n + 255) / 256, 1, (uint32_t)rows, 256, 1);
}

// residual and y share their row stride rs
static void hc_post_rows(dsn_engine *e, dsn_batch *b, int h, uint64_t ho, uint64_t hs, int residual, uint64_t ro, uint64_t rs_, int mix,
                         uint64_t mo, uint64_t ms, int y, uint64_t yo, int rows) {
    uint32_t n = (uint32_t)e->bd.args.dim;
    const uint32_t rs[4] = {(uint32_t)(hs / 2), (uint32_t)(rs_ / 2), (uint32_t)(ms / 4), 0};
    dsn_arg a[] = {AT(h, ho), AT(residual, ro), AT(mix, mo), AT(y, yo), VAL(n), VAL(rs)};
    run(e, b, P_HCPOST, a, 6, (n + 255) / 256, 4, (uint32_t)rows, 256, 1);
}

// the router on `rows` rows of x (bf16 [rows, dim], row stride xs): logits (f32, n_exp each) into
// lg, the picks into ids and rw (MAX_K each), from their row ro
static void router_rows(dsn_engine *e, dsn_batch *b, int layer, int x, uint64_t xo, uint64_t xs, int lg, int ids, int rw, int ro, int rows) {
    const dsn_args *A = &e->bd.args;
    const uint32_t D = (uint32_t)A->dim, n_exp = (uint32_t)A->n_routed_experts, k = (uint32_t)A->n_activated_experts;
    const float route_scale = (float)A->route_scale;
    const int wb = wbuf(e, layer);
    const uint32_t rm[4] = {(uint32_t)(xs / 2), n_exp, 0, 0}, rt[4] = {n_exp, MAX_K, 0, 0};
    dsn_arg m[] = {AT(x, xo), AT(wb, woff(e, layer, "ffn.gate.weight")), AT(lg, (uint64_t)ro * n_exp * 4), VAL(D), VAL(n_exp), VAL(rm)};
    run(e, b, P_MV_F32, m, 6, (n_exp + 7) / 8 * (uint32_t)rows, 1, 1, 256, 1);
    dsn_arg r[] = {AT(lg, (uint64_t)ro * n_exp * 4), AT(wb, woff(e, layer, "ffn.gate.bias")), AT(ids, (uint64_t)ro * MAX_K * 4),
                   AT(rw, (uint64_t)ro * MAX_K * 4), VAL(n_exp), VAL(k), VAL(route_scale), VAL(rt)};
    run(e, b, P_ROUTER, r, 8, (uint32_t)rows, 1, 1, 512, 1);
}

// ---- the expert cache: slots in two slabs, least recently used first out. A slot whose record is
// still being read is busy in the read queue.

static char *slot_ptr(dsn_engine *e, int s) {
    return s < e->slots0 ? (char *)C(e->slab[0]) + e->slot_stride * (uint64_t)s
                         : (char *)C(e->slab[1]) + e->slot_stride * (uint64_t)(s - e->slots0);
}

// whether slot s has no read in flight, without waiting: for a mapped slot, that it holds a whole
// record
static int slot_ready(dsn_engine *e, int s) { return !dsn_readq_busy(e->rq, s); }

// a guess made while routing one layer is for the next: it is protected until that layer has routed
static int guess_fresh(const dsn_engine *e, int s) { return e->slot_guess[s] && e->slot_guess[s] + 1 >= e->tick; }

// a slot for key: an empty one, else the least recently used one, not pinned (used this layer),
// not being read, and not a fresh guess
static int claim_slot(dsn_engine *e, int key) {
    int s = -1;
    uint64_t best = UINT64_MAX;
    for (int i = 0; i < e->n_slots; i++) {
        // an empty slot goes before any record, however cold
        const uint64_t age = e->slot_key[i] < 0 ? 0 : e->slot_used[i] + 1;
        if (age < best && e->slot_used[i] < e->pin_tick && !guess_fresh(e, i) && slot_ready(e, i)) {
            best = age;
            s = i;
        }
    }
    if (s < 0) {
        fail(e, "no free expert slot: the cache is too small");
        return -1;
    }
    if (e->slot_key[s] >= 0) e->slot_of[e->slot_key[s]] = -1;
    e->slot_key[s] = key;
    e->slot_of[key] = s;
    e->slot_used[s] = e->tick;
    e->slot_guess[s] = 0;
    return s;
}

// starts reading an expert's record into slot s, as a demand read or a guess (READQ_*)
static void start_read(dsn_engine *e, int layer, int expert, int s, int level) {
    const dsn_expert_file *f = &e->bd.experts[layer];
    dsn_readq_start(e->rq, s, f->fd, e->mirror_fd[layer], (uint64_t)expert * f->stride, f->stride,
                    e->mirror_split[layer], slot_ptr(e, s), level);
}

// waits until slot s's record is in memory; a guess still queued moves up to the demand reads
static void wait_slot(dsn_engine *e, int s) {
    if (slot_ready(e, s)) return;
    double t = now_s();
    dsn_readq_promote(e->rq, s);
    // with filler on, the GPU runs short busy work until the read lands, so it keeps its clock
    if (e->fill_iters) dsn_gpu_fill_start(e->g, e->pso[P_FILL], e->fill_sink, e->fill_iters);
    while (!slot_ready(e, s)) {
    }
    if (e->fill_iters) dsn_gpu_fill_stop(e->g);
    e->st.read_s += now_s() - t;
}

// starts reads for guessed experts of a layer, unless cached or already being read. A guess goes
// in cold, as the least recently used slot, so a wrong one is evicted first and displaces nothing
// that was used; a hit makes it recent like any other. Guesses are read behind demand reads. A
// guess for the layer `ahead` layers on stays protected until that layer has routed.
static void speculate(dsn_engine *e, int layer, int ahead, const uint32_t *ids, int n) {
    for (int i = 0; i < n; i++) {
        if (ids[i] >= (uint32_t)e->bd.args.n_routed_experts) continue;  // a router on garbage can return -1
        const int key = layer * e->bd.args.n_routed_experts + (int)ids[i];
        if (e->slot_of[key] >= 0) continue;
        int s = claim_slot(e, key);
        if (s < 0) return;
        e->slot_used[s] = 0;
        e->slot_guess[s] = e->tick + (uint64_t)ahead - 1;
        start_read(e, layer, (int)ids[i], s, READQ_GUESS);
        if (e->n_guess < GUESS_MAX) e->guess_slot[e->n_guess] = s, e->guess_key[e->n_guess++] = key;
        e->st.spec_reads++;
    }
}

// once a layer has routed: its guesses it didn't route to drop their unread chunks, and a slot
// left part-read is emptied (it stays busy until its chunks in flight land, so nobody claims it
// sooner). Guesses for later layers are kept.
static void judge_guesses(dsn_engine *e, int layer) {
    const int n_exp = e->bd.args.n_routed_experts;
    int kept = 0;
    for (int i = 0; i < e->n_guess; i++) {
        const int s = e->guess_slot[i], key = e->guess_key[i];
        if (key / n_exp > layer) {
            e->guess_slot[kept] = s, e->guess_key[kept++] = key;
            continue;
        }
        if (e->slot_key[s] != key || !e->slot_guess[s] || !dsn_readq_cancel(e->rq, s)) continue;
        e->slot_of[key] = -1;
        e->slot_key[s] = -1;
        e->slot_used[s] = 0;
        e->slot_guess[s] = 0;
        e->st.spec_dropped++;
    }
    e->n_guess = kept;
}

// ---- Engram

// the hashed Engram ids for the token whose compressed id is cids[P]
static void engram_ids(dsn_engine *e, int li, int P, int64_t *ids) {
    // NgramHasher.__call__ for the token just appended to cids
    const int n = e->en;
    int64_t toks[8];
    int blocked = 0;
    for (int s = 0; s < n; s++) {
        int idx = P - s;
        int64_t src = idx >= 0 ? e->cids[idx] : e->epad;
        blocked |= idx < 0 || src == -1;
        toks[s] = blocked ? e->epad : src;
    }
    uint64_t rolling = (uint64_t)toks[0] * (uint64_t)e->emult[li][0];
    for (int i = 1; i < n; i++) {
        rolling ^= (uint64_t)toks[i] * (uint64_t)e->emult[li][i];
        for (int h = 0; h < e->eheads; h++) {
            int64_t p = e->eprimes[li][i - 1][h];
            int64_t m = (int64_t)rolling % p;
            if (m < 0) m += p;  // Python's modulo takes the divisor's sign
            ids[(i - 1) * e->eheads + h] = m + e->eoffs[li][(i - 1) * e->eheads + h];
        }
    }
}

// The Engram rows of the L tokens from cids[P0] on: every row of every Engram layer, read at once,
// in parallel, into eraw row r (of half e->half) for token P0 + r. Its history is the compressed ids up to and
// including that token.
static int read_engram_rows(dsn_engine *e, int P0, int L) {
    const dsn_args *A = &e->bd.args;
    const int n_ids = (e->en - 1) * e->eheads, per = n_ids * A->n_engram, total = per * L;
    int64_t ids[FW_MAX * DSN_MAX_ENGRAM * 128];
    for (int r = 0; r < L; r++)
        for (int li = 0; li < A->n_engram; li++) engram_ids(e, li, P0 + r, ids + r * per + li * n_ids);
    double t = now_s();
    __block int failed = -1;
    char *base = C(e->eraw);
    const int64_t *idp = ids;  // blocks can't capture arrays
    const uint64_t stride = e->eraw_stride;
    dispatch_apply((size_t)total, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        const int r = (int)i / per, j = (int)i % per, li = j / n_ids;
        const dsn_engram_file *ef = &e->bd.engram[li];
        if (pread(ef->fd, base + ((size_t)e->half * FW_MAX + r) * stride + (size_t)j * ef->row_bytes, ef->row_bytes, (off_t)((uint64_t)idp[i] * ef->row_bytes)) !=
            (ssize_t)ef->row_bytes)
            failed = (int)i;
    });
    e->st.read_s += now_s() - t;
    if (failed >= 0) return fail(e, "%s: row %lld", e->bd.engram[(failed % per) / n_ids].path, (long long)ids[failed]);
    return 0;
}

// Engram for row r: its gated streams go to s2 (the caller swaps x and s2 after every row)
static void engram(dsn_engine *e, dsn_batch *b, int layer, int li, int r) {
    const dsn_args *A = &e->bd.args;
    const uint32_t D = (uint32_t)A->dim, n_ids = (uint32_t)((e->en - 1) * e->eheads), K = n_ids * 256;
    const dsn_engram_file *ef = &e->bd.engram[li];
    uint32_t rb = (uint32_t)ef->row_bytes;
    float eps = (float)A->norm_eps, isd = (float)pow(D, -0.5);
    const uint64_t xo = (uint64_t)r * 4 * D * 2;
    dsn_arg dq[] = {AT(e->eraw, ((uint64_t)e->half * FW_MAX + r) * e->eraw_stride + (uint64_t)li * n_ids * rb), BUF(e->erows), VAL(n_ids), VAL(rb)};
    run(e, b, P_EDQ, dq, 4, 1, n_ids, 1, 128, 1);
    linear8(e, b, e->erows, 0, e->erq, layer, "engram.wkv", e->ekv, 0, (int32_t)K);
    int wb = wbuf(e, layer);
    dsn_arg ga[] = {AT(e->x, xo), BUF(e->ekv), AT(wb, woff(e, layer, "engram.q_weight")), AT(wb, woff(e, layer, "engram.k_weight")),
                    AT(e->s2, xo), VAL(D), VAL(eps), VAL(isd)};
    run(e, b, P_EGATE, ga, 8, 4, 1, 1, 1024, 1);
}

// ---- attention for one layer over the forward's L rows, at positions e->pos .. e->pos + L - 1:
// Attention.__call__. The projections see all rows at once; the compressor, the indexer and the
// core go row by row, so each row sees exactly the state that decoding up to it would leave.

// dry: a pass that leaves the sequence state as it found it (the provisional-routing probe): the
// compressors' counts and the source layer's tail are put back, and the window isn't updated.
// Rows it appends past the counts are rewritten by the exact pass. It moves the probe's own
// compressor cursors and writes the probe's own top-k and candidate mask, since real layers that
// don't run the indexer read the shared ones.
static void attention(dsn_engine *e, dsn_batch *b, int layer, int L, int dry) {
    const dsn_args *A = &e->bd.args;
    const uint32_t D = (uint32_t)A->dim, HD = (uint32_t)A->head_dim, H = (uint32_t)A->n_heads, QL = (uint32_t)A->q_lora_rank;
    const uint32_t IH = (uint32_t)A->index_n_heads, IHD = (uint32_t)A->index_head_dim, WIN = (uint32_t)A->window_size;
    const uint32_t TOPK = (uint32_t)A->index_topk, OG = (uint32_t)A->o_groups;
    const int topkb = dry ? e->probe_topk : e->topk, candb = dry ? e->probe_cand : e->cand;  // a dry pass keeps its own
    const int ratio = A->compress_ratios[layer], P0 = e->pos;
    const int inv = ratio ? e->inv_comp : e->inv_base, ring = e->ring[layer];
    const uint32_t zero = 0, one = 1, per_q = H, per_i = IH;
    // values the CPU writes while encoding sit in half e->half of their buffers (see dsn_engine.half)
    const size_t hl = (size_t)e->half * A->n_layers * FW_MAX;  // the half's first (layer, row) slot
    const uint64_t hp = (uint64_t)e->half * FW_MAX * 4;       // its positions in posb
    static comp_t saved_comp[DSN_MAX_LAYERS];
    // a dry pass moves the probe's own cursors, so a chain of dry layers follows its own sources
    int *const cs = dry ? &e->probe_source : &e->cur_source, *const ck = dry ? &e->probe_index_k : &e->cur_index_k;
    const int dry_source = ratio ? (e->is_source[layer] ? layer : *cs) : -1;
    if (dry) {
        memcpy(saved_comp, e->comp, sizeof e->comp);
        if (dry_source >= 0) copy(e, b, e->comp[dry_source].rows, 0, e->probe_rows, 0, 8 * HD);  // f32 [4, HD] as bf16 pairs
    }
    const uint64_t newrow = (uint64_t)WIN * HD * 2;  // row r's new kv row is ring row WIN + r

    // each row's window: positions before the forward come from the ring, its own rows from the new
    // rows; positions below win_floor are invisible (a prefill's bounded replay; 0 otherwise)
    for (int r = 0; r < L; r++) {
        int32_t *wk = (int32_t *)C(e->wkeys) + (hl + (size_t)layer * FW_MAX + r) * WIN;
        const int P = P0 + r;
        for (uint32_t j = 0; j < WIN; j++) {
            int wpos = P - (int)WIN + 1 + (int)j, slot = ((wpos % (int)WIN) + (int)WIN) % (int)WIN;
            wk[j] = wpos >= P0 ? (int)WIN + (wpos - P0) : (wpos >= e->win_floor && e->ring_pos[layer][slot] == wpos ? slot : -1);
        }
    }

    if (!e->attn_split) {  // else pf_attn_pre ran these over every row, and the rows are in place
        LABEL(dry ? "probe.attn.proj" : "attn.proj");
        act_quant(e, b, e->attn_in, 0, e->xq, 0, (uint32_t)L * D);  // shared by wq_a and wkv
        // wq_a into t1 [L, QL], wkv after it [L, HD]
        const uint64_t kvo = (uint64_t)L * QL * 2;
        if (L == 1) {
            qmv8_pair(e, b, e->xq, 0, layer, "attn.wq_a", e->t1, 0, "attn.wkv", e->t1, kvo, (int32_t)D);
        } else {
            qmv8_rows(e, b, e->xq, layer, "attn.wq_a", e->t1, 0, (int32_t)D, L);
            qmv8_rows(e, b, e->xq, layer, "attn.wkv", e->t1, kvo, (int32_t)D, L);
        }
        rms_rows(e, b, e->t1, 0, layer, "attn.q_norm.weight", e->qr, 0, QL, L);
        act_quant(e, b, e->qr, 0, e->qrq, 0, (uint32_t)L * QL);  // shared by wq_b and the indexer's wq_b
        qmv8_rows(e, b, e->qrq, layer, "attn.wq_b", e->q, 0, (int32_t)QL, L);
        rope(e, b, e->q, 0, (uint32_t)L * H, HD, e->posb, hp, inv, per_q, zero);
        rms_rows(e, b, e->t1, kvo, layer, "attn.kv_norm.weight", ring, newrow, HD, L);
        rope(e, b, ring, newrow, (uint32_t)L, HD, e->posb, hp, inv, 1, zero);
        act_quant(e, b, ring, newrow, ring, newrow, (uint32_t)L * HD);
    }

    uint32_t nc = 0;
    int compbuf = ring;
    if (ratio) {
        for (int r = 0; r < L && !e->bad; r++) {
            const int P = P0 + r;
            const uint64_t ain = (uint64_t)r * D * 2;
            LABEL(dry ? "probe.attn.compress" : "attn.compress");
            if (e->is_source[layer]) *cs = layer;
            comp_t *c = &e->comp[*cs];
            if (e->is_source[layer]) {
                // what trimming back to row r restores; a later row may overwrite the tail, so save it
                c->at_row[r][0] = c->n, c->at_row[r][1] = c->n_index, c->at_row[r][2] = c->has_tail;
                if (L > 1 && r > 0 && c->has_tail && ratio > 1) {
                    const uint64_t so = (uint64_t)r * 2 * HD * 4;
                    copy(e, b, c->rows, 0, c->tails, so, 2 * HD);                       // kv, f32 as pairs of bf16
                    copy(e, b, c->rows, 2 * HD * 4, c->tails, so + HD * 4, 2 * HD);  // score
                }
            }
            const int first_group = c->n;
            int have_latent = 0;
            *((int32_t *)C(e->gposb) + hl + (size_t)layer * FW_MAX + r) = first_group * ratio;
            const uint64_t gpo = (hl + (uint64_t)layer * FW_MAX + r) * 4;
            if (e->is_source[layer]) {
                if (ratio == 1) {
                    matvec(e, b, 0, e->attn_in, ain, layer, "attn.compressor.wkv.weight", e->t1, 0, D, HD);
                    rms_norm(e, b, e->t1, 0, layer, "attn.compressor.norm.weight", e->latent, 0, HD);
                    have_latent = 1;
                } else {
                    // rows: kv [2, HD] then score [2, HD]; row 0 holds a carried tail
                    const uint64_t at = c->has_tail ? HD * 4 : 0, score0 = 2 * HD * 4;
                    matvec(e, b, 1, e->attn_in, ain, layer, "attn.compressor.wkv.weight", c->rows, at, D, HD);
                    matvec(e, b, 1, e->attn_in, ain, layer, "attn.compressor.wgate.weight", c->rows, score0 + at, D, HD);
                    if (c->has_tail) {
                        dsn_arg a[] = {AT(c->rows, 0), AT(c->rows, score0), BUF(e->t1), VAL(HD)};
                        run(e, b, P_POOL2, a, 4, (HD + 255) / 256, 1, 1, 256, 1);
                        rms_norm(e, b, e->t1, 0, layer, "attn.compressor.norm.weight", e->latent, 0, HD);
                        have_latent = 1;
                        c->has_tail = 0;
                    } else {
                        c->has_tail = 1;
                    }
                }
            }
            if (e->is_index[layer]) {
                LABEL(dry ? "probe.attn.index" : "attn.index");
                const uint32_t visible = (uint32_t)((P + 1) / ratio), T = visible;
                if (e->is_source[layer]) {
                    *ck = *cs;
                    if (have_latent) {
                        const uint64_t row = (uint64_t)c->n_index * IHD * 2;
                        matvec(e, b, 0, e->latent, 0, layer, "attn.indexer.wk.weight", e->t1, 0, HD, IHD);
                        rms_norm(e, b, e->t1, 0, layer, "attn.indexer.k_norm.weight", c->index_k, row, IHD);
                        rope(e, b, c->index_k, row, 1, IHD, e->gposb, gpo, inv, 1, zero);
                        fp4q(e, b, c->index_k, row, IHD, 32, 0);
                        c->n_index++;
                    }
                }
                if (T > COMP_CAP) {
                    fail(e, "layer %d: %u compressed positions is more than this engine handles", layer, T);
                    return;
                }
                qmv8(e, b, e->qrq, (uint64_t)r * QL * 2, layer, "attn.indexer.wq_b", e->qi, 0, (int32_t)QL);
                rope(e, b, e->qi, 0, IH, IHD, e->posb, hp + (uint64_t)r * 4, inv, per_i, zero);
                fp4q(e, b, e->qi, 0, IH * IHD, 32, 0);
                matvec(e, b, 0, e->attn_in, ain, layer, "attn.indexer.weights_proj.weight", e->wts, 0, D, IH);
                float wscale = (float)(pow(IHD, -0.5) * pow(IH, -0.5));
                dsn_arg ws[] = {BUF(e->wts), BUF(e->wts), VAL(wscale), VAL(IH)};
                run(e, b, P_SCALE, ws, 4, 1, 1, 1, 32, 1);
                dsn_arg is[] = {BUF(e->qi), BUF(e->comp[*ck].index_k), BUF(e->wts), BUF(e->score), VAL(IH), VAL(IHD), VAL(T), VAL(visible)};
                // with attn_mma, on the matrix units (equal to rounding); else each key read once
                // (index_score_keys: bit-identical to index_score). DSN_INDEX=old|keys|mma picks one, to compare.
                const int imode = e->index_mode ? e->index_mode : e->attn_mma ? 3 : 2;
                if (imode == 3 && e->pso[P_ISCOREM] >= 0 && IH == 32 && IHD == 128) {
                    dsn_arg im[] = {BUF(e->qi), BUF(e->comp[*ck].index_k), BUF(e->wts), BUF(e->score), VAL(T), VAL(visible)};
                    run(e, b, P_ISCOREM, im, 6, (T + 31) / 32, 1, 1, 64, 1);
                } else if (imode == 1 || IHD > 256) run(e, b, P_ISCORE, is, 8, T, 1, 1, IH * 32, 1);
                else run(e, b, P_ISCOREK, is, 8, (T + 7) / 8, 1, 1, 256, 1);
                uint32_t mode = layer == A->candidate_source_layer ? 1 : layer > A->candidate_source_layer ? 2 : 0;
                uint32_t cblk = (uint32_t)A->candidate_block_size, ctopk = (uint32_t)A->candidate_topk_blocks;
                dsn_arg sel[] = {BUF(e->score), AT(topkb, (uint64_t)r * TOPK * 4), AT(candb, (uint64_t)r * COMP_CAP), VAL(T), VAL(visible),
                                 VAL(TOPK), VAL(mode), VAL(cblk), VAL(ctopk), BUF(e->bscore)};
                run(e, b, P_ISEL, sel, 10, 1, 1, 1, 1024, 1);
            }
            if (have_latent) {
                LABEL(dry ? "probe.attn.compress" : "attn.compress");
                rope(e, b, e->latent, 0, 1, HD, e->gposb, gpo, inv, 1, zero);
                fp4q(e, b, e->latent, 0, HD, 16, one);
                if (c->n >= COMP_CAP) {
                    fail(e, "layer %d: more than %d compressed rows", layer, COMP_CAP);
                    return;
                }
                copy(e, b, e->latent, 0, c->kv, (uint64_t)c->n * HD * 2, HD);
                c->n++;
            }
        }
        nc = TOPK;
        compbuf = e->comp[*cs].kv;
    }

    // the core, row by row; then inverse rope, act_quant, wo_a by group, wo_b
    LABEL(dry ? "probe.attn.core" : "attn.core");
    float scale = 1.0f / sqrtf((float)HD);
    uint32_t win = WIN;
    // attn_mma: the same core on the matrix units, as three dispatches per row (nax.metal)
    const int mma = e->attn_mma && e->pso[P_ATTSC] >= 0 && e->pso[P_ATTSM] >= 0 && e->pso[P_ATTOUT] >= 0 && H == 64 && HD == 512;
    const uint32_t nk = win + nc;
    if (mma) {
        // every row in one dispatch per kernel: the rows' window keys, top-k lists, q and o lie row
        // after row, and each row has its own scratch
        const uint64_t wko = (hl + (uint64_t)layer * FW_MAX) * WIN * 4;
        const dsn_arg ck = ratio ? (dsn_arg)AT(topkb, 0) : (dsn_arg)AT(e->wkeys, wko);
        const dsn_arg sink = AT(wbuf(e, layer), woff(e, layer, "attn.attn_sink"));
        dsn_arg s[] = {BUF(e->q), BUF(ring), AT(e->wkeys, wko), BUF(compbuf), ck, BUF(e->ascore), VAL(win), VAL(nc), VAL(scale)};
        run(e, b, P_ATTSC, s, 9, (nk + 31) / 32, (uint32_t)L, 1, 128, 1);
        dsn_arg m[] = {BUF(e->ascore), sink, BUF(e->aprob), BUF(e->adenom), VAL(nk)};
        run(e, b, P_ATTSM, m, 5, H, (uint32_t)L, 1, 256, 1);
        dsn_arg o[] = {BUF(e->aprob), BUF(e->adenom), BUF(ring), AT(e->wkeys, wko), BUF(compbuf), ck, BUF(e->o), VAL(win), VAL(nc)};
        run(e, b, P_ATTOUT, o, 9, HD / 32, (uint32_t)L, 1, 128, 1);
    }
    for (int r = 0; r < L && !mma; r++) {
        const uint64_t wko = (hl + (uint64_t)layer * FW_MAX + r) * WIN * 4, qo = (uint64_t)r * H * HD * 2;
        const dsn_arg ck = ratio ? (dsn_arg)AT(topkb, (uint64_t)r * TOPK * 4) : (dsn_arg)AT(e->wkeys, wko);
        const dsn_arg sink = AT(wbuf(e, layer), woff(e, layer, "attn.attn_sink"));
        dsn_arg a[] = {AT(e->q, qo), BUF(ring), AT(e->wkeys, wko), BUF(compbuf), ck, sink, AT(e->o, qo), VAL(HD), VAL(win), VAL(nc), VAL(scale)};
        run(e, b, P_ATTN, a, 11, H / ATTN_HEADS, 1, 1, 1024, 1);
    }
    if (!e->attn_split) {  // else the core's output goes to pf_attn_post
        LABEL(dry ? "probe.attn.out" : "attn.out");
        rope(e, b, e->o, 0, (uint32_t)L * H, HD, e->posb, hp, inv, per_q, one);
        act_quant(e, b, e->o, 0, e->o, 0, (uint32_t)L * H * HD);
        const st_tensor *wt = st_find(dfile(e, layer), "attn.wo_a.weight");
        const int32_t N = (int32_t)(wt->shape[0] / OG), K = (int32_t)(H * HD / OG);
        for (int r = 0; r < L; r++) {
            // wo_a: block-diagonal over the groups, in one dispatch per row
            dsn_arg q8[] = {AT(wbuf(e, layer), woff(e, layer, "attn.wo_a.weight")), AT(wbuf(e, layer), woff(e, layer, "attn.wo_a.scales")),
                            AT(e->o, (uint64_t)r * H * HD * 2), AT(e->oa, (uint64_t)r * OG * N * 2), VAL(K), VAL(N)};
            run(e, b, P_GQMV8F, q8, 6, 1, (uint32_t)(N + 7) / 8, OG, 32, 2);
        }
        act_quant(e, b, e->oa, 0, e->oaq, 0, (uint32_t)L * OG * N);
        qmv8_rows(e, b, e->oaq, layer, "attn.wo_b", e->attn_out, 0, (int32_t)(OG * N), L);
    }

    if (dry) {
        memcpy(e->comp, saved_comp, sizeof e->comp);
        if (dry_source >= 0) copy(e, b, e->probe_rows, 0, e->comp[dry_source].rows, 0, 8 * HD);
        return;
    }
    // the new rows join the window, each in the slot of the position that just left it; with more
    // than one row, the rows they replace are kept after the new rows, for dsn_engine_trim
    for (int r = 0; r < L; r++) {
        const int slot = (P0 + r) % (int)WIN;
        if (L > 1) {
            copy(e, b, ring, (uint64_t)slot * HD * 2, ring, newrow + (uint64_t)(FW_MAX + r) * HD * 2, HD);
            e->fw_ring_pos[layer][r] = e->ring_pos[layer][slot];
        }
        copy(e, b, ring, newrow + (uint64_t)r * HD * 2, ring, (uint64_t)slot * HD * 2, HD);
        e->ring_pos[layer][slot] = P0 + r;
    }
}

// ---- the routed experts of one layer, once its ids are known

// encodes pairs [p0, p0 + n) of this layer's (row, slot) list: w1 and w3 on the pair's row of xq,
// the weighted SwiGLU, fp8 fake-quant, w2. Pair i's output goes to oe row i.
static void expert_group(dsn_engine *e, dsn_batch *b, int layer, uint32_t p0, uint32_t n) {
    const dsn_args *A = &e->bd.args;
    const uint32_t D = (uint32_t)A->dim, I = (uint32_t)A->moe_inter_dim;
    const uint64_t po = ((uint64_t)layer * MAXP + p0) * 8;
    const dsn_expert_file *ef = &e->bd.experts[layer];
    float limit = (float)A->swiglu_limit;
    uint32_t use = 1;
    // w1 and w3 in one dispatch when both take the fast kernel and have the same shape
    const dsn_proj *p1 = &ef->proj[0], *p3 = &ef->proj[1];
    const int both = p1->in == p3->in && p1->out == p3->out && p1->out % 8 == 0 && p1->in % 512 == 0;
    if (both) {
        struct {
            uint64_t slot_stride, q_off[2], s_off[2];
            int32_t K, N;
            uint32_t slots0, n;
        } g2 = {e->slot_stride, {p1->q_off, p3->q_off}, {p1->s_off, p3->s_off}, p1->in, p1->out, (uint32_t)e->slots0, n};
        dsn_arg a[] = {BUF(e->slab[0]), BUF(e->xq), AT(e->ge, (uint64_t)p0 * I * 2), AT(e->pairs1, po), VAL(g2), BUF(e->slab[1]),
                       AT(e->ue, (uint64_t)p0 * I * 2)};
        run(e, b, P_G4F2, a, 7, 1, (uint32_t)(p1->out + 7) / 8, 2 * n, 32, 2);
    }
    for (int pj = both ? 2 : 0; pj < 3; pj++) {
        const dsn_proj *pr = &ef->proj[pj];
        struct {
            uint64_t slot_stride, q_off, s_off;
            int32_t K, N;
            uint32_t slots0;
        } ga = {e->slot_stride, pr->q_off, pr->s_off, pr->in, pr->out, (uint32_t)e->slots0};
        int fast = pr->out % 8 == 0 && pr->in % 512 == 0;
        if (pj == 2) {
            dsn_arg s[] = {AT(e->ge, p0 * I * 2), AT(e->ue, p0 * I * 2), AT(e->rw2, ((uint64_t)layer * MAXP + p0) * 4), AT(e->he, p0 * I * 2),
                           VAL(I), VAL(limit), VAL(use)};
            run(e, b, P_SWIGLU, s, 7, (I + 255) / 256, n, 1, 256, 1);
            act_quant(e, b, e->he, p0 * I * 2, e->he, p0 * I * 2, n * I);
        }
        // w1 and w3 read the pair's row of xq; w2 reads pair i's row of he (pairs2 hold rows relative to p0)
        int xin = pj < 2 ? e->xq : e->he;
        uint64_t xo = pj < 2 ? 0 : (uint64_t)p0 * I * 2;
        int yout = pj == 0 ? e->ge : pj == 1 ? e->ue : e->oe;
        uint64_t yo = (uint64_t)p0 * (pj < 2 ? I : D) * 2;
        dsn_arg a[] = {BUF(e->slab[0]), AT(xin, xo), AT(yout, yo), AT(pj < 2 ? e->pairs1 : e->pairs2, po), VAL(ga), BUF(e->slab[1])};
        run(e, b, fast ? P_G4F : P_G4, a, 6, 1, (uint32_t)(pr->out + 7) / 8, n, 32, 2);
    }
}

// The routed experts of one layer for all L rows, once their ids are known: one list of
// (row, slot) pairs over the rows' experts. Cached experts go first, in a command buffer committed
// at once, so the GPU computes them while the missing ones are read; then this layer's reads are
// waited for, guesses for the next layer started, and the rest run. Each row's sum then adds its
// experts in the router's order.

// how many of a probe's dry layers run in full at a layer that waits (--probe-full); a probe at a
// layer that doesn't wait (--probe-always) is all lite
static int probe_full(const dsn_engine *e) { return e->probe_full < 0 ? e->probe_depth : e->probe_full; }

// The provisional-routing probe (one row): at a layer that has to wait for reads, encoded right
// after its cached experts and before the wait, the next layers' attention and routers run on the
// provisional output, in a dry pass that changes no state. The first takes this layer's shared
// expert and cached experts, the missing ones left out; each later one takes only the previous
// probed layer's shared expert. Up to probe_depth layers, stopping before an Engram layer. Layer
// t's picks go to probe_ids row t, and a mark follows each (marks[i] for layer + 1 + i), so its
// reads can start once the GPU gets there. When layer t routes for real, routed() counts how many
// picks it shares and how many of its misses they named. Returns the number of layers probed.
// Past the first `full` dry layers, a lite dry layer skips attention, and the
// previous layer's shared expert: only its hc mixes and router run. Cheaper, if less accurate.
static int probe_next(dsn_engine *e, dsn_batch *b, int layer, const int *ready, uint64_t *marks, int full) {
    const dsn_args *A = &e->bd.args;
    const uint32_t D = (uint32_t)A->dim, I = (uint32_t)A->moe_inter_dim, k = (uint32_t)A->n_activated_experts,
                   n_exp = (uint32_t)A->n_routed_experts;
    const uint64_t mo = (uint64_t)layer * 24 * 4;
    const float route_scale = (float)A->route_scale, limit = (float)A->swiglu_limit;
    uint32_t zero = 0;
    // the routed experts' rows as they ran, the missing ones pointed at oe's zero row
    uint32_t *pat = C(e->probe_at);
    const uint32_t *at = (const uint32_t *)C(e->moe_at) + (size_t)layer * MAXP;
    for (uint32_t i = 0; i < k; i++) pat[i] = ready[i] ? at[i] : MAXP;
    LABEL("probe.start");
    // the first `full` dry layers run in full; the rest are lite
    const uint64_t zero_row = (uint64_t)MAXP * D * 2;  // oe's zero row: an attention or ffn output of nothing
    if (full) {
        copy(e, b, e->xq, 0, e->probe_xq, 0, D);  // the missing experts still need this layer's xq
        // the dry passes keep their own compressor cursors, shared top-k and candidate mask, starting
        // from the real ones: a real layer that doesn't run the indexer reads the last index layer's
        // top-k, so a dry index layer two or more ahead must not leave its own there
        e->probe_source = e->cur_source, e->probe_index_k = e->cur_index_k;
        copy(e, b, e->topk, 0, e->probe_topk, 0, A->index_topk * 2);
        copy(e, b, e->cand, 0, e->probe_cand, 0, COMP_CAP / 2);
    }
    dsn_arg s[] = {BUF(e->shared_bf), BUF(e->oe), BUF(e->probe_moe), VAL(D), VAL(k), BUF(e->probe_at)};
    run(e, b, P_MOESUM, s, 6, (D + 255) / 256, 1, 1, 256, 1);
    hc_post(e, b, e->probe_moe, 0, e->s2, 0, e->mix_f, mo, e->probe_x, 0);
    int n = 0;
    for (int t = layer + 1; n < e->probe_depth && t < A->n_layers && e->engram_of[t] < 0; t++, n++) {
        const int lite = n >= full;
        if (n && lite) {
            // the previous probed layer's ffn adds nothing
            LABEL("probe.hc");
            hc_post(e, b, e->oe, zero_row, e->probe_s2, 0, e->probe_mix, 24 * 4, e->probe_x, 0);
        } else if (n) {
            // the previous probed layer's output: its shared expert alone (whose scratch buffers the
            // real layer is done with; its output goes to probe_moe, so the real layer's in shared_bf stays)
            LABEL("probe.shared");
            act_quant(e, b, e->ffn_in, 0, e->xq, 0, D);
            qmv8_pair(e, b, e->xq, 0, t - 1, "ffn.shared_experts.w1", e->gs, 0, "ffn.shared_experts.w3", e->us, 0, (int32_t)D);
            dsn_arg sw[] = {BUF(e->gs), BUF(e->us), BUF(e->rw), BUF(e->hs), VAL(I), VAL(limit), VAL(zero)};
            run(e, b, P_SWIGLU, sw, 7, (I + 255) / 256, 1, 1, 256, 1);
            act_quant(e, b, e->hs, 0, e->hq, 0, I);
            qmv8_rows(e, b, e->hq, t - 1, "ffn.shared_experts.w2", e->probe_moe, 0, (int32_t)I, 1);
            hc_post(e, b, e->probe_moe, 0, e->probe_s2, 0, e->probe_mix, 24 * 4, e->probe_x, 0);
        }
        // layer t, as the forward runs it, into the probe's own streams and mixes; its attention
        // input takes the previous layer's ffn mix: the real one at first, then the probe's
        LABEL("probe.hc");
        hc_mix(e, b, e->probe_x, 0, t, "attn", e->probe_mix, 0);
        if (lite) {
            hc_post(e, b, e->oe, zero_row, e->probe_x, 0, e->probe_mix, 0, e->probe_s2, 0);  // attention adds nothing
        } else {
            if (n) hc_pre(e, b, e->probe_x, 0, e->probe_mix, 24 * 4, e->t1, 0);
            else hc_pre(e, b, e->probe_x, 0, e->mix_f, mo, e->t1, 0);
            rms_rows(e, b, e->t1, 0, t, "attn_norm.weight", e->attn_in, 0, D, 1);
            attention(e, b, t, 1, 1);
            LABEL("probe.hc");
            hc_post(e, b, e->attn_out, 0, e->probe_x, 0, e->probe_mix, 0, e->probe_s2, 0);
        }
        hc_mix(e, b, e->probe_s2, 0, t, "ffn", e->probe_mix, 24 * 4);
        hc_pre(e, b, e->probe_s2, 0, e->probe_mix, 0, e->t1, 0);
        rms_rows(e, b, e->t1, 0, t, "ffn_norm.weight", e->ffn_in, 0, D, 1);
        LABEL("probe.router");
        matvec(e, b, 1, e->ffn_in, 0, t, "ffn.gate.weight", e->probe_logits, 0, D, n_exp);
        dsn_arg r[] = {BUF(e->probe_logits), AT(wbuf(e, t), woff(e, t, "ffn.gate.bias")), AT(e->probe_ids, (uint64_t)t * MAX_K * 4),
                       BUF(e->probe_w), VAL(n_exp), VAL(k), VAL(route_scale)};
        run(e, b, P_ROUTER, r, 7, 1, 1, 1, 512, 1);
        e->probe_for[t] = n + 1;
        if (marks) marks[n] = dsn_batch_mark(b);
    }
    LABEL("probe.start");
    if (full) copy(e, b, e->probe_xq, 0, e->xq, 0, D);
    LABEL("moe.routed");
    e->st.probe_dry_layers += (uint64_t)n;
    return n;
}

// reads the probe's picks for layer t, `ahead` layers on, as guesses
static void probe_prefetch(dsn_engine *e, int t, int ahead) {
    const uint64_t before = e->st.spec_reads;
    speculate(e, t, ahead, (const uint32_t *)C(e->probe_ids) + (size_t)t * MAX_K, (int)e->bd.args.n_activated_experts);
    e->st.probe_reads += e->st.spec_reads - before;
}

// A probe at a layer that didn't wait (--probe-always) isn't waited for either: the CPU keeps
// encoding, and each probed layer t's picks are read once the CPU sees the GPU past its mark, here.
// Called with `layer` the next to route; picks for layers before `from` are dropped.
static void poll_pending(dsn_engine *e, int layer, int from) {
    int m = 0;
    for (int i = 0; i < e->n_pend; i++) {
        const int t = e->pend_t[i];
        if (t < from) continue;
        if (dsn_gpu_mark_passed(e->g, e->pend_mark[i])) probe_prefetch(e, t, t - layer + 1);
        else e->pend_mark[m] = e->pend_mark[i], e->pend_t[m++] = t;
    }
    e->n_pend = m;
}

// Provisional routing's prefetch (PROBE_PREFETCH): waits for this layer's own reads (slots own[0..n))
// and for the GPU to pass the probe's marks (marks[i] for layer + 1 + i) together, in one polling
// loop, so each probed layer's picks are read as guesses the moment they're ready while the
// layer's own reads are still landing. The filler starts only once the GPU has finished the probe,
// since until then it has work. Time until the layer's reads land counts as read wait; any wait
// for the probe after that as GPU wait.
static int wait_reads_and_probe(dsn_engine *e, int layer, const int *own, uint32_t n, const uint64_t *marks, int n_marks) {
    const double t0 = now_s(), give_up = t0 + 10.0;
    double t_reads = 0;
    int picked = 0, filling = 0;
    uint32_t q = 0;
    for (unsigned i = 0;; i++) {
        while (q < n && slot_ready(e, own[q])) q++;
        if (q == n && !t_reads) t_reads = now_s();
        while (picked < n_marks && dsn_gpu_mark_passed(e->g, marks[picked])) {
            probe_prefetch(e, layer + 1 + picked, picked + 1);
            if (++picked == n_marks && q < n && e->fill_iters) {
                dsn_gpu_fill_start(e->g, e->pso[P_FILL], e->fill_sink, e->fill_iters);
                filling = 1;
            }
        }
        if (picked == n_marks && q == n) break;
        if ((i & 0xfff) == 0 && picked < n_marks && now_s() > give_up) {
            if (filling) dsn_gpu_fill_stop(e->g);
            return fail(e, "layer %d: the GPU didn't reach the probe", layer);
        }
    }
    if (filling) dsn_gpu_fill_stop(e->g);
    const double t1 = now_s();
    e->st.read_s += (t_reads ? t_reads : t1) - t0;
    if (t_reads) e->st.gpu_wait_s += t1 - t_reads;
    return 0;
}

// When a layer routes: if the probe guessed it (one row), counts the picks against the real ones
// and against this layer's misses, picks from 2 or more layers back also on their own. Clears the
// older picks, which are stale from here. Returns probe_for[layer]: 0 if not guessed.
static int probe_score(dsn_engine *e, int layer, int L) {
    const dsn_args *A = &e->bd.args;
    const uint32_t k = (uint32_t)A->n_activated_experts;
    const uint32_t *ids = C(e->ids);
    const int probed = L == 1 ? e->probe_for[layer] : 0;
    if (probed) {
        const int d = probed < DSN_PROBE_DIST ? probed : DSN_PROBE_DIST - 1;
        const uint32_t *pid = (const uint32_t *)C(e->probe_ids) + (size_t)layer * MAX_K;
        for (uint32_t j = 0; j < k; j++) {
            int in = 0;
            for (uint32_t i = 0; i < k; i++) in |= pid[i] == ids[j];
            const int s = e->slot_of[layer * A->n_routed_experts + (int)ids[j]];
            const int missing = s < 0 || !slot_ready(e, s);
            e->st.probe_overlap += (uint64_t)in;
            e->st.probe_misses += (uint64_t)missing;
            e->st.probe_caught += (uint64_t)(missing && in);
            if (probed > 1) e->st.probe_far_overlap += (uint64_t)in;
            e->st.probe_dist_overlap[d] += (uint64_t)in;
            e->st.probe_dist_misses[d] += (uint64_t)missing;
            e->st.probe_dist_caught[d] += (uint64_t)(missing && in);
        }
        e->st.probe_layers++;
        if (probed > 1) e->st.probe_far_layers++;
        e->st.probe_dist_layers[d]++;
    }
    for (int t = 0; t <= layer; t++) e->probe_for[t] = 0;
    return probed;
}

// The no-wait mode (optional, lossy). Per token and layer, the experts that aren't ready in the
// cache are sorted by routing weight, and the lightest are left out, at most nowait_max of them
// and while the experts kept carry at least nowait_mass of the weight; the rest are waited for as
// usual. Every missing expert is read for the tokens after this one. A left-out expert's place:
// NOWAIT_DROP leaves it empty; NOWAIT_RENORM weighs the rest as the router would have had it
// picked only those; NOWAIT_SUBSTITUTE puts in the router's next choice (by score + bias) that is
// ready, and weighs the new set as the router weighs its picks. A row's empty places point
// moe_sum at oe's zero row, MAXP. With the probe on, a layer that waits probes the next layers as
// routed() does, on the experts it kept that are ready.
static int routed_nowait(dsn_engine *e, dsn_batch *b, int layer, int L) {
    const dsn_args *A = &e->bd.args;
    const uint32_t D = (uint32_t)A->dim, k = (uint32_t)A->n_activated_experts, n_exp = (uint32_t)A->n_routed_experts;
    const uint32_t *ids = C(e->ids);
    const float *w = C(e->rw), *lg = C(e->logits);
    const float *bias = (const float *)((const char *)C(wbuf(e, layer)) + woff(e, layer, "ffn.gate.bias"));
    const float route_scale = (float)A->route_scale;
    probe_score(e, layer, L);
    e->tick++;
    e->pin_tick = e->tick;
    // state per pair p = r * k + j: 1 ready, 0 waited for, -1 left out
    uint32_t id[MAXP];
    int slot[MAXP], state[MAXP];
    for (int r = 0; r < L; r++) {
        const float *rl = lg + (size_t)r * n_exp;
        float total = 0;
        int miss[MAX_K], n_miss = 0;
        for (uint32_t j = 0; j < k; j++) {
            const uint32_t p = (uint32_t)r * k + j;
            id[p] = ids[r * MAX_K + j];
            total += w[r * MAX_K + j];
            const int key = layer * (int)n_exp + (int)id[p];
            int s = e->slot_of[key];
            if (s >= 0) {
                e->slot_used[s] = e->tick;
                if (guess_fresh(e, s)) e->st.spec_used++;
                e->slot_guess[s] = 0;
            }
            if (s >= 0 && slot_ready(e, s)) {
                state[p] = 1;
                e->st.expert_hits++;
            } else {
                if (s < 0) {
                    s = claim_slot(e, key);
                    if (s < 0) return -1;
                    start_read(e, layer, (int)id[p], s, READQ_DEMAND);
                    e->st.expert_misses++;
                } else {
                    dsn_readq_promote(e->rq, s);
                    e->st.expert_hits++;  // already being read
                }
                state[p] = 0;
                miss[n_miss++] = (int)j;
            }
            slot[p] = s;
        }
        // leave out the lightest missing experts, within the count and the weight share
        for (int a = 1; a < n_miss; a++)
            for (int c = a; c > 0 && w[r * MAX_K + miss[c]] < w[r * MAX_K + miss[c - 1]]; c--) {
                const int t = miss[c];
                miss[c] = miss[c - 1], miss[c - 1] = t;
            }
        float kept = total;
        for (int a = 0, skipped = 0; a < n_miss && skipped < e->nowait_max; a++) {
            const float wj = w[r * MAX_K + miss[a]];
            if (kept - wj < (float)e->nowait_mass * total) break;
            kept -= wj;
            state[(uint32_t)r * k + (uint32_t)miss[a]] = -1;
            skipped++;
            e->st.expert_skipped++;
        }
        if (e->nowait == NOWAIT_SUBSTITUTE)
            for (uint32_t j = 0; j < k; j++) {
                const uint32_t p = (uint32_t)r * k + j;
                if (state[p] >= 0) continue;
                int best = -1;
                float bv = -INFINITY;
                for (uint32_t x = 0; x < n_exp; x++) {
                    int taken = 0;
                    for (uint32_t i = 0; i < k; i++) taken |= id[(uint32_t)r * k + i] == x;
                    const int s = e->slot_of[layer * (int)n_exp + (int)x];
                    if (taken || s < 0 || !slot_ready(e, s)) continue;
                    const float l = rl[x], v = sqrtf(l > 0 ? l + log1pf(expf(-l)) : log1pf(expf(l)));
                    if (v + bias[x] > bv) bv = v + bias[x], best = (int)x;
                }
                if (best < 0) continue;
                id[p] = (uint32_t)best, state[p] = 1, slot[p] = e->slot_of[layer * (int)n_exp + best];
                e->slot_used[slot[p]] = e->tick;
                e->st.expert_substituted++;
            }
    }
    judge_guesses(e, layer);
    // pairs: ready first, then the waited-for ones; weights by the fill method
    uint32_t *pb1 = (uint32_t *)C(e->pairs1) + (size_t)layer * MAXP * 2, *pb2 = (uint32_t *)C(e->pairs2) + (size_t)layer * MAXP * 2;
    float *w2 = (float *)C(e->rw2) + (size_t)layer * MAXP;
    uint32_t *at = (uint32_t *)C(e->moe_at) + (size_t)layer * MAXP;
    const uint32_t np = (uint32_t)L * k;
    float scale[FW_MAX], ssum[FW_MAX], sc[MAXP];
    for (int r = 0; r < L; r++) {
        float total = 0, kept = 0;
        ssum[r] = 0;
        for (uint32_t j = 0; j < k; j++) {
            const uint32_t p = (uint32_t)r * k + j;
            const float l = lg[(size_t)r * n_exp + id[p]];
            sc[p] = sqrtf(l > 0 ? l + log1pf(expf(-l)) : log1pf(expf(l)));
            total += w[r * MAX_K + j];
            if (state[p] >= 0) kept += w[r * MAX_K + j], ssum[r] += sc[p];
        }
        scale[r] = e->nowait == NOWAIT_RENORM && kept > 0 ? total / kept : 1.0f;
    }
    uint32_t q = 0, h = 0;
    for (int pass = 1; pass >= 0; pass--) {
        if (pass == 0) h = q;
        for (uint32_t p = 0; p < np; p++) {
            if (state[p] != pass) continue;
            const uint32_t r = p / k, j = p % k;
            pb1[2 * q] = r, pb1[2 * q + 1] = (uint32_t)slot[p];
            pb2[2 * q] = pass ? q : q - h, pb2[2 * q + 1] = (uint32_t)slot[p];
            w2[q] = e->nowait == NOWAIT_SUBSTITUTE ? sc[p] / (ssum[r] + 1e-20f) * route_scale : w[r * MAX_K + j] * scale[r];
            at[p] = q++;
        }
    }
    for (uint32_t p = 0; p < np; p++)
        if (state[p] < 0) at[p] = MAXP;
    if (h) expert_group(e, b, layer, 0, h);
    uint64_t marks[DSN_MAX_LAYERS];
    int n_probed = 0;
    if (e->probe && L == 1 && (q > h || e->probe_always) && layer + 1 < A->n_layers && e->engram_of[layer + 1] < 0) {
        int ready[MAX_K];
        for (uint32_t j = 0; j < k; j++) ready[j] = state[j] == 1;
        n_probed = probe_next(e, b, layer, ready, e->probe >= PROBE_PREFETCH ? marks : NULL, q > h ? probe_full(e) : 0);
    }
    dsn_batch_commit(b);
    int own[MAXP];
    uint32_t n_own = 0;
    for (uint32_t p = 0; p < np; p++)
        if (state[p] == 0) own[n_own++] = slot[p];
    if (n_probed && e->probe == PROBE_PREFETCH && wait_reads_and_probe(e, layer, own, n_own, marks, n_probed)) return -1;
    for (uint32_t i = 0; i < n_own; i++) wait_slot(e, own[i]);
    if (dsn_readq_failed(e->rq)) return fail(e, "reading an expert of layer %d failed", layer);
    if (n_probed && e->probe == PROBE_PREFETCH_LATE) {
        const double t = now_s();
        if (dsn_gpu_wait_mark(e->g, marks[n_probed - 1])) return fail(e, "layer %d: the GPU didn't reach the probe", layer);
        e->st.gpu_wait_s += now_s() - t;
        for (int i = 0; i < n_probed; i++) probe_prefetch(e, layer + 1 + i, i + 1);
    }
    if (e->spec_k && layer + 1 < A->n_layers) speculate(e, layer + 1, 1, C(e->pred), e->spec_k);
    if (q > h) expert_group(e, b, layer, h, q - h);
    for (int r = 0; r < L; r++) {
        dsn_arg s[] = {AT(e->shared_bf, (uint64_t)r * D * 2), BUF(e->oe), AT(e->moe_out, (uint64_t)r * D * 2), VAL(D), VAL(k),
                       AT(e->moe_at, ((uint64_t)layer * MAXP + (uint64_t)r * k) * 4)};
        run(e, b, P_MOESUM, s, 6, (D + 255) / 256, 1, 1, 256, 1);
    }
    return 0;
}

static int routed(
dsn_engine *e, dsn_batch *b, int layer, int L) {
    const dsn_args *A = &e->bd.args;
    const uint32_t D = (uint32_t)A->dim, k = (uint32_t)A->n_activated_experts, np = (uint32_t)L * k;
    const uint32_t *ids = C(e->ids);
    const float *w = C(e->rw);
    if (e->nowait) return routed_nowait(e, b, layer, L);
    if (e->n_pend) poll_pending(e, layer, layer + 1);
    const int probed = probe_score(e, layer, L);
    e->tick++;
    e->pin_tick = e->tick;
    // order: ready hits first, then experts being read or to be read
    int slot[MAXP], ready[MAXP], fresh = 0;
    for (uint32_t p = 0; p < np; p++) {
        const uint32_t r = p / k, j = p % k;
        const int key = layer * A->n_routed_experts + (int)ids[r * MAX_K + j];
        int s = e->slot_of[key];
        if (s >= 0) {
            e->slot_used[s] = e->tick;
            ready[p] = slot_ready(e, s);
            if (!ready[p]) dsn_readq_promote(e->rq, s);  // a guess still being read is now demand
            e->st.miss_inflight += (uint64_t)!ready[p];
            if (guess_fresh(e, s)) e->st.spec_used++;  // the layer it was guessed for uses it
            e->slot_guess[s] = 0;
            e->st.expert_hits++;
        } else {
            s = claim_slot(e, key);
            if (s < 0) return -1;
            start_read(e, layer, (int)ids[r * MAX_K + j], s, READQ_DEMAND);
            ready[p] = 0;
            e->st.expert_misses++;
            fresh++;
            if (probed) e->st.miss_probe_wrong++;
            else e->st.miss_unprobed++;
        }
        slot[p] = s;
    }
    judge_guesses(e, layer);
    const double read0 = e->st.read_s;
    uint32_t order[MAXP], h = 0;
    for (uint32_t p = 0; p < np; p++)
        if (ready[p]) order[h++] = p;
    uint32_t n = h;
    for (uint32_t p = 0; p < np; p++)
        if (!ready[p]) order[n++] = p;
    uint32_t *pb1 = (uint32_t *)C(e->pairs1) + (size_t)layer * MAXP * 2, *pb2 = (uint32_t *)C(e->pairs2) + (size_t)layer * MAXP * 2;
    float *w2 = (float *)C(e->rw2) + (size_t)layer * MAXP;
    uint32_t *at = (uint32_t *)C(e->moe_at) + (size_t)layer * MAXP;  // pair p (row p / k's j-th expert) ran as row at[p]
    for (uint32_t q = 0; q < np; q++) {
        const uint32_t p = order[q], r = p / k, j = p % k;
        pb1[2 * q] = r, pb1[2 * q + 1] = (uint32_t)slot[p];
        pb2[2 * q] = q < h ? q : q - h, pb2[2 * q + 1] = (uint32_t)slot[p];
        w2[q] = w[r * MAX_K + j];
        at[p] = q;
    }
    if (h) expert_group(e, b, layer, 0, h);
    uint64_t marks[DSN_MAX_LAYERS];
    int n_probed = 0;
    if (e->probe && L == 1 && (h < np || e->probe_always) && layer + 1 < A->n_layers && e->engram_of[layer + 1] < 0)
        n_probed = probe_next(e, b, layer, ready, e->probe >= PROBE_PREFETCH ? marks : NULL, h < np ? probe_full(e) : 0);
    const uint64_t probe_mark = n_probed && e->probe >= PROBE_PREFETCH ? marks[n_probed - 1] : 0;
    dsn_batch_commit(b);
    if (probe_mark && e->probe == PROBE_PREFETCH && h < np) {
        int own[MAXP];
        for (uint32_t q = h; q < np; q++) own[q - h] = slot[order[q]];
        if (wait_reads_and_probe(e, layer, own, np - h, marks, n_probed)) return -1;
    } else if (probe_mark && e->probe == PROBE_PREFETCH) {
        for (int i = 0; i < n_probed && e->n_pend < DSN_MAX_LAYERS; i++) e->pend_mark[e->n_pend] = marks[i], e->pend_t[e->n_pend++] = layer + 1 + i;
    }
    for (uint32_t q = h; q < np; q++) wait_slot(e, slot[order[q]]);
    if (fresh) e->st.wait_fresh_s += e->st.read_s - read0;
    else e->st.wait_inflight_s += e->st.read_s - read0;
    if (h < np) {
        const double w = e->st.read_s - read0;
        const int b = w < 1e-3 ? 0 : w < 2e-3 ? 1 : w < 4e-3 ? 2 : w < 8e-3 ? 3 : 4;
        e->st.wait_hist[b]++, e->st.wait_hist_s[b] += w;
    }
    if (dsn_readq_failed(e->rq)) return fail(e, "reading an expert of layer %d failed", layer);
    if (probe_mark && e->probe == PROBE_PREFETCH_LATE) {
        // the same, but only once this layer's own reads have landed, so they don't compete; by
        // then the GPU has long finished the probe
        const double t = now_s();
        if (dsn_gpu_wait_mark(e->g, probe_mark)) return fail(e, "layer %d: the GPU didn't reach the probe", layer);
        e->st.gpu_wait_s += now_s() - t;
        for (int i = 0; i < n_probed; i++) probe_prefetch(e, layer + 1 + i, i + 1);
    }
    if (e->spec_k && layer + 1 < A->n_layers) speculate(e, layer + 1, 1, C(e->pred), e->spec_k);
    if (h < np) expert_group(e, b, layer, h, np - h);
    for (int r = 0; r < L; r++) {
        dsn_arg s[] = {AT(e->shared_bf, (uint64_t)r * D * 2), BUF(e->oe), AT(e->moe_out, (uint64_t)r * D * 2), VAL(D), VAL(k),
                       AT(e->moe_at, ((uint64_t)layer * MAXP + (uint64_t)r * k) * 4)};
        run(e, b, P_MOESUM, s, 6, (D + 255) / 256, 1, 1, 256, 1);
    }
    return 0;
}

// ---- a forward over L tokens

// A layer up to attention, for the L rows whose streams are in x: Engram, DSpark's hidden state,
// the attention hc mix and norm into attn_in
static void front_in(dsn_engine *e, dsn_batch *b, int layer, int L) {
    const dsn_args *A = &e->bd.args;
    const uint32_t D = (uint32_t)A->dim;
    const uint64_t XS = (uint64_t)4 * D * 2, MS = (uint64_t)A->n_layers * 24 * 4, mo = (uint64_t)layer * 24 * 4;
    LABEL("engram");
    if (e->engram_of[layer] >= 0) {
        for (int r = 0; r < L; r++) engram(e, b, layer, e->engram_of[layer], r);
        int t = e->x;  // the gated streams become the block's input
        e->x = e->s2;
        e->s2 = t;
    }
    if (layer >= A->n_layers - 3) {
        // DSpark's input: the last three layers' inputs, mean over the hc streams
        const uint64_t hl = (uint64_t)(layer - (A->n_layers - 3)) * D * 2;
        for (int r = 0; r < L; r++) {
            dsn_arg a[] = {AT(e->x, r * XS), AT(e->hidden, (uint64_t)r * 3 * D * 2 + hl), VAL(D)};
            run(e, b, P_HCMEAN, a, 3, (D + 255) / 256, 1, 1, 256, 1);
        }
    }
    LABEL("hc");
    for (int r = 0; r < L; r++) {
        hc_mix(e, b, e->x, r * XS, layer, "attn", e->mix_a, r * MS + mo);
        hc_pre(e, b, e->x, r * XS, layer ? e->mix_f : e->pre0, layer ? r * MS + mo - 24 * 4 : 0, e->t1, (uint64_t)r * D * 2);
    }
    rms_rows(e, b, e->t1, 0, layer, "attn_norm.weight", e->attn_in, 0, D, L);
}

// A layer from attention's output up to its experts: the ffn hc mix and norm into ffn_in, and the
// routers into ids and rw; with spec, also the next layer's guesses
static void front_out(dsn_engine *e, dsn_batch *b, int layer, int L, int spec) {
    const dsn_args *A = &e->bd.args;
    const uint32_t D = (uint32_t)A->dim, n_exp = (uint32_t)A->n_routed_experts, k = (uint32_t)A->n_activated_experts;
    const uint64_t XS = (uint64_t)4 * D * 2, MS = (uint64_t)A->n_layers * 24 * 4, mo = (uint64_t)layer * 24 * 4;
    const float route_scale = (float)A->route_scale;
    LABEL("hc");
    for (int r = 0; r < L; r++) {
        hc_post(e, b, e->attn_out, (uint64_t)r * D * 2, e->x, r * XS, e->mix_a, r * MS + mo, e->s2, r * XS);
        hc_mix(e, b, e->s2, r * XS, layer, "ffn", e->mix_f, r * MS + mo);
        hc_pre(e, b, e->s2, r * XS, e->mix_a, r * MS + mo, e->t1, (uint64_t)r * D * 2);
    }
    rms_rows(e, b, e->t1, 0, layer, "ffn_norm.weight", e->ffn_in, 0, D, L);
    // routing, and the shared expert, which doesn't wait for it
    LABEL("moe.router");
    int wb = wbuf(e, layer);
    for (int r = 0; r < L; r++) {
        matvec(e, b, 1, e->ffn_in, (uint64_t)r * D * 2, layer, "ffn.gate.weight", e->logits, (uint64_t)r * n_exp * 4, D, n_exp);
        dsn_arg rr[] = {AT(e->logits, (uint64_t)r * n_exp * 4), AT(wb, woff(e, layer, "ffn.gate.bias")), AT(e->ids, (uint64_t)r * MAX_K * 4),
                        AT(e->rw, (uint64_t)r * MAX_K * 4), VAL(n_exp), VAL(k), VAL(route_scale)};
        run(e, b, P_ROUTER, rr, 7, 1, 1, 1, 512, 1);
    }
    if (spec && e->spec_k && layer + 1 < A->n_layers) {
        // guesses for the next layer: its own router on this layer's ffn input (the last row's), as the reference does
        matvec(e, b, 1, e->ffn_in, (uint64_t)(L - 1) * D * 2, layer + 1, "ffn.gate.weight", e->plogits, 0, D, n_exp);
        uint32_t sk = (uint32_t)e->spec_k;
        dsn_arg p[] = {BUF(e->plogits), AT(wbuf(e, layer + 1), woff(e, layer + 1, "ffn.gate.bias")), BUF(e->pred), BUF(e->pw),
                       VAL(n_exp), VAL(sk), VAL(route_scale)};
        run(e, b, P_ROUTER, p, 7, 1, 1, 1, 512, 1);
    }
}

// A layer up to its experts, for the L rows whose streams are in x: front_in, attention, front_out
static void layer_front(dsn_engine *e, dsn_batch *b, int layer, int L, int spec) {
    front_in(e, b, layer, L);
    attention(e, b, layer, L, 0);
    if (!e->bad) front_out(e, b, layer, L, spec);
}

// The head on the L rows whose streams are in x, after the last layer, into head_out (bf16)
static void head_rows(dsn_engine *e, dsn_batch *b, int L) {
    const dsn_args *A = &e->bd.args;
    const uint32_t D = (uint32_t)A->dim, V = (uint32_t)A->vocab_size;
    const uint64_t XS = (uint64_t)4 * D * 2, MS = (uint64_t)A->n_layers * 24 * 4, last = (uint64_t)(A->n_layers - 1) * 24 * 4;
    LABEL("head");
    for (int r = 0; r < L; r++) hc_pre(e, b, e->x, r * XS, e->mix_f, r * MS + last, e->t1, (uint64_t)r * D * 2);
    rms_rows(e, b, e->t1, 0, -1, "norm.weight", e->head_x, 0, D, L);
    int gb = e->gw.buf;
    int32_t KK = (int32_t)D, NN = (int32_t)V;
    dsn_arg a[] = {AT(gb, woff(e, -1, "head.weight")), AT(gb, woff(e, -1, "head.scales")), AT(gb, woff(e, -1, "head.biases")),
                   BUF(e->head_x), BUF(e->head_out), VAL(KK), VAL(NN)};
    run(e, b, P_AFF8, a, 7, (uint32_t)L, V / 8, 1, 32, 2);
}

// head_out's L rows as f32 logits, once the batch has finished
static void head_logits(dsn_engine *e, int L, float *logits) {
    const uint16_t *lb = C(e->head_out);
    for (size_t i = 0; i < (size_t)L * e->bd.args.vocab_size; i++) {
        uint32_t u = (uint32_t)lb[i] << 16;
        memcpy(&logits[i], &u, 4);
    }
}

// A layer after its experts: the MoE's output in moe_out, through the ffn hc mix, into the streams
static void layer_back(dsn_engine *e, dsn_batch *b, int layer, int L) {
    const dsn_args *A = &e->bd.args;
    const uint32_t D = (uint32_t)A->dim;
    const uint64_t XS = (uint64_t)4 * D * 2, MS = (uint64_t)A->n_layers * 24 * 4, mo = (uint64_t)layer * 24 * 4;
    LABEL("hc");
    for (int r = 0; r < L; r++) hc_post(e, b, e->moe_out, (uint64_t)r * D * 2, e->s2, r * XS, e->mix_f, r * MS + mo, e->x, r * XS);
}

int dsn_engine_forward(dsn_engine *e, const int *tokens, int L, float *logits, char *err, size_t errlen) {
    const dsn_args *A = &e->bd.args;
    const uint32_t D = (uint32_t)A->dim, I = (uint32_t)A->moe_inter_dim;
    const uint32_t k = (uint32_t)A->n_activated_experts;
    const uint64_t XS = (uint64_t)4 * D * 2;  // a row's streams
    double t0 = now_s();
    e->bad = 0;
    e->n_pend = 0;
    if (L < 1 || L > FW_ROWS) {
        snprintf(err, errlen, "%d tokens in one forward; at most %d", L, FW_ROWS);
        return -1;
    }
    for (int r = 0; r < L; r++)
        if (tokens[r] < 0 || tokens[r] >= A->vocab_size) {
            snprintf(err, errlen, "token %d out of range", tokens[r]);
            return -1;
        }

    // Engram history and rows: the hashes depend only on tokens, so their reads go first
    for (int r = 0; r < L; r++) {
        if (e->n_cids == e->cap_cids) {
            e->cap_cids = e->cap_cids ? e->cap_cids * 2 : 4096;
            e->cids = realloc(e->cids, e->cap_cids * sizeof *e->cids);
        }
        e->cids[e->n_cids++] = ((const int64_t *)e->tmap.data)[tokens[r]];
    }
    if (A->n_engram) read_engram_rows(e, (int)e->n_cids - L, L);
    for (int r = 0; r < L; r++) ((int32_t *)C(e->posb))[r] = e->pos + r;

    dsn_batch *b = dsn_batch_begin(e->g);
    // each token's embedding row into its four streams
    for (int r = 0; r < L; r++) {
        memcpy((char *)C(e->head_x) + (size_t)r * D * 2, e->bd.embed + (size_t)tokens[r] * D, D * 2);
        dsn_arg a[] = {AT(e->head_x, (uint64_t)r * D * 2), AT(e->x, r * XS), VAL(D)};
        LABEL("embed");
        run(e, b, P_REP4, a, 3, (D + 255) / 256, 4, 1, 256, 1);
    }
    float limit = (float)A->swiglu_limit;
    uint32_t zero = 0;
    for (int layer = 0; layer < A->n_layers && !e->bad; layer++) {
        layer_front(e, b, layer, L, 1);
        if (e->bad) break;
        // the one sync per layer, which experts to read: a mark after the routers, which the CPU
        // waits for below while the GPU runs the shared expert
        const uint64_t routed_mark = dsn_batch_mark(b);
        LABEL("moe.shared");
        // one fp8 fake-quant of the ffn input serves w1, w3 and the routed experts
        act_quant(e, b, e->ffn_in, 0, e->xq, 0, (uint32_t)L * D);
        if (L == 1) {
            qmv8_pair(e, b, e->xq, 0, layer, "ffn.shared_experts.w1", e->gs, 0, "ffn.shared_experts.w3", e->us, 0, (int32_t)D);
        } else {
            qmv8_rows(e, b, e->xq, layer, "ffn.shared_experts.w1", e->gs, 0, (int32_t)D, L);
            qmv8_rows(e, b, e->xq, layer, "ffn.shared_experts.w3", e->us, 0, (int32_t)D, L);
        }
        {
            dsn_arg s[] = {BUF(e->gs), BUF(e->us), BUF(e->rw), BUF(e->hs), VAL(I), VAL(limit), VAL(zero)};
            run(e, b, P_SWIGLU, s, 7, (I + 255) / 256, (uint32_t)L, 1, 256, 1);
        }
        act_quant(e, b, e->hs, 0, e->hq, 0, (uint32_t)L * I);
        qmv8_rows(e, b, e->hq, layer, "ffn.shared_experts.w2", e->shared_bf, 0, (int32_t)I, L);
        dsn_batch_commit(b);
        {
            const double t = now_s();
            // with probes not yet waited for, start their reads as the GPU passes them
            int late = 0;
            if (e->n_pend)
                while (!dsn_gpu_mark_passed(e->g, routed_mark)) {
                    poll_pending(e, layer, layer);
                    if (now_s() > t + 10.0) {
                        late = 1;
                        break;
                    }
                }
            else late = dsn_gpu_wait_mark(e->g, routed_mark);
            e->st.gpu_wait_s += now_s() - t;
            e->st.gpu_syncs++;
            if (late) {
                fail(e, "layer %d: the GPU didn't reach its routing", layer);
                break;
            }
        }
        LABEL("moe.routed");
        if (e->keep_routes && L == 1)
            for (uint32_t j = 0; j < k; j++) e->keep_routes[(size_t)layer * k + j] = (uint16_t)((const uint32_t *)C(e->ids))[j];
        if (routed(e, b, layer, L)) break;
        layer_back(e, b, layer, L);
        if (e->keep && L == 1) copy(e, b, e->x, 0, e->keepb, (uint64_t)layer * 4 * D * 2, 4 * D);
    }
    if (!e->bad) head_rows(e, b, L);
    if (b && end_batch(e, b) && !e->bad) fail(e, "batch");
    if (e->bad) {
        snprintf(err, errlen, "%s", e->err);
        return -1;
    }
    if (logits) head_logits(e, L, logits);
    if (e->keep && L == 1) memcpy(e->keep, C(e->keepb), (size_t)A->n_layers * 4 * D * 2);
    e->pos += L;
    e->fw_rows = L;
    e->st.steps += L;
    e->st.step_s += now_s() - t0;
    return 0;
}

int dsn_engine_step(dsn_engine *e, int token, float *logits, char *err, size_t errlen) {
    return dsn_engine_forward(e, &token, 1, logits, err, errlen);
}

// ---- prefill: n tokens, layer by layer (docs/prefill.md, phase A)

#define PF_CAP 4096  // the most rows of one prefill call (dsn_engine.pf_rows: the rows in use)
// A chunk scans every layer, and one chunk's layers read more records than the cache holds, so each
// chunk reads nearly every expert it uses again: fewer, larger chunks read less. A row's working
// buffers take about 0.56 MB.
#define PF_BLOCK 8   // rows that go through a layer's attention together, as one forward's would
// With attention's projections done over all rows (attn_split), a block only runs the compressor,
// the indexer and the core, which take up to FW_MAX rows: fewer, fuller dispatches and fewer syncs.
#define PF_BLOCK_SPLIT FW_MAX

static int pf_alloc(dsn_engine *e) {
    if (e->pf_cap) return 0;
    const dsn_args *A = &e->bd.args;
    const size_t F = (size_t)e->pf_rows, D = (size_t)A->dim, I = (size_t)A->moe_inter_dim, P = F * (size_t)A->n_activated_experts;
    e->px = alloc(e, F * 4 * D * 2), e->ps2 = alloc(e, F * 4 * D * 2), e->pmixf = alloc(e, F * A->n_layers * 24 * 4);
    e->ptopk = alloc(e, F * A->index_topk * 4), e->pcand = alloc(e, F * COMP_CAP);
    e->pffn = alloc(e, F * D * 2), e->pxq = alloc(e, F * D * 2), e->pids = alloc(e, F * MAX_K * 4), e->prw = alloc(e, F * MAX_K * 4);
    e->pgs = alloc(e, F * I * 2), e->pus = alloc(e, F * I * 2), e->phs = alloc(e, F * I * 2), e->phq = alloc(e, F * I * 2);
    e->psh = alloc(e, F * D * 2), e->pmo = alloc(e, F * D * 2);
    e->pge = alloc(e, P * I * 2), e->pue = alloc(e, P * I * 2), e->phe = alloc(e, P * I * 2), e->poe = alloc(e, P * D * 2);
    e->prw2 = alloc(e, P * 4), e->pat = alloc(e, P * 4), e->pgroups = alloc(e, 2 * P * 18 * 4);
    e->ptiles = alloc(e, P * 4 * 4), e->pxr = alloc(e, P * 4), e->pyr = alloc(e, P * 4);
    e->pmixa = alloc(e, F * A->n_layers * 24 * 4), e->pai = alloc(e, F * D * 2), e->pao = alloc(e, F * D * 2), e->pt1 = alloc(e, F * D * 2);
    e->plog = alloc(e, F * A->n_routed_experts * 4), e->phcpart = alloc(e, F * HC_CHUNKS * 25 * 4);
    if (e->prefill_fast) {
        const size_t QL = (size_t)A->q_lora_rank, HD = (size_t)A->head_dim, Q = (size_t)A->n_heads * HD;
        e->pqa = alloc(e, F * QL * 2), e->pkv = alloc(e, F * HD * 2), e->pkn = alloc(e, F * HD * 2), e->pqr = alloc(e, F * QL * 2);
        e->pq = alloc(e, F * Q * 2), e->poa = alloc(e, F * A->o_groups * A->o_lora_rank * 2), e->pposb = alloc(e, F * 4);
    }
    if (e->pf_ahead) {
        e->pnlog = alloc(e, F * A->n_routed_experts * 4), e->pnids = alloc(e, F * MAX_K * 4), e->pnrw = alloc(e, F * MAX_K * 4);
    }
    if (e->bad) return -1;
    for (uint32_t i = 0; i < P; i++) ((uint32_t *)C(e->pat))[i] = i;  // row r's j-th expert is pair r * k + j
    e->pf_cap = e->pf_rows;
    return 0;
}

// prefill's dense matmul (prefill_fast): M quantized rows xq [M, K] into y [M, N], on the matrix
// units (nax.metal) when Metal 4 has them, else quantized.metal's qmm_mx. qmm8_at takes group g of
// G (rows [g * N, (g + 1) * N) of the weight, as attention's wo_a) and row strides ldx and ldy in
// elements (0 for K and N).
static void qmm8_at(dsn_engine *e, dsn_batch *b, int xq, uint64_t xo, uint32_t ldx, int layer, const char *name, int g, int G, int y,
                    uint64_t yo, uint32_t ldy, int32_t K, int M) {
    char wn[160], sn[160];
    snprintf(wn, sizeof wn, "%s.weight", name);
    snprintf(sn, sizeof sn, "%s.scales", name);
    const st_tensor *t = st_find(dfile(e, layer), wn);
    if (!t) {
        fail(e, "no tensor %s", wn);
        return;
    }
    const int32_t N = (int32_t)(t->shape[0] / G), Mv = M;
    const uint64_t wo = woff(e, layer, wn) + (uint64_t)g * N * K, so = woff(e, layer, sn) + (uint64_t)g * N * (K / 32);  // fp8: a byte a weight
    const uint32_t ld[4] = {ldx, ldy, 0, 0};
    dsn_arg a[] = {AT(wbuf(e, layer), wo), AT(wbuf(e, layer), so), AT(xq, xo), AT(y, yo), VAL(K), VAL(N), VAL(Mv), VAL(ld)};
    const int nax = e->pso[P_NAXQMM8] >= 0, bn = nax ? 64 : 32;  // the matrix units' tile is 64 wide
    run(e, b, nax ? P_NAXQMM8 : P_QMM8, a, 8, (uint32_t)(N + bn - 1) / (uint32_t)bn, (uint32_t)(M + 31) / 32, 1, 128, 1);
}

static void qmm8(dsn_engine *e, dsn_batch *b, int xq, int layer, const char *name, int y, int32_t K, int M) {
    qmm8_at(e, b, xq, 0, 0, layer, name, 0, 1, y, 0, 0, K, M);
}

// Rows [r0, r0 + L) of a prefill buffer (row stride rs bytes) to rows [0, L) of a forward buffer,
// or back
static void pf_copy(dsn_engine *e, dsn_batch *b, int from, uint64_t fo, int to, uint64_t to_off, uint64_t bytes) {
    LABEL("prefill.copy");
    copy(e, b, from, fo, to, to_off, (uint32_t)(bytes / 2));
}

// A block's experts, as soon as it has routed: the cached ones count as used this layer (pf_moe
// needs them all, so none may be evicted), and the missing ones start reading while the next
// blocks compute. The caller moves the tick on at each layer's start.
static int pf_fetch(dsn_engine *e, int layer, int mr, int L) {
    const int n_exp = e->bd.args.n_routed_experts, k = e->bd.args.n_activated_experts;
    const uint32_t *ids = (const uint32_t *)C(e->pids) + (size_t)mr * MAX_K;  // the block's rows in the MoE's buffers
    for (int r = 0; r < L; r++)
        for (int j = 0; j < k; j++) {
            const int x = (int)ids[r * MAX_K + j];
            if (x < 0 || x >= n_exp) return fail(e, "layer %d: router id %d", layer, x);
            const int key = layer * n_exp + x;
            int s = e->slot_of[key];
            if (s >= 0) {
                if (e->slot_used[s] != e->tick) e->st.expert_hits++;
                if (e->slot_guess[s]) {  // read ahead for this layer, and used
                    e->st.spec_used++;
                    if (e->n_pf_new < 1024) e->pf_new[e->n_pf_new++] = s;
                }
                e->slot_used[s] = e->tick;
                e->slot_guess[s] = 0;
                continue;
            }
            if ((s = claim_slot(e, key)) < 0) return -1;
            start_read(e, layer, x, s, READQ_DEMAND);
            e->st.expert_misses++;
            if (e->n_pf_new < 1024) e->pf_new[e->n_pf_new++] = s;
        }
    return 0;
}

// prefill_fast at a layer whose attention input is ready for every row (pai): attention()'s
// projections over rows [rb, n) through the matmul kernels, so each block only copies its rows in
// (attn_split). pqr ends as the qrq rows, pq as roped q, pkn as the finished kv rows.
static void pf_attn_pre(dsn_engine *e, dsn_batch *b, int layer, int rb, int n) {
    const dsn_args *A = &e->bd.args;
    const uint32_t D = (uint32_t)A->dim, HD = (uint32_t)A->head_dim, H = (uint32_t)A->n_heads, QL = (uint32_t)A->q_lora_rank;
    const int inv = A->compress_ratios[layer] ? e->inv_comp : e->inv_base, m = n - rb;
    const uint32_t zero = 0;
    LABEL("attn.proj");
    act_quant(e, b, e->pai, (uint64_t)rb * D * 2, e->pxq, (uint64_t)rb * D * 2, (uint32_t)m * D);
    qmm8_at(e, b, e->pxq, (uint64_t)rb * D * 2, 0, layer, "attn.wq_a", 0, 1, e->pqa, (uint64_t)rb * QL * 2, 0, (int32_t)D, m);
    qmm8_at(e, b, e->pxq, (uint64_t)rb * D * 2, 0, layer, "attn.wkv", 0, 1, e->pkv, (uint64_t)rb * HD * 2, 0, (int32_t)D, m);
    rms_rows(e, b, e->pqa, (uint64_t)rb * QL * 2, layer, "attn.q_norm.weight", e->pqr, (uint64_t)rb * QL * 2, QL, m);
    act_quant(e, b, e->pqr, (uint64_t)rb * QL * 2, e->pqr, (uint64_t)rb * QL * 2, (uint32_t)m * QL);
    qmm8_at(e, b, e->pqr, (uint64_t)rb * QL * 2, 0, layer, "attn.wq_b", 0, 1, e->pq, (uint64_t)rb * H * HD * 2, 0, (int32_t)QL, m);
    rope(e, b, e->pq, (uint64_t)rb * H * HD * 2, (uint32_t)m * H, HD, e->pposb, (uint64_t)rb * 4, inv, H, zero);
    rms_rows(e, b, e->pkv, (uint64_t)rb * HD * 2, layer, "attn.kv_norm.weight", e->pkn, (uint64_t)rb * HD * 2, HD, m);
    rope(e, b, e->pkn, (uint64_t)rb * HD * 2, (uint32_t)m, HD, e->pposb, (uint64_t)rb * 4, inv, 1, zero);
    act_quant(e, b, e->pkn, (uint64_t)rb * HD * 2, e->pkn, (uint64_t)rb * HD * 2, (uint32_t)m * HD);
}

// the rest of attention for rows [lo, hi), whose core output sits in pq: inverse rope, act_quant,
// wo_a group by group, act_quant, wo_b into pao
static void pf_attn_post(dsn_engine *e, dsn_batch *b, int layer, int lo, int hi) {
    const dsn_args *A = &e->bd.args;
    const uint32_t D = (uint32_t)A->dim, HD = (uint32_t)A->head_dim, H = (uint32_t)A->n_heads, OG = (uint32_t)A->o_groups;
    const uint32_t N = (uint32_t)A->o_lora_rank, K = H * HD / OG, one = 1;
    const int inv = A->compress_ratios[layer] ? e->inv_comp : e->inv_base, m = hi - lo;
    const st_tensor *wt = st_find(dfile(e, layer), "attn.wo_a.weight");
    if (!wt || wt->shape[0] != (int64_t)OG * N) {
        fail(e, "layer %d: attn.wo_a isn't %u groups of o_lora_rank rows", layer, OG);
        return;
    }
    LABEL("attn.out");
    const uint64_t qo = (uint64_t)lo * H * HD * 2, ao = (uint64_t)lo * OG * N * 2;
    rope(e, b, e->pq, qo, (uint32_t)m * H, HD, e->pposb, (uint64_t)lo * 4, inv, H, one);
    act_quant(e, b, e->pq, qo, e->pq, qo, (uint32_t)m * H * HD);
    for (uint32_t g = 0; g < OG; g++)
        qmm8_at(e, b, e->pq, qo + (uint64_t)g * K * 2, H * HD, layer, "attn.wo_a", (int)g, (int)OG, e->poa, ao + (uint64_t)g * N * 2, OG * N,
                (int32_t)K, m);
    act_quant(e, b, e->poa, ao, e->poa, ao, (uint32_t)m * OG * N);
    qmm8_at(e, b, e->poa, ao, 0, layer, "attn.wo_b", 0, 1, e->pao, (uint64_t)lo * D * 2, 0, (int32_t)(OG * N), m);
}

// prefill_ahead: once a stretch has routed, the next layer's router on the same rows guesses that
// layer's experts, and the missing ones are read behind the demand reads (speculate), so the next
// layer's reads overlap this layer's MoE and the next one's attention
static void pf_guess(dsn_engine *e, int layer, int mr, int L) {
    const int k = e->bd.args.n_activated_experts;
    if (!e->pf_ahead || layer + 1 >= e->bd.args.n_layers) return;
    const uint32_t *ids = (const uint32_t *)C(e->pnids) + (size_t)mr * MAX_K;
    // an expert is read once pf_votes rows have guessed it: over many rows the wrong guesses name
    // nearly every expert, each by few rows
    for (int r = 0; r < L && !e->bad; r++)
        for (int j = 0; j < k; j++) {
            const uint32_t x = ids[(size_t)r * MAX_K + j];
            if (x < 1024 && ++e->pf_vote[x] == e->pf_votes) speculate(e, layer + 1, 1, &x, 1);
        }
}

#define PF_ROUTE 16  // rows routed together, so their experts' reads start while the rest compute
#define PF_ROUTE_SPLIT 64  // with attn_split on 256 rows or more, as wo_a and wo_b run per routed stretch through 32-row tiles

// rows [lo, hi) from attention's output (pao) to the routers, each op over all of them: the ffn hc
// mix and norm into pffn, and the picks into pids and prw; those three hold the layer's rows from
// rb on, from row 0
static void pf_route(dsn_engine *e, dsn_batch *b, int layer, int rb, int lo, int hi) {
    const dsn_args *A = &e->bd.args;
    const uint32_t D = (uint32_t)A->dim;
    const uint64_t XS = (uint64_t)4 * D * 2, MS = (uint64_t)A->n_layers * 24 * 4, mo = (uint64_t)layer * 24 * 4;
    const int m = hi - lo;
    LABEL("hc");
    hc_post_rows(e, b, e->pao, (uint64_t)lo * D * 2, D * 2, e->px, (uint64_t)lo * XS, XS, e->pmixa, (uint64_t)lo * MS + mo, MS, e->ps2,
                 (uint64_t)lo * XS, m);
    hc_mix_rows(e, b, e->ps2, (uint64_t)lo * XS, XS, layer, "ffn", e->pmixf, (uint64_t)lo * MS + mo, MS, e->phcpart, m);
    hc_pre_rows(e, b, e->ps2, (uint64_t)lo * XS, XS, e->pmixa, (uint64_t)lo * MS + mo, MS, e->pt1, (uint64_t)lo * D * 2, D * 2, m);
    rms_rows(e, b, e->pt1, (uint64_t)lo * D * 2, layer, "ffn_norm.weight", e->pffn, (uint64_t)(lo - rb) * D * 2, D, m);
    LABEL("moe.router");
    router_rows(e, b, layer, e->pffn, (uint64_t)(lo - rb) * D * 2, D * 2, e->plog, e->pids, e->prw, lo - rb, m);
    if (e->pf_ahead && layer + 1 < A->n_layers)  // a guess at the next layer's experts (pf_guess)
        router_rows(e, b, layer + 1, e->pffn, (uint64_t)(lo - rb) * D * 2, D * 2, e->pnlog, e->pnids, e->pnrw, lo - rb, m);
}

// The layer's MoE over all n rows: the shared expert in blocks of rows, and the routed experts
// one by one, each read once and run on all its rows in groups of 4. Each row's arithmetic is a
// decoding step's, so its output is bit-identical. With prefill_fast, the shared expert and the
// routed ones go through the matmul kernels instead (32-row tiles): equal to rounding.
static int pf_moe(dsn_engine *e, int layer, int n) {
    const dsn_args *A = &e->bd.args;
    const uint32_t D = (uint32_t)A->dim, I = (uint32_t)A->moe_inter_dim, k = (uint32_t)A->n_activated_experts;
    const int n_exp = A->n_routed_experts;
    const float limit = (float)A->swiglu_limit;
    const uint32_t zero = 0, use = 1, np = (uint32_t)n * k;
    // the experts the rows route to, and each one's (row, j) pairs
    const uint32_t *ids = C(e->pids);
    const float *rw = C(e->prw);
    float *rw2 = C(e->prw2);
    static int count[1024], first[1024], next[PF_CAP * MAX_K];
    if (n_exp > 1024) return fail(e, "%d experts per layer; prefill handles 1024", n_exp);
    for (int x = 0; x < n_exp; x++) count[x] = 0, first[x] = -1;
    for (uint32_t p = np; p-- > 0;) {  // listed in pair order
        const uint32_t r = p / k, j = p % k, x = ids[r * MAX_K + j];
        if (x >= (uint32_t)n_exp) return fail(e, "layer %d: router id %u", layer, x);
        next[p] = first[x], first[x] = (int)p, count[x]++;
        rw2[p] = rw[r * MAX_K + j];
    }
    // their records, which pf_fetch claimed as each block routed
    int slot[1024];
    for (int x = 0; x < n_exp; x++) slot[x] = count[x] ? e->slot_of[layer * n_exp + x] : -1;
    for (int x = 0; x < n_exp; x++)
        if (count[x] && slot[x] < 0) return fail(e, "layer %d: expert %d wasn't fetched", layer, x);
    // exact: groups of up to 4 pairs per expert; for w1 and w3, input row r into pair row p; for
    // w2, pair row p into itself. Fast: tiles of up to 32 pairs per expert, over the pairs in
    // expert order (xr: each pair's input row for w1 and w3; yr: the pair's row)
    uint32_t *g13 = C(e->pgroups), *g2 = g13 + (size_t)np * 18, *tl = C(e->ptiles), *xr = C(e->pxr), *yr = C(e->pyr);
    uint32_t ng = 0, q = 0;
    const int fast = e->prefill_fast;
    for (int x = 0; x < n_exp; x++)
        for (int p = first[x]; p >= 0; ng++) {
            if (fast) {
                tl[4 * ng] = (uint32_t)slot[x], tl[4 * ng + 2] = q;
                uint32_t m = 0;
                for (; m < 32 && p >= 0; m++, p = next[p], q++) xr[q] = (uint32_t)p / k, yr[q] = (uint32_t)p;
                tl[4 * ng + 1] = m;
                continue;
            }
            uint32_t *a = g13 + (size_t)ng * 18, *c = g2 + (size_t)ng * 18;
            a[0] = c[0] = (uint32_t)slot[x];
            uint32_t m = 0;
            for (; m < 4 && p >= 0; m++, p = next[p]) a[2 + m] = (uint32_t)p / k, a[10 + m] = c[2 + m] = c[10 + m] = (uint32_t)p;
            a[1] = c[1] = m;
        }
    for (int x = 0; x < n_exp; x++)
        if (slot[x] >= 0) wait_slot(e, slot[x]);
    if (dsn_readq_failed(e->rq)) return fail(e, "reading an expert of layer %d failed", layer);

    dsn_batch *b = dsn_batch_begin(e->g);
    LABEL("moe.shared");
    act_quant(e, b, e->pffn, 0, e->pxq, 0, (uint32_t)n * D);
    if (fast) {
        qmm8(e, b, e->pxq, layer, "ffn.shared_experts.w1", e->pgs, (int32_t)D, n);
        qmm8(e, b, e->pxq, layer, "ffn.shared_experts.w3", e->pus, (int32_t)D, n);
    }
    for (int r0 = 0; r0 < n && !fast; r0 += PF_BLOCK) {
        const int L = n - r0 < PF_BLOCK ? n - r0 : PF_BLOCK;
        qmv8_rows_at(e, b, e->pxq, (uint64_t)r0 * D * 2, layer, "ffn.shared_experts.w1", e->pgs, (uint64_t)r0 * I * 2, (int32_t)D, L);
        qmv8_rows_at(e, b, e->pxq, (uint64_t)r0 * D * 2, layer, "ffn.shared_experts.w3", e->pus, (uint64_t)r0 * I * 2, (int32_t)D, L);
    }
    {
        dsn_arg s[] = {BUF(e->pgs), BUF(e->pus), BUF(e->prw), BUF(e->phs), VAL(I), VAL(limit), VAL(zero)};
        run(e, b, P_SWIGLU, s, 7, (I + 255) / 256, (uint32_t)n, 1, 256, 1);
    }
    act_quant(e, b, e->phs, 0, e->phq, 0, (uint32_t)n * I);
    if (fast) qmm8(e, b, e->phq, layer, "ffn.shared_experts.w2", e->psh, (int32_t)I, n);
    for (int r0 = 0; r0 < n && !fast; r0 += PF_BLOCK) {
        const int L = n - r0 < PF_BLOCK ? n - r0 : PF_BLOCK;
        qmv8_rows_at(e, b, e->phq, (uint64_t)r0 * I * 2, layer, "ffn.shared_experts.w2", e->psh, (uint64_t)r0 * D * 2, (int32_t)I, L);
    }
    LABEL("moe.routed");
    const dsn_expert_file *ef = &e->bd.experts[layer];
    const dsn_proj *p1 = &ef->proj[0], *p3 = &ef->proj[1], *p2 = &ef->proj[2];
    if (p1->in != p3->in || p1->out != p3->out || p1->out % 8 || p1->in % 512 || p2->out % 8)
        return fail(e, "layer %d: expert shapes prefill doesn't handle", layer);
    struct {
        uint64_t slot_stride, q_off[2], s_off[2];
        int32_t K, N;
        uint32_t slots0, n;
    } a13 = {e->slot_stride, {p1->q_off, p3->q_off}, {p1->s_off, p3->s_off}, p1->in, p1->out, (uint32_t)e->slots0, ng},
      a2 = {e->slot_stride, {p2->q_off, p2->q_off}, {p2->s_off, p2->s_off}, p2->in, p2->out, (uint32_t)e->slots0, ng};
    const int fast2 = p2->in % 512 == 0;
    const int gk = e->pso[P_NAXGQMM4] >= 0 ? P_NAXGQMM4 : P_GQMM4;  // the matrix units when there
    const uint32_t gbn = gk == P_NAXGQMM4 ? 64 : 32;
    if (fast) {
        dsn_arg a[] = {BUF(e->slab[0]), BUF(e->pxq), BUF(e->pge), BUF(e->ptiles), VAL(a13), BUF(e->slab[1]), BUF(e->pue), BUF(e->pxr), BUF(e->pyr)};
        run(e, b, gk, a, 9, (uint32_t)(p1->out + gbn - 1) / gbn, 1, 2 * ng, 128, 1);
    } else {
        dsn_arg a[] = {BUF(e->slab[0]), BUF(e->pxq), BUF(e->pge), BUF(e->pgroups), VAL(a13), BUF(e->slab[1]), BUF(e->pue)};
        run(e, b, P_GROWS4F, a, 7, 1, (uint32_t)p1->out / 8, 2 * ng, 32, 2);
    }
    {
        dsn_arg s[] = {BUF(e->pge), BUF(e->pue), BUF(e->prw2), BUF(e->phe), VAL(I), VAL(limit), VAL(use)};
        run(e, b, P_SWIGLU, s, 7, (I + 255) / 256, np, 1, 256, 1);
    }
    act_quant(e, b, e->phe, 0, e->phe, 0, np * I);
    if (fast) {
        // w2 reads each pair's own row of phe
        dsn_arg a[] = {BUF(e->slab[0]), BUF(e->phe), BUF(e->poe), BUF(e->ptiles), VAL(a2), BUF(e->slab[1]), BUF(e->poe), BUF(e->pyr), BUF(e->pyr)};
        run(e, b, gk, a, 9, (uint32_t)(p2->out + gbn - 1) / gbn, 1, ng, 128, 1);
    } else {
        dsn_arg a[] = {BUF(e->slab[0]), BUF(e->phe), BUF(e->poe), AT(e->pgroups, (uint64_t)np * 18 * 4), VAL(a2), BUF(e->slab[1]), BUF(e->poe)};
        run(e, b, fast2 ? P_GROWS4F : P_GROWS4, a, 7, 1, (uint32_t)p2->out / 8, ng, 32, 2);
    }
    {
        // every row's sum in one dispatch: row r adds pairs r * k .. in the router's order
        const uint32_t rs[4] = {D, k, 0, 0};
        dsn_arg s[] = {BUF(e->psh), BUF(e->poe), BUF(e->pmo), VAL(D), VAL(k), BUF(e->pat), VAL(rs)};
        run(e, b, P_MOESUM, s, 7, (D + 255) / 256, 1, (uint32_t)n, 256, 1);
    }
    return end_batch(e, b) ? fail(e, "layer %d: prefill moe", layer) : 0;
}

// One span of a prefill: up to pf_span tokens, layer by layer, each layer over the span's rows in
// chunks of pf_rows (dsn_engine_prefill splits a longer prompt into spans)
static int pf_span(dsn_engine *e, const int *tokens, const int total, int keep, float *logits, int all_rows, char *err, size_t errlen) {
    const dsn_args *A = &e->bd.args;
    const uint32_t D = (uint32_t)A->dim, V = (uint32_t)A->vocab_size;
    const uint64_t XS = (uint64_t)4 * D * 2, MS = (uint64_t)A->n_layers * 24 * 4, TK = (uint64_t)A->index_topk * 4;
    const uint32_t HD = (uint32_t)A->head_dim, QL = (uint32_t)A->q_lora_rank;
    const uint64_t QB = (uint64_t)A->n_heads * HD * 2, newrow = (uint64_t)A->window_size * HD * 2;  // a q row's bytes; the ring's new rows
    double t0 = now_s();
    e->bad = 0;
    e->n_pend = 0;
    if (total < 1 || total > e->pf_span) {
        snprintf(err, errlen, "%d tokens in one prefill; at most %d", total, e->pf_span);
        return -1;
    }
    for (int r = 0; r < total; r++)
        if (tokens[r] < 0 || tokens[r] >= A->vocab_size) {
            snprintf(err, errlen, "token %d out of range", tokens[r]);
            return -1;
        }
    if (pf_alloc(e)) {
        snprintf(err, errlen, "%s", e->err);
        return -1;
    }
    const int pos_first = e->pos, cid_first = (int)e->n_cids;
    // More rows than a chunk holds: what a row carries from layer to layer (its streams, ffn mixes,
    // top-k and candidate mask) lives in the span's own buffers, and each chunk's rows are copied
    // into the chunk's buffers and back around its turn at a layer.
    const int multi = total > e->pf_rows;
    int sx = e->px, smixf = e->pmixf, stopk = e->ptopk, scand = e->pcand;
    if (multi) {
        sx = alloc(e, (size_t)total * XS), smixf = alloc(e, (size_t)total * MS), stopk = alloc(e, (size_t)total * TK);
        scand = alloc(e, (size_t)total * COMP_CAP);
        if (e->bad) {
            snprintf(err, errlen, "%s", e->err);
            return -1;
        }
    }
    for (int r = 0; r < total; r++) {
        if (e->n_cids == e->cap_cids) {
            e->cap_cids = e->cap_cids ? e->cap_cids * 2 : 4096;
            e->cids = realloc(e->cids, e->cap_cids * sizeof *e->cids);
        }
        e->cids[e->n_cids++] = ((const int64_t *)e->tmap.data)[tokens[r]];
    }
    // the embeddings into every row's streams
    dsn_batch *b = dsn_batch_begin(e->g);
    LABEL("embed");
    for (int r0 = 0; r0 < total; r0 += PF_BLOCK) {
        const int L = total - r0 < PF_BLOCK ? total - r0 : PF_BLOCK;
        for (int r = 0; r < L; r++) {
            memcpy((char *)C(e->head_x) + (size_t)r * D * 2, e->bd.embed + (size_t)tokens[r0 + r] * D, D * 2);
            dsn_arg a[] = {AT(e->head_x, (uint64_t)r * D * 2), AT(sx, (uint64_t)(r0 + r) * XS), VAL(D)};
            run(e, b, P_REP4, a, 3, (D + 255) / 256, 4, 1, 256, 1);
        }
        if (end_batch(e, b)) fail(e, "prefill embed");  // head_x is reused by the next block
        b = dsn_batch_begin(e->g);
    }
    int last_source = 0;
    for (int l = 0; l < A->n_layers; l++)
        if (e->is_source[l]) last_source = l;
    const int rkeep = keep < 0 || keep > total ? total : keep;
    for (int layer = 0; layer < A->n_layers && !e->bad; layer++) {
        const int ratio = A->compress_ratios[layer];
        // bounded replay: the layers after the last KV source see only the last rkeep rows, and
        // no window position before them.
        const int first = layer > last_source ? total - rkeep : 0;
        if (first == total) break;
        e->win_floor = first ? pos_first + first : 0;
        e->tick++;  // the layer's experts are pinned from here (pf_fetch), through all its chunks
        memset(e->pf_vote, 0, sizeof e->pf_vote);
        e->pin_tick = e->tick;
        // The layer over every row before the next layer, a chunk of rows at a time, so each expert
        // is read once for the whole span. In a chunk's buffers its rows start at row 0.
        for (int c0 = first; c0 < total && !e->bad; c0 += e->pf_rows) {
        const int n = total - c0 < e->pf_rows ? total - c0 : e->pf_rows, rb = 0, pos0 = pos_first + c0, cid0 = cid_first + c0;
        if (multi) {
            pf_copy(e, b, sx, (uint64_t)c0 * XS, e->px, 0, (uint64_t)n * XS);
            pf_copy(e, b, smixf, (uint64_t)c0 * MS, e->pmixf, 0, (uint64_t)n * MS);
            if (ratio) pf_copy(e, b, stopk, (uint64_t)c0 * TK, e->ptopk, 0, (uint64_t)n * TK);
            if (ratio && layer > A->candidate_source_layer) pf_copy(e, b, scand, (uint64_t)c0 * COMP_CAP, e->pcand, 0, (uint64_t)n * COMP_CAP);
        }
        if (e->prefill_fast)
            for (int r = 0; r < n; r++) ((int32_t *)C(e->pposb))[r] = pos0 + r;
        // Attention's input over all rows, one dispatch per op; at the Engram layers and DSpark's
        // three, whose ops go row by row, in the blocks below instead
        const uint64_t mo = (uint64_t)layer * 24 * 4;
        const int m = n - rb, block_in = e->engram_of[layer] >= 0 || layer >= A->n_layers - 3;
        if (!block_in) {
            LABEL("hc");
            hc_mix_rows(e, b, e->px, (uint64_t)rb * XS, XS, layer, "attn", e->pmixa, (uint64_t)rb * MS + mo, MS, e->phcpart, m);
            if (layer) hc_pre_rows(e, b, e->px, (uint64_t)rb * XS, XS, e->pmixf, (uint64_t)rb * MS + mo - 24 * 4, MS, e->pt1, (uint64_t)rb * D * 2, D * 2, m);
            else hc_pre_rows(e, b, e->px, (uint64_t)rb * XS, XS, e->pre0, 0, 0, e->pt1, (uint64_t)rb * D * 2, D * 2, m);
            rms_rows(e, b, e->pt1, (uint64_t)rb * D * 2, layer, "attn_norm.weight", e->pai, (uint64_t)rb * D * 2, D, m);
        }
        // prefill_fast: attention's projections over all rows here, and per routed stretch below
        const int split = e->prefill_fast && !block_in, route = split && m >= 4 * PF_ROUTE_SPLIT ? PF_ROUTE_SPLIT : PF_ROUTE;
        if (split) pf_attn_pre(e, b, layer, rb, n);
        // attention a block of rows at a time, in order, pipelined: blocks alternate halves of the
        // values the CPU writes while encoding (positions, window keys, Engram rows), so block i + 1
        // is encoded and committed while the GPU runs block i. Two blocks back used the same half
        // and has finished by then.
        // Every PF_ROUTE rows (PF_ROUTE_SPLIT with attn_split), the stretch from attention's output
        // to the routers runs over them, and once that batch has finished their experts start reading
        // (pf_fetch), while the GPU goes on with the next blocks' attention.
        dsn_batch *prev = NULL;
        int lo = rb, prev_lo = -1, prev_hi = -1;
        const int blk = split ? PF_BLOCK_SPLIT : PF_BLOCK;
        for (int r0 = rb; r0 < n && !e->bad; r0 += blk) {
            const int L = n - r0 < blk ? n - r0 : blk;
            e->half = ((r0 - rb) / blk) & 1;
            e->pos = pos0 + r0;
            for (int r = 0; r < L; r++) ((int32_t *)C(e->posb))[e->half * FW_MAX + r] = e->pos + r;
            if (block_in) {
                if (e->engram_of[layer] >= 0 && read_engram_rows(e, cid0 + r0, L)) break;
                pf_copy(e, b, e->px, (uint64_t)r0 * XS, e->x, 0, L * XS);
                pf_copy(e, b, e->pmixf, (uint64_t)r0 * MS, e->mix_f, 0, L * MS);
                front_in(e, b, layer, L);
                pf_copy(e, b, e->x, 0, e->px, (uint64_t)r0 * XS, L * XS);  // Engram's gated streams are the layer's input
                pf_copy(e, b, e->mix_a, 0, e->pmixa, (uint64_t)r0 * MS, L * MS);
            } else {
                pf_copy(e, b, e->pai, (uint64_t)r0 * D * 2, e->attn_in, 0, (uint64_t)L * D * 2);
            }
            if (ratio) {
                pf_copy(e, b, e->ptopk, (uint64_t)r0 * TK, e->topk, 0, L * TK);
                pf_copy(e, b, e->pcand, (uint64_t)r0 * COMP_CAP, e->cand, 0, (uint64_t)L * COMP_CAP);
            }
            if (split) {  // the rows pf_attn_pre made: q, qrq for the indexer, the new kv rows
                pf_copy(e, b, e->pq, (uint64_t)r0 * QB, e->q, 0, (uint64_t)L * QB);
                pf_copy(e, b, e->pqr, (uint64_t)r0 * QL * 2, e->qrq, 0, (uint64_t)L * QL * 2);
                pf_copy(e, b, e->pkn, (uint64_t)r0 * HD * 2, e->ring[layer], newrow, (uint64_t)L * HD * 2);
            }
            e->attn_split = split;
            attention(e, b, layer, L, 0);
            e->attn_split = 0;
            if (e->bad) break;
            if (split) pf_copy(e, b, e->o, 0, e->pq, (uint64_t)r0 * QB, (uint64_t)L * QB);  // q's rows are done with
            else pf_copy(e, b, e->attn_out, 0, e->pao, (uint64_t)r0 * D * 2, (uint64_t)L * D * 2);
            if (ratio) {
                pf_copy(e, b, e->topk, 0, e->ptopk, (uint64_t)r0 * TK, L * TK);
                pf_copy(e, b, e->cand, 0, e->pcand, (uint64_t)r0 * COMP_CAP, (uint64_t)L * COMP_CAP);
            }
            int hi = -1;
            if (r0 + L == n || (r0 + L - rb) % route == 0) {
                if (split) pf_attn_post(e, b, layer, lo, r0 + L);
                pf_route(e, b, layer, rb, lo, r0 + L), hi = r0 + L;
            }
            dsn_batch_commit(b);
            if (prev && end_batch(e, prev)) fail(e, "prefill layer %d", layer);
            if (prev_hi >= 0 && !e->bad && !pf_fetch(e, layer, prev_lo - rb, prev_hi - prev_lo)) pf_guess(e, layer, prev_lo - rb, prev_hi - prev_lo);
            prev = b, prev_lo = lo, prev_hi = hi;
            if (hi >= 0) lo = hi;
            b = dsn_batch_begin(e->g);
        }
        if (prev && end_batch(e, prev)) fail(e, "prefill layer %d", layer);
        if (prev_hi >= 0 && !e->bad && !pf_fetch(e, layer, prev_lo - rb, prev_hi - prev_lo)) pf_guess(e, layer, prev_lo - rb, prev_hi - prev_lo);
        // once the layer's last chunk has routed: drop what was guessed for it and not used
        if (e->pf_ahead && c0 + n == total) judge_guesses(e, layer);
        e->half = 0;
        if (e->bad || pf_moe(e, layer, m)) break;
        // after the experts, over all rows
        LABEL("hc");
        hc_post_rows(e, b, e->pmo, 0, D * 2, e->ps2, (uint64_t)rb * XS, XS, e->pmixf, (uint64_t)rb * MS + mo, MS, e->px, (uint64_t)rb * XS, m);
        if (multi) {
            pf_copy(e, b, e->px, 0, sx, (uint64_t)c0 * XS, (uint64_t)n * XS);
            pf_copy(e, b, e->pmixf, 0, smixf, (uint64_t)c0 * MS, (uint64_t)n * MS);
            if (ratio) pf_copy(e, b, e->ptopk, 0, stopk, (uint64_t)c0 * TK, (uint64_t)n * TK);
            if (ratio && layer == A->candidate_source_layer) pf_copy(e, b, e->pcand, 0, scand, (uint64_t)c0 * COMP_CAP, (uint64_t)n * COMP_CAP);
        }
        if (end_batch(e, b)) fail(e, "prefill layer %d", layer);
        b = dsn_batch_begin(e->g);
        }
        // pf_cold: the records this layer read go to the cold end, so the next layers' reads replace
        // them and not what decoding last used. One layer of a prompt needs about half its experts.
        if (e->pf_cold)
            for (int i = 0; i < e->n_pf_new; i++) e->slot_used[e->pf_new[i]] = 0;
        e->n_pf_new = 0;
    }
    e->win_floor = 0, e->half = 0;
    // the head: every row's logits, or the last row's; with bounded replay only the replayed rows
    // have them, and with none replayed none do
    for (int r0 = all_rows ? total - rkeep : total - 1; r0 < total && rkeep && !e->bad && logits; r0 += PF_BLOCK) {
        const int L = total - r0 < PF_BLOCK ? total - r0 : PF_BLOCK;
        pf_copy(e, b, sx, (uint64_t)r0 * XS, e->x, 0, L * XS);
        pf_copy(e, b, smixf, (uint64_t)r0 * MS, e->mix_f, 0, L * MS);
        head_rows(e, b, L);
        if (end_batch(e, b)) fail(e, "prefill head");
        b = dsn_batch_begin(e->g);
        if (!e->bad) head_logits(e, L, logits + (all_rows ? (size_t)r0 * V : 0));
    }
    if (b && end_batch(e, b) && !e->bad) fail(e, "batch");
    if (multi) dsn_gpu_free(e->g, sx), dsn_gpu_free(e->g, smixf), dsn_gpu_free(e->g, stopk), dsn_gpu_free(e->g, scand);
    e->pos = pos_first + total;
    if (e->bad) {
        snprintf(err, errlen, "%s", e->err);
        return -1;
    }
    e->fw_rows = 1;  // a trim after a prefill keeps everything
    e->st.steps += (uint64_t)total;
    e->st.step_s += now_s() - t0;
    return 0;
}

int dsn_engine_prefill(dsn_engine *e, const int *tokens, int n, int keep, float *logits, int all_rows, char *err, size_t errlen) {
    // a prompt longer than a span in spans of pf_span rows, in order, as consecutive forwards would
    // feed it; with bounded replay only the last span replays, and it carries at least keep tokens
    // (the reference's engine.py _prefill)
    const int V = e->bd.args.vocab_size, kk = keep > 0 ? keep : 0;
    for (int c0 = 0, m; c0 < n; c0 += m) {
        m = n - c0;
        if (m > e->pf_span) m = m - kk < e->pf_span ? m - kk : e->pf_span;
        const int last = c0 + m == n;
        float *lg = !logits ? NULL : all_rows ? logits + (size_t)c0 * V : last ? logits : NULL;
        if (pf_span(e, tokens + c0, m, keep >= 0 && !last ? 0 : keep, lg, all_rows, err, errlen)) return -1;
    }
    return 0;
}

int dsn_engine_trim(dsn_engine *e, int keep, char *err, size_t errlen) {
    const dsn_args *A = &e->bd.args;
    const int L = e->fw_rows;
    if (keep == L) return 0;
    if (keep < 1 || keep > L) {
        snprintf(err, errlen, "can't keep %d of the last forward's %d rows", keep, L);
        return -1;
    }
    const uint32_t HD = (uint32_t)A->head_dim, WIN = (uint32_t)A->window_size;
    const int P0 = e->pos - L;
    e->bad = 0;
    dsn_batch *b = dsn_batch_begin(e->g);
    for (int layer = 0; layer < A->n_layers; layer++) {
        // the dropped rows' slots get back the rows they replaced
        const int ring = e->ring[layer];
        for (int r = keep; r < L; r++) {
            const int slot = (P0 + r) % (int)WIN;
            copy(e, b, ring, (uint64_t)(WIN + FW_MAX + r) * HD * 2, ring, (uint64_t)slot * HD * 2, HD);
            e->ring_pos[layer][slot] = e->fw_ring_pos[layer][r];
        }
        // each compressor as row keep found it: the rows after are dropped by their counts
        if (e->is_source[layer]) {
            comp_t *c = &e->comp[layer];
            c->n = c->at_row[keep][0], c->n_index = c->at_row[keep][1], c->has_tail = c->at_row[keep][2];
            if (c->has_tail && A->compress_ratios[layer] > 1) {
                const uint64_t so = (uint64_t)keep * 2 * HD * 4;
                copy(e, b, c->tails, so, c->rows, 0, 2 * HD);
                copy(e, b, c->tails, so + HD * 4, c->rows, 2 * HD * 4, 2 * HD);
            }
        }
    }
    if (end_batch(e, b)) {
        snprintf(err, errlen, "%s", e->err);
        return -1;
    }
    e->pos = P0 + keep;
    e->n_cids -= (size_t)(L - keep);
    e->fw_rows = keep;
    return 0;
}

// ---- DSpark's draft layers (dspark.py: DSparkBlock, DSpark.seed and DSpark.draft)

#define DRAFT_B 5             // positions one draft covers: the next token, then noise tokens
#define DRAFT_NOISE 128799    // dspark_noise_token_id

static void f32_to_bf16_rows(uint16_t *dst, const npy_array *a);

// the stages' weights, and every draft expert's record, at the first draft
static int draft_init(dsn_engine *e) {
    const dsn_args *A = &e->bd.args;
    if (e->draft_ready) return 0;
    for (int j = 0; j < A->n_mtp_layers; j++)
        if (dsn_resident_load(e->g, &e->bd.mtp[j], &e->w[A->n_layers + j], e->err, sizeof e->err)) return fail(e, "%s", e->err);
    const uint64_t stride = e->bd.mtp_experts[0].stride, n = (uint64_t)A->n_mtp_layers * A->mtp_routed_experts;
    e->mslab = alloc(e, n * stride);
    if (e->bad) return -1;
    char *base = C(e->mslab);
    __block int failed = -1;
    dispatch_apply((size_t)n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        const int j = (int)i / A->mtp_routed_experts, x = (int)i % A->mtp_routed_experts;
        if (dsn_expert_read(&e->bd.mtp_experts[j], x, base + i * stride)) failed = (int)i;
    });
    if (failed >= 0) return fail(e, "reading draft expert %d failed", failed);
    e->draft_ready = 1;
    return 0;
}

// main_x = rms_norm(main_proj(hidden), main_norm) for the hidden state at hidden + ho
static void draft_main_x(dsn_engine *e, dsn_batch *b, uint64_t ho) {
    const dsn_args *A = &e->bd.args;
    const uint32_t D = (uint32_t)A->dim;
    linear8(e, b, e->hidden, ho, e->xq, A->n_layers, "main_proj", e->t1, 0, (int32_t)(3 * D));
    rms_norm(e, b, e->t1, 0, A->n_layers, "main_norm.weight", e->main_x, 0, D);
}

// stage j's window gets main_x's kv row at the position in dposb[pi]: Attention's kv path on it
static void draft_seed_stage(dsn_engine *e, dsn_batch *b, int j, int p, uint32_t pi) {
    const dsn_args *A = &e->bd.args;
    const uint32_t D = (uint32_t)A->dim, HD = (uint32_t)A->head_dim, WIN = (uint32_t)A->window_size, zero = 0;
    const int layer = A->n_layers + j, slot = p % (int)WIN;
    const uint64_t so = (uint64_t)slot * HD * 2;
    linear8(e, b, e->main_x, 0, e->xq, layer, "attn.wkv", e->t1, 0, (int32_t)D);
    rms_norm(e, b, e->t1, 0, layer, "attn.kv_norm.weight", e->mring[j], so, HD);
    rope(e, b, e->mring[j], so, 1, HD, e->dposb, (uint64_t)pi * 4, e->inv_base, 1, zero);
    act_quant(e, b, e->mring[j], so, e->mring[j], so, HD);
    e->mring_pos[j][slot] = p;
}

int dsn_engine_seed(dsn_engine *e, int row0, int n, char *err, size_t errlen) {
    const dsn_args *A = &e->bd.args;
    const uint32_t D = (uint32_t)A->dim;
    if (row0 < 0 || n < 0 || row0 + n > e->fw_rows) {
        snprintf(err, errlen, "rows %d..%d aren't in the last forward's %d", row0, row0 + n - 1, e->fw_rows);
        return -1;
    }
    if (!n) return 0;
    e->bad = 0;
    if (draft_init(e)) {
        snprintf(err, errlen, "%s", e->err);
        return -1;
    }
    const int P0 = e->pos - e->fw_rows;
    dsn_batch *b = dsn_batch_begin(e->g);
    for (int r = row0; r < row0 + n; r++) {
        // each row's position gets its own slot in dposb: the CPU writes them all before the GPU runs
        const uint32_t pi = 8 + (uint32_t)(r - row0);
        ((int32_t *)C(e->dposb))[pi] = P0 + r;
        draft_main_x(e, b, (uint64_t)r * 3 * D * 2);
        for (int j = 0; j < A->n_mtp_layers; j++) draft_seed_stage(e, b, j, P0 + r, pi);
    }
    if (end_batch(e, b)) {
        snprintf(err, errlen, "%s", e->err);
        return -1;
    }
    return 0;
}

// a stage's attention over the block: the window's seeded rows at positions (p - window, p], then
// the block's own rows, which every row sees in both directions (dspark.py attn_dspark)
static void draft_attention(dsn_engine *e, dsn_batch *b, int j, int p) {
    const dsn_args *A = &e->bd.args;
    const uint32_t D = (uint32_t)A->dim, HD = (uint32_t)A->head_dim, H = (uint32_t)A->n_heads, QL = (uint32_t)A->q_lora_rank;
    const uint32_t WIN = (uint32_t)A->window_size, OG = (uint32_t)A->o_groups;
    const int layer = A->n_layers + j, L = DRAFT_B, ring = e->mring[j];
    const uint32_t zero = 0, one = 1, per_q = H;
    const uint64_t newrow = (uint64_t)WIN * HD * 2;
    draft_seed_stage(e, b, j, p, 0);

    act_quant(e, b, e->attn_in, 0, e->xq, 0, (uint32_t)L * D);
    const uint64_t kvo = (uint64_t)L * QL * 2;
    qmv8_rows(e, b, e->xq, layer, "attn.wq_a", e->t1, 0, (int32_t)D, L);
    qmv8_rows(e, b, e->xq, layer, "attn.wkv", e->t1, kvo, (int32_t)D, L);
    rms_rows(e, b, e->t1, 0, layer, "attn.q_norm.weight", e->qr, 0, QL, L);
    act_quant(e, b, e->qr, 0, e->qrq, 0, (uint32_t)L * QL);
    qmv8_rows(e, b, e->qrq, layer, "attn.wq_b", e->q, 0, (int32_t)QL, L);
    rope(e, b, e->q, 0, (uint32_t)L * H, HD, e->dposb, 4, e->inv_base, per_q, zero);
    rms_rows(e, b, e->t1, kvo, layer, "attn.kv_norm.weight", ring, newrow, HD, L);
    rope(e, b, ring, newrow, (uint32_t)L, HD, e->dposb, 4, e->inv_base, 1, zero);
    act_quant(e, b, ring, newrow, ring, newrow, (uint32_t)L * HD);

    // the keys, in the reference's order: valid window slots ascending, then the block
    int32_t *keys = (int32_t *)C(e->dkeys) + (size_t)j * (WIN + FW_MAX);
    uint32_t nk = 0;
    for (uint32_t s = 0; s < WIN; s++) {
        const int q = e->mring_pos[j][s];
        if (q >= 0 && q > p - (int)WIN && q <= p) keys[nk++] = (int)s;
    }
    for (int r = 0; r < L; r++) keys[nk++] = (int)WIN + r;
    const uint64_t ko = (uint64_t)j * (WIN + FW_MAX) * 4;
    float scale = 1.0f / sqrtf((float)HD);
    uint32_t nc = 0;
    for (int r = 0; r < L; r++) {
        const uint64_t qo = (uint64_t)r * H * HD * 2;
        dsn_arg a[] = {AT(e->q, qo), BUF(ring), AT(e->dkeys, ko), BUF(ring), AT(e->dkeys, ko), AT(wbuf(e, layer), woff(e, layer, "attn.attn_sink")),
                       AT(e->o, qo), VAL(HD), VAL(nk), VAL(nc), VAL(scale)};
        run(e, b, P_ATTN, a, 11, H / ATTN_HEADS, 1, 1, 1024, 1);
    }
    rope(e, b, e->o, 0, (uint32_t)L * H, HD, e->dposb, 4, e->inv_base, per_q, one);
    act_quant(e, b, e->o, 0, e->o, 0, (uint32_t)L * H * HD);
    const st_tensor *wt = st_find(dfile(e, layer), "attn.wo_a.weight");
    const int32_t N = (int32_t)(wt->shape[0] / OG), K = (int32_t)(H * HD / OG);
    for (int r = 0; r < L; r++) {
        dsn_arg q8[] = {AT(wbuf(e, layer), woff(e, layer, "attn.wo_a.weight")), AT(wbuf(e, layer), woff(e, layer, "attn.wo_a.scales")),
                        AT(e->o, (uint64_t)r * H * HD * 2), AT(e->oa, (uint64_t)r * OG * N * 2), VAL(K), VAL(N)};
        run(e, b, P_GQMV8F, q8, 6, 1, (uint32_t)(N + 7) / 8, OG, 32, 2);
    }
    act_quant(e, b, e->oa, 0, e->oaq, 0, (uint32_t)L * OG * N);
    qmv8_rows(e, b, e->oaq, layer, "attn.wo_b", e->attn_out, 0, (int32_t)(OG * N), L);
}

// one affine expert projection over the draft's pairs
static void draft_gather(dsn_engine *e, dsn_batch *b, const dsn_proj *pr, int x, int y, int pairs, uint32_t np) {
    struct {
        uint64_t slot_stride, q_off, s_off, b_off;
        int32_t K, N;
        uint32_t slots0;
    } ga = {e->bd.mtp_experts[0].stride, pr->q_off, pr->s_off, pr->b_off, pr->in, pr->out, UINT32_MAX};
    const int fast = pr->out % 8 == 0 && pr->in % 512 == 0;
    const int p = pr->bits == 2 ? (fast ? P_GA2F : P_GA2) : (fast ? P_GA3F : P_GA3);
    dsn_arg a[] = {BUF(e->mslab), BUF(x), BUF(y), BUF(pairs), VAL(ga), BUF(e->mslab)};
    run(e, b, p, a, 6, 1, (uint32_t)(pr->out + 7) / 8, np, 32, 2);
}

// one stage (DSparkBlock.step) on the block's rows in x; pre mix from mix_f slot j - 1, or [1, 0, 0, 0]
static int draft_stage(dsn_engine *e, dsn_batch **bp, int j, int p) {
    dsn_batch *b = *bp;
    const dsn_args *A = &e->bd.args;
    const uint32_t D = (uint32_t)A->dim, I = (uint32_t)A->moe_inter_dim, n_exp = (uint32_t)A->mtp_routed_experts;
    const uint32_t k = (uint32_t)A->mtp_activated_experts, np = DRAFT_B * k;
    const int layer = A->n_layers + j, L = DRAFT_B;
    const uint64_t XS = (uint64_t)4 * D * 2, MS = (uint64_t)A->n_layers * 24 * 4, mo = (uint64_t)j * 24 * 4;
    float route_scale = (float)A->route_scale, limit = (float)A->swiglu_limit;
    uint32_t zero = 0, use = 1;
    for (int r = 0; r < L; r++) {
        hc_mix(e, b, e->x, r * XS, layer, "attn", e->mix_a, r * MS + mo);
        hc_pre(e, b, e->x, r * XS, j ? e->mix_f : e->pre0, j ? r * MS + mo - 24 * 4 : 0, e->t1, (uint64_t)r * D * 2);
    }
    rms_rows(e, b, e->t1, 0, layer, "attn_norm.weight", e->attn_in, 0, D, L);
    draft_attention(e, b, j, p);
    for (int r = 0; r < L; r++) {
        hc_post(e, b, e->attn_out, (uint64_t)r * D * 2, e->x, r * XS, e->mix_a, r * MS + mo, e->s2, r * XS);
        hc_mix(e, b, e->s2, r * XS, layer, "ffn", e->mix_f, r * MS + mo);
        hc_pre(e, b, e->s2, r * XS, e->mix_a, r * MS + mo, e->t1, (uint64_t)r * D * 2);
    }
    rms_rows(e, b, e->t1, 0, layer, "ffn_norm.weight", e->ffn_in, 0, D, L);
    const int wb = wbuf(e, layer);
    for (int r = 0; r < L; r++) {
        matvec(e, b, 1, e->ffn_in, (uint64_t)r * D * 2, layer, "ffn.gate.weight", e->logits, (uint64_t)r * n_exp * 4, D, n_exp);
        dsn_arg rr[] = {AT(e->logits, (uint64_t)r * n_exp * 4), AT(wb, woff(e, layer, "ffn.gate.bias")), AT(e->ids, (uint64_t)r * MAX_K * 4),
                        AT(e->rw, (uint64_t)r * MAX_K * 4), VAL(n_exp), VAL(k), VAL(route_scale)};
        run(e, b, P_ROUTER, rr, 7, 1, 1, 1, 512, 1);
    }
    act_quant(e, b, e->ffn_in, 0, e->xq, 0, (uint32_t)L * D);
    qmv8_rows(e, b, e->xq, layer, "ffn.shared_experts.w1", e->gs, 0, (int32_t)D, L);
    qmv8_rows(e, b, e->xq, layer, "ffn.shared_experts.w3", e->us, 0, (int32_t)D, L);
    {
        dsn_arg s[] = {BUF(e->gs), BUF(e->us), BUF(e->rw), BUF(e->hs), VAL(I), VAL(limit), VAL(zero)};
        run(e, b, P_SWIGLU, s, 7, (I + 255) / 256, (uint32_t)L, 1, 256, 1);
    }
    act_quant(e, b, e->hs, 0, e->hq, 0, (uint32_t)L * I);
    qmv8_rows(e, b, e->hq, layer, "ffn.shared_experts.w2", e->shared_bf, 0, (int32_t)I, L);
    // the routed experts need the ids on the CPU; every draft expert is resident, so nothing waits on a read
    if (end_batch(e, b)) return -1;
    *bp = b = dsn_batch_begin(e->g);
    const uint32_t *ids = C(e->ids);
    const float *w = C(e->rw);
    uint32_t *pb1 = C(e->dpairs1), *pb2 = C(e->dpairs2), *at = C(e->dat);
    float *w2 = C(e->drw2);
    for (uint32_t q = 0; q < np; q++) {
        const uint32_t r = q / k, i = q % k, slot = (uint32_t)j * n_exp + ids[r * MAX_K + i];
        pb1[2 * q] = r, pb1[2 * q + 1] = slot;
        pb2[2 * q] = q, pb2[2 * q + 1] = slot;
        w2[q] = w[r * MAX_K + i];
        at[q] = q;
    }
    const dsn_expert_file *ef = &e->bd.mtp_experts[j];
    draft_gather(e, b, &ef->proj[0], e->xq, e->ge, e->dpairs1, np);
    draft_gather(e, b, &ef->proj[1], e->xq, e->ue, e->dpairs1, np);
    {
        dsn_arg s[] = {BUF(e->ge), BUF(e->ue), BUF(e->drw2), BUF(e->he), VAL(I), VAL(limit), VAL(use)};
        run(e, b, P_SWIGLU, s, 7, (I + 255) / 256, np, 1, 256, 1);
    }
    act_quant(e, b, e->he, 0, e->he, 0, np * I);
    draft_gather(e, b, &ef->proj[2], e->he, e->oe, e->dpairs2, np);
    for (int r = 0; r < L; r++) {
        dsn_arg s[] = {AT(e->shared_bf, (uint64_t)r * D * 2), BUF(e->oe), AT(e->moe_out, (uint64_t)r * D * 2), VAL(D), VAL(k),
                       AT(e->dat, (uint64_t)r * k * 4)};
        run(e, b, P_MOESUM, s, 6, (D + 255) / 256, 1, 1, 256, 1);
    }
    for (int r = 0; r < L; r++) hc_post(e, b, e->moe_out, (uint64_t)r * D * 2, e->s2, r * XS, e->mix_f, r * MS + mo, e->x, r * XS);
    return 0;
}

int dsn_engine_draft(dsn_engine *e, int token, int row, int *ids, float *conf, float *logits, float *head_logits, char *err,
                     size_t errlen) {
    const dsn_args *A = &e->bd.args;
    const uint32_t D = (uint32_t)A->dim, V = (uint32_t)A->vocab_size, RANK = 256;
    const uint64_t XS = (uint64_t)4 * D * 2, MS = (uint64_t)A->n_layers * 24 * 4;
    if (row < 0 || row >= e->fw_rows || token < 0 || token >= A->vocab_size) {
        snprintf(err, errlen, "no draft from token %d at row %d of %d", token, row, e->fw_rows);
        return -1;
    }
    e->bad = 0;
    if (draft_init(e)) {
        snprintf(err, errlen, "%s", e->err);
        return -1;
    }
    const int p = e->pos - e->fw_rows + row, last = A->n_layers + A->n_mtp_layers - 1;
    int32_t *dp = C(e->dposb);
    for (int r = 0; r <= DRAFT_B; r++) dp[r] = p + r;  // dposb[0] = p, then the block's positions
    dsn_batch *b = dsn_batch_begin(e->g);
    draft_main_x(e, b, (uint64_t)row * 3 * D * 2);
    // the block: the token, then noise, each embedding into its four streams
    for (int r = 0; r < DRAFT_B; r++) {
        const int t = r ? DRAFT_NOISE : token;
        memcpy((char *)C(e->head_x) + (size_t)r * D * 2, e->bd.embed + (size_t)t * D, D * 2);
        dsn_arg a[] = {AT(e->head_x, (uint64_t)r * D * 2), AT(e->x, r * XS), VAL(D)};
        run(e, b, P_REP4, a, 3, (D + 255) / 256, 4, 1, 256, 1);
    }
    for (int j = 0; j < A->n_mtp_layers && !e->bad; j++) {
        if (draft_stage(e, &b, j, p)) break;
        if (e->dkeep) copy(e, b, e->x, 0, e->keepb, (uint64_t)j * DRAFT_B * XS, DRAFT_B * 4 * D);
    }
    // h = hc_pre with the last stage's pre mix; the draft norm; the main model's head
    for (int r = 0; r < DRAFT_B; r++)
        hc_pre(e, b, e->x, r * XS, e->mix_f, r * MS + (uint64_t)(A->n_mtp_layers - 1) * 24 * 4, e->dh, (uint64_t)r * D * 2);
    rms_rows(e, b, e->dh, 0, last, "norm.weight", e->head_x, 0, D, DRAFT_B);
    {
        int gb = e->gw.buf;
        int32_t KK = (int32_t)D, NN = (int32_t)V;
        dsn_arg a[] = {AT(gb, woff(e, -1, "head.weight")), AT(gb, woff(e, -1, "head.scales")), AT(gb, woff(e, -1, "head.biases")),
                       BUF(e->head_x), BUF(e->head_out), VAL(KK), VAL(NN)};
        run(e, b, P_AFF8, a, 7, DRAFT_B, V / 8, 1, 32, 2);
    }
    if (end_batch(e, b)) {
        snprintf(err, errlen, "%s", e->err);
        return -1;
    }
    if (e->dkeep) {
        memcpy(e->dkeep, C(e->main_x), D * 2);
        memcpy(e->dkeep + D, C(e->keepb), (size_t)A->n_mtp_layers * DRAFT_B * 4 * D * 2);
        memcpy(e->dkeep + D + (size_t)A->n_mtp_layers * DRAFT_B * 4 * D, C(e->dh), (size_t)DRAFT_B * D * 2);
        memcpy(e->dkeep + D + (size_t)A->n_mtp_layers * DRAFT_B * 4 * D + (size_t)DRAFT_B * D, (const char *)C(e->hidden) + (size_t)row * 3 * D * 2,
               (size_t)3 * D * 2);
    }
    // tokens one at a time: the Markov head biases row i's logits by the previous token's embedding
    const int mw = wbuf(e, last);
    const uint16_t *membs = (const uint16_t *)((const char *)C(mw) + woff(e, last, "markov_head.embed.weight"));
    const uint16_t *cw = (const uint16_t *)((const char *)C(mw) + woff(e, last, "confidence_head.proj.weight"));
    const uint16_t *hb = C(e->head_out), *hh = C(e->dh);
    float *row_lg = malloc((size_t)V * sizeof *row_lg);
    int prev = token;
    for (int i = 0; i < DRAFT_B; i++) {
        memcpy(C(e->memb), membs + (size_t)prev * RANK, RANK * 2);
        b = dsn_batch_begin(e->g);
        matvec(e, b, 1, e->memb, 0, last, "markov_head.head.weight", e->mbias, 0, RANK, V);
        if (end_batch(e, b)) {
            free(row_lg);
            snprintf(err, errlen, "%s", e->err);
            return -1;
        }
        const float *mb = C(e->mbias);
        int best = 0;
        for (uint32_t v = 0; v < V; v++) {
            uint32_t u = (uint32_t)hb[(size_t)i * V + v] << 16;
            float hl;
            memcpy(&hl, &u, 4);
            if (head_logits) head_logits[(size_t)i * V + v] = hl;
            row_lg[v] = hl + mb[v];
            if (row_lg[v] > row_lg[best]) best = (int)v;
        }
        if (logits) memcpy(logits + (size_t)i * V, row_lg, (size_t)V * sizeof *row_lg);
        // confidence: sigmoid([h, the Markov embedding] . w)
        double s = 0;
        for (uint32_t d = 0; d < D + RANK; d++) {
            const uint16_t xb = d < D ? hh[(size_t)i * D + d] : membs[(size_t)prev * RANK + d - D];
            uint32_t ux = (uint32_t)xb << 16, uw = (uint32_t)cw[d] << 16;
            float xv, wv;
            memcpy(&xv, &ux, 4);
            memcpy(&wv, &uw, 4);
            s += (double)xv * wv;
        }
        conf[i] = (float)(1.0 / (1.0 + exp(-s)));
        ids[i] = prev = best;
    }
    free(row_lg);
    return 0;
}

void dsn_engine_keep_draft(dsn_engine *e, uint16_t *buf) { e->dkeep = buf; }

int dsn_engine_load_draft_inputs(dsn_engine *e, const char *draft_dir, int row) {
    const dsn_args *A = &e->bd.args;
    const uint32_t D = (uint32_t)A->dim, WIN = (uint32_t)A->window_size;
    char path[4096], err[256];
    npy_array a;
    snprintf(path, sizeof path, "%s/hidden.npy", draft_dir);
    if (npy_load(path, &a, err, sizeof err) || a.count != (size_t)3 * D) return -1;
    f32_to_bf16_rows((uint16_t *)C(e->hidden) + (size_t)row * 3 * D, &a);
    npy_free(&a);
    for (int j = 0; j < A->n_mtp_layers; j++) {
        npy_array kv, pos;
        snprintf(path, sizeof path, "%s/M%d.ring_kv.npy", draft_dir, j);
        if (npy_load(path, &kv, err, sizeof err)) return -1;
        snprintf(path, sizeof path, "%s/M%d.ring_pos.npy", draft_dir, j);
        if (npy_load(path, &pos, err, sizeof err)) return -1;
        f32_to_bf16_rows(C(e->mring[j]), &kv);
        for (uint32_t s = 0; s < WIN; s++) e->mring_pos[j][s] = ((int32_t *)pos.data)[s];
        npy_free(&kv);
        npy_free(&pos);
    }
    return 0;
}

int dsn_engine_load_draft_state(dsn_engine *e, const char *dump_dir) {
    const dsn_args *A = &e->bd.args;
    const uint32_t WIN = (uint32_t)A->window_size;
    for (int j = 0; j < A->n_mtp_layers; j++) {
        char path[4096], err[256];
        npy_array kv, pos;
        snprintf(path, sizeof path, "%s/state/M%d.state.ring_kv.npy", dump_dir, j);
        if (access(path, R_OK)) return 1;  // the dump has no draft state
        if (npy_load(path, &kv, err, sizeof err)) return -1;
        snprintf(path, sizeof path, "%s/state/M%d.state.ring_pos.npy", dump_dir, j);
        if (npy_load(path, &pos, err, sizeof err)) return -1;
        f32_to_bf16_rows(C(e->mring[j]), &kv);
        for (uint32_t s = 0; s < WIN; s++) e->mring_pos[j][s] = ((int32_t *)pos.data)[s];
        npy_free(&kv);
        npy_free(&pos);
    }
    return 0;
}

// ---- setup

static int load_engram_hash(dsn_engine *e, char *err, size_t errlen) {
    const dsn_args *A = &e->bd.args;
    if (!A->n_engram) return 0;
    char path[4096];
    snprintf(path, sizeof path, "%s/engram_hash.json", e->bd.dir);
    FILE *f = fopen(path, "rb");
    if (!f) {
        snprintf(err, errlen, "%s missing: run smoke/export_engram_hash.py once for this build", path);
        return -1;
    }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *t = malloc((size_t)n);
    size_t got = fread(t, 1, (size_t)n, f);
    fclose(f);
    json_value h;
    int rc = json_parse(t, got, &h, err, errlen);
    free(t);
    if (rc) return -1;
    int64_t en, heads, pad;
    const json_value *mult = json_get(&h, "multipliers"), *primes = json_get(&h, "primes"), *offs = json_get(&h, "offsets");
    if (json_get_int(&h, "max_ngram_size", &en) || json_get_int(&h, "n_heads", &heads) || json_get_int(&h, "pad", &pad) || !mult ||
        !primes || !offs || en > 8 || heads > 16 || (int)mult->len != A->n_engram) {
        snprintf(err, errlen, "%s: unexpected contents", path);
        json_free(&h);
        return -1;
    }
    e->en = (int)en, e->eheads = (int)heads, e->epad = pad;
    for (int li = 0; li < A->n_engram; li++) {
        for (int s = 0; s < e->en; s++) e->emult[li][s] = (int64_t)mult->items[li].items[s].number;
        for (int i = 0; i < e->en - 1; i++)
            for (int hh = 0; hh < e->eheads; hh++) e->eprimes[li][i][hh] = (int64_t)primes->items[li].items[i].items[hh].number;
        for (int c = 0; c < (e->en - 1) * e->eheads; c++) e->eoffs[li][c] = (int64_t)offs->items[li].items[c].number;
    }
    json_free(&h);
    snprintf(path, sizeof path, "%s/engram_token_map.npy", e->bd.dir);
    return npy_load(path, &e->tmap, err, errlen);
}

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

dsn_engine *dsn_engine_open(const char *model_dir, const dsn_engine_opts *o, char *err, size_t errlen) {
    dsn_engine *e = calloc(1, sizeof *e);
    if (dsn_build_open(&e->bd, model_dir, err, errlen)) {
        free(e);
        return NULL;
    }
    for (int i = 0; i < DSN_MAX_LAYERS; i++) e->mirror_fd[i] = -1;
    const dsn_args *A = &e->bd.args;
    if (!(e->g = dsn_gpu_open(err, errlen))) goto fail;
    dsn_gpu_set_flush(e->g, o->flush_every);
    const char *libs[] = {"quantized.metal", "ops.metal"};
    for (int i = 0; i < 2; i++) {
        char path[4096];
        snprintf(path, sizeof path, "%s/%s", o->metal_dir, libs[i]);
        if (dsn_gpu_library(e->g, path, err, errlen)) goto fail;
    }
    for (int p = 0; p < P_NAXQMM8; p++)
        if ((e->pso[p] = dsn_gpu_pipeline(e->g, pso_names[p], err, errlen)) < 0) goto fail;
    // the kernels on the matrix units (nax.metal) need Metal 4, macOS 26.2; without them prefill_fast
    // takes quantized.metal's matmuls
    for (int p = P_NAXQMM8; p < P_COUNT; p++) e->pso[p] = -1;
    {
        char path[4096], e2[512];
        snprintf(path, sizeof path, "%s/nax.metal", o->metal_dir);
        if (!dsn_gpu_library(e->g, path, e2, sizeof e2)) {
            e->pso[P_NAXQMM8] = dsn_gpu_pipeline(e->g, pso_names[P_NAXQMM8], e2, sizeof e2);
            for (int p = P_NAXGQMM4; p < P_COUNT; p++) e->pso[p] = dsn_gpu_pipeline(e->g, pso_names[p], e2, sizeof e2);
        }
    }
    if (load_engram_hash(e, err, errlen)) goto fail;

    for (int i = 0; i < A->n_layers; i++) e->engram_of[i] = -1;
    for (int i = 0; i < A->n_engram; i++) e->engram_of[A->engram_layer_ids[i]] = i;
    for (int i = 0; i < A->n_kv_source; i++) e->is_source[A->kv_source_layers[i]] = 1;
    for (int i = 0; i < A->n_index_source; i++) e->is_index[A->index_source_layers[i]] = 1;

    // resident weights
    for (int i = 0; i < A->n_layers; i++)
        if (dsn_resident_load(e->g, &e->bd.dense[i], &e->w[i], err, errlen)) goto fail;
    if (dsn_resident_load(e->g, &e->bd.globals, &e->gw, err, errlen)) goto fail;

    const uint32_t D =(uint32_t)A->dim, HD = (uint32_t)A->head_dim, H = (uint32_t)A->n_heads, I = (uint32_t)A->moe_inter_dim;
    const uint32_t WIN = (uint32_t)A->window_size;
    if (WIN > WIN_MAX || (uint32_t)A->n_activated_experts > MAX_K || HD > 512 || A->index_n_heads > 32) {
        snprintf(err, errlen, "window %u, %d experts per token, head dim %u or %d indexer heads is more than this engine holds", WIN,
                 A->n_activated_experts, HD, A->index_n_heads);
        goto fail;
    }
    float inv[64];
    e->inv_base = alloc(e, 64 * 4);
    e->inv_comp = alloc(e, 64 * 4);
    rope_inv(inv, A->rope_head_dim, 0, A->rope_theta, A->rope_factor, A->beta_fast, A->beta_slow);
    memcpy(C(e->inv_base), inv, sizeof inv);
    rope_inv(inv, A->rope_head_dim, A->original_seq_len, A->compress_rope_theta, A->rope_factor, A->beta_fast, A->beta_slow);
    memcpy(C(e->inv_comp), inv, sizeof inv);

    for (int i = 0; i < A->n_layers; i++) {
        e->ring[i] = alloc(e, (WIN + 2 * FW_MAX) * HD * 2);  // the window, a forward's new rows, the rows they replaced
        for (uint32_t j = 0; j < WIN; j++) e->ring_pos[i][j] = -1;
        if (e->is_source[i]) {
            e->comp[i].kv = alloc(e, (size_t)COMP_CAP * HD * 2);
            e->comp[i].index_k = alloc(e, (size_t)COMP_CAP * A->index_head_dim * 2);
            e->comp[i].rows = alloc(e, 4 * HD * 4);
            e->comp[i].tails = alloc(e, (size_t)FW_MAX * 2 * HD * 4);
        }
    }
    // Working buffers. Those holding a token's values have a row per token of a forward (F rows);
    // those used and finished within one row's turn (t1's later uses, latent, qi, wts, score,
    // erows, erq, ekv, hcpart) are shared, since the GPU runs a batch's dispatches in order.
    const size_t n_ids = 128, row_bytes = A->n_engram ? e->bd.engram[0].row_bytes : 160, F = FW_MAX;
    e->eraw_stride = DSN_MAX_ENGRAM * n_ids * row_bytes;
    e->x = alloc(e, F * 4 * D * 2), e->s2 = alloc(e, F * 4 * D * 2);
    e->mix_a = alloc(e, F * A->n_layers * 24 * 4), e->mix_f = alloc(e, F * A->n_layers * 24 * 4);
    e->pre0 = alloc(e, 16);
    e->t1 = alloc(e, F * 32768 * 2), e->attn_in = alloc(e, F * D * 2), e->ffn_in = alloc(e, F * D * 2), e->xq = alloc(e, F * 32768 * 2);
    e->qr = alloc(e, F * A->q_lora_rank * 2), e->qrq = alloc(e, F * A->q_lora_rank * 2), e->q = alloc(e, F * H * HD * 2);
    e->o = alloc(e, F * H * HD * 2);
    e->ascore = alloc(e, F * H * 1024 * 4), e->aprob = alloc(e, F * H * 1024 * 2), e->adenom = alloc(e, F * H * 4);  // a row each
    e->oa = alloc(e, F * 8192 * 2), e->oaq = alloc(e, F * 8192 * 2), e->attn_out = alloc(e, F * D * 2), e->latent = alloc(e, HD * 2);
    e->qi = alloc(e, (size_t)A->index_n_heads * A->index_head_dim * 2), e->wts = alloc(e, (size_t)A->index_n_heads * 2);
    e->score = alloc(e, COMP_CAP * 4), e->topk = alloc(e, F * A->index_topk * 4), e->cand = alloc(e, F * COMP_CAP);
    e->bscore = alloc(e, COMP_CAP * 4);  // index_select's block scores
    e->probe_topk = alloc(e, A->index_topk * 4), e->probe_cand = alloc(e, COMP_CAP);
    e->posb = alloc(e, 2 * F * 4), e->gposb = alloc(e, 2 * F * A->n_layers * 4), e->wkeys = alloc(e, 2 * F * A->n_layers * WIN * 4);  // two halves
    e->logits = alloc(e, F * A->n_routed_experts * 4), e->ids = alloc(e, F * MAX_K * 4), e->rw = alloc(e, F * MAX_K * 4);
    e->gs = alloc(e, F * I * 2), e->us = alloc(e, F * I * 2), e->hs = alloc(e, F * I * 2), e->hq = alloc(e, F * I * 2);
    e->shared_bf = alloc(e, F * D * 2);
    e->ge = alloc(e, MAXP * I * 2), e->ue = alloc(e, MAXP * I * 2), e->he = alloc(e, MAXP * I * 2);
    e->oe = alloc(e, (MAXP + 1) * D * 2);  // the last row stays zero: a left-out expert's output in the no-wait mode
    if (!e->bad) memset(C(e->oe), 0, (MAXP + 1) * D * 2);
    e->moe_out = alloc(e, F * D * 2);
    e->pairs1 = alloc(e, (size_t)A->n_layers * MAXP * 8), e->pairs2 = alloc(e, (size_t)A->n_layers * MAXP * 8);
    e->eraw = alloc(e, 2 * F * e->eraw_stride), e->erows = alloc(e, n_ids * 256 * 2), e->erq = alloc(e, n_ids * 256 * 2);
    e->ekv = alloc(e, 5 * D * 2);
    e->head_x = alloc(e, F * D * 2), e->head_out = alloc(e, F * A->vocab_size * 2);
    e->keepb = alloc(e, (size_t)A->n_layers * 4 * D * 2);
    e->hcpart = alloc(e, HC_CHUNKS * 25 * 4);
    // DSpark: the draft windows, and the buffers a draft uses besides the forward's
    for (int j = 0; j < A->n_mtp_layers; j++) {
        e->mring[j] = alloc(e, (WIN + FW_MAX) * HD * 2);
        for (uint32_t s = 0; s < WIN; s++) e->mring_pos[j][s] = -1;
    }
    e->hidden = alloc(e, F * 3 * D * 2), e->main_x = alloc(e, D * 2), e->dposb = alloc(e, 32 * 4);
    e->dkeys = alloc(e, (size_t)DSN_MAX_MTP * (WIN + FW_MAX) * 4);
    e->dpairs1 = alloc(e, DRAFT_B * MAX_K * 8), e->dpairs2 = alloc(e, DRAFT_B * MAX_K * 8);
    e->drw2 = alloc(e, DRAFT_B * MAX_K * 4), e->dat = alloc(e, DRAFT_B * MAX_K * 4), e->dh = alloc(e, DRAFT_B * D * 2);
    e->memb = alloc(e, 256 * 2), e->mbias = alloc(e, (size_t)A->vocab_size * 4);
    float pre0[4] = {1, 0, 0, 0};
    if (!e->bad) memcpy(C(e->pre0), pre0, sizeof pre0);

    // the expert cache
    e->slot_stride = e->bd.experts[0].stride;
    e->n_slots = (int)(o->cache_gib * 1073741824.0 / (double)e->slot_stride);
    if (e->n_slots < 2 * A->n_activated_experts) {
        snprintf(err, errlen, "expert cache of %.1f GiB holds too few experts", o->cache_gib);
        goto fail;
    }
    {
        const int per_buffer = (int)(dsn_gpu_max_buffer(e->g) / e->slot_stride);
        if (e->n_slots > 2 * per_buffer) {
            snprintf(err, errlen, "expert cache of %.1f GiB needs more than two buffers", o->cache_gib);
            goto fail;
        }
        e->slots0 = e->n_slots < per_buffer ? e->n_slots : per_buffer;
        e->slab[0] = alloc(e, (size_t)e->slots0 * e->slot_stride);
        e->slab[1] = e->n_slots > e->slots0 ? alloc(e, (size_t)(e->n_slots - e->slots0) * e->slot_stride) : e->slab[0];
    }
    e->slot_of = malloc((size_t)A->n_layers * A->n_routed_experts * sizeof *e->slot_of);
    e->slot_key = malloc((size_t)e->n_slots * sizeof *e->slot_key);
    e->slot_used = calloc((size_t)e->n_slots, sizeof *e->slot_used);
    e->slot_guess = calloc((size_t)e->n_slots, sizeof *e->slot_guess);
    {
        const int workers = o->read_workers > 0 ? o->read_workers : 8;
        const uint64_t chunk = o->read_chunk_kib < 0 ? e->slot_stride : (uint64_t)(o->read_chunk_kib > 0 ? o->read_chunk_kib : 1024) << 10;
        if (o->mirror_dir) {
            const double share = o->mirror_share > 0 ? o->mirror_share : 0.3;
            if (share >= 1) {
                snprintf(err, errlen, "the mirror's share must be under 1");
                goto fail;
            }
            for (int i = 0; i < A->n_layers; i++) {
                const dsn_expert_file *f = &e->bd.experts[i];
                char path[4096];
                snprintf(path, sizeof path, "%s/experts/L%02d.bin", o->mirror_dir, i);
                struct stat sb;
                const int fd = open(path, O_RDONLY);
                e->mirror_fd[i] = fd;
                if (fd < 0 || fstat(fd, &sb)) {
                    snprintf(err, errlen, "mirror %s: %s", path, strerror(errno));
                    goto fail;
                }
                if ((uint64_t)sb.st_size != f->stride * (uint64_t)f->count) {
                    snprintf(err, errlen, "mirror %s: not the size of %s", path, f->path);
                    goto fail;
                }
                fcntl(fd, F_NOCACHE, 1);
                e->mirror_split[i] = (uint64_t)((1 - share) * (double)f->stride) & ~(uint64_t)16383;
            }
        }
        e->rq = dsn_readq_open(e->n_slots, workers, o->mirror_dir ? workers : 0, chunk, o->read_fifo);
        if (!e->rq) {
            snprintf(err, errlen, "can't start the read queue");
            goto fail;
        }
    }
    e->spec_k = o->spec_k < 0 ? 0 : o->spec_k > MAX_K ? MAX_K : o->spec_k;
    e->fill_iters = o->fill_iters > 0 ? (uint32_t)o->fill_iters : 0;
    e->nowait = o->nowait, e->nowait_max = o->nowait_max, e->nowait_mass = o->nowait_mass;
    {
        const char *pr = getenv("DSN_PF_ROWS");
        // prefill's settings, with the environment to compare others against (logs/prefill-reads-20261111.txt)
        e->pf_rows = pr ? atoi(pr) : 2048;
        if (e->pf_rows < 64 || e->pf_rows > PF_CAP) e->pf_rows = 2048;
        const char *ps = getenv("DSN_PF_SPAN");
        e->pf_span = ps ? atoi(ps) : 8192;
        if (e->pf_span < e->pf_rows) e->pf_span = e->pf_rows;
        const char *pv = getenv("DSN_PF_VOTES"), *pc = getenv("DSN_PF_COLD");
        e->pf_votes = pv && atoi(pv) > 0 ? atoi(pv) : 3;
        e->pf_cold = pc ? atoi(pc) : 1;
    }
    {
        const char *im = getenv("DSN_INDEX");
        e->index_mode = !im ? 0 : !strcmp(im, "old") ? 1 : !strcmp(im, "keys") ? 2 : !strcmp(im, "mma") ? 3 : 0;
    }
    e->probe = o->probe, e->probe_depth = o->probe_depth > 0 ? o->probe_depth : 2;
    e->probe_always = o->probe_always, e->probe_full = o->probe_full;
    e->prefill_fast = o->prefill_fast;
    e->pf_ahead = o->prefill_ahead;
    e->attn_mma = o->attn_mma;
    e->probe_rows = alloc(e, 4 * HD * 4), e->probe_xq = alloc(e, D * 2), e->probe_at = alloc(e, MAX_K * 4), e->probe_moe = alloc(e, D * 2);
    e->probe_x = alloc(e, 4 * D * 2), e->probe_s2 = alloc(e, 4 * D * 2), e->probe_mix = alloc(e, 2 * 24 * 4);
    e->probe_logits = alloc(e, (size_t)A->n_routed_experts * 4), e->probe_ids = alloc(e, (size_t)A->n_layers * MAX_K * 4), e->probe_w = alloc(e, MAX_K * 4);
    e->fill_sink = alloc(e, 32 * 4);
    e->pred = alloc(e, MAX_K * 4), e->plogits = alloc(e, (size_t)A->n_routed_experts * 4), e->pw = alloc(e, MAX_K * 4);
    e->rw2 = alloc(e, (size_t)A->n_layers * MAXP * 4);
    e->moe_at = alloc(e, (size_t)A->n_layers * MAXP * 4);
    for (int i = 0; i < A->n_layers * A->n_routed_experts; i++) e->slot_of[i] = -1;
    for (int i = 0; i < e->n_slots; i++) e->slot_key[i] = -1;
    if (e->bad) {
        snprintf(err, errlen, "%s", e->err);
        goto fail;
    }
    return e;
fail:
    dsn_engine_close(e);
    return NULL;
}

void dsn_engine_close(dsn_engine *e) {
    if (!e) return;
    dsn_readq_close(e->rq);  // before the slab goes: it waits for reads still writing into it
    for (int i = 0; i < DSN_MAX_LAYERS; i++)
        if (e->mirror_fd[i] >= 0) close(e->mirror_fd[i]);
    free(e->slot_guess);
    for (int i = 0; i < DSN_MAX_LAYERS; i++) dsn_resident_free(&e->w[i]);
    dsn_resident_free(&e->gw);
    dsn_gpu_close(e->g);
    npy_free(&e->tmap);
    dsn_build_close(&e->bd);
    free(e->cids);
    free(e->slot_of);
    free(e->slot_key);
    free(e->slot_used);
    free(e);
}

int dsn_engine_position(const dsn_engine *e) { return e->pos; }

int dsn_engine_context_limit(const dsn_engine *e) {
    const dsn_args *A = &e->bd.args;
    int ratio = 0;  // the smallest compression ratio: those layers hold the most compressed rows
    for (int l = 0; l < A->n_layers; l++)
        if (A->compress_ratios[l] > 0 && (!ratio || A->compress_ratios[l] < ratio)) ratio = A->compress_ratios[l];
    return COMP_CAP * (ratio ? ratio : 1);
}

const dsn_args *dsn_engine_args(const dsn_engine *e) { return &e->bd.args; }
dsn_gpu *dsn_engine_gpu(dsn_engine *e) { return e->g; }
void dsn_engine_keep_layer_outputs(dsn_engine *e, uint16_t *keep) { e->keep = keep; }
void dsn_engine_keep_routes(dsn_engine *e, uint16_t *ids) { e->keep_routes = ids; }
dsn_engine_stats dsn_engine_stats_get(const dsn_engine *e) {
    dsn_engine_stats st = e->st;
    dsn_readq_counters(e->rq, &st.read_bytes, &st.mirror_bytes, &st.drive_busy_s);
    return st;
}
void dsn_engine_set_nowait(dsn_engine *e, int nowait, int nowait_max, double nowait_mass) {
    e->nowait = nowait, e->nowait_max = nowait_max, e->nowait_mass = nowait_mass;
}

void dsn_engine_stats_reset(dsn_engine *e) { memset(&e->st, 0, sizeof e->st); }

// ---- state from a reference dump

static int load_state_array(const char *dump, int layer, const char *point, npy_array *a, char *err, size_t errlen) {
    char path[4096];
    snprintf(path, sizeof path, "%s/state/L%02d.%s.npy", dump, layer, point);
    if (access(path, R_OK)) {
        memset(a, 0, sizeof *a);
        return 1;  // not saved: that part of the state is empty
    }
    return npy_load(path, a, err, errlen) ? -1 : 0;
}

static void f32_to_bf16_rows(uint16_t *dst, const npy_array *a) {
    for (size_t i = 0; i < a->count; i++) {
        uint32_t u;
        memcpy(&u, (float *)a->data + i, 4);
        dst[i] = (uint16_t)(u >> 16);  // the dump's floats hold bf16 values exactly
    }
}

int dsn_engine_load_dump_state(dsn_engine *e, const char *dump_dir, char *err, size_t errlen) {
    const dsn_args *A = &e->bd.args;
    const uint32_t HD = (uint32_t)A->head_dim, WIN = (uint32_t)A->window_size;
    for (int i = 0; i < A->n_layers; i++) {
        npy_array kv, pos;
        if (load_state_array(dump_dir, i, "state.ring_kv", &kv, err, errlen) ||
            load_state_array(dump_dir, i, "state.ring_pos", &pos, err, errlen)) {
            if (!err[0]) snprintf(err, errlen, "%s: no ring state for layer %d", dump_dir, i);
            return -1;
        }
        f32_to_bf16_rows(C(e->ring[i]), &kv);
        for (uint32_t j = 0; j < WIN; j++) e->ring_pos[i][j] = ((int32_t *)pos.data)[j];
        npy_free(&kv);
        npy_free(&pos);
        if (!e->is_source[i]) continue;
        comp_t *c = &e->comp[i];
        npy_array a;
        int rc = load_state_array(dump_dir, i, "state.comp_kv", &a, err, errlen);
        if (rc < 0) return -1;
        c->n = rc ? 0 : (int)a.shape[0];
        if (!rc) f32_to_bf16_rows(C(c->kv), &a), npy_free(&a);
        rc = load_state_array(dump_dir, i, "state.index_k", &a, err, errlen);
        if (rc < 0) return -1;
        c->n_index = rc ? 0 : (int)a.shape[0];
        if (!rc) f32_to_bf16_rows(C(c->index_k), &a), npy_free(&a);
        rc = load_state_array(dump_dir, i, "state.tail_kv", &a, err, errlen);
        if (rc < 0) return -1;
        c->has_tail = !rc;
        if (!rc) {
            memcpy(C(c->rows), a.data, HD * 4);
            npy_free(&a);
            if (load_state_array(dump_dir, i, "state.tail_score", &a, err, errlen)) return -1;
            memcpy((char *)C(c->rows) + 2 * HD * 4, a.data, HD * 4);
            npy_free(&a);
        }
    }
    // position and Engram history
    char path[4096];
    snprintf(path, sizeof path, "%s/meta.json", dump_dir);
    FILE *f = fopen(path, "rb");
    if (!f) {
        snprintf(err, errlen, "%s: cannot open", path);
        return -1;
    }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *t = malloc((size_t)n);
    size_t got = fread(t, 1, (size_t)n, f);
    fclose(f);
    json_value m;
    int rc = json_parse(t, got, &m, err, errlen);
    free(t);
    if (rc) return -1;
    const json_value *st = json_get(&m, "state"), *hist = json_get(st, "compressed_ids");
    int64_t pos;
    if (!st || !hist || json_get_int(st, "pos", &pos)) {
        snprintf(err, errlen, "%s: no state", path);
        json_free(&m);
        return -1;
    }
    e->pos = (int)pos;
    e->n_cids = 0;
    for (size_t i = 0; i < hist->len; i++) {
        if (e->n_cids == e->cap_cids) {
            e->cap_cids = e->cap_cids ? e->cap_cids * 2 : 4096;
            e->cids = realloc(e->cids, e->cap_cids * sizeof *e->cids);
        }
        e->cids[e->n_cids++] = (int64_t)hist->items[i].number;
    }
    json_free(&m);
    return 0;
}

// an empty sequence at position 0: nothing in the windows, the compressors or the Engram history
void dsn_engine_reset(dsn_engine *e) {
    const dsn_args *A = &e->bd.args;
    e->pos = 0, e->n_cids = 0, e->fw_rows = 0, e->n_pend = 0;
    for (int i = 0; i < A->n_layers; i++) {
        for (int j = 0; j < WIN_MAX; j++) e->ring_pos[i][j] = -1;
        e->probe_for[i] = 0;
        if (e->is_source[i]) e->comp[i].n = e->comp[i].n_index = e->comp[i].has_tail = 0;
    }
}

// ---- snapshots

struct dsn_snapshot {
    int pos;
    size_t n_cids;
    int64_t *cids;
    int32_t ring_pos[DSN_MAX_LAYERS][WIN_MAX];
    void *ring[DSN_MAX_LAYERS];
    comp_t comp[DSN_MAX_LAYERS];
    void *comp_kv[DSN_MAX_LAYERS], *comp_index_k[DSN_MAX_LAYERS], *comp_rows[DSN_MAX_LAYERS];
};

dsn_snapshot *dsn_engine_snapshot(dsn_engine *e) {
    const dsn_args *A = &e->bd.args;
    const size_t HD = (size_t)A->head_dim, ring_bytes = ((size_t)A->window_size + 1) * HD * 2;
    dsn_snapshot *s = calloc(1, sizeof *s);
    s->pos = e->pos;
    s->n_cids = e->n_cids;
    s->cids = malloc(e->n_cids * sizeof *s->cids + 1);
    memcpy(s->cids, e->cids, e->n_cids * sizeof *s->cids);
    memcpy(s->ring_pos, e->ring_pos, sizeof s->ring_pos);
    for (int i = 0; i < A->n_layers; i++) {
        s->ring[i] = malloc(ring_bytes);
        memcpy(s->ring[i], C(e->ring[i]), ring_bytes);
        if (!e->is_source[i]) continue;
        comp_t *c = &e->comp[i];
        s->comp[i] = *c;
        size_t kvb = (size_t)c->n * HD * 2 + 1, ikb = (size_t)c->n_index * A->index_head_dim * 2 + 1;
        s->comp_kv[i] = malloc(kvb);
        memcpy(s->comp_kv[i], C(c->kv), kvb - 1);
        s->comp_index_k[i] = malloc(ikb);
        memcpy(s->comp_index_k[i], C(c->index_k), ikb - 1);
        s->comp_rows[i] = malloc(4 * HD * 4);
        memcpy(s->comp_rows[i], C(c->rows), 4 * HD * 4);
    }
    return s;
}

void dsn_engine_restore(dsn_engine *e, const dsn_snapshot *s) {
    const dsn_args *A = &e->bd.args;
    const size_t HD = (size_t)A->head_dim, ring_bytes = ((size_t)A->window_size + 1) * HD * 2;
    e->pos = s->pos;
    e->n_cids = s->n_cids;
    memcpy(e->cids, s->cids, s->n_cids * sizeof *e->cids);
    memcpy(e->ring_pos, s->ring_pos, sizeof s->ring_pos);
    for (int i = 0; i < A->n_layers; i++) {
        memcpy(C(e->ring[i]), s->ring[i], ring_bytes);
        if (!e->is_source[i]) continue;
        comp_t *c = &e->comp[i];
        int kv = c->kv, ik = c->index_k, rows = c->rows;
        *c = s->comp[i];
        c->kv = kv, c->index_k = ik, c->rows = rows;
        memcpy(C(c->kv), s->comp_kv[i], (size_t)c->n * HD * 2);
        memcpy(C(c->index_k), s->comp_index_k[i], (size_t)c->n_index * A->index_head_dim * 2);
        memcpy(C(c->rows), s->comp_rows[i], 4 * HD * 4);
    }
}

void dsn_snapshot_free(dsn_snapshot *s) {
    if (!s) return;
    free(s->cids);
    for (int i = 0; i < DSN_MAX_LAYERS; i++) {
        free(s->ring[i]);
        free(s->comp_kv[i]);
        free(s->comp_index_k[i]);
        free(s->comp_rows[i]);
    }
    free(s);
}
