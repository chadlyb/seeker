#include "build.h"

#include "json.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define ALIGN 16384  // records start page-aligned (format.py ALIGN)
#define AFFINE_GROUP 64
#define FP_GROUP 32

static int read_json(const char *path, json_value *out, char *err, size_t errlen) {
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        snprintf(err, errlen, "%s: cannot open", path);
        return -1;
    }
    fseek(fp, 0, SEEK_END);
    long n = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    char *buf = malloc(n > 0 ? (size_t)n : 1);
    size_t got = fread(buf, 1, (size_t)n, fp);
    fclose(fp);
    char jerr[128];
    int rc = got == (size_t)n ? json_parse(buf, got, out, jerr, sizeof jerr) : -1;
    free(buf);
    if (rc) snprintf(err, errlen, "%s: %s", path, got == (size_t)n ? jerr : "short read");
    return rc;
}

static int get_int(const json_value *o, const char *key, int *out, char *err, size_t errlen) {
    int64_t v;
    if (json_get_int(o, key, &v) || v < 0 || v > (1 << 30)) {
        snprintf(err, errlen, "inference_config.json: missing or bad %s", key);
        return -1;
    }
    *out = (int)v;
    return 0;
}

static int get_list(const json_value *o, const char *key, int *out, int max, char *err, size_t errlen) {
    int64_t tmp[DSN_MAX_LAYERS + DSN_MAX_MTP];
    int n = json_get_int_array(o, key, tmp, max);
    if (n < 0) {
        snprintf(err, errlen, "inference_config.json: missing or bad %s", key);
        return -1;
    }
    for (int i = 0; i < n; i++) out[i] = (int)tmp[i];
    return n;
}

static int load_args(dsn_args *a, const char *dir, char *err, size_t errlen) {
    char path[4096];
    snprintf(path, sizeof path, "%s/inference_config.json", dir);
    json_value c;
    if (read_json(path, &c, err, errlen)) return -1;
    int rc = 0;
#define I(f) rc = rc ? rc : get_int(&c, #f, &a->f, err, errlen)
    I(vocab_size); I(dim); I(moe_inter_dim); I(n_layers); I(n_mtp_layers);
    I(n_routed_experts); I(n_activated_experts); I(n_shared_experts);
    I(n_heads); I(head_dim); I(rope_head_dim); I(q_lora_rank); I(o_groups); I(o_lora_rank);
    I(window_size); I(index_n_heads); I(index_head_dim); I(index_topk);
    I(hc_mult); I(hc_sinkhorn_iters);
    I(original_seq_len); I(beta_fast); I(beta_slow);
    I(candidate_source_layer); I(candidate_topk_blocks); I(candidate_block_size);
#undef I
    if (!rc) rc = get_int(&c, "dspark_n_routed_experts", &a->mtp_routed_experts, err, errlen);
    if (!rc) rc = get_int(&c, "dspark_n_activated_experts", &a->mtp_activated_experts, err, errlen);
#define D(f) if (!rc && json_get_double(&c, #f, &a->f)) { snprintf(err, errlen, "inference_config.json: missing %s", #f); rc = -1; }
    D(norm_eps) D(hc_eps) D(route_scale) D(swiglu_limit)
    D(rope_theta) D(compress_rope_theta) D(rope_factor)
#undef D
    if (!rc && (a->n_layers > DSN_MAX_LAYERS || a->n_mtp_layers > DSN_MAX_MTP)) {
        snprintf(err, errlen, "inference_config.json: %d layers and %d MTP layers is more than this engine holds", a->n_layers, a->n_mtp_layers);
        rc = -1;
    }
    int n;
    if (!rc && (n = get_list(&c, "compress_ratios", a->compress_ratios, DSN_MAX_LAYERS + DSN_MAX_MTP, err, errlen)) != a->n_layers + a->n_mtp_layers) {
        if (n >= 0) snprintf(err, errlen, "inference_config.json: %d compress_ratios for %d layers", n, a->n_layers + a->n_mtp_layers);
        rc = -1;
    }
    if (!rc && (a->n_kv_source = get_list(&c, "kv_source_layers", a->kv_source_layers, DSN_MAX_LAYERS, err, errlen)) < 0) rc = -1;
    if (!rc && (a->n_index_source = get_list(&c, "index_source_layers", a->index_source_layers, DSN_MAX_LAYERS, err, errlen)) < 0) rc = -1;
    if (!rc && (a->n_engram = get_list(&c, "engram_layer_ids", a->engram_layer_ids, DSN_MAX_ENGRAM, err, errlen)) < 0) rc = -1;
    json_free(&c);
    return rc;
}

// Byte layout of one record, as format.py's ExpertLayout.parts builds it (with the mxfp4 change
// from smoke/apply_fp4_runtime.py).
static void layout_record(dsn_expert_file *f, int dim, int inter, const int bits[3]) {
    const int shapes[3][2] = {{inter, dim}, {inter, dim}, {dim, inter}};
    uint64_t off = 0;
    for (int p = 0; p < 3; p++) {
        dsn_proj *j = &f->proj[p];
        j->out = shapes[p][0];
        j->in = shapes[p][1];
        j->bits = bits[p];
        uint64_t o = (uint64_t)j->out, i = (uint64_t)j->in;
        j->q_off = off;
        if (f->mode == DSN_EXPERT_MXFP4) {
            j->q_len = o * i / 2;
            j->s_off = j->q_off + j->q_len;
            j->s_len = o * i / FP_GROUP;
            j->b_off = j->b_len = 0;
            off = j->s_off + j->s_len;
        } else {
            j->q_len = o * i * (uint64_t)bits[p] / 8;
            j->s_off = j->q_off + j->q_len;
            j->s_len = o * (i / AFFINE_GROUP) * 2;
            j->b_off = j->s_off + j->s_len;
            j->b_len = j->s_len;
            off = j->b_off + j->b_len;
        }
    }
    f->nbytes = off;
}

static int open_experts(dsn_expert_file *f, const char *dir, const char *key, const json_value *lay, int count,
                        int dim, int inter, char *err, size_t errlen) {
    const json_value *e = json_get(json_get(lay, "experts"), key);
    if (!e) {
        snprintf(err, errlen, "layout.json: no experts entry for %s", key);
        return -1;
    }
    const char *mode = json_get_string(e, "mode");
    f->mode = mode && !strcmp(mode, "mxfp4") ? DSN_EXPERT_MXFP4 : DSN_EXPERT_AFFINE;
    if (mode && f->mode != DSN_EXPERT_MXFP4) {
        snprintf(err, errlen, "layout.json: %s: unknown mode %s", key, mode);
        return -1;
    }
    int64_t bits[3], d, in, stride, nbytes;
    if (json_get_int(e, "bits_w1", &bits[0]) || json_get_int(e, "bits_w3", &bits[1]) || json_get_int(e, "bits_w2", &bits[2]) ||
        json_get_int(e, "dim", &d) || json_get_int(e, "inter", &in) || json_get_int(e, "stride", &stride) ||
        json_get_int(e, "nbytes", &nbytes)) {
        snprintf(err, errlen, "layout.json: %s: missing fields", key);
        return -1;
    }
    if (d != dim || in != inter) {
        snprintf(err, errlen, "layout.json: %s: dim %lld, inter %lld, against the config's %d, %d", key, (long long)d, (long long)in, dim, inter);
        return -1;
    }
    const int b[3] = {(int)bits[0], (int)bits[1], (int)bits[2]};
    layout_record(f, dim, inter, b);
    f->stride = (f->nbytes + ALIGN - 1) / ALIGN * ALIGN;
    if (f->nbytes != (uint64_t)nbytes || f->stride != (uint64_t)stride) {
        snprintf(err, errlen, "layout.json: %s: computed %llu bytes on a %llu stride, layout says %lld on %lld", key,
                 (unsigned long long)f->nbytes, (unsigned long long)f->stride, (long long)nbytes, (long long)stride);
        return -1;
    }
    char path[4096];
    snprintf(path, sizeof path, "%s/experts/%s.bin", dir, key);
    f->path = strdup(path);
    f->count = count;
    f->fd = open(path, O_RDONLY);
    struct stat sb;
    if (f->fd < 0 || fstat(f->fd, &sb)) {
        snprintf(err, errlen, "%s: cannot open", path);
        return -1;
    }
    if ((uint64_t)sb.st_size != f->stride * (uint64_t)count) {
        snprintf(err, errlen, "%s: %lld bytes, expected %d records of %llu", path, (long long)sb.st_size, count,
                 (unsigned long long)f->stride);
        return -1;
    }
    fcntl(f->fd, F_NOCACHE, 1);
    return 0;
}

static int open_dense(st_file *f, const char *dir, const char *name, char *err, size_t errlen) {
    char path[4096];
    snprintf(path, sizeof path, "%s/dense/%s.safetensors", dir, name);
    return st_open(f, path, err, errlen);
}

int dsn_build_open(dsn_build *b, const char *dir, char *err, size_t errlen) {
    memset(b, 0, sizeof *b);
    for (int i = 0; i < DSN_MAX_LAYERS; i++) b->experts[i].fd = -1;
    for (int i = 0; i < DSN_MAX_MTP; i++) b->mtp_experts[i].fd = -1;
    for (int i = 0; i < DSN_MAX_ENGRAM; i++) b->engram[i].fd = -1;
    b->dir = strdup(dir);
    dsn_args *a = &b->args;
    if (load_args(a, dir, err, errlen)) goto fail;

    char path[4096];
    snprintf(path, sizeof path, "%s/layout.json", dir);
    json_value lay;
    if (read_json(path, &lay, err, errlen)) goto fail;
    const char *format = json_get_string(&lay, "format");
    int rc = 0;
    if (!format || strcmp(format, "deepinfer-mac/1")) {
        snprintf(err, errlen, "layout.json: format %s, expected deepinfer-mac/1", format ? format : "(none)");
        rc = -1;
    }
    char key[16];
    for (int i = 0; i < a->n_layers && !rc; i++) {
        snprintf(key, sizeof key, "L%02d", i);
        rc = open_dense(&b->dense[i], dir, key, err, errlen) ||
             open_experts(&b->experts[i], dir, key, &lay, a->n_routed_experts, a->dim, a->moe_inter_dim, err, errlen);
    }
    for (int i = 0; i < a->n_mtp_layers && !rc; i++) {
        snprintf(key, sizeof key, "M%d", i);
        rc = open_dense(&b->mtp[i], dir, key, err, errlen) ||
             open_experts(&b->mtp_experts[i], dir, key, &lay, a->mtp_routed_experts, a->dim, a->moe_inter_dim, err, errlen);
    }
    if (!rc) rc = open_dense(&b->globals, dir, "globals", err, errlen);

    // Engram: fixed-size rows, one file per Engram layer
    const json_value *eg = json_get(&lay, "engram");
    int64_t row_bytes = 0, rows[DSN_MAX_ENGRAM], layers[DSN_MAX_ENGRAM];
    int n_rows = -1, n_layers = -1;
    if (!rc && (!eg || json_get_int(eg, "row_bytes", &row_bytes) ||
                (n_rows = json_get_int_array(eg, "rows", rows, DSN_MAX_ENGRAM)) != a->n_engram ||
                (n_layers = json_get_int_array(eg, "layers", layers, DSN_MAX_ENGRAM)) != a->n_engram)) {
        snprintf(err, errlen, "layout.json: bad engram entry");
        rc = -1;
    }
    for (int i = 0; i < a->n_engram && !rc; i++) {
        dsn_engram_file *e = &b->engram[i];
        if (layers[i] != a->engram_layer_ids[i]) {
            snprintf(err, errlen, "layout.json: engram layers don't match the config's engram_layer_ids");
            rc = -1;
            break;
        }
        snprintf(path, sizeof path, "%s/engram/L%02d.bin", dir, a->engram_layer_ids[i]);
        e->path = strdup(path);
        e->rows = (uint64_t)rows[i];
        e->row_bytes = (uint64_t)row_bytes;
        e->fd = open(path, O_RDONLY);
        struct stat sb;
        if (e->fd < 0 || fstat(e->fd, &sb) || (uint64_t)sb.st_size != e->rows * e->row_bytes) {
            snprintf(err, errlen, "%s: missing, or not %llu rows of %llu bytes", path, (unsigned long long)e->rows,
                     (unsigned long long)e->row_bytes);
            rc = -1;
            break;
        }
        fcntl(e->fd, F_NOCACHE, 1);
    }
    json_free(&lay);
    if (rc) goto fail;

    // embeddings: raw [vocab, dim] bf16
    snprintf(path, sizeof path, "%s/embed.bf16", dir);
    int fd = open(path, O_RDONLY);
    struct stat sb;
    size_t want = (size_t)a->vocab_size * (size_t)a->dim * 2;
    if (fd < 0 || fstat(fd, &sb) || (size_t)sb.st_size != want) {
        snprintf(err, errlen, "%s: missing, or not %zu bytes", path, want);
        if (fd >= 0) close(fd);
        goto fail;
    }
    void *m = mmap(NULL, want, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (m == MAP_FAILED) {
        snprintf(err, errlen, "%s: mmap failed", path);
        goto fail;
    }
    b->embed = m;
    b->embed_len = want;
    return 0;

fail:
    dsn_build_close(b);
    return -1;
}

static void close_experts(dsn_expert_file *f) {
    if (f->fd >= 0) close(f->fd);
    free(f->path);
    memset(f, 0, sizeof *f);
    f->fd = -1;
}

void dsn_build_close(dsn_build *b) {
    for (int i = 0; i < DSN_MAX_LAYERS; i++) {
        if (b->dense[i].map) st_close(&b->dense[i]);
        close_experts(&b->experts[i]);
    }
    for (int i = 0; i < DSN_MAX_MTP; i++) {
        if (b->mtp[i].map) st_close(&b->mtp[i]);
        close_experts(&b->mtp_experts[i]);
    }
    if (b->globals.map) st_close(&b->globals);
    for (int i = 0; i < DSN_MAX_ENGRAM; i++) {
        if (b->engram[i].fd >= 0) close(b->engram[i].fd);
        free(b->engram[i].path);
        b->engram[i].fd = -1;
        b->engram[i].path = NULL;
    }
    if (b->embed) munmap((void *)b->embed, b->embed_len);
    free(b->dir);
    b->embed = NULL;
    b->dir = NULL;
}

int dsn_expert_read(const dsn_expert_file *f, int e, void *dst) {
    if (e < 0 || e >= f->count) return -1;
    uint64_t off = (uint64_t)e * f->stride, done = 0;
    while (done < f->stride) {
        ssize_t n = pread(f->fd, (char *)dst + done, (size_t)(f->stride - done), (off_t)(off + done));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return -1;
        done += (uint64_t)n;
    }
    return 0;
}
