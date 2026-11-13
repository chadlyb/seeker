// Checks DSpark's draft layers against a reference dump made with dump_reference.py --draft-steps.
// Decodes the dump's tokens from its saved state, seeding the draft windows at every position as
// the dump did, and at each dumped draft runs the engine's draft and compares: main_x, each stage's
// output streams, h, the head's logits, the logits with the Markov bias, the confidences and the
// draft tokens. Each dumped draft runs twice: end to end, from the engine's own decoded state (its
// hidden states drift from the reference's at noise level over 40 layers), and isolated, from the
// reference's hidden state and draft windows, where every point is compared. One JSON line each.
//
//     dsn_draft_test MODEL_DIR METAL_DIR DUMP_DIR [--cache-gib 48]

#include "engine.h"
#include "json.h"
#include "npy.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define B 5

static int ordered(uint16_t b) { return b & 0x8000 ? -(int)(b & 0x7FFF) : (int)b; }

static uint16_t bf16_bits(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return (uint16_t)(u >> 16);
}

static float bf16_value(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

// bf16 values against the dump's (exact) floats
static void compare_bf16(int step, const char *what, const uint16_t *ours, const char *path, size_t n) {
    npy_array r;
    char err[256];
    if (npy_load(path, &r, err, sizeof err)) {
        printf("{\"step\": %d, \"point\": \"%s\", \"error\": \"%s\"}\n", step, what, err);
        return;
    }
    if (r.count != n) {
        printf("{\"step\": %d, \"point\": \"%s\", \"error\": \"%zu values in the dump, %zu ours\"}\n", step, what, r.count, n);
        npy_free(&r);
        return;
    }
    int differ = 0, max_ulp = 0;
    double max_abs = 0, ref_max = 0;
    for (size_t i = 0; i < n; i++) {
        const float rv = ((float *)r.data)[i];
        const uint16_t rb = bf16_bits(rv);
        differ += ours[i] != rb;
        int u = abs(ordered(ours[i]) - ordered(rb));
        if (u > max_ulp) max_ulp = u;
        if (fabs(bf16_value(ours[i]) - rv) > max_abs) max_abs = fabs(bf16_value(ours[i]) - rv);
        if (fabs(rv) > ref_max) ref_max = fabs(rv);
    }
    printf("{\"step\": %d, \"point\": \"%s\", \"n\": %zu, \"differ\": %d, \"max_ulp\": %d, \"max_abs\": %.3g, \"ref_max\": %.3g}\n", step, what,
           n, differ, max_ulp, max_abs, ref_max);
    npy_free(&r);
}

// rows of f32 logits: the largest difference, the argmax, and KL(ref || ours) per row
static void compare_logits(int step, const char *what, const float *ours, const char *path, int V) {
    npy_array r;
    char err[256];
    if (npy_load(path, &r, err, sizeof err) || r.count != (size_t)B * V) {
        printf("{\"step\": %d, \"point\": \"%s\", \"error\": \"can't read it\"}\n", step, what);
        return;
    }
    for (int i = 0; i < B; i++) {
        const float *rf = (const float *)r.data + (size_t)i * V, *of = ours + (size_t)i * V;
        int rt = 0, ot = 0;
        double max_abs = 0, rm = -INFINITY, om = -INFINITY;
        for (int v = 0; v < V; v++) {
            if (rf[v] > rf[rt]) rt = v;
            if (of[v] > of[ot]) ot = v;
            if (fabs(rf[v] - of[v]) > max_abs) max_abs = fabs(rf[v] - of[v]);
            if (rf[v] > rm) rm = rf[v];
            if (of[v] > om) om = of[v];
        }
        double rs = 0, os = 0;
        for (int v = 0; v < V; v++) rs += exp(rf[v] - rm), os += exp(of[v] - om);
        double kl = 0;
        for (int v = 0; v < V; v++) {
            double lr = rf[v] - rm - log(rs), lo = of[v] - om - log(os);
            kl += exp(lr) * (lr - lo);
        }
        printf("{\"step\": %d, \"point\": \"%s\", \"row\": %d, \"top\": %d, \"ref_top\": %d, \"max_abs\": %.3g, \"kl\": %.3g}\n", step, what, i,
               ot, rt, max_abs, kl);
    }
    npy_free(&r);
}

static json_value read_json(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "%s: cannot open\n", path);
        exit(1);
    }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *t = malloc((size_t)n);
    size_t got = fread(t, 1, (size_t)n, f);
    fclose(f);
    json_value v;
    char err[256];
    if (json_parse(t, got, &v, err, sizeof err)) {
        fprintf(stderr, "%s: %s\n", path, err);
        exit(1);
    }
    free(t);
    return v;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: dsn_draft_test MODEL_DIR METAL_DIR DUMP_DIR [--cache-gib 48]\n");
        return 2;
    }
    const char *dump = argv[3];
    double cache_gib = 48;
    for (int i = 4; i < argc; i++)
        if (i + 1 < argc && !strcmp(argv[i], "--cache-gib")) cache_gib = atof(argv[++i]);
    char err[512] = {0};
    dsn_engine_opts o = {cache_gib, argv[2], 8, 3, 1000, NOWAIT_OFF, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, NULL, 0};
    dsn_engine *e = dsn_engine_open(argv[1], &o, err, sizeof err);
    if (!e) {
        fprintf(stderr, "open: %s\n", err);
        return 1;
    }
    if (dsn_engine_load_dump_state(e, dump, err, sizeof err) || dsn_engine_load_draft_state(e, dump)) {
        fprintf(stderr, "state: %s (a dump made with --draft-steps?)\n", err);
        return 1;
    }
    const dsn_args *A = dsn_engine_args(e);
    const int V = A->vocab_size, D = A->dim, S = A->n_mtp_layers;
    char path[4096];
    snprintf(path, sizeof path, "%s/meta.json", dump);
    json_value meta = read_json(path);
    const json_value *tokens = json_get(&meta, "tokens");
    int64_t P;
    json_get_int(&meta, "prefill", &P);
    const int n_tok = (int)tokens->len;
    float *logits = malloc((size_t)B * V * 4), *head = malloc((size_t)B * V * 4), conf[B];
    const size_t keep_n = (size_t)D + (size_t)S * B * 4 * D + (size_t)B * D + (size_t)3 * D;
    uint16_t *keep = malloc(keep_n * 2);
    dsn_engine_keep_draft(e, keep);
    int drafts = 0;
    for (int s = (int)P; s + 1 < n_tok; s++) {
        if (dsn_engine_step(e, (int)tokens->items[s].number, NULL, err, sizeof err) || dsn_engine_seed(e, 0, 1, err, sizeof err)) {
            fprintf(stderr, "step %d: %s\n", s, err);
            return 1;
        }
        char dir[4096];
        snprintf(dir, sizeof dir, "%s/draft%03d", dump, s);
        if (access(dir, R_OK)) continue;
        // end to end: from the engine's own decoded state, which drifts from the reference's at noise
        // level over 40 layers; then isolated: from the reference's hidden state and windows
        int ids[B], e2e[B];
        float e2e_conf[B];
        if (dsn_engine_draft(e, (int)tokens->items[s + 1].number, 0, e2e, e2e_conf, NULL, NULL, err, sizeof err) ||
            dsn_engine_load_draft_inputs(e, dir, 0) ||
            dsn_engine_draft(e, (int)tokens->items[s + 1].number, 0, ids, conf, logits, head, err, sizeof err)) {
            fprintf(stderr, "draft at %d: %s\n", s, err);
            return 1;
        }
        printf("{\"step\": %d, \"point\": \"draft_end_to_end\", \"ids\": [%d, %d, %d, %d, %d], \"conf\": [%.3f, %.3f, %.3f, %.3f, %.3f]}\n", s,
               e2e[0], e2e[1], e2e[2], e2e[3], e2e[4], e2e_conf[0], e2e_conf[1], e2e_conf[2], e2e_conf[3], e2e_conf[4]);
        drafts++;
        snprintf(path, sizeof path, "%s/hidden.npy", dir);
        compare_bf16(s, "hidden", keep + D + (size_t)S * B * 4 * D + (size_t)B * D, path, (size_t)3 * D);
        snprintf(path, sizeof path, "%s/main_x.npy", dir);
        compare_bf16(s, "main_x", keep, path, (size_t)D);
        for (int j = 0; j < S; j++) {
            char what[32];
            snprintf(what, sizeof what, "M%d.x_out", j);
            snprintf(path, sizeof path, "%s/M%d.x_out.npy", dir, j);
            compare_bf16(s, what, keep + D + (size_t)j * B * 4 * D, path, (size_t)B * 4 * D);
        }
        snprintf(path, sizeof path, "%s/h.npy", dir);
        compare_bf16(s, "h", keep + D + (size_t)S * B * 4 * D, path, (size_t)B * D);
        snprintf(path, sizeof path, "%s/logits_head.npy", dir);
        compare_logits(s, "logits_head", head, path, V);
        snprintf(path, sizeof path, "%s/logits.npy", dir);
        compare_logits(s, "logits", logits, path, V);
        npy_array rc, ri;
        snprintf(path, sizeof path, "%s/confidence.npy", dir);
        char e2[256];
        if (!npy_load(path, &rc, e2, sizeof e2)) {
            snprintf(path, sizeof path, "%s/ids.npy", dir);
            if (!npy_load(path, &ri, e2, sizeof e2)) {
                printf("{\"step\": %d, \"point\": \"draft\", \"ids\": [%d, %d, %d, %d, %d], \"ref_ids\": [%d, %d, %d, %d, %d], "
                       "\"conf\": [%.3f, %.3f, %.3f, %.3f, %.3f], \"ref_conf\": [%.3f, %.3f, %.3f, %.3f, %.3f]}\n",
                       s, ids[0], ids[1], ids[2], ids[3], ids[4], ((int32_t *)ri.data)[0], ((int32_t *)ri.data)[1], ((int32_t *)ri.data)[2],
                       ((int32_t *)ri.data)[3], ((int32_t *)ri.data)[4], conf[0], conf[1], conf[2], conf[3], conf[4],
                       ((float *)rc.data)[0], ((float *)rc.data)[1], ((float *)rc.data)[2], ((float *)rc.data)[3], ((float *)rc.data)[4]);
                npy_free(&ri);
            }
            npy_free(&rc);
        }
    }
    printf("{\"event\": \"done\", \"drafts\": %d}\n", drafts);
    dsn_engine_close(e);
    return 0;
}
