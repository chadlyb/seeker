// Runs the engine from a reference dump's saved state through the dump's tokens, and compares:
//   - at every step: the top token and the logits' log-sum-exp with the dump's per-step record;
//   - at the dump's chosen steps: every layer's output streams and the full logits.
// Then it replays the last tokens twice from a snapshot, the second time with their experts all
// cached, and reports that pass's time per token: the engine's compute cost.
//
//     dsn_run MODEL_DIR METAL_DIR DUMP_DIR [--cache-gib 48] [--replay 20]

#include "engine.h"
#include "json.h"
#include "npy.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec / 1e9;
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

static int ordered(uint16_t b) { return b & 0x8000 ? -(int)(b & 0x7FFF) : (int)b; }

static uint16_t bf16_bits(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return (uint16_t)(u >> 16);
}

static double logsumexp(const float *x, int n, int *top) {
    float m = -INFINITY;
    int best = 0;
    for (int i = 0; i < n; i++)
        if (x[i] > m) m = x[i], best = i;
    double s = 0;
    for (int i = 0; i < n; i++) s += exp((double)x[i] - m);
    *top = best;
    return m + log(s);
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: dsn_run MODEL_DIR METAL_DIR DUMP_DIR [--cache-gib 48] [--replay 20]\n");
        return 2;
    }
    const char *dump = argv[3];
    double cache_gib = 48;
    int replay = 20;
    for (int i = 4; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--cache-gib")) cache_gib = atof(argv[i + 1]);
        else if (!strcmp(argv[i], "--replay")) replay = atoi(argv[i + 1]);
    }
    char err[512] = {0};
    dsn_engine_opts o = {cache_gib, argv[2]};
    double t0 = now_s();
    dsn_engine *e = dsn_engine_open(argv[1], &o, err, sizeof err);
    if (!e) {
        fprintf(stderr, "open: %s\n", err);
        return 1;
    }
    printf("{\"event\": \"open\", \"seconds\": %.1f, \"cache_gib\": %.0f}\n", now_s() - t0, cache_gib);
    if (dsn_engine_load_dump_state(e, dump, err, sizeof err)) {
        fprintf(stderr, "state: %s\n", err);
        return 1;
    }
    const dsn_args *A = dsn_engine_args(e);
    const int V = A->vocab_size, L = A->n_layers, D = A->dim;

    char path[4096];
    snprintf(path, sizeof path, "%s/meta.json", dump);
    json_value meta = read_json(path);
    const json_value *tokens = json_get(&meta, "tokens"), *dsteps = json_get(&meta, "dump_steps");
    int64_t P;
    json_get_int(&meta, "prefill", &P);
    const int n_tok = (int)tokens->len;
    // the per-step record: top token and log-sum-exp
    int *ref_top = calloc((size_t)n_tok, sizeof *ref_top);
    double *ref_lse = calloc((size_t)n_tok, sizeof *ref_lse);
    snprintf(path, sizeof path, "%s/steps.jsonl", dump);
    FILE *sf = fopen(path, "r");
    char line[512];
    while (sf && fgets(line, sizeof line, sf)) {
        json_value s;
        if (json_parse(line, strlen(line), &s, err, sizeof err)) continue;
        int64_t st, top;
        double lse;
        if (!json_get_int(&s, "step", &st) && !json_get_int(&s, "top", &top) && !json_get_double(&s, "logsumexp", &lse) && st < n_tok) {
            ref_top[st] = (int)top;
            ref_lse[st] = lse;
        }
        json_free(&s);
    }
    if (sf) fclose(sf);

    float *logits = malloc((size_t)V * sizeof *logits);
    uint16_t *keep = malloc((size_t)L * 4 * D * 2);
    int agree = 0, steps = 0;
    double max_lse = 0;
    dsn_snapshot *snap = NULL;
    const int replay_from = n_tok - replay;
    dsn_engine_stats_reset(e);
    double t1 = now_s();
    for (int s = (int)P; s < n_tok; s++) {
        if (s == replay_from) snap = dsn_engine_snapshot(e);
        int dumped = 0;
        for (size_t i = 0; i < dsteps->len; i++) dumped |= (int)dsteps->items[i].number == s;
        dsn_engine_keep_layer_outputs(e, dumped ? keep : NULL);
        if (dsn_engine_step(e, (int)tokens->items[s].number, logits, err, sizeof err)) {
            fprintf(stderr, "step %d: %s\n", s, err);
            return 1;
        }
        int top;
        double lse = logsumexp(logits, V, &top);
        agree += top == ref_top[s];
        printf("{\"event\": \"step\", \"step\": %d, \"top\": %d, \"ref_top\": %d, \"logsumexp\": %.6f}\n", s, top, ref_top[s], lse);
        steps++;
        if (fabs(lse - ref_lse[s]) > max_lse) max_lse = fabs(lse - ref_lse[s]);
        if (!dumped) continue;
        // every layer's output, then the logits
        for (int layer = 0; layer < L; layer++) {
            snprintf(path, sizeof path, "%s/step%03d/L%02d.hc_post.ffn.npy", dump, s, layer);
            npy_array r;
            if (npy_load(path, &r, err, sizeof err)) continue;
            int differ = 0, max_ulp = 0;
            double max_abs = 0, ref_max = 0;
            const uint16_t *ours = keep + (size_t)layer * 4 * D;
            for (size_t i = 0; i < r.count; i++) {
                float rv = ((float *)r.data)[i];
                uint16_t rb = bf16_bits(rv);
                if (ours[i] != rb) differ++;
                int u = abs(ordered(ours[i]) - ordered(rb));
                if (u > max_ulp) max_ulp = u;
                uint32_t ou = (uint32_t)ours[i] << 16;
                float of;
                memcpy(&of, &ou, 4);
                if (fabs(of - rv) > max_abs) max_abs = fabs(of - rv);
                if (fabs(rv) > ref_max) ref_max = fabs(rv);
            }
            printf("{\"event\": \"layer\", \"step\": %d, \"layer\": %d, \"n\": %zu, \"differ\": %d, \"max_ulp\": %d, \"max_abs\": %.3g, "
                   "\"ref_max\": %.3g}\n", s, layer, r.count, differ, max_ulp, max_abs, ref_max);
            npy_free(&r);
        }
        snprintf(path, sizeof path, "%s/step%03d/model.logits.npy", dump, s);
        npy_array r;
        if (!npy_load(path, &r, err, sizeof err)) {
            // KL(ref || ours) and identical logits
            int rtop;
            double rlse = logsumexp(r.data, V, &rtop), kl = 0;
            int same = 0;
            for (int i = 0; i < V; i++) {
                double lr = ((float *)r.data)[i] - rlse, lo = logits[i] - lse;
                kl += exp(lr) * (lr - lo);
                same += ((float *)r.data)[i] == logits[i];
            }
            printf("{\"event\": \"logits\", \"step\": %d, \"same\": %d, \"n\": %d, \"top\": %d, \"ref_top\": %d, \"kl\": %.3g}\n", s, same, V,
                   top, rtop, kl);
            npy_free(&r);
        }
    }
    dsn_engine_stats st = dsn_engine_stats_get(e);
    double run_s = now_s() - t1;
    printf("{\"event\": \"run\", \"steps\": %d, \"top_agree\": %d, \"max_lse_diff\": %.4g, \"seconds\": %.2f, \"ms_per_token\": %.1f, "
           "\"expert_hits\": %llu, \"expert_misses\": %llu, \"read_s\": %.2f, \"gpu_wait_s\": %.2f, \"syncs_per_token\": %.1f}\n",
           steps, agree, max_lse, run_s, run_s / steps * 1e3, (unsigned long long)st.expert_hits, (unsigned long long)st.expert_misses,
           st.read_s, st.gpu_wait_s, (double)st.gpu_syncs / steps);

    // replay: the same tokens twice from the snapshot; the second pass has every expert cached
    if (snap) {
        for (int pass = 0; pass < 2; pass++) {
            dsn_engine_restore(e, snap);
            dsn_engine_stats_reset(e);
            dsn_engine_keep_layer_outputs(e, NULL);
            int ok = 0;
            double t = now_s();
            for (int s = replay_from; s < n_tok; s++) {
                if (dsn_engine_step(e, (int)tokens->items[s].number, logits, err, sizeof err)) {
                    fprintf(stderr, "replay: %s\n", err);
                    return 1;
                }
                int top;
                logsumexp(logits, V, &top);
                ok += top == ref_top[s];
            }
            double dt = now_s() - t;
            st = dsn_engine_stats_get(e);
            printf("{\"event\": \"replay\", \"pass\": %d, \"tokens\": %d, \"top_agree\": %d, \"ms_per_token\": %.1f, \"expert_misses\": %llu, "
                   "\"read_ms_per_token\": %.1f, \"gpu_wait_ms_per_token\": %.1f}\n",
                   pass, replay, ok, dt / replay * 1e3, (unsigned long long)st.expert_misses, st.read_s / replay * 1e3,
                   st.gpu_wait_s / replay * 1e3);
        }
        dsn_snapshot_free(snap);
    }
    json_free(&meta);
    dsn_engine_close(e);
    return 0;
}
