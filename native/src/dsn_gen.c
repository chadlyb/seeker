// Generates greedily from a reference dump's saved state, plain or with DSpark, and times it. At
// temperature 0 the two must give the same tokens: a DSpark round's verify rows are bit-identical
// to single steps, and a trim leaves exactly the state of the accepted tokens alone.
//
//     dsn_gen MODEL_DIR METAL_DIR DUMP_DIR [--tokens 200] [--warmup 0] [--cache-gib 48] [--dspark] [--threshold 0.5]
//
// Times only the tokens after the first --warmup ones, once the expert cache has warmed.
//
// The dump needs the draft layers' windows (dump_reference.py --draft-steps). The first token is the
// dump's token at its prefill position; generation continues from the model's own choices. Prints
// the tokens, then one JSON line with tok/s and, for DSpark, rounds, drafts checked and accepted.
// A round (dspark.py DSpark.generate, at temperature 0):
//   1. draft 5 tokens from the newest token t and the hidden state of the row that chose it;
//   2. keep the longest prefix whose running product of confidences stays at or above the threshold;
//   3. verify t and that prefix in one forward;
//   4. accept drafts up to the first that differs from the full model's argmax, which comes next;
//   5. trim to the accepted rows, and seed the draft windows with all but the last of them.

#include "engine.h"
#include "json.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define DRAFT_B 5

static double clock_gettime_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec / 1e9;
}

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec / 1e9;
}

// one forward's costs, summed per batch size: wall time, waiting on reads, GPU busy, expert misses
typedef struct {
    int calls;
    double wall, read, busy;
    unsigned long long misses;
} fw_cost;

static fw_cost costs[DRAFT_B + 2];
static int costing;

static int forward(dsn_engine *e, const int *toks, int L, float *logits, char *err, size_t errlen) {
    const dsn_engine_stats s0 = dsn_engine_stats_get(e);
    const double b0 = dsn_gpu_busy_s(dsn_engine_gpu(e)), t0 = clock_gettime_s();
    const int rc = dsn_engine_forward(e, toks, L, logits, err, errlen);
    const dsn_engine_stats s1 = dsn_engine_stats_get(e);
    if (costing) {
        fw_cost *c = &costs[L];
        c->calls++;
        c->wall += clock_gettime_s() - t0;
        c->read += s1.read_s - s0.read_s;
        c->busy += dsn_gpu_busy_s(dsn_engine_gpu(e)) - b0;
        c->misses += s1.expert_misses - s0.expert_misses;
    }
    return rc;
}

static int argmax(const float *x, int n) {
    int best = 0;
    for (int i = 1; i < n; i++)
        if (x[i] > x[best]) best = i;
    return best;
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
        fprintf(stderr, "usage: dsn_gen MODEL_DIR METAL_DIR DUMP_DIR [--tokens 200] [--cache-gib 48] [--dspark] [--threshold 0.5]\n");
        return 2;
    }
    const char *dump = argv[3];
    double cache_gib = 48, threshold = 0.5;
    int n_gen = 200, dspark = 0, warmup = 0;
    for (int i = 4; i < argc; i++) {
        if (!strcmp(argv[i], "--dspark")) dspark = 1;
        else if (i + 1 < argc && !strcmp(argv[i], "--tokens")) n_gen = atoi(argv[++i]);
        else if (i + 1 < argc && !strcmp(argv[i], "--cache-gib")) cache_gib = atof(argv[++i]);
        else if (i + 1 < argc && !strcmp(argv[i], "--threshold")) threshold = atof(argv[++i]);
        else if (i + 1 < argc && !strcmp(argv[i], "--warmup")) warmup = atoi(argv[++i]);
    }
    char err[512] = {0};
    dsn_engine_opts o = {cache_gib, argv[2], 8, 3, 1000, NOWAIT_OFF, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 1, 0, NULL, 0};
    dsn_engine *e = dsn_engine_open(argv[1], &o, err, sizeof err);
    if (!e) {
        fprintf(stderr, "open: %s\n", err);
        return 1;
    }
    if (dsn_engine_load_dump_state(e, dump, err, sizeof err) || dsn_engine_load_draft_state(e, dump)) {
        fprintf(stderr, "state: %s (a dump made with --draft-steps?)\n", err);
        return 1;
    }
    const int V = dsn_engine_args(e)->vocab_size;
    char path[4096];
    snprintf(path, sizeof path, "%s/meta.json", dump);
    json_value meta = read_json(path);
    int64_t P;
    json_get_int(&meta, "prefill", &P);
    const int first = (int)json_get(&meta, "tokens")->items[P].number;

    float *logits = malloc((size_t)(DRAFT_B + 1) * V * sizeof *logits);
    int *out = malloc((size_t)(n_gen + DRAFT_B + 1) * sizeof *out);
    int n_out = 0, rounds = 0, checked = 0, accepted = 0;
    double t_draft = 0, t_verify = 0, t_trim = 0;
    // the first forward: the dump's next token, whose row chooses t
    if (dsn_engine_forward(e, &first, 1, logits, err, sizeof err)) {
        fprintf(stderr, "forward: %s\n", err);
        return 1;
    }
    int t = argmax(logits, V), row = 0;
    out[n_out++] = t;
    // the timing and counts start once warmup tokens are out, so the expert cache has warmed
    double t0 = now_s();
    int n0 = n_out, timing = 0;
    while (n_out < n_gen) {
        if (!timing && n_out >= warmup) {
            timing = 1, t0 = now_s(), n0 = n_out;
            rounds = checked = accepted = 0, t_draft = t_verify = t_trim = 0;
            costing = 1;
        }
        if (!dspark) {
            if (forward(e, &t, 1, logits, err, sizeof err)) break;
            out[n_out++] = t = argmax(logits, V);
            continue;
        }
        // 1-2: draft, and how many to check
        int drafts[DRAFT_B];
        float conf[DRAFT_B];
        double ts = now_s();
        if (dsn_engine_draft(e, t, row, drafts, conf, NULL, NULL, err, sizeof err)) break;
        t_draft += now_s() - ts;
        int k = 0;
        double prod = 1;
        while (k < DRAFT_B && k < n_gen - n_out - 1) {
            prod *= conf[k];
            if (prod < threshold) break;
            k++;
        }
        // 3: verify t and the drafts
        int batch[DRAFT_B + 1] = {t};
        for (int i = 0; i < k; i++) batch[i + 1] = drafts[i];
        ts = now_s();
        if (forward(e, batch, k + 1, logits, err, sizeof err)) break;
        t_verify += now_s() - ts;
        // 4: accept up to the first draft the full model disagrees with
        int acc = 0, nxt;
        for (;;) {
            nxt = argmax(logits + (size_t)acc * V, V);
            if (acc == k || nxt != drafts[acc]) break;
            out[n_out++] = drafts[acc++];
        }
        out[n_out++] = nxt;
        // 5: keep t and the accepted drafts; their hidden states but the last go to the draft windows
        ts = now_s();
        if (dsn_engine_trim(e, acc + 1, err, sizeof err) || dsn_engine_seed(e, 0, acc, err, sizeof err)) break;
        t_trim += now_s() - ts;
        rounds++, checked += k, accepted += acc;
        t = nxt, row = acc;
    }
    const double dt = now_s() - t0;
    const int timed = n_out - n0;
    if (err[0]) {
        fprintf(stderr, "generate: %s\n", err);
        return 1;
    }
    if (n_out > n_gen) n_out = n_gen;
    printf("{\"tokens\": [");
    for (int i = 0; i < n_out; i++) printf("%s%d", i ? ", " : "", out[i]);
    printf("]}\n");
    // the first token came from the setup forward, outside the timing
    printf("{\"event\": \"generate\", \"mode\": \"%s\", \"tokens\": %d, \"timed\": %d, \"seconds\": %.2f, \"tok_s\": %.2f", dspark ? "dspark" : "plain", n_out, timed,
           dt, timed / dt);
    if (dspark)
        printf(", \"rounds\": %d, \"tokens_per_round\": %.2f, \"drafts_checked\": %d, \"drafts_accepted\": %d, \"accept_rate\": %.3f, "
               "\"draft_ms_per_round\": %.1f, \"verify_ms_per_round\": %.1f",
               rounds, rounds ? (double)timed / rounds : 0, checked, accepted, checked ? (double)accepted / checked : 0,
               rounds ? t_draft / rounds * 1e3 : 0, rounds ? t_verify / rounds * 1e3 : 0);
    if (dspark) printf(", \"trim_seed_ms_per_round\": %.1f", rounds ? t_trim / rounds * 1e3 : 0);
    printf("}\n");
    // where the timed forwards' time went, by rows per forward
    for (int L = 1; L <= DRAFT_B + 1; L++) {
        const fw_cost *c = &costs[L];
        if (!c->calls) continue;
        printf("{\"event\": \"forwards\", \"rows\": %d, \"calls\": %d, \"ms_per_call\": %.1f, \"read_wait_ms\": %.1f, \"gpu_busy_ms\": %.1f, "
               "\"other_ms\": %.1f, \"misses_per_call\": %.1f, \"ms_per_row\": %.1f, \"misses_per_row\": %.1f}\n",
               L, c->calls, c->wall / c->calls * 1e3, c->read / c->calls * 1e3, c->busy / c->calls * 1e3,
               (c->wall - c->read - c->busy) / c->calls * 1e3, (double)c->misses / c->calls, c->wall / c->calls / L * 1e3,
               (double)c->misses / c->calls / L);
    }
    dsn_engine_close(e);
    return 0;
}
