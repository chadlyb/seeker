// Runs the engine from a reference dump's saved state through the dump's tokens, and compares:
//   - at every step: the top token and the logits' log-sum-exp with the dump's per-step record;
//   - at the dump's chosen steps: every layer's output streams and the full logits.
// Then it replays the last tokens twice from a snapshot, the second time with their experts all
// cached, and reports that pass's time per token: the engine's compute cost.
//
//     dsn_run MODEL_DIR METAL_DIR DUMP_DIR [--cache-gib 48] [--replay 20] [--flush 8] [--spec-k 3] [--fill 1000] [--batch 1] [--trim]
//             [--nowait drop|renorm|substitute [--nowait-max 6] [--nowait-mass 0]] [--probe-route | --probe-prefetch | --probe-prefetch-late [--probe-depth 2] [--probe-always] [--probe-lite | --probe-full N]]
//             [--read-workers 8] [--read-chunk-kib 1024 (-1: whole records)] [--read-fifo] [--mirror DIR [--mirror-share 0.3]]
//             [--save-logits FILE] [--compare-logits FILE] [--dump-routes FILE] [--prefill N [--prefill-keep 140] [--prefill-fast] [--prefill-ahead]] [--from-scratch] [--session] [--attn-core] [--profile]
//
// Each step also prints the NLL of the text's next token. --save-logits writes every step's logits to
// FILE (f32); a later run with --compare-logits FILE prints each step's KL from them, for a lossy
// option against the exact run.
//
// --batch N feeds the tokens N at a time through one forward; with --trim, each forward then keeps
// a pseudo-random 1..N of its rows and trims the rest, as partial accepts do. Every step must match --batch 1
// bit for bit (compare the logits_hash of the step events).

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

// --session's report of one turn: its time, how much of it was waiting for reads and GPU busy;
// its expert reads: demand misses, guesses started, used and dropped; and what the drive did:
// GB read (of it, from the mirror) and the time it had a read in flight. st0: the engine's counters at the turn's start.
static void print_turn(dsn_engine *e, int prompt, int tokens, double seconds, double read0, double busy0, const dsn_engine_stats *st0) {
    const dsn_engine_stats st = dsn_engine_stats_get(e);
    printf("{\"event\": \"turn\", \"kind\": \"%s\", \"tokens\": %d, \"seconds\": %.2f, \"tok_s\": %.1f, \"read_wait_s\": %.2f, \"gpu_busy_s\": %.2f, "
           "\"misses\": %llu, \"guesses\": %llu, \"guesses_used\": %llu, \"guesses_dropped\": %llu, \"gb_read\": %.1f, \"drive_busy_s\": %.2f, \"gb_mirror\": %.1f}\n",
           prompt ? "prompt" : "reply", tokens, seconds, tokens / seconds, st.read_s - read0, dsn_gpu_busy_s(dsn_engine_gpu(e)) - busy0,
           (unsigned long long)(st.expert_misses - st0->expert_misses),
           (unsigned long long)(st.spec_reads - st0->spec_reads), (unsigned long long)(st.spec_used - st0->spec_used),
           (unsigned long long)(st.spec_dropped - st0->spec_dropped), (double)(st.read_bytes - st0->read_bytes) / 1e9,
           st.drive_busy_s - st0->drive_busy_s, (double)(st.mirror_bytes - st0->mirror_bytes) / 1e9);
}

// --profile's table, per token over `tokens`: GPU time by kernel (label and kernel name), then
// by phase (the label before the space); profiling off afterwards
static void print_profile(dsn_gpu *g, int tokens) {
    int n = dsn_gpu_profile_entries(g);
    double total = 0;
    uint64_t dispatches = 0;
    const char *phases[64];
    double phase_ms[64] = {0};
    uint64_t phase_calls[64] = {0};
    int np = 0;
    for (int i = 0; i < n; i++) {
        const char *name;
        double ms;
        uint64_t calls;
        dsn_gpu_profile_entry(g, i, &name, &ms, &calls);
        total += ms;
        dispatches += calls;
        size_t len = strcspn(name, " ");
        int p = 0;
        while (p < np && (strlen(phases[p]) != len || strncmp(phases[p], name, len))) p++;
        if (p == np && np < 64) phases[np++] = strndup(name, len);
        if (p < 64) phase_ms[p] += ms, phase_calls[p] += calls;
        printf("{\"event\": \"kernel\", \"name\": \"%s\", \"ms_per_token\": %.3f, \"calls_per_token\": %.1f, \"us_per_call\": %.1f}\n", name,
               ms / tokens, (double)calls / tokens, ms / calls * 1e3);
    }
    for (int p = 0; p < np; p++)
        printf("{\"event\": \"phase\", \"name\": \"%s\", \"ms_per_token\": %.3f, \"calls_per_token\": %.1f}\n", phases[p], phase_ms[p] / tokens,
               (double)phase_calls[p] / tokens);
    printf("{\"event\": \"profile\", \"gpu_ms_per_token\": %.2f, \"dispatches_per_token\": %.0f}\n", total / tokens, (double)dispatches / tokens);
    dsn_gpu_profile(g, 0);
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: dsn_run MODEL_DIR METAL_DIR DUMP_DIR [--cache-gib 48] [--replay 20]\n");
        return 2;
    }
    const char *dump = argv[3];
    double cache_gib = 48;
    int replay = 20, profile = 0, flush = 8, spec_k = 3, fill = 1000, batch = 1, trim = 0, prefill = 0, prefill_keep = -1, from_scratch = 0, session = 0, nowait = NOWAIT_OFF;
    int nowait_max = 6;
    double nowait_mass = 0;
    int max_tokens = 0, scratch_tokens = 0;
    int probe = 0, probe_depth = 2, probe_always = 0, probe_full = -1, prefill_fast = 0, prefill_ahead = 0, attn_mma = 1, read_workers = 0, read_chunk_kib = 0, read_fifo = 0;
    const char *mirror_dir = NULL;
    double mirror_share = 0;
    uint64_t trim_rng = 1;
    const char *save_path = NULL, *cmp_path = NULL, *routes_path = NULL;
    for (int i = 4; i < argc; i++) {
        if (!strcmp(argv[i], "--profile")) profile = 1;
        else if (i + 1 < argc && !strcmp(argv[i], "--cache-gib")) cache_gib = atof(argv[++i]);
        else if (i + 1 < argc && !strcmp(argv[i], "--replay")) replay = atoi(argv[++i]);
        else if (i + 1 < argc && !strcmp(argv[i], "--flush")) flush = atoi(argv[++i]);
        else if (i + 1 < argc && !strcmp(argv[i], "--spec-k")) spec_k = atoi(argv[++i]);
        else if (i + 1 < argc && !strcmp(argv[i], "--fill")) fill = atoi(argv[++i]);
        else if (i + 1 < argc && !strcmp(argv[i], "--batch")) batch = atoi(argv[++i]);
        else if (i + 1 < argc && !strcmp(argv[i], "--prefill")) prefill = atoi(argv[++i]);
        else if (i + 1 < argc && !strcmp(argv[i], "--prefill-keep")) prefill_keep = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--prefill-fast")) prefill_fast = 1;
        else if (!strcmp(argv[i], "--prefill-ahead")) prefill_ahead = 1;
        else if (!strcmp(argv[i], "--attn-core")) attn_mma = 0;
        else if (!strcmp(argv[i], "--from-scratch")) from_scratch = 1;
        else if (!strcmp(argv[i], "--session")) session = 1;
        else if (!strcmp(argv[i], "--trim")) trim = 1;
        else if (i + 1 < argc && !strcmp(argv[i], "--nowait")) {
            const char *m = argv[++i];
            nowait = !strcmp(m, "drop") ? NOWAIT_DROP : !strcmp(m, "renorm") ? NOWAIT_RENORM : !strcmp(m, "substitute") ? NOWAIT_SUBSTITUTE : -1;
            if (nowait < 0) {
                fprintf(stderr, "--nowait takes drop, renorm or substitute\n");
                return 2;
            }
        } else if (i + 1 < argc && !strcmp(argv[i], "--nowait-max")) nowait_max = atoi(argv[++i]);
        else if (i + 1 < argc && !strcmp(argv[i], "--nowait-mass")) nowait_mass = atof(argv[++i]);
        else if (i + 1 < argc && !strcmp(argv[i], "--max-tokens")) max_tokens = atoi(argv[++i]);
        else if (i + 1 < argc && !strcmp(argv[i], "--scratch-tokens")) scratch_tokens = atoi(argv[++i]), from_scratch = 1;
        else if (!strcmp(argv[i], "--probe-route")) probe = PROBE_MEASURE;
        else if (!strcmp(argv[i], "--probe-prefetch")) probe = PROBE_PREFETCH;
        else if (!strcmp(argv[i], "--probe-prefetch-late")) probe = PROBE_PREFETCH_LATE;
        else if (i + 1 < argc && !strcmp(argv[i], "--read-workers")) read_workers = atoi(argv[++i]);
        else if (i + 1 < argc && !strcmp(argv[i], "--read-chunk-kib")) read_chunk_kib = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--read-fifo")) read_fifo = 1;
        else if (i + 1 < argc && !strcmp(argv[i], "--mirror")) mirror_dir = argv[++i];
        else if (i + 1 < argc && !strcmp(argv[i], "--mirror-share")) mirror_share = atof(argv[++i]);
        else if (i + 1 < argc && !strcmp(argv[i], "--probe-depth")) probe_depth = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--probe-always")) probe_always = 1;
        else if (!strcmp(argv[i], "--probe-lite")) probe_full = 0;
        else if (i + 1 < argc && !strcmp(argv[i], "--probe-full")) probe_full = atoi(argv[++i]);
        else if (i + 1 < argc && !strcmp(argv[i], "--save-logits")) save_path = argv[++i];
        else if (i + 1 < argc && !strcmp(argv[i], "--dump-routes")) routes_path = argv[++i];
        else if (i + 1 < argc && !strcmp(argv[i], "--compare-logits")) cmp_path = argv[++i];
    }
    if (batch < 1 || batch > 8) {
        fprintf(stderr, "--batch takes 1 to 8 tokens per forward\n");
        return 2;
    }
    char err[512] = {0};
    dsn_engine_opts o = {cache_gib, argv[2], flush, spec_k, fill, nowait, nowait_max, nowait_mass, probe, read_workers, read_chunk_kib, read_fifo, probe_depth, probe_always, probe_full, prefill_fast, attn_mma, prefill_ahead, mirror_dir, mirror_share};
    double t0 = now_s();
    dsn_engine *e = dsn_engine_open(argv[1], &o, err, sizeof err);
    if (!e) {
        fprintf(stderr, "open: %s\n", err);
        return 1;
    }
    printf("{\"event\": \"open\", \"seconds\": %.1f, \"cache_gib\": %.0f, \"mirror\": \"%s\", \"mirror_share\": %.2f}\n", now_s() - t0,
           cache_gib, mirror_dir ? mirror_dir : "", mirror_share);
    if (!from_scratch && dsn_engine_load_dump_state(e, dump, err, sizeof err)) {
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
    int n_tok = (int)tokens->len;
    double first_prefill_s = 0;  // --from-scratch: the dump's prompt's prefill
    if (from_scratch) {
        // --from-scratch: an empty sequence, then the dump's prompt through dsn_engine_prefill, in
        // place of the state the reference saved after it
        int *pt = malloc((size_t)P * sizeof *pt);
        for (int i = 0; i < (int)P; i++) pt[i] = (int)tokens->items[i].number;
        dsn_engine_reset(e);
        if (scratch_tokens > 0) {
            // --scratch-tokens N: only the prompt's first N tokens, from a cold cache, then stop: a long
            // prompt's prefill on its own
            const int n = scratch_tokens < (int)P ? scratch_tokens : (int)P;
            const dsn_engine_stats s0 = dsn_engine_stats_get(e);
            const double t = now_s(), busy0 = dsn_gpu_busy_s(dsn_engine_gpu(e));
            if (dsn_engine_prefill(e, pt, n, prefill_keep, NULL, 0, err, sizeof err)) {
                fprintf(stderr, "prefill from scratch: %s\n", err);
                return 1;
            }
            print_turn(e, 1, n, now_s() - t, s0.read_s, busy0, &s0);
            return 0;
        }
        const double tp = now_s();
        if (dsn_engine_prefill(e, pt, (int)P, prefill_keep, NULL, 0, err, sizeof err)) {
            fprintf(stderr, "prefill from scratch: %s\n", err);
            return 1;
        }
        first_prefill_s = now_s() - tp;
        printf("{\"event\": \"from_scratch\", \"tokens\": %d, \"seconds\": %.2f}\n", (int)P, first_prefill_s);
        free(pt);
    }
    // the per-step record: top token and log-sum-exp; -1 where the reference didn't decode the step
    int *ref_top = malloc((size_t)n_tok * sizeof *ref_top);
    for (int i = 0; i < n_tok; i++) ref_top[i] = -1;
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

    const int rows_max = prefill > batch ? prefill : batch;
    float *all_logits = malloc((size_t)rows_max * V * sizeof *all_logits);
    int *toks = malloc((size_t)n_tok * sizeof *toks);
    // --session: each step's turn kind (a prompt or a reply), from the dump's turns
    char *is_prompt = calloc((size_t)n_tok, 1);
    if (session) {
        const json_value *turns = json_get(&meta, "turns");
        int at = 0;
        for (size_t i = 0; turns && i < turns->len; i++) {
            const json_value *t = &turns->items[i];
            const int prompt = t->len == 2 && t->items[0].string && !strcmp(t->items[0].string, "prompt"), cnt = t->len == 2 ? (int)t->items[1].number : 0;
            for (int j = 0; j < cnt && at < n_tok; j++) is_prompt[at++] = (char)prompt;
        }
        if (!turns || at != n_tok) {
            fprintf(stderr, "--session: the dump's turns don't cover its %d tokens\n", n_tok);
            return 1;
        }
    }
    if (max_tokens > 0 && max_tokens < n_tok) n_tok = max_tokens;  // --max-tokens: stop the run at this token of the dump
    double turn_t0 = now_s(), sess_s[2] = {0, 0}, turn_read0 = 0, turn_busy0 = 0;
    dsn_engine_stats turn_st0 = dsn_engine_stats_get(e);
    int turn_tokens = 0, sess_tokens[2] = {0, 0}, turn_prompt = -1;
    uint16_t *keep = malloc((size_t)L * 4 * D * 2);
    int agree = 0, compared = 0, steps = 0, saved_agree = 0;
    double nll_sum = 0, kl_sum = 0, kl_max = 0;
    long nll_n = 0, kl_n = 0;
    // --save-logits writes every step's logits (f32, vocab_size each); --compare-logits reads such a file
    FILE *save_f = save_path ? fopen(save_path, "wb") : NULL, *cmp_f = cmp_path ? fopen(cmp_path, "rb") : NULL;
    float *saved = malloc((size_t)V * sizeof *saved);
    // --dump-routes writes each one-row step's routed experts: n_layers * n_activated_experts uint16, router order
    const size_t n_route = (size_t)dsn_engine_args(e)->n_layers * (size_t)dsn_engine_args(e)->n_activated_experts;
    uint16_t *routes = calloc(n_route, sizeof *routes);
    FILE *routes_f = routes_path ? fopen(routes_path, "wb") : NULL;
    if (routes_path && !routes_f) {
        fprintf(stderr, "can't open %s\n", routes_path);
        return 1;
    }
    dsn_engine_keep_routes(e, routes_f ? routes : NULL);
    if ((save_path && !save_f) || (cmp_path && !cmp_f)) {
        fprintf(stderr, "can't open %s\n", save_path && !save_f ? save_path : cmp_path);
        return 1;
    }
    double max_lse = 0;
    dsn_snapshot *snap = NULL;
    const int replay_from = n_tok - replay;
    dsn_engine_stats_reset(e);
    const double t1 = now_s(), busy1 = dsn_gpu_busy_s(dsn_engine_gpu(e));
    for (int s = (int)P, n = 1; s < n_tok; s += n) {
        // up to batch tokens per forward, stopping at the replay's start
        n = batch < n_tok - s ? batch : n_tok - s;
        if (s == (int)P && prefill) n = prefill < n_tok - s ? prefill : n_tok - s;  // --prefill: the first tokens in one prefill
        // --session: a prompt turn in one prefill, as a server would take a tool result; only its
        // last row's logits come back, and only that step is reported
        const int prefilled = session && is_prompt[s];
        if (prefilled)
            for (n = 1; s + n < n_tok && is_prompt[s + n];) n++;
        const int r_lo = prefilled ? n - 1 : 0;
        if (session && is_prompt[s] != turn_prompt) {
            // a new turn: the last one's time and tokens
            if (turn_prompt >= 0) {
                sess_s[turn_prompt] += now_s() - turn_t0, sess_tokens[turn_prompt] += turn_tokens;
                print_turn(e, turn_prompt, turn_tokens, now_s() - turn_t0, turn_read0, turn_busy0, &turn_st0);
            }
            turn_prompt = is_prompt[s], turn_t0 = now_s(), turn_tokens = 0;
            turn_read0 = dsn_engine_stats_get(e).read_s, turn_busy0 = dsn_gpu_busy_s(dsn_engine_gpu(e));
            turn_st0 = dsn_engine_stats_get(e);
        }
        turn_tokens += n;
        if (s < replay_from && s + n > replay_from) n = replay_from - s;
        if (s == replay_from) snap = dsn_engine_snapshot(e);
        int dumped = 0;
        for (size_t i = 0; i < dsteps->len; i++) dumped |= n == 1 && (int)dsteps->items[i].number == s;
        dsn_engine_keep_layer_outputs(e, dumped ? keep : NULL);
        for (int r = 0; r < n; r++) toks[r] = (int)tokens->items[s + r].number;
        // --profile with --prefill: the prefill too, timing every dispatch on its own
        if (s == (int)P && prefill && profile) dsn_gpu_profile(dsn_engine_gpu(e), 1);
        if (prefilled ? dsn_engine_prefill(e, toks, n, prefill_keep, all_logits, 0, err, sizeof err)
            : s == (int)P && prefill ? dsn_engine_prefill(e, toks, n, prefill_keep, all_logits, 1, err, sizeof err)
                                     : dsn_engine_forward(e, toks, n, all_logits, err, sizeof err)) {
            fprintf(stderr, "step %d: %s\n", s, err);
            return 1;
        }
        if (s == (int)P && prefill && profile) print_profile(dsn_engine_gpu(e), n);
        if (routes_f && n == 1) fwrite(routes, sizeof *routes, n_route, routes_f);
        if (trim && n > 1 && !(s == (int)P && prefill)) {
            // keep a pseudo-random 1..n rows, as a partial accept would; the rest are fed again next
            trim_rng = trim_rng * 6364136223846793005ull + 1442695040888963407ull;
            const int kept = 1 + (int)((trim_rng >> 33) % (uint64_t)n);
            if (dsn_engine_trim(e, kept, err, sizeof err)) {
                fprintf(stderr, "trim at step %d: %s\n", s, err);
                return 1;
            }
            printf("{\"event\": \"trim\", \"step\": %d, \"rows\": %d, \"kept\": %d}\n", s, n, kept);
            n = kept;
        }
        dsn_engine_stats so_far = dsn_engine_stats_get(e);
        for (int r = r_lo; r < n; r++) {
            const float *lg = all_logits + (size_t)(r - r_lo) * V;
            int top;
            double lse = logsumexp(lg, V, &top);
            // FNV-1a over the logits' bits: equal hashes mean bit-identical logits
            uint64_t hash = 0xcbf29ce484222325ull;
            const uint8_t *lb = (const uint8_t *)lg;
            for (size_t i = 0; i < (size_t)V * 4; i++) hash = (hash ^ lb[i]) * 0x100000001b3ull;
            // NLL of the text's next token
            const double nll = s + r + 1 < n_tok ? lse - lg[(int)tokens->items[s + r + 1].number] : NAN;
            // KL(saved || this) against a saved run's logits for this step, and its top token
            double kl = NAN;
            int saved_top = -1;
            if (cmp_f) {
                if (fread(saved, sizeof *saved, (size_t)V, cmp_f) == (size_t)V) {
                    double slse = logsumexp(saved, V, &saved_top);
                    kl = 0;
                    for (int v = 0; v < V; v++) {
                        const double ls = saved[v] - slse;
                        kl += exp(ls) * (ls - (lg[v] - lse));
                    }
                    kl_sum += kl, kl_n++;
                    saved_agree += saved_top == top;
                    if (kl > kl_max) kl_max = kl;
                }
            }
            if (save_f) fwrite(lg, sizeof *lg, (size_t)V, save_f);
            if (!isnan(nll)) nll_sum += nll, nll_n++;
            printf("{\"event\": \"step\", \"step\": %d, \"top\": %d, \"ref_top\": %d, \"logsumexp\": %.6f, \"logits_hash\": \"%016llx\", "
                   "\"nll\": %.5f, \"kl\": %.6g, \"saved_top\": %d, "
                   "\"t\": %.4f, \"misses\": %llu, \"spec_reads\": %llu, \"read_wait\": %.4f, \"gpu_busy\": %.4f}\n",
                   s + r, top, ref_top[s + r], lse, (unsigned long long)hash, isnan(nll) ? -1.0 : nll, isnan(kl) ? -1.0 : kl, saved_top,
                   now_s() - t1, (unsigned long long)so_far.expert_misses, (unsigned long long)so_far.spec_reads, so_far.read_s,
                   dsn_gpu_busy_s(dsn_engine_gpu(e)) - busy1);
            steps++;
            if (ref_top[s + r] >= 0) {
                compared++;
                agree += top == ref_top[s + r];
                if (fabs(lse - ref_lse[s + r]) > max_lse) max_lse = fabs(lse - ref_lse[s + r]);
            }
        }
        if (!dumped) continue;
        const float *logits = all_logits;  // a dumped step runs alone
        int top;
        const double lse = logsumexp(logits, V, &top);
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
    if (session && turn_prompt >= 0) {
        // the last turn, then the session: prompt turns' prefill and reply turns' decoding, with the
        // first prompt's prefill when --from-scratch did it
        sess_s[turn_prompt] += now_s() - turn_t0, sess_tokens[turn_prompt] += turn_tokens;
        print_turn(e, turn_prompt, turn_tokens, now_s() - turn_t0, turn_read0, turn_busy0, &turn_st0);
        const int pt = sess_tokens[1] + (from_scratch ? (int)P : 0);
        const double ps = sess_s[1] + first_prefill_s;
        printf("{\"event\": \"session\", \"prompt_tokens\": %d, \"prefill_s\": %.1f, \"prefill_tok_s\": %.1f, \"reply_tokens\": %d, "
               "\"decode_s\": %.1f, \"decode_tok_s\": %.2f, \"total_s\": %.1f}\n",
               pt, ps, pt / ps, sess_tokens[0], sess_s[0], sess_tokens[0] / sess_s[0], ps + sess_s[0]);
    }
    dsn_engine_stats st = dsn_engine_stats_get(e);
    double run_s = now_s() - t1;
    printf("{\"event\": \"run\", \"steps\": %d, \"compared\": %d, \"top_agree\": %d, \"max_lse_diff\": %.4g, \"seconds\": %.2f, "
           "\"ms_per_token\": %.1f, \"tok_s\": %.2f, \"misses_per_token\": %.1f, \"read_wait_ms_per_token\": %.1f, "
           "\"gpu_wait_ms_per_token\": %.1f, \"spec_reads_per_token\": %.1f, \"spec_used_per_token\": %.1f, \"syncs_per_token\": %.1f, "
           "\"skipped_per_token\": %.2f, \"substituted_per_token\": %.2f, \"spec_dropped_per_token\": %.2f}\n",
           steps, compared, agree, max_lse, run_s, run_s / steps * 1e3, steps / run_s, (double)st.expert_misses / steps, st.read_s / steps * 1e3,
           st.gpu_wait_s / steps * 1e3, (double)st.spec_reads / steps, (double)st.spec_used / steps, (double)st.gpu_syncs / steps,
           (double)st.expert_skipped / steps, (double)st.expert_substituted / steps, (double)st.spec_dropped / steps);
    printf("{\"event\": \"reads\", \"gb_read\": %.1f, \"gb_mirror\": %.1f, \"drive_busy_s\": %.2f}\n", (double)st.read_bytes / 1e9,
           (double)st.mirror_bytes / 1e9, st.drive_busy_s);
    printf("{\"event\": \"quality\", \"nll_steps\": %ld, \"nll_mean\": %.5f", nll_n, nll_n ? nll_sum / nll_n : 0);
    if (kl_n) printf(", \"kl_steps\": %ld, \"kl_mean\": %.6g, \"kl_max\": %.6g, \"top_agree_with_saved\": %d", kl_n, kl_sum / kl_n, kl_max, saved_agree);
    printf("}\n");
    if (st.probe_layers) {
        // provisional routing: of the probed layers' routed experts, the share the probe named; of
        // their misses, the share it named, so a prefetch would have started early
        const double routed = (double)st.probe_layers * dsn_engine_args(e)->n_activated_experts;
        printf("{\"event\": \"probe\", \"layers_per_token\": %.2f, \"named\": %.3f, \"misses_per_token\": %.2f, \"misses_named\": %.3f, "
               "\"prefetch_reads_per_token\": %.2f, \"far_layers_per_token\": %.2f, \"far_named\": %.3f}\n",
               (double)st.probe_layers / steps, st.probe_overlap / routed, (double)st.probe_misses / steps,
               st.probe_misses ? (double)st.probe_caught / st.probe_misses : 0, (double)st.probe_reads / steps,
               (double)st.probe_far_layers / steps,
               st.probe_far_layers ? st.probe_far_overlap / ((double)st.probe_far_layers * dsn_engine_args(e)->n_activated_experts) : 0);
    }
    // why routed experts weren't ready, per token, and where the expert read wait went
    printf("{\"event\": \"miss_causes\", \"inflight_per_token\": %.2f, \"probe_wrong_per_token\": %.2f, \"unprobed_per_token\": %.2f, "
           "\"wait_inflight_only_ms_per_token\": %.2f, \"wait_with_fresh_ms_per_token\": %.2f}\n",
           (double)st.miss_inflight / steps, (double)st.miss_probe_wrong / steps, (double)st.miss_unprobed / steps,
           st.wait_inflight_s / steps * 1e3, st.wait_fresh_s / steps * 1e3);
    if (st.probe_layers) {
        // the probe by how many layers ahead it guessed: layers per token, the share of routed
        // experts it named, and the share of misses it named
        printf("{\"event\": \"probe_by_distance\", \"distances\": [");
        for (int d = 1; d < DSN_PROBE_DIST; d++) {
            const uint64_t n = st.probe_dist_layers[d];
            printf("%s{\"d\": %d, \"layers_per_token\": %.2f, \"named\": %.3f, \"misses_per_token\": %.2f, \"misses_named\": %.3f}", d > 1 ? ", " : "", d,
                   (double)n / steps, n ? st.probe_dist_overlap[d] / ((double)n * dsn_engine_args(e)->n_activated_experts) : 0,
                   (double)st.probe_dist_misses[d] / steps,
                   st.probe_dist_misses[d] ? (double)st.probe_dist_caught[d] / st.probe_dist_misses[d] : 0);
        }
        printf("]}\n");
    }
    printf("{\"event\": \"dry_layers\", \"per_token\": %.2f}\n", (double)st.probe_dry_layers / steps);
    // layers that waited for expert reads, by how long: count per token and ms per token
    printf("{\"event\": \"read_waits\", \"bins_ms\": [\"<1\", \"1-2\", \"2-4\", \"4-8\", \">=8\"], \"per_token\": [");
    for (int b = 0; b < 5; b++) printf("%s%.2f", b ? ", " : "", (double)st.wait_hist[b] / steps);
    printf("], \"ms_per_token\": [");
    for (int b = 0; b < 5; b++) printf("%s%.2f", b ? ", " : "", st.wait_hist_s[b] / steps * 1e3);
    printf("]}\n");
    if (save_f) fclose(save_f);
    if (routes_f) fclose(routes_f);
    dsn_engine_keep_routes(e, NULL);
    if (cmp_f) fclose(cmp_f);

    // replay: the same tokens twice from the snapshot; the second pass has every expert cached.
    // With --profile, a third pass times every dispatch on its own (slower overall: one command
    // buffer per dispatch), to split the GPU time by phase and kernel.
    if (snap) {
        for (int pass = 0; pass < 2 + profile; pass++) {
            dsn_engine_restore(e, snap);
            dsn_engine_stats_reset(e);
            dsn_engine_keep_layer_outputs(e, NULL);
            dsn_gpu_profile(dsn_engine_gpu(e), pass == 2);
            int ok = 0;
            const double busy0 = dsn_gpu_busy_s(dsn_engine_gpu(e)), t = now_s();
            for (int s = replay_from, n = 1; s < n_tok; s += n) {
                n = batch < n_tok - s ? batch : n_tok - s;
                int toks[8];
                for (int r = 0; r < n; r++) toks[r] = (int)tokens->items[s + r].number;
                if (dsn_engine_forward(e, toks, n, all_logits, err, sizeof err)) {
                    fprintf(stderr, "replay: %s\n", err);
                    return 1;
                }
                for (int r = 0; r < n; r++) {
                    int top;
                    logsumexp(all_logits + (size_t)r * V, V, &top);
                    ok += top == ref_top[s + r];
                }
            }
            double dt = now_s() - t, busy = dsn_gpu_busy_s(dsn_engine_gpu(e)) - busy0;
            st = dsn_engine_stats_get(e);
            // gpu_busy: the GPU's time in command buffers; the rest of the step it sat idle
            printf("{\"event\": \"replay\", \"pass\": %d, \"tokens\": %d, \"top_agree\": %d, \"ms_per_token\": %.1f, \"expert_misses\": %llu, "
                   "\"read_ms_per_token\": %.1f, \"gpu_wait_ms_per_token\": %.1f, \"gpu_busy_ms_per_token\": %.1f}\n",
                   pass, replay, ok, dt / replay * 1e3, (unsigned long long)st.expert_misses, st.read_s / replay * 1e3,
                   st.gpu_wait_s / replay * 1e3, busy / replay * 1e3);
        }
        if (profile) print_profile(dsn_engine_gpu(e), replay);
        dsn_snapshot_free(snap);
    }
    json_free(&meta);
    dsn_engine_close(e);
    return 0;
}
