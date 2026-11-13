// dsnative.h: engine.h behind plain arguments

#include "dsnative.h"
#include "engine.h"

dsn_engine *dsn_open(const char *model_dir, const char *metal_dir, double cache_gib, const char *mirror_dir, char *err,
                     size_t errlen) {
    dsn_engine_opts o = {0};
    o.cache_gib = cache_gib;
    o.metal_dir = metal_dir;
    o.mirror_dir = mirror_dir && *mirror_dir ? mirror_dir : NULL;
    o.flush_every = 8;
    o.spec_k = 0;
    o.fill_iters = 1000;
    o.probe = PROBE_PREFETCH;
    o.probe_depth = 2;
    o.probe_full = -1;
    o.attn_mma = 1;
    o.prefill_fast = 1;
    o.prefill_ahead = 1;
    dsn_engine *e = dsn_engine_open(model_dir, &o, err, errlen);
    if (e) dsn_engine_reset(e);
    return e;
}

void dsn_close(dsn_engine *e) { dsn_engine_close(e); }

int dsn_vocab_size(const dsn_engine *e) { return dsn_engine_args(e)->vocab_size; }

int dsn_position(const dsn_engine *e) { return dsn_engine_position(e); }

int dsn_context_limit(const dsn_engine *e) { return dsn_engine_context_limit(e); }

void dsn_reset(dsn_engine *e) { dsn_engine_reset(e); }

// dsn_set_lossy's bounded replay: one engine per process serves, so one setting does
static int prefill_keep = -1;

void dsn_set_lossy(dsn_engine *e, double nowait_mass, int keep) {
    const int on = nowait_mass > 0 && nowait_mass < 1;
    dsn_engine_set_nowait(e, on ? NOWAIT_RENORM : NOWAIT_OFF, 6, on ? nowait_mass : 0);
    prefill_keep = keep >= 1 ? keep : -1;
}

int dsn_prefill(dsn_engine *e, const int *tokens, int n, float *logits, char *err, size_t errlen) {
    return dsn_engine_prefill(e, tokens, n, prefill_keep, logits, 0, err, errlen);
}

int dsn_step(dsn_engine *e, int token, float *logits, char *err, size_t errlen) { return dsn_engine_step(e, token, logits, err, errlen); }

dsn_snapshot *dsn_snapshot_take(dsn_engine *e) { return dsn_engine_snapshot(e); }

void dsn_snapshot_restore(dsn_engine *e, const dsn_snapshot *s) { dsn_engine_restore(e, s); }

void dsn_snapshot_drop(dsn_snapshot *s) { dsn_snapshot_free(s); }

void dsn_counters(const dsn_engine *e, double *misses, double *read_s, double *tokens) {
    const dsn_engine_stats st = dsn_engine_stats_get(e);
    *misses = (double)st.expert_misses, *read_s = st.read_s, *tokens = (double)st.steps;
}
