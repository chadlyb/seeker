// The engine for other languages: a C ABI with plain arguments, for Python's ctypes
// (server/native_llm.py). It wraps engine.h with the settings measured best: provisional-routing
// prefetch two layers ahead, no old next-layer guesses, the GPU filler, attention on the matrix
// units; prefill through the matmul kernels (prefill_fast: equal to exact to rounding), reading
// each next layer's guessed experts ahead.
// Calls on one handle must come from one thread at a time.

#ifndef DSNATIVE_H
#define DSNATIVE_H

#include <stddef.h>

typedef struct dsn_engine dsn_engine;
typedef struct dsn_snapshot dsn_snapshot;

// Opens the build in model_dir, with shaders from metal_dir and an expert cache of cache_gib.
// The sequence starts empty. NULL on failure, with a message in err.
dsn_engine *dsn_open(const char *model_dir, const char *metal_dir, double cache_gib, char *err, size_t errlen);
void dsn_close(dsn_engine *e);

int dsn_vocab_size(const dsn_engine *e);
int dsn_position(const dsn_engine *e);  // tokens in the sequence
int dsn_context_limit(const dsn_engine *e);  // tokens the sequence can hold: prompt and reply together

// An empty sequence
void dsn_reset(dsn_engine *e);

// Feeds n tokens layer by layer, through the matmul kernels (engine.h: dsn_engine_prefill,
// prefill_fast). logits, if given, gets the last token's (vocab_size floats). 0, or -1 with a
// message in err.
int dsn_prefill(dsn_engine *e, const int *tokens, int n, float *logits, char *err, size_t errlen);

// Feeds one token; logits, if given, gets its vocab_size floats
int dsn_step(dsn_engine *e, int token, float *logits, char *err, size_t errlen);

// A copy of the sequence state, to come back to (prefix reuse); free each with dsn_snapshot_free
dsn_snapshot *dsn_snapshot_take(dsn_engine *e);
void dsn_snapshot_restore(dsn_engine *e, const dsn_snapshot *s);
void dsn_snapshot_drop(dsn_snapshot *s);

// Counters since open: expert misses, seconds waiting for reads, tokens fed
void dsn_counters(const dsn_engine *e, double *misses, double *read_s, double *tokens);

#endif
