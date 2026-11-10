// The decode engine: the model's weights on the GPU, one sequence's state, and a step that feeds
// one token and returns its logits. See ../ARCHITECTURE.md.
//
// This version reads missing experts synchronously when a layer's routing is known, and syncs with
// the GPU once per layer for that. Overlapping reads with compute is milestone 6.

#ifndef DSN_ENGINE_H
#define DSN_ENGINE_H

#include "build.h"
#include "gpu.h"

#include <stdint.h>

typedef struct dsn_engine dsn_engine;

typedef struct {
    double cache_gib;        // expert cache size
    const char *metal_dir;   // where quantized.metal and ops.metal are
    int flush_every;         // commit a command buffer every this many dispatches; 0: once per sync
    int spec_k;              // guessed experts read ahead for the next layer; 0: none
    int fill_iters;          // filler work per pass while waiting for reads, so the GPU keeps its clock; 0: none
} dsn_engine_opts;

dsn_engine *dsn_engine_open(const char *model_dir, const dsn_engine_opts *o, char *err, size_t errlen);
void dsn_engine_close(dsn_engine *e);

const dsn_args *dsn_engine_args(const dsn_engine *e);
dsn_gpu *dsn_engine_gpu(dsn_engine *e);

// The sequence state from a reference dump's saved state (smoke/dump_reference.py): window rings,
// compressed rows, indexer keys, compressor tails, the position and the Engram history.
int dsn_engine_load_dump_state(dsn_engine *e, const char *dump_dir, char *err, size_t errlen);

// Feeds L tokens (1 to 8) at the current position in one forward: a verify batch, or a prefill
// chunk. logits, if given, gets L rows of vocab_size floats. Each row is bit-identical to feeding
// the tokens one at a time, and so is the state the forward leaves.
int dsn_engine_forward(dsn_engine *e, const int *tokens, int L, float *logits, char *err, size_t errlen);

// Keeps only the first keep (1 to L) tokens of the last forward, as after a partial accept: the
// state becomes exactly what a forward of those tokens alone would leave.
int dsn_engine_trim(dsn_engine *e, int keep, char *err, size_t errlen);

// Feeds one token at the current position: the forward with L = 1.
int dsn_engine_step(dsn_engine *e, int token, float *logits, char *err, size_t errlen);

// After each layer of the next steps, copy the streams [4, dim] bf16 into keep[layer]
// (n_layers * 4 * dim uint16 values), or NULL to stop.
void dsn_engine_keep_layer_outputs(dsn_engine *e, uint16_t *keep);

// A copy of the sequence state, to rerun the same tokens.
typedef struct dsn_snapshot dsn_snapshot;
dsn_snapshot *dsn_engine_snapshot(dsn_engine *e);
void dsn_engine_restore(dsn_engine *e, const dsn_snapshot *s);
void dsn_snapshot_free(dsn_snapshot *s);

typedef struct {
    uint64_t steps, expert_hits, expert_misses, gpu_syncs, spec_reads, spec_used;
    double read_s, gpu_wait_s, step_s;  // read_s: time waiting for reads (experts and Engram rows)
} dsn_engine_stats;
dsn_engine_stats dsn_engine_stats_get(const dsn_engine *e);
void dsn_engine_stats_reset(dsn_engine *e);

#endif
