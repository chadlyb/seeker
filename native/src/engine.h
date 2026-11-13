// The decode engine: the model's weights on the GPU, one sequence's state, and a step that feeds
// one token and returns its logits. See ../ARCHITECTURE.md.
//
// Missing experts are read through a demand-first read queue (readq.h) when a layer's routing is
// known, with the GPU synced once per layer for that; guesses for the next layer are read behind them.

#ifndef DSN_ENGINE_H
#define DSN_ENGINE_H

#include "build.h"
#include "gpu.h"

#include <stdint.h>

typedef struct dsn_engine dsn_engine;

// The no-wait mode's choices for an expert that isn't ready in the cache (dsn_engine_opts.nowait)
enum { NOWAIT_OFF, NOWAIT_DROP, NOWAIT_RENORM, NOWAIT_SUBSTITUTE };

// Provisional routing (dsn_engine_opts.probe): at a layer waiting for reads, the next layer's router
// runs on the output so far, and optionally the layers after it (probe_depth); MEASURE only scores
// its picks, PREFETCH also reads them at once, PREFETCH_LATE once that layer's own reads have landed
enum { PROBE_OFF, PROBE_MEASURE, PROBE_PREFETCH, PROBE_PREFETCH_LATE };

typedef struct {
    double cache_gib;        // expert cache size
    const char *metal_dir;   // where quantized.metal and ops.metal are
    int flush_every;         // commit a command buffer every this many dispatches; 0: once per sync
    int spec_k;              // guessed experts read ahead for the next layer; 0: none
    int fill_iters;          // filler work per pass while waiting for reads, so the GPU keeps its clock; 0: none
    // The no-wait mode, optional and lossy: what fills a left-out expert's place (NOWAIT_*; 0 waits for
    // every read), and which missing experts may be left out: at most nowait_max per token and layer,
    // the lightest first, while the experts kept carry at least nowait_mass of the routing weight.
    // The rest are waited for.
    int nowait, nowait_max;
    double nowait_mass;
    int probe;               // provisional routing (one row per forward): PROBE_MEASURE, or PROBE_PREFETCH to act on it; changes no output
    // Expert reads (readq.h): worker threads (0: 8) and chunk size (0: 1 MiB; -1: whole records).
    // read_fifo puts guesses and demand reads in one queue and never drops a guess, to compare against.
    int read_workers, read_chunk_kib, read_fifo;
    int probe_depth;         // layers the probe runs ahead, each on the one before's provisional output (0: 2)
    int probe_always;        // run the probe at every layer, not only at layers that wait for reads
    int probe_full;          // dry layers that run in full; later ones skip attention and the shared expert (negative: all)
    int prefill_fast;        // prefill's MoE and attention projections through matmul kernels: equal to the exact path to rounding, not bit for bit
    int attn_mma;            // attention's core on the matrix units (nax.metal) when there, else attn_core: equal to rounding.
                             // dsn_run, dsn_gen and dsnative.h turn it on
    int prefill_ahead;       // prefill reads layer l + 1's experts while layer l computes, guessed by l + 1's router on l's rows
    // The mirror (readq.h): a directory on a second drive holding a copy of experts/, or NULL for
    // none. Each record's last mirror_share of bytes comes from it (0: 0.3), read by read_workers
    // threads of its own.
    const char *mirror_dir;
    double mirror_share;
} dsn_engine_opts;

dsn_engine *dsn_engine_open(const char *model_dir, const dsn_engine_opts *o, char *err, size_t errlen);
void dsn_engine_close(dsn_engine *e);

const dsn_args *dsn_engine_args(const dsn_engine *e);
int dsn_engine_position(const dsn_engine *e);  // tokens in the sequence so far
int dsn_engine_context_limit(const dsn_engine *e);  // tokens the sequence can hold (COMP_CAP compressed rows per layer)
dsn_gpu *dsn_engine_gpu(dsn_engine *e);

// The sequence state from a reference dump's saved state (smoke/dump_reference.py): window rings,
// compressed rows, indexer keys, compressor tails, the position and the Engram history.
int dsn_engine_load_dump_state(dsn_engine *e, const char *dump_dir, char *err, size_t errlen);

// The no-wait mode from here on, as dsn_engine_opts' nowait, nowait_max and nowait_mass; NOWAIT_OFF
// goes back to waiting for every read.
void dsn_engine_set_nowait(dsn_engine *e, int nowait, int nowait_max, double nowait_mass);

// An empty sequence at position 0, to prefill a prompt from its start.
void dsn_engine_reset(dsn_engine *e);

// Feeds L tokens (1 to 8) at the current position in one forward: a verify batch, or a prefill
// chunk. logits, if given, gets L rows of vocab_size floats. Each row is bit-identical to feeding
// the tokens one at a time, and so is the state the forward leaves.
int dsn_engine_forward(dsn_engine *e, const int *tokens, int L, float *logits, char *err, size_t errlen);

// Keeps only the first keep (1 to L) tokens of the last forward, as after a partial accept: the
// state becomes exactly what a forward of those tokens alone would leave.
int dsn_engine_trim(dsn_engine *e, int keep, char *err, size_t errlen);

// DSpark. Seeds the draft layers' windows with rows row0 .. row0 + n - 1 of the last forward: their
// hidden states at their positions (the reference's DSpark.seed).
int dsn_engine_seed(dsn_engine *e, int row0, int n, char *err, size_t errlen);

// A greedy draft of 5 tokens from token, at the position after row `row` of the last forward, and
// that row's hidden state (DSpark.draft at temperature 0). ids and conf get 5 values; logits (with
// the Markov bias) and head_logits (without it), if given, get 5 rows of vocab_size floats. The
// draft layers' weights and experts load at the first call. The main model's state is unchanged.
int dsn_engine_draft(dsn_engine *e, int token, int row, int *ids, float *conf, float *logits, float *head_logits, char *err,
                     size_t errlen);

// For tests: after each draft, buf gets main_x [dim], each stage's output streams [stages, 5, 4, dim],
// h [5, dim] and the hidden state [3 * dim], all bf16. NULL turns it off.
void dsn_engine_keep_draft(dsn_engine *e, uint16_t *buf);

// The draft windows from a reference dump made with --draft-steps. Returns 0, 1 when the dump has
// none, or -1.
int dsn_engine_load_draft_state(dsn_engine *e, const char *dump_dir);

// For tests: replaces row row's hidden state and the draft windows with a dumped draft's inputs
// (draft{S}/hidden.npy and M{j}.ring_kv/pos.npy), to check the draft layers on their own.
int dsn_engine_load_draft_inputs(dsn_engine *e, const char *draft_dir, int row);

// Feeds one token at the current position: the forward with L = 1.
int dsn_engine_step(dsn_engine *e, int token, float *logits, char *err, size_t errlen);

// Feeds n tokens at the current position, layer by layer (1,024 at a time): each layer runs on every
// token before the next, so each expert is read once for all its tokens ([docs/prefill.md]). Each
// row's logits, and the state it leaves, are bit-identical to feeding the tokens one at a time.
// logits, if given, gets every row's (all_rows) or the last row's. dsn_engine_trim can't follow it.
// keep: bounded replay, as DeepSeek's serving does. The layers after the last KV source run only
// on the last keep rows (the reference keeps 140), and see none of the window before them; 0 skips
// them, as for every chunk of a long prompt but the last. Negative: every row, exact. Only the
// rows those layers ran on get logits.
int dsn_engine_prefill(dsn_engine *e, const int *tokens, int n, int keep, float *logits, int all_rows, char *err, size_t errlen);

// After each layer of the next steps, copy the streams [4, dim] bf16 into keep[layer]
// (n_layers * 4 * dim uint16 values), or NULL to stop.
void dsn_engine_keep_layer_outputs(dsn_engine *e, uint16_t *keep);

// After each layer of the next one-row forwards, its routed experts, in the router's order, go to
// ids[layer * n_activated_experts ..], or NULL to stop.
void dsn_engine_keep_routes(dsn_engine *e, uint16_t *ids);

// A copy of the sequence state, to rerun the same tokens.
typedef struct dsn_snapshot dsn_snapshot;
dsn_snapshot *dsn_engine_snapshot(dsn_engine *e);
void dsn_engine_restore(dsn_engine *e, const dsn_snapshot *s);
void dsn_snapshot_free(dsn_snapshot *s);

#define DSN_PROBE_DIST 9

typedef struct {
    uint64_t steps, expert_hits, expert_misses, gpu_syncs, spec_reads, spec_used;
    uint64_t spec_dropped;  // guesses whose layer routed without them, dropped before they were fully read
    // routed experts not ready when their layer routes, by cause (waiting mode): a guess still being
    // read, a fresh read at a layer the probe guessed, and one at a layer it didn't; and the read
    // wait at layers whose waited reads were all already in flight, and at the rest
    uint64_t miss_inflight, miss_probe_wrong, miss_unprobed;
    double wait_inflight_s, wait_fresh_s;
    uint64_t expert_skipped, expert_substituted;  // the no-wait mode: experts left out, and those replaced
    // the provisional-routing probe: layers it guessed; of their routed experts, those it named, the
    // missing ones, and the missing ones it named
    uint64_t probe_layers, probe_overlap, probe_misses, probe_caught, probe_reads;  // probe_reads: reads it started (PROBE_PREFETCH)
    uint64_t probe_far_layers, probe_far_overlap;  // the same, for layers guessed 2 or more layers ahead
    // by distance d (1 to DSN_PROBE_DIST - 1; farther counts in the last): layers guessed d layers
    // ahead, their routed experts the probe named, their misses, and the misses it named
    uint64_t probe_dist_layers[DSN_PROBE_DIST], probe_dist_overlap[DSN_PROBE_DIST], probe_dist_misses[DSN_PROBE_DIST],
        probe_dist_caught[DSN_PROBE_DIST];
    // layers that waited for reads (waiting mode), by read wait: under 1, 2, 4, 8 ms, and longer
    uint64_t wait_hist[5], probe_dry_layers;  // probe_dry_layers: dry layers the probe ran
    double wait_hist_s[5];
    double read_s, gpu_wait_s, step_s;  // read_s: time waiting for reads (experts and Engram rows)
    uint64_t read_bytes;   // expert bytes read from the drives, since the engine opened
    uint64_t mirror_bytes; // of them, bytes read from the mirror
    double drive_busy_s;   // time with at least one expert read in flight, since the engine opened
} dsn_engine_stats;
dsn_engine_stats dsn_engine_stats_get(const dsn_engine *e);
void dsn_engine_stats_reset(dsn_engine *e);

#endif
