// The Metal side, behind a C interface: the device, buffers that wrap mapped files without a
// copy, and kernels compiled at runtime from source.

#ifndef DSN_GPU_H
#define DSN_GPU_H

#include <stddef.h>
#include <stdint.h>

typedef struct dsn_gpu dsn_gpu;

dsn_gpu *dsn_gpu_open(char *err, size_t errlen);
void dsn_gpu_close(dsn_gpu *g);

const char *dsn_gpu_name(const dsn_gpu *g);
// The largest buffer the device allows, in bytes (80.6 GiB on the Mac).
size_t dsn_gpu_max_buffer(const dsn_gpu *g);
// The GPU time, in seconds, of every batch's command buffers since the device opened. Against wall
// time, it shows how long the GPU sat idle between them (not counted while profiling).
double dsn_gpu_busy_s(const dsn_gpu *g);

// Wraps len bytes at ptr, which must be page-aligned (an mmap), in a Metal buffer without copying.
// Returns a handle, or -1. Mapping the same pointer again returns the same handle.
int dsn_gpu_map(dsn_gpu *g, const void *ptr, size_t len, char *err, size_t errlen);

// Allocates a shared (CPU- and GPU-visible) buffer. Returns a handle, or -1.
int dsn_gpu_alloc(dsn_gpu *g, size_t len, char *err, size_t errlen);
void *dsn_gpu_contents(dsn_gpu *g, int buf);
// Releases an allocated buffer's memory. Its handle stays reserved and must not be used again.
void dsn_gpu_free(dsn_gpu *g, int buf);

// Compiles a .metal source file and adds its kernels. Returns 0, or -1.
int dsn_gpu_library(dsn_gpu *g, const char *path, char *err, size_t errlen);

// A compute pipeline for a kernel in a loaded library, cached by name. Returns a handle, or -1.
int dsn_gpu_pipeline(dsn_gpu *g, const char *name, char *err, size_t errlen);

// One kernel argument: a buffer range when buf >= 0, otherwise len bytes copied from bytes.
typedef struct {
    int buf;
    uint64_t off;
    const void *bytes;
    uint32_t len;
} dsn_arg;

// Encodes `repeats` dispatches of pipeline pso, each over grid threadgroups of tg threads, into
// one command buffer, and waits. gpu_ms, if given, gets the GPU time per dispatch.
int dsn_gpu_run(dsn_gpu *g, int pso, const dsn_arg *args, int nargs, const uint32_t grid[3], const uint32_t tg[3],
                int repeats, double *gpu_ms, char *err, size_t errlen);

// A command buffer being encoded: dispatches run in order, each seeing the previous ones' writes.
// With a flush interval set, every that many dispatches the buffer is committed and a new one
// started, so the GPU starts while the rest is encoded; ending the batch waits for all of them.
typedef struct dsn_batch dsn_batch;

void dsn_gpu_set_flush(dsn_gpu *g, int every);  // 0: one command buffer per batch

dsn_batch *dsn_batch_begin(dsn_gpu *g);
int dsn_batch_dispatch(dsn_batch *b, int pso, const dsn_arg *args, int nargs, const uint32_t grid[3], const uint32_t tg[3],
                       char *err, size_t errlen);
// Commits what's encoded so far, so the GPU starts on it, and keeps encoding into a new buffer.
void dsn_batch_commit(dsn_batch *b);
// Commits and waits. gpu_ms, if given, gets the command buffer's GPU time. Frees the batch.
int dsn_batch_end(dsn_batch *b, double *gpu_ms, char *err, size_t errlen);
// Marks this point of the batch: once the GPU has run everything encoded before it, the mark's
// value is signaled. Commits what's encoded so far, and returns the value to wait for. The GPU
// carries on with what follows, so the CPU can read results without draining the queue.
uint64_t dsn_batch_mark(dsn_batch *b);
// Filler: busy work so the GPU keeps its clock while the CPU waits (an idle GPU drops to a slower
// state and stays there for a while). Start keeps one command buffer of the filler kernel pso
// (one simdgroup, iters steps, writing to buffer sink) in the queue, each committing the next as
// it completes; stop ends that after the one in flight. Work committed meanwhile queues behind
// at most one filler.
void dsn_gpu_fill_start(dsn_gpu *g, int pso, int sink, uint32_t iters);
void dsn_gpu_fill_stop(dsn_gpu *g);
// Waits until the GPU has passed mark value v. Returns 0, or -1 after 10 s (a failed command
// buffer never signals; ending the batch then reports why).
int dsn_gpu_wait_mark(dsn_gpu *g, uint64_t v);
// Whether the GPU has passed mark value v, without waiting.
int dsn_gpu_mark_passed(dsn_gpu *g, uint64_t v);

// Profiling: while on, each dispatch runs in its own command buffer, and its GPU time is added
// to a counter for the current label and its pipeline. Turning it on clears the counters.
void dsn_gpu_profile(dsn_gpu *g, int on);
void dsn_gpu_profile_label(dsn_gpu *g, const char *label);
// Entry i: "label pipeline", its total GPU ms and its dispatch count. Returns the entry count.
int dsn_gpu_profile_entries(dsn_gpu *g);
void dsn_gpu_profile_entry(dsn_gpu *g, int i, const char **name, double *ms, uint64_t *calls);

// On the GPU, a position-weighted byte sum of n bytes at off inside a mapped buffer. The CPU
// computes the same with dsn_checksum_cpu, so a match shows the GPU reads the mapped bytes.
int dsn_gpu_checksum(dsn_gpu *g, int buf, uint64_t off, uint64_t n, uint64_t *out, char *err, size_t errlen);
uint64_t dsn_checksum_cpu(const uint8_t *p, uint64_t n);

#endif
