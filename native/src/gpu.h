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

// Wraps len bytes at ptr, which must be page-aligned (an mmap), in a Metal buffer without copying.
// Returns a handle, or -1. Mapping the same pointer again returns the same handle.
int dsn_gpu_map(dsn_gpu *g, const void *ptr, size_t len, char *err, size_t errlen);

// On the GPU, a position-weighted byte sum of n bytes at off inside a mapped buffer. The CPU
// computes the same with dsn_checksum_cpu, so a match shows the GPU reads the mapped bytes.
int dsn_gpu_checksum(dsn_gpu *g, int buf, uint64_t off, uint64_t n, uint64_t *out, char *err, size_t errlen);
uint64_t dsn_checksum_cpu(const uint8_t *p, uint64_t n);

#endif
