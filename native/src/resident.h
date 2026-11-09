// The resident set: dense tensors copied into GPU buffers, each at an aligned offset.
//
// The build's safetensors files don't align their tensors (MLX's writer packs them back to back
// after a header of any length), so most tensors start at odd or 2-mod-4 addresses. Kernels read
// uint32 and bf16, so they need aligned data: a mapped file can't be bound directly.

#ifndef DSN_RESIDENT_H
#define DSN_RESIDENT_H

#include "gpu.h"
#include "safetensors.h"

#define DSN_RESIDENT_ALIGN 256

typedef struct {
    int buf;          // one GPU buffer per file
    uint64_t *off;    // each tensor's offset in buf, in the file's tensor order
    int count;
    uint64_t bytes;   // the buffer's size
} dsn_resident;

int dsn_resident_load(dsn_gpu *g, const st_file *f, dsn_resident *r, char *err, size_t errlen);
void dsn_resident_free(dsn_resident *r);

// The buffer offset of a named tensor, or -1 if the file has none by that name.
int64_t dsn_resident_offset(const dsn_resident *r, const st_file *f, const char *name);

#endif
