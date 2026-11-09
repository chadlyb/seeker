// Reads safetensors files: an 8-byte little-endian header length, a JSON header naming each
// tensor's dtype, shape and byte range, then the data. The whole file is mapped read-only, so
// tensors are pointers into the map and can be handed to Metal without a copy.

#ifndef DSN_SAFETENSORS_H
#define DSN_SAFETENSORS_H

#include <stddef.h>
#include <stdint.h>

typedef enum { DT_F32, DT_F16, DT_BF16, DT_U8, DT_I8, DT_U16, DT_U32, DT_I32, DT_I64, DT_COUNT } dsn_dtype;

#define DSN_MAX_DIMS 4

typedef struct {
    char *name;
    dsn_dtype dtype;
    int ndim;
    int64_t shape[DSN_MAX_DIMS];
    uint64_t offset;  // from the start of the file
    uint64_t nbytes;
} st_tensor;

typedef struct {
    char *path;
    const uint8_t *map;
    size_t map_len;  // the file size
    st_tensor *tensors;
    int count;
} st_file;

int st_open(st_file *f, const char *path, char *err, size_t errlen);
void st_close(st_file *f);

const st_tensor *st_find(const st_file *f, const char *name);
static inline const void *st_data(const st_file *f, const st_tensor *t) { return f->map + t->offset; }

const char *dsn_dtype_name(dsn_dtype d);
size_t dsn_dtype_size(dsn_dtype d);

#endif
