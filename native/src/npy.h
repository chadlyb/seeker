// Reads NumPy .npy files (version 1 or 2, little-endian, C order): the reference dumps.

#ifndef DSN_NPY_H
#define DSN_NPY_H

#include <stddef.h>
#include <stdint.h>

typedef enum { NPY_F32, NPY_I32, NPY_I64 } npy_dtype;

typedef struct {
    npy_dtype dtype;
    int ndim;
    int64_t shape[8];
    size_t count;  // elements
    void *data;
} npy_array;

int npy_load(const char *path, npy_array *a, char *err, size_t errlen);
void npy_free(npy_array *a);

#endif
