#include "npy.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int npy_load(const char *path, npy_array *a, char *err, size_t errlen) {
    memset(a, 0, sizeof *a);
    FILE *f = fopen(path, "rb");
    if (!f) {
        snprintf(err, errlen, "%s: cannot open", path);
        return -1;
    }
    unsigned char pre[10];
    if (fread(pre, 1, 8, f) != 8 || memcmp(pre, "\x93NUMPY", 6)) {
        snprintf(err, errlen, "%s: not a .npy file", path);
        fclose(f);
        return -1;
    }
    uint32_t hlen;
    if (pre[6] == 1) {
        unsigned char b[2];
        if (fread(b, 1, 2, f) != 2) goto bad;
        hlen = (uint32_t)(b[0] | b[1] << 8);
    } else {
        unsigned char b[4];
        if (fread(b, 1, 4, f) != 4) goto bad;
        hlen = (uint32_t)(b[0] | b[1] << 8 | b[2] << 16 | (uint32_t)b[3] << 24);
    }
    char *h = calloc(1, hlen + 1);
    if (fread(h, 1, hlen, f) != hlen) {
        free(h);
        goto bad;
    }
    size_t esize;
    if (strstr(h, "'<f4'")) a->dtype = NPY_F32, esize = 4;
    else if (strstr(h, "'<i4'")) a->dtype = NPY_I32, esize = 4;
    else if (strstr(h, "'<i8'")) a->dtype = NPY_I64, esize = 8;
    else {
        snprintf(err, errlen, "%s: unsupported dtype in %s", path, h);
        free(h);
        fclose(f);
        return -1;
    }
    int fortran = strstr(h, "'fortran_order': True") != NULL;
    char *s = strstr(h, "'shape': (");
    a->count = 1;
    if (s) {
        s += 10;
        while (*s && *s != ')' && a->ndim < 8) {
            while (*s == ' ' || *s == ',') s++;
            if (*s == ')') break;
            a->shape[a->ndim] = strtoll(s, &s, 10);
            a->count *= (size_t)a->shape[a->ndim++];
        }
    }
    free(h);
    a->data = malloc(a->count * esize ? a->count * esize : 1);
    if (fread(a->data, esize, a->count, f) != a->count) {
        npy_free(a);
        goto bad;
    }
    fclose(f);
    if (fortran && a->ndim > 1) {
        // column-major on disk (np.save keeps the order of an F-contiguous array): reorder to C order
        unsigned char *c = malloc(a->count * esize);
        int64_t idx[8] = {0};
        for (size_t i = 0; i < a->count; i++) {
            // i walks C order; find the same element's position in F order
            size_t fpos = 0, stride = 1;
            for (int d = 0; d < a->ndim; d++) {
                fpos += (size_t)idx[d] * stride;
                stride *= (size_t)a->shape[d];
            }
            memcpy(c + i * esize, (unsigned char *)a->data + fpos * esize, esize);
            for (int d = a->ndim - 1; d >= 0; d--) {
                if (++idx[d] < a->shape[d]) break;
                idx[d] = 0;
            }
        }
        free(a->data);
        a->data = c;
    }
    return 0;
bad:
    snprintf(err, errlen, "%s: truncated", path);
    fclose(f);
    return -1;
}

void npy_free(npy_array *a) {
    free(a->data);
    memset(a, 0, sizeof *a);
}
