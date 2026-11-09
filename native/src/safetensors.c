#include "safetensors.h"

#include "json.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define MAX_HEADER (100u << 20)

static const struct {
    const char *name;
    size_t size;
} dtypes[DT_COUNT] = {
    [DT_F32] = {"F32", 4}, [DT_F16] = {"F16", 2}, [DT_BF16] = {"BF16", 2}, [DT_U8] = {"U8", 1},
    [DT_I8] = {"I8", 1},   [DT_U16] = {"U16", 2}, [DT_U32] = {"U32", 4},   [DT_I32] = {"I32", 4},
    [DT_I64] = {"I64", 8},
};

const char *dsn_dtype_name(dsn_dtype d) { return d < DT_COUNT ? dtypes[d].name : "?"; }
size_t dsn_dtype_size(dsn_dtype d) { return d < DT_COUNT ? dtypes[d].size : 0; }

static int cmp_offset(const void *a, const void *b) {
    const st_tensor *x = a, *y = b;
    return x->offset < y->offset ? -1 : x->offset > y->offset;
}

int st_open(st_file *f, const char *path, char *err, size_t errlen) {
    memset(f, 0, sizeof *f);
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        snprintf(err, errlen, "%s: cannot open", path);
        return -1;
    }
    struct stat sb;
    if (fstat(fd, &sb) || sb.st_size < 8) {
        snprintf(err, errlen, "%s: too small", path);
        close(fd);
        return -1;
    }
    void *map = mmap(NULL, (size_t)sb.st_size, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (map == MAP_FAILED) {
        snprintf(err, errlen, "%s: mmap failed", path);
        return -1;
    }
    f->path = strdup(path);
    f->map = map;
    f->map_len = (size_t)sb.st_size;

    uint64_t hlen;
    memcpy(&hlen, f->map, 8);  // little-endian, as is the host
    if (hlen > MAX_HEADER || 8 + hlen > f->map_len) {
        snprintf(err, errlen, "%s: bad header length %llu", path, (unsigned long long)hlen);
        st_close(f);
        return -1;
    }
    json_value h;
    char jerr[128];
    if (json_parse((const char *)f->map + 8, (size_t)hlen, &h, jerr, sizeof jerr) || h.type != JSON_OBJECT) {
        snprintf(err, errlen, "%s: header: %s", path, jerr);
        st_close(f);
        return -1;
    }
    const uint64_t data = 8 + hlen;
    f->tensors = calloc(h.len ? h.len : 1, sizeof *f->tensors);
    int rc = 0;
    for (size_t i = 0; i < h.len && !rc; i++) {
        if (!strcmp(h.keys[i], "__metadata__")) continue;
        const json_value *v = &h.items[i];
        const char *dt = json_get_string(v, "dtype");
        int64_t shape[DSN_MAX_DIMS], range[2];
        int nd = json_get_int_array(v, "shape", shape, DSN_MAX_DIMS);
        st_tensor *t = &f->tensors[f->count];
        t->dtype = DT_COUNT;
        for (int d = 0; dt && d < DT_COUNT; d++)
            if (!strcmp(dt, dtypes[d].name)) t->dtype = (dsn_dtype)d;
        if (t->dtype == DT_COUNT || nd < 0 || json_get_int_array(v, "data_offsets", range, 2) != 2) {
            snprintf(err, errlen, "%s: tensor %s: bad dtype, shape or offsets", path, h.keys[i]);
            rc = -1;
            break;
        }
        uint64_t n = dsn_dtype_size(t->dtype);
        for (int d = 0; d < nd; d++) {
            if (shape[d] < 0) rc = -1;
            t->shape[d] = shape[d];
            n *= (uint64_t)shape[d];
        }
        t->ndim = nd;
        t->offset = data + (uint64_t)range[0];
        t->nbytes = (uint64_t)(range[1] - range[0]);
        if (rc || range[0] < 0 || range[1] < range[0] || t->nbytes != n || t->offset + t->nbytes > f->map_len) {
            snprintf(err, errlen, "%s: tensor %s: byte range doesn't match its shape or the file", path, h.keys[i]);
            rc = -1;
            break;
        }
        t->name = strdup(h.keys[i]);
        f->count++;
    }
    json_free(&h);
    if (rc) {
        st_close(f);
        return -1;
    }
    // tensors must not overlap
    st_tensor *sorted = malloc((size_t)(f->count ? f->count : 1) * sizeof *sorted);
    memcpy(sorted, f->tensors, (size_t)f->count * sizeof *sorted);
    qsort(sorted, (size_t)f->count, sizeof *sorted, cmp_offset);
    for (int i = 1; i < f->count; i++)
        if (sorted[i].offset < sorted[i - 1].offset + sorted[i - 1].nbytes) {
            snprintf(err, errlen, "%s: tensors %s and %s overlap", path, sorted[i - 1].name, sorted[i].name);
            rc = -1;
        }
    free(sorted);
    if (rc) st_close(f);
    return rc;
}

void st_close(st_file *f) {
    for (int i = 0; i < f->count; i++) free(f->tensors[i].name);
    free(f->tensors);
    if (f->map) munmap((void *)f->map, f->map_len);
    free(f->path);
    memset(f, 0, sizeof *f);
}

const st_tensor *st_find(const st_file *f, const char *name) {
    for (int i = 0; i < f->count; i++)
        if (!strcmp(f->tensors[i].name, name)) return &f->tensors[i];
    return NULL;
}
