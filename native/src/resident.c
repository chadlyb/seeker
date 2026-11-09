#include "resident.h"

#include <stdlib.h>
#include <string.h>

static uint64_t align_up(uint64_t x) { return (x + DSN_RESIDENT_ALIGN - 1) / DSN_RESIDENT_ALIGN * DSN_RESIDENT_ALIGN; }

int dsn_resident_load(dsn_gpu *g, const st_file *f, dsn_resident *r, char *err, size_t errlen) {
    memset(r, 0, sizeof *r);
    r->buf = -1;
    r->off = calloc(f->count ? (size_t)f->count : 1, sizeof *r->off);
    if (!r->off) return -1;
    uint64_t at = 0;
    for (int i = 0; i < f->count; i++) {
        r->off[i] = at;
        at = align_up(at + f->tensors[i].nbytes);
    }
    r->bytes = at;
    r->count = f->count;
    r->buf = dsn_gpu_alloc(g, at, err, errlen);
    if (r->buf < 0) {
        dsn_resident_free(r);
        return -1;
    }
    uint8_t *dst = dsn_gpu_contents(g, r->buf);
    for (int i = 0; i < f->count; i++) memcpy(dst + r->off[i], st_data(f, &f->tensors[i]), f->tensors[i].nbytes);
    return 0;
}

void dsn_resident_free(dsn_resident *r) {
    free(r->off);
    r->off = NULL;
    r->count = 0;
}

int64_t dsn_resident_offset(const dsn_resident *r, const st_file *f, const char *name) {
    for (int i = 0; i < f->count && i < r->count; i++)
        if (!strcmp(f->tensors[i].name, name)) return (int64_t)r->off[i];
    return -1;
}
