// Opens a build, checks it, and prints one JSON line per item for tests/check_loaders.py:
//   - the settings and file counts;
//   - every dense tensor: dtype, shape, SHA-256, and a checksum computed on both CPU and GPU from
//     the same mapped memory;
//   - the parts of three expert records per layer (first, middle, last), read uncached.
//
//     dsn_inspect MODEL_DIR > inspect.jsonl

#include "build.h"
#include "gpu.h"

#include <CommonCrypto/CommonDigest.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void sha256_hex(const void *p, uint64_t n, char out[65]) {
    CC_SHA256_CTX c;
    CC_SHA256_Init(&c);
    const uint8_t *b = p;
    while (n) {
        CC_LONG k = n > (1u << 30) ? (1u << 30) : (CC_LONG)n;
        CC_SHA256_Update(&c, b, k);
        b += k;
        n -= k;
    }
    unsigned char d[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(d, &c);
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; i++) sprintf(out + 2 * i, "%02x", d[i]);
}

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec / 1e9;
}

static int check_file(dsn_gpu *g, const char *label, const st_file *f, int *bad) {
    char err[256];
    int buf = dsn_gpu_map(g, f->map, f->map_len, err, sizeof err);
    if (buf < 0) {
        fprintf(stderr, "%s: %s\n", label, err);
        return -1;
    }
    for (int i = 0; i < f->count; i++) {
        const st_tensor *t = &f->tensors[i];
        char hex[65];
        sha256_hex(st_data(f, t), t->nbytes, hex);
        uint64_t cpu = dsn_checksum_cpu(st_data(f, t), t->nbytes), gpu = 0;
        if (dsn_gpu_checksum(g, buf, t->offset, t->nbytes, &gpu, err, sizeof err)) {
            fprintf(stderr, "%s/%s: %s\n", label, t->name, err);
            return -1;
        }
        if (cpu != gpu) (*bad)++;
        printf("{\"event\": \"tensor\", \"file\": \"%s\", \"name\": \"%s\", \"dtype\": \"%s\", \"shape\": [", label, t->name,
               dsn_dtype_name(t->dtype));
        for (int d = 0; d < t->ndim; d++) printf("%s%lld", d ? ", " : "", (long long)t->shape[d]);
        printf("], \"sha256\": \"%s\", \"gpu_matches_cpu\": %s}\n", hex, cpu == gpu ? "true" : "false");
    }
    return 0;
}

static int check_experts(const char *label, const dsn_expert_file *f, void *rec) {
    static const char *const names[3] = {"w1", "w3", "w2"};
    int picks[3] = {0, f->count / 2, f->count - 1};
    for (int k = 0; k < 3; k++) {
        if (dsn_expert_read(f, picks[k], rec)) {
            fprintf(stderr, "%s: reading expert %d failed\n", label, picks[k]);
            return -1;
        }
        for (int p = 0; p < 3; p++) {
            const dsn_proj *j = &f->proj[p];
            struct {
                const char *suffix;
                uint64_t off, len;
            } parts[3] = {{"q", j->q_off, j->q_len}, {"s", j->s_off, j->s_len}, {"b", j->b_off, j->b_len}};
            for (int q = 0; q < 3; q++) {
                if (!parts[q].len) continue;
                char hex[65];
                sha256_hex((const uint8_t *)rec + parts[q].off, parts[q].len, hex);
                printf("{\"event\": \"expert\", \"file\": \"%s\", \"expert\": %d, \"part\": \"%s.%s\", \"offset\": %llu, "
                       "\"nbytes\": %llu, \"sha256\": \"%s\"}\n",
                       label, picks[k], names[p], parts[q].suffix, (unsigned long long)parts[q].off,
                       (unsigned long long)parts[q].len, hex);
            }
        }
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: dsn_inspect MODEL_DIR\n");
        return 2;
    }
    char err[512];
    double t0 = now_s();
    dsn_build b;
    if (dsn_build_open(&b, argv[1], err, sizeof err)) {
        fprintf(stderr, "open: %s\n", err);
        return 1;
    }
    const dsn_args *a = &b.args;
    printf("{\"event\": \"build\", \"dir\": \"%s\", \"open_s\": %.3f, \"n_layers\": %d, \"n_mtp_layers\": %d, \"dim\": %d, "
           "\"vocab_size\": %d, \"n_routed_experts\": %d, \"mtp_routed_experts\": %d, \"expert_stride\": %llu, "
           "\"mtp_expert_stride\": %llu, \"engram_rows\": [%llu, %llu]}\n",
           b.dir, now_s() - t0, a->n_layers, a->n_mtp_layers, a->dim, a->vocab_size, a->n_routed_experts,
           a->mtp_routed_experts, (unsigned long long)b.experts[0].stride, (unsigned long long)b.mtp_experts[0].stride,
           (unsigned long long)b.engram[0].rows, (unsigned long long)b.engram[1].rows);

    dsn_gpu *g = dsn_gpu_open(err, sizeof err);
    if (!g) {
        fprintf(stderr, "gpu: %s\n", err);
        return 1;
    }
    int bad = 0, rc = 0;
    double t1 = now_s();
    char label[16];
    uint64_t dense_bytes = 0;
    for (int i = 0; i < a->n_layers && !rc; i++) {
        snprintf(label, sizeof label, "L%02d", i);
        rc = check_file(g, label, &b.dense[i], &bad);
        dense_bytes += b.dense[i].map_len;
    }
    for (int i = 0; i < a->n_mtp_layers && !rc; i++) {
        snprintf(label, sizeof label, "M%d", i);
        rc = check_file(g, label, &b.mtp[i], &bad);
        dense_bytes += b.mtp[i].map_len;
    }
    if (!rc) rc = check_file(g, "globals", &b.globals, &bad);
    dense_bytes += b.globals.map_len;
    double t2 = now_s();

    uint64_t stride = b.experts[0].stride > b.mtp_experts[0].stride ? b.experts[0].stride : b.mtp_experts[0].stride;
    void *rec = NULL;
    if (!rc && posix_memalign(&rec, 16384, stride)) rc = -1;
    for (int i = 0; i < a->n_layers && !rc; i++) {
        snprintf(label, sizeof label, "L%02d", i);
        rc = check_experts(label, &b.experts[i], rec);
    }
    for (int i = 0; i < a->n_mtp_layers && !rc; i++) {
        snprintf(label, sizeof label, "M%d", i);
        rc = check_experts(label, &b.mtp_experts[i], rec);
    }
    free(rec);
    printf("{\"event\": \"done\", \"gpu\": \"%s\", \"dense_GiB\": %.2f, \"dense_s\": %.1f, \"experts_s\": %.1f, "
           "\"gpu_checksum_mismatches\": %d, \"ok\": %s}\n",
           dsn_gpu_name(g), dense_bytes / 1073741824.0, t2 - t1, now_s() - t2, bad, !rc && !bad ? "true" : "false");
    dsn_gpu_close(g);
    dsn_build_close(&b);
    return rc || bad ? 1 : 0;
}
