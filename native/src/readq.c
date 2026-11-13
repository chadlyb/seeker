#include "readq.h"

#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

// One read per id, in two parts: bytes [0, split) from the first drive and [split, len) from the
// mirror. Each drive's workers take chunks only from their own part. A queued read sits in its
// level's list until both parts' last chunks are taken; busy stays set until then and its chunks
// in flight have finished.
typedef struct {
    int fd[2];
    uint64_t off, pos[2], lim[2];  // each part's next byte and end, from the record's start
    char *dst;
    int inflight, level, linked;
    int prev, next;
} rd;

typedef struct {
    struct dsn_readq *q;
    int drive;
} worker_arg;

struct dsn_readq {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int n_ids, n_workers, fifo, quit;
    uint64_t chunk;
    rd *r;
    _Atomic int *busy;
    _Atomic int failed;
    int head[2], tail[2];
    pthread_t *th;
    worker_arg args[2];
    // counters (dsn_readq_counters): bytes read per drive, and the time with at least one chunk in flight
    uint64_t bytes[2];
    int flying;
    double fly_t0, fly_s;
};

static double mono_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static void unlink_rd(dsn_readq *q, int id) {
    rd *r = &q->r[id];
    if (r->prev >= 0) q->r[r->prev].next = r->next;
    else q->head[r->level] = r->next;
    if (r->next >= 0) q->r[r->next].prev = r->prev;
    else q->tail[r->level] = r->prev;
    r->linked = 0;
}

static void append_rd(dsn_readq *q, int id, int level) {
    rd *r = &q->r[id];
    r->level = level, r->prev = q->tail[level], r->next = -1;
    if (q->tail[level] >= 0) q->r[q->tail[level]].next = id;
    else q->head[level] = id;
    q->tail[level] = id;
    r->linked = 1;
}

// the first queued read, demand before guesses, with chunks left on drive d
static int pick(dsn_readq *q, int d) {
    for (int lv = 0; lv < 2; lv++)
        for (int id = q->head[lv]; id >= 0; id = q->r[id].next)
            if (q->r[id].pos[d] < q->r[id].lim[d]) return id;
    return -1;
}

static void *worker(void *arg) {
    dsn_readq *q = ((worker_arg *)arg)->q;
    const int d = ((worker_arg *)arg)->drive;
    pthread_mutex_lock(&q->mu);
    for (;;) {
        const int id = pick(q, d);
        if (id < 0) {
            if (q->quit) break;
            pthread_cond_wait(&q->cv, &q->mu);
            continue;
        }
        rd *r = &q->r[id];
        const uint64_t o = r->pos[d], n = r->lim[d] - o < q->chunk ? r->lim[d] - o : q->chunk;
        r->pos[d] += n;
        r->inflight++;
        if (r->pos[0] == r->lim[0] && r->pos[1] == r->lim[1]) unlink_rd(q, id);
        const int fd = r->fd[d];
        char *dst = r->dst + o;
        const uint64_t at = r->off + o;
        if (q->flying++ == 0) q->fly_t0 = mono_s();
        pthread_mutex_unlock(&q->mu);
        uint64_t done = 0;
        while (done < n) {
            const ssize_t k = pread(fd, dst + done, (size_t)(n - done), (off_t)(at + done));
            if (k < 0 && errno == EINTR) continue;
            if (k <= 0) {
                atomic_store(&q->failed, 1);
                break;
            }
            done += (uint64_t)k;
        }
        pthread_mutex_lock(&q->mu);
        q->bytes[d] += done;
        if (--q->flying == 0) q->fly_s += mono_s() - q->fly_t0;
        if (--r->inflight == 0 && !r->linked) atomic_store(&q->busy[id], 0);
    }
    pthread_mutex_unlock(&q->mu);
    return NULL;
}

dsn_readq *dsn_readq_open(int n_ids, int workers, int mirror_workers, uint64_t chunk, int fifo) {
    dsn_readq *q = calloc(1, sizeof *q);
    if (!q) return NULL;
    pthread_mutex_init(&q->mu, NULL);
    pthread_cond_init(&q->cv, NULL);
    const int total = workers + (mirror_workers > 0 ? mirror_workers : 0);
    q->n_ids = n_ids, q->chunk = chunk, q->fifo = fifo;
    q->head[0] = q->head[1] = q->tail[0] = q->tail[1] = -1;
    q->args[0] = (worker_arg){q, 0}, q->args[1] = (worker_arg){q, 1};
    q->r = calloc((size_t)n_ids, sizeof *q->r);
    q->busy = calloc((size_t)n_ids, sizeof *q->busy);
    q->th = calloc((size_t)total, sizeof *q->th);
    if (!q->r || !q->busy || !q->th) {
        free(q->r), free((void *)q->busy), free(q->th), free(q);
        return NULL;
    }
    for (int i = 0; i < total; i++)
        if (pthread_create(&q->th[i], NULL, worker, &q->args[i < workers ? 0 : 1])) {
            q->n_workers = i;
            dsn_readq_close(q);
            return NULL;
        }
    q->n_workers = total;
    return q;
}

void dsn_readq_close(dsn_readq *q) {
    if (!q) return;
    pthread_mutex_lock(&q->mu);
    q->quit = 1;
    for (int lv = 0; lv < 2; lv++)
        while (q->head[lv] >= 0) {
            const int id = q->head[lv];
            unlink_rd(q, id);
            if (!q->r[id].inflight) atomic_store(&q->busy[id], 0);
        }
    pthread_cond_broadcast(&q->cv);
    pthread_mutex_unlock(&q->mu);
    for (int i = 0; i < q->n_workers; i++) pthread_join(q->th[i], NULL);
    free(q->r), free((void *)q->busy), free(q->th);
    free(q);
}

void dsn_readq_start(dsn_readq *q, int id, int fd, int mirror_fd, uint64_t off, uint64_t len, uint64_t split,
                     void *dst, int level) {
    if (mirror_fd < 0 || split > len) split = len;
    pthread_mutex_lock(&q->mu);
    rd *r = &q->r[id];
    r->fd[0] = fd, r->fd[1] = mirror_fd, r->off = off, r->dst = dst, r->inflight = 0;
    r->pos[0] = 0, r->lim[0] = split, r->pos[1] = split, r->lim[1] = len;
    atomic_store(&q->busy[id], 1);
    append_rd(q, id, q->fifo ? READQ_DEMAND : level);
    pthread_cond_broadcast(&q->cv);
    pthread_mutex_unlock(&q->mu);
}

int dsn_readq_busy(dsn_readq *q, int id) { return atomic_load_explicit(&q->busy[id], memory_order_acquire); }

void dsn_readq_promote(dsn_readq *q, int id) {
    if (q->fifo || !dsn_readq_busy(q, id)) return;
    pthread_mutex_lock(&q->mu);
    rd *r = &q->r[id];
    if (r->linked && r->level == READQ_GUESS) {
        unlink_rd(q, id);
        append_rd(q, id, READQ_DEMAND);
    }
    pthread_mutex_unlock(&q->mu);
}

int dsn_readq_cancel(dsn_readq *q, int id) {
    if (q->fifo || !dsn_readq_busy(q, id)) return 0;
    pthread_mutex_lock(&q->mu);
    rd *r = &q->r[id];
    int dropped = 0;
    if (r->linked) {
        unlink_rd(q, id);
        r->pos[0] = r->lim[0], r->pos[1] = r->lim[1];
        dropped = 1;
        if (!r->inflight) atomic_store(&q->busy[id], 0);
    }
    pthread_mutex_unlock(&q->mu);
    return dropped;
}

int dsn_readq_failed(dsn_readq *q) { return atomic_load(&q->failed); }

void dsn_readq_counters(dsn_readq *q, uint64_t *bytes, uint64_t *mirror_bytes, double *busy_s) {
    pthread_mutex_lock(&q->mu);
    *bytes = q->bytes[0] + q->bytes[1];
    if (mirror_bytes) *mirror_bytes = q->bytes[1];
    *busy_s = q->fly_s + (q->flying ? mono_s() - q->fly_t0 : 0);
    pthread_mutex_unlock(&q->mu);
}
