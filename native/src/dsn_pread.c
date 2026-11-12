// dsn_pread: how the drives serve expert reads, for planning the read queue (TODO "Next", items
// 3, 4 and 7). It reads whole expert records from the build's expert files, with F_NOCACHE, at
// random layers and experts, as the engine does. Nothing else should use the drives or the GPU
// meanwhile (unload dsserve first).
//
//     dsn_pread MODEL_DIR [MODEL_DIR2] [--rounds 12] [--experts 384]
//
// MODEL_DIR2 is a copy of the same expert files on a second drive. With one directory, parts 1
// and 2 run; with two, parts 3 and 4 run instead.
//
// Every read goes through one mechanism: per drive, a pool of worker threads taking chunks from
// that drive's queue. Reading a record whole, one thread per record, is the engine's start_read
// (each record its own block on a concurrent queue).
//
// Part 1, "rate": R records at once, read whole or in chunks of C bytes by W workers. Prints the
// aggregate GB/s and when a record lands, mean and slowest.
// Part 2, "priority": G guess records are queued, then 1 ms later D demand records, the case
// where provisional routing's picks compete with a layer's own reads. Modes: whole (a thread per
// record, as now), fifo (chunks in queue order), demand (demand chunks before guess chunks).
// Prints when the demand records land, after they were queued, and when the guesses land.
// Part 3, "stripe": as part 1, but each record's last fraction S of bytes comes from the second
// drive, with 8 workers per drive and 1 MiB chunks. S = 0 is the first drive alone.
// Part 4, "lanes": as part 2 (1 MiB chunks, 8 workers per drive), comparing demand-first on the
// first drive alone, guesses on the second drive and demand on the first ("lane"), and both
// groups striped at S with demand first ("stripe").

#define _DARWIN_C_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define MAX_FILES 64
#define MAX_RECS 64
#define MAX_JOBS 8192
#define MAX_DRIVES 2

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec / 1e9;
}

static void die(const char *what) {
    fprintf(stderr, "dsn_pread: %s\n", what);
    exit(1);
}

typedef struct {
    int rec, fd;
    uint64_t off, len;
    char *dst;
} job;

// one run's queues: per drive, two priority levels, the drive's workers taking level 0 first
typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv, done_cv;
    job q[MAX_DRIVES][2][MAX_JOBS];
    int head[MAX_DRIVES][2], tail[MAX_DRIVES][2];
    int quit, failed;
    int left[MAX_RECS];  // chunks of each record not yet read
    double landed[MAX_RECS];
    int recs_left;
} pool;

typedef struct {
    pool *p;
    int drive;
} worker_arg;

static int nfiles, ndrives = 1, rec_fd[MAX_DRIVES][MAX_FILES];
static uint64_t stride;
static int n_experts = 384;

static void *worker(void *arg) {
    pool *p = ((worker_arg *)arg)->p;
    const int dv = ((worker_arg *)arg)->drive;
    for (;;) {
        pthread_mutex_lock(&p->mu);
        int lv = -1;
        while (!p->quit &&
               (lv = p->head[dv][0] < p->tail[dv][0] ? 0 : p->head[dv][1] < p->tail[dv][1] ? 1 : -1) < 0)
            pthread_cond_wait(&p->cv, &p->mu);
        if (lv < 0) {
            pthread_mutex_unlock(&p->mu);
            return NULL;
        }
        job j = p->q[dv][lv][p->head[dv][lv]++];
        pthread_mutex_unlock(&p->mu);
        uint64_t done = 0;
        int bad = 0;
        while (done < j.len) {
            ssize_t n = pread(j.fd, j.dst + done, (size_t)(j.len - done), (off_t)(j.off + done));
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) {
                bad = 1;
                break;
            }
            done += (uint64_t)n;
        }
        const double t = now_s();
        pthread_mutex_lock(&p->mu);
        p->failed |= bad;
        if (--p->left[j.rec] == 0) {
            p->landed[j.rec] = t;
            if (--p->recs_left == 0) pthread_cond_broadcast(&p->done_cv);
        }
        pthread_mutex_unlock(&p->mu);
    }
}

// queues bytes [from, to) of a record on drive dv, in chunks of chunk bytes at level lv; the
// caller holds the lock
static void push_span(pool *p, int rec, int f, uint64_t base, char *dst, uint64_t from, uint64_t to,
                      uint64_t chunk, int lv, int dv) {
    for (uint64_t o = from; o < to; o += chunk) {
        if (p->tail[dv][lv] >= MAX_JOBS) die("too many chunks");
        p->q[dv][lv][p->tail[dv][lv]++] = (job){rec, rec_fd[dv][f], base + o, o + chunk < to ? chunk : to - o, dst + o};
        p->left[rec]++;
    }
}

// queues record rec (a random expert of a random layer) in chunks of chunk bytes at level lv; the
// last fraction share of its bytes (rounded to 16 KiB) comes from the second drive
static void push_record(pool *p, int rec, char *dst, uint64_t chunk, int lv, double share) {
    const int f = rand() % nfiles, e = rand() % n_experts;
    const uint64_t base = (uint64_t)e * stride;
    uint64_t split = share <= 0 ? stride : share >= 1 ? 0 : (uint64_t)((1 - share) * (double)stride) & ~(uint64_t)16383;
    pthread_mutex_lock(&p->mu);
    push_span(p, rec, f, base, dst, 0, split, chunk, lv, 0);
    push_span(p, rec, f, base, dst, split, stride, chunk, lv, 1);
    pthread_cond_broadcast(&p->cv);
    pthread_mutex_unlock(&p->mu);
}

typedef struct {
    double t_guess, t_demand;  // when each group was queued
    double guess_s, demand_s;  // until the group's last record landed, from its queueing
    double mean_s;             // mean landing time over all records, from their queueing
} result;

typedef struct {
    uint64_t chunk;
    int w0, w1;            // workers on each drive
    int glv;               // the guesses' level: 0 is the demand records' level
    double gshare, dshare; // each group's fraction from the second drive
} setup;

// one run: g guess records, then after delay d demand records at level 0
static result run(char *buf, int g, int d, double delay, setup s) {
    static pool p;
    memset(&p, 0, sizeof p);
    pthread_mutex_init(&p.mu, NULL);
    pthread_cond_init(&p.cv, NULL);
    pthread_cond_init(&p.done_cv, NULL);
    p.recs_left = g + d;
    pthread_t th[512];
    worker_arg args[MAX_DRIVES] = {{&p, 0}, {&p, 1}};
    const int w = s.w0 + s.w1;
    for (int i = 0; i < w; i++) pthread_create(&th[i], NULL, worker, &args[i < s.w0 ? 0 : 1]);
    result r = {0};
    r.t_guess = now_s();
    for (int i = 0; i < g; i++) push_record(&p, i, buf + stride * (uint64_t)i, s.chunk, s.glv, s.gshare);
    if (d) {
        while (now_s() < r.t_guess + delay) {
        }
        r.t_demand = now_s();
        for (int i = g; i < g + d; i++) push_record(&p, i, buf + stride * (uint64_t)i, s.chunk, 0, s.dshare);
    }
    pthread_mutex_lock(&p.mu);
    while (p.recs_left) pthread_cond_wait(&p.done_cv, &p.mu);
    p.quit = 1;
    pthread_cond_broadcast(&p.cv);
    pthread_mutex_unlock(&p.mu);
    for (int i = 0; i < w; i++) pthread_join(th[i], NULL);
    if (p.failed) die("a read failed");
    double sum = 0;
    for (int i = 0; i < g + d; i++) {
        const double from = i < g ? r.t_guess : r.t_demand, s2 = p.landed[i] - from;
        sum += s2;
        if (i < g && s2 > r.guess_s) r.guess_s = s2;
        if (i >= g && s2 > r.demand_s) r.demand_s = s2;
    }
    r.mean_s = sum / (g + d);
    return r;
}

// opens dir's expert files as drive dv
static void open_drive(const char *dir, int dv) {
    int n;
    for (n = 0; n < MAX_FILES; n++) {
        char path[1024];
        snprintf(path, sizeof path, "%s/experts/L%02d.bin", dir, n);
        const int fd = open(path, O_RDONLY);
        if (fd < 0) break;
        struct stat sb;
        if (fstat(fd, &sb) || sb.st_size % n_experts) die("an expert file isn't a whole number of records");
        if (!stride) stride = (uint64_t)sb.st_size / (uint64_t)n_experts;
        if ((uint64_t)sb.st_size != stride * (uint64_t)n_experts) die("expert files differ in size");
        fcntl(fd, F_NOCACHE, 1);
        rec_fd[dv][n] = fd;
    }
    if (!n) die("no expert files");
    if (dv && n != nfiles) die("the two directories hold different numbers of expert files");
    nfiles = n;
}

static void part_rate(char *buf, int rounds) {
    const uint64_t chunks[] = {0, 8 << 20, 4 << 20, 2 << 20, 1 << 20, 512 << 10};  // 0: whole
    const int depths[] = {1, 2, 4, 8, 16};
    const int pools[] = {4, 8, 16, 32};
    for (size_t ci = 0; ci < sizeof chunks / sizeof *chunks; ci++)
        for (size_t di = 0; di < sizeof depths / sizeof *depths; di++)
            for (size_t wi = 0; wi < (chunks[ci] ? sizeof pools / sizeof *pools : 1); wi++) {
                const int R = depths[di];
                const uint64_t c = chunks[ci] ? chunks[ci] : stride;
                const int w = chunks[ci] ? pools[wi] : R;
                double el = 0, mean = 0, worst = 0;
                for (int k = 0; k < rounds; k++) {
                    result r = run(buf, R, 0, 0, (setup){c, w, 0, 1, 0, 0});
                    el += r.guess_s, mean += r.mean_s;
                    if (r.guess_s > worst) worst = r.guess_s;
                }
                printf("{\"event\": \"rate\", \"records\": %d, \"chunk_kib\": %llu, \"workers\": %d, \"gb_s\": %.2f, "
                       "\"land_mean_ms\": %.2f, \"all_landed_ms\": %.2f, \"all_landed_max_ms\": %.2f}\n",
                       R, chunks[ci] ? (unsigned long long)(c >> 10) : 0ULL, w, (double)stride * R * rounds / el / 1e9,
                       mean / rounds * 1e3, el / rounds * 1e3, worst * 1e3);
                fflush(stdout);
            }
}

// guesses queued 1 ms before the demand records
static void part_priority(char *buf, int rounds) {
    const int gs[] = {2, 6}, ds[] = {1, 2, 4};
    for (size_t gi = 0; gi < 2; gi++)
        for (size_t di = 0; di < 3; di++)
            for (int mode = 0; mode < 5; mode++) {
                const int G = gs[gi], D = ds[di];
                // whole; fifo and demand-first at 1 MiB chunks and at 2 MiB chunks, 8 workers
                const char *name[] = {"whole", "fifo", "demand", "fifo", "demand"};
                const uint64_t c = mode == 0 ? stride : mode <= 2 ? 1 << 20 : 2 << 20;
                const int w = mode == 0 ? G + D : 8, glv = mode == 2 || mode == 4 ? 1 : 0;
                double dm = 0, gm = 0, dworst = 0;
                for (int k = 0; k < rounds; k++) {
                    result r = run(buf, G, D, 1e-3, (setup){c, w, 0, glv, 0, 0});
                    dm += r.demand_s, gm += r.guess_s;
                    if (r.demand_s > dworst) dworst = r.demand_s;
                }
                printf("{\"event\": \"priority\", \"guesses\": %d, \"demand\": %d, \"mode\": \"%s\", \"chunk_kib\": %llu, "
                       "\"workers\": %d, \"demand_landed_ms\": %.2f, \"demand_landed_max_ms\": %.2f, \"guesses_landed_ms\": %.2f}\n",
                       G, D, name[mode], mode ? (unsigned long long)(c >> 10) : 0ULL, w, dm / rounds * 1e3, dworst * 1e3,
                       gm / rounds * 1e3);
                fflush(stdout);
            }
}

static const double shares[] = {0, 0.2, 0.25, 0.3, 0.35, 0.4};

static void part_stripe(char *buf, int rounds) {
    const int depths[] = {1, 2, 4, 8, 16};
    for (size_t si = 0; si < sizeof shares / sizeof *shares; si++)
        for (size_t di = 0; di < sizeof depths / sizeof *depths; di++) {
            const int R = depths[di];
            double el = 0, mean = 0, worst = 0;
            for (int k = 0; k < rounds; k++) {
                result r = run(buf, R, 0, 0, (setup){1 << 20, 8, shares[si] > 0 ? 8 : 0, 1, shares[si], 0});
                el += r.guess_s, mean += r.mean_s;
                if (r.guess_s > worst) worst = r.guess_s;
            }
            printf("{\"event\": \"stripe\", \"share\": %.2f, \"records\": %d, \"gb_s\": %.2f, \"land_mean_ms\": %.2f, "
                   "\"all_landed_ms\": %.2f, \"all_landed_max_ms\": %.2f}\n",
                   shares[si], R, (double)stride * R * rounds / el / 1e9, mean / rounds * 1e3, el / rounds * 1e3,
                   worst * 1e3);
            fflush(stdout);
        }
}

static void part_lanes(char *buf, int rounds) {
    const int gs[] = {2, 6}, ds[] = {1, 2, 4};
    for (size_t gi = 0; gi < 2; gi++)
        for (size_t di = 0; di < 3; di++)
            for (int mode = 0; mode < 4; mode++) {
                const int G = gs[gi], D = ds[di];
                // demand-first on the first drive; the guess lane; demand-first striped at 0.25, 0.3
                const char *name[] = {"one-drive", "lane", "stripe", "stripe"};
                const double sh[] = {0, 1, 0.25, 0.3};
                const setup s = {1 << 20, 8, mode ? 8 : 0, 1, sh[mode], mode == 1 ? 0 : sh[mode]};
                double dm = 0, gm = 0, dworst = 0;
                for (int k = 0; k < rounds; k++) {
                    result r = run(buf, G, D, 1e-3, s);
                    dm += r.demand_s, gm += r.guess_s;
                    if (r.demand_s > dworst) dworst = r.demand_s;
                }
                printf("{\"event\": \"lanes\", \"guesses\": %d, \"demand\": %d, \"mode\": \"%s\", \"share\": %.2f, "
                       "\"demand_landed_ms\": %.2f, \"demand_landed_max_ms\": %.2f, \"guesses_landed_ms\": %.2f}\n",
                       G, D, name[mode], sh[mode], dm / rounds * 1e3, dworst * 1e3, gm / rounds * 1e3);
                fflush(stdout);
            }
}

int main(int argc, char **argv) {
    if (argc < 2) die("usage: dsn_pread MODEL_DIR [MODEL_DIR2] [--rounds 12] [--experts 384]");
    int rounds = 12, i = 2;
    const char *dir2 = NULL;
    if (argc > 2 && strncmp(argv[2], "--", 2)) dir2 = argv[i++];
    for (; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--rounds")) rounds = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--experts")) n_experts = atoi(argv[i + 1]);
        else die("unknown option");
    }
    if (i < argc) die("an option lacks its value");
    open_drive(argv[1], 0);
    if (dir2) open_drive(dir2, 1), ndrives = 2;
    char *buf;
    if (posix_memalign((void **)&buf, 16384, stride * MAX_RECS)) die("out of memory");
    memset(buf, 0, stride * MAX_RECS);
    srand(1);
    printf("{\"event\": \"setup\", \"files\": %d, \"drives\": %d, \"record_bytes\": %llu, \"rounds\": %d}\n", nfiles,
           ndrives, (unsigned long long)stride, rounds);
    fflush(stdout);
    run(buf, 4, 0, 0, (setup){stride, 4, 0, 1, 0, 0});  // warm the threads and the drives
    if (ndrives == 2) run(buf, 4, 0, 0, (setup){stride, 0, 4, 1, 1, 0});
    if (ndrives == 1) {
        part_rate(buf, rounds);
        part_priority(buf, rounds);
    } else {
        part_stripe(buf, rounds);
        part_lanes(buf, rounds);
    }
    return 0;
}
