#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "gpu.h"

#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#define CHECKSUM_CHUNK 4096

// Each thread sums one chunk; the weights make the sum depend on where each byte sits.
static NSString *const kChecksumSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void checksum(device const uchar *buf [[buffer(0)]], device uint *partial [[buffer(1)]],\n"
     "                     constant ulong &off [[buffer(2)]], constant ulong &n [[buffer(3)]],\n"
     "                     uint i [[thread_position_in_grid]]) {\n"
     "    ulong start = (ulong)i * 4096;\n"
     "    if (start >= n) return;\n"
     "    ulong end = min(start + 4096, n);\n"
     "    uint s = 0;\n"
     "    for (ulong k = start; k < end; k++) s += (uint)buf[off + k] * (uint)(k % 251 + 1);\n"
     "    partial[i] = s;\n"
     "}\n";

struct dsn_gpu {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> checksum;
    NSMutableArray<id<MTLBuffer>> *buffers;
    NSMutableArray<NSNumber *> *bases;  // the mapped pointer for each buffer, or 0 for allocated ones
    NSMutableArray<id<MTLLibrary>> *libraries;
    NSMutableArray<id<MTLComputePipelineState>> *pipelines;
    NSMutableArray<NSString *> *pipeline_names;
    char name[128];
    int flush_every;
    double busy_s;  // GPU time of every batch's command buffers so far
    id<MTLSharedEvent> marks;
    uint64_t last_mark;
    // filler: busy work between batches (dsn_gpu_fill_start)
    _Atomic int filling, fill_running;
    int fill_pso, fill_sink;
    uint32_t fill_iters;
    // profiling
    int profiling;
    NSString *label;
    NSMutableDictionary<NSString *, NSNumber *> *prof_ms, *prof_calls;
    NSArray<NSString *> *prof_keys;
    NSSet<NSString *> *dup;  // DSN_DUP: kernels dispatched twice, to time each by what it adds
};

static int set_err(char *err, size_t errlen, const char *what, NSError *e) {
    snprintf(err, errlen, "%s%s%s", what, e ? ": " : "", e ? e.localizedDescription.UTF8String : "");
    return -1;
}

dsn_gpu *dsn_gpu_open(char *err, size_t errlen) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            set_err(err, errlen, "no Metal device", nil);
            return NULL;
        }
        NSError *e = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:kChecksumSource options:nil error:&e];
        id<MTLFunction> fn = lib ? [lib newFunctionWithName:@"checksum"] : nil;
        id<MTLComputePipelineState> pso = fn ? [dev newComputePipelineStateWithFunction:fn error:&e] : nil;
        if (!pso) {
            set_err(err, errlen, "checksum kernel", e);
            return NULL;
        }
        dsn_gpu *g = calloc(1, sizeof *g);
        g->dev = dev;
        g->queue = [dev newCommandQueue];
        g->checksum = pso;
        g->marks = [dev newSharedEvent];
        g->buffers = [NSMutableArray array];
        g->bases = [NSMutableArray array];
        g->libraries = [NSMutableArray array];
        g->pipelines = [NSMutableArray array];
        g->pipeline_names = [NSMutableArray array];
        snprintf(g->name, sizeof g->name, "%s", dev.name.UTF8String);
        const char *dup = getenv("DSN_DUP");
        if (dup && *dup) g->dup = [NSSet setWithArray:[@(dup) componentsSeparatedByString:@","]];
        return g;
    }
}

void dsn_gpu_close(dsn_gpu *g) {
    if (!g) return;
    g->buffers = nil;
    g->bases = nil;
    g->libraries = nil;
    g->pipelines = nil;
    g->pipeline_names = nil;
    g->dup = nil;
    g->checksum = nil;
    g->queue = nil;
    g->dev = nil;
    free(g);
}

const char *dsn_gpu_name(const dsn_gpu *g) { return g->name; }

size_t dsn_gpu_max_buffer(const dsn_gpu *g) { return (size_t)g->dev.maxBufferLength; }

double dsn_gpu_busy_s(const dsn_gpu *g) { return g->busy_s; }

int dsn_gpu_alloc(dsn_gpu *g, size_t len, char *err, size_t errlen) {
    id<MTLBuffer> buf = [g->dev newBufferWithLength:len ? len : 1 options:MTLResourceStorageModeShared];
    if (!buf) {
        snprintf(err, errlen, "dsn_gpu_alloc: %zu bytes failed", len);
        return -1;
    }
    [g->buffers addObject:buf];
    [g->bases addObject:@0ULL];
    return (int)g->buffers.count - 1;
}

void *dsn_gpu_contents(dsn_gpu *g, int buf) {
    return buf >= 0 && (NSUInteger)buf < g->buffers.count ? g->buffers[(NSUInteger)buf].contents : NULL;
}

void dsn_gpu_free(dsn_gpu *g, int buf) {
    if (buf < 0 || (NSUInteger)buf >= g->buffers.count) return;
    // a 1-byte stand-in keeps the other handles' indices stable
    g->buffers[(NSUInteger)buf] = [g->dev newBufferWithLength:1 options:MTLResourceStorageModeShared];
    g->bases[(NSUInteger)buf] = @0ULL;
}

int dsn_gpu_library(dsn_gpu *g, const char *path, char *err, size_t errlen) {
    @autoreleasepool {
        NSError *e = nil;
        NSString *src = [NSString stringWithContentsOfFile:@(path) encoding:NSUTF8StringEncoding error:&e];
        if (!src) return set_err(err, errlen, path, e);
        MTLCompileOptions *opt = [MTLCompileOptions new];
        opt.mathMode = MTLMathModeSafe;  // no fast-math reassociation, so sums keep MLX's order
        id<MTLLibrary> lib = [g->dev newLibraryWithSource:src options:opt error:&e];
        if (!lib) return set_err(err, errlen, path, e);
        [g->libraries addObject:lib];
        return 0;
    }
}

int dsn_gpu_pipeline(dsn_gpu *g, const char *name, char *err, size_t errlen) {
    @autoreleasepool {
        NSString *n = @(name);
        NSUInteger have = [g->pipeline_names indexOfObject:n];
        if (have != NSNotFound) return (int)have;
        for (id<MTLLibrary> lib in g->libraries) {
            id<MTLFunction> fn = [lib newFunctionWithName:n];
            if (!fn) continue;
            NSError *e = nil;
            id<MTLComputePipelineState> pso = [g->dev newComputePipelineStateWithFunction:fn error:&e];
            if (!pso) return set_err(err, errlen, name, e);
            [g->pipelines addObject:pso];
            [g->pipeline_names addObject:n];
            return (int)g->pipelines.count - 1;
        }
        snprintf(err, errlen, "no kernel named %s", name);
        return -1;
    }
}

int dsn_gpu_run(dsn_gpu *g, int pso, const dsn_arg *args, int nargs, const uint32_t grid[3], const uint32_t tg[3],
                int repeats, double *gpu_ms, char *err, size_t errlen) {
    @autoreleasepool {
        if (pso < 0 || (NSUInteger)pso >= g->pipelines.count) return set_err(err, errlen, "dsn_gpu_run: bad pipeline", nil);
        id<MTLCommandBuffer> cb = [g->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:g->pipelines[(NSUInteger)pso]];
        for (int i = 0; i < nargs; i++) {
            if (args[i].buf >= 0) {
                if ((NSUInteger)args[i].buf >= g->buffers.count) return set_err(err, errlen, "dsn_gpu_run: bad buffer", nil);
                [enc setBuffer:g->buffers[(NSUInteger)args[i].buf] offset:args[i].off atIndex:(NSUInteger)i];
            } else {
                [enc setBytes:args[i].bytes length:args[i].len atIndex:(NSUInteger)i];
            }
        }
        for (int r = 0; r < (repeats > 0 ? repeats : 1); r++)
            [enc dispatchThreadgroups:MTLSizeMake(grid[0], grid[1], grid[2]) threadsPerThreadgroup:MTLSizeMake(tg[0], tg[1], tg[2])];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return set_err(err, errlen, "dsn_gpu_run: command buffer failed", cb.error);
        if (gpu_ms) *gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3 / (repeats > 0 ? repeats : 1);
        return 0;
    }
}

struct dsn_batch {
    dsn_gpu *g;
    id<MTLCommandBuffer> cb;
    id<MTLComputeCommandEncoder> enc;
    // profiling: one command buffer per dispatch, with its counter key
    NSMutableArray<id<MTLCommandBuffer>> *cbs;
    NSMutableArray<NSString *> *keys;
    // flushing: command buffers already committed, and dispatches in the current one
    NSMutableArray<id<MTLCommandBuffer>> *committed;
    int n_disp;
};

void dsn_gpu_set_flush(dsn_gpu *g, int every) { g->flush_every = every > 0 ? every : 0; }

dsn_batch *dsn_batch_begin(dsn_gpu *g) {
    dsn_batch *b = calloc(1, sizeof *b);
    b->g = g;
    if (g->profiling) {
        b->cbs = [NSMutableArray array];
        b->keys = [NSMutableArray array];
        return b;
    }
    b->cb = [g->queue commandBuffer];
    b->enc = [b->cb computeCommandEncoder];  // serial dispatch: each dispatch sees the last one's writes
    return b;
}

void dsn_gpu_profile(dsn_gpu *g, int on) {
    g->profiling = on;
    if (on) {
        g->prof_ms = [NSMutableDictionary dictionary];
        g->prof_calls = [NSMutableDictionary dictionary];
        g->label = @"";
    }
}

void dsn_gpu_profile_label(dsn_gpu *g, const char *label) {
    if (g->profiling) g->label = @(label);
}

int dsn_gpu_profile_entries(dsn_gpu *g) {
    g->prof_keys = [g->prof_ms.allKeys sortedArrayUsingComparator:^NSComparisonResult(NSString *a, NSString *b) {
        return [g->prof_ms[b] compare:g->prof_ms[a]];
    }];
    return (int)g->prof_keys.count;
}

void dsn_gpu_profile_entry(dsn_gpu *g, int i, const char **name, double *ms, uint64_t *calls) {
    NSString *k = g->prof_keys[(NSUInteger)i];
    *name = k.UTF8String;
    *ms = g->prof_ms[k].doubleValue;
    *calls = g->prof_calls[k].unsignedLongLongValue;
}

int dsn_batch_dispatch(dsn_batch *b, int pso, const dsn_arg *args, int nargs, const uint32_t grid[3], const uint32_t tg[3],
                       char *err, size_t errlen) {
    dsn_gpu *g = b->g;
    if (pso < 0 || (NSUInteger)pso >= g->pipelines.count) return set_err(err, errlen, "dsn_batch_dispatch: bad pipeline", nil);
    if (b->cbs) {
        // profiling: this dispatch alone in a command buffer; the queue keeps them in order
        b->cb = [g->queue commandBuffer];
        b->enc = [b->cb computeCommandEncoder];
        [b->cbs addObject:b->cb];
        [b->keys addObject:[NSString stringWithFormat:@"%@ %@", g->label, g->pipeline_names[(NSUInteger)pso]]];
    }
    [b->enc setComputePipelineState:g->pipelines[(NSUInteger)pso]];
    for (int i = 0; i < nargs; i++) {
        if (args[i].buf >= 0) {
            if ((NSUInteger)args[i].buf >= g->buffers.count) return set_err(err, errlen, "dsn_batch_dispatch: bad buffer", nil);
            [b->enc setBuffer:g->buffers[(NSUInteger)args[i].buf] offset:args[i].off atIndex:(NSUInteger)i];
        } else {
            [b->enc setBytes:args[i].bytes length:args[i].len atIndex:(NSUInteger)i];
        }
    }
    [b->enc dispatchThreadgroups:MTLSizeMake(grid[0], grid[1], grid[2]) threadsPerThreadgroup:MTLSizeMake(tg[0], tg[1], tg[2])];
    if (g->dup && [g->dup containsObject:g->pipeline_names[(NSUInteger)pso]])
        [b->enc dispatchThreadgroups:MTLSizeMake(grid[0], grid[1], grid[2]) threadsPerThreadgroup:MTLSizeMake(tg[0], tg[1], tg[2])];
    if (b->cbs) {
        [b->enc endEncoding];
        [b->cb commit];
        b->enc = nil;
        b->cb = nil;
    } else if (++b->n_disp >= g->flush_every && g->flush_every) {
        dsn_batch_commit(b);
    }
    return 0;
}

void dsn_batch_commit(dsn_batch *b) {
    if (b->cbs || !b->n_disp) return;  // profiling commits every dispatch already
    [b->enc endEncoding];
    [b->cb commit];
    if (!b->committed) b->committed = [NSMutableArray array];
    [b->committed addObject:b->cb];
    b->cb = [b->g->queue commandBuffer];
    b->enc = [b->cb computeCommandEncoder];
    b->n_disp = 0;
}

uint64_t dsn_batch_mark(dsn_batch *b) {
    dsn_gpu *g = b->g;
    const uint64_t v = ++g->last_mark;
    if (b->cbs) {
        // profiling: dispatches are already committed one by one; the mark gets its own buffer
        id<MTLCommandBuffer> cb = [g->queue commandBuffer];
        [cb encodeSignalEvent:g->marks value:v];
        [cb commit];
        return v;
    }
    [b->enc endEncoding];
    [b->cb encodeSignalEvent:g->marks value:v];
    [b->cb commit];
    if (!b->committed) b->committed = [NSMutableArray array];
    [b->committed addObject:b->cb];
    b->cb = [g->queue commandBuffer];
    b->enc = [b->cb computeCommandEncoder];
    b->n_disp = 0;
    return v;
}

// one filler command buffer; while filling stays on, its completion commits the next
static void fill_one(dsn_gpu *g) {
    id<MTLCommandBuffer> cb = [g->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:g->pipelines[(NSUInteger)g->fill_pso]];
    [enc setBuffer:g->buffers[(NSUInteger)g->fill_sink] offset:0 atIndex:0];
    uint32_t iters = g->fill_iters;
    [enc setBytes:&iters length:sizeof iters atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [enc endEncoding];
    [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
        (void)done;
        if (atomic_load(&g->filling)) fill_one(g);
        else atomic_store(&g->fill_running, 0);
    }];
    [cb commit];
}

void dsn_gpu_fill_start(dsn_gpu *g, int pso, int sink, uint32_t iters) {
    g->fill_pso = pso, g->fill_sink = sink, g->fill_iters = iters;
    atomic_store(&g->filling, 1);
    int expected = 0;
    if (atomic_compare_exchange_strong(&g->fill_running, &expected, 1)) fill_one(g);
}

void dsn_gpu_fill_stop(dsn_gpu *g) { atomic_store(&g->filling, 0); }

int dsn_gpu_wait_mark(dsn_gpu *g, uint64_t v) {
    // a spin: the wait is usually tens of microseconds, shorter than a wakeup
    const CFAbsoluteTime give_up = CFAbsoluteTimeGetCurrent() + 10.0;
    for (unsigned i = 0; g->marks.signaledValue < v; i++)
        if ((i & 0xffff) == 0 && CFAbsoluteTimeGetCurrent() > give_up) return -1;
    return 0;
}

int dsn_gpu_mark_passed(dsn_gpu *g, uint64_t v) { return g->marks.signaledValue >= v; }

int dsn_batch_end(dsn_batch *b, double *gpu_ms, char *err, size_t errlen) {
    if (b->cbs) {
        dsn_gpu *g = b->g;
        int rc = 0;
        double total = 0;
        for (NSUInteger i = 0; i < b->cbs.count; i++) {
            id<MTLCommandBuffer> cb = b->cbs[i];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) rc = set_err(err, errlen, "command buffer failed", cb.error);
            double ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
            total += ms;
            NSString *k = b->keys[i];
            g->prof_ms[k] = @(g->prof_ms[k].doubleValue + ms);
            g->prof_calls[k] = @(g->prof_calls[k].unsignedLongLongValue + 1);
        }
        if (gpu_ms) *gpu_ms = total;
        b->cbs = nil;
        b->keys = nil;
        free(b);
        return rc;
    }
    [b->enc endEncoding];
    [b->cb commit];
    [b->cb waitUntilCompleted];
    int rc = 0;
    CFTimeInterval first = b->cb.GPUStartTime;
    b->g->busy_s += b->cb.GPUEndTime - b->cb.GPUStartTime;
    for (id<MTLCommandBuffer> cb in b->committed) {  // earlier pieces of the batch
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) rc = set_err(err, errlen, "command buffer failed", cb.error);
        if (cb.GPUStartTime < first) first = cb.GPUStartTime;
        b->g->busy_s += cb.GPUEndTime - cb.GPUStartTime;
    }
    if (b->cb.status != MTLCommandBufferStatusCompleted) rc = set_err(err, errlen, "command buffer failed", b->cb.error);
    else if (gpu_ms && !rc) *gpu_ms = (b->cb.GPUEndTime - first) * 1e3;
    b->enc = nil;
    b->cb = nil;
    b->committed = nil;
    free(b);
    return rc;
}

int dsn_gpu_map(dsn_gpu *g, const void *ptr, size_t len, char *err, size_t errlen) {
    for (NSUInteger i = 0; i < g->bases.count; i++)
        if (g->bases[i].unsignedLongLongValue && (uintptr_t)g->bases[i].unsignedLongLongValue == (uintptr_t)ptr) return (int)i;
    size_t page = (size_t)getpagesize();
    if ((uintptr_t)ptr % page) {
        snprintf(err, errlen, "dsn_gpu_map: pointer not page-aligned");
        return -1;
    }
    // the mapping covers the whole last page, so rounding the length up stays inside it
    size_t rounded = (len + page - 1) / page * page;
    id<MTLBuffer> buf = [g->dev newBufferWithBytesNoCopy:(void *)ptr
                                                  length:rounded
                                                 options:MTLResourceStorageModeShared
                                             deallocator:nil];
    if (!buf) {
        snprintf(err, errlen, "dsn_gpu_map: newBufferWithBytesNoCopy failed for %zu bytes", rounded);
        return -1;
    }
    [g->buffers addObject:buf];
    [g->bases addObject:@((unsigned long long)(uintptr_t)ptr)];
    return (int)g->buffers.count - 1;
}

int dsn_gpu_checksum(dsn_gpu *g, int buf, uint64_t off, uint64_t n, uint64_t *out, char *err, size_t errlen) {
    @autoreleasepool {
        if (buf < 0 || (NSUInteger)buf >= g->buffers.count) return set_err(err, errlen, "dsn_gpu_checksum: bad buffer", nil);
        id<MTLBuffer> src = g->buffers[(NSUInteger)buf];
        if (off + n > src.length) return set_err(err, errlen, "dsn_gpu_checksum: range outside the buffer", nil);
        NSUInteger threads = (NSUInteger)((n + CHECKSUM_CHUNK - 1) / CHECKSUM_CHUNK);
        if (!threads) {
            *out = 0;
            return 0;
        }
        id<MTLBuffer> partial = [g->dev newBufferWithLength:threads * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cb = [g->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:g->checksum];
        [enc setBuffer:src offset:0 atIndex:0];
        [enc setBuffer:partial offset:0 atIndex:1];
        [enc setBytes:&off length:sizeof off atIndex:2];
        [enc setBytes:&n length:sizeof n atIndex:3];
        NSUInteger tg = MIN(g->checksum.maxTotalThreadsPerThreadgroup, threads);
        [enc dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return set_err(err, errlen, "dsn_gpu_checksum: command buffer failed", cb.error);
        const uint32_t *p = partial.contents;
        uint64_t s = 0;
        for (NSUInteger i = 0; i < threads; i++) s += p[i];
        *out = s;
        return 0;
    }
}

uint64_t dsn_checksum_cpu(const uint8_t *p, uint64_t n) {
    uint64_t total = 0;
    for (uint64_t start = 0; start < n; start += CHECKSUM_CHUNK) {
        uint64_t end = start + CHECKSUM_CHUNK < n ? start + CHECKSUM_CHUNK : n;
        uint32_t s = 0;
        for (uint64_t k = start; k < end; k++) s += (uint32_t)p[k] * (uint32_t)(k % 251 + 1);
        total += s;
    }
    return total;
}
