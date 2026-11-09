// Proves the toolchain: opens the GPU, compiles a Metal kernel from source at runtime, runs it on
// 16M floats, and checks the result. Prints the device limits the engine will plan around.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdio.h>
#include <time.h>

static NSString *const kSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void axpy(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],\n"
     "                 constant float &a [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
     "    y[i] = a * x[i] + y[i];\n"
     "}\n";

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

int main(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "no Metal device\n");
            return 1;
        }
        printf("device: %s\n", dev.name.UTF8String);
        printf("unified memory: %s\n", dev.hasUnifiedMemory ? "yes" : "no");
        printf("recommended working set: %.1f GiB\n", dev.recommendedMaxWorkingSetSize / 1073741824.0);
        printf("max buffer length: %.1f GiB\n", dev.maxBufferLength / 1073741824.0);
        printf("Apple9 family: %s\n", [dev supportsFamily:MTLGPUFamilyApple9] ? "yes" : "no");

        NSError *err = nil;
        double t0 = now_ms();
        id<MTLLibrary> lib = [dev newLibraryWithSource:kSource options:nil error:&err];
        if (!lib) {
            fprintf(stderr, "compile failed: %s\n", err.localizedDescription.UTF8String);
            return 1;
        }
        id<MTLComputePipelineState> pso =
            [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"axpy"] error:&err];
        if (!pso) {
            fprintf(stderr, "pipeline failed: %s\n", err.localizedDescription.UTF8String);
            return 1;
        }
        printf("runtime compile: %.1f ms\n", now_ms() - t0);

        const NSUInteger n = 1u << 24;
        id<MTLBuffer> x = [dev newBufferWithLength:n * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> y = [dev newBufferWithLength:n * sizeof(float) options:MTLResourceStorageModeShared];
        float *xp = x.contents, *yp = y.contents;
        for (NSUInteger i = 0; i < n; i++) {
            xp[i] = (float)(i % 1000) * 0.001f;
            yp[i] = 1.0f;
        }
        const float a = 2.0f;

        id<MTLCommandQueue> q = [dev newCommandQueue];
        double best = 1e9;
        for (int rep = 0; rep < 5; rep++) {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:x offset:0 atIndex:0];
            [enc setBuffer:y offset:0 atIndex:1];
            [enc setBytes:&a length:sizeof a atIndex:2];
            [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(pso.maxTotalThreadsPerThreadgroup, 1, 1)];
            [enc endEncoding];
            double t = now_ms();
            [cb commit];
            [cb waitUntilCompleted];
            double ms = now_ms() - t;
            if (ms < best) best = ms;
        }

        // y = 1 + 5 * 2 * x after five passes
        int bad = 0;
        for (NSUInteger i = 0; i < n; i++) {
            float want = 1.0f + 10.0f * xp[i];
            if (fabsf(yp[i] - want) > 1e-4f * fmaxf(1.0f, want)) bad++;
        }
        printf("axpy over %lu floats: best %.3f ms, %.0f GB/s, %d mismatches\n", (unsigned long)n, best,
               3.0 * n * sizeof(float) / (best * 1e6), bad);

        // a round trip with almost no work: the cost of one commit and wait
        double rt = 1e9;
        for (int rep = 0; rep < 50; rep++) {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:x offset:0 atIndex:0];
            [enc setBuffer:y offset:0 atIndex:1];
            [enc setBytes:&a length:sizeof a atIndex:2];
            [enc dispatchThreads:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc endEncoding];
            double t = now_ms();
            [cb commit];
            [cb waitUntilCompleted];
            double ms = now_ms() - t;
            if (ms < rt) rt = ms;
        }
        printf("empty round trip: best %.3f ms\n", rt);
        return bad ? 1 : 0;
    }
}
