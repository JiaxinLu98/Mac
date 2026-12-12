// ============================================================================
// Micro-benchmark: single-pair sorted multiset intersection with Metal on an Apple GPU.
//
// Host of the Metal port (set_intersection_metal.metal), with the protocol of our CUDA port
// (cuda_2phase_optimized/main.cu) and of the Chrome micro-benchmark:
//   --preheat-ms of unrelated GPU work (src/gpu_preheat.wgsl), then --warmup runs, then
//   --iters timed runs. The lookback state and the count are zeroed before every run.
//   One command buffer per run: a blit that zeroes the state, then the DPI and the Lookback
//   kernel, each in its own compute encoder, then a wait for completion (the CUDA port
//   synchronizes after every run too).
// Timing: GPU timestamps at the start and the end of each compute encoder (counter sample
// buffer, MTLCounterSamplingPointAtStageBoundary), the mechanism Chrome's WebGPU timestamp
// queries use on Metal. Kernel time = DPI + Lookback. The tick length is calibrated against
// the command buffer's GPUStartTime/GPUEndTime. span_ms (start of DPI to end of Lookback) and
// cb_ms (the whole command buffer) are reported as cross-checks.
// Every timed run is printed in a [micro-result] JSON line.
//
// Build: bash metal_port/build_metal_mac.sh   (needs only the Xcode command line tools)
// Run:   metal_port/bin/set_intersection_metal --shader metal_port/set_intersection_metal.metal \
//            --fileA public/data/A_128e6.bin --fileB public/data/B_128e6.bin --preheat-ms 1000
// ============================================================================

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <chrono>
#include <string>
#include <vector>
#include <algorithm>

#include "bench_common.h"

static constexpr uint32_t VT = 15;
static constexpr uint32_t DPI_NT = 256;
static constexpr uint32_t SIMD_WIDTH = 32;
static constexpr uint32_t PREHEAT_ELEMENTS = 1u << 22;

static void fail(const char* what, NSError* err = nil) {
    fprintf(stderr, "error: %s%s%s\n", what, err ? ": " : "", err ? err.localizedDescription.UTF8String : "");
    exit(1);
}

struct Config {
    std::string fileA, fileB, shader = "metal_port/set_intersection_metal.metal";
    size_t sizeA = 1000000, sizeB = 1000000;
    double preheat_ms = 0;
    int warmup = 10;
    int iters = 100;
    int validate = -1;   // -1: auto (inputs of at most 64M elements)
    int nt = 512;
    bool cb_timing = false;
};

static Config parse_args(int argc, char** argv) {
    Config cfg;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--fileA") && i + 1 < argc) cfg.fileA = argv[++i];
        else if (!strcmp(argv[i], "--fileB") && i + 1 < argc) cfg.fileB = argv[++i];
        else if (!strcmp(argv[i], "--shader") && i + 1 < argc) cfg.shader = argv[++i];
        else if (!strcmp(argv[i], "--sizeA") && i + 1 < argc) cfg.sizeA = (size_t)atoll(argv[++i]);
        else if (!strcmp(argv[i], "--sizeB") && i + 1 < argc) cfg.sizeB = (size_t)atoll(argv[++i]);
        else if (!strcmp(argv[i], "--preheat-ms") && i + 1 < argc) cfg.preheat_ms = atof(argv[++i]);
        else if (!strcmp(argv[i], "--warmup") && i + 1 < argc) cfg.warmup = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--iters") && i + 1 < argc) cfg.iters = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--nt") && i + 1 < argc) cfg.nt = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--validate")) cfg.validate = 1;
        else if (!strcmp(argv[i], "--no-validate")) cfg.validate = 0;
        else if (!strcmp(argv[i], "--cb-timing")) cfg.cb_timing = true;
        else {
            fprintf(stderr, "Usage: %s [options]\n", argv[0]);
            fprintf(stderr, "  --shader <path>                set_intersection_metal.metal (default: %s)\n", cfg.shader.c_str());
            fprintf(stderr, "  --fileA <path> --fileB <path>  inputs (.bin: uint64 length + uint32 keys)\n");
            fprintf(stderr, "  --sizeA <n> --sizeB <n>        random sorted inputs instead of files (default: 1M each)\n");
            fprintf(stderr, "  --preheat-ms <ms>              unrelated GPU work before the warmup runs (default: 0)\n");
            fprintf(stderr, "  --warmup <n> --iters <n>       warmup and timed runs (default: 10 and 100)\n");
            fprintf(stderr, "  --nt <512|256>                 threads per Lookback threadgroup (default: 512)\n");
            fprintf(stderr, "  --validate | --no-validate     full-output CPU check (default: inputs up to 64M)\n");
            fprintf(stderr, "  --cb-timing                    time each kernel in its own command buffer instead of\n");
            fprintf(stderr, "                                 with counter samples (fallback, also chosen automatically)\n");
            exit(1);
        }
    }
    if (cfg.nt != 512 && cfg.nt != 256) fail("--nt must be 512 or 256");
    return cfg;
}

static std::string dataset_name(const Config& cfg) {
    if (cfg.fileA.empty()) return "generated_" + std::to_string(cfg.sizeA);
    std::string name = cfg.fileA;
    size_t slash = name.find_last_of("/\\");
    if (slash != std::string::npos) name = name.substr(slash + 1);
    if (name.rfind("A_", 0) == 0) name = name.substr(2);
    if (name.size() > 4 && name.compare(name.size() - 4, 4, ".bin") == 0) name.resize(name.size() - 4);
    return name;
}

static void wait_ok(id<MTLCommandBuffer> cb, const char* what) {
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) fail(what, cb.error);
}

int main(int argc, char** argv) {
    @autoreleasepool {
        Config cfg = parse_args(argc, argv);
        const std::string dataset = dataset_name(cfg);

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) fail("no Metal device");
        id<MTLCommandQueue> queue = [dev newCommandQueue];

        // ---- Shaders, compiled at run time ----
        NSError* err = nil;
        NSString* src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:cfg.shader.c_str()]
                                                  encoding:NSUTF8StringEncoding error:&err];
        if (!src) fail("cannot read the shader file (pass --shader <path>)", err);
        MTLCompileOptions* opts = [MTLCompileOptions new];
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) fail("shader compilation failed", err);
        auto make_pipeline = [&](NSString* name) {
            id<MTLFunction> fn = [lib newFunctionWithName:name];
            if (!fn) fail([[NSString stringWithFormat:@"function %@ missing", name] UTF8String]);
            NSError* e = nil;
            id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&e];
            if (!p) fail("pipeline creation failed", e);
            return p;
        };

        // The 512 x 15 tile needs 512 threads per threadgroup from the Lookback pipeline. Metal can give a
        // pipeline fewer threads than the device maximum when it uses many registers, so check it and fall
        // back to 256 x 15, as the library does on devices with lower limits.
        uint32_t nt = (uint32_t)cfg.nt;
        id<MTLComputePipelineState> lb = make_pipeline(nt == 512 ? @"lookback_512" : @"lookback_256");
        if (lb.maxTotalThreadsPerThreadgroup < nt) {
            printf("WARNING: the 512 x 15 Lookback pipeline allows only %lu threads per threadgroup, using 256 x 15\n",
                   (unsigned long)lb.maxTotalThreadsPerThreadgroup);
            nt = 256;
            lb = make_pipeline(@"lookback_256");
        }
        const uint32_t NV = nt * VT;
        id<MTLComputePipelineState> dpi = make_pipeline(NV == 7680 ? @"dpi_7680" : @"dpi_3840");
        id<MTLComputePipelineState> pre = make_pipeline(@"preheat");
        if (dpi.threadExecutionWidth != SIMD_WIDTH || lb.threadExecutionWidth != SIMD_WIDTH)
            fail("the kernels assume 32-lane SIMD groups");
        if (dpi.maxTotalThreadsPerThreadgroup < DPI_NT) fail("the DPI pipeline allows fewer than 256 threads per threadgroup");

        const bool stage_counters = [dev supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary];
        id<MTLCounterSet> tsSet = nil;
        for (id<MTLCounterSet> cs in dev.counterSets)
            if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp]) tsSet = cs;
        id<MTLCounterSampleBuffer> samples = nil;
        if (stage_counters && tsSet && !cfg.cb_timing) {
            MTLCounterSampleBufferDescriptor* d = [MTLCounterSampleBufferDescriptor new];
            d.counterSet = tsSet;
            d.storageMode = MTLStorageModeShared;
            d.sampleCount = 4;
            samples = [dev newCounterSampleBufferWithDescriptor:d error:&err];
            if (!samples) printf("WARNING: no counter sample buffer (%s), timing with command buffers\n",
                                 err.localizedDescription.UTF8String);
        }
        const char* timing = samples ? "counters" : "command-buffers";

        printf("[device] {\"name\":\"%s\",\"os\":\"%s\",\"maxThreadsPerThreadgroup\":%lu,\"maxThreadgroupMemoryLength\":%lu,"
               "\"hasUnifiedMemory\":%s,\"stageBoundaryCounters\":%s,\"timing\":\"%s\"}\n",
               dev.name.UTF8String, [NSProcessInfo processInfo].operatingSystemVersionString.UTF8String,
               (unsigned long)dev.maxThreadsPerThreadgroup.width, (unsigned long)dev.maxThreadgroupMemoryLength,
               dev.hasUnifiedMemory ? "true" : "false", stage_counters ? "true" : "false", timing);
        for (id<MTLComputePipelineState> p in @[dpi, lb]) {
            printf("[kernel] {\"name\":\"%s\",\"maxTotalThreadsPerThreadgroup\":%lu,\"threadExecutionWidth\":%lu,"
                   "\"staticThreadgroupMemoryLength\":%lu}\n",
                   p == dpi ? (NV == 7680 ? "dpi_7680" : "dpi_3840") : (nt == 512 ? "lookback_512" : "lookback_256"),
                   (unsigned long)p.maxTotalThreadsPerThreadgroup, (unsigned long)p.threadExecutionWidth,
                   (unsigned long)p.staticThreadgroupMemoryLength);
        }

        // ---- Inputs ----
        std::vector<uint32_t> h_A, h_B;
        if (!cfg.fileA.empty()) { printf("Loading A from %s\n", cfg.fileA.c_str()); h_A = load_bin(cfg.fileA.c_str()); }
        else h_A = generate_sorted_multiset(cfg.sizeA, (uint32_t)(cfg.sizeA / 2), 42);
        if (!cfg.fileB.empty()) { printf("Loading B from %s\n", cfg.fileB.c_str()); h_B = load_bin(cfg.fileB.c_str()); }
        else h_B = generate_sorted_multiset(cfg.sizeB, (uint32_t)(cfg.sizeA / 2), 123);
        const uint32_t a_len = (uint32_t)h_A.size();
        const uint32_t b_len = (uint32_t)h_B.size();
        printf("\n=== 2-Phase Sentinel Intersection, Metal (%ux%u tile), dataset %s ===\n", nt, VT, dataset.c_str());
        printf("A size: %u, B size: %u\n", a_len, b_len);
        printf("%.0f ms preheat, then %d warmup + %d timed runs, timing: %s\n", cfg.preheat_ms, cfg.warmup, cfg.iters, timing);
        if (a_len == 0 || b_len == 0) { printf("Empty input, intersection is empty.\n"); return 0; }
        const bool do_validate = cfg.validate == 1 || (cfg.validate == -1 && a_len <= 64000000 && b_len <= 64000000);

        const uint32_t num_wg = (uint32_t)(((uint64_t)a_len + b_len + NV - 1) / NV);
        const uint32_t max_output = std::min(a_len, b_len);
        const uint32_t dpi_blocks = (num_wg + (DPI_NT / SIMD_WIDTH) - 1) / (DPI_NT / SIMD_WIDTH);
        printf("Num workgroups: %u (NV=%u, VT=%u), DPI threadgroups: %u\n", num_wg, NV, VT, dpi_blocks);

        // GPU buffers are private (GPU only), as Dawn creates storage buffers. Inputs go through staging.
        auto private_buffer = [&](size_t bytes) {
            id<MTLBuffer> b = [dev newBufferWithLength:std::max(bytes, (size_t)4) options:MTLResourceStorageModePrivate];
            if (!b) fail("buffer allocation failed");
            return b;
        };
        id<MTLBuffer> bufA = private_buffer((size_t)a_len * 4);
        id<MTLBuffer> bufB = private_buffer((size_t)b_len * 4);
        {
            id<MTLBuffer> sa = [dev newBufferWithBytes:h_A.data() length:(size_t)a_len * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> sb = [dev newBufferWithBytes:h_B.data() length:(size_t)b_len * 4 options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromBuffer:sa sourceOffset:0 toBuffer:bufA destinationOffset:0 size:(size_t)a_len * 4];
            [blit copyFromBuffer:sb sourceOffset:0 toBuffer:bufB destinationOffset:0 size:(size_t)b_len * 4];
            [blit endEncoding];
            [cb commit];
            wait_ok(cb, "upload");
        }
        id<MTLBuffer> bufDpi = private_buffer((size_t)2 * (num_wg + 1) * 4);
        id<MTLBuffer> bufState = private_buffer((size_t)num_wg * 4);
        id<MTLBuffer> bufOut = private_buffer((size_t)std::max(max_output, 1u) * 4);
        id<MTLBuffer> bufCount = private_buffer(4);

        // ---- Encoders ----
        auto compute_encoder = [&](id<MTLCommandBuffer> cb, int sample_base) {
            MTLComputePassDescriptor* pd = [MTLComputePassDescriptor computePassDescriptor];
            pd.dispatchType = MTLDispatchTypeSerial;
            if (samples && sample_base >= 0) {
                pd.sampleBufferAttachments[0].sampleBuffer = samples;
                pd.sampleBufferAttachments[0].startOfEncoderSampleIndex = (NSUInteger)sample_base;
                pd.sampleBufferAttachments[0].endOfEncoderSampleIndex = (NSUInteger)sample_base + 1;
            }
            return [cb computeCommandEncoderWithDescriptor:pd];
        };
        auto encode_clear = [&](id<MTLCommandBuffer> cb) {
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit fillBuffer:bufState range:NSMakeRange(0, (size_t)num_wg * 4) value:0];
            [blit fillBuffer:bufCount range:NSMakeRange(0, 4) value:0];
            [blit endEncoding];
        };
        auto encode_dpi = [&](id<MTLCommandBuffer> cb, int sample_base) {
            id<MTLComputeCommandEncoder> enc = compute_encoder(cb, sample_base);
            [enc setComputePipelineState:dpi];
            [enc setBuffer:bufA offset:0 atIndex:0];
            [enc setBuffer:bufB offset:0 atIndex:1];
            [enc setBuffer:bufDpi offset:0 atIndex:2];
            [enc setBytes:&a_len length:4 atIndex:3];
            [enc setBytes:&b_len length:4 atIndex:4];
            [enc setBytes:&num_wg length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(dpi_blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(DPI_NT, 1, 1)];
            [enc endEncoding];
        };
        auto encode_lookback = [&](id<MTLCommandBuffer> cb, int sample_base) {
            id<MTLComputeCommandEncoder> enc = compute_encoder(cb, sample_base);
            [enc setComputePipelineState:lb];
            [enc setBuffer:bufA offset:0 atIndex:0];
            [enc setBuffer:bufB offset:0 atIndex:1];
            [enc setBuffer:bufDpi offset:0 atIndex:2];
            [enc setBuffer:bufState offset:0 atIndex:3];
            [enc setBuffer:bufOut offset:0 atIndex:4];
            [enc setBuffer:bufCount offset:0 atIndex:5];
            [enc setBytes:&a_len length:4 atIndex:6];
            [enc setBytes:&b_len length:4 atIndex:7];
            [enc setBytes:&num_wg length:4 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(num_wg, 1, 1) threadsPerThreadgroup:MTLSizeMake(nt, 1, 1)];
            [enc endEncoding];
        };
        auto read_samples = [&](uint64_t ts[4]) {
            NSData* data = [samples resolveCounterRange:NSMakeRange(0, 4)];
            if (!data || data.length < 4 * sizeof(MTLCounterResultTimestamp)) fail("cannot resolve the counter samples");
            const MTLCounterResultTimestamp* r = (const MTLCounterResultTimestamp*)data.bytes;
            for (int i = 0; i < 4; i++) {
                if (r[i].timestamp == MTLCounterErrorValue) fail("invalid counter sample");
                ts[i] = r[i].timestamp;
            }
        };

        // ---- Preheat (src/gpu_preheat.wgsl): 4 dispatches per command buffer until the time is up ----
        id<MTLBuffer> bufPre = private_buffer((size_t)PREHEAT_ELEMENTS * 4);
        const uint32_t pre_n = PREHEAT_ELEMENTS;
        auto encode_preheat = [&](id<MTLCommandBuffer> cb, int sample_base, int dispatches) {
            id<MTLComputeCommandEncoder> enc = compute_encoder(cb, sample_base);
            [enc setComputePipelineState:pre];
            [enc setBuffer:bufPre offset:0 atIndex:0];
            [enc setBytes:&pre_n length:4 atIndex:1];
            for (int p = 0; p < dispatches; p++)
                [enc dispatchThreadgroups:MTLSizeMake(PREHEAT_ELEMENTS / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
        };
        {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit fillBuffer:bufPre range:NSMakeRange(0, (size_t)PREHEAT_ELEMENTS * 4) value:0];
            [blit endEncoding];
            [cb commit];
            wait_ok(cb, "preheat buffer");
        }
        MTLTimestamp cpu0 = 0, gpu0 = 0, cpu1 = 0, gpu1 = 0;
        [dev sampleTimestamps:&cpu0 gpuTimestamp:&gpu0];
        int rounds = 0;
        auto t0 = std::chrono::steady_clock::now();
        while (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() < cfg.preheat_ms) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            encode_preheat(cb, -1, 4);
            [cb commit];
            wait_ok(cb, "preheat");
            rounds++;
        }
        if (cfg.preheat_ms > 0) printf("Preheat: %d rounds in %.0f ms\n", rounds, cfg.preheat_ms);

        // ---- Tick length: counter ticks of one long encoder against its command buffer's GPU time ----
        double tick_ns = 1.0, tick_ns_cb = 0, tick_ns_sampled = 0;
        if (samples) {
            double best = 0;
            for (int c = 0; c < 3; c++) {
                // About 20 ms of GPU work, so the command buffer's own overhead is a small fraction of it.
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                encode_preheat(cb, 0, 256);
                [cb commit];
                wait_ok(cb, "tick calibration");
                NSData* data = [samples resolveCounterRange:NSMakeRange(0, 2)];
                if (!data || data.length < 2 * sizeof(MTLCounterResultTimestamp)) fail("cannot resolve the counter samples");
                const MTLCounterResultTimestamp* r = (const MTLCounterResultTimestamp*)data.bytes;
                if (r[0].timestamp == MTLCounterErrorValue || r[1].timestamp == MTLCounterErrorValue) fail("invalid counter sample");
                double ns = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
                double t = (r[1].timestamp > r[0].timestamp) ? ns / (double)(r[1].timestamp - r[0].timestamp) : 0;
                if (c == 0 || t < best) best = t;  // the command buffer time includes a little overhead
            }
            tick_ns_cb = best;
            [dev sampleTimestamps:&cpu1 gpuTimestamp:&gpu1];
            if (gpu1 > gpu0 && cpu1 > cpu0) tick_ns_sampled = (double)(cpu1 - cpu0) / (double)(gpu1 - gpu0);
            // sampleTimestamps reports the CPU time in nanoseconds; use it when it agrees with the calibration.
            tick_ns = (tick_ns_sampled > 0 && std::fabs(tick_ns_sampled / tick_ns_cb - 1.0) < 0.05) ? tick_ns_sampled : tick_ns_cb;
            printf("Tick length: %.6f ns (command-buffer calibration %.6f ns, sampleTimestamps %.6f ns)\n",
                   tick_ns, tick_ns_cb, tick_ns_sampled);
        }

        // ---- Warmup and timed runs ----
        for (int w = 0; w < cfg.warmup; w++) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            encode_clear(cb);
            encode_dpi(cb, -1);
            encode_lookback(cb, -1);
            [cb commit];
            wait_ok(cb, "warmup run");
        }

        std::vector<double> dpi_ms, lb_ms, kernel_ms, span_ms, cb_ms;
        for (int it = 0; it < cfg.iters; it++) {
            if (samples) {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                encode_clear(cb);
                encode_dpi(cb, 0);
                encode_lookback(cb, 2);
                [cb commit];
                wait_ok(cb, "timed run");
                uint64_t ts[4];
                read_samples(ts);
                double d = (double)(ts[1] - ts[0]) * tick_ns * 1e-6;
                double l = (double)(ts[3] - ts[2]) * tick_ns * 1e-6;
                dpi_ms.push_back(d);
                lb_ms.push_back(l);
                kernel_ms.push_back(d + l);
                span_ms.push_back((double)(ts[3] - ts[0]) * tick_ns * 1e-6);
                cb_ms.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e3);
            } else {
                // Fallback: each kernel in its own command buffer, timed with GPUStartTime/GPUEndTime.
                id<MTLCommandBuffer> c0 = [queue commandBuffer];
                encode_clear(c0);
                id<MTLCommandBuffer> c1 = [queue commandBuffer];
                encode_dpi(c1, -1);
                id<MTLCommandBuffer> c2 = [queue commandBuffer];
                encode_lookback(c2, -1);
                [c0 commit]; [c1 commit]; [c2 commit];
                wait_ok(c2, "timed run");
                wait_ok(c1, "timed run");
                double d = (c1.GPUEndTime - c1.GPUStartTime) * 1e3;
                double l = (c2.GPUEndTime - c2.GPUStartTime) * 1e3;
                dpi_ms.push_back(d);
                lb_ms.push_back(l);
                kernel_ms.push_back(d + l);
                span_ms.push_back((c2.GPUEndTime - c1.GPUStartTime) * 1e3);
                cb_ms.push_back(d + l);
            }
        }

        // ---- Readback and check ----
        uint32_t count = 0;
        std::vector<uint32_t> result;
        {
            id<MTLBuffer> rc = [dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromBuffer:bufCount sourceOffset:0 toBuffer:rc destinationOffset:0 size:4];
            [blit endEncoding];
            [cb commit];
            wait_ok(cb, "count readback");
            count = *(const uint32_t*)rc.contents;
            if (count > max_output) fail("the GPU count exceeds the largest possible intersection");
            if (count > 0) {
                id<MTLBuffer> ro = [dev newBufferWithLength:(size_t)count * 4 options:MTLResourceStorageModeShared];
                id<MTLCommandBuffer> cb2 = [queue commandBuffer];
                id<MTLBlitCommandEncoder> b2 = [cb2 blitCommandEncoder];
                [b2 copyFromBuffer:bufOut sourceOffset:0 toBuffer:ro destinationOffset:0 size:(size_t)count * 4];
                [b2 endEncoding];
                [cb2 commit];
                wait_ok(cb2, "output readback");
                result.assign((const uint32_t*)ro.contents, (const uint32_t*)ro.contents + count);
            }
        }
        const char* check = "skip";
        if (do_validate) check = validate_intersection(result.data(), count, h_A.data(), a_len, h_B.data(), b_len) ? "PASS" : "FAIL";

        printf("\n--- Our Metal port (%ux%u tile) ---\n", nt, VT);
        printf("  Result size: %u, check: %s\n", count, check);
        print_summary("DPI kernel", dpi_ms);
        print_summary("Lookback kernel", lb_ms);
        print_summary("Kernel total", kernel_ms);
        print_summary("Span", span_ms);
        print_summary("Command buffer", cb_ms);
        printf("[micro-result] {\"impl\":\"metal\",\"op\":\"intersection\",\"dataset\":\"%s\",\"tile\":\"%ux%u\",\"timing\":\"%s\","
               "\"tick_ns\":%.6f,\"preheat_ms\":%.0f,\"warmup\":%d,\"runs\":%zu,\"count\":%u,\"check\":\"%s\","
               "\"dpi_ms\":%s,\"lookback_ms\":%s,\"kernel_ms\":%s,\"span_ms\":%s,\"cb_ms\":%s}\n",
               dataset.c_str(), nt, VT, timing, tick_ns, cfg.preheat_ms, cfg.warmup, kernel_ms.size(), count, check,
               json_array(dpi_ms).c_str(), json_array(lb_ms).c_str(), json_array(kernel_ms).c_str(),
               json_array(span_ms).c_str(), json_array(cb_ms).c_str());
        return strcmp(check, "FAIL") == 0 ? 2 : 0;
    }
}
