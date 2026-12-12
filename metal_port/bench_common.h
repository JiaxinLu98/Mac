#pragma once
// Host helpers of the native micro-benchmarks: input files, the CPU reference, and the
// statistics and JSON output of cuda_2phase_optimized/main.cu. Plain C++, so the Metal host
// (metal_port/) uses the same file.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <random>
#include <string>

// .bin file: uint64 element count, then the uint32 keys
inline std::vector<uint32_t> load_bin(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Error: cannot open file %s\n", path); exit(1); }
    uint64_t length;
    if (fread(&length, sizeof(uint64_t), 1, f) != 1) { fprintf(stderr, "Error: cannot read header from %s\n", path); exit(1); }
    std::vector<uint32_t> data(length);
    size_t got = fread(data.data(), sizeof(uint32_t), length, f);
    fclose(f);
    if (got != length) {
        fprintf(stderr, "Error: expected %llu elements, read %zu from %s\n", (unsigned long long)length, got, path);
        exit(1);
    }
    return data;
}

inline std::vector<uint32_t> generate_sorted_multiset(size_t n, uint32_t max_val, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<uint32_t> dist(0, std::max(max_val, 1u) - 1);
    std::vector<uint32_t> v(n);
    for (size_t i = 0; i < n; i++) v[i] = dist(rng);
    std::sort(v.begin(), v.end());
    return v;
}

// Full-output check against a two-pointer multiset intersection on the CPU.
inline bool validate_intersection(const uint32_t* gpu, uint32_t gpu_count,
                                  const uint32_t* A, size_t len_a, const uint32_t* B, size_t len_b) {
    size_t i = 0, j = 0, n = 0;
    while (i < len_a && j < len_b) {
        if (A[i] < B[j]) i++;
        else if (B[j] < A[i]) j++;
        else {
            if (n >= gpu_count || gpu[n] != A[i]) {
                if (n >= gpu_count) printf("FAILED: GPU result has only %u elements\n", gpu_count);
                else printf("FAILED: element mismatch at index %zu GPU=%u CPU=%u\n", n, gpu[n], A[i]);
                return false;
            }
            n++; i++; j++;
        }
    }
    if (n != gpu_count) { printf("FAILED: count mismatch GPU=%u CPU=%zu\n", gpu_count, n); return false; }
    printf("PASSED: count=%u\n", gpu_count);
    return true;
}

struct Summary { double mean = 0, std = 0, median = 0, p95 = 0, min = 0, max = 0; };

inline Summary summarize(std::vector<double> v) {
    Summary s;
    size_t n = v.size();
    if (n == 0) return s;
    std::sort(v.begin(), v.end());
    for (double x : v) s.mean += x;
    s.mean /= n;
    for (double x : v) s.std += (x - s.mean) * (x - s.mean);
    s.std = n > 1 ? std::sqrt(s.std / (n - 1)) : 0.0;
    s.median = n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
    s.p95 = v[(size_t)std::ceil(0.95 * n) - 1];
    s.min = v.front();
    s.max = v.back();
    return s;
}

inline void print_summary(const char* label, const std::vector<double>& v) {
    Summary s = summarize(v);
    printf("  %-16s mean %.4f ms (std %.4f, median %.4f, p95 %.4f, min %.4f, max %.4f, n=%zu)\n",
           label, s.mean, s.std, s.median, s.p95, s.min, s.max, v.size());
}

inline std::string json_array(const std::vector<double>& v) {
    std::string out = "[";
    char buf[32];
    for (size_t i = 0; i < v.size(); i++) {
        snprintf(buf, sizeof(buf), "%s%.5f", i ? "," : "", v[i]);
        out += buf;
    }
    return out + "]";
}
