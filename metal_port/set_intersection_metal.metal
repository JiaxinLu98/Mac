// ============================================================================
// Single-pair sorted multiset intersection on Apple GPUs: the Metal (MSL) port.
//
// Native baseline for the Apple M5 Pro. Like hip_port/set_intersection_hip.hip, it is a
// line-by-line port of our CUDA port (cuda_2phase_optimized/main.cu with the 512 x 15 kernels
// of tile_ablation_kernels.cuh), the CUDA counterpart of the WGSL kernels the library runs in
// Chrome (balanced_path_biased.wgsl, set_availability_decoupled_lookback.wgsl).
//   dpi_<NV>       256 threads per threadgroup, every SIMD group searches one diagonal
//   lookback_<NT>  NT threads x 15 values per threadgroup (512 x 15 = 7,680 keys, or the
//                  256 x 15 fallback), keys and sentinels in threadgroup memory, SIMD-shuffle
//                  scan, Decoupled Lookback by SIMD group 0, results compacted in threadgroup
//                  memory and written contiguously
//   preheat        the unrelated GPU work of src/gpu_preheat.wgsl
// Apple GPUs run 32-lane SIMD groups. The host checks threadExecutionWidth == 32.
//
// Differences from the CUDA port, all forced by MSL:
//   - The kernel bodies are templated device functions, and each kernel declares its
//     threadgroup memory (MSL allows threadgroup variables only at kernel scope).
//   - Device atomics are relaxed, and the CUDA port's __threadfence() calls have no
//     counterpart. None is needed: the lookback flag and value share one 32-bit atomic word,
//     every cross-threadgroup access is a device atomic, and the output a threadgroup writes
//     depends only on its own prefix. The WGSL kernel has no device fence either.
// Compiled at run time by the host (main.mm) with newLibraryWithSource.
// ============================================================================

#include <metal_stdlib>
using namespace metal;

#define VT          15u
#define DPI_NT      256u
#define WS          32u
#define STAR_MASK   0x80000000u
#define INDEX_MASK  0x7FFFFFFFu
#define NEG_INF     0x00000000u
#define POS_INF     0xFFFFFFFFu

#define STATUS_NOT_READY 0u
#define STATUS_PARTIAL   1u
#define STATUS_INCLUSIVE 2u
#define STATUS_SHIFT     30u
#define VALUE_MASK_LB    0x3FFFFFFFu

static inline int  i32min(int a, int b) { return a < b ? a : b; }
static inline int  i32max(int a, int b) { return a > b ? a : b; }
static inline uint u32min(uint a, uint b) { return a < b ? a : b; }
static inline uint u32max(uint a, uint b) { return a > b ? a : b; }

static inline uint pack_a(uint a_idx, bool star) { return star ? (a_idx | STAR_MASK) : a_idx; }
static inline uint pack_state(uint flag, uint value) { return (flag << STATUS_SHIFT) | (value & VALUE_MASK_LB); }
static inline uint unpack_flag(uint packed) { return packed >> STATUS_SHIFT; }
static inline uint unpack_value(uint packed) { return packed & VALUE_MASK_LB; }

// Lanes whose predicate is true, as a 32-bit mask (SIMD groups of 32 lanes).
static inline uint simd_mask(bool p) { return uint(static_cast<simd_vote::vote_t>(simd_ballot(p))); }

// ============================================================================
// Biased binary search and balanced-path adjustment in device memory (DPI)
// ============================================================================
static inline uint get_biased_search_levels(uint partition_size) {
    if (partition_size >= 512u) return 4u;
    if (partition_size >= 128u) return 3u;
    if (partition_size >= 32u)  return 2u;
    if (partition_size >= 16u)  return 1u;
    return 0u;
}

static inline void binary_search_step(device const uint* X, thread uint& lo, thread uint& hi, uint key, uint shift) {
    if (lo >= hi) return;
    uint scale = (1u << shift) - 1u;
    uint mid = (lo + scale * hi) >> shift;
    if (X[mid] < key) lo = mid + 1u; else hi = mid;
}

// Biased lower_bound in [0, end_exclusive)
static inline uint biased_lower_bound(device const uint* X, uint end_exclusive, uint key, uint levels) {
    uint lo = 0u, hi = end_exclusive;
    if (levels >= 4u && lo < hi) binary_search_step(X, lo, hi, key, 9u);
    if (levels >= 3u && lo < hi) binary_search_step(X, lo, hi, key, 7u);
    if (levels >= 2u && lo < hi) binary_search_step(X, lo, hi, key, 5u);
    if (levels >= 1u && lo < hi) binary_search_step(X, lo, hi, key, 4u);
    while (lo < hi) { binary_search_step(X, lo, hi, key, 1u); }
    return lo;
}

static inline uint upper_bound_b(device const uint* B, uint range_begin, uint range_end, uint key) {
    uint lo = range_begin, hi = range_end;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1;
        if (B[mid] <= key) lo = mid + 1u; else hi = mid;
    }
    return lo;
}

static inline void balanced_adjust(device const uint* A, device const uint* B,
                                   uint a_count, uint b_count, uint diag, uint p_in, uint partition_size,
                                   thread uint& out_packed_a, thread uint& out_b_index) {
    uint p = u32min(p_in, diag);
    uint a_index = p;
    uint b_index = diag - p;
    bool star = false;

    if (b_index < b_count) {
        uint x = B[b_index];
        uint levels = get_biased_search_levels(partition_size);
        uint a_start = biased_lower_bound(A, a_index, x, levels);
        uint b_start = biased_lower_bound(B, b_index, x, levels);

        uint a_run = a_index - a_start;
        uint b_run = b_index - b_start;
        uint x_count = a_run + b_run;

        uint b_advance = u32max(x_count >> 1, x_count - a_run);

        uint b_end_hint = u32min(b_count, b_start + b_advance + 1u);
        b_end_hint = u32max(b_end_hint, u32min(b_count, b_index + 1u));

        uint b_run_end = upper_bound_b(B, b_index, b_end_hint, x);
        uint actual_b_run = b_run_end - b_start;

        b_advance = u32min(b_advance, actual_b_run);
        uint a_advance = x_count - b_advance;

        bool round_up = (a_advance == b_advance + 1u) && (b_advance < actual_b_run);

        a_index = a_start + a_advance;
        b_index = diag - a_index;
        star = round_up;
    }

    out_packed_a = pack_a(a_index, star);
    out_b_index = b_index;
}

// ============================================================================
// Kernel 1: DPI. Dispatch ceil(num_wg / 8) threadgroups of 256 threads.
// ============================================================================
template <uint NV>
static inline void dpi_body(device const uint* A, device const uint* B, device uint* dpi,
                            uint a_length, uint b_length, uint num_wg,
                            uint block, uint wave, uint lane) {
    const uint k = block * (DPI_NT / WS) + wave;

    if (k == 0u && lane == 0u) {
        dpi[0] = pack_a(0u, false);
        dpi[num_wg + 1u] = 0u;
        dpi[num_wg] = pack_a(a_length, false);
        dpi[num_wg + num_wg + 1u] = b_length;
    }

    if (k == 0u || k >= num_wg) return;

    uint diag_u = NV * k;
    int combined_index = int(diag_u);
    int n_a = int(a_length);
    int n_b = int(b_length);

    int x_top = 0, y_top = 0, x_bottom = 0, y_bottom = 0;
    if (lane == 0u) {
        x_top    = i32min(combined_index, n_a);
        y_top    = i32max(0, combined_index - n_a);
        x_bottom = i32max(0, combined_index - n_b);
        y_bottom = i32min(combined_index, n_b);
    }
    x_top    = simd_shuffle(x_top, ushort(0));
    y_top    = simd_shuffle(y_top, ushort(0));
    x_bottom = simd_shuffle(x_bottom, ushort(0));
    y_bottom = simd_shuffle(y_bottom, ushort(0));

    int thread_offset = int(lane) - int(WS / 2u);
    uint found_x = 0u;
    bool found = false;

    while (!found) {
        int current_x = x_top - ((x_top - x_bottom) >> 1) - thread_offset;
        int current_y = y_top + ((y_bottom - y_top) >> 1) + thread_offset;

        uint r;
        if (current_x > n_a || current_y < 0) {
            r = 0u;
        } else if (current_y >= n_b || current_x < 1) {
            r = 1u;
        } else {
            r = (A[uint(current_x - 1)] <= B[uint(current_y)]) ? 1u : 0u;
        }

        uint prev_r = simd_shuffle_up(r, ushort(1));
        bool is_boundary = (lane > 0u) && (r != prev_r);
        uint boundary_ballot = simd_mask(is_boundary);

        if (boundary_ballot != 0u) {
            uint boundary_lane = ctz(boundary_ballot);
            found_x = simd_shuffle(uint(current_x), ushort(boundary_lane));
            found = true;
        } else {
            uint r_last = simd_shuffle(r, ushort(WS - 1u));
            int mid_x = simd_shuffle(current_x, ushort(WS / 2u));
            int mid_y = simd_shuffle(current_y, ushort(WS / 2u));
            if (r_last != 0u) {
                x_bottom = mid_x;
                y_bottom = mid_y;
            } else {
                x_top = mid_x;
                y_top = mid_y;
            }
        }
    }

    if (lane == 0u) {
        uint out_packed_a, out_b_index;
        balanced_adjust(A, B, a_length, b_length, diag_u, found_x, NV, out_packed_a, out_b_index);
        dpi[k] = out_packed_a;
        dpi[k + num_wg + 1u] = out_b_index;
    }
}

#define DPI_KERNEL(NAME, NV_)                                                              \
kernel void NAME(device const uint* A        [[buffer(0)]],                                \
                 device const uint* B        [[buffer(1)]],                                \
                 device uint* dpi            [[buffer(2)]],                                \
                 constant uint& a_length     [[buffer(3)]],                                \
                 constant uint& b_length     [[buffer(4)]],                                \
                 constant uint& num_wg       [[buffer(5)]],                                \
                 uint block [[threadgroup_position_in_grid]],                              \
                 uint wave  [[simdgroup_index_in_threadgroup]],                            \
                 uint lane  [[thread_index_in_simdgroup]]) {                               \
    dpi_body<NV_>(A, B, dpi, a_length, b_length, num_wg, block, wave, lane);               \
}
DPI_KERNEL(dpi_7680, 7680u)
DPI_KERNEL(dpi_3840, 3840u)

// ============================================================================
// Local searches in threadgroup memory, with the +1 offset of the leading sentinel
// ============================================================================
static inline uint lower_bound_local_a(const threadgroup uint* keys_shared, uint end_exclusive, uint key) {
    uint lo = 0u, hi = end_exclusive;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1;
        if (keys_shared[mid + 1u] < key) lo = mid + 1u; else hi = mid;
    }
    return lo;
}

static inline uint lower_bound_local_b(const threadgroup uint* keys_shared, uint b_start, uint end_exclusive, uint key) {
    uint lo = 0u, hi = end_exclusive;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1;
        if (keys_shared[b_start + mid + 1u] < key) lo = mid + 1u; else hi = mid;
    }
    return lo;
}

static inline uint upper_bound_local_b(const threadgroup uint* keys_shared, uint b_start, uint range_begin,
                                       uint range_end, uint key) {
    uint lo = range_begin, hi = range_end;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1;
        if (keys_shared[b_start + mid + 1u] <= key) lo = mid + 1u; else hi = mid;
    }
    return lo;
}

static inline uint merge_path_local(const threadgroup uint* keys_shared, uint a_count, uint b_start,
                                    uint b_count, uint diag) {
    uint lo = (diag > b_count) ? (diag - b_count) : 0u;
    uint hi = u32min(diag, a_count);
    while (lo < hi) {
        uint mid = (lo + hi) >> 1;
        uint a_key = keys_shared[mid + 1u];
        uint b_key = keys_shared[b_start + diag - mid];
        if (a_key <= b_key) lo = mid + 1u; else hi = mid;
    }
    return lo;
}

static inline void balanced_path_local_sentinel(const threadgroup uint* keys_shared, uint a_count, uint b_start,
                                                uint b_count, int diag,
                                                thread uint& out_a_index, thread uint& out_star) {
    uint diag_u = uint(i32max(0, diag));

    if (diag_u == 0u) { out_a_index = 0u; out_star = 0u; return; }
    if (diag_u >= a_count + b_count) { out_a_index = a_count; out_star = 0u; return; }

    uint p = merge_path_local(keys_shared, a_count, b_start, b_count, diag_u);

    uint a_index = p;
    uint b_index = diag_u - p;
    uint star = 0u;

    if (b_index < b_count) {
        uint x = keys_shared[b_start + b_index + 1u];
        uint a_start_pos = lower_bound_local_a(keys_shared, a_index, x);
        uint b_start_pos = lower_bound_local_b(keys_shared, b_start, b_index, x);

        uint a_run = a_index - a_start_pos;
        uint b_run = b_index - b_start_pos;
        uint x_count = a_run + b_run;
        uint b_advance = u32max(x_count >> 1, x_count - a_run);
        uint b_end_hint = u32min(b_count, b_start_pos + b_advance + 1u);
        b_end_hint = u32max(b_end_hint, u32min(b_count, b_index + 1u));
        uint b_run_end = upper_bound_local_b(keys_shared, b_start, b_index, b_end_hint, x);
        uint actual_b_run = b_run_end - b_start_pos;
        b_advance = u32min(b_advance, actual_b_run);
        uint a_advance = x_count - b_advance;

        bool round_up = (a_advance == b_advance + 1u) && (b_advance < actual_b_run);
        star = round_up ? 1u : 0u;
        a_index = a_start_pos + a_advance;
    }

    out_a_index = a_index;
    out_star = star;
}

// Serial intersection of one thread's VT merge steps (ModernGPU style)
static inline uint serial_intersection(const threadgroup uint* keys_shared, uint a_begin, uint a_end,
                                       uint b_begin, uint b_end, uint star, uint b_adjust,
                                       bool extended, thread uint* results) {
    uint commit = 0u;
    uint a_idx = a_begin;
    uint b_idx = b_begin;

    int end_diag = int(a_begin) + int(b_begin) + int(VT) - int(star) - int(b_adjust);
    if (!extended) {
        end_diag = i32min(end_diag, int(a_end) + int(b_end));
    }

    const uint min_iterations = VT / 2u;

    uint a_key = keys_shared[a_idx + 1u];
    uint b_key = keys_shared[b_idx + 1u];

    #pragma unroll
    for (uint i = 0u; i < VT; i++) {
        bool test;
        if (extended) {
            test = (i < min_iterations) || (int(a_idx) + int(b_idx) < end_diag);
        } else {
            test = (int(a_idx) + int(b_idx) < end_diag) && (a_idx < a_end) && (b_idx < b_end);
        }

        if (!test) break;

        results[i] = a_key;

        bool pA = a_key < b_key;
        bool pB = b_key < a_key;

        if (pA == pB) {
            commit |= (1u << i);
        }

        a_idx += pB ? 0u : 1u;
        b_idx += pA ? 0u : 1u;

        a_key = keys_shared[a_idx + 1u];
        b_key = keys_shared[b_idx + 1u];
    }

    return commit;
}

// Decoupled Lookback by SIMD group 0: each lane reads one of the 32 nearest predecessors, the
// nearest inclusive one ends the window, and the SIMD group sums the values up to it.
// Returns the exclusive prefix to every lane.
static inline uint simd_lookback(device atomic_uint* state, uint wg_id, uint local_total, uint lane) {
    if (wg_id == 0u) {
        if (lane == 0u) atomic_exchange_explicit(&state[0], pack_state(STATUS_INCLUSIVE, local_total), memory_order_relaxed);
        return 0u;
    }

    if (lane == 0u) {
        atomic_exchange_explicit(&state[wg_id], pack_state(STATUS_PARTIAL, local_total), memory_order_relaxed);
    }

    uint running_sum = 0u;
    int window = int(wg_id) - 1;

    while (true) {
        int idx = window - int(lane);
        uint pred = pack_state(STATUS_INCLUSIVE, 0u);
        if (idx >= 0) {
            do {
                pred = atomic_fetch_add_explicit(&state[uint(idx)], 0u, memory_order_relaxed);
            } while (unpack_flag(pred) == STATUS_NOT_READY);
        }

        uint inclusive = simd_mask(unpack_flag(pred) == STATUS_INCLUSIVE);
        uint stop = inclusive ? ctz(inclusive) : (WS - 1u);
        uint value = (lane <= stop) ? unpack_value(pred) : 0u;

        for (uint offset = WS / 2u; offset > 0u; offset >>= 1)
            value += simd_shuffle_xor(value, ushort(offset));

        running_sum += value;
        if (inclusive != 0u) break;
        window -= int(WS);
    }

    if (lane == 0u) {
        atomic_exchange_explicit(&state[wg_id], pack_state(STATUS_INCLUSIVE, running_sum + local_total), memory_order_relaxed);
    }
    return running_sum;
}

// ============================================================================
// Kernel 2: intersection with Decoupled Lookback. Dispatch num_wg threadgroups of NT threads.
// s: a0, b0, a_count, b_count, b_start, extended, bit0, exclusive prefix
// ============================================================================
template <uint NT>
static inline void lookback_body(device const uint* A, device const uint* B, device const uint* dpi,
                                 device atomic_uint* state, device uint* output, device atomic_uint* total_count,
                                 uint a_length, uint b_length, uint num_wg_total,
                                 threadgroup uint* keys_shared, threadgroup uint* shared_scan, threadgroup uint* s,
                                 uint tid, uint block, uint wave, uint lane) {
    const uint NWAVES = NT / WS;

    if (block >= num_wg_total) return;

    // Step 1: Read partition boundaries from DPI
    if (tid == 0u) {
        uint bp0 = dpi[block];
        uint bp1 = dpi[block + 1u];

        uint a0 = bp0 & INDEX_MASK;
        uint a1 = bp1 & INDEX_MASK;

        uint bit0 = (bp0 & STAR_MASK) ? 1u : 0u;
        uint bit1 = (bp1 & STAR_MASK) ? 1u : 0u;

        uint b0 = dpi[num_wg_total + 1u + block] + bit0;
        uint b1 = dpi[num_wg_total + 1u + block + 1u] + bit1;

        uint a_count2 = a1 - a0;
        uint b_count2 = b1 - b0;
        uint ext = (a1 < a_length && b1 < b_length) ? 1u : 0u;

        s[0] = a0;
        s[1] = b0;
        s[2] = a_count2;
        s[3] = b_count2;
        s[4] = a_count2 + 2u + ext;
        s[5] = ext;
        s[6] = bit0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint a0 = s[0];
    const uint b0 = s[1];
    const uint a_count2 = s[2];
    const uint b_count2 = s[3];
    const uint b_start = s[4];
    const bool extended = (s[5] != 0u);
    const uint bit0 = s[6];

    // Step 2: Load data into threadgroup memory with sentinels
    const uint a_load_count = a_count2 + (extended ? 1u : 0u);
    const uint b_load_count = b_count2 + (extended ? 1u : 0u);

    if (tid == 0u) {
        keys_shared[0] = NEG_INF;
        keys_shared[a_load_count + 1u] = POS_INF;
        keys_shared[b_start] = NEG_INF;
        keys_shared[b_start + b_load_count + 1u] = POS_INF;
    }

    for (uint i = tid; i < a_load_count; i += NT)
        keys_shared[i + 1u] = A[a0 + i];
    for (uint i = tid; i < b_load_count; i += NT)
        keys_shared[b_start + i + 1u] = B[b0 + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 3: Each thread finds its starting position
    const uint partition_size = a_count2 + b_count2;
    const int diag_start = int(VT * tid) - int(bit0);
    const int diag = i32min(diag_start, int(partition_size));

    uint a0tid, star;
    balanced_path_local_sentinel(keys_shared, a_count2, b_start, b_count2, diag, a0tid, star);

    const int b0tid_true = int(VT * tid) + int(star) - int(a0tid) - int(bit0);
    const uint b_adjust = uint(i32max(0, -b0tid_true));
    const uint b0tid = uint(i32max(0, b0tid_true));

    // Step 4: Serial set intersection
    uint results[VT];
    const uint commit = serial_intersection(keys_shared, a0tid, a_count2, b_start + b0tid,
                                            b_start + b_count2, star, b_adjust, extended, results);

    // Step 5: Threadgroup exclusive scan: a shuffle scan in every SIMD group, then every SIMD
    // group scans the SIMD-group totals and picks its own prefix.
    const uint local_count = popcount(commit);
    uint x = local_count;
    for (uint offset = 1u; offset < WS; offset <<= 1) {
        uint y = simd_shuffle_up(x, ushort(offset));
        if (lane >= offset) x += y;
    }
    if (lane == WS - 1u) shared_scan[wave] = x;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint w = (lane < NWAVES) ? shared_scan[lane] : 0u;
    for (uint offset = 1u; offset < WS; offset <<= 1) {
        uint y = simd_shuffle_up(w, ushort(offset));
        if (lane >= offset) w += y;
    }
    const uint before = simd_shuffle(w, ushort(wave ? wave - 1u : 0u));
    const uint wg_total = simd_shuffle(w, ushort(NWAVES - 1u));
    const uint local_offset = (wave ? before : 0u) + x - local_count;

    // Step 6: Decoupled Lookback by SIMD group 0
    if (tid < WS) {
        uint prefix = simd_lookback(state, block, wg_total, tid);
        if (tid == 0u) {
            s[7] = prefix;
            if (block == num_wg_total - 1u) {
                atomic_exchange_explicit(&total_count[0], prefix + wg_total, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 7: Compact the results in threadgroup memory, then write them contiguously.
    // Every thread finished reading keys_shared before the barriers of Steps 5 and 6.
    uint pos = local_offset;
    #pragma unroll
    for (uint i = 0u; i < VT; i++) {
        if (commit & (1u << i)) {
            keys_shared[pos++] = results[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tile_prefix = s[7];
    for (uint i = tid; i < wg_total; i += NT)
        output[tile_prefix + i] = keys_shared[i];
}

#define LOOKBACK_KERNEL(NAME, NT_)                                                                \
kernel void NAME(device const uint* A          [[buffer(0)]],                                     \
                 device const uint* B          [[buffer(1)]],                                     \
                 device const uint* dpi        [[buffer(2)]],                                     \
                 device atomic_uint* state     [[buffer(3)]],                                     \
                 device uint* output           [[buffer(4)]],                                     \
                 device atomic_uint* total_count [[buffer(5)]],                                   \
                 constant uint& a_length       [[buffer(6)]],                                     \
                 constant uint& b_length       [[buffer(7)]],                                     \
                 constant uint& num_wg_total   [[buffer(8)]],                                     \
                 uint tid   [[thread_position_in_threadgroup]],                                   \
                 uint block [[threadgroup_position_in_grid]],                                     \
                 uint wave  [[simdgroup_index_in_threadgroup]],                                   \
                 uint lane  [[thread_index_in_simdgroup]]) {                                      \
    threadgroup uint keys_shared[NT_ * VT + VT + 6u];                                             \
    threadgroup uint shared_scan[NT_ / WS];                                                       \
    threadgroup uint s[8];                                                                        \
    lookback_body<NT_>(A, B, dpi, state, output, total_count, a_length, b_length, num_wg_total,   \
                       keys_shared, shared_scan, s, tid, block, wave, lane);                      \
}
LOOKBACK_KERNEL(lookback_512, 512u)
LOOKBACK_KERNEL(lookback_256, 256u)

// ============================================================================
// GPU preheat: unrelated integer work (src/gpu_preheat.wgsl). Dispatch n / 256 threadgroups of 256.
// ============================================================================
kernel void preheat(device uint* data   [[buffer(0)]],
                    constant uint& n    [[buffer(1)]],
                    uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    uint x = data[i];
    for (int k = 0; k < 16; k++) x = x * 1664525u + 1013904223u;
    data[i] = x;
}
