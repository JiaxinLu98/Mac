// ============================================================================
// Unified Set Availability - Decoupled Lookback - BATCHED FULL OUTPUT
//
// Variant of batched lookback that writes BOTH per-pair counts AND
// intersection elements to output buffers. Used by ECLAT where
// tidsets must stay on GPU for the next level.
//
// COMPACT METADATA: pair-level fields come from pairInfo (8 u32 per pair, same
// layout as balanced_path_batched_pairinfo.wgsl); each workgroup only stores
// its pair id. keysA/keysB are the tidsets' own buffers (read in place).
//
// Output elements are written to a flat output[] array using global
// prefix sum offsets. Per-pair counts go to pairCounts[pairId].
//
// Tile: NT = 512 invocations per workgroup, VT = 15 values per invocation, NV = 7680 keys,
// the tile of the single-pair Lookback kernel
// (balanced_path/common/not_by_key/set_availability_decoupled_lookback.wgsl), whose Steps 2 to 5
// and lookback this kernel shares. The host sets NT to 256 where the device limits require it,
// and gives the batched DPI shader this NV. Subgroups are taken to hold consecutive invocations.
// ============================================================================

enable subgroups;

// ECLAT intersects only: the serial set operation below is compiled for OP_MODE 0.
const OP_MODE: u32 = 0u;

// ============================================================================
// Bindings (8 storage + 1 uniform)
// ============================================================================
@group(0) @binding(0) var<storage, read> keysA: array<u32>;
@group(0) @binding(1) var<storage, read> keysB: array<u32>;
@group(0) @binding(2) var<storage, read> dpi: array<u32>;
@group(0) @binding(3) var<storage, read_write> state: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> pairCounts: array<u32>;
@group(0) @binding(5) var<storage, read_write> output: array<u32>;
@group(0) @binding(6) var<storage, read> pairInfo: array<u32>;
@group(0) @binding(7) var<storage, read> pairIdPerWg: array<u32>;
@group(0) @binding(8) var<uniform> totalWg_uniform: u32;

// ============================================================================
// Constants
// ============================================================================
const NT: u32 = 512u;           // Invocations per workgroup (the host may replace it by 256u)
const VT: u32 = 15u;            // Values per invocation (the unrolled code below assumes 15)
const NV: u32 = NT * VT;        // Keys per workgroup = 7680

// Keys of A and B with their four sentinels, and the slack the serial merge may read past them.
const KEYS_SIZE: u32 = NV + VT + 6u;
// Subgroup totals of the workgroup scan: NT / subgroup size of them, for subgroups of 4 or more.
const SCAN_SLOTS: u32 = NT / 4u;

const STAR_MASK: u32 = 0x80000000u;
const INDEX_MASK: u32 = 0x7FFFFFFFu;
const MAX_DISPATCH_X: u32 = 65535u;
const PAIR_INFO_STRIDE: u32 = 8u;  // same as batched DPI shader

// Decoupled Lookback state flags
const STATUS_NOT_READY: u32 = 0u;
const STATUS_PARTIAL: u32 = 1u;
const STATUS_INCLUSIVE: u32 = 2u;

// State encoding: bits 31-30 = flag, bits 29-0 = value
const STATUS_SHIFT: u32 = 30u;
const VALUE_MASK: u32 = 0x3FFFFFFFu;

// Sentinel values
const POS_INF: u32 = 0xFFFFFFFFu;
const NEG_INF: u32 = 0u;

// ============================================================================
// Workgroup Memory Layout with Sentinels
// ============================================================================
// keys_shared: A data + B data with sentinel slots
//   keys_shared[0]                               = NEG_INF (A leading sentinel)
//   keys_shared[1 .. a_count+1)                  = A data (offset +1)
//   keys_shared[a_count+1]                       = POS_INF (A trailing sentinel)
//   keys_shared[b_start]                         = NEG_INF (B leading sentinel)
//   keys_shared[b_start+1 .. b_start+b_count+1)  = B data (offset +1)
//   keys_shared[b_start+b_count+1]               = POS_INF (B trailing sentinel)
// After the merge, keys_shared[0 .. wg_total) holds the workgroup's compacted results.
var<workgroup> keys_shared: array<u32, KEYS_SIZE>;

// Workgroup-level variables
var<workgroup> wg_a0: u32;
var<workgroup> wg_b0: u32;
var<workgroup> wg_a_count: u32;
var<workgroup> wg_b_count: u32;
var<workgroup> wg_b_start: u32;
var<workgroup> wg_extended: bool;
var<workgroup> wg_bit0: u32;

var<workgroup> shared_scan: array<u32, SCAN_SLOTS>;
var<workgroup> wg_exclusive_prefix: u32;
// Result of one lookback round, double-buffered by round parity:
// x = sum of the window up to the nearest inclusive predecessor, y = 1 if one was found.
var<workgroup> wg_lookback_round: array<vec2<u32>, 2>;

// Pair info of this workgroup
var<workgroup> wg_pairAStart: u32;
var<workgroup> wg_pairALen: u32;
var<workgroup> wg_pairBStart: u32;
var<workgroup> wg_pairBLen: u32;
var<workgroup> wg_localWgIdx: u32;
var<workgroup> wg_pairNumWg: u32;
var<workgroup> wg_globalWgOffset: u32;
var<workgroup> wg_dpiOffset: u32;
var<workgroup> wg_pairOutOffset: u32;

// ============================================================================
// State Pack/Unpack Functions
// ============================================================================
fn pack_state(flag: u32, value: u32) -> u32 {
    return (flag << STATUS_SHIFT) | (value & VALUE_MASK);
}

fn unpack_flag(packed: u32) -> u32 {
    return packed >> STATUS_SHIFT;
}

fn unpack_value(packed: u32) -> u32 {
    return packed & VALUE_MASK;
}

// ============================================================================
// Helper: Convert 2D workgroup_id to 1D index
// ============================================================================
fn get_workgroup_index(wg_id: vec3<u32>) -> u32 {
    return wg_id.x + wg_id.y * MAX_DISPATCH_X;
}

// Lowest set lane of a subgroupBallot result (subgroups of up to 128), or sg_sz if none.
fn ballot_find_first(ballot: vec4<u32>, sg_sz: u32) -> u32 {
    if (ballot.x != 0u) {
        return countTrailingZeros(ballot.x);
    }
    if (sg_sz > 32u && ballot.y != 0u) {
        return 32u + countTrailingZeros(ballot.y);
    }
    if (sg_sz > 64u && ballot.z != 0u) {
        return 64u + countTrailingZeros(ballot.z);
    }
    if (sg_sz > 96u && ballot.w != 0u) {
        return 96u + countTrailingZeros(ballot.w);
    }
    return sg_sz;
}

// ============================================================================
// DeviceLoad2ToShared: Cooperative loading with sentinels
// Data is offset by +1 to make room for leading sentinel.
// VT = 15 conditional loads per array at stride NT, unrolled.
// ============================================================================
fn device_load_2_to_shared(
    tid: u32,
    a_global_offset: u32,
    a_load_count: u32,
    b_global_offset: u32,
    b_load_count: u32,
    b_shared_start: u32
) {
    // Write sentinels (only invocation 0)
    if (tid == 0u) {
        keys_shared[0] = NEG_INF;                        // A leading sentinel
        keys_shared[a_load_count + 1u] = POS_INF;        // A trailing sentinel
        keys_shared[b_shared_start] = NEG_INF;           // B leading sentinel
        keys_shared[b_shared_start + b_load_count + 1u] = POS_INF;  // B trailing sentinel
    }

    // Load A elements, with +1 offset for the sentinel
    if (tid < a_load_count) { keys_shared[tid + 1u] = keysA[a_global_offset + tid]; }
    if (tid + NT < a_load_count) { keys_shared[tid + NT + 1u] = keysA[a_global_offset + tid + NT]; }
    if (tid + 2u * NT < a_load_count) { keys_shared[tid + 2u * NT + 1u] = keysA[a_global_offset + tid + 2u * NT]; }
    if (tid + 3u * NT < a_load_count) { keys_shared[tid + 3u * NT + 1u] = keysA[a_global_offset + tid + 3u * NT]; }
    if (tid + 4u * NT < a_load_count) { keys_shared[tid + 4u * NT + 1u] = keysA[a_global_offset + tid + 4u * NT]; }
    if (tid + 5u * NT < a_load_count) { keys_shared[tid + 5u * NT + 1u] = keysA[a_global_offset + tid + 5u * NT]; }
    if (tid + 6u * NT < a_load_count) { keys_shared[tid + 6u * NT + 1u] = keysA[a_global_offset + tid + 6u * NT]; }
    if (tid + 7u * NT < a_load_count) { keys_shared[tid + 7u * NT + 1u] = keysA[a_global_offset + tid + 7u * NT]; }
    if (tid + 8u * NT < a_load_count) { keys_shared[tid + 8u * NT + 1u] = keysA[a_global_offset + tid + 8u * NT]; }
    if (tid + 9u * NT < a_load_count) { keys_shared[tid + 9u * NT + 1u] = keysA[a_global_offset + tid + 9u * NT]; }
    if (tid + 10u * NT < a_load_count) { keys_shared[tid + 10u * NT + 1u] = keysA[a_global_offset + tid + 10u * NT]; }
    if (tid + 11u * NT < a_load_count) { keys_shared[tid + 11u * NT + 1u] = keysA[a_global_offset + tid + 11u * NT]; }
    if (tid + 12u * NT < a_load_count) { keys_shared[tid + 12u * NT + 1u] = keysA[a_global_offset + tid + 12u * NT]; }
    if (tid + 13u * NT < a_load_count) { keys_shared[tid + 13u * NT + 1u] = keysA[a_global_offset + tid + 13u * NT]; }
    if (tid + 14u * NT < a_load_count) { keys_shared[tid + 14u * NT + 1u] = keysA[a_global_offset + tid + 14u * NT]; }

    // Load B elements, with +1 offset for the sentinel
    if (tid < b_load_count) { keys_shared[b_shared_start + tid + 1u] = keysB[b_global_offset + tid]; }
    if (tid + NT < b_load_count) { keys_shared[b_shared_start + tid + NT + 1u] = keysB[b_global_offset + tid + NT]; }
    if (tid + 2u * NT < b_load_count) { keys_shared[b_shared_start + tid + 2u * NT + 1u] = keysB[b_global_offset + tid + 2u * NT]; }
    if (tid + 3u * NT < b_load_count) { keys_shared[b_shared_start + tid + 3u * NT + 1u] = keysB[b_global_offset + tid + 3u * NT]; }
    if (tid + 4u * NT < b_load_count) { keys_shared[b_shared_start + tid + 4u * NT + 1u] = keysB[b_global_offset + tid + 4u * NT]; }
    if (tid + 5u * NT < b_load_count) { keys_shared[b_shared_start + tid + 5u * NT + 1u] = keysB[b_global_offset + tid + 5u * NT]; }
    if (tid + 6u * NT < b_load_count) { keys_shared[b_shared_start + tid + 6u * NT + 1u] = keysB[b_global_offset + tid + 6u * NT]; }
    if (tid + 7u * NT < b_load_count) { keys_shared[b_shared_start + tid + 7u * NT + 1u] = keysB[b_global_offset + tid + 7u * NT]; }
    if (tid + 8u * NT < b_load_count) { keys_shared[b_shared_start + tid + 8u * NT + 1u] = keysB[b_global_offset + tid + 8u * NT]; }
    if (tid + 9u * NT < b_load_count) { keys_shared[b_shared_start + tid + 9u * NT + 1u] = keysB[b_global_offset + tid + 9u * NT]; }
    if (tid + 10u * NT < b_load_count) { keys_shared[b_shared_start + tid + 10u * NT + 1u] = keysB[b_global_offset + tid + 10u * NT]; }
    if (tid + 11u * NT < b_load_count) { keys_shared[b_shared_start + tid + 11u * NT + 1u] = keysB[b_global_offset + tid + 11u * NT]; }
    if (tid + 12u * NT < b_load_count) { keys_shared[b_shared_start + tid + 12u * NT + 1u] = keysB[b_global_offset + tid + 12u * NT]; }
    if (tid + 13u * NT < b_load_count) { keys_shared[b_shared_start + tid + 13u * NT + 1u] = keysB[b_global_offset + tid + 13u * NT]; }
    if (tid + 14u * NT < b_load_count) { keys_shared[b_shared_start + tid + 14u * NT + 1u] = keysB[b_global_offset + tid + 14u * NT]; }
}

// ============================================================================
// Local Balanced Path - Binary Search with Sentinel Offset
// Physical indices are +1 from logical indices.
// ============================================================================

// Standard lower_bound for A in workgroup memory (with sentinel offset)
fn lower_bound_local_a(end_exclusive: u32, key: u32) -> u32 {
    var lo: u32 = 0u;
    var hi: u32 = end_exclusive;
    while (lo < hi) {
        let mid = (lo + hi) >> 1u;
        if (keys_shared[mid + 1u] < key) { lo = mid + 1u; } else { hi = mid; }
    }
    return lo;
}

// Standard lower_bound for B in workgroup memory (with sentinel offset)
fn lower_bound_local_b(b_start: u32, end_exclusive: u32, key: u32) -> u32 {
    var lo: u32 = 0u;
    var hi: u32 = end_exclusive;
    while (lo < hi) {
        let mid = (lo + hi) >> 1u;
        if (keys_shared[b_start + mid + 1u] < key) { lo = mid + 1u; } else { hi = mid; }
    }
    return lo;
}

// Upper_bound for B in workgroup memory (with sentinel offset)
fn upper_bound_local_b(b_start: u32, range_begin: u32, range_end: u32, key: u32) -> u32 {
    var lo: u32 = range_begin;
    var hi: u32 = range_end;
    while (lo < hi) {
        let mid = (lo + hi) >> 1u;
        if (keys_shared[b_start + mid + 1u] <= key) { lo = mid + 1u; } else { hi = mid; }
    }
    return lo;
}

// Basic MergePath search in workgroup memory (with sentinel offset)
fn merge_path_local(a_count: u32, b_start: u32, b_count: u32, diag: u32) -> u32 {
    var lo: u32 = select(0u, diag - b_count, diag > b_count);
    var hi: u32 = min(diag, a_count);
    while (lo < hi) {
        let mid = (lo + hi) >> 1u;
        let a_key = keys_shared[mid + 1u];
        let b_key = keys_shared[b_start + diag - mid];
        if (a_key <= b_key) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

// Complete Balanced Path with adjustment (with sentinel offset)
fn balanced_path_local(a_count: u32, b_start: u32, b_count: u32, diag: i32) -> vec2<u32> {
    let diag_u = u32(max(0, diag));

    if (diag_u == 0u) {
        return vec2<u32>(0u, 0u);
    }
    if (diag_u >= a_count + b_count) {
        return vec2<u32>(a_count, 0u);
    }

    let p = merge_path_local(a_count, b_start, b_count, diag_u);

    var a_index = p;
    var b_index = diag_u - p;
    var star: u32 = 0u;

    if (b_index < b_count) {
        let x = keys_shared[b_start + b_index + 1u];
        let a_start = lower_bound_local_a(a_index, x);
        let b_start_run = lower_bound_local_b(b_start, b_index, x);
        let a_run = a_index - a_start;
        let b_run = b_index - b_start_run;
        let x_count = a_run + b_run;
        var b_advance = max(x_count >> 1u, x_count - a_run);
        var b_end_hint = min(b_count, b_start_run + b_advance + 1u);
        b_end_hint = max(b_end_hint, min(b_count, b_index + 1u));
        let b_run_end = upper_bound_local_b(b_start, b_index, b_end_hint, x);
        let actual_b_run = b_run_end - b_start_run;
        b_advance = min(b_advance, actual_b_run);
        let a_advance = x_count - b_advance;

        let round_up = (a_advance == b_advance + 1u) && (b_advance < actual_b_run);
        star = select(0u, 1u, round_up);

        a_index = a_start + a_advance;
    }

    return vec2<u32>(a_index, star);
}

// ============================================================================
// Serial Set Operation (ModernGPU Style) - with sentinel offset
//
// Unified serial function supporting all 4 set operations via OP_MODE.
// Branchless select() for pointer advancement + pre-fetch pattern.
// Physical indices are +1 from logical indices.
//
// OP_MODE commit conditions:
//   0 (intersection): pA == pB  (both false → A == B → emit)
//   1 (difference):   pA        (A < B → emit A, not in B)
//   2 (union):        true      (always emit)
//   3 (sym_diff):     pA != pB  (exactly one true -> emit)
//
// OP_MODE result values:
//   0,1 (intersection, difference): always a_key
//   2,3 (union, sym_difference):    select(a_key, b_key, pB)
// ============================================================================
fn serial_set_operation(
    a_begin: u32,
    a_end: u32,
    b_begin: u32,
    b_end: u32,
    star: u32,
    b_adjust: u32,
    extended: bool,
    results: ptr<function, array<u32, VT>>
) -> u32 {
    var commit: u32 = 0u;
    var a_idx = a_begin;
    var b_idx = b_begin;

    // ModernGPU: end = aBegin + bBegin + VT - star
    var end_diag = i32(a_begin) + i32(b_begin) + i32(VT) - i32(star) - i32(b_adjust);
    if (!extended) {
        end_diag = min(end_diag, i32(a_end) + i32(b_end));
    }

    let min_iterations = VT / 2u;

    // Pre-fetch first keys (physical indices have +1 offset)
    var a_key = keys_shared[a_idx + 1u];
    var b_key = keys_shared[b_idx + 1u];

    for (var i: u32 = 0u; i < VT; i++) {
        // ModernGPU termination condition
        var test: bool;
        if (extended) {
            test = (i < min_iterations) || (i32(a_idx) + i32(b_idx) < end_diag);
        } else {
            test = (i32(a_idx) + i32(b_idx) < end_diag);
        }

        if (!test) {
            break;
        }

        let pA = a_key < b_key;
        let pB = b_key < a_key;

        // ============ OP_MODE: result value ============
        if (OP_MODE <= 1u) {
            // intersection, difference: always output A
            (*results)[i] = a_key;
        } else {
            // union, sym_difference: output B when B < A
            (*results)[i] = select(a_key, b_key, pB);
        }

        // ============ OP_MODE: commit condition ============
        var do_emit: bool;
        if (OP_MODE == 0u) {
            do_emit = (pA == pB);           // intersection: both equal
        } else if (OP_MODE == 1u) {
            do_emit = pA;                    // difference: A < B
        } else if (OP_MODE == 2u) {
            do_emit = true;                  // union: always emit
        } else {
            do_emit = (pA != pB);            // sym_difference: exactly one
        }
        if (do_emit) {
            commit |= (1u << i);
        }

        // Branchless pointer advancement using select()
        a_idx += select(0u, 1u, !pB);
        b_idx += select(0u, 1u, !pA);

        // Pre-fetch next keys (with +1 physical offset)
        a_key = select(a_key, keys_shared[a_idx + 1u], !pB);
        b_key = select(b_key, keys_shared[b_idx + 1u], !pA);
    }

    return commit;
}

// ============================================================================
// Workgroup Exclusive Scan with Total
//
// subgroupInclusiveAdd within every subgroup, then every subgroup scans the NT / sg_size
// subgroup totals and picks its own prefix. One subgroup operation covers the totals when
// there are at most sg_size of them (subgroups of 32 or more for NT = 512). With smaller
// subgroups every invocation sums the totals in workgroup memory instead.
// Returns (exclusive offset, total).
// ============================================================================
fn workgroup_exclusive_scan_with_total(tid: u32, value: u32, sg_lane: u32, sg_size: u32) -> vec2<u32> {
    let inclusive = subgroupInclusiveAdd(value);
    let sg_id = tid / sg_size;
    let num_sg = NT / sg_size;
    if (sg_lane == sg_size - 1u) {
        shared_scan[sg_id] = inclusive;
    }
    workgroupBarrier();

    let w = select(0u, shared_scan[min(sg_lane, num_sg - 1u)], sg_lane < num_sg);
    let w_inclusive = subgroupInclusiveAdd(w);
    let before = subgroupShuffle(w_inclusive, max(sg_id, 1u) - 1u);
    var total = subgroupShuffle(w_inclusive, num_sg - 1u);
    var sg_prefix = select(before, 0u, sg_id == 0u);

    if (num_sg > sg_size) {
        sg_prefix = 0u;
        total = 0u;
        for (var j: u32 = 0u; j < num_sg; j++) {
            let t = shared_scan[j];
            sg_prefix += select(0u, t, j < sg_id);
            total += t;
        }
    }
    return vec2<u32>(sg_prefix + inclusive - value, total);
}

// ============================================================================
// Decoupled Lookback within a pair: exclusive prefix of the pair's workgroup stateIdx,
// which is not the pair's first workgroup (globalWgOffset)
//
// In each round, lane i of subgroup 0 reads predecessor stateIdx - 1 - i (minus the rounds
// before). The pair's first workgroup stores an inclusive value, so the nearest inclusive
// predecessor is never before globalWgOffset, and lanes past it read nothing. The subgroup sums
// the values up to it. Called by every invocation, so that the subgroup operations and the
// round's workgroupUniformLoad are in uniform control flow.
// ============================================================================
fn decoupled_lookback_batched(stateIdx: u32, globalWgOffset: u32, local_total: u32, tid: u32, sg_lane: u32, sg_size: u32) -> u32 {
    if (tid == 0u) {
        atomicStore(&state[stateIdx], pack_state(STATUS_PARTIAL, local_total));
    }

    var running_sum: u32 = 0u;
    var window: i32 = i32(stateIdx) - 1;
    var round: u32 = 0u;

    loop {
        var pred = pack_state(STATUS_INCLUSIVE, 0u);
        let idx = window - i32(sg_lane);
        if (tid < sg_size && idx >= i32(globalWgOffset)) {
            loop {
                pred = atomicLoad(&state[u32(idx)]);
                if (unpack_flag(pred) != STATUS_NOT_READY) {
                    break;
                }
            }
        }

        let ballot = subgroupBallot(unpack_flag(pred) == STATUS_INCLUSIVE);
        let first = ballot_find_first(ballot, sg_size);
        let value = select(0u, unpack_value(pred), sg_lane <= first);
        let sum = subgroupAdd(value);

        let slot = round & 1u;
        if (tid == 0u) {
            wg_lookback_round[slot] = vec2<u32>(sum, select(0u, 1u, first < sg_size));
        }
        let result = workgroupUniformLoad(&wg_lookback_round[slot]);
        running_sum += result.x;
        if (result.y != 0u) {
            break;
        }
        window -= i32(sg_size);
        round += 1u;
    }

    if (tid == 0u) {
        atomicStore(&state[stateIdx], pack_state(STATUS_INCLUSIVE, running_sum + local_total));
    }
    return running_sum;
}

// ============================================================================
// Main Kernel
// ============================================================================
@compute @workgroup_size(NT)
fn decoupled_lookback_batched_kernel(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(subgroup_invocation_id) sg_lane: u32,
    @builtin(subgroup_size) sg_size: u32
) {
    let tid = local_id.x;
    let block = get_workgroup_index(wg_id);
    let totalWg = totalWg_uniform;

    if (block >= totalWg) { return; }

    // ========================================================================
    // Step 0: Load pair info from pairInfo (thread 0)
    // ========================================================================
    if (tid == 0u) {
        let infoBase = pairIdPerWg[block] * PAIR_INFO_STRIDE;
        wg_pairAStart     = pairInfo[infoBase + 0u];
        wg_pairALen       = pairInfo[infoBase + 1u];
        wg_pairBStart     = pairInfo[infoBase + 2u];
        wg_pairBLen       = pairInfo[infoBase + 3u];
        wg_pairNumWg      = pairInfo[infoBase + 4u];
        wg_globalWgOffset = pairInfo[infoBase + 5u];
        wg_localWgIdx     = block - wg_globalWgOffset;
        wg_dpiOffset      = pairInfo[infoBase + 6u];
        wg_pairOutOffset  = pairInfo[infoBase + 7u];
    }
    // The pair's workgroup index is read with workgroupUniformLoad, so that the lookback
    // below, which uses subgroup operations, runs in uniform control flow.
    let localWgIdx = workgroupUniformLoad(&wg_localWgIdx);

    let pairAStart     = wg_pairAStart;
    let pairALen       = wg_pairALen;
    let pairBStart     = wg_pairBStart;
    let pairBLen       = wg_pairBLen;
    let pairNumWg      = wg_pairNumWg;
    let globalWgOffset = wg_globalWgOffset;
    let dpiOff         = wg_dpiOffset;

    // ========================================================================
    // Step 1: Read partition boundaries from DPI (pair-local addressing)
    // ========================================================================
    if (tid == 0u) {
        // DPI layout for this pair:
        //   A indices: dpi[dpiOff + 0 .. dpiOff + pairNumWg]
        //   B indices: dpi[dpiOff + pairNumWg + 1 .. dpiOff + 2*pairNumWg + 1]
        let bp0 = dpi[dpiOff + localWgIdx];
        let bp1 = dpi[dpiOff + localWgIdx + 1u];

        let a0 = bp0 & INDEX_MASK;
        let a1 = bp1 & INDEX_MASK;

        let bit0 = select(0u, 1u, (bp0 & STAR_MASK) != 0u);
        let bit1 = select(0u, 1u, (bp1 & STAR_MASK) != 0u);

        let b0 = dpi[dpiOff + pairNumWg + 1u + localWgIdx] + bit0;
        let b1 = dpi[dpiOff + pairNumWg + 1u + localWgIdx + 1u] + bit1;

        let a_count2 = a1 - a0;
        let b_count2 = b1 - b0;
        let extended = (a1 < pairALen) && (b1 < pairBLen);
        let b_start = a_count2 + 2u + select(0u, 1u, extended);

        wg_a0 = a0;
        wg_b0 = b0;
        wg_a_count = a_count2;
        wg_b_count = b_count2;
        wg_b_start = b_start;
        wg_extended = extended;
        wg_bit0 = bit0;
    }
    workgroupBarrier();

    let a0 = wg_a0;
    let b0 = wg_b0;
    let a_count2 = wg_a_count;
    let b_count2 = wg_b_count;
    let b_start = wg_b_start;
    let extended = wg_extended;
    let bit0 = wg_bit0;

    // ========================================================================
    // Step 2: Load data into workgroup memory with sentinels
    // ========================================================================
    let a_load_count = a_count2 + select(0u, 1u, extended);
    let b_load_count = b_count2 + select(0u, 1u, extended);

    // Global offsets into keysA/keysB
    device_load_2_to_shared(tid, pairAStart + a0, a_load_count, pairBStart + b0, b_load_count, b_start);
    workgroupBarrier();

    // ========================================================================
    // Step 3: Each invocation finds its starting position using Local BalancedPath
    // ========================================================================
    let partition_size = a_count2 + b_count2;
    let diag_start = i32(VT * tid) - i32(bit0);
    let diag = min(diag_start, i32(partition_size));

    let bp = balanced_path_local(a_count2, b_start, b_count2, diag);

    let a0tid = bp.x;
    let star = bp.y;
    let b0tid_true = i32(VT * tid) + i32(star) - i32(a0tid) - i32(bit0);
    let b_adjust = u32(max(0, -b0tid_true));
    let b0tid = u32(max(0, b0tid_true));

    // ========================================================================
    // Step 4: Serial set operation
    // ========================================================================
    var results: array<u32, VT>;

    let commit = serial_set_operation(
        a0tid,
        a_count2,
        b_start + b0tid,
        b_start + b_count2,
        star,
        b_adjust,
        extended,
        &results
    );

    // ========================================================================
    // Step 5: Workgroup-level exclusive scan to get local offsets and total
    // ========================================================================
    let local_count = countOneBits(commit);
    let scan = workgroup_exclusive_scan_with_total(tid, local_count, sg_lane, sg_size);
    let local_offset = scan.x;
    let wg_total = scan.y;

    // ========================================================================
    // Step 6: Decoupled Lookback (pair-bounded)
    // ========================================================================
    let myStateIdx = globalWgOffset + localWgIdx;

    if (localWgIdx == 0u) {
        if (tid == 0u) {
            // First workgroup in this pair
            atomicStore(&state[myStateIdx], pack_state(STATUS_INCLUSIVE, wg_total));
            wg_exclusive_prefix = 0u;
            if (pairNumWg == 1u) {
                pairCounts[pairIdPerWg[block]] = wg_total;
            }
        }
    } else {
        let prefix = decoupled_lookback_batched(myStateIdx, globalWgOffset, wg_total, tid, sg_lane, sg_size);
        if (tid == 0u) {
            wg_exclusive_prefix = prefix;
            // Last workgroup of this pair: write count to per-pair output
            if (localWgIdx == pairNumWg - 1u) {
                pairCounts[pairIdPerWg[block]] = prefix + wg_total;
            }
        }
    }
    workgroupBarrier();

    // ========================================================================
    // Step 7: Compact the results in workgroup memory, then write them contiguously
    // at the pair's output region (pairOutOffset) plus the workgroup's prefix.
    // Every invocation finished reading keys_shared before the barriers of Steps 5 and 6.
    // ========================================================================
    var pos = local_offset;
    if ((commit & 0x0001u) != 0u) { keys_shared[pos] = results[0]; pos++; }
    if ((commit & 0x0002u) != 0u) { keys_shared[pos] = results[1]; pos++; }
    if ((commit & 0x0004u) != 0u) { keys_shared[pos] = results[2]; pos++; }
    if ((commit & 0x0008u) != 0u) { keys_shared[pos] = results[3]; pos++; }
    if ((commit & 0x0010u) != 0u) { keys_shared[pos] = results[4]; pos++; }
    if ((commit & 0x0020u) != 0u) { keys_shared[pos] = results[5]; pos++; }
    if ((commit & 0x0040u) != 0u) { keys_shared[pos] = results[6]; pos++; }
    if ((commit & 0x0080u) != 0u) { keys_shared[pos] = results[7]; pos++; }
    if ((commit & 0x0100u) != 0u) { keys_shared[pos] = results[8]; pos++; }
    if ((commit & 0x0200u) != 0u) { keys_shared[pos] = results[9]; pos++; }
    if ((commit & 0x0400u) != 0u) { keys_shared[pos] = results[10]; pos++; }
    if ((commit & 0x0800u) != 0u) { keys_shared[pos] = results[11]; pos++; }
    if ((commit & 0x1000u) != 0u) { keys_shared[pos] = results[12]; pos++; }
    if ((commit & 0x2000u) != 0u) { keys_shared[pos] = results[13]; pos++; }
    if ((commit & 0x4000u) != 0u) { keys_shared[pos] = results[14]; pos++; }
    workgroupBarrier();

    let tile_prefix = wg_pairOutOffset + wg_exclusive_prefix;
    for (var i = tid; i < wg_total; i += NT) {
        output[tile_prefix + i] = keys_shared[i];
    }
}
