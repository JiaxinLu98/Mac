// ============================================================================
// Tile ablation (intersection only): the Decoupled Lookback kernel of
// set_availability_decoupled_lookback.wgsl with switches for the steps that
// cuda_2phase_optimized/tile_ablation.cu takes toward Thrust. The host replaces
// the constants below by string substitution, so every variant is its own module:
//   NT, VT          threads per workgroup and values per thread (tile = NT * VT keys)
//   KEYS_SIZE       NT * VT + 18 slots of workgroup memory for the keys and sentinels
//   SCAN_SLOTS      NT for the Hillis-Steele scan, 32 for the subgroup scan
//   COALESCED       false: every thread writes its results straight to the output
//                   true:  results are compacted in workgroup memory, then the
//                          workgroup writes the tile's output contiguously
//   SCAN_KIND       0: Hillis-Steele scan over NT workgroup-memory slots
//                   1: subgroupInclusiveAdd, then every subgroup scans the subgroup totals
//   LOOKBACK_KIND   0: thread 0 reads one predecessor at a time
//                   1: subgroup 0 reads one window of predecessors per round, one per lane
// The host also replaces the BEGIN_UNROLL_* ... END_UNROLL_* blocks by VT unrolled statements,
// as the original kernel writes them, since Tint does not unroll these loops and the D3D12
// compiler then indexes results[] dynamically. With NT 256, VT 12, SCAN_KIND 0,
// LOOKBACK_KIND 0 and COALESCED false it computes the same as the original kernel. WGSL requires subgroup operations in uniform control flow,
// so every invocation calls them and only the results of the relevant lanes are used.
// ============================================================================

enable subgroups;

@group(0) @binding(0) var<storage, read> a: array<u32>;
@group(0) @binding(1) var<storage, read> b: array<u32>;
@group(0) @binding(2) var<storage, read> dpi: array<u32>;
@group(0) @binding(3) var<storage, read_write> state: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> output: array<u32>;
@group(0) @binding(5) var<storage, read_write> total_count: array<atomic<u32>, 1>;
@group(0) @binding(6) var<uniform> a_length: u32;
@group(0) @binding(7) var<uniform> b_length: u32;
@group(0) @binding(8) var<uniform> num_wg_total: u32;

const NT: u32 = 256u;
const VT: u32 = 12u;
const KEYS_SIZE: u32 = 3090u;
const SCAN_SLOTS: u32 = 256u;
const COALESCED: bool = false;
const SCAN_KIND: u32 = 0u;
const LOOKBACK_KIND: u32 = 0u;

const STAR_MASK: u32 = 0x80000000u;
const INDEX_MASK: u32 = 0x7FFFFFFFu;
const MAX_DISPATCH_X: u32 = 65535u;

const STATUS_NOT_READY: u32 = 0u;
const STATUS_PARTIAL: u32 = 1u;
const STATUS_INCLUSIVE: u32 = 2u;
const STATUS_SHIFT: u32 = 30u;
const VALUE_MASK: u32 = 0x3FFFFFFFu;

const POS_INF: u32 = 0xFFFFFFFFu;
const NEG_INF: u32 = 0u;

var<workgroup> keys_shared: array<u32, KEYS_SIZE>;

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

fn pack_state(flag: u32, value: u32) -> u32 {
    return (flag << STATUS_SHIFT) | (value & VALUE_MASK);
}

fn unpack_flag(packed: u32) -> u32 {
    return packed >> STATUS_SHIFT;
}

fn unpack_value(packed: u32) -> u32 {
    return packed & VALUE_MASK;
}

fn get_workgroup_index(wg_id: vec3<u32>) -> u32 {
    return wg_id.x + wg_id.y * MAX_DISPATCH_X;
}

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

// VT conditional loads per array at stride NT, as the unrolled loads of the original kernel.
fn device_load_2_to_shared(
    tid: u32,
    a_global_offset: u32,
    a_load_count: u32,
    b_global_offset: u32,
    b_load_count: u32,
    b_shared_start: u32
) {
    if (tid == 0u) {
        keys_shared[0] = NEG_INF;
        keys_shared[a_load_count + 1u] = POS_INF;
        keys_shared[b_shared_start] = NEG_INF;
        keys_shared[b_shared_start + b_load_count + 1u] = POS_INF;
    }

    // BEGIN_UNROLL_LOAD (the host replaces this block by VT unrolled loads per array)
    for (var k: u32 = 0u; k < VT; k++) {
        let i = tid + k * NT;
        if (i < a_load_count) {
            keys_shared[i + 1u] = a[a_global_offset + i];
        }
    }
    for (var k: u32 = 0u; k < VT; k++) {
        let i = tid + k * NT;
        if (i < b_load_count) {
            keys_shared[b_shared_start + i + 1u] = b[b_global_offset + i];
        }
    }
    // END_UNROLL_LOAD
}

fn lower_bound_local_a(end_exclusive: u32, key: u32) -> u32 {
    var lo: u32 = 0u;
    var hi: u32 = end_exclusive;
    while (lo < hi) {
        let mid = (lo + hi) >> 1u;
        if (keys_shared[mid + 1u] < key) { lo = mid + 1u; } else { hi = mid; }
    }
    return lo;
}

fn lower_bound_local_b(b_start: u32, end_exclusive: u32, key: u32) -> u32 {
    var lo: u32 = 0u;
    var hi: u32 = end_exclusive;
    while (lo < hi) {
        let mid = (lo + hi) >> 1u;
        if (keys_shared[b_start + mid + 1u] < key) { lo = mid + 1u; } else { hi = mid; }
    }
    return lo;
}

fn upper_bound_local_b(b_start: u32, range_begin: u32, range_end: u32, key: u32) -> u32 {
    var lo: u32 = range_begin;
    var hi: u32 = range_end;
    while (lo < hi) {
        let mid = (lo + hi) >> 1u;
        if (keys_shared[b_start + mid + 1u] <= key) { lo = mid + 1u; } else { hi = mid; }
    }
    return lo;
}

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

// The intersection branch of serial_set_operation (OP_MODE 0).
fn serial_set_intersection(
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

    var end_diag = i32(a_begin) + i32(b_begin) + i32(VT) - i32(star) - i32(b_adjust);
    if (!extended) {
        end_diag = min(end_diag, i32(a_end) + i32(b_end));
    }

    let min_iterations = VT / 2u;

    var a_key = keys_shared[a_idx + 1u];
    var b_key = keys_shared[b_idx + 1u];

    for (var i: u32 = 0u; i < VT; i++) {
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

        (*results)[i] = a_key;
        if (pA == pB) {
            commit |= (1u << i);
        }

        a_idx += select(0u, 1u, !pB);
        b_idx += select(0u, 1u, !pA);

        a_key = select(a_key, keys_shared[a_idx + 1u], !pB);
        b_key = select(b_key, keys_shared[b_idx + 1u], !pA);
    }

    return commit;
}

// Hillis-Steele scan over NT workgroup-memory slots. Returns (exclusive offset, total).
fn scan_hillis_steele(tid: u32, value: u32) -> vec2<u32> {
    shared_scan[tid] = value;
    workgroupBarrier();

    for (var offset: u32 = 1u; offset < NT; offset *= 2u) {
        var temp: u32 = 0u;
        if (tid >= offset) {
            temp = shared_scan[tid - offset];
        }
        workgroupBarrier();
        shared_scan[tid] += temp;
        workgroupBarrier();
    }

    // min() keeps the constant index inside SCAN_SLOTS in the variants that do not use this
    // scan (SCAN_SLOTS = 32), where a validator would reject it otherwise.
    let total = shared_scan[min(NT, SCAN_SLOTS) - 1u];
    let exclusive = select(shared_scan[max(tid, 1u) - 1u], 0u, tid == 0u);
    return vec2<u32>(exclusive, total);
}

// Subgroup scan: subgroupInclusiveAdd within each subgroup, then every subgroup scans the
// subgroup totals (NT / sg_size of them, at most sg_size) and picks its own prefix.
// Returns (exclusive offset, total).
fn scan_subgroup(tid: u32, value: u32, sg_lane: u32, sg_size: u32) -> vec2<u32> {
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
    let total = subgroupShuffle(w_inclusive, num_sg - 1u);
    let sg_prefix = select(before, 0u, sg_id == 0u);
    return vec2<u32>(sg_prefix + inclusive - value, total);
}

// Original lookback: thread 0 reads one predecessor at a time. Called by thread 0 only.
fn lookback_serial(wg_id: u32, local_total: u32) -> u32 {
    if (wg_id == 0u) {
        atomicStore(&state[0u], pack_state(STATUS_INCLUSIVE, local_total));
        return 0u;
    }

    atomicStore(&state[wg_id], pack_state(STATUS_PARTIAL, local_total));

    var lookback_id: i32 = i32(wg_id) - 1;
    var running_sum: u32 = 0u;

    while (lookback_id >= 0) {
        var predecessor_state: u32;
        loop {
            predecessor_state = atomicLoad(&state[u32(lookback_id)]);
            if (unpack_flag(predecessor_state) != STATUS_NOT_READY) {
                break;
            }
        }

        running_sum += unpack_value(predecessor_state);
        if (unpack_flag(predecessor_state) == STATUS_INCLUSIVE) {
            break;
        }
        lookback_id -= 1;
    }

    atomicStore(&state[wg_id], pack_state(STATUS_INCLUSIVE, running_sum + local_total));
    return running_sum;
}

// Windowed lookback: in each round, lane i of subgroup 0 reads predecessor wg_id - 1 - i
// (minus the windows before). The nearest inclusive predecessor ends the lookback, and the
// subgroup sums the values up to it. Called by every invocation of a workgroup with
// wg_id > 0, so that the subgroup operations and the round barrier are uniform.
fn lookback_window(wg_id: u32, local_total: u32, tid: u32, sg_lane: u32, sg_size: u32) -> u32 {
    if (tid == 0u) {
        atomicStore(&state[wg_id], pack_state(STATUS_PARTIAL, local_total));
    }

    var running_sum: u32 = 0u;
    var window: i32 = i32(wg_id) - 1;
    var round: u32 = 0u;

    loop {
        var pred = pack_state(STATUS_INCLUSIVE, 0u);
        let idx = window - i32(sg_lane);
        if (tid < sg_size && idx >= 0) {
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
        atomicStore(&state[wg_id], pack_state(STATUS_INCLUSIVE, running_sum + local_total));
    }
    return running_sum;
}

@compute @workgroup_size(NT)
fn decoupled_lookback_kernel(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(subgroup_invocation_id) sg_lane: u32,
    @builtin(subgroup_size) sg_size: u32
) {
    let tid = local_id.x;
    let block = get_workgroup_index(wg_id);

    if (block >= num_wg_total) {
        return;
    }

    // Step 1: Read partition boundaries from DPI (thread 0)
    if (tid == 0u) {
        let bp0 = dpi[block];
        let bp1 = dpi[block + 1u];

        let a0 = bp0 & INDEX_MASK;
        let a1 = bp1 & INDEX_MASK;

        let bit0 = select(0u, 1u, (bp0 & STAR_MASK) != 0u);
        let bit1 = select(0u, 1u, (bp1 & STAR_MASK) != 0u);

        let b0 = dpi[num_wg_total + 1u + block] + bit0;
        let b1 = dpi[num_wg_total + 1u + block + 1u] + bit1;

        let a_count2 = a1 - a0;
        let b_count2 = b1 - b0;
        let extended = (a1 < a_length) && (b1 < b_length);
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

    // Step 2: Load data into workgroup memory with sentinels
    let a_load_count = a_count2 + select(0u, 1u, extended);
    let b_load_count = b_count2 + select(0u, 1u, extended);

    device_load_2_to_shared(tid, a0, a_load_count, b0, b_load_count, b_start);
    workgroupBarrier();

    // Step 3: Each thread finds its starting position
    let partition_size = a_count2 + b_count2;
    let diag_start = i32(VT * tid) - i32(bit0);
    let diag = min(diag_start, i32(partition_size));

    let bp = balanced_path_local(a_count2, b_start, b_count2, diag);

    let a0tid = bp.x;
    let star = bp.y;
    let b0tid_true = i32(VT * tid) + i32(star) - i32(a0tid) - i32(bit0);
    let b_adjust = u32(max(0, -b0tid_true));
    let b0tid = u32(max(0, b0tid_true));

    // Step 4: Serial set intersection
    var results: array<u32, VT>;
    let commit = serial_set_intersection(
        a0tid, a_count2,
        b_start + b0tid, b_start + b_count2,
        star, b_adjust, extended,
        &results
    );

    // Step 5: Workgroup exclusive scan
    let local_count = countOneBits(commit);
    var scan: vec2<u32>;
    if (SCAN_KIND == 0u) {
        scan = scan_hillis_steele(tid, local_count);
    } else {
        scan = scan_subgroup(tid, local_count, sg_lane, sg_size);
    }
    let local_offset = scan.x;
    let wg_total = scan.y;

    // Step 6: Decoupled Lookback
    if (LOOKBACK_KIND == 0u) {
        if (tid == 0u) {
            wg_exclusive_prefix = lookback_serial(block, wg_total);
            if (block == num_wg_total - 1u) {
                atomicStore(&total_count[0], wg_exclusive_prefix + wg_total);
            }
        }
    } else {
        if (block == 0u) {
            if (tid == 0u) {
                atomicStore(&state[0u], pack_state(STATUS_INCLUSIVE, wg_total));
                wg_exclusive_prefix = 0u;
                if (num_wg_total == 1u) {
                    atomicStore(&total_count[0], wg_total);
                }
            }
        } else {
            let prefix = lookback_window(block, wg_total, tid, sg_lane, sg_size);
            if (tid == 0u) {
                wg_exclusive_prefix = prefix;
                if (block == num_wg_total - 1u) {
                    atomicStore(&total_count[0], prefix + wg_total);
                }
            }
        }
    }
    workgroupBarrier();

    // Step 7: Scatter results to output
    let tile_prefix = wg_exclusive_prefix;
    if (!COALESCED) {
        var write_pos = tile_prefix + local_offset;
        // BEGIN_UNROLL_SCATTER_DIRECT (the host replaces this block by VT unrolled writes)
        for (var i: u32 = 0u; i < VT; i++) {
            if ((commit & (1u << i)) != 0u) {
                output[write_pos] = results[i];
                write_pos++;
            }
        }
        // END_UNROLL_SCATTER_DIRECT
    } else {
        // Every invocation finished reading keys_shared before the barriers of Steps 5 and 6.
        var pos = local_offset;
        // BEGIN_UNROLL_SCATTER_SHARED (the host replaces this block by VT unrolled writes)
        for (var i: u32 = 0u; i < VT; i++) {
            if ((commit & (1u << i)) != 0u) {
                keys_shared[pos] = results[i];
                pos++;
            }
        }
        // END_UNROLL_SCATTER_SHARED
        workgroupBarrier();

        for (var i = tid; i < wg_total; i += NT) {
            output[tile_prefix + i] = keys_shared[i];
        }
    }
}
