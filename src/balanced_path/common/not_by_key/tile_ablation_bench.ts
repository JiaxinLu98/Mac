/**
 * Tile ablation in the browser (?app=tile_ablation): the Chrome side of
 * cuda_2phase_optimized/tile_ablation.cu and of MICRO_KERNEL=tile_ablation in
 * set_intersection_cpp/main.cpp (runTileAblation). It follows the native harness step by step:
 *   - variant "base" is the library's pair of shaders before the 512 x 15 tile
 *     (balanced_path_biased.wgsl and set_availability_decoupled_lookback_256x12.wgsl with OP_MODE 0)
 *   - A0..A5 substitute the constants of balanced_path_biased.wgsl (NV) and of
 *     tile_ablation.wgsl, and unroll the marked loops, with the same generated text as main.cpp
 *   - one submission of DPI + Lookback per run, timestamps around both passes, the count read
 *     back with the timestamps; variants in a rotating order; preheat, then warmup, then timed runs
 *   - every timed run's count and every variant's final output must equal the base variant's,
 *     and the base output must equal a CPU merge of the inputs
 * Output: one [ablation-result] JSON line per variant, the format summarize_tile_ablation.py reads.
 * URL: ?app=tile_ablation&sizes=128[,16]&ph=1000&w=10&n=100
 */

import { gpuPreheat } from '../../../gpu_preheat';
import * as utils from '../../../utils';
import computeDiagonalsShader from '../balanced_path_biased.wgsl';
import lookbackShaderBase from './set_availability_decoupled_lookback_256x12.wgsl';
import tileAblationShader from './tile_ablation.wgsl';
import { NT, VT, DPI_WG_SIZE, MAXWORKGROUP } from './two_phase_pipeline';
import { dpiSubgroupSize } from '../../../utils';

interface Variant {
    name: string;
    nt: number;
    vt: number;
    diag: GPUComputePipeline;
    lookback: GPUComputePipeline;
    dpi: number[];
    lb: number[];
    kernel: number[];
    countOk: boolean;
    outputOk: boolean;
}

/** Replaces the only occurrence of `from`, or throws (main.cpp replaceOnce). */
function replaceOnce(code: string, from: string, to: string): string {
    const pos = code.indexOf(from);
    if (pos < 0 || code.indexOf(from, pos + 1) >= 0) {
        throw new Error(`expected exactly one "${from}" in a shader`);
    }
    return code.slice(0, pos) + to + code.slice(pos + from.length);
}

/** Replaces the lines from the one containing `begin` through the one containing `end` (main.cpp replaceBlock). */
function replaceBlock(code: string, begin: string, end: string, text: string): string {
    const b = code.indexOf(begin);
    const e = code.indexOf(end);
    if (b < 0 || e < 0 || e < b) throw new Error(`block ${begin} ... ${end} not found in a shader`);
    const nlBefore = code.lastIndexOf('\n', b);
    const lineStart = nlBefore < 0 ? 0 : nlBefore + 1;
    const nlAfter = code.indexOf('\n', e);
    const lineEnd = nlAfter < 0 ? code.length : nlAfter + 1;
    return code.slice(0, lineStart) + text + code.slice(lineEnd);
}

const pct = (x: number[], p: number): number => {
    const s = [...x].sort((a, b) => a - b);
    const pos = p * (s.length - 1);
    const lo = Math.floor(pos), hi = Math.min(lo + 1, s.length - 1);
    return s[lo] + (pos - lo) * (s[hi] - s[lo]);
};

/** Count of the multiset intersection of two sorted arrays, and whether `out` holds exactly its elements. */
function cpuCheckIntersection(a: Uint32Array, b: Uint32Array, out: Uint32Array): { count: number; equal: boolean } {
    let i = 0, j = 0, k = 0, equal = true;
    while (i < a.length && j < b.length) {
        const x = a[i], y = b[j];
        if (x < y) i++;
        else if (y < x) j++;
        else {
            if (k >= out.length || out[k] !== x) equal = false;
            k++; i++; j++;
        }
    }
    return { count: k, equal: equal && k === out.length };
}

export async function runTileAblationBenchmark(device: GPUDevice, urlParams: URLSearchParams): Promise<void> {
    const sizes = (urlParams.get('sizes') ?? '128').split(',');
    const PREHEAT_MS = parseFloat(urlParams.get('ph') ?? '1000');
    const WARMUP = parseInt(urlParams.get('w') ?? '10', 10);
    const MEASURED = parseInt(urlParams.get('n') ?? '100', 10);
    const IMPL = 'chrome';

    const subgroupSize: number = dpiSubgroupSize(device);
    console.log(`Tile ablation, Chrome WebGPU, ${PREHEAT_MS} ms preheat, ${WARMUP} warmup + ${MEASURED} timed runs per variant, rotating order`);
    console.log(`Device limits: maxComputeWorkgroupStorageSize = ${device.limits.maxComputeWorkgroupStorageSize} B, ` +
        `maxComputeInvocationsPerWorkgroup = ${device.limits.maxComputeInvocationsPerWorkgroup}, ` +
        `maxComputeWorkgroupSizeX = ${device.limits.maxComputeWorkgroupSizeX}, subgroup size ${subgroupSize}`);

    // ---- Bind group layouts, as in TwoPhasePipelineTester ----
    const diagBGL = device.createBindGroupLayout({
        label: 'tile ablation DPI BGL',
        entries: [
            { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
            { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
            { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
            { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
            { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
            { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        ],
    });
    const lookbackBGL = device.createBindGroupLayout({
        label: 'tile ablation Lookback BGL',
        entries: [
            { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
            { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
            { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
            { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
            { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
            { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
            { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
            { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
            { binding: 8, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        ],
    });
    const makePipeline = async (label: string, bgl: GPUBindGroupLayout, code: string, entryPoint: string) => {
        const module = device.createShaderModule({ label, code });
        const info = await module.getCompilationInfo();
        for (const m of info.messages) {
            if (m.type === 'error') throw new Error(`${label}: ${m.message} (line ${m.lineNum})`);
        }
        return device.createComputePipelineAsync({
            label,
            layout: device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
            compute: { module, entryPoint },
        });
    };

    // ---- Variants ----
    const variants: Variant[] = [];
    const empty = () => ({ dpi: [] as number[], lb: [] as number[], kernel: [] as number[], countOk: true, outputOk: false });
    variants.push({
        name: 'base', nt: NT, vt: VT,
        diag: await makePipeline('base DPI', diagBGL, computeDiagonalsShader, 'compute_diagonals'),
        lookback: await makePipeline('base Lookback', lookbackBGL, utils.setOpMode(lookbackShaderBase, 0), 'decoupled_lookback_kernel'),
        ...empty(),
    });

    const specs = [
        { name: 'A0_copy',            nt: 256, vt: 12, coalesced: false, scan: 0, lookback: 0 },
        { name: 'A1_coalesced_out',   nt: 256, vt: 12, coalesced: true,  scan: 0, lookback: 0 },
        { name: 'A2_subgroup_scan',   nt: 256, vt: 12, coalesced: true,  scan: 1, lookback: 0 },
        { name: 'A3_window_lookback', nt: 256, vt: 12, coalesced: true,  scan: 1, lookback: 1 },
        { name: 'A4_tile_256x15',     nt: 256, vt: 15, coalesced: true,  scan: 1, lookback: 1 },
        { name: 'A5_tile_512x15',     nt: 512, vt: 15, coalesced: true,  scan: 1, lookback: 1 },
    ];
    const num = (x: number) => `${x}u`;
    for (const s of specs) {
        // Workgroup memory of the variant: keys and sentinels, scan slots, and 12 words of scalars.
        const scanSlots = s.scan ? 32 : s.nt;
        const wgBytes = (s.nt * s.vt + 18 + scanSlots + 12) * 4;
        if (s.nt > device.limits.maxComputeInvocationsPerWorkgroup || s.nt > device.limits.maxComputeWorkgroupSizeX
            || wgBytes > device.limits.maxComputeWorkgroupStorageSize) {
            console.log(`Skipping ${s.name}: needs ${s.nt} invocations and ${wgBytes} B of workgroup memory`);
            continue;
        }
        const dpi = replaceOnce(computeDiagonalsShader, 'const NV: u32 = NT * VT;', `const NV: u32 = ${num(s.nt * s.vt)};`);
        let lb = tileAblationShader;
        lb = replaceOnce(lb, 'const NT: u32 = 256u;', `const NT: u32 = ${num(s.nt)};`);
        lb = replaceOnce(lb, 'const VT: u32 = 12u;', `const VT: u32 = ${num(s.vt)};`);
        lb = replaceOnce(lb, 'const KEYS_SIZE: u32 = 3090u;', `const KEYS_SIZE: u32 = ${num(s.nt * s.vt + 18)};`);
        lb = replaceOnce(lb, 'const SCAN_SLOTS: u32 = 256u;', `const SCAN_SLOTS: u32 = ${num(scanSlots)};`);
        lb = replaceOnce(lb, 'const COALESCED: bool = false;', `const COALESCED: bool = ${s.coalesced ? 'true' : 'false'};`);
        lb = replaceOnce(lb, 'const SCAN_KIND: u32 = 0u;', `const SCAN_KIND: u32 = ${num(s.scan)};`);
        lb = replaceOnce(lb, 'const LOOKBACK_KIND: u32 = 0u;', `const LOOKBACK_KIND: u32 = ${num(s.lookback)};`);
        // Unrolled loads and writes, as the original kernel writes them.
        let loads = '', scatterDirect = '', scatterShared = '';
        for (let k = 0; k < s.vt; k++) {
            const off = num(k * s.nt), off1 = num(k * s.nt + 1);
            loads += `    if (tid + ${off} < a_load_count) { keys_shared[tid + ${off1}] = a[a_global_offset + tid + ${off}]; }\n`;
        }
        for (let k = 0; k < s.vt; k++) {
            const off = num(k * s.nt), off1 = num(k * s.nt + 1);
            loads += `    if (tid + ${off} < b_load_count) { keys_shared[b_shared_start + tid + ${off1}] = b[b_global_offset + tid + ${off}]; }\n`;
        }
        for (let i = 0; i < s.vt; i++) {
            const bit = num((1 << i) >>> 0);
            scatterDirect += `        if ((commit & ${bit}) != 0u) { output[write_pos] = results[${i}]; write_pos++; }\n`;
            scatterShared += `        if ((commit & ${bit}) != 0u) { keys_shared[pos] = results[${i}]; pos++; }\n`;
        }
        lb = replaceBlock(lb, 'BEGIN_UNROLL_LOAD', 'END_UNROLL_LOAD', loads);
        lb = replaceBlock(lb, 'BEGIN_UNROLL_SCATTER_DIRECT', 'END_UNROLL_SCATTER_DIRECT', scatterDirect);
        lb = replaceBlock(lb, 'BEGIN_UNROLL_SCATTER_SHARED', 'END_UNROLL_SCATTER_SHARED', scatterShared);

        variants.push({
            name: s.name, nt: s.nt, vt: s.vt,
            diag: await makePipeline(`${s.name} DPI`, diagBGL, dpi, 'compute_diagonals'),
            lookback: await makePipeline(`${s.name} Lookback`, lookbackBGL, lb, 'decoupled_lookback_kernel'),
            ...empty(),
        });
        console.log(`Variant ${s.name.padEnd(20)} tile ${s.nt}x${s.vt}, ${wgBytes} B of workgroup memory`);
    }
    console.log('Pipelines created.');

    for (const size of sizes) {
        const ds = `${size}e6`;
        const setA = await utils.loadUint32ArrayFromBin(`./data/A_${ds}.bin`);
        const setB = await utils.loadUint32ArrayFromBin(`./data/B_${ds}.bin`);
        for (const v of variants) Object.assign(v, empty());
        await runOneSize(device, diagBGL, lookbackBGL, variants, setA, setB, subgroupSize, PREHEAT_MS, WARMUP, MEASURED);

        const baseMed = pct(variants[0].kernel, 0.5);
        console.log(`\nTile ablation, dataset ${ds}, ${IMPL}, kernel time = DPI + Lookback`);
        console.log(`${'variant'.padEnd(20)} ${'tile'.padStart(8)} ${'DPI ms'.padStart(9)} ${'LB ms'.padStart(9)} ` +
            `${'kernel ms'.padStart(10)} ${'p25'.padStart(9)} ${'p75'.padStart(9)} ${'vs base'.padStart(8)}  check`);
        for (const v of variants) {
            const med = pct(v.kernel, 0.5);
            console.log(`${v.name.padEnd(20)} ${`${v.nt}x${v.vt}`.padStart(8)} ${pct(v.dpi, 0.5).toFixed(4).padStart(9)} ` +
                `${pct(v.lb, 0.5).toFixed(4).padStart(9)} ${med.toFixed(4).padStart(10)} ${pct(v.kernel, 0.25).toFixed(4).padStart(9)} ` +
                `${pct(v.kernel, 0.75).toFixed(4).padStart(9)} ${(med / baseMed).toFixed(3).padStart(8)}  ${v.countOk && v.outputOk ? 'PASS' : 'FAIL'}`);
        }
        for (const v of variants) {
            console.log(`[ablation-result] ${JSON.stringify({
                impl: IMPL, variant: v.name, nt: v.nt, vt: v.vt, dataset: ds, preheat_ms: PREHEAT_MS,
                warmup: WARMUP, runs: v.kernel.length, check: v.countOk && v.outputOk ? 'PASS' : 'FAIL',
                dpi_ms: v.dpi, lookback_ms: v.lb, kernel_ms: v.kernel,
            })}`);
        }
    }
}

async function runOneSize(
    device: GPUDevice, diagBGL: GPUBindGroupLayout, lookbackBGL: GPUBindGroupLayout, variants: Variant[],
    setA: Uint32Array, setB: Uint32Array, subgroupSize: number,
    preheatMs: number, warmupIters: number, measuredIters: number,
): Promise<void> {
    const queue = device.queue;
    const aLen = setA.length, bLen = setB.length;
    const total = aLen + bLen;
    const maxOutput = Math.max(Math.min(aLen, bLen), 1);
    const V = variants.length;

    const numWg = variants.map(v => Math.ceil(total / (v.nt * v.vt)));
    const numWgMax = Math.max(...numWg);

    const makeBuf = (label: string, size: number, usage: number) =>
        device.createBuffer({ label, size: Math.max(size, 4), usage });
    const bufA = makeBuf('A', aLen * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    const bufB = makeBuf('B', bLen * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    const bufALen = makeBuf('aLen', 4, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    const bufBLen = makeBuf('bLen', 4, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    const bufDPI = makeBuf('DPI', 2 * (numWgMax + 1) * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
    const bufState = makeBuf('State', numWgMax * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    const bufOutput = makeBuf('Output', maxOutput * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
    const bufTotalCnt = makeBuf('TotalCount', 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
    queue.writeBuffer(bufA, 0, setA.buffer as ArrayBuffer, setA.byteOffset, setA.byteLength);
    queue.writeBuffer(bufB, 0, setB.buffer as ArrayBuffer, setB.byteOffset, setB.byteLength);
    queue.writeBuffer(bufALen, 0, new Uint32Array([aLen]));
    queue.writeBuffer(bufBLen, 0, new Uint32Array([bLen]));

    // Per variant: its workgroup count, bind groups, and dispatch sizes.
    const bufNumWg: GPUBuffer[] = [], diagBG: GPUBindGroup[] = [], lbBG: GPUBindGroup[] = [];
    const dpiX: number[] = [], dpiY: number[] = [], lbX: number[] = [], lbY: number[] = [];
    const subgroupsPerWg = DPI_WG_SIZE / subgroupSize;
    for (let v = 0; v < V; v++) {
        bufNumWg[v] = makeBuf('numWg', 4, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
        queue.writeBuffer(bufNumWg[v], 0, new Uint32Array([numWg[v]]));
        diagBG[v] = device.createBindGroup({
            layout: diagBGL,
            entries: [bufA, bufB, bufDPI, bufALen, bufBLen, bufNumWg[v]].map((buffer, binding) => ({ binding, resource: { buffer } })),
        });
        lbBG[v] = device.createBindGroup({
            layout: lookbackBGL,
            entries: [bufA, bufB, bufDPI, bufState, bufOutput, bufTotalCnt, bufALen, bufBLen, bufNumWg[v]]
                .map((buffer, binding) => ({ binding, resource: { buffer } })),
        });
        const dpiBlocks = Math.ceil(numWg[v] / subgroupsPerWg);
        dpiX[v] = Math.min(dpiBlocks, MAXWORKGROUP);
        dpiY[v] = Math.ceil(dpiBlocks / MAXWORKGROUP);
        lbX[v] = Math.min(numWg[v], MAXWORKGROUP);
        lbY[v] = Math.ceil(numWg[v] / MAXWORKGROUP);
    }

    const querySet = device.createQuerySet({ type: 'timestamp', count: 4 });
    const tsBytes = 4 * 8;
    const mapBytes = tsBytes + 8;  // timestamps, then the total count
    const tsResolve = makeBuf('tsResolve', tsBytes, GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC);
    const mapBuf = makeBuf('tsCountMap', mapBytes, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
    const zeros = new Uint32Array(numWgMax);
    const zero = new Uint32Array([0]);

    // One submission of DPI + Lookback for variant v. Returns DPI and Lookback time and the count.
    const runOnce = async (v: number) => {
        queue.writeBuffer(bufState, 0, zeros, 0, numWg[v]);
        queue.writeBuffer(bufTotalCnt, 0, zero);
        const encoder = device.createCommandEncoder();
        for (let p = 0; p < 2; p++) {
            const pass = encoder.beginComputePass({
                timestampWrites: { querySet, beginningOfPassWriteIndex: 2 * p, endOfPassWriteIndex: 2 * p + 1 },
            });
            pass.setPipeline(p === 0 ? variants[v].diag : variants[v].lookback);
            pass.setBindGroup(0, p === 0 ? diagBG[v] : lbBG[v]);
            if (p === 0) pass.dispatchWorkgroups(dpiX[v], dpiY[v]);
            else pass.dispatchWorkgroups(lbX[v], lbY[v]);
            pass.end();
        }
        encoder.resolveQuerySet(querySet, 0, 4, tsResolve, 0);
        encoder.copyBufferToBuffer(tsResolve, 0, mapBuf, 0, tsBytes);
        encoder.copyBufferToBuffer(bufTotalCnt, 0, mapBuf, tsBytes, 4);
        queue.submit([encoder.finish()]);
        await mapBuf.mapAsync(GPUMapMode.READ, 0, mapBytes);
        const range = mapBuf.getMappedRange(0, mapBytes);
        const ts = new BigUint64Array(range, 0, 4);
        const r = {
            dpiMs: Number(ts[1] - ts[0]) / 1e6,
            lbMs: Number(ts[3] - ts[2]) / 1e6,
            count: new Uint32Array(range, tsBytes, 1)[0],
        };
        mapBuf.unmap();
        return r;
    };

    // Maps the first `count` output elements and hands them to `use` (no copy is kept).
    const withOutput = async <T>(count: number, use: (out: Uint32Array) => T): Promise<T> => {
        const bytes = Math.max(count, 1) * 4;
        const readBuf = makeBuf('outputRead', bytes, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
        const encoder = device.createCommandEncoder();
        if (count > 0) encoder.copyBufferToBuffer(bufOutput, 0, readBuf, 0, count * 4);
        queue.submit([encoder.finish()]);
        await readBuf.mapAsync(GPUMapMode.READ);
        const result = use(new Uint32Array(readBuf.getMappedRange(), 0, count));
        readBuf.unmap();
        readBuf.destroy();
        return result;
    };

    // Reference: the first variant (the original shaders), checked against a CPU merge of the inputs.
    const refCount = (await runOnce(0)).count;
    const refOutput = await withOutput(refCount, out => out.slice());
    const cpu = cpuCheckIntersection(setA, setB, refOutput);
    console.log(`Reference (base) count ${refCount}, CPU count ${cpu.count}, base output equals CPU merge: ${cpu.equal}`);

    await gpuPreheat(device, preheatMs);
    for (let w = 0; w < warmupIters; w++)
        for (let k = 0; k < V; k++) await runOnce((w + k) % V);

    const wallNs = () => BigInt(Math.round((performance.timeOrigin + performance.now()) * 1e6));
    const timedStartNs = wallNs();
    for (let it = 0; it < measuredIters; it++) {
        for (let k = 0; k < V; k++) {
            const v = (it + k) % V;
            const r = await runOnce(v);
            variants[v].dpi.push(r.dpiMs);
            variants[v].lb.push(r.lbMs);
            variants[v].kernel.push(r.dpiMs + r.lbMs);
            if (r.count !== refCount) variants[v].countOk = false;
        }
    }
    console.log(`[timing-window] {"n":${aLen},"start_ns":${timedStartNs},"end_ns":${wallNs()}}`);

    for (let v = 0; v < V; v++) {
        const count = (await runOnce(v)).count;
        const same = count === refCount && await withOutput(count, out => {
            for (let i = 0; i < count; i++) if (out[i] !== refOutput[i]) return false;
            return true;
        });
        variants[v].outputOk = same && cpu.equal && cpu.count === refCount;
    }

    querySet.destroy();
    for (const b of [bufA, bufB, bufALen, bufBLen, bufDPI, bufState, bufOutput, bufTotalCnt, tsResolve, mapBuf, ...bufNumWg]) b.destroy();
}
