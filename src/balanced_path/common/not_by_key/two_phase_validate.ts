/**
 * Correctness check of the 2-step pipeline (DPI -> Decoupled Lookback) and of the 4-step
 * pipeline (DPI -> Count -> Scan -> Write) for all 4 operations: the full output of every case
 * is compared with a CPU merge of the inputs.
 * URL: ?app=two_step_validate[&pipelines=2,4][&sizes=1,16,64][&big=128][&tile=256][&scanfallback=1]
 *   pipelines      2 and/or 4 (default both)
 *   sizes          datasets A_<n>e2/e6, B_<n>e2/e6 run for all 4 operations
 *   big            datasets run for the operations of bigops (default intersection only)
 *   tile=256       forces the 256 x 15 tile that devices with lower limits get
 *   scanfallback=1 forces the workgroup scan's path for subgroups smaller than sqrt(NT) (2-step only)
 * Also runs synthetic cases: empty inputs, tile-boundary lengths, long duplicate runs across
 * many workgroups, disjoint and nested inputs, unequal lengths.
 * Prints one [validate-result] line per case and operation, then [validate-summary].
 */

import TimestampQueryManager from '../../../TimestampQueryManager';
import * as utils from '../../../utils';
import { TwoPhasePipelineTester, LookbackTile, LOOKBACK_VT, selectLookbackTile } from './two_phase_pipeline';
import { FourPhasePipelineTester } from './test_unified_4phase_vs_2phase';

const OP_NAMES = ['intersection', 'difference', 'union', 'sym_difference'];

/** Compares out with the multiset operation of sorted a and b, without building the expected array. */
function checkAgainstMerge(a: Uint32Array, b: Uint32Array, op: number, out: Uint32Array):
    { count: number; ok: boolean; firstBad: number } {
    let i = 0, j = 0, k = 0, firstBad = -1;
    const emit = (x: number) => {
        if (firstBad < 0 && (k >= out.length || out[k] !== x)) firstBad = k;
        k++;
    };
    while (i < a.length && j < b.length) {
        const x = a[i], y = b[j];
        if (x < y) { if (op !== 0) emit(x); i++; }
        else if (y < x) { if (op >= 2) emit(y); j++; }
        else { if (op === 0 || op === 2) emit(x); i++; j++; }
    }
    for (; i < a.length; i++) if (op !== 0) emit(a[i]);
    for (; j < b.length; j++) if (op >= 2) emit(b[j]);
    if (firstBad < 0 && k !== out.length) firstBad = Math.min(k, out.length);
    return { count: k, ok: firstBad < 0, firstBad };
}

/** Deterministic xorshift32 generator. */
function rng(seed: number): () => number {
    let s = seed >>> 0 || 1;
    return () => {
        s ^= s << 13; s >>>= 0;
        s ^= s >>> 17;
        s ^= s << 5; s >>>= 0;
        return s;
    };
}

/** n sorted keys drawn from [lo, lo + range). */
function sortedRandom(n: number, lo: number, range: number, seed: number): Uint32Array {
    const r = rng(seed);
    const out = new Uint32Array(n);
    for (let i = 0; i < n; i++) out[i] = lo + (r() % range);
    return out.sort();
}

function syntheticCases(nv: number): { name: string; a: Uint32Array; b: Uint32Array }[] {
    const cases: { name: string; a: Uint32Array; b: Uint32Array }[] = [];
    const fill = (n: number, v: number) => new Uint32Array(n).fill(v);
    const seq = (n: number, start: number, step: number) => Uint32Array.from({ length: n }, (_, i) => start + i * step);
    cases.push({ name: 'both empty', a: new Uint32Array(0), b: new Uint32Array(0) });
    cases.push({ name: 'A empty', a: new Uint32Array(0), b: sortedRandom(10000, 1, 500, 1) });
    cases.push({ name: 'B empty', a: sortedRandom(10000, 1, 500, 2), b: new Uint32Array(0) });
    cases.push({ name: 'one key each, equal', a: fill(1, 5), b: fill(1, 5) });
    cases.push({ name: 'one key each, unequal', a: fill(1, 5), b: fill(1, 6) });
    cases.push({ name: 'all keys equal, 20000 + 13000', a: fill(20000, 7), b: fill(13000, 7) });
    cases.push({ name: 'all keys equal, 3 tiles each', a: fill(3 * nv, 7), b: fill(3 * nv + 11, 7) });
    cases.push({ name: 'disjoint interleaved', a: seq(100000, 2, 2), b: seq(100000, 1, 2) });
    cases.push({ name: 'A before B', a: seq(50000, 1, 1), b: seq(70000, 100001, 1) });
    {
        const b = sortedRandom(200000, 1, 1 << 20, 3);
        const a = b.filter((_, i) => i % 3 === 0);
        cases.push({ name: 'A subset of B', a, b });
    }
    for (const total of [nv - 1, nv, nv + 1, 2 * nv - 1, 2 * nv, 2 * nv + 1]) {
        const na = Math.floor(total / 2);
        cases.push({ name: `total ${total} (tile boundary), range 50`, a: sortedRandom(na, 1, 50, total), b: sortedRandom(total - na, 1, 50, total + 7) });
    }
    cases.push({ name: 'unequal lengths, range 2^31', a: sortedRandom(1000003, 1, 0x7fffffff, 4), b: sortedRandom(777777, 1, 0x7fffffff, 5) });
    cases.push({ name: 'long runs across tiles, range 40', a: sortedRandom(3000000, 1, 40, 6), b: sortedRandom(2000000, 1, 40, 7) });
    cases.push({ name: 'skewed: 5M vs 5000, range 1e6', a: sortedRandom(5000000, 1, 1000000, 8), b: sortedRandom(5000, 1, 1000000, 9) });
    cases.push({ name: 'skewed: 5000 vs 5M, range 1e6', a: sortedRandom(5000, 1, 1000000, 10), b: sortedRandom(5000000, 1, 1000000, 11) });
    return cases;
}

export async function runTwoPhaseValidation(device: GPUDevice, urlParams: URLSearchParams): Promise<void> {
    const sizes = (urlParams.get('sizes') ?? '1,16,64').split(',').filter(s => s);
    const big = (urlParams.get('big') ?? '').split(',').filter(s => s);
    const bigOps = (urlParams.get('bigops') ?? '0').split(',').map(Number);
    const forced = urlParams.get('tile');
    const tile: LookbackTile = forced
        ? { nt: parseInt(forced, 10), vt: LOOKBACK_VT, nv: parseInt(forced, 10) * LOOKBACK_VT }
        : selectLookbackTile(device.limits);
    const scanFallback = urlParams.get('scanfallback') === '1';
    const patch = scanFallback
        ? (code: string) => {
            const from = 'if (num_sg > sg_size) {';
            if (code.split(from).length !== 2) throw new Error('scan fallback branch not found');
            return code.replace(from, 'if (true) {');
        }
        : undefined;

    const info = (device as any).adapterInfo;
    console.log(`2-step validation: tile ${tile.nt}x${tile.vt}${forced ? ' (forced)' : ''}, ` +
        `scan ${scanFallback ? 'small-subgroup path forced' : 'as selected by the subgroup size'}, ` +
        `subgroup sizes ${info?.subgroupMinSize ?? '?'}-${info?.subgroupMaxSize ?? '?'}, ` +
        `limits: ${device.limits.maxComputeInvocationsPerWorkgroup} invocations, ${device.limits.maxComputeWorkgroupStorageSize} B workgroup memory`);

    const pipelines = (urlParams.get('pipelines') ?? '2,4').split(',').map(Number);
    const tqm = new TimestampQueryManager(device, 16);
    const two = [0, 1, 2, 3].map(op => new TwoPhasePipelineTester(device, tqm, `validate-2step-${OP_NAMES[op]}`, op, tile, patch));
    const four = [0, 1, 2, 3].map(op => new FourPhasePipelineTester(device, tqm, `validate-4step-${OP_NAMES[op]}`, op, tile));

    let pass = 0, fail = 0;
    const check = async (name: string, a: Uint32Array, b: Uint32Array, ops: number[]) => {
        for (const pipeline of pipelines) {
            for (const op of ops) {
                const r = pipeline === 2
                    ? await two[op].run(a, b, 1, 0, 0, true)
                    : await four[op].run(a, b, 1, 0, true);
                const out = r.output ?? new Uint32Array(0);
                const c = checkAgainstMerge(a, b, op, out);
                const ok = c.ok && r.totalCount === c.count;
                if (ok) pass++; else fail++;
                const line = { case: name, pipeline: `${pipeline}-step`, op: OP_NAMES[op], a: a.length, b: b.length,
                    tile: `${tile.nt}x${tile.vt}`, expected: c.count, gpu: r.totalCount, check: ok ? 'PASS' : 'FAIL',
                    first_mismatch: c.firstBad };
                console.log(`[validate-result] ${JSON.stringify(line)}`);
            }
        }
    };

    for (const c of syntheticCases(tile.nv)) await check(c.name, c.a, c.b, [0, 1, 2, 3]);
    for (const size of sizes) {
        for (const range of ['e2', 'e6']) {
            const a = await utils.loadUint32ArrayFromBin(`./data/A_${size}${range}.bin`);
            const b = await utils.loadUint32ArrayFromBin(`./data/B_${size}${range}.bin`);
            await check(`dataset ${size}${range}`, a, b, [0, 1, 2, 3]);
        }
    }
    for (const size of big) {
        for (const range of ['e2', 'e6']) {
            const a = await utils.loadUint32ArrayFromBin(`./data/A_${size}${range}.bin`);
            const b = await utils.loadUint32ArrayFromBin(`./data/B_${size}${range}.bin`);
            await check(`dataset ${size}${range}`, a, b, bigOps);
        }
    }
    console.log(`[validate-summary] ${JSON.stringify({ pipelines, tile: `${tile.nt}x${tile.vt}`, scan_fallback_forced: scanFallback, pass, fail })}`);
}
