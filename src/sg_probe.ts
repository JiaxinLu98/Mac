// Measures the subgroup size the two DPI shaders actually run with. app.ts calls it once at startup
// and hands the result to utils.dpiSubgroupSize; ?app=sgprobe only prints it.
//
// Each subgroup of a DPI shader computes one diagonal, so the host sizes the dispatch as
// ceil(numWg / (256 / subgroupSize)). The probe dispatches as if the subgroup size were 32, with the
// dpi buffer pre-filled with a sentinel, and counts the diagonals that got written. All of them means
// the shader runs with 32 lanes, half of them means 64.
import biasedShader from './balanced_path/common/balanced_path_biased.wgsl';
import pairInfoShader from './applications/eclat/balanced_path_batched_pairinfo.wgsl';

const NV = 256 * 12;
const SENTINEL = 0xFFFFFFFF;
const ASSUMED = 32;

function storage(device: GPUDevice, data: Uint32Array<ArrayBuffer>, usage = 0): GPUBuffer {
    const buf = device.createBuffer({ size: Math.max(16, data.byteLength), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | usage });
    device.queue.writeBuffer(buf, 0, data);
    return buf;
}

function uniform(device: GPUDevice, value: number): GPUBuffer {
    const buf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(buf, 0, new Uint32Array([value, 0, 0, 0]));
    return buf;
}

async function covered(device: GPUDevice, code: string, entryPoint: string, numWg: number,
                       resources: (dpi: GPUBuffer) => GPUBindGroupEntry[]): Promise<number> {
    const dpi = storage(device, new Uint32Array(2 * numWg + 2).fill(SENTINEL), GPUBufferUsage.COPY_SRC);
    const pipeline = device.createComputePipeline({
        layout: 'auto',
        compute: { module: device.createShaderModule({ code }), entryPoint },
    });
    const bindGroup = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: resources(dpi) });
    const read = device.createBuffer({ size: dpi.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(numWg / (256 / ASSUMED)));
    pass.end();
    encoder.copyBufferToBuffer(dpi, 0, read, 0, dpi.size);
    device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const out = new Uint32Array(read.getMappedRange().slice(0));
    read.unmap();
    let n = 0;
    for (let k = 1; k < numWg; k++) if (out[k] !== SENTINEL) n++;
    return n;
}

export async function measureDpiSubgroupSize(device: GPUDevice): Promise<number> {
    const info = (device as any).adapterInfo;
    console.log('[sgprobe] adapterInfo', JSON.stringify({
        subgroupMinSize: info?.subgroupMinSize, subgroupMaxSize: info?.subgroupMaxSize, subgroupSize: info?.subgroupSize,
    }));

    const numWg = 4096;
    const len = (numWg * NV) / 2;
    const keys = new Uint32Array(len);
    for (let i = 0; i < len; i++) keys[i] = 2 * i;
    const keysB = keys.map((v) => v + 1);
    const a = storage(device, keys);
    const b = storage(device, keysB);

    const results: Record<string, number> = {};
    results['balanced_path_biased.wgsl'] = await covered(device, biasedShader, 'compute_diagonals', numWg, (dpi) => [
        { binding: 0, resource: { buffer: a } },
        { binding: 1, resource: { buffer: b } },
        { binding: 2, resource: { buffer: dpi } },
        { binding: 3, resource: { buffer: uniform(device, len) } },
        { binding: 4, resource: { buffer: uniform(device, len) } },
        { binding: 5, resource: { buffer: uniform(device, numWg) } },
    ]);
    const pairInfo = new Uint32Array([0, len, 0, len, numWg, 0, 0, 0]);
    results['balanced_path_batched_pairinfo.wgsl'] = await covered(device, pairInfoShader, 'compute_diagonals_batched', numWg, (dpi) => [
        { binding: 0, resource: { buffer: a } },
        { binding: 1, resource: { buffer: b } },
        { binding: 2, resource: { buffer: dpi } },
        { binding: 3, resource: { buffer: storage(device, pairInfo) } },
        { binding: 4, resource: { buffer: storage(device, new Uint32Array(numWg)) } },
        { binding: 5, resource: { buffer: uniform(device, numWg) } },
    ]);

    a.destroy();
    b.destroy();

    let largest = ASSUMED;
    for (const [shader, n] of Object.entries(results)) {
        // Diagonals 1..numWg-1 are computed; the dispatch provides (numWg/8) * (256/size) subgroups.
        const size = 2 ** Math.round(Math.log2((ASSUMED * numWg) / (n + 1)));
        largest = Math.max(largest, size);
        console.log(`[sgprobe] ${shader}: ${n} of ${numWg - 1} diagonals written with a dispatch sized for ${ASSUMED} lanes -> runs with ${size} lanes`);
    }
    return largest;
}
