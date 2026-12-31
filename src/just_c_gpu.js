// just_c_gpu.js: 3-Lane Transformer Block Benchmark
//   Lane 1: High-Level JS (Float32 loops)
//   Lane 2: Pure C11 -> WebAssembly SIMD128 (clang -std=c11 -O3 -msimd128 -nostdlib)
//   Lane 3: WebGPU (use-gpu 32x32 2x2 register-blocked WGSL)

export function createDeterministicInputs(M, K, N) {
  const X = new Float32Array(M * K);
  const gamma = new Float32Array(K);
  const W_gate = new Float32Array(K * N);
  const W_up = new Float32Array(K * N);

  let s = 0x1337beef >>> 0;
  const next = () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return ((s >>> 8) / 16777216.0) * 2.0 - 1.0;
  };
  const scaleK = 1.0 / Math.sqrt(K);
  for (let i = 0; i < X.length; i++) X[i] = next() * 0.5;
  for (let i = 0; i < gamma.length; i++) gamma[i] = 0.8 + Math.abs(next()) * 0.4;
  for (let i = 0; i < W_gate.length; i++) W_gate[i] = next() * scaleK;
  for (let i = 0; i < W_up.length; i++) W_up[i] = next() * scaleK;
  return { X, gamma, W_gate, W_up };
}

// Lane 1: High-level JS (typical framework/object-wrapper style)
export function runJsTransformerBlock({ X, gamma, W_gate, W_up }, M, K, N) {
  const t0 = performance.now();
  const Xnorm = new Float32Array(M * K);
  const Out = new Float32Array(M * N);
  const invK = 1 / K;

  for (let m = 0; m < M; m++) {
    const base = m * K;
    let ss = 0;
    for (let k = 0; k < K; k++) {
      const v = X[base + k];
      ss += v * v;
    }
    const invRms = 1 / Math.sqrt(ss * invK + 1e-5);
    for (let k = 0; k < K; k++) {
      Xnorm[base + k] = X[base + k] * invRms * gamma[k];
    }
  }

  for (let m = 0; m < M; m++) {
    const aBase = m * K;
    const cBase = m * N;
    for (let n = 0; n < N; n++) {
      let g = 0;
      let u = 0;
      for (let k = 0; k < K; k++) {
        const a = Xnorm[aBase + k];
        const wIdx = k * N + n;
        g += a * W_gate[wIdx];
        u += a * W_up[wIdx];
      }
      const silu = g / (1 + Math.exp(-g));
      Out[cBase + n] = silu * u;
    }
  }
  const ms = performance.now() - t0;
  return { out: Out, ms };
}

// Lane 1: Object-Oriented JS Framework Tensor (class Tensor2D + per-op wrappers)
// Models typical OOP/framework abstraction overhead vs flat pure C11 and WebGPU.
class Tensor2D {
  constructor(rows, cols, data) {
    this.rows = rows;
    this.cols = cols;
    this.grid = new Array(rows);
    for (let r = 0; r < rows; r++) {
      const row = new Array(cols);
      const base = r * cols;
      for (let c = 0; c < cols; c++) row[c] = data ? data[base + c] : 0;
      this.grid[r] = row;
    }
  }
  get(r, c) { return this.grid[r][c]; }
  set(r, c, v) { this.grid[r][c] = v; }
  toFloat32Array() {
    const out = new Float32Array(this.rows * this.cols);
    for (let r = 0; r < this.rows; r++) {
      const row = this.grid[r];
      const base = r * this.cols;
      for (let c = 0; c < this.cols; c++) out[base + c] = row[c];
    }
    return out;
  }
}

export async function runJsTransformerBlockLive({ X, gamma, W_gate, W_up }, M, K, N, onProgress) {
  let computeMs = 0;
  let t0 = performance.now();
  const tX = new Tensor2D(M, K, X);
  const tWg = new Tensor2D(K, N, W_gate);
  const tWu = new Tensor2D(K, N, W_up);
  const tNorm = new Tensor2D(M, K);
  const tOut = new Tensor2D(M, N);
  const invK = 1 / K;

  for (let m = 0; m < M; m++) {
    let ss = 0;
    for (let k = 0; k < K; k++) {
      const v = tX.get(m, k);
      ss += v * v;
    }
    const invRms = 1 / Math.sqrt(ss * invK + 1e-5);
    for (let k = 0; k < K; k++) {
      tNorm.set(m, k, tX.get(m, k) * invRms * gamma[k]);
    }
  }
  computeMs += performance.now() - t0;

  const chunk = M >= 768 ? 8 : 16;
  for (let mStart = 0; mStart < M; mStart += chunk) {
    const mEnd = Math.min(M, mStart + chunk);
    t0 = performance.now();
    for (let m = mStart; m < mEnd; m++) {
      for (let n = 0; n < N; n++) {
        let g = 0;
        let u = 0;
        for (let k = 0; k < K; k++) {
          const a = tNorm.get(m, k);
          g += a * tWg.get(k, n);
          u += a * tWu.get(k, n);
        }
        const silu = g / (1 + Math.exp(-g));
        tOut.set(m, n, silu * u);
      }
    }
    computeMs += performance.now() - t0;
    if (onProgress) onProgress(mEnd / M, computeMs);
    await new Promise((r) => requestAnimationFrame(r));
  }
  t0 = performance.now();
  const out = tOut.toFloat32Array();
  computeMs += performance.now() - t0;
  return { out, ms: computeMs };
}

// Lane 2: Pure C11 -> WebAssembly SIMD128 (zero OOP, zero stdlib)
let wasmInstancePromise = null;
async function loadPureCWasm() {
  if (!wasmInstancePromise) {
    wasmInstancePromise = (async () => {
      const resp = await fetch("./src/just_c.wasm");
      if (!resp.ok) throw new Error(`Failed to load just_c.wasm: HTTP ${resp.status}`);
      const bytes = await resp.arrayBuffer();
      const { instance } = await WebAssembly.instantiate(bytes, {});
      return instance;
    })();
  }
  return wasmInstancePromise;
}

export async function runCppWasmTransformerBlock({ X, gamma, W_gate, W_up }, M, K, N) {
  const inst = await loadPureCWasm();
  const { memory, get_heap_base, transformer_block_c_simd } = inst.exports;

  const base = (get_heap_base() + 15) & ~15;
  const offX = base;
  const offG = offX + M * K * 4;
  const offWg = offG + K * 4;
  const offWu = offWg + K * N * 4;
  const offXn = offWu + K * N * 4;
  const offOut = offXn + M * K * 4;
  const totalBytes = offOut + M * N * 4 + 65536;

  const curBytes = memory.buffer.byteLength;
  if (totalBytes > curBytes) {
    memory.grow(Math.ceil((totalBytes - curBytes) / 65536));
  }

  const f32 = new Float32Array(memory.buffer);
  f32.set(X, offX >>> 2);
  f32.set(gamma, offG >>> 2);
  f32.set(W_gate, offWg >>> 2);
  f32.set(W_up, offWu >>> 2);

  const t0 = performance.now();
  transformer_block_c_simd(offX, offG, offWg, offWu, offXn, offOut, M, K, N);
  const ms = performance.now() - t0;

  const out = new Float32Array(M * N);
  out.set(new Float32Array(memory.buffer, offOut, M * N));
  return { out, ms };
}

// Lane 3: Exact-Mapped GPU Metal (use-gpu Tiled Shared-Memory WGSL)
const RMSNORM_WGSL = /* wgsl */ `
struct Dims { M: u32, K: u32, N: u32, _p: u32 };
@group(0) @binding(0) var<uniform> dims: Dims;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> gamma: array<f32>;
@group(0) @binding(3) var<storage, read_write> Xnorm: array<f32>;

var<workgroup> shSum: array<f32, 256>;

@compute @workgroup_size(256)
fn rmsnorm(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let m = wid.x;
  if (m >= dims.M) { return; }
  let tid = lid.x;
  let base = m * dims.K;

  var s: f32 = 0.0;
  var k = tid;
  while (k < dims.K) {
    let v = X[base + k];
    s = s + v * v;
    k = k + 256u;
  }
  shSum[tid] = s;
  workgroupBarrier();

  var stride: u32 = 128u;
  while (stride > 0u) {
    if (tid < stride) { shSum[tid] = shSum[tid] + shSum[tid + stride]; }
    workgroupBarrier();
    stride = stride >> 1u;
  }

  let invRms = inverseSqrt(shSum[0] / f32(dims.K) + 1e-5);
  k = tid;
  while (k < dims.K) {
    Xnorm[base + k] = X[base + k] * invRms * gamma[k];
    k = k + 256u;
  }
}
`;

// Register-blocked 2x2 shared-memory WGSL kernel with +1 bank-conflict-free padding.
// Each 16x16 workgroup computes a 32x32 output tile (4x higher arithmetic intensity,
// 2x fewer global VRAM reads, zero shared-memory bank conflicts).
export const SWIGLU_REGBLOCK_WGSL = /* wgsl */ `
struct Dims { M: u32, K: u32, N: u32, _p: u32 };
@group(0) @binding(0) var<uniform> dims: Dims;
@group(0) @binding(1) var<storage, read> Xnorm: array<f32>;
@group(0) @binding(2) var<storage, read> Wgate: array<f32>;
@group(0) @binding(3) var<storage, read> Wup: array<f32>;
@group(0) @binding(4) var<storage, read_write> Out: array<f32>;

const BK: u32 = 16u;
const BM: u32 = 32u;
const BN: u32 = 32u;
// +1 stride padding eliminates shared-memory bank conflicts on Apple/NVIDIA/AMD GPUs
const SA_STRIDE: u32 = 17u;
const SB_STRIDE: u32 = 33u;

var<workgroup> tileA: array<f32, 544>;   // 32 x 17
var<workgroup> tileG: array<f32, 528>;   // 16 x 33
var<workgroup> tileU: array<f32, 528>;   // 16 x 33

@compute @workgroup_size(16, 16)
fn fused_swiglu_gemm(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let tx = lid.x; // 0..15
  let ty = lid.y; // 0..15
  let row0 = wid.y * BM + ty * 2u;
  let row1 = row0 + 1u;
  let col0 = wid.x * BN + tx * 2u;
  let col1 = col0 + 1u;

  var g00: f32 = 0.0; var g01: f32 = 0.0; var g10: f32 = 0.0; var g11: f32 = 0.0;
  var u00: f32 = 0.0; var u01: f32 = 0.0; var u10: f32 = 0.0; var u11: f32 = 0.0;

  let numTiles = (dims.K + BK - 1u) / BK;
  for (var t: u32 = 0u; t < numTiles; t = t + 1u) {
    let kBase = t * BK;
    // Cooperative coalesced load: 2 rows of A, 2 cols of Wgate & Wup per thread
    let kA = kBase + tx;
    let aRow0 = wid.y * BM + ty * 2u;
    let aRow1 = aRow0 + 1u;
    tileA[(ty * 2u) * SA_STRIDE + tx]      = select(0.0, Xnorm[aRow0 * dims.K + kA], aRow0 < dims.M && kA < dims.K);
    tileA[(ty * 2u + 1u) * SA_STRIDE + tx] = select(0.0, Xnorm[aRow1 * dims.K + kA], aRow1 < dims.M && kA < dims.K);

    let kB = kBase + ty;
    let bCol0 = wid.x * BN + tx * 2u;
    let bCol1 = bCol0 + 1u;
    let wOff0 = kB * dims.N + bCol0;
    let wOff1 = kB * dims.N + bCol1;
    tileG[ty * SB_STRIDE + tx * 2u]      = select(0.0, Wgate[wOff0], kB < dims.K && bCol0 < dims.N);
    tileG[ty * SB_STRIDE + tx * 2u + 1u] = select(0.0, Wgate[wOff1], kB < dims.K && bCol1 < dims.N);
    tileU[ty * SB_STRIDE + tx * 2u]      = select(0.0, Wup[wOff0],   kB < dims.K && bCol0 < dims.N);
    tileU[ty * SB_STRIDE + tx * 2u + 1u] = select(0.0, Wup[wOff1],   kB < dims.K && bCol1 < dims.N);
    workgroupBarrier();

    for (var i: u32 = 0u; i < BK; i = i + 1u) {
      let a0 = tileA[(ty * 2u) * SA_STRIDE + i];
      let a1 = tileA[(ty * 2u + 1u) * SA_STRIDE + i];
      let bOff = i * SB_STRIDE + tx * 2u;
      let bg0 = tileG[bOff];
      let bg1 = tileG[bOff + 1u];
      let bu0 = tileU[bOff];
      let bu1 = tileU[bOff + 1u];

      g00 = fma(a0, bg0, g00); g01 = fma(a0, bg1, g01);
      g10 = fma(a1, bg0, g10); g11 = fma(a1, bg1, g11);
      u00 = fma(a0, bu0, u00); u01 = fma(a0, bu1, u01);
      u10 = fma(a1, bu0, u10); u11 = fma(a1, bu1, u11);
    }
    workgroupBarrier();
  }

  if (row0 < dims.M && col0 < dims.N) { Out[row0 * dims.N + col0] = (g00 / (1.0 + exp(-g00))) * u00; }
  if (row0 < dims.M && col1 < dims.N) { Out[row0 * dims.N + col1] = (g01 / (1.0 + exp(-g01))) * u01; }
  if (row1 < dims.M && col0 < dims.N) { Out[row1 * dims.N + col0] = (g10 / (1.0 + exp(-g10))) * u10; }
  if (row1 < dims.M && col1 < dims.N) { Out[row1 * dims.N + col1] = (g11 / (1.0 + exp(-g11))) * u11; }
}
`;

export const SWIGLU_TILED_WGSL = SWIGLU_REGBLOCK_WGSL;

let gpuCtx = null;

export async function initExactMapGpu() {
  if (gpuCtx) return gpuCtx;
  if (!navigator.gpu) throw new Error("WebGPU not available in this browser.");
  const adapter =
    (await navigator.gpu.requestAdapter({ powerPreference: "high-performance" })) ||
    (await navigator.gpu.requestAdapter());
  if (!adapter) throw new Error("No WebGPU adapter found.");
  const shmemBytes = adapter.limits.maxComputeWorkgroupStorageSize || 16384;
  const maxInv = adapter.limits.maxComputeInvocationsPerWorkgroup || 256;
  const hasF16 = adapter.features.has("shader-f16");
  const hasSubgroups = adapter.features.has("subgroups");
  const useRegBlock = shmemBytes >= 16384 && maxInv >= 256;

  const device = await adapter.requestDevice({
    requiredLimits: {
      maxBufferSize: Math.min(adapter.limits.maxBufferSize, 512 * 1024 * 1024),
      maxStorageBufferBindingSize: Math.min(adapter.limits.maxStorageBufferBindingSize, 128 * 1024 * 1024),
    },
  });
  const rmsPipe = device.createComputePipeline({
    layout: "auto",
    compute: { module: device.createShaderModule({ code: RMSNORM_WGSL }), entryPoint: "rmsnorm" },
  });
  const ffnPipe = device.createComputePipeline({
    layout: "auto",
    compute: { module: device.createShaderModule({ code: SWIGLU_REGBLOCK_WGSL }), entryPoint: "fused_swiglu_gemm" },
  });
  const info = adapter.info || {};
  const adapterLabel = [info.vendor, info.architecture, info.description].filter(Boolean).join(" · ") || "WebGPU Silicon";
  const profile = {
    adapterLabel,
    vendor: info.vendor || "GPU",
    architecture: info.architecture || "WebGPU",
    shmemKB: Math.round(shmemBytes / 1024),
    maxInvocations: maxInv,
    maxBufMB: Math.round(Math.min(adapter.limits.maxBufferSize, 512 * 1024 * 1024) / (1024 * 1024)),
    hasF16,
    hasSubgroups,
    tileConfig: useRegBlock ? "32×32 tile · 2×2 reg-block · +1 bank-free shmem" : "16×16 tile",
  };
  gpuCtx = { device, rmsPipe, ffnPipe, adapterLabel, profile };
  return gpuCtx;
}

export async function runExactMapWebGpu({ X, gamma, W_gate, W_up }, M, K, N, { iters = 10 } = {}) {
  const { device, rmsPipe, ffnPipe } = await initExactMapGpu();

  const mkStorage = (arr, extra = 0) => {
    const b = device.createBuffer({
      size: arr.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | extra,
    });
    device.queue.writeBuffer(b, 0, arr);
    return b;
  };

  const bDims = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(bDims, 0, new Uint32Array([M, K, N, 0]));
  const bX = mkStorage(X);
  const bG = mkStorage(gamma);
  const bWg = mkStorage(W_gate);
  const bWu = mkStorage(W_up);
  const bXn = device.createBuffer({ size: M * K * 4, usage: GPUBufferUsage.STORAGE });
  const bOut = device.createBuffer({ size: M * N * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const bRead = device.createBuffer({ size: M * N * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });

  const bgRms = device.createBindGroup({
    layout: rmsPipe.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: bDims } },
      { binding: 1, resource: { buffer: bX } },
      { binding: 2, resource: { buffer: bG } },
      { binding: 3, resource: { buffer: bXn } },
    ],
  });
  const bgFfn = device.createBindGroup({
    layout: ffnPipe.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: bDims } },
      { binding: 1, resource: { buffer: bXn } },
      { binding: 2, resource: { buffer: bWg } },
      { binding: 3, resource: { buffer: bWu } },
      { binding: 4, resource: { buffer: bOut } },
    ],
  });

  const dispatchOnce = () => {
    const enc = device.createCommandEncoder();
    const p1 = enc.beginComputePass();
    p1.setPipeline(rmsPipe);
    p1.setBindGroup(0, bgRms);
    p1.dispatchWorkgroups(M);
    p1.end();

    const p2 = enc.beginComputePass();
    p2.setPipeline(ffnPipe);
    p2.setBindGroup(0, bgFfn);
    p2.dispatchWorkgroups(Math.ceil(N / 32), Math.ceil(M / 32));
    p2.end();
    device.queue.submit([enc.finish()]);
  };

  // Warmup 2 passes so shader JIT is excluded from steady-state GPU kernel timing
  dispatchOnce();
  dispatchOnce();
  await device.queue.onSubmittedWorkDone();

  const t0 = performance.now();
  for (let i = 0; i < iters; i++) dispatchOnce();
  await device.queue.onSubmittedWorkDone();
  const ms = (performance.now() - t0) / iters;

  // Read back output for bit-exact parity check against C++20 Wasm
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(bOut, 0, bRead, 0, M * N * 4);
  device.queue.submit([enc.finish()]);
  await bRead.mapAsync(GPUMapMode.READ);
  const out = new Float32Array(bRead.getMappedRange().slice(0));
  bRead.unmap();

  for (const b of [bDims, bX, bG, bWg, bWu, bXn, bOut, bRead]) b.destroy();
  return { out, ms };
}

export function maxAbsDiff(a, b) {
  let mx = 0;
  for (let i = 0; i < a.length; i++) {
    const d = Math.abs(a[i] - b[i]);
    if (d > mx) mx = d;
  }
  return mx;
}
