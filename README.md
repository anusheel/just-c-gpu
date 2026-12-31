# just-c-gpu

"Not object oriented, just C." Pure C11 Wasm SIMD and WebGPU (`use-gpu`) running locally on the visitor's device GPU.

- **Live demo:** https://just-c-gpu.vercel.app/
- **GPU runtime:** [`use-gpu`](https://github.com/anusheel/next-use-gpu) (`npm install use-gpu`)

## What Runs Locally

1. **Live Silicon Probe:** Reads OS, CPU cores, WebGPU adapter, shared memory, and probe latency in microseconds.
2. **FIG 01: 3-Lane Transformer Block Race (`RMSNorm + SwiGLU`):**
   - **01. OOP Framework JS:** `class Tensor2D` + per-op wrappers.
   - **02. Pure C11 (Wasm SIMD):** [just_c.c](src/just_c.c) compiled to a `7.6 KB` zero-OOP binary (`clang --target=wasm32 -std=c11 -O3 -msimd128 -nostdlib`, `4x8` register-blocked SIMD128).
   - **03. WebGPU (`use-gpu`):** `32x32` `2x2` register-blocked, `+1` bank-conflict-free shared-memory WGSL (`src/just_c_gpu.js`), numerically verified against C11.
3. **FIG 02: Local WebGPU Studio (`$0` server GPU, `0 bytes` egress):**
   - **Live Video (19 MB):** `onnx-community/depth-anything-v2-small` (`q4f16`) on Mac or iPhone with 13 live camera filters (FSD HUD, 3D Depth, Split FSD, Bokeh, Subject Pop, LiDAR, Thermal, Hologram, Pop Art 4x, 8-Bit Pixel, X-Ray, ASCII, Swiss Edge) and local clip recording.
   - **Audio -> Image (opt-in tab):** `onnx-community/moonshine-tiny-ONNX` local speech-to-text + `onnx-community/Janus-Pro-1B-ONNX` local WebGPU image synthesis.

## License

MIT
