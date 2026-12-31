// just_c.c: Pure C11 Transformer Block (RMSNorm + Fused SwiGLU FFN)
// Compiled straight to WebAssembly SIMD128 with:
//   clang --target=wasm32 -std=c11 -O3 -msimd128 -nostdlib -Wl,--no-entry -Wl,--export=get_heap_base -Wl,--export=transformer_block_c_simd
// "Not object oriented, just C."

#include <stdint.h>
#include <wasm_simd128.h>

static inline float fast_silu(float x) {
  float z = -x;
  if (z > 12.0f) return 0.0f;
  if (z < -12.0f) return x;
  float t = z * 1.44269504f;
  int32_t k = (int32_t)(t >= 0.0f ? (t + 0.5f) : (t - 0.5f));
  float f = (t - (float)k) * 0.69314718f;
  float poly = 1.0f + f * (1.0f + f * (0.5f + f * (0.16666667f + f * 0.04166667f)));
  union { uint32_t u; float fl; } scale;
  scale.u = (uint32_t)(k + 127) << 23;
  float e = poly * scale.fl;
  return x / (1.0f + e);
}

extern unsigned char __heap_base;

__attribute__((export_name("get_heap_base")))
uint32_t get_heap_base(void) {
  return (uint32_t)(uintptr_t)&__heap_base;
}

// 4x8 register-blocked SIMD128 microkernel: keeps 16 v128 accumulators in registers
// and reuses each W_gate/W_up vector load across 4 rows of M (4x lower memory traffic).
__attribute__((export_name("transformer_block_c_simd")))
void transformer_block_c_simd(
    const float* restrict X,
    const float* restrict gamma,
    const float* restrict W_gate,
    const float* restrict W_up,
    float* restrict X_norm,
    float* restrict Out,
    int32_t M,
    int32_t K,
    int32_t N) {
  // Pass 1: SIMD128 RMSNorm
  const float invK = 1.0f / (float)K;
  for (int32_t m = 0; m < M; ++m) {
    const float* row = X + m * K;
    v128_t acc = wasm_f32x4_splat(0.0f);
    int32_t k = 0;
    for (; k + 4 <= K; k += 4) {
      v128_t v = wasm_v128_load(row + k);
      acc = wasm_f32x4_add(acc, wasm_f32x4_mul(v, v));
    }
    float ss = wasm_f32x4_extract_lane(acc, 0) + wasm_f32x4_extract_lane(acc, 1) +
               wasm_f32x4_extract_lane(acc, 2) + wasm_f32x4_extract_lane(acc, 3);
    for (; k < K; ++k) ss += row[k] * row[k];
    float invRms = 1.0f / __builtin_sqrtf(ss * invK + 1e-5f);
    v128_t vInv = wasm_f32x4_splat(invRms);
    float* dst = X_norm + m * K;
    k = 0;
    for (; k + 4 <= K; k += 4) {
      v128_t v = wasm_v128_load(row + k);
      v128_t g = wasm_v128_load(gamma + k);
      wasm_v128_store(dst + k, wasm_f32x4_mul(wasm_f32x4_mul(v, vInv), g));
    }
    for (; k < K; ++k) dst[k] = row[k] * invRms * gamma[k];
  }

  // Pass 2: 4x8 Register-Blocked SIMD128 Fused SwiGLU GEMM
  int32_t m = 0;
  for (; m + 4 <= M; m += 4) {
    const float* a0 = X_norm + (m + 0) * K;
    const float* a1 = X_norm + (m + 1) * K;
    const float* a2 = X_norm + (m + 2) * K;
    const float* a3 = X_norm + (m + 3) * K;
    float* c0 = Out + (m + 0) * N;
    float* c1 = Out + (m + 1) * N;
    float* c2 = Out + (m + 2) * N;
    float* c3 = Out + (m + 3) * N;

    for (int32_t n = 0; n + 8 <= N; n += 8) {
      v128_t g00 = wasm_f32x4_splat(0.0f), g01 = wasm_f32x4_splat(0.0f);
      v128_t g10 = wasm_f32x4_splat(0.0f), g11 = wasm_f32x4_splat(0.0f);
      v128_t g20 = wasm_f32x4_splat(0.0f), g21 = wasm_f32x4_splat(0.0f);
      v128_t g30 = wasm_f32x4_splat(0.0f), g31 = wasm_f32x4_splat(0.0f);

      v128_t u00 = wasm_f32x4_splat(0.0f), u01 = wasm_f32x4_splat(0.0f);
      v128_t u10 = wasm_f32x4_splat(0.0f), u11 = wasm_f32x4_splat(0.0f);
      v128_t u20 = wasm_f32x4_splat(0.0f), u21 = wasm_f32x4_splat(0.0f);
      v128_t u30 = wasm_f32x4_splat(0.0f), u31 = wasm_f32x4_splat(0.0f);

      for (int32_t k = 0; k < K; ++k) {
        const float* wg = W_gate + k * N + n;
        const float* wu = W_up + k * N + n;
        v128_t wg0 = wasm_v128_load(wg);
        v128_t wg1 = wasm_v128_load(wg + 4);
        v128_t wu0 = wasm_v128_load(wu);
        v128_t wu1 = wasm_v128_load(wu + 4);

        v128_t va0 = wasm_f32x4_splat(a0[k]);
        v128_t va1 = wasm_f32x4_splat(a1[k]);
        v128_t va2 = wasm_f32x4_splat(a2[k]);
        v128_t va3 = wasm_f32x4_splat(a3[k]);

        g00 = wasm_f32x4_add(g00, wasm_f32x4_mul(va0, wg0));
        g01 = wasm_f32x4_add(g01, wasm_f32x4_mul(va0, wg1));
        g10 = wasm_f32x4_add(g10, wasm_f32x4_mul(va1, wg0));
        g11 = wasm_f32x4_add(g11, wasm_f32x4_mul(va1, wg1));
        g20 = wasm_f32x4_add(g20, wasm_f32x4_mul(va2, wg0));
        g21 = wasm_f32x4_add(g21, wasm_f32x4_mul(va2, wg1));
        g30 = wasm_f32x4_add(g30, wasm_f32x4_mul(va3, wg0));
        g31 = wasm_f32x4_add(g31, wasm_f32x4_mul(va3, wg1));

        u00 = wasm_f32x4_add(u00, wasm_f32x4_mul(va0, wu0));
        u01 = wasm_f32x4_add(u01, wasm_f32x4_mul(va0, wu1));
        u10 = wasm_f32x4_add(u10, wasm_f32x4_mul(va1, wu0));
        u11 = wasm_f32x4_add(u11, wasm_f32x4_mul(va1, wu1));
        u20 = wasm_f32x4_add(u20, wasm_f32x4_mul(va2, wu0));
        u21 = wasm_f32x4_add(u21, wasm_f32x4_mul(va2, wu1));
        u30 = wasm_f32x4_add(u30, wasm_f32x4_mul(va3, wu0));
        u31 = wasm_f32x4_add(u31, wasm_f32x4_mul(va3, wu1));
      }

      float tg[8], tu[8];
      v128_t gs[4][2] = {{g00, g01}, {g10, g11}, {g20, g21}, {g30, g31}};
      v128_t us[4][2] = {{u00, u01}, {u10, u11}, {u20, u21}, {u30, u31}};
      float* cs[4] = {c0, c1, c2, c3};
      for (int32_t r = 0; r < 4; ++r) {
        wasm_v128_store(tg, gs[r][0]);
        wasm_v128_store(tg + 4, gs[r][1]);
        wasm_v128_store(tu, us[r][0]);
        wasm_v128_store(tu + 4, us[r][1]);
        for (int32_t j = 0; j < 8; ++j) {
          cs[r][n + j] = fast_silu(tg[j]) * tu[j];
        }
      }
    }
  }
}
