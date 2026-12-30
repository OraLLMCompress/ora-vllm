#pragma once

// Unified low-level control, PTX, routing, finalize, and split-K primitives for the
// cross-arch SM75..SM121 format-agnostic exact_wire MoE decode and prefill engines.
//
// Single source of truth shared by p1_engine.cuh, decode_tile.cuh, prefill_bf16_engine.cuh,
// and prefill_exl3_engine.cuh (zero duplicated routing, split-K, MMA, FWHT, or cp.async code).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#if !defined(__CUDACC_RTC__)
#include <cstddef>
#endif

#ifndef STR
#define STR(x) #x
#endif
#ifndef PRAGMA_UNROLL
#define PRAGMA_UNROLL _Pragma(STR(unroll))
#endif
#ifndef PRAGMA_UNROLL_COUNT
#define PRAGMA_UNROLL_COUNT(n) _Pragma(STR(unroll n))
#endif
#ifndef CUDA_INLINE
#define CUDA_INLINE __device__ __forceinline__
#endif

// Self-contained minimal bit-unpack helpers (kept outside humming/include/ so exact_wire csrc
// edits never invalidate unrelated humming cubin caches).
namespace q4k_f16 {

__constant__ uint32_t kNibbleMasks[2] = {0x000F000Fu, 0x00F000F0u};

CUDA_INLINE uint32_t scales_lo(const uint32_t *sw) { return sw[0] & 0x3F3F3F3Fu; }
CUDA_INLINE uint32_t scales_hi(const uint32_t *sw) { return (sw[2] & 0x0F0F0F0Fu) | ((sw[0] >> 2) & 0x30303030u); }
CUDA_INLINE uint32_t mins_lo(const uint32_t *sw) { return sw[1] & 0x3F3F3F3Fu; }
CUDA_INLINE uint32_t mins_hi(const uint32_t *sw) { return ((sw[2] >> 4) & 0x0F0F0F0Fu) | ((sw[1] >> 2) & 0x30303030u); }
CUDA_INLINE __half2 as_h2(uint32_t v) { return *reinterpret_cast<const __half2 *>(&v); }
CUDA_INLINE uint32_t as_u32(__half2 v) { return *reinterpret_cast<const uint32_t *>(&v); }
CUDA_INLINE uint32_t magic_pair(uint32_t v, uint32_t b0, uint32_t b1) {
  return __byte_perm(v, 0x64646464u, b0 | 0x40u | (b1 << 8) | 0x4000u);
}

}  // namespace q4k_f16

namespace iq3s_f16 {

CUDA_INLINE __half2 odd_scale(uint32_t s2) {
  const uint32_t cm = s2 * 0x10001u + 0x64016401u;
  return __hsub2(*reinterpret_cast<const __half2 *>(&cm), __float2half2_rn(1024.0f));
}

template <uint32_t kShift>
CUDA_INLINE uint32_t index_offset(const uint32_t *w, uint32_t p) {
  const uint32_t sh = p % 32, wi = p / 32;
  const uint32_t x = sh < kShift ? w[wi] << (kShift - sh)
                     : sh + 9 <= 32 ? w[wi] >> (sh - kShift) : __funnelshift_r(w[wi], w[wi + 1], sh - kShift);
  return x & (511u << kShift);
}

}  // namespace iq3s_f16

namespace sm120_unified {

// =================================================================================================
// 1. Cross-Arch PTX Primitives (SM75, SM80, SM86, SM87, SM89, SM90, SM120, SM121 — ZERO SM10x tensor-core/TMA)
// =================================================================================================

CUDA_INLINE uint32_t smem_u32(const void *ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

CUDA_INLINE void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

CUDA_INLINE void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

// Non-coherent streaming global loads (L1::no_allocate on SM80+; standard __ldg on SM75).
// ONLY for static read-only buffers (wire, dscale) — NEVER for predecessor-written PDL intermediates!
CUDA_INLINE uint32_t ld_nc_na_u32(const uint32_t *gmem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint32_t v;
  asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(gmem_ptr));
  return v;
#else
  return __ldg(gmem_ptr);
#endif
}

CUDA_INLINE uint4 ld_nc_na_v4(const uint4 *gmem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(gmem_ptr));
  return v;
#else
  return __ldg(gmem_ptr);
#endif
}

// Minimal pointer trait (NVRTC-safe without <type_traits>).
template <class T>
struct IsPtr {
  static constexpr bool value = false;
};
template <class T>
struct IsPtr<T *> {
  static constexpr bool value = true;
};
template <class T>
struct IsPtr<T *const> {
  static constexpr bool value = true;
};

// Plain coherent global loads for inter-launch PDL intermediates (ordered by griddepcontrol.wait):
// emits plain LDG.E / LDG.E.64 / LDG.E.128 (NOT .CONSTANT/.nc so ptxas cannot hoist across
// griddepcontrol.wait, and NOT .STRONG.GPU/.cg which adds unnecessary GPU-scope fence overhead).
CUDA_INLINE uint4 load_v4_coh(const uint4 *ptr) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr)
               : "memory");
  return v;
}

CUDA_INLINE uint2 load_v2_coh(const uint2 *ptr) {
  uint2 v;
  asm volatile("ld.global.v2.u32 {%0, %1}, [%2];\n"
               : "=r"(v.x), "=r"(v.y)
               : "l"(ptr)
               : "memory");
  return v;
}

CUDA_INLINE float load_f32_coh(const float *ptr) {
  float val = 0.0f;
  asm volatile("ld.global.f32 %0, [%1];\n" : "=f"(val) : "l"(ptr) : "memory");
  return val;
}

CUDA_INLINE int32_t load_i32_coh(const int32_t *ptr) {
  int32_t val = 0;
  asm volatile("ld.global.s32 %0, [%1];\n" : "=r"(val) : "l"(ptr) : "memory");
  return val;
}

CUDA_INLINE uint32_t load_u32_coh(const uint32_t *ptr) {
  uint32_t val = 0u;
  asm volatile("ld.global.u32 %0, [%1];\n" : "=r"(val) : "l"(ptr) : "memory");
  return val;
}

// Coherent L2-cached loads/stores strictly for intra-launch cross-CTA handoff (split-K & Option B).
CUDA_INLINE float4 load_f32x4_cg(const float *ptr) {
  float4 v;
  asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];\n"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(ptr)
               : "memory");
  return v;
}

CUDA_INLINE void store_f32x4_cg(float *ptr, float4 v) {
  asm volatile("st.global.cg.v4.f32 [%0], {%1, %2, %3, %4};\n"
               :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
               : "memory");
}

CUDA_INLINE void store_v2_cg(void *ptr, uint2 val) {
  asm volatile("st.global.cg.v2.u32 [%0], {%1, %2};\n"
               :: "l"(ptr), "r"(val.x), "r"(val.y)
               : "memory");
}

// Cross-arch IEEE-754 round-to-nearest-even FP32 -> BF16 (hardware cvt on SM80+, exact bit-math on SM75).
CUDA_INLINE uint16_t f32_to_bf16_bits(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const __nv_bfloat16 b = __float2bfloat16_rn(v);
  return *reinterpret_cast<const uint16_t *>(&b);
#else
  uint32_t u = __float_as_uint(v);
  if ((u & 0x7fffffffu) > 0x7f800000u) {
    return static_cast<uint16_t>((u >> 16) | 0x0040u);
  }
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
#endif
}

CUDA_INLINE __nv_bfloat16 f32_to_bf16_rn(float v) {
  const uint16_t bits = f32_to_bf16_bits(v);
  return *reinterpret_cast<const __nv_bfloat16 *>(&bits);
}

CUDA_INLINE uint32_t f32x2_to_bf16x2_u32(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const __nv_bfloat162 res = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t *>(&res);
#else
  return static_cast<uint32_t>(f32_to_bf16_bits(a)) |
         (static_cast<uint32_t>(f32_to_bf16_bits(b)) << 16);
#endif
}

// Fast native SM80+ BF16x2 arithmetic helpers (zero I2FP/F2FP in prefill weight decode; safe stubs on SM75).
CUDA_INLINE uint32_t bf16x2_splat(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const __nv_bfloat162 r = __float2bfloat162_rn(v);
  return *reinterpret_cast<const uint32_t *>(&r);
#else
  const uint32_t b = f32_to_bf16_bits(v);
  return b | (b << 16);
#endif
}

CUDA_INLINE uint32_t bf16x2_add(uint32_t a, uint32_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const __nv_bfloat162 r = __hadd2(
      *reinterpret_cast<const __nv_bfloat162 *>(&a),
      *reinterpret_cast<const __nv_bfloat162 *>(&b));
  return *reinterpret_cast<const uint32_t *>(&r);
#else
  (void)a; (void)b;
  __trap();
  return 0u;
#endif
}

CUDA_INLINE uint32_t bf16x2_mul(uint32_t a, uint32_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const __nv_bfloat162 r = __hmul2(
      *reinterpret_cast<const __nv_bfloat162 *>(&a),
      *reinterpret_cast<const __nv_bfloat162 *>(&b));
  return *reinterpret_cast<const uint32_t *>(&r);
#else
  (void)a; (void)b;
  __trap();
  return 0u;
#endif
}

CUDA_INLINE uint32_t bf16x2_fma(uint32_t a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const __nv_bfloat162 r = __hfma2(
      *reinterpret_cast<const __nv_bfloat162 *>(&a),
      *reinterpret_cast<const __nv_bfloat162 *>(&b),
      *reinterpret_cast<const __nv_bfloat162 *>(&c));
  return *reinterpret_cast<const uint32_t *>(&r);
#else
  (void)a; (void)b; (void)c;
  __trap();
  return 0u;
#endif
}

// BF16x2 unpack + portable FP16/BF16 activation I/O + exact power-of-2 FP16 activation encoder.
CUDA_INLINE void bf16x2_to_f32x2(uint32_t w, float &a, float &b) {
  a = __uint_as_float(w << 16);
  b = __uint_as_float(w & 0xffff0000u);
}

template <typename ActT>
struct ActIO;

template <>
struct ActIO<__nv_bfloat16> {
  CUDA_INLINE static float to_f32(__nv_bfloat16 v) {
    const uint16_t bits = *reinterpret_cast<const uint16_t *>(&v);
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
  }

  CUDA_INLINE static __nv_bfloat16 from_f32_rn(float v) {
    return f32_to_bf16_rn(v);
  }

  CUDA_INLINE static void pair_to_f32(uint32_t w, float &a, float &b) {
    bf16x2_to_f32x2(w, a, b);
  }

  CUDA_INLINE static uint32_t pair_from_f32_u32(float a, float b) {
    return f32x2_to_bf16x2_u32(a, b);
  }

  CUDA_INLINE static __nv_bfloat16 load_cg(const __nv_bfloat16 *ptr) {
    uint16_t bits = 0u;
    asm volatile("ld.global.cg.u16 %0, [%1];\n" : "=h"(bits) : "l"(ptr) : "memory");
    return *reinterpret_cast<const __nv_bfloat16 *>(&bits);
  }

  CUDA_INLINE static void store_cg(__nv_bfloat16 *ptr, __nv_bfloat16 val) {
    const uint16_t bits = *reinterpret_cast<const uint16_t *>(&val);
    asm volatile("st.global.cg.u16 [%0], %1;\n" :: "l"(ptr), "h"(bits) : "memory");
  }

  CUDA_INLINE static void load8_coh(float (&v)[8], const __nv_bfloat16 *p) {
    const uint4 raw = load_v4_coh(reinterpret_cast<const uint4 *>(p));
    pair_to_f32(raw.x, v[0], v[1]);
    pair_to_f32(raw.y, v[2], v[3]);
    pair_to_f32(raw.z, v[4], v[5]);
    pair_to_f32(raw.w, v[6], v[7]);
  }

  CUDA_INLINE static void load4_coh(float (&v)[4], const __nv_bfloat16 *p) {
    const uint2 raw = load_v2_coh(reinterpret_cast<const uint2 *>(p));
    pair_to_f32(raw.x, v[0], v[1]);
    pair_to_f32(raw.y, v[2], v[3]);
  }

  template <bool kCoherent>
  CUDA_INLINE static void store4(__nv_bfloat16 *p, const float (&v)[4]) {
    const uint2 ov = make_uint2(pair_from_f32_u32(v[0], v[1]), pair_from_f32_u32(v[2], v[3]));
    if constexpr (kCoherent) {
      store_v2_cg(p, ov);
    } else {
      *reinterpret_cast<uint2 *>(p) = ov;
    }
  }

  CUDA_INLINE static void store8(__nv_bfloat16 *p, const float (&v)[8]) {
    uint4 ov;
    ov.x = pair_from_f32_u32(v[0], v[1]);
    ov.y = pair_from_f32_u32(v[2], v[3]);
    ov.z = pair_from_f32_u32(v[4], v[5]);
    ov.w = pair_from_f32_u32(v[6], v[7]);
    *reinterpret_cast<uint4 *>(p) = ov;
  }
};

template <>
struct ActIO<__half> {
  CUDA_INLINE static float to_f32(__half v) {
    return __half2float(v);
  }

  CUDA_INLINE static __half from_f32_rn(float v) {
    return __float2half_rn(v);
  }

  CUDA_INLINE static void pair_to_f32(uint32_t w, float &a, float &b) {
    const float2 f = __half22float2(*reinterpret_cast<const __half2 *>(&w));
    a = f.x;
    b = f.y;
  }

  CUDA_INLINE static uint32_t pair_from_f32_u32(float a, float b) {
    const __half2 r = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t *>(&r);
  }

  CUDA_INLINE static __half load_cg(const __half *ptr) {
    uint16_t bits = 0u;
    asm volatile("ld.global.cg.u16 %0, [%1];\n" : "=h"(bits) : "l"(ptr) : "memory");
    return *reinterpret_cast<const __half *>(&bits);
  }

  CUDA_INLINE static void store_cg(__half *ptr, __half val) {
    const uint16_t bits = *reinterpret_cast<const uint16_t *>(&val);
    asm volatile("st.global.cg.u16 [%0], %1;\n" :: "l"(ptr), "h"(bits) : "memory");
  }

  CUDA_INLINE static void load8_coh(float (&v)[8], const __half *p) {
    const uint4 raw = load_v4_coh(reinterpret_cast<const uint4 *>(p));
    pair_to_f32(raw.x, v[0], v[1]);
    pair_to_f32(raw.y, v[2], v[3]);
    pair_to_f32(raw.z, v[4], v[5]);
    pair_to_f32(raw.w, v[6], v[7]);
  }

  CUDA_INLINE static void load4_coh(float (&v)[4], const __half *p) {
    const uint2 raw = load_v2_coh(reinterpret_cast<const uint2 *>(p));
    pair_to_f32(raw.x, v[0], v[1]);
    pair_to_f32(raw.y, v[2], v[3]);
  }

  template <bool kCoherent>
  CUDA_INLINE static void store4(__half *p, const float (&v)[4]) {
    const uint2 ov = make_uint2(pair_from_f32_u32(v[0], v[1]), pair_from_f32_u32(v[2], v[3]));
    if constexpr (kCoherent) {
      store_v2_cg(p, ov);
    } else {
      *reinterpret_cast<uint2 *>(p) = ov;
    }
  }

  CUDA_INLINE static void store8(__half *p, const float (&v)[8]) {
    uint4 ov;
    ov.x = pair_from_f32_u32(v[0], v[1]);
    ov.y = pair_from_f32_u32(v[2], v[3]);
    ov.z = pair_from_f32_u32(v[4], v[5]);
    ov.w = pair_from_f32_u32(v[6], v[7]);
    *reinterpret_cast<uint4 *>(p) = ov;
  }
};

// Typed EXL3 transform descriptors passed BY VALUE as 16-byte CUDA kernel parameters.
struct Exl3ActAux {
  const half *su;   // nullptr disables input sign/Hadamard transform
  uint32_t stride;  // 0 for shared su across experts; kShapeK for per-expert su
};

struct Exl3OutAux {
  const half *sv;   // nullptr disables output Hadamard/sv transform
  uint32_t stride;  // 0 for shared sv across experts; kShapeN for per-expert sv
};

struct Exl3PreHadAux {
  const float *xh_pow2;  // 2D (rows, kShapeK/256) per-256-K-chunk guard scale from had128_in(kPerChunk=true)
  uint32_t grouped_src;  // 0: xh indexed by token row (shared su13 w13); 1: indexed by grouped slot
};

static_assert(sizeof(Exl3ActAux) == 16u, "Exl3ActAux size must be 16 bytes");
static_assert(sizeof(Exl3OutAux) == 16u, "Exl3OutAux size must be 16 bytes");
static_assert(sizeof(Exl3PreHadAux) == 16u, "Exl3PreHadAux size must be 16 bytes");
#if !defined(__CUDACC_RTC__)
static_assert(offsetof(Exl3ActAux, stride) == 8u, "Exl3ActAux::stride offset must be 8");
static_assert(offsetof(Exl3OutAux, stride) == 8u, "Exl3OutAux::stride offset must be 8");
static_assert(offsetof(Exl3PreHadAux, grouped_src) == 8u, "Exl3PreHadAux::grouped_src offset must be 8");
#endif

CUDA_INLINE uint4 encode8_f16(const float (&v)[8], int e) {
  const float down = __uint_as_float(static_cast<uint32_t>(127 - e) << 23);
  uint32_t h[4];
  PRAGMA_UNROLL
  for (uint32_t j = 0u; j < 4u; j++) {
    float a = v[2u * j], b = v[2u * j + 1u];
    if (e != 0) {
      asm("mul.rn.f32 %0, %0, %1;" : "+f"(a) : "f"(down));
      asm("mul.rn.f32 %0, %0, %1;" : "+f"(b) : "f"(down));
    }
    const __half2 hv = __floats2half2_rn(a, b);
    h[j] = *reinterpret_cast<const uint32_t *>(&hv);
  }
  return make_uint4(h[0], h[1], h[2], h[3]);
}

CUDA_INLINE float amax8(const float (&v)[8]) {
  float amax = 0.0f;
  PRAGMA_UNROLL
  for (uint32_t i = 0u; i < 8u; i++) amax = fmaxf(amax, fabsf(v[i]));
  return amax;
}

CUDA_INLINE float pow2_f32(int e) {
  return __uint_as_float(static_cast<uint32_t>(127 + e) << 23);
}

CUDA_INLINE void cp_async_16(void *smem_ptr, const void *gmem_ptr, bool pred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t addr = smem_u32(smem_ptr);
  const uint32_t src_bytes = pred ? 16u : 0u;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(addr), "l"(gmem_ptr), "r"(src_bytes) : "memory");
#else
  *reinterpret_cast<uint4 *>(smem_ptr) = pred ? *reinterpret_cast<const uint4 *>(gmem_ptr) : make_uint4(0u, 0u, 0u, 0u);
#endif
}

// L1-cached 16B async copy (ideal for prefill x activations reused across N-tiles and top-k experts).
CUDA_INLINE void cp_async_16_ca(void *smem_ptr, const void *gmem_ptr, bool pred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t addr = smem_u32(smem_ptr);
  const uint32_t src_bytes = pred ? 16u : 0u;
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(addr), "l"(gmem_ptr), "r"(src_bytes) : "memory");
#else
  *reinterpret_cast<uint4 *>(smem_ptr) = pred ? *reinterpret_cast<const uint4 *>(gmem_ptr) : make_uint4(0u, 0u, 0u, 0u);
#endif
}

CUDA_INLINE void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int kWait>
CUDA_INLINE void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;\n" :: "n"(kWait) : "memory");
#endif
}

CUDA_INLINE void ldmatrix_x4(uint32_t (&r)[4], const void *smem_ptr) {
  const uint32_t addr = smem_u32(smem_ptr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}

CUDA_INLINE void ldmatrix_x2(uint32_t (&r)[2], const void *smem_ptr) {
  const uint32_t addr = smem_u32(smem_ptr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(addr));
}

// Exact FP16 Tensor Core m16n8k16 MMA across SM75..SM121:
//   - SM80..SM121: native 1x mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
//   - SM75 (Turing): 2x mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 (identical fragment layout!)
CUDA_INLINE void mma_m16n8k16_f32_f16(const uint32_t (&a)[4], const uint32_t (&b)[2], float (&c)[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
      "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(a[2]), "r"(a[3]), "r"(b[1]));
#else
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

CUDA_INLINE void mma_m16n8k16_f32_bf16(const uint32_t (&a)[4], const uint32_t (&b)[2], float (&c)[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
  (void)a; (void)b; (void)c;
  __trap();
#endif
}

CUDA_INLINE void mma_m16n8k16_f16_f16(
    const uint32_t (&a)[4], const uint32_t (&b)[2], uint32_t (&c)[2]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
      "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
      : "+r"(c[0]), "+r"(c[1])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
  (void)a; (void)b; (void)c;
  __trap();
#endif
}

// =================================================================================================
// 2. Scalar / Vector Numeric Helpers (SiLU, Range-Safe Exponent Guard & Folds)
// =================================================================================================

// Accurate FP32 SiLU*up with optional SwiGLU clamp (matches torch.ops._C.silu_and_mul).
CUDA_INLINE float silu_mul_f32(float g, float u, float clamp_limit) {
  if (clamp_limit > 0.0f) {
    g = fminf(g, clamp_limit);
    u = fmaxf(fminf(u, clamp_limit), -clamp_limit);
  }
  const float s = g / (1.0f + expf(-g));
  return s * u;
}

// Activation kind for exact-wire MoE w2 prologues and grouped prefill activation.
constexpr uint32_t kMoeActNone = 0u;
constexpr uint32_t kMoeActSiluMul = 1u;
constexpr uint32_t kMoeActClampedRelu2 = 2u;

// Tanh soft-clamped squared ReLU matching vLLM MoEActivation.CLAMPED_RELU2_NO_MUL:
//   clamped = ActT(clamp_limit * tanh(x / clamp_limit)); ActT(relu(clamped)^2).
template <typename ActT = __nv_bfloat16>
CUDA_INLINE float clamped_relu2_f32(float x, float clamp_limit) {
  if (isnan(x)) return x;
  if (x <= 0.0f) return 0.0f;
  const float raw = clamp_limit * tanhf(x / clamp_limit);
  const float c = ActIO<ActT>::to_f32(ActIO<ActT>::from_f32_rn(raw));
  return ActIO<ActT>::to_f32(ActIO<ActT>::from_f32_rn(c * c));
}

// Always-normalize exact power-of-2 guard exponent for BF16/FP16 -> FP16 activation conversion:
// When unclamped (e in [-120, kMaxExp]), maps any finite amax > 0 into [2^14, 2^15), giving 28 bits
// of full-precision normal FP16 dynamic range ([amax * 2^-28, amax]; conservative floor 24 bits near
// clamp) plus 10 bits of FP16 subnormal range (38 bits non-zero total; max |x_fp16| <= 65504 and
// max int64 group sum <= 32 * 65504 * 2^24 < 2^45 << 2^63).
// Default kMaxExp = 112 keeps GGUF decode bit-identical; SwiGLU w2 and EXL3 pass kMaxExp = 113.
template <int kMaxExp = 112, int kTargetExp = 14>
CUDA_INLINE int guard_exponent_bidir(float amax) {
  if (!(amax > 0.0f) || !isfinite(amax)) {
    return 0;
  }
  const int biased = static_cast<int>((__float_as_uint(amax) >> 23) & 255u);
  const int e = (biased - 127) - kTargetExp;
  return max(-120, min(kMaxExp, e));
}

// Range-safe FP32 3-way product (p * d * pow2) where p is the normalized MMA partial (~[2^14, 2^22]):
// When d and pow2 have opposite exponent signs (e.g. MXFP4 d=2^115 with pow2=2^-14, or tiny d=2^-120
// with pow2=2^+100), multiply (d * pow2) first to cancel exponents and prevent spurious FP32 overflow/underflow;
// otherwise keep (p * d) * pow2 so 0 * (huge * huge = inf) never creates NaN.
CUDA_INLINE float mul3_safe_f32(float p, float d, float pow2) {
  const float ad = fabsf(d);
  const bool opp = ((ad > 1.0f) && (pow2 < 1.0f)) || ((ad < 1.0f) && (pow2 > 1.0f));
  return opp ? (p * (d * pow2)) : ((p * d) * pow2);
}

// Bit-exact orthonormal 128-point Sylvester FWHT in FP32 matching `ora_vllm format specs.core.hadamard.fwht128`.
// For extreme finite inputs (|v| > 1e35f), pre-scales by exact 2^-10 before the butterfly and
// multiplies ONLY by kInvSqrt128 (0x3DB504F3u), returning scale_down=true so callers defer the
// 2^+10 restoration into power-of-2 guard exponents or post-sv mul3_safe_f32 without FP32 overflow.
// When `pre_scaled` is true, the caller already applied exact 2^-10 before `x * su` to guard |su| > 1.
// Reduces bmax across all 32 lanes (256-K chunk) so both 128-blocks share one chunk-wide exponent.
CUDA_INLINE bool fwht128_8x16_ex(float (&v)[8], uint32_t lane, bool pre_scaled = false) {
  const float kInvSqrt128 = __uint_as_float(0x3DB504F3u);
  bool scale_down = pre_scaled;
  if (!pre_scaled) {
    float bmax = amax8(v);
    bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 1));
    bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 2));
    bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 4));
    bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 8));
    bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 16));
    scale_down = (bmax > 1e35f) && isfinite(bmax);
    if (scale_down) {
      constexpr float kDown = 9.765625e-4f;  // exact 2^-10
      PRAGMA_UNROLL
      for (uint32_t i = 0u; i < 8u; i++) v[i] *= kDown;
    }
  }

  // Stage 0 (stride 1)
  PRAGMA_UNROLL
  for (uint32_t i = 0u; i < 8u; i += 2u) {
    const float a = v[i], b = v[i + 1u];
    v[i] = a + b;
    v[i + 1u] = a - b;
  }
  // Stage 1 (stride 2)
  PRAGMA_UNROLL
  for (uint32_t b0 = 0u; b0 < 8u; b0 += 4u) {
    const float a0 = v[b0], b0v = v[b0 + 2u];
    const float a1 = v[b0 + 1u], b1v = v[b0 + 3u];
    v[b0] = a0 + b0v;
    v[b0 + 2u] = a0 - b0v;
    v[b0 + 1u] = a1 + b1v;
    v[b0 + 3u] = a1 - b1v;
  }
  // Stage 2 (stride 4)
  PRAGMA_UNROLL
  for (uint32_t i = 0u; i < 4u; i++) {
    const float a = v[i], b = v[i + 4u];
    v[i] = a + b;
    v[i + 4u] = a - b;
  }
  // Stages 3..6 (strides 8, 16, 32, 64 -> lane XOR masks 1, 2, 4, 8 within each 16-lane half-warp)
  PRAGMA_UNROLL
  for (uint32_t mask = 1u; mask <= 8u; mask <<= 1) {
    const bool hi = (lane & mask) != 0u;
    PRAGMA_UNROLL
    for (uint32_t i = 0u; i < 8u; i++) {
      const float o = __shfl_xor_sync(0xffffffffu, v[i], mask);
      v[i] = hi ? (o - v[i]) : (v[i] + o);
    }
  }
  PRAGMA_UNROLL
  for (uint32_t i = 0u; i < 8u; i++) v[i] *= kInvSqrt128;
  return scale_down;
}

CUDA_INLINE bool fwht128_4x32_ex(float (&v)[4], uint32_t lane, bool pre_scaled = false) {
  const float kInvSqrt128 = __uint_as_float(0x3DB504F3u);
  bool scale_down = pre_scaled;
  if (!pre_scaled) {
    float bmax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 1));
    bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 2));
    bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 4));
    bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 8));
    bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 16));
    scale_down = (bmax > 1e35f) && isfinite(bmax);
    if (scale_down) {
      constexpr float kDown = 9.765625e-4f;  // exact 2^-10
      v[0] *= kDown;
      v[1] *= kDown;
      v[2] *= kDown;
      v[3] *= kDown;
    }
  }

  // Stages 0..1 (strides 1, 2 in registers)
  const float s0 = v[0] + v[1];
  const float d0 = v[0] - v[1];
  const float s1 = v[2] + v[3];
  const float d1 = v[2] - v[3];
  v[0] = s0 + s1;
  v[1] = d0 + d1;
  v[2] = s0 - s1;
  v[3] = d0 - d1;

  // Stages 2..6 (strides 4, 8, 16, 32, 64 -> lane XOR masks 1, 2, 4, 8, 16 across all 32 lanes)
  PRAGMA_UNROLL
  for (uint32_t mask = 1u; mask < 32u; mask <<= 1) {
    const bool hi = (lane & mask) != 0u;
    PRAGMA_UNROLL
    for (uint32_t i = 0u; i < 4u; i++) {
      const float o = __shfl_xor_sync(0xffffffffu, v[i], mask);
      v[i] = hi ? (o - v[i]) : (v[i] + o);
    }
  }
  v[0] *= kInvSqrt128;
  v[1] *= kInvSqrt128;
  v[2] *= kInvSqrt128;
  v[3] *= kInvSqrt128;
  return scale_down;
}

// Shared warp-count rule for dense & grouped EXL3 input Hadamard transforms.
// Keeps 8 warps for grouped MoE and K <= 8192 (preserving existing cubins bit-for-bit);
// scales dense K > 8192 up to 32 warps (even count) so kMaxBpw <= 8 fits 1-pass register cache.
constexpr uint32_t exl3_had128_warps(uint32_t shape_k, bool grouped) {
  const uint32_t n_blocks = shape_k / 128u;
  if (grouped || n_blocks <= 64u) {
    return (n_blocks >= 8u) ? 8u : n_blocks;
  }
  const uint32_t need = (n_blocks + 7u) / 8u;
  const uint32_t even = (need + 1u) & ~1u;
  return (even > 32u) ? 32u : even;
}

// Output-side 128-point FWHT + sv application with deferred power-of-2 restoration via mul3_safe_f32,
// so sv < 1 cancels large restore factors (e.g. 2^40, 2^10, xh_pow2) before FP32 overflow.
CUDA_INLINE void fwht128_4x32_apply_sv(
    float (&v)[4], uint32_t lane, const float (&sv)[4], float extra_pow2) {
  const bool scale_down = fwht128_4x32_ex(v, lane);
  const float restore = scale_down ? (extra_pow2 * 1024.0f) : extra_pow2;
  PRAGMA_UNROLL
  for (uint32_t i = 0u; i < 4u; i++) {
    v[i] = mul3_safe_f32(v[i], sv[i], restore);
  }
}

// Shared dense EXL3 epilogue helpers: load 4 sv & optional bias values per lane and apply
// output H_128 + sv + power-of-2 restoration + bias before storing 4 ActT outputs.
template <typename ActT>
CUDA_INLINE void exl3_load_sv_bias(
    const half *sv, const ActT *bias, uint32_t global_row_base, uint32_t lane,
    float (&sv_v)[4], float (&bias_v)[4]) {
  if (sv != nullptr) {
    const uint2 sv_raw = load_v2_coh(reinterpret_cast<const uint2 *>(sv + global_row_base + 4u * lane));
    const float2 sv01 = __half22float2(*reinterpret_cast<const __half2 *>(&sv_raw.x));
    const float2 sv23 = __half22float2(*reinterpret_cast<const __half2 *>(&sv_raw.y));
    sv_v[0] = sv01.x;
    sv_v[1] = sv01.y;
    sv_v[2] = sv23.x;
    sv_v[3] = sv23.y;
  }
  if (bias != nullptr) {
    ActIO<ActT>::load4_coh(bias_v, bias + global_row_base + 4u * lane);
  }
}

template <typename ActT>
CUDA_INLINE void exl3_finish_and_store(
    float (&ov)[4], const float (&sv_v)[4], const float (&bias_v)[4],
    bool has_sv, bool has_bias, float pw, uint32_t lane,
    ActT *__restrict__ y, size_t row_idx, uint32_t y_stride, uint32_t global_row_base) {
  if (has_sv) {
    fwht128_4x32_apply_sv(ov, lane, sv_v, pw);
  } else if (pw != 1.0f) {
    PRAGMA_UNROLL
    for (uint32_t j = 0u; j < 4u; j++) ov[j] *= pw;
  }
  if (has_bias) {
    PRAGMA_UNROLL
    for (uint32_t j = 0u; j < 4u; j++) ov[j] += bias_v[j];
  }
  ActT *dst = y + row_idx * y_stride + global_row_base + 4u * lane;
  ActIO<ActT>::template store4<false>(dst, ov);
}

// Input-side 128-element block transform (su + pre-multiplication 2^-10 overflow guard + FWHT128)
// shared by sm120_moe_had128_in_grouped and parallel 8-warp direct decode. Returns true iff the
// block was pre-scaled by exact 2^-10 (restored via deferred guard exponent).
CUDA_INLINE bool exl3_apply_su_fwht128_4x32(
    float (&v)[4], const half *su_ptr, uint32_t lane) {
  if (su_ptr == nullptr) return false;
  const uint2 su_raw = load_v2_coh(reinterpret_cast<const uint2 *>(su_ptr));
  const float2 s01 = __half22float2(*reinterpret_cast<const __half2 *>(&su_raw.x));
  const float2 s23 = __half22float2(*reinterpret_cast<const __half2 *>(&su_raw.y));
  float xmax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
  float smax = fmaxf(fmaxf(fabsf(s01.x), fabsf(s01.y)), fmaxf(fabsf(s23.x), fabsf(s23.y)));
  PRAGMA_UNROLL
  for (uint32_t sh = 1u; sh < 32u; sh <<= 1) {
    xmax = fmaxf(xmax, __shfl_xor_sync(0xffffffffu, xmax, sh));
    smax = fmaxf(smax, __shfl_xor_sync(0xffffffffu, smax, sh));
  }
  const bool pre_down =
      isfinite(xmax) && isfinite(smax) && ((xmax > 1e33f) || (xmax * smax > 1e35f));
  if (pre_down) {
    constexpr float kDown = 9.765625e-4f;  // exact 2^-10
    v[0] *= kDown;
    v[1] *= kDown;
    v[2] *= kDown;
    v[3] *= kDown;
  }
  v[0] *= s01.x;
  v[1] *= s01.y;
  v[2] *= s23.x;
  v[3] *= s23.y;
  return fwht128_4x32_ex(v, lane, pre_down);
}

// Encode 4 FP32 values (optionally scaled by exact power-of-2 d_blk) into a kExl3-permuted FP16
// uint2 matching MMA m16n8k16 operand B layout ({p0,p4,p1,p5,p2,p6,p3,p7} per 16-element K-slab).
CUDA_INLINE uint2 exl3_encode_perm4_f16(
    const float (&v)[4], float d_blk, bool apply_scale, uint32_t lane) {
  float vt[4] = {v[0], v[1], v[2], v[3]};
  if (apply_scale) {
    PRAGMA_UNROLL
    for (uint32_t i = 0u; i < 4u; i++) {
      asm("mul.rn.f32 %0, %0, %1;" : "+f"(vt[i]) : "f"(d_blk));
    }
  }
  const __half2 h0_v = __floats2half2_rn(vt[0], vt[1]);
  const __half2 h1_v = __floats2half2_rn(vt[2], vt[3]);
  const uint32_t h0 = *reinterpret_cast<const uint32_t *>(&h0_v);
  const uint32_t h1 = *reinterpret_cast<const uint32_t *>(&h1_v);
  const uint32_t r4 = lane & 3u;
  const bool hi2 = (r4 & 2u) != 0u;
  const uint32_t src_lane = (lane & ~3u) | ((r4 & 1u) << 1) | (r4 >> 1);
  const uint32_t ex = __shfl_xor_sync(0xffffffffu, hi2 ? h0 : h1, 2);
  const uint32_t a_w = hi2 ? ex : h0;
  const uint32_t b_w = hi2 ? h1 : ex;
  return make_uint2(
      __shfl_sync(0xffffffffu, a_w, src_lane),
      __shfl_sync(0xffffffffu, b_w, src_lane));
}

// Fast exact FMA for (y + p * d * pow2): since pow2 is an exact power of 2, whenever d * pow2 is a
// normal IEEE-754 float (exp in [1, 254], zero mantissa rounding and cannot be 0/inf/NaN),
// fmaf(p, d * pow2, y) is 1 FFMA and bit-faithful; extreme exponents/zero fall back to mul3_safe_f32.
CUDA_INLINE float fma_mul3_safe_f32(float p, float d, float pow2, float y) {
  const float dp = d * pow2;
  const uint32_t exp = __float_as_uint(dp) & 0x7f800000u;
  if ((exp - 0x00800000u) < 0x7e800000u) {
    return fmaf(p, dp, y);
  }
  return y + mul3_safe_f32(p, d, pow2);
}

// FMA-compensated FP32 product difference (d * p - dm * min_dot) (1 FMUL + 2 FFMA + 1 FADD).
// Full-rate FP32 pipe (avoids SM120 1/64-rate FP64 stalls) and exact when `p` and `min_dot` match
// (e.g., uniform cancelling blocks). Note: `p` comes from hardware FP32 MMA accumulation, so prior
// MMA rounding on non-uniform cancelling activations is not undone.
CUDA_INLINE float fold_affine_f32_ef(float d, float p, float dm, float min_dot) {
  const float cd = dm * min_dot;
  const float err = fmaf(-dm, min_dot, cd);
  const float diff = fmaf(d, p, -cd);
  return diff + err;
}

// =================================================================================================
// 3. CTA-Level Deterministic Split-K & Range-Safe Epilogue Helpers (P1 Decode Engine)
// =================================================================================================

CUDA_INLINE void store_f32_cg(float *ptr, float val) {
  asm volatile("st.global.cg.f32 [%0], %1;\n" :: "l"(ptr), "f"(val) : "memory");
}

CUDA_INLINE float load_f32_cg(const float *ptr) {
  float val = 0.0f;
  asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(val) : "l"(ptr) : "memory");
  return val;
}

template <uint32_t kSplitK>
CUDA_INLINE bool splitk_arrive_is_last(uint32_t *c_ptr, uint32_t &s_is_last) {
  if constexpr (kSplitK == 1u) {
    return false;
  } else {
    __syncthreads();
    if (threadIdx.x == 0u) {
      uint32_t prev = 0u;
      asm volatile("atom.acq_rel.gpu.add.u32 %0, [%1], 1;\n"
                   : "=r"(prev)
                   : "l"(c_ptr)
                   : "memory");
      const bool last = (prev + 1u == kSplitK);
      if (last) {
        asm volatile("st.global.cg.u32 [%0], 0;\n" :: "l"(c_ptr) : "memory");
      }
      s_is_last = last ? 1u : 0u;
    }
    __syncthreads();
    return s_is_last != 0u;
  }
}

// Separate split-K buffers when kSplitK > 1 (safe across dynamic M changes without counter corruption):
//   - split_partials: pure scratch float[kSplitK, max_slots, kShapeN] (never needs zeroing)
//   - split_counters: dedicated zero-at-rest uint32[max_tiles, grid_x] (disjoint from split_partials)
template <uint32_t kShapeN, uint32_t kSplitK, typename ActT = __nv_bfloat16>
CUDA_INLINE void store_partial_or_out(
    ActT *__restrict__ y,
    float *__restrict__ split_partials,
    uint32_t slot,
    uint32_t row,
    float val,
    uint32_t split_idx,
    uint32_t max_slots,
    uint32_t y_stride = kShapeN) {
  if constexpr (kSplitK == 1u) {
    y[static_cast<size_t>(slot) * y_stride + row] = ActIO<ActT>::from_f32_rn(val);
  } else {
    const size_t idx = static_cast<size_t>(slot) * kShapeN + row;
    const size_t slot_stride = static_cast<size_t>(max_slots) * kShapeN;
    store_f32_cg(split_partials + static_cast<size_t>(split_idx) * slot_stride + idx, val);
  }
}

template <uint32_t kSplitK>
CUDA_INLINE bool splitk_cta_arrive_is_last(
    uint32_t *__restrict__ split_counters,
    uint32_t tile,
    uint32_t row_tile,
    uint32_t grid_x,
    uint32_t &s_is_last) {
  if constexpr (kSplitK == 1u) {
    return false;
  } else {
    return splitk_arrive_is_last<kSplitK>(
        split_counters + static_cast<size_t>(tile) * grid_x + row_tile, s_is_last);
  }
}

template <uint32_t kShapeN, uint32_t kSplitK, typename ActT = __nv_bfloat16>
CUDA_INLINE void reduce_splitk_val(
    ActT *__restrict__ y,
    const float *__restrict__ split_partials,
    uint32_t slot,
    uint32_t row,
    uint32_t max_slots,
    uint32_t y_stride = kShapeN) {
  const size_t idx = static_cast<size_t>(slot) * kShapeN + row;
  const size_t slot_stride = static_cast<size_t>(max_slots) * kShapeN;
  float sum = 0.0f;
  PRAGMA_UNROLL
  for (uint32_t s = 0u; s < kSplitK; s++) {
    sum += load_f32_cg(split_partials + static_cast<size_t>(s) * slot_stride + idx);
  }
  y[static_cast<size_t>(slot) * y_stride + row] = ActIO<ActT>::from_f32_rn(sum);
}

// Alignment- and tail-safe 8-element epilogue store from 16B-aligned SMEM s_src into
// y[slot * y_stride + global_col]. When kHasValidN == false, issues an unconditional 16B uint4
// store. When kHasValidN == true, vectorizes only when 8 live elements fit within valid_n AND
// the destination pointer is 16B-aligned; otherwise writes live elements scalar-wise (safe for
// odd contiguous N and strided column slices).
template <bool kHasValidN, typename ActT>
CUDA_INLINE void store_epi_vec8(
    ActT *__restrict__ y,
    const ActT *__restrict__ s_src,
    uint32_t slot,
    uint32_t y_stride,
    uint32_t global_col,
    uint32_t valid_n) {
  ActT *dst = y + static_cast<size_t>(slot) * y_stride + global_col;
  if constexpr (!kHasValidN) {
    (void)valid_n;
    *reinterpret_cast<uint4 *>(dst) = *reinterpret_cast<const uint4 *>(s_src);
  } else {
    if (global_col >= valid_n) return;
    if ((global_col + 8u <= valid_n) && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
      *reinterpret_cast<uint4 *>(dst) = *reinterpret_cast<const uint4 *>(s_src);
    } else {
      PRAGMA_UNROLL
      for (uint32_t j = 0u; j < 8u; j++) {
        if (global_col + j < valid_n) dst[j] = s_src[j];
      }
    }
  }
}

// =================================================================================================
// 4. Compact MoE Router & Weighted Finalize (Shared Across All Formats)
// =================================================================================================

constexpr uint32_t kRouteMaxExperts = 512u;
constexpr uint32_t kRouteMaxPairs = 131072u;
constexpr uint32_t kMetaHead = 6u;  // [0]=num_tiles, [1]=max_tiles, [2]=pairs, [3]=kT, [4]=e_off, [5]=e_local

CUDA_INLINE uint32_t meta_ints(uint32_t max_tiles, uint32_t pairs, uint32_t kT) {
  return kMetaHead + 2u * max_tiles + pairs + max_tiles * kT;
}

// Overflow-free local-expert check for any int32_t raw_e (requires e_off + e_local <= 0x7FFFFFFFu).
CUDA_INLINE bool decode_local_expert(
    int32_t raw_e, uint32_t e_off, uint32_t e_local, uint32_t &local_e) {
  const bool ok = (raw_e >= static_cast<int32_t>(e_off)) &&
                  (raw_e < static_cast<int32_t>(e_off + e_local));
  local_e = ok ? static_cast<uint32_t>(raw_e - static_cast<int32_t>(e_off)) : e_local;
  return ok;
}

// Resolve a routed expert id through an optional bucket remap table (`expert_remap[global_e] -> local_e | -1`).
// Returns true if this bucket owns the expert (`local_e in [0, e_local)`), false if another bucket owns it.
// Sets `bad = true` (caller traps) on any out-of-range id or corrupt table entry.
CUDA_INLINE bool resolve_remapped_expert(
    int32_t raw_e,
    const int32_t *expert_remap,
    uint32_t remap_len,
    uint32_t e_local,
    uint32_t &local_e,
    bool &bad) {
  bad = false;
  if (expert_remap == nullptr) {
    if (raw_e < 0 || static_cast<uint32_t>(raw_e) >= e_local) {
      bad = true;
      return false;
    }
    local_e = static_cast<uint32_t>(raw_e);
    return true;
  }
  if (raw_e < 0 || static_cast<uint32_t>(raw_e) >= remap_len) {
    bad = true;
    return false;
  }
  const int32_t mapped = load_i32_coh(expert_remap + raw_e);
  if (mapped == -1) {
    return false;
  }
  if (mapped < 0 || static_cast<uint32_t>(mapped) >= e_local) {
    bad = true;
    return false;
  }
  local_e = static_cast<uint32_t>(mapped);
  return true;
}

template <uint32_t kT>
__global__ void __launch_bounds__(1024, 1) sm120_moe_route(
    const int32_t *topk_ids,
    int32_t *__restrict__ meta,
    uint32_t m,
    uint32_t topk,
    uint32_t e_off,
    uint32_t e_local,
    uint32_t max_tiles) {
  __shared__ uint32_t cnt[kRouteMaxExperts];
  __shared__ uint32_t first_tile[kRouteMaxExperts];
  __shared__ uint32_t warp_tiles[32];
  __shared__ uint32_t warp_live[32];

  pdl_wait();

  const uint32_t pairs = m * topk;
  if (pairs > kRouteMaxPairs || e_local == 0u || e_local > kRouteMaxExperts || e_local > blockDim.x ||
      e_off > 0x7FFFFFFFu || static_cast<uint64_t>(e_off) + static_cast<uint64_t>(e_local) > 0x7FFFFFFFu) {
    if (threadIdx.x == 0u) __trap();
    return;
  }
  int32_t *tile_expert = meta + kMetaHead;
  int32_t *tile_live = tile_expert + max_tiles;
  int32_t *slot_of_pair = tile_live + max_tiles;
  int32_t *pair_of_slot = slot_of_pair + pairs;

  for (uint32_t e = threadIdx.x; e < e_local; e += blockDim.x) cnt[e] = 0u;
  __syncthreads();

  // Stage per-pair expert rank directly into slot_of_pair[p] (int32) so arbitrary M_tok (up to 131072 pairs)
  // routes in one launch with 0 extra SMEM and 0 int16 rank overflow.
  for (uint32_t p = threadIdx.x; p < pairs; p += blockDim.x) {
    uint32_t e = 0u;
    slot_of_pair[p] = decode_local_expert(load_i32_coh(topk_ids + p), e_off, e_local, e)
        ? static_cast<int32_t>(atomicAdd(&cnt[e], 1u))
        : -1;
  }
  __syncthreads();

  {
    const uint32_t e = threadIdx.x;
    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t ln = threadIdx.x & 31u;
    const uint32_t c = (e < e_local) ? cnt[e] : 0u;
    uint32_t tl = (c + kT - 1u) / kT;
    uint32_t lv = c;
    PRAGMA_UNROLL
    for (uint32_t d = 1u; d < 32u; d <<= 1) {
      const uint32_t t2 = __shfl_up_sync(0xffffffffu, tl, d);
      const uint32_t l2 = __shfl_up_sync(0xffffffffu, lv, d);
      if (ln >= d) {
        tl += t2;
        lv += l2;
      }
    }
    if (ln == 31u) {
      warp_tiles[wid] = tl;
      warp_live[wid] = lv;
    }
    __syncthreads();
    if (wid == 0u) {
      uint32_t wt = (ln < (blockDim.x >> 5)) ? warp_tiles[ln] : 0u;
      uint32_t wl = (ln < (blockDim.x >> 5)) ? warp_live[ln] : 0u;
      PRAGMA_UNROLL
      for (uint32_t d = 1u; d < 32u; d <<= 1) {
        const uint32_t t2 = __shfl_up_sync(0xffffffffu, wt, d);
        const uint32_t l2 = __shfl_up_sync(0xffffffffu, wl, d);
        if (ln >= d) {
          wt += t2;
          wl += l2;
        }
      }
      warp_tiles[ln] = wt;
      warp_live[ln] = wl;
    }
    __syncthreads();
    const uint32_t tb = wid ? warp_tiles[wid - 1u] : 0u;
    if (e < e_local) {
      first_tile[e] = tb + tl - (c + kT - 1u) / kT;
    }
    if (threadIdx.x == 0u) {
      const uint32_t total_t = warp_tiles[(blockDim.x >> 5) - 1u];
      if (total_t > max_tiles) __trap();
      meta[0] = static_cast<int32_t>(total_t);
      meta[1] = static_cast<int32_t>(max_tiles);  // Bind metadata to generating max_tiles!
      meta[2] = static_cast<int32_t>(pairs);      // Bind metadata to generating m * topk!
      meta[3] = static_cast<int32_t>(kT);         // Bind metadata to generating tile width kT!
      meta[4] = static_cast<int32_t>(e_off);      // Bind metadata to generating EP shard offset!
      meta[5] = static_cast<int32_t>(e_local);    // Bind metadata to generating local expert count!
    }
  }
  __syncthreads();

  // Populate tile_expert, tile_live, and write -1 ONLY to padded tail slots (avoids full-buffer memset).
  for (uint32_t e = threadIdx.x; e < e_local; e += blockDim.x) {
    const uint32_t c = cnt[e];
    const uint32_t nt = (c + kT - 1u) / kT;
    const uint32_t ft = first_tile[e];
    for (uint32_t j = 0u; j < nt; j++) {
      const uint32_t lv = min(kT, c - kT * j);
      tile_expert[ft + j] = static_cast<int32_t>(e);
      tile_live[ft + j] = static_cast<int32_t>(lv);
      for (uint32_t pad = lv; pad < kT; pad++) {
        pair_of_slot[(ft + j) * kT + pad] = -1;
      }
    }
  }
  __syncthreads();

  for (uint32_t p = threadIdx.x; p < pairs; p += blockDim.x) {
    const int32_t r = slot_of_pair[p];
    if (r >= 0) {
      uint32_t e = 0u;
      if (!decode_local_expert(load_i32_coh(topk_ids + p), e_off, e_local, e)) {
        __trap();
        return;
      }
      const uint32_t slot = kT * first_tile[e] + static_cast<uint32_t>(r);
      slot_of_pair[p] = static_cast<int32_t>(slot);
      pair_of_slot[slot] = static_cast<int32_t>(p);
    }
  }
  __syncthreads();
  if (threadIdx.x == 0u) pdl_launch_dependents();
}

// 3-pass 32-CTA parallel MoE router for large prefill batches (pairs >= 8192):
//   Pass 1 (32 CTAs x 256t): per-CTA SMEM histogram -> hist[b * e_local + e], writes local rank to slot_of_pair[p].
//   Pass 2 ( 1 CTA  x 512t): column-prefix sum over 32 CTAs -> hist[b, e] = CTA base slot, populates meta + tiles + pad.
//   Pass 3 (32 CTAs x 256t): parallel scatter slot_of_pair[p] & pair_of_slot[slot] = p.
constexpr uint32_t kRouteMultiCTAs = 32u;

template <uint32_t kMultiCTAs = kRouteMultiCTAs>
__global__ void __launch_bounds__(256) sm120_moe_route_p1_hist(
    const int32_t *topk_ids,
    int32_t *__restrict__ meta,
    uint32_t *__restrict__ hist,
    uint32_t m,
    uint32_t topk,
    uint32_t e_off,
    uint32_t e_local,
    uint32_t max_tiles) {
  __shared__ uint32_t cnt[kRouteMaxExperts];
  pdl_wait();
  const uint32_t pairs = m * topk;
  if (pairs > kRouteMaxPairs || e_local == 0u || e_local > kRouteMaxExperts ||
      e_off > 0x7FFFFFFFu || static_cast<uint64_t>(e_off) + static_cast<uint64_t>(e_local) > 0x7FFFFFFFu) {
    if (threadIdx.x == 0u) __trap();
    return;
  }
  for (uint32_t e = threadIdx.x; e < e_local; e += 256u) cnt[e] = 0u;
  __syncthreads();
  int32_t *slot_of_pair = meta + kMetaHead + 2u * max_tiles;
  const uint32_t chunk = (pairs + kMultiCTAs - 1u) / kMultiCTAs;
  const uint32_t p0 = blockIdx.x * chunk;
  const uint32_t p1 = min(pairs, p0 + chunk);
  for (uint32_t p = p0 + threadIdx.x; p < p1; p += 256u) {
    uint32_t e = 0u;
    slot_of_pair[p] = decode_local_expert(load_i32_coh(topk_ids + p), e_off, e_local, e)
        ? static_cast<int32_t>(atomicAdd(&cnt[e], 1u))
        : -1;
  }
  __syncthreads();
  for (uint32_t e = threadIdx.x; e < e_local; e += 256u) {
    hist[blockIdx.x * e_local + e] = cnt[e];
  }
  __syncthreads();
  if (threadIdx.x == 0u) pdl_launch_dependents();
}

template <uint32_t kT>
__global__ void __launch_bounds__(512, 1) sm120_moe_route_p2_scan(
    int32_t *__restrict__ meta,
    uint32_t *hist,
    uint32_t m,
    uint32_t topk,
    uint32_t e_off,
    uint32_t e_local,
    uint32_t max_tiles) {
  __shared__ uint32_t warp_tiles[16];
  pdl_wait();
  const uint32_t pairs = m * topk;
  if (pairs > kRouteMaxPairs || e_local == 0u || e_local > kRouteMaxExperts ||
      e_off > 0x7FFFFFFFu || static_cast<uint64_t>(e_off) + static_cast<uint64_t>(e_local) > 0x7FFFFFFFu) {
    if (threadIdx.x == 0u) __trap();
    return;
  }
  const uint32_t e = threadIdx.x;
  uint32_t tot = 0u;
  if (e < e_local) {
    PRAGMA_UNROLL
    for (uint32_t b = 0u; b < kRouteMultiCTAs; b++) {
      const uint32_t c = load_u32_coh(hist + b * e_local + e);
      hist[b * e_local + e] = tot;
      tot += c;
    }
  }
  const uint32_t wid = e >> 5, ln = e & 31u;
  const uint32_t nt = (e < e_local) ? ((tot + kT - 1u) / kT) : 0u;
  uint32_t tl = nt;
  PRAGMA_UNROLL
  for (uint32_t d = 1u; d < 32u; d <<= 1) {
    const uint32_t t2 = __shfl_up_sync(0xffffffffu, tl, d);
    if (ln >= d) tl += t2;
  }
  if (ln == 31u) warp_tiles[wid] = tl;
  __syncthreads();
  if (wid == 0u) {
    uint32_t wt = (ln < 16u) ? warp_tiles[ln] : 0u;
    PRAGMA_UNROLL
    for (uint32_t d = 1u; d < 16u; d <<= 1) {
      const uint32_t t2 = __shfl_up_sync(0xffffffffu, wt, d);
      if (ln >= d) wt += t2;
    }
    if (ln < 16u) warp_tiles[ln] = wt;
  }
  __syncthreads();
  const uint32_t ft = (wid ? warp_tiles[wid - 1u] : 0u) + tl - nt;
  if (e == 0u) {
    const uint32_t total_t = warp_tiles[15];
    if (total_t > max_tiles) __trap();
    meta[0] = static_cast<int32_t>(total_t);
    meta[1] = static_cast<int32_t>(max_tiles);
    meta[2] = static_cast<int32_t>(pairs);
    meta[3] = static_cast<int32_t>(kT);
    meta[4] = static_cast<int32_t>(e_off);
    meta[5] = static_cast<int32_t>(e_local);
  }
  __syncthreads();  // Prevent other threads from writing OOB tiles before thread 0's overflow trap.
  if (e < e_local) {
    const uint32_t base_slot = ft * kT;
    PRAGMA_UNROLL
    for (uint32_t b = 0u; b < kRouteMultiCTAs; b++) {
      hist[b * e_local + e] += base_slot;
    }
    int32_t *tile_expert = meta + kMetaHead;
    int32_t *tile_live = tile_expert + max_tiles;
    int32_t *pair_of_slot = tile_live + max_tiles + pairs;
    for (uint32_t j = 0u; j < nt; j++) {
      const uint32_t lv = min(kT, tot - kT * j);
      tile_expert[ft + j] = static_cast<int32_t>(e);
      tile_live[ft + j] = static_cast<int32_t>(lv);
      for (uint32_t pad = lv; pad < kT; pad++) {
        pair_of_slot[(ft + j) * kT + pad] = -1;
      }
    }
  }
  __syncthreads();
  if (threadIdx.x == 0u) pdl_launch_dependents();
}

template <uint32_t kMultiCTAs = kRouteMultiCTAs>
__global__ void __launch_bounds__(256) sm120_moe_route_p3_scatter(
    const int32_t *topk_ids,
    int32_t *meta,
    const uint32_t *hist,
    uint32_t m,
    uint32_t topk,
    uint32_t e_off,
    uint32_t e_local,
    uint32_t max_tiles) {
  __shared__ uint32_t base_s[kRouteMaxExperts];
  pdl_wait();
  const uint32_t pairs = m * topk;
  if (pairs > kRouteMaxPairs || e_local == 0u || e_local > kRouteMaxExperts ||
      e_off > 0x7FFFFFFFu || static_cast<uint64_t>(e_off) + static_cast<uint64_t>(e_local) > 0x7FFFFFFFu) {
    if (threadIdx.x == 0u) __trap();
    return;
  }
  for (uint32_t e = threadIdx.x; e < e_local; e += 256u) {
    base_s[e] = load_u32_coh(hist + blockIdx.x * e_local + e);
  }
  __syncthreads();
  int32_t *slot_of_pair = meta + kMetaHead + 2u * max_tiles;
  int32_t *pair_of_slot = slot_of_pair + pairs;
  const uint32_t chunk = (pairs + kMultiCTAs - 1u) / kMultiCTAs;
  const uint32_t p0 = blockIdx.x * chunk;
  const uint32_t p1 = min(pairs, p0 + chunk);
  for (uint32_t p = p0 + threadIdx.x; p < p1; p += 256u) {
    const int32_t r = load_i32_coh(slot_of_pair + p);
    if (r >= 0) {
      uint32_t e = 0u;
      if (!decode_local_expert(load_i32_coh(topk_ids + p), e_off, e_local, e)) {
        __trap();
        return;
      }
      const uint32_t slot = base_s[e] + static_cast<uint32_t>(r);
      slot_of_pair[p] = static_cast<int32_t>(slot);
      pair_of_slot[slot] = static_cast<int32_t>(p);
    }
  }
  __syncthreads();
  if (threadIdx.x == 0u) pdl_launch_dependents();
}

// Live-slot vectorized MoE activation on compact grouped y13 (8 rows/CTA along blockIdx.y).
// kActKind == kMoeActSiluMul (1): gated SiLU(gate)*up on (slot, 2*kInter) -> (slot, kInter).
// kActKind == kMoeActClampedRelu2 (2): non-gated tanh-clamped ReLU^2 on (slot, kInter) -> (slot, kInter).
template <uint32_t kInter, uint32_t kT, uint32_t kActKind = kMoeActSiluMul>
__global__ void __launch_bounds__(256) sm120_moe_silu_mul_grouped(
    const __nv_bfloat16 *y13,
    const int32_t *meta,
    __nv_bfloat16 *__restrict__ act_out,
    uint32_t m,
    uint32_t topk,
    uint32_t e_off,
    uint32_t e_local,
    uint32_t max_tiles,
    float clamp_limit) {
  static_assert(kInter % 8u == 0u && kT % 8u == 0u);
  constexpr uint32_t kVecsPerRow = kInter / 8u;
  constexpr uint32_t kRowsPerCTA = 8u;
  pdl_wait();
  if (threadIdx.x == 0u) pdl_launch_dependents();

  const uint32_t num_tiles = static_cast<uint32_t>(load_i32_coh(meta + 0));
  const uint32_t meta_max_tiles = static_cast<uint32_t>(load_i32_coh(meta + 1));
  const uint32_t meta_pairs = static_cast<uint32_t>(load_i32_coh(meta + 2));
  const uint32_t meta_kt = static_cast<uint32_t>(load_i32_coh(meta + 3));
  const uint32_t meta_e_off = static_cast<uint32_t>(load_i32_coh(meta + 4));
  const uint32_t meta_e_local = static_cast<uint32_t>(load_i32_coh(meta + 5));
  if (e_local == 0u || e_local > kRouteMaxExperts || e_off > 0x7FFFFFFFu ||
      static_cast<uint64_t>(e_off) + static_cast<uint64_t>(e_local) > 0x7FFFFFFFu ||
      meta_max_tiles != max_tiles || meta_pairs != m * topk || meta_kt != kT ||
      meta_e_off != e_off || meta_e_local != e_local || num_tiles > max_tiles) {
    if (threadIdx.x == 0u) __trap();
    return;
  }
  const uint32_t tile = blockIdx.x;
  if (tile >= num_tiles) return;
  const int32_t *tile_live = meta + kMetaHead + max_tiles;
  const uint32_t live = static_cast<uint32_t>(load_i32_coh(tile_live + tile));
  if (live == 0u || live > kT) {
    if (threadIdx.x == 0u) __trap();
    return;
  }
  const uint32_t row0 = blockIdx.y * kRowsPerCTA;
  if (row0 >= live) return;
  const uint32_t sub_live = min(kRowsPerCTA, live - row0);
  const uint32_t slot_base = tile * kT + row0;
  const uint32_t total_v = sub_live * kVecsPerRow;
  for (uint32_t idx = threadIdx.x; idx < total_v; idx += blockDim.x) {
    const uint32_t ltok = idx / kVecsPerRow;
    const uint32_t col_v = idx - ltok * kVecsPerRow;
    const uint32_t slot = slot_base + ltok;
    uint4 out_v;
    if constexpr (kActKind == kMoeActSiluMul) {
      const __nv_bfloat16 *gp = y13 + static_cast<size_t>(slot) * (2u * kInter) + col_v * 8u;
      const uint4 qg = load_v4_coh(reinterpret_cast<const uint4 *>(gp));
      const uint4 qu = load_v4_coh(reinterpret_cast<const uint4 *>(gp + kInter));
      float vg[8], vu[8];
      bf16x2_to_f32x2(qg.x, vg[0], vg[1]); bf16x2_to_f32x2(qg.y, vg[2], vg[3]);
      bf16x2_to_f32x2(qg.z, vg[4], vg[5]); bf16x2_to_f32x2(qg.w, vg[6], vg[7]);
      bf16x2_to_f32x2(qu.x, vu[0], vu[1]); bf16x2_to_f32x2(qu.y, vu[2], vu[3]);
      bf16x2_to_f32x2(qu.z, vu[4], vu[5]); bf16x2_to_f32x2(qu.w, vu[6], vu[7]);
      out_v.x = f32x2_to_bf16x2_u32(silu_mul_f32(vg[0], vu[0], clamp_limit), silu_mul_f32(vg[1], vu[1], clamp_limit));
      out_v.y = f32x2_to_bf16x2_u32(silu_mul_f32(vg[2], vu[2], clamp_limit), silu_mul_f32(vg[3], vu[3], clamp_limit));
      out_v.z = f32x2_to_bf16x2_u32(silu_mul_f32(vg[4], vu[4], clamp_limit), silu_mul_f32(vg[5], vu[5], clamp_limit));
      out_v.w = f32x2_to_bf16x2_u32(silu_mul_f32(vg[6], vu[6], clamp_limit), silu_mul_f32(vg[7], vu[7], clamp_limit));
    } else {
      static_assert(kActKind == kMoeActClampedRelu2, "Unsupported grouped MoE activation kind");
      const __nv_bfloat16 *yp = y13 + static_cast<size_t>(slot) * kInter + col_v * 8u;
      const uint4 qy = load_v4_coh(reinterpret_cast<const uint4 *>(yp));
      float vy[8];
      bf16x2_to_f32x2(qy.x, vy[0], vy[1]); bf16x2_to_f32x2(qy.y, vy[2], vy[3]);
      bf16x2_to_f32x2(qy.z, vy[4], vy[5]); bf16x2_to_f32x2(qy.w, vy[6], vy[7]);
      out_v.x = f32x2_to_bf16x2_u32(clamped_relu2_f32<__nv_bfloat16>(vy[0], clamp_limit), clamped_relu2_f32<__nv_bfloat16>(vy[1], clamp_limit));
      out_v.y = f32x2_to_bf16x2_u32(clamped_relu2_f32<__nv_bfloat16>(vy[2], clamp_limit), clamped_relu2_f32<__nv_bfloat16>(vy[3], clamp_limit));
      out_v.z = f32x2_to_bf16x2_u32(clamped_relu2_f32<__nv_bfloat16>(vy[4], clamp_limit), clamped_relu2_f32<__nv_bfloat16>(vy[5], clamp_limit));
      out_v.w = f32x2_to_bf16x2_u32(clamped_relu2_f32<__nv_bfloat16>(vy[6], clamp_limit), clamped_relu2_f32<__nv_bfloat16>(vy[7], clamp_limit));
    }
    *reinterpret_cast<uint4 *>(act_out + static_cast<size_t>(slot) * kInter + col_v * 8u) = out_v;
  }
}

// 4-warp tiled deterministic ascending top-k weighted finalize (128 threads, warp-0 parallel
// 32-entry metadata validation into SMEM).
//   - kColsPerCta == 256 (M <= 64): 2 adjacent cols/thread (coalesced 128B warp transactions,
//     4-way batched LDG.E.32 ILP), launching 4x more CTAs at small M to saturate SM count.
//   - kColsPerCta == 1024 (M > 64): 8 cols/thread (128-bit load8_coh / store8), keeping 4x
//     fewer CTAs at prefill batch sizes (M=128..8192) to avoid excess CTA launch/barrier cost.
template <uint32_t kHidden, typename ActT = __nv_bfloat16, uint32_t kColsPerCta = 256u>
__global__ void __launch_bounds__(128) sm120_moe_finalize(
    const ActT *y2,
    const float *topk_weights,
    const int32_t *topk_ids,
    const int32_t *meta,
    ActT *__restrict__ out,
    uint32_t m,
    uint32_t topk,
    uint32_t e_off,
    uint32_t e_local,
    uint32_t max_tiles,
    uint32_t kT,
    uint32_t y2_rows) {
  static_assert(kHidden % 8u == 0u);
  static_assert(kColsPerCta == 256u || kColsPerCta == 1024u,
                "sm120_moe_finalize supports kColsPerCta in {256, 1024}");
  constexpr uint32_t kHidden2 = kHidden / 2u;
  pdl_wait();
  const uint32_t tid = threadIdx.x;
  const uint32_t tok = blockIdx.y;
  if (tok >= m) return;
  const uint32_t col2 = blockIdx.x * 128u + tid;
  const uint32_t col8 = blockIdx.x * 1024u + tid * 8u;
  const bool col_ok = (kColsPerCta == 256u) ? (col2 < kHidden2) : (col8 < kHidden);

  constexpr uint32_t kInactiveSlot = 0xFFFFFFFFu;
  __shared__ uint32_t s_slot[32];
  __shared__ float s_w[32];
  __shared__ uint32_t s_active_slots;
  __shared__ uint32_t s_hdr_bad;

  if (tid == 0u) {
    uint32_t active_slots = y2_rows;
    uint32_t hdr_bad = 0u;
    if (e_local == 0u || e_local > kRouteMaxExperts || e_off > 0x7FFFFFFFu ||
        static_cast<uint64_t>(e_off) + static_cast<uint64_t>(e_local) > 0x7FFFFFFFu ||
        static_cast<uint64_t>(m) * static_cast<uint64_t>(topk) > 0x7FFFFFFFu) {
      hdr_bad = 1u;
    } else if (meta != nullptr) {
      const uint32_t pairs = m * topk;
      const uint32_t num_tiles = static_cast<uint32_t>(load_i32_coh(meta + 0));
      if (kT == 0u || num_tiles > max_tiles ||
          static_cast<uint32_t>(load_i32_coh(meta + 1)) != max_tiles ||
          static_cast<uint32_t>(load_i32_coh(meta + 2)) != pairs ||
          static_cast<uint32_t>(load_i32_coh(meta + 3)) != kT ||
          static_cast<uint32_t>(load_i32_coh(meta + 4)) != e_off ||
          static_cast<uint32_t>(load_i32_coh(meta + 5)) != e_local) {
        hdr_bad = 1u;
      } else {
        active_slots = num_tiles * kT;
      }
    }
    s_active_slots = active_slots;
    s_hdr_bad = hdr_bad;
    if (hdr_bad != 0u) __trap();
  }
  __syncthreads();
  if (s_hdr_bad != 0u) return;
  const uint32_t active_slots = s_active_slots;

  const uint32_t pairs = m * topk;
  const int32_t *tile_expert = (meta != nullptr) ? (meta + kMetaHead) : nullptr;
  const int32_t *tile_live = (meta != nullptr) ? (tile_expert + max_tiles) : nullptr;
  const int32_t *slot_of_pair = (meta != nullptr) ? (tile_live + max_tiles) : nullptr;
  const int32_t *pair_of_slot = (meta != nullptr) ? (slot_of_pair + pairs) : nullptr;
  const uint32_t *y2_u32 = reinterpret_cast<const uint32_t *>(y2);

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  float acc8[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (uint32_t j0 = 0u; j0 < topk; j0 += 32u) {
    const uint32_t batch_n = min(32u, topk - j0);
    if (tid < 32u) {
      uint32_t lane_slot = kInactiveSlot;
      float lane_w = 0.0f;
      bool lane_bad = false;
      if (tid < batch_n) {
        const uint32_t p = tok * topk + j0 + tid;
        uint32_t local_e = 0u;
        const bool is_local =
            decode_local_expert(load_i32_coh(topk_ids + p), e_off, e_local, local_e);
        if (slot_of_pair != nullptr) {
          const int32_t slot = load_i32_coh(slot_of_pair + p);
          if (slot < 0) {
            // Inactive mapping is only legal for legitimately remote EP pairs.
            if (is_local) lane_bad = true;
          } else if (!is_local) {
            lane_bad = true;
          } else {
            const uint32_t u_slot = static_cast<uint32_t>(slot);
            if (u_slot >= y2_rows || u_slot >= active_slots) {
              lane_bad = true;
            } else {
              const uint32_t tile = u_slot / kT;
              const uint32_t lt = u_slot - tile * kT;
              const uint32_t tl = static_cast<uint32_t>(load_i32_coh(tile_live + tile));
              const uint32_t te = static_cast<uint32_t>(load_i32_coh(tile_expert + tile));
              if (tl == 0u || tl > kT || lt >= tl || te != local_e ||
                  load_i32_coh(pair_of_slot + u_slot) != static_cast<int32_t>(p)) {
                lane_bad = true;
              } else {
                lane_slot = u_slot;
                lane_w = load_f32_coh(topk_weights + p);
              }
            }
          }
        } else if (is_local) {
          if (p >= y2_rows) {
            lane_bad = true;
          } else {
            lane_slot = p;
            lane_w = load_f32_coh(topk_weights + p);
          }
        }
        if (lane_bad) __trap();
        s_slot[tid] = lane_slot;
        s_w[tid] = lane_w;
      }
      if (__any_sync(0xffffffffu, lane_bad)) {
        if (tid == 0u) s_hdr_bad = 1u;
      }
    }
    __syncthreads();
    if (s_hdr_bad != 0u) return;

    if (col_ok) {
      if constexpr (kColsPerCta == 256u) {
        uint32_t bj = 0u;
        for (; bj + 4u <= batch_n; bj += 4u) {
          const uint32_t s0 = s_slot[bj + 0u];
          const uint32_t s1 = s_slot[bj + 1u];
          const uint32_t s2 = s_slot[bj + 2u];
          const uint32_t s3 = s_slot[bj + 3u];
          const float w0 = s_w[bj + 0u];
          const float w1 = s_w[bj + 1u];
          const float w2 = s_w[bj + 2u];
          const float w3 = s_w[bj + 3u];
          const uint32_t r0 =
              (s0 != kInactiveSlot) ? load_u32_coh(y2_u32 + static_cast<size_t>(s0) * kHidden2 + col2) : 0u;
          const uint32_t r1 =
              (s1 != kInactiveSlot) ? load_u32_coh(y2_u32 + static_cast<size_t>(s1) * kHidden2 + col2) : 0u;
          const uint32_t r2 =
              (s2 != kInactiveSlot) ? load_u32_coh(y2_u32 + static_cast<size_t>(s2) * kHidden2 + col2) : 0u;
          const uint32_t r3 =
              (s3 != kInactiveSlot) ? load_u32_coh(y2_u32 + static_cast<size_t>(s3) * kHidden2 + col2) : 0u;
          if (s0 != kInactiveSlot) {
            float a, b;
            ActIO<ActT>::pair_to_f32(r0, a, b);
            acc0 = fmaf(w0, a, acc0);
            acc1 = fmaf(w0, b, acc1);
          }
          if (s1 != kInactiveSlot) {
            float a, b;
            ActIO<ActT>::pair_to_f32(r1, a, b);
            acc0 = fmaf(w1, a, acc0);
            acc1 = fmaf(w1, b, acc1);
          }
          if (s2 != kInactiveSlot) {
            float a, b;
            ActIO<ActT>::pair_to_f32(r2, a, b);
            acc0 = fmaf(w2, a, acc0);
            acc1 = fmaf(w2, b, acc1);
          }
          if (s3 != kInactiveSlot) {
            float a, b;
            ActIO<ActT>::pair_to_f32(r3, a, b);
            acc0 = fmaf(w3, a, acc0);
            acc1 = fmaf(w3, b, acc1);
          }
        }
        for (; bj < batch_n; bj++) {
          const uint32_t s_bj = s_slot[bj];
          if (s_bj == kInactiveSlot) continue;
          const uint32_t r =
              load_u32_coh(y2_u32 + static_cast<size_t>(s_bj) * kHidden2 + col2);
          float a, b;
          ActIO<ActT>::pair_to_f32(r, a, b);
          const float w_bj = s_w[bj];
          acc0 = fmaf(w_bj, a, acc0);
          acc1 = fmaf(w_bj, b, acc1);
        }
      } else {
        for (uint32_t bj = 0u; bj < batch_n; bj++) {
          const uint32_t s_bj = s_slot[bj];
          if (s_bj == kInactiveSlot) continue;
          const float w_bj = s_w[bj];
          float v[8];
          ActIO<ActT>::load8_coh(v, y2 + static_cast<size_t>(s_bj) * kHidden + col8);
          PRAGMA_UNROLL
          for (uint32_t i = 0u; i < 8u; i++) acc8[i] = fmaf(w_bj, v[i], acc8[i]);
        }
      }
    }
    if (j0 + 32u < topk) __syncthreads();
  }
  if (tid == 0u) pdl_launch_dependents();
  if (col_ok) {
    if constexpr (kColsPerCta == 256u) {
      reinterpret_cast<uint32_t *>(out)[static_cast<size_t>(tok) * kHidden2 + col2] =
          ActIO<ActT>::pair_from_f32_u32(acc0, acc1);
    } else {
      ActIO<ActT>::store8(out + static_cast<size_t>(tok) * kHidden + col8, acc8);
    }
  }
}

}  // namespace sm120_unified
