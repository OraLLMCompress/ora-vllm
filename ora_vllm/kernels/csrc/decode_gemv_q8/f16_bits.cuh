#pragma once

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#ifndef CUDA_INLINE
#define CUDA_INLINE __device__ __forceinline__
#endif

#ifndef PRAGMA_UNROLL
#define PRAGMA_UNROLL _Pragma("unroll")
#endif

CUDA_INLINE float bf16_lo_as_float(uint32_t v) { return __uint_as_float(v << 16); }
CUDA_INLINE float bf16_hi_as_float(uint32_t v) { return __uint_as_float(v & 0xFFFF0000u); }

CUDA_INLINE float half_bits_as_float(uint32_t bits) {
  return __half2float(__ushort_as_half((unsigned short)bits));
}

template <uint32_t kBf16>
CUDA_INLINE float f16_bits_as_float(uint32_t bits16) {
  if constexpr (kBf16) {
    return __uint_as_float(bits16 << 16);
  } else {
    return half_bits_as_float(bits16);
  }
}

template <uint32_t kBf16>
CUDA_INLINE uint16_t f16_out_bits(float v) {
  if constexpr (kBf16) {
    return (uint16_t)__bfloat16_as_ushort(__float2bfloat16(v));
  } else {
    return (uint16_t)__half_as_ushort(__float2half(v));
  }
}
