#pragma once

#include "f16_bits.cuh"

// Shared split-K tail of the wire-native Q8_0 decode GEMV.
// decode_gemv_lattice / decode_gemv_qtip). Every kernel launches 256 threads
// per CTA with blockIdx.x = 64-n tile and blockIdx.y = K chunk; chunks
// accumulate exact fp32 partials into a (kSplitK, N) workspace and the last
// CTA per tile (self-resetting atomicInc counter, no per-launch zeroing)
// reduces and writes the 16-bit output — no second kernel, CUDA-graph safe.

// Reduce the 8 per-warp partials of the tile's 64 rows (smem_red is (8, 64))
// and either write the final 16-bit output (kSplitK == 1) or store the
// chunk's fp32 partial row. Caller must __syncthreads() after the smem_red
// stores and before this.
template <uint32_t kSplitK, uint32_t kOutBf16>
CUDA_INLINE void decode_gemv_reduce_warps(
    const float *smem_red, float *__restrict__ partials, uint16_t *__restrict__ out,
    uint32_t tile, uint32_t chunk, uint32_t shape_n) {
  if (threadIdx.x < 64) {
    float total = 0.0f;
    PRAGMA_UNROLL
    for (uint32_t wi = 0; wi < 8; wi++) {
      total += smem_red[wi * 64 + threadIdx.x];
    }
    if constexpr (kSplitK == 1) {
      out[tile * 64 + threadIdx.x] = f16_out_bits<kOutBf16>(total);
    } else {
      partials[chunk * shape_n + tile * 64 + threadIdx.x] = total;
    }
  }
}

// Last CTA of the tile reduces the chunk partials and writes the 16-bit out;
// atomicInc's wrap makes the counter self-resetting across launches.
// smem_last is a __shared__ flag provided by the caller.
template <uint32_t kSplitK, uint32_t kOutBf16>
CUDA_INLINE void decode_gemv_splitk_finalize(
    uint32_t &smem_last, const float *__restrict__ partials,
    uint32_t *__restrict__ counters, uint16_t *__restrict__ out, uint32_t tile,
    uint32_t shape_n) {
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    smem_last = atomicInc(&counters[tile], kSplitK - 1) == kSplitK - 1;
  }
  __syncthreads();
  if (smem_last && threadIdx.x < 64) {
    const uint32_t row = tile * 64 + threadIdx.x;
    float total = 0.0f;
    PRAGMA_UNROLL
    for (uint32_t ch = 0; ch < kSplitK; ch++) {
      total += partials[ch * shape_n + row];
    }
    out[row] = f16_out_bits<kOutBf16>(total);
  }
}
