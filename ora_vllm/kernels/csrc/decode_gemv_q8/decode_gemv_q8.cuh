#pragma once

#include <cuda_bf16.h>

#include "decode_gemv_common.cuh"

// Wire-native int8-activation decode GEMV for 8-bit symmetric group-scale
// layers (GGML Q8_0: uint8 b_dtype, per-32 bf16 scale, no zero point),
// consuming the layer's MMA wire tensors as transform_humming_layer stored
// them.
//
// ---- Wire layout (8-bit, 16-bit A) ----
//
// (slab = 16-k, tile = 64-n) blocking with
// kBits = 8: in int4 (16B) units
//
//   i4(slab, tile, r, j) = slab * N + tile * 64 + r * 8 + j,  r = n%8, j in [0, 8)
//
// int4 j = 2q + h holds 4 words; word w is row n = 8 * (4h + w) + r and its
// bytes are k = (2q, 2q+8, 2q+1, 2q+9) of the slab, low byte first. Values
// are stored as int8 q with the low 7 bits flipped when negative
// (byte = q >= 0 ? q : q ^ 0x7F); undoing that is three ALU ops per word.
//
// Scales: bf16 at flat entry g * N + tile * 64 + 8r + n8 (g = 32-k group),
// so a lane's 4 rows (n8 = 4h .. 4h + 3) are one 8-byte load.
//
// ---- Decomposition ----
//
//   warp <-> r (8 rows n8 = 0..7 of the tile's residue class r)
//   lane <-> (slab offset lane/8 in [0, 4), int4 j = lane%8): one 16B load
//            per iteration, 4 slabs per warp iteration; the CTA's 8 warps
//            read 8 consecutive 128B runs per slab
//   CTA  <-> (tile, K chunk, kRows activation rows from blockIdx.z * kRows)
//
// Each weight word is loaded and sign-fixed once and dotted against all
// kRows activation rows, so M <= kRows reads the weights once.
//
// Activations: per 32-k group, absmax int8 (fp32 scale), staged in shared
// memory already permuted to the wire's byte order, so the dot of one word is
// one dp4a. y = sum_g s_g * xd_g * sum_k q * xq (fp32 accumulate).

template <uint32_t kShapeK, uint32_t kSplitK, uint32_t kMinBlocks, uint32_t kRows>
__global__ void __launch_bounds__(256, kMinBlocks) decode_gemv_q8(
    const uint32_t *__restrict__ x,         // (M, kShapeK/2) packed bf16 pairs
    const int4 *__restrict__ b,             // 8-bit wire
    const uint16_t *__restrict__ scales,    // bf16 (kShapeK/32, N), permuted
    float *__restrict__ partials,           // (M * kSplitK, N) fp32, kSplitK > 1
    uint32_t *__restrict__ counters,        // (M/kRows * N/64), kSplitK > 1
    uint16_t *__restrict__ out,             // (M, N) bf16
    uint32_t shape_n) {
  constexpr uint32_t kSlabs = kShapeK / 16;
  constexpr uint32_t kChunkSlabs = kSlabs / kSplitK;
  constexpr uint32_t kIters = kChunkSlabs / 4;
  constexpr uint32_t kChunkGroups = kChunkSlabs / 2;
  constexpr uint32_t kRowWords = kChunkSlabs * 4;
  static_assert(kShapeK % (16 * kSplitK) == 0 && kChunkSlabs % 4 == 0);
  static_assert(kRows >= 1 && kRows <= 8);

  __shared__ alignas(16) uint32_t smem_xq[kRows][kRowWords];
  __shared__ float smem_xd[kRows][kChunkGroups];
  __shared__ uint32_t smem_last;

  const uint32_t tile = blockIdx.x;
  const uint32_t chunk = blockIdx.y;
  const uint32_t warp_id = threadIdx.x / 32;
  const uint32_t lane = threadIdx.x % 32;
  const uint32_t slab0 = chunk * kChunkSlabs;

  x += (uint64_t)blockIdx.z * kRows * (kShapeK / 2);
  out += (uint64_t)blockIdx.z * kRows * shape_n;
  if constexpr (kSplitK > 1) {
    partials += (uint64_t)blockIdx.z * kRows * kSplitK * shape_n;
    counters += blockIdx.z * gridDim.x;
  }

  // stage x: thread t <-> (row, slab s, quad q): values k = 2q, 2q+1, 2q+8,
  // 2q+9 of the slab; the 8 threads of a 32-k group share one absmax
  // (whole warps run the loop so the full-mask shuffles are defined; groups of
  // 8 threads are entirely in or out of range since kRowWords % 16 == 0)
  for (uint32_t t0 = 0; t0 < kRows * kRowWords; t0 += 256) {
    const uint32_t t = t0 + threadIdx.x;
    const bool valid = t < kRows * kRowWords;
    const uint32_t row = t / kRowWords;
    const uint32_t tw = t % kRowWords;
    const uint32_t s = tw / 4;
    const uint32_t tq = tw % 4;
    const uint32_t *xr = x + row * (kShapeK / 2) + (slab0 + s) * 8;
    const uint32_t lo = valid ? xr[tq] : 0u;
    const uint32_t hi = valid ? xr[tq + 4] : 0u;
    const float v0 = bf16_lo_as_float(lo), v1 = bf16_hi_as_float(lo);
    const float v8 = bf16_lo_as_float(hi), v9 = bf16_hi_as_float(hi);
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v8), fabsf(v9)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    const uint32_t b0 = (uint32_t)(int32_t)rintf(v0 * inv) & 0xFFu;
    const uint32_t b1 = (uint32_t)(int32_t)rintf(v8 * inv) & 0xFFu;
    const uint32_t b2 = (uint32_t)(int32_t)rintf(v1 * inv) & 0xFFu;
    const uint32_t b3 = (uint32_t)(int32_t)rintf(v9 * inv) & 0xFFu;
    if (valid) {
      smem_xq[row][tw] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
      if ((tw % 8) == 0) smem_xd[row][tw / 8] = amax * (1.0f / 127.0f);
    }
  }
  __syncthreads();

  const uint32_t slab_off = lane / 8;
  const uint32_t j = lane % 8;
  const uint32_t q = j / 2;
  const uint32_t h = j % 2;
  const int4 *bp = b + (uint64_t)(slab0 + slab_off) * shape_n + tile * 64 + warp_id * 8 + j;
  const uint64_t iter_stride = 4ull * shape_n;
  // group (slab0 + slab_off) / 2 + 2 * it; 4 bf16 per uint2
  const uint2 *sp = reinterpret_cast<const uint2 *>(
      scales + (uint64_t)((slab0 + slab_off) / 2) * shape_n + tile * 64 + warp_id * 8 + 4 * h);
  const uint64_t scale_iter_stride = shape_n / 2;

  float acc[kRows][4];
  PRAGMA_UNROLL
  for (uint32_t m = 0; m < kRows; m++) {
    PRAGMA_UNROLL
    for (uint32_t w = 0; w < 4; w++) acc[m][w] = 0.0f;
  }

  PRAGMA_UNROLL
  for (uint32_t it = 0; it < kIters; it++) {
    const int4 wv = __ldg(bp + it * iter_stride);
    const uint2 sv = __ldg(sp + it * scale_iter_stride);
    const uint32_t s = it * 4 + slab_off;
    const uint32_t ws[4] = {(uint32_t)wv.x, (uint32_t)wv.y, (uint32_t)wv.z, (uint32_t)wv.w};
    const float sc[4] = {bf16_lo_as_float(sv.x), bf16_hi_as_float(sv.x),
                         bf16_lo_as_float(sv.y), bf16_hi_as_float(sv.y)};
    int32_t wq[4];
    PRAGMA_UNROLL
    for (uint32_t w = 0; w < 4; w++) {
      const uint32_t neg = (ws[w] >> 7) & 0x01010101u;
      wq[w] = (int32_t)(ws[w] ^ (neg * 0x7Fu));
    }
    PRAGMA_UNROLL
    for (uint32_t m = 0; m < kRows; m++) {
      const int32_t xw = (int32_t)smem_xq[m][s * 4 + q];
      const float xd = smem_xd[m][s / 2];
      PRAGMA_UNROLL
      for (uint32_t w = 0; w < 4; w++) {
        acc[m][w] = fmaf(sc[w] * xd, (float)__dp4a(wq[w], xw, 0), acc[m][w]);
      }
    }
  }

  // lanes sharing h hold the same 4 rows: reduce over q and slab offset
  PRAGMA_UNROLL
  for (uint32_t m = 0; m < kRows; m++) {
    PRAGMA_UNROLL
    for (uint32_t w = 0; w < 4; w++) {
      acc[m][w] += __shfl_xor_sync(0xffffffffu, acc[m][w], 2);
      acc[m][w] += __shfl_xor_sync(0xffffffffu, acc[m][w], 4);
      acc[m][w] += __shfl_xor_sync(0xffffffffu, acc[m][w], 8);
      acc[m][w] += __shfl_xor_sync(0xffffffffu, acc[m][w], 16);
    }
  }
  if (lane < 2) {
    PRAGMA_UNROLL
    for (uint32_t m = 0; m < kRows; m++) {
      PRAGMA_UNROLL
      for (uint32_t w = 0; w < 4; w++) {
        const uint32_t row = tile * 64 + 8 * (4 * lane + w) + warp_id;
        if constexpr (kSplitK == 1) {
          out[m * shape_n + row] = f16_out_bits<1>(acc[m][w]);
        } else {
          partials[(m * kSplitK + chunk) * shape_n + row] = acc[m][w];
        }
      }
    }
  }
  if constexpr (kSplitK > 1) {
    // one counter per tile covers all kRows rows (the same CTAs compute them)
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
      smem_last = atomicInc(&counters[tile], kSplitK - 1) == kSplitK - 1;
    }
    __syncthreads();
    if (smem_last) {
      for (uint32_t i = threadIdx.x; i < kRows * 64; i += 256) {
        const uint32_t m = i / 64;
        const uint32_t row = tile * 64 + i % 64;
        float total = 0.0f;
        PRAGMA_UNROLL
        for (uint32_t ch = 0; ch < kSplitK; ch++) {
          total += partials[(m * kSplitK + ch) * shape_n + row];
        }
        out[m * shape_n + row] = f16_out_bits<1>(total);
      }
    }
  }
}
