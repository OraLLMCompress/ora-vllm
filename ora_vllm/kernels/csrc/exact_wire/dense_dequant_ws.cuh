#pragma once

// Dense GGUF scratch prefill. BF16 and signed RHT_128 W8A8 share the wire decoder.
// The two INT8 kernels use the same signs, FP32 butterfly and symmetric quantizer.
// Weight scales round to BF16 before quantization. Activation scales stay in FP32.
//
// One CTA decodes one wire block (128 rows x 256 K). One warp decodes 16 rows: lane 4 * g + q holds rows
// r0 + g and r0 + g + 8, and column q of the MMA fragments.
//
// The panels of a call share one scratch buffer, and the GEMM of a panel lets the next decode start while it
// still reads that buffer. Every CTA therefore calls pdl_wait() before its first global store.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

#include "common.cuh"
#include "format_trait.cuh"
#include "traits_prefill_i8.cuh"

namespace sm120_unified {

namespace ws_detail {

constexpr uint32_t kBlockRows = 128u;
constexpr uint32_t kBlockK = 256u;
constexpr uint32_t kThreads = 256u;

// SMEM slot of the 16-byte group `grp` of row `row`. Eight consecutive rows land on eight different bank
// groups, so a warp stores and loads its 32 words without a bank conflict.
CUDA_INLINE uint32_t swizzle(uint32_t row, uint32_t grp) { return grp ^ (row & 7u); }

// A quarter holds four K16 fragments. Lane 4*g + q contributes four adjacent
// weights to each of rows g and g+8, in the order a[r], a[2+r].
template <class Trait, uint32_t kCopies, uint32_t kRowGroups>
CUDA_INLINE void scatter_bf16(
    const typename Trait::PrefillQtr &qtr, const typename Trait::PrefillHdr &hdr, const uint8_t *table_ptr,
    uint32_t copy_off, uint32_t lane, uint32_t r0, uint32_t qk, uint4 *tile) {
  static_assert(Trait::kHasPrefillBf16, "FormatTrait must implement BF16 prefill hooks");
  const uint32_t q = lane & 3u;
  PRAGMA_UNROLL
  for (uint32_t ks = 0u; ks < 4u; ks++) {
    uint32_t a[4];
    Trait::template decode_k16_bf16<kCopies>(qtr, table_ptr, copy_off, lane, hdr, qk, ks, a);
    PRAGMA_UNROLL
    for (uint32_t r = 0u; r < 2u; r++) {
      const uint32_t row = r0 + (lane >> 2) + 8u * r;
      uint4 *slot = tile + row * kRowGroups + swizzle(row, 2u * ks + (q >> 1));
      reinterpret_cast<uint2 *>(slot)[q & 1u] = make_uint2(a[r], a[2u + r]);
    }
  }
}

// dense_ws.py supplies the words at compile time. Select with constant indices
// to keep them in registers. Bit 4*lane+j negates element j of the lane.
CUDA_INLINE uint32_t sign_bits(uint32_t lane) {
  constexpr uint32_t words[4] = {WS_RHT128_SIGN_WORDS};
  const uint32_t lo = (lane & 8u) ? words[1] : words[0];
  const uint32_t hi = (lane & 8u) ? words[3] : words[2];
  return ((lane & 16u) ? hi : lo) >> (4u * (lane & 7u));
}

template <bool kWeight>
CUDA_INLINE uint32_t quantize_rht128(uint2 x, uint32_t lane, float &scale) {
  float v[4];
  bf16x2_to_f32x2(x.x, v[0], v[1]);
  bf16x2_to_f32x2(x.y, v[2], v[3]);
  const uint32_t signs = sign_bits(lane);
  PRAGMA_UNROLL
  for (uint32_t j = 0u; j < 4u; j++) {
    if (signs & (1u << j)) v[j] = -v[j];
  }
  // FP16-scaled GGUF weights stay far below 1e35, so skip the pre-butterfly absmax shuffles.
  const bool down = fwht128_4x32_ex(v, lane, kWeight);
  const float restore = (!kWeight && down) ? 1024.0f : 1.0f;

  // Unsigned magnitudes order NaN above infinity. fmaxf would hide a NaN.
  uint32_t peak = 0u;
  PRAGMA_UNROLL
  for (uint32_t j = 0u; j < 4u; j++) peak = max(peak, __float_as_uint(fabsf(v[j])));
  const float amax = __uint_as_float(__reduce_max_sync(0xffffffffu, peak));
  if (!isfinite(amax)) {
    scale = __uint_as_float(0x7fc00000u);
    return 0u;
  }
  scale = (amax == 0.0f) ? 0.0f : (amax / 127.0f) * restore;
  if constexpr (kWeight) scale = __uint_as_float(uint32_t(f32_to_bf16_bits(scale)) << 16);
  float inv = (scale != 0.0f) ? (restore / scale) : 0.0f;
  if constexpr (!kWeight) {
    // A subnormal FP32 scale can have an infinite reciprocal. Shift both
    // operands by 24 bits so even the smallest nonzero scale has a finite inverse.
    if (!isfinite(inv)) {
      inv = restore / (scale * 0x1p24f);
      PRAGMA_UNROLL
      for (uint32_t j = 0u; j < 4u; j++) v[j] *= 0x1p24f;
    }
  }
  return i8_detail::pack_s8x4_sym127(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv);
}

}  // namespace ws_detail

// Contiguous (M, K) input and codes, row-major (M, K/128) scales.
// A warp owns an entire group, including the last partial CTA.
template <uint32_t kThreads>
__global__ void __launch_bounds__(kThreads)
dense_act_rht128_i8_kernel(
    const uint2 *__restrict__ x, uint32_t *__restrict__ out_q,
    float *__restrict__ out_scales, size_t groups) {
  const size_t i = static_cast<size_t>(blockIdx.x) * kThreads + threadIdx.x;
  const size_t group = i / 32u;
  if (group >= groups) return;
  const uint32_t lane = threadIdx.x & 31u;
  float scale;
  out_q[i] = ws_detail::quantize_rht128<false>(x[i], lane, scale);
  if (lane == 0u) out_scales[group] = scale;
}

// The panel starts at wire block `row_offset_blocks` and has `panel_n` rows, of which `valid_n` belong to the
// layer. `out` holds `b_n` rows of codes, `out_scales` holds all `panel_n` rows; padding rows get scale 0.
// Codes:  kFlat ? byte ((k / 16) * b_n + n) * 16 + k % 16 : byte n * K + k.
// Scales: group g of row n is element g * panel_n + (n / 64) * 64 + (n % 8) * 8 + (n % 64) / 8.
template <class Trait, uint32_t kShapeK, uint32_t kFlat, uint32_t kCopies>
__global__ void __launch_bounds__(ws_detail::kThreads, 2)
dense_dequant_i8_kernel(
    const int32_t *__restrict__ wire,
    const half *__restrict__ dscale,
    const void *__restrict__ g_table,
    uint8_t *__restrict__ out,
    uint16_t *__restrict__ out_scales,
    uint32_t row_offset_blocks,
    uint32_t panel_n,
    uint32_t b_n,
    uint32_t valid_n) {
  static_assert(kShapeK % ws_detail::kBlockK == 0u);
  constexpr uint32_t kKB = kShapeK / ws_detail::kBlockK;
  constexpr uint32_t kChunkWords = Trait::kWords * ws_detail::kBlockRows;
  constexpr uint32_t kRowGroups = 8u;  // uint4 per row of 128 INT8 codes
  constexpr uint32_t kTileStride = 2u * kRowGroups;  // uint4 per row of 128 BF16 weights

  extern __shared__ __align__(16) uint8_t s_table[];
  __shared__ uint4 s_tile[ws_detail::kBlockRows * kTileStride];
  __shared__ uint4 s_scales[ws_detail::kBlockRows / 8u];

  if constexpr (Trait::kNeedsTable && kCopies > 0u) {
    Trait::template init_table<kCopies>(g_table, s_table);
  }

  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t r0 = (threadIdx.x >> 5) * 16u;
  const uint32_t block_n0 = blockIdx.x * ws_detail::kBlockRows;
  const uint32_t kc = blockIdx.y;
  const uint32_t copy_off = Trait::kNeedsTable ? Trait::template table_copy_offset<kCopies>(lane) : 0u;
  const uint8_t *table_ptr =
      Trait::kNeedsTable ? ((kCopies == 0u) ? reinterpret_cast<const uint8_t *>(g_table) : s_table) : nullptr;

  const size_t chunk = static_cast<size_t>(row_offset_blocks + blockIdx.x) * kKB + kc;
  const uint32_t *chunk_ptr = reinterpret_cast<const uint32_t *>(wire) + chunk * kChunkWords;
  const half *d_ptr = Trait::kHasDscale ? (dscale + chunk * ws_detail::kBlockRows) : nullptr;
  const typename Trait::PrefillHdr hdr = Trait::hoist_prefill_hdr(chunk_ptr, d_ptr, r0, lane);
  if constexpr (Trait::kNeedsTable && kCopies > 0u) __syncthreads();

  PRAGMA_UNROLL
  for (uint32_t half_k = 0u; half_k < 2u; half_k++) {
    PRAGMA_UNROLL
    for (uint32_t j = 0u; j < 2u; j++) {
      const uint32_t qk = 2u * half_k + j;
      const auto qtr = Trait::load_prefill_qtr(chunk_ptr, d_ptr, r0, lane, hdr, qk);
      ws_detail::scatter_bf16<Trait, kCopies, kTileStride>(
          qtr, hdr, table_ptr, copy_off, lane, r0, qk, s_tile + j * kRowGroups);
    }
    __syncthreads();

    // Compact each warp's 16 rows in place. Row r reads [256r, 256r+256)
    // before writing [128r, 128r+128), so all unread rows stay intact.
    uint4 *warp_tile = s_tile + r0 * kTileStride;
    PRAGMA_UNROLL_COUNT(1)
    for (uint32_t r = 0u; r < 16u; r++) {
      const uint32_t row = r0 + r;
      const uint4 *src = warp_tile + r * kTileStride + ws_detail::swizzle(row, lane >> 1);
      const uint2 x = reinterpret_cast<const uint2 *>(src)[lane & 1u];
      __syncwarp();
      float scale = 0.0f;
      const uint32_t packed = block_n0 + row < valid_n
          ? ws_detail::quantize_rht128<true>(x, lane, scale) : 0u;
      uint4 *dst = warp_tile + r * kRowGroups + ws_detail::swizzle(row, lane >> 2);
      reinterpret_cast<uint32_t *>(dst)[lane & 3u] = packed;
      if (lane == 0u) {
        const uint32_t pos = (row & 64u) + (row & 7u) * 8u + ((row & 63u) >> 3);
        reinterpret_cast<uint16_t *>(s_scales)[pos] = __float_as_uint(scale) >> 16;
      }
    }
    __syncthreads();
    if (half_k == 0u) {
      pdl_wait();
      if (threadIdx.x == 0u) pdl_launch_dependents();
    }

    const uint32_t group = kc * 2u + half_k;
    // A warp stores four 128-byte rows (raw) or 32 consecutive rows at one K16 (flat).
    PRAGMA_UNROLL
    for (uint32_t i = threadIdx.x; i < ws_detail::kBlockRows * kRowGroups; i += ws_detail::kThreads) {
      const uint32_t row = kFlat ? (i % ws_detail::kBlockRows) : (i / kRowGroups);
      const uint32_t grp = kFlat ? (i / ws_detail::kBlockRows) : (i % kRowGroups);
      const uint32_t n = block_n0 + row;
      if (n < b_n) {
        const uint32_t warp_base = (row & ~15u) * kTileStride;
        const uint4 val = s_tile[warp_base + (row & 15u) * kRowGroups + ws_detail::swizzle(row, grp)];
        const uint32_t k16 = group * kRowGroups + grp;
        const size_t dst = kFlat ? static_cast<size_t>(k16) * b_n + n
                                 : static_cast<size_t>(n) * (kShapeK / 16u) + k16;
        reinterpret_cast<uint4 *>(out)[dst] = val;
      }
    }
    if (threadIdx.x < ws_detail::kBlockRows / 8u) {
      uint16_t *dst = out_scales + static_cast<size_t>(group) * panel_n + block_n0;
      reinterpret_cast<uint4 *>(dst)[threadIdx.x] = s_scales[threadIdx.x];
    }
    if (half_k == 0u) __syncthreads();
  }
}

// `out` is the row-major (valid_n, K) BF16 panel that starts at wire block `row_offset_blocks`.
template <class Trait, uint32_t kShapeK, uint32_t kCopies>
__global__ void __launch_bounds__(ws_detail::kThreads, 2)
dense_dequant_bf16_kernel(
    const int32_t *__restrict__ wire,
    const half *__restrict__ dscale,
    const void *__restrict__ g_table,
    __nv_bfloat16 *__restrict__ out,
    uint32_t row_offset_blocks,
    uint32_t valid_n) {
  static_assert(Trait::kHasPrefillBf16, "FormatTrait must implement BF16 prefill hooks");
  static_assert(kShapeK % ws_detail::kBlockK == 0u);
  constexpr uint32_t kKB = kShapeK / ws_detail::kBlockK;
  constexpr uint32_t kChunkWords = Trait::kWords * ws_detail::kBlockRows;
  constexpr uint32_t kStageGroups = 8u;  // 16-byte groups of 64 BF16 weights of one row

  extern __shared__ __align__(16) uint8_t s_table[];
  __shared__ uint4 s_out[ws_detail::kBlockRows * kStageGroups];

  if constexpr (Trait::kNeedsTable && kCopies > 0u) {
    Trait::template init_table<kCopies>(g_table, s_table);
  }

  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t r0 = (threadIdx.x >> 5) * 16u;
  const uint32_t block_n0 = blockIdx.x * ws_detail::kBlockRows;
  const uint32_t kc = blockIdx.y;
  const uint32_t copy_off = Trait::kNeedsTable ? Trait::template table_copy_offset<kCopies>(lane) : 0u;
  const uint8_t *table_ptr =
      Trait::kNeedsTable ? ((kCopies == 0u) ? reinterpret_cast<const uint8_t *>(g_table) : s_table) : nullptr;

  const size_t chunk = static_cast<size_t>(row_offset_blocks + blockIdx.x) * kKB + kc;
  const uint32_t *chunk_ptr = reinterpret_cast<const uint32_t *>(wire) + chunk * kChunkWords;
  const half *d_ptr = Trait::kHasDscale ? (dscale + chunk * ws_detail::kBlockRows) : nullptr;
  const typename Trait::PrefillHdr hdr = Trait::hoist_prefill_hdr(chunk_ptr, d_ptr, r0, lane);

  pdl_wait();
  if (threadIdx.x == 0u) pdl_launch_dependents();

  // The stage holds a quarter of the block: 128 rows x 64 weights.
  PRAGMA_UNROLL
  for (uint32_t qk = 0u; qk < 4u; qk++) {
    const typename Trait::PrefillQtr qtr = Trait::load_prefill_qtr(chunk_ptr, d_ptr, r0, lane, hdr, qk);
    if (qk > 0u || (Trait::kNeedsTable && kCopies > 0u)) __syncthreads();
    ws_detail::scatter_bf16<Trait, kCopies, kStageGroups>(
        qtr, hdr, table_ptr, copy_off, lane, r0, qk, s_out);
    __syncthreads();
    PRAGMA_UNROLL
    for (uint32_t i = threadIdx.x; i < ws_detail::kBlockRows * kStageGroups; i += ws_detail::kThreads) {
      const uint32_t row = i / kStageGroups, grp = i % kStageGroups;
      const uint32_t n = block_n0 + row;
      if (n < valid_n) {
        const uint4 val = s_out[row * kStageGroups + ws_detail::swizzle(row, grp)];
        const size_t dst = static_cast<size_t>(n) * (kShapeK / 8u) + (kc * 4u + qk) * kStageGroups + grp;
        reinterpret_cast<uint4 *>(out)[dst] = val;
      }
    }
  }
}

}  // namespace sm120_unified
