#pragma once

// Exact-precision dense EXL3 scratch prefill (SM80..SM121 excluding SM10x/SM11x).
//
// Preserves the exact operand precision and [2^-120, 2^126] deferred-exponent contract of
// dense_prefill_exl3_kernel while delegating the large-M FP16 x FP16 -> FP32 GEMM to cuBLAS:
//   1. Input Hadamard (existing sm120_moe_had128_in_grouped, kGrouped=false) writes kExl3-permuted
//      guarded FP16 activations `xh` and FP32 row exponents `xh_pow2`.
//   2. `dense_dequant_exl3_fp16_kernel` decodes one <= 64 MiB output-row panel of `exact_wire` into
//      row-major FP16 `hatW` in the IDENTICAL kExl3 column permutation ({p0,p4,p1,p5,p2,p6,p3,p7}
//      per 16-element K-slab), so `(xh @ P) @ (hatW @ P)^T == xh @ hatW^T` bit-identically.
//   3. `torch.mm(xh, hatW.t(), out_dtype=torch.float32, out=yh)` computes exact FP32-accumulated
//      inner products with zero intermediate FP16 overflow.
//   4. `dense_exl3_had128_out_kernel` applies 128-wide output FWHT + sv + xh_pow2 + optional bias
//      and writes directly into strided `y`.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

#include "common.cuh"
#include "format_trait.cuh"

namespace sm120_unified {

namespace exl3_ws_detail {

constexpr uint32_t kBlockRows = 128u;
constexpr uint32_t kBlockK = 256u;
constexpr uint32_t kThreads = 256u;
constexpr uint32_t kStageGroups = 8u;  // 16-byte groups of 64 FP16 weights per row
constexpr uint32_t kOutRowsPerWarp = 4u;

CUDA_INLINE uint32_t swizzle(uint32_t row, uint32_t grp) { return grp ^ (row & 7u); }

}  // namespace exl3_ws_detail

// Decodes one wire panel [row_offset_blocks .. +panel_n/128) into row-major (panel_n, kShapeK)
// FP16 weights in kExl3 column permutation matching sm120_moe_had128_in_grouped.
template <class Trait, uint32_t kShapeK>
__global__ void __launch_bounds__(exl3_ws_detail::kThreads, 2)
dense_dequant_exl3_fp16_kernel(
    const int32_t *__restrict__ wire,
    __half *__restrict__ out,
    uint32_t row_offset_blocks,
    uint32_t panel_n) {
  static_assert(Trait::kPrefillIsFp16 && Trait::kOutHasHadamard,
                "dense_dequant_exl3_fp16_kernel requires an EXL3 FormatTrait");
  static_assert(kShapeK > 0u && kShapeK % exl3_ws_detail::kBlockK == 0u,
                "dense_dequant_exl3_fp16_kernel requires kShapeK % 256 == 0");

  constexpr uint32_t kKB = kShapeK / exl3_ws_detail::kBlockK;
  constexpr uint32_t kChunkWords = Trait::kWords * exl3_ws_detail::kBlockRows;
  constexpr uint32_t kStageGroups = exl3_ws_detail::kStageGroups;

  __shared__ uint4 s_out[exl3_ws_detail::kBlockRows * kStageGroups];

  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t g = lane >> 2;
  const uint32_t q = lane & 3u;
  const uint32_t r0 = (threadIdx.x >> 5) * 16u;
  const uint32_t block_n0 = blockIdx.x * exl3_ws_detail::kBlockRows;
  const uint32_t kc = blockIdx.y;

  const size_t chunk = static_cast<size_t>(row_offset_blocks + blockIdx.x) * kKB + kc;
  const uint32_t *chunk_ptr = reinterpret_cast<const uint32_t *>(wire) + chunk * kChunkWords;

  // Wait for predecessor GEMM/input-Hadamard before writing into the shared scratch panel.
  pdl_wait();
  if (threadIdx.x == 0u) pdl_launch_dependents();

  PRAGMA_UNROLL
  for (uint32_t qk = 0u; qk < 4u; qk++) {
    const typename Trait::Qtr qtr = Trait::load_qtr(chunk_ptr, r0, lane, qk);
    if (qk > 0u) __syncthreads();
    PRAGMA_UNROLL
    for (uint32_t ks = 0u; ks < 4u; ks++) {
      uint32_t a[4];
      Trait::decode_k16_f16(qtr, lane, ks, a);
      PRAGMA_UNROLL
      for (uint32_t r = 0u; r < 2u; r++) {
        const uint32_t row = r0 + g + 8u * r;
        uint4 *slot = s_out + row * kStageGroups + exl3_ws_detail::swizzle(row, 2u * ks + (q >> 1));
        reinterpret_cast<uint2 *>(slot)[q & 1u] = make_uint2(a[r], a[2u + r]);
      }
    }
    __syncthreads();
    PRAGMA_UNROLL
    for (uint32_t i = threadIdx.x; i < exl3_ws_detail::kBlockRows * kStageGroups; i += exl3_ws_detail::kThreads) {
      const uint32_t row = i / kStageGroups;
      const uint32_t grp = i % kStageGroups;
      const uint32_t n = block_n0 + row;
      if (n < panel_n) {
        const uint4 val = s_out[row * kStageGroups + exl3_ws_detail::swizzle(row, grp)];
        const size_t dst = static_cast<size_t>(n) * (kShapeK / 8u) + (kc * 4u + qk) * kStageGroups + grp;
        reinterpret_cast<uint4 *>(out)[dst] = val;
      }
    }
  }
}

// Applies output 128-point FWHT + sv + xh_pow2 + optional bias on contiguous FP32 panel outputs
// `yh (rows, panel_n)` and writes directly into strided `y (rows, y_stride)` at `row_offset`.
// Grid: (panel_n / 128, ceil(rows / (8 * kOutRowsPerWarp)), 1), Block: (256, 1, 1).
template <typename ActT>
__global__ void __launch_bounds__(exl3_ws_detail::kThreads, 2)
dense_exl3_had128_out_kernel(
    const float *__restrict__ yh,
    const float *__restrict__ xh_pow2,
    const half *__restrict__ sv,
    const ActT *__restrict__ bias,
    ActT *__restrict__ y,
    uint32_t rows,
    uint32_t panel_n,
    uint32_t row_offset,
    uint32_t y_stride) {
  pdl_wait();

  if (y_stride < row_offset + panel_n || (y_stride & 3u) != 0u || (panel_n & 127u) != 0u ||
      (row_offset & 127u) != 0u || (reinterpret_cast<uintptr_t>(y) & 7u) != 0u ||
      (bias != nullptr && (reinterpret_cast<uintptr_t>(bias) & 7u) != 0u)) {
    if (threadIdx.x == 0u) __trap();
    return;
  }

  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t local_row_base = blockIdx.x * 128u;
  const uint32_t global_row_base = row_offset + local_row_base;
  if (local_row_base >= panel_n) return;

  constexpr uint32_t kWarpRows = exl3_ws_detail::kOutRowsPerWarp;
  const uint32_t tok0 = (blockIdx.y * 8u + wid) * kWarpRows;
  if (tok0 >= rows) return;

  float sv_v[4] = {1.0f, 1.0f, 1.0f, 1.0f};
  float bias_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  exl3_load_sv_bias<ActT>(sv, bias, global_row_base, lane, sv_v, bias_v);

  const bool has_sv = (sv != nullptr);
  const bool has_bias = (bias != nullptr);

  PRAGMA_UNROLL
  for (uint32_t r = 0u; r < kWarpRows; r++) {
    const uint32_t tok = tok0 + r;
    if (tok >= rows) break;
    const uint4 raw = load_v4_coh(reinterpret_cast<const uint4 *>(
        yh + static_cast<size_t>(tok) * panel_n + local_row_base + 4u * lane));
    float ov[4] = {
        __uint_as_float(raw.x),
        __uint_as_float(raw.y),
        __uint_as_float(raw.z),
        __uint_as_float(raw.w),
    };
    const float pw = load_f32_coh(xh_pow2 + tok);
    exl3_finish_and_store<ActT>(
        ov, sv_v, bias_v, has_sv, has_bias, pw, lane,
        y, static_cast<size_t>(tok), y_stride, global_row_base);
  }
}

}  // namespace sm120_unified
