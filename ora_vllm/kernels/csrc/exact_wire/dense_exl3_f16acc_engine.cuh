#pragma once

// Dense EXL3 FP16-Accumulated HMMA Prefill Engine (SM80..SM121 excluding SM10x/SM11x).
//
// GeForce GPUs run FP16-accumulated HMMA (`mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16`) at
// 2x the rate of FP32-accumulated MMA. The engine drains the FP16 partial sums into FP32 every 64 K
// elements and scales each activation row by an exact power of two, so no partial sum overflows.
//
// All 11 EXL3 rates (27 specs) stream directly from their sole resident native-bpw exact_wire copy
// with zero decoded weight workspace. The transformed activations use bounded <= 32 MiB M-chunked
// FP16 scratch (CUDA-graph pool isolated).
//
// Entry points:
//   - dense_exl3_had128_in_f16acc_kernel<ActT, kShapeK>:
//       Input transform (x * su -> FWHT-128 -> FP16) with |xh| row max in [2.0, 4.0).
//   - dense_prefill_f16acc_exl3_kernel<Trait, ActT, kShapeN, kShapeK, kSplitK>:
//       128M x 128N x 32K x 3-stage shared-tile FP16-accum HMMA with 64-K FP32 drain via
//       Trait::decode_k16_f16, reusing fwht128_4x32_apply_sv + sv + bias + tile-indexed
//       deterministic FP32 split-K.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

#include "common.cuh"
#include "format_trait.cuh"

namespace sm120_unified {

namespace f16acc_detail {

constexpr uint32_t kTileN = 128u;
constexpr uint32_t kT = 128u;
constexpr uint32_t kStages = 3u;
constexpr uint32_t kSxStageU2 = (kT / 8u) * 64u;  // 16 * 64 = 1024 uint2 = 8 KiB/stage
constexpr uint32_t kSxBytes = kStages * kSxStageU2 * sizeof(uint2);  // 24,576 B

template <uint32_t kShapeK>
CUDA_INLINE void stage_k32_f16_one(
    const __half *x_f16,
    uint32_t slot_base,
    uint32_t live,
    uint32_t st32,
    uint32_t it,
    uint2 *__restrict__ s_x_buf) {
  const uint32_t v = threadIdx.x & 3u;
  const uint32_t ks_v = v >> 1;
  const uint32_t q_off = (v & 1u) << 1;
  const uint32_t st_col = st32 * 32u + v * 8u;
  const uint32_t idx = it * 256u + threadIdx.x;
  const uint32_t tok = idx >> 2;
  const uint32_t mt = tok >> 3;
  const uint32_t ts = (tok & 7u) ^ ks_v;
  const bool valid = (tok < live);
  const __half *src =
      valid ? (x_f16 + static_cast<size_t>(slot_base + tok) * kShapeK + st_col) : x_f16;
  cp_async_16_ca(&s_x_buf[mt * 64u + ks_v * 32u + 4u * ts + q_off], src, valid);
}

template <uint32_t kShapeK>
CUDA_INLINE void stage_k32_f16_all(
    const __half *x_f16,
    uint32_t slot_base,
    uint32_t live,
    uint32_t st32,
    uint2 *__restrict__ s_x_buf) {
  stage_k32_f16_one<kShapeK>(x_f16, slot_base, live, st32, 0u, s_x_buf);
  stage_k32_f16_one<kShapeK>(x_f16, slot_base, live, st32, 1u, s_x_buf);
  cp_async_commit();
}

template <uint32_t kShapeK>
CUDA_INLINE void mma_16k_f16acc(
    const uint4 (&s_w)[2u][2u][8u][32u],
    uint32_t wbuf,
    uint32_t ks,
    uint32_t s0,
    uint32_t mt_base,
    uint32_t lane,
    const uint2 *sx_cur,
    bool do_cp,
    const __half *x_f16,
    uint32_t slot_base,
    uint32_t live,
    uint32_t issue_st,
    uint2 *sx_issue,
    uint32_t (&acc_h)[2u][8u][2]) {
  const uint32_t sl = lane ^ (ks << 2);
  const uint2 *sx_ks = sx_cur + mt_base * 64u + ks * 32u + sl;
  const uint4 w0v = s_w[wbuf][ks][s0 + 0u][lane];
  const uint4 w1v = s_w[wbuf][ks][s0 + 1u][lane];
  uint2 xv0 = sx_ks[0];
  uint2 xv1 = sx_ks[64u];
  const uint32_t a0[4] = {w0v.x, w0v.y, w0v.z, w0v.w};
  const uint32_t a1[4] = {w1v.x, w1v.y, w1v.z, w1v.w};

  PRAGMA_UNROLL
  for (uint32_t lm = 0u; lm < 8u; lm += 2u) {
    uint2 nx0 = make_uint2(0u, 0u), nx1 = make_uint2(0u, 0u);
    if (lm + 2u < 8u) {
      nx0 = sx_ks[(lm + 2u) * 64u];
      nx1 = sx_ks[(lm + 3u) * 64u];
    }
    const uint32_t b0[2] = {xv0.x, xv0.y};
    const uint32_t b1[2] = {xv1.x, xv1.y};
    mma_m16n8k16_f16_f16(a0, b0, acc_h[0][lm]);
    mma_m16n8k16_f16_f16(a1, b0, acc_h[1][lm]);
    if (do_cp && lm == 0u) {
      stage_k32_f16_one<kShapeK>(x_f16, slot_base, live, issue_st, ks, sx_issue);
      if (ks == 1u) cp_async_commit();
    }
    mma_m16n8k16_f16_f16(a0, b1, acc_h[0][lm + 1u]);
    mma_m16n8k16_f16_f16(a1, b1, acc_h[1][lm + 1u]);
    xv0 = nx0;
    xv1 = nx1;
  }
}

CUDA_INLINE void drain_acc_h_to_f32(
    const uint32_t (&acc_h)[2u][8u][2], float (&acc_f32)[2u][8u][4]) {
  PRAGMA_UNROLL
  for (uint32_t s = 0u; s < 2u; s++) {
    PRAGMA_UNROLL
    for (uint32_t lm = 0u; lm < 8u; lm++) {
      const float2 f01 = __half22float2(*reinterpret_cast<const __half2 *>(&acc_h[s][lm][0]));
      const float2 f23 = __half22float2(*reinterpret_cast<const __half2 *>(&acc_h[s][lm][1]));
      acc_f32[s][lm][0] += f01.x;
      acc_f32[s][lm][1] += f01.y;
      acc_f32[s][lm][2] += f23.x;
      acc_f32[s][lm][3] += f23.y;
    }
  }
}

}  // namespace f16acc_detail

// =================================================================================================
// 1. Dense EXL3 Input FWHT-128 -> FP16-Accum-Safe Guarded FP16 (|xh| in [2.0, 4.0))
// =================================================================================================

template <typename ActT, uint32_t kShapeK>
__global__ void __launch_bounds__(exl3_had128_warps(kShapeK, false) * 32u)
dense_exl3_had128_in_f16acc_kernel(
    const ActT *x,
    Exl3ActAux act_aux,
    __half *__restrict__ xh,
    float *__restrict__ xh_pow2,
    uint32_t m) {
  static_assert(kShapeK > 0u && kShapeK % 256u == 0u,
                "dense_exl3_had128_in_f16acc_kernel requires kShapeK % 256 == 0");

  constexpr uint32_t kNumBlocks = kShapeK / 128u;
  constexpr uint32_t kWarps = exl3_had128_warps(kShapeK, false);
  constexpr uint32_t kMaxBpw = (kNumBlocks + kWarps - 1u) / kWarps;
  constexpr bool kCacheInRegs = (kMaxBpw <= 8u);  // 1-pass for all K <= 32768

  __shared__ float s_wmax_down[kWarps];
  __shared__ float s_wmax_nodown[kWarps];
  __shared__ uint32_t s_wflags[kWarps];

  pdl_wait();

  if (act_aux.stride != 0u) {
    if (threadIdx.x == 0u) __trap();
    return;
  }
  const uint32_t tok = blockIdx.x;
  if (tok >= m) return;

  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const ActT *x_row = x + static_cast<size_t>(tok) * kShapeK;
  __half *xh_row = xh + static_cast<size_t>(tok) * kShapeK;

  auto compute_block = [&](uint32_t blk, float (&v)[4]) -> bool {
    const uint32_t col = blk * 128u + 4u * lane;
    ActIO<ActT>::load4_coh(v, x_row + col);
    return exl3_apply_su_fwht128_4x32(
        v, (act_aux.su != nullptr) ? (act_aux.su + col) : nullptr, lane);
  };

  float v_cache[kCacheInRegs ? kMaxBpw : 1u][4];
  uint32_t down_mask = 0u;
  bool any_local_down = false;
  float local_amax_down = 0.0f;
  float local_amax_nodown = 0.0f;
  bool local_nf = false;

  PRAGMA_UNROLL
  for (uint32_t b = 0u; b < kMaxBpw; b++) {
    const uint32_t blk = b * kWarps + wid;
    if (blk < kNumBlocks) {
      float vt[4];
      const bool blk_down = compute_block(blk, vt);
      float blk_max = 0.0f;
      PRAGMA_UNROLL
      for (uint32_t i = 0u; i < 4u; i++) {
        if (!isfinite(vt[i])) local_nf = true;
        blk_max = fmaxf(blk_max, fabsf(vt[i]));
      }
      if (blk_down) {
        any_local_down = true;
        if constexpr (kCacheInRegs) down_mask |= (1u << b);
        local_amax_down = fmaxf(local_amax_down, blk_max);
      } else {
        local_amax_nodown = fmaxf(local_amax_nodown, blk_max);
      }
      if constexpr (kCacheInRegs) {
        v_cache[b][0] = vt[0];
        v_cache[b][1] = vt[1];
        v_cache[b][2] = vt[2];
        v_cache[b][3] = vt[3];
      }
    }
  }

  const uint32_t warp_flags =
      ((__any_sync(0xffffffffu, local_nf) != 0) ? 1u : 0u) | (any_local_down ? 2u : 0u);
  PRAGMA_UNROLL
  for (uint32_t sh = 16u; sh > 0u; sh >>= 1) {
    local_amax_down = fmaxf(local_amax_down, __shfl_xor_sync(0xffffffffu, local_amax_down, sh));
    local_amax_nodown = fmaxf(local_amax_nodown, __shfl_xor_sync(0xffffffffu, local_amax_nodown, sh));
  }
  if (lane == 0u) {
    s_wmax_down[wid] = local_amax_down;
    s_wmax_nodown[wid] = local_amax_nodown;
    s_wflags[wid] = warp_flags;
  }
  __syncthreads();

  float row_amax_down = 0.0f;
  float row_amax_nodown = 0.0f;
  uint32_t row_flags = 0u;
  PRAGMA_UNROLL
  for (uint32_t w = 0u; w < kWarps; w++) {
    row_amax_down = fmaxf(row_amax_down, s_wmax_down[w]);
    row_amax_nodown = fmaxf(row_amax_nodown, s_wmax_nodown[w]);
    row_flags |= s_wflags[w];
  }
  const bool row_nf = ((row_flags & 1u) != 0u);
  const bool row_any_down = (!row_nf) && ((row_flags & 2u) != 0u);
  const float eff_amax =
      row_any_down ? fmaxf(row_amax_down, row_amax_nodown * 9.765625e-4f) : row_amax_nodown;
  // Target |xh| row max in [2.0, 4.0): reserve 10 bits for 2^-10 pre-downscale only when a block
  // was downscaled; otherwise allow e <= 126 so su=nullptr extreme inputs (e.g. 2^126) still fit.
  const int e = row_nf
                    ? 0
                    : (row_any_down ? guard_exponent_bidir<116, 1>(eff_amax)
                                    : guard_exponent_bidir<126, 1>(eff_amax));
  const int e_total = row_nf ? 0 : (e + (row_any_down ? 10 : 0));
  if (threadIdx.x == 0u) {
    xh_pow2[tok] = pow2_f32(e_total);
    pdl_launch_dependents();
  }
  const float down_main = __uint_as_float(static_cast<uint32_t>(127 - e) << 23);
  const float down_nodown = __uint_as_float(static_cast<uint32_t>(127 - e_total) << 23);

  PRAGMA_UNROLL
  for (uint32_t b = 0u; b < kMaxBpw; b++) {
    const uint32_t blk = b * kWarps + wid;
    if (blk < kNumBlocks) {
      float vt[4];
      bool blk_down = false;
      if constexpr (kCacheInRegs) {
        vt[0] = v_cache[b][0];
        vt[1] = v_cache[b][1];
        vt[2] = v_cache[b][2];
        vt[3] = v_cache[b][3];
        blk_down = ((down_mask >> b) & 1u) != 0u;
      } else {
        blk_down = compute_block(blk, vt);
      }
      const bool use_nodown = row_any_down && !blk_down;
      const float d_blk = use_nodown ? down_nodown : down_main;
      *reinterpret_cast<uint2 *>(xh_row + blk * 128u + 4u * lane) =
          exl3_encode_perm4_f16(vt, d_blk, (!row_nf && (e != 0 || use_nodown)), lane);
    }
  }
}

// =================================================================================================
// 2. Shared-Tile 128M x 128N x 32K FP16-Accum HMMA Prefill — All 11 EXL3 Rates (27 Specs)
// =================================================================================================

template <typename ActT, uint32_t kSplitK>
CUDA_INLINE void dense_exl3_f16acc_epilogue(
    ActT *__restrict__ y,
    const ActT *__restrict__ bias,
    Exl3OutAux out_aux,
    const float *__restrict__ s_pow2,
    float *__restrict__ split_partials,
    uint32_t *__restrict__ split_counters,
    uint32_t &s_splitk_last,
    void *s_x_raw,
    const float (&acc)[2u][8u][4],
    uint32_t row_tile,
    uint32_t split_idx,
    uint32_t tile,
    uint32_t slot_base,
    uint32_t live,
    uint32_t y_stride) {
  constexpr uint32_t kTileN = f16acc_detail::kTileN;
  constexpr uint32_t kT = f16acc_detail::kT;
  constexpr uint32_t kOutStride = 132u;
  static_assert(8u * kOutStride * sizeof(float) <= f16acc_detail::kSxBytes,
                "s_out[8][132] must fit inside dead 24 KiB s_x");

  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t n_warp = wid & 3u;
  const uint32_t m_warp = wid >> 2;
  const uint32_t g = lane >> 2;
  const uint32_t q = lane & 3u;
  const uint32_t r_cta0 = (2u * n_warp) * 16u + g;
  const uint32_t global_row_base = row_tile * kTileN;
  float *s_out = reinterpret_cast<float *>(s_x_raw);

  auto load_sv_bias = [&](float (&sv_v)[4], float (&bias_v)[4]) {
    exl3_load_sv_bias<ActT>(out_aux.sv, bias, global_row_base, lane, sv_v, bias_v);
  };

  auto finish_and_store = [&](float (&ov)[4], const float (&sv_v)[4], const float (&bias_v)[4],
                              float pw, uint32_t tok) {
    exl3_finish_and_store<ActT>(
        ov, sv_v, bias_v, out_aux.sv != nullptr, bias != nullptr, pw, lane,
        y, static_cast<size_t>(slot_base + tok), y_stride, global_row_base);
  };

  auto scatter_mt = [&](uint32_t mt_g, uint32_t chunk_live) {
    if (chunk_live > 0u && m_warp == (mt_g >> 3)) {
      const uint32_t lm = mt_g & 7u;
      // Compile-time switch on lm keeps acc[2][8][4] in registers (0 B local memory on all SMs).
      float a0[4], a1[4];
      auto copy4 = [](const float (&src)[4], float (&dst)[4]) {
        dst[0] = src[0];
        dst[1] = src[1];
        dst[2] = src[2];
        dst[3] = src[3];
      };
      switch (lm) {
        case 0u: copy4(acc[0][0], a0); copy4(acc[1][0], a1); break;
        case 1u: copy4(acc[0][1], a0); copy4(acc[1][1], a1); break;
        case 2u: copy4(acc[0][2], a0); copy4(acc[1][2], a1); break;
        case 3u: copy4(acc[0][3], a0); copy4(acc[1][3], a1); break;
        case 4u: copy4(acc[0][4], a0); copy4(acc[1][4], a1); break;
        case 5u: copy4(acc[0][5], a0); copy4(acc[1][5], a1); break;
        case 6u: copy4(acc[0][6], a0); copy4(acc[1][6], a1); break;
        default: copy4(acc[0][7], a0); copy4(acc[1][7], a1); break;
      }
      const uint32_t lt0 = 2u * q;
      const uint32_t lt1 = lt0 + 1u;
      if (lt0 < chunk_live) {
        s_out[lt0 * kOutStride + r_cta0] = a0[0];
        s_out[lt0 * kOutStride + r_cta0 + 8u] = a0[2];
        s_out[lt0 * kOutStride + r_cta0 + 16u] = a1[0];
        s_out[lt0 * kOutStride + r_cta0 + 24u] = a1[2];
      }
      if (lt1 < chunk_live) {
        s_out[lt1 * kOutStride + r_cta0] = a0[1];
        s_out[lt1 * kOutStride + r_cta0 + 8u] = a0[3];
        s_out[lt1 * kOutStride + r_cta0 + 16u] = a1[1];
        s_out[lt1 * kOutStride + r_cta0 + 24u] = a1[3];
      }
    }
    __syncthreads();
  };

  __syncthreads();

  if constexpr (kSplitK == 1u) {
    (void)split_partials;
    (void)split_counters;
    (void)s_splitk_last;
    (void)tile;
    (void)split_idx;
    float sv_v[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    float bias_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    load_sv_bias(sv_v, bias_v);
    for (uint32_t mt_g = 0u; mt_g < 16u; mt_g++) {
      const uint32_t base_tok = 8u * mt_g;
      if (base_tok >= live) break;
      const uint32_t chunk_live = min(8u, live - base_tok);
      scatter_mt(mt_g, chunk_live);
      if (wid < chunk_live) {
        const float4 f4 = *reinterpret_cast<const float4 *>(s_out + wid * kOutStride + 4u * lane);
        float ov[4] = {f4.x, f4.y, f4.z, f4.w};
        finish_and_store(ov, sv_v, bias_v, s_pow2[base_tok + wid], base_tok + wid);
      }
      if (base_tok + 8u < live) __syncthreads();
    }
  } else {
    constexpr size_t kTileElems = static_cast<size_t>(kT) * kTileN;
    const size_t tile_id = static_cast<size_t>(tile) * gridDim.x + row_tile;
    const size_t tile_base = tile_id * kSplitK * kTileElems;
    const size_t my_split_off = tile_base + static_cast<size_t>(split_idx) * kTileElems;

    for (uint32_t mt_g = 0u; mt_g < 16u; mt_g++) {
      const uint32_t base_tok = 8u * mt_g;
      if (base_tok >= live) break;
      const uint32_t chunk_live = min(8u, live - base_tok);
      scatter_mt(mt_g, chunk_live);
      if (wid < chunk_live) {
        const uint32_t tok = base_tok + wid;
        const float4 f4 = *reinterpret_cast<const float4 *>(s_out + wid * kOutStride + 4u * lane);
        store_f32x4_cg(
            split_partials + my_split_off + static_cast<size_t>(tok) * kTileN + 4u * lane, f4);
      }
      if (base_tok + 8u < live) __syncthreads();
    }

    if (!splitk_cta_arrive_is_last<kSplitK>(
            split_counters, tile, row_tile, gridDim.x, s_splitk_last)) {
      return;
    }

    float sv_v[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    float bias_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    load_sv_bias(sv_v, bias_v);

    for (uint32_t mt_g = 0u; mt_g < 16u; mt_g++) {
      const uint32_t tok = 8u * mt_g + wid;
      if (tok < live) {
        float ov[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const size_t row_off = static_cast<size_t>(tok) * kTileN + 4u * lane;
        PRAGMA_UNROLL
        for (uint32_t s = 0u; s < kSplitK; s++) {
          const float4 p =
              load_f32x4_cg(split_partials + tile_base + static_cast<size_t>(s) * kTileElems + row_off);
          ov[0] += p.x;
          ov[1] += p.y;
          ov[2] += p.z;
          ov[3] += p.w;
        }
        finish_and_store(ov, sv_v, bias_v, s_pow2[tok], tok);
      }
    }
  }
}

template <
    class Trait,
    typename ActT,
    uint32_t kShapeN,
    uint32_t kShapeK,
    uint32_t kSplitK>
__global__ void __launch_bounds__(256, 1)
dense_prefill_f16acc_exl3_kernel(
    const __half *xh,
    const float *xh_pow2,
    const int32_t *__restrict__ wire,
    Exl3OutAux out_aux,
    const ActT *__restrict__ bias,
    ActT *__restrict__ y,
    float *__restrict__ split_partials,
    uint32_t *__restrict__ split_counters,
    uint32_t m,
    uint32_t y_stride) {
  static_assert(Trait::kPrefillIsFp16 && Trait::kOutHasHadamard,
                "dense_prefill_f16acc_exl3_kernel requires an EXL3 FormatTrait");
  static_assert(kShapeN % 128u == 0u && kShapeK % 256u == 0u,
                "EXL3 FP16-accum prefill requires N % 128 == 0 and K % 256 == 0");
  static_assert(kSplitK >= 1u && kSplitK <= (kShapeK / 256u),
                "EXL3 FP16-accum prefill requires 1 <= kSplitK <= K / 256");

  constexpr uint32_t kT = f16acc_detail::kT;
  constexpr uint32_t kKB = kShapeK / 256u;
  constexpr uint32_t kChunkWords = Trait::kWords * 128u;

  extern __shared__ __align__(16) uint8_t s_dyn[];
  uint2 (*s_x)[f16acc_detail::kSxStageU2] =
      reinterpret_cast<uint2 (*)[f16acc_detail::kSxStageU2]>(s_dyn);
  __shared__ alignas(16) uint4 s_w[2u][2u][8u][32u];
  __shared__ float s_pow2[kT];
  __shared__ uint32_t s_splitk_last;

  pdl_wait();

  if (y_stride < kShapeN || (y_stride & 3u) != 0u ||
      (reinterpret_cast<uintptr_t>(y) & 7u) != 0u ||
      (bias != nullptr && (reinterpret_cast<uintptr_t>(bias) & 7u) != 0u) ||
      out_aux.stride != 0u) {
    if (threadIdx.x == 0u) __trap();
    return;
  }

  const uint32_t row_tile = blockIdx.x;
  const uint32_t split_idx = blockIdx.y;
  const uint32_t tile = blockIdx.z;

  const uint32_t slot_base = tile * kT;
  if (slot_base >= m) return;
  const uint32_t live = min(kT, m - slot_base);

  const uint32_t kc_begin =
      static_cast<uint32_t>((static_cast<uint64_t>(kKB) * split_idx) / kSplitK);
  const uint32_t kc_end =
      static_cast<uint32_t>((static_cast<uint64_t>(kKB) * (split_idx + 1u)) / kSplitK);
  if (kc_begin >= kc_end) return;

  if (threadIdx.x < live) {
    s_pow2[threadIdx.x] = load_f32_coh(xh_pow2 + static_cast<size_t>(slot_base) + threadIdx.x);
  }

  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t n_warp = wid & 3u;
  const uint32_t m_warp = wid >> 2;
  const uint32_t s0 = 2u * n_warp;
  const uint32_t mt_base = 8u * m_warp;

  float acc_f32[2u][8u][4] = {};

  const uint32_t kc_lo = (kSplitK == 1u) ? 0u : kc_begin;
  const uint32_t kc_hi = (kSplitK == 1u) ? kKB : kc_end;
  const uint32_t st_begin = (kSplitK == 1u) ? 0u : (8u * kc_begin);
  const uint32_t st_end = (kSplitK == 1u) ? (8u * kKB) : (8u * kc_end);

  f16acc_detail::stage_k32_f16_all<kShapeK>(xh, slot_base, live, st_begin, s_x[0]);
  f16acc_detail::stage_k32_f16_all<kShapeK>(xh, slot_base, live, st_begin + 1u, s_x[1]);

  const uint32_t r0 = wid * 16u;
  const uint32_t *rb_wire =
      reinterpret_cast<const uint32_t *>(wire) + static_cast<size_t>(row_tile) * kKB * kChunkWords;

  auto decode_16k = [&](uint32_t wbuf,
                        uint32_t wslot,
                        const typename Trait::Qtr &qtr,
                        uint32_t ks_in) {
    uint32_t a[4];
    Trait::decode_k16_f16(qtr, lane, ks_in, a);
    s_w[wbuf][wslot][wid][lane] = make_uint4(a[0], a[1], a[2], a[3]);
  };

  typename Trait::Qtr cur_qtr =
      Trait::load_qtr(rb_wire + static_cast<size_t>(kc_lo) * kChunkWords, r0, lane, 0u);
  decode_16k(0u, 0u, cur_qtr, 0u);
  decode_16k(0u, 1u, cur_qtr, 1u);

  uint32_t x_buf = 0u;
  uint32_t w_buf = 0u;

#pragma unroll 1
  for (uint32_t kc = kc_lo; kc < kc_hi; kc++) {
    const uint32_t *chunk_ptr = rb_wire + static_cast<size_t>(kc) * kChunkWords;
    auto run_exl3_qtr = [&](uint32_t qk) {
      uint32_t acc_h[2u][8u][2] = {};
      {
        const uint32_t st32 = 8u * kc + 2u * qk;
        if (st32 + 1u < st_end) cp_async_wait<1>(); else cp_async_wait<0>();
        __syncthreads();
        const uint32_t buf_use = x_buf;
        x_buf = (x_buf == 2u) ? 0u : (x_buf + 1u);
        const uint32_t issue_st = st32 + 2u;
        const bool do_cp = (issue_st < st_end);
        const uint32_t issue_buf = (buf_use == 0u) ? 2u : (buf_use - 1u);
        f16acc_detail::mma_16k_f16acc<kShapeK>(
            s_w, w_buf, 0u, s0, mt_base, lane, s_x[buf_use], do_cp, xh, slot_base, live,
            issue_st, s_x[issue_buf], acc_h);
        decode_16k(w_buf ^ 1u, 0u, cur_qtr, 2u);
        f16acc_detail::mma_16k_f16acc<kShapeK>(
            s_w, w_buf, 1u, s0, mt_base, lane, s_x[buf_use], do_cp, xh, slot_base, live,
            issue_st, s_x[issue_buf], acc_h);
        decode_16k(w_buf ^ 1u, 1u, cur_qtr, 3u);
        w_buf ^= 1u;
      }
      {
        const uint32_t st32 = 8u * kc + 2u * qk + 1u;
        if (st32 + 1u < st_end) cp_async_wait<1>(); else cp_async_wait<0>();
        __syncthreads();
        const uint32_t buf_use = x_buf;
        x_buf = (x_buf == 2u) ? 0u : (x_buf + 1u);
        const uint32_t issue_st = st32 + 2u;
        const bool do_cp = (issue_st < st_end);
        const uint32_t issue_buf = (buf_use == 0u) ? 2u : (buf_use - 1u);
        const bool has_next = (st32 + 1u < st_end);
        if (has_next) {
          if (qk < 3u) {
            cur_qtr = Trait::load_qtr(chunk_ptr, r0, lane, qk + 1u);
          } else {
            cur_qtr = Trait::load_qtr(
                rb_wire + static_cast<size_t>(kc + 1u) * kChunkWords, r0, lane, 0u);
          }
        }
        f16acc_detail::mma_16k_f16acc<kShapeK>(
            s_w, w_buf, 0u, s0, mt_base, lane, s_x[buf_use], do_cp, xh, slot_base, live,
            issue_st, s_x[issue_buf], acc_h);
        if (has_next) decode_16k(w_buf ^ 1u, 0u, cur_qtr, 0u);
        f16acc_detail::mma_16k_f16acc<kShapeK>(
            s_w, w_buf, 1u, s0, mt_base, lane, s_x[buf_use], do_cp, xh, slot_base, live,
            issue_st, s_x[issue_buf], acc_h);
        if (has_next) {
          decode_16k(w_buf ^ 1u, 1u, cur_qtr, 1u);
          w_buf ^= 1u;
        }
      }
      f16acc_detail::drain_acc_h_to_f32(acc_h, acc_f32);
    };
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    constexpr bool kUnrollQk = (kKB >= 4u * kSplitK);
#else
    constexpr bool kUnrollQk = false;
#endif
    if constexpr (kUnrollQk) {
      PRAGMA_UNROLL
      for (uint32_t qk = 0u; qk < 4u; qk++) run_exl3_qtr(qk);
    } else {
#pragma unroll 1
      for (uint32_t qk = 0u; qk < 4u; qk++) run_exl3_qtr(qk);
    }
  }

  cp_async_wait<0>();
  if (threadIdx.x == 0u) pdl_launch_dependents();

  dense_exl3_f16acc_epilogue<ActT, kSplitK>(
      y, bias, out_aux, s_pow2, split_partials, split_counters, s_splitk_last,
      s_x, acc_f32, row_tile, split_idx, tile, slot_base, live, y_stride);
}

}  // namespace sm120_unified
