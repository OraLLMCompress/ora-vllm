#pragma once

// Format-Agnostic Dense EXL3 Exact-Wire Engines (SM80..SM121 excluding SM10x/SM11x).
//
// Shares TraitEXL3 (all 11 ora_vllm format specs EXL3 rates, 27 specs), common.cuh PTX/MMA/FWHT/split-K
// primitives, and decode_tile.cuh (compute_exl3_direct_tile / compute_decode_tile<..., TokenSrc::kDense>)
// while keeping all MoE and dense-GGUF headers untouched so their cubins stay bit-identical.
//
// Numerical dynamic-range contract (same as traits_exl3.cuh / prefill_exl3_engine.cuh):
//   - Real EXL3 checkpoints use Rademacher signs su in {-1, +1} so |x * su| == |x|.
//   - Pre-multiplication 2^-10 scaling triggers when max(|x|) > 1e33f or max(|x|) * max(|su|) > 1e35f
//     BEFORE applying su (checked per 128-element half in M=1 direct decode and prefill, and per
//     256-element K-chunk in M=2..8 inline decode). In addition, FP16 activation staging shares one
//     guard exponent across each 256-element K-chunk in decode (both M=1 paired halves and M=2..8
//     inline) and across the entire K-row in prefill (M>=9).
//   - For Rademacher su in {-1, +1}, rows with non-zero |x| in [2^-120, 2^126] stay finite and
//     range-safe (including sv == 0 with nonzero bias) via bidirectional power-of-2 guard
//     exponents, decode per-256-K deferred 2^-40 hi_mask, and mul3_safe_f32 output restoration;
//     surviving transformed entries within FP16's ~24-bit mantissa+subnormal span of their shared
//     256-K chunk max (decode) or row max (prefill) are preserved.
//   - For arbitrary finite float16 su (including su == 0 masking a large entry), because pre-scaling
//     and the FP16 guard exponent are shared across each 256-K chunk (decode) or the full row
//     (prefill), a masked >1e33f entry in one block can raise the shared guard exponent and
//     underflow tiny survivors in the same 256-K chunk or row to 0 in FP16. Preserving arbitrary-su
//     survivors requires keeping both |x| and non-zero |x * su| in [2^-120, 2^126], keeping
//     max(|x|) <= 1e33f and max(|x|) * max(|su|) <= 1e35f when masking large entries with su == 0,
//     and keeping surviving |H_128(x * su)| within ~24 binary orders of the shared 256-K chunk max
//     (decode) or row max (prefill).
//
// Entry points (both kTileN = 128, 8 warps / 256 threads, FP16 and BF16 ActT):
//   - dense_decode_exl3_kernel: single-launch M=1 direct (kDirect=true, 3 CTAs/SM for K1..K4 and
//     half-rates, 2 CTAs/SM for K5..K8, tight 1-token partial stride, parallel 8-warp whole-256-K
//     split-K reduction) & M=2..8 inline FWHT (kDirect=false, kT=8), tile-indexed deterministic
//     FP32 split-K with deferred 2^-40 tail
//   - dense_prefill_exl3_kernel: 3-stage cp.async.ca K=64 FP16-MMA prefill (kT in {16, 32, 64})
//     consuming xh/xh_pow2 with mandatory pdl_wait() and tile-indexed deterministic FP32 split-K

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

#include "common.cuh"
#include "decode_tile.cuh"
#include "format_trait.cuh"

namespace sm120_unified {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1200
#define DENSE_EXL3_PF_MIN_BLOCKS_AREA 512u
#else
#define DENSE_EXL3_PF_MIN_BLOCKS_AREA 1024u
#endif

// =================================================================================================
// 1. Shared Dense EXL3 Epilogue (Decode & Prefill, kSplitK == 1 & kSplitK > 1, kTileN == 128)
// =================================================================================================
//
// Single source of truth for:
//   - SMEM s_out[8][132] scatter aliasing dead s_x (with unconditional CTA barriers across warps)
//   - Tile-indexed coherent FP32 split-K partials (+ deferred 2^-40 scale tail when kHasDeferredScale)
//   - Deterministic split-K reduction (parallel 8-warp at M=1 direct; ascending for M >= 2)
//     & warp-ballot hi_mask harmonization
//   - 128-wide output FWHT + sv scaling via mul3_safe_f32 + optional single-add FP32 bias
//   - 8-byte aligned ActIO<ActT>::store4 with size_t row stride addressing.

template <typename ActT, uint32_t kT, uint32_t kSplitK, bool kHasDeferredScale, bool kDirect>
CUDA_INLINE void dense_exl3_epilogue(
    ActT *__restrict__ y,
    const ActT *__restrict__ bias,
    Exl3OutAux out_aux,
    float *__restrict__ split_partials,
    uint32_t *__restrict__ split_counters,
    uint32_t &s_splitk_last,
    void *s_x_raw,
    uint8_t (&s_epi_hi)[8],
    const float *__restrict__ s_pow2_row,
    const float (&acc)[kT / 8u][4],
    uint32_t hi_mask,
    uint32_t m,
    uint32_t y_stride) {
  static_assert(kT % 8u == 0u && kT >= 8u && kT <= 64u, "dense_exl3_epilogue requires kT in {8,16,32,64}");
  static_assert(!kHasDeferredScale || kSplitK <= 32u,
                "EXL3 deferred-scale warp-ballot mask requires kSplitK <= 32");
  constexpr uint32_t kMT = kT / 8u;
  constexpr uint32_t kEpiTok = 8u;
  constexpr uint32_t kOutStride = 132u;
  constexpr float kHiUp = 1099511627776.0f;          // exact 2^+40
  constexpr float kHiDown = 1.0f / 1099511627776.0f;  // exact 2^-40

  // Re-read hardware CTA coordinates in the epilogue so ptxas does not keep CTA indices,
  // slot_base, or live in registers across the main K-loop (eliminating register spills on K5/K6).
  uint32_t row_tile, split_idx, tile;
  asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(row_tile));
  asm volatile("mov.u32 %0, %%ctaid.y;" : "=r"(split_idx));
  asm volatile("mov.u32 %0, %%ctaid.z;" : "=r"(tile));
  const uint32_t slot_base = kDirect ? tile : (tile * kT);
  const uint32_t live = kDirect ? 1u : min(kT, m - slot_base);

  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t g = lane >> 2;
  const uint32_t q = lane & 3u;
  const uint32_t global_row_base = row_tile * 128u;
  const uint32_t r_cta0 = wid * 16u + g;
  const uint32_t r_cta1 = r_cta0 + 8u;

  auto load_sv_bias = [&](float (&sv_v)[4], float (&bias_v)[4]) {
    exl3_load_sv_bias<ActT>(out_aux.sv, bias, global_row_base, lane, sv_v, bias_v);
  };

  auto finish_and_store = [&](float (&ov)[4], const float (&sv_v)[4], const float (&bias_v)[4],
                              float pw, uint32_t tok) {
    exl3_finish_and_store<ActT>(
        ov, sv_v, bias_v, out_aux.sv != nullptr, bias != nullptr, pw, lane,
        y, static_cast<size_t>(slot_base + tok), y_stride, global_row_base);
  };

  float *s_out = reinterpret_cast<float *>(s_x_raw);

  // Scatter one 8-token MMA accumulator chunk into dead s_x (as s_out[8][132]) and publish
  // optional deferred-scale bits with unconditional CTA synchronization across all warps.
  auto scatter_chunk = [&](uint32_t mt, uint32_t chunk_live) {
    if (chunk_live > 0u) {
      const uint32_t lt0 = 2u * q, lt1 = lt0 + 1u;
      if (lt0 < chunk_live) {
        s_out[lt0 * kOutStride + r_cta0] = acc[mt][0];
        s_out[lt0 * kOutStride + r_cta1] = acc[mt][2];
      }
      if (lt1 < chunk_live) {
        s_out[lt1 * kOutStride + r_cta0] = acc[mt][1];
        s_out[lt1 * kOutStride + r_cta1] = acc[mt][3];
      }
      if constexpr (kHasDeferredScale) {
        if (wid == 0u && g == 0u) {
          if (lt0 < chunk_live) s_epi_hi[lt0] = ((hi_mask >> (2u * mt)) & 1u) ? 1u : 0u;
          if (lt1 < chunk_live) s_epi_hi[lt1] = ((hi_mask >> (2u * mt + 1u)) & 1u) ? 1u : 0u;
        }
      }
    }
    __syncthreads();
  };

  // Unconditional barrier: all s_x reads (and cp_async_wait<0>() in prefill) must finish
  // across the whole CTA before aliasing dead s_x as float s_out[8][132].
  __syncthreads();

  if constexpr (kDirect) {
    // M=1 direct decode epilogue: tight 1-token partial stride (kSplitK * 128 + align4(kSplitK)
    // floats/tile, 8x smaller than kT=8) and parallel 8-warp split-K reduction.
    static_assert(kHasDeferredScale, "kDirect decode epilogue requires deferred scale");
    if (q == 0u) {
      s_out[r_cta0] = acc[0][0];
      s_out[r_cta1] = acc[0][2];
      if (wid == 0u && g == 0u) s_epi_hi[0] = (hi_mask & 1u) ? 1u : 0u;
    }
    __syncthreads();

    if constexpr (kSplitK == 1u) {
      (void)split_partials;
      (void)split_counters;
      (void)s_splitk_last;
      (void)split_idx;
      if (wid == 0u) {
        float sv_v[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        float bias_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        load_sv_bias(sv_v, bias_v);
        const float4 f4 = *reinterpret_cast<const float4 *>(s_out + 4u * lane);
        float ov[4] = {f4.x, f4.y, f4.z, f4.w};
        const float pw = (s_epi_hi[0] != 0u) ? kHiUp : 1.0f;
        finish_and_store(ov, sv_v, bias_v, pw, 0u);
      }
      return;
    }

    constexpr size_t kTilePartials = static_cast<size_t>(kSplitK) * 128u;
    constexpr size_t kScaleStride =
        (static_cast<size_t>(kSplitK) + 3u) & ~static_cast<size_t>(3u);
    constexpr size_t kTileStride = kTilePartials + kScaleStride;
    static_assert((kTileStride & 3u) == 0u, "kTileStride must remain 16-byte aligned for float4");
    const size_t tile_id = static_cast<size_t>(tile) * gridDim.x + row_tile;
    const size_t tile_base = tile_id * kTileStride;

    if (wid == 0u) {
      const float4 f4 = *reinterpret_cast<const float4 *>(s_out + 4u * lane);
      store_f32x4_cg(
          split_partials + tile_base + static_cast<size_t>(split_idx) * 128u + 4u * lane, f4);
      if (lane == 0u) {
        const float sc = (s_epi_hi[0] != 0u) ? kHiUp : 1.0f;
        store_f32_cg(split_partials + tile_base + kTilePartials + split_idx, sc);
      }
    }

    // splitk_cta_arrive_is_last executes CTA barriers before and after the atomic, so warp 0's
    // read of s_out[0..127] completes before the 8 warps reuse s_out[0..7][0..131] below.
    if (!splitk_cta_arrive_is_last<kSplitK>(
            split_counters, tile, row_tile, gridDim.x, s_splitk_last)) {
      return;
    }

    const float sc_lane =
        (lane < kSplitK)
            ? load_f32_cg(split_partials + tile_base + kTilePartials + lane)
            : 1.0f;
    const uint32_t hi_bits = __ballot_sync(0xffffffffu, sc_lane > 1.0f);
    const bool any_hi = (hi_bits != 0u);

    auto load_scaled = [&](uint32_t s, float (&dst)[4]) {
      const float4 p4 = load_f32x4_cg(
          split_partials + tile_base + static_cast<size_t>(s) * 128u + 4u * lane);
      if (any_hi && ((hi_bits & (1u << s)) == 0u)) {
        dst[0] = p4.x * kHiDown;
        dst[1] = p4.y * kHiDown;
        dst[2] = p4.z * kHiDown;
        dst[3] = p4.w * kHiDown;
      } else {
        dst[0] = p4.x;
        dst[1] = p4.y;
        dst[2] = p4.z;
        dst[3] = p4.w;
      }
    };

    if constexpr (kSplitK <= 4u) {
      if (wid == 0u) {
        float ov[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        PRAGMA_UNROLL
        for (uint32_t s = 0u; s < kSplitK; s++) {
          float ps[4];
          load_scaled(s, ps);
          PRAGMA_UNROLL
          for (uint32_t j = 0u; j < 4u; j++) ov[j] += ps[j];
        }
        float sv_v[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        float bias_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        load_sv_bias(sv_v, bias_v);
        finish_and_store(ov, sv_v, bias_v, any_hi ? kHiUp : 1.0f, 0u);
      }
    } else {
      constexpr uint32_t kActiveWarps = (kSplitK < 8u) ? kSplitK : 8u;
      if (wid < kActiveWarps) {
        const uint32_t s_lo = (wid * kSplitK) / kActiveWarps;
        const uint32_t s_hi = ((wid + 1u) * kSplitK) / kActiveWarps;
        float wv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t s = s_lo; s < s_hi; s++) {
          float ps[4];
          load_scaled(s, ps);
          PRAGMA_UNROLL
          for (uint32_t j = 0u; j < 4u; j++) wv[j] += ps[j];
        }
        *reinterpret_cast<float4 *>(s_out + wid * kOutStride + 4u * lane) =
            make_float4(wv[0], wv[1], wv[2], wv[3]);
      }
      __syncthreads();
      if (wid == 0u) {
        float ov[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        PRAGMA_UNROLL
        for (uint32_t w = 0u; w < kActiveWarps; w++) {
          const float4 f4 = *reinterpret_cast<const float4 *>(s_out + w * kOutStride + 4u * lane);
          ov[0] += f4.x;
          ov[1] += f4.y;
          ov[2] += f4.z;
          ov[3] += f4.w;
        }
        float sv_v[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        float bias_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        load_sv_bias(sv_v, bias_v);
        finish_and_store(ov, sv_v, bias_v, any_hi ? kHiUp : 1.0f, 0u);
      }
    }
    return;
  }

  if constexpr (kSplitK == 1u) {
    (void)split_partials;
    (void)split_counters;
    (void)s_splitk_last;
    (void)tile;
    (void)split_idx;
    float sv_v[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    float bias_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    load_sv_bias(sv_v, bias_v);
    PRAGMA_UNROLL
    for (uint32_t mt = 0u; mt < kMT; mt++) {
      const uint32_t base_tok = 8u * mt;
      const uint32_t chunk_live = (base_tok < live) ? min(kEpiTok, live - base_tok) : 0u;
      scatter_chunk(mt, chunk_live);
      if (wid < chunk_live) {
        const float4 f4 = *reinterpret_cast<const float4 *>(s_out + wid * kOutStride + 4u * lane);
        float ov[4] = {f4.x, f4.y, f4.z, f4.w};
        const float pw =
            kHasDeferredScale ? ((s_epi_hi[wid] != 0u) ? kHiUp : 1.0f) : s_pow2_row[base_tok + wid];
        finish_and_store(ov, sv_v, bias_v, pw, base_tok + wid);
      }
      if constexpr (kMT > 1u) {
        if (mt + 1u < kMT) __syncthreads();
      }
    }
  } else {
    // Tile-indexed partials: ((tile_id * kSplitK + split_idx) * kT + tok) * 128 + 4 * lane.
    // When kHasDeferredScale, append kSplitK * kT scale floats right after the tile's partials;
    // because kT % 8 == 0, kTileStride is a multiple of 8 floats (32-byte aligned for float4).
    constexpr size_t kTilePartials = static_cast<size_t>(kSplitK) * kT * 128u;
    constexpr size_t kTileStride =
        kHasDeferredScale ? (kTilePartials + static_cast<size_t>(kSplitK) * kT) : kTilePartials;
    static_assert((kTileStride & 3u) == 0u, "kTileStride must remain 16-byte aligned for float4");
    const size_t tile_id = static_cast<size_t>(tile) * gridDim.x + row_tile;
    const size_t tile_base = tile_id * kTileStride;
    const size_t my_split_off = tile_base + static_cast<size_t>(split_idx) * (kT * 128u);

    PRAGMA_UNROLL
    for (uint32_t mt = 0u; mt < kMT; mt++) {
      const uint32_t base_tok = 8u * mt;
      const uint32_t chunk_live = (base_tok < live) ? min(kEpiTok, live - base_tok) : 0u;
      scatter_chunk(mt, chunk_live);
      if (wid < chunk_live) {
        const uint32_t tok = base_tok + wid;
        const float4 f4 = *reinterpret_cast<const float4 *>(s_out + wid * kOutStride + 4u * lane);
        store_f32x4_cg(split_partials + my_split_off + static_cast<size_t>(tok) * 128u + 4u * lane, f4);
        if constexpr (kHasDeferredScale) {
          if (lane == 0u) {
            const float sc = (s_epi_hi[wid] != 0u) ? kHiUp : 1.0f;
            store_f32_cg(
                split_partials + tile_base + kTilePartials + static_cast<size_t>(tok) * kSplitK + split_idx,
                sc);
          }
        }
      }
      if constexpr (kMT > 1u) {
        if (mt + 1u < kMT) __syncthreads();
      }
    }

    if (!splitk_cta_arrive_is_last<kSplitK>(
            split_counters, tile, row_tile, gridDim.x, s_splitk_last)) {
      return;
    }

    float sv_v[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    float bias_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    load_sv_bias(sv_v, bias_v);

    PRAGMA_UNROLL
    for (uint32_t mt = 0u; mt < kMT; mt++) {
      const uint32_t tok = 8u * mt + wid;
      if (tok < live) {
        uint32_t hi_bits = 0u;
        bool any_hi = false;
        if constexpr (kHasDeferredScale) {
          const float sc_lane =
              (lane < kSplitK)
                  ? load_f32_cg(split_partials + tile_base + kTilePartials +
                                static_cast<size_t>(tok) * kSplitK + lane)
                  : 1.0f;
          hi_bits = __ballot_sync(0xffffffffu, sc_lane > 1.0f);
          any_hi = (hi_bits != 0u);
        }
        const size_t tok_off = static_cast<size_t>(tok) * 128u + 4u * lane;
        float ov[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        auto accum_split = [&](uint32_t s) {
          const float4 p4 = load_f32x4_cg(
              split_partials + tile_base + static_cast<size_t>(s) * (kT * 128u) + tok_off);
          if (kHasDeferredScale && any_hi && ((hi_bits & (1u << s)) == 0u)) {
            ov[0] = fmaf(p4.x, kHiDown, ov[0]);
            ov[1] = fmaf(p4.y, kHiDown, ov[1]);
            ov[2] = fmaf(p4.z, kHiDown, ov[2]);
            ov[3] = fmaf(p4.w, kHiDown, ov[3]);
          } else {
            ov[0] += p4.x;
            ov[1] += p4.y;
            ov[2] += p4.z;
            ov[3] += p4.w;
          }
        };
        if constexpr (kSplitK <= 4u) {
          PRAGMA_UNROLL
          for (uint32_t s = 0u; s < kSplitK; s++) accum_split(s);
        } else {
          // Avoid unrolling >=5 float4 loads under the 80-reg (3 CTAs/SM) / 128-reg (2 CTAs/SM) caps.
#pragma unroll 1
          for (uint32_t s = 0u; s < kSplitK; s++) accum_split(s);
        }
        const float pw = kHasDeferredScale ? (any_hi ? kHiUp : 1.0f) : s_pow2_row[tok];
        finish_and_store(ov, sv_v, bias_v, pw, tok);
      }
    }
  }
}

// =================================================================================================
// 2. Dense EXL3 Decode Kernel (M=1 Direct 8-Warp Parallel FWHT & M=2..8 Inline FWHT, kT=8)
// =================================================================================================

template <
    class Trait,
    typename ActT,
    uint32_t kShapeN,
    uint32_t kShapeK,
    uint32_t kSplitK,
    bool kDirect>
__global__ void __launch_bounds__(
    256,
    (Trait::kWords <= 32u) ? 3 : ((!kDirect && kSplitK > 4u) ? 1 : 2))
dense_decode_exl3_kernel(
    const ActT *x,
    const int32_t *__restrict__ wire,
    Exl3ActAux act_aux,
    Exl3OutAux out_aux,
    const ActT *__restrict__ bias,
    ActT *__restrict__ y,
    float *__restrict__ split_partials,
    uint32_t *__restrict__ split_counters,
    uint32_t m,
    uint32_t y_stride) {
  static_assert(Trait::kPrefillIsFp16 && Trait::kOutHasHadamard &&
                    Trait::kActKOrder == KOrder::kExl3,
                "dense_decode_exl3_kernel requires an EXL3 FormatTrait");
  static_assert(kShapeN % 128u == 0u && kShapeK % 256u == 0u,
                "EXL3 dense decode requires N % 128 == 0 and K % 256 == 0");
  static_assert(kSplitK >= 1u && kSplitK <= 32u && kSplitK <= (kShapeK / 256u),
                "EXL3 dense decode requires 1 <= kSplitK <= min(32, K/256)");

  constexpr uint32_t kTileN = 128u;
  constexpr uint32_t kT = 8u;
  using Geom = DecodeTileGeom<kTileN, kT, 0u>;
  constexpr uint32_t kKB = kShapeK / 256u;
  constexpr uint32_t kMT = Geom::kMT;            // 1
  constexpr uint32_t kSmemBufs = Geom::kSmemBufs;  // 2
  constexpr uint32_t kSmemXCount = Geom::kSmemXCount;  // 512 uint2 -> 8,192 B total

  __shared__ alignas(16) uint2 s_x[kSmemBufs][kSmemXCount];
  __shared__ alignas(16) float s_sum[kSmemBufs][kT][1];
  __shared__ float s_pow2[kSmemBufs][kT];
  __shared__ Exl3DirectScratch<kSmemBufs, kDirect> s_direct;
  __shared__ uint8_t s_epi_hi[8];
  __shared__ uint32_t s_splitk_last;
  static_assert(8u * 132u * sizeof(float) <= sizeof(s_x),
                "s_out[8][132] (4,224 B) must fit inside dead s_x");

  pdl_wait();

  if (y_stride < kShapeN || (y_stride & 3u) != 0u ||
      (reinterpret_cast<uintptr_t>(y) & 7u) != 0u ||
      (bias != nullptr && (reinterpret_cast<uintptr_t>(bias) & 7u) != 0u) ||
      act_aux.stride != 0u || out_aux.stride != 0u) {
    if (threadIdx.x == 0u) __trap();
    return;
  }

  const uint32_t row_tile = blockIdx.x;
  const uint32_t split_idx = blockIdx.y;
  const uint32_t tile = blockIdx.z;

  const uint32_t slot_base = kDirect ? tile : (tile * kT);
  if (slot_base >= m) return;
  const uint32_t live = kDirect ? 1u : min(kT, m - slot_base);

  const uint32_t u_begin =
      static_cast<uint32_t>((static_cast<uint64_t>(kKB) * split_idx) / kSplitK);
  const uint32_t u_end =
      static_cast<uint32_t>((static_cast<uint64_t>(kKB) * (split_idx + 1u)) / kSplitK);
  if (u_begin >= u_end) return;

  float y_acc_m0[kMT][4] = {};
  float y_acc_m2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  uint32_t hi_mask = 0u;

  if constexpr (kDirect) {
    (void)s_sum;
    (void)y_acc_m2;
    compute_exl3_direct_tile<
        Trait, kShapeN, kShapeK, kTileN, kT, /*kActMul=*/false, ActT, Exl3ActAux, /*kPair256=*/true>(
        x, wire, act_aux, /*expert=*/0u, tile, row_tile, 2u * u_begin, 2u * u_end,
        /*topk=*/1u, /*clamp_limit=*/0.0f, s_x, s_pow2, s_direct, y_acc_m0, hi_mask);
  } else {
    (void)s_direct;
    compute_decode_tile<
        Trait, kShapeN, kShapeK, kTileN, kT, /*kMode=*/0u, /*kCopies=*/0u, /*kActMul=*/false,
        ActT, Exl3ActAux, /*kPreHad=*/false, TokenSrc::kDense>(
        x, wire, nullptr, nullptr, 0u, act_aux, nullptr,
        /*expert=*/0u, tile, live, row_tile, u_begin, u_end, m, /*topk=*/1u, /*clamp_limit=*/0.0f,
        s_x, s_sum, s_pow2, y_acc_m0, y_acc_m2, &hi_mask);
  }

  if (threadIdx.x == 0u) pdl_launch_dependents();

  dense_exl3_epilogue<ActT, kT, kSplitK, /*kHasDeferredScale=*/true, kDirect>(
      y, bias, out_aux, split_partials, split_counters, s_splitk_last,
      s_x, s_epi_hi, nullptr, y_acc_m0, hi_mask,
      m, y_stride);
}

// =================================================================================================
// 3. Dense EXL3 FP16-MMA Prefill Kernel (kTileN=128, 1x8 Warps, 3-Stage cp.async.ca, Split-K)
// =================================================================================================

template <uint32_t kShapeK, uint32_t kT>
CUDA_INLINE void dense_stage_k64_f16(
    const __half *xh,
    uint32_t slot_base,
    uint32_t live,
    uint32_t st,
    uint2 *__restrict__ s_x_buf) {
  constexpr uint32_t kThreads = 256u;
  constexpr uint32_t kTotalVecs = kT * 8u;
  constexpr uint32_t kIters = (kTotalVecs + kThreads - 1u) / kThreads;
  const uint32_t v = threadIdx.x & 7u;
  const uint32_t ks_v = v >> 1;
  const uint32_t q_off = (v & 1u) << 1;
  const uint32_t st_col = st * 64u + v * 8u;
  PRAGMA_UNROLL
  for (uint32_t it = 0u; it < kIters; it++) {
    const uint32_t idx = it * kThreads + threadIdx.x;
    if constexpr (kTotalVecs < kIters * kThreads) {
      if (idx >= kTotalVecs) break;
    }
    const uint32_t tok = idx >> 3;
    const uint32_t mt = tok >> 3;
    const uint32_t ts = (tok & 7u) ^ ks_v;
    const bool valid = (tok < live);
    const __half *src = valid ? (xh + static_cast<size_t>(slot_base + tok) * kShapeK + st_col) : xh;
    // Coherent L1-cached cp.async.ca after pdl_wait() (no .CONSTANT hoisting across PDL boundary).
    cp_async_16_ca(&s_x_buf[mt * 128u + ks_v * 32u + 4u * ts + q_off], src, valid);
  }
  cp_async_commit();
}

template <
    class Trait,
    typename ActT,
    uint32_t kShapeN,
    uint32_t kShapeK,
    uint32_t kT,
    uint32_t kSplitK>
__global__ void __launch_bounds__(
    256,
    (((128u / 8u) * kT <= DENSE_EXL3_PF_MIN_BLOCKS_AREA) &&
     (Trait::kWords <= 48u || kT <= 16u)) ? 2 : 1)
dense_prefill_exl3_kernel(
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
                "dense_prefill_exl3_kernel requires an EXL3 FormatTrait");
  static_assert(kShapeN % 128u == 0u && kShapeK % 256u == 0u,
                "EXL3 dense prefill requires N % 128 == 0 and K % 256 == 0");
  static_assert(kT == 16u || kT == 32u || kT == 64u,
                "EXL3 dense prefill requires kT in {16, 32, 64}");
  static_assert(kSplitK >= 1u && kSplitK <= (kShapeK / 256u),
                "EXL3 dense prefill requires 1 <= kSplitK <= K / 256");

  constexpr uint32_t kKB = kShapeK / 256u;
  constexpr uint32_t kMT = kT / 8u;
  constexpr uint32_t kStages = 3u;
  constexpr uint32_t kChunkWords = Trait::kWords * 128u;

  __shared__ alignas(16) uint2 s_x[kStages][kMT * 128u];
  __shared__ float s_pow2[kT];
  __shared__ uint8_t s_epi_hi[8];
  __shared__ uint32_t s_splitk_last;
  static_assert(8u * 132u * sizeof(float) <= sizeof(s_x),
                "s_out[8][132] (4,224 B) must fit inside dead s_x");

  // Mandatory PDL wait BEFORE reading predecessor-written xh / xh_pow2 (sm120_moe_had128_in_grouped
  // signals pdl_launch_dependents() before finishing xh stores).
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
  __syncthreads();

  const uint32_t st_begin = (kSplitK == 1u) ? 0u : (4u * kc_begin);
  const uint32_t st_end = (kSplitK == 1u) ? (4u * kKB) : (4u * kc_end);
  dense_stage_k64_f16<kShapeK, kT>(xh, slot_base, live, st_begin, s_x[0]);
  dense_stage_k64_f16<kShapeK, kT>(xh, slot_base, live, st_begin + 1u, s_x[1]);

  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t r0 = wid * 16u;
  const uint32_t *rb_wire =
      reinterpret_cast<const uint32_t *>(wire) + static_cast<size_t>(row_tile) * kKB * kChunkWords;

  float acc[kMT][4] = {};

  uint32_t cur_buf = 0u;
  const uint32_t kc_lo = (kSplitK == 1u) ? 0u : kc_begin;
  const uint32_t kc_hi = (kSplitK == 1u) ? kKB : kc_end;
#pragma unroll 1
  for (uint32_t kc = kc_lo; kc < kc_hi; kc++) {
    if constexpr (kKB <= 2u) {
      asm volatile("" : "+r"(kc));
    }
    const uint32_t *chunk_ptr = rb_wire + static_cast<size_t>(kc) * kChunkWords;
    PRAGMA_UNROLL
    for (uint32_t qk = 0u; qk < 4u; qk++) {
      const uint32_t st = 4u * kc + qk;
      const typename Trait::Qtr qtr = Trait::load_qtr(chunk_ptr, r0, lane, qk);

      if (st + 1u < st_end) {
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();

      const uint32_t buf_use = cur_buf;
      cur_buf = (cur_buf == 2u) ? 0u : (cur_buf + 1u);
      const uint32_t issue_st = st + 2u;
      if (issue_st < st_end) {
        const uint32_t issue_buf = (buf_use == 0u) ? 2u : (buf_use - 1u);
        dense_stage_k64_f16<kShapeK, kT>(xh, slot_base, live, issue_st, s_x[issue_buf]);
      }

      const uint2 *sx_cur = s_x[buf_use];
      PRAGMA_UNROLL
      for (uint32_t ks_in = 0u; ks_in < 4u; ks_in++) {
        uint32_t a[4];
        Trait::decode_k16_f16(qtr, lane, ks_in, a);
        const uint32_t sl = lane ^ (ks_in << 2);
        const uint2 *sx_ks = sx_cur + ks_in * 32u + sl;
        uint2 xv0 = sx_ks[0];
        uint2 xv1 = sx_ks[128u];
        PRAGMA_UNROLL
        for (uint32_t mt = 0u; mt < kMT; mt += 2u) {
          uint2 nx0 = make_uint2(0u, 0u), nx1 = make_uint2(0u, 0u);
          if (mt + 2u < kMT) {
            nx0 = sx_ks[(mt + 2u) * 128u];
            nx1 = sx_ks[(mt + 3u) * 128u];
          }
          const uint32_t b0[2] = {xv0.x, xv0.y};
          const uint32_t b1[2] = {xv1.x, xv1.y};
          mma_m16n8k16_f32_f16(a, b0, acc[mt]);
          mma_m16n8k16_f32_f16(a, b1, acc[mt + 1u]);
          xv0 = nx0;
          xv1 = nx1;
        }
      }
    }
  }

  // Drain all outstanding async copies before dense_exl3_epilogue's CTA barrier and s_x aliasing.
  cp_async_wait<0>();

  if (threadIdx.x == 0u) pdl_launch_dependents();

  dense_exl3_epilogue<ActT, kT, kSplitK, /*kHasDeferredScale=*/false, /*kDirect=*/false>(
      y, bias, out_aux, split_partials, split_counters, s_splitk_last,
      s_x, s_epi_hi, s_pow2, acc, /*hi_mask=*/0u,
      m, y_stride);
}

}  // namespace sm120_unified
