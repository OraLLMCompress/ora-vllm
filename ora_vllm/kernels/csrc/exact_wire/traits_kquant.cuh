#pragma once

// K-Quant Family FormatTraits for the unified SM75..SM121 exact_wire Decode + BF16 Prefill engines:
//   - TraitQ2K ( 84 B / 256w = 2.6250 bpw)
//   - TraitQ3K (110 B / 256w = 3.4375 bpw)
//   - TraitQ4K (144 B / 256w = 4.5000 bpw)
//   - TraitQ5K (176 B / 256w = 5.5000 bpw)
//   - TraitQ6K (210 B / 256w = 6.5625 bpw)

#include <cuda_fp16.h>
#include <cstdint>


#include "common.cuh"
#include "format_trait.cuh"

namespace sm120_unified {

namespace kq_detail {

CUDA_INLINE int q3k_scale(const uint32_t (&sw)[3], uint32_t g) {
  auto byte_of = [&](uint32_t b) -> uint32_t {
    const uint32_t w = (b < 4u) ? sw[0] : ((b < 8u) ? sw[1] : sw[2]);
    return (w >> (8u * (b & 3u))) & 0xFFu;
  };
  const uint32_t lo4 = (g < 8u) ? (byte_of(g) & 0xFu) : (byte_of(g - 8u) >> 4);
  const uint32_t hi2 = (byte_of(8u + (g & 3u)) >> (2u * (g >> 2))) & 0x3u;
  return static_cast<int>(lo4 | (hi2 << 4)) - 32;
}

// Vectorized 4-scale quarter unpack for Q3_K: returns 4 unsigned bytes in [0..63] representing (scale + 32).
CUDA_INLINE uint32_t q3k_scales_qtr(const uint32_t (&sw)[3], uint32_t qk) {
  const uint32_t lo_w = (qk & 1u) ? sw[1] : sw[0];
  const uint32_t lo4 = ((qk >= 2u) ? (lo_w >> 4) : lo_w) & 0x0F0F0F0Fu;
  const uint32_t hi2 = ((sw[2] >> (2u * qk)) & 0x03030303u) << 4;
  return lo4 | hi2;
}

CUDA_INLINE float q45_min_dot(const uint32_t (&sw)[3], const float *s_sum_tok) {
  const uint32_t mlo = q4k_f16::mins_lo(sw);
  const uint32_t mhi = q4k_f16::mins_hi(sw);
  float p2 = 0.0f;
  p2 = fmaf(float((mlo >> 0) & 0xFFu), s_sum_tok[0], p2);
  p2 = fmaf(float((mlo >> 8) & 0xFFu), s_sum_tok[1], p2);
  p2 = fmaf(float((mlo >> 16) & 0xFFu), s_sum_tok[2], p2);
  p2 = fmaf(float((mlo >> 24) & 0xFFu), s_sum_tok[3], p2);
  p2 = fmaf(float((mhi >> 0) & 0xFFu), s_sum_tok[4], p2);
  p2 = fmaf(float((mhi >> 8) & 0xFFu), s_sum_tok[5], p2);
  p2 = fmaf(float((mhi >> 16) & 0xFFu), s_sum_tok[6], p2);
  p2 = fmaf(float((mhi >> 24) & 0xFFu), s_sum_tok[7], p2);
  return p2;
}

CUDA_INLINE void q45_min_dot_pair(
    uint32_t mlo0, uint32_t mhi0, uint32_t mlo1, uint32_t mhi1,
    const float *s_sum_tok, float &md0, float &md1) {
  const float4 sa = *reinterpret_cast<const float4 *>(s_sum_tok);
  const float4 sb = *reinterpret_cast<const float4 *>(s_sum_tok + 4u);
  float r0 = float((mlo0 >> 0) & 0xFFu) * sa.x;
  float r1 = float((mlo1 >> 0) & 0xFFu) * sa.x;
  r0 = fmaf(float((mlo0 >> 8) & 0xFFu), sa.y, r0);
  r1 = fmaf(float((mlo1 >> 8) & 0xFFu), sa.y, r1);
  r0 = fmaf(float((mlo0 >> 16) & 0xFFu), sa.z, r0);
  r1 = fmaf(float((mlo1 >> 16) & 0xFFu), sa.z, r1);
  r0 = fmaf(float((mlo0 >> 24) & 0xFFu), sa.w, r0);
  r1 = fmaf(float((mlo1 >> 24) & 0xFFu), sa.w, r1);
  r0 = fmaf(float((mhi0 >> 0) & 0xFFu), sb.x, r0);
  r1 = fmaf(float((mhi1 >> 0) & 0xFFu), sb.x, r1);
  r0 = fmaf(float((mhi0 >> 8) & 0xFFu), sb.y, r0);
  r1 = fmaf(float((mhi1 >> 8) & 0xFFu), sb.y, r1);
  r0 = fmaf(float((mhi0 >> 16) & 0xFFu), sb.z, r0);
  r1 = fmaf(float((mhi1 >> 16) & 0xFFu), sb.z, r1);
  r0 = fmaf(float((mhi0 >> 24) & 0xFFu), sb.w, r0);
  r1 = fmaf(float((mhi1 >> 24) & 0xFFu), sb.w, r1);
  md0 = r0;
  md1 = r1;
}

CUDA_INLINE void q2_min_dot_pair(
    const uint32_t (&scw0)[4], const uint32_t (&scw1)[4],
    const float *s_sum_tok, float &md0, float &md1) {
  float r0 = 0.0f, r1 = 0.0f;
  PRAGMA_UNROLL
  for (uint32_t w = 0u; w < 4u; w++) {
    const float4 sv = *reinterpret_cast<const float4 *>(s_sum_tok + 4u * w);
    const uint32_t v0 = scw0[w], v1 = scw1[w];
    r0 = fmaf(float((v0 >> 4) & 0xFu), sv.x, r0);
    r1 = fmaf(float((v1 >> 4) & 0xFu), sv.x, r1);
    r0 = fmaf(float((v0 >> 12) & 0xFu), sv.y, r0);
    r1 = fmaf(float((v1 >> 12) & 0xFu), sv.y, r1);
    r0 = fmaf(float((v0 >> 20) & 0xFu), sv.z, r0);
    r1 = fmaf(float((v1 >> 20) & 0xFu), sv.z, r1);
    r0 = fmaf(float((v0 >> 28) & 0xFu), sv.w, r0);
    r1 = fmaf(float((v1 >> 28) & 0xFu), sv.w, r1);
  }
  md0 = r0;
  md1 = r1;
}

CUDA_INLINE float q2_min_dot(const uint32_t (&scw)[4], const float *s_sum_tok) {
  float p2 = 0.0f;
  PRAGMA_UNROLL
  for (uint32_t w = 0u; w < 4u; w++) {
    const uint32_t v = scw[w];
    p2 = fmaf(float((v >> 4) & 0xFu), s_sum_tok[4u * w + 0u], p2);
    p2 = fmaf(float((v >> 12) & 0xFu), s_sum_tok[4u * w + 1u], p2);
    p2 = fmaf(float((v >> 20) & 0xFu), s_sum_tok[4u * w + 2u], p2);
    p2 = fmaf(float((v >> 28) & 0xFu), s_sum_tok[4u * w + 3u], p2);
  }
  return p2;
}

struct DualHdrM0 {
  uint32_t hdr0;
  uint32_t hdr1;
};

}  // namespace kq_detail

// =================================================================================================
// TraitQ2K (84 B / 256w = 2.6250 bpw)
// =================================================================================================

struct TraitQ2K : FormatTraitBase {
  static constexpr uint32_t kWords = 21u, kUnits = 5u, kTail = 1u;
  static constexpr bool kHasDscale = false;
  static constexpr KOrder kActKOrder = KOrder::kQuad0213;
  static constexpr uint32_t kMinGroups = 16u;

  using HdrM0 = kq_detail::DualHdrM0;

  CUDA_INLINE static HdrM0 hoist_hdr_m0(
      const uint32_t *chunk_ptr, const half *, uint32_t r0, uint32_t lane) {
    return {ld_nc_na_u32(chunk_ptr + 4u * r0 + lane),
            ld_nc_na_u32(chunk_ptr + 4u * (r0 + 8u) + lane)};
  }

  template <uint32_t kCopies, uint32_t kT, class MmaM0>
  CUDA_INLINE static void accumulate_m0(
      const uint32_t *chunk_ptr, const half *, const uint8_t *, uint32_t,
      uint32_t r0, uint32_t lane, uint32_t live,
      const HdrM0 &hdr,
      const float (*s_sum)[16u], const float *s_pow2,
      MmaM0 &&mma, float (&y_acc)[kT / 8u][4]) {
    constexpr uint32_t kMT = kT / 8u;
    const uint32_t g = lane >> 2, q = lane & 3u, qbase = 4u * g;
    const __half2 k1024 = __float2half2_rn(1024.0f);
    const __half2 kNeg1024 = __float2half2_rn(-1024.0f);
    uint32_t scw0[4] = {
        __shfl_sync(0xffffffffu, hdr.hdr0, qbase + 0u), __shfl_sync(0xffffffffu, hdr.hdr0, qbase + 1u),
        __shfl_sync(0xffffffffu, hdr.hdr0, qbase + 2u), __shfl_sync(0xffffffffu, hdr.hdr0, qbase + 3u),
    };
    uint32_t scw1[4] = {
        __shfl_sync(0xffffffffu, hdr.hdr1, qbase + 0u), __shfl_sync(0xffffffffu, hdr.hdr1, qbase + 1u),
        __shfl_sync(0xffffffffu, hdr.hdr1, qbase + 2u), __shfl_sync(0xffffffffu, hdr.hdr1, qbase + 3u),
    };
    const uint32_t dd0 = ld_nc_na_u32(chunk_ptr + 20u * 128u + r0 + g);
    const uint32_t dd1 = ld_nc_na_u32(chunk_ptr + 20u * 128u + r0 + 8u + g);
    float p_chunk[kMT][4] = {};
    PRAGMA_UNROLL
    for (uint32_t half_idx = 0u; half_idx < 2u; half_idx++) {
      const uint32_t qs0[2] = {
          ld_nc_na_u32(chunk_ptr + (1u + 2u * half_idx) * 512u + 4u * r0 + lane),
          ld_nc_na_u32(chunk_ptr + (2u + 2u * half_idx) * 512u + 4u * r0 + lane),
      };
      const uint32_t qs1[2] = {
          ld_nc_na_u32(chunk_ptr + (1u + 2u * half_idx) * 512u + 4u * (r0 + 8u) + lane),
          ld_nc_na_u32(chunk_ptr + (2u + 2u * half_idx) * 512u + 4u * (r0 + 8u) + lane),
      };
      PRAGMA_UNROLL
      for (uint32_t sub = 0u; sub < 4u; sub++) {
        const uint32_t j = 2u * half_idx + (sub >> 1);
        const uint32_t h_in_j = sub & 1u;
        const uint32_t mask = 0x00030003u << (2u * sub);
        const __half2 kInv = __float2half2_rn(sub == 0u ? 1.0f : (sub == 1u ? 0.25f : (sub == 2u ? 0.0625f : 0.015625f)));
        const uint32_t sc0_lo4 = scw0[j] & 0x0F0F0F0Fu;
        const uint32_t sc1_lo4 = scw1[j] & 0x0F0F0F0Fu;
        PRAGMA_UNROLL
        for (uint32_t hu = 0u; hu < 2u; hu++) {
          const uint32_t ks = 4u * j + 2u * h_in_j + hu;
          const uint32_t sb = 2u * h_in_j + hu;
          const __half2 cs0 = __hmul2(__hsub2(q4k_f16::as_h2(q4k_f16::magic_pair(sc0_lo4, sb, sb)), k1024), kInv);
          const __half2 cs1 = __hmul2(__hsub2(q4k_f16::as_h2(q4k_f16::magic_pair(sc1_lo4, sb, sb)), k1024), kInv);
          const __half2 ncs0 = __hmul2(cs0, kNeg1024);
          const __half2 ncs1 = __hmul2(cs1, kNeg1024);
          const uint32_t x0 = qs0[hu], x1 = qs1[hu], y0 = x0 >> 8, y1 = x1 >> 8;
          const uint32_t a[4] = {
              q4k_f16::as_u32(__hfma2(q4k_f16::as_h2((x0 & mask) | 0x64006400u), cs0, ncs0)),
              q4k_f16::as_u32(__hfma2(q4k_f16::as_h2((x1 & mask) | 0x64006400u), cs1, ncs1)),
              q4k_f16::as_u32(__hfma2(q4k_f16::as_h2((y0 & mask) | 0x64006400u), cs0, ncs0)),
              q4k_f16::as_u32(__hfma2(q4k_f16::as_h2((y1 & mask) | 0x64006400u), cs1, ncs1)),
          };
          mma(a, ks, p_chunk);
        }
      }
    }
    fold_affine_m0_pair(
        dd0, dd1, q, live, s_pow2, p_chunk, y_acc,
        [&](uint32_t t, float &md0, float &md1) { kq_detail::q2_min_dot_pair(scw0, scw1, s_sum[t], md0, md1); });
  }

  static constexpr bool kHasPrefillBf16 = true;
  static constexpr bool kPrefillQtrSharesHalf = true;
  struct PrefillHdr {
    uint32_t scw0[4], scw1[4];
    float d0, ndm0, d1, ndm1;
  };
  struct PrefillQtr {
    uint32_t qs0[2], qs1[2];
  };
  CUDA_INLINE static PrefillHdr hoist_prefill_hdr(
      const uint32_t *chunk_ptr, const half *d_ptr, uint32_t r0, uint32_t lane) {
    const HdrM0 h = hoist_hdr_m0(chunk_ptr, d_ptr, r0, lane);
    const uint32_t g = lane >> 2, qbase = 4u * g;
    const uint32_t dd0 = ld_nc_na_u32(chunk_ptr + 20u * 128u + r0 + g);
    const uint32_t dd1 = ld_nc_na_u32(chunk_ptr + 20u * 128u + r0 + 8u + g);
    return {
        {__shfl_sync(0xffffffffu, h.hdr0, qbase + 0u), __shfl_sync(0xffffffffu, h.hdr0, qbase + 1u),
         __shfl_sync(0xffffffffu, h.hdr0, qbase + 2u), __shfl_sync(0xffffffffu, h.hdr0, qbase + 3u)},
        {__shfl_sync(0xffffffffu, h.hdr1, qbase + 0u), __shfl_sync(0xffffffffu, h.hdr1, qbase + 1u),
         __shfl_sync(0xffffffffu, h.hdr1, qbase + 2u), __shfl_sync(0xffffffffu, h.hdr1, qbase + 3u)},
        __half2float(__ushort_as_half(static_cast<unsigned short>(dd0 & 0xFFFFu))),
        -__half2float(__ushort_as_half(static_cast<unsigned short>(dd0 >> 16))),
        __half2float(__ushort_as_half(static_cast<unsigned short>(dd1 & 0xFFFFu))),
        -__half2float(__ushort_as_half(static_cast<unsigned short>(dd1 >> 16))),
    };
  }
  CUDA_INLINE static PrefillQtr load_prefill_qtr(
      const uint32_t *chunk_ptr, const half *, uint32_t r0, uint32_t lane,
      const PrefillHdr &, uint32_t qk) {
    const uint32_t half_idx = qk >> 1;
    return {{ld_nc_na_u32(chunk_ptr + (1u + 2u * half_idx) * 512u + 4u * r0 + lane),
             ld_nc_na_u32(chunk_ptr + (2u + 2u * half_idx) * 512u + 4u * r0 + lane)},
            {ld_nc_na_u32(chunk_ptr + (1u + 2u * half_idx) * 512u + 4u * (r0 + 8u) + lane),
             ld_nc_na_u32(chunk_ptr + (2u + 2u * half_idx) * 512u + 4u * (r0 + 8u) + lane)}};
  }
  template <uint32_t kCopies>
  CUDA_INLINE static void decode_k16_bf16(
      const PrefillQtr &qtr, const uint8_t *, uint32_t, uint32_t,
      const PrefillHdr &hdr, uint32_t qk, uint32_t ks_in, uint32_t (&a)[4]) {
    const uint32_t sub = 2u * (qk & 1u) + (ks_in >> 1);
    const uint32_t bit_sh = 2u * sub;
    const uint32_t hu = ks_in & 1u;
    const uint32_t b0 = (hdr.scw0[qk] >> (8u * ks_in)) & 0xFFu;
    const uint32_t b1 = (hdr.scw1[qk] >> (8u * ks_in)) & 0xFFu;
    const float ds0 = hdr.d0 * static_cast<float>(b0 & 0xFu);
    const float mn0 = hdr.ndm0 * static_cast<float>(b0 >> 4);
    const float ds1 = hdr.d1 * static_cast<float>(b1 & 0xFu);
    const float mn1 = hdr.ndm1 * static_cast<float>(b1 >> 4);
    const uint32_t x0 = (qtr.qs0[hu] >> bit_sh) & 0x03030303u;
    const uint32_t x1 = (qtr.qs1[hu] >> bit_sh) & 0x03030303u;
    a[0] = f32x2_to_bf16x2_u32(fmaf(ds0, static_cast<float>(x0 & 0xFFu), mn0),
                               fmaf(ds0, static_cast<float>((x0 >> 8) & 0xFFu), mn0));
    a[2] = f32x2_to_bf16x2_u32(fmaf(ds0, static_cast<float>((x0 >> 16) & 0xFFu), mn0),
                               fmaf(ds0, static_cast<float>((x0 >> 24) & 0xFFu), mn0));
    a[1] = f32x2_to_bf16x2_u32(fmaf(ds1, static_cast<float>(x1 & 0xFFu), mn1),
                               fmaf(ds1, static_cast<float>((x1 >> 8) & 0xFFu), mn1));
    a[3] = f32x2_to_bf16x2_u32(fmaf(ds1, static_cast<float>((x1 >> 16) & 0xFFu), mn1),
                               fmaf(ds1, static_cast<float>((x1 >> 24) & 0xFFu), mn1));
  }

  struct HdrM2 {
    uint4 sc_u4;
    uint32_t dd;
  };

  CUDA_INLINE static HdrM2 hoist_hdr_m2(
      const uint32_t *chunk_ptr, const half *, uint32_t rl, uint32_t) {
    return {
        ld_nc_na_v4(reinterpret_cast<const uint4 *>(chunk_ptr) + rl),
        ld_nc_na_u32(chunk_ptr + 20u * 128u + rl),
    };
  }

  template <uint32_t kCopies, uint32_t kT, class MmaM2>
  CUDA_INLINE static void accumulate_m2(
      const uint32_t *chunk_ptr, const half *, const uint8_t *, uint32_t,
      uint32_t rl, uint32_t, uint32_t live,
      const HdrM2 &hdr,
      const float (*s_sum)[16u], const float *s_pow2,
      MmaM2 &&mma, float (&y_acc)[4]) {
    const __half2 k1024 = __float2half2_rn(1024.0f);
    const uint32_t scw[4] = {hdr.sc_u4.x, hdr.sc_u4.y, hdr.sc_u4.z, hdr.sc_u4.w};
    const uint32_t dd = hdr.dd;
    float p_chunk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    PRAGMA_UNROLL
    for (uint32_t half_idx = 0u; half_idx < 2u; half_idx++) {
      const uint4 q0 = ld_nc_na_v4(reinterpret_cast<const uint4 *>(chunk_ptr + (1u + 2u * half_idx) * 512u) + rl);
      const uint4 q1 = ld_nc_na_v4(reinterpret_cast<const uint4 *>(chunk_ptr + (2u + 2u * half_idx) * 512u) + rl);
      const uint32_t qw[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
      PRAGMA_UNROLL
      for (uint32_t sub = 0u; sub < 4u; sub++) {
        const uint32_t j = 2u * half_idx + (sub >> 1);
        const uint32_t h_in_j = sub & 1u;
        const uint32_t bit_sh = 2u * sub;
        const uint32_t sc_lo4 = scw[j] & 0x0F0F0F0Fu;
        PRAGMA_UNROLL
        for (uint32_t hu = 0u; hu < 2u; hu++) {
          const uint32_t sb = 2u * h_in_j + hu;
          const __half2 cs = __hsub2(q4k_f16::as_h2(q4k_f16::magic_pair(sc_lo4, sb, sb)), k1024);
          PRAGMA_UNROLL
          for (uint32_t wi = 0u; wi < 4u; wi++) {
            const uint32_t xv = qw[4u * hu + wi];
            const uint32_t a0 = q4k_f16::as_u32(__hmul2(__hsub2(q4k_f16::as_h2(((xv >> bit_sh) & 0x00030003u) | 0x64006400u), k1024), cs));
            const uint32_t a2 = q4k_f16::as_u32(__hmul2(__hsub2(q4k_f16::as_h2(((xv >> (8u + bit_sh)) & 0x00030003u) | 0x64006400u), k1024), cs));
            mma(a0, a2, 16u * j + 8u * h_in_j + 4u * hu + wi, p_chunk);
          }
        }
      }
    }
    fold_affine_m2(
        dd, live, s_pow2, p_chunk, y_acc,
        [&](uint32_t t) { return kq_detail::q2_min_dot(scw, s_sum[t]); });
  }
};

// =================================================================================================
// TraitQ3K (110 B / 256w = 3.4375 bpw)
// =================================================================================================

struct TraitQ3K : FormatTraitBase {
  static constexpr uint32_t kWords = 27u, kUnits = 6u, kTail = 3u;
  static constexpr bool kHasDscale = true;
  static constexpr KOrder kActKOrder = KOrder::kQuad0213;
  static constexpr uint32_t kMinGroups = 0u;

  struct HdrM0 {
    uint32_t sw0[3], sw1[3];
    uint32_t hm0[2], hm1[2];
    half hd0, hd1;
  };

  CUDA_INLINE static HdrM0 hoist_hdr_m0(
      const uint32_t *chunk_ptr, const half *d_ptr, uint32_t r0, uint32_t lane) {
    const uint32_t g = lane >> 2;
    return {
        {ld_nc_na_u32(chunk_ptr + 24u * 128u + r0 + g),
         ld_nc_na_u32(chunk_ptr + 25u * 128u + r0 + g),
         ld_nc_na_u32(chunk_ptr + 26u * 128u + r0 + g)},
        {ld_nc_na_u32(chunk_ptr + 24u * 128u + r0 + 8u + g),
         ld_nc_na_u32(chunk_ptr + 25u * 128u + r0 + 8u + g),
         ld_nc_na_u32(chunk_ptr + 26u * 128u + r0 + 8u + g)},
        {ld_nc_na_u32(chunk_ptr + 0u * 512u + 4u * r0 + lane),
         ld_nc_na_u32(chunk_ptr + 1u * 512u + 4u * r0 + lane)},
        {ld_nc_na_u32(chunk_ptr + 0u * 512u + 4u * (r0 + 8u) + lane),
         ld_nc_na_u32(chunk_ptr + 1u * 512u + 4u * (r0 + 8u) + lane)},
        d_ptr[r0 + g],
        d_ptr[r0 + 8u + g],
    };
  }

  template <uint32_t kCopies, uint32_t kT, class MmaM0>
  CUDA_INLINE static void accumulate_m0(
      const uint32_t *chunk_ptr, const half *, const uint8_t *, uint32_t,
      uint32_t r0, uint32_t lane, uint32_t live,
      const HdrM0 &hdr,
      const float (*)[1u], const float *s_pow2,
      MmaM0 &&mma, float (&y_acc)[kT / 8u][4]) {
    constexpr uint32_t kMT = kT / 8u;
    const uint32_t q = lane & 3u;
    const __half2 k1028 = __float2half2_rn(1028.0f);
    const uint32_t sw0[3] = {hdr.sw0[0], hdr.sw0[1], hdr.sw0[2]};
    const uint32_t sw1[3] = {hdr.sw1[0], hdr.sw1[1], hdr.sw1[2]};
    const uint32_t hm0[2] = {hdr.hm0[0], hdr.hm0[1]};
    const uint32_t hm1[2] = {hdr.hm1[0], hdr.hm1[1]};
    float p_chunk[kMT][4] = {};
    PRAGMA_UNROLL
    for (uint32_t half_idx = 0u; half_idx < 2u; half_idx++) {
      const uint32_t qs0[2] = {
          ld_nc_na_u32(chunk_ptr + (2u + 2u * half_idx) * 512u + 4u * r0 + lane),
          ld_nc_na_u32(chunk_ptr + (3u + 2u * half_idx) * 512u + 4u * r0 + lane),
      };
      const uint32_t qs1[2] = {
          ld_nc_na_u32(chunk_ptr + (2u + 2u * half_idx) * 512u + 4u * (r0 + 8u) + lane),
          ld_nc_na_u32(chunk_ptr + (3u + 2u * half_idx) * 512u + 4u * (r0 + 8u) + lane),
      };
      PRAGMA_UNROLL
      for (uint32_t sub = 0u; sub < 4u; sub++) {
        const uint32_t grp = 4u * half_idx + sub;
        const uint32_t bit_sh = 2u * sub;
        PRAGMA_UNROLL
        for (uint32_t hu = 0u; hu < 2u; hu++) {
          const uint32_t ks = 2u * grp + hu;
          const __half2 cs0 = __float2half2_rn(float(kq_detail::q3k_scale(sw0, ks)));
          const __half2 cs1 = __float2half2_rn(float(kq_detail::q3k_scale(sw1, ks)));
          const uint32_t x0 = qs0[hu], x1 = qs1[hu], m0 = hm0[hu], m1 = hm1[hu];
          const uint32_t u0l = (((x0 >> bit_sh) & 0x00030003u) | (((m0 >> grp) & 0x00010001u) << 2)) | 0x64006400u;
          const uint32_t u1l = (((x1 >> bit_sh) & 0x00030003u) | (((m1 >> grp) & 0x00010001u) << 2)) | 0x64006400u;
          const uint32_t u0h = (((x0 >> (8u + bit_sh)) & 0x00030003u) | (((m0 >> (8u + grp)) & 0x00010001u) << 2)) | 0x64006400u;
          const uint32_t u1h = (((x1 >> (8u + bit_sh)) & 0x00030003u) | (((m1 >> (8u + grp)) & 0x00010001u) << 2)) | 0x64006400u;
          const uint32_t a[4] = {
              q4k_f16::as_u32(__hmul2(__hsub2(q4k_f16::as_h2(u0l), k1028), cs0)),
              q4k_f16::as_u32(__hmul2(__hsub2(q4k_f16::as_h2(u1l), k1028), cs1)),
              q4k_f16::as_u32(__hmul2(__hsub2(q4k_f16::as_h2(u0h), k1028), cs0)),
              q4k_f16::as_u32(__hmul2(__hsub2(q4k_f16::as_h2(u1h), k1028), cs1)),
          };
          mma(a, ks, p_chunk);
        }
      }
    }
    fold_scale_m0(__half2float(hdr.hd0), __half2float(hdr.hd1), q, live, s_pow2, p_chunk, y_acc);
  }

  static constexpr bool kHasPrefillBf16 = true;
  struct PrefillHdr {
    uint32_t sw0[3], sw1[3], hm0[2], hm1[2];
    float d0, d1;
  };
  struct PrefillQtr {
    uint32_t qs0[2], qs1[2];
    uint32_t sc4_0, sc4_1;
  };
  CUDA_INLINE static PrefillHdr hoist_prefill_hdr(
      const uint32_t *chunk_ptr, const half *d_ptr, uint32_t r0, uint32_t lane) {
    const HdrM0 h = hoist_hdr_m0(chunk_ptr, d_ptr, r0, lane);
    return {{h.sw0[0], h.sw0[1], h.sw0[2]}, {h.sw1[0], h.sw1[1], h.sw1[2]},
            {h.hm0[0], h.hm0[1]}, {h.hm1[0], h.hm1[1]},
            __half2float(h.hd0), __half2float(h.hd1)};
  }
  CUDA_INLINE static PrefillQtr load_prefill_qtr(
      const uint32_t *chunk_ptr, const half *, uint32_t r0, uint32_t lane,
      const PrefillHdr &hdr, uint32_t qk) {
    const uint32_t half_idx = qk >> 1;
    return {{ld_nc_na_u32(chunk_ptr + (2u + 2u * half_idx) * 512u + 4u * r0 + lane),
             ld_nc_na_u32(chunk_ptr + (3u + 2u * half_idx) * 512u + 4u * r0 + lane)},
            {ld_nc_na_u32(chunk_ptr + (2u + 2u * half_idx) * 512u + 4u * (r0 + 8u) + lane),
             ld_nc_na_u32(chunk_ptr + (3u + 2u * half_idx) * 512u + 4u * (r0 + 8u) + lane)},
            kq_detail::q3k_scales_qtr(hdr.sw0, qk),
            kq_detail::q3k_scales_qtr(hdr.sw1, qk)};
  }
  template <uint32_t kCopies>
  CUDA_INLINE static void decode_k16_bf16(
      const PrefillQtr &qtr, const uint8_t *, uint32_t, uint32_t,
      const PrefillHdr &hdr, uint32_t qk, uint32_t ks_in, uint32_t (&a)[4]) {
    const uint32_t grp = 2u * qk + (ks_in >> 1);
    const uint32_t bit_sh = 2u * (grp & 3u);
    const uint32_t hu = ks_in & 1u;
    constexpr uint32_t kF32Magic = 0x4B000000u;  // 2^23 = 8388608.0f (exact integer mantissa)
    constexpr float kF32Bias32 = 8388640.0f;     // 2^23 + 32.0f
    constexpr float kF32Bias4 = 8388612.0f;      // 2^23 + 4.0f
    const float sc0 = __uint_as_float(__byte_perm(qtr.sc4_0, kF32Magic, 0x7650u + ks_in)) - kF32Bias32;
    const float sc1 = __uint_as_float(__byte_perm(qtr.sc4_1, kF32Magic, 0x7650u + ks_in)) - kF32Bias32;
    const float ds0 = hdr.d0 * sc0;
    const float ds1 = hdr.d1 * sc1;
    const uint32_t x0 = ((qtr.qs0[hu] >> bit_sh) & 0x03030303u) | (((hdr.hm0[hu] >> grp) & 0x01010101u) << 2);
    const uint32_t x1 = ((qtr.qs1[hu] >> bit_sh) & 0x03030303u) | (((hdr.hm1[hu] >> grp) & 0x01010101u) << 2);
    a[0] = f32x2_to_bf16x2_u32(
        ds0 * (__uint_as_float(__byte_perm(x0, kF32Magic, 0x7650u)) - kF32Bias4),
        ds0 * (__uint_as_float(__byte_perm(x0, kF32Magic, 0x7651u)) - kF32Bias4));
    a[2] = f32x2_to_bf16x2_u32(
        ds0 * (__uint_as_float(__byte_perm(x0, kF32Magic, 0x7652u)) - kF32Bias4),
        ds0 * (__uint_as_float(__byte_perm(x0, kF32Magic, 0x7653u)) - kF32Bias4));
    a[1] = f32x2_to_bf16x2_u32(
        ds1 * (__uint_as_float(__byte_perm(x1, kF32Magic, 0x7650u)) - kF32Bias4),
        ds1 * (__uint_as_float(__byte_perm(x1, kF32Magic, 0x7651u)) - kF32Bias4));
    a[3] = f32x2_to_bf16x2_u32(
        ds1 * (__uint_as_float(__byte_perm(x1, kF32Magic, 0x7652u)) - kF32Bias4),
        ds1 * (__uint_as_float(__byte_perm(x1, kF32Magic, 0x7653u)) - kF32Bias4));
  }

  struct HdrM2 {
    uint32_t sw[3];
    uint4 hm0, hm1;
    half hd;
  };

  CUDA_INLINE static HdrM2 hoist_hdr_m2(
      const uint32_t *chunk_ptr, const half *d_ptr, uint32_t rl, uint32_t) {
    return {
        {ld_nc_na_u32(chunk_ptr + 24u * 128u + rl),
         ld_nc_na_u32(chunk_ptr + 25u * 128u + rl),
         ld_nc_na_u32(chunk_ptr + 26u * 128u + rl)},
        ld_nc_na_v4(reinterpret_cast<const uint4 *>(chunk_ptr + 0u * 512u) + rl),
        ld_nc_na_v4(reinterpret_cast<const uint4 *>(chunk_ptr + 1u * 512u) + rl),
        d_ptr[rl],
    };
  }

  template <uint32_t kCopies, uint32_t kT, class MmaM2>
  CUDA_INLINE static void accumulate_m2(
      const uint32_t *chunk_ptr, const half *, const uint8_t *, uint32_t,
      uint32_t rl, uint32_t, uint32_t live,
      const HdrM2 &hdr,
      const float (*)[1u], const float *s_pow2,
      MmaM2 &&mma, float (&y_acc)[4]) {
    const __half2 k1028 = __float2half2_rn(1028.0f);
    const uint32_t sw[3] = {hdr.sw[0], hdr.sw[1], hdr.sw[2]};
    const uint32_t hmw[8] = {hdr.hm0.x, hdr.hm0.y, hdr.hm0.z, hdr.hm0.w,
                             hdr.hm1.x, hdr.hm1.y, hdr.hm1.z, hdr.hm1.w};
    const half hd_hoist = hdr.hd;
    float p_chunk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    PRAGMA_UNROLL
    for (uint32_t half_idx = 0u; half_idx < 2u; half_idx++) {
      const uint4 q0 = ld_nc_na_v4(reinterpret_cast<const uint4 *>(chunk_ptr + (2u + 2u * half_idx) * 512u) + rl);
      const uint4 q1 = ld_nc_na_v4(reinterpret_cast<const uint4 *>(chunk_ptr + (3u + 2u * half_idx) * 512u) + rl);
      const uint32_t qw[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
      PRAGMA_UNROLL
      for (uint32_t sub = 0u; sub < 4u; sub++) {
        const uint32_t grp = 4u * half_idx + sub;
        const uint32_t bit_sh = 2u * sub;
        PRAGMA_UNROLL
        for (uint32_t hu = 0u; hu < 2u; hu++) {
          const __half2 cs = __float2half2_rn(float(kq_detail::q3k_scale(sw, 2u * grp + hu)));
          PRAGMA_UNROLL
          for (uint32_t wi = 0u; wi < 4u; wi++) {
            const uint32_t xv = qw[4u * hu + wi], mv = hmw[4u * hu + wi];
            const uint32_t ul = (((xv >> bit_sh) & 0x00030003u) | (((mv >> grp) & 0x00010001u) << 2)) | 0x64006400u;
            const uint32_t uh = (((xv >> (8u + bit_sh)) & 0x00030003u) | (((mv >> (8u + grp)) & 0x00010001u) << 2)) | 0x64006400u;
            mma(q4k_f16::as_u32(__hmul2(__hsub2(q4k_f16::as_h2(ul), k1028), cs)),
                q4k_f16::as_u32(__hmul2(__hsub2(q4k_f16::as_h2(uh), k1028), cs)),
                8u * grp + 4u * hu + wi, p_chunk);
          }
        }
      }
    }
    fold_scale_m2(__half2float(hd_hoist), live, s_pow2, p_chunk, y_acc);
  }
};

// =================================================================================================
// TraitQ4K (144 B / 256w = 4.5000 bpw)
// =================================================================================================

struct TraitQ4K : FormatTraitBase {
  static constexpr uint32_t kWords = 36u, kUnits = 9u, kTail = 0u;
  static constexpr bool kHasDscale = false;
  static constexpr KOrder kActKOrder = KOrder::kQuad0213;
  static constexpr uint32_t kMinGroups = 8u;

  using HdrM0 = kq_detail::DualHdrM0;

  CUDA_INLINE static HdrM0 hoist_hdr_m0(
      const uint32_t *chunk_ptr, const half *, uint32_t r0, uint32_t lane) {
    return {ld_nc_na_u32(chunk_ptr + 4u * r0 + lane),
            ld_nc_na_u32(chunk_ptr + 4u * (r0 + 8u) + lane)};
  }

  template <uint32_t kCopies, uint32_t kT, class MmaM0>
  CUDA_INLINE static void accumulate_m0(
      const uint32_t *chunk_ptr, const half *, const uint8_t *, uint32_t,
      uint32_t r0, uint32_t lane, uint32_t live,
      const HdrM0 &hdr,
      const float (*s_sum)[8u], const float *s_pow2,
      MmaM0 &&mma, float (&y_acc)[kT / 8u][4]) {
    constexpr uint32_t kMT = kT / 8u;
    const uint32_t g = lane >> 2, q = lane & 3u, qbase = 4u * g;
    const __half2 k1024 = __float2half2_rn(1024.0f);
    const __half2 kNeg1024 = __float2half2_rn(-1024.0f);
    const __half2 kInv16 = __float2half2_rn(0.0625f);
    const uint32_t dd0 = __shfl_sync(0xffffffffu, hdr.hdr0, qbase);
    const uint32_t dd1 = __shfl_sync(0xffffffffu, hdr.hdr1, qbase);
    const uint32_t sw0[3] = {
        __shfl_sync(0xffffffffu, hdr.hdr0, qbase + 1u),
        __shfl_sync(0xffffffffu, hdr.hdr0, qbase + 2u),
        __shfl_sync(0xffffffffu, hdr.hdr0, qbase + 3u),
    };
    const uint32_t sw1[3] = {
        __shfl_sync(0xffffffffu, hdr.hdr1, qbase + 1u),
        __shfl_sync(0xffffffffu, hdr.hdr1, qbase + 2u),
        __shfl_sync(0xffffffffu, hdr.hdr1, qbase + 3u),
    };
    const uint32_t s0_lo = q4k_f16::scales_lo(sw0), s0_hi = q4k_f16::scales_hi(sw0);
    const uint32_t s1_lo = q4k_f16::scales_lo(sw1), s1_hi = q4k_f16::scales_hi(sw1);
    const uint32_t mlo = q4k_f16::kNibbleMasks[0], mhi = q4k_f16::kNibbleMasks[1];
    float p_chunk[kMT][4] = {};
    #pragma unroll 2
    for (uint32_t j = 0u; j < 4u; j++) {
      const uint32_t s0 = (j < 2u) ? s0_lo : s0_hi;
      const uint32_t s1 = (j < 2u) ? s1_lo : s1_hi;
      const uint32_t b_lo = (2u * j) & 3u, b_hi = (2u * j + 1u) & 3u;
      const __half2 ca0 = __hsub2(q4k_f16::as_h2(q4k_f16::magic_pair(s0, b_lo, b_lo)), k1024);
      const __half2 cb0 = __hmul2(__hsub2(q4k_f16::as_h2(q4k_f16::magic_pair(s0, b_hi, b_hi)), k1024), kInv16);
      const __half2 nca0 = __hmul2(ca0, kNeg1024), ncb0 = __hmul2(cb0, kNeg1024);
      const __half2 ca1 = __hsub2(q4k_f16::as_h2(q4k_f16::magic_pair(s1, b_lo, b_lo)), k1024);
      const __half2 cb1 = __hmul2(__hsub2(q4k_f16::as_h2(q4k_f16::magic_pair(s1, b_hi, b_hi)), k1024), kInv16);
      const __half2 nca1 = __hmul2(ca1, kNeg1024), ncb1 = __hmul2(cb1, kNeg1024);
      PRAGMA_UNROLL
      for (uint32_t hu = 0u; hu < 2u; hu++) {
        const uint32_t *up = chunk_ptr + (1u + 2u * j + hu) * 512u;
        const uint32_t x0 = ld_nc_na_u32(up + 4u * r0 + lane);
        const uint32_t x1 = ld_nc_na_u32(up + 4u * (r0 + 8u) + lane);
        const uint32_t t0 = x0 >> 8, t1 = x1 >> 8;
        {
          const uint32_t a[4] = {
              q4k_f16::as_u32(__hfma2(q4k_f16::as_h2((x0 & mlo) | 0x64006400u), ca0, nca0)),
              q4k_f16::as_u32(__hfma2(q4k_f16::as_h2((x1 & mlo) | 0x64006400u), ca1, nca1)),
              q4k_f16::as_u32(__hfma2(q4k_f16::as_h2((t0 & mlo) | 0x64006400u), ca0, nca0)),
              q4k_f16::as_u32(__hfma2(q4k_f16::as_h2((t1 & mlo) | 0x64006400u), ca1, nca1)),
          };
          mma(a, 4u * j + hu, p_chunk);
        }
        {
          const uint32_t a[4] = {
              q4k_f16::as_u32(__hfma2(q4k_f16::as_h2((x0 & mhi) | 0x64006400u), cb0, ncb0)),
              q4k_f16::as_u32(__hfma2(q4k_f16::as_h2((x1 & mhi) | 0x64006400u), cb1, ncb1)),
              q4k_f16::as_u32(__hfma2(q4k_f16::as_h2((t0 & mhi) | 0x64006400u), cb0, ncb0)),
              q4k_f16::as_u32(__hfma2(q4k_f16::as_h2((t1 & mhi) | 0x64006400u), cb1, ncb1)),
          };
          mma(a, 4u * j + 2u + hu, p_chunk);
        }
      }
    }
    fold_affine_m0<kMT>(
        dd0, dd1, q, live, s_pow2, p_chunk, y_acc,
        [&](uint32_t t) { return kq_detail::q45_min_dot(sw0, s_sum[t]); },
        [&](uint32_t t) { return kq_detail::q45_min_dot(sw1, s_sum[t]); });
  }

  static constexpr bool kHasPrefillBf16 = true;
  struct PrefillHdr {
    float d0, ndm0, d1, ndm1;
    uint32_t s0_lo, s0_hi, s1_lo, s1_hi;
    uint32_t m0_lo, m0_hi, m1_lo, m1_hi;
  };
  struct PrefillQtr {
    uint32_t x0[2], x1[2];
  };
  CUDA_INLINE static PrefillHdr hoist_prefill_hdr(
      const uint32_t *chunk_ptr, const half *d_ptr, uint32_t r0, uint32_t lane) {
    const HdrM0 h = hoist_hdr_m0(chunk_ptr, d_ptr, r0, lane);
    const uint32_t qbase = lane & ~3u;
    const uint32_t dd0 = __shfl_sync(0xffffffffu, h.hdr0, qbase);
    const uint32_t dd1 = __shfl_sync(0xffffffffu, h.hdr1, qbase);
    const uint32_t sw0[3] = {
        __shfl_sync(0xffffffffu, h.hdr0, qbase + 1u),
        __shfl_sync(0xffffffffu, h.hdr0, qbase + 2u),
        __shfl_sync(0xffffffffu, h.hdr0, qbase + 3u),
    };
    const uint32_t sw1[3] = {
        __shfl_sync(0xffffffffu, h.hdr1, qbase + 1u),
        __shfl_sync(0xffffffffu, h.hdr1, qbase + 2u),
        __shfl_sync(0xffffffffu, h.hdr1, qbase + 3u),
    };
    return {
        __half2float(__ushort_as_half(static_cast<unsigned short>(dd0 & 0xFFFFu))),
        -__half2float(__ushort_as_half(static_cast<unsigned short>(dd0 >> 16))),
        __half2float(__ushort_as_half(static_cast<unsigned short>(dd1 & 0xFFFFu))),
        -__half2float(__ushort_as_half(static_cast<unsigned short>(dd1 >> 16))),
        q4k_f16::scales_lo(sw0), q4k_f16::scales_hi(sw0),
        q4k_f16::scales_lo(sw1), q4k_f16::scales_hi(sw1),
        q4k_f16::mins_lo(sw0), q4k_f16::mins_hi(sw0),
        q4k_f16::mins_lo(sw1), q4k_f16::mins_hi(sw1),
    };
  }
  CUDA_INLINE static PrefillQtr load_prefill_qtr(
      const uint32_t *chunk_ptr, const half *, uint32_t r0, uint32_t lane,
      const PrefillHdr &, uint32_t qk) {
    return {{ld_nc_na_u32(chunk_ptr + (1u + 2u * qk) * 512u + 4u * r0 + lane),
             ld_nc_na_u32(chunk_ptr + (2u + 2u * qk) * 512u + 4u * r0 + lane)},
            {ld_nc_na_u32(chunk_ptr + (1u + 2u * qk) * 512u + 4u * (r0 + 8u) + lane),
             ld_nc_na_u32(chunk_ptr + (2u + 2u * qk) * 512u + 4u * (r0 + 8u) + lane)}};
  }
  template <uint32_t kCopies>
  CUDA_INLINE static void decode_k16_bf16(
      const PrefillQtr &qtr, const uint8_t *, uint32_t, uint32_t,
      const PrefillHdr &hdr, uint32_t qk, uint32_t ks_in, uint32_t (&a)[4]) {
    const uint32_t is_hi = ks_in >> 1;
    const uint32_t hu = ks_in & 1u;
    const uint32_t grp = 2u * qk + is_hi;
    const uint32_t sh = 8u * (grp & 3u);
    const float ds0 = hdr.d0 * static_cast<float>((((grp < 4u) ? hdr.s0_lo : hdr.s0_hi) >> sh) & 0xFFu);
    const float mn0 = hdr.ndm0 * static_cast<float>((((grp < 4u) ? hdr.m0_lo : hdr.m0_hi) >> sh) & 0xFFu);
    const float ds1 = hdr.d1 * static_cast<float>((((grp < 4u) ? hdr.s1_lo : hdr.s1_hi) >> sh) & 0xFFu);
    const float mn1 = hdr.ndm1 * static_cast<float>((((grp < 4u) ? hdr.m1_lo : hdr.m1_hi) >> sh) & 0xFFu);
    const uint32_t x0 = is_hi ? ((qtr.x0[hu] >> 4) & 0x0F0F0F0Fu) : (qtr.x0[hu] & 0x0F0F0F0Fu);
    const uint32_t x1 = is_hi ? ((qtr.x1[hu] >> 4) & 0x0F0F0F0Fu) : (qtr.x1[hu] & 0x0F0F0F0Fu);
    a[0] = f32x2_to_bf16x2_u32(fmaf(ds0, static_cast<float>(x0 & 0xFFu), mn0),
                               fmaf(ds0, static_cast<float>((x0 >> 8) & 0xFFu), mn0));
    a[2] = f32x2_to_bf16x2_u32(fmaf(ds0, static_cast<float>((x0 >> 16) & 0xFFu), mn0),
                               fmaf(ds0, static_cast<float>((x0 >> 24) & 0xFFu), mn0));
    a[1] = f32x2_to_bf16x2_u32(fmaf(ds1, static_cast<float>(x1 & 0xFFu), mn1),
                               fmaf(ds1, static_cast<float>((x1 >> 8) & 0xFFu), mn1));
    a[3] = f32x2_to_bf16x2_u32(fmaf(ds1, static_cast<float>((x1 >> 16) & 0xFFu), mn1),
                               fmaf(ds1, static_cast<float>((x1 >> 24) & 0xFFu), mn1));
  }

  struct HdrM2 {
    uint4 hd;
  };

  CUDA_INLINE static HdrM2 hoist_hdr_m2(
      const uint32_t *chunk_ptr, const half *, uint32_t rl, uint32_t) {
    return {ld_nc_na_v4(reinterpret_cast<const uint4 *>(chunk_ptr) + rl)};
  }

  template <uint32_t kCopies, uint32_t kT, class MmaM2>
  CUDA_INLINE static void accumulate_m2(
      const uint32_t *chunk_ptr, const half *, const uint8_t *, uint32_t,
      uint32_t rl, uint32_t, uint32_t live,
      const HdrM2 &hdr,
      const float (*s_sum)[8u], const float *s_pow2,
      MmaM2 &&mma, float (&y_acc)[4]) {
    const __half2 k1024 = __float2half2_rn(1024.0f);
    const uint4 hd = hdr.hd;
    const uint32_t sw[3] = {hd.y, hd.z, hd.w};
    const uint32_t s_lo = q4k_f16::scales_lo(sw), s_hi = q4k_f16::scales_hi(sw);
    float p_chunk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    PRAGMA_UNROLL
    for (uint32_t j = 0u; j < 4u; j++) {
      const uint32_t sp = (j < 2u) ? s_lo : s_hi;
      const __half2 ca = __hsub2(q4k_f16::as_h2(q4k_f16::magic_pair(sp, (2u * j) & 3u, (2u * j) & 3u)), k1024);
      const __half2 cb = __hsub2(q4k_f16::as_h2(q4k_f16::magic_pair(sp, (2u * j + 1u) & 3u, (2u * j + 1u) & 3u)), k1024);
      PRAGMA_UNROLL
      for (uint32_t hu = 0u; hu < 2u; hu++) {
        const uint4 cv = ld_nc_na_v4(reinterpret_cast<const uint4 *>(chunk_ptr + (1u + 2u * j + hu) * 512u) + rl);
        const uint32_t cw[4] = {cv.x, cv.y, cv.z, cv.w};
        PRAGMA_UNROLL
        for (uint32_t wi = 0u; wi < 4u; wi++) {
          const uint32_t xv = cw[wi];
          const uint32_t q0l = (xv & 0x000F000Fu), q0h = ((xv >> 8) & 0x000F000Fu);
          const uint32_t q1l = ((xv >> 4) & 0x000F000Fu), q1h = ((xv >> 12) & 0x000F000Fu);
          mma(q4k_f16::as_u32(__hmul2(__hsub2(q4k_f16::as_h2(q0l | 0x64006400u), k1024), ca)),
              q4k_f16::as_u32(__hmul2(__hsub2(q4k_f16::as_h2(q0h | 0x64006400u), k1024), ca)),
              16u * j + 4u * hu + wi, p_chunk);
          mma(q4k_f16::as_u32(__hmul2(__hsub2(q4k_f16::as_h2(q1l | 0x64006400u), k1024), cb)),
              q4k_f16::as_u32(__hmul2(__hsub2(q4k_f16::as_h2(q1h | 0x64006400u), k1024), cb)),
              16u * j + 8u + 4u * hu + wi, p_chunk);
        }
      }
    }
    fold_affine_m2(
        hd.x, live, s_pow2, p_chunk, y_acc,
        [&](uint32_t t) { return kq_detail::q45_min_dot(sw, s_sum[t]); });
  }
};

// =================================================================================================
// TraitQ5K (176 B / 256w = 5.5000 bpw)
// =================================================================================================

struct TraitQ5K : FormatTraitBase {
  static constexpr uint32_t kWords = 44u, kUnits = 11u, kTail = 0u;
  static constexpr bool kHasDscale = false;
  static constexpr KOrder kActKOrder = KOrder::kQuad0213;
  static constexpr uint32_t kMinGroups = 8u;

  using HdrM0 = kq_detail::DualHdrM0;

  CUDA_INLINE static HdrM0 hoist_hdr_m0(
      const uint32_t *chunk_ptr, const half *, uint32_t r0, uint32_t lane) {
    return {ld_nc_na_u32(chunk_ptr + 4u * r0 + lane),
            ld_nc_na_u32(chunk_ptr + 4u * (r0 + 8u) + lane)};
  }

  template <uint32_t kCopies, uint32_t kT, class MmaM0>
  CUDA_INLINE static void accumulate_m0(
      const uint32_t *chunk_ptr, const half *, const uint8_t *, uint32_t,
      uint32_t r0, uint32_t lane, uint32_t live,
      const HdrM0 &hdr,
      const float (*s_sum)[8u], const float *s_pow2,
      MmaM0 &&mma, float (&y_acc)[kT / 8u][4]) {
    constexpr uint32_t kMT = kT / 8u;
    const uint32_t g = lane >> 2, q = lane & 3u, qbase = 4u * g;
    const __half2 k1024 = __float2half2_rn(1024.0f);
    const uint32_t dd0 = __shfl_sync(0xffffffffu, hdr.hdr0, qbase);
    const uint32_t dd1 = __shfl_sync(0xffffffffu, hdr.hdr1, qbase);
    const uint32_t sw0[3] = {
        __shfl_sync(0xffffffffu, hdr.hdr0, qbase + 1u),
        __shfl_sync(0xffffffffu, hdr.hdr0, qbase + 2u),
        __shfl_sync(0xffffffffu, hdr.hdr0, qbase + 3u),
    };
    const uint32_t sw1[3] = {
        __shfl_sync(0xffffffffu, hdr.hdr1, qbase + 1u),
        __shfl_sync(0xffffffffu, hdr.hdr1, qbase + 2u),
        __shfl_sync(0xffffffffu, hdr.hdr1, qbase + 3u),
    };
    const uint32_t s0_lo = q4k_f16::scales_lo(sw0), s0_hi = q4k_f16::scales_hi(sw0);
    const uint32_t s1_lo = q4k_f16::scales_lo(sw1), s1_hi = q4k_f16::scales_hi(sw1);
    const uint32_t qh0[2] = {
        ld_nc_na_u32(chunk_ptr + 1u * 512u + 4u * r0 + lane),
        ld_nc_na_u32(chunk_ptr + 2u * 512u + 4u * r0 + lane),
    };
    const uint32_t qh1[2] = {
        ld_nc_na_u32(chunk_ptr + 1u * 512u + 4u * (r0 + 8u) + lane),
        ld_nc_na_u32(chunk_ptr + 2u * 512u + 4u * (r0 + 8u) + lane),
    };
    float p_chunk[kMT][4] = {};
    #pragma unroll 2
    for (uint32_t j = 0u; j < 4u; j++) {
      const uint32_t s0 = (j < 2u) ? s0_lo : s0_hi;
      const uint32_t s1 = (j < 2u) ? s1_lo : s1_hi;
      const uint32_t b_lo = (2u * j) & 3u, b_hi = (2u * j + 1u) & 3u;
      const __half2 ca0 = __hsub2(q4k_f16::as_h2(q4k_f16::magic_pair(s0, b_lo, b_lo)), k1024);
      const __half2 cb0 = __hsub2(q4k_f16::as_h2(q4k_f16::magic_pair(s0, b_hi, b_hi)), k1024);
      const __half2 ca1 = __hsub2(q4k_f16::as_h2(q4k_f16::magic_pair(s1, b_lo, b_lo)), k1024);
      const __half2 cb1 = __hsub2(q4k_f16::as_h2(q4k_f16::magic_pair(s1, b_hi, b_hi)), k1024);
      const uint32_t bp0 = 2u * j, bp1 = 2u * j + 1u;
      PRAGMA_UNROLL
      for (uint32_t hu = 0u; hu < 2u; hu++) {
        const uint32_t *up = chunk_ptr + (3u + 2u * j + hu) * 512u;
        const uint32_t x0 = ld_nc_na_u32(up + 4u * r0 + lane);
        const uint32_t x1 = ld_nc_na_u32(up + 4u * (r0 + 8u) + lane);
        const uint32_t h0 = qh0[hu], h1 = qh1[hu];
        {
          const uint32_t q0l = ((x0 & 0x000F000Fu) | (((h0 >> bp0) & 0x00010001u) << 4)) | 0x64006400u;
          const uint32_t q1l = ((x1 & 0x000F000Fu) | (((h1 >> bp0) & 0x00010001u) << 4)) | 0x64006400u;
          const uint32_t q0h = (((x0 >> 8) & 0x000F000Fu) | (((h0 >> (8u + bp0)) & 0x00010001u) << 4)) | 0x64006400u;
          const uint32_t q1h = (((x1 >> 8) & 0x000F000Fu) | (((h1 >> (8u + bp0)) & 0x00010001u) << 4)) | 0x64006400u;
          const uint32_t a[4] = {
              q4k_f16::as_u32(__hmul2(__hsub2(q4k_f16::as_h2(q0l), k1024), ca0)),
              q4k_f16::as_u32(__hmul2(__hsub2(q4k_f16::as_h2(q1l), k1024), ca1)),
              q4k_f16::as_u32(__hmul2(__hsub2(q4k_f16::as_h2(q0h), k1024), ca0)),
              q4k_f16::as_u32(__hmul2(__hsub2(q4k_f16::as_h2(q1h), k1024), ca1)),
          };
          mma(a, 4u * j + hu, p_chunk);
        }
        {
          const uint32_t q0l = (((x0 >> 4) & 0x000F000Fu) | (((h0 >> bp1) & 0x00010001u) << 4)) | 0x64006400u;
          const uint32_t q1l = (((x1 >> 4) & 0x000F000Fu) | (((h1 >> bp1) & 0x00010001u) << 4)) | 0x64006400u;
          const uint32_t q0h = (((x0 >> 12) & 0x000F000Fu) | (((h0 >> (8u + bp1)) & 0x00010001u) << 4)) | 0x64006400u;
          const uint32_t q1h = (((x1 >> 12) & 0x000F000Fu) | (((h1 >> (8u + bp1)) & 0x00010001u) << 4)) | 0x64006400u;
          const uint32_t a[4] = {
              q4k_f16::as_u32(__hmul2(__hsub2(q4k_f16::as_h2(q0l), k1024), cb0)),
              q4k_f16::as_u32(__hmul2(__hsub2(q4k_f16::as_h2(q1l), k1024), cb1)),
              q4k_f16::as_u32(__hmul2(__hsub2(q4k_f16::as_h2(q0h), k1024), cb0)),
              q4k_f16::as_u32(__hmul2(__hsub2(q4k_f16::as_h2(q1h), k1024), cb1)),
          };
          mma(a, 4u * j + 2u + hu, p_chunk);
        }
      }
    }
    fold_affine_m0<kMT>(
        dd0, dd1, q, live, s_pow2, p_chunk, y_acc,
        [&](uint32_t t) { return kq_detail::q45_min_dot(sw0, s_sum[t]); },
        [&](uint32_t t) { return kq_detail::q45_min_dot(sw1, s_sum[t]); });
  }

  static constexpr bool kHasPrefillBf16 = true;
  struct PrefillHdr {
    uint32_t hdr0, hdr1;  // lane-sharded (dd, sw[0..2]) -> 6 regs total instead of 14 (0 spills at K=256..2048)!
    uint32_t qh0[2], qh1[2];
  };
  struct PrefillQtr {
    uint32_t x0[2], x1[2];
  };
  CUDA_INLINE static PrefillHdr hoist_prefill_hdr(
      const uint32_t *chunk_ptr, const half *d_ptr, uint32_t r0, uint32_t lane) {
    const HdrM0 h = hoist_hdr_m0(chunk_ptr, d_ptr, r0, lane);
    return {
        h.hdr0, h.hdr1,
        {ld_nc_na_u32(chunk_ptr + 1u * 512u + 4u * r0 + lane),
         ld_nc_na_u32(chunk_ptr + 2u * 512u + 4u * r0 + lane)},
        {ld_nc_na_u32(chunk_ptr + 1u * 512u + 4u * (r0 + 8u) + lane),
         ld_nc_na_u32(chunk_ptr + 2u * 512u + 4u * (r0 + 8u) + lane)},
    };
  }
  CUDA_INLINE static PrefillQtr load_prefill_qtr(
      const uint32_t *chunk_ptr, const half *, uint32_t r0, uint32_t lane,
      const PrefillHdr &, uint32_t qk) {
    return {{ld_nc_na_u32(chunk_ptr + (3u + 2u * qk) * 512u + 4u * r0 + lane),
             ld_nc_na_u32(chunk_ptr + (4u + 2u * qk) * 512u + 4u * r0 + lane)},
            {ld_nc_na_u32(chunk_ptr + (3u + 2u * qk) * 512u + 4u * (r0 + 8u) + lane),
             ld_nc_na_u32(chunk_ptr + (4u + 2u * qk) * 512u + 4u * (r0 + 8u) + lane)}};
  }
  template <uint32_t kCopies>
  CUDA_INLINE static void decode_k16_bf16(
      const PrefillQtr &qtr, const uint8_t *, uint32_t, uint32_t lane,
      const PrefillHdr &hdr, uint32_t qk, uint32_t ks_in, uint32_t (&a)[4]) {
    const uint32_t qbase = lane & ~3u;
    const uint32_t is_hi = ks_in >> 1;
    const uint32_t hu = ks_in & 1u;
    const uint32_t grp = 2u * qk + is_hi;
    const uint32_t sh = 8u * (grp & 3u);
    const uint32_t dd0 = __shfl_sync(0xffffffffu, hdr.hdr0, qbase);
    const uint32_t dd1 = __shfl_sync(0xffffffffu, hdr.hdr1, qbase);
    const uint32_t sw0[3] = {
        __shfl_sync(0xffffffffu, hdr.hdr0, qbase + 1u),
        __shfl_sync(0xffffffffu, hdr.hdr0, qbase + 2u),
        __shfl_sync(0xffffffffu, hdr.hdr0, qbase + 3u),
    };
    const uint32_t sw1[3] = {
        __shfl_sync(0xffffffffu, hdr.hdr1, qbase + 1u),
        __shfl_sync(0xffffffffu, hdr.hdr1, qbase + 2u),
        __shfl_sync(0xffffffffu, hdr.hdr1, qbase + 3u),
    };
    const float d0 = __half2float(__ushort_as_half(static_cast<unsigned short>(dd0 & 0xFFFFu)));
    const float ndm0 = -__half2float(__ushort_as_half(static_cast<unsigned short>(dd0 >> 16)));
    const float d1 = __half2float(__ushort_as_half(static_cast<unsigned short>(dd1 & 0xFFFFu)));
    const float ndm1 = -__half2float(__ushort_as_half(static_cast<unsigned short>(dd1 >> 16)));
    const uint32_t sc0 = (grp < 4u) ? q4k_f16::scales_lo(sw0) : q4k_f16::scales_hi(sw0);
    const uint32_t mn_w0 = (grp < 4u) ? q4k_f16::mins_lo(sw0) : q4k_f16::mins_hi(sw0);
    const uint32_t sc1 = (grp < 4u) ? q4k_f16::scales_lo(sw1) : q4k_f16::scales_hi(sw1);
    const uint32_t mn_w1 = (grp < 4u) ? q4k_f16::mins_lo(sw1) : q4k_f16::mins_hi(sw1);
    const float ds0 = d0 * static_cast<float>((sc0 >> sh) & 0xFFu);
    const float mn0 = ndm0 * static_cast<float>((mn_w0 >> sh) & 0xFFu);
    const float ds1 = d1 * static_cast<float>((sc1 >> sh) & 0xFFu);
    const float mn1 = ndm1 * static_cast<float>((mn_w1 >> sh) & 0xFFu);
    const uint32_t nib_sh = 4u * is_hi;
    const uint32_t x0 = ((qtr.x0[hu] >> nib_sh) & 0x0F0F0F0Fu) | (((hdr.qh0[hu] >> grp) & 0x01010101u) << 4);
    const uint32_t x1 = ((qtr.x1[hu] >> nib_sh) & 0x0F0F0F0Fu) | (((hdr.qh1[hu] >> grp) & 0x01010101u) << 4);
    a[0] = f32x2_to_bf16x2_u32(fmaf(ds0, static_cast<float>(x0 & 0xFFu), mn0),
                               fmaf(ds0, static_cast<float>((x0 >> 8) & 0xFFu), mn0));
    a[2] = f32x2_to_bf16x2_u32(fmaf(ds0, static_cast<float>((x0 >> 16) & 0xFFu), mn0),
                               fmaf(ds0, static_cast<float>((x0 >> 24) & 0xFFu), mn0));
    a[1] = f32x2_to_bf16x2_u32(fmaf(ds1, static_cast<float>(x1 & 0xFFu), mn1),
                               fmaf(ds1, static_cast<float>((x1 >> 8) & 0xFFu), mn1));
    a[3] = f32x2_to_bf16x2_u32(fmaf(ds1, static_cast<float>((x1 >> 16) & 0xFFu), mn1),
                               fmaf(ds1, static_cast<float>((x1 >> 24) & 0xFFu), mn1));
  }

  struct HdrM2 {
    uint4 hd, qh0, qh1;
  };

  CUDA_INLINE static HdrM2 hoist_hdr_m2(
      const uint32_t *chunk_ptr, const half *, uint32_t rl, uint32_t) {
    return {
        ld_nc_na_v4(reinterpret_cast<const uint4 *>(chunk_ptr) + rl),
        ld_nc_na_v4(reinterpret_cast<const uint4 *>(chunk_ptr + 1u * 512u) + rl),
        ld_nc_na_v4(reinterpret_cast<const uint4 *>(chunk_ptr + 2u * 512u) + rl),
    };
  }

  template <uint32_t kCopies, uint32_t kT, class MmaM2>
  CUDA_INLINE static void accumulate_m2(
      const uint32_t *chunk_ptr, const half *, const uint8_t *, uint32_t,
      uint32_t rl, uint32_t, uint32_t live,
      const HdrM2 &hdr,
      const float (*s_sum)[8u], const float *s_pow2,
      MmaM2 &&mma, float (&y_acc)[4]) {
    const __half2 k1024 = __float2half2_rn(1024.0f);
    const uint4 hd = hdr.hd;
    const uint32_t sw[3] = {hd.y, hd.z, hd.w};
    const uint32_t s_lo = q4k_f16::scales_lo(sw), s_hi = q4k_f16::scales_hi(sw);
    const uint32_t qhw[8] = {hdr.qh0.x, hdr.qh0.y, hdr.qh0.z, hdr.qh0.w,
                             hdr.qh1.x, hdr.qh1.y, hdr.qh1.z, hdr.qh1.w};
    float p_chunk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    PRAGMA_UNROLL
    for (uint32_t j = 0u; j < 4u; j++) {
      const uint32_t sp = (j < 2u) ? s_lo : s_hi;
      const __half2 ca = __hsub2(q4k_f16::as_h2(q4k_f16::magic_pair(sp, (2u * j) & 3u, (2u * j) & 3u)), k1024);
      const __half2 cb = __hsub2(q4k_f16::as_h2(q4k_f16::magic_pair(sp, (2u * j + 1u) & 3u, (2u * j + 1u) & 3u)), k1024);
      PRAGMA_UNROLL
      for (uint32_t hu = 0u; hu < 2u; hu++) {
        const uint4 cv = ld_nc_na_v4(reinterpret_cast<const uint4 *>(chunk_ptr + (3u + 2u * j + hu) * 512u) + rl);
        const uint32_t cw[4] = {cv.x, cv.y, cv.z, cv.w};
        PRAGMA_UNROLL
        for (uint32_t wi = 0u; wi < 4u; wi++) {
          const uint32_t xv = cw[wi], hv = qhw[4u * hu + wi];
          const uint32_t q0l = (xv & 0x000F000Fu) | (((hv >> (2u * j)) & 0x00010001u) << 4);
          const uint32_t q0h = ((xv >> 8) & 0x000F000Fu) | (((hv >> (8u + 2u * j)) & 0x00010001u) << 4);
          const uint32_t q1l = ((xv >> 4) & 0x000F000Fu) | (((hv >> (2u * j + 1u)) & 0x00010001u) << 4);
          const uint32_t q1h = ((xv >> 12) & 0x000F000Fu) | (((hv >> (8u + 2u * j + 1u)) & 0x00010001u) << 4);
          mma(q4k_f16::as_u32(__hmul2(__hsub2(q4k_f16::as_h2(q0l | 0x64006400u), k1024), ca)),
              q4k_f16::as_u32(__hmul2(__hsub2(q4k_f16::as_h2(q0h | 0x64006400u), k1024), ca)),
              16u * j + 4u * hu + wi, p_chunk);
          mma(q4k_f16::as_u32(__hmul2(__hsub2(q4k_f16::as_h2(q1l | 0x64006400u), k1024), cb)),
              q4k_f16::as_u32(__hmul2(__hsub2(q4k_f16::as_h2(q1h | 0x64006400u), k1024), cb)),
              16u * j + 8u + 4u * hu + wi, p_chunk);
        }
      }
    }
    fold_affine_m2(
        hd.x, live, s_pow2, p_chunk, y_acc,
        [&](uint32_t t) { return kq_detail::q45_min_dot(sw, s_sum[t]); });
  }
};

// =================================================================================================
// TraitQ6K (210 B / 256w = 6.5625 bpw) — per-16 signed int8 sc applied on FP32 partial (0 rounding!)
// =================================================================================================

struct TraitQ6K : FormatTraitBase {
  static constexpr uint32_t kWords = 52u, kUnits = 13u, kTail = 0u;
  static constexpr bool kHasDscale = true;
  static constexpr KOrder kActKOrder = KOrder::kQuad0213;
  static constexpr uint32_t kMinGroups = 0u;

  using HdrM0 = kq_detail::DualHdrM0;

  CUDA_INLINE static HdrM0 hoist_hdr_m0(
      const uint32_t *chunk_ptr, const half *, uint32_t r0, uint32_t lane) {
    return {ld_nc_na_u32(chunk_ptr + 12u * 512u + 4u * r0 + lane),
            ld_nc_na_u32(chunk_ptr + 12u * 512u + 4u * (r0 + 8u) + lane)};
  }

  template <uint32_t kCopies, uint32_t kT, class MmaM0>
  CUDA_INLINE static void accumulate_m0(
      const uint32_t *chunk_ptr, const half *d_ptr, const uint8_t *, uint32_t,
      uint32_t r0, uint32_t lane, uint32_t live,
      const HdrM0 &hdr,
      const float (*)[1u], const float *s_pow2,
      MmaM0 &&mma, float (&y_acc)[kT / 8u][4]) {
    constexpr uint32_t kMT = kT / 8u;
    const uint32_t g = lane >> 2, q = lane & 3u, qbase = 4u * g;
    const __half2 k1056 = __float2half2_rn(1056.0f);
    const uint32_t scw0[4] = {
        __shfl_sync(0xffffffffu, hdr.hdr0, qbase + 0u), __shfl_sync(0xffffffffu, hdr.hdr0, qbase + 1u),
        __shfl_sync(0xffffffffu, hdr.hdr0, qbase + 2u), __shfl_sync(0xffffffffu, hdr.hdr0, qbase + 3u),
    };
    const uint32_t scw1[4] = {
        __shfl_sync(0xffffffffu, hdr.hdr1, qbase + 0u), __shfl_sync(0xffffffffu, hdr.hdr1, qbase + 1u),
        __shfl_sync(0xffffffffu, hdr.hdr1, qbase + 2u), __shfl_sync(0xffffffffu, hdr.hdr1, qbase + 3u),
    };
    float p_chunk[kMT][4] = {};
    #pragma unroll 1
    for (uint32_t chunk = 0u; chunk < 2u; chunk++) {
      const uint32_t qh0[2] = {
          ld_nc_na_u32(chunk_ptr + (8u + 2u * chunk) * 512u + 4u * r0 + lane),
          ld_nc_na_u32(chunk_ptr + (9u + 2u * chunk) * 512u + 4u * r0 + lane),
      };
      const uint32_t qh1[2] = {
          ld_nc_na_u32(chunk_ptr + (8u + 2u * chunk) * 512u + 4u * (r0 + 8u) + lane),
          ld_nc_na_u32(chunk_ptr + (9u + 2u * chunk) * 512u + 4u * (r0 + 8u) + lane),
      };
      PRAGMA_UNROLL
      for (uint32_t qtr = 0u; qtr < 4u; qtr++) {
        const uint32_t u_ql = 4u * chunk + 2u * (qtr & 1u);
        const uint32_t ql_sh = 4u * (qtr >> 1), qh_sh = 2u * qtr;
        PRAGMA_UNROLL
        for (uint32_t hu = 0u; hu < 2u; hu++) {
          const uint32_t ks = 8u * chunk + 2u * qtr + hu;
          const uint32_t l0 = ld_nc_na_u32(chunk_ptr + (u_ql + hu) * 512u + 4u * r0 + lane);
          const uint32_t l1 = ld_nc_na_u32(chunk_ptr + (u_ql + hu) * 512u + 4u * (r0 + 8u) + lane);
          const uint32_t h0 = qh0[hu], h1 = qh1[hu];
          const uint32_t u0l = (((l0 >> ql_sh) & 0x000F000Fu) | (((h0 >> qh_sh) & 0x00030003u) << 4)) | 0x64006400u;
          const uint32_t u1l = (((l1 >> ql_sh) & 0x000F000Fu) | (((h1 >> qh_sh) & 0x00030003u) << 4)) | 0x64006400u;
          const uint32_t u0h = (((l0 >> (8u + ql_sh)) & 0x000F000Fu) | (((h0 >> (8u + qh_sh)) & 0x00030003u) << 4)) | 0x64006400u;
          const uint32_t u1h = (((l1 >> (8u + ql_sh)) & 0x000F000Fu) | (((h1 >> (8u + qh_sh)) & 0x00030003u) << 4)) | 0x64006400u;
          const uint32_t a[4] = {
              q4k_f16::as_u32(__hsub2(q4k_f16::as_h2(u0l), k1056)),
              q4k_f16::as_u32(__hsub2(q4k_f16::as_h2(u1l), k1056)),
              q4k_f16::as_u32(__hsub2(q4k_f16::as_h2(u0h), k1056)),
              q4k_f16::as_u32(__hsub2(q4k_f16::as_h2(u1h), k1056)),
          };
          float pg[kMT][4] = {};
          mma(a, ks, pg);
          const float s0 = float(static_cast<int8_t>((scw0[ks >> 2] >> (8u * (ks & 3u))) & 0xFFu));
          const float s1 = float(static_cast<int8_t>((scw1[ks >> 2] >> (8u * (ks & 3u))) & 0xFFu));
          fma_scale_m0<kMT>(s0, s1, pg, p_chunk);
        }
      }
    }
    fold_scale_m0<kMT>(__half2float(d_ptr[r0 + g]), __half2float(d_ptr[r0 + 8u + g]), q, live, s_pow2, p_chunk, y_acc);
  }

  static constexpr bool kHasPrefillBf16 = true;
  static constexpr bool kPrefillQtrSharesHalf = true;
  struct PrefillHdr {
    uint32_t scw0[4], scw1[4];
    float d0, d1;
  };
  struct PrefillQtr {
    uint32_t qh0[2], qh1[2], ql0[4], ql1[4];
  };
  CUDA_INLINE static PrefillHdr hoist_prefill_hdr(
      const uint32_t *chunk_ptr, const half *d_ptr, uint32_t r0, uint32_t lane) {
    const HdrM0 h = hoist_hdr_m0(chunk_ptr, d_ptr, r0, lane);
    const uint32_t g = lane >> 2, qbase = 4u * g;
    return {
        {__shfl_sync(0xffffffffu, h.hdr0, qbase + 0u), __shfl_sync(0xffffffffu, h.hdr0, qbase + 1u),
         __shfl_sync(0xffffffffu, h.hdr0, qbase + 2u), __shfl_sync(0xffffffffu, h.hdr0, qbase + 3u)},
        {__shfl_sync(0xffffffffu, h.hdr1, qbase + 0u), __shfl_sync(0xffffffffu, h.hdr1, qbase + 1u),
         __shfl_sync(0xffffffffu, h.hdr1, qbase + 2u), __shfl_sync(0xffffffffu, h.hdr1, qbase + 3u)},
        __half2float(d_ptr[r0 + g]),
        __half2float(d_ptr[r0 + 8u + g]),
    };
  }
  CUDA_INLINE static PrefillQtr load_prefill_qtr(
      const uint32_t *chunk_ptr, const half *, uint32_t r0, uint32_t lane,
      const PrefillHdr &, uint32_t qk) {
    const uint32_t chunk = qk >> 1;
    const uint32_t u0 = 4u * chunk;
    return {
        {ld_nc_na_u32(chunk_ptr + (8u + 2u * chunk) * 512u + 4u * r0 + lane),
         ld_nc_na_u32(chunk_ptr + (9u + 2u * chunk) * 512u + 4u * r0 + lane)},
        {ld_nc_na_u32(chunk_ptr + (8u + 2u * chunk) * 512u + 4u * (r0 + 8u) + lane),
         ld_nc_na_u32(chunk_ptr + (9u + 2u * chunk) * 512u + 4u * (r0 + 8u) + lane)},
        {ld_nc_na_u32(chunk_ptr + (u0 + 0u) * 512u + 4u * r0 + lane),
         ld_nc_na_u32(chunk_ptr + (u0 + 1u) * 512u + 4u * r0 + lane),
         ld_nc_na_u32(chunk_ptr + (u0 + 2u) * 512u + 4u * r0 + lane),
         ld_nc_na_u32(chunk_ptr + (u0 + 3u) * 512u + 4u * r0 + lane)},
        {ld_nc_na_u32(chunk_ptr + (u0 + 0u) * 512u + 4u * (r0 + 8u) + lane),
         ld_nc_na_u32(chunk_ptr + (u0 + 1u) * 512u + 4u * (r0 + 8u) + lane),
         ld_nc_na_u32(chunk_ptr + (u0 + 2u) * 512u + 4u * (r0 + 8u) + lane),
         ld_nc_na_u32(chunk_ptr + (u0 + 3u) * 512u + 4u * (r0 + 8u) + lane)},
    };
  }
  template <uint32_t kCopies>
  CUDA_INLINE static void decode_k16_bf16(
      const PrefillQtr &qtr, const uint8_t *, uint32_t, uint32_t,
      const PrefillHdr &hdr, uint32_t qk, uint32_t ks_in, uint32_t (&a)[4]) {
    const uint32_t qtr_i = 2u * (qk & 1u) + (ks_in >> 1);
    const uint32_t hu = ks_in & 1u;
    const uint32_t ks = 4u * qk + ks_in;
    const uint32_t ql_sh = 4u * (qtr_i >> 1);
    const uint32_t qh_sh = 2u * qtr_i;
    const uint32_t ql_idx = 2u * (qtr_i & 1u) + hu;
    const uint32_t x0 = ((qtr.ql0[ql_idx] >> ql_sh) & 0x0F0F0F0Fu) | (((qtr.qh0[hu] >> qh_sh) & 0x03030303u) << 4);
    const uint32_t x1 = ((qtr.ql1[ql_idx] >> ql_sh) & 0x0F0F0F0Fu) | (((qtr.qh1[hu] >> qh_sh) & 0x03030303u) << 4);
    const float ds0 = hdr.d0 * static_cast<float>(static_cast<int8_t>((hdr.scw0[ks >> 2] >> (8u * (ks & 3u))) & 0xFFu));
    const float ds1 = hdr.d1 * static_cast<float>(static_cast<int8_t>((hdr.scw1[ks >> 2] >> (8u * (ks & 3u))) & 0xFFu));
    a[0] = f32x2_to_bf16x2_u32(
        ds0 * static_cast<float>(static_cast<int32_t>(x0 & 0xFFu) - 32),
        ds0 * static_cast<float>(static_cast<int32_t>((x0 >> 8) & 0xFFu) - 32));
    a[2] = f32x2_to_bf16x2_u32(
        ds0 * static_cast<float>(static_cast<int32_t>((x0 >> 16) & 0xFFu) - 32),
        ds0 * static_cast<float>(static_cast<int32_t>((x0 >> 24) & 0xFFu) - 32));
    a[1] = f32x2_to_bf16x2_u32(
        ds1 * static_cast<float>(static_cast<int32_t>(x1 & 0xFFu) - 32),
        ds1 * static_cast<float>(static_cast<int32_t>((x1 >> 8) & 0xFFu) - 32));
    a[3] = f32x2_to_bf16x2_u32(
        ds1 * static_cast<float>(static_cast<int32_t>((x1 >> 16) & 0xFFu) - 32),
        ds1 * static_cast<float>(static_cast<int32_t>((x1 >> 24) & 0xFFu) - 32));
  }

  struct HdrM2 {
    uint4 sc_u4;
    half hd;
  };

  CUDA_INLINE static HdrM2 hoist_hdr_m2(
      const uint32_t *chunk_ptr, const half *d_ptr, uint32_t rl, uint32_t) {
    return {
        ld_nc_na_v4(reinterpret_cast<const uint4 *>(chunk_ptr + 12u * 512u) + rl),
        d_ptr[rl],
    };
  }

  template <uint32_t kCopies, uint32_t kT, class MmaM2>
  CUDA_INLINE static void accumulate_m2(
      const uint32_t *chunk_ptr, const half *, const uint8_t *, uint32_t,
      uint32_t rl, uint32_t, uint32_t live,
      const HdrM2 &hdr,
      const float (*)[1u], const float *s_pow2,
      MmaM2 &&mma, float (&y_acc)[4]) {
    const __half2 k1056 = __float2half2_rn(1056.0f);
    const uint4 sc_u4 = hdr.sc_u4;
    const half hd_hoist = hdr.hd;
    float p_chunk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    // #pragma unroll 1 with scalar sc_lo/sc_hi keeps Q6_K Mode 2 at 0 spills (72 regs).
    #pragma unroll 1
    for (uint32_t chunk = 0u; chunk < 2u; chunk++) {
      const uint32_t sc_lo = (chunk == 0u) ? sc_u4.x : sc_u4.z;
      const uint32_t sc_hi = (chunk == 0u) ? sc_u4.y : sc_u4.w;
      const uint4 qh0 = ld_nc_na_v4(reinterpret_cast<const uint4 *>(chunk_ptr + (8u + 2u * chunk) * 512u) + rl);
      const uint4 qh1 = ld_nc_na_v4(reinterpret_cast<const uint4 *>(chunk_ptr + (9u + 2u * chunk) * 512u) + rl);
      const uint32_t qhw[8] = {qh0.x, qh0.y, qh0.z, qh0.w, qh1.x, qh1.y, qh1.z, qh1.w};
      PRAGMA_UNROLL
      for (uint32_t qtr = 0u; qtr < 4u; qtr++) {
        const uint32_t u_ql = 4u * chunk + 2u * (qtr & 1u);
        const uint32_t ql_sh = 4u * (qtr >> 1), qh_sh = 2u * qtr;
        const uint32_t sc_word = (qtr < 2u) ? sc_lo : sc_hi;
        PRAGMA_UNROLL
        for (uint32_t hu = 0u; hu < 2u; hu++) {
          const uint32_t ks = 8u * chunk + 2u * qtr + hu;
          const uint4 qlv = ld_nc_na_v4(reinterpret_cast<const uint4 *>(chunk_ptr + (u_ql + hu) * 512u) + rl);
          const uint32_t qlw[4] = {qlv.x, qlv.y, qlv.z, qlv.w};
          float pg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
          PRAGMA_UNROLL
          for (uint32_t wi = 0u; wi < 4u; wi++) {
            const uint32_t lv = qlw[wi], hv = qhw[4u * hu + wi];
            const uint32_t ul = (((lv >> ql_sh) & 0x000F000Fu) | (((hv >> qh_sh) & 0x00030003u) << 4)) | 0x64006400u;
            const uint32_t uh = (((lv >> (8u + ql_sh)) & 0x000F000Fu) | (((hv >> (8u + qh_sh)) & 0x00030003u) << 4)) | 0x64006400u;
            mma(q4k_f16::as_u32(__hsub2(q4k_f16::as_h2(ul), k1056)),
                q4k_f16::as_u32(__hsub2(q4k_f16::as_h2(uh), k1056)),
                4u * ks + wi, pg);
          }
          const float s = float(static_cast<int8_t>((sc_word >> (8u * (2u * (qtr & 1u) + hu))) & 0xFFu));
          p_chunk[0] = fmaf(s, pg[0], p_chunk[0]);
          p_chunk[1] = fmaf(s, pg[1], p_chunk[1]);
        }
      }
    }
    fold_scale_m2(__half2float(hd_hoist), live, s_pow2, p_chunk, y_acc);
  }
};

}  // namespace sm120_unified
