#pragma once

// 1-Bit Ternary Lattice Family FormatTraits for the unified SM75..SM121 exact_wire Decode + BF16 Prefill engines.
// Complete family (IQ1_S, IQ1_M, Q1_0; 100% native GGUF bpw parity, 0 B overhead):
//   - TraitIQ1S (50 B / 256w = 1.5625 bpw — head dscale + 2U qs[32B] + 1U qh[8xu16], 2048x2B = 4 KiB LUT)
//   - TraitIQ1M (56 B / 256w = 1.7500 bpw — 2U qs[32B] + 1U qh[16B] + 2T scales[4xu16] w/ split d)
//
// Compact uint16_t (8 x 2-bit ternary) LUT encodes t = ternary + 1 in {0, 1, 2} (4 KiB/copy = 4x smaller
// than uint2 LUT!):
//   0x5800 | (t << 3) = FP16(128.0 + t) in {128.0, 129.0, 130.0} (bit-exact IEEE-754 FP16).
//   Adding exact FP16 bias (-129.125 = 0xD809 for delta=-0.125; -128.875 = 0xD807 for delta=+0.125)
//   and multiplying by odd c_scale gives exact w = (1 + 2*gs) * (ternary +/- 0.125)!

#include <cuda_fp16.h>
#include <cstdint>


#include "common.cuh"
#include "format_trait.cuh"
#include "traits_lattice.cuh"

namespace sm120_unified {

namespace iq1_detail {

// Exact FP16x2 bias to map {128.0, 129.0, 130.0} -> {-1, 0, +1} +/- 0.125:
//   delta_minus != 0: -129.125 = -(128 + 9/8) -> 0xD809
//   delta_minus == 0: -128.875 = -(128 + 7/8) -> 0xD807
CUDA_INLINE __half2 ternary_bias_h2(uint32_t delta_minus) {
  return q4k_f16::as_h2(delta_minus ? 0xD809D809u : 0xD807D807u);
}

// Decode 4 x 2-bit ternary codes (each t in {0, 1, 2}) packed in low byte `b` into 2 scaled FP16x2 words.
CUDA_INLINE void decode_iq1_u2x4_scaled(
    uint32_t b, __half2 h_bias, __half2 c_scale, uint32_t &out0, uint32_t &out1) {
  const uint32_t p0 = 0x58005800u | ((b << 3) & 0x00000018u) | ((b << 17) & 0x00180000u);
  const uint32_t p1 = 0x58005800u | ((b >> 1) & 0x00000018u) | ((b << 13) & 0x00180000u);
  out0 = q4k_f16::as_u32(__hmul2(__hadd2(q4k_f16::as_h2(p0), h_bias), c_scale));
  out1 = q4k_f16::as_u32(__hmul2(__hadd2(q4k_f16::as_h2(p1), h_bias), c_scale));
}

// Reassemble IQ1_M split FP16 superblock scale `d` from top nibbles of the four uint16 scale words.
CUDA_INLINE float iq1m_d_from_words(uint32_t wa, uint32_t wb) {
  const uint32_t bits = ((wa >> 12) & 0xFu) | (((wa >> 28) & 0xFu) << 4) |
                        (((wb >> 12) & 0xFu) << 8) | ((wb >> 28) << 12);
  return __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
}

// Single-rounded exact FP32 -> BF16x2 decode for 4 x 2-bit IQ1 ternary entries (zero double-rounding).
// t in {0,1,2} -> exact (t + off) in {-1.125, -0.875, -0.125, +0.125, +0.875, +1.125}, then * ds in FP32.
CUDA_INLINE void decode_iq1_u2x4_bf16(
    uint32_t b, uint32_t delta_minus, float ds, uint32_t &out0, uint32_t &out1) {
  const float off = delta_minus ? -1.125f : -0.875f;
  out0 = f32x2_to_bf16x2_u32(
      ds * (static_cast<float>(b & 3u) + off),
      ds * (static_cast<float>((b >> 2) & 3u) + off));
  out1 = f32x2_to_bf16x2_u32(
      ds * (static_cast<float>((b >> 4) & 3u) + off),
      ds * (static_cast<float>((b >> 6) & 3u) + off));
}

}  // namespace iq1_detail

// =================================================================================================
// 1. TraitIQ1S (50 B / 256w = 1.5625 bpw — head dscale + 3U: qs[32B] + qh[8xu16])
// =================================================================================================

struct TraitIQ1S : FormatTraitBase {
  static constexpr uint32_t kWords = 12u, kUnits = 3u, kTail = 0u;
  static constexpr bool kHasDscale = true;
  static constexpr KOrder kActKOrder = KOrder::kNatural;
  static constexpr uint32_t kMinGroups = 0u;

  static constexpr bool kNeedsTable = true;
  static constexpr uint32_t kTableEntries = 2048u;
  static constexpr uint32_t kTableEntryBytes = 2u;
  static constexpr uint32_t kTableBytesPerCopy = kTableEntries * kTableEntryBytes;

  template <uint32_t kCopies>
  CUDA_INLINE static uint32_t table_copy_offset(uint32_t lane) {
    return ReplicatedU16Table<2048u, kCopies>::copy_offset(lane);
  }

  template <uint32_t kCopies>
  CUDA_INLINE static void init_table(const void *g_table, uint8_t *s_table) {
    ReplicatedU16Table<2048u, kCopies>::load(g_table, s_table);
  }

  struct HdrM0 {
    uint32_t qh0, qh1;  // lane q holds u16 pair for groups (2q, 2q+1)
    half hd0, hd1;
  };

  CUDA_INLINE static HdrM0 hoist_hdr_m0(
      const uint32_t *chunk_ptr, const half *d_ptr, uint32_t r0, uint32_t lane) {
    const uint32_t g = lane >> 2;
    const uint32_t *u2 = chunk_ptr + 2u * 512u;
    return {
        ld_nc_na_u32(u2 + 4u * r0 + lane),
        ld_nc_na_u32(u2 + 4u * (r0 + 8u) + lane),
        d_ptr[r0 + g],
        d_ptr[r0 + g + 8u],
    };
  }

  struct HdrM2 {
    uint4 qv[2], qhv;
    half hd;
  };

  CUDA_INLINE static HdrM2 hoist_hdr_m2(
      const uint32_t *chunk_ptr, const half *d_ptr, uint32_t rl, uint32_t) {
    return {
        {ld_nc_na_v4(reinterpret_cast<const uint4 *>(chunk_ptr + 0u * 512u) + rl),
         ld_nc_na_v4(reinterpret_cast<const uint4 *>(chunk_ptr + 1u * 512u) + rl)},
        ld_nc_na_v4(reinterpret_cast<const uint4 *>(chunk_ptr + 2u * 512u) + rl),
        d_ptr[rl],
    };
  }

  template <uint32_t kCopies, uint32_t kT, class MmaM0>
  CUDA_INLINE static void accumulate_m0(
      const uint32_t *chunk_ptr, const half *, const uint8_t *table_ptr, uint32_t copy_off,
      uint32_t r0, uint32_t lane, uint32_t live,
      const HdrM0 &hdr,
      const float (*)[1u], const float *s_pow2,
      MmaM0 &&mma, float (&y_acc)[kT / 8u][4]) {
    constexpr uint32_t kMT = kT / 8u;
    const uint32_t g = lane >> 2, q = lane & 3u;
    const uint32_t base_lane = g << 2;
    const uint32_t sub_lo = q >> 1;
    const uint32_t half8 = q & 1u;

    float p_chunk[kMT][4] = {};
    PRAGMA_UNROLL
    for (uint32_t half_u = 0u; half_u < 2u; half_u++) {
      const uint32_t q_raw0 = ld_nc_na_u32(chunk_ptr + half_u * 512u + 4u * r0 + lane);
      const uint32_t q_raw1 = ld_nc_na_u32(chunk_ptr + half_u * 512u + 4u * (r0 + 8u) + lane);
      PRAGMA_UNROLL
      for (uint32_t j = 0u; j < 4u; j++) {
        const uint32_t G = 4u * half_u + j;
        const uint32_t qw0 = __shfl_sync(0xffffffffu, q_raw0, base_lane | j);
        const uint32_t qw1 = __shfl_sync(0xffffffffu, q_raw1, base_lane | j);
        const uint32_t qh_pair0 = __shfl_sync(0xffffffffu, hdr.qh0, base_lane | (G >> 1));
        const uint32_t qh_pair1 = __shfl_sync(0xffffffffu, hdr.qh1, base_lane | (G >> 1));
        const uint32_t qh16_0 = (G & 1u) ? (qh_pair0 >> 16) : (qh_pair0 & 0xFFFFu);
        const uint32_t qh16_1 = (G & 1u) ? (qh_pair1 >> 16) : (qh_pair1 & 0xFFFFu);
        const __half2 c0 = iq3s_f16::odd_scale(((qh16_0 >> 12) & 7u) << 1);
        const __half2 c1 = iq3s_f16::odd_scale(((qh16_1 >> 12) & 7u) << 1);
        const __half2 b0 = iq1_detail::ternary_bias_h2((qh16_0 >> 15) & 1u);
        const __half2 b1 = iq1_detail::ternary_bias_h2((qh16_1 >> 15) & 1u);
        PRAGMA_UNROLL
        for (uint32_t hg = 0u; hg < 2u; hg++) {
          const uint32_t sub = 2u * hg + sub_lo;
          const uint32_t idx0 = ((qw0 >> (8u * sub)) & 0xFFu) | (((qh16_0 >> (3u * sub)) & 7u) << 8);
          const uint32_t idx1 = ((qw1 >> (8u * sub)) & 0xFFu) | (((qh16_1 >> (3u * sub)) & 7u) << 8);
          const uint32_t pk0 = ReplicatedU16Table<2048u, kCopies>::lookup_half(table_ptr, idx0, half8, copy_off);
          const uint32_t pk1 = ReplicatedU16Table<2048u, kCopies>::lookup_half(table_ptr, idx1, half8, copy_off);
          uint32_t a[4];
          iq1_detail::decode_iq1_u2x4_scaled(pk0, b0, c0, a[0], a[2]);
          iq1_detail::decode_iq1_u2x4_scaled(pk1, b1, c1, a[1], a[3]);
          mma(a, 2u * G + hg, p_chunk);
        }
      }
    }
    fold_scale_m0(__half2float(hdr.hd0), __half2float(hdr.hd1), q, live, s_pow2, p_chunk, y_acc);
  }

  static constexpr bool kHasPrefillBf16 = true;
  static constexpr bool kPrefillQtrSharesHalf = true;
  struct PrefillHdr {
    uint32_t qh0, qh1;
    float d0, d1;
  };
  struct PrefillQtr {
    uint32_t q_raw0, q_raw1;
  };
  CUDA_INLINE static PrefillHdr hoist_prefill_hdr(
      const uint32_t *chunk_ptr, const half *d_ptr, uint32_t r0, uint32_t lane) {
    const HdrM0 h = hoist_hdr_m0(chunk_ptr, d_ptr, r0, lane);
    return {h.qh0, h.qh1, __half2float(h.hd0), __half2float(h.hd1)};
  }
  CUDA_INLINE static PrefillQtr load_prefill_qtr(
      const uint32_t *chunk_ptr, const half *, uint32_t r0, uint32_t lane,
      const PrefillHdr &, uint32_t qk) {
    const uint32_t half_u = qk >> 1;
    return {ld_nc_na_u32(chunk_ptr + half_u * 512u + 4u * r0 + lane),
            ld_nc_na_u32(chunk_ptr + half_u * 512u + 4u * (r0 + 8u) + lane)};
  }
  template <uint32_t kCopies>
  CUDA_INLINE static void decode_k16_bf16(
      const PrefillQtr &qtr, const uint8_t *table_ptr, uint32_t copy_off, uint32_t lane,
      const PrefillHdr &hdr, uint32_t qk, uint32_t ks_in, uint32_t (&a)[4]) {
    const uint32_t g = lane >> 2, q = lane & 3u, base_lane = g << 2;
    const uint32_t G = 2u * qk + (ks_in >> 1);
    const uint32_t hg = ks_in & 1u;
    const uint32_t sub = 2u * hg + (q >> 1);
    const uint32_t half8 = q & 1u;
    const uint32_t qw0 = __shfl_sync(0xffffffffu, qtr.q_raw0, base_lane | (G & 3u));
    const uint32_t qw1 = __shfl_sync(0xffffffffu, qtr.q_raw1, base_lane | (G & 3u));
    const uint32_t qhp0 = __shfl_sync(0xffffffffu, hdr.qh0, base_lane | (G >> 1));
    const uint32_t qhp1 = __shfl_sync(0xffffffffu, hdr.qh1, base_lane | (G >> 1));
    const uint32_t qh16_0 = (G & 1u) ? (qhp0 >> 16) : (qhp0 & 0xFFFFu);
    const uint32_t qh16_1 = (G & 1u) ? (qhp1 >> 16) : (qhp1 & 0xFFFFu);
    const float ds0 = hdr.d0 * static_cast<float>(2u * ((qh16_0 >> 12) & 7u) + 1u);
    const float ds1 = hdr.d1 * static_cast<float>(2u * ((qh16_1 >> 12) & 7u) + 1u);
    const uint32_t idx0 = ((qw0 >> (8u * sub)) & 0xFFu) | (((qh16_0 >> (3u * sub)) & 7u) << 8);
    const uint32_t idx1 = ((qw1 >> (8u * sub)) & 0xFFu) | (((qh16_1 >> (3u * sub)) & 7u) << 8);
    const uint32_t pk0 = ReplicatedU16Table<2048u, kCopies>::lookup_half(table_ptr, idx0, half8, copy_off);
    const uint32_t pk1 = ReplicatedU16Table<2048u, kCopies>::lookup_half(table_ptr, idx1, half8, copy_off);
    iq1_detail::decode_iq1_u2x4_bf16(pk0, (qh16_0 >> 15) & 1u, ds0, a[0], a[2]);
    iq1_detail::decode_iq1_u2x4_bf16(pk1, (qh16_1 >> 15) & 1u, ds1, a[1], a[3]);
  }

  template <uint32_t kCopies, uint32_t kT, class MmaM2>
  CUDA_INLINE static void accumulate_m2(
      const uint32_t *, const half *, const uint8_t *table_ptr, uint32_t copy_off,
      uint32_t, uint32_t, uint32_t live,
      const HdrM2 &hdr,
      const float (*)[1u], const float *s_pow2,
      MmaM2 &&mma, float (&y_acc)[4]) {
    const uint32_t qhw[4] = {hdr.qhv.x, hdr.qhv.y, hdr.qhv.z, hdr.qhv.w};
    float p_chunk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    PRAGMA_UNROLL
    for (uint32_t half_u = 0u; half_u < 2u; half_u++) {
      const uint4 qv = hdr.qv[half_u];
      const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
      PRAGMA_UNROLL
      for (uint32_t j = 0u; j < 4u; j++) {
        const uint32_t G = 4u * half_u + j;
        const uint32_t qh16 = (G & 1u) ? (qhw[G >> 1] >> 16) : (qhw[G >> 1] & 0xFFFFu);
        const __half2 c = iq3s_f16::odd_scale(((qh16 >> 12) & 7u) << 1);
        const __half2 hb = iq1_detail::ternary_bias_h2((qh16 >> 15) & 1u);
        PRAGMA_UNROLL
        for (uint32_t sub = 0u; sub < 4u; sub++) {
          const uint32_t idx = ((qw[j] >> (8u * sub)) & 0xFFu) | (((qh16 >> (3u * sub)) & 7u) << 8);
          const uint32_t pk = ReplicatedU16Table<2048u, kCopies>::lookup(table_ptr, idx, copy_off);
          uint32_t a0 = 0u, a2 = 0u, b0 = 0u, b2 = 0u;
          iq1_detail::decode_iq1_u2x4_scaled(pk & 0xFFu, hb, c, a0, a2);
          mma(a0, a2, 8u * G + 2u * sub, p_chunk);
          iq1_detail::decode_iq1_u2x4_scaled(pk >> 8, hb, c, b0, b2);
          mma(b0, b2, 8u * G + 2u * sub + 1u, p_chunk);
        }
      }
    }
    fold_scale_m2(__half2float(hdr.hd), live, s_pow2, p_chunk, y_acc);
  }
};

// =================================================================================================
// 2. TraitIQ1M (56 B / 256w = 1.7500 bpw — 2U qs[32B] + 1U qh[16B] + 2T scales[4xu16] w/ split d)
// scale_group = 16, delta_per_grid = true (each 8-weight sub has its own delta bit in qh nibble).
// =================================================================================================

struct TraitIQ1M : FormatTraitBase {
  static constexpr uint32_t kWords = 14u, kUnits = 3u, kTail = 2u;
  static constexpr bool kHasDscale = false;
  static constexpr KOrder kActKOrder = KOrder::kNatural;
  static constexpr uint32_t kMinGroups = 0u;

  static constexpr bool kNeedsTable = true;
  static constexpr uint32_t kTableEntries = 2048u;
  static constexpr uint32_t kTableEntryBytes = 2u;
  static constexpr uint32_t kTableBytesPerCopy = kTableEntries * kTableEntryBytes;

  template <uint32_t kCopies>
  CUDA_INLINE static uint32_t table_copy_offset(uint32_t lane) {
    return ReplicatedU16Table<2048u, kCopies>::copy_offset(lane);
  }

  template <uint32_t kCopies>
  CUDA_INLINE static void init_table(const void *g_table, uint8_t *s_table) {
    ReplicatedU16Table<2048u, kCopies>::load(g_table, s_table);
  }

  struct HdrM0 {
    uint32_t qh0, qh1;        // lane q holds 8 nibbles (for subs 8q..8q+7)
    uint32_t wa0, wb0, wa1, wb1;
  };

  CUDA_INLINE static HdrM0 hoist_hdr_m0(
      const uint32_t *chunk_ptr, const half *, uint32_t r0, uint32_t lane) {
    const uint32_t g = lane >> 2;
    const uint32_t *u2 = chunk_ptr + 2u * 512u;
    return {
        ld_nc_na_u32(u2 + 4u * r0 + lane),
        ld_nc_na_u32(u2 + 4u * (r0 + 8u) + lane),
        ld_nc_na_u32(chunk_ptr + 12u * 128u + r0 + g),
        ld_nc_na_u32(chunk_ptr + 13u * 128u + r0 + g),
        ld_nc_na_u32(chunk_ptr + 12u * 128u + r0 + g + 8u),
        ld_nc_na_u32(chunk_ptr + 13u * 128u + r0 + g + 8u),
    };
  }

  struct HdrM2 {
    uint4 qv[2], qhv;
    uint32_t wa, wb;
  };

  CUDA_INLINE static HdrM2 hoist_hdr_m2(
      const uint32_t *chunk_ptr, const half *, uint32_t rl, uint32_t) {
    return {
        {ld_nc_na_v4(reinterpret_cast<const uint4 *>(chunk_ptr + 0u * 512u) + rl),
         ld_nc_na_v4(reinterpret_cast<const uint4 *>(chunk_ptr + 1u * 512u) + rl)},
        ld_nc_na_v4(reinterpret_cast<const uint4 *>(chunk_ptr + 2u * 512u) + rl),
        ld_nc_na_u32(chunk_ptr + 12u * 128u + rl),
        ld_nc_na_u32(chunk_ptr + 13u * 128u + rl),
    };
  }

  template <uint32_t kCopies, uint32_t kT, class MmaM0>
  CUDA_INLINE static void accumulate_m0(
      const uint32_t *chunk_ptr, const half *, const uint8_t *table_ptr, uint32_t copy_off,
      uint32_t r0, uint32_t lane, uint32_t live,
      const HdrM0 &hdr,
      const float (*)[1u], const float *s_pow2,
      MmaM0 &&mma, float (&y_acc)[kT / 8u][4]) {
    constexpr uint32_t kMT = kT / 8u;
    const uint32_t g = lane >> 2, q = lane & 3u;
    const uint32_t base_lane = g << 2;
    const uint32_t sub_lo = q >> 1;
    const uint32_t half8 = q & 1u;

    float p_chunk[kMT][4] = {};
    PRAGMA_UNROLL
    for (uint32_t half_u = 0u; half_u < 2u; half_u++) {
      const uint32_t q_raw0 = ld_nc_na_u32(chunk_ptr + half_u * 512u + 4u * r0 + lane);
      const uint32_t q_raw1 = ld_nc_na_u32(chunk_ptr + half_u * 512u + 4u * (r0 + 8u) + lane);
      const uint32_t sc_w0 = (half_u == 0u) ? hdr.wa0 : hdr.wb0;
      const uint32_t sc_w1 = (half_u == 0u) ? hdr.wa1 : hdr.wb1;
      PRAGMA_UNROLL
      for (uint32_t j = 0u; j < 4u; j++) {
        const uint32_t G = 4u * half_u + j;
        const uint32_t qw0 = __shfl_sync(0xffffffffu, q_raw0, base_lane | j);
        const uint32_t qw1 = __shfl_sync(0xffffffffu, q_raw1, base_lane | j);
        const uint32_t qh_w0 = __shfl_sync(0xffffffffu, hdr.qh0, base_lane | (G >> 1));
        const uint32_t qh_w1 = __shfl_sync(0xffffffffu, hdr.qh1, base_lane | (G >> 1));
        const uint32_t qh16_0 = (G & 1u) ? (qh_w0 >> 16) : (qh_w0 & 0xFFFFu);
        const uint32_t qh16_1 = (G & 1u) ? (qh_w1 >> 16) : (qh_w1 & 0xFFFFu);
        const uint32_t sc16_0 = (j >= 2u) ? (sc_w0 >> 16) : (sc_w0 & 0xFFFFu);
        const uint32_t sc16_1 = (j >= 2u) ? (sc_w1 >> 16) : (sc_w1 & 0xFFFFu);
        PRAGMA_UNROLL
        for (uint32_t hg = 0u; hg < 2u; hg++) {
          const uint32_t sub = 2u * hg + sub_lo;
          const uint32_t n0 = (qh16_0 >> (4u * sub)) & 0xFu;
          const uint32_t n1 = (qh16_1 >> (4u * sub)) & 0xFu;
          const uint32_t idx0 = ((qw0 >> (8u * sub)) & 0xFFu) | ((n0 & 7u) << 8);
          const uint32_t idx1 = ((qw1 >> (8u * sub)) & 0xFFu) | ((n1 & 7u) << 8);
          const uint32_t pk0 = ReplicatedU16Table<2048u, kCopies>::lookup_half(table_ptr, idx0, half8, copy_off);
          const uint32_t pk1 = ReplicatedU16Table<2048u, kCopies>::lookup_half(table_ptr, idx1, half8, copy_off);
          const uint32_t sc_pos = 3u * (2u * (j & 1u) + hg);
          const __half2 c0 = iq3s_f16::odd_scale(((sc16_0 >> sc_pos) & 7u) << 1);
          const __half2 c1 = iq3s_f16::odd_scale(((sc16_1 >> sc_pos) & 7u) << 1);
          const __half2 b0 = iq1_detail::ternary_bias_h2((n0 >> 3) & 1u);
          const __half2 b1 = iq1_detail::ternary_bias_h2((n1 >> 3) & 1u);
          uint32_t a[4];
          iq1_detail::decode_iq1_u2x4_scaled(pk0, b0, c0, a[0], a[2]);
          iq1_detail::decode_iq1_u2x4_scaled(pk1, b1, c1, a[1], a[3]);
          mma(a, 2u * G + hg, p_chunk);
        }
      }
    }
    fold_scale_m0(
        iq1_detail::iq1m_d_from_words(hdr.wa0, hdr.wb0),
        iq1_detail::iq1m_d_from_words(hdr.wa1, hdr.wb1),
        q, live, s_pow2, p_chunk, y_acc);
  }

  static constexpr bool kHasPrefillBf16 = true;
  static constexpr bool kPrefillQtrSharesHalf = true;
  struct PrefillHdr {
    uint32_t qh0, qh1, wa0, wb0, wa1, wb1;
    float d0, d1;
  };
  struct PrefillQtr {
    uint32_t q_raw0, q_raw1;
  };
  CUDA_INLINE static PrefillHdr hoist_prefill_hdr(
      const uint32_t *chunk_ptr, const half *d_ptr, uint32_t r0, uint32_t lane) {
    const HdrM0 h = hoist_hdr_m0(chunk_ptr, d_ptr, r0, lane);
    return {h.qh0, h.qh1, h.wa0, h.wb0, h.wa1, h.wb1,
            iq1_detail::iq1m_d_from_words(h.wa0, h.wb0),
            iq1_detail::iq1m_d_from_words(h.wa1, h.wb1)};
  }
  CUDA_INLINE static PrefillQtr load_prefill_qtr(
      const uint32_t *chunk_ptr, const half *, uint32_t r0, uint32_t lane,
      const PrefillHdr &, uint32_t qk) {
    const uint32_t half_u = qk >> 1;
    return {ld_nc_na_u32(chunk_ptr + half_u * 512u + 4u * r0 + lane),
            ld_nc_na_u32(chunk_ptr + half_u * 512u + 4u * (r0 + 8u) + lane)};
  }
  template <uint32_t kCopies>
  CUDA_INLINE static void decode_k16_bf16(
      const PrefillQtr &qtr, const uint8_t *table_ptr, uint32_t copy_off, uint32_t lane,
      const PrefillHdr &hdr, uint32_t qk, uint32_t ks_in, uint32_t (&a)[4]) {
    const uint32_t g = lane >> 2, q = lane & 3u, base_lane = g << 2;
    const uint32_t half_u = qk >> 1;
    const uint32_t j = 2u * (qk & 1u) + (ks_in >> 1);
    const uint32_t G = 4u * half_u + j;
    const uint32_t hg = ks_in & 1u;
    const uint32_t sub = 2u * hg + (q >> 1), half8 = q & 1u;
    const uint32_t qw0 = __shfl_sync(0xffffffffu, qtr.q_raw0, base_lane | j);
    const uint32_t qw1 = __shfl_sync(0xffffffffu, qtr.q_raw1, base_lane | j);
    const uint32_t qhp0 = __shfl_sync(0xffffffffu, hdr.qh0, base_lane | (G >> 1));
    const uint32_t qhp1 = __shfl_sync(0xffffffffu, hdr.qh1, base_lane | (G >> 1));
    const uint32_t qh16_0 = (G & 1u) ? (qhp0 >> 16) : (qhp0 & 0xFFFFu);
    const uint32_t qh16_1 = (G & 1u) ? (qhp1 >> 16) : (qhp1 & 0xFFFFu);
    const uint32_t sc_w0 = (half_u == 0u) ? hdr.wa0 : hdr.wb0;
    const uint32_t sc_w1 = (half_u == 0u) ? hdr.wa1 : hdr.wb1;
    const uint32_t sc16_0 = (j >= 2u) ? (sc_w0 >> 16) : (sc_w0 & 0xFFFFu);
    const uint32_t sc16_1 = (j >= 2u) ? (sc_w1 >> 16) : (sc_w1 & 0xFFFFu);
    const uint32_t n0 = (qh16_0 >> (4u * sub)) & 0xFu;
    const uint32_t n1 = (qh16_1 >> (4u * sub)) & 0xFu;
    const uint32_t idx0 = ((qw0 >> (8u * sub)) & 0xFFu) | ((n0 & 7u) << 8);
    const uint32_t idx1 = ((qw1 >> (8u * sub)) & 0xFFu) | ((n1 & 7u) << 8);
    const uint32_t pk0 = ReplicatedU16Table<2048u, kCopies>::lookup_half(table_ptr, idx0, half8, copy_off);
    const uint32_t pk1 = ReplicatedU16Table<2048u, kCopies>::lookup_half(table_ptr, idx1, half8, copy_off);
    const uint32_t sc_pos = 3u * (2u * (j & 1u) + hg);
    const float ds0 = hdr.d0 * static_cast<float>(2u * ((sc16_0 >> sc_pos) & 7u) + 1u);
    const float ds1 = hdr.d1 * static_cast<float>(2u * ((sc16_1 >> sc_pos) & 7u) + 1u);
    iq1_detail::decode_iq1_u2x4_bf16(pk0, (n0 >> 3) & 1u, ds0, a[0], a[2]);
    iq1_detail::decode_iq1_u2x4_bf16(pk1, (n1 >> 3) & 1u, ds1, a[1], a[3]);
  }

  template <uint32_t kCopies, uint32_t kT, class MmaM2>
  CUDA_INLINE static void accumulate_m2(
      const uint32_t *, const half *, const uint8_t *table_ptr, uint32_t copy_off,
      uint32_t, uint32_t, uint32_t live,
      const HdrM2 &hdr,
      const float (*)[1u], const float *s_pow2,
      MmaM2 &&mma, float (&y_acc)[4]) {
    const uint32_t qhw[4] = {hdr.qhv.x, hdr.qhv.y, hdr.qhv.z, hdr.qhv.w};
    float p_chunk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    PRAGMA_UNROLL
    for (uint32_t half_u = 0u; half_u < 2u; half_u++) {
      const uint4 qv = hdr.qv[half_u];
      const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
      const uint32_t sc_w = (half_u == 0u) ? hdr.wa : hdr.wb;
      PRAGMA_UNROLL
      for (uint32_t j = 0u; j < 4u; j++) {
        const uint32_t G = 4u * half_u + j;
        const uint32_t qh16 = (G & 1u) ? (qhw[G >> 1] >> 16) : (qhw[G >> 1] & 0xFFFFu);
        const uint32_t sc16 = (j >= 2u) ? (sc_w >> 16) : (sc_w & 0xFFFFu);
        PRAGMA_UNROLL
        for (uint32_t sub = 0u; sub < 4u; sub++) {
          const uint32_t nb = (qh16 >> (4u * sub)) & 0xFu;
          const uint32_t idx = ((qw[j] >> (8u * sub)) & 0xFFu) | ((nb & 7u) << 8);
          const uint32_t pk = ReplicatedU16Table<2048u, kCopies>::lookup(table_ptr, idx, copy_off);
          const uint32_t sc_pos = 3u * (2u * (j & 1u) + (sub >> 1));
          const __half2 c = iq3s_f16::odd_scale(((sc16 >> sc_pos) & 7u) << 1);
          const __half2 hb = iq1_detail::ternary_bias_h2((nb >> 3) & 1u);
          uint32_t a0 = 0u, a2 = 0u, b0 = 0u, b2 = 0u;
          iq1_detail::decode_iq1_u2x4_scaled(pk & 0xFFu, hb, c, a0, a2);
          mma(a0, a2, 8u * G + 2u * sub, p_chunk);
          iq1_detail::decode_iq1_u2x4_scaled(pk >> 8, hb, c, b0, b2);
          mma(b0, b2, 8u * G + 2u * sub + 1u, p_chunk);
        }
      }
    }
    fold_scale_m2(iq1_detail::iq1m_d_from_words(hdr.wa, hdr.wb), live, s_pow2, p_chunk, y_acc);
  }
};

// =================================================================================================
// 3. TraitQ1_0 (36 B / 256w = 1.125 bpw — 2x 18B blocks: 2U qs[32B] + 1T packed [d0, d1] FP16x2)
// Zero LUT, zero SMEM: bit b in {0, 1} decodes losslessly to (b ? +1 : -1) * d_half.
// =================================================================================================

namespace q10_detail {

// Decode 4 bits into 2 exact FP16x2 words of +/-1.0h (1 -> 0x3C00, 0 -> 0xBC00).
CUDA_INLINE void decode_q10_bits4_f16(uint32_t b4, uint32_t &out0, uint32_t &out1) {
  const uint32_t neg = ~b4;
  out0 = 0x3C003C00u | ((neg & 1u) << 15) | ((neg & 2u) << 30);
  out1 = 0x3C003C00u | ((neg & 4u) << 13) | ((neg & 8u) << 28);
}

// Decode 4 bits into 2 exact single-rounded BF16x2 words of +/-d from duplicated BF16x2 `d2`.
CUDA_INLINE void decode_q10_bits4_bf16(uint32_t b4, uint32_t d2, uint32_t &out0, uint32_t &out1) {
  const uint32_t neg = ~b4;
  out0 = d2 ^ ((neg & 1u) << 15) ^ ((neg & 2u) << 30);
  out1 = d2 ^ ((neg & 4u) << 13) ^ ((neg & 8u) << 28);
}

CUDA_INLINE uint32_t fp16_bits_to_bf16x2(uint32_t h_bits) {
  const float f = __half2float(__ushort_as_half(static_cast<unsigned short>(h_bits & 0xFFFFu)));
  const uint32_t b = f32_to_bf16_bits(f);
  return b | (b << 16);
}

}  // namespace q10_detail

struct TraitQ1_0 : FormatTraitBase {
  static constexpr uint32_t kWords = 9u, kUnits = 2u, kTail = 1u;
  static constexpr bool kHasDscale = false;
  static constexpr KOrder kActKOrder = KOrder::kNatural;
  static constexpr uint32_t kMinGroups = 0u;
  static constexpr bool kNeedsTable = false;

  struct HdrM0 {
    uint32_t dp0, dp1;  // packed [d0_f16 | (d1_f16 << 16)] for rows r0+g and r0+g+8
  };

  CUDA_INLINE static HdrM0 hoist_hdr_m0(
      const uint32_t *chunk_ptr, const half *, uint32_t r0, uint32_t lane) {
    const uint32_t g = lane >> 2;
    const uint32_t *tail = chunk_ptr + 8u * 128u;
    return {
        ld_nc_na_u32(tail + r0 + g),
        ld_nc_na_u32(tail + r0 + g + 8u),
    };
  }

  struct HdrM2 {
    uint4 qv[2];
    uint32_t dp;
  };

  CUDA_INLINE static HdrM2 hoist_hdr_m2(
      const uint32_t *chunk_ptr, const half *, uint32_t rl, uint32_t) {
    return {
        {ld_nc_na_v4(reinterpret_cast<const uint4 *>(chunk_ptr + 0u * 512u) + rl),
         ld_nc_na_v4(reinterpret_cast<const uint4 *>(chunk_ptr + 1u * 512u) + rl)},
        ld_nc_na_u32(chunk_ptr + 8u * 128u + rl),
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
    const uint32_t g = lane >> 2, q = lane & 3u;
    const uint32_t base_lane = g << 2;

    PRAGMA_UNROLL
    for (uint32_t half_u = 0u; half_u < 2u; half_u++) {
      float p_half[kMT][4] = {};
      const uint32_t q_raw0 = ld_nc_na_u32(chunk_ptr + half_u * 512u + 4u * r0 + lane);
      const uint32_t q_raw1 = ld_nc_na_u32(chunk_ptr + half_u * 512u + 4u * (r0 + 8u) + lane);
      PRAGMA_UNROLL
      for (uint32_t j = 0u; j < 4u; j++) {
        const uint32_t G = 4u * half_u + j;
        const uint32_t qw0 = __shfl_sync(0xffffffffu, q_raw0, base_lane | j);
        const uint32_t qw1 = __shfl_sync(0xffffffffu, q_raw1, base_lane | j);
        PRAGMA_UNROLL
        for (uint32_t hg = 0u; hg < 2u; hg++) {
          const uint32_t sh = 16u * hg + 4u * q;
          uint32_t a[4];
          q10_detail::decode_q10_bits4_f16((qw0 >> sh) & 0xFu, a[0], a[2]);
          q10_detail::decode_q10_bits4_f16((qw1 >> sh) & 0xFu, a[1], a[3]);
          mma(a, 2u * G + hg, p_half);
        }
      }
      const float d0 = __half2float(
          __ushort_as_half(static_cast<unsigned short>(half_u ? (hdr.dp0 >> 16) : (hdr.dp0 & 0xFFFFu))));
      const float d1 = __half2float(
          __ushort_as_half(static_cast<unsigned short>(half_u ? (hdr.dp1 >> 16) : (hdr.dp1 & 0xFFFFu))));
      fold_scale_m0(d0, d1, q, live, s_pow2, p_half, y_acc);
    }
  }

  static constexpr bool kHasPrefillBf16 = true;
  static constexpr bool kPrefillQtrSharesHalf = true;
  struct PrefillHdr {
    uint32_t dp0, dp1;
  };
  struct PrefillQtr {
    uint32_t q_raw0, q_raw1;
  };
  CUDA_INLINE static PrefillHdr hoist_prefill_hdr(
      const uint32_t *chunk_ptr, const half *d_ptr, uint32_t r0, uint32_t lane) {
    const HdrM0 h = hoist_hdr_m0(chunk_ptr, d_ptr, r0, lane);
    return {h.dp0, h.dp1};
  }
  CUDA_INLINE static PrefillQtr load_prefill_qtr(
      const uint32_t *chunk_ptr, const half *, uint32_t r0, uint32_t lane,
      const PrefillHdr &, uint32_t qk) {
    const uint32_t half_u = qk >> 1;
    return {ld_nc_na_u32(chunk_ptr + half_u * 512u + 4u * r0 + lane),
            ld_nc_na_u32(chunk_ptr + half_u * 512u + 4u * (r0 + 8u) + lane)};
  }
  template <uint32_t kCopies>
  CUDA_INLINE static void decode_k16_bf16(
      const PrefillQtr &qtr, const uint8_t *, uint32_t, uint32_t lane,
      const PrefillHdr &hdr, uint32_t qk, uint32_t ks_in, uint32_t (&a)[4]) {
    const uint32_t g = lane >> 2, q = lane & 3u, base_lane = g << 2;
    const uint32_t half_u = qk >> 1;
    const uint32_t j = 2u * (qk & 1u) + (ks_in >> 1);
    const uint32_t hg = ks_in & 1u;
    const uint32_t qw0 = __shfl_sync(0xffffffffu, qtr.q_raw0, base_lane | j);
    const uint32_t qw1 = __shfl_sync(0xffffffffu, qtr.q_raw1, base_lane | j);
    const uint32_t d2_0 = q10_detail::fp16_bits_to_bf16x2(half_u ? (hdr.dp0 >> 16) : hdr.dp0);
    const uint32_t d2_1 = q10_detail::fp16_bits_to_bf16x2(half_u ? (hdr.dp1 >> 16) : hdr.dp1);
    const uint32_t sh = 16u * hg + 4u * q;
    q10_detail::decode_q10_bits4_bf16((qw0 >> sh) & 0xFu, d2_0, a[0], a[2]);
    q10_detail::decode_q10_bits4_bf16((qw1 >> sh) & 0xFu, d2_1, a[1], a[3]);
  }

  template <uint32_t kCopies, uint32_t kT, class MmaM2>
  CUDA_INLINE static void accumulate_m2(
      const uint32_t *, const half *, const uint8_t *, uint32_t,
      uint32_t, uint32_t, uint32_t live,
      const HdrM2 &hdr,
      const float (*)[1u], const float *s_pow2,
      MmaM2 &&mma, float (&y_acc)[4]) {
    PRAGMA_UNROLL
    for (uint32_t half_u = 0u; half_u < 2u; half_u++) {
      float p_half[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      const uint4 qv = hdr.qv[half_u];
      const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
      PRAGMA_UNROLL
      for (uint32_t j = 0u; j < 4u; j++) {
        const uint32_t G = 4u * half_u + j;
        PRAGMA_UNROLL
        for (uint32_t k4 = 0u; k4 < 8u; k4++) {
          uint32_t a0 = 0u, a2 = 0u;
          q10_detail::decode_q10_bits4_f16((qw[j] >> (4u * k4)) & 0xFu, a0, a2);
          mma(a0, a2, 8u * G + k4, p_half);
        }
      }
      const float d = __half2float(
          __ushort_as_half(static_cast<unsigned short>(half_u ? (hdr.dp >> 16) : (hdr.dp & 0xFFFFu))));
      fold_scale_m2(d, live, s_pow2, p_half, y_acc);
    }
  }
};

}  // namespace sm120_unified
