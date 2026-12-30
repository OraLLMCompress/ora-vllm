#pragma once

// Format-Agnostic INT8 IMMA Prefill Adapter Traits (all 16 GGUF exact_wire formats, SM80..SM121
// excluding SM10x/SM11x).
//
// Zero edits to any existing traits_*.cuh header: every PrefillI8Trait<Trait> reuses the existing
// Trait::PrefillHdr, Trait::PrefillQtr, Trait::hoist_prefill_hdr, and Trait::load_prefill_qtr
// verbatim so all MoE and exact-BF16 dense cubins stay 100% bit-identical.
//
// Decoding contracts (zero additional weight requantization error vs FP32 GGUF reference):
//   - 12 group-32 formats (kGroup32 = true -> 1x m16n8k32.s32.s8.s8.s32 per 32-element group):
//       IQ3_S, IQ2_XXS, IQ3_XXS, IQ1_S, Q2_K, Q3_K, Q4_K, Q5_K, IQ4_NL, IQ4_XS, MXFP4
//     (Q2_K folds s*q in [0, 45] into s8; Q3_K folds -s*(q-4) in [-128, 124] with scale -d.)
//   - 4 group-16 formats (kGroup32 = false -> 2x m16n8k16.s32.s8.s8.s32 per 32-element group):
//       IQ2_XS, IQ2_S, IQ1_M, Q6_K
//     Folded in exact FP32 integer arithmetic (c = fmaf(float(p_hi), sc_hi, float(p_lo) * sc_lo);
//     acc = fmaf(c * d, da, acc)), avoiding half-rate INT32 IMAD contention with exact cancellation.
//   - Affine min-term formats (kSumMode != 0 -> Q4_K/Q5_K use kSumMode=1 float sum32; Q2_K uses
//     kSumMode=2 packed int16 lo16/hi16) use FMA-compensated fold_affine_f32_ef(ds, float(p), dm, sum)
//     for exact zero-weight cancellation and near-cancellation accuracy before multiplying by da.
//   - MXFP4 (kSafeMul3 = true) takes the warp-uniform (__all_sync) 1-FMUL + 1-FFMA fast path
//     when all lanes in the warp have normal E8M0 exponents e in [2, 235] and falls back to
//     per-row mxfp4_hoist_row_scale + fold_mxfp4_hoisted for extreme exponents (0 lmem).

#include <cuda_fp16.h>
#include <cstdint>

#include "common.cuh"
#include "format_trait.cuh"
#include "traits_iq1.cuh"
#include "traits_iq4_mxfp4.cuh"
#include "traits_kquant.cuh"
#include "traits_lattice.cuh"

namespace sm120_unified {

namespace i8_detail {

// Rounds 4 floats to the nearest integer (ties to even), clamps them to [-127, 127] and packs them, v0 in
// the low byte.
CUDA_INLINE uint32_t pack_s8x4_sym127(float v0, float v1, float v2, float v3) {
  int32_t p0 = 0, p1 = 0, p2 = 0, p3 = 0;
  asm("cvt.rni.s32.f32 %0, %1;" : "=r"(p0) : "f"(v0));
  asm("cvt.rni.s32.f32 %0, %1;" : "=r"(p1) : "f"(v1));
  asm("cvt.rni.s32.f32 %0, %1;" : "=r"(p2) : "f"(v2));
  asm("cvt.rni.s32.f32 %0, %1;" : "=r"(p3) : "f"(v3));
  p0 = max(-127, min(127, p0));
  p1 = max(-127, min(127, p1));
  p2 = max(-127, min(127, p2));
  p3 = max(-127, min(127, p3));
  uint32_t out = 0u;
  asm("{ .reg .b32 q;"
      "cvt.pack.sat.s8.s32.b32 q, %4, %3, 0;"
      "cvt.pack.sat.s8.s32.b32 %0, %2, %1, q; }"
      : "=r"(out)
      : "r"(p0), "r"(p1), "r"(p2), "r"(p3));
  return out;
}

// Branchless 2's-complement negation of 4 positive unsigned bytes in [1, 127] (never 0, so
// (pk ^ mask) + ones never carries across byte boundaries). All 5 GGUF lattice LUTs have
// strictly positive magnitudes: IQ2_* in [8, 43], IQ3_XXS in [4, 62], IQ3_S in [1, 15].
CUDA_INLINE uint32_t negate_pos_u8x4_by_nibble(uint32_t pk, uint32_t s4) {
  const uint32_t ones = ((s4 & 0xFu) * 0x00204081u) & 0x01010101u;
  const uint32_t mask = ones * 0xFFu;
  return (pk ^ mask) + ones;
}

// IQ3_S stores the 4 sign bits for weights {2q, 2q+1, 2q+2, 2q+3} at interleaved bits
// {i0, i0+16, i0+1, i0+17} of `sw`, where i0 = 8 * hg + 2 * q.
CUDA_INLINE uint32_t negate_pos_u8x4_iq3s(uint32_t pk, uint32_t sw, uint32_t i0) {
  const uint32_t t = sw >> i0;
  const uint32_t ones =
      (t & 1u) | ((t >> 8) & 0x100u) | ((t << 15) & 0x10000u) | ((t << 7) & 0x01000000u);
  const uint32_t mask = ones * 0xFFu;
  return (pk ^ mask) + ones;
}

// IQ1_S / IQ1_M: 4 packed 2-bit ternary codes in {0, 1, 2} -> 8*(t - 1) + (db ? -1 : +1)
// in {-9, -7, -1, +1, +7, +9} (exact signed int8; outer scale carries 0.125f).
CUDA_INLINE uint32_t decode_iq1_s8x4(uint32_t pk_byte, uint32_t db) {
  constexpr uint32_t kPos = 0x000901F9u;  // {-7, +1, +9, 0}
  constexpr uint32_t kNeg = 0x0007FFF7u;  // {-9, -1, +7, 0}
  const uint32_t sel =
      (pk_byte & 3u) | ((pk_byte & 0xCu) << 2) | ((pk_byte & 0x30u) << 4) | ((pk_byte & 0xC0u) << 6);
  return __byte_perm(db ? kNeg : kPos, 0u, sel);
}

// Q1_0: 4 bits in `b4` -> signed int8x4 in {-1, +1} (1 -> 0x01, 0 -> 0xFF, exact; outer scale = d_half).
CUDA_INLINE uint32_t decode_q10_bits4_s8(uint32_t b4) {
  const uint32_t ones = ((b4 & 0xFu) * 0x00204081u) & 0x01010101u;
  return 0x01010101u | ((ones ^ 0x01010101u) * 0xFEu);
}

// Q2_K: 4 unsigned 2-bit codes in 4 bytes (0x03030303 mask) * scale s in [0, 15] -> [0, 45] s8x4.
CUDA_INLINE uint32_t decode_q2k_s8x4(uint32_t q_bytes, uint32_t s) {
  const uint32_t sel = __byte_perm(q_bytes | (q_bytes >> 4), 0u, 0x4420u);
  return __byte_perm(s * 0x03020100u, 0u, sel);
}

// Q3_K: 4 unsigned 3-bit codes in 4 bytes (0x07070707) -> -s * (q - 4) in [-128, +124] s8x4
// (outer scale carries -d; -(-32)*(-4) = -128 fits signed int8 without overflow).
CUDA_INLINE uint32_t decode_q3k_s8x4(uint32_t q_bytes, int32_t s) {
  const uint32_t s1 = static_cast<uint32_t>(s) & 0xFFu;
  const uint32_t s2 = static_cast<uint32_t>(2 * s) & 0xFFu;
  const uint32_t s3 = static_cast<uint32_t>(3 * s) & 0xFFu;
  const uint32_t s4 = static_cast<uint32_t>(4 * s) & 0xFFu;
  const uint32_t n1 = static_cast<uint32_t>(-s) & 0xFFu;
  const uint32_t n2 = static_cast<uint32_t>(-2 * s) & 0xFFu;
  const uint32_t n3 = static_cast<uint32_t>(-3 * s) & 0xFFu;
  const uint32_t t_lo = s4 | (s3 << 8) | (s2 << 16) | (s1 << 24);
  const uint32_t t_hi = (n1 << 8) | (n2 << 16) | (n3 << 24);
  const uint32_t sel = __byte_perm(q_bytes | (q_bytes >> 4), 0u, 0x4420u);
  return __byte_perm(t_lo, t_hi, sel);
}

// IQ4_NL / IQ4_XS: 8 nibbles -> 2 exact signed int8x4 words (lo=[0..3], hi=[16..19]) in 8 PRMTs.
CUDA_INLINE void decode_iq4_s8x8(uint32_t q_word, uint32_t &lo_s8, uint32_t &hi_s8) {
  constexpr uint32_t K0 = 0xBFAD9881u;  // {-127, -104, -83, -65}
  constexpr uint32_t K1 = 0xF6EADDCFu;  // { -49,  -35, -22, -10}
  constexpr uint32_t K2 = 0x26190D01u;  // {   1,   13,  25,  38}
  constexpr uint32_t K3 = 0x71594535u;  // {  53,   69,  89, 113}
  uint32_t tb0 = 0u, tb1 = 0u;
  iq4_detail::byte_lut16x8(q_word, K0, K1, K2, K3, tb0, tb1);
  lo_s8 = __byte_perm(tb0, tb1, 0x6420u);
  hi_s8 = __byte_perm(tb0, tb1, 0x7531u);
}

// MXFP4: 8 E2M1 nibbles -> 2 * E2M1 in [-12, +12] signed int8x4 (outer scale carries 0.5f * e8m0).
CUDA_INLINE void decode_mxfp4_s8x8(uint32_t q_word, uint32_t &lo_s8, uint32_t &hi_s8) {
  constexpr uint32_t M0 = 0x03020100u;  // { 0,  1,  2,   3}
  constexpr uint32_t M1 = 0x0C080604u;  // { 4,  6,  8,  12}
  constexpr uint32_t M2 = 0xFDFEFF00u;  // { 0, -1, -2,  -3}
  constexpr uint32_t M3 = 0xF4F8FAFCu;  // {-4, -6, -8, -12}
  uint32_t tb0 = 0u, tb1 = 0u;
  iq4_detail::byte_lut16x8(q_word, M0, M1, M2, M3, tb0, tb1);
  lo_s8 = __byte_perm(tb0, tb1, 0x6420u);
  hi_s8 = __byte_perm(tb0, tb1, 0x7531u);
}

}  // namespace i8_detail

// Primary template (unspecialized -> static_assert failure if an unknown trait is passed).
template <class Trait>
struct PrefillI8Trait {
  static constexpr bool kSupported = false;
};

// =================================================================================================
// Group-32 INT8 IMMA Specializations (11 formats -> 1x m16n8k32 per 32-element group)
// =================================================================================================

// 1. IQ3_S
template <>
struct PrefillI8Trait<TraitIQ3S> {
  static constexpr bool kSupported = true;
  static constexpr bool kGroup32 = true;
  static constexpr uint32_t kSumMode = 0u;
  static constexpr bool kSafeMul3 = false;

  template <uint32_t kCopies>
  CUDA_INLINE static void decode_g32_i8(
      const TraitIQ3S::PrefillQtr &qtr, const uint8_t *table_ptr, uint32_t copy_off, uint32_t lane,
      const TraitIQ3S::PrefillHdr &hdr, uint32_t qk, uint32_t g_in,
      uint32_t (&a)[4], float &ds0, float &ds1,
      float &, float &, uint32_t &, uint32_t &, uint32_t &, uint32_t &) {
    constexpr uint32_t kShift = ReplicatedU32Table<512u, kCopies>::kShift;
    const uint32_t g = lane >> 2, q = lane & 3u, base_lane = g << 2;
    const uint32_t G = 2u * qk + g_in;
    const float d0 = __half2float(__ushort_as_half(static_cast<unsigned short>(hdr.hd_pair & 0xFFFFu)));
    const float d1 = __half2float(__ushort_as_half(static_cast<unsigned short>(hdr.hd_pair >> 16)));
    ds0 = d0 * static_cast<float>(1u + 2u * ((hdr.scw0 >> (4u * G)) & 0xFu));
    ds1 = d1 * static_cast<float>(1u + 2u * ((hdr.scw1 >> (4u * G)) & 0xFu));
    const uint32_t u_lo = (144u * qk) >> 7;
    const uint32_t wb = (72u * G) >> 5;
    const uint32_t loc = wb - 4u * u_lo;
    auto shfl_loc = [&](uint32_t qa, uint32_t qb, uint32_t l) -> uint32_t {
      return __shfl_sync(0xffffffffu, (l < 4u) ? qa : qb, base_lane | (l & 3u));
    };
    const uint32_t gw0_a = shfl_loc(qtr.qa0, qtr.qb0, loc + 0u);
    const uint32_t gw1_a = shfl_loc(qtr.qa0, qtr.qb0, loc + 1u);
    const uint32_t gw2_a = shfl_loc(qtr.qa0, qtr.qb0, loc + 2u);
    const uint32_t gw0_b = shfl_loc(qtr.qa1, qtr.qb1, loc + 0u);
    const uint32_t gw1_b = shfl_loc(qtr.qa1, qtr.qb1, loc + 1u);
    const uint32_t gw2_b = shfl_loc(qtr.qa1, qtr.qb1, loc + 2u);
    const uint32_t sw_lane = ((qk == 0u || qk == 2u) ? 2u : 0u) + g_in;
    const uint32_t sw0 = __shfl_sync(0xffffffffu, qtr.s0, base_lane | sw_lane);
    const uint32_t sw1 = __shfl_sync(0xffffffffu, qtr.s1, base_lane | sw_lane);
    auto dec_half = [&](uint32_t hg, uint32_t &out0, uint32_t &out1) {
      const uint32_t rel_bit = (72u * G + 36u * hg - 32u * wb) + 9u * q;
      const uint32_t rw = rel_bit >> 5, rb = rel_bit & 31u;
      const uint32_t lo_a = (rw == 0u) ? gw0_a : ((rw == 1u) ? gw1_a : gw2_a);
      const uint32_t hi_a = (rw == 0u) ? gw1_a : gw2_a;
      const uint32_t lo_b = (rw == 0u) ? gw0_b : ((rw == 1u) ? gw1_b : gw2_b);
      const uint32_t hi_b = (rw == 0u) ? gw1_b : gw2_b;
      const uint32_t off0 = (__funnelshift_r(lo_a, hi_a, rb) & 0x1FFu) << kShift;
      const uint32_t off1 = (__funnelshift_r(lo_b, hi_b, rb) & 0x1FFu) << kShift;
      const uint32_t pk0 = (kCopies == 0u)
          ? __ldg(reinterpret_cast<const uint32_t *>(table_ptr + off0))
          : *reinterpret_cast<const uint32_t *>(table_ptr + (off0 | copy_off));
      const uint32_t pk1 = (kCopies == 0u)
          ? __ldg(reinterpret_cast<const uint32_t *>(table_ptr + off1))
          : *reinterpret_cast<const uint32_t *>(table_ptr + (off1 | copy_off));
      const uint32_t i0 = 8u * hg + 2u * q;
      out0 = i8_detail::negate_pos_u8x4_iq3s(pk0, sw0, i0);
      out1 = i8_detail::negate_pos_u8x4_iq3s(pk1, sw1, i0);
    };
    dec_half(0u, a[0], a[1]);
    dec_half(1u, a[2], a[3]);
  }
};

// 2. IQ2_XXS
template <>
struct PrefillI8Trait<TraitIQ2XXS> {
  static constexpr bool kSupported = true;
  static constexpr bool kGroup32 = true;
  static constexpr uint32_t kSumMode = 0u;
  static constexpr bool kSafeMul3 = false;

  template <uint32_t kCopies>
  CUDA_INLINE static void decode_g32_i8(
      const TraitIQ2XXS::PrefillQtr &qtr, const uint8_t *table_ptr, uint32_t copy_off, uint32_t lane,
      const TraitIQ2XXS::PrefillHdr &hdr, uint32_t, uint32_t g_in,
      uint32_t (&a)[4], float &ds0, float &ds1,
      float &, float &, uint32_t &, uint32_t &, uint32_t &, uint32_t &) {
    const uint32_t g = lane >> 2, q = lane & 3u, base_lane = g << 2;
    const uint32_t half8 = q & 1u, sgn_sh = 4u * half8;
    const uint32_t u0_0 = __shfl_sync(0xffffffffu, qtr.raw0, base_lane | (2u * g_in + 0u));
    const uint32_t u1_0 = __shfl_sync(0xffffffffu, qtr.raw0, base_lane | (2u * g_in + 1u));
    const uint32_t u0_1 = __shfl_sync(0xffffffffu, qtr.raw1, base_lane | (2u * g_in + 0u));
    const uint32_t u1_1 = __shfl_sync(0xffffffffu, qtr.raw1, base_lane | (2u * g_in + 1u));
    ds0 = hdr.d0 * static_cast<float>(2u * ((u1_0 >> 28) & 0xFu) + 1u);
    ds1 = hdr.d1 * static_cast<float>(2u * ((u1_1 >> 28) & 0xFu) + 1u);
    auto dec_half = [&](uint32_t hg, uint32_t &out0, uint32_t &out1) {
      const uint32_t sub = 2u * hg + (q >> 1);
      const uint32_t pk0 = ReplicatedU64Table<256u, kCopies>::lookup_half(
          table_ptr, (u0_0 >> (8u * sub)) & 0xFFu, half8, copy_off);
      const uint32_t pk1 = ReplicatedU64Table<256u, kCopies>::lookup_half(
          table_ptr, (u0_1 >> (8u * sub)) & 0xFFu, half8, copy_off);
      const uint32_t m0 = lattice_detail::restore_ksigns((u1_0 >> (7u * sub)) & 0x7Fu) >> sgn_sh;
      const uint32_t m1 = lattice_detail::restore_ksigns((u1_1 >> (7u * sub)) & 0x7Fu) >> sgn_sh;
      out0 = i8_detail::negate_pos_u8x4_by_nibble(pk0, m0);
      out1 = i8_detail::negate_pos_u8x4_by_nibble(pk1, m1);
    };
    dec_half(0u, a[0], a[1]);
    dec_half(1u, a[2], a[3]);
  }
};

// 3. IQ3_XXS
template <>
struct PrefillI8Trait<TraitIQ3XXS> {
  static constexpr bool kSupported = true;
  static constexpr bool kGroup32 = true;
  static constexpr uint32_t kSumMode = 0u;
  static constexpr bool kSafeMul3 = false;

  template <uint32_t kCopies>
  CUDA_INLINE static void decode_g32_i8(
      const TraitIQ3XXS::PrefillQtr &qtr, const uint8_t *table_ptr, uint32_t copy_off, uint32_t lane,
      const TraitIQ3XXS::PrefillHdr &hdr, uint32_t qk, uint32_t g_in,
      uint32_t (&a)[4], float &ds0, float &ds1,
      float &, float &, uint32_t &, uint32_t &, uint32_t &, uint32_t &) {
    const uint32_t g = lane >> 2, q = lane & 3u, base_lane = g << 2;
    const uint32_t G = 2u * qk + g_in;
    const uint32_t sc_src0 = (qk < 2u) ? hdr.sc0_lo : hdr.sc0_hi;
    const uint32_t sc_src1 = (qk < 2u) ? hdr.sc1_lo : hdr.sc1_hi;
    const uint32_t sc0 = __shfl_sync(0xffffffffu, sc_src0, base_lane | (G & 3u));
    const uint32_t sc1 = __shfl_sync(0xffffffffu, sc_src1, base_lane | (G & 3u));
    ds0 = hdr.d0 * static_cast<float>(2u * ((sc0 >> 28) & 0xFu) + 1u);
    ds1 = hdr.d1 * static_cast<float>(2u * ((sc1 >> 28) & 0xFu) + 1u);
    const uint32_t sgn_half_sh = 4u * (q & 1u);
    auto dec_half = [&](uint32_t hg, uint32_t &out0, uint32_t &out1) {
      const uint32_t ks_in = 2u * g_in + hg;
      const uint32_t qw0 = __shfl_sync(0xffffffffu, qtr.q_raw0, base_lane | ks_in);
      const uint32_t qw1 = __shfl_sync(0xffffffffu, qtr.q_raw1, base_lane | ks_in);
      const uint32_t pk0 = ReplicatedU32Table<256u, kCopies>::lookup(
          table_ptr, (qw0 >> (8u * q)) & 0xFFu, copy_off);
      const uint32_t pk1 = ReplicatedU32Table<256u, kCopies>::lookup(
          table_ptr, (qw1 >> (8u * q)) & 0xFFu, copy_off);
      const uint32_t s_chunk = 2u * hg + (q >> 1);
      const uint32_t s4_0 = lattice_detail::restore_ksigns((sc0 >> (7u * s_chunk)) & 0x7Fu) >> sgn_half_sh;
      const uint32_t s4_1 = lattice_detail::restore_ksigns((sc1 >> (7u * s_chunk)) & 0x7Fu) >> sgn_half_sh;
      out0 = i8_detail::negate_pos_u8x4_by_nibble(pk0, s4_0);
      out1 = i8_detail::negate_pos_u8x4_by_nibble(pk1, s4_1);
    };
    dec_half(0u, a[0], a[1]);
    dec_half(1u, a[2], a[3]);
  }
};

// 4. IQ1_S
template <>
struct PrefillI8Trait<TraitIQ1S> {
  static constexpr bool kSupported = true;
  static constexpr bool kGroup32 = true;
  static constexpr uint32_t kSumMode = 0u;
  static constexpr bool kSafeMul3 = false;

  template <uint32_t kCopies>
  CUDA_INLINE static void decode_g32_i8(
      const TraitIQ1S::PrefillQtr &qtr, const uint8_t *table_ptr, uint32_t copy_off, uint32_t lane,
      const TraitIQ1S::PrefillHdr &hdr, uint32_t qk, uint32_t g_in,
      uint32_t (&a)[4], float &ds0, float &ds1,
      float &, float &, uint32_t &, uint32_t &, uint32_t &, uint32_t &) {
    const uint32_t g = lane >> 2, q = lane & 3u, base_lane = g << 2;
    const uint32_t G = 2u * qk + g_in;
    const uint32_t half8 = q & 1u;
    const uint32_t qw0 = __shfl_sync(0xffffffffu, qtr.q_raw0, base_lane | (G & 3u));
    const uint32_t qw1 = __shfl_sync(0xffffffffu, qtr.q_raw1, base_lane | (G & 3u));
    const uint32_t qhp0 = __shfl_sync(0xffffffffu, hdr.qh0, base_lane | (G >> 1));
    const uint32_t qhp1 = __shfl_sync(0xffffffffu, hdr.qh1, base_lane | (G >> 1));
    const uint32_t qh16_0 = (G & 1u) ? (qhp0 >> 16) : (qhp0 & 0xFFFFu);
    const uint32_t qh16_1 = (G & 1u) ? (qhp1 >> 16) : (qhp1 & 0xFFFFu);
    ds0 = (0.125f * hdr.d0) * static_cast<float>(2u * ((qh16_0 >> 12) & 7u) + 1u);
    ds1 = (0.125f * hdr.d1) * static_cast<float>(2u * ((qh16_1 >> 12) & 7u) + 1u);
    const uint32_t db0 = (qh16_0 >> 15) & 1u;
    const uint32_t db1 = (qh16_1 >> 15) & 1u;
    auto dec_half = [&](uint32_t hg, uint32_t &out0, uint32_t &out1) {
      const uint32_t sub = 2u * hg + (q >> 1);
      const uint32_t idx0 = ((qw0 >> (8u * sub)) & 0xFFu) | (((qh16_0 >> (3u * sub)) & 7u) << 8);
      const uint32_t idx1 = ((qw1 >> (8u * sub)) & 0xFFu) | (((qh16_1 >> (3u * sub)) & 7u) << 8);
      const uint32_t pk0 = ReplicatedU16Table<2048u, kCopies>::lookup_half(
          table_ptr, idx0, half8, copy_off);
      const uint32_t pk1 = ReplicatedU16Table<2048u, kCopies>::lookup_half(
          table_ptr, idx1, half8, copy_off);
      out0 = i8_detail::decode_iq1_s8x4(pk0, db0);
      out1 = i8_detail::decode_iq1_s8x4(pk1, db1);
    };
    dec_half(0u, a[0], a[1]);
    dec_half(1u, a[2], a[3]);
  }
};

// 5. Q2_K (single k32 IMMA via s*q in [0, 45]; per-16 integer min-sum via kSumMode=2)
template <>
struct PrefillI8Trait<TraitQ2K> {
  static constexpr bool kSupported = true;
  static constexpr bool kGroup32 = true;
  static constexpr uint32_t kSumMode = 2u;  // packed int16 (s_lo, s_hi)
  static constexpr bool kSafeMul3 = false;

  template <uint32_t kCopies>
  CUDA_INLINE static void decode_g32_i8(
      const TraitQ2K::PrefillQtr &qtr, const uint8_t *, uint32_t, uint32_t,
      const TraitQ2K::PrefillHdr &hdr, uint32_t qk, uint32_t g_in,
      uint32_t (&a)[4], float &ds0, float &ds1,
      float &dm0, float &dm1,
      uint32_t &m0_lo, uint32_t &m0_hi, uint32_t &m1_lo, uint32_t &m1_hi) {
    const uint32_t sub = 2u * (qk & 1u) + g_in;
    const uint32_t bit_sh = 2u * sub;
    const uint32_t scw0_q =
        (qk == 0u) ? hdr.scw0[0] : ((qk == 1u) ? hdr.scw0[1] : ((qk == 2u) ? hdr.scw0[2] : hdr.scw0[3]));
    const uint32_t scw1_q =
        (qk == 0u) ? hdr.scw1[0] : ((qk == 1u) ? hdr.scw1[1] : ((qk == 2u) ? hdr.scw1[2] : hdr.scw1[3]));
    const uint32_t b0_lo = (scw0_q >> (8u * (2u * g_in + 0u))) & 0xFFu;
    const uint32_t b0_hi = (scw0_q >> (8u * (2u * g_in + 1u))) & 0xFFu;
    const uint32_t b1_lo = (scw1_q >> (8u * (2u * g_in + 0u))) & 0xFFu;
    const uint32_t b1_hi = (scw1_q >> (8u * (2u * g_in + 1u))) & 0xFFu;
    ds0 = hdr.d0;
    ds1 = hdr.d1;
    // TraitQ2K::PrefillHdr stores ndm = -dmin; restore positive dmin for exact cancellation.
    dm0 = -hdr.ndm0;
    dm1 = -hdr.ndm1;
    m0_lo = b0_lo >> 4;
    m0_hi = b0_hi >> 4;
    m1_lo = b1_lo >> 4;
    m1_hi = b1_hi >> 4;
    a[0] = i8_detail::decode_q2k_s8x4((qtr.qs0[0] >> bit_sh) & 0x03030303u, b0_lo & 0xFu);
    a[1] = i8_detail::decode_q2k_s8x4((qtr.qs1[0] >> bit_sh) & 0x03030303u, b1_lo & 0xFu);
    a[2] = i8_detail::decode_q2k_s8x4((qtr.qs0[1] >> bit_sh) & 0x03030303u, b0_hi & 0xFu);
    a[3] = i8_detail::decode_q2k_s8x4((qtr.qs1[1] >> bit_sh) & 0x03030303u, b1_hi & 0xFu);
  }
};

// 6. Q3_K (single k32 IMMA via -s*(q-4) in [-128, +124] with outer scale -d)
template <>
struct PrefillI8Trait<TraitQ3K> {
  static constexpr bool kSupported = true;
  static constexpr bool kGroup32 = true;
  static constexpr uint32_t kSumMode = 0u;
  static constexpr bool kSafeMul3 = false;

  template <uint32_t kCopies>
  CUDA_INLINE static void decode_g32_i8(
      const TraitQ3K::PrefillQtr &qtr, const uint8_t *, uint32_t, uint32_t,
      const TraitQ3K::PrefillHdr &hdr, uint32_t qk, uint32_t g_in,
      uint32_t (&a)[4], float &ds0, float &ds1,
      float &, float &, uint32_t &, uint32_t &, uint32_t &, uint32_t &) {
    const uint32_t grp = 2u * qk + g_in;
    const uint32_t bit_sh = 2u * (grp & 3u);
    ds0 = -hdr.d0;
    ds1 = -hdr.d1;
    const int32_t s0_lo = static_cast<int32_t>((qtr.sc4_0 >> (8u * (2u * g_in + 0u))) & 0xFFu) - 32;
    const int32_t s0_hi = static_cast<int32_t>((qtr.sc4_0 >> (8u * (2u * g_in + 1u))) & 0xFFu) - 32;
    const int32_t s1_lo = static_cast<int32_t>((qtr.sc4_1 >> (8u * (2u * g_in + 0u))) & 0xFFu) - 32;
    const int32_t s1_hi = static_cast<int32_t>((qtr.sc4_1 >> (8u * (2u * g_in + 1u))) & 0xFFu) - 32;
    const uint32_t x0_lo = ((qtr.qs0[0] >> bit_sh) & 0x03030303u) | (((hdr.hm0[0] >> grp) & 0x01010101u) << 2);
    const uint32_t x0_hi = ((qtr.qs0[1] >> bit_sh) & 0x03030303u) | (((hdr.hm0[1] >> grp) & 0x01010101u) << 2);
    const uint32_t x1_lo = ((qtr.qs1[0] >> bit_sh) & 0x03030303u) | (((hdr.hm1[0] >> grp) & 0x01010101u) << 2);
    const uint32_t x1_hi = ((qtr.qs1[1] >> bit_sh) & 0x03030303u) | (((hdr.hm1[1] >> grp) & 0x01010101u) << 2);
    a[0] = i8_detail::decode_q3k_s8x4(x0_lo, s0_lo);
    a[1] = i8_detail::decode_q3k_s8x4(x1_lo, s1_lo);
    a[2] = i8_detail::decode_q3k_s8x4(x0_hi, s0_hi);
    a[3] = i8_detail::decode_q3k_s8x4(x1_hi, s1_hi);
  }
};

// 7. Q4_K (exact group-32 affine min-sum via kSumMode=1 float sum32)
template <>
struct PrefillI8Trait<TraitQ4K> {
  static constexpr bool kSupported = true;
  static constexpr bool kGroup32 = true;
  static constexpr uint32_t kSumMode = 1u;  // precomputed float(sum32)
  static constexpr bool kSafeMul3 = false;

  template <uint32_t kCopies>
  CUDA_INLINE static void decode_g32_i8(
      const TraitQ4K::PrefillQtr &qtr, const uint8_t *, uint32_t, uint32_t,
      const TraitQ4K::PrefillHdr &hdr, uint32_t qk, uint32_t g_in,
      uint32_t (&a)[4], float &ds0, float &ds1,
      float &dm0, float &dm1,
      uint32_t &, uint32_t &, uint32_t &, uint32_t &) {
    const uint32_t grp = 2u * qk + g_in;
    const uint32_t sh = 8u * (grp & 3u);
    const uint32_t sc0 = (((grp < 4u) ? hdr.s0_lo : hdr.s0_hi) >> sh) & 0xFFu;
    const uint32_t m0 = (((grp < 4u) ? hdr.m0_lo : hdr.m0_hi) >> sh) & 0xFFu;
    const uint32_t sc1 = (((grp < 4u) ? hdr.s1_lo : hdr.s1_hi) >> sh) & 0xFFu;
    const uint32_t m1 = (((grp < 4u) ? hdr.m1_lo : hdr.m1_hi) >> sh) & 0xFFu;
    ds0 = hdr.d0 * static_cast<float>(sc0);
    ds1 = hdr.d1 * static_cast<float>(sc1);
    dm0 = (-hdr.ndm0) * static_cast<float>(m0);
    dm1 = (-hdr.ndm1) * static_cast<float>(m1);
    const uint32_t nib_sh = 4u * g_in;
    a[0] = (qtr.x0[0] >> nib_sh) & 0x0F0F0F0Fu;
    a[1] = (qtr.x1[0] >> nib_sh) & 0x0F0F0F0Fu;
    a[2] = (qtr.x0[1] >> nib_sh) & 0x0F0F0F0Fu;
    a[3] = (qtr.x1[1] >> nib_sh) & 0x0F0F0F0Fu;
  }
};

// 8. Q5_K (exact group-32 affine min-sum via kSumMode=1 float sum32)
template <>
struct PrefillI8Trait<TraitQ5K> {
  static constexpr bool kSupported = true;
  static constexpr bool kGroup32 = true;
  static constexpr uint32_t kSumMode = 1u;  // precomputed float(sum32)
  static constexpr bool kSafeMul3 = false;

  template <uint32_t kCopies>
  CUDA_INLINE static void decode_g32_i8(
      const TraitQ5K::PrefillQtr &qtr, const uint8_t *, uint32_t, uint32_t lane,
      const TraitQ5K::PrefillHdr &hdr, uint32_t qk, uint32_t g_in,
      uint32_t (&a)[4], float &ds0, float &ds1,
      float &dm0, float &dm1,
      uint32_t &, uint32_t &, uint32_t &, uint32_t &) {
    const uint32_t qbase = lane & ~3u;
    const uint32_t grp = 2u * qk + g_in;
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
    const float dmin0 = __half2float(__ushort_as_half(static_cast<unsigned short>(dd0 >> 16)));
    const float d1 = __half2float(__ushort_as_half(static_cast<unsigned short>(dd1 & 0xFFFFu)));
    const float dmin1 = __half2float(__ushort_as_half(static_cast<unsigned short>(dd1 >> 16)));
    const uint32_t sc0 = (grp < 4u) ? q4k_f16::scales_lo(sw0) : q4k_f16::scales_hi(sw0);
    const uint32_t mn_w0 = (grp < 4u) ? q4k_f16::mins_lo(sw0) : q4k_f16::mins_hi(sw0);
    const uint32_t sc1 = (grp < 4u) ? q4k_f16::scales_lo(sw1) : q4k_f16::scales_hi(sw1);
    const uint32_t mn_w1 = (grp < 4u) ? q4k_f16::mins_lo(sw1) : q4k_f16::mins_hi(sw1);
    ds0 = d0 * static_cast<float>((sc0 >> sh) & 0xFFu);
    ds1 = d1 * static_cast<float>((sc1 >> sh) & 0xFFu);
    dm0 = dmin0 * static_cast<float>((mn_w0 >> sh) & 0xFFu);
    dm1 = dmin1 * static_cast<float>((mn_w1 >> sh) & 0xFFu);
    const uint32_t nib_sh = 4u * g_in;
    a[0] = ((qtr.x0[0] >> nib_sh) & 0x0F0F0F0Fu) | (((hdr.qh0[0] >> grp) & 0x01010101u) << 4);
    a[1] = ((qtr.x1[0] >> nib_sh) & 0x0F0F0F0Fu) | (((hdr.qh1[0] >> grp) & 0x01010101u) << 4);
    a[2] = ((qtr.x0[1] >> nib_sh) & 0x0F0F0F0Fu) | (((hdr.qh0[1] >> grp) & 0x01010101u) << 4);
    a[3] = ((qtr.x1[1] >> nib_sh) & 0x0F0F0F0Fu) | (((hdr.qh1[1] >> grp) & 0x01010101u) << 4);
  }
};

// 9. IQ4_NL
template <>
struct PrefillI8Trait<TraitIQ4NL> {
  static constexpr bool kSupported = true;
  static constexpr bool kGroup32 = true;
  static constexpr uint32_t kSumMode = 0u;
  static constexpr bool kSafeMul3 = false;

  template <uint32_t kCopies>
  CUDA_INLINE static void decode_g32_i8(
      const TraitIQ4NL::PrefillQtr &qtr, const uint8_t *, uint32_t, uint32_t lane,
      const TraitIQ4NL::PrefillHdr &hdr, uint32_t qk, uint32_t g_in,
      uint32_t (&a)[4], float &ds0, float &ds1,
      float &, float &, uint32_t &, uint32_t &, uint32_t &, uint32_t &) {
    const uint32_t base_lane = lane & ~3u;
    const uint32_t G = 2u * qk + g_in;
    const uint32_t dp0 = __shfl_sync(0xffffffffu, hdr.d_pair0, base_lane | (G >> 1));
    const uint32_t dp1 = __shfl_sync(0xffffffffu, hdr.d_pair1, base_lane | (G >> 1));
    ds0 = __half2float(__ushort_as_half(static_cast<unsigned short>((G & 1u) ? (dp0 >> 16) : (dp0 & 0xFFFFu))));
    ds1 = __half2float(__ushort_as_half(static_cast<unsigned short>((G & 1u) ? (dp1 >> 16) : (dp1 & 0xFFFFu))));
    i8_detail::decode_iq4_s8x8((g_in == 0u) ? qtr.q0[0] : qtr.q0[1], a[0], a[2]);
    i8_detail::decode_iq4_s8x8((g_in == 0u) ? qtr.q1[0] : qtr.q1[1], a[1], a[3]);
  }
};

// 10. IQ4_XS
template <>
struct PrefillI8Trait<TraitIQ4XS> {
  static constexpr bool kSupported = true;
  static constexpr bool kGroup32 = true;
  static constexpr uint32_t kSumMode = 0u;
  static constexpr bool kSafeMul3 = false;

  template <uint32_t kCopies>
  CUDA_INLINE static void decode_g32_i8(
      const TraitIQ4XS::PrefillQtr &qtr, const uint8_t *, uint32_t, uint32_t,
      const TraitIQ4XS::PrefillHdr &hdr, uint32_t qk, uint32_t g_in,
      uint32_t (&a)[4], float &ds0, float &ds1,
      float &, float &, uint32_t &, uint32_t &, uint32_t &, uint32_t &) {
    const uint32_t G = 2u * qk + g_in;
    const float d0 = __half2float(__ushort_as_half(static_cast<unsigned short>(hdr.t0_a & 0xFFFFu)));
    const float d1 = __half2float(__ushort_as_half(static_cast<unsigned short>(hdr.t0_b & 0xFFFFu)));
    ds0 = d0 * TraitIQ4XS::extract_ls(hdr.t0_a, hdr.t1_a, G);
    ds1 = d1 * TraitIQ4XS::extract_ls(hdr.t0_b, hdr.t1_b, G);
    i8_detail::decode_iq4_s8x8((g_in == 0u) ? qtr.q0[0] : qtr.q0[1], a[0], a[2]);
    i8_detail::decode_iq4_s8x8((g_in == 0u) ? qtr.q1[0] : qtr.q1[1], a[1], a[3]);
  }
};

// 11. MXFP4 (kSafeMul3 = true -> returns raw E8M0 exponents e0, e1 in m0_lo, m1_lo so normal
// exponents e in [2, 235] run the fast 1-FMUL + 1-FFMA path and extreme e take mxfp4_hoist_row_scale)
template <>
struct PrefillI8Trait<TraitMXFP4> {
  static constexpr bool kSupported = true;
  static constexpr bool kGroup32 = true;
  static constexpr uint32_t kSumMode = 0u;
  static constexpr bool kSafeMul3 = true;

  template <uint32_t kCopies>
  CUDA_INLINE static void decode_g32_i8(
      const TraitMXFP4::PrefillQtr &qtr, const uint8_t *, uint32_t, uint32_t,
      const TraitMXFP4::PrefillHdr &hdr, uint32_t qk, uint32_t g_in,
      uint32_t (&a)[4], float &ds0, float &ds1,
      float &, float &, uint32_t &e0_out, uint32_t &, uint32_t &e1_out, uint32_t &) {
    const uint32_t G = 2u * qk + g_in;
    const uint32_t ew0 = (G < 4u) ? hdr.e0_lo : hdr.e0_hi;
    const uint32_t ew1 = (G < 4u) ? hdr.e1_lo : hdr.e1_hi;
    e0_out = (ew0 >> (8u * (G & 3u))) & 0xFFu;
    e1_out = (ew1 >> (8u * (G & 3u))) & 0xFFu;
    ds0 = 0.5f * iq4_detail::e8m0_to_f32(e0_out);
    ds1 = 0.5f * iq4_detail::e8m0_to_f32(e1_out);
    i8_detail::decode_mxfp4_s8x8((g_in == 0u) ? qtr.q0[0] : qtr.q0[1], a[0], a[2]);
    i8_detail::decode_mxfp4_s8x8((g_in == 0u) ? qtr.q1[0] : qtr.q1[1], a[1], a[3]);
  }
};

// 12. Q1_0 (binary +/-1 signed int8, group-128 FP16 scale)
template <>
struct PrefillI8Trait<TraitQ1_0> {
  static constexpr bool kSupported = true;
  static constexpr bool kGroup32 = true;
  static constexpr uint32_t kSumMode = 0u;
  static constexpr bool kSafeMul3 = false;

  template <uint32_t kCopies>
  CUDA_INLINE static void decode_g32_i8(
      const TraitQ1_0::PrefillQtr &qtr, const uint8_t *, uint32_t, uint32_t lane,
      const TraitQ1_0::PrefillHdr &hdr, uint32_t qk, uint32_t g_in,
      uint32_t (&a)[4], float &ds0, float &ds1,
      float &, float &, uint32_t &, uint32_t &, uint32_t &, uint32_t &) {
    const uint32_t g = lane >> 2, q = lane & 3u, base_lane = g << 2;
    const uint32_t half_u = qk >> 1;
    const uint32_t j = 2u * (qk & 1u) + g_in;
    const uint32_t qw0 = __shfl_sync(0xffffffffu, qtr.q_raw0, base_lane | j);
    const uint32_t qw1 = __shfl_sync(0xffffffffu, qtr.q_raw1, base_lane | j);
    ds0 = __half2float(
        __ushort_as_half(static_cast<unsigned short>(half_u ? (hdr.dp0 >> 16) : (hdr.dp0 & 0xFFFFu))));
    ds1 = __half2float(
        __ushort_as_half(static_cast<unsigned short>(half_u ? (hdr.dp1 >> 16) : (hdr.dp1 & 0xFFFFu))));
    const uint32_t sh = 4u * q;
    a[0] = i8_detail::decode_q10_bits4_s8((qw0 >> sh) & 0xFu);
    a[1] = i8_detail::decode_q10_bits4_s8((qw1 >> sh) & 0xFu);
    a[2] = i8_detail::decode_q10_bits4_s8((qw0 >> (16u + sh)) & 0xFu);
    a[3] = i8_detail::decode_q10_bits4_s8((qw1 >> (16u + sh)) & 0xFu);
  }
};

// =================================================================================================
// Group-16 INT8 IMMA Specializations (4 formats -> 2x m16n8k16 + exact integer-scale FP32 fold)
// =================================================================================================

// 12. IQ2_XS (sc in {1,3,...,31}; superblock d + integer sub-scales for exact cancellation)
template <>
struct PrefillI8Trait<TraitIQ2XS> {
  static constexpr bool kSupported = true;
  static constexpr bool kGroup32 = false;
  static constexpr uint32_t kSumMode = 0u;
  static constexpr bool kSafeMul3 = false;

  template <uint32_t kCopies>
  CUDA_INLINE static void decode_g16_pair_i8(
      const TraitIQ2XS::PrefillQtr &qtr, const uint8_t *table_ptr, uint32_t copy_off, uint32_t lane,
      const TraitIQ2XS::PrefillHdr &hdr, uint32_t qk, uint32_t g_in,
      uint32_t (&a_lo)[2], uint32_t (&a_hi)[2],
      float &d0, float &d1, float &sc0_lo, float &sc1_lo, float &sc0_hi, float &sc1_hi) {
    const uint32_t g = lane >> 2, q = lane & 3u, base_lane = g << 2;
    const uint32_t sub_hi = q >> 1, half8 = q & 1u, sgn_sh = 4u * half8;
    const uint32_t sc0 = (qk < 2u) ? hdr.sc0_lo : hdr.sc0_hi;
    const uint32_t sc1 = (qk < 2u) ? hdr.sc1_lo : hdr.sc1_hi;
    d0 = hdr.d0;
    d1 = hdr.d1;
    auto dec_one = [&](uint32_t hg, uint32_t (&a)[2], float &s0, float &s1) {
      const uint32_t ks_in = 2u * g_in + hg;
      const uint32_t ks = 4u * qk + ks_in;
      const uint32_t w0 = __shfl_sync(0xffffffffu, qtr.raw0, base_lane | ks_in);
      const uint32_t w1 = __shfl_sync(0xffffffffu, qtr.raw1, base_lane | ks_in);
      const uint32_t sub0 = sub_hi ? (w0 >> 16) : (w0 & 0xFFFFu);
      const uint32_t sub1 = sub_hi ? (w1 >> 16) : (w1 & 0xFFFFu);
      const uint32_t pk0 = ReplicatedU64Table<512u, kCopies>::lookup_half(table_ptr, sub0 & 511u, half8, copy_off);
      const uint32_t pk1 = ReplicatedU64Table<512u, kCopies>::lookup_half(table_ptr, sub1 & 511u, half8, copy_off);
      const uint32_t m0 = lattice_detail::restore_ksigns((sub0 >> 9) & 0x7Fu) >> sgn_sh;
      const uint32_t m1 = lattice_detail::restore_ksigns((sub1 >> 9) & 0x7Fu) >> sgn_sh;
      const uint32_t sc_sh = 4u * (ks & 7u);
      s0 = static_cast<float>(2u * ((sc0 >> sc_sh) & 0xFu) + 1u);
      s1 = static_cast<float>(2u * ((sc1 >> sc_sh) & 0xFu) + 1u);
      a[0] = i8_detail::negate_pos_u8x4_by_nibble(pk0, m0);
      a[1] = i8_detail::negate_pos_u8x4_by_nibble(pk1, m1);
    };
    dec_one(0u, a_lo, sc0_lo, sc1_lo);
    dec_one(1u, a_hi, sc0_hi, sc1_hi);
  }
};

// 13. IQ2_S (sc in {1,3,...,31}; shared shuffles across hg=0,1; d = 0.125 * superblock d)
template <>
struct PrefillI8Trait<TraitIQ2S> {
  static constexpr bool kSupported = true;
  static constexpr bool kGroup32 = false;
  static constexpr uint32_t kSumMode = 0u;
  static constexpr bool kSafeMul3 = false;

  template <uint32_t kCopies>
  CUDA_INLINE static void decode_g16_pair_i8(
      const TraitIQ2S::PrefillQtr &qtr, const uint8_t *table_ptr, uint32_t copy_off, uint32_t lane,
      const TraitIQ2S::PrefillHdr &hdr, uint32_t qk, uint32_t g_in,
      uint32_t (&a_lo)[2], uint32_t (&a_hi)[2],
      float &d0, float &d1, float &sc0_lo, float &sc1_lo, float &sc0_hi, float &sc1_hi) {
    const uint32_t g = lane >> 2, q = lane & 3u, base_lane = g << 2;
    const uint32_t half_u = qk >> 1;
    const uint32_t j = 2u * (qk & 1u) + g_in;
    const uint32_t qh0 = __shfl_sync(0xffffffffu, hdr.u4_0, base_lane | half_u);
    const uint32_t sc0 = __shfl_sync(0xffffffffu, hdr.u4_0, base_lane | (2u + half_u));
    const uint32_t qh1 = __shfl_sync(0xffffffffu, hdr.u4_1, base_lane | half_u);
    const uint32_t sc1 = __shfl_sync(0xffffffffu, hdr.u4_1, base_lane | (2u + half_u));
    const uint32_t qw0 = __shfl_sync(0xffffffffu, qtr.q_raw0, base_lane | j);
    const uint32_t qw1 = __shfl_sync(0xffffffffu, qtr.q_raw1, base_lane | j);
    const uint32_t sw0 = __shfl_sync(0xffffffffu, qtr.s_raw0, base_lane | j);
    const uint32_t sw1 = __shfl_sync(0xffffffffu, qtr.s_raw1, base_lane | j);
    const uint32_t half8 = q & 1u, sgn_sh = 4u * half8;
    d0 = 0.125f * __half2float(__ushort_as_half(static_cast<unsigned short>(hdr.hd_pair & 0xFFFFu)));
    d1 = 0.125f * __half2float(__ushort_as_half(static_cast<unsigned short>(hdr.hd_pair >> 16)));
    auto dec_one = [&](uint32_t hg, uint32_t (&a)[2], float &s0, float &s1) {
      const uint32_t b_in_w = 2u * hg + (q >> 1), s_in_h = 4u * j + b_in_w;
      const uint32_t idx0 = ((qw0 >> (8u * b_in_w)) & 0xFFu) | (((qh0 >> (2u * s_in_h)) & 3u) << 8);
      const uint32_t idx1 = ((qw1 >> (8u * b_in_w)) & 0xFFu) | (((qh1 >> (2u * s_in_h)) & 3u) << 8);
      const uint32_t pk0 = ReplicatedU64Table<1024u, kCopies>::lookup_half(table_ptr, idx0, half8, copy_off);
      const uint32_t pk1 = ReplicatedU64Table<1024u, kCopies>::lookup_half(table_ptr, idx1, half8, copy_off);
      const uint32_t m0 = ((sw0 >> (8u * b_in_w)) & 0xFFu) >> sgn_sh;
      const uint32_t m1 = ((sw1 >> (8u * b_in_w)) & 0xFFu) >> sgn_sh;
      const uint32_t sc_sh = 4u * (2u * j + hg);
      s0 = static_cast<float>(2u * ((sc0 >> sc_sh) & 0xFu) + 1u);
      s1 = static_cast<float>(2u * ((sc1 >> sc_sh) & 0xFu) + 1u);
      a[0] = i8_detail::negate_pos_u8x4_by_nibble(pk0, m0);
      a[1] = i8_detail::negate_pos_u8x4_by_nibble(pk1, m1);
    };
    dec_one(0u, a_lo, sc0_lo, sc1_lo);
    dec_one(1u, a_hi, sc0_hi, sc1_hi);
  }
};

// 14. IQ1_M (per-8-weight delta bit; sc in {1,3,...,15}; shared shuffles; d = 0.125 * superblock d)
template <>
struct PrefillI8Trait<TraitIQ1M> {
  static constexpr bool kSupported = true;
  static constexpr bool kGroup32 = false;
  static constexpr uint32_t kSumMode = 0u;
  static constexpr bool kSafeMul3 = false;

  template <uint32_t kCopies>
  CUDA_INLINE static void decode_g16_pair_i8(
      const TraitIQ1M::PrefillQtr &qtr, const uint8_t *table_ptr, uint32_t copy_off, uint32_t lane,
      const TraitIQ1M::PrefillHdr &hdr, uint32_t qk, uint32_t g_in,
      uint32_t (&a_lo)[2], uint32_t (&a_hi)[2],
      float &d0, float &d1, float &sc0_lo, float &sc1_lo, float &sc0_hi, float &sc1_hi) {
    const uint32_t g = lane >> 2, q = lane & 3u, base_lane = g << 2;
    const uint32_t half_u = qk >> 1;
    const uint32_t j = 2u * (qk & 1u) + g_in;
    const uint32_t G = 4u * half_u + j;
    const uint32_t half8 = q & 1u;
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
    d0 = 0.125f * hdr.d0;
    d1 = 0.125f * hdr.d1;
    auto dec_one = [&](uint32_t hg, uint32_t (&a)[2], float &s0, float &s1) {
      const uint32_t sub = 2u * hg + (q >> 1);
      const uint32_t n0 = (qh16_0 >> (4u * sub)) & 0xFu;
      const uint32_t n1 = (qh16_1 >> (4u * sub)) & 0xFu;
      const uint32_t idx0 = ((qw0 >> (8u * sub)) & 0xFFu) | ((n0 & 7u) << 8);
      const uint32_t idx1 = ((qw1 >> (8u * sub)) & 0xFFu) | ((n1 & 7u) << 8);
      const uint32_t pk0 = ReplicatedU16Table<2048u, kCopies>::lookup_half(table_ptr, idx0, half8, copy_off);
      const uint32_t pk1 = ReplicatedU16Table<2048u, kCopies>::lookup_half(table_ptr, idx1, half8, copy_off);
      const uint32_t sc_pos = 3u * (2u * (j & 1u) + hg);
      s0 = static_cast<float>(2u * ((sc16_0 >> sc_pos) & 7u) + 1u);
      s1 = static_cast<float>(2u * ((sc16_1 >> sc_pos) & 7u) + 1u);
      a[0] = i8_detail::decode_iq1_s8x4(pk0, (n0 >> 3) & 1u);
      a[1] = i8_detail::decode_iq1_s8x4(pk1, (n1 >> 3) & 1u);
    };
    dec_one(0u, a_lo, sc0_lo, sc1_lo);
    dec_one(1u, a_hi, sc0_hi, sc1_hi);
  }
};

// 15. Q6_K (unsigned [0, 63] -> signed [-32, +31]; sc in [-128, +127]; superblock d + integer sc)
template <>
struct PrefillI8Trait<TraitQ6K> {
  static constexpr bool kSupported = true;
  static constexpr bool kGroup32 = false;
  static constexpr uint32_t kSumMode = 0u;
  static constexpr bool kSafeMul3 = false;

  template <uint32_t kCopies>
  CUDA_INLINE static void decode_g16_pair_i8(
      const TraitQ6K::PrefillQtr &qtr, const uint8_t *, uint32_t, uint32_t,
      const TraitQ6K::PrefillHdr &hdr, uint32_t qk, uint32_t g_in,
      uint32_t (&a_lo)[2], uint32_t (&a_hi)[2],
      float &d0, float &d1, float &sc0_lo, float &sc1_lo, float &sc0_hi, float &sc1_hi) {
    const uint32_t qtr_i = 2u * (qk & 1u) + g_in;
    const uint32_t ql_sh = 4u * (qtr_i >> 1);
    const uint32_t qh_sh = 2u * qtr_i;
    const uint32_t scw0_q =
        (qk == 0u) ? hdr.scw0[0] : ((qk == 1u) ? hdr.scw0[1] : ((qk == 2u) ? hdr.scw0[2] : hdr.scw0[3]));
    const uint32_t scw1_q =
        (qk == 0u) ? hdr.scw1[0] : ((qk == 1u) ? hdr.scw1[1] : ((qk == 2u) ? hdr.scw1[2] : hdr.scw1[3]));
    d0 = hdr.d0;
    d1 = hdr.d1;
    auto dec_one = [&](uint32_t hg, uint32_t (&a)[2], float &s0, float &s1) {
      const uint32_t ks = 4u * qk + 2u * g_in + hg;
      const uint32_t ql0_w = (qtr_i & 1u) ? ((hg == 0u) ? qtr.ql0[2] : qtr.ql0[3])
                                          : ((hg == 0u) ? qtr.ql0[0] : qtr.ql0[1]);
      const uint32_t ql1_w = (qtr_i & 1u) ? ((hg == 0u) ? qtr.ql1[2] : qtr.ql1[3])
                                          : ((hg == 0u) ? qtr.ql1[0] : qtr.ql1[1]);
      const uint32_t qh0_w = (hg == 0u) ? qtr.qh0[0] : qtr.qh0[1];
      const uint32_t qh1_w = (hg == 0u) ? qtr.qh1[0] : qtr.qh1[1];
      const uint32_t x0 = ((ql0_w >> ql_sh) & 0x0F0F0F0Fu) | (((qh0_w >> qh_sh) & 0x03030303u) << 4);
      const uint32_t x1 = ((ql1_w >> ql_sh) & 0x0F0F0F0Fu) | (((qh1_w >> qh_sh) & 0x03030303u) << 4);
      s0 = static_cast<float>(static_cast<int32_t>(static_cast<int8_t>((scw0_q >> (8u * (ks & 3u))) & 0xFFu)));
      s1 = static_cast<float>(static_cast<int32_t>(static_cast<int8_t>((scw1_q >> (8u * (ks & 3u))) & 0xFFu)));
      a[0] = (x0 + 0x60606060u) ^ 0x80808080u;
      a[1] = (x1 + 0x60606060u) ^ 0x80808080u;
    };
    dec_one(0u, a_lo, sc0_lo, sc1_lo);
    dec_one(1u, a_hi, sc0_hi, sc1_hi);
  }
};

}  // namespace sm120_unified
