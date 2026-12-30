#pragma once

// Magnitude Lattice Family FormatTraits for the unified SM75..SM121 exact_wire Decode + BF16 Prefill engines.
// Complete family (all 5 formats, 100% native GGUF bpw parity, 0 B overhead):
//   - TraitIQ3S   (110 B / 256w = 3.4375 bpw, humming exact_wire.py compatible, 512-entry u8x4 LUT)
//   - TraitIQ2XXS ( 66 B / 256w = 2.0625 bpw, 256-entry uint2 u8x8 LUT, 2 KiB/copy)
//   - TraitIQ2XS  ( 74 B / 256w = 2.3125 bpw, 512-entry uint2 u8x8 LUT, 4 KiB/copy)
//   - TraitIQ2S   ( 82 B / 256w = 2.5625 bpw, 1024-entry uint2 u8x8 LUT, 8 KiB/copy)
//   - TraitIQ3XXS ( 98 B / 256w = 3.0625 bpw, 256-entry u8x4 LUT, 1 KiB/copy)

#include <cuda_fp16.h>
#include <cstdint>


#include "common.cuh"
#include "format_trait.cuh"

namespace sm120_unified {

namespace lattice_detail {

// Expand 7-bit ksigns index to 8-bit even-parity sign mask (bit 7 = odd parity of bits 0..6).
CUDA_INLINE uint32_t restore_ksigns(uint32_t sgn7) {
  return sgn7 + (static_cast<uint32_t>(__popc(sgn7)) << 7);
}

// Map 2-bit sign pair (bit 0 -> bit 15, bit 1 -> bit 31) in 2 ALU ops.
CUDA_INLINE uint32_t sign_pair_mask(uint32_t s2) {
  return (s2 * 0x40008000u) & 0x80008000u;
}

// Decode 4 u8 magnitudes packed in `packed` into 2 scaled+signed FP16x2 words (`s4` = 4 sign bits).
// Shared across ALL 5 Magnitude Lattice formats (IQ2_XXS/XS/S, IQ3_XXS/S): 3 ops/pair (PRMT+HFMA2+XOR).
CUDA_INLINE void decode_u8x4_scaled(
    uint32_t packed, uint32_t s4, __half2 c_scale, __half2 nc_scale,
    uint32_t &out0, uint32_t &out1) {
  const uint32_t p0 = __byte_perm(packed, 0x64646464u, 0x4140u);
  const uint32_t p1 = __byte_perm(packed, 0x64646464u, 0x4342u);
  const __half2 v0 = __hfma2(q4k_f16::as_h2(p0), c_scale, nc_scale);
  const __half2 v1 = __hfma2(q4k_f16::as_h2(p1), c_scale, nc_scale);
  out0 = q4k_f16::as_u32(v0) ^ sign_pair_mask(s4 & 3u);
  out1 = q4k_f16::as_u32(v1) ^ sign_pair_mask((s4 >> 2) & 3u);
}

// Single-rounded exact FP32 -> BF16x2 decode for 4 unsigned u8 magnitudes (zero double-rounding).
// Subtracts the 2^23 magic constant before multiplying by `ds` so `-0.0`, `+Inf`, and `-Inf` scales
// match `ds * static_cast<float>(u8)` bit-for-bit under IEEE-754 round-to-nearest-even.
CUDA_INLINE void decode_u8x4_bf16_unsigned(
    uint32_t packed, float ds, uint32_t &out0, uint32_t &out1) {
  constexpr uint32_t kF32Magic = 0x4B000000u;  // 2^23 = 8388608.0f
  constexpr float kF32Bias = 8388608.0f;
  out0 = f32x2_to_bf16x2_u32(
      ds * (__uint_as_float(__byte_perm(packed, kF32Magic, 0x7650u)) - kF32Bias),
      ds * (__uint_as_float(__byte_perm(packed, kF32Magic, 0x7651u)) - kF32Bias));
  out1 = f32x2_to_bf16x2_u32(
      ds * (__uint_as_float(__byte_perm(packed, kF32Magic, 0x7652u)) - kF32Bias),
      ds * (__uint_as_float(__byte_perm(packed, kF32Magic, 0x7653u)) - kF32Bias));
}

// Single-rounded exact FP32 -> BF16x2 decode for 4 u8 magnitudes (`s4` = 4 sign bits; zero double-rounding).
CUDA_INLINE void decode_u8x4_bf16(
    uint32_t packed, uint32_t s4, float ds,
    uint32_t &out0, uint32_t &out1) {
  decode_u8x4_bf16_unsigned(packed, ds, out0, out1);
  out0 ^= sign_pair_mask(s4 & 3u);
  out1 ^= sign_pair_mask((s4 >> 2) & 3u);
}

}  // namespace lattice_detail

// =================================================================================================
// 1. TraitIQ3S (110 B / 256w = 3.4375 bpw)
// =================================================================================================

struct TraitIQ3S : FormatTraitBase {
  static constexpr uint32_t kWords = 27u, kUnits = 6u, kTail = 3u;
  static constexpr bool kHasDscale = true;
  static constexpr KOrder kActKOrder = KOrder::kNatural;
  static constexpr uint32_t kMinGroups = 0u;

  static constexpr bool kNeedsTable = true;
  static constexpr uint32_t kTableEntries = 512u;
  static constexpr uint32_t kTableEntryBytes = 4u;
  static constexpr uint32_t kTableBytesPerCopy = kTableEntries * kTableEntryBytes;

  template <uint32_t kCopies>
  CUDA_INLINE static uint32_t table_copy_offset(uint32_t lane) {
    return ReplicatedU32Table<512u, kCopies>::copy_offset(lane);
  }

  template <uint32_t kCopies>
  CUDA_INLINE static void init_table(const void *g_table, uint8_t *s_table) {
    ReplicatedU32Table<512u, kCopies>::load(g_table, s_table);
  }

  // Zero Mode0Scratch: direct warp-shuffle register transpose (cuts SMEM -7 KiB; 94 regs, 0 spills).
  struct HdrM0 {
    uint32_t u0[6];
    uint32_t u1[6];
    uint32_t t24_0, t25_0, scw0;
    uint32_t t24_1, t25_1, scw1;
    half hd0, hd1;
  };

  CUDA_INLINE static HdrM0 hoist_hdr_m0(
      const uint32_t *chunk_ptr, const half *d_ptr, uint32_t r0, uint32_t lane) {
    const uint32_t g = lane >> 2;
    HdrM0 h{};
    PRAGMA_UNROLL
    for (uint32_t u = 0u; u < 6u; u++) {
      const uint32_t *up = chunk_ptr + u * 512u;
      h.u0[u] = ld_nc_na_u32(up + 4u * r0 + lane);
      h.u1[u] = ld_nc_na_u32(up + 4u * (r0 + 8u) + lane);
    }
    h.t24_0 = ld_nc_na_u32(chunk_ptr + 24u * 128u + r0 + g);
    h.t25_0 = ld_nc_na_u32(chunk_ptr + 25u * 128u + r0 + g);
    h.scw0 = ld_nc_na_u32(chunk_ptr + 26u * 128u + r0 + g);
    h.t24_1 = ld_nc_na_u32(chunk_ptr + 24u * 128u + r0 + g + 8u);
    h.t25_1 = ld_nc_na_u32(chunk_ptr + 25u * 128u + r0 + g + 8u);
    h.scw1 = ld_nc_na_u32(chunk_ptr + 26u * 128u + r0 + g + 8u);
    h.hd0 = d_ptr[r0 + g];
    h.hd1 = d_ptr[r0 + g + 8u];
    return h;
  }

  template <uint32_t kCopies>
  CUDA_INLINE static void decode_entry4(
      uint32_t idx_off, uint32_t sw, uint32_t i0,
      __half2 c_scale, __half2 nc_scale,
      const uint8_t *table_ptr, uint32_t copy_off,
      uint32_t &out0, uint32_t &out1) {
    const uint32_t packed = (kCopies == 0u)
        ? __ldg(reinterpret_cast<const uint32_t *>(table_ptr + idx_off))
        : *reinterpret_cast<const uint32_t *>(table_ptr + (idx_off | copy_off));
    const uint32_t p0 = __byte_perm(packed, 0x64646464u, 0x4140u);
    const uint32_t p1 = __byte_perm(packed, 0x64646464u, 0x4342u);
    const __half2 v0 = __hfma2(q4k_f16::as_h2(p0), c_scale, nc_scale);
    const __half2 v1 = __hfma2(q4k_f16::as_h2(p1), c_scale, nc_scale);
    out0 = q4k_f16::as_u32(v0) ^ ((sw << (15u - i0)) & 0x80008000u);
    out1 = q4k_f16::as_u32(v1) ^ ((sw << (14u - i0)) & 0x80008000u);
  }

  template <uint32_t kCopies, uint32_t kT, class MmaM0>
  CUDA_INLINE static void accumulate_m0(
      const uint32_t *, const half *, const uint8_t *table_ptr, uint32_t copy_off,
      uint32_t, uint32_t lane, uint32_t live,
      const HdrM0 &hdr,
      const float (*)[1u], const float *s_pow2,
      MmaM0 &&mma, float (&y_acc)[kT / 8u][4]) {
    constexpr uint32_t kMT = kT / 8u;
    constexpr uint32_t kShift = ReplicatedU32Table<512u, kCopies>::kShift;
    const uint32_t g = lane >> 2, q = lane & 3u;
    const uint32_t base_lane = g << 2;
    const __half2 kNeg1024 = __float2half2_rn(-1024.0f);
    const uint32_t scw0 = hdr.scw0, scw1 = hdr.scw1;

    auto shfl_w = [&](const uint32_t (&u_arr)[6], uint32_t w_idx) -> uint32_t {
      return __shfl_sync(0xffffffffu, u_arr[w_idx >> 2], base_lane | (w_idx & 3u));
    };

    float p_chunk[kMT][4] = {};
    PRAGMA_UNROLL
    for (uint32_t G = 0u; G < 8u; G++) {
      const uint32_t s2_0 = (G == 0u ? (scw0 << 1) : (scw0 >> (4u * G - 1u))) & 0x1Eu;
      const uint32_t s2_1 = (G == 0u ? (scw1 << 1) : (scw1 >> (4u * G - 1u))) & 0x1Eu;
      const __half2 c0 = iq3s_f16::odd_scale(s2_0);
      const __half2 c1 = iq3s_f16::odd_scale(s2_1);
      const __half2 nc0 = __hmul2(c0, kNeg1024);
      const __half2 nc1 = __hmul2(c1, kNeg1024);

      const uint32_t wb = (72u * G) >> 5;
      const uint32_t gw0_a = shfl_w(hdr.u0, wb + 0u);
      const uint32_t gw1_a = shfl_w(hdr.u0, wb + 1u);
      const uint32_t gw2_a = shfl_w(hdr.u0, wb + 2u);
      const uint32_t gw0_b = shfl_w(hdr.u1, wb + 0u);
      const uint32_t gw1_b = shfl_w(hdr.u1, wb + 1u);
      const uint32_t gw2_b = shfl_w(hdr.u1, wb + 2u);

      const uint32_t sw0 = (G < 6u) ? shfl_w(hdr.u0, 18u + G) : ((G == 6u) ? hdr.t24_0 : hdr.t25_0);
      const uint32_t sw1 = (G < 6u) ? shfl_w(hdr.u1, 18u + G) : ((G == 6u) ? hdr.t24_1 : hdr.t25_1);

      PRAGMA_UNROLL
      for (uint32_t half_g = 0u; half_g < 2u; half_g++) {
        const uint32_t ks = 2u * G + half_g;
        const uint32_t rel_bit = (72u * G + 36u * half_g - 32u * wb) + 9u * q;
        const uint32_t rw = rel_bit >> 5;
        const uint32_t rb = rel_bit & 31u;
        const uint32_t lo_a = (rw == 0u) ? gw0_a : ((rw == 1u) ? gw1_a : gw2_a);
        const uint32_t hi_a = (rw == 0u) ? gw1_a : gw2_a;
        const uint32_t lo_b = (rw == 0u) ? gw0_b : ((rw == 1u) ? gw1_b : gw2_b);
        const uint32_t hi_b = (rw == 0u) ? gw1_b : gw2_b;
        const uint32_t off0 = (__funnelshift_r(lo_a, hi_a, rb) & 0x1FFu) << kShift;
        const uint32_t off1 = (__funnelshift_r(lo_b, hi_b, rb) & 0x1FFu) << kShift;
        const uint32_t i0 = 8u * half_g + 2u * q;
        uint32_t a[4];
        decode_entry4<kCopies>(off0, sw0, i0, c0, nc0, table_ptr, copy_off, a[0], a[2]);
        decode_entry4<kCopies>(off1, sw1, i0, c1, nc1, table_ptr, copy_off, a[1], a[3]);
        mma(a, ks, p_chunk);
      }
    }
    fold_scale_m0(__half2float(hdr.hd0), __half2float(hdr.hd1), q, live, s_pow2, p_chunk, y_acc);
  }

  static constexpr bool kHasPrefillBf16 = true;
  struct PrefillHdr {
    uint32_t scw0, scw1;
    uint32_t hd_pair;  // packed fp16 (hd0, hd1) in 1 register -> 0 spills on 256x96!
  };
  struct PrefillQtr {
    uint32_t qa0, qb0, qa1, qb1;
    uint32_t s0, s1;
  };
  CUDA_INLINE static PrefillHdr hoist_prefill_hdr(
      const uint32_t *chunk_ptr, const half *d_ptr, uint32_t r0, uint32_t lane) {
    const uint32_t g = lane >> 2;
    const uint32_t h0 = static_cast<uint32_t>(__half_as_ushort(d_ptr[r0 + g]));
    const uint32_t h1 = static_cast<uint32_t>(__half_as_ushort(d_ptr[r0 + g + 8u]));
    return {
        ld_nc_na_u32(chunk_ptr + 26u * 128u + r0 + g),
        ld_nc_na_u32(chunk_ptr + 26u * 128u + r0 + g + 8u),
        h0 | (h1 << 16),
    };
  }
  CUDA_INLINE static PrefillQtr load_prefill_qtr(
      const uint32_t *chunk_ptr, const half *, uint32_t r0, uint32_t lane,
      const PrefillHdr &, uint32_t qk) {
    const uint32_t g = lane >> 2, q = lane & 3u;
    const uint32_t u_lo = (144u * qk) >> 7;
    const uint32_t *ua = chunk_ptr + u_lo * 512u;
    const uint32_t *ub = chunk_ptr + (u_lo + 1u) * 512u;
    const uint32_t qa0 = ld_nc_na_u32(ua + 4u * r0 + lane);
    const uint32_t qb0 = ld_nc_na_u32(ub + 4u * r0 + lane);
    const uint32_t qa1 = ld_nc_na_u32(ua + 4u * (r0 + 8u) + lane);
    const uint32_t qb1 = ld_nc_na_u32(ub + 4u * (r0 + 8u) + lane);
    uint32_t s0, s1;
    if (qk == 0u) {
      s0 = ld_nc_na_u32(chunk_ptr + 4u * 512u + 4u * r0 + lane);
      s1 = ld_nc_na_u32(chunk_ptr + 4u * 512u + 4u * (r0 + 8u) + lane);
    } else if (qk < 3u) {
      s0 = ld_nc_na_u32(chunk_ptr + 5u * 512u + 4u * r0 + lane);
      s1 = ld_nc_na_u32(chunk_ptr + 5u * 512u + 4u * (r0 + 8u) + lane);
    } else {
      const uint32_t tw = 24u + (q & 1u);
      s0 = ld_nc_na_u32(chunk_ptr + tw * 128u + r0 + g);
      s1 = ld_nc_na_u32(chunk_ptr + tw * 128u + r0 + g + 8u);
    }
    return {qa0, qb0, qa1, qb1, s0, s1};
  }
  template <uint32_t kCopies>
  CUDA_INLINE static void decode_k16_bf16(
      const PrefillQtr &qtr, const uint8_t *table_ptr, uint32_t copy_off, uint32_t lane,
      const PrefillHdr &hdr, uint32_t qk, uint32_t ks_in, uint32_t (&a)[4]) {
    constexpr uint32_t kShift = ReplicatedU32Table<512u, kCopies>::kShift;
    const uint32_t g = lane >> 2, q = lane & 3u, base_lane = g << 2;
    const uint32_t G = 2u * qk + (ks_in >> 1);
    const uint32_t half_g = ks_in & 1u;
    const float d0 = __half2float(__ushort_as_half(static_cast<unsigned short>(hdr.hd_pair & 0xFFFFu)));
    const float d1 = __half2float(__ushort_as_half(static_cast<unsigned short>(hdr.hd_pair >> 16)));
    const float ds0 = d0 * static_cast<float>(1u + 2u * ((hdr.scw0 >> (4u * G)) & 0xFu));
    const float ds1 = d1 * static_cast<float>(1u + 2u * ((hdr.scw1 >> (4u * G)) & 0xFu));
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
    const uint32_t rel_bit = (72u * G + 36u * half_g - 32u * wb) + 9u * q;
    const uint32_t rw = rel_bit >> 5, rb = rel_bit & 31u;
    const uint32_t lo_a = (rw == 0u) ? gw0_a : ((rw == 1u) ? gw1_a : gw2_a);
    const uint32_t hi_a = (rw == 0u) ? gw1_a : gw2_a;
    const uint32_t lo_b = (rw == 0u) ? gw0_b : ((rw == 1u) ? gw1_b : gw2_b);
    const uint32_t hi_b = (rw == 0u) ? gw1_b : gw2_b;
    const uint32_t off0 = (__funnelshift_r(lo_a, hi_a, rb) & 0x1FFu) << kShift;
    const uint32_t off1 = (__funnelshift_r(lo_b, hi_b, rb) & 0x1FFu) << kShift;
    const uint32_t sw_lane = ((qk == 0u || qk == 2u) ? 2u : 0u) + (ks_in >> 1);
    const uint32_t sw0 = __shfl_sync(0xffffffffu, qtr.s0, base_lane | sw_lane);
    const uint32_t sw1 = __shfl_sync(0xffffffffu, qtr.s1, base_lane | sw_lane);
    const uint32_t i0 = 8u * half_g + 2u * q;
    auto dec4 = [&](uint32_t idx_off, uint32_t sw, float ds, uint32_t &o0, uint32_t &o1) {
      const uint32_t pk = (kCopies == 0u)
          ? __ldg(reinterpret_cast<const uint32_t *>(table_ptr + idx_off))
          : *reinterpret_cast<const uint32_t *>(table_ptr + (idx_off | copy_off));
      lattice_detail::decode_u8x4_bf16_unsigned(pk, ds, o0, o1);
      o0 ^= ((sw << (15u - i0)) & 0x80008000u);
      o1 ^= ((sw << (14u - i0)) & 0x80008000u);
    };
    dec4(off0, sw0, ds0, a[0], a[2]);
    dec4(off1, sw1, ds1, a[1], a[3]);
  }

  struct HdrM2 {
    uint32_t w[27];
    half hd;
  };

  CUDA_INLINE static HdrM2 hoist_hdr_m2(
      const uint32_t *chunk_ptr, const half *d_ptr, uint32_t rl, uint32_t) {
    HdrM2 h{};
    PRAGMA_UNROLL
    for (uint32_t u = 0u; u < 6u; u++) {
      const uint4 v = ld_nc_na_v4(reinterpret_cast<const uint4 *>(chunk_ptr + u * 512u) + rl);
      h.w[4u * u + 0u] = v.x;
      h.w[4u * u + 1u] = v.y;
      h.w[4u * u + 2u] = v.z;
      h.w[4u * u + 3u] = v.w;
    }
    h.w[24] = ld_nc_na_u32(chunk_ptr + 24u * 128u + rl);
    h.w[25] = ld_nc_na_u32(chunk_ptr + 25u * 128u + rl);
    h.w[26] = ld_nc_na_u32(chunk_ptr + 26u * 128u + rl);
    h.hd = d_ptr[rl];
    return h;
  }

  template <uint32_t kCopies, uint32_t kT, class MmaM2>
  CUDA_INLINE static void accumulate_m2(
      const uint32_t *, const half *, const uint8_t *table_ptr, uint32_t copy_off,
      uint32_t, uint32_t, uint32_t live,
      const HdrM2 &hdr,
      const float (*)[1u], const float *s_pow2,
      MmaM2 &&mma, float (&y_acc)[4]) {
    constexpr uint32_t kShift = ReplicatedU32Table<512u, kCopies>::kShift;
    const __half2 kNeg1024 = __float2half2_rn(-1024.0f);
    const uint32_t scw = hdr.w[26];

    float p_chunk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    PRAGMA_UNROLL
    for (uint32_t G = 0u; G < 8u; G++) {
      const uint32_t s2 = (G == 0u ? (scw << 1) : (scw >> (4u * G - 1u))) & 0x1Eu;
      const __half2 c = iq3s_f16::odd_scale(s2);
      const __half2 nc = __hmul2(c, kNeg1024);
      const uint32_t sw = hdr.w[18u + G];
      PRAGMA_UNROLL
      for (uint32_t e_in_g = 0u; e_in_g < 8u; e_in_g++) {
        const uint32_t kq = 8u * G + e_in_g;
        const uint32_t off = iq3s_f16::index_offset<kShift>(hdr.w, 9u * kq);
        uint32_t a0 = 0u, a2 = 0u;
        decode_entry4<kCopies>(off, sw, 2u * e_in_g, c, nc, table_ptr, copy_off, a0, a2);
        mma(a0, a2, kq, p_chunk);
      }
    }
    fold_scale_m2(__half2float(hdr.hd), live, s_pow2, p_chunk, y_acc);
  }
};

// =================================================================================================
// 2. TraitIQ2XXS (66 B / 256w = 2.0625 bpw — head dscale + 4 x 16B units, 256-entry 3-level LUT)
// Unit u (0..3) = 2 groups G=2u, 2u+1; each group = (u0: 4x8b grid idx, u1: 4x7b ksigns | 4b gs).
// w = (0.125 * d) * (1 + 2*gs) * sign * grid[{8, 25, 43}].
// =================================================================================================

struct TraitIQ2XXS : FormatTraitBase {
  static constexpr uint32_t kWords = 16u, kUnits = 4u, kTail = 0u;
  static constexpr bool kHasDscale = true;
  static constexpr KOrder kActKOrder = KOrder::kNatural;
  static constexpr uint32_t kMinGroups = 0u;

  static constexpr bool kNeedsTable = true;
  static constexpr uint32_t kTableEntries = 256u;
  static constexpr uint32_t kTableEntryBytes = 8u;
  static constexpr uint32_t kTableBytesPerCopy = kTableEntries * kTableEntryBytes;

  template <uint32_t kCopies>
  CUDA_INLINE static uint32_t table_copy_offset(uint32_t lane) {
    return ReplicatedU64Table<256u, kCopies>::copy_offset(lane);
  }

  template <uint32_t kCopies>
  CUDA_INLINE static void init_table(const void *g_table, uint8_t *s_table) {
    ReplicatedU64Table<256u, kCopies>::load(g_table, s_table);
  }

  struct HdrM0 {
    half hd0, hd1;
  };

  CUDA_INLINE static HdrM0 hoist_hdr_m0(
      const uint32_t *, const half *d_ptr, uint32_t r0, uint32_t lane) {
    const uint32_t g = lane >> 2;
    return {d_ptr[r0 + g], d_ptr[r0 + g + 8u]};
  }

  struct HdrM2 {
    uint4 uv[4];
    half hd;
  };

  CUDA_INLINE static HdrM2 hoist_hdr_m2(
      const uint32_t *chunk_ptr, const half *d_ptr, uint32_t rl, uint32_t) {
    HdrM2 h{};
    PRAGMA_UNROLL
    for (uint32_t u = 0u; u < 4u; u++) {
      h.uv[u] = ld_nc_na_v4(reinterpret_cast<const uint4 *>(chunk_ptr + u * 512u) + rl);
    }
    h.hd = d_ptr[rl];
    return h;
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
    const __half2 kNeg1024 = __float2half2_rn(-1024.0f);
    const uint32_t sub_lo = q >> 1;      // 0 or 1
    const uint32_t half8 = q & 1u;       // 0 -> [0..3], 1 -> [4..7]
    const uint32_t sgn_sh = 4u * half8;

    float p_chunk[kMT][4] = {};
    PRAGMA_UNROLL
    for (uint32_t u = 0u; u < 4u; u++) {
      const uint32_t *up = chunk_ptr + u * 512u;
      const uint32_t raw0 = ld_nc_na_u32(up + 4u * r0 + lane);
      const uint32_t raw1 = ld_nc_na_u32(up + 4u * (r0 + 8u) + lane);
      PRAGMA_UNROLL
      for (uint32_t p = 0u; p < 2u; p++) {
        const uint32_t G = 2u * u + p;
        const uint32_t u0_0 = __shfl_sync(0xffffffffu, raw0, base_lane | (2u * p + 0u));
        const uint32_t u1_0 = __shfl_sync(0xffffffffu, raw0, base_lane | (2u * p + 1u));
        const uint32_t u0_1 = __shfl_sync(0xffffffffu, raw1, base_lane | (2u * p + 0u));
        const uint32_t u1_1 = __shfl_sync(0xffffffffu, raw1, base_lane | (2u * p + 1u));
        const __half2 c0 = iq3s_f16::odd_scale(((u1_0 >> 28) & 0xFu) << 1);
        const __half2 c1 = iq3s_f16::odd_scale(((u1_1 >> 28) & 0xFu) << 1);
        const __half2 nc0 = __hmul2(c0, kNeg1024);
        const __half2 nc1 = __hmul2(c1, kNeg1024);
        PRAGMA_UNROLL
        for (uint32_t hg = 0u; hg < 2u; hg++) {
          const uint32_t sub = 2u * hg + sub_lo;
          const uint32_t idx0 = (u0_0 >> (8u * sub)) & 0xFFu;
          const uint32_t idx1 = (u0_1 >> (8u * sub)) & 0xFFu;
          const uint32_t pk0 = ReplicatedU64Table<256u, kCopies>::lookup_half(table_ptr, idx0, half8, copy_off);
          const uint32_t pk1 = ReplicatedU64Table<256u, kCopies>::lookup_half(table_ptr, idx1, half8, copy_off);
          const uint32_t m0 = lattice_detail::restore_ksigns((u1_0 >> (7u * sub)) & 0x7Fu) >> sgn_sh;
          const uint32_t m1 = lattice_detail::restore_ksigns((u1_1 >> (7u * sub)) & 0x7Fu) >> sgn_sh;
          uint32_t a[4];
          lattice_detail::decode_u8x4_scaled(pk0, m0 & 0xFu, c0, nc0, a[0], a[2]);
          lattice_detail::decode_u8x4_scaled(pk1, m1 & 0xFu, c1, nc1, a[1], a[3]);
          mma(a, 2u * G + hg, p_chunk);
        }
      }
    }
    fold_scale_m0(0.125f * __half2float(hdr.hd0), 0.125f * __half2float(hdr.hd1), q, live, s_pow2, p_chunk, y_acc);
  }

  static constexpr bool kHasPrefillBf16 = true;
  struct PrefillHdr {
    float d0, d1;
  };
  struct PrefillQtr {
    uint32_t raw0, raw1;
  };
  CUDA_INLINE static PrefillHdr hoist_prefill_hdr(
      const uint32_t *, const half *d_ptr, uint32_t r0, uint32_t lane) {
    const uint32_t g = lane >> 2;
    return {0.125f * __half2float(d_ptr[r0 + g]), 0.125f * __half2float(d_ptr[r0 + g + 8u])};
  }
  CUDA_INLINE static PrefillQtr load_prefill_qtr(
      const uint32_t *chunk_ptr, const half *, uint32_t r0, uint32_t lane,
      const PrefillHdr &, uint32_t qk) {
    const uint32_t *up = chunk_ptr + qk * 512u;
    return {ld_nc_na_u32(up + 4u * r0 + lane), ld_nc_na_u32(up + 4u * (r0 + 8u) + lane)};
  }
  template <uint32_t kCopies>
  CUDA_INLINE static void decode_k16_bf16(
      const PrefillQtr &qtr, const uint8_t *table_ptr, uint32_t copy_off, uint32_t lane,
      const PrefillHdr &hdr, uint32_t, uint32_t ks_in, uint32_t (&a)[4]) {
    const uint32_t g = lane >> 2, q = lane & 3u, base_lane = g << 2;
    const uint32_t p = ks_in >> 1, hg = ks_in & 1u;
    const uint32_t sub = 2u * hg + (q >> 1), half8 = q & 1u, sgn_sh = 4u * half8;
    const uint32_t u0_0 = __shfl_sync(0xffffffffu, qtr.raw0, base_lane | (2u * p + 0u));
    const uint32_t u1_0 = __shfl_sync(0xffffffffu, qtr.raw0, base_lane | (2u * p + 1u));
    const uint32_t u0_1 = __shfl_sync(0xffffffffu, qtr.raw1, base_lane | (2u * p + 0u));
    const uint32_t u1_1 = __shfl_sync(0xffffffffu, qtr.raw1, base_lane | (2u * p + 1u));
    const float ds0 = hdr.d0 * static_cast<float>(2u * ((u1_0 >> 28) & 0xFu) + 1u);
    const float ds1 = hdr.d1 * static_cast<float>(2u * ((u1_1 >> 28) & 0xFu) + 1u);
    const uint32_t pk0 = ReplicatedU64Table<256u, kCopies>::lookup_half(table_ptr, (u0_0 >> (8u * sub)) & 0xFFu, half8, copy_off);
    const uint32_t pk1 = ReplicatedU64Table<256u, kCopies>::lookup_half(table_ptr, (u0_1 >> (8u * sub)) & 0xFFu, half8, copy_off);
    const uint32_t m0 = lattice_detail::restore_ksigns((u1_0 >> (7u * sub)) & 0x7Fu) >> sgn_sh;
    const uint32_t m1 = lattice_detail::restore_ksigns((u1_1 >> (7u * sub)) & 0x7Fu) >> sgn_sh;
    lattice_detail::decode_u8x4_bf16(pk0, m0 & 0xFu, ds0, a[0], a[2]);
    lattice_detail::decode_u8x4_bf16(pk1, m1 & 0xFu, ds1, a[1], a[3]);
  }

  template <uint32_t kCopies, uint32_t kT, class MmaM2>
  CUDA_INLINE static void accumulate_m2(
      const uint32_t *, const half *, const uint8_t *table_ptr, uint32_t copy_off,
      uint32_t, uint32_t, uint32_t live,
      const HdrM2 &hdr,
      const float (*)[1u], const float *s_pow2,
      MmaM2 &&mma, float (&y_acc)[4]) {
    const __half2 kNeg1024 = __float2half2_rn(-1024.0f);
    float p_chunk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    PRAGMA_UNROLL
    for (uint32_t u = 0u; u < 4u; u++) {
      const uint4 uv = hdr.uv[u];
      const uint32_t u0_a = uv.x, u1_a = uv.y, u0_b = uv.z, u1_b = uv.w;
      PRAGMA_UNROLL
      for (uint32_t p = 0u; p < 2u; p++) {
        const uint32_t G = 2u * u + p;
        const uint32_t u0 = (p == 0u) ? u0_a : u0_b;
        const uint32_t u1 = (p == 0u) ? u1_a : u1_b;
        const __half2 c = iq3s_f16::odd_scale(((u1 >> 28) & 0xFu) << 1);
        const __half2 nc = __hmul2(c, kNeg1024);
        PRAGMA_UNROLL
        for (uint32_t sub = 0u; sub < 4u; sub++) {
          const uint2 pk = ReplicatedU64Table<256u, kCopies>::lookup(table_ptr, (u0 >> (8u * sub)) & 0xFFu, copy_off);
          const uint32_t m8 = lattice_detail::restore_ksigns((u1 >> (7u * sub)) & 0x7Fu);
          uint32_t a0 = 0u, a2 = 0u, b0 = 0u, b2 = 0u;
          lattice_detail::decode_u8x4_scaled(pk.x, m8 & 0xFu, c, nc, a0, a2);
          mma(a0, a2, 8u * G + 2u * sub, p_chunk);
          lattice_detail::decode_u8x4_scaled(pk.y, (m8 >> 4) & 0xFu, c, nc, b0, b2);
          mma(b0, b2, 8u * G + 2u * sub + 1u, p_chunk);
        }
      }
    }
    fold_scale_m2(0.125f * __half2float(hdr.hd), live, s_pow2, p_chunk, y_acc);
  }
};

// =================================================================================================
// 3. TraitIQ2XS (74 B / 256w = 2.3125 bpw — head dscale + 4U qs[32xu16] + 2T scales[8B], 512-entry LUT)
// scale_group = 16; w = (0.125 * d) * (1 + 2*gs) * sign * grid[{8, 25, 43}].
// =================================================================================================

struct TraitIQ2XS : FormatTraitBase {
  static constexpr uint32_t kWords = 18u, kUnits = 4u, kTail = 2u;
  static constexpr bool kHasDscale = true;
  static constexpr KOrder kActKOrder = KOrder::kNatural;
  static constexpr uint32_t kMinGroups = 0u;

  static constexpr bool kNeedsTable = true;
  static constexpr uint32_t kTableEntries = 512u;
  static constexpr uint32_t kTableEntryBytes = 8u;
  static constexpr uint32_t kTableBytesPerCopy = kTableEntries * kTableEntryBytes;

  template <uint32_t kCopies>
  CUDA_INLINE static uint32_t table_copy_offset(uint32_t lane) {
    return ReplicatedU64Table<512u, kCopies>::copy_offset(lane);
  }

  template <uint32_t kCopies>
  CUDA_INLINE static void init_table(const void *g_table, uint8_t *s_table) {
    ReplicatedU64Table<512u, kCopies>::load(g_table, s_table);
  }

  struct HdrM0 {
    uint32_t sc0_lo, sc0_hi, sc1_lo, sc1_hi;
    half hd0, hd1;
  };

  CUDA_INLINE static HdrM0 hoist_hdr_m0(
      const uint32_t *chunk_ptr, const half *d_ptr, uint32_t r0, uint32_t lane) {
    const uint32_t g = lane >> 2;
    return {
        ld_nc_na_u32(chunk_ptr + 16u * 128u + r0 + g),
        ld_nc_na_u32(chunk_ptr + 17u * 128u + r0 + g),
        ld_nc_na_u32(chunk_ptr + 16u * 128u + r0 + g + 8u),
        ld_nc_na_u32(chunk_ptr + 17u * 128u + r0 + g + 8u),
        d_ptr[r0 + g],
        d_ptr[r0 + g + 8u],
    };
  }

  struct HdrM2 {
    uint4 uv[4];
    uint32_t sc_lo, sc_hi;
    half hd;
  };

  CUDA_INLINE static HdrM2 hoist_hdr_m2(
      const uint32_t *chunk_ptr, const half *d_ptr, uint32_t rl, uint32_t) {
    HdrM2 h{};
    PRAGMA_UNROLL
    for (uint32_t u = 0u; u < 4u; u++) {
      h.uv[u] = ld_nc_na_v4(reinterpret_cast<const uint4 *>(chunk_ptr + u * 512u) + rl);
    }
    h.sc_lo = ld_nc_na_u32(chunk_ptr + 16u * 128u + rl);
    h.sc_hi = ld_nc_na_u32(chunk_ptr + 17u * 128u + rl);
    h.hd = d_ptr[rl];
    return h;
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
    const __half2 kNeg1024 = __float2half2_rn(-1024.0f);
    const uint32_t sub_hi = q >> 1;      // 0 -> lo16, 1 -> hi16
    const uint32_t half8 = q & 1u;
    const uint32_t sgn_sh = 4u * half8;

    float p_chunk[kMT][4] = {};
    PRAGMA_UNROLL
    for (uint32_t u = 0u; u < 4u; u++) {
      const uint32_t *up = chunk_ptr + u * 512u;
      const uint32_t raw0 = ld_nc_na_u32(up + 4u * r0 + lane);
      const uint32_t raw1 = ld_nc_na_u32(up + 4u * (r0 + 8u) + lane);
      const uint32_t sc0 = (u < 2u) ? hdr.sc0_lo : hdr.sc0_hi;
      const uint32_t sc1 = (u < 2u) ? hdr.sc1_lo : hdr.sc1_hi;
      PRAGMA_UNROLL
      for (uint32_t j = 0u; j < 4u; j++) {
        const uint32_t ks = 4u * u + j;
        const uint32_t w0 = __shfl_sync(0xffffffffu, raw0, base_lane | j);
        const uint32_t w1 = __shfl_sync(0xffffffffu, raw1, base_lane | j);
        const uint32_t sub0 = sub_hi ? (w0 >> 16) : (w0 & 0xFFFFu);
        const uint32_t sub1 = sub_hi ? (w1 >> 16) : (w1 & 0xFFFFu);
        const uint32_t pk0 = ReplicatedU64Table<512u, kCopies>::lookup_half(table_ptr, sub0 & 511u, half8, copy_off);
        const uint32_t pk1 = ReplicatedU64Table<512u, kCopies>::lookup_half(table_ptr, sub1 & 511u, half8, copy_off);
        const uint32_t m0 = lattice_detail::restore_ksigns((sub0 >> 9) & 0x7Fu) >> sgn_sh;
        const uint32_t m1 = lattice_detail::restore_ksigns((sub1 >> 9) & 0x7Fu) >> sgn_sh;
        const uint32_t sc_sh = 4u * (ks & 7u);
        const __half2 c0 = iq3s_f16::odd_scale(((sc0 >> sc_sh) & 0xFu) << 1);
        const __half2 c1 = iq3s_f16::odd_scale(((sc1 >> sc_sh) & 0xFu) << 1);
        const __half2 nc0 = __hmul2(c0, kNeg1024);
        const __half2 nc1 = __hmul2(c1, kNeg1024);
        uint32_t a[4];
        lattice_detail::decode_u8x4_scaled(pk0, m0 & 0xFu, c0, nc0, a[0], a[2]);
        lattice_detail::decode_u8x4_scaled(pk1, m1 & 0xFu, c1, nc1, a[1], a[3]);
        mma(a, ks, p_chunk);
      }
    }
    fold_scale_m0(0.125f * __half2float(hdr.hd0), 0.125f * __half2float(hdr.hd1), q, live, s_pow2, p_chunk, y_acc);
  }

  static constexpr bool kHasPrefillBf16 = true;
  struct PrefillHdr {
    uint32_t sc0_lo, sc0_hi, sc1_lo, sc1_hi;
    float d0, d1;
  };
  struct PrefillQtr {
    uint32_t raw0, raw1;
  };
  CUDA_INLINE static PrefillHdr hoist_prefill_hdr(
      const uint32_t *chunk_ptr, const half *d_ptr, uint32_t r0, uint32_t lane) {
    const uint32_t g = lane >> 2;
    return {
        ld_nc_na_u32(chunk_ptr + 16u * 128u + r0 + g),
        ld_nc_na_u32(chunk_ptr + 17u * 128u + r0 + g),
        ld_nc_na_u32(chunk_ptr + 16u * 128u + r0 + g + 8u),
        ld_nc_na_u32(chunk_ptr + 17u * 128u + r0 + g + 8u),
        0.125f * __half2float(d_ptr[r0 + g]),
        0.125f * __half2float(d_ptr[r0 + g + 8u]),
    };
  }
  CUDA_INLINE static PrefillQtr load_prefill_qtr(
      const uint32_t *chunk_ptr, const half *, uint32_t r0, uint32_t lane,
      const PrefillHdr &, uint32_t qk) {
    const uint32_t *up = chunk_ptr + qk * 512u;
    return {ld_nc_na_u32(up + 4u * r0 + lane), ld_nc_na_u32(up + 4u * (r0 + 8u) + lane)};
  }
  template <uint32_t kCopies>
  CUDA_INLINE static void decode_k16_bf16(
      const PrefillQtr &qtr, const uint8_t *table_ptr, uint32_t copy_off, uint32_t lane,
      const PrefillHdr &hdr, uint32_t qk, uint32_t ks_in, uint32_t (&a)[4]) {
    const uint32_t g = lane >> 2, q = lane & 3u, base_lane = g << 2;
    const uint32_t sub_hi = q >> 1, half8 = q & 1u, sgn_sh = 4u * half8;
    const uint32_t sc0 = (qk < 2u) ? hdr.sc0_lo : hdr.sc0_hi;
    const uint32_t sc1 = (qk < 2u) ? hdr.sc1_lo : hdr.sc1_hi;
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
    const float ds0 = hdr.d0 * static_cast<float>(2u * ((sc0 >> sc_sh) & 0xFu) + 1u);
    const float ds1 = hdr.d1 * static_cast<float>(2u * ((sc1 >> sc_sh) & 0xFu) + 1u);
    lattice_detail::decode_u8x4_bf16(pk0, m0 & 0xFu, ds0, a[0], a[2]);
    lattice_detail::decode_u8x4_bf16(pk1, m1 & 0xFu, ds1, a[1], a[3]);
  }

  template <uint32_t kCopies, uint32_t kT, class MmaM2>
  CUDA_INLINE static void accumulate_m2(
      const uint32_t *, const half *, const uint8_t *table_ptr, uint32_t copy_off,
      uint32_t, uint32_t, uint32_t live,
      const HdrM2 &hdr,
      const float (*)[1u], const float *s_pow2,
      MmaM2 &&mma, float (&y_acc)[4]) {
    const __half2 kNeg1024 = __float2half2_rn(-1024.0f);
    float p_chunk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    PRAGMA_UNROLL
    for (uint32_t u = 0u; u < 4u; u++) {
      const uint4 uv = hdr.uv[u];
      const uint32_t ws[4] = {uv.x, uv.y, uv.z, uv.w};
      const uint32_t scw = (u < 2u) ? hdr.sc_lo : hdr.sc_hi;
      PRAGMA_UNROLL
      for (uint32_t j = 0u; j < 4u; j++) {
        const uint32_t ks = 4u * u + j;
        const __half2 c = iq3s_f16::odd_scale(((scw >> (4u * (ks & 7u))) & 0xFu) << 1);
        const __half2 nc = __hmul2(c, kNeg1024);
        const uint32_t word = ws[j];
        PRAGMA_UNROLL
        for (uint32_t s = 0u; s < 2u; s++) {
          const uint32_t sub16 = (s == 0u) ? (word & 0xFFFFu) : (word >> 16);
          const uint2 pk = ReplicatedU64Table<512u, kCopies>::lookup(table_ptr, sub16 & 511u, copy_off);
          const uint32_t m8 = lattice_detail::restore_ksigns((sub16 >> 9) & 0x7Fu);
          uint32_t a0 = 0u, a2 = 0u, b0 = 0u, b2 = 0u;
          lattice_detail::decode_u8x4_scaled(pk.x, m8 & 0xFu, c, nc, a0, a2);
          mma(a0, a2, 4u * ks + 2u * s, p_chunk);
          lattice_detail::decode_u8x4_scaled(pk.y, (m8 >> 4) & 0xFu, c, nc, b0, b2);
          mma(b0, b2, 4u * ks + 2u * s + 1u, p_chunk);
        }
      }
    }
    fold_scale_m2(0.125f * __half2float(hdr.hd), live, s_pow2, p_chunk, y_acc);
  }
};

// =================================================================================================
// 4. TraitIQ2S (82 B / 256w = 2.5625 bpw — head dscale + 5U: qs[32B], signs[32B], qh[8B]|scales[8B])
// 1024-entry 3-level LUT (8 KiB/copy); explicit signs; scale_group = 16; w = 0.125*d*(1+2*gs)*s*g.
// =================================================================================================

struct TraitIQ2S : FormatTraitBase {
  static constexpr uint32_t kWords = 20u, kUnits = 5u, kTail = 0u;
  static constexpr bool kHasDscale = true;
  static constexpr KOrder kActKOrder = KOrder::kNatural;
  static constexpr uint32_t kMinGroups = 0u;

  static constexpr bool kNeedsTable = true;
  static constexpr uint32_t kTableEntries = 1024u;
  static constexpr uint32_t kTableEntryBytes = 8u;
  static constexpr uint32_t kTableBytesPerCopy = kTableEntries * kTableEntryBytes;

  template <uint32_t kCopies>
  CUDA_INLINE static uint32_t table_copy_offset(uint32_t lane) {
    return ReplicatedU64Table<1024u, kCopies>::copy_offset(lane);
  }

  template <uint32_t kCopies>
  CUDA_INLINE static void init_table(const void *g_table, uint8_t *s_table) {
    ReplicatedU64Table<1024u, kCopies>::load(g_table, s_table);
  }

  struct HdrM0 {
    uint32_t u4_0, u4_1;  // lane q=0,1: qh_lo/hi; q=2,3: sc_lo/hi
    half hd0, hd1;
  };

  CUDA_INLINE static HdrM0 hoist_hdr_m0(
      const uint32_t *chunk_ptr, const half *d_ptr, uint32_t r0, uint32_t lane) {
    const uint32_t g = lane >> 2;
    const uint32_t *u4 = chunk_ptr + 4u * 512u;
    return {
        ld_nc_na_u32(u4 + 4u * r0 + lane),
        ld_nc_na_u32(u4 + 4u * (r0 + 8u) + lane),
        d_ptr[r0 + g],
        d_ptr[r0 + g + 8u],
    };
  }

  struct HdrM2 {
    uint4 qv[2], sv[2], u4;
    half hd;
  };

  CUDA_INLINE static HdrM2 hoist_hdr_m2(
      const uint32_t *chunk_ptr, const half *d_ptr, uint32_t rl, uint32_t) {
    return {
        {ld_nc_na_v4(reinterpret_cast<const uint4 *>(chunk_ptr + 0u * 512u) + rl),
         ld_nc_na_v4(reinterpret_cast<const uint4 *>(chunk_ptr + 1u * 512u) + rl)},
        {ld_nc_na_v4(reinterpret_cast<const uint4 *>(chunk_ptr + 2u * 512u) + rl),
         ld_nc_na_v4(reinterpret_cast<const uint4 *>(chunk_ptr + 3u * 512u) + rl)},
        ld_nc_na_v4(reinterpret_cast<const uint4 *>(chunk_ptr + 4u * 512u) + rl),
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
    const __half2 kNeg1024 = __float2half2_rn(-1024.0f);
    const uint32_t qh0_lo = __shfl_sync(0xffffffffu, hdr.u4_0, base_lane | 0u);
    const uint32_t qh0_hi = __shfl_sync(0xffffffffu, hdr.u4_0, base_lane | 1u);
    const uint32_t sc0_lo = __shfl_sync(0xffffffffu, hdr.u4_0, base_lane | 2u);
    const uint32_t sc0_hi = __shfl_sync(0xffffffffu, hdr.u4_0, base_lane | 3u);
    const uint32_t qh1_lo = __shfl_sync(0xffffffffu, hdr.u4_1, base_lane | 0u);
    const uint32_t qh1_hi = __shfl_sync(0xffffffffu, hdr.u4_1, base_lane | 1u);
    const uint32_t sc1_lo = __shfl_sync(0xffffffffu, hdr.u4_1, base_lane | 2u);
    const uint32_t sc1_hi = __shfl_sync(0xffffffffu, hdr.u4_1, base_lane | 3u);

    const uint32_t sub_in_ks = q >> 1;
    const uint32_t half8 = q & 1u;
    const uint32_t sgn_sh = 4u * half8;

    float p_chunk[kMT][4] = {};
    PRAGMA_UNROLL
    for (uint32_t half_u = 0u; half_u < 2u; half_u++) {
      const uint32_t q_raw0 = ld_nc_na_u32(chunk_ptr + half_u * 512u + 4u * r0 + lane);
      const uint32_t q_raw1 = ld_nc_na_u32(chunk_ptr + half_u * 512u + 4u * (r0 + 8u) + lane);
      const uint32_t s_raw0 = ld_nc_na_u32(chunk_ptr + (2u + half_u) * 512u + 4u * r0 + lane);
      const uint32_t s_raw1 = ld_nc_na_u32(chunk_ptr + (2u + half_u) * 512u + 4u * (r0 + 8u) + lane);
      const uint32_t qh0 = (half_u == 0u) ? qh0_lo : qh0_hi;
      const uint32_t qh1 = (half_u == 0u) ? qh1_lo : qh1_hi;
      const uint32_t sc0 = (half_u == 0u) ? sc0_lo : sc0_hi;
      const uint32_t sc1 = (half_u == 0u) ? sc1_lo : sc1_hi;
      PRAGMA_UNROLL
      for (uint32_t j = 0u; j < 4u; j++) {
        const uint32_t qw0 = __shfl_sync(0xffffffffu, q_raw0, base_lane | j);
        const uint32_t qw1 = __shfl_sync(0xffffffffu, q_raw1, base_lane | j);
        const uint32_t sw0 = __shfl_sync(0xffffffffu, s_raw0, base_lane | j);
        const uint32_t sw1 = __shfl_sync(0xffffffffu, s_raw1, base_lane | j);
        PRAGMA_UNROLL
        for (uint32_t hg = 0u; hg < 2u; hg++) {
          const uint32_t ks = 8u * half_u + 2u * j + hg;
          const uint32_t b_in_w = 2u * hg + sub_in_ks;
          const uint32_t s_in_h = 4u * j + b_in_w;
          const uint32_t idx0 = ((qw0 >> (8u * b_in_w)) & 0xFFu) | (((qh0 >> (2u * s_in_h)) & 3u) << 8);
          const uint32_t idx1 = ((qw1 >> (8u * b_in_w)) & 0xFFu) | (((qh1 >> (2u * s_in_h)) & 3u) << 8);
          const uint32_t pk0 = ReplicatedU64Table<1024u, kCopies>::lookup_half(table_ptr, idx0, half8, copy_off);
          const uint32_t pk1 = ReplicatedU64Table<1024u, kCopies>::lookup_half(table_ptr, idx1, half8, copy_off);
          const uint32_t m0 = ((sw0 >> (8u * b_in_w)) & 0xFFu) >> sgn_sh;
          const uint32_t m1 = ((sw1 >> (8u * b_in_w)) & 0xFFu) >> sgn_sh;
          const uint32_t sc_sh = 4u * (2u * j + hg);
          const __half2 c0 = iq3s_f16::odd_scale(((sc0 >> sc_sh) & 0xFu) << 1);
          const __half2 c1 = iq3s_f16::odd_scale(((sc1 >> sc_sh) & 0xFu) << 1);
          const __half2 nc0 = __hmul2(c0, kNeg1024);
          const __half2 nc1 = __hmul2(c1, kNeg1024);
          uint32_t a[4];
          lattice_detail::decode_u8x4_scaled(pk0, m0 & 0xFu, c0, nc0, a[0], a[2]);
          lattice_detail::decode_u8x4_scaled(pk1, m1 & 0xFu, c1, nc1, a[1], a[3]);
          mma(a, ks, p_chunk);
        }
      }
    }
    fold_scale_m0(0.125f * __half2float(hdr.hd0), 0.125f * __half2float(hdr.hd1), q, live, s_pow2, p_chunk, y_acc);
  }

  static constexpr bool kHasPrefillBf16 = true;
  static constexpr bool kPrefillQtrSharesHalf = true;
  struct PrefillHdr {
    uint32_t u4_0, u4_1;
    uint32_t hd_pair;  // packed fp16 (hd0, hd1) -> 0 spills on 256x128!
  };
  struct PrefillQtr {
    uint32_t q_raw0, q_raw1, s_raw0, s_raw1;
  };
  CUDA_INLINE static PrefillHdr hoist_prefill_hdr(
      const uint32_t *chunk_ptr, const half *d_ptr, uint32_t r0, uint32_t lane) {
    const uint32_t g = lane >> 2;
    const uint32_t *u4 = chunk_ptr + 4u * 512u;
    const uint32_t h0 = static_cast<uint32_t>(__half_as_ushort(d_ptr[r0 + g]));
    const uint32_t h1 = static_cast<uint32_t>(__half_as_ushort(d_ptr[r0 + g + 8u]));
    return {
        ld_nc_na_u32(u4 + 4u * r0 + lane),
        ld_nc_na_u32(u4 + 4u * (r0 + 8u) + lane),
        h0 | (h1 << 16),
    };
  }
  CUDA_INLINE static PrefillQtr load_prefill_qtr(
      const uint32_t *chunk_ptr, const half *, uint32_t r0, uint32_t lane,
      const PrefillHdr &, uint32_t qk) {
    const uint32_t half_u = qk >> 1;
    return {
        ld_nc_na_u32(chunk_ptr + half_u * 512u + 4u * r0 + lane),
        ld_nc_na_u32(chunk_ptr + half_u * 512u + 4u * (r0 + 8u) + lane),
        ld_nc_na_u32(chunk_ptr + (2u + half_u) * 512u + 4u * r0 + lane),
        ld_nc_na_u32(chunk_ptr + (2u + half_u) * 512u + 4u * (r0 + 8u) + lane),
    };
  }
  template <uint32_t kCopies>
  CUDA_INLINE static void decode_k16_bf16(
      const PrefillQtr &qtr, const uint8_t *table_ptr, uint32_t copy_off, uint32_t lane,
      const PrefillHdr &hdr, uint32_t qk, uint32_t ks_in, uint32_t (&a)[4]) {
    const uint32_t g = lane >> 2, q = lane & 3u, base_lane = g << 2;
    const uint32_t half_u = qk >> 1;
    const uint32_t j = 2u * (qk & 1u) + (ks_in >> 1);
    const uint32_t hg = ks_in & 1u;
    const uint32_t qh0 = __shfl_sync(0xffffffffu, hdr.u4_0, base_lane | half_u);
    const uint32_t sc0 = __shfl_sync(0xffffffffu, hdr.u4_0, base_lane | (2u + half_u));
    const uint32_t qh1 = __shfl_sync(0xffffffffu, hdr.u4_1, base_lane | half_u);
    const uint32_t sc1 = __shfl_sync(0xffffffffu, hdr.u4_1, base_lane | (2u + half_u));
    const uint32_t qw0 = __shfl_sync(0xffffffffu, qtr.q_raw0, base_lane | j);
    const uint32_t qw1 = __shfl_sync(0xffffffffu, qtr.q_raw1, base_lane | j);
    const uint32_t sw0 = __shfl_sync(0xffffffffu, qtr.s_raw0, base_lane | j);
    const uint32_t sw1 = __shfl_sync(0xffffffffu, qtr.s_raw1, base_lane | j);
    const uint32_t b_in_w = 2u * hg + (q >> 1), s_in_h = 4u * j + b_in_w;
    const uint32_t half8 = q & 1u, sgn_sh = 4u * half8;
    const uint32_t idx0 = ((qw0 >> (8u * b_in_w)) & 0xFFu) | (((qh0 >> (2u * s_in_h)) & 3u) << 8);
    const uint32_t idx1 = ((qw1 >> (8u * b_in_w)) & 0xFFu) | (((qh1 >> (2u * s_in_h)) & 3u) << 8);
    const uint32_t pk0 = ReplicatedU64Table<1024u, kCopies>::lookup_half(table_ptr, idx0, half8, copy_off);
    const uint32_t pk1 = ReplicatedU64Table<1024u, kCopies>::lookup_half(table_ptr, idx1, half8, copy_off);
    const uint32_t m0 = ((sw0 >> (8u * b_in_w)) & 0xFFu) >> sgn_sh;
    const uint32_t m1 = ((sw1 >> (8u * b_in_w)) & 0xFFu) >> sgn_sh;
    const uint32_t sc_sh = 4u * (2u * j + hg);
    const float d0 = 0.125f * __half2float(__ushort_as_half(static_cast<unsigned short>(hdr.hd_pair & 0xFFFFu)));
    const float d1 = 0.125f * __half2float(__ushort_as_half(static_cast<unsigned short>(hdr.hd_pair >> 16)));
    const float ds0 = d0 * static_cast<float>(2u * ((sc0 >> sc_sh) & 0xFu) + 1u);
    const float ds1 = d1 * static_cast<float>(2u * ((sc1 >> sc_sh) & 0xFu) + 1u);
    lattice_detail::decode_u8x4_bf16(pk0, m0 & 0xFu, ds0, a[0], a[2]);
    lattice_detail::decode_u8x4_bf16(pk1, m1 & 0xFu, ds1, a[1], a[3]);
  }

  template <uint32_t kCopies, uint32_t kT, class MmaM2>
  CUDA_INLINE static void accumulate_m2(
      const uint32_t *, const half *, const uint8_t *table_ptr, uint32_t copy_off,
      uint32_t, uint32_t, uint32_t live,
      const HdrM2 &hdr,
      const float (*)[1u], const float *s_pow2,
      MmaM2 &&mma, float (&y_acc)[4]) {
    const __half2 kNeg1024 = __float2half2_rn(-1024.0f);
    float p_chunk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    PRAGMA_UNROLL
    for (uint32_t half_u = 0u; half_u < 2u; half_u++) {
      const uint4 qv = hdr.qv[half_u];
      const uint4 sv = hdr.sv[half_u];
      const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
      const uint32_t sw[4] = {sv.x, sv.y, sv.z, sv.w};
      const uint32_t qh = (half_u == 0u) ? hdr.u4.x : hdr.u4.y;
      const uint32_t sc = (half_u == 0u) ? hdr.u4.z : hdr.u4.w;
      PRAGMA_UNROLL
      for (uint32_t j = 0u; j < 4u; j++) {
        PRAGMA_UNROLL
        for (uint32_t b = 0u; b < 4u; b++) {
          const uint32_t s_in_h = 4u * j + b;
          const uint32_t sub_g = 16u * half_u + s_in_h;
          const uint32_t idx = ((qw[j] >> (8u * b)) & 0xFFu) | (((qh >> (2u * s_in_h)) & 3u) << 8);
          const uint2 pk = ReplicatedU64Table<1024u, kCopies>::lookup(table_ptr, idx, copy_off);
          const uint32_t m8 = (sw[j] >> (8u * b)) & 0xFFu;
          const __half2 c = iq3s_f16::odd_scale(((sc >> (4u * (s_in_h >> 1))) & 0xFu) << 1);
          const __half2 nc = __hmul2(c, kNeg1024);
          uint32_t a0 = 0u, a2 = 0u, b0 = 0u, b2 = 0u;
          lattice_detail::decode_u8x4_scaled(pk.x, m8 & 0xFu, c, nc, a0, a2);
          mma(a0, a2, 2u * sub_g, p_chunk);
          lattice_detail::decode_u8x4_scaled(pk.y, (m8 >> 4) & 0xFu, c, nc, b0, b2);
          mma(b0, b2, 2u * sub_g + 1u, p_chunk);
        }
      }
    }
    fold_scale_m2(0.125f * __half2float(hdr.hd), live, s_pow2, p_chunk, y_acc);
  }
};

// =================================================================================================
// 5. TraitIQ3XXS (98 B / 256w = 3.0625 bpw — head dscale + 4U qs[64B] + 2U scales[8xu32], 256-entry u8x4 LUT)
// w = (0.25 * d) * (1 + 2*gs) * sign * grid[{4,12,20,28,36,44,52,62}].
// =================================================================================================

struct TraitIQ3XXS : FormatTraitBase {
  static constexpr uint32_t kWords = 24u, kUnits = 6u, kTail = 0u;
  static constexpr bool kHasDscale = true;
  static constexpr KOrder kActKOrder = KOrder::kNatural;
  static constexpr uint32_t kMinGroups = 0u;

  static constexpr bool kNeedsTable = true;
  static constexpr uint32_t kTableEntries = 256u;
  static constexpr uint32_t kTableEntryBytes = 4u;
  static constexpr uint32_t kTableBytesPerCopy = kTableEntries * kTableEntryBytes;

  template <uint32_t kCopies>
  CUDA_INLINE static uint32_t table_copy_offset(uint32_t lane) {
    return ReplicatedU32Table<256u, kCopies>::copy_offset(lane);
  }

  template <uint32_t kCopies>
  CUDA_INLINE static void init_table(const void *g_table, uint8_t *s_table) {
    ReplicatedU32Table<256u, kCopies>::load(g_table, s_table);
  }

  struct HdrM0 {
    uint32_t sc0_lo, sc0_hi, sc1_lo, sc1_hi;  // lane q holds group q (u4) & group 4+q (u5)
    half hd0, hd1;
  };

  CUDA_INLINE static HdrM0 hoist_hdr_m0(
      const uint32_t *chunk_ptr, const half *d_ptr, uint32_t r0, uint32_t lane) {
    const uint32_t g = lane >> 2;
    return {
        ld_nc_na_u32(chunk_ptr + 4u * 512u + 4u * r0 + lane),
        ld_nc_na_u32(chunk_ptr + 5u * 512u + 4u * r0 + lane),
        ld_nc_na_u32(chunk_ptr + 4u * 512u + 4u * (r0 + 8u) + lane),
        ld_nc_na_u32(chunk_ptr + 5u * 512u + 4u * (r0 + 8u) + lane),
        d_ptr[r0 + g],
        d_ptr[r0 + g + 8u],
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
    const __half2 kNeg1024 = __float2half2_rn(-1024.0f);
    const uint32_t sgn_half_sh = 4u * (q & 1u);

    float p_chunk[kMT][4] = {};
    PRAGMA_UNROLL
    for (uint32_t u = 0u; u < 4u; u++) {
      const uint32_t *up = chunk_ptr + u * 512u;
      const uint32_t q_raw0 = ld_nc_na_u32(up + 4u * r0 + lane);
      const uint32_t q_raw1 = ld_nc_na_u32(up + 4u * (r0 + 8u) + lane);
      const uint32_t sc_src0 = (u < 2u) ? hdr.sc0_lo : hdr.sc0_hi;
      const uint32_t sc_src1 = (u < 2u) ? hdr.sc1_lo : hdr.sc1_hi;
      PRAGMA_UNROLL
      for (uint32_t p = 0u; p < 2u; p++) {
        const uint32_t G = 2u * u + p;
        const uint32_t sc0 = __shfl_sync(0xffffffffu, sc_src0, base_lane | (G & 3u));
        const uint32_t sc1 = __shfl_sync(0xffffffffu, sc_src1, base_lane | (G & 3u));
        const __half2 c0 = iq3s_f16::odd_scale(((sc0 >> 28) & 0xFu) << 1);
        const __half2 c1 = iq3s_f16::odd_scale(((sc1 >> 28) & 0xFu) << 1);
        const __half2 nc0 = __hmul2(c0, kNeg1024);
        const __half2 nc1 = __hmul2(c1, kNeg1024);
        PRAGMA_UNROLL
        for (uint32_t hg = 0u; hg < 2u; hg++) {
          const uint32_t j = 2u * p + hg;
          const uint32_t qw0 = __shfl_sync(0xffffffffu, q_raw0, base_lane | j);
          const uint32_t qw1 = __shfl_sync(0xffffffffu, q_raw1, base_lane | j);
          const uint32_t pk0 = ReplicatedU32Table<256u, kCopies>::lookup(table_ptr, (qw0 >> (8u * q)) & 0xFFu, copy_off);
          const uint32_t pk1 = ReplicatedU32Table<256u, kCopies>::lookup(table_ptr, (qw1 >> (8u * q)) & 0xFFu, copy_off);
          const uint32_t s_chunk = 2u * hg + (q >> 1);
          const uint32_t s4_0 = lattice_detail::restore_ksigns((sc0 >> (7u * s_chunk)) & 0x7Fu) >> sgn_half_sh;
          const uint32_t s4_1 = lattice_detail::restore_ksigns((sc1 >> (7u * s_chunk)) & 0x7Fu) >> sgn_half_sh;
          uint32_t a[4];
          lattice_detail::decode_u8x4_scaled(pk0, s4_0, c0, nc0, a[0], a[2]);
          lattice_detail::decode_u8x4_scaled(pk1, s4_1, c1, nc1, a[1], a[3]);
          mma(a, 2u * G + hg, p_chunk);
        }
      }
    }
    fold_scale_m0(0.25f * __half2float(hdr.hd0), 0.25f * __half2float(hdr.hd1), q, live, s_pow2, p_chunk, y_acc);
  }

  static constexpr bool kHasPrefillBf16 = true;
  struct PrefillHdr {
    uint32_t sc0_lo, sc0_hi, sc1_lo, sc1_hi;
    float d0, d1;
  };
  struct PrefillQtr {
    uint32_t q_raw0, q_raw1;
  };
  CUDA_INLINE static PrefillHdr hoist_prefill_hdr(
      const uint32_t *chunk_ptr, const half *d_ptr, uint32_t r0, uint32_t lane) {
    const uint32_t g = lane >> 2;
    return {
        ld_nc_na_u32(chunk_ptr + 4u * 512u + 4u * r0 + lane),
        ld_nc_na_u32(chunk_ptr + 5u * 512u + 4u * r0 + lane),
        ld_nc_na_u32(chunk_ptr + 4u * 512u + 4u * (r0 + 8u) + lane),
        ld_nc_na_u32(chunk_ptr + 5u * 512u + 4u * (r0 + 8u) + lane),
        0.25f * __half2float(d_ptr[r0 + g]),
        0.25f * __half2float(d_ptr[r0 + g + 8u]),
    };
  }
  CUDA_INLINE static PrefillQtr load_prefill_qtr(
      const uint32_t *chunk_ptr, const half *, uint32_t r0, uint32_t lane,
      const PrefillHdr &, uint32_t qk) {
    const uint32_t *up = chunk_ptr + qk * 512u;
    return {ld_nc_na_u32(up + 4u * r0 + lane), ld_nc_na_u32(up + 4u * (r0 + 8u) + lane)};
  }
  template <uint32_t kCopies>
  CUDA_INLINE static void decode_k16_bf16(
      const PrefillQtr &qtr, const uint8_t *table_ptr, uint32_t copy_off, uint32_t lane,
      const PrefillHdr &hdr, uint32_t qk, uint32_t ks_in, uint32_t (&a)[4]) {
    const uint32_t g = lane >> 2, q = lane & 3u, base_lane = g << 2;
    const uint32_t p = ks_in >> 1, hg = ks_in & 1u, G = 2u * qk + p;
    const uint32_t sc_src0 = (qk < 2u) ? hdr.sc0_lo : hdr.sc0_hi;
    const uint32_t sc_src1 = (qk < 2u) ? hdr.sc1_lo : hdr.sc1_hi;
    const uint32_t sc0 = __shfl_sync(0xffffffffu, sc_src0, base_lane | (G & 3u));
    const uint32_t sc1 = __shfl_sync(0xffffffffu, sc_src1, base_lane | (G & 3u));
    const uint32_t qw0 = __shfl_sync(0xffffffffu, qtr.q_raw0, base_lane | ks_in);
    const uint32_t qw1 = __shfl_sync(0xffffffffu, qtr.q_raw1, base_lane | ks_in);
    const uint32_t pk0 = ReplicatedU32Table<256u, kCopies>::lookup(table_ptr, (qw0 >> (8u * q)) & 0xFFu, copy_off);
    const uint32_t pk1 = ReplicatedU32Table<256u, kCopies>::lookup(table_ptr, (qw1 >> (8u * q)) & 0xFFu, copy_off);
    const uint32_t s_chunk = 2u * hg + (q >> 1), sgn_half_sh = 4u * (q & 1u);
    const uint32_t s4_0 = lattice_detail::restore_ksigns((sc0 >> (7u * s_chunk)) & 0x7Fu) >> sgn_half_sh;
    const uint32_t s4_1 = lattice_detail::restore_ksigns((sc1 >> (7u * s_chunk)) & 0x7Fu) >> sgn_half_sh;
    const float ds0 = hdr.d0 * static_cast<float>(2u * ((sc0 >> 28) & 0xFu) + 1u);
    const float ds1 = hdr.d1 * static_cast<float>(2u * ((sc1 >> 28) & 0xFu) + 1u);
    lattice_detail::decode_u8x4_bf16(pk0, s4_0 & 0xFu, ds0, a[0], a[2]);
    lattice_detail::decode_u8x4_bf16(pk1, s4_1 & 0xFu, ds1, a[1], a[3]);
  }

  struct HdrM2 {
    uint4 qv[4];
    uint4 sc_lo, sc_hi;
    half hd;
  };

  CUDA_INLINE static HdrM2 hoist_hdr_m2(
      const uint32_t *chunk_ptr, const half *d_ptr, uint32_t rl, uint32_t) {
    HdrM2 h{};
    PRAGMA_UNROLL
    for (uint32_t u = 0u; u < 4u; u++) {
      h.qv[u] = ld_nc_na_v4(reinterpret_cast<const uint4 *>(chunk_ptr + u * 512u) + rl);
    }
    h.sc_lo = ld_nc_na_v4(reinterpret_cast<const uint4 *>(chunk_ptr + 4u * 512u) + rl);
    h.sc_hi = ld_nc_na_v4(reinterpret_cast<const uint4 *>(chunk_ptr + 5u * 512u) + rl);
    h.hd = d_ptr[rl];
    return h;
  }

  template <uint32_t kCopies, uint32_t kT, class MmaM2>
  CUDA_INLINE static void accumulate_m2(
      const uint32_t *, const half *, const uint8_t *table_ptr, uint32_t copy_off,
      uint32_t, uint32_t, uint32_t live,
      const HdrM2 &hdr,
      const float (*)[1u], const float *s_pow2,
      MmaM2 &&mma, float (&y_acc)[4]) {
    const __half2 kNeg1024 = __float2half2_rn(-1024.0f);
    const uint32_t scw[8] = {hdr.sc_lo.x, hdr.sc_lo.y, hdr.sc_lo.z, hdr.sc_lo.w,
                             hdr.sc_hi.x, hdr.sc_hi.y, hdr.sc_hi.z, hdr.sc_hi.w};

    float p_chunk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    PRAGMA_UNROLL
    for (uint32_t u = 0u; u < 4u; u++) {
      const uint4 qv = hdr.qv[u];
      const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
      PRAGMA_UNROLL
      for (uint32_t p = 0u; p < 2u; p++) {
        const uint32_t G = 2u * u + p;
        const uint32_t sc = scw[G];
        const __half2 c = iq3s_f16::odd_scale(((sc >> 28) & 0xFu) << 1);
        const __half2 nc = __hmul2(c, kNeg1024);
        PRAGMA_UNROLL
        for (uint32_t hg = 0u; hg < 2u; hg++) {
          const uint32_t word = qw[2u * p + hg];
          PRAGMA_UNROLL
          for (uint32_t b = 0u; b < 4u; b++) {
            const uint32_t pk = ReplicatedU32Table<256u, kCopies>::lookup(table_ptr, (word >> (8u * b)) & 0xFFu, copy_off);
            const uint32_t s_chunk = 2u * hg + (b >> 1);
            const uint32_t s4 = lattice_detail::restore_ksigns((sc >> (7u * s_chunk)) & 0x7Fu) >> (4u * (b & 1u));
            uint32_t a0 = 0u, a2 = 0u;
            lattice_detail::decode_u8x4_scaled(pk, s4, c, nc, a0, a2);
            mma(a0, a2, 8u * G + 4u * hg + b, p_chunk);
          }
        }
      }
    }
    fold_scale_m2(0.25f * __half2float(hdr.hd), live, s_pow2, p_chunk, y_acc);
  }
};

}  // namespace sm120_unified
