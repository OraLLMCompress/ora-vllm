#pragma once

// Unified Format-Agnostic Grouped MoE Exact-BF16 Prefill Engine (parameterized on FormatTrait).
//
// ZERO format conditionals, ZERO HBM weight workspace (reads the exact same resident native-bpw
// exact_wire copy used by P1 / Option-B decode!), ZERO activation pre-pass buffers (consumes raw BF16 x).
//
// Architecture (cross-arch SM80, SM86, SM87, SM89, SM90, SM120, SM121 — ZERO SM10x tensor-core/TMA/clusters;
// SM75 routes prefill through P1 Mode 0 exact-FP16 MMA):
//   - 8 warps / CTA (256 threads), kTileN in {128, 256} (1 or 2 N16 strips/warp -> 0.5 LDS.64/HMMA!)
//   - kT in {16, 32, 64} tokens/tile (compact grouped routing via sm120_moe_route)
//   - 3-stage K=64 cp.async.ca ring buffer (6/12/24 KiB)
//     -> Total SMEM <= 48 KiB across ALL 16 formats (even with IQ2_S 8 KiB LUT!)
//   - Overlaps FormatTrait::hoist_prefill_hdr + load_prefill_qtr weight LDGs with s_x cp.async
//   - Zero-extra-SMEM chunked coalesced uint4 (16B = 8 BF16) epilogue reusing dead s_x
//
// FormatTrait contract (implemented once per trait, zero duplicated pipeline code):
//   static constexpr bool kHasPrefillBf16 = true;
//   struct PrefillHdr { ... };
//   struct PrefillQtr { ... };
//   static PrefillHdr hoist_prefill_hdr(const uint32_t *chunk_ptr, const half *d_ptr, uint32_t r0, uint32_t lane);
//   static PrefillQtr load_prefill_qtr(const uint32_t *chunk_ptr, const half *d_ptr, uint32_t r0, uint32_t lane,
//                                      const PrefillHdr &hdr, uint32_t qk);
//   template <uint32_t kCopies>
//   static void decode_k16_bf16(const PrefillQtr &qtr, const uint8_t *table_ptr, uint32_t copy_off,
//                               uint32_t lane, const PrefillHdr &hdr, uint32_t qk, uint32_t ks_in,
//                               uint32_t (&a)[4]);

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>


#include "common.cuh"
#include "format_trait.cuh"

namespace sm120_unified {

template <uint32_t kShapeK, uint32_t kT, uint32_t kThreads, bool kGroupedSrc>
CUDA_INLINE void stage_k64_bf16(
    const __nv_bfloat16 *x,
    const uint32_t (&my_sr)[((kT * 8u + kThreads - 1u) / kThreads)],
    uint32_t slot_base,
    uint32_t live,
    uint32_t st,
    uint2 *__restrict__ s_x_buf) {
  // kThreads copy kT x 8 uint4 (64 BF16 = 128 B = 1 cache line per token), XOR-swizzled
  // for 100% bank-conflict-free cp.async.16 and direct LDS.64 (0 SHFL overhead, <=128 regs -> 16 warps/SM!).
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
    const uint32_t sr = kGroupedSrc ? (slot_base + tok) : my_sr[it];
    const __nv_bfloat16 *src = valid ? (x + static_cast<size_t>(sr) * kShapeK + st_col) : x;
    cp_async_16_ca(&s_x_buf[mt * 128u + ks_v * 32u + 4u * ts + q_off], src, valid);
  }
  cp_async_commit();
}

// Large tiles (>512 output elements/warp, i.e. 256x32 and 128x64) need >128 regs under strict IEEE
// math + PDL-safe coherent loads on Q5_K/IQ3_S/IQ1_S; use minBlocks=1 so ptxas never spills to local
// memory while formats fitting in <=128 regs still achieve 2 CTAs/SM dynamically at runtime.
constexpr uint32_t kPrefillBf16MinBlocksArea = 512u;

template <
    class Trait,
    uint32_t kShapeN,
    uint32_t kShapeK,
    uint32_t kTileN,
    uint32_t kT,
    uint32_t kCopies,
    bool kGroupedSrc,
    uint32_t kWarpsM = 1u,
    uint32_t kWarpsN = 8u>
__global__ void __launch_bounds__(
    kWarpsM * kWarpsN * 32u,
    (kWarpsM * kWarpsN <= 8u && (kTileN / kWarpsN) * (kT / kWarpsM) <= kPrefillBf16MinBlocksArea) ? 2 : 1)
p1_prefill_bf16_kernel(
    const __nv_bfloat16 *x,
    const int32_t *__restrict__ wire,
    const half *__restrict__ dscale,
    const void *__restrict__ g_table,
    const int32_t *meta,
    __nv_bfloat16 *__restrict__ y,
    uint32_t m,
    uint32_t topk,
    uint32_t e_off,
    uint32_t e_local,
    uint32_t max_tiles,
    const int32_t *expert_remap,
    uint32_t remap_len,
    uint32_t y_stride,
    const uint64_t *__restrict__ expert_wire_ptrs) {
  static_assert(Trait::kHasPrefillBf16, "FormatTrait must implement BF16 prefill hooks");
  static_assert(kShapeN % 128u == 0u && kShapeN % kTileN == 0u && kShapeK % 256u == 0u);
  static_assert(kTileN == 128u || kTileN == 256u);
  static_assert(kT == 16u || kT == 32u || kT == 64u);
  static_assert(kWarpsM == 1u || kWarpsM == 2u || kWarpsM == 4u);
  static_assert(kWarpsN == 4u || kWarpsN == 8u);
  static_assert(kTileN % (kWarpsN * 16u) == 0u && kT % (kWarpsM * 8u) == 0u);
  static_assert(Trait::kWords == 4u * Trait::kUnits + Trait::kTail);

  constexpr uint32_t kRB = kShapeN / 128u;
  constexpr uint32_t kKB = kShapeK / 256u;
  constexpr uint32_t kStEnd = 4u * kKB;
  constexpr uint32_t kWarps = kWarpsM * kWarpsN;
  constexpr uint32_t kThreads = kWarps * 32u;
  constexpr uint32_t kNStrips = (kTileN / kWarpsN) / 16u;  // 1 (16 rows/warp) or 2 (32 rows/warp = 0.5 LDS/HMMA)
  static_assert(kNStrips == 1u || kNStrips == 2u);
  constexpr uint32_t kMT = kT / 8u;
  constexpr uint32_t kMT_warp = kMT / kWarpsM;
  static_assert(kMT_warp >= 2u && (kMT_warp & 1u) == 0u);
  constexpr uint32_t kStages = 3u;  // 6/12/24/48 KiB (<= 56 KiB w/ 8 KiB LUT; <= 99 KiB cap on SM80..SM121!)
  constexpr uint32_t kChunkWords = Trait::kWords * 128u;

  extern __shared__ __align__(16) uint8_t s_table[];
  __shared__ alignas(16) uint2 s_x[kStages][kMT * 128u];
  __shared__ uint32_t s_src_row[kGroupedSrc ? 1u : kT];

  pdl_wait();
  if (threadIdx.x == 0u) pdl_launch_dependents();

  const uint32_t row_tile = blockIdx.x;
  const uint32_t tile = blockIdx.y;

  const uint32_t num_tiles = static_cast<uint32_t>(load_i32_coh(meta + 0));
  const uint32_t meta_max_tiles = static_cast<uint32_t>(load_i32_coh(meta + 1));
  const uint32_t meta_pairs = static_cast<uint32_t>(load_i32_coh(meta + 2));
  const uint32_t meta_kt = static_cast<uint32_t>(load_i32_coh(meta + 3));
  const uint32_t meta_e_off = static_cast<uint32_t>(load_i32_coh(meta + 4));
  const uint32_t meta_e_local = static_cast<uint32_t>(load_i32_coh(meta + 5));
  const bool has_remap = (expert_remap != nullptr);
  const uint32_t expected_span = has_remap ? remap_len : e_local;
  const uint32_t pairs = m * topk;
  if (e_local == 0u || e_local > kRouteMaxExperts || e_off > 0x7FFFFFFFu ||
      static_cast<uint64_t>(e_off) + static_cast<uint64_t>(e_local) > 0x7FFFFFFFu ||
      (has_remap && (remap_len == 0u || remap_len > kRouteMaxExperts ||
                     static_cast<uint64_t>(e_off) + static_cast<uint64_t>(remap_len) > 0x7FFFFFFFu)) ||
      (!has_remap && remap_len != 0u) ||
      y_stride < kShapeN || (y_stride & 7u) != 0u ||
      meta_max_tiles != max_tiles || meta_pairs != pairs || meta_kt != kT ||
      meta_e_off != e_off || meta_e_local != expected_span || num_tiles > max_tiles) {
    if (threadIdx.x == 0u) __trap();
    return;
  }
  if (tile >= num_tiles) return;

  const int32_t *tile_expert = meta + kMetaHead;
  const int32_t *tile_live = tile_expert + max_tiles;
  const int32_t *pair_of_slot = tile_live + max_tiles + pairs;
  const uint32_t live = static_cast<uint32_t>(load_i32_coh(tile_live + tile));
  if (live == 0u || live > kT) {
    if (threadIdx.x == 0u) __trap();
    return;
  }
  uint32_t expert = 0u;
  bool remap_bad = false;
  if (!resolve_remapped_expert(
          load_i32_coh(tile_expert + tile), expert_remap, remap_len, e_local, expert, remap_bad)) {
    if (remap_bad && threadIdx.x == 0u) __trap();
    return;
  }

  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t wid_m = wid / kWarpsN;
  const uint32_t wid_n = wid & (kWarpsN - 1u);
  const uint32_t mt_base = wid_m * kMT_warp;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t g = lane >> 2;
  const uint32_t q = lane & 3u;
  const uint32_t slot_base = tile * kT;

  // Pre-resolve each thread's assigned source token row(s) directly into registers (0 s_src_row SMEM traffic in K-loop!).
  constexpr uint32_t kStageIters = (kT * 8u + kThreads - 1u) / kThreads;
  uint32_t my_sr[kStageIters] = {};
  if constexpr (!kGroupedSrc) {
    if (threadIdx.x < live) {
      const uint32_t p = static_cast<uint32_t>(load_i32_coh(pair_of_slot + slot_base + threadIdx.x));
      if (p >= pairs) __trap();
      s_src_row[threadIdx.x] = p / topk;
    }
  }
  if constexpr (Trait::kNeedsTable && kCopies > 0u) {
    Trait::template init_table<kCopies>(g_table, s_table);
  }
  __syncthreads();
  if constexpr (!kGroupedSrc) {
    PRAGMA_UNROLL
    for (uint32_t it = 0u; it < kStageIters; it++) {
      const uint32_t tok = (it * kThreads + threadIdx.x) >> 3;
      my_sr[it] = (tok < live) ? s_src_row[tok] : 0u;
    }
  }

  // Prime multi-stage K=64 cp.async pipeline (zero wait yet — overlapped with kc=0 hdr+qtr weight LDGs!).
  stage_k64_bf16<kShapeK, kT, kThreads, kGroupedSrc>(x, my_sr, slot_base, live, 0u, s_x[0]);
  if constexpr (kStages == 3u) {
    stage_k64_bf16<kShapeK, kT, kThreads, kGroupedSrc>(x, my_sr, slot_base, live, 1u, s_x[1]);
  }

  const uint32_t copy_off =
      Trait::kNeedsTable ? Trait::template table_copy_offset<kCopies>(lane) : 0u;
  const uint8_t *table_ptr =
      Trait::kNeedsTable
          ? ((kCopies == 0u) ? reinterpret_cast<const uint8_t *>(g_table) : s_table)
          : nullptr;

  const uint32_t global_row_base = row_tile * kTileN;
  // Each N-warp owns kNStrips * 16 contiguous rows -> NEVER crosses a 128-row rb boundary!
  const uint32_t warp_row_base = global_row_base + wid_n * (16u * kNStrips);
  const uint32_t rb_w = warp_row_base >> 7;
  const uint32_t r0 = warp_row_base & 127u;
  const uint32_t *expert_wire_base =
      (expert_wire_ptrs != nullptr)
          ? reinterpret_cast<const uint32_t *>(__ldg(expert_wire_ptrs + expert))
          : (reinterpret_cast<const uint32_t *>(wire) +
             static_cast<size_t>(expert * kRB) * kKB * kChunkWords);
  const uint32_t *expert_rb_wire =
      expert_wire_base + static_cast<size_t>(rb_w) * kKB * kChunkWords;
  const half *expert_rb_dscale =
      Trait::kHasDscale ? (dscale + static_cast<size_t>((expert * kRB + rb_w) * kKB) * 128u) : nullptr;

  float acc0[kMT_warp][4] = {};
  float acc1[kNStrips == 2u ? kMT_warp : 1u][4] = {};

  uint32_t cur_buf = 0u;
#pragma unroll 1
  for (uint32_t kc = 0u; kc < kKB; kc++) {
    // Keep tiny kKB (K<=512 -> kKB<=2) as a true loop on 1-strip tiles so ptxas does not peel/collapse kc.
    if constexpr (kKB <= 2u && kNStrips == 1u) {
      asm volatile("" : "+r"(kc));
    }
    const uint32_t *chunk_ptr = expert_rb_wire + static_cast<size_t>(kc) * kChunkWords;
    const half *d_ptr = Trait::kHasDscale ? (expert_rb_dscale + static_cast<size_t>(kc) * 128u) : nullptr;
    const typename Trait::PrefillHdr hdr0 = Trait::hoist_prefill_hdr(chunk_ptr, d_ptr, r0, lane);
    typename Trait::PrefillHdr hdr1{};
    if constexpr (kNStrips == 2u) {
      hdr1 = Trait::hoist_prefill_hdr(chunk_ptr, d_ptr, r0 + 16u, lane);
    }

    PRAGMA_UNROLL
    for (uint32_t qk = 0u; qk < 4u; qk++) {
      const uint32_t st = 4u * kc + qk;
      const typename Trait::PrefillQtr qtr0 = Trait::load_prefill_qtr(chunk_ptr, d_ptr, r0, lane, hdr0, qk);
      typename Trait::PrefillQtr qtr1{};
      if constexpr (kNStrips == 2u) {
        qtr1 = Trait::load_prefill_qtr(chunk_ptr, d_ptr, r0 + 16u, lane, hdr1, qk);
      }

      if constexpr (kStages == 3u) {
        if (st + 1u < kStEnd) {
          cp_async_wait<1>();
        } else {
          cp_async_wait<0>();
        }
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();

      const uint32_t buf_use = cur_buf;
      if constexpr (kStages == 3u) {
        cur_buf = (cur_buf == 2u) ? 0u : (cur_buf + 1u);
        const uint32_t issue_st = st + 2u;
        if (issue_st < kStEnd) {
          const uint32_t issue_buf = (buf_use == 0u) ? 2u : (buf_use - 1u);
          stage_k64_bf16<kShapeK, kT, kThreads, kGroupedSrc>(x, my_sr, slot_base, live, issue_st, s_x[issue_buf]);
        }
      } else {
        cur_buf ^= 1u;
        const uint32_t issue_st = st + 1u;
        if (issue_st < kStEnd) {
          stage_k64_bf16<kShapeK, kT, kThreads, kGroupedSrc>(x, my_sr, slot_base, live, issue_st, s_x[buf_use ^ 1u]);
        }
      }

      const uint2 *sx_cur = s_x[buf_use] + mt_base * 128u;
      PRAGMA_UNROLL
      for (uint32_t ks_in = 0u; ks_in < 4u; ks_in++) {
        uint32_t a0[4];
        uint32_t a1[4];
        Trait::template decode_k16_bf16<kCopies>(qtr0, table_ptr, copy_off, lane, hdr0, qk, ks_in, a0);
        if constexpr (kNStrips == 2u) {
          Trait::template decode_k16_bf16<kCopies>(qtr1, table_ptr, copy_off, lane, hdr1, qk, ks_in, a1);
        }
        const uint32_t sl = lane ^ (ks_in << 2);
        const uint2 *sx_ks = sx_cur + ks_in * 32u + sl;
        // Branch-free software-pipelined LDS.64 double-buffer (0 BRA inside HMMA stream!).
        uint2 xv0 = sx_ks[0];
        uint2 xv1 = sx_ks[128u];
        PRAGMA_UNROLL
        for (uint32_t mt = 0u; mt < kMT_warp; mt += 2u) {
          uint2 nx0 = make_uint2(0u, 0u), nx1 = make_uint2(0u, 0u);
          if (mt + 2u < kMT_warp) {
            nx0 = sx_ks[(mt + 2u) * 128u];
            nx1 = sx_ks[(mt + 3u) * 128u];
          }
          const uint32_t b0[2] = {xv0.x, xv0.y};
          const uint32_t b1[2] = {xv1.x, xv1.y};
          mma_m16n8k16_f32_bf16(a0, b0, acc0[mt]);
          mma_m16n8k16_f32_bf16(a0, b1, acc0[mt + 1u]);
          if constexpr (kNStrips == 2u) {
            mma_m16n8k16_f32_bf16(a1, b0, acc1[mt]);
            mma_m16n8k16_f32_bf16(a1, b1, acc1[mt + 1u]);
          }
          xv0 = nx0;
          xv1 = nx1;
        }
      }
    }
  }

  // Zero-extra-SMEM chunked coalesced uint4 (16B = 8 BF16) epilogue reusing dead s_x!
  constexpr uint32_t kEpiStride = kTileN + 8u;
  constexpr uint32_t kVecsPerRow = kTileN / 8u;
  constexpr uint32_t kMaxEpiTok = static_cast<uint32_t>(sizeof(s_x) / (kEpiStride * sizeof(__nv_bfloat16)));
  constexpr uint32_t kEpiMT_raw = kMaxEpiTok / 8u;
  constexpr uint32_t kEpiMT =
      (kEpiMT_raw >= kMT) ? kMT
      : ((kEpiMT_raw >= 8u && (kMT % 8u == 0u)) ? 8u
         : ((kEpiMT_raw >= 6u && (kMT % 6u == 0u)) ? 6u
            : ((kEpiMT_raw >= 4u && (kMT % 4u == 0u)) ? 4u
               : ((kEpiMT_raw >= 2u && (kMT % 2u == 0u)) ? 2u : 1u))));
  static_assert(kEpiMT >= 1u && (kMT % kEpiMT == 0u));

  __nv_bfloat16 *s_epi = reinterpret_cast<__nv_bfloat16 *>(s_x);
  // On 1-strip tiles (128x64), recompute epilogue lane coords after K-loop to save 3 regs across K-loop (0 spills at K=256!).
  const uint32_t epi_g = (kNStrips == 1u) ? ((threadIdx.x & 31u) >> 2) : g;
  const uint32_t epi_q = (kNStrips == 1u) ? (threadIdx.x & 3u) : q;
  const uint32_t epi_wid_n = (kNStrips == 1u) ? ((threadIdx.x >> 5) & (kWarpsN - 1u)) : wid_n;
  const uint32_t r_cta0 = epi_wid_n * (16u * kNStrips) + epi_g;
  static_assert((kEpiMT >= kMT_warp && (kEpiMT % kMT_warp == 0u)) || (kMT_warp % kEpiMT == 0u));
  PRAGMA_UNROLL
  for (uint32_t base_mt = 0u; base_mt < kMT; base_mt += kEpiMT) {
    const uint32_t base_tok = 8u * base_mt;
    if (base_tok >= live) break;
    const uint32_t chunk_live = min(8u * kEpiMT, live - base_tok);
    __syncthreads();
    if constexpr (kEpiMT >= kMT_warp) {
      if (mt_base >= base_mt && mt_base < base_mt + kEpiMT) {
        const uint32_t lm_off = mt_base - base_mt;
        PRAGMA_UNROLL
        for (uint32_t lmt = 0u; lmt < kMT_warp; lmt++) {
          const uint32_t lt0 = 8u * (lm_off + lmt) + 2u * epi_q, lt1 = lt0 + 1u;
          if (lt0 < chunk_live) {
            s_epi[lt0 * kEpiStride + r_cta0] = f32_to_bf16_rn(acc0[lmt][0]);
            s_epi[lt0 * kEpiStride + r_cta0 + 8u] = f32_to_bf16_rn(acc0[lmt][2]);
            if constexpr (kNStrips == 2u) {
              s_epi[lt0 * kEpiStride + r_cta0 + 16u] = f32_to_bf16_rn(acc1[lmt][0]);
              s_epi[lt0 * kEpiStride + r_cta0 + 24u] = f32_to_bf16_rn(acc1[lmt][2]);
            }
          }
          if (lt1 < chunk_live) {
            s_epi[lt1 * kEpiStride + r_cta0] = f32_to_bf16_rn(acc0[lmt][1]);
            s_epi[lt1 * kEpiStride + r_cta0 + 8u] = f32_to_bf16_rn(acc0[lmt][3]);
            if constexpr (kNStrips == 2u) {
              s_epi[lt1 * kEpiStride + r_cta0 + 16u] = f32_to_bf16_rn(acc1[lmt][1]);
              s_epi[lt1 * kEpiStride + r_cta0 + 24u] = f32_to_bf16_rn(acc1[lmt][3]);
            }
          }
        }
      }
    } else {
      const uint32_t sub_base = base_mt % kMT_warp;
      if (mt_base == (base_mt - sub_base)) {
        PRAGMA_UNROLL
        for (uint32_t lm = 0u; lm < kEpiMT; lm++) {
          const uint32_t lmt = sub_base + lm;
          const uint32_t lt0 = 8u * lm + 2u * epi_q, lt1 = lt0 + 1u;
          if (lt0 < chunk_live) {
            s_epi[lt0 * kEpiStride + r_cta0] = f32_to_bf16_rn(acc0[lmt][0]);
            s_epi[lt0 * kEpiStride + r_cta0 + 8u] = f32_to_bf16_rn(acc0[lmt][2]);
            if constexpr (kNStrips == 2u) {
              s_epi[lt0 * kEpiStride + r_cta0 + 16u] = f32_to_bf16_rn(acc1[lmt][0]);
              s_epi[lt0 * kEpiStride + r_cta0 + 24u] = f32_to_bf16_rn(acc1[lmt][2]);
            }
          }
          if (lt1 < chunk_live) {
            s_epi[lt1 * kEpiStride + r_cta0] = f32_to_bf16_rn(acc0[lmt][1]);
            s_epi[lt1 * kEpiStride + r_cta0 + 8u] = f32_to_bf16_rn(acc0[lmt][3]);
            if constexpr (kNStrips == 2u) {
              s_epi[lt1 * kEpiStride + r_cta0 + 16u] = f32_to_bf16_rn(acc1[lmt][1]);
              s_epi[lt1 * kEpiStride + r_cta0 + 24u] = f32_to_bf16_rn(acc1[lmt][3]);
            }
          }
        }
      }
    }
    __syncthreads();
    const uint32_t total_vecs = chunk_live * kVecsPerRow;
    for (uint32_t idx = threadIdx.x; idx < total_vecs; idx += kThreads) {
      const uint32_t ltok = idx / kVecsPerRow;
      const uint32_t col_v = idx & (kVecsPerRow - 1u);
      const uint4 v = *reinterpret_cast<const uint4 *>(s_epi + ltok * kEpiStride + col_v * 8u);
      *reinterpret_cast<uint4 *>(
          y + static_cast<size_t>(slot_base + base_tok + ltok) * y_stride + blockIdx.x * kTileN + col_v * 8u) = v;
    }
  }
}

}  // namespace sm120_unified
