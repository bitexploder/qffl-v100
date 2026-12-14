#pragma once

// TTTS3 item 2: the experts' routed and shared down formats, one codec a format (Amendment 1: plain structs of static
// constexpr constants and static __forceinline__ device functions, one explicit specialization a format, written out
// in full). The gate/up codecs are codec.cuh's; this file is the down kernels' (experts.cu) alone: in codec.cuh, read by
// every gate/up translation unit, it changed one IQ3 gate/up instance's SASS (TTTS3 sass/c1).

#include "fn/kernels/experts/experts_dev.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

namespace fn::experts {
namespace {

// ---- down codecs ------------------------------------------------------------------------------------------------
// dn_codec<F>, a routed (or shared) down format: an item's chunks and d (dn_slot: chunks 16-byte loads and the d
// entry), the expert's packed bytes, load (an item's codes at pc, chunk c at pc + c x D x 16, an immediate offset, and
// its d at pd), item (one output row n's dot with columns 64 j5 .. 64 j5 + 63 of one expert, for each row b in mask,
// their slots consecutive from slot, into part[slot][j5][n]; ALL: mask is every row's, the shared expert) and the walk
// down_kernel runs it on: strided (71b92a9's thread-strided walk at threads = 512) or the fixed walk at 544, with
// depth items in flight a thread. transposed: the staged codes are read transposed (Q2_0's 2-bit fields); kvalues: the
// item reads kvalues_iq4nl.
constexpr int32_t act_stride = n_ff_card + 16; // bytes per staged slot: odd x 16 B (336 FN38, 272 Q4-35B)
constexpr int32_t dn_fixed_threads = 352; // 11 warps: three groups of 4 * 29 = 348 item threads

// kvalues_iq4nl of the 8 nibbles of q (ggml's get_int_from_table_16): lo = the low nibbles' values, hi = the high
__device__ __forceinline__ void table16(uint32_t q, const uint32_t (&t)[4], uint32_t & lo, uint32_t & hi) {
    const uint32_t sel = 0x32103210u | ((q & 0x88888888u) >> 1);
    const uint32_t l0 = __byte_perm(t[0], t[1], q), h0 = __byte_perm(t[2], t[3], q);
    const uint32_t l1 = __byte_perm(t[0], t[1], q >> 16), h1 = __byte_perm(t[2], t[3], q >> 16);
    const uint32_t x0 = __byte_perm(l0, h0, sel), x1 = __byte_perm(l1, h1, sel >> 16);
    lo = __byte_perm(x0, x1, 0x6420);
    hi = __byte_perm(x0, x1, 0x7531);
}

template <fmt F> struct dn_slot {
    uint4 c[down_chunks(F)];
    // FP16 d (Q2_0, IQ2_XXS: low half; IQ4_NL, Q8_0, IQ2_XS: 4 B); Q5_1/Q5_K/IQ3_XXS/IQ3_S: uint4; Q6_K/IQ2_S: uint2
    std::conditional_t<F == fmt::q5_1 || F == fmt::q5_k || F == fmt::iq3_xxs || F == fmt::iq3_s, uint4,
                       std::conditional_t<F == fmt::q6_k || F == fmt::iq2_s, uint2, uint32_t>>
        d;
};

// FMS4 item 3 (the ticket's fallback form): an item's rows, in mask order (their slots consecutive from slot; the row
// body reads only the slot): the first unguarded, since a routed unit always has a row, then rows 1..B-1 each guarded
// by the row count. B - 1 guards instead of B, and no guard at B = 1. ALL: the shared expert's call, every row (a
// constant mask), unrolled as before.
template <int B, bool ALL, typename R> __device__ __forceinline__ void dn_rows(uint32_t mask, int32_t slot, R && row) {
    if constexpr (ALL) {
#pragma unroll
        for (int32_t b = 0; b < B; ++b) {
            row(slot + b);
        }
    } else {
        const int32_t nr = __popc(mask);
        row(slot);
#pragma unroll
        for (int32_t k = 1; k < B; ++k) {
            if (k < nr) {
                row(slot + k);
            }
        }
    }
}

template <fmt F> struct dn_codec;

// IQ4_NL (the deployed file's down): block j10's 16 nibble bytes a chunk, two blocks an item, FP16 d of both
template <> struct dn_codec<fmt::iq4_nl> {
    static constexpr fmt     f      = fmt::iq4_nl;
    static constexpr int32_t chunks = 2, d_bytes = 4, threads = dn_fixed_threads, depth = 2;
    static constexpr int64_t expert_bytes = int64_t(n_item_k) * (chunks * 16 + d_bytes) * D;
    static constexpr bool    strided = false, transposed = false, kvalues = true;
    static constexpr bool    lanes = true;  // down_kernel_lanes takes it (down_lanes, down_lanes_send)
    static constexpr int32_t grid_off = 0, grid_len = 0;
    using slot_t                   = dn_slot<f>;

    static __device__ __forceinline__ slot_t load(const uint8_t * pc, const uint8_t * pd, uint32_t z) {
        slot_t v;
#pragma unroll
        for (int32_t c = 0; c < chunks; ++c) {
            v.c[c] = __ldcs(reinterpret_cast<const uint4 *>(pc + c * D * 16 + z));
        }
        v.d = __ldcs(reinterpret_cast<const uint32_t *>(pd + z));
        return v;
    }

    template <int B, bool ALL, typename S>
    static __device__ __forceinline__ void
    item(S & s, const slot_t & v, int32_t j5, int32_t n, uint32_t mask, int32_t slot, const uint32_t (&kv)[4]) {
        const int32_t kb = 2 * j5;  // the 32-value runs of this item
        // block kb + c's weights 0..15 (lo) and 16..31 (hi): the table values of its nibbles
        uint32_t      lo[8], hi[8];
#pragma unroll
        for (int32_t c = 0; c < 2; ++c) {
#pragma unroll
            for (int32_t wi = 0; wi < 4; ++wi) {
                table16(word_of(v.c[c], wi), kv, lo[4 * c + wi], hi[4 * c + wi]);
            }
        }
        const float d0 = half_lo(v.d), d1 = half_hi(v.d);
        dn_rows<B, ALL>(mask, slot, [&](int32_t slot) {
            const uint4 * ap    = reinterpret_cast<const uint4 *>(s.act + slot * act_stride + j5 * 64);
            int32_t       is[2] = { 0, 0 };
#pragma unroll
            for (int32_t c = 0; c < 2; ++c) {
                const uint4 a0 = ap[2 * c], a1 = ap[2 * c + 1];  // elements 0..15, 16..31 of block kb + c
#pragma unroll
                for (int32_t wi = 0; wi < 4; ++wi) {
                    is[c] = __dp4a(static_cast<int32_t>(lo[4 * c + wi]), static_cast<int32_t>(word_of(a0, wi)), is[c]);
                    is[c] = __dp4a(static_cast<int32_t>(hi[4 * c + wi]), static_cast<int32_t>(word_of(a1, wi)), is[c]);
                }
            }
            const float dot =
                d0 * s.da[slot][kb] * static_cast<float>(is[0]) + d1 * s.da[slot][kb + 1] * static_cast<float>(is[1]);
            s.part[slot][j5][n] = dot;
        });
    }
};

// Q2_0 (the deployed file's and the Q2 draft's): one chunk, the block's 2-bit codes; FP16 d (the low half of the
// loaded word)
template <> struct dn_codec<fmt::q2_0> {
    static constexpr fmt     f      = fmt::q2_0;
    static constexpr int32_t chunks = 1, d_bytes = 2, threads = dn_fixed_threads, depth = 3;  // 540 x 3 x 18 B = 28 KB an SM
    static constexpr int64_t expert_bytes = int64_t(n_item_k) * (chunks * 16 + d_bytes) * D;
    static constexpr bool    strided = false, transposed = true, kvalues = false;
    static constexpr bool    lanes = true;  // down_kernel_lanes takes it (down_lanes, down_lanes_send)
    static constexpr int32_t grid_off = 0, grid_len = 0;
    using slot_t                   = dn_slot<f>;

    static __device__ __forceinline__ slot_t load(const uint8_t * pc, const uint8_t * pd, uint32_t z) {
        slot_t v;
#pragma unroll
        for (int32_t c = 0; c < chunks; ++c) {
            v.c[c] = __ldcs(reinterpret_cast<const uint4 *>(pc + c * D * 16 + z));
        }
        v.d = __ldcs(reinterpret_cast<const unsigned short *>(pd + z));
        return v;
    }

    template <int B, bool ALL, typename S>
    static __device__ __forceinline__ void item(S &            s,
                                                const slot_t & v,
                                                int32_t        j5,
                                                int32_t        n,
                                                uint32_t       mask,
                                                int32_t        slot,
                                                [[maybe_unused]] const uint32_t (&kv)[4]) {
        const int32_t kb = 2 * j5;  // the 32-value runs of this item
        uint32_t      x[16];        // x[4 i + s] = 2-bit field s of each byte of word i
#pragma unroll
        for (int32_t wi = 0; wi < 4; ++wi) {
            const uint32_t wv = word_of(v.c[0], wi);
#pragma unroll
            for (int32_t sh = 0; sh < 4; ++sh) {
                x[4 * wi + sh] = (wv >> (2 * sh)) & 0x03030303u;
            }
        }
        const float dw = half_lo(v.d);
        dn_rows<B, ALL>(mask, slot, [&](int32_t slot) {
            const uint4 * ap = reinterpret_cast<const uint4 *>(s.act + slot * act_stride + j5 * 64);
            int32_t       i0 = 0, i1 = 0;
#pragma unroll
            for (int32_t wi = 0; wi < 4; ++wi) {
                const uint4 av  = ap[wi];
                int32_t &   acc = wi < 2 ? i0 : i1;
                acc             = __dp4a(static_cast<int32_t>(x[4 * wi + 0]), static_cast<int32_t>(av.x), acc);
                acc             = __dp4a(static_cast<int32_t>(x[4 * wi + 1]), static_cast<int32_t>(av.y), acc);
                acc             = __dp4a(static_cast<int32_t>(x[4 * wi + 2]), static_cast<int32_t>(av.z), acc);
                acc             = __dp4a(static_cast<int32_t>(x[4 * wi + 3]), static_cast<int32_t>(av.w), acc);
            }
            const float dot     = dw * (s.da[slot][kb] * static_cast<float>(i0 - s.asum[slot][kb]) +
                                        s.da[slot][kb + 1] * static_cast<float>(i1 - s.asum[slot][kb + 1]));
            s.part[slot][j5][n] = dot;
        });
    }
};

template <bool P1, typename SbT>
__device__ __forceinline__ int32_t load_sb_lane(const SbT & sb, int32_t ln) {
    if constexpr (P1) {
        return static_cast<int32_t>(__ldg(sb + ln));
    } else {
        return static_cast<int32_t>(sb[ln]);
    }
}

// Q8_0 (DR1, the draft's; ME1, the Q4 file's layers 2, 4, 30, 46, 47): four chunks, block 2 j5 + c / 2's int8
// weights 16 (c & 1) ..; FP16 d of both blocks. 71b92a9's thread-strided walk at 512 threads: at 544 the cap is 96
// registers (5 warps on one of the SM's four 16K-register partitions), and K5 spills 48 bytes there (XB4)
template <> struct dn_codec<fmt::q8_0> {
    static constexpr fmt     f      = fmt::q8_0;
    static constexpr int32_t chunks = 4, d_bytes = 4, threads = 512, depth = 2;  // 512 x 2 x 68 B = 68 KB an SM
    static constexpr int64_t expert_bytes = int64_t(n_item_k) * (chunks * 16 + d_bytes) * D;
    static constexpr bool    strided = true, transposed = false, kvalues = false;
    static constexpr bool    lanes = true;  // down_kernel_lanes takes it (down_lanes, down_lanes_send; TTTS3 item 4)
    static constexpr int32_t grid_off = 0, grid_len = 0;
    using slot_t                   = dn_slot<f>;

    static __device__ __forceinline__ slot_t load(const uint8_t * pc, const uint8_t * pd, uint32_t z) {
        slot_t v;
#pragma unroll
        for (int32_t c = 0; c < chunks; ++c) {
            v.c[c] = __ldcs(reinterpret_cast<const uint4 *>(pc + c * D * 16 + z));
        }
        v.d = __ldcs(reinterpret_cast<const uint32_t *>(pd + z));
        return v;
    }

    static __device__ __forceinline__ slot_t load_ldg(const uint8_t * pc, const uint8_t * pd, uint32_t z) {
        slot_t v;
#pragma unroll
        for (int32_t c = 0; c < chunks; ++c) {
            v.c[c] = __ldg(reinterpret_cast<const uint4 *>(pc + c * D * 16 + z));
        }
        v.d = __ldg(reinterpret_cast<const uint32_t *>(pd + z));
        return v;
    }

    // QFFL6 6C / QFFL11 / QFFL11b: cross-user grouped routed Q8_0 down (32-bit mask + reg sb[U] for U <= 4)
    template <int U, int LR, bool P1 = false, typename S, typename KArgs, typename MaskT, typename SbT>
    static __device__ __forceinline__ void item_group(S &            s,
                                                      const KArgs &  p,
                                                      const slot_t & v,
                                                      int32_t        j5,
                                                      int32_t        n,
                                                      MaskT          mask,
                                                      const SbT &    sb,
                                                      int32_t        slots_per_lane) {
        const int32_t kb = 2 * j5;
        uint32_t      lo[8], hi[8];
#pragma unroll
        for (int32_t c = 0; c < 2; ++c) {
#pragma unroll
            for (int32_t wi = 0; wi < 4; ++wi) {
                lo[4 * c + wi] = word_of(v.c[2 * c], wi);
                hi[4 * c + wi] = word_of(v.c[2 * c + 1], wi);
            }
        }
        const float d0 = half_lo(v.d), d1 = half_hi(v.d);
#pragma unroll
        for (int32_t ln = 0; ln < U; ++ln) {
            const uint32_t m_ln = static_cast<uint32_t>((mask >> (ln * LR)) & ((MaskT(1) << LR) - MaskT(1)));
            if (m_ln == 0u) {
                continue;
            }
            const int32_t        nr   = __popc(m_ln);
            const int32_t        l0   = load_sb_lane<P1>(sb, ln);
            const int32_t        g0   = ln * slots_per_lane + l0;
            const int8_t * const base = p.s[ln].a.glu.codes;
#pragma unroll
            for (int32_t k = 0; k < LR; ++k) {
                if (k > 0 && k >= nr) {
                    break;
                }
                const int32_t sl    = g0 + k;
                const uint4 * ap    = reinterpret_cast<const uint4 *>(base + (l0 + k) * n_ff_card + j5 * 64);
                int32_t       is[2] = { 0, 0 };
#pragma unroll
                for (int32_t c = 0; c < 2; ++c) {
                    const uint4 a0 = __ldg(ap + 2 * c), a1 = __ldg(ap + 2 * c + 1);
#pragma unroll
                    for (int32_t wi = 0; wi < 4; ++wi) {
                        is[c] = __dp4a(static_cast<int32_t>(lo[4 * c + wi]), static_cast<int32_t>(word_of(a0, wi)), is[c]);
                        is[c] = __dp4a(static_cast<int32_t>(hi[4 * c + wi]), static_cast<int32_t>(word_of(a1, wi)), is[c]);
                    }
                }
                const float dot =
                    d0 * s.da[sl][kb] * static_cast<float>(is[0]) + d1 * s.da[sl][kb + 1] * static_cast<float>(is[1]);
                if constexpr (P1) {
                    if (j5 == 0) {
                        s.part[sl][n] = dot;
                    } else {
                        s.part[sl][n] = __fadd_rn(s.part[sl][n], dot);
                    }
                } else {
                    s.part[sl][j5][n] = dot;
                }
            }
        }
    }

    template <int LR, bool P1 = false, typename S>
    static __device__ __forceinline__ void item_group_sh(S &             s,
                                                         const slot_t &  v,
                                                         int32_t         j5,
                                                         int32_t         n,
                                                         int32_t         gslot0,
                                                         const int8_t *  glu_codes,
                                                         int32_t         lslot0) {
        const int32_t kb = 2 * j5;
        uint32_t      lo[8], hi[8];
#pragma unroll
        for (int32_t c = 0; c < 2; ++c) {
#pragma unroll
            for (int32_t wi = 0; wi < 4; ++wi) {
                lo[4 * c + wi] = word_of(v.c[2 * c], wi);
                hi[4 * c + wi] = word_of(v.c[2 * c + 1], wi);
            }
        }
        const float d0 = half_lo(v.d), d1 = half_hi(v.d);
#pragma unroll
        for (int32_t b = 0; b < LR; ++b) {
            const int32_t sl    = gslot0 + b;
            const uint4 * ap    = reinterpret_cast<const uint4 *>(glu_codes + (lslot0 + b) * n_ff_card + j5 * 64);
            int32_t       is[2] = { 0, 0 };
#pragma unroll
            for (int32_t c = 0; c < 2; ++c) {
                const uint4 a0 = __ldg(ap + 2 * c), a1 = __ldg(ap + 2 * c + 1);
#pragma unroll
                for (int32_t wi = 0; wi < 4; ++wi) {
                    is[c] = __dp4a(static_cast<int32_t>(lo[4 * c + wi]), static_cast<int32_t>(word_of(a0, wi)), is[c]);
                    is[c] = __dp4a(static_cast<int32_t>(hi[4 * c + wi]), static_cast<int32_t>(word_of(a1, wi)), is[c]);
                }
            }
            const float dot =
                d0 * s.da[sl][kb] * static_cast<float>(is[0]) + d1 * s.da[sl][kb + 1] * static_cast<float>(is[1]);
            if constexpr (P1) {
                if (j5 == 0) {
                    s.part[sl][n] = dot;
                } else {
                    s.part[sl][n] = __fadd_rn(s.part[sl][n], dot);
                }
            } else {
                s.part[sl][j5][n] = dot;
            }
        }
    }

    template <int B, bool ALL, typename S>
    static __device__ __forceinline__ void item(S &            s,
                                                const slot_t & v,
                                                int32_t        j5,
                                                int32_t        n,
                                                uint32_t       mask,
                                                int32_t        slot,
                                                [[maybe_unused]] const uint32_t (&kv)[4]) {
        const int32_t kb = 2 * j5;  // the 32-value runs of this item
        // block kb + c's weights 0..15 (lo) and 16..31 (hi): its own int8
        uint32_t      lo[8], hi[8];
#pragma unroll
        for (int32_t c = 0; c < 2; ++c) {
#pragma unroll
            for (int32_t wi = 0; wi < 4; ++wi) {
                lo[4 * c + wi] = word_of(v.c[2 * c], wi);
                hi[4 * c + wi] = word_of(v.c[2 * c + 1], wi);
            }
        }
        const float d0 = half_lo(v.d), d1 = half_hi(v.d);
        dn_rows<B, ALL>(mask, slot, [&](int32_t slot) {
            const uint4 * ap    = reinterpret_cast<const uint4 *>(s.act + slot * act_stride + j5 * 64);
            int32_t       is[2] = { 0, 0 };
#pragma unroll
            for (int32_t c = 0; c < 2; ++c) {
                const uint4 a0 = ap[2 * c], a1 = ap[2 * c + 1];  // elements 0..15, 16..31 of block kb + c
#pragma unroll
                for (int32_t wi = 0; wi < 4; ++wi) {
                    is[c] = __dp4a(static_cast<int32_t>(lo[4 * c + wi]), static_cast<int32_t>(word_of(a0, wi)), is[c]);
                    is[c] = __dp4a(static_cast<int32_t>(hi[4 * c + wi]), static_cast<int32_t>(word_of(a1, wi)), is[c]);
                }
            }
            const float dot =
                d0 * s.da[slot][kb] * static_cast<float>(is[0]) + d1 * s.da[slot][kb + 1] * static_cast<float>(is[1]);
            s.part[slot][j5][n] = dot;
        });
    }
};

// Q5_1 (ME1, the Q4 file's down in 43 layers): chunks as IQ4_NL's (byte t = weight t low and t + 16 high), then 16 B
// a row: the two blocks' qh words, FP16 d0, m0, d1, m1
template <> struct dn_codec<fmt::q5_1> {
    static constexpr fmt     f      = fmt::q5_1;
    static constexpr int32_t chunks = 2, d_bytes = 16, threads = dn_fixed_threads, depth = 2;
    static constexpr int64_t expert_bytes = int64_t(n_item_k) * (chunks * 16 + d_bytes) * D;
    static constexpr bool    strided = false, transposed = false, kvalues = false;
    static constexpr bool    lanes = true;  // down_kernel_lanes takes it (down_lanes, down_lanes_send; TTTS3 item 4)
    static constexpr int32_t grid_off = 0, grid_len = 0;
    using slot_t                   = dn_slot<f>;

    static __device__ __forceinline__ slot_t load(const uint8_t * pc, const uint8_t * pd, uint32_t z) {
        slot_t v;
#pragma unroll
        for (int32_t c = 0; c < chunks; ++c) {
            v.c[c] = __ldcs(reinterpret_cast<const uint4 *>(pc + c * D * 16 + z));
        }
        v.d = __ldcs(reinterpret_cast<const uint4 *>(pd + z));
        return v;
    }

    template <int B, bool ALL, typename S>
    static __device__ __forceinline__ void item(S &            s,
                                                const slot_t & v,
                                                int32_t        j5,
                                                int32_t        n,
                                                uint32_t       mask,
                                                int32_t        slot,
                                                [[maybe_unused]] const uint32_t (&kv)[4]) {
        const int32_t kb = 2 * j5;  // the 32-value runs of this item
        // ME1: block kb + c's weights 0..15 (lo) and 16..31 (hi), 0..31 with bit 4 from the block's qh word; row b's
        // partial is (d_c da_c) is_c + (m_c da_c) asum_c a block (asum: the run's exact code sum), one fused rounding
        // each, then the two blocks' sum
        uint32_t      lo[8], hi[8];
#pragma unroll
        for (int32_t c = 0; c < 2; ++c) {
            const uint32_t qh = c == 0 ? v.d.x : v.d.y;
#pragma unroll
            for (int32_t wi = 0; wi < 4; ++wi) {
                const uint32_t x = word_of(v.c[c], wi);
                lo[4 * c + wi]   = (x & 0x0f0f0f0fu) | (spread4(qh >> (4 * wi)) << 4);
                hi[4 * c + wi]   = ((x >> 4) & 0x0f0f0f0fu) | (spread4(qh >> (16 + 4 * wi)) << 4);
            }
        }
        const float d0 = half_lo(v.d.z), m0 = half_hi(v.d.z), d1 = half_lo(v.d.w), m1 = half_hi(v.d.w);
        dn_rows<B, ALL>(mask, slot, [&](int32_t slot) {
            const uint4 * ap    = reinterpret_cast<const uint4 *>(s.act + slot * act_stride + j5 * 64);
            int32_t       is[2] = { 0, 0 };
#pragma unroll
            for (int32_t c = 0; c < 2; ++c) {
                const uint4 a0 = ap[2 * c], a1 = ap[2 * c + 1];  // elements 0..15, 16..31 of block kb + c
#pragma unroll
                for (int32_t wi = 0; wi < 4; ++wi) {
                    is[c] = __dp4a(static_cast<int32_t>(lo[4 * c + wi]), static_cast<int32_t>(word_of(a0, wi)), is[c]);
                    is[c] = __dp4a(static_cast<int32_t>(hi[4 * c + wi]), static_cast<int32_t>(word_of(a1, wi)), is[c]);
                }
            }
            const float da0 = s.da[slot][kb], da1 = s.da[slot][kb + 1];
            const float t0      = __fmaf_rn(__fmul_rn(d0, da0), static_cast<float>(is[0]),
                                            __fmul_rn(__fmul_rn(m0, da0), static_cast<float>(s.asum[slot][kb])));
            const float t1      = __fmaf_rn(__fmul_rn(d1, da1), static_cast<float>(is[1]),
                                            __fmul_rn(__fmul_rn(m1, da1), static_cast<float>(s.asum[slot][kb + 1])));
            s.part[slot][j5][n] = __fadd_rn(t0, t1);
        });
    }
};

// Q5_K (Q4-35B UD-Q4_K_XL down): 2 chunks of 32 nibbles (as Q5_1), then 16 B a row: qh0, qh1, FP16 d|dmin,
// uint8 sc0|m0|sc1|m1; w = (d * sc) * q - (dmin * m)
// QFFL2: 512-thread strided walk under Q4-35B (16 warps/SM = 25% occ vs 17.2% at 352 threads)
template <> struct dn_codec<fmt::q5_k> {
    static constexpr fmt     f      = fmt::q5_k;
    static constexpr int32_t chunks = 2, d_bytes = 16, threads = 512, depth = 2;
    static constexpr bool    strided = true, transposed = false, kvalues = false;
    static constexpr int64_t expert_bytes = int64_t(n_item_k) * (chunks * 16 + d_bytes) * D;
    static constexpr bool    lanes = true;
    static constexpr int32_t grid_off = 0, grid_len = 0;
    using slot_t                   = dn_slot<f>;

    static __device__ __forceinline__ slot_t load(const uint8_t * pc, const uint8_t * pd, uint32_t z) {
        slot_t v;
#pragma unroll
        for (int32_t c = 0; c < chunks; ++c) {
            v.c[c] = __ldcs(reinterpret_cast<const uint4 *>(pc + c * D * 16 + z));
        }
        v.d = __ldcs(reinterpret_cast<const uint4 *>(pd + z));
        return v;
    }

    template <int U, int LR, bool P1 = false, typename S, typename KArgs, typename MaskT, typename SbT>
    static __device__ __forceinline__ void item_group(S &            s,
                                                      const KArgs &  p,
                                                      const slot_t & v,
                                                      int32_t        j5,
                                                      int32_t        n,
                                                      MaskT          mask,
                                                      const SbT &    sb,
                                                      int32_t        slots_per_lane) {
        const int32_t kb = 2 * j5;
        uint32_t      lo[8], hi[8];
#pragma unroll
        for (int32_t c = 0; c < 2; ++c) {
            const uint32_t qh = c == 0 ? v.d.x : v.d.y;
#pragma unroll
            for (int32_t wi = 0; wi < 4; ++wi) {
                const uint32_t x = word_of(v.c[c], wi);
                lo[4 * c + wi]   = (x & 0x0f0f0f0fu) | (spread4(qh >> (4 * wi)) << 4);
                hi[4 * c + wi]   = ((x >> 4) & 0x0f0f0f0fu) | (spread4(qh >> (16 + 4 * wi)) << 4);
            }
        }
        const float d   = half_lo(v.d.z);
        const float dm  = half_hi(v.d.z);
        const float d0  = __fmul_rn(d, static_cast<float>(v.d.w & 0xffu));
        const float mn0 = -__fmul_rn(dm, static_cast<float>((v.d.w >> 8) & 0xffu));
        const float d1  = __fmul_rn(d, static_cast<float>((v.d.w >> 16) & 0xffu));
        const float mn1 = -__fmul_rn(dm, static_cast<float>((v.d.w >> 24) & 0xffu));
#pragma unroll
        for (int32_t ln = 0; ln < U; ++ln) {
            const uint32_t m_ln = static_cast<uint32_t>((mask >> (ln * LR)) & ((MaskT(1) << LR) - MaskT(1)));
            if (m_ln == 0u) {
                continue;
            }
            const int32_t        nr   = __popc(m_ln);
            const int32_t        l0   = load_sb_lane<P1>(sb, ln);
            const int32_t        g0   = ln * slots_per_lane + l0;
            const int8_t * const base = p.s[ln].a.glu.codes;
#pragma unroll
            for (int32_t k = 0; k < LR; ++k) {
                if (k > 0 && k >= nr) {
                    break;
                }
                const int32_t sl    = g0 + k;
                const uint4 * ap    = reinterpret_cast<const uint4 *>(base + (l0 + k) * n_ff_card + j5 * 64);
                int32_t       is[2] = { 0, 0 };
#pragma unroll
                for (int32_t c = 0; c < 2; ++c) {
                    const uint4 a0 = __ldg(ap + 2 * c), a1 = __ldg(ap + 2 * c + 1);
#pragma unroll
                    for (int32_t wi = 0; wi < 4; ++wi) {
                        is[c] =
                            __dp4a(static_cast<int32_t>(lo[4 * c + wi]), static_cast<int32_t>(word_of(a0, wi)), is[c]);
                        is[c] =
                            __dp4a(static_cast<int32_t>(hi[4 * c + wi]), static_cast<int32_t>(word_of(a1, wi)), is[c]);
                    }
                }
                const float da0 = s.da[sl][kb], da1 = s.da[sl][kb + 1];
                const float t0  = __fmaf_rn(__fmul_rn(d0, da0), static_cast<float>(is[0]),
                                            __fmul_rn(__fmul_rn(mn0, da0), static_cast<float>(s.asum[sl][kb])));
                const float t1  = __fmaf_rn(__fmul_rn(d1, da1), static_cast<float>(is[1]),
                                            __fmul_rn(__fmul_rn(mn1, da1), static_cast<float>(s.asum[sl][kb + 1])));
                const float dot = __fadd_rn(t0, t1);
                if constexpr (P1) {
                    if (j5 == 0) {
                        s.part[sl][n] = dot;
                    } else {
                        s.part[sl][n] = __fadd_rn(s.part[sl][n], dot);
                    }
                } else {
                    s.part[sl][j5][n] = dot;
                }
            }
        }
    }

    template <int B, bool ALL, typename S>
    static __device__ __forceinline__ void item(S &            s,
                                                const slot_t & v,
                                                int32_t        j5,
                                                int32_t        n,
                                                uint32_t       mask,
                                                int32_t        slot,
                                                [[maybe_unused]] const uint32_t (&kv)[4]) {
        const int32_t kb = 2 * j5;
        uint32_t      lo[8], hi[8];
#pragma unroll
        for (int32_t c = 0; c < 2; ++c) {
            const uint32_t qh = c == 0 ? v.d.x : v.d.y;
#pragma unroll
            for (int32_t wi = 0; wi < 4; ++wi) {
                const uint32_t x = word_of(v.c[c], wi);
                lo[4 * c + wi]   = (x & 0x0f0f0f0fu) | (spread4(qh >> (4 * wi)) << 4);
                hi[4 * c + wi]   = ((x >> 4) & 0x0f0f0f0fu) | (spread4(qh >> (16 + 4 * wi)) << 4);
            }
        }
        const float d   = half_lo(v.d.z);
        const float dm  = half_hi(v.d.z);
        const float d0  = __fmul_rn(d, static_cast<float>(v.d.w & 0xffu));
        const float mn0 = -__fmul_rn(dm, static_cast<float>((v.d.w >> 8) & 0xffu));
        const float d1  = __fmul_rn(d, static_cast<float>((v.d.w >> 16) & 0xffu));
        const float mn1 = -__fmul_rn(dm, static_cast<float>((v.d.w >> 24) & 0xffu));
        dn_rows<B, ALL>(mask, slot, [&](int32_t slot) {
            const uint4 * ap    = reinterpret_cast<const uint4 *>(s.act + slot * act_stride + j5 * 64);
            int32_t       is[2] = { 0, 0 };
#pragma unroll
            for (int32_t c = 0; c < 2; ++c) {
                const uint4 a0 = ap[2 * c], a1 = ap[2 * c + 1];
#pragma unroll
                for (int32_t wi = 0; wi < 4; ++wi) {
                    is[c] = __dp4a(static_cast<int32_t>(lo[4 * c + wi]), static_cast<int32_t>(word_of(a0, wi)), is[c]);
                    is[c] = __dp4a(static_cast<int32_t>(hi[4 * c + wi]), static_cast<int32_t>(word_of(a1, wi)), is[c]);
                }
            }
            const float da0 = s.da[slot][kb], da1 = s.da[slot][kb + 1];
            const float t0      = __fmaf_rn(__fmul_rn(d0, da0), static_cast<float>(is[0]),
                                            __fmul_rn(__fmul_rn(mn0, da0), static_cast<float>(s.asum[slot][kb])));
            const float t1      = __fmaf_rn(__fmul_rn(d1, da1), static_cast<float>(is[1]),
                                            __fmul_rn(__fmul_rn(mn1, da1), static_cast<float>(s.asum[slot][kb + 1])));
            s.part[slot][j5][n] = __fadd_rn(t0, t1);
        });
    }
};

// Q6_K (Q4-35B UD-Q4_K_XL down): 3 chunks (c0: weights 0..31 low nibbles, c1: 32..63 low nibbles, c2: high 2 bits
// packed 2 bits each for s0, s1, s2, s3), then 8 B a row: uint2 { 4 int8 scales, FP16 d }. Strided 512-thread walk.
template <> struct dn_codec<fmt::q6_k> {
    static constexpr fmt     f      = fmt::q6_k;
    static constexpr int32_t chunks = 3, d_bytes = 8, threads = 512, depth = 2;
    static constexpr int64_t expert_bytes = int64_t(n_item_k) * (chunks * 16 + d_bytes) * D;
    static constexpr bool    strided = true, transposed = false, kvalues = false;
    static constexpr bool    lanes = true;
    static constexpr int32_t grid_off = 0, grid_len = 0;
    using slot_t                   = dn_slot<f>;

    static __device__ __forceinline__ slot_t load(const uint8_t * pc, const uint8_t * pd, uint32_t z) {
        slot_t v;
#pragma unroll
        for (int32_t c = 0; c < chunks; ++c) {
            v.c[c] = __ldcs(reinterpret_cast<const uint4 *>(pc + c * D * 16 + z));
        }
        v.d = __ldcs(reinterpret_cast<const uint2 *>(pd + z));
        return v;
    }

    template <int U, int LR, bool P1 = false, typename S, typename KArgs, typename MaskT, typename SbT>
    static __device__ __forceinline__ void item_group(S &            s,
                                                      const KArgs &  p,
                                                      const slot_t & v,
                                                      int32_t        j5,
                                                      int32_t        n,
                                                      MaskT          mask,
                                                      const SbT &    sb,
                                                      int32_t        slots_per_lane) {
        const int32_t kb = 2 * j5;
        uint32_t      lo[8], hi[8];
#pragma unroll
        for (int32_t c = 0; c < 2; ++c) {
#pragma unroll
            for (int32_t wi = 0; wi < 4; ++wi) {
                const uint32_t ql   = word_of(v.c[c], wi);
                const uint32_t qh   = word_of(v.c[2], wi) >> (4 * c);
                const uint32_t u_lo = (ql & 0x0f0f0f0fu) | ((qh << 4) & 0x30303030u);
                const uint32_t u_hi = ((ql >> 4) & 0x0f0f0f0fu) | ((qh << 2) & 0x30303030u);
                lo[4 * c + wi]      = (u_lo & 0x1f1f1f1fu) | ((~u_lo & 0x20202020u) * 7u);
                hi[4 * c + wi]      = (u_hi & 0x1f1f1f1fu) | ((~u_hi & 0x20202020u) * 7u);
            }
        }
        const int32_t sc0 = static_cast<int8_t>(v.d.x & 0xffu);
        const int32_t sc1 = static_cast<int8_t>((v.d.x >> 8) & 0xffu);
        const int32_t sc2 = static_cast<int8_t>((v.d.x >> 16) & 0xffu);
        const int32_t sc3 = static_cast<int8_t>((v.d.x >> 24) & 0xffu);
        const float   dw  = half_lo(v.d.y);
#pragma unroll
        for (int32_t ln = 0; ln < U; ++ln) {
            const uint32_t m_ln = static_cast<uint32_t>((mask >> (ln * LR)) & ((MaskT(1) << LR) - MaskT(1)));
            if (m_ln == 0u) {
                continue;
            }
            const int32_t        nr   = __popc(m_ln);
            const int32_t        l0   = load_sb_lane<P1>(sb, ln);
            const int32_t        g0   = ln * slots_per_lane + l0;
            const int8_t * const base = p.s[ln].a.glu.codes;
#pragma unroll
            for (int32_t k = 0; k < LR; ++k) {
                if (k > 0 && k >= nr) {
                    break;
                }
                const int32_t sl  = g0 + k;
                const uint4 * ap  = reinterpret_cast<const uint4 *>(base + (l0 + k) * n_ff_card + j5 * 64);
                int32_t       is0 = 0, is1 = 0, is2 = 0, is3 = 0;
                const uint4   a0 = __ldg(ap), a1 = __ldg(ap + 1), a2 = __ldg(ap + 2), a3 = __ldg(ap + 3);
#pragma unroll
                for (int32_t wi = 0; wi < 4; ++wi) {
                    is0 = __dp4a(static_cast<int32_t>(lo[wi]), static_cast<int32_t>(word_of(a0, wi)), is0);
                    is1 = __dp4a(static_cast<int32_t>(hi[wi]), static_cast<int32_t>(word_of(a1, wi)), is1);
                    is2 = __dp4a(static_cast<int32_t>(lo[4 + wi]), static_cast<int32_t>(word_of(a2, wi)), is2);
                    is3 = __dp4a(static_cast<int32_t>(hi[4 + wi]), static_cast<int32_t>(word_of(a3, wi)), is3);
                }
                const int32_t sum0 = is0 * sc0 + is1 * sc1;
                const int32_t sum1 = is2 * sc2 + is3 * sc3;
                const float   dot  = __fmul_rn(dw, s.da[sl][kb] * static_cast<float>(sum0) +
                                                       s.da[sl][kb + 1] * static_cast<float>(sum1));
                if constexpr (P1) {
                    if (j5 == 0) {
                        s.part[sl][n] = dot;
                    } else {
                        s.part[sl][n] = __fadd_rn(s.part[sl][n], dot);
                    }
                } else {
                    s.part[sl][j5][n] = dot;
                }
            }
        }
    }

    template <int B, bool ALL, typename S>
    static __device__ __forceinline__ void item(S &            s,
                                                const slot_t & v,
                                                int32_t        j5,
                                                int32_t        n,
                                                uint32_t       mask,
                                                int32_t        slot,
                                                [[maybe_unused]] const uint32_t (&kv)[4]) {
        const int32_t kb = 2 * j5;
        uint32_t      lo[8], hi[8];
#pragma unroll
        for (int32_t c = 0; c < 2; ++c) {
#pragma unroll
            for (int32_t wi = 0; wi < 4; ++wi) {
                const uint32_t ql   = word_of(v.c[c], wi);
                const uint32_t qh   = word_of(v.c[2], wi) >> (4 * c);
                const uint32_t u_lo = (ql & 0x0f0f0f0fu) | ((qh << 4) & 0x30303030u);
                const uint32_t u_hi = ((ql >> 4) & 0x0f0f0f0fu) | ((qh << 2) & 0x30303030u);
                lo[4 * c + wi]      = (u_lo & 0x1f1f1f1fu) | ((~u_lo & 0x20202020u) * 7u);
                hi[4 * c + wi]      = (u_hi & 0x1f1f1f1fu) | ((~u_hi & 0x20202020u) * 7u);
            }
        }
        const int32_t sc0 = static_cast<int8_t>(v.d.x & 0xffu);
        const int32_t sc1 = static_cast<int8_t>((v.d.x >> 8) & 0xffu);
        const int32_t sc2 = static_cast<int8_t>((v.d.x >> 16) & 0xffu);
        const int32_t sc3 = static_cast<int8_t>((v.d.x >> 24) & 0xffu);
        const float   dw  = half_lo(v.d.y);
        dn_rows<B, ALL>(mask, slot, [&](int32_t slot) {
            const uint4 * ap  = reinterpret_cast<const uint4 *>(s.act + slot * act_stride + j5 * 64);
            int32_t       is0 = 0, is1 = 0, is2 = 0, is3 = 0;
            const uint4   a0 = ap[0], a1 = ap[1], a2 = ap[2], a3 = ap[3];
#pragma unroll
            for (int32_t wi = 0; wi < 4; ++wi) {
                is0 = __dp4a(static_cast<int32_t>(lo[wi]), static_cast<int32_t>(word_of(a0, wi)), is0);
                is1 = __dp4a(static_cast<int32_t>(hi[wi]), static_cast<int32_t>(word_of(a1, wi)), is1);
                is2 = __dp4a(static_cast<int32_t>(lo[4 + wi]), static_cast<int32_t>(word_of(a2, wi)), is2);
                is3 = __dp4a(static_cast<int32_t>(hi[4 + wi]), static_cast<int32_t>(word_of(a3, wi)), is3);
            }
            const int32_t sum0 = is0 * sc0 + is1 * sc1;
            const int32_t sum1 = is2 * sc2 + is3 * sc3;
            const float   dot  = dw * (s.da[slot][kb] * static_cast<float>(sum0) +
                                       s.da[slot][kb + 1] * static_cast<float>(sum1));
            s.part[slot][j5][n] = dot;
        });
    }
};

// ---- QFFL-GSQ: shared IQ2/IQ3 signed-word down item helpers (16 signed int8 words for 2 sub-blocks) ----------------
template <bool SPLIT, int B, bool ALL, typename S>
__device__ __forceinline__ void dn_iq_item_rows(S & s, const uint32_t (&w)[16], float d00, float d01, float d10,
                                                float d11, int32_t j5, int32_t n, uint32_t mask, int32_t slot) {
    const int32_t kb = 2 * j5;
    dn_rows<B, ALL>(mask, slot, [&](int32_t sl) {
        const uint4 * ap = reinterpret_cast<const uint4 *>(s.act + sl * act_stride + j5 * 64);
        const uint4   a0 = ap[0], a1 = ap[1], a2 = ap[2], a3 = ap[3];
        int32_t       i00 = 0, i01 = 0, i10 = 0, i11 = 0;
#pragma unroll
        for (int32_t wi = 0; wi < 4; ++wi) {
            i00 = __dp4a(static_cast<int32_t>(w[wi]), static_cast<int32_t>(word_of(a0, wi)), i00);
            i01 = __dp4a(static_cast<int32_t>(w[4 + wi]), static_cast<int32_t>(word_of(a1, wi)), i01);
            i10 = __dp4a(static_cast<int32_t>(w[8 + wi]), static_cast<int32_t>(word_of(a2, wi)), i10);
            i11 = __dp4a(static_cast<int32_t>(w[12 + wi]), static_cast<int32_t>(word_of(a3, wi)), i11);
        }
        float dot;
        if constexpr (SPLIT) {
            const float a0 = __fmaf_rn(d01, static_cast<float>(i01), __fmul_rn(d00, static_cast<float>(i00)));
            const float a1 = __fmaf_rn(d11, static_cast<float>(i11), __fmul_rn(d10, static_cast<float>(i10)));
            dot            = __fmaf_rn(a1, s.da[sl][kb + 1], __fmul_rn(a0, s.da[sl][kb]));
        } else {
            dot = __fmaf_rn(__fmul_rn(d10, s.da[sl][kb + 1]), static_cast<float>(i10 + i11),
                            __fmul_rn(__fmul_rn(d00, s.da[sl][kb]), static_cast<float>(i00 + i01)));
        }
        s.part[sl][j5][n] = dot;
    });
}

template <bool SPLIT, int U, int LR, bool P1, typename S, typename KArgs, typename MaskT, typename SbT>
__device__ __forceinline__ void dn_iq_item_group(S & s, const KArgs &, const uint32_t (&w)[16], float d00, float d01,
                                                 float d10, float d11, int32_t j5, int32_t n, MaskT mask,
                                                 const SbT & sb, int32_t slots_per_lane) {
    const int32_t kb = 2 * j5;
    const auto do_lane = [&](int32_t ln) {
        const uint32_t m_ln = static_cast<uint32_t>((mask >> (ln * LR)) & ((MaskT(1) << LR) - MaskT(1)));
        if (m_ln == 0u) {
            return;
        }
        const int32_t        nr   = __popc(m_ln);
        const int32_t        l0   = load_sb_lane<P1>(sb, ln);
        const int32_t        g0   = ln * slots_per_lane + l0;
        const int8_t * const base = s.glu_ptrs[ln];
#pragma unroll 1
        for (int32_t k = 0; k < nr; ++k) {
            const int32_t sl = g0 + k;
            const uint4 * ap = reinterpret_cast<const uint4 *>(base + (l0 + k) * n_ff_card + j5 * 64);
            int32_t       i00 = 0, i01 = 0, i10 = 0, i11 = 0;
            {
                const uint4 a0 = __ldg(ap), a1 = __ldg(ap + 1);
#pragma unroll
                for (int32_t wi = 0; wi < 4; ++wi) {
                    i00 = __dp4a(static_cast<int32_t>(w[wi]), static_cast<int32_t>(word_of(a0, wi)), i00);
                    i01 = __dp4a(static_cast<int32_t>(w[4 + wi]), static_cast<int32_t>(word_of(a1, wi)), i01);
                }
            }
            {
                const uint4 a2 = __ldg(ap + 2), a3 = __ldg(ap + 3);
#pragma unroll
                for (int32_t wi = 0; wi < 4; ++wi) {
                    i10 = __dp4a(static_cast<int32_t>(w[8 + wi]), static_cast<int32_t>(word_of(a2, wi)), i10);
                    i11 = __dp4a(static_cast<int32_t>(w[12 + wi]), static_cast<int32_t>(word_of(a3, wi)), i11);
                }
            }
            float dot;
            if constexpr (SPLIT) {
                const float a0 = __fmaf_rn(d01, static_cast<float>(i01), __fmul_rn(d00, static_cast<float>(i00)));
                const float a1 = __fmaf_rn(d11, static_cast<float>(i11), __fmul_rn(d10, static_cast<float>(i10)));
                dot            = __fmaf_rn(a1, s.da[sl][kb + 1], __fmul_rn(a0, s.da[sl][kb]));
            } else {
                dot = __fmaf_rn(__fmul_rn(d10, s.da[sl][kb + 1]), static_cast<float>(i10 + i11),
                                __fmul_rn(__fmul_rn(d00, s.da[sl][kb]), static_cast<float>(i00 + i01)));
            }
            if constexpr (P1) {
                if (j5 == 0) {
                    s.part[sl][n] = dot;
                } else {
                    s.part[sl][n] = __fadd_rn(s.part[sl][n], dot);
                }
            } else {
                s.part[sl][j5][n] = dot;
            }
        }
    };
    if constexpr (P1) {
#pragma unroll 1
        for (int32_t ln = 0; ln < U; ++ln) {
            do_lane(ln);
        }
    } else {
#pragma unroll
        for (int32_t ln = 0; ln < U; ++ln) {
            do_lane(ln);
        }
    }
}

// QFFL-GSQ: IQ2_XXS down (1 chunk: 2 sub-blocks [qx0, qy0, qx1, qy1], d_bytes = 2: FP16 d)
template <> struct dn_codec<fmt::iq2_xxs> {
    static constexpr fmt     f        = fmt::iq2_xxs;
    static constexpr int32_t chunks   = 1, d_bytes = 2, threads = 512, depth = 2;
    static constexpr int64_t expert_bytes = int64_t(n_item_k) * (chunks * 16 + d_bytes) * D;
    static constexpr bool    strided = true, transposed = false, kvalues = false, lanes = true;
    static constexpr int32_t grid_off = 17424, grid_len = 1024;
    using slot_t = dn_slot<f>;

    static __device__ __forceinline__ slot_t load(const uint8_t * pc, const uint8_t * pd, uint32_t z) {
        slot_t v;
        v.c[0] = __ldcs(reinterpret_cast<const uint4 *>(pc + z));
        v.d    = __ldcs(reinterpret_cast<const unsigned short *>(pd + z));
        return v;
    }

    static __device__ __forceinline__ void decode(const slot_t & v, const uint32_t * grid, uint32_t (&w)[16],
                                                  float & d0, float & d1) {
        const float dh = half_lo(v.d);
#pragma unroll
        for (int32_t c = 0; c < 2; ++c) {
            const uint32_t qx = c == 0 ? v.c[0].x : v.c[0].z;
            const uint32_t qy = c == 0 ? v.c[0].y : v.c[0].w;
#pragma unroll
            for (int32_t l = 0; l < 4; ++l) {
                iq2_signed(grid[__byte_perm(qx, 0, 0x4440 + l)], sign8_of7((qy >> (7 * l)) & 0x7fu),
                           w[8 * c + 2 * l], w[8 * c + 2 * l + 1]);
            }
            const float dw = dh * (0.5f + static_cast<float>(qy >> 28)) * 0.25f;
            if (c == 0) {
                d0 = dw;
            } else {
                d1 = dw;
            }
        }
    }

    template <int B, bool ALL, typename S>
    static __device__ __forceinline__ void item(S & s, const slot_t & v, int32_t j5, int32_t n, uint32_t mask,
                                                int32_t slot, [[maybe_unused]] const uint32_t (&kv)[4]) {
        uint32_t w[16];
        float    d0 = 0.0f, d1 = 0.0f;
        decode(v, s.grid, w, d0, d1);
        dn_iq_item_rows<false, B, ALL>(s, w, d0, 0.0f, d1, 0.0f, j5, n, mask, slot);
    }

    template <int U, int LR, bool P1 = false, typename S, typename KArgs, typename MaskT, typename SbT>
    static __device__ __forceinline__ void item_group(S & s, const KArgs & p, const slot_t & v, int32_t j5, int32_t n,
                                                      MaskT mask, const SbT & sb, int32_t slots_per_lane) {
        uint32_t w[16];
        float    d0 = 0.0f, d1 = 0.0f;
        decode(v, s.grid, w, d0, d1);
        dn_iq_item_group<false, U, LR, P1>(s, p, w, d0, 0.0f, d1, 0.0f, j5, n, mask, sb, slots_per_lane);
    }
};

// QFFL-GSQ: IQ2_XS down (1 chunk: 2 sub-blocks [qx0, qy0, qx1, qy1], d_bytes = 4: [FP16 d, sc0, sc1])
template <> struct dn_codec<fmt::iq2_xs> {
    static constexpr fmt     f        = fmt::iq2_xs;
    static constexpr int32_t chunks   = 1, d_bytes = 4, threads = 512, depth = 2;
    static constexpr int64_t expert_bytes = int64_t(n_item_k) * (chunks * 16 + d_bytes) * D;
    static constexpr bool    strided = true, transposed = false, kvalues = false, lanes = true;
    static constexpr int32_t grid_off = 18448, grid_len = 2048;
    using slot_t = dn_slot<f>;

    static __device__ __forceinline__ slot_t load(const uint8_t * pc, const uint8_t * pd, uint32_t z) {
        slot_t v;
        v.c[0] = __ldcs(reinterpret_cast<const uint4 *>(pc + z));
        v.d    = __ldcs(reinterpret_cast<const uint32_t *>(pd + z));
        return v;
    }

    static __device__ __forceinline__ void decode(const slot_t & v, const uint32_t * grid, uint32_t (&w)[16],
                                                  float & d00, float & d01, float & d10, float & d11) {
        const float dh = half_lo(v.d);
#pragma unroll
        for (int32_t c = 0; c < 2; ++c) {
            const uint32_t qx = c == 0 ? v.c[0].x : v.c[0].z;
            const uint32_t qy = c == 0 ? v.c[0].y : v.c[0].w;
#pragma unroll
            for (int32_t l = 0; l < 4; ++l) {
                const uint32_t val = ((l < 2 ? qx : qy) >> (16 * (l & 1))) & 0xffffu;
                iq2_signed(grid[val & 511u], sign8_of7(val >> 9), w[8 * c + 2 * l], w[8 * c + 2 * l + 1]);
            }
            const uint32_t sc  = (v.d >> (16 + 8 * c)) & 0xffu;
            const float    dlo = dh * (0.5f + static_cast<float>(sc & 0xfu)) * 0.25f;
            const float    dhi = dh * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
            if (c == 0) {
                d00 = dlo;
                d01 = dhi;
            } else {
                d10 = dlo;
                d11 = dhi;
            }
        }
    }

    template <int B, bool ALL, typename S>
    static __device__ __forceinline__ void item(S & s, const slot_t & v, int32_t j5, int32_t n, uint32_t mask,
                                                int32_t slot, [[maybe_unused]] const uint32_t (&kv)[4]) {
        uint32_t w[16];
        float    d00 = 0.0f, d01 = 0.0f, d10 = 0.0f, d11 = 0.0f;
        decode(v, s.grid, w, d00, d01, d10, d11);
        dn_iq_item_rows<true, B, ALL>(s, w, d00, d01, d10, d11, j5, n, mask, slot);
    }

    template <int U, int LR, bool P1 = false, typename S, typename KArgs, typename MaskT, typename SbT>
    static __device__ __forceinline__ void item_group(S & s, const KArgs & p, const slot_t & v, int32_t j5, int32_t n,
                                                      MaskT mask, const SbT & sb, int32_t slots_per_lane) {
        uint32_t w[16];
        float    d00 = 0.0f, d01 = 0.0f, d10 = 0.0f, d11 = 0.0f;
        decode(v, s.grid, w, d00, d01, d10, d11);
        dn_iq_item_group<true, U, LR, P1>(s, p, w, d00, d01, d10, d11, j5, n, mask, sb, slots_per_lane);
    }
};

// QFFL-GSQ: IQ2_S down (1 chunk: [qs0, sg0, qs1, sg1], d_bytes = 8: uint2 {[qh0, sc0, qh1, sc1], FP16 d})
template <> struct dn_codec<fmt::iq2_s> {
    static constexpr fmt     f        = fmt::iq2_s;
    static constexpr int32_t chunks   = 1, d_bytes = 8, threads = 512, depth = 2;
    static constexpr int64_t expert_bytes = int64_t(n_item_k) * (chunks * 16 + d_bytes) * D;
    static constexpr bool    strided = true, transposed = false, kvalues = false, lanes = true;
    static constexpr int32_t grid_off = 20496, grid_len = 4096;
    using slot_t = dn_slot<f>;

    static __device__ __forceinline__ slot_t load(const uint8_t * pc, const uint8_t * pd, uint32_t z) {
        slot_t v;
        v.c[0] = __ldcs(reinterpret_cast<const uint4 *>(pc + z));
        v.d    = __ldcs(reinterpret_cast<const uint2 *>(pd + z));
        return v;
    }

    static __device__ __forceinline__ void decode(const slot_t & v, const uint32_t * grid, uint32_t (&w)[16],
                                                  float & d00, float & d01, float & d10, float & d11) {
        const float dh = half_lo(v.d.y);
#pragma unroll
        for (int32_t c = 0; c < 2; ++c) {
            const uint32_t qs = c == 0 ? v.c[0].x : v.c[0].z;
            const uint32_t sg = c == 0 ? v.c[0].y : v.c[0].w;
            const uint32_t qh = (v.d.x >> (16 * c)) & 0xffu;
            const uint32_t sc = (v.d.x >> (16 * c + 8)) & 0xffu;
#pragma unroll
            for (int32_t l = 0; l < 4; ++l) {
                const uint32_t idx = __byte_perm(qs, 0, 0x4440 + l) | ((qh << (8 - 2 * l)) & 0x300u);
                iq2_signed(grid[idx], sg >> (8 * l), w[8 * c + 2 * l], w[8 * c + 2 * l + 1]);
            }
            const float dlo = dh * (0.5f + static_cast<float>(sc & 0xfu)) * 0.25f;
            const float dhi = dh * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
            if (c == 0) {
                d00 = dlo;
                d01 = dhi;
            } else {
                d10 = dlo;
                d11 = dhi;
            }
        }
    }

    template <int B, bool ALL, typename S>
    static __device__ __forceinline__ void item(S & s, const slot_t & v, int32_t j5, int32_t n, uint32_t mask,
                                                int32_t slot, [[maybe_unused]] const uint32_t (&kv)[4]) {
        uint32_t w[16];
        float    d00 = 0.0f, d01 = 0.0f, d10 = 0.0f, d11 = 0.0f;
        decode(v, s.grid, w, d00, d01, d10, d11);
        dn_iq_item_rows<true, B, ALL>(s, w, d00, d01, d10, d11, j5, n, mask, slot);
    }

    template <int U, int LR, bool P1 = false, typename S, typename KArgs, typename MaskT, typename SbT>
    static __device__ __forceinline__ void item_group(S & s, const KArgs & p, const slot_t & v, int32_t j5, int32_t n,
                                                      MaskT mask, const SbT & sb, int32_t slots_per_lane) {
        uint32_t w[16];
        float    d00 = 0.0f, d01 = 0.0f, d10 = 0.0f, d11 = 0.0f;
        decode(v, s.grid, w, d00, d01, d10, d11);
        dn_iq_item_group<true, U, LR, P1>(s, p, w, d00, d01, d10, d11, j5, n, mask, sb, slots_per_lane);
    }
};

// QFFL-GSQ: IQ3_XXS down (1 chunk: [qs0(8B), qs1(8B)], d_bytes = 16: uint4 {sg0, sg1, FP16 d, 0})
// All iq3xxs_grid bytes are in [4, 62] (nonzero), so (g ^ m) + (m & 0x01010101u) is exact two's-complement negation.
template <> struct dn_codec<fmt::iq3_xxs> {
    static constexpr fmt     f        = fmt::iq3_xxs;
    static constexpr int32_t chunks   = 1, d_bytes = 16, threads = 512, depth = 2;
    static constexpr int64_t expert_bytes = int64_t(n_item_k) * (chunks * 16 + d_bytes) * D;
    static constexpr bool    strided = true, transposed = false, kvalues = false, lanes = true;
    static constexpr int32_t grid_off = 14336, grid_len = 1024;
    using slot_t = dn_slot<f>;

    static __device__ __forceinline__ slot_t load(const uint8_t * pc, const uint8_t * pd, uint32_t z) {
        slot_t v;
        v.c[0] = __ldcs(reinterpret_cast<const uint4 *>(pc + z));
        v.d    = __ldcs(reinterpret_cast<const uint4 *>(pd + z));
        return v;
    }

    static __device__ __forceinline__ void decode(const slot_t & v, const uint32_t * grid, uint32_t (&w)[16],
                                                  float & d0, float & d1) {
        const float dh = half_lo(v.d.z);
#pragma unroll
        for (int32_t c = 0; c < 2; ++c) {
            const uint32_t qx = c == 0 ? v.c[0].x : v.c[0].z;
            const uint32_t qy = c == 0 ? v.c[0].y : v.c[0].w;
            const uint32_t sg = c == 0 ? v.d.x : v.d.y;
#pragma unroll
            for (int32_t l = 0; l < 4; ++l) {
                uint32_t m0, m1;
                sign_masks7((sg >> (7 * l)) & 0x7fu, m0, m1);
                const uint32_t qw = l < 2 ? qx : qy;
                const uint32_t g0 = grid[__byte_perm(qw, 0, 0x4440 + 2 * (l & 1))];
                const uint32_t g1 = grid[__byte_perm(qw, 0, 0x4440 + 2 * (l & 1) + 1)];
                w[8 * c + 2 * l]     = (g0 ^ m0) + (m0 & 0x01010101u);
                w[8 * c + 2 * l + 1] = (g1 ^ m1) + (m1 & 0x01010101u);
            }
            const float dw = dh * (0.5f + static_cast<float>(sg >> 28)) * 0.5f;
            if (c == 0) {
                d0 = dw;
            } else {
                d1 = dw;
            }
        }
    }

    template <int B, bool ALL, typename S>
    static __device__ __forceinline__ void item(S & s, const slot_t & v, int32_t j5, int32_t n, uint32_t mask,
                                                int32_t slot, [[maybe_unused]] const uint32_t (&kv)[4]) {
        uint32_t w[16];
        float    d0 = 0.0f, d1 = 0.0f;
        decode(v, s.grid, w, d0, d1);
        dn_iq_item_rows<false, B, ALL>(s, w, d0, 0.0f, d1, 0.0f, j5, n, mask, slot);
    }

    template <int U, int LR, bool P1 = false, typename S, typename KArgs, typename MaskT, typename SbT>
    static __device__ __forceinline__ void item_group(S & s, const KArgs & p, const slot_t & v, int32_t j5, int32_t n,
                                                      MaskT mask, const SbT & sb, int32_t slots_per_lane) {
        uint32_t w[16];
        float    d0 = 0.0f, d1 = 0.0f;
        decode(v, s.grid, w, d0, d1);
        dn_iq_item_group<false, U, LR, P1>(s, p, w, d0, 0.0f, d1, 0.0f, j5, n, mask, sb, slots_per_lane);
    }
};

// QFFL-GSQ: IQ3_S down (1 chunk: [qs0(8B), qs1(8B)], d_bytes = 16: uint4 {sg0, sg1, [qh0, qh1, sc_byte, 0], FP16 d})
template <> struct dn_codec<fmt::iq3_s> {
    static constexpr fmt     f        = fmt::iq3_s;
    static constexpr int32_t chunks   = 1, d_bytes = 16, threads = 512, depth = 2;
    static constexpr int64_t expert_bytes = int64_t(n_item_k) * (chunks * 16 + d_bytes) * D;
    static constexpr bool    strided = true, transposed = false, kvalues = false, lanes = true;
    static constexpr int32_t grid_off = 15360, grid_len = 2048;
    using slot_t = dn_slot<f>;

    static __device__ __forceinline__ slot_t load(const uint8_t * pc, const uint8_t * pd, uint32_t z) {
        slot_t v;
        v.c[0] = __ldcs(reinterpret_cast<const uint4 *>(pc + z));
        v.d    = __ldcs(reinterpret_cast<const uint4 *>(pd + z));
        return v;
    }

    static __device__ __forceinline__ void decode(const slot_t & v, const uint32_t * grid, uint32_t (&w)[16],
                                                  float & d0, float & d1) {
        const float dh = half_lo(v.d.w);
#pragma unroll
        for (int32_t c = 0; c < 2; ++c) {
            const uint32_t qx = c == 0 ? v.c[0].x : v.c[0].z;
            const uint32_t qy = c == 0 ? v.c[0].y : v.c[0].w;
            const uint32_t sg = c == 0 ? v.d.x : v.d.y;
            const uint32_t qh = (v.d.z >> (8 * c)) & 0xffu;
            const uint32_t sc = (v.d.z >> (16 + 4 * c)) & 0xfu;
#pragma unroll
            for (int32_t l = 0; l < 4; ++l) {
                const uint32_t sb = (sg >> (8 * l)) & 0xffu;
                const uint32_t qw = l < 2 ? qx : qy;
                const uint32_t i0 = __byte_perm(qw, 0, 0x4440 + 2 * (l & 1)) | ((qh << (8 - 2 * l)) & 0x100u);
                const uint32_t i1 = __byte_perm(qw, 0, 0x4440 + 2 * (l & 1) + 1) | ((qh << (7 - 2 * l)) & 0x100u);
                w[8 * c + 2 * l]     = grid[i0] ^ (sign_lo(sb) & 0xfefefefeu);
                w[8 * c + 2 * l + 1] = grid[i1] ^ (sign_hi(sb) & 0xfefefefeu);
            }
            const float dw = dh * static_cast<float>(1u + 2u * sc);
            if (c == 0) {
                d0 = dw;
            } else {
                d1 = dw;
            }
        }
    }

    template <int B, bool ALL, typename S>
    static __device__ __forceinline__ void item(S & s, const slot_t & v, int32_t j5, int32_t n, uint32_t mask,
                                                int32_t slot, [[maybe_unused]] const uint32_t (&kv)[4]) {
        uint32_t w[16];
        float    d0 = 0.0f, d1 = 0.0f;
        decode(v, s.grid, w, d0, d1);
        dn_iq_item_rows<false, B, ALL>(s, w, d0, 0.0f, d1, 0.0f, j5, n, mask, slot);
    }

    template <int U, int LR, bool P1 = false, typename S, typename KArgs, typename MaskT, typename SbT>
    static __device__ __forceinline__ void item_group(S & s, const KArgs & p, const slot_t & v, int32_t j5, int32_t n,
                                                      MaskT mask, const SbT & sb, int32_t slots_per_lane) {
        uint32_t w[16];
        float    d0 = 0.0f, d1 = 0.0f;
        decode(v, s.grid, w, d0, d1);
        dn_iq_item_group<false, U, LR, P1>(s, p, w, d0, 0.0f, d1, 0.0f, j5, n, mask, sb, slots_per_lane);
    }
};

template <fmt F> constexpr bool dn_codec_ok() {
    using C = dn_codec<F>;
    return C::chunks == down_chunks(F) && C::d_bytes == down_d_bytes(F) &&
           C::expert_bytes == int64_t(n_item_k) * (C::chunks * 16 + C::d_bytes) * D;
}

static_assert(dn_codec_ok<fmt::iq4_nl>() && dn_codec_ok<fmt::q2_0>() && dn_codec_ok<fmt::q8_0>() &&
                  dn_codec_ok<fmt::q5_1>() && dn_codec_ok<fmt::q5_k>() && dn_codec_ok<fmt::q6_k>() &&
                  dn_codec_ok<fmt::iq2_xxs>() && dn_codec_ok<fmt::iq2_xs>() && dn_codec_ok<fmt::iq2_s>() &&
                  dn_codec_ok<fmt::iq3_xxs>() && dn_codec_ok<fmt::iq3_s>(),
              "the down codecs' bytes are the packed layout's");

// routed down format f has a lanes form (its codec's lanes), for the host's checks: one switch over the codecs
constexpr bool dn_lanes(fmt f) {
    switch (f) {
        case fmt::iq4_nl:
            return dn_codec<fmt::iq4_nl>::lanes;
        case fmt::q2_0:
            return dn_codec<fmt::q2_0>::lanes;
        case fmt::q8_0:
            return dn_codec<fmt::q8_0>::lanes;
        case fmt::q5_1:
            return dn_codec<fmt::q5_1>::lanes;
        case fmt::q5_k:
            return dn_codec<fmt::q5_k>::lanes;
        case fmt::q6_k:
            return dn_codec<fmt::q6_k>::lanes;
        case fmt::iq2_xxs:
            return dn_codec<fmt::iq2_xxs>::lanes;
        case fmt::iq2_xs:
            return dn_codec<fmt::iq2_xs>::lanes;
        case fmt::iq2_s:
            return dn_codec<fmt::iq2_s>::lanes;
        case fmt::iq3_xxs:
            return dn_codec<fmt::iq3_xxs>::lanes;
        case fmt::iq3_s:
            return dn_codec<fmt::iq3_s>::lanes;
        default:
            return false;
    }
}

}  // namespace
}  // namespace fn::experts
