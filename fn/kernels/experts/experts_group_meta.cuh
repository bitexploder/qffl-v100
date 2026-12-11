#pragma once

// QFFL2: cross-user grouped MoE schedule (built once on device per layer inside router_tc_kernel / joint_body
// epilogue or standalone group_meta_kernel, consumed by gate_up_group_kernel and down_group_kernel).
// Fits inside fn::experts::group_meta_bytes (4096 B).

#include "fn/kernels/experts/experts.h"

#include <cstdint>

#if defined(__CUDACC__)
#include "fn/kernels/experts/experts_meta.cuh"
#endif

namespace fn::experts {

constexpr int32_t group_max_rows   = max_lanes * max_rows;               // 40 (U = 8, LR = 5)
constexpr int32_t group_max_exp    = group_max_rows * fn::n_expert_used; // 320 (Q4-35B: 40 * 8)
constexpr int32_t group_gu_kcap    = 8;                                  // max active rows per gate_up entry (red fits 96 KB)

struct alignas(16) group_meta {
    int32_t  n_e;                                 // unique routed experts across all U lanes (for down_group)
    int32_t  n_gu_e;                              // gate_up entries after splitting popc > group_gu_kcap
    int32_t  bad;                                 // 0 ok, 1 out-of-range expert ID in any lane
    int32_t  pad0;
    int32_t  lane_n_slots[max_lanes];             // each lane's routed GLU slot count (shared rows start here)
    uint16_t gu_e[group_max_exp];                 // expert ID of each gate_up entry (sorted heaviest-first)
    uint64_t gu_mask[group_max_exp];              // active (ln * LR + b) bitmask, 1 <= popc <= group_gu_kcap
    uint16_t gu_dst[group_max_exp][group_gu_kcap];// compact row k's destination: (ln << 6) | local_slot
    uint16_t dn_e[group_max_exp];                 // unique expert ID for down_group (sorted heaviest-first)
    uint64_t dn_mask[group_max_exp];              // full active (ln * LR + b) bitmask, 1 <= popc <= 40
    uint8_t  dn_lane_sb[group_max_exp][max_lanes];// starting local GLU slot in lane ln for expert dn_e[ge]
    uint8_t  row_slot[group_max_rows][fn::n_expert_used]; // local GLU slot of (ln * LR + b, route rank k)
};

static_assert(sizeof(group_meta) <= group_meta_bytes, "group_meta fits group_meta_bytes");
static_assert(fn::n_expert == 256, "group_meta builder uses 1 thread per expert for 256 experts");
static_assert(max_slots + max_rows < 64 && max_lanes <= 1024, "local GLU slot fits in 6 bits and lane in upper bits of uint16_t gu_dst");

#if defined(__CUDACC__)
#include <type_traits>

template <int U> using group_mask_t = std::conditional_t<(U <= 4), uint32_t, uint64_t>;

__device__ __forceinline__ int32_t group_mask_ffs(uint32_t m) { return __ffs(static_cast<int>(m)); }
__device__ __forceinline__ int32_t group_mask_ffs(uint64_t m) { return __ffsll(static_cast<long long>(m)); }
__device__ __forceinline__ int32_t group_mask_popc(uint32_t m) { return __popc(m); }
__device__ __forceinline__ int32_t group_mask_popc(uint64_t m) { return __popcll(m); }

template <int U> __device__ __forceinline__ group_mask_t<U> load_group_mask(const uint64_t * p) {
    if constexpr (U <= 4) {
        return __ldg(reinterpret_cast<const uint32_t *>(p));
    } else {
        return __ldg(p);
    }
}

template <int U, int LR> struct group_meta_smem {
    static constexpr int32_t C = cap_of(LR);
    using exp_mask_t = std::conditional_t<(U <= 4), uint32_t, unsigned long long>;
    int32_t    sm_ids[U][LR * fn::n_expert_used];
    exp_mask_t exp_mask[fn::n_expert];
    int32_t    sm_bad;
    int32_t    pad;
    meta_c<C>  sm_m[U];
    uint8_t    lane_sb[U][fn::n_expert];
    int32_t    sm_wdn[5][8];
    int32_t    sm_wgu0[8];
};

// Block-wide builder callable from either a 256-thread standalone CTA or a 512-thread router CTA.
// Every thread in the CTA enters and hits every __syncthreads(); threads tid < 256 perform all work.
template <int U, int LR, typename ReadId, int NMeta = max_lanes>
__device__ __forceinline__ void build_group_meta_block(ReadId &&      read_id,
                                                       uint8_t * const (&lane_meta)[NMeta],
                                                       uint32_t * const * status_arr,
                                                       uint8_t *      group_meta_ptr,
                                                       uint8_t *      sm_raw) {
    constexpr int32_t C      = cap_of(LR);
    constexpr int32_t n_used = fn::n_expert_used;
    constexpr int32_t n_exp  = fn::n_expert;
    constexpr int32_t n_ids  = U * LR * n_used;
    using M                  = group_mask_t<U>;
    using EM                 = typename group_meta_smem<U, LR>::exp_mask_t;

    group_meta_smem<U, LR> & sm = *reinterpret_cast<group_meta_smem<U, LR> *>(sm_raw);
    group_meta * const       gm = reinterpret_cast<group_meta *>(group_meta_ptr);

    const int32_t tid  = static_cast<int32_t>(threadIdx.x);
    const int32_t w    = tid >> 5;
    const int32_t lane = tid & 31;

    if (tid < n_exp) {
        sm.exp_mask[tid] = EM(0);
    }
    if (tid == 0) {
        sm.sm_bad = 0;
    }
    __syncthreads();

    if (tid < 256) {
        for (int32_t i = tid; i < n_ids; i += 256) {
            const int32_t ln  = i / (LR * n_used);
            const int32_t idx = i - ln * (LR * n_used);
            const int32_t id  = read_id(ln, idx);
            sm.sm_ids[ln][idx] = id;
            if (id < 0 || id >= n_exp) {
                atomicOr(&sm.sm_bad, 1);
            } else {
                const int32_t b = idx / n_used;
                atomicOr(&sm.exp_mask[id], EM(1) << (ln * LR + b));
            }
        }
    }
    __syncthreads();

    if (sm.sm_bad != 0) {
        if (tid == 0) {
            gm->n_e    = 0;
            gm->n_gu_e = 0;
            gm->bad    = 1;
        }
        if (tid < U) {
            if (lane_meta[tid] != nullptr) {
                reinterpret_cast<int32_t *>(lane_meta[tid])[meta_w_bad] = 1;
            }
            if (status_arr != nullptr && status_arr[tid] != nullptr) {
                *status_arr[tid] = 1u;
            }
        }
        return;
    }

    if (w < U) {
        build_meta_of<LR>([&](int32_t i) { return sm.sm_ids[w][i]; }, sm.sm_m[w]);
        __syncwarp();
        if (lane_meta[w] != nullptr) {
            const uint4 * const src = reinterpret_cast<const uint4 *>(&sm.sm_m[w]);
            uint4 * const       dst = reinterpret_cast<uint4 *>(lane_meta[w]);
#pragma unroll 1
            for (int32_t i = lane; i < meta_words_c<C>; i += 32) {
                dst[i] = src[i];
            }
        }
        for (int32_t lu = lane; lu < sm.sm_m[w].n_u; lu += 32) {
            sm.lane_sb[w][sm.sm_m[w].e[lu]] = static_cast<uint8_t>(sm.sm_m[w].slot_base[lu]);
        }
        for (int32_t idx = lane; idx < LR * n_used; idx += 32) {
            const int32_t b = idx / n_used;
            const int32_t k = idx - b * n_used;
            const int32_t u = sm.sm_m[w].u_of[idx];
            gm->row_slot[w * LR + b][k] =
                static_cast<uint8_t>(sm.sm_m[w].slot_base[u] + __popc(sm.sm_m[w].mask[u] & ((1u << b) - 1u)));
        }
        if (lane == 0) {
            gm->lane_n_slots[w] = sm.sm_m[w].n_slots;
        }
    }
    __syncthreads();

    const int32_t  e        = tid;
    const M        mask     = tid < n_exp ? static_cast<M>(sm.exp_mask[e]) : M(0);
    const int32_t  cnt      = group_mask_popc(mask);
    const int32_t  bkt      = cnt == 0 ? -1 : cnt >= 5 ? 0 : (5 - cnt);
    const int32_t  gu_parts = (cnt + group_gu_kcap - 1) / group_gu_kcap;
    const uint32_t full     = 0xffffffffu;
    const uint32_t lt       = (1u << lane) - 1u;

    // QFFL5 5C: single-pass 5-bucket prefix scatter (1 barrier instead of 10).
    // Only bucket 0 (cnt >= 5) can have gu_parts > 1; buckets 1..4 (cnt 4..1) always have gu_parts == 1.
    int32_t dn_inw = 0, gu_inw = 0;
    if (tid < n_exp) {
        const uint32_t b0 = __ballot_sync(full, bkt == 0);
        const uint32_t b1 = __ballot_sync(full, bkt == 1);
        const uint32_t b2 = __ballot_sync(full, bkt == 2);
        const uint32_t b3 = __ballot_sync(full, bkt == 3);
        const uint32_t b4 = __ballot_sync(full, bkt == 4);
        const int32_t  my_gu0  = (bkt == 0) ? gu_parts : 0;
        int32_t        gu0_inc = my_gu0;
#pragma unroll
        for (int32_t off = 1; off < 32; off <<= 1) {
            const int32_t v = __shfl_up_sync(full, gu0_inc, off);
            if (lane >= off) {
                gu0_inc += v;
            }
        }
        if (lane == 31) {
            sm.sm_wdn[0][w] = __popc(b0);
            sm.sm_wdn[1][w] = __popc(b1);
            sm.sm_wdn[2][w] = __popc(b2);
            sm.sm_wdn[3][w] = __popc(b3);
            sm.sm_wdn[4][w] = __popc(b4);
            sm.sm_wgu0[w]   = gu0_inc;
        }
        if (bkt == 0) {
            dn_inw = __popc(b0 & lt);
            gu_inw = gu0_inc - my_gu0;
        } else if (bkt > 0) {
            const uint32_t bb = bkt == 1 ? b1 : bkt == 2 ? b2 : bkt == 3 ? b3 : b4;
            dn_inw            = __popc(bb & lt);
            gu_inw            = dn_inw;
        }
    }
    __syncthreads();

    if (tid < n_exp && bkt >= 0) {
        int32_t dn_base = 0, gu_base = 0;
#pragma unroll
        for (int32_t bk = 0; bk < 5; ++bk) {
            if (bk < bkt) {
#pragma unroll
                for (int32_t k = 0; k < 8; ++k) {
                    const int32_t c_dn = sm.sm_wdn[bk][k];
                    dn_base += c_dn;
                    gu_base += bk == 0 ? sm.sm_wgu0[k] : c_dn;
                }
            } else if (bk == bkt) {
#pragma unroll
                for (int32_t k = 0; k < 8; ++k) {
                    if (k < w) {
                        const int32_t c_dn = sm.sm_wdn[bk][k];
                        dn_base += c_dn;
                        gu_base += bk == 0 ? sm.sm_wgu0[k] : c_dn;
                    }
                }
            }
        }
        const int32_t di = dn_base + dn_inw;
        gm->dn_e[di]     = static_cast<uint16_t>(e);
        gm->dn_mask[di]  = static_cast<uint64_t>(mask);
#pragma unroll
        for (int32_t ln = 0; ln < U; ++ln) {
            const uint32_t m_ln    = static_cast<uint32_t>((mask >> (ln * LR)) & ((M(1) << LR) - M(1)));
            gm->dn_lane_sb[di][ln] = m_ln != 0u ? sm.lane_sb[ln][e] : 0u;
        }
        const int32_t gi  = gu_base + gu_inw;
        M             rem = mask;
        for (int32_t c = 0; c < gu_parts; ++c) {
            M cmask = M(0);
            for (int32_t k = 0; k < group_gu_kcap && rem != M(0); ++k) {
                const int32_t  r      = group_mask_ffs(rem) - 1;
                rem                  &= rem - M(1);
                cmask                |= M(1) << r;
                const int32_t  ln     = r / LR;
                const int32_t  b      = r - ln * LR;
                const uint32_t m_ln   = static_cast<uint32_t>((mask >> (ln * LR)) & ((M(1) << LR) - M(1)));
                const int32_t  slot   = static_cast<int32_t>(sm.lane_sb[ln][e]) + __popc(m_ln & ((1u << b) - 1u));
                gm->gu_dst[gi + c][k] = static_cast<uint16_t>((ln << 6) | slot);
            }
            gm->gu_e[gi + c]    = static_cast<uint16_t>(e);
            gm->gu_mask[gi + c] = static_cast<uint64_t>(cmask);
        }
    }

    if (tid == 0) {
        int32_t tot_dn = 0, tot_gu = 0;
#pragma unroll
        for (int32_t bk = 0; bk < 5; ++bk) {
#pragma unroll
            for (int32_t k = 0; k < 8; ++k) {
                const int32_t c_dn = sm.sm_wdn[bk][k];
                tot_dn += c_dn;
                tot_gu += bk == 0 ? sm.sm_wgu0[k] : c_dn;
            }
        }
        gm->n_e    = tot_dn;
        gm->n_gu_e = tot_gu;
        gm->bad    = 0;
    }
}
#endif // __CUDACC__

} // namespace fn::experts
