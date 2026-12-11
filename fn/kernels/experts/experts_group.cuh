#pragma once

// QFFL2: cross-user grouped joint gate_up for Qwen4-35B-A3B (Q4_K / Q5_K routed + Q8_0 shared, U = 2..4, LR = 2..5).
// Eliminates FMS3's two overheads:
//   1. group_meta_kernel (1 CTA, 256 threads = 1 thread/expert) builds both per-lane meta_c<C> and the sorted
//      cross-user [256] schedule ONCE on device (~2 us), instead of repeating a 5-barrier prologue in all 72 blocks.
//   2. gate_up_group_kernel (72 CTAs, 512 threads) stages all M = U * LR rows once, streams routed units across all
//      72 SMs with continuous cross-unit ring prefetch (zero cold priming) into compact K_CAP = 8 reduction slots, and
//      runs the Q8_0 shared expert 1x (L2-cached across U lanes) on blocks 0..7 (ranks 0..7 in the snake deal).
// Every lane's GLU codes/scales, meta, and status are bitwise identical to gate_up_lanes.


#include "fn/kernels/experts/experts_group_meta.cuh"
#include "fn/kernels/experts/experts_gu.cuh"

#include <atomic>
#include <cstdint>

namespace fn::experts {
namespace {

// QFFL11b: size launch-arg lane arrays by N = (U <= 4 ? 4 : max_lanes) so U <= 4 recovers baseline CONSTANT[0] size.
template <int N> struct gate_up_lanes_kargs_n {
    gate_up_args s[N];
    uint8_t *    group_meta;
    bool         group_meta_ready;
};

// ---- 1-CTA standalone schedule builder (used when group_meta_ready is false, e.g. ex-test) ----------------------
template <int U, int LR>
__global__ void __launch_bounds__(256, 1)
    group_meta_kernel(const __grid_constant__ gate_up_lanes_kargs_n<(U <= 4 ? 4 : max_lanes)> p) {
    constexpr int32_t N = (U <= 4 ? 4 : max_lanes);
    __shared__ uint4 sm_raw[(sizeof(group_meta_smem<U, LR>) + 15) / 16];
    uint8_t *  lmeta[N];
    uint32_t * lstat[N];
#pragma unroll
    for (int32_t i = 0; i < N; ++i) {
        lmeta[i] = i < U ? p.s[i].meta : nullptr;
        lstat[i] = i < U ? p.s[i].status : nullptr;
    }
    build_group_meta_block<U, LR>(
        [&](int32_t ln, int32_t idx) { return __ldg(p.s[ln].ids + idx); },
        lmeta, lstat, p.group_meta, reinterpret_cast<uint8_t *>(sm_raw));
}

// ---- L2-cached Q8_0 shared unit for gate_up_group (bitwise identical to shared_unit<q8_0, q8_0, B>) -------------
__device__ __forceinline__ void sh_load_q8_ldg(fn::dense::raw<dfmt::q8_0> & v, const uint8_t * w, int32_t tile,
                                               int32_t s, int32_t r, int32_t q) {
    const fn::dense::cursor c = fn::dense::make_cursor<dfmt::q8_0>(sh_step<dfmt::q8_0>(w, opaque(tile), s), r, q);
#pragma unroll
    for (int32_t jj = 0; jj < 4; ++jj) {
        v.c[jj] = __ldg(reinterpret_cast<const uint4 *>(c.p[0] + 512 * jj));
    }
    v.d = __ldg(reinterpret_cast<const uint32_t *>(c.p[1]));
}

template <int B>
__device__ __forceinline__ void shared_unit_q8_cached(const gate_up_args & a, int32_t g, int32_t w, int32_t lane,
                                                      const fn::dense::act & x, float * red) {
    const int32_t s  = w % sh_steps;
    const int32_t h  = w / sh_steps;
    const int32_t r  = lane >> 2;
    const int32_t q  = lane & 3;
    const int32_t t0 = 4 * g + h;
    const int32_t t1 = t0 + 2;
    fn::dense::raw<dfmt::q8_0> g0, g1;
    sh_load_q8_ldg(g0, a.sh_gate, t0, s, r, q);
    sh_load_q8_ldg(g1, a.sh_gate, t1, s, r, q);
    fn::dense::raw<dfmt::q8_0> u0, u1;
    sh_item<dfmt::q8_0, B>(g0, s, q, 8 * h + r, a.grids, nullptr, x, red);
    sh_load_q8_ldg(u0, a.sh_up, t0, s, r, q);
    sh_item<dfmt::q8_0, B>(g1, s, q, 8 * (h + 2) + r, a.grids, nullptr, x, red);
    sh_load_q8_ldg(u1, a.sh_up, t1, s, r, q);
    sh_item<dfmt::q8_0, B>(u0, s, q, 32 + 8 * h + r, a.grids, nullptr, x, red);
    sh_item<dfmt::q8_0, B>(u1, s, q, 32 + 8 * (h + 2) + r, a.grids, nullptr, x, red);
}

// Compact K-quant optional-row loop writing consecutive active rows 1..nr-1 into compact red slots 1..nr-1
template <typename CD, typename MaskT>
__device__ __forceinline__ void kq_out_group(const typename CD::row & kr,
                                             const uint8_t *          xs,
                                             const float4 *           xm,
                                             int32_t                  j,
                                             MaskT                    rest,
                                             float *                  red,
                                             int32_t                  r,
                                             int32_t                  w,
                                             int32_t                  lane) {
    int32_t slot = 1;
#pragma unroll 1
    for (; rest != MaskT(0); rest &= rest - MaskT(1), ++slot) {
        const int32_t  b     = group_mask_ffs(rest) - 1;
        const uint4 *  xb    = reinterpret_cast<const uint4 *>(xs + b * x_codes);
        const uint4    c0    = xb[fn::dense::swz(2 * j)], c1 = xb[fn::dense::swz(2 * j + 1)];
        const uint32_t ab[8] = { c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w };
        const float4   xmb   = xm[b * n_sub + j];
        kq_store(CD::part(kr, ab, xmb.x, xmb.y), red + (slot * 64 + r) * red_stride + w, lane);
    }
}

// QFFL11: L1-cached __ldg variant for M > 20 (U = 5..8) when xs/xm are not staged in smem (keeps full K_CAP = 8).
template <typename CD, int LR, typename KArgs, typename MaskT>
__device__ __forceinline__ void kq_out_group_ldg(const typename CD::row & kr,
                                                 const KArgs &            p,
                                                 int32_t                  j,
                                                 MaskT                    rest,
                                                 float *                  red,
                                                 int32_t                  r,
                                                 int32_t                  w,
                                                 int32_t                  lane) {
    int32_t slot = 1;
#pragma unroll 1
    for (; rest != MaskT(0); rest &= rest - MaskT(1), ++slot) {
        const int32_t        row  = group_mask_ffs(rest) - 1;
        const int32_t        ln   = row / LR;
        const int32_t        b    = row - ln * LR;
        const int32_t        lrun = b * n_sub + j;
        const gate_up_args & al   = p.s[ln];
        const uint4 *        src  = reinterpret_cast<const uint4 *>(al.x.codes) + 2 * lrun;
        const uint4          c0   = __ldg(src);
        const uint4          c1   = __ldg(src + 1);
        const float2         sc   = __ldg(reinterpret_cast<const float2 *>(al.x.scales) + lrun);
        const uint32_t       ab[8] = { c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w };
        kq_store(CD::part(kr, ab, sc.x, sc.y), red + (slot * 64 + r) * red_stride + w, lane);
    }
}

template <int U, int LR> __host__ __device__ constexpr bool gu_group_stage_x() {
    return U * LR <= 20;
}

template <int U, int LR> __host__ __device__ constexpr int32_t gu_group_smem_bytes() {
    constexpr int32_t M         = U * LR;
    constexpr int32_t red_bytes = group_gu_kcap * 64 * red_stride * 4;
    constexpr int32_t sh_bytes  = 4 * 64 * sh_stride * 4 + LR * (x_codes + x_meta);
    static_assert(red_bytes >= 4 * 64 * sh_stride * 4, "red holds 4 shared rows");
    if constexpr (gu_group_stage_x<U, LR>()) {
        return M * (x_codes + x_meta) + red_bytes;
    } else {
        return red_bytes > sh_bytes ? red_bytes : sh_bytes;
    }
}

// ---- 72-CTA cross-user grouped gate_up kernel (Q4_K / Q5_K / Q8_0 routed + Q8_0 shared) -------------------------
template <fmt F, int U, int LR, int DEPTH>
__global__ void __launch_bounds__(gu_threads, 1)
    gate_up_group_kernel(const __grid_constant__ gate_up_lanes_kargs_n<(U <= 4 ? 4 : max_lanes)> p) {
    static_assert(gu_codec<F>::kq || F == fmt::q8_0, "QFFL2/QFFL6 grouped gate_up supports K-quant and Q8_0 routed formats");
    constexpr int32_t M         = U * LR;
    constexpr bool    STAGE_X   = gu_group_stage_x<U, LR>();
    using             MaskT     = group_mask_t<U>;
    constexpr int32_t n_runs    = M * n_sub;
    constexpr int32_t n_run_it  = (n_runs + gu_threads - 1) / gu_threads;
    static_assert(gu_group_smem_bytes<U, LR>() <= 96 * 1024, "grouped gate_up fits 96 KB smem");

    using CD = gu_codec<F>;
    constexpr int32_t CC = CD::CC;
    constexpr int64_t T  = CD::T;

    const group_meta * const gm = reinterpret_cast<const group_meta *>(p.group_meta);
    if (__ldg(&gm->bad) != 0) {
        return;
    }

    extern __shared__ uint4 smem_u4[];
    uint8_t * const smem = reinterpret_cast<uint8_t *>(smem_u4);
    uint8_t * const xs   = STAGE_X ? smem : nullptr;
    float4 * const  xm   = STAGE_X ? reinterpret_cast<float4 *>(smem + M * x_codes) : nullptr;
    float * const   red  = reinterpret_cast<float *>(STAGE_X ? (smem + M * (x_codes + x_meta)) : smem);

    const int32_t  blk  = static_cast<int32_t>(blockIdx.x);
    const int32_t  tid  = static_cast<int32_t>(threadIdx.x);
    const int32_t  lane = tid & 31;
    const int32_t  w    = tid >> 5;
    const int32_t  j    = tid >> 3;
    const int32_t  rs   = tid & 7;
    const int32_t  sb   = j >> 3;
    const uint32_t mz   = gridDim.x == n_sm ? 0u : ~0u;

    // 1. Issue non-peer activation loads for all M rows immediately (when STAGE_X; overlaps with weight ring priming).
    uint4  xc0[STAGE_X ? n_run_it : 1], xc1[STAGE_X ? n_run_it : 1];
    float2 xsc[STAGE_X ? n_run_it : 1];
    if constexpr (STAGE_X) {
#pragma unroll
        for (int32_t k = 0; k < n_run_it; ++k) {
            const int32_t run = tid + k * gu_threads;
            xc0[k] = make_uint4(0u, 0u, 0u, 0u);
            xc1[k] = make_uint4(0u, 0u, 0u, 0u);
            xsc[k] = make_float2(0.0f, 0.0f);
            if (run < n_runs) {
                const int32_t        row  = run / n_sub;
                const int32_t        jj   = run - row * n_sub;
                const int32_t        ln   = row / LR;
                const int32_t        b    = row - ln * LR;
                const gate_up_args & al   = p.s[ln];
                const bool           peer = al.hmix != nullptr && jj / (n_sub / 2) == al.hmix_peer_half;
                if (!peer) {
                    const int32_t lrun = b * n_sub + jj;
                    const uint4 * src  = reinterpret_cast<const uint4 *>(al.x.codes) + 2 * lrun;
                    xc0[k]             = __ldg(src);
                    xc1[k]             = __ldg(src + 1);
                    xsc[k]             = __ldg(reinterpret_cast<const float2 *>(al.x.scales) + lrun);
                }
            }
        }
    }

    // 2. Compute this block's snake-dealt routed units directly: the 8 * U shared units (one per lane & channel group)
    // occupy ranks 0 .. 8 * U - 1 so U * 8 SMs run one LR-row shared unit each in parallel (hitting L2 cache together,
    // zero serial passes on blocks 0..7) and each skips wave 0 of routed units.
    constexpr int32_t n_sh     = unit_groups * U;
    const int32_t     n_gu_e   = __ldg(&gm->n_gu_e);
    const int32_t     n_routed = unit_groups * n_gu_e;
    const int32_t     k0       = blk < n_sh ? 1 : 0;
    const auto        unit_at  = [&](int32_t i) -> int32_t {
        const int32_t k = i + k0;
        const int32_t r = k * n_sm + ((k & 1) != 0 ? (n_sm - 1 - blk) : blk);
        const int32_t t = r - n_sh;
        return t < n_routed ? t : -1;
    };
    const int32_t t_first = unit_at(0);
    // Count how many routed units belong to this block (at most ~20).
    int32_t n_mine = 0;
    while (unit_at(n_mine) >= 0) {
        ++n_mine;
    }

    const uint8_t * const w_base = p.s[0].w;
    const auto tile_of = [&](int32_t t) -> const uint8_t * {
        const int32_t ge = t / n_group;
        const int32_t g  = t - ge * n_group;
        const int32_t e  = static_cast<int32_t>(__ldg(&gm->gu_e[ge]));
        return w_base + (int64_t(e) * n_group + g) * T;
    };
    // QFFL6 6C: detect split multi-hit experts (popc > group_gu_kcap -> consecutive duplicate gu_e entries in bucket 0)
    // so multi-CTA Q8_0 expert tiles read through L2 (__ldg) while 1-touch expert tiles stream via __ldcs.
    const auto is_multi_hit = [&](int32_t t) -> bool {
        if constexpr (F != fmt::q8_0) {
            return false;
        } else {
            if (t < 0) {
                return false;
            }
            const int32_t ge = t / n_group;
            const uint16_t e = __ldg(&gm->gu_e[ge]);
            return (ge > 0 && __ldg(&gm->gu_e[ge - 1]) == e) || (ge + 1 < n_gu_e && __ldg(&gm->gu_e[ge + 1]) == e);
        }
    };
    const auto load_q = [&](const uint8_t * tl, int32_t q, uint32_t z, bool cached) -> uint4 {
        if constexpr (F == fmt::q8_0) {
            return cached ? CD::load_ldg(tl, q, z, tid, j, sb, rs) : CD::load(tl, q, z, tid, j, sb, rs);
        } else {
            return CD::load(tl, q, z, tid, j, sb, rs);
        }
    };

    // 3. Prime weight ring BEFORE polling X-HMIX and storing staged activations.
    ring<DEPTH>     rg;
    const uint8_t * tile = w_base;
    bool            tile_cached = false;
    if (t_first >= 0) {
        tile        = tile_of(t_first);
        tile_cached = is_multi_hit(t_first);
#pragma unroll
        for (int32_t q = 0; q < DEPTH; ++q) {
            rg.s[q] = load_q(tile, q, 0u, tile_cached);
        }
    }

    // 4. Poll X-HMIX peer runs (after weight ring is primed).
    if constexpr (STAGE_X) {
#pragma unroll
        for (int32_t k = 0; k < n_run_it; ++k) {
            const int32_t run = tid + k * gu_threads;
            if (run < n_runs) {
                const int32_t        row = run / n_sub;
                const int32_t        jj  = run - row * n_sub;
                const int32_t        ln  = row / LR;
                const int32_t        b   = row - ln * LR;
                const gate_up_args & al  = p.s[ln];
                if (al.hmix != nullptr && jj / (n_sub / 2) == al.hmix_peer_half) {
                    fn::xchg::hmix_run(al.hmix, al.hmix_peer_half, b, jj, xc0[k], xc1[k], xsc[k], al.err);
                }
            }
        }

        // 5. Store staged activations (swizzled codes + {d, s, slo, shi} meta) into shared memory.
#pragma unroll
        for (int32_t k = 0; k < n_run_it; ++k) {
            const int32_t run = tid + k * gu_threads;
            if (run < n_runs) {
                const int32_t row = run / n_sub;
                const int32_t jj  = run - row * n_sub;
                int32_t slo = 0, shi = 0;
#pragma unroll
                for (int32_t t = 0; t < 4; ++t) {
                    slo = fn::dense::dp4a(word_of(xc0[k], t), 0x01010101u, slo);
                    shi = fn::dense::dp4a(word_of(xc1[k], t), 0x01010101u, shi);
                }
                uint4 * const xb = reinterpret_cast<uint4 *>(xs + row * x_codes);
                xb[fn::dense::swz(2 * jj)]     = xc0[k];
                xb[fn::dense::swz(2 * jj + 1)] = xc1[k];
                xm[run] = make_float4(xsc[k].x, xsc[k].y, __int_as_float(slo), __int_as_float(shi));
            }
        }
    } else {
        // QFFL11 (M > 20): acquire all peer X-HMIX runs once (volatile loads bypass L1), then barrier so subsequent
        // __ldg reads fetch fresh peer lines from L2 into L1 with zero smem cost.
        for (int32_t run = tid; run < n_runs; run += gu_threads) {
            const int32_t        row = run / n_sub;
            const int32_t        jj  = run - row * n_sub;
            const int32_t        ln  = row / LR;
            const int32_t        b   = row - ln * LR;
            const gate_up_args & al  = p.s[ln];
            if (al.hmix != nullptr && jj / (n_sub / 2) == al.hmix_peer_half) {
                uint4  t0, t1;
                float2 ts;
                fn::xchg::hmix_run(al.hmix, al.hmix_peer_half, b, jj, t0, t1, ts, al.err);
            }
        }
    }
    __syncthreads();

    // 6. Stream routed units with continuous cross-unit ring prefetch.
    if (n_mine > 0) {
        const auto run_unit = [&](auto phase, int32_t i) {
            constexpr int32_t P         = decltype(phase)::value;
            const int32_t     t_cur     = unit_at(i);
            const int32_t     ge        = t_cur / n_group;
            const int32_t     g         = t_cur - ge * n_group;
            const MaskT       mask      = load_group_mask<U>(&gm->gu_mask[ge]);
            const int32_t     tn        = unit_at(i + 1);
            const uint8_t *   tile_next = tn >= 0 ? tile_of(tn) : tile;
            const bool        next_cached = tn >= 0 ? is_multi_hit(tn) : tile_cached;

            const int32_t b0 = group_mask_ffs(mask) - 1;
            uint32_t      act1[8];
            float2        xm1_sc;
            if constexpr (STAGE_X) {
                const uint4 * xb = reinterpret_cast<const uint4 *>(xs + b0 * x_codes);
                const uint4   c0 = xb[fn::dense::swz(2 * j)], c1 = xb[fn::dense::swz(2 * j + 1)];
                act1[0] = c0.x; act1[1] = c0.y; act1[2] = c0.z; act1[3] = c0.w;
                act1[4] = c1.x; act1[5] = c1.y; act1[6] = c1.z; act1[7] = c1.w;
                const float4 xm1 = xm[b0 * n_sub + j];
                xm1_sc           = make_float2(xm1.x, xm1.y);
            } else {
                const int32_t        ln0  = b0 / LR;
                const int32_t        rb0  = b0 - ln0 * LR;
                const int32_t        lrun = rb0 * n_sub + j;
                const gate_up_args & al0  = p.s[ln0];
                const uint4 *        src  = reinterpret_cast<const uint4 *>(al0.x.codes) + 2 * lrun;
                const uint4          c0   = __ldg(src);
                const uint4          c1   = __ldg(src + 1);
                act1[0] = c0.x; act1[1] = c0.y; act1[2] = c0.z; act1[3] = c0.w;
                act1[4] = c1.x; act1[5] = c1.y; act1[6] = c1.z; act1[7] = c1.w;
                xm1_sc = __ldg(reinterpret_cast<const float2 *>(al0.x.scales) + lrun);
            }
            const MaskT rest = mask & (mask - MaskT(1));

            float dh8[8];
            [[maybe_unused]] float   mn8[8];
            [[maybe_unused]] bytes8  ax8 = {0, 0}, sc8 = {0, 0};
            [[maybe_unused]] uint4   held = {0u, 0u, 0u, 0u};
            [[maybe_unused]] row_dec rd;
            [[maybe_unused]] uint4   q8_v0  = {0u, 0u, 0u, 0u};
            [[maybe_unused]] int32_t q8_is0 = 0;
#pragma unroll
            for (int32_t q = 0; q < CC; ++q) {
                const int32_t  sl = (P + q) % DEPTH;
                const uint4    v  = rg.s[sl];
                const int32_t  qn = q + DEPTH;
                const uint32_t z  = order_after(v.x, mz);
                rg.s[sl] = qn < CC ? load_q(tile, qn, z, tile_cached)
                                   : load_q(tile_next, qn - CC, z, next_cached);
                if (q == 0) {
#pragma unroll
                    for (int32_t mr = 0; mr < 8; ++mr) {
                        dh8[mr] = (mr & 1) ? half_hi(word_of(v, mr >> 1)) : half_lo(word_of(v, mr >> 1));
                    }
                    continue;
                }
                if constexpr (F == fmt::q8_0) {
                    const int32_t c    = q - 1;
                    const int32_t mrow = c >> 1, hh = c & 1;
                    if (hh == 0) {
                        q8_v0 = v;
                        int32_t acc0 = 0;
#pragma unroll
                        for (int32_t k = 0; k < 4; ++k) {
                            acc0 = __dp4a(static_cast<int32_t>(word_of(v, k)), static_cast<int32_t>(act1[k]), acc0);
                        }
                        q8_is0 = acc0;
                    } else {
                        const int32_t r    = rs + 8 * mrow;
                        int32_t       acc0 = q8_is0;
#pragma unroll
                        for (int32_t k = 0; k < 4; ++k) {
                            acc0 = __dp4a(static_cast<int32_t>(word_of(v, k)), static_cast<int32_t>(act1[4 + k]), acc0);
                        }
                        kq_store((dh8[mrow] * xm1_sc.x) * static_cast<float>(acc0), red + r * red_stride + w, lane);
                        if (rest != MaskT(0)) {
                            MaskT   r_mask = rest;
                            int32_t slot   = 1;
#pragma unroll 1
                            for (; r_mask != MaskT(0); r_mask &= r_mask - MaskT(1), ++slot) {
                                const int32_t b = group_mask_ffs(r_mask) - 1;
                                uint4         c0, c1;
                                float         xd_b;
                                if constexpr (STAGE_X) {
                                    const uint4 * xb = reinterpret_cast<const uint4 *>(xs + b * x_codes);
                                    c0               = xb[fn::dense::swz(2 * j)];
                                    c1               = xb[fn::dense::swz(2 * j + 1)];
                                    xd_b             = xm[b * n_sub + j].x;
                                } else {
                                    const int32_t        ln   = b / LR;
                                    const int32_t        rb   = b - ln * LR;
                                    const int32_t        lrun = rb * n_sub + j;
                                    const gate_up_args & al   = p.s[ln];
                                    const uint4 *        src  = reinterpret_cast<const uint4 *>(al.x.codes) + 2 * lrun;
                                    c0                        = __ldg(src);
                                    c1                        = __ldg(src + 1);
                                    xd_b                      = __ldg(al.x.scales + 2 * lrun);
                                }
                                int32_t acc = 0;
                                acc = __dp4a(static_cast<int32_t>(q8_v0.x), static_cast<int32_t>(c0.x), acc);
                                acc = __dp4a(static_cast<int32_t>(q8_v0.y), static_cast<int32_t>(c0.y), acc);
                                acc = __dp4a(static_cast<int32_t>(q8_v0.z), static_cast<int32_t>(c0.z), acc);
                                acc = __dp4a(static_cast<int32_t>(q8_v0.w), static_cast<int32_t>(c0.w), acc);
                                acc = __dp4a(static_cast<int32_t>(v.x), static_cast<int32_t>(c1.x), acc);
                                acc = __dp4a(static_cast<int32_t>(v.y), static_cast<int32_t>(c1.y), acc);
                                acc = __dp4a(static_cast<int32_t>(v.z), static_cast<int32_t>(c1.z), acc);
                                acc = __dp4a(static_cast<int32_t>(v.w), static_cast<int32_t>(c1.w), acc);
                                kq_store((dh8[mrow] * xd_b) * static_cast<float>(acc),
                                         red + (slot * 64 + r) * red_stride + w, lane);
                            }
                        }
                    }
                } else {
                    CD::take(q, v, dh8, mn8, ax8, sc8, held, rd, nullptr, j, rs, [&](const kq_row & kr, int32_t r) {
                        kq_store(CD::part(kr, act1, xm1_sc.x, xm1_sc.y), red + r * red_stride + w, lane);
                        if (rest != MaskT(0)) {
                            if constexpr (STAGE_X) {
                                kq_out_group<CD>(kr, xs, xm, j, rest, red, r, w, lane);
                            } else {
                                kq_out_group_ldg<CD, LR>(kr, p, j, rest, red, r, w, lane);
                            }
                        }
                    });
                }
            }
            tile        = tile_next;
            tile_cached = next_cached;
            __syncthreads();
            const int32_t nr = group_mask_popc(mask);
            if (w < nr) {
                const uint16_t dst = __ldg(&gm->gu_dst[ge][w]);
                const int32_t  dln = dst >> 6;
                const int32_t  dsl = dst & 63;
                glu_out<gu_warps, red_stride>(p.s[dln], red + w * 64 * red_stride, dsl, g, lane);
            }
            if (i + 1 < n_mine) {
                __syncthreads();
            }
        };

        static_assert((2 * CC) % DEPTH == 0, "ring phase repeats every 2 units");
#pragma unroll 1
        for (int32_t i = 0; i < n_mine; i += 2) {
            run_unit(std::integral_constant<int32_t, 0>{}, i);
            if (i + 1 < n_mine) {
                run_unit(std::integral_constant<int32_t, CC % DEPTH>{}, i + 1);
            }
        }
    }

    // 7. Shared expert unit (blocks 0 .. 8 * U - 1): each block runs ONE lane's ONE channel group in parallel across
    // 8 * U SMs, broadcasting the 1.11 MB Q8_0 shared weights via L2 cache with zero serial multi-lane passes.
    if (blk < n_sh) {
        if (n_mine > 0) {
            __syncthreads();
        }
        const int32_t sh_ln = blk / unit_groups;
        const int32_t sh_g  = blk - sh_ln * unit_groups;
        uint8_t *     sh_xs = nullptr;
        float4 *      sh_xm = nullptr;
        if constexpr (STAGE_X) {
            sh_xs = xs + sh_ln * LR * x_codes;
            sh_xm = xm + sh_ln * LR * n_sub;
        } else {
            // Stage only this block's ONE lane (LR <= 5 rows = <= 15 KiB) past the 4-row shared red area (17 KiB).
            sh_xs                    = smem + 4 * 64 * sh_stride * 4;
            sh_xm                    = reinterpret_cast<float4 *>(sh_xs + LR * x_codes);
            const gate_up_args & sal = p.s[sh_ln];
            for (int32_t lrun = tid; lrun < LR * n_sub; lrun += gu_threads) {
                const int32_t b   = lrun / n_sub;
                const int32_t jj  = lrun - b * n_sub;
                const uint4 * src = reinterpret_cast<const uint4 *>(sal.x.codes) + 2 * lrun;
                const uint4   c0  = __ldg(src);
                const uint4   c1  = __ldg(src + 1);
                const float2  sc  = __ldg(reinterpret_cast<const float2 *>(sal.x.scales) + lrun);
                int32_t       slo = 0, shi = 0;
#pragma unroll
                for (int32_t t = 0; t < 4; ++t) {
                    slo = fn::dense::dp4a(word_of(c0, t), 0x01010101u, slo);
                    shi = fn::dense::dp4a(word_of(c1, t), 0x01010101u, shi);
                }
                uint4 * const xb               = reinterpret_cast<uint4 *>(sh_xs + b * x_codes);
                xb[fn::dense::swz(2 * jj)]     = c0;
                xb[fn::dense::swz(2 * jj + 1)] = c1;
                sh_xm[lrun] = make_float4(sc.x, sc.y, __int_as_float(slo), __int_as_float(shi));
            }
            __syncthreads();
        }
        const int32_t tx = opaque(static_cast<int32_t>(threadIdx.x));
        const int32_t sw = tx >> 5, sl = tx & 31;
        if constexpr (LR <= 4) {
            const fn::dense::act x_ln = { sh_xs, sh_xm, D };
            shared_unit_q8_cached<LR>(p.s[0], sh_g, sw, sl, x_ln, red);
            __syncthreads();
            if (sw < LR) {
                const int32_t sh_slot = __ldg(&gm->lane_n_slots[sh_ln]) + sw;
                glu_out<sh_parts, sh_stride>(p.s[sh_ln], red + sw * 64 * sh_stride, sh_slot, sh_g, sl);
            }
        } else {
            // LR == 5: 4 rows + 1 row (red holds 4 shared rows <= 17.4 KB)
            const fn::dense::act x0 = { sh_xs, sh_xm, D };
            shared_unit_q8_cached<4>(p.s[0], sh_g, sw, sl, x0, red);
            __syncthreads();
            if (sw < 4) {
                const int32_t sh_slot = __ldg(&gm->lane_n_slots[sh_ln]) + sw;
                glu_out<sh_parts, sh_stride>(p.s[sh_ln], red + sw * 64 * sh_stride, sh_slot, sh_g, sl);
            }
            __syncthreads();
            const fn::dense::act x4 = { sh_xs + 4 * x_codes, sh_xm + 4 * n_sub, D };
            shared_unit_q8_cached<1>(p.s[0], sh_g, sw, sl, x4, red);
            __syncthreads();
            if (sw == 0) {
                const int32_t sh_slot = __ldg(&gm->lane_n_slots[sh_ln]) + 4;
                glu_out<sh_parts, sh_stride>(p.s[sh_ln], red, sh_slot, sh_g, sl);
            }
        }
    }
}

template <fmt F, int U, int LR>
bool launch_gate_up_group(const gate_up_lanes_args & a, cudaStream_t st) {
    constexpr int32_t N    = (U <= 4 ? 4 : max_lanes);
    constexpr int32_t smem = gu_group_smem_bytes<U, LR>();
    static_assert(smem <= 96 * 1024, "grouped gate_up smem");
    gate_up_lanes_kargs_n<N> kp{};
    for (int32_t i = 0; i < U; ++i) {
        kp.s[i] = a.s[i];
    }
    kp.group_meta       = a.group_meta;
    kp.group_meta_ready = a.group_meta_ready;
    static std::atomic<uint32_t> attr_done{0u};
    const void * const k = reinterpret_cast<const void *>(gate_up_group_kernel<F, U, LR, gu_depth>);
    if (!detail::smem_attr_once(attr_done, k, smem)) {
        return false;
    }
    if (!kp.group_meta_ready) {
        group_meta_kernel<U, LR><<<1, 256, 0, st>>>(kp);
        if (cudaPeekAtLastError() != cudaSuccess) {
            return false;
        }
    }
    gate_up_group_kernel<F, U, LR, gu_depth><<<n_sm, gu_threads, smem, st>>>(kp);
    return cudaPeekAtLastError() == cudaSuccess;
}

template <fmt F, int LR>
bool gate_up_group_u(int32_t lanes, const gate_up_lanes_args & a, cudaStream_t st) {
    switch (lanes) {
        case 2:
            return launch_gate_up_group<F, 2, LR>(a, st);
        case 3:
            return launch_gate_up_group<F, 3, LR>(a, st);
        case 4:
            return launch_gate_up_group<F, 4, LR>(a, st);
        case 5:
            return launch_gate_up_group<F, 5, LR>(a, st);
        case 6:
            return launch_gate_up_group<F, 6, LR>(a, st);
        case 7:
            return launch_gate_up_group<F, 7, LR>(a, st);
        case 8:
            return launch_gate_up_group<F, 8, LR>(a, st);
        default:
            return false;
    }
}

template <fmt F>
bool gate_up_group(dfmt fg, dfmt fu, int32_t lanes, int32_t rows, const gate_up_lanes_args & a, cudaStream_t st) {
    if (fg != dfmt::q8_0 || fu != dfmt::q8_0 || a.group_meta == nullptr ||
        (reinterpret_cast<uintptr_t>(a.group_meta) & 15u) != 0) {
        return false;
    }
    // All lanes must share the same resident weight banks for cross-user grouping
    for (int32_t k = 1; k < lanes; ++k) {
        if (a.s[k].w != a.s[0].w || a.s[k].sh_gate != a.s[0].sh_gate || a.s[k].sh_up != a.s[0].sh_up) {
            return false;
        }
    }
    switch (rows) {
        case 2:
            return gate_up_group_u<F, 2>(lanes, a, st);
        case 3:
            return gate_up_group_u<F, 3>(lanes, a, st);
        case 4:
            return gate_up_group_u<F, 4>(lanes, a, st);
        case 5:
            return gate_up_group_u<F, 5>(lanes, a, st);
        default:
            return false;
    }
}

} // namespace
} // namespace fn::experts

