#include "fn/kernels/hc/hc.h"

#include "fn/kernels/act/act_device.cuh"
#include "fn/model/shapes.h"
#include "fn/xchg/xchg.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace fn::hc {
namespace {

constexpr int32_t n_stream   = 4;
constexpr int32_t hc_slot_u4 = fn::xchg::slot_words(fn::xchg::msg::hc) / 4;

static_assert(n_own == 1024 && n_down == 256 && n_inject == 4 && n_rows_down == 260,
              "hc_f16 requires Qwen4-35B-A3B HC shapes (n_own=1024, n_down=256, n_inject=4)");
static_assert(fn::n_hc == n_stream && 2 * n_own == fn::n_embd, "HC stream/embedding shapes");
static_assert(n_runs_card == 32, "32 runs per card (32 run-aligned up blocks)");

__device__ __forceinline__ void mma884(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9}, "
                 "{%10, %11}, {%0, %1, %2, %3, %4, %5, %6, %7};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ int32_t c_row(int32_t lane, int32_t i) {
    return (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
}

__device__ __forceinline__ int32_t c_col(int32_t lane, int32_t i) {
    return (i & 1) | (lane & 2) | (i & 4);
}

__device__ __forceinline__ int32_t swz_u2(int32_t b, int32_t idx) {
    return idx ^ ((b & 3) << 2);
}

__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
    const half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t *>(&h);
}

__device__ __forceinline__ int32_t range_exp(float mx) {
    const uint32_t u  = __float_as_uint(mx);
    const uint32_t eb = (u >> 23) & 0xffu;
    if (eb == 0u || eb == 0xffu) {
        return 0;
    }
    const int32_t e = 141 - static_cast<int32_t>(eb);
    return e < -112 ? -112 : (e > 112 ? 112 : e);
}

__device__ __forceinline__ float pow2_f(int32_t e) {
    return __uint_as_float(static_cast<uint32_t>(127 + e) << 23);
}

__device__ __forceinline__ float sigmoid(float z) {
    return 1.0f / (1.0f + expf(-z));
}

__device__ __forceinline__ float4 as_f4(uint4 v) {
    return make_float4(__uint_as_float(v.x), __uint_as_float(v.y), __uint_as_float(v.z), __uint_as_float(v.w));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int32_t d = 16; d > 0; d >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, d);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int32_t d = 16; d > 0; d >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, d));
    }
    return v;
}

struct down_lane {
    const float * hres;
    const float * hx;
    const float * hpost;
    float *       x;
    float *       mom;
    float *       hc_peer;
    float *       hc_reset;
    float *       hmix_reset;
};

template <int32_t U> struct down_f16_param {
    const uint16_t * w_down;
    const float *    gamma;
    down_lane        l[U];
};

template <int32_t U>
__device__ __forceinline__ down_lane select_down_lane(const down_f16_param<U> & p, int32_t u) {
    down_lane r = p.l[0];
#pragma unroll
    for (int32_t k = 1; k < U; ++k) {
        if (u == k) {
            r = p.l[k];
        }
    }
    return r;
}

struct up_lane {
    const float * mom_own;
    const float * hc_ring;
    const float * x;
    float *       inject;
    float *       hmix_own;
    float *       hmix_peer;
    uint32_t *    err;
};

template <int32_t U> struct up_f16_param {
    const uint16_t * w_up;
    const float *    gamma;
    int32_t          card;
    up_lane          l[U];
};

template <int32_t U>
__device__ __forceinline__ up_lane select_up_lane(const up_f16_param<U> & p, int32_t u) {
    up_lane r = p.l[0];
#pragma unroll
    for (int32_t k = 1; k < U; ++k) {
        if (u == k) {
            r = p.l[k];
        }
    }
    return r;
}

// ---- Kernel 1: hc_down_f16_kernel ----------------------------------------------------------------------------------
// Grid: (H ? 16 : 17, 4) = 64 or 68 CTAs (1 single wave on 72 SMs across all U = 1..8 lanes).
// Block: 512 threads = 16 warps.
//   - U = 1..4, R <= 16 (TWO_HALF = false): single-pass 1024-col staging, static smem = R * 2048 B <= 32.0 KiB exact.
//   - U = 5..8 or R > 16 (TWO_HALF = true): 2-half 512-col staging, static smem = R * 1024 B (+ 160 B rescale) =
//     32.1 KiB at R = 32 (8u spec-d=3), 40.2 KiB at R = 40 (8u spec-d=4), always <= 48 KiB static smem, 0 spills.
template <int32_t U, int32_t LR, bool H>
__global__ void __launch_bounds__(512, 1) hc_down_f16_kernel(const down_f16_param<U> p) {
    constexpr int32_t R             = U * LR;
    constexpr int32_t NT            = (R + 7) / 8;
    constexpr bool    TWO_HALF      = (R > 16);
    constexpr int32_t n_rows_stream = H ? n_down : n_rows_down;
    constexpr int32_t mom_w         = H ? n_mom_head : n_mom;
    constexpr int32_t n_blk_x       = H ? 16 : 17;
    constexpr int32_t stage_u2      = TWO_HALF ? (n_own / 8) : (n_own / 4);
    constexpr int32_t n_wpasses     = (R + 15) / 16;

    static_assert(n_stream * 16 * 512 >= U * fn::xchg::hmix_slot_u4 && n_stream * 16 * 512 >= U * hc_slot_u4,
                  "Phase 0 reset fits in 1 pass across grid");

    __shared__ alignas(16) union {
        uint2 x16[R][stage_u2];
        float kred[2][8][8][R];
    } sm;
    __shared__ float sm_rescale[TWO_HALF ? R : 1];

    const int32_t g    = static_cast<int32_t>(blockIdx.x);
    const int32_t s    = static_cast<int32_t>(blockIdx.y);
    const int32_t tid  = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;

    // Phase 0: Reset previous sublayer's X-HC and X-HMIX slots across all U lanes in one coalesced pass.
    const int32_t gtid = (s * n_blk_x + g) * 512 + tid;
#pragma unroll
    for (int32_t u = 0; u < U; ++u) {
        if (gtid >= u * hc_slot_u4 && gtid < (u + 1) * hc_slot_u4 && p.l[u].hc_reset != nullptr) {
            fn::xchg::reset4(reinterpret_cast<uint4 *>(p.l[u].hc_reset) + (gtid - u * hc_slot_u4));
        }
        if (gtid >= u * fn::xchg::hmix_slot_u4 && gtid < (u + 1) * fn::xchg::hmix_slot_u4 &&
            p.l[u].hmix_reset != nullptr) {
            fn::xchg::hmix_reset_slot(p.l[u].hmix_reset, gtid - u * fn::xchg::hmix_slot_u4);
        }
    }

    const int32_t m_tile      = warp >> 3;  // 0 or 1
    const int32_t k_slice     = warp & 7;   // 0..7
    const int32_t row_base    = g * 16 + m_tile * 8;
    const bool    active_tile = H || g < 16 || m_tile == 0;

    float inv_sc[n_wpasses];
#pragma unroll
    for (int32_t ps = 0; ps < n_wpasses; ++ps) {
        inv_sc[ps] = 1.0f;
    }

    float acc[NT][8];
#pragma unroll
    for (int32_t nt = 0; nt < NT; ++nt) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
            acc[nt][i] = 0.0f;
        }
    }

    const int32_t qp      = (lane >> 2) & 3;
    const int32_t ra      = (lane & 3) | ((lane >> 2) & 4);
    const int32_t src0    = (ra << 2) | (qp >> 1);
    const int32_t src1    = (ra << 2) | 2 | (qp >> 1);
    const bool    hi_half = (qp & 1) != 0;
    const int32_t w_row   = min(row_base + (lane >> 2), n_rows_stream - 1);

    if constexpr (!TWO_HALF) {
        // Phase 1: Parallel 1-warp-per-row staging over all 1024 cols (1 barrier total, inv_sc held in register).
        if (warp < R) {
            const int32_t   b  = warp;
            const int32_t   u  = b / LR;
            const int32_t   rb = b - u * LR;
            const down_lane dl = select_down_lane(p, u);
            const float     hp = __ldg(dl.hpost + rb * 4 + s);
            const float4 *  gp = reinterpret_cast<const float4 *>(p.gamma + s * n_own);
            const float4 *  rp = reinterpret_cast<const float4 *>(dl.hres + (rb * 4 + s) * n_own);
            const float4 *  xp = reinterpret_cast<const float4 *>(dl.hx + rb * n_own);
            float4 *        xd = reinterpret_cast<float4 *>(dl.x + (rb * 4 + s) * n_own);

            float4 y4[8];
            float  sq = 0.0f;
            float  am = 0.0f;
#pragma unroll
            for (int32_t k = 0; k < 8; ++k) {
                const int32_t f4 = k * 32 + lane;
                const float4  g4 = __ldg(gp + f4);
                const float4  hr = __ldg(rp + f4);
                const float4  hx = __ldg(xp + f4);
                const float4  x4 = make_float4(fmaf(hp, hx.x, hr.x), fmaf(hp, hx.y, hr.y), fmaf(hp, hx.z, hr.z),
                                               fmaf(hp, hx.w, hr.w));
                if (g == 0) {
                    xd[f4] = x4;
                }
                sq    = fmaf(x4.w, x4.w, fmaf(x4.z, x4.z, fmaf(x4.y, x4.y, fmaf(x4.x, x4.x, sq))));
                y4[k] = make_float4(g4.x * x4.x, g4.y * x4.y, g4.z * x4.z, g4.w * x4.w);
                am    = fmaxf(am, fmaxf(fmaxf(fabsf(y4[k].x), fabsf(y4[k].y)), fmaxf(fabsf(y4[k].z), fabsf(y4[k].w))));
            }
            sq = warp_sum(sq);
            if (g == 0 && lane == 0) {
                const uint32_t bits                                      = fn::xchg::canonical(sq);
                reinterpret_cast<uint32_t *>(dl.mom)[rb * mom_w + s]     = bits;
                reinterpret_cast<uint32_t *>(dl.hc_peer)[rb * mom_w + s] = bits;
            }
            const float   mx = warp_max(am);
            const int32_t e  = range_exp(mx);
            const float   sc = pow2_f(e);
            inv_sc[0]        = pow2_f(-e);
#pragma unroll
            for (int32_t k = 0; k < 8; ++k) {
                const int32_t f4 = k * 32 + lane;
                sm.x16[b][swz_u2(b, f4)] =
                    make_uint2(pack_h2(y4[k].x * sc, y4[k].y * sc), pack_h2(y4[k].z * sc, y4[k].w * sc));
            }
        }
        __syncthreads();

        // Phase 2: FP16 Tensor-Core GEMM over K = 1024 (8 K-slices x 4 double-buffered iters of 32).
        if (active_tile) {
            const int32_t k0 = k_slice * 128;
            const uint4 * wp = reinterpret_cast<const uint4 *>(
                p.w_down + (int64_t(s) * n_rows_stream + w_row) * n_own + k0 + ((lane & 3) << 3));

            uint4 wcur = __ldcs(wp);
#pragma unroll
            for (int32_t it = 0; it < 4; ++it) {
                uint4 wnxt;
                if (it < 3) {
                    wnxt = __ldcs(wp + (it + 1) * 4);
                }
                const int32_t idx0 = (k0 + 32 * it) / 4 + qp;
                {
                    const uint32_t ax = __shfl_sync(0xffffffffu, wcur.x, src0);
                    const uint32_t ay = __shfl_sync(0xffffffffu, wcur.y, src0);
                    const uint32_t az = __shfl_sync(0xffffffffu, wcur.z, src0);
                    const uint32_t aw = __shfl_sync(0xffffffffu, wcur.w, src0);
                    const uint32_t a0 = hi_half ? az : ax;
                    const uint32_t a1 = hi_half ? aw : ay;
#pragma unroll
                    for (int32_t nt = 0; nt < NT; ++nt) {
                        const int32_t br = 8 * nt + ra;
                        const int32_t bi = br < R ? br : 0;
                        const uint2   bv = sm.x16[bi][swz_u2(bi, idx0)];
                        mma884(acc[nt], a0, a1, bv.x, bv.y);
                    }
                }
                {
                    const uint32_t ax   = __shfl_sync(0xffffffffu, wcur.x, src1);
                    const uint32_t ay   = __shfl_sync(0xffffffffu, wcur.y, src1);
                    const uint32_t az   = __shfl_sync(0xffffffffu, wcur.z, src1);
                    const uint32_t aw   = __shfl_sync(0xffffffffu, wcur.w, src1);
                    const uint32_t a0   = hi_half ? az : ax;
                    const uint32_t a1   = hi_half ? aw : ay;
                    const int32_t  idx1 = idx0 + 4;
#pragma unroll
                    for (int32_t nt = 0; nt < NT; ++nt) {
                        const int32_t br = 8 * nt + ra;
                        const int32_t bi = br < R ? br : 0;
                        const uint2   bv = sm.x16[bi][swz_u2(bi, idx1)];
                        mma884(acc[nt], a0, a1, bv.x, bv.y);
                    }
                }
                wcur = wnxt;
            }
        }
    } else {
        // QFFL11: 2-half 512-col staging for R > 16 (32.1 KiB at R = 32, 40.2 KiB at R = 40; exact per-row power-of-2
        // scale e1 = min(e0, range_exp(am1)) guarantees half-0 acc rescale <= 1.0f with zero FP32 overflow and zero
        // extra memory reads of hres/hx/gamma).
        float   sq_acc[n_wpasses];
        int32_t e0_reg[n_wpasses];
#pragma unroll
        for (int32_t ps = 0; ps < n_wpasses; ++ps) {
            sq_acc[ps] = 0.0f;
            e0_reg[ps] = 0;
        }

        const auto run_half_mma = [&](int32_t k_half_base) {
            if (!active_tile) {
                return;
            }
            const int32_t k0_local = k_slice * 64;
            const uint4 * wp       = reinterpret_cast<const uint4 *>(
                p.w_down + (int64_t(s) * n_rows_stream + w_row) * n_own + k_half_base + k0_local + ((lane & 3) << 3));
            uint4 wcur = __ldcs(wp);
#pragma unroll
            for (int32_t it = 0; it < 2; ++it) {
                uint4 wnxt;
                if (it == 0) {
                    wnxt = __ldcs(wp + 4);
                }
                const int32_t idx0 = (k0_local + 32 * it) / 4 + qp;
                {
                    const uint32_t ax = __shfl_sync(0xffffffffu, wcur.x, src0);
                    const uint32_t ay = __shfl_sync(0xffffffffu, wcur.y, src0);
                    const uint32_t az = __shfl_sync(0xffffffffu, wcur.z, src0);
                    const uint32_t aw = __shfl_sync(0xffffffffu, wcur.w, src0);
                    const uint32_t a0 = hi_half ? az : ax;
                    const uint32_t a1 = hi_half ? aw : ay;
#pragma unroll
                    for (int32_t nt = 0; nt < NT; ++nt) {
                        const int32_t br = 8 * nt + ra;
                        const int32_t bi = br < R ? br : 0;
                        const uint2   bv = sm.x16[bi][swz_u2(bi, idx0)];
                        mma884(acc[nt], a0, a1, bv.x, bv.y);
                    }
                }
                {
                    const uint32_t ax   = __shfl_sync(0xffffffffu, wcur.x, src1);
                    const uint32_t ay   = __shfl_sync(0xffffffffu, wcur.y, src1);
                    const uint32_t az   = __shfl_sync(0xffffffffu, wcur.z, src1);
                    const uint32_t aw   = __shfl_sync(0xffffffffu, wcur.w, src1);
                    const uint32_t a0   = hi_half ? az : ax;
                    const uint32_t a1   = hi_half ? aw : ay;
                    const int32_t  idx1 = idx0 + 4;
#pragma unroll
                    for (int32_t nt = 0; nt < NT; ++nt) {
                        const int32_t br = 8 * nt + ra;
                        const int32_t bi = br < R ? br : 0;
                        const uint2   bv = sm.x16[bi][swz_u2(bi, idx1)];
                        mma884(acc[nt], a0, a1, bv.x, bv.y);
                    }
                }
                wcur = wnxt;
            }
        };

        // Half 0: cols 0..511 (f4 = 0..127)
#pragma unroll
        for (int32_t ps = 0; ps < n_wpasses; ++ps) {
            const int32_t b = ps * 16 + warp;
            if (b < R) {
                const int32_t   u  = b / LR;
                const int32_t   rb = b - u * LR;
                const down_lane dl = select_down_lane(p, u);
                const float     hp = __ldg(dl.hpost + rb * 4 + s);
                const float4 *  gp = reinterpret_cast<const float4 *>(p.gamma + s * n_own);
                const float4 *  rp = reinterpret_cast<const float4 *>(dl.hres + (rb * 4 + s) * n_own);
                const float4 *  xp = reinterpret_cast<const float4 *>(dl.hx + rb * n_own);
                float4 *        xd = reinterpret_cast<float4 *>(dl.x + (rb * 4 + s) * n_own);
                float4          y4[4];
                float           sq = 0.0f;
                float           am = 0.0f;
#pragma unroll
                for (int32_t k = 0; k < 4; ++k) {
                    const int32_t f4 = k * 32 + lane;
                    const float4  g4 = __ldg(gp + f4);
                    const float4  hr = __ldg(rp + f4);
                    const float4  hx = __ldg(xp + f4);
                    const float4  x4 = make_float4(fmaf(hp, hx.x, hr.x), fmaf(hp, hx.y, hr.y), fmaf(hp, hx.z, hr.z),
                                                   fmaf(hp, hx.w, hr.w));
                    if (g == 0) {
                        xd[f4] = x4;
                    }
                    sq    = fmaf(x4.w, x4.w, fmaf(x4.z, x4.z, fmaf(x4.y, x4.y, fmaf(x4.x, x4.x, sq))));
                    y4[k] = make_float4(g4.x * x4.x, g4.y * x4.y, g4.z * x4.z, g4.w * x4.w);
                    am = fmaxf(am, fmaxf(fmaxf(fabsf(y4[k].x), fabsf(y4[k].y)), fmaxf(fabsf(y4[k].z), fabsf(y4[k].w))));
                }
                sq_acc[ps]       = warp_sum(sq);
                const int32_t e0 = range_exp(warp_max(am));
                e0_reg[ps]       = e0;
                const float sc0  = pow2_f(e0);
#pragma unroll
                for (int32_t k = 0; k < 4; ++k) {
                    const int32_t f4 = k * 32 + lane;
                    sm.x16[b][swz_u2(b, f4)] =
                        make_uint2(pack_h2(y4[k].x * sc0, y4[k].y * sc0), pack_h2(y4[k].z * sc0, y4[k].w * sc0));
                }
            }
        }
        __syncthreads();
        run_half_mma(0);
        __syncthreads();

        // Half 1: cols 512..1023 (f4 = 128..255)
#pragma unroll
        for (int32_t ps = 0; ps < n_wpasses; ++ps) {
            const int32_t b = ps * 16 + warp;
            if (b < R) {
                const int32_t   u  = b / LR;
                const int32_t   rb = b - u * LR;
                const down_lane dl = select_down_lane(p, u);
                const float     hp = __ldg(dl.hpost + rb * 4 + s);
                const float4 *  gp = reinterpret_cast<const float4 *>(p.gamma + s * n_own);
                const float4 *  rp = reinterpret_cast<const float4 *>(dl.hres + (rb * 4 + s) * n_own);
                const float4 *  xp = reinterpret_cast<const float4 *>(dl.hx + rb * n_own);
                float4 *        xd = reinterpret_cast<float4 *>(dl.x + (rb * 4 + s) * n_own);
                float4          y4[4];
                float           sq = 0.0f;
                float           am = 0.0f;
#pragma unroll
                for (int32_t k = 0; k < 4; ++k) {
                    const int32_t f4 = 128 + k * 32 + lane;
                    const float4  g4 = __ldg(gp + f4);
                    const float4  hr = __ldg(rp + f4);
                    const float4  hx = __ldg(xp + f4);
                    const float4  x4 = make_float4(fmaf(hp, hx.x, hr.x), fmaf(hp, hx.y, hr.y), fmaf(hp, hx.z, hr.z),
                                                   fmaf(hp, hx.w, hr.w));
                    if (g == 0) {
                        xd[f4] = x4;
                    }
                    sq    = fmaf(x4.w, x4.w, fmaf(x4.z, x4.z, fmaf(x4.y, x4.y, fmaf(x4.x, x4.x, sq))));
                    y4[k] = make_float4(g4.x * x4.x, g4.y * x4.y, g4.z * x4.z, g4.w * x4.w);
                    am = fmaxf(am, fmaxf(fmaxf(fabsf(y4[k].x), fabsf(y4[k].y)), fmaxf(fabsf(y4[k].z), fabsf(y4[k].w))));
                }
                const float sq_tot = sq_acc[ps] + warp_sum(sq);
                if (g == 0 && lane == 0) {
                    const uint32_t bits                                      = fn::xchg::canonical(sq_tot);
                    reinterpret_cast<uint32_t *>(dl.mom)[rb * mom_w + s]     = bits;
                    reinterpret_cast<uint32_t *>(dl.hc_peer)[rb * mom_w + s] = bits;
                }
                const int32_t e0     = e0_reg[ps];
                const int32_t e1_raw = range_exp(warp_max(am));
                const int32_t e1     = e1_raw < e0 ? e1_raw : e0;
                const int32_t de     = e1 - e0;
                const float   sc1    = pow2_f(e1);
                inv_sc[ps]           = pow2_f(-e1);
                if (lane == 0) {
                    sm_rescale[b] = de <= -126 ? 0.0f : pow2_f(de);
                }
#pragma unroll
                for (int32_t k = 0; k < 4; ++k) {
                    const int32_t f4l = k * 32 + lane;
                    sm.x16[b][swz_u2(b, f4l)] =
                        make_uint2(pack_h2(y4[k].x * sc1, y4[k].y * sc1), pack_h2(y4[k].z * sc1, y4[k].w * sc1));
                }
            }
        }
        __syncthreads();
        if (active_tile) {
#pragma unroll
            for (int32_t nt = 0; nt < NT; ++nt) {
#pragma unroll
                for (int32_t i = 0; i < 8; ++i) {
                    const int32_t b = 8 * nt + c_col(lane, i);
                    if (b < R) {
                        acc[nt][i] *= sm_rescale[b];
                    }
                }
            }
        }
        run_half_mma(512);
    }

    if (active_tile) {
#pragma unroll
        for (int32_t nt = 0; nt < NT; ++nt) {
#pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
                acc[nt][i] += __shfl_xor_sync(0xffffffffu, acc[nt][i], 4);
                acc[nt][i] += __shfl_xor_sync(0xffffffffu, acc[nt][i], 8);
            }
        }
    }

    // Phase 3: Cross-warp K-slice reduction + coalesced X-HC send.
    __syncthreads();
    if (active_tile && (lane & 12) == 0) {
#pragma unroll
        for (int32_t nt = 0; nt < NT; ++nt) {
#pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
                const int32_t b = 8 * nt + c_col(lane, i);
                if (b < R) {
                    sm.kred[m_tile][k_slice][c_row(lane, i)][b] = acc[nt][i];
                }
            }
        }
    }
    __syncthreads();

    const int32_t n_j = (!H && g == 16) ? n_inject : 16;
    const int32_t j0  = g * 16;
    const int32_t mt  = (lane < n_j ? lane : 0) >> 3;
    const int32_t rm  = (lane < n_j ? lane : 0) & 7;

#pragma unroll
    for (int32_t pass = 0; pass < n_wpasses; ++pass) {
        const int32_t b = pass * 16 + warp;
        if (b < R) {
            float v = 0.0f;
            if (lane < n_j) {
                const float s0 = (sm.kred[mt][0][rm][b] + sm.kred[mt][1][rm][b]) +
                                 (sm.kred[mt][2][rm][b] + sm.kred[mt][3][rm][b]);
                const float s1 = (sm.kred[mt][4][rm][b] + sm.kred[mt][5][rm][b]) +
                                 (sm.kred[mt][6][rm][b] + sm.kred[mt][7][rm][b]);
                v = (s0 + s1) * inv_sc[pass];
            }
            const int32_t   u    = b / LR;
            const int32_t   rb   = b - u * LR;
            const down_lane dl   = select_down_lane(p, u);
            uint32_t *      own  = reinterpret_cast<uint32_t *>(dl.mom) + rb * mom_w;
            uint32_t *      peer = reinterpret_cast<uint32_t *>(dl.hc_peer) + rb * mom_w;
            fn::xchg::put_hc_rows(own, peer, s, j0, n_j, fn::xchg::canonical(v));
        }
    }
}

// ---- Kernel 2: Fused single-launch run-aligned hc_up_f16_kernel ----------------------------------------------------
// Grid: dim3(32, G) where G = 1 for U = 1 (32 CTAs), G = 2 for U = 2..4 (64 CTAs = 89% of 72 SMs!).
// Each CTA owns ONE full 32-feature run (blk = blockIdx.x) for at most U_MAX <= 2 lanes (R_MAX <= 8 at LR = 4 ->
// NT = 1 ALWAYS, 512 threads = 8 groups of 64 threads poll ALL <= 8 rows in ONE parallel pass while Wup's first
// weight loads are already in flight!). ZERO extra mid kernel, ZERO __threadfence(), ZERO atomicAdd, ZERO global reread!
template <int32_t U, int32_t LR, bool H, int32_t G>
__global__ void __launch_bounds__(512, 1) hc_up_f16_kernel(const up_f16_param<U> p) {
    constexpr int32_t U_MAX = (U + G - 1) / G;
    constexpr int32_t R_MAX = U_MAX * LR;
    constexpr int32_t NT    = (R_MAX + 7) / 8;
    constexpr int32_t mom_w = H ? n_mom_head : n_mom;
    using hl                = fn::xchg::hmix_layout;

    __shared__ alignas(16) union {
        uint2 low16[R_MAX][n_down / 4];
        float gate[R_MAX][4][32];
    } sm;
    __shared__ alignas(16) float sm_mix[R_MAX][32];
    __shared__ alignas(16) float sm_rinv[R_MAX][4];
    __shared__ float             sm_l_inv_sc[R_MAX];
    __shared__ float             sm_lmax[8][2];

    const int32_t blk  = static_cast<int32_t>(blockIdx.x);  // 0..31 (32-feature run)
    const int32_t by   = static_cast<int32_t>(blockIdx.y);  // 0..G-1
    const int32_t c0   = blk * 32;
    const int32_t tid  = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;

    const int32_t u_lo  = by * U_MAX;
    const int32_t u_cnt = (G == 1) ? U : (by == 0 ? U_MAX : (U - U_MAX));
    const int32_t R_cta = u_cnt * LR;

    // Issue the first TWO Wup weight tiles (k = 0..63) BEFORE polling X-HC so HBM2/L2 latency overlaps with peer wait!
    const int32_t w_row = blk * 128 + warp * 8 + (lane >> 2);
    const uint4 * wp    = reinterpret_cast<const uint4 *>(p.w_up + int64_t(w_row) * n_down + ((lane & 3) << 3));
    uint4         w0    = (G > 1) ? __ldg(wp) : __ldcs(wp);
    uint4         w1    = (G > 1) ? __ldg(wp + 4) : __ldcs(wp + 4);

    // Phase 1: 8 groups of 64 threads poll ALL R_cta <= 8 rows in ONE single parallel pass (1 barrier!).
    const int32_t grp = tid >> 6;        // 0..7
    const int32_t gt  = tid & 63;        // 0..63
    const int32_t gw  = (tid >> 5) & 1;  // 0 or 1

    constexpr int32_t n_groups = (R_MAX + 7) / 8;
#pragma unroll
    for (int32_t gp = 0; gp < n_groups; ++gp) {
        const int32_t b  = 8 * gp + grp;
        float4        lv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (b < R_cta) {
            const int32_t u   = u_lo + (b / LR);
            const int32_t rb  = b - (b / LR) * LR;
            const up_lane ul  = select_up_lane(p, u);
            const uint4 * mo4 = reinterpret_cast<const uint4 *>(ul.mom_own + rb * mom_w);
            const uint4 * hr4 = reinterpret_cast<const uint4 *>(ul.hc_ring + rb * mom_w);

            const uint4 * const pt[5] = { hr4, hr4 + 1 + gt, hr4 + 1 + 64 + gt, hr4 + 1 + 128 + gt,
                                          hr4 + 1 + 192 + gt };
            uint4               pv[5];
            fn::xchg::poll<5>(pt, pv, ul.err, fn::xchg::err_poll_hc);

            const float4 vo    = __ldg(reinterpret_cast<const float4 *>(ul.mom_own + rb * mom_w));
            const float4 vp    = as_f4(pv[0]);
            const float  vs[4] = { p.card == 0 ? vo.x + vp.x : vp.x + vo.x, p.card == 0 ? vo.y + vp.y : vp.y + vo.y,
                                   p.card == 0 ? vo.z + vp.z : vp.z + vo.z, p.card == 0 ? vo.w + vp.w : vp.w + vo.w };
            float        ri[4];
#pragma unroll
            for (int32_t s = 0; s < 4; ++s) {
                ri[s] = 1.0f / sqrtf(vs[s] / float(fn::n_embd) + fn::rms_eps);
            }
            if (gt == 0) {
                *reinterpret_cast<float4 *>(sm_rinv[b]) = make_float4(ri[0], ri[1], ri[2], ri[3]);
            }

            float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int32_t s = 0; s < 4; ++s) {
                const float4 uo = __ldg(reinterpret_cast<const float4 *>(mo4 + 1 + s * 64 + gt));
                const float4 up = as_f4(pv[1 + s]);
                const float4 ut = p.card == 0 ? make_float4(uo.x + up.x, uo.y + up.y, uo.z + up.z, uo.w + up.w) :
                                                make_float4(up.x + uo.x, up.y + uo.y, up.z + uo.z, up.w + uo.w);
                if (s == 0) {
                    z = make_float4(ut.x * ri[0], ut.y * ri[0], ut.z * ri[0], ut.w * ri[0]);
                } else {
                    z = make_float4(fmaf(ut.x, ri[s], z.x), fmaf(ut.y, ri[s], z.y), fmaf(ut.z, ri[s], z.z),
                                    fmaf(ut.w, ri[s], z.w));
                }
            }
            z              = make_float4(0.25f * z.x, 0.25f * z.y, 0.25f * z.z, 0.25f * z.w);
            lv             = make_float4(z.x * sigmoid(z.x), z.y * sigmoid(z.y), z.z * sigmoid(z.z), z.w * sigmoid(z.w));
            const float am = warp_max(fmaxf(fmaxf(fabsf(lv.x), fabsf(lv.y)), fmaxf(fabsf(lv.z), fabsf(lv.w))));
            if (lane == 0) {
                sm_lmax[grp][gw] = am;
            }
        }
        __syncthreads();
        if (b < R_cta) {
            const float   mx = fmaxf(sm_lmax[grp][0], sm_lmax[grp][1]);
            const int32_t e  = range_exp(mx);
            const float   sc = pow2_f(e);
            if (gt == 0) {
                sm_l_inv_sc[b] = pow2_f(-e);
            }
            sm.low16[b][swz_u2(b, gt)] = make_uint2(pack_h2(lv.x * sc, lv.y * sc), pack_h2(lv.z * sc, lv.w * sc));
        }
        __syncthreads();
    }

    // Normal mode only: last run block (blk == 31) computes inject[4] for this CTA's lanes.
    if constexpr (!H) {
        if (blk == 31 && tid < R_cta) {
            const int32_t b   = tid;
            const int32_t u   = u_lo + (b / LR);
            const int32_t rb  = b - (b / LR) * LR;
            const up_lane ul  = select_up_lane(p, u);
            const uint4 * qmo = reinterpret_cast<const uint4 *>(ul.mom_own + rb * mom_w + 4 + 4 * n_down);
            const uint4 * qhr = reinterpret_cast<const uint4 *>(ul.hc_ring + rb * mom_w + 4 + 4 * n_down);
            const uint4 * const qpt[4] = { qhr, qhr + 1, qhr + 2, qhr + 3 };
            uint4               qpv[4];
            fn::xchg::poll<4>(qpt, qpv, ul.err, fn::xchg::err_poll_hc);
            float4 qz = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int32_t s = 0; s < 4; ++s) {
                const float  ri = sm_rinv[b][s];
                const float4 qo = __ldg(reinterpret_cast<const float4 *>(qmo + s));
                const float4 qp = as_f4(qpv[s]);
                const float4 qt = p.card == 0 ? make_float4(qo.x + qp.x, qo.y + qp.y, qo.z + qp.z, qo.w + qp.w) :
                                                make_float4(qp.x + qo.x, qp.y + qo.y, qp.z + qo.z, qp.w + qo.w);
                if (s == 0) {
                    qz = make_float4(qt.x * ri, qt.y * ri, qt.z * ri, qt.w * ri);
                } else {
                    qz = make_float4(fmaf(qt.x, ri, qz.x), fmaf(qt.y, ri, qz.y), fmaf(qt.z, ri, qz.z),
                                     fmaf(qt.w, ri, qz.w));
                }
            }
            reinterpret_cast<float4 *>(ul.inject)[rb] =
                make_float4(2.0f * sigmoid(0.25f * qz.x), 2.0f * sigmoid(0.25f * qz.y), 2.0f * sigmoid(0.25f * qz.z),
                            2.0f * sigmoid(0.25f * qz.w));
        }
    }

    // Phase 2: FP16 Tensor-Core GEMM over K = 256 (8 pipelined iterations of 32; w0 & w1 already in flight!).
    const int32_t qp      = (lane >> 2) & 3;
    const int32_t ra      = (lane & 3) | ((lane >> 2) & 4);
    const int32_t src0    = (ra << 2) | (qp >> 1);
    const int32_t src1    = (ra << 2) | 2 | (qp >> 1);
    const bool    hi_half = (qp & 1) != 0;

    float acc[NT][8];
#pragma unroll
    for (int32_t nt = 0; nt < NT; ++nt) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
            acc[nt][i] = 0.0f;
        }
    }

#pragma unroll
    for (int32_t it = 0; it < 8; ++it) {
        const uint4   wcur = w0;
        uint4         w2   = {};
        if (it < 6) {
            w2 = (G > 1) ? __ldg(wp + (it + 2) * 4) : __ldcs(wp + (it + 2) * 4);
        }
        const int32_t idx0 = 8 * it + qp;
        {
            const uint32_t ax = __shfl_sync(0xffffffffu, wcur.x, src0);
            const uint32_t ay = __shfl_sync(0xffffffffu, wcur.y, src0);
            const uint32_t az = __shfl_sync(0xffffffffu, wcur.z, src0);
            const uint32_t aw = __shfl_sync(0xffffffffu, wcur.w, src0);
            const uint32_t a0 = hi_half ? az : ax;
            const uint32_t a1 = hi_half ? aw : ay;
#pragma unroll
            for (int32_t nt = 0; nt < NT; ++nt) {
                const int32_t br = 8 * nt + ra;
                const int32_t bi = br < R_cta ? br : 0;
                const uint2   bv = sm.low16[bi][swz_u2(bi, idx0)];
                mma884(acc[nt], a0, a1, bv.x, bv.y);
            }
        }
        {
            const uint32_t ax   = __shfl_sync(0xffffffffu, wcur.x, src1);
            const uint32_t ay   = __shfl_sync(0xffffffffu, wcur.y, src1);
            const uint32_t az   = __shfl_sync(0xffffffffu, wcur.z, src1);
            const uint32_t aw   = __shfl_sync(0xffffffffu, wcur.w, src1);
            const uint32_t a0   = hi_half ? az : ax;
            const uint32_t a1   = hi_half ? aw : ay;
            const int32_t  idx1 = idx0 + 4;
#pragma unroll
            for (int32_t nt = 0; nt < NT; ++nt) {
                const int32_t br = 8 * nt + ra;
                const int32_t bi = br < R_cta ? br : 0;
                const uint2   bv = sm.low16[bi][swz_u2(bi, idx1)];
                mma884(acc[nt], a0, a1, bv.x, bv.y);
            }
        }
        w0 = w1;
        w1 = w2;
    }

#pragma unroll
    for (int32_t nt = 0; nt < NT; ++nt) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
            acc[nt][i] += __shfl_xor_sync(0xffffffffu, acc[nt][i], 4);
            acc[nt][i] += __shfl_xor_sync(0xffffffffu, acc[nt][i], 8);
        }
    }

    // Phase 3: Coalesced 32-feature sigmoid + mix + direct uint4 F32 X-HMIX + direct smem quantize_run8.
    __syncthreads();
    if ((lane & 12) == 0) {
        const int32_t c_local = 2 * warp + (lane >> 4);
#pragma unroll
        for (int32_t nt = 0; nt < NT; ++nt) {
#pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
                const int32_t b = 8 * nt + c_col(lane, i);
                if (b < R_cta) {
                    const int32_t st        = c_row(lane, i) & 3;
                    sm.gate[b][st][c_local] = acc[nt][i] * sm_l_inv_sc[b];
                }
            }
        }
    }
    __syncthreads();

    const int32_t feat = c0 + lane;
#pragma unroll
    for (int32_t b = warp; b < R_cta; b += 16) {
        const int32_t u  = u_lo + (b / LR);
        const int32_t rb = b - (b / LR) * LR;
        const up_lane ul = select_up_lane(p, u);
        float         m  = 0.0f;
#pragma unroll
        for (int32_t s = 0; s < 4; ++s) {
            const float g  = __ldg(p.gamma + s * n_own + feat);
            const float xv = __ldg(ul.x + (rb * 4 + s) * n_own + feat);
            m              = fmaf((g * xv) * sm_rinv[b][s], sigmoid(sm.gate[b][s][lane]), m);
        }
        sm_mix[b][lane] = 0.25f * m;
    }
    __syncthreads();

    if (warp < (R_MAX + 3) / 4) {
        const int32_t b    = tid >> 3;
        const int32_t sub8 = tid & 7;
        const bool    real = b < R_cta;
        float4        v    = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float *       own  = nullptr;
        float *       peer = nullptr;
        int32_t       rb   = 0;
        if (real) {
            const int32_t u  = u_lo + (b / LR);
            rb               = b - (b / LR) * LR;
            const up_lane ul = select_up_lane(p, u);
            own              = ul.hmix_own;
            peer             = ul.hmix_peer;
            v                = *reinterpret_cast<const float4 *>(&sm_mix[b][4 * sub8]);
            const uint4   cw = make_uint4(fn::xchg::canonical(v.x), fn::xchg::canonical(v.y), fn::xchg::canonical(v.z),
                                          fn::xchg::canonical(v.w));
            const int32_t at = (rb * hl::width + p.card * n_own + c0) / 4 + sub8;
            reinterpret_cast<uint4 *>(own)[at]  = cw;
            reinterpret_cast<uint4 *>(peer)[at] = cw;
        }
        uint32_t packed = 0u;
        float2   ds     = make_float2(0.0f, 0.0f);
        fn::act::quantize_run8(v, packed, ds);
        fn::xchg::hmix_put_run(own, peer, rb, p.card * n_runs_card + blk, packed, ds, real);
    }
}

// ---- Host validation & dispatch ------------------------------------------------------------------------------------

bool aligned16(const void * p) {
    return p != nullptr && (reinterpret_cast<uintptr_t>(p) & 15u) == 0;
}

bool down2_f16_ok(const down2_args & a, const void * stream) {
    return stream != nullptr && aligned16(a.d.w_down) && aligned16(a.d.hres) && aligned16(a.d.hx) &&
           aligned16(a.d.hpost) && aligned16(a.d.gamma) && aligned16(a.d.x) && aligned16(a.d.mom) &&
           aligned16(a.hc_peer) && (a.hc_reset == nullptr || aligned16(a.hc_reset)) &&
           (a.hmix_reset == nullptr || aligned16(a.hmix_reset));
}

bool up2_f16_ok(const up2_args & a, const void * stream, bool head) {
    return stream != nullptr && aligned16(a.w_up) && aligned16(a.mom_own) && aligned16(a.hc_ring) &&
           aligned16(a.x) && aligned16(a.gamma) && (head || aligned16(a.inject)) && aligned16(a.hmix_own) &&
           aligned16(a.hmix_peer) && a.runs != nullptr && a.err != nullptr && (a.card == 0 || a.card == 1);
}

down_lane make_down_lane(const down2_args & a) {
    return { a.d.hres, a.d.hx, a.d.hpost, a.d.x, a.d.mom, a.hc_peer, a.hc_reset, a.hmix_reset };
}

up_lane make_up_lane(const up2_args & a) {
    return { a.mom_own, a.hc_ring, a.x, a.inject, a.hmix_own, a.hmix_peer, a.err };
}

template <int32_t U, bool H>
bool dispatch_down(int32_t rows, const down_f16_param<U> & p, cudaStream_t st) {
    const dim3 grid(H ? 16u : 17u, 4u);
    switch (rows) {
        case 1:
            if constexpr (U == 1) {
                hc_down_f16_kernel<1, 1, H><<<grid, 512, 0, st>>>(p);
                return cudaPeekAtLastError() == cudaSuccess;
            }
            return false;
        case 2:
            hc_down_f16_kernel<U, 2, H><<<grid, 512, 0, st>>>(p);
            return cudaPeekAtLastError() == cudaSuccess;
        case 3:
            hc_down_f16_kernel<U, 3, H><<<grid, 512, 0, st>>>(p);
            return cudaPeekAtLastError() == cudaSuccess;
        case 4:
            hc_down_f16_kernel<U, 4, H><<<grid, 512, 0, st>>>(p);
            return cudaPeekAtLastError() == cudaSuccess;
        case 5:
            hc_down_f16_kernel<U, 5, H><<<grid, 512, 0, st>>>(p);
            return cudaPeekAtLastError() == cudaSuccess;
        default:
            return false;
    }
}

template <int32_t U, bool H>
bool dispatch_up(int32_t rows, const up_f16_param<U> & p, cudaStream_t st) {
    constexpr int32_t G = (U == 1) ? 1 : 2;
    const dim3        grid(32u, static_cast<uint32_t>(G));
    switch (rows) {
        case 1:
            if constexpr (U == 1) {
                hc_up_f16_kernel<1, 1, H, 1><<<grid, 512, 0, st>>>(p);
                return cudaPeekAtLastError() == cudaSuccess;
            }
            return false;
        case 2:
            hc_up_f16_kernel<U, 2, H, G><<<grid, 512, 0, st>>>(p);
            return cudaPeekAtLastError() == cudaSuccess;
        case 3:
            hc_up_f16_kernel<U, 3, H, G><<<grid, 512, 0, st>>>(p);
            return cudaPeekAtLastError() == cudaSuccess;
        case 4:
            hc_up_f16_kernel<U, 4, H, G><<<grid, 512, 0, st>>>(p);
            return cudaPeekAtLastError() == cudaSuccess;
        case 5:
            hc_up_f16_kernel<U, 5, H, G><<<grid, 512, 0, st>>>(p);
            return cudaPeekAtLastError() == cudaSuccess;
        default:
            return false;
    }
}

template <bool H> bool launch_down_solo(int32_t rows, const down2_args & a, void * stream) {
    if (rows < 1 || rows > max_rows || !down2_f16_ok(a, stream)) {
        return false;
    }
    down_f16_param<1> p = { a.d.w_down, a.d.gamma, { make_down_lane(a) } };
    return dispatch_down<1, H>(rows, p, static_cast<cudaStream_t>(stream));
}

template <bool H> bool launch_up_solo(int32_t rows, const up2_args & a, void * stream) {
    if (rows < 1 || rows > max_rows || !up2_f16_ok(a, stream, H)) {
        return false;
    }
    up_f16_param<1> p = { a.w_up, a.gamma, a.card, { make_up_lane(a) } };
    return dispatch_up<1, H>(rows, p, static_cast<cudaStream_t>(stream));
}

template <int32_t U, bool H>
bool launch_down_u(int32_t rows, const down2_args * a, cudaStream_t st) {
    down_f16_param<U> p = {};
    p.w_down            = a[0].d.w_down;
    p.gamma             = a[0].d.gamma;
    for (int32_t u = 0; u < U; ++u) {
        p.l[u] = make_down_lane(a[u]);
    }
    return dispatch_down<U, H>(rows, p, st);
}

template <int32_t U, bool H>
bool launch_up_u(int32_t rows, const up2_args * a, cudaStream_t st) {
    up_f16_param<U> p = {};
    p.w_up            = a[0].w_up;
    p.gamma           = a[0].gamma;
    p.card            = a[0].card;
    for (int32_t u = 0; u < U; ++u) {
        p.l[u] = make_up_lane(a[u]);
    }
    return dispatch_up<U, H>(rows, p, st);
}

template <bool H> bool launch_down_lanes(int32_t lanes, int32_t rows, const down2_args * a, void * stream) {
    if (a == nullptr || lanes < 2 || lanes > fn::xchg::max_lanes || rows < 2 || rows > max_rows || stream == nullptr) {
        return false;
    }
    for (int32_t u = 0; u < lanes; ++u) {
        if (!down2_f16_ok(a[u], stream) || a[u].d.w_down != a[0].d.w_down || a[u].d.gamma != a[0].d.gamma) {
            return false;
        }
    }
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    switch (lanes) {
        case 2:
            return launch_down_u<2, H>(rows, a, st);
        case 3:
            return launch_down_u<3, H>(rows, a, st);
        case 4:
            return launch_down_u<4, H>(rows, a, st);
        case 5:
            return launch_down_u<5, H>(rows, a, st);
        case 6:
            return launch_down_u<6, H>(rows, a, st);
        case 7:
            return launch_down_u<7, H>(rows, a, st);
        case 8:
            return launch_down_u<8, H>(rows, a, st);
        default:
            return false;
    }
}

template <bool H> bool launch_up_lanes(int32_t lanes, int32_t rows, const up2_args * a, void * stream) {
    if (a == nullptr || lanes < 2 || lanes > fn::xchg::max_lanes || rows < 2 || rows > max_rows || stream == nullptr) {
        return false;
    }
    for (int32_t u = 0; u < lanes; ++u) {
        if (!up2_f16_ok(a[u], stream, H) || a[u].w_up != a[0].w_up || a[u].gamma != a[0].gamma ||
            a[u].card != a[0].card) {
            return false;
        }
    }
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    switch (lanes) {
        case 2:
            return launch_up_u<2, H>(rows, a, st);
        case 3:
            return launch_up_u<3, H>(rows, a, st);
        case 4:
            return launch_up_u<4, H>(rows, a, st);
        case 5:
            return launch_up_u<5, H>(rows, a, st);
        case 6:
            return launch_up_u<6, H>(rows, a, st);
        case 7:
            return launch_up_u<7, H>(rows, a, st);
        case 8:
            return launch_up_u<8, H>(rows, a, st);
        default:
            return false;
    }
}

}  // namespace

bool down2_f16(int32_t rows, const down2_args & a, void * stream) {
    return launch_down_solo<false>(rows, a, stream);
}

bool up2_f16(int32_t rows, const up2_args & a, void * stream) {
    return launch_up_solo<false>(rows, a, stream);
}

bool head_down2_f16(int32_t rows, const down2_args & a, void * stream) {
    return launch_down_solo<true>(rows, a, stream);
}

bool head_up2_f16(int32_t rows, const up2_args & a, void * stream) {
    return launch_up_solo<true>(rows, a, stream);
}

bool down2_f16_lanes(int32_t lanes, int32_t rows, const down2_args * a, void * stream) {
    return launch_down_lanes<false>(lanes, rows, a, stream);
}

bool up2_f16_lanes(int32_t lanes, int32_t rows, const up2_args * a, void * stream) {
    return launch_up_lanes<false>(lanes, rows, a, stream);
}

bool head_down2_f16_lanes(int32_t lanes, int32_t rows, const down2_args * a, void * stream) {
    return launch_down_lanes<true>(lanes, rows, a, stream);
}

bool head_up2_f16_lanes(int32_t lanes, int32_t rows, const up2_args * a, void * stream) {
    return launch_up_lanes<true>(lanes, rows, a, stream);
}

}  // namespace fn::hc
