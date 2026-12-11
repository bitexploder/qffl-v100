#include "fn/kernels/hc/hc.h"
#include "fn/kernels/hc/hc_prompt.h"
#include "fn/kernels/tc/tc_gemm.cuh"
#include "fn/kernels/tc/tc_ladder.cuh"
#include "fn/model/shapes.h"
#include "fn/xchg/prompt_xchg.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>

namespace fn::hc {
namespace {

constexpr int32_t D       = fn::n_embd;   // 2048
constexpr int32_t F       = n_own;        // 1024
constexpr int32_t J       = n_rows_down;  // 260
constexpr int32_t tile    = 64;
constexpr int32_t kstep   = 32;
constexpr int32_t down_jt = (J + tile - 1) / tile;  // 6 j-tiles (the last holds the 4 injection rows)
constexpr int32_t up_c    = 32;                     // output features a hcp_up block

__device__ __forceinline__ float bf16f(uint32_t h) {
    return __uint_as_float(h << 16);
}

__device__ __forceinline__ float w16f(bool f16, uint32_t h) {
    return f16 ? __half2float(__ushort_as_half(static_cast<unsigned short>(h))) : bf16f(h);
}

__device__ __forceinline__ float sigm(float z) {
    return 1.0f / (1.0f + expf(-z));
}

// s += t with Kahan compensation c (no multiply, so no contraction applies)
__device__ __forceinline__ void kadd(float & s, float & c, float t) {
    const float y = t - c;
    const float u = s + y;
    c             = (u - s) - y;
    s             = u;
}

// ---- weights: 8 consecutive K values of one row of the down or up matrix ------------------------------------------
// down row (s, j) over the summed features i: replicated i in 0..2559 (half i / 1280); split i in 0..1279 (own)
// up row (c, s) over j in 0..319: replicated c in 0..2559 (half c / 1280); split c own
template <hcp_form FORM>
__device__ __forceinline__ void down8(const hcp_weights & w, int32_t s, int32_t j, int32_t i, float (&o)[8]) {
    if constexpr (FORM == hcp_form::replicated) {
        const int32_t  h = i / F, ii = i - h * F;
        const uint4    v    = __ldg(reinterpret_cast<const uint4 *>(w.down[h] + (int64_t(s) * J + j) * F + ii));
        const uint32_t x[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
        for (int32_t k = 0; k < 4; ++k) {
            o[2 * k]     = w16f(w.f16, x[k] & 0xffffu);
            o[2 * k + 1] = w16f(w.f16, x[k] >> 16);
        }
    } else {
        const int64_t  row  = int64_t(s) * J + j;
        const uint2    q    = __ldg(reinterpret_cast<const uint2 *>(w.q8_down + row * F + i));
        const float    d    = __half2float(__ushort_as_half(__ldg(
            reinterpret_cast<const unsigned short *>(w.q8_down + int64_t(4) * J * F + (row * (F / 32) + i / 32) * 2))));
        const uint32_t x[2] = { q.x, q.y };
#pragma unroll
        for (int32_t k = 0; k < 8; ++k) {
            o[k] = d * static_cast<float>(static_cast<int8_t>((x[k >> 2] >> (8 * (k & 3))) & 0xffu));
        }
    }
}

template <hcp_form FORM>
__device__ __forceinline__ void up8(const hcp_weights & w, int32_t c, int32_t s, int32_t j, float (&o)[8]) {
    if constexpr (FORM == hcp_form::replicated) {
        const int32_t  h = c / F, cc = c - h * F;
        const uint4    v    = __ldg(reinterpret_cast<const uint4 *>(w.up[h] + (int64_t(cc) * 4 + s) * n_down + j));
        const uint32_t x[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
        for (int32_t k = 0; k < 4; ++k) {
            o[2 * k]     = w16f(w.f16, x[k] & 0xffffu);
            o[2 * k + 1] = w16f(w.f16, x[k] >> 16);
        }
    } else {
        const int64_t  row  = int64_t(c) * 4 + s;
        const uint2    q    = __ldg(reinterpret_cast<const uint2 *>(w.q8_up + row * n_down + j));
        const float    d    = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short *>(
            w.q8_up + int64_t(F) * 4 * n_down + (row * (n_down / 32) + j / 32) * 2))));
        const uint32_t x[2] = { q.x, q.y };
#pragma unroll
        for (int32_t k = 0; k < 8; ++k) {
            o[k] = d * static_cast<float>(static_cast<int8_t>((x[k >> 2] >> (8 * (k & 3))) & 0xffu));
        }
    }
}

template <hcp_form FORM> __device__ __forceinline__ float gamma_of(const hcp_weights & w, int32_t s, int32_t i) {
    if constexpr (FORM == hcp_form::replicated) {
        const int32_t h = i / F;
        return __ldg(w.gamma[h] + s * F + (i - h * F));
    } else {
        return __ldg(w.gamma_own + s * F + i);
    }
}

// ---- hcp_down: grid (6 j-tiles, 4 streams, row tiles), 256 threads, 64 rows x 64 j a block ----
template <hcp_form FORM> __global__ void __launch_bounds__(256) hcp_down_kernel(const hcp_args a) {
    constexpr int32_t NF = FORM == hcp_form::replicated ? D : F;  // features summed
    __shared__ float  xs[kstep][tile + 4];
    __shared__ float  ws[kstep][tile + 4];
    __shared__ float  vpart[tile][4];
    const int32_t     tid = static_cast<int32_t>(threadIdx.x);
    const int32_t     ty = tid >> 4, tx = tid & 15;
    const int32_t     jt = static_cast<int32_t>(blockIdx.x), s = static_cast<int32_t>(blockIdx.y);
    const int32_t     r0 = static_cast<int32_t>(blockIdx.z) * tile, j0 = jt * tile;
    const int32_t     lr = tid >> 2, lk = (tid & 3) * 8;
    const bool        xr = r0 + lr < a.rows, wj = j0 + lr < J;
    const float *     xp = a.x + (int64_t(xr ? r0 + lr : 0) * 4 + s) * NF + lk;
    float             acc[4][4], cmp[4][4];
#pragma unroll
    for (int32_t i = 0; i < 4; ++i) {
#pragma unroll
        for (int32_t j = 0; j < 4; ++j) {
            acc[i][j] = 0.0f;
            cmp[i][j] = 0.0f;
        }
    }
    float vs = 0.0f, vc = 0.0f;  // the loader row's sum of squares (the last j-tile's blocks write v)
    for (int32_t k0 = 0; k0 < NF; k0 += kstep) {
        {
            float xv[8], wv[8];
            if (xr) {
                const float4 x0 = __ldg(reinterpret_cast<const float4 *>(xp + k0));
                const float4 x1 = __ldg(reinterpret_cast<const float4 *>(xp + k0) + 1);
                xv[0] = x0.x, xv[1] = x0.y, xv[2] = x0.z, xv[3] = x0.w;
                xv[4] = x1.x, xv[5] = x1.y, xv[6] = x1.z, xv[7] = x1.w;
            } else {
#pragma unroll
                for (int32_t k = 0; k < 8; ++k) {
                    xv[k] = 0.0f;
                }
            }
            float sq = xv[0] * xv[0];
#pragma unroll
            for (int32_t k = 1; k < 8; ++k) {
                sq = fmaf(xv[k], xv[k], sq);
            }
            kadd(vs, vc, sq);
            if (wj) {
                down8<FORM>(a.w, s, j0 + lr, k0 + lk, wv);
            } else {
#pragma unroll
                for (int32_t k = 0; k < 8; ++k) {
                    wv[k] = 0.0f;
                }
            }
#pragma unroll
            for (int32_t k = 0; k < 8; ++k) {
                xs[lk + k][lr] = gamma_of<FORM>(a.w, s, k0 + lk + k) * xv[k];
                ws[lk + k][lr] = wv[k];
            }
        }
        __syncthreads();
        float tmp[4][4];
#pragma unroll
        for (int32_t i = 0; i < 4; ++i) {
#pragma unroll
            for (int32_t j = 0; j < 4; ++j) {
                tmp[i][j] = 0.0f;
            }
        }
#pragma unroll 8
        for (int32_t kk = 0; kk < kstep; ++kk) {
            const float4 xa    = *reinterpret_cast<const float4 *>(&xs[kk][4 * ty]);
            const float4 wa    = *reinterpret_cast<const float4 *>(&ws[kk][4 * tx]);
            const float  xq[4] = { xa.x, xa.y, xa.z, xa.w }, wq[4] = { wa.x, wa.y, wa.z, wa.w };
#pragma unroll
            for (int32_t i = 0; i < 4; ++i) {
#pragma unroll
                for (int32_t j = 0; j < 4; ++j) {
                    tmp[i][j] = fmaf(xq[i], wq[j], tmp[i][j]);
                }
            }
        }
#pragma unroll
        for (int32_t i = 0; i < 4; ++i) {
#pragma unroll
            for (int32_t j = 0; j < 4; ++j) {
                kadd(acc[i][j], cmp[i][j], tmp[i][j]);
            }
        }
        __syncthreads();
    }
    if (jt == down_jt - 1) {
        vpart[lr][tid & 3] = vs;
        __syncthreads();
        if (tid < tile && r0 + tid < a.rows) {
            const float v                          = ((vpart[tid][0] + vpart[tid][1]) + vpart[tid][2]) + vpart[tid][3];
            a.mom[int64_t(r0 + tid) * hcp_mom + s] = v;
        }
    }
#pragma unroll
    for (int32_t i = 0; i < 4; ++i) {
        const int32_t row = r0 + 4 * ty + i;
        if (row >= a.rows) {
            continue;
        }
#pragma unroll
        for (int32_t jj = 0; jj < 4; ++jj) {
            const int32_t j = j0 + 4 * tx + jj;
            if (j < n_down) {
                a.mom[int64_t(row) * hcp_mom + 4 + n_down * s + j] = acc[i][jj];
            } else if (j < J) {
                a.mom[int64_t(row) * hcp_mom + 4 + 4 * n_down + 4 * s + (j - n_down)] = acc[i][jj];
            }
        }
    }
}

// ---- hcp_mid: a block of 128 threads a row ----
__global__ void __launch_bounds__(128) hcp_mid_kernel(const hcp_args a) {
    const int32_t r   = static_cast<int32_t>(blockIdx.x);
    const int32_t t   = static_cast<int32_t>(threadIdx.x);
    const float * mo  = a.mom + int64_t(r) * hcp_mom;
    const float * mp  = a.mom_peer != nullptr ? a.mom_peer + int64_t(r) * hcp_mom : nullptr;
    // card order: card 0's moments first (the sum is commutative, so both cards hold the same bits)
    const auto    tot = [&](int32_t i) {
        if (mp == nullptr) {
            return mo[i];
        }
        return a.card == 0 ? mo[i] + mp[i] : mp[i] + mo[i];
    };
    float ri[4];
#pragma unroll
    for (int32_t s = 0; s < 4; ++s) {
        ri[s] = 1.0f / sqrtf(tot(s) / float(D) + fn::rms_eps);
    }
    if (t < 4) {
        a.rinv[int64_t(r) * 4 + t] = ri[t];
    }
    for (int32_t j = t; j < J; j += 128) {
        const int32_t base    = j < n_down ? 4 + j : 4 + 4 * n_down + (j - n_down);
        const int32_t sstride = j < n_down ? n_down : 4;
        float         z       = tot(base) * ri[0];
#pragma unroll
        for (int32_t s = 1; s < 4; ++s) {
            z = fmaf(tot(base + s * sstride), ri[s], z);
        }
        z = 0.25f * z;
        if (j < n_down) {
            a.low[int64_t(r) * n_down + j] = z * sigm(z);
        } else {
            a.inject[int64_t(r) * 4 + (j - n_down)] = 2.0f * sigm(z);
        }
    }
}

// ---- hcp_up: grid (output feature tiles of 32, row tiles of 64), 256 threads ----
// thread (ty, tx): rows 4 ty .. + 3, features 2 tx, 2 tx + 1 of the block's 32, all four streams
template <hcp_form FORM> __global__ void __launch_bounds__(256) hcp_up_kernel(const hcp_args a) {
    constexpr int32_t NC = FORM == hcp_form::replicated ? D : F;  // output features (and the stream width)
    __shared__ float  ls[kstep][tile + 4];
    __shared__ float  wsm[kstep][4 * up_c + 4];
    const int32_t     tid = static_cast<int32_t>(threadIdx.x);
    const int32_t     ty = tid >> 4, tx = tid & 15;
    const int32_t     c0 = static_cast<int32_t>(blockIdx.x) * up_c, r0 = static_cast<int32_t>(blockIdx.y) * tile;
    float             acc[4][2][4];
#pragma unroll
    for (int32_t i = 0; i < 4; ++i) {
#pragma unroll
        for (int32_t c = 0; c < 2; ++c) {
#pragma unroll
            for (int32_t s = 0; s < 4; ++s) {
                acc[i][c][s] = 0.0f;
            }
        }
    }
    // loaders: low row lr, k lk .. + 7; weights output o = tid / 2 (feature o / 4, stream o % 4), k 16 (tid % 2) .. + 15
    const int32_t lr = tid >> 2, lk = (tid & 3) * 8;
    const bool    lrow = r0 + lr < a.rows;
    const int32_t wo = tid >> 1, wk = (tid & 1) * 16;
    const int32_t wc = c0 + wo / 4, wsi = wo % 4;
    for (int32_t k0 = 0; k0 < n_down; k0 += kstep) {
        {
            float lv[8];
            if (lrow) {
                const float4 l0 = __ldg(reinterpret_cast<const float4 *>(a.low + int64_t(r0 + lr) * n_down + k0 + lk));
                const float4 l1 =
                    __ldg(reinterpret_cast<const float4 *>(a.low + int64_t(r0 + lr) * n_down + k0 + lk) + 1);
                lv[0] = l0.x, lv[1] = l0.y, lv[2] = l0.z, lv[3] = l0.w;
                lv[4] = l1.x, lv[5] = l1.y, lv[6] = l1.z, lv[7] = l1.w;
            } else {
#pragma unroll
                for (int32_t k = 0; k < 8; ++k) {
                    lv[k] = 0.0f;
                }
            }
#pragma unroll
            for (int32_t k = 0; k < 8; ++k) {
                ls[lk + k][lr] = lv[k];
            }
            float w0[8], w1[8];
            up8<FORM>(a.w, wc, wsi, k0 + wk, w0);
            up8<FORM>(a.w, wc, wsi, k0 + wk + 8, w1);
#pragma unroll
            for (int32_t k = 0; k < 8; ++k) {
                wsm[wk + k][wo]     = w0[k];
                wsm[wk + 8 + k][wo] = w1[k];
            }
        }
        __syncthreads();
#pragma unroll 8
        for (int32_t kk = 0; kk < kstep; ++kk) {
            const float4 la       = *reinterpret_cast<const float4 *>(&ls[kk][4 * ty]);
            const float  lq[4]    = { la.x, la.y, la.z, la.w };
            // outputs 8 tx .. 8 tx + 7: features 2 tx, 2 tx + 1, streams 0..3
            const float4 wa       = *reinterpret_cast<const float4 *>(&wsm[kk][8 * tx]);
            const float4 wb       = *reinterpret_cast<const float4 *>(&wsm[kk][8 * tx + 4]);
            const float  wq[2][4] = {
                { wa.x, wa.y, wa.z, wa.w },
                { wb.x, wb.y, wb.z, wb.w }
            };
#pragma unroll
            for (int32_t i = 0; i < 4; ++i) {
#pragma unroll
                for (int32_t c = 0; c < 2; ++c) {
#pragma unroll
                    for (int32_t s = 0; s < 4; ++s) {
                        acc[i][c][s] = fmaf(lq[i], wq[c][s], acc[i][c][s]);
                    }
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int32_t i = 0; i < 4; ++i) {
        const int32_t row = r0 + 4 * ty + i;
        if (row >= a.rows) {
            continue;
        }
        float ri[4];
#pragma unroll
        for (int32_t s = 0; s < 4; ++s) {
            ri[s] = a.rinv[int64_t(row) * 4 + s];
        }
#pragma unroll
        for (int32_t c = 0; c < 2; ++c) {
            const int32_t cf    = c0 + 2 * tx + c;
            float         mixed = 0.0f;
#pragma unroll
            for (int32_t s = 0; s < 4; ++s) {
                const float gx = gamma_of<FORM>(a.w, s, cf) * a.x[(int64_t(row) * 4 + s) * NC + cf];
                mixed          = fmaf(gx * ri[s], sigm(acc[i][c][s]), mixed);
            }
            mixed                                   = 0.25f * mixed;
            a.mixed[int64_t(row) * a.ld_mixed + cf] = mixed;
            if (a.mixed16 != nullptr) {
                if (!(fabsf(mixed) <= 65504.0f) && a.err != nullptr) {
                    atomicOr(a.err, 1u);
                }
                a.mixed16[int64_t(row) * a.ld_mixed16 + cf] = __half_as_ushort(__float2half_rn(mixed));
            }
        }
    }
}

// ---- PB3: the replicated form on tensor cores ----------------------------------------------------------------------
constexpr int32_t NB = 4 * D;  // up rows (feature, stream)

// the up row b's feature and stream (hc_prompt.h: a lane's columns 8 g + {0, 1, 4, 5} or + {2, 3, 6, 7} are one
// feature's streams 0..3)
__device__ __forceinline__ int32_t up_feature(int32_t b) {
    return 2 * (b >> 3) + ((b >> 1) & 1);
}

__device__ __forceinline__ int32_t up_stream(int32_t b) {
    return (b & 1) | (((b >> 2) & 1) << 1);
}

using fn::tc::pack2;
using fn::tc::pow2;
using fn::tc::range_exp;
using fn::tc::warp_max;

// hct_convert: a warp a row; rows 0 .. 1,295 down (s, j), then the 10,240 up rows
constexpr int32_t cv_down_rows = 4 * J;
constexpr int32_t cv_rows      = cv_down_rows + NB;

// APF1 Part 4: VALUES false writes the row scales only (hct_scales: the fused route's prepared scales, bitwise these)
template <bool VALUES = true>
__global__ void __launch_bounds__(256) hct_convert_kernel(const hcp_weights w, const hct_weights o) {
    const int32_t row  = static_cast<int32_t>((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    if (row >= cv_rows) {
        return;
    }
    if (row < cv_down_rows) {
        // K = D: lane's 8 values at 8 lane + 256 t
        constexpr int32_t k_iters = D / 256;
        const int32_t s = row / J, j = row % J;
        uint4         v[k_iters];
        float         m = 0.0f;
#pragma unroll
        for (int32_t t = 0; t < k_iters; ++t) {
            const int32_t i = 8 * lane + 256 * t, h = i / F;
            v[t]            = __ldg(reinterpret_cast<const uint4 *>(w.down[h] + (int64_t(s) * J + j) * F + (i - h * F)));
            const uint32_t x[4] = { v[t].x, v[t].y, v[t].z, v[t].w };
#pragma unroll
            for (int32_t k = 0; k < 4; ++k) {
                m = fmaxf(m, fmaxf(fabsf(w16f(w.f16, x[k] & 0xffffu)), fabsf(w16f(w.f16, x[k] >> 16))));
            }
        }
        const int32_t e  = range_exp(warp_max(m));
        const float   sc = pow2(e);
#pragma unroll
        for (int32_t t = 0; t < k_iters && VALUES; ++t) {
            const uint32_t x[4] = { v[t].x, v[t].y, v[t].z, v[t].w };
            uint4          out;
            out.x = pack2(w16f(w.f16, x[0] & 0xffffu) * sc, w16f(w.f16, x[0] >> 16) * sc);
            out.y = pack2(w16f(w.f16, x[1] & 0xffffu) * sc, w16f(w.f16, x[1] >> 16) * sc);
            out.z = pack2(w16f(w.f16, x[2] & 0xffffu) * sc, w16f(w.f16, x[2] >> 16) * sc);
            out.w = pack2(w16f(w.f16, x[3] & 0xffffu) * sc, w16f(w.f16, x[3] >> 16) * sc);
            *reinterpret_cast<uint4 *>(o.down + int64_t(row) * D + 8 * lane + 256 * t) = out;
        }
        if (lane == 0) {
            o.down_s[row] = pow2(-e);
        }
        return;
    }
    // K 320: 40 groups of 8, lane's groups lane and lane + 32
    const int32_t b = row - cv_down_rows, f = up_feature(b), s = up_stream(b);
    const int32_t h = f / F, cc = f - h * F;
    const uint16_t * src = w.up[h] + (int64_t(cc) * 4 + s) * n_down;
    uint4            v[2];
    float            m = 0.0f;
#pragma unroll
    for (int32_t t = 0; t < 2; ++t) {
        const int32_t g = lane + 32 * t;
        v[t]            = g < n_down / 8 ? __ldg(reinterpret_cast<const uint4 *>(src) + g) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t x[4] = { v[t].x, v[t].y, v[t].z, v[t].w };
#pragma unroll
        for (int32_t k = 0; k < 4; ++k) {
            m = fmaxf(m, fmaxf(fabsf(w16f(w.f16, x[k] & 0xffffu)), fabsf(w16f(w.f16, x[k] >> 16))));
        }
    }
    const int32_t e  = range_exp(warp_max(m));
    const float   sc = pow2(e);
#pragma unroll
    for (int32_t t = 0; t < 2 && VALUES; ++t) {
        const int32_t g = lane + 32 * t;
        if (g < n_down / 8) {
            const uint32_t x[4] = { v[t].x, v[t].y, v[t].z, v[t].w };
            uint4          out;
            out.x = pack2(w16f(w.f16, x[0] & 0xffffu) * sc, w16f(w.f16, x[0] >> 16) * sc);
            out.y = pack2(w16f(w.f16, x[1] & 0xffffu) * sc, w16f(w.f16, x[1] >> 16) * sc);
            out.z = pack2(w16f(w.f16, x[2] & 0xffffu) * sc, w16f(w.f16, x[2] >> 16) * sc);
            out.w = pack2(w16f(w.f16, x[3] & 0xffffu) * sc, w16f(w.f16, x[3] >> 16) * sc);
            *reinterpret_cast<uint4 *>(o.up + int64_t(b) * n_down + 8 * g) = out;
        }
    }
    if (lane == 0) {
        o.up_s[b] = pow2(-e);
    }
}

// TTTS2: hct_convert from the Q8_0 halves (hcp_weights::q8). A Q8_0 value of 8 at i (a multiple of 8) of a block row:
// d x q exactly; v[8] out
__device__ __forceinline__ void q8_vals(const uint8_t * codes, const uint8_t * scales, int64_t i, float (&v)[8]) {
    const uint2    q = __ldg(reinterpret_cast<const uint2 *>(codes + i));
    const float    d = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short *>(scales) + i / 32)));
    const uint32_t w[2] = { q.x, q.y };
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
        v[k] = d * static_cast<float>(static_cast<int8_t>((w[k / 4] >> (8 * (k % 4))) & 0xffu));
    }
}

template <bool VALUES = true>
__global__ void __launch_bounds__(256) hct_convert_q8_kernel(const hcp_weights w, const hct_weights o) {
    const int32_t row  = static_cast<int32_t>((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    if (row >= cv_rows) {
        return;
    }
    if (row < cv_down_rows) {
        constexpr int32_t k_iters = D / 256;
        const int32_t s = row / J, j = row % J;
        float         v[k_iters][8];
        float         m = 0.0f;
#pragma unroll
        for (int32_t t = 0; t < k_iters; ++t) {
            const int32_t   i = 8 * lane + 256 * t, h = i / F, ii = i - h * F;
            const uint8_t * b = reinterpret_cast<const uint8_t *>(w.down[h]);
            if (w.q8_inject) {
                const int64_t r = int64_t(s) * J + j;
                q8_vals(b + r * F, b + int64_t(4) * J * F + r * (F / 32) * 2, ii, v[t]);
            } else if (j < n_down) {
                const int64_t r = int64_t(s) * n_down + j;
                q8_vals(b + r * F, b + int64_t(4) * n_down * F + r * (F / 32) * 2, ii, v[t]);
            } else {
                const uint4    x     = __ldg(reinterpret_cast<const uint4 *>(
                    b + w_down_head_q8_bytes + ((int64_t(s) * n_inject + (j - n_down)) * F + ii) * 2));
                const uint32_t xs[4] = { x.x, x.y, x.z, x.w };
#pragma unroll
                for (int32_t k = 0; k < 4; ++k) {
                    v[t][2 * k]     = bf16f(xs[k] & 0xffffu);
                    v[t][2 * k + 1] = bf16f(xs[k] >> 16);
                }
            }
#pragma unroll
            for (int32_t k = 0; k < 8; ++k) {
                m = fmaxf(m, fabsf(v[t][k]));
            }
        }
        const int32_t e  = range_exp(warp_max(m));
        const float   sc = pow2(e);
#pragma unroll
        for (int32_t t = 0; t < k_iters && VALUES; ++t) {
            uint4 out;
            out.x = pack2(v[t][0] * sc, v[t][1] * sc);
            out.y = pack2(v[t][2] * sc, v[t][3] * sc);
            out.z = pack2(v[t][4] * sc, v[t][5] * sc);
            out.w = pack2(v[t][6] * sc, v[t][7] * sc);
            *reinterpret_cast<uint4 *>(o.down + int64_t(row) * D + 8 * lane + 256 * t) = out;
        }
        if (lane == 0) {
            o.down_s[row] = pow2(-e);
        }
        return;
    }
    const int32_t   b = row - cv_down_rows, f = up_feature(b), s = up_stream(b);
    const int32_t   h = f / F, cc = f - h * F;
    const uint8_t * u = reinterpret_cast<const uint8_t *>(w.up[h]);
    const int64_t   r = int64_t(cc) * 4 + s;
    float           v[2][8];
    float           m = 0.0f;
#pragma unroll
    for (int32_t t = 0; t < 2; ++t) {
        const int32_t g = lane + 32 * t;
        if (g < n_down / 8) {
            q8_vals(u + r * n_down, u + int64_t(F) * 4 * n_down + r * (n_down / 32) * 2, 8 * g, v[t]);
        } else {
#pragma unroll
            for (int32_t k = 0; k < 8; ++k) {
                v[t][k] = 0.0f;
            }
        }
#pragma unroll
        for (int32_t k = 0; k < 8; ++k) {
            m = fmaxf(m, fabsf(v[t][k]));
        }
    }
    const int32_t e  = range_exp(warp_max(m));
    const float   sc = pow2(e);
#pragma unroll
    for (int32_t t = 0; t < 2 && VALUES; ++t) {
        const int32_t g = lane + 32 * t;
        if (g < n_down / 8) {
            uint4 out;
            out.x                                                          = pack2(v[t][0] * sc, v[t][1] * sc);
            out.y                                                          = pack2(v[t][2] * sc, v[t][3] * sc);
            out.z                                                          = pack2(v[t][4] * sc, v[t][5] * sc);
            out.w                                                          = pack2(v[t][6] * sc, v[t][7] * sc);
            *reinterpret_cast<uint4 *>(o.up + int64_t(b) * n_down + 8 * g) = out;
        }
    }
    if (lane == 0) {
        o.up_s[b] = pow2(-e);
    }
}

// ---- APF1 Part 4: the fused route (hct_mix_fused) --------------------------------------------------------------------
// The products' B operands formed in the tensor core's loader from the halves themselves, value for value as
// hct_convert forms them (BF16 widened or Q8_0 d x q, times the row's 2^e from the prepared scale, rounded to FP16),
// so every output is bitwise the converted route's; hct_convert's pass over the 9.8 MB of FP16 coefficients and its
// writes are gone. 2^e from the prepared 2^-e exactly (both normal powers of two: the exponent field negated)
__device__ __forceinline__ float inv_pow2(float s) {
    return __int_as_float((254 << 23) - __float_as_int(s));
}

// half h's pointer by selection, not a dynamic index (which puts the kernel parameter's array in local memory)
template <typename T>
__device__ const __forceinline__ T * half_of(const T * const (&p)[2], int32_t h) {
    return h == 0 ? p[0] : p[1];
}

__device__ __forceinline__ void w16x8(bool f16, const uint4 & q, float (&v)[8]) {
    const uint32_t x[4] = { q.x, q.y, q.z, q.w };
#pragma unroll
    for (int32_t k = 0; k < 4; ++k) {
        v[2 * k]     = w16f(f16, x[k] & 0xffffu);
        v[2 * k + 1] = w16f(f16, x[k] >> 16);
    }
}

__device__ __forceinline__ void bf16x8(const uint4 & q, float (&v)[8]) {
    w16x8(false, q, v);
}

__device__ __forceinline__ uint4 pack8(const float (&v)[8], float sc) {
    uint4 out;
    out.x = pack2(v[0] * sc, v[1] * sc);
    out.y = pack2(v[2] * sc, v[3] * sc);
    out.z = pack2(v[4] * sc, v[5] * sc);
    out.w = pack2(v[6] * sc, v[7] * sc);
    return out;
}

// down row (s, j) (j < 324), the 8 values at feature i (a multiple of 8) of the full width
template <bool Q8>
__device__ __forceinline__ void down_vals(const hcp_weights & w, int32_t s, int32_t j, int32_t i, float (&v)[8]) {
    const int32_t h = i / F, ii = i - h * F;
    if constexpr (!Q8) {
        w16x8(w.f16, __ldg(reinterpret_cast<const uint4 *>(half_of(w.down, h) + (int64_t(s) * J + j) * F + ii)), v);
    } else {
        const uint8_t * b = reinterpret_cast<const uint8_t *>(half_of(w.down, h));
        if (w.q8_inject) {
            const int64_t r = int64_t(s) * J + j;
            q8_vals(b + r * F, b + int64_t(4) * J * F + r * (F / 32) * 2, ii, v);
        } else if (j < n_down) {
            const int64_t r = int64_t(s) * n_down + j;
            q8_vals(b + r * F, b + int64_t(4) * n_down * F + r * (F / 32) * 2, ii, v);
        } else {
            bf16x8(__ldg(reinterpret_cast<const uint4 *>(b + w_down_head_q8_bytes +
                                                         ((int64_t(s) * n_inject + (j - n_down)) * F + ii) * 2)),
                   v);
        }
    }
}

// up row b (hct_convert's order), the 8 values at j (a multiple of 8, < 320)
template <bool Q8> __device__ __forceinline__ void up_vals(const hcp_weights & w, int32_t b, int32_t j, float (&v)[8]) {
    const int32_t f = up_feature(b), s = up_stream(b), h = f / F, cc = f - h * F;
    const int64_t r = int64_t(cc) * 4 + s;
    if constexpr (!Q8) {
        w16x8(w.f16, __ldg(reinterpret_cast<const uint4 *>(half_of(w.up, h) + r * n_down + j)), v);
    } else {
        const uint8_t * u = reinterpret_cast<const uint8_t *>(half_of(w.up, h));
        q8_vals(u + r * n_down, u + int64_t(F) * 4 * n_down + r * (n_down / 32) * 2, j, v);
    }
}

// gemm_cta_b's loaders: the down of stream s (columns the 320 low rows), the up (columns the 10,240 rows)
template <bool Q8> struct down_loader {
    hcp_weights   w;
    const float * ds = nullptr;
    int32_t       s  = 0;

    __device__ __forceinline__ uint4 operator()(int32_t col, int32_t k) const {
        if (col >= n_down) {
            return make_uint4(0u, 0u, 0u, 0u);
        }
        float v[8];
        down_vals<Q8>(w, s, col, k, v);
        return pack8(v, inv_pow2(__ldg(ds + s * J + col)));
    }
};

template <bool Q8> struct up_loader {
    hcp_weights   w;
    const float * us = nullptr;

    __device__ __forceinline__ uint4 operator()(int32_t col, int32_t k) const {
        float v[8];
        up_vals<Q8>(w, col, k, v);
        return pack8(v, inv_pow2(__ldg(us + col)));
    }
};

// the scratch of hct_mix
struct hct_scr {
    uint16_t * x16;  // [rows][4][2560] y scaled by 2^e
    float *    x_s;  // [rows][4] 2^-e
    uint16_t * l16;  // [rows][320]
    float *    l_s;  // [rows]
};

int64_t al256(int64_t n) {
    return (n + 255) / 256 * 256;
}

hct_scr carve_scr(uint8_t * p, int32_t rows) {
    hct_scr o;
    int64_t off = 0;
    const auto take = [&](int64_t bytes) {
        uint8_t * r = p + off;
        off += al256(bytes);
        return r;
    };
    o.x16 = reinterpret_cast<uint16_t *>(take(int64_t(rows) * 4 * D * 2));
    o.x_s = reinterpret_cast<float *>(take(int64_t(rows) * 4 * 4));
    o.l16 = reinterpret_cast<uint16_t *>(take(int64_t(rows) * n_down * 2));
    o.l_s = reinterpret_cast<float *>(take(int64_t(rows) * 4));
    return o;
}

// a message header against gen (prompt_xchg.h's layout: U32 gen_lo, gen_hi first)
__device__ __forceinline__ bool msg_ok(const uint8_t * slot, uint64_t gen) {
    const volatile uint32_t * h = reinterpret_cast<const volatile uint32_t *>(slot);
    return h[0] == static_cast<uint32_t>(gen) && h[1] == static_cast<uint32_t>(gen >> 32);
}

// f32 of the four FP16 values at p (8 bytes)
__device__ __forceinline__ float4 f16x4(const uint8_t * p) {
    const uint2 u = __ldg(reinterpret_cast<const uint2 *>(p));
    return make_float4(__half2float(__ushort_as_half(static_cast<unsigned short>(u.x & 0xffffu))),
                       __half2float(__ushort_as_half(static_cast<unsigned short>(u.x >> 16))),
                       __half2float(__ushort_as_half(static_cast<unsigned short>(u.y & 0xffffu))),
                       __half2float(__ushort_as_half(static_cast<unsigned short>(u.y >> 16))));
}

// the FP16 values (widened) of injection row k of stream s at i (a multiple of 4): converted (MODE 0), or formed
// from the BF16 (1) or Q8_0 layout's BF16 (2) inject rows as hct_convert forms them
template <int32_t MODE>
__device__ __forceinline__ float4
inject4(const hcp_weights & hw, const hct_weights & w, int32_t s, int32_t k, int32_t i) {
    if constexpr (MODE == 0) {
        return f16x4(reinterpret_cast<const uint8_t *>(w.down + (int64_t(s) * J + n_down + k) * D + i));
    } else {
        const int32_t h = i / F, ii = i - h * F;
        const float   sc = inv_pow2(__ldg(w.down_s + s * J + n_down + k));
        if (MODE == 2 && hw.q8_inject) {
            const uint8_t * b = reinterpret_cast<const uint8_t *>(half_of(hw.down, h));
            const int64_t   r = int64_t(s) * J + n_down + k;
            const uint32_t  q = __ldg(reinterpret_cast<const uint32_t *>(b + r * F + ii));
            const float     d = __half2float(__ushort_as_half(__ldg(
                reinterpret_cast<const unsigned short *>(b + int64_t(4) * J * F + (r * (F / 32) + ii / 32) * 2))));
            const auto      rv = [&](int32_t bit) {
                const float val = d * static_cast<float>(static_cast<int8_t>((q >> bit) & 0xffu));
                return __half2float(__float2half_rn(val * sc));
            };
            return make_float4(rv(0), rv(8), rv(16), rv(24));
        }
        const uint8_t * src =
            MODE == 1 ?
                reinterpret_cast<const uint8_t *>(half_of(hw.down, h) + ((int64_t(s) * J + n_down + k) * F + ii)) :
                reinterpret_cast<const uint8_t *>(half_of(hw.down, h)) + w_down_head_q8_bytes +
                    ((int64_t(s) * n_inject + k) * F + ii) * 2;
        const uint2 u = __ldg(reinterpret_cast<const uint2 *>(src));
        const bool  is_f16 = (MODE == 1) && hw.f16;
        const auto  r = [&](uint32_t x) {
            return __half2float(__float2half_rn(w16f(is_f16, x) * sc));
        };
        return make_float4(r(u.x & 0xffffu), r(u.x >> 16), r(u.y & 0xffffu), r(u.y >> 16));
    }
}

// f32 of eight FP16 values at p (16 bytes, 128-bit load)
__device__ __forceinline__ void f16x8(const uint8_t * p, float4 & lo, float4 & hi) {
    const uint4 u = __ldg(reinterpret_cast<const uint4 *>(p));
    lo = make_float4(__half2float(__ushort_as_half(static_cast<unsigned short>(u.x & 0xffffu))),
                     __half2float(__ushort_as_half(static_cast<unsigned short>(u.x >> 16))),
                     __half2float(__ushort_as_half(static_cast<unsigned short>(u.y & 0xffffu))),
                     __half2float(__ushort_as_half(static_cast<unsigned short>(u.y >> 16))));
    hi = make_float4(__half2float(__ushort_as_half(static_cast<unsigned short>(u.z & 0xffffu))),
                     __half2float(__ushort_as_half(static_cast<unsigned short>(u.z >> 16))),
                     __half2float(__ushort_as_half(static_cast<unsigned short>(u.w & 0xffffu))),
                     __half2float(__ushort_as_half(static_cast<unsigned short>(u.w >> 16))));
}

// QFFL-PF1 (P3): vectorized 256-thread prescale (2 rows per CTA, 128 threads = 4 warps per row).
// Each thread processes 8 consecutive floats per iteration (float4 x 2 loads, uint4 128-bit FP16 stores to sc.x16,
// uint4 128-bit loads from P message buffers when cb.own != nullptr). Both rows in a CTA share stream s's gamma and
// inject weights in L1. MODE 0/1/2 use the exact same arithmetic and remain bitwise identical to each other.
template <int32_t MODE = 0>
__global__ void __launch_bounds__(256) hct_split_kernel(const hcp_args    a,
                                                        const hct_scr     sc,
                                                        const hct_combine cb,
                                                        const hct_weights w) {
    __shared__ double vs[2][4];
    __shared__ float  ms[2][4];
    __shared__ float  qs[2][4][n_inject];
    const int32_t     tid  = static_cast<int32_t>(threadIdx.x);
    const int32_t     pair = tid >> 7;   // 0 or 1: row within CTA
    const int32_t     lt   = tid & 127;  // 0..127: thread within row
    const int32_t     lane = lt & 31;
    const int32_t     wp   = lt >> 5;    // 0..3: warp within row
    const int32_t     r    = static_cast<int32_t>(blockIdx.x) * 2 + pair;
    const int32_t     s    = static_cast<int32_t>(blockIdx.y);
    const bool        comb = cb.own != nullptr;
    if (comb && !(msg_ok(cb.own, cb.gen) && msg_ok(cb.peer, cb.gen))) {
        if (tid == 0) {
            atomicOr(a.err, fn::xchg::err_pmsg);
        }
        return;
    }
    constexpr int32_t u_iters = D / 1024;
    static_assert(u_iters * 1024 == D, "D multiple of 1024");
    const bool  valid = r < a.rows;
    const float iv    = (comb && valid) ? __ldg(cb.inject + int64_t(r) * 4 + s) : 0.0f;
    float4      y0[u_iters], y1[u_iters];
    double      v = 0.0;
    float       m = 0.0f;
    if (valid) {
        const float * xr = a.x + (int64_t(r) * 4 + s) * D;
#pragma unroll
        for (int32_t u = 0; u < u_iters; ++u) {
            const int32_t i = 8 * lt + 1024 * u;
            const int32_t h = i / F, ii = i - h * F;
            float4        x0, x1;
            if (comb) {
                float4 *      sp = reinterpret_cast<float4 *>(cb.streams + (int64_t(r) * 4 + s) * D + i);
                const int64_t at = fn::xchg::pmsg_payload_at + (int64_t(r) * D + i) * 2;
                float4        o0, o1, p0, p1;
                f16x8(cb.own + at, o0, o1);
                f16x8(cb.peer + at, p0, p1);
                const float4 c0 = cb.card == 0 ? make_float4(o0.x + p0.x, o0.y + p0.y, o0.z + p0.z, o0.w + p0.w) :
                                                 make_float4(p0.x + o0.x, p0.y + o0.y, p0.z + o0.z, p0.w + o0.w);
                const float4 c1 = cb.card == 0 ? make_float4(o1.x + p1.x, o1.y + p1.y, o1.z + p1.z, o1.w + p1.w) :
                                                 make_float4(p1.x + o1.x, p1.y + o1.y, p1.z + o1.z, p1.w + o1.w);
                x0    = sp[0];
                x1    = sp[1];
                x0    = make_float4(fmaf(iv, c0.x, x0.x), fmaf(iv, c0.y, x0.y), fmaf(iv, c0.z, x0.z), fmaf(iv, c0.w, x0.w));
                x1    = make_float4(fmaf(iv, c1.x, x1.x), fmaf(iv, c1.y, x1.y), fmaf(iv, c1.z, x1.z), fmaf(iv, c1.w, x1.w));
                sp[0] = x0;
                sp[1] = x1;
            } else {
                const float4 * xp = reinterpret_cast<const float4 *>(xr + i);
                x0                = __ldg(xp);
                x1                = __ldg(xp + 1);
            }
            const float4 * gp = reinterpret_cast<const float4 *>(half_of(a.w.gamma, h) + s * F + ii);
            const float4   g0 = __ldg(gp);
            const float4   g1 = __ldg(gp + 1);
            y0[u]             = make_float4(g0.x * x0.x, g0.y * x0.y, g0.z * x0.z, g0.w * x0.w);
            y1[u]             = make_float4(g1.x * x1.x, g1.y * x1.y, g1.z * x1.z, g1.w * x1.w);
            v                 = fma(double(x0.x), double(x0.x), v);
            v                 = fma(double(x0.y), double(x0.y), v);
            v                 = fma(double(x0.z), double(x0.z), v);
            v                 = fma(double(x0.w), double(x0.w), v);
            v                 = fma(double(x1.x), double(x1.x), v);
            v                 = fma(double(x1.y), double(x1.y), v);
            v                 = fma(double(x1.z), double(x1.z), v);
            v                 = fma(double(x1.w), double(x1.w), v);
            m = fmaxf(m, fmaxf(fmaxf(fabsf(y0[u].x), fabsf(y0[u].y)), fmaxf(fabsf(y0[u].z), fabsf(y0[u].w))));
            m = fmaxf(m, fmaxf(fmaxf(fabsf(y1[u].x), fabsf(y1[u].y)), fmaxf(fabsf(y1[u].z), fabsf(y1[u].w))));
        }
    }
#pragma unroll
    for (int32_t o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, o);
    }
    m = warp_max(m);
    if (lane == 0) {
        vs[pair][wp] = v;
        ms[pair][wp] = m;
    }
    __syncthreads();
    const float   mx = fmaxf(fmaxf(ms[pair][0], ms[pair][1]), fmaxf(ms[pair][2], ms[pair][3]));
    const int32_t e  = range_exp(mx);
    const float   f  = pow2(e);
    if (valid && lt == 0) {
        a.mom[int64_t(r) * hcp_mom + s] = static_cast<float>((vs[pair][0] + vs[pair][1]) + (vs[pair][2] + vs[pair][3]));
        sc.x_s[int64_t(r) * 4 + s]      = pow2(-e);
    }
    float q[n_inject] = { 0.0f, 0.0f, 0.0f, 0.0f };
    if (valid) {
        const int64_t o = (int64_t(r) * 4 + s) * D;
#pragma unroll
        for (int32_t u = 0; u < u_iters; ++u) {
            const int32_t i  = 8 * lt + 1024 * u;
            const uint4   h8 = make_uint4(pack2(y0[u].x * f, y0[u].y * f), pack2(y0[u].z * f, y0[u].w * f),
                                          pack2(y1[u].x * f, y1[u].y * f), pack2(y1[u].z * f, y1[u].w * f));
            *reinterpret_cast<uint4 *>(sc.x16 + o + i) = h8;
            const float4 yh0 = make_float4(__half2float(__ushort_as_half(static_cast<unsigned short>(h8.x & 0xffffu))),
                                           __half2float(__ushort_as_half(static_cast<unsigned short>(h8.x >> 16))),
                                           __half2float(__ushort_as_half(static_cast<unsigned short>(h8.y & 0xffffu))),
                                           __half2float(__ushort_as_half(static_cast<unsigned short>(h8.y >> 16))));
            const float4 yh1 = make_float4(__half2float(__ushort_as_half(static_cast<unsigned short>(h8.z & 0xffffu))),
                                           __half2float(__ushort_as_half(static_cast<unsigned short>(h8.z >> 16))),
                                           __half2float(__ushort_as_half(static_cast<unsigned short>(h8.w & 0xffffu))),
                                           __half2float(__ushort_as_half(static_cast<unsigned short>(h8.w >> 16))));
#pragma unroll
            for (int32_t k = 0; k < n_inject; ++k) {
                const float4 wk0 = inject4<MODE>(a.w, w, s, k, i);
                const float4 wk1 = inject4<MODE>(a.w, w, s, k, i + 4);
                q[k] = fmaf(yh0.w, wk0.w, fmaf(yh0.z, wk0.z, fmaf(yh0.y, wk0.y, fmaf(yh0.x, wk0.x, q[k]))));
                q[k] = fmaf(yh1.w, wk1.w, fmaf(yh1.z, wk1.z, fmaf(yh1.y, wk1.y, fmaf(yh1.x, wk1.x, q[k]))));
            }
        }
    }
#pragma unroll
    for (int32_t k = 0; k < n_inject; ++k) {
#pragma unroll
        for (int32_t d = 16; d > 0; d >>= 1) {
            q[k] += __shfl_xor_sync(0xffffffffu, q[k], d);
        }
        if (lane == 0) {
            qs[pair][wp][k] = q[k];
        }
    }
    __syncthreads();
    if (valid && lt < n_inject) {
        const float t = (qs[pair][0][lt] + qs[pair][1][lt]) + (qs[pair][2][lt] + qs[pair][3][lt]);
        a.mom[int64_t(r) * hcp_mom + 4 + 4 * n_down + n_inject * s + lt] =
            t * pow2(-e) * __ldg(w.down_s + s * J + n_down + lt);
    }
}

// mid (tensor path): hcp_mid_kernel's arithmetic, then low (j < 320) scaled by its row's power of two and rounded to
// FP16; thread t's values j = t + 128 i
__global__ void __launch_bounds__(128) hct_mid_kernel(const hcp_args a, const hct_scr sc) {
    __shared__ float ms[4];
    const int32_t    r   = static_cast<int32_t>(blockIdx.x);
    const int32_t    t   = static_cast<int32_t>(threadIdx.x);
    const float *    mo  = a.mom + int64_t(r) * hcp_mom;
    float            ri[4];
#pragma unroll
    for (int32_t s = 0; s < 4; ++s) {
        ri[s] = 1.0f / sqrtf(mo[s] / float(D) + fn::rms_eps);
    }
    if (t < 4) {
        a.rinv[int64_t(r) * 4 + t] = ri[t];
    }
    float lv[3] = { 0.0f, 0.0f, 0.0f };
    float m     = 0.0f;
#pragma unroll
    for (int32_t i = 0; i < 3; ++i) {
        const int32_t j = t + 128 * i;
        if (j < J) {
            const int32_t base    = j < n_down ? 4 + j : 4 + 4 * n_down + (j - n_down);
            const int32_t sstride = j < n_down ? n_down : 4;
            float         z       = mo[base] * ri[0];
#pragma unroll
            for (int32_t s = 1; s < 4; ++s) {
                z = fmaf(mo[base + s * sstride], ri[s], z);
            }
            z = 0.25f * z;
            if (j < n_down) {
                lv[i]                          = z * sigm(z);
                a.low[int64_t(r) * n_down + j] = lv[i];
                m                              = fmaxf(m, fabsf(lv[i]));
            } else {
                a.inject[int64_t(r) * 4 + (j - n_down)] = 2.0f * sigm(z);
            }
        }
    }
    m = warp_max(m);
    if ((t & 31) == 0) {
        ms[t >> 5] = m;
    }
    __syncthreads();
    const int32_t e = range_exp(fmaxf(fmaxf(ms[0], ms[1]), fmaxf(ms[2], ms[3])));
    const float   f = pow2(e);
    if (t == 0) {
        sc.l_s[r] = pow2(-e);
    }
#pragma unroll
    for (int32_t i = 0; i < 3; ++i) {
        const int32_t j = t + 128 * i;
        if (j < n_down) {
            sc.l16[int64_t(r) * n_down + j] = __half_as_ushort(__float2half_rn(lv[i] * f));
        }
    }
}

// the down's epilogue (the ladder's; hct_down_kernel keeps its own lambda, the same arithmetic, so its compiled code
// is unchanged): the moments of stream s's low rows, scaled by the row's 2^-e and the coefficient row's
struct down_epi {
    float *       mom;
    const float * x_s;
    const float * down_s;
    int32_t       s;

    __device__ __forceinline__ void operator()(int32_t row, int32_t c0, const float (&v)[4]) const {
        const float   xs    = x_s[int64_t(row) * 4 + s];
        float *       mo    = mom + int64_t(row) * hcp_mom + 4 + n_down * s;
        const int32_t jj[4] = { c0, c0 + 1, c0 + 4, c0 + 5 };
#pragma unroll
        for (int32_t i = 0; i < 4; ++i) {
            mo[jj[i]] = v[i] * xs * __ldg(down_s + s * J + jj[i]);
        }
    }
};

// the up's epilogue: a lane's columns c0, c0 + 1, c0 + 4, c0 + 5 are one feature's streams 0..3, mixed into the
// feature's output
struct up_epi {
    const hcp_args &    a;
    const hct_weights & w;
    const hct_scr &     sc;

    __device__ __forceinline__ void operator()(int32_t row, int32_t c0, const float (&v)[4]) const {
        const int32_t f      = up_feature(c0);
        const float   ls     = sc.l_s[row];
        const int32_t col[4] = { c0, c0 + 1, c0 + 4, c0 + 5 };  // streams 0..3
        float         mixed  = 0.0f;
    #pragma unroll
        for (int32_t s = 0; s < 4; ++s) {
            const float g  = v[s] * ls * __ldg(w.up_s + col[s]);
            const float ri = a.rinv[int64_t(row) * 4 + s];
            const float gx = gamma_of<hcp_form::replicated>(a.w, s, f) * a.x[(int64_t(row) * 4 + s) * D + f];
            mixed          = fmaf(gx * ri, sigm(g), mixed);
        }
        mixed = 0.25f * mixed;
        if (a.mixed != nullptr) {
            a.mixed[int64_t(row) * a.ld_mixed + f] = mixed;
        }
        if (a.mixed16 != nullptr) {
            if (!(fabsf(mixed) <= 65504.0f) && a.err != nullptr) {
                atomicOr(a.err, 1u);
            }
            a.mixed16[int64_t(row) * a.ld_mixed16 + f] = __half_as_ushort(__float2half_rn(mixed));
        }
    }
};

// QFFL-PF1 (P3): 8-warp SM70 HC down (MI==4 -> 128x128x32, 8 warps, 32 KiB smem, 2 CTAs/SM @ 96 KiB carveout,
// halving activation HBM reads of sc.x16; MI==2 -> 64x64x32 for tiny <= 64-row chunks).
template <int32_t MODE = 0, int32_t MI = 4>
__global__ void __launch_bounds__(fn::tc::shape<MI == 4 ? 128 : 64, MI, 2>::threads, MI == 4 ? 2 : 4)
hct_down_kernel(const hcp_args a, const hct_weights w, const hct_scr sc) {
    constexpr int32_t BN = MI == 4 ? 128 : 64;
    using sh             = fn::tc::shape<BN, MI, 2>;
    extern __shared__ uint4 dn_sm[];
    const int32_t           s       = static_cast<int32_t>(blockIdx.z);
    const int32_t           tiles_n = static_cast<int32_t>(gridDim.x);
    const int32_t           tiles_m = static_cast<int32_t>(gridDim.y);
    int32_t                 tm = 0, tn = 0;
    fn::tc::swizzle_mn(tiles_m, tiles_n, tm, tn);
    fn::tc::problem p;
    p.a.a0      = sc.x16 + int64_t(s) * D;
    p.a.ld0     = 4 * D;
    p.a.k_split = D;
    if constexpr (MODE == 0) {
        p.b = w.down + int64_t(s) * J * D;
    }
    p.ldb  = D;
    p.rows = a.rows;
    p.n    = n_down;
    p.k    = D;
    const auto epi = [&](int32_t row, int32_t c0, const float (&v)[4]) {
        const float   xs    = sc.x_s[int64_t(row) * 4 + s];
        float *       mo    = a.mom + int64_t(row) * hcp_mom + 4 + n_down * s;
        const int32_t jj[4] = { c0, c0 + 1, c0 + 4, c0 + 5 };
#pragma unroll
        for (int32_t i = 0; i < 4; ++i) {
            mo[jj[i]] = v[i] * xs * __ldg(w.down_s + s * J + jj[i]);
        }
    };
    static_assert(n_down % BN == 0, "the low rows tile exactly");
    if constexpr (MODE == 0) {
        fn::tc::gemm_cta<BN, MI, 2>(p, tm * sh::rows, tn * BN, reinterpret_cast<uint8_t *>(dn_sm), epi);
    } else {
        down_loader<MODE == 2> bl;
        bl.w  = a.w;
        bl.ds = w.down_s;
        bl.s  = s;
        fn::tc::gemm_cta_b<BN, MI, 2>(p, tm * sh::rows, tn * BN, reinterpret_cast<uint8_t *>(dn_sm), epi, bl);
    }
}

// QFFL-PF1 (P3): 8-warp SM70 HC up (MI==4 -> 128x256x32, 8 warps, 48 KiB smem, 1 CTA/SM, ThreadblockSwizzle<8>;
// MI==2 -> 64x128x32 for <= 64-row chunks) with coalesced float4 S reads + smem gate transpose epilogue.
// Replaces the 8-byte/row scatter reads of S in up_epi with 100%-coalesced 128-bit float4 loads of S & gamma and
// coalesced uint2/float4 stores to mixed16/mixed while preserving bitwise-identical FMA & sigmoid arithmetic.
template <int32_t MODE = 0, int32_t MI = 4>
__global__ void __launch_bounds__(fn::tc::shape<MI == 4 ? 256 : 128, MI, 4>::threads, MI == 4 ? 1 : 2)
hct_up_kernel(const hcp_args a, const hct_weights w, const hct_scr sc) {
    constexpr int32_t BN     = MI == 4 ? 256 : 128;
    constexpr int32_t FEATS  = BN / 4;       // 64 (MI==4) or 32 (MI==2) contiguous features per CTA
    constexpr int32_t F4     = FEATS / 4;    // 16 or 8 float4s per row
    constexpr int32_t STRIDE = FEATS + 4;    // bank-conflict-free float4 stride
    using sh                 = fn::tc::shape<BN, MI, 4>;
    static_assert(NB % BN == 0, "the up's columns tile exactly");
    static_assert(32 * 4 * STRIDE * 4 <= sh::smem, "coalesced gate epilogue fits inside mainloop smem");
    extern __shared__ uint4 up_sm[];
    const int32_t           tiles_n = static_cast<int32_t>(gridDim.x);
    const int32_t           tiles_m = static_cast<int32_t>(gridDim.y);
    int32_t                 tm = 0, tn = 0;
    fn::tc::swizzle_mn(tiles_m, tiles_n, tm, tn);
    const int32_t row0  = tm * sh::rows;
    const int32_t col0  = tn * BN;
    const int32_t feat0 = col0 / 4;

    fn::tc::problem p;
    p.a.a0      = sc.l16;
    p.a.ld0     = n_down;
    p.a.k_split = n_down;
    p.b         = w.up;
    p.ldb       = n_down;
    p.rows      = a.rows;
    p.n         = NB;
    p.k         = n_down;

    float acc[MI * 4][8];
    if constexpr (MODE == 0) {
        fn::tc::gemm_cta_b_acc<BN, MI, 4>(p, row0, col0, reinterpret_cast<uint8_t *>(up_sm), fn::tc::b_plain{ p },
                                          acc);
    } else {
        up_loader<MODE == 2> bl;
        bl.w  = a.w;
        bl.us = w.up_s;
        fn::tc::gemm_cta_b_acc<BN, MI, 4>(p, row0, col0, reinterpret_cast<uint8_t *>(up_sm), bl, acc);
    }

    // Coalesced 32-row-slice epilogue reusing up_sm (mainloop already ended with __syncthreads())
    const int32_t tid    = static_cast<int32_t>(threadIdx.x);
    const int32_t warp   = tid >> 5, lane = tid & 31;
    const int32_t wm     = warp & 1, wn = warp >> 1;
    const int32_t q      = (lane >> 2) & 3;
    const int32_t lr     = ((lane & 16) ? 4 : 0) | (lane & 1);
    const int32_t cc     = 2 * ((lane >> 1) & 1);
    const int32_t f4     = tid & (F4 - 1);
    const int32_t r_base = tid / F4;  // 0..15 for both MI==4 (256/16) and MI==2 (128/8)
    float *       sig_sm = reinterpret_cast<float *>(up_sm);
    const int32_t f      = feat0 + 4 * f4;
    const int32_t h      = f / F;
    const int32_t ff     = f - h * F;

#pragma unroll
    for (int32_t mi = 0; mi < MI; ++mi) {
#pragma unroll
        for (int32_t rh = 0; rh < 2; ++rh) {
            const int32_t rl  = 16 * wm + 8 * (q & 1) + lr + 2 * rh;
            const int32_t row = row0 + 16 * MI * wm + 16 * mi + 8 * (q & 1) + lr + 2 * rh;
            if (row < a.rows) {
                const float ls = sc.l_s[row];
#pragma unroll
                for (int32_t ni = 0; ni < 4; ++ni) {
                    const int32_t c0     = col0 + 64 * wn + 16 * ni + 8 * (q >> 1) + cc;
                    const int32_t fl     = 16 * wn + 4 * ni + 2 * (q >> 1) + ((lane >> 1) & 1);
                    const float * t      = acc[4 * mi + ni];
                    const float   v[4]   = { t[2 * rh], t[2 * rh + 1], t[2 * rh + 4], t[2 * rh + 5] };
                    const int32_t col[4] = { c0, c0 + 1, c0 + 4, c0 + 5 };
#pragma unroll
                    for (int32_t s = 0; s < 4; ++s) {
                        sig_sm[(rl * 4 + s) * STRIDE + fl] = sigm(v[s] * ls * __ldg(w.up_s + col[s]));
                    }
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int32_t pp = 0; pp < 2; ++pp) {
            const int32_t rl  = r_base + 16 * pp;
            const int32_t row = row0 + 16 * MI * (rl >> 4) + 16 * mi + (rl & 15);
            if (row < a.rows) {
                const float4 ri4   = __ldg(reinterpret_cast<const float4 *>(a.rinv + int64_t(row) * 4));
                const float  ri[4] = { ri4.x, ri4.y, ri4.z, ri4.w };
                float        m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
#pragma unroll
                for (int32_t s = 0; s < 4; ++s) {
                    const float4 x4 = __ldg(reinterpret_cast<const float4 *>(a.x + (int64_t(row) * 4 + s) * D + f));
                    const float4 g4 = __ldg(reinterpret_cast<const float4 *>(half_of(a.w.gamma, h) + s * F + ff));
                    const float4 sg = *reinterpret_cast<const float4 *>(&sig_sm[(rl * 4 + s) * STRIDE + 4 * f4]);
                    m0              = fmaf((g4.x * x4.x) * ri[s], sg.x, m0);
                    m1              = fmaf((g4.y * x4.y) * ri[s], sg.y, m1);
                    m2              = fmaf((g4.z * x4.z) * ri[s], sg.z, m2);
                    m3              = fmaf((g4.w * x4.w) * ri[s], sg.w, m3);
                }
                m0 *= 0.25f;
                m1 *= 0.25f;
                m2 *= 0.25f;
                m3 *= 0.25f;
                if (a.mixed != nullptr) {
                    *reinterpret_cast<float4 *>(a.mixed + int64_t(row) * a.ld_mixed + f) = make_float4(m0, m1, m2, m3);
                }
                if (a.mixed16 != nullptr) {
                    if ((!(fabsf(m0) <= 65504.0f) || !(fabsf(m1) <= 65504.0f) || !(fabsf(m2) <= 65504.0f) ||
                         !(fabsf(m3) <= 65504.0f)) &&
                        a.err != nullptr) {
                        atomicOr(a.err, 1u);
                    }
                    *reinterpret_cast<uint2 *>(a.mixed16 + int64_t(row) * a.ld_mixed16 + f) =
                        make_uint2(pack2(m0, m1), pack2(m2, m3));
                }
            }
        }
        if (mi + 1 < MI) {
            __syncthreads();
        }
    }
}

// APF2: the ladder's tiles for the fused route's two products (fn/kernels/tc/tc_ladder.cuh), MODE 1 (BF16 halves)
// or 2 (Q8_0 halves), the same loaders, operands and epilogues as hct_down_kernel / hct_up_kernel. The down's four
// streams are one launch: grid y = stream x the column tiles over its 320 low rows (the last tile's columns past 320
// read zero and are not written); K 2,560. The up: grid y the column tiles of its 10,240; K 320. Split K over grid z.
template <int32_t MODE, int32_t BM, int32_t BN>
__global__ void __launch_bounds__(fn::tc::ltile<BM, BN>::threads) hcl_down_kernel(const hcp_args          a,
                                                                                  const hct_weights       w,
                                                                                  const hct_scr           sc,
                                                                                  const fn::tc::lsplit    ws,
                                                                                  const int32_t           splits) {
    static_assert(MODE == 1 || MODE == 2, "the fused route's loaders");
    extern __shared__ uint4 hl_sm[];
    constexpr int32_t       ct = (n_down + BN - 1) / BN;
    const int32_t           s  = static_cast<int32_t>(blockIdx.y) / ct;
    fn::tc::a_plain         al;
    al.a.a0      = sc.x16 + int64_t(s) * D;
    al.a.ld0     = 4 * D;
    al.a.k_split = D;
    al.rows      = a.rows;
    fn::tc::b_chunks<BN, fn::tc::ltile<BM, BN>::threads, down_loader<MODE == 2>> bl;
    bl.ch.w              = a.w;
    bl.ch.ds             = w.down_s;
    bl.ch.s              = s;
    const down_epi  e{ a.mom, sc.x_s, w.down_s, s };
    const auto      epi = [&](int32_t row, int32_t c0, const float (&v)[4]) {
        if (c0 < n_down) {  // n_down a multiple of 8: a lane's four columns are in or out together
            e(row, c0, v);
        }
    };
    fn::tc::lgemm<BM, BN>(a.rows, D, splits, ws, reinterpret_cast<uint8_t *>(hl_sm), al, bl, epi, ct);
}

template <int32_t MODE, int32_t BM, int32_t BN>
__global__ void __launch_bounds__(fn::tc::ltile<BM, BN>::threads) hcl_up_kernel(const hcp_args       a,
                                                                                const hct_weights    w,
                                                                                const hct_scr        sc,
                                                                                const fn::tc::lsplit ws,
                                                                                const int32_t        splits) {
    static_assert(MODE == 1 || MODE == 2, "the fused route's loaders");
    static_assert(NB % BN == 0, "the up's columns tile exactly");
    extern __shared__ uint4 hl_sm[];
    fn::tc::a_plain         al;
    al.a.a0      = sc.l16;
    al.a.ld0     = n_down;
    al.a.k_split = n_down;
    al.rows      = a.rows;
    fn::tc::b_chunks<BN, fn::tc::ltile<BM, BN>::threads, up_loader<MODE == 2>> bl;
    bl.ch.w            = a.w;
    bl.ch.us           = w.up_s;
    const up_epi epi{ a, w, sc };
    fn::tc::lgemm<BM, BN>(a.rows, n_down, splits, ws, reinterpret_cast<uint8_t *>(hl_sm), al, bl, epi);
}

bool al16(const void * p) {
    return p != nullptr && (reinterpret_cast<uintptr_t>(p) & 15u) == 0;
}

bool weights_ok(const hcp_weights & w) {
    if (w.form == hcp_form::replicated) {
        return al16(w.down[0]) && al16(w.down[1]) && al16(w.up[0]) && al16(w.up[1]) && w.gamma[0] != nullptr &&
               w.gamma[1] != nullptr;
    }
    return al16(w.q8_down) && al16(w.q8_up) && w.gamma_own != nullptr;
}

bool common_ok(const hcp_args & a, void * stream) {
    if (a.rows < 1 || a.rows > hcp_max_rows || !weights_ok(a.w) || !al16(a.x) || a.mom == nullptr ||
        stream == nullptr) {
        fprintf(stderr, "hcp: rejected (rows %d, or a null or misaligned pointer)\n", a.rows);
        return false;
    }
    return true;
}

}  // namespace

bool hcp_down(const hcp_args & a, void * stream) {
    if (!common_ok(a, stream)) {
        return false;
    }
    const dim3         grid(down_jt, 4, (a.rows + tile - 1) / tile);
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (a.w.form == hcp_form::replicated) {
        hcp_down_kernel<hcp_form::replicated><<<grid, 256, 0, s>>>(a);
    } else {
        hcp_down_kernel<hcp_form::split><<<grid, 256, 0, s>>>(a);
    }
    return cudaPeekAtLastError() == cudaSuccess;
}

bool hcp_mid(const hcp_args & a, void * stream) {
    if (!common_ok(a, stream) || a.low == nullptr || a.rinv == nullptr || a.inject == nullptr ||
        (a.w.form == hcp_form::split && a.mom_peer == nullptr) || (a.card != 0 && a.card != 1)) {
        fprintf(stderr, "hcp_mid: rejected\n");
        return false;
    }
    hcp_mid_kernel<<<a.rows, 128, 0, static_cast<cudaStream_t>(stream)>>>(a);
    return cudaPeekAtLastError() == cudaSuccess;
}

bool hcp_up(const hcp_args & a, void * stream) {
    if (!common_ok(a, stream) || !al16(a.low) || a.rinv == nullptr || a.mixed == nullptr) {
        fprintf(stderr, "hcp_up: rejected\n");
        return false;
    }
    const int32_t      nc = a.w.form == hcp_form::replicated ? D : F;
    const dim3         grid(nc / up_c, (a.rows + tile - 1) / tile);
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (a.w.form == hcp_form::replicated) {
        hcp_up_kernel<hcp_form::replicated><<<grid, 256, 0, s>>>(a);
    } else {
        hcp_up_kernel<hcp_form::split><<<grid, 256, 0, s>>>(a);
    }
    return cudaPeekAtLastError() == cudaSuccess;
}

int64_t hct_weight_bytes() {
    return al256(hct_down_elems * 2) + al256(int64_t(4) * J * 4) + al256(hct_up_elems * 2) + al256(int64_t(NB) * 4);
}

hct_weights hct_carve(uint8_t * region) {
    hct_weights w;
    int64_t     off = 0;
    w.down          = reinterpret_cast<uint16_t *>(region + off);
    off += al256(hct_down_elems * 2);
    w.down_s = reinterpret_cast<float *>(region + off);
    off += al256(int64_t(4) * J * 4);
    w.up = reinterpret_cast<uint16_t *>(region + off);
    off += al256(hct_up_elems * 2);
    w.up_s = reinterpret_cast<float *>(region + off);
    return w;
}

int64_t hct_scratch_bytes(int32_t rows) {
    return al256(int64_t(rows) * 4 * D * 2) + al256(int64_t(rows) * 4 * 4) + al256(int64_t(rows) * n_down * 2) +
           al256(int64_t(rows) * 4);
}

bool hct_convert(const hcp_weights & a, const hct_weights & w, void * stream) {
    if (a.form != hcp_form::replicated || !weights_ok(a) || !al16(w.down) || !al16(w.up) || w.down_s == nullptr ||
        w.up_s == nullptr || stream == nullptr) {
        fprintf(stderr, "hct_convert: rejected\n");
        return false;
    }
    if (a.q8) {
        hct_convert_q8_kernel<<<(cv_rows * 32 + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(a, w);
        return cudaPeekAtLastError() == cudaSuccess;
    }
    hct_convert_kernel<<<(cv_rows * 32 + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(a, w);
    return cudaPeekAtLastError() == cudaSuccess;
}

int64_t hct_scale_bytes() {
    return al256(int64_t(4) * J * 4) + al256(int64_t(NB) * 4);
}

hct_weights hct_carve_scales(uint8_t * region) {
    hct_weights w;
    w.down_s = reinterpret_cast<float *>(region);
    w.up_s   = reinterpret_cast<float *>(region + al256(int64_t(4) * J * 4));
    return w;
}

bool hct_scales(const hcp_weights & a, const hct_weights & w, void * stream) {
    if (a.form != hcp_form::replicated || !weights_ok(a) || w.down_s == nullptr || w.up_s == nullptr ||
        stream == nullptr) {
        fprintf(stderr, "hct_scales: rejected\n");
        return false;
    }
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    hct_weights        o;
    o.down_s = w.down_s;
    o.up_s   = w.up_s;
    if (a.q8) {
        hct_convert_q8_kernel<false><<<(cv_rows * 32 + 255) / 256, 256, 0, s>>>(a, o);
    } else {
        hct_convert_kernel<false><<<(cv_rows * 32 + 255) / 256, 256, 0, s>>>(a, o);
    }
    return cudaPeekAtLastError() == cudaSuccess;
}

namespace {

template <int32_t MODE> bool hct_attr_mode() {
    using dn4 = fn::tc::shape<128, 4, 2>;
    using up4 = fn::tc::shape<256, 4, 4>;
    return cudaFuncSetAttribute(hct_down_kernel<MODE, 4>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                cudaSharedmemCarveoutMaxShared) == cudaSuccess &&
           cudaFuncSetAttribute(hct_down_kernel<MODE, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, dn4::smem) ==
               cudaSuccess &&
           cudaFuncSetAttribute(hct_up_kernel<MODE, 4>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                cudaSharedmemCarveoutMaxShared) == cudaSuccess &&
           cudaFuncSetAttribute(hct_up_kernel<MODE, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, up4::smem) ==
               cudaSuccess;
}

bool hct_attr() {
    static std::atomic<uint32_t> done{ 0u };
    int                          dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) {
        return false;
    }
    const uint32_t bit = 1u << dev;
    if ((done.load(std::memory_order_acquire) & bit) != 0u) {
        return true;
    }
    if (!hct_attr_mode<0>() || !hct_attr_mode<1>() || !hct_attr_mode<2>()) {
        return false;
    }
    done.fetch_or(bit, std::memory_order_release);
    return true;
}

template <int32_t MODE, int32_t MI>
void launch_down(const hcp_args & a, const hct_weights & w, const hct_scr & sc, cudaStream_t s) {
    (void) hct_attr();
    constexpr int32_t BN = MI == 4 ? 128 : 64;
    using dn             = fn::tc::shape<BN, MI, 2>;
    const uint32_t rows  = static_cast<uint32_t>(a.rows);
    hct_down_kernel<MODE, MI>
        <<<dim3(n_down / BN, (rows + dn::rows - 1) / dn::rows, 4), dn::threads, dn::smem, s>>>(a, w, sc);
}

template <int32_t MODE, int32_t MI>
void launch_up(const hcp_args & a, const hct_weights & w, const hct_scr & sc, cudaStream_t s) {
    (void) hct_attr();
    constexpr int32_t BN = MI == 4 ? 256 : 128;
    using up             = fn::tc::shape<BN, MI, 4>;
    const uint32_t rows  = static_cast<uint32_t>(a.rows);
    hct_up_kernel<MODE, MI><<<dim3(NB / BN, (rows + up::rows - 1) / up::rows), up::threads, up::smem, s>>>(a, w, sc);
}

template <int32_t MODE, int32_t MI>
void launch_mix(const hcp_args & a, const hct_combine & cb, const hct_weights & w, const hct_scr & sc, cudaStream_t s) {
    const uint32_t rows = static_cast<uint32_t>(a.rows);
    hct_split_kernel<MODE><<<dim3((rows + 1) / 2, 4), 256, 0, s>>>(a, sc, cb, w);
    launch_down<MODE, MI>(a, w, sc, s);
    hct_mid_kernel<<<rows, 128, 0, s>>>(a, sc);
    launch_up<MODE, MI>(a, w, sc, s);
}

// APF2: the ladder's products. hcl_with(t, product, run): run(kernel, ltile, column tiles of the launch's grid y)
template <int32_t MODE, typename Fn> bool hcl_with(int32_t t, int32_t product, Fn && run) {
    return fn::tc::lad_with_tile(t, [&](auto sh) {
        using T = decltype(sh);
        if (product == 0) {
            return run(hcl_down_kernel<MODE, T::bm, T::bn>, sh, 4 * ((n_down + T::bn - 1) / T::bn));
        }
        return run(hcl_up_kernel<MODE, T::bm, T::bn>, sh, NB / T::bn);
    });
}

int32_t hcl_k(int32_t product) {
    return product == 0 ? D : n_down;
}

// whether product's tile t and splits launch at a's rows in ws
bool hcl_fits(int32_t product, int32_t rows, int32_t t, int32_t splits, const fn::tc::lad_ws & ws) {
    if (t < 0 || t >= fn::tc::lad_n_tiles || splits < 1 || splits > fn::tc::lad_max_splits ||
        splits > hcl_k(product) / fn::tc::bk) {
        return false;
    }
    const fn::tc::lad_tile & tl = fn::tc::lad_tiles[t];
    return fn::tc::lad_ws_fits(ws, hcl_tile_count(product, rows, t), splits, tl.bm, tl.bn);
}

template <int32_t MODE>
bool hcl_launch(const hcp_args &       a,
                const hct_weights &    w,
                const hct_scr &        sc,
                int32_t                product,
                int32_t                t,
                int32_t                splits,
                const fn::tc::lad_ws & ws,
                cudaStream_t           s) {
    return hcl_with<MODE>(t, product, [&](auto kern, auto sh, int32_t ny) {
        using T = decltype(sh);
        const dim3 grid((a.rows + T::bm - 1) / T::bm, ny, splits);
        kern<<<grid, T::threads, T::smem, s>>>(a, w, sc, fn::tc::lsplit{ ws.part, ws.count }, splits);
        return true;
    });
}

template <int32_t MODE>
void launch_mix_ladder(const hcp_args &       a,
                       const hct_combine &    cb,
                       const hct_weights &    w,
                       const hct_scr &        sc,
                       const hct_route &      r,
                       const fn::tc::lad_ws & ws,
                       cudaStream_t           s) {
    const uint32_t rows = static_cast<uint32_t>(a.rows);
    const bool     tiny = a.rows <= hct_small_rows;
    hct_split_kernel<MODE><<<dim3((rows + 1) / 2, 4), 256, 0, s>>>(a, sc, cb, w);
    if (r.down_tile < 0) {
        tiny ? launch_down<MODE, 2>(a, w, sc, s) : launch_down<MODE, 4>(a, w, sc, s);
    } else {
        hcl_launch<MODE>(a, w, sc, 0, r.down_tile, r.down_splits, ws, s);
    }
    hct_mid_kernel<<<rows, 128, 0, s>>>(a, sc);
    if (r.up_tile < 0) {
        tiny ? launch_up<MODE, 2>(a, w, sc, s) : launch_up<MODE, 4>(a, w, sc, s);
    } else {
        hcl_launch<MODE>(a, w, sc, 1, r.up_tile, r.up_splits, ws, s);
    }
}

bool mix_ok(const hcp_args & a, const hct_combine & cb, uint8_t * scratch, void * stream) {
    return common_ok(a, stream) && a.w.form == hcp_form::replicated && scratch != nullptr &&
           (reinterpret_cast<uintptr_t>(scratch) & 255u) == 0 && al16(a.low) && a.rinv != nullptr &&
           a.inject != nullptr && (a.mixed != nullptr || a.mixed16 != nullptr) &&
           (cb.own == nullptr || ((cb.card == 0 || cb.card == 1) && al16(cb.own) && al16(cb.peer) &&
                                  cb.inject != nullptr && cb.streams == a.x && a.err != nullptr));
}

}  // namespace

bool hct_mix(const hcp_args & a, const hct_combine & cb, const hct_weights & w, uint8_t * scratch, void * stream) {
    if (!mix_ok(a, cb, scratch, stream) || !al16(w.down) || !al16(w.up)) {
        fprintf(stderr, "hct_mix: rejected\n");
        return false;
    }
    launch_mix<0, 4>(a, cb, w, carve_scr(scratch, a.rows), static_cast<cudaStream_t>(stream));
    return cudaPeekAtLastError() == cudaSuccess;
}

bool hct_mix_fused(const hcp_args &    a,
                   const hct_combine & cb,
                   const hct_weights & scales,
                   uint8_t *           scratch,
                   void *              stream) {
    if (!mix_ok(a, cb, scratch, stream) || scales.down_s == nullptr || scales.up_s == nullptr) {
        fprintf(stderr, "hct_mix_fused: rejected\n");
        return false;
    }
    hct_weights w;
    w.down_s                = scales.down_s;
    w.up_s                  = scales.up_s;
    const hct_scr      sc   = carve_scr(scratch, a.rows);
    const cudaStream_t s    = static_cast<cudaStream_t>(stream);
    const bool         tiny = a.rows <= hct_small_rows;
    if (a.w.q8) {
        tiny ? launch_mix<2, 2>(a, cb, w, sc, s) : launch_mix<2, 4>(a, cb, w, sc, s);
    } else {
        tiny ? launch_mix<1, 2>(a, cb, w, sc, s) : launch_mix<1, 4>(a, cb, w, sc, s);
    }
    return cudaPeekAtLastError() == cudaSuccess;
}

int32_t hcl_tile_count(int32_t product, int32_t rows, int32_t t) {
    if (t < 0 || t >= fn::tc::lad_n_tiles || rows < 1 || (product != 0 && product != 1)) {
        return 0;
    }
    const fn::tc::lad_tile & tl = fn::tc::lad_tiles[t];
    const int32_t            ny = product == 0 ? 4 * ((n_down + tl.bn - 1) / tl.bn) : NB / tl.bn;
    return (rows + tl.bm - 1) / tl.bm * ny;
}

bool hct_mix_ladder(const hcp_args &       a,
                    const hct_combine &    cb,
                    const hct_weights &    scales,
                    uint8_t *              scratch,
                    const hct_route &      r,
                    const fn::tc::lad_ws & ws,
                    void *                 stream) {
    const bool dn_ok = r.down_tile < 0 ? r.down_splits == 1 : hcl_fits(0, a.rows, r.down_tile, r.down_splits, ws);
    const bool up_ok = r.up_tile < 0 ? r.up_splits == 1 : hcl_fits(1, a.rows, r.up_tile, r.up_splits, ws);
    if (!mix_ok(a, cb, scratch, stream) || scales.down_s == nullptr || scales.up_s == nullptr || !dn_ok || !up_ok) {
        fprintf(stderr, "hct_mix_ladder: rejected (hct_mix_fused's checks, a tile, a split count or the workspace)\n");
        return false;
    }
    hct_weights w;
    w.down_s                = scales.down_s;
    w.up_s                  = scales.up_s;
    const hct_scr      sc   = carve_scr(scratch, a.rows);
    const cudaStream_t s    = static_cast<cudaStream_t>(stream);
    if (a.w.q8) {
        launch_mix_ladder<2>(a, cb, w, sc, r, ws, s);
    } else {
        launch_mix_ladder<1>(a, cb, w, sc, r, ws, s);
    }
    return cudaPeekAtLastError() == cudaSuccess;
}

namespace {

template <int32_t MODE> bool hcl_attr_mode() {
    for (int32_t t = 0; t < fn::tc::lad_n_tiles; ++t) {
        for (int32_t product = 0; product < 2; ++product) {
            const bool ok = hcl_with<MODE>(t, product, [](auto kern, auto sh, int32_t) {
                return cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            decltype(sh)::smem) == cudaSuccess;
            });
            if (!ok) {
                return false;
            }
        }
    }
    return true;
}

}  // namespace

bool hcl_attributes() {
    return hct_attr() && hcl_attr_mode<1>() && hcl_attr_mode<2>();
}

bool hcl_resources(bool q8, int32_t product, int32_t t, fn::tc::lad_resources & r) {
    const auto get = [&](auto kern, auto sh, int32_t) {
        using T               = decltype(sh);
        cudaFuncAttributes at = {};
        int32_t            n  = 0;
        if (cudaFuncGetAttributes(&at, kern) != cudaSuccess ||
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kern, T::threads, T::smem) != cudaSuccess) {
            return false;
        }
        r.regs         = at.numRegs;
        r.local_bytes  = static_cast<int32_t>(at.localSizeBytes);
        r.shared_bytes = static_cast<int32_t>(at.sharedSizeBytes) + T::smem;
        r.ctas_per_sm  = n;
        return true;
    };
    if (product != 0 && product != 1) {
        return false;
    }
    return q8 ? hcl_with<2>(t, product, get) : hcl_with<1>(t, product, get);
}

bool hcp_kernel_resources(int32_t which, hcp_resources & r) {
    cudaFuncAttributes at = {};
    cudaError_t        e  = cudaErrorInvalidValue;
    switch (which) {
        case 0:
            e = cudaFuncGetAttributes(&at, hcp_down_kernel<hcp_form::replicated>);
            break;
        case 1:
            e = cudaFuncGetAttributes(&at, hcp_down_kernel<hcp_form::split>);
            break;
        case 2:
            e = cudaFuncGetAttributes(&at, hcp_mid_kernel);
            break;
        case 3:
            e = cudaFuncGetAttributes(&at, hcp_up_kernel<hcp_form::replicated>);
            break;
        case 4:
            e = cudaFuncGetAttributes(&at, hcp_up_kernel<hcp_form::split>);
            break;
        case 5:
            e = cudaFuncGetAttributes(&at, hct_split_kernel<0>);
            break;
        case 6:
            e = cudaFuncGetAttributes(&at, hct_down_kernel<0, 4>);
            break;
        case 7:
            e = cudaFuncGetAttributes(&at, hct_mid_kernel);
            break;
        case 8:
            e = cudaFuncGetAttributes(&at, hct_up_kernel<0, 4>);
            break;
        case 9:
            e = cudaFuncGetAttributes(&at, hct_convert_kernel<true>);
            break;
        case 10:
            e = cudaFuncGetAttributes(&at, hct_split_kernel<1>);
            break;
        case 11:
            e = cudaFuncGetAttributes(&at, hct_split_kernel<2>);
            break;
        case 12:
            e = cudaFuncGetAttributes(&at, hct_down_kernel<1, 4>);
            break;
        case 13:
            e = cudaFuncGetAttributes(&at, hct_down_kernel<2, 4>);
            break;
        case 14:
            e = cudaFuncGetAttributes(&at, hct_down_kernel<2, 2>);
            break;
        case 15:
            e = cudaFuncGetAttributes(&at, hct_up_kernel<1, 4>);
            break;
        case 16:
            e = cudaFuncGetAttributes(&at, hct_up_kernel<2, 4>);
            break;
        case 17:
            e = cudaFuncGetAttributes(&at, hct_up_kernel<2, 2>);
            break;
        default:
            break;
    }
    if (e != cudaSuccess) {
        return false;
    }
    r.regs         = at.numRegs;
    r.local_bytes  = static_cast<int32_t>(at.localSizeBytes);
    r.shared_bytes = static_cast<int32_t>(at.sharedSizeBytes);
    return true;
}

}  // namespace fn::hc
