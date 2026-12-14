#include "fn/kernels/dense/iq3s.cuh"
#include "fn/kernels/embed/embed.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

namespace fn::embed {
namespace {

constexpr int32_t n_full      = 2 * n_own;
constexpr int32_t grid_words  = 512;
constexpr int32_t row_threads = n_super * 4;  // a thread a superblock quarter (64 values)

__device__ __forceinline__ uint32_t ld16(const uint8_t * p) {
    return __ldg(reinterpret_cast<const unsigned short *>(p));
}

__device__ __forceinline__ uint32_t ld32u(const uint8_t * p) {
    return ld16(p) | (ld16(p + 2) << 16);
}

// block b: row b; thread t: superblock t / 4, quarter t % 4 (embed_kernel's decode, unchanged)
__global__ void __launch_bounds__(row_threads) embed_rows_kernel(const rows_args a) {
    __shared__ uint32_t grid[grid_words];
    const int32_t       b = static_cast<int32_t>(blockIdx.x);
    const int32_t       t = static_cast<int32_t>(threadIdx.x);
    for (int32_t i = t; i < grid_words; i += row_threads) {
        grid[i] = __ldg(reinterpret_cast<const uint32_t *>(a.grids) + i);
    }
    const int32_t id = __ldg(a.tok + b);
    __syncthreads();
    if (id < 0 || id >= n_vocab) {
        if (t == 0) {
            atomicOr(a.err, err_token);
        }
        return;
    }
    const int32_t           sb = t / 4, q = t % 4;
    const uint8_t *         blk = a.table + int64_t(id) * row_bytes + sb * super_bytes;
    fn::dense::iq3s_quarter v;
    v.qs = make_uint4(ld32u(blk + 2 + 16 * q), ld32u(blk + 6 + 16 * q), ld32u(blk + 10 + 16 * q),
                      ld32u(blk + 14 + 16 * q));
    v.sg = make_uint2(ld32u(blk + 74 + 8 * q), ld32u(blk + 78 + 8 * q));
    v.qh = ld16(blk + 66 + 2 * q);
    v.sc = __ldg(blk + 106 + q);
    v.d  = ld16(blk);
    uint32_t w[16];
    float    f0 = 0.0f, f1 = 0.0f;
    fn::dense::iq3s_decode(v, grid, w, f0, f1);
    const int32_t c0 = sb * 256 + 64 * q;  // in the card's half
    const int32_t cf = a.card * n_own + c0;
#pragma unroll
    for (int32_t k = 0; k < 16; ++k) {
        const float    f = k < 8 ? f0 : f1;
        const uint32_t x = w[k];
        float4         o;
        o.x = f * static_cast<float>(static_cast<int8_t>(x & 0xffu));
        o.y = f * static_cast<float>(static_cast<int8_t>((x >> 8) & 0xffu));
        o.z = f * static_cast<float>(static_cast<int8_t>((x >> 16) & 0xffu));
        o.w = f * static_cast<float>(static_cast<int8_t>(x >> 24));
        reinterpret_cast<float4 *>(a.own + int64_t(b) * n_own + c0)[k]   = o;
        reinterpret_cast<float4 *>(a.full + int64_t(b) * n_full + cf)[k] = o;
#pragma unroll
        for (int32_t s = 0; s < n_stream; ++s) {
            reinterpret_cast<float4 *>(a.streams + (int64_t(b) * n_stream + s) * n_full + cf)[k] = o;
        }
    }
}

// TTTS2: the Q8_0 table; block b: row b, thread t: features 64 t .. 64 t + 63 (two blocks), each d * q
__global__ void __launch_bounds__(row_threads) embed_rows_q8_kernel(const rows_args a) {
    const int32_t b  = static_cast<int32_t>(blockIdx.x);
    const int32_t t  = static_cast<int32_t>(threadIdx.x);
    const int32_t id = __ldg(a.tok + b);
    if (id < 0 || id >= n_vocab) {
        if (t == 0) {
            atomicOr(a.err, err_token);
        }
        return;
    }
    const int32_t c0 = 64 * t;
    const int32_t cf = a.card * n_own + c0;
#pragma unroll
    for (int32_t h = 0; h < 2; ++h) {
        const uint8_t * blk = a.table + int64_t(id) * q8_row_bytes + (2 * t + h) * 34;
        const float     d   = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blk))));
#pragma unroll
        for (int32_t k = 0; k < 8; ++k) {
            const uint32_t x = ld32u(blk + 2 + 4 * k);
            float4         o;
            o.x             = d * static_cast<float>(static_cast<int8_t>(x & 0xffu));
            o.y             = d * static_cast<float>(static_cast<int8_t>((x >> 8) & 0xffu));
            o.z             = d * static_cast<float>(static_cast<int8_t>((x >> 16) & 0xffu));
            o.w             = d * static_cast<float>(static_cast<int8_t>(x >> 24));
            const int32_t j = 8 * h + k;
            reinterpret_cast<float4 *>(a.own + int64_t(b) * n_own + c0)[j]   = o;
            reinterpret_cast<float4 *>(a.full + int64_t(b) * n_full + cf)[j] = o;
#pragma unroll
            for (int32_t s = 0; s < n_stream; ++s) {
                reinterpret_cast<float4 *>(a.streams + (int64_t(b) * n_stream + s) * n_full + cf)[j] = o;
            }
        }
    }
}

// Q4-35B: the IQ4_NL table; block b: row b, thread t: features 64 t .. 64 t + 63 (two blocks)
__global__ void __launch_bounds__(row_threads) embed_rows_iq4_nl_kernel(const rows_args a) {
    static constexpr int8_t kv[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
    const int32_t b  = static_cast<int32_t>(blockIdx.x);
    const int32_t t  = static_cast<int32_t>(threadIdx.x);
    const int32_t id = __ldg(a.tok + b);
    if (id < 0 || id >= n_vocab) {
        if (t == 0) {
            atomicOr(a.err, err_token);
        }
        return;
    }
    const int32_t c0 = 64 * t;
    const int32_t cf = a.card * n_own + c0;
#pragma unroll
    for (int32_t h = 0; h < 2; ++h) {
        const uint8_t * blk = a.table + int64_t(id) * iq4_nl_row_bytes + (2 * t + h) * 18;
        const float     d   = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blk))));
#pragma unroll
        for (int32_t k = 0; k < 4; ++k) {
            const uint32_t x = ld32u(blk + 2 + 4 * k);
            float4         lo, hi;
            lo.x = d * static_cast<float>(kv[x & 0xfu]);
            hi.x = d * static_cast<float>(kv[(x >> 4) & 0xfu]);
            lo.y = d * static_cast<float>(kv[(x >> 8) & 0xfu]);
            hi.y = d * static_cast<float>(kv[(x >> 12) & 0xfu]);
            lo.z = d * static_cast<float>(kv[(x >> 16) & 0xfu]);
            hi.z = d * static_cast<float>(kv[(x >> 20) & 0xfu]);
            lo.w = d * static_cast<float>(kv[(x >> 24) & 0xfu]);
            hi.w = d * static_cast<float>(kv[(x >> 28) & 0xfu]);
            const int32_t jlo = 8 * h + k;
            const int32_t jhi = 8 * h + 4 + k;
            reinterpret_cast<float4 *>(a.own + int64_t(b) * n_own + c0)[jlo]   = lo;
            reinterpret_cast<float4 *>(a.full + int64_t(b) * n_full + cf)[jlo] = lo;
            reinterpret_cast<float4 *>(a.own + int64_t(b) * n_own + c0)[jhi]   = hi;
            reinterpret_cast<float4 *>(a.full + int64_t(b) * n_full + cf)[jhi] = hi;
#pragma unroll
            for (int32_t s = 0; s < n_stream; ++s) {
                reinterpret_cast<float4 *>(a.streams + (int64_t(b) * n_stream + s) * n_full + cf)[jlo] = lo;
                reinterpret_cast<float4 *>(a.streams + (int64_t(b) * n_stream + s) * n_full + cf)[jhi] = hi;
            }
        }
    }
}

// QFFL-GSQ: the BF16 table; block b: row b, thread t: features 64 t .. 64 t + 63
__global__ void __launch_bounds__(row_threads) embed_rows_bf16_kernel(const rows_args a) {
    const int32_t b  = static_cast<int32_t>(blockIdx.x);
    const int32_t t  = static_cast<int32_t>(threadIdx.x);
    const int32_t id = __ldg(a.tok + b);
    if (id < 0 || id >= n_vocab) {
        if (t == 0) {
            atomicOr(a.err, err_token);
        }
        return;
    }
    const int32_t c0  = 64 * t;
    const int32_t cf  = a.card * n_own + c0;
    const uint4 * src = reinterpret_cast<const uint4 *>(a.table + int64_t(id) * bf16_row_bytes + c0 * 2);
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
        const uint4  v  = __ldg(src + k);
        const float4 o0 = make_float4(__uint_as_float((v.x & 0xffffu) << 16), __uint_as_float(v.x & 0xffff0000u),
                                      __uint_as_float((v.y & 0xffffu) << 16), __uint_as_float(v.y & 0xffff0000u));
        const float4 o1 = make_float4(__uint_as_float((v.z & 0xffffu) << 16), __uint_as_float(v.z & 0xffff0000u),
                                      __uint_as_float((v.w & 0xffffu) << 16), __uint_as_float(v.w & 0xffff0000u));
        reinterpret_cast<float4 *>(a.own + int64_t(b) * n_own + c0)[2 * k]       = o0;
        reinterpret_cast<float4 *>(a.own + int64_t(b) * n_own + c0)[2 * k + 1]   = o1;
        reinterpret_cast<float4 *>(a.full + int64_t(b) * n_full + cf)[2 * k]     = o0;
        reinterpret_cast<float4 *>(a.full + int64_t(b) * n_full + cf)[2 * k + 1] = o1;
#pragma unroll
        for (int32_t s = 0; s < n_stream; ++s) {
            reinterpret_cast<float4 *>(a.streams + (int64_t(b) * n_stream + s) * n_full + cf)[2 * k]     = o0;
            reinterpret_cast<float4 *>(a.streams + (int64_t(b) * n_stream + s) * n_full + cf)[2 * k + 1] = o1;
        }
    }
}

// a thread a float4 of the peer's half
__global__ void embed_join_kernel(const rows_args a, const float * peer) {
    const int64_t     i  = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    constexpr int32_t q4 = n_own / 4;
    if (i >= int64_t(a.rows) * q4) {
        return;
    }
    const int64_t b = i / q4, c4 = i % q4;
    const int32_t id = __ldg(a.tok + b);
    if (id < 0 || id >= n_vocab) {
        return;  // embed_rows flagged it
    }
    const float4  o  = __ldg(reinterpret_cast<const float4 *>(peer + b * n_own) + c4);
    const int64_t cf = int64_t(1 - a.card) * n_own + 4 * c4;
    *reinterpret_cast<float4 *>(a.full + b * n_full + cf) = o;
#pragma unroll
    for (int32_t s = 0; s < n_stream; ++s) {
        *reinterpret_cast<float4 *>(a.streams + (b * n_stream + s) * n_full + cf) = o;
    }
}

// VIS1: a thread a float4 of a supplied row's card half
__global__ void embed_supply_kernel(const supply_args a) {
    const int64_t     i  = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    constexpr int32_t q4 = n_own / 4;
    if (i >= int64_t(a.n) * q4) {
        return;
    }
    const int64_t r = i / q4, c4 = i % q4, b = a.row0 + r;
    const float4  o  = __ldg(reinterpret_cast<const float4 *>(a.src + r * n_own) + c4);
    const int64_t cf = int64_t(a.card) * n_own + 4 * c4;
    *reinterpret_cast<float4 *>(a.own + b * n_own + 4 * c4) = o;
    *reinterpret_cast<float4 *>(a.full + b * n_full + cf)   = o;
#pragma unroll
    for (int32_t s = 0; s < n_stream; ++s) {
        *reinterpret_cast<float4 *>(a.streams + (b * n_stream + s) * n_full + cf) = o;
    }
}

bool al16(const void * p) {
    return p != nullptr && reinterpret_cast<uintptr_t>(p) % 16 == 0;
}

bool rows_ok(const rows_args & a, void * stream) {
    const int32_t n_mode = (a.q8 ? 1 : 0) + (a.iq4_nl ? 1 : 0) + (a.bf16 ? 1 : 0);
    if (a.rows < 1 || a.rows > prompt_max_rows || a.table == nullptr || (n_mode == 0 && !al16(a.grids)) ||
        n_mode > 1 || (a.bf16 && !al16(a.table)) || a.tok == nullptr || !al16(a.own) || !al16(a.full) ||
        !al16(a.streams) || a.err == nullptr || (a.card != 0 && a.card != 1) || stream == nullptr) {
        fprintf(stderr, "embed_rows: rejected (rows %d, card %d, or a null or misaligned pointer)\n", a.rows, a.card);
        return false;
    }
    return true;
}

}  // namespace

bool embed_rows(const rows_args & a, void * stream) {
    if (!rows_ok(a, stream)) {
        return false;
    }
    if (a.bf16) {
        embed_rows_bf16_kernel<<<a.rows, row_threads, 0, static_cast<cudaStream_t>(stream)>>>(a);
        return cudaPeekAtLastError() == cudaSuccess;
    }
    if (a.q8) {
        embed_rows_q8_kernel<<<a.rows, row_threads, 0, static_cast<cudaStream_t>(stream)>>>(a);
        return cudaPeekAtLastError() == cudaSuccess;
    }
    if (a.iq4_nl) {
        embed_rows_iq4_nl_kernel<<<a.rows, row_threads, 0, static_cast<cudaStream_t>(stream)>>>(a);
        return cudaPeekAtLastError() == cudaSuccess;
    }
    embed_rows_kernel<<<a.rows, row_threads, 0, static_cast<cudaStream_t>(stream)>>>(a);
    return cudaPeekAtLastError() == cudaSuccess;
}

bool embed_supply(const supply_args & a, void * stream) {
    if (a.n < 1 || a.row0 < 0 || a.rows > prompt_max_rows || int64_t(a.row0) + a.n > a.rows || !al16(a.src) ||
        !al16(a.own) || !al16(a.full) || !al16(a.streams) || (a.card != 0 && a.card != 1) || stream == nullptr) {
        fprintf(stderr, "embed_supply: rejected (rows %d .. %d of %d, card %d, or a null or misaligned pointer)\n",
                a.row0, a.row0 + a.n, a.rows, a.card);
        return false;
    }
    const int64_t n = int64_t(a.n) * (n_own / 4);
    embed_supply_kernel<<<static_cast<uint32_t>((n + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(a);
    return cudaPeekAtLastError() == cudaSuccess;
}

bool embed_join(const rows_args & a, const float * peer, void * stream) {
    if (!rows_ok(a, stream) || !al16(peer)) {
        return false;
    }
    const int64_t n = int64_t(a.rows) * (n_own / 4);
    embed_join_kernel<<<static_cast<uint32_t>((n + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(a, peer);
    return cudaPeekAtLastError() == cudaSuccess;
}

}  // namespace fn::embed
