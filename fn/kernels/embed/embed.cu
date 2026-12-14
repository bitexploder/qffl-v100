#include "fn/kernels/dense/iq3s.cuh"
#include "fn/kernels/embed/embed.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

namespace fn::embed {
namespace {

constexpr int32_t n_quarter = 4;                              // 64-weight quarters of a superblock
constexpr int32_t n_threads = n_stream * n_super * n_quarter; // 80
constexpr int32_t grid_words = 512;                           // iq3s_grid
static_assert(n_super * 256 == n_own, "a card's row is whole superblocks");

bool al16(const void * p) {
    return p != nullptr && reinterpret_cast<uintptr_t>(p) % 16 == 0;
}

// a 2-byte aligned 16-bit load through the read-only path (the GGUF superblocks are only 2-byte aligned)
__device__ __forceinline__ uint32_t ld16(const uint8_t * p) {
    return __ldg(reinterpret_cast<const unsigned short *>(p));
}
__device__ __forceinline__ uint32_t ld32u(const uint8_t * p) { // two 16-bit loads, little-endian
    return ld16(p) | (ld16(p + 2) << 16);
}

// block b: row b. thread t: stream t / 20, superblock (t % 20) / 4, quarter t % 4, so consecutive lanes write
// consecutive 256-byte runs of a stream
__global__ void __launch_bounds__(n_threads)
embed_kernel(const uint8_t * __restrict__ table, const uint32_t * __restrict__ grids, const int32_t * __restrict__ tok,
             float * __restrict__ hres, float * __restrict__ hpost, float * __restrict__ hx, uint32_t * err) {
    __shared__ uint32_t grid[grid_words];
    const int32_t b = blockIdx.x;
    const int32_t t = threadIdx.x;
    for (int32_t i = t; i < grid_words; i += n_threads) {
        grid[i] = __ldg(grids + i);
    }
    const int32_t id = __ldg(tok + b);
    __syncthreads();
    if (id < 0 || id >= n_vocab) {
        if (t == 0) {
            atomicOr(err, err_token);
        }
        return;
    }
    const int32_t s = t / (n_super * n_quarter);
    const int32_t sb = (t % (n_super * n_quarter)) / n_quarter;
    const int32_t q = t % n_quarter;
    const uint8_t * blk = table + int64_t(id) * row_bytes + sb * super_bytes;

    fn::dense::iq3s_quarter v;
    v.qs = make_uint4(ld32u(blk + 2 + 16 * q), ld32u(blk + 6 + 16 * q), ld32u(blk + 10 + 16 * q),
                      ld32u(blk + 14 + 16 * q));
    v.sg = make_uint2(ld32u(blk + 74 + 8 * q), ld32u(blk + 78 + 8 * q));
    v.qh = ld16(blk + 66 + 2 * q);
    v.sc = __ldg(blk + 106 + q);
    v.d = ld16(blk);
    uint32_t w[16];
    float f0 = 0.0f, f1 = 0.0f;
    fn::dense::iq3s_decode(v, grid, w, f0, f1);

    float * out = hres + (int64_t(b) * n_stream + s) * n_own + sb * 256 + 64 * q;
#pragma unroll
    for (int32_t k = 0; k < 16; ++k) {
        const float f = k < 8 ? f0 : f1; // w[4c + i]: c < 2 is sub-block 2q
        const uint32_t x = w[k];
        float4 o;
        o.x = f * static_cast<float>(static_cast<int8_t>(x & 0xffu));
        o.y = f * static_cast<float>(static_cast<int8_t>((x >> 8) & 0xffu));
        o.z = f * static_cast<float>(static_cast<int8_t>((x >> 16) & 0xffu));
        o.w = f * static_cast<float>(static_cast<int8_t>(x >> 24));
        reinterpret_cast<float4 *>(out)[k] = o;
    }
    // the zero terms of the boundary: hx 320 float4 a row (4 a thread), hpost one float4
    const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int32_t k = 0; k < n_own / 4 / n_threads; ++k) {
        reinterpret_cast<float4 *>(hx + int64_t(b) * n_own)[t + k * n_threads] = z;
    }
    if (t == 0) {
        reinterpret_cast<float4 *>(hpost)[b] = z;
    }
}

// TTTS2: the Q8_0 table. Block b: row b; thread t: stream t / 20, features 64 (t % 20) .. +63 (two blocks)
__global__ void __launch_bounds__(n_threads) embed_q8_kernel(const uint8_t * __restrict__ table,
                                                             const int32_t * __restrict__ tok,
                                                             float * __restrict__ hres,
                                                             float * __restrict__ hpost,
                                                             float * __restrict__ hx,
                                                             uint32_t * err) {
    const int32_t b  = blockIdx.x;
    const int32_t t  = threadIdx.x;
    const int32_t id = __ldg(tok + b);
    if (id < 0 || id >= n_vocab) {
        if (t == 0) {
            atomicOr(err, err_token);
        }
        return;
    }
    const int32_t s   = t / (n_super * n_quarter);
    const int32_t c   = t % (n_super * n_quarter);
    float *       out = hres + (int64_t(b) * n_stream + s) * n_own + 64 * c;
#pragma unroll
    for (int32_t h = 0; h < 2; ++h) {
        const uint8_t * blk = table + int64_t(id) * q8_row_bytes + (2 * c + h) * 34;
        const float     d   = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blk))));
#pragma unroll
        for (int32_t k = 0; k < 8; ++k) {
            const uint32_t x = ld32u(blk + 2 + 4 * k);
            float4         o;
            o.x                                        = d * static_cast<float>(static_cast<int8_t>(x & 0xffu));
            o.y                                        = d * static_cast<float>(static_cast<int8_t>((x >> 8) & 0xffu));
            o.z                                        = d * static_cast<float>(static_cast<int8_t>((x >> 16) & 0xffu));
            o.w                                        = d * static_cast<float>(static_cast<int8_t>(x >> 24));
            reinterpret_cast<float4 *>(out)[8 * h + k] = o;
        }
    }
    const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int32_t k = 0; k < n_own / 4 / n_threads; ++k) {
        reinterpret_cast<float4 *>(hx + int64_t(b) * n_own)[t + k * n_threads] = z;
    }
    if (t == 0) {
        reinterpret_cast<float4 *>(hpost)[b] = z;
    }
}

// Q4-35B: the IQ4_NL table. Block b: row b; thread t: stream t / (n_super*n_quarter), features 64 c .. +63 (two blocks)
__global__ void __launch_bounds__(n_threads) embed_iq4_nl_kernel(const uint8_t * __restrict__ table,
                                                                 const int32_t * __restrict__ tok,
                                                                 float * __restrict__ hres,
                                                                 float * __restrict__ hpost,
                                                                 float * __restrict__ hx,
                                                                 uint32_t * err) {
    static constexpr int8_t kv[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
    const int32_t b  = blockIdx.x;
    const int32_t t  = threadIdx.x;
    const int32_t id = __ldg(tok + b);
    if (id < 0 || id >= n_vocab) {
        if (t == 0) {
            atomicOr(err, err_token);
        }
        return;
    }
    const int32_t s   = t / (n_super * n_quarter);
    const int32_t c   = t % (n_super * n_quarter);
    float *       out = hres + (int64_t(b) * n_stream + s) * n_own + 64 * c;
#pragma unroll
    for (int32_t h = 0; h < 2; ++h) {
        const uint8_t * blk = table + int64_t(id) * iq4_nl_row_bytes + (2 * c + h) * 18;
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
            reinterpret_cast<float4 *>(out)[8 * h + k]     = lo;
            reinterpret_cast<float4 *>(out)[8 * h + 4 + k] = hi;
        }
    }
    const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int32_t k = 0; k < n_own / 4 / n_threads; ++k) {
        reinterpret_cast<float4 *>(hx + int64_t(b) * n_own)[t + k * n_threads] = z;
    }
    if (t == 0) {
        reinterpret_cast<float4 *>(hpost)[b] = z;
    }
}

// QFFL-GSQ: the BF16 table. Block b: row b; thread t: stream t / (n_super*n_quarter), features 64 c .. +63
__global__ void __launch_bounds__(n_threads) embed_bf16_kernel(const uint8_t * __restrict__ table,
                                                               const int32_t * __restrict__ tok,
                                                               float * __restrict__ hres,
                                                               float * __restrict__ hpost,
                                                               float * __restrict__ hx,
                                                               uint32_t * err) {
    const int32_t b  = blockIdx.x;
    const int32_t t  = threadIdx.x;
    const int32_t id = __ldg(tok + b);
    if (id < 0 || id >= n_vocab) {
        if (t == 0) {
            atomicOr(err, err_token);
        }
        return;
    }
    const int32_t   s   = t / (n_super * n_quarter);
    const int32_t   c   = t % (n_super * n_quarter);
    const uint4 *   src = reinterpret_cast<const uint4 *>(table + int64_t(id) * bf16_row_bytes + 64 * c * 2);
    float4 *        out = reinterpret_cast<float4 *>(hres + (int64_t(b) * n_stream + s) * n_own + 64 * c);
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
        const uint4 v = __ldg(src + k);
        out[2 * k]     = make_float4(__uint_as_float((v.x & 0xffffu) << 16), __uint_as_float(v.x & 0xffff0000u),
                                     __uint_as_float((v.y & 0xffffu) << 16), __uint_as_float(v.y & 0xffff0000u));
        out[2 * k + 1] = make_float4(__uint_as_float((v.z & 0xffffu) << 16), __uint_as_float(v.z & 0xffff0000u),
                                     __uint_as_float((v.w & 0xffffu) << 16), __uint_as_float(v.w & 0xffff0000u));
    }
    const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int32_t k = 0; k < n_own / 4 / n_threads; ++k) {
        reinterpret_cast<float4 *>(hx + int64_t(b) * n_own)[t + k * n_threads] = z;
    }
    if (t == 0) {
        reinterpret_cast<float4 *>(hpost)[b] = z;
    }
}

} // namespace

bool check_tokens(const int32_t * tok, int32_t rows) {
    if (tok == nullptr || rows < 1 || rows > max_rows) {
        fprintf(stderr, "embed: %d rows (1..%d) or no tokens\n", rows, max_rows);
        return false;
    }
    for (int32_t b = 0; b < rows; ++b) {
        if (tok[b] < 0 || tok[b] >= n_vocab) {
            fprintf(stderr, "embed: row %d: token ID %d outside [0, %d)\n", b, tok[b], n_vocab);
            return false;
        }
    }
    return true;
}

bool embed(int32_t rows, const args & a, void * stream) {
    const int32_t n_mode = (a.q8 ? 1 : 0) + (a.iq4_nl ? 1 : 0) + (a.bf16 ? 1 : 0);
    if (rows < 1 || rows > max_rows || a.table == nullptr || (n_mode == 0 && !al16(a.grids)) ||
        n_mode > 1 || (a.bf16 && !al16(a.table)) || a.tok == nullptr || !al16(a.hres) || !al16(a.hpost) ||
        !al16(a.hx) || a.err == nullptr || stream == nullptr) {
        fprintf(stderr, "embed: rejected (rows %d, or a null or misaligned pointer)\n", rows);
        return false;
    }
    if (a.bf16) {
        embed_bf16_kernel<<<rows, n_threads, 0, static_cast<cudaStream_t>(stream)>>>(a.table, a.tok, a.hres, a.hpost,
                                                                                     a.hx, a.err);
        return cudaPeekAtLastError() == cudaSuccess;
    }
    if (a.q8) {
        embed_q8_kernel<<<rows, n_threads, 0, static_cast<cudaStream_t>(stream)>>>(a.table, a.tok, a.hres, a.hpost,
                                                                                   a.hx, a.err);
        return cudaPeekAtLastError() == cudaSuccess;
    }
    if (a.iq4_nl) {
        embed_iq4_nl_kernel<<<rows, n_threads, 0, static_cast<cudaStream_t>(stream)>>>(a.table, a.tok, a.hres, a.hpost,
                                                                                       a.hx, a.err);
        return cudaPeekAtLastError() == cudaSuccess;
    }
    embed_kernel<<<rows, n_threads, 0, static_cast<cudaStream_t>(stream)>>>(
        a.table, reinterpret_cast<const uint32_t *>(a.grids), a.tok, a.hres, a.hpost, a.hx, a.err);
    return cudaPeekAtLastError() == cudaSuccess;
}

} // namespace fn::embed
