#include "fn/kernels/dense/dense_impl.cuh"

namespace fn::dense {
using namespace detail;
namespace {

// ---- host ------------------------------------------------------------------------------------------------------
bool is_q(fmt f) {
    return f != fmt::bf16 && f != fmt::f32 && f != fmt_q8_0f && f != fmt_f16;
}

bool known(fmt f) {
    return static_cast<int32_t>(f) >= 0 && static_cast<int32_t>(f) <= static_cast<int32_t>(fmt_f16);  // TTTS3/QFFL7
}


bool has_route(const product_args & a) {
    return a.route.logits >= 0 || a.route.gate >= 0;
}

int32_t tile_rows(fmt f) {
    return is_q(f) ? tile_q : tile_bf;
}

bool shape_ok(fmt f, int32_t m, int32_t k) {
    if (!known(f) || m <= 0 || k <= 0 || k > max_k) {
        return false;
    }
    if (is_q(f) && m % tile_q != 0) {
        return false;
    }
    return has_tail(f) ? k % 64 == 0 : k % step_k == 0;
}

bool aligned(const void * p, size_t a) {
    return p != nullptr && reinterpret_cast<uintptr_t>(p) % a == 0;
}

// the largest launch: K 5,120 staged at B = 4, the IQ3_S grid and the router's rows, within the 48 KB default (no
// opt-in attribute is set). SP2: B = 5 launches stage at most K 3,072 (the eh_proj's K 5,120 runs at B <= 4,
// dense.h); describe rejects a B = 5 launch with a larger K.
constexpr int32_t max_k_b5 = 3072;


// the descriptor of a launch; false (with the reason printed) on anything the contract rejects
bool describe(int32_t rows, const product_args & a, launch_desc & L) {
    memset(&L, 0, sizeof(L));
    if (rows < 1 || rows > max_rows) {
        return reject("rows outside 1..5", -1);
    }
    if (a.n_mats < 1 || a.n_mats > max_mats || a.k <= 0 || a.k > max_k) {
        return reject("matrix count or K", -1);
    }
    if (rows == 5 && a.k > max_k_b5) {
        return reject("K above 3,072 at B = 5 (shared memory)", -1);
    }
    int32_t units = 0, n_conv = 0;
    bool any_q = false;
    for (int32_t i = 0; i < a.n_mats; ++i) {
        const mat & m = a.mats[i];
        if (!known(m.f)) {
            fprintf(stderr, "dense::product: format %d is not a dense format of the model\n", static_cast<int>(m.f));
            return false;
        }
        if (!shape_ok(m.f, m.m, a.k)) {
            fprintf(stderr, "dense::product: %s [%d -> %d] is not a supported shape\n", fmt_name(m.f), a.k, m.m);
            return false;
        }
        if (!aligned(m.w, 16)) {
            return reject("weights null or not 16-byte aligned", i);
        }
        const int32_t steps = n_steps(a.k);
        if (m.split < 1 || m.split > max_split || steps % m.split != 0 || (m.split > 1 && a.k % step_k != 0)) {
            return reject("split must divide the K steps, at most 12 parts (and K % 256 == 0 when split)", i);
        }
        const bool glu = m.e == epi::glu_gate || m.e == epi::glu_up;
        if (m.e == epi::conv_silu) {
            if (n_conv++ > 0 || m.m != fn::gdn::n_channel || m.split != 1 || !is_q(m.f) || !aligned(m.out, 16) ||
                m.scale != nullptr || !aligned(a.conv.w, 16) || !aligned(a.conv.hist, 16) || a.conv.cur == nullptr) {
                return reject(
                    "conv_silu: one quantized matrix of 5,120 rows, unsplit, unscaled, with taps, history and "
                    "output 16-byte aligned and the committed slot's word",
                    i);
            }
        } else if (glu) {
            const int32_t p = m.pair;
            if (p < 0 || p >= a.n_mats || p == i || a.mats[p].pair != i || a.mats[p].m != m.m ||
                a.mats[p].split != m.split || a.mats[p].e == m.e || a.mats[p].e == epi::f32 || m.m % 32 != 0 ||
                !is_q(m.f) || !aligned(a.glu_codes, 16) || !aligned(a.glu_scales, 8) || m.scale != nullptr) {
                return reject("glu pair: gate and up with equal M % 32 == 0 and split, glu codes and scales", i);
            }
        } else if (!aligned(m.out, 4) || (m.scale != nullptr && !aligned(m.scale, 4))) {
            return reject("output null or misaligned, or scale misaligned", i);
        }
        any_q = any_q || is_q(m.f);
        mat_desc & d = L.mats[i];
        d.w = m.w;
        d.out = m.out;
        d.scale = m.scale;
        d.m = m.m;
        d.f = static_cast<int32_t>(m.f);
        d.e = static_cast<int32_t>(m.e);
        d.pair = m.pair;
        d.split = m.split;
        d.tiles = (m.m + tile_rows(m.f) - 1) / tile_rows(m.f);
        d.unit_base = units;
        d.steps = steps;
        d.sp = steps / m.split;
        units += d.tiles * m.split;
        L.need_grid |= m.f == fmt::iq3_s ? 1 : 0;
        L.need_kv |= (m.f == fmt::iq4_xs || m.f == fmt::iq4_nl) ? 1 : 0;
    }
    int32_t n_q8f = 0;  // TTTS3 (dense.h fmt_q8_0f): a launch of Q8_0F matrices only, F32 epilogues
    for (int32_t i = 0; i < a.n_mats; ++i) {
        n_q8f += a.mats[i].f == fmt_q8_0f ? 1 : 0;
    }
    for (int32_t i = 0; n_q8f > 0 && i < a.n_mats; ++i) {
        if (n_q8f != a.n_mats || a.mats[i].e != epi::f32 || has_route(a) || a.hmix != nullptr) {
            return reject("Q8_0F: a launch of Q8_0F matrices only, each with the F32 epilogue, no router or X-HMIX", i);
        }
    }
    work_layout wl; // the partials' and counters' offsets (one rule with work_bytes)
    if (!layout_of(a, wl)) {
        return reject("work layout", -1);
    }
    for (int32_t i = 0; i < a.n_mats; ++i) {
        L.mats[i].part_off = std::max(wl.mats[i].part_off, 0);
        L.mats[i].cnt_off = std::max(wl.mats[i].cnt_off, 0);
    }
    bool need_work = wl.part_floats > 0 || wl.cnt_words > 0;
    const int8_t * x_codes = a.x_codes;
    const float * x_scales = a.x_scales;
    const float * x_f32 = a.x_f32;
    if (a.hmix != nullptr) { // X-HMIX: the activations are the slot's regions (xchg.h hmix_layout), K the full row
        using hl = fn::xchg::hmix_layout;
        if (a.k != hl::width || a.x_codes != nullptr || a.x_scales != nullptr || a.x_f32 != nullptr ||
            !aligned(a.hmix, 16) || a.err == nullptr || (a.hmix_peer_half != 0 && a.hmix_peer_half != 1)) {
            return reject("X-HMIX: K 2,560, a 16-byte aligned slot, an error word, the peer's half 0 or 1, and no "
                          "separate activation pointers",
                          -1);
        }
        x_codes = reinterpret_cast<const int8_t *>(a.hmix + hl::code_at); // the slot's int8 codes region
        x_scales = a.hmix + hl::scale_at;
        x_f32 = a.hmix;
    }
    if (any_q && (!aligned(x_codes, 16) || !aligned(x_scales, 8))) {
        return reject("x codes (16-byte) or scales (8-byte) null or misaligned", -1);
    }
    if (has_route(a)) {
        const int32_t li = a.route.logits, gi = a.route.gate;
        const auto route_mat = [&](int32_t i, int32_t m) {
            return i >= 0 && i < a.n_mats &&
                   (a.mats[i].f == fmt::bf16 || a.mats[i].f == fmt::f32 || a.mats[i].f == fmt_f16) &&
                   a.mats[i].m == m && a.mats[i].e == epi::f32 && a.mats[i].scale == nullptr;
        };
        if (!route_mat(li, route_experts) || !route_mat(gi, 1) || li == gi || !aligned(a.mats[li].out, 16) ||
            !aligned(a.route.ids, 4) || !aligned(a.route.wts, 4) || !aligned(a.route.sg, 4)) {
            return reject("router: BF16 or F32 logits [K -> 512] (16-byte aligned) and gate [K -> 1], unscaled, and "
                          "outputs",
                          -1);
        }
        L.route_logits = li;
        L.route_gate = gi;
        L.ids = a.route.ids;
        L.wts = a.route.wts;
        L.sg = a.route.sg;
        need_work = true;
    }
    int32_t any_wide = 0; // a BF16 or F32 matrix: F32 activations
    for (int32_t i = 0; i < a.n_mats; ++i) {
        if (!is_q(a.mats[i].f) && !aligned(x_f32, 16)) {
            return reject("x_f32 null or not 16-byte aligned", i);
        }
        any_wide |= is_q(a.mats[i].f) ? 0 : 1;
    }
    if ((L.need_grid || L.need_kv) && !aligned(a.grids, 16)) {
        return reject("grids null or not 16-byte aligned", -1);
    }
    if (need_work && !aligned(a.work, 16)) {
        return reject("work null or not 16-byte aligned", -1);
    }
    L.n_mats = a.n_mats;
    L.k = a.k;
    L.n_units = units;
    L.need_xq = any_q ? 1 : 0;
    L.xc = x_codes;
    L.xs = reinterpret_cast<const float2 *>(x_scales); // {d, s} pairs, 8-byte aligned (checked)
    L.xf = x_f32;
    L.hmix = a.hmix;
    L.err = a.err;
    L.hmix_peer = a.hmix_peer_half;
    L.need_xf = any_wide;
    L.grids = a.grids;
    L.glu_codes = a.glu_codes;
    L.glu_scales = a.glu_scales;
    L.glu_f32 = a.glu_f32;
    L.part = static_cast<float *>(a.work);
    L.cnt = need_work ? reinterpret_cast<uint32_t *>(static_cast<float *>(a.work) + wl.part_floats) : nullptr;
    L.route_cnt = has_route(a) ? L.cnt + wl.route_cnt : nullptr;
    L.part4 = need_work ? static_cast<float *>(a.work) + wl.part_floats + wl.cnt_words + (has_route(a) ? 1 : 0)
                        : nullptr;
    L.conv_w = n_conv > 0 ? a.conv.w : nullptr;
    L.conv_hist = n_conv > 0 ? a.conv.hist : nullptr;
    L.conv_cur = n_conv > 0 ? a.conv.cur : nullptr;
    return true;
}

static_assert(size_t(4) * max_k * 3 / 2 + iq3s_grid_bytes + size_t(4) * route_row_bytes <= 48 * 1024 &&
                  size_t(max_rows) * max_k_b5 * 3 / 2 + iq3s_grid_bytes + size_t(max_rows) * route_row_bytes <=
                      48 * 1024,
              "the product's dynamic shared memory");

// TTTS6 item 2: each block's step hull over the launch's quantized matrices (the layout's tile size tile_q): unit u
// runs on block u mod 72 (u = gw + 1,152 j, gw = warp 72 + block; describe's units, matrix by matrix in launch order)
// and a unit of part kp reads steps kp sp .. kp sp + sp - 1. Block b's units of a matrix are r = r0 + 72 t from its
// first unit; their parts r mod split repeat within split of them.
stage_steps steps_of(const work_layout & l) {
    stage_steps   M;
    int32_t       lo[n_sm], hi[n_sm];
    const int32_t steps = n_steps(l.k);
    for (int32_t b = 0; b < n_sm; ++b) {
        lo[b] = INT32_MAX;
        hi[b] = 0;
    }
    int32_t base = 0;
    for (int32_t mi = 0; mi < l.n_mats; ++mi) {
        const mat_layout & md = l.mats[mi];
        const int32_t      n = md.tiles * md.split, sp = steps / md.split;
        for (int32_t b = 0; md.tile_rows == tile_q && b < n_sm; ++b) {  // BF16 and F32 read the F32 rows instead
            const int32_t r0 = ((b - base) % n_sm + n_sm) % n_sm;
            for (int32_t t = 0; t < md.split && r0 + n_sm * t < n; ++t) {
                const int32_t kp = (r0 + n_sm * t) % md.split;
                lo[b]            = std::min(lo[b], kp * sp);
                hi[b]            = std::max(hi[b], std::min(steps, kp * sp + sp));
            }
        }
        base += n;
    }
    for (int32_t b = 0; b < n_sm; ++b) {
        M.lo[b] = static_cast<uint8_t>(hi[b] > 0 ? lo[b] : 0);
        M.hi[b] = static_cast<uint8_t>(hi[b]);
    }
    M.k       = l.k;
    M.n_units = base;
    return M;
}

static_assert((max_k + step_k - 1) / step_k <= UINT8_MAX, "stage_steps' steps in a byte");

// TTTS6: the instance a launch takes: all, or with a.q8 the Q8_0 set or the Q8_0 and BF16 set; false for a q8 launch
// with another format
bool fset_of(const product_args & a, fset & s) {
    s = fset::all;
    if (!a.q8) {
        return true;
    }
    bool bf = false;
    for (int32_t i = 0; i < a.n_mats && i < max_mats; ++i) {
        if (a.mats[i].f == fmt_f16) {
            // QFFL7 7C: router F16 matrices use router_tc_kernel or fset::all; never fail q8 check
            s = fset::all;
            return true;
        }
        if (a.mats[i].f == fmt::bf16) {
            bf = true;
        } else if (a.mats[i].f != fmt::q8_0) {
            return reject("q8: the Q8_0 instance takes Q8_0 and BF16 matrices only", i);
        }
    }
    if (a.steps == nullptr) {
        return reject("q8: the site's staging steps (stage_steps_of) missing", -1);
    }
    s = bf ? fset::q8_bf16 : fset::q8;
    return true;
}

// TTTS6 item 2: a q8 launch's steps name its own shape
bool steps_match(const product_args & a, const launch_desc & L) {
    return !a.q8 || (a.steps->k == L.k && a.steps->n_units == L.n_units) ||
           reject("q8: the staging steps are another shape's", -1);
}

template <int B> bool launch(launch_desc & L, fset fs, const stage_steps * M, cudaStream_t st) {
    size_t smem = (L.need_xq ? size_t(B) * L.k * 3 / 2 : 0) + (L.need_grid ? iq3s_grid_bytes : 0);
    L.smem_route = static_cast<int32_t>(smem); // a multiple of 16: K % 32 == 0
    smem += L.route_cnt != nullptr ? route_smem(B) : 0;
    bool w32 = false;
    for (int32_t i = 0; i < L.n_mats; ++i) {
        w32 = w32 || static_cast<fmt>(L.mats[i].f) == fmt::f32;
    }
    if (static_cast<fmt>(L.mats[0].f) == fmt_q8_0f) {  // TTTS3: describe holds such a launch to Q8_0F matrices
        product_q8f_kernel<B><<<n_sm, n_threads, 0, st>>>(L);
    } else if (fs == fset::q8) {                       // TTTS6
        product_fs_kernel<B, fset::q8><<<n_sm, n_threads, smem, st>>>(L, *M);
    } else if (fs == fset::q8_bf16) {
        product_fs_kernel<B, fset::q8_bf16><<<n_sm, n_threads, smem, st>>>(L, *M);
    } else if (w32) {
        product_kernel<B, true><<<n_sm, n_threads, smem, st>>>(L);
    } else {
        product_kernel<B, false><<<n_sm, n_threads, smem, st>>>(L);
    }
    return cudaGetLastError() == cudaSuccess;
}

} // namespace

bool product_gated(int32_t rows, const product_args & a, const int32_t * gate, int32_t at, void * stream) {
    launch_desc L;
    fset        fs = fset::all;
    if (rows != 4 || gate == nullptr || stream == nullptr || !fset_of(a, fs) || !describe(rows, a, L) ||
        !steps_match(a, L) || L.route_cnt != nullptr) {
        return false;
    }
    for (int32_t i = 0; i < L.n_mats; ++i) {
        if (static_cast<fmt>(L.mats[i].f) == fmt::f32 || static_cast<fmt>(L.mats[i].f) == fmt_q8_0f) {
            return false;
        }
    }
    const size_t smem = (L.need_xq ? size_t(4) * L.k * 3 / 2 : 0) + (L.need_grid ? iq3s_grid_bytes : 0);
    L.smem_route = static_cast<int32_t>(smem);
    if (fs == fset::q8) {  // TTTS6
        product_gated_fs_kernel<4, fset::q8>
            <<<n_sm, n_threads, smem, static_cast<cudaStream_t>(stream)>>>(L, gate, at, *a.steps);
    } else if (fs == fset::q8_bf16) {
        product_gated_fs_kernel<4, fset::q8_bf16>
            <<<n_sm, n_threads, smem, static_cast<cudaStream_t>(stream)>>>(L, gate, at, *a.steps);
    } else {
        product_gated_kernel<4><<<n_sm, n_threads, smem, static_cast<cudaStream_t>(stream)>>>(L, gate, at);
    }
    return cudaGetLastError() == cudaSuccess;
}

const char * fmt_name(fmt f) {
    if (f == fmt_q8_0f) {  // TTTS3
        return "Q8_0F";
    }
    if (f == fmt_f16) {  // QFFL7 7C
        return "F16";
    }
    switch (f) {
        case fmt::q4_k:
            return "Q4_K";
        case fmt::q5_k:
            return "Q5_K";
        case fmt::q6_k:
            return "Q6_K";
        case fmt::iq4_xs:
            return "IQ4_XS";
        case fmt::iq3_s:
            return "IQ3_S";
        case fmt::q8_0:
            return "Q8_0";
        case fmt::iq4_nl:
            return "IQ4_NL";
        case fmt::q2_0:
            return "Q2_0";
        case fmt::bf16:
            return "BF16";
        case fmt::f32:
            return "F32";
    }
    return "?";
}

int64_t row_bytes(fmt f, int32_t k) {
    if (!known(f) || k <= 0) {
        return 0;
    }
    if (f == fmt::bf16 || f == fmt_f16) {
        return int64_t(2) * k;
    }
    if (f == fmt::f32) {
        return int64_t(4) * k;
    }
    if (f == fmt_q8_0f) {  // TTTS3: the file's Q8_0 blocks
        return k % 32 == 0 ? int64_t(k / 32) * q8f_block : 0;
    }
    if (f == fmt::q2_0) {
        return k % 64 == 0 ? int64_t(k / 64) * 18 : 0;
    }
    if (has_tail(f)) {
        return k % 32 == 0 ? int64_t(k / 32) * (f == fmt::q8_0 ? 34 : 18) : 0;
    }
    return k % step_k == 0 ? int64_t(k / step_k) * sb_bytes(f) : 0;
}

namespace {

// 32 IQ4 weights: GGUF byte j holds weights j (low nibble) and 16 + j; the packed byte b holds 2b and 2b + 1, so the
// kernel's table lookup yields weights in K order
void iq4_chunk(uint8_t * dst, const uint8_t * src) {
    const auto w = [&](int32_t i) { return i < 16 ? src[i] & 0xf : src[i - 16] >> 4; };
    for (int32_t b = 0; b < 16; ++b) {
        dst[b] = static_cast<uint8_t>(w(2 * b) | (w(2 * b + 1) << 4));
    }
}

// 64 Q2_0 codes (16 bytes): GGUF weight w sits in bits 2 (w % 4) of byte w / 4; the packed byte j of word c holds
// weight 16 c + 4 i + j in bits 2 i, so the kernel's shift-and-mask by i yields four weights in K order
void q2_chunk(uint8_t * dst, const uint8_t * src) {
    for (int32_t c = 0; c < 4; ++c) {
        for (int32_t j = 0; j < 4; ++j) {
            uint32_t v = 0;
            for (int32_t i = 0; i < 4; ++i) {
                const int32_t w = 16 * c + 4 * i + j;
                v |= ((static_cast<uint32_t>(src[w / 4]) >> (2 * (w % 4))) & 3u) << (2 * i);
            }
            dst[4 * c + j] = static_cast<uint8_t>(v);
        }
    }
}

} // namespace

bool pack(fmt f, int32_t m, int32_t k, const uint8_t * src, size_t src_row_bytes, uint8_t * dst) {
    if (!shape_ok(f, m, k) || src == nullptr || dst == nullptr || src_row_bytes < size_t(row_bytes(f, k))) {
        return false;
    }
    const int64_t rb = row_bytes(f, k);
    if (!is_q(f)) {
        for (int32_t i = 0; i < m; ++i) {
            memcpy(dst + i * rb, src + i * src_row_bytes, size_t(rb));
        }
        return true;
    }
    const int32_t steps = n_steps(k);
    for (int32_t t = 0; t < m / tile_q; ++t) {
        uint8_t * tb = dst + int64_t(t) * tile_q * rb;
        for (int32_t s = 0; s < steps; ++s) {
            const int32_t nq = std::min(4, (k - step_k * s) / 64);
            uint8_t * p = tb + int64_t(s) * step_bytes(f, 4);
            for (int32_t r = 0; r < tile_q; ++r) {
                const uint8_t * row = src + (int64_t(t) * tile_q + r) * src_row_bytes;
                for (int32_t q = 0; q < nq; ++q) {
                    const int32_t li = r * nq + q;
                    if (f == fmt::q2_0) { // block 4 s + q of the row
                        const uint8_t * blk = row + int64_t(4 * s + q) * 18;
                        q2_chunk(p + 16 * li, blk + 2);
                        memcpy(p + 128 * nq + 2 * li, blk, 2);
                        continue;
                    }
                    if (f == fmt::q8_0 || f == fmt::iq4_nl) {
                        const int32_t bb = f == fmt::q8_0 ? 34 : 18, nqs = bb - 2; // block bytes: d, then qs
                        const uint8_t * b0 = row + int64_t(8 * s + 2 * q) * bb;
                        const uint8_t * b1 = b0 + bb;
                        const int32_t c16 = nqs / 16; // 16-byte chunks a block
                        for (int32_t c = 0; c < c16; ++c) {
                            if (f == fmt::iq4_nl) {
                                iq4_chunk(p + 16 * li, b0 + 2);
                                iq4_chunk(p + 128 * nq + 16 * li, b1 + 2);
                            } else {
                                memcpy(p + c * 128 * nq + 16 * li, b0 + 2 + 16 * c, 16);
                                memcpy(p + (c16 + c) * 128 * nq + 16 * li, b1 + 2 + 16 * c, 16);
                            }
                        }
                        uint8_t * dp = p + 2 * c16 * 128 * nq + 4 * li;
                        memcpy(dp, b0, 2);
                        memcpy(dp + 2, b1, 2);
                        continue;
                    }
                    const uint8_t * sb = row + int64_t(s) * sb_bytes(f);
                    switch (f) {
                        case fmt::q4_k: // {d, dmin, scales[12]} qs[128]
                            memcpy(p + 16 * li, sb + 16 + 32 * q, 16);
                            memcpy(p + 512 + 16 * li, sb + 16 + 32 * q + 16, 16);
                            break;
                        case fmt::q5_k: // {d, dmin, scales[12]} qh[32] qs[128]
                            memcpy(p + 16 * li, sb + 48 + 32 * q, 16);
                            memcpy(p + 512 + 16 * li, sb + 48 + 32 * q + 16, 16);
                            break;
                        case fmt::q6_k: { // ql[128] qh[64] scales[16] d
                            const int32_t n = q >> 1, h = q & 1;
                            memcpy(p + 16 * li, sb + 64 * n + 16 * h, 16);
                            memcpy(p + 512 + 16 * li, sb + 64 * n + 32 + 16 * h, 16);
                            memcpy(p + 1024 + 16 * li, sb + 128 + 32 * n + 16 * h, 16);
                            break;
                        }
                        case fmt::iq4_xs: // d scales_h scales_l[4] qs[128]
                            iq4_chunk(p + 16 * li, sb + 8 + 32 * q);
                            iq4_chunk(p + 512 + 16 * li, sb + 8 + 32 * q + 16);
                            break;
                        case fmt::iq3_s: // d qs[64] qh[8] signs[32] scales[4]
                            memcpy(p + 16 * li, sb + 2 + 16 * q, 16);
                            memcpy(p + 512 + 8 * li, sb + 74 + 8 * q, 8);
                            memcpy(p + 768 + 2 * li, sb + 66 + 2 * q, 2);
                            p[832 + li] = sb[106 + q];
                            break;
                        default:
                            break;
                    }
                }
                if (has_tail(f)) {
                    continue;
                }
                const uint8_t * sb = row + int64_t(s) * sb_bytes(f);
                switch (f) { // the row segments
                    case fmt::q4_k:
                        memcpy(p + 1024 + 16 * r, sb, 16);
                        break;
                    case fmt::q5_k:
                        memcpy(p + 1024 + 16 * r, sb + 16, 16);
                        memcpy(p + 1152 + 16 * r, sb + 32, 16);
                        memcpy(p + 1280 + 16 * r, sb, 16);
                        break;
                    case fmt::q6_k:
                        memcpy(p + 1536 + 16 * r, sb + 192, 16);
                        memcpy(p + 1664 + 2 * r, sb + 208, 2);
                        break;
                    case fmt::iq4_xs:
                        memcpy(p + 1024 + 8 * r, sb, 8);
                        break;
                    case fmt::iq3_s:
                        memcpy(p + 864 + 2 * r, sb, 2);
                        break;
                    default:
                        break;
                }
            }
        }
    }
    return true;
}

bool grid_table(const void * iq3s_grid, size_t iq3s_bytes, const void * kvalues, size_t kvalues_bytes, uint8_t * dst) {
    if (iq3s_grid == nullptr || kvalues == nullptr || dst == nullptr || iq3s_bytes != iq3s_grid_bytes ||
        kvalues_bytes != 16) {
        return false;
    }
    memcpy(dst, iq3s_grid, iq3s_bytes);
    memcpy(dst + iq3s_grid_bytes, kvalues, kvalues_bytes);
    return true;
}

void choose_splits(product_args & a) {
    if (a.n_mats < 1 || a.n_mats > max_mats || a.k <= 0) {
        return;
    }
    const int32_t steps = n_steps(a.k);
    bool unset[max_mats] = {};
    int32_t tiles[max_mats] = {};
    int32_t units = 0;
    for (int32_t i = 0; i < a.n_mats; ++i) {
        mat & m = a.mats[i];
        tiles[i] = known(m.f) && m.m > 0 ? (m.m + tile_rows(m.f) - 1) / tile_rows(m.f) : 0;
        unset[i] = m.split == 0 && m.e != epi::conv_silu;
        m.split = m.split == 0 ? 1 : m.split;
        units += tiles[i] * m.split;
    }
    if (units > n_grid_warps || a.k % step_k != 0) {
        return;
    }
    // grow each unset split (a glu pair together, through its gate) while the launch stays within one round
    for (int32_t i = 0; i < a.n_mats; ++i) {
        mat & m = a.mats[i];
        const bool pair = m.e == epi::glu_gate && m.pair >= 0 && m.pair < a.n_mats;
        if (!unset[i] || m.e == epi::glu_up || (pair && !unset[m.pair])) {
            continue;
        }
        const int32_t t = tiles[i] + (pair ? tiles[m.pair] : 0);
        int32_t best = 1;
        for (int32_t d = 2; d <= steps; ++d) {
            if (steps % d == 0 && d <= max_split && units + t * (d - 1) <= n_grid_warps) {
                best = d;
            }
        }
        units += t * (best - 1);
        m.split = best;
        if (pair) {
            a.mats[m.pair].split = best;
        }
    }
}

bool layout_of(const product_args & a, work_layout & out) {
    out = work_layout();
    if (a.n_mats < 1 || a.n_mats > max_mats) {
        return false;
    }
    work_layout l;
    l.k = a.k;
    l.n_mats = a.n_mats;
    int64_t part = 0, cnt = 0, part4 = 0;
    for (int32_t i = 0; i < a.n_mats; ++i) {
        const mat & m = a.mats[i];
        if (!known(m.f) || m.m <= 0 || m.split < 1) {
            return false;
        }
        mat_layout & d = l.mats[i];
        d.m = m.m;
        d.tile_rows = tile_rows(m.f);
        d.tiles = (m.m + d.tile_rows - 1) / d.tile_rows;
        d.split = m.split;
        d.e = m.e;
        d.pair = m.pair;
        if (m.split > 1 || m.e == epi::glu_gate || m.e == epi::glu_up) {
            d.part_off = static_cast<int32_t>(part);
            part += int64_t(d.tiles) * m.split * part_slot;
            part4 += int64_t(d.tiles) * m.split * part4_slot;
        }
        if (part > INT32_MAX || part4 > INT32_MAX) {
            return false;
        }
    }
    for (int32_t i = 0; i < a.n_mats; ++i) { // counters: a split plain product's tiles, a glu pair's 32-row groups
        mat_layout & d = l.mats[i];
        if (d.e == epi::f32 && d.split > 1) {
            d.cnt_off = static_cast<int32_t>(cnt);
            cnt += d.tiles;
        } else if (d.e == epi::glu_gate) {
            d.cnt_off = static_cast<int32_t>(cnt);
            if (d.pair >= 0 && d.pair < a.n_mats) {
                l.mats[d.pair].cnt_off = d.cnt_off;
            }
            cnt += d.m / 32;
        }
    }
    l.part_floats = static_cast<int32_t>(part);
    l.cnt_words = static_cast<int32_t>(cnt);
    l.route_cnt = has_route(a) ? l.cnt_words : -1;
    l.part4_floats = static_cast<int32_t>(part4);
    out = l;
    return true;
}

bool same_layout(const work_layout & x, const work_layout & y) {
    if (x.k != y.k || x.n_mats != y.n_mats || x.part_floats != y.part_floats || x.cnt_words != y.cnt_words ||
        x.route_cnt != y.route_cnt || x.part4_floats != y.part4_floats) {
        return false;
    }
    for (int32_t i = 0; i < x.n_mats && i < max_mats; ++i) {
        const mat_layout & p = x.mats[i];
        const mat_layout & q = y.mats[i];
        if (p.m != q.m || p.tile_rows != q.tile_rows || p.tiles != q.tiles || p.split != q.split || p.e != q.e ||
            p.pair != q.pair || p.part_off != q.part_off || p.cnt_off != q.cnt_off) {
            return false;
        }
    }
    return true;
}

bool stage_steps_of(const product_args & a, stage_steps & out) {
    out = stage_steps();
    work_layout l;
    if (!layout_of(a, l)) {
        return false;
    }
    out = steps_of(l);
    return true;
}

size_t work_bytes(const product_args & a) {
    work_layout l;
    if (!layout_of(a, l)) {
        return 0;
    }
    return (size_t(l.part_floats) + size_t(l.cnt_words) + (l.route_cnt >= 0 ? 1 : 0) + size_t(l.part4_floats)) * 4;
}

bool product(int32_t rows, const product_args & a, void * stream) {
    launch_desc L;
    fset        fs = fset::all;
    if (!fset_of(a, fs) || !describe(rows, a, L) || !steps_match(a, L)) {
        return false;
    }
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    switch (rows) {
        case 1:
            return launch<1>(L, fs, a.steps, st);
        case 2:
            return launch<2>(L, fs, a.steps, st);
        case 3:
            return launch<3>(L, fs, a.steps, st);
        case 4:
            return launch<4>(L, fs, a.steps, st);
        default:
            return launch<5>(L, fs, a.steps, st);
    }
}

bool joint_layout_of(const product_args & a, work_layout & out) {
    out = work_layout();
    work_layout l;
    if (!layout_of(a, l)) {
        return false;
    }
    const int64_t slot = joint_slot;
    int64_t part = 0;
    for (int32_t i = 0; i < l.n_mats; ++i) { // the lone layout's matrices with partials, in launch order
        mat_layout & d = l.mats[i];
        if (d.part_off >= 0) {
            d.part_off = static_cast<int32_t>(part);
            part += int64_t(d.tiles) * d.split * slot;
        }
        if (part > INT32_MAX) {
            return false;
        }
    }
    l.part_floats = static_cast<int32_t>(part);
    l.part4_floats = 0;
    out = l;
    return true;
}

// FMS5: the tensor-core router's words in a router site's region, after the joint layout's (16-byte aligned): the row
// groups' counters, then the partials. Every router site has them, so the switch never changes a site's region.
namespace {

int64_t rtc_at(const work_layout & l) {
    return (int64_t(l.part_floats) + l.cnt_words + 1 + 3) / 4 * 4;
}

} // namespace

size_t joint_work_bytes(const product_args & a) {
    work_layout l;
    if (!joint_layout_of(a, l)) {
        return 0;
    }
    if (has_route(a)) {
        return size_t(rtc_at(l) + rtc_cnt_words + rtc_part_floats) * 4;
    }
    return (size_t(l.part_floats) + size_t(l.cnt_words) + (l.route_cnt >= 0 ? 1 : 0)) * 4;
}

bool product_joint(const product_args & a, const joint_args & j, void * stream) {
    if (j.lanes < 2 || j.lanes > max_lanes) {
        return reject("joint: lanes outside 2..8", -1);
    }
    if (j.rows < 2 || j.rows > lane_rows) {
        return reject("joint: rows a lane outside 2..5", -1);
    }
    for (int32_t i = 0; i < a.n_mats && i < max_mats; ++i) {
        if (a.mats[i].f == fmt::f32) {
            return reject("joint: F32 weights (the draft's router) are not a joint launch", i);
        }
    }
    const bool lane_out = j.out[0][0] != nullptr, lane_x = j.x_f32[0] != nullptr;
    for (int32_t i = 0; lane_out && i < a.n_mats; ++i) {
        for (int32_t u = 0; u < j.lanes; ++u) {
            if (a.n_mats > max_lane_mats || a.mats[i].e != epi::f32 || !aligned(j.out[i][u], 16)) {
                return reject("joint: lane outputs need F32-epilogue matrices (at most 2) and each lane's 16-byte "
                              "aligned buffers",
                              i);
            }
        }
    }
    for (int32_t i = 0; lane_x && i < a.n_mats; ++i) {
        if ((a.mats[i].f != fmt::bf16 && a.mats[i].f != fmt_q8_0f) || a.hmix != nullptr) {
            return reject("joint: per-lane activations need BF16 or Q8_0F matrices and no X-HMIX", i);
        }
    }
    for (int32_t u = 0; lane_x && u < j.lanes; ++u) {
        if (!aligned(j.x_f32[u], 16)) {
            return reject("joint: a lane's activations are not 16-byte aligned", -1);
        }
    }
    fset fs = fset::all;  // TTTS6
    if (!fset_of(a, fs)) {
        return false;
    }
    product_args l = a;
    l.conv = j.conv[0];
    for (int32_t i = 0; lane_out && i < a.n_mats; ++i) {
        l.mats[i].out = j.out[i][0];  // B = R's contract on lane 0's buffers
    }
    l.x_f32 = lane_x ? j.x_f32[0] : l.x_f32;
    joint_desc J;
    memset(&J, 0, sizeof(J));
    // B = R's contract on every matrix, X-HMIX lane 0 and lane 0's convolution: lone B = R's splits and checks, so a
    // switch-off joint launch is bitwise each lane's lone launch at B = R (FMS13)
    if (!describe(j.rows, l, J.L) || !steps_match(a, J.L)) {
        return false;
    }
    work_layout wl;
    if (!joint_layout_of(l, wl)) {
        return reject("joint: work layout", -1);
    }
    launch_desc & L = J.L;
    for (int32_t i = 0; i < a.n_mats; ++i) {
        L.mats[i].part_off = std::max(wl.mats[i].part_off, 0);
    }
    if (L.cnt != nullptr) {
        L.cnt = reinterpret_cast<uint32_t *>(static_cast<float *>(a.work) + wl.part_floats);
        L.route_cnt = L.route_cnt != nullptr ? L.cnt + wl.route_cnt : nullptr;
    }
    L.part4 = nullptr;
    J.lanes = j.lanes;
    J.hmix_lane = j.hmix_lane_floats;
    for (int32_t i = 0; lane_out && i < a.n_mats; ++i) {
        for (int32_t u = 0; u < j.lanes; ++u) {
            J.out[i][u] = j.out[i][u];
        }
    }
    for (int32_t u = 0; lane_x && u < j.lanes; ++u) {
        J.xf[u] = j.x_f32[u];
    }
    if (j.peer != nullptr) {
        const mat_desc & m0 = L.mats[0];
        if (a.n_mats != 1 || m0.e != static_cast<int32_t>(epi::f32) || m0.split < 2 ||
            m0.m != 2 * fn::xchg::words_half || lane_out || (j.peer_half != 0 && j.peer_half != 1) ||
            !aligned(j.peer, 16)) {
            return reject("joint: the producer's X-A send needs one F32 matrix of 2 halves, split, on a 16-byte "
                          "aligned slot",
                          0);
        }
        J.peer = j.peer;
        J.peer_half = j.peer_half;
        J.x16_err = j.x16_err;
    }
    if (a.hmix != nullptr && (j.hmix_lane_floats < fn::xchg::hmix_layout::slot_words || j.hmix_lane_floats % 4 != 0)) {
        return reject("joint: X-HMIX lanes' slots overlap or are not 16-byte aligned", -1);
    }
    if (L.conv_w != nullptr) {
        for (int32_t u = 0; u < j.lanes; ++u) {
            if (!aligned(j.conv[u].hist, 16) || j.conv[u].cur == nullptr) {
                return reject("joint: a lane's convolution history (16-byte aligned) and committed slot word", -1);
            }
            J.hist[u] = j.conv[u].hist;
            J.cur[u] = j.conv[u].cur;
        }
    }
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (a.mats[0].f == fmt_q8_0f) {  // TTTS3: describe held the launch to Q8_0F matrices (no X-HMIX, no router)
        if (j.peer != nullptr) {
            return reject("joint: Q8_0F matrices send no peer half", 0);
        }
        switch (j.lanes) {
            case 2:
                return launch_joint_q8f_u<2>(J, j.rows, st);
            case 3:
                return launch_joint_q8f_u<3>(J, j.rows, st);
            case 4:
                return launch_joint_q8f_u<4>(J, j.rows, st);
            case 5:
                return launch_joint_q8f_u<5>(J, j.rows, st);
            case 6:
                return launch_joint_q8f_u<6>(J, j.rows, st);
            case 7:
                return launch_joint_q8f_u<7>(J, j.rows, st);
            default:
                return launch_joint_q8f_u<8>(J, j.rows, st);
        }
    }
    if (j.router_tc && has_route(a)) { // FMS5 / QFFL7 7C
        const mat_desc & lm = L.mats[L.route_logits];
        const mat_desc & gm = L.mats[L.route_gate];
        const bool same_bf = lm.f == static_cast<int32_t>(fmt::bf16) && gm.f == static_cast<int32_t>(fmt::bf16);
        const bool same_f16 = lm.f == static_cast<int32_t>(fmt_f16) && gm.f == static_cast<int32_t>(fmt_f16);
        if (a.n_mats != 2 || L.k != rtc_k || a.route.logits < 0 || a.route.gate < 0 || (!same_bf && !same_f16) ||
            lm.m != route_experts || gm.m != 1 || lane_out || j.peer != nullptr || !aligned(a.work, 16)) {
            return reject("joint: the tensor-core router needs BF16 or F16 logits [K -> NE] and gate [K -> 1], "
                          "no lane outputs, no peer and a 16-byte aligned region",
                          -1);
        }
        float * work = static_cast<float *>(a.work) + rtc_at(wl);
        J.rtc_cnt = reinterpret_cast<uint32_t *>(work);
        J.rtc_part   = work + rtc_cnt_words;
    }
    if (j.group_meta != nullptr) {
        if (!has_route(a) || !aligned(j.group_meta, 16)) {
            return reject("joint: group_meta needs the router and a 16-byte aligned buffer", -1);
        }
        J.group_meta = j.group_meta;
        for (int32_t u = 0; u < j.lanes; ++u) {
            if (j.lane_meta[u] != nullptr && !aligned(j.lane_meta[u], 16)) {
                return reject("joint: lane_meta must be 16-byte aligned", -1);
            }
            J.lane_meta[u] = j.lane_meta[u];
        }
    }
    const bool rtc = j.router_tc && has_route(a);
    switch (j.lanes) {
        case 2:
            return launch_joint_u<2>(J, j.rows, rtc, j.dense_f16, fs, a.steps, st);
        case 3:
            return launch_joint_u<3>(J, j.rows, rtc, j.dense_f16, fs, a.steps, st);
        case 4:
            return launch_joint_u<4>(J, j.rows, rtc, j.dense_f16, fs, a.steps, st);
        case 5:
            return launch_joint_u<5>(J, j.rows, rtc, j.dense_f16, fs, a.steps, st);
        case 6:
            return launch_joint_u<6>(J, j.rows, rtc, j.dense_f16, fs, a.steps, st);
        case 7:
            return launch_joint_u<7>(J, j.rows, rtc, j.dense_f16, fs, a.steps, st);
        default:
            return launch_joint_u<8>(J, j.rows, rtc, j.dense_f16, fs, a.steps, st);
    }
}

} // namespace fn::dense
