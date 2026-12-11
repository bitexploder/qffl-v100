#include "fn/model/state.h"

#include "fn/kernels/dense/dense.h"
#include "fn/kernels/draft/draft.h"
#include "fn/kernels/experts/experts.h"
#include "fn/kernels/experts/experts_prompt.h"
#include "fn/kernels/gdn/gdn.h"
#include "fn/kernels/hc/hc.h"
#include "fn/kernels/head/head.h"
#include "fn/kernels/ple/ple.h"
#include "fn/kernels/qsa/attend.h"
#include "fn/kernels/qsa/qsa.h"
#include "fn/kernels/round/round.h"
#include "fn/kernels/samp/samp.h"
#include "fn/model/kv_tier.h"
#include "fn/model/layer.h"
#include "fn/model/prompt.h"
#include "fn/model/shapes.h"
#include "fn/xchg/xchg.h"

#include <algorithm>

namespace fn::model {

namespace {

int64_t align256(int64_t n) {
    return (n + 255) / 256 * 256;
}

part both(const std::string & name, int64_t bytes) {
    part p;
    p.name = name;
    p.bytes[0] = bytes;
    p.bytes[1] = bytes;
    return p;
}

part one(const std::string & name, int32_t card, int64_t bytes) {
    part p;
    p.name = name;
    p.bytes[card] = bytes;
    return p;
}

// the target indexer's owner: QSA ordinal % 2 (layer 3 is ordinal 0)
int32_t index_owner(int32_t layer) {
    return (layer / fn::full_attn_interval) % 2;
}

} // namespace

int64_t buffer_class::requested(int32_t card) const {
    int64_t n = 0;
    for (const part & p : parts) {
        n += p.bytes[card];
    }
    return n;
}

int64_t buffer_class::allocation(int32_t card) const {
    int64_t n = 0;
    for (const part & p : parts) {
        n += align256(p.bytes[card]);
    }
    return n;
}

int64_t buffer_class::offset(int32_t p, int32_t card) const {
    int64_t n = 0;
    for (int32_t i = 0; i < p; ++i) {
        n += align256(parts[i].bytes[card]);
    }
    return n;
}

int64_t pass_round_bytes() {
    return align256(sizeof(fn::round::desc)) + align256(sizeof(fn::round::state));
}

int64_t pass_commit_bytes() {
    return align256(int64_t(fn::round::max_err) * sizeof(void *));
}

static_assert(round_rows == fn::round::max_rows && round_rows == layer_max_rows, "SP2: one row capacity");

int64_t pass_embed_bytes() {
    constexpr int64_t own = fn::n_embd / 2;
    return align256(int64_t(round_rows) * 4 * own * 4) + align256(int64_t(round_rows) * 4 * 4) +
           align256(int64_t(round_rows) * own * 4);
}

int64_t pass_head_bytes() {
    constexpr int64_t own = fn::n_embd / 2;
    return align256(int64_t(round_rows) * fn::hc::n_mom * 4) + align256(int64_t(round_rows) * own * 4) +
           align256(int64_t(round_rows) * fn::n_embd * 4) + align256(int64_t(round_rows) * 2 * 4);
}

static_assert(gdn_record_step_bytes == int64_t(fn::gdn::rec_step_floats) * 4 &&
                  gdn_record_bytes == fn::gdn::records_bytes && gdn_banks == fn::gdn::n_bank,
              "ME11: state.h's GDN layout is gdn.h's");

int32_t window::gdn_layers() const {
    int32_t n = 0;
    for (int32_t l = lo; l <= hi; ++l) {
        n += l % fn::full_attn_interval != fn::full_attn_interval - 1 ? 1 : 0;
    }
    return n;
}

int32_t index_ring_layers(const window & w, int32_t card, bool draft_sparse, bool single) {
    int32_t n = 0;
    for (int32_t l = fn::full_attn_interval - 1; l < fn::n_layer; l += fn::full_attn_interval) {
        if (w.layer(l) && index_owner(l) == card) {
            ++n;
        }
    }
    if (draft_sparse && w.head && (!single || card == 0)) {
        ++n;
    }
    return n;
}

int64_t checkpoint_bytes(const state_params & p) {
    // TTTS1: the window's GDN layers, its PLE history (layer 1) and the draft's carry (the head)
    const int64_t gdn = int64_t(gdn_heads_card) * gdn_head_dim * gdn_head_dim * 4 + gdn_record_bytes / 2;
    const int64_t conv = int64_t(gdn_conv_channels_card) * gdn_conv_history * 4;
    const int64_t ple  = p.win.ple() ? int64_t(ple_channels_card) * (p.ple_conv_kernel - 1) * p.ple_ngram * 4 : 0;
    const int32_t rings = p.kv_window == 0 ? index_ring_layers(p.win, 0, p.draft_sparse, p.single) : 0;
    return int64_t(p.win.gdn_layers()) * (gdn + conv) + ple + (p.win.head ? int64_t(4) * (fn::n_embd / 2) * 4 : 0) +
           int64_t(rings) * fn::qsa::tail_keys_bytes;
}

int64_t bytes_per_cell(int32_t card, bool kv_q8, const window & w, bool draft_sparse, bool draft_kv_q8, bool idx_f16,
                       bool pooled) {
    // TTTS1 + QFFL-KVM1: the window's QSA layers (and their owned summaries), draft KV, and optional draft summaries
    int32_t qsa = 0, owned = 0;
    for (int32_t l = fn::full_attn_interval - 1; l < fn::n_layer; l += fn::full_attn_interval) {
        if (w.layer(l)) {
            ++qsa;
            owned += index_owner(l) == card ? 1 : 0;
        }
    }
    const int32_t s_stride = !kv_q8    ? 0
                             : pooled  ? kv_q8_scale_stride
                             : (draft_kv_q8 && w.head) ? (n_qsa_layers + 1) * 4
                                                       : n_qsa_layers * 4;
    const int64_t kv = kv_q8 ? int64_t(qsa) * 2 * kv_head_dim + int64_t(2) * s_stride * 2
                             : int64_t(qsa) * 2 * kv_head_dim * 2;
    int64_t draft_kv = 0;
    if (w.head) {
        if (draft_kv_q8) {
            const int32_t ds = kv_q8 ? 0 : (pooled ? kv_q8_scale_stride : 4);
            draft_kv = int64_t(2) * kv_head_dim + int64_t(2) * ds * 2;
        } else {
            draft_kv = int64_t(2) * kv_head_dim * 2;
        }
    }
    const int64_t sum_bpc = fn::qsa::head_dim * (idx_f16 ? 2 : 4) / fn::qsa::ratio;
    const int64_t index = int64_t(owned) * sum_bpc;
    const int64_t draft_index = (w.head && draft_sparse) ? sum_bpc : 0;
    return kv + draft_kv + index + draft_index;
}

bool host_class(const std::string & name, bool /* single */, bool kv_host) {
    // QFFL11b: BG3 checkpoints moved out of state_classes into prefiller's shared pinned DMA bounce + pageable pool.
    return name == "vision staging (VIS1)" || name == "vision host weights (VIS1B)" ||
           (kv_host && (name == "target KV (K0)" || name == "draft KV (F16)" || name == "target index keys (ME6)" ||
                        name == "draft index keys (ME6)"));
}

std::vector<buffer_class> state_classes(const state_params & p) {
    const int64_t cells = p.n_cells;
    const int32_t blocks = fn::qsa::blocks_complete(p.n_cells);
    std::vector<buffer_class> out;

    buffer_class kv{
        "target KV (K0)",
        p.kv_q8 ? "KV8 (q8): int8 K and V codes, 256 + 256 bytes a cell, one head a layer; FP16 scales a group of 64, "
                  "cell-major K and V scale rows of 64 (128 bytes each) for the 12 layers"
                : "kv-cache-design.md K0: BF16 K and V, 512 + 512 bytes a cell, one head a layer",
        {}};
    const int64_t kv_elem = p.kv_q8 ? 1 : 2;
    for (int32_t l = fn::full_attn_interval - 1; l < fn::n_layer; l += fn::full_attn_interval) {
        if (!p.win.layer(l)) {
            continue;  // TTTS1: the other box's layer
        }
        kv.parts.push_back(both("L" + std::to_string(l) + " K", cells * kv_head_dim * kv_elem));
        kv.parts.push_back(both("L" + std::to_string(l) + " V", cells * kv_head_dim * kv_elem));
    }
    if (p.kv_q8) {
        const int32_t s_stride = kv_scale_stride_of(p);
        static_assert(kv_q8_scale_stride >= (n_qsa_layers + 1) * 4, "KV8: pooled scale row holds target + draft");
        kv.parts.push_back(both("K scales", cells * s_stride * 2));
        kv.parts.push_back(both("V scales", cells * s_stride * 2));
    }
    out.push_back(kv);

    if (p.win.head) {  // TTTS1: the draft goes with the head
        const int64_t dk_elem = p.draft_kv_q8 ? 1 : 2;
        buffer_class dkv{
            "draft KV (F16)",
            p.draft_kv_q8 ? "QFFL-KVM1 K4 (q8): int8 L48 K and V codes, 256 + 256 B/cell (scales in target KV or below)"
                          : "kv-cache-design.md: the draft block's F16 K and V, one head a card",
            { both("L48 K", cells * kv_head_dim * dk_elem), both("L48 V", cells * kv_head_dim * dk_elem) }
        };
        if (p.draft_kv_q8 && !p.kv_q8) {
            const int32_t ds = draft_scale_stride_of(p);
            dkv.parts.push_back(both("L48 K scales", cells * ds * 2));
            dkv.parts.push_back(both("L48 V scales", cells * ds * 2));
        }
        out.push_back(std::move(dkv));
    }

    if (p.kv_window > 0) {
        const int64_t arena = kv_tier::arena_cells(p.kv_window, cells) * kv_head_dim * 2;
        out.push_back({"KV tier (ME1)",
                       "kv_tier.h: per card a K and a V arena of the 13 attention layers' windows (W cells each) and "
                       "the gather area (the whole slot while a prompt stages a layer), and the remap's tables",
                       {both("K arena", arena), both("V arena", arena), both("tables", kv_tier::table_bytes())}});
        // ME6: the raw index keys' device windows; their history is the two host classes below
        out.push_back({"index key windows (ME6)",
                       "kv_tier.h: per card a key arena of 7 windows (the 6 owned target layers, the draft) of W cells "
                       "x 128 BF16, or one prompt chunk and its first block if larger",
                       {both("key arena", kv_tier::key_arena_cells(p.kv_window) * fn::qsa::head_dim * 2)}});
    }
    // ME6: with the host-backed tier the raw index keys are their own (host) classes; otherwise QFFL-KVM1 K1 uses
    // standalone 16-cell rings in "index key rings" and keeps only per-cell summaries in the pooled index classes.
    const bool key_tier = p.kv_window > 0;
    const int64_t sum_bytes = static_cast<int64_t>(fn::qsa::summary_bytes(blocks, p.idx_f16));

    buffer_class index{"target index keys and summaries",
                       key_tier ? "qsa.h: summaries on the owner (ME6: raw keys in target index keys (ME6))"
                                : (p.idx_f16 ? "QFFL-KVM1 K1+K5: tiled FP16 summaries on the owner (raw keys in 16-cell rings)"
                                             : "QFFL-KVM1 K1: tiled F32 summaries on the owner (raw keys in 16-cell rings)"),
                       {}};
    buffer_class target_keys{
        "target index keys (ME6)", "qsa.h: raw keys BF16 [cell][128] on the owner (kv_tier.h)", {}};
    buffer_class key_rings{
        "index key rings", "QFFL-KVM1 K1: 16-cell BF16 index key rings (4 KiB/owned layer), non-pooled slot class", {}};
    for (int32_t l = fn::full_attn_interval - 1; l < fn::n_layer; l += fn::full_attn_interval) {
        if (!p.win.layer(l)) {
            continue;
        }
        const int32_t c = index_owner(l);
        if (key_tier) {
            target_keys.parts.push_back(one("L" + std::to_string(l) + " keys", c, cells * fn::qsa::head_dim * 2));
        } else {
            key_rings.parts.push_back(one("L" + std::to_string(l) + " key ring", c, fn::qsa::key_ring_bytes));
        }
        index.parts.push_back(one("L" + std::to_string(l) + " summaries", c, sum_bytes));
    }
    out.push_back(index);
    if (key_tier) {
        out.push_back(target_keys);
    }

    // QFFL-KVM1 K2: emit "draft index (SP2)" only when draft_sparse is true; per-cell summaries only (0 B VMM tail).
    // Card-1 read-only indexer weight copies move into non-slot engine class "draft index weights (SP2)" (0 B on single).
    if (p.win.head && p.draft_sparse) {
        buffer_class draft_index{
            "draft index (SP2)",
            p.idx_f16 ? "QFFL-KVM1 K2+K5: L48 tiled FP16 summaries (per-cell only; 0 VMM fixed tail)"
                      : "QFFL-KVM1 K2: L48 tiled F32 summaries (per-cell only; 0 VMM fixed tail)",
            { p.single ? one("L48 summaries", 0, sum_bytes) : both("L48 summaries", sum_bytes) }
        };
        out.push_back(std::move(draft_index));
        if (key_tier) {
            out.push_back({"draft index keys (ME6)",
                           "qsa.h: the draft index's raw keys BF16 [cell][128] on both cards (kv_tier.h)",
                           {both("L48 keys", cells * fn::qsa::head_dim * 2)}});
        } else {
            key_rings.parts.push_back(p.single ? one("L48 key ring", 0, fn::qsa::key_ring_bytes)
                                               : both("L48 key ring", fn::qsa::key_ring_bytes));
        }
        if (!p.single) {
            out.push_back({
                "draft index weights (SP2)",
                "QFFL-KVM1 K2: read-only card-1 copies of blk.48.indexer weights (non-slot engine class)",
                { one("indexer q_proj copy", 1, int64_t(fn::qsa::n_idx_head) * fn::qsa::head_dim * fn::n_embd * 2),
                  one("indexer k_proj copy", 1, int64_t(fn::qsa::head_dim) * fn::n_embd * 2),
                  one("indexer q_norm copy", 1, int64_t(fn::qsa::head_dim) * 4),
                  one("indexer k_norm copy", 1, int64_t(fn::qsa::head_dim) * 4) }
            });
        }
    }
    if (!key_tier && !key_rings.parts.empty()) {
        out.push_back(std::move(key_rings));
    }

    // DR1 Stage A's re-shard (98.68% of the subset's IDs fall in card 0's vocabulary shard): each card's copy of half
    // the draft subset's output.weight rows, filled at load by head::pack_draft_head from head::draft_ids
    if (p.win.head) {
        out.push_back({
            "draft head copy (DR1)",
            "head.h: 32,768 Q5_K rows of 2,560 (head::draft_head_bytes, 57,671,680 bytes) and their ID map, "
            "I32 [32,768], on each card",
            { both("draft head rows (Q5_K, packed)",
                   fn::head::draft_head_bytes(fn::head::n_draft_card, p.head_q8, p.head_q6)),
              both("draft head ID map", int64_t(fn::head::n_draft_card) * 4) }
        });
    }

    // ME11: two banks and two five-step record sets a layer and card (fn/kernels/gdn/gdn.h), in place of six versions
    buffer_class gdn{"GDN state",
                     "WP2 section 4: 24 heads x 128 x 128 F32 a layer and card; ME11: two banks (Ln) and two record "
                     "sets of 5 steps x 16,512 bytes (Ln records), selected by the round state's GDN word",
                     {}};
    for (int32_t l = 0; l < fn::n_layer; ++l) {
        if (l % fn::full_attn_interval != fn::full_attn_interval - 1 && p.win.layer(l)) {
            gdn.parts.push_back(both("L" + std::to_string(l),
                                     int64_t(gdn_banks) * gdn_heads_card * gdn_head_dim * gdn_head_dim * 4));
            gdn.parts.push_back(both("L" + std::to_string(l) + " records", gdn_record_bytes));
        }
    }
    out.push_back(gdn);

    buffer_class conv{"convolution histories",
                      "GDN: 5,120 channels x 3 positions F32 a layer and card; PLE (layer 1): 5,120 channels x "
                      "(conv_kernel - 1) x ngram positions F32 (qwen4exp.cpp build_ple); base + 5 row versions (SP2)",
                      {}};
    for (int32_t l = 0; l < fn::n_layer; ++l) {
        if (l % fn::full_attn_interval != fn::full_attn_interval - 1 && p.win.layer(l)) {
            conv.parts.push_back(both("L" + std::to_string(l) + " GDN",
                                      int64_t(gdn_versions) * gdn_conv_channels_card * gdn_conv_history * 4));
        }
    }
    const int64_t ple_hist = int64_t(p.ple_conv_kernel - 1) * p.ple_ngram;
    if (p.win.ple()) {
        conv.parts.push_back(both("L1 PLE", int64_t(gdn_versions) * ple_channels_card * ple_hist * 4));
    }
    out.push_back(conv);

    // the selection body U32 [B][517] and its offsets I32 [B + 1], q F32 [B][4][128]
    const int64_t select_io = int64_t(fn::qsa::max_rows) * fn::qsa::max_row_words * 4 +
                              int64_t(fn::qsa::max_rows + 1) * 4 +
                              int64_t(fn::qsa::max_rows) * fn::qsa::n_idx_head * fn::qsa::head_dim * 4;
    out.push_back(
        {"kernel workspaces and constants",
         "hc::workspace_bytes, experts::workspace_bytes, qsa::workspace_bytes and its select I/O (the "
         "selection body and offsets, q), the EX1 grid table, R2's layer_ws_bytes (a decode layer's "
         "activations, LP1's), LP1's dense_work_bytes (DP2's work) and dense::grid_bytes, gdn::workspace_bytes, "
         "qsa::attn::workspace_bytes",
         {both("HC sublayer (B <= 5)", (int64_t)fn::hc::workspace_bytes()),
          both("EX1 decode (B <= 5)", (int64_t)fn::experts::workspace_bytes()),
          both("QSA select scratch", (int64_t)fn::qsa::workspace_bytes(p.n_cells)), both("QSA select I/O (B <= 5)", select_io),
          both("EX1 grid table", (int64_t)fn::experts::grid_bytes),
          both("R2 layer activations (B <= 5)", (int64_t)layer_ws_bytes()),
          both("DP2 work (B <= 5)", (int64_t)dense_work_bytes()),
          both("DP2 grid table", (int64_t)fn::dense::grid_bytes),
          both("GDN core workspace", (int64_t)fn::gdn::workspace_bytes()),
          both("QSA attend workspace", (int64_t)fn::qsa::attn::workspace_bytes())}});
    // TG1: the pass's buffers outside the layers (fn/model/pass.h carves them)
    out.push_back(
        {"round and pass (TG1)",
         "round.h's descriptor, state (with SR1's committed slot) and commit error list; the PLE upload slot e "
         "[5][2560] F32 and "
         "ple::workspace_bytes; the embedding's boundary (hres [5][4][1280], hpost [5][4], hx [5][1280]); "
         "the hidden carry (FC-HEAD3) [5][4][1280]; the head's moments, mixed, full and greedy pairs; the "
         "logits [5][124160] F32; head::greedy_work_bytes (SP2: five rows)",
         {both("round descriptor and state", pass_round_bytes()), both("commit error list", pass_commit_bytes()),
          both("PLE upload slot (B <= 5)", int64_t(round_rows) * fn::n_embd * 4),
          both("PLE workspace", (int64_t)fn::ple::workspace_bytes()),
          both("embedding boundary (B <= 5)", pass_embed_bytes()),
          both("hidden carry (FC-HEAD3, B <= 5)", int64_t(round_rows) * 4 * (fn::n_embd / 2) * 4),
          both("head activations (B <= 5)", pass_head_bytes()),
          both("logits (B <= 5)", int64_t(round_rows) * fn::head::n_vocab_card * 4),
          both("greedy work", (int64_t)fn::head::greedy_work_bytes())}});
    // DR1 Stage C: the draft rounds' buffers outside the layer workspace (fn/model/draft.h carves them); the draft
    // rounds reuse the layer workspace, the embedding boundary, the head's moments and pairs and the greedy work
    if (p.win.head) {
        out.push_back({
            "draft round (DR1)",
            "draft.h: the retained carry and the draft's hidden output [4][1280] F32 (4 streams); X-DRAFT-IN's own "
            "payload [5][6408]; eh_proj's input codes [5][4][5120] and scales [5][4][160][2] and output [5][4][1280]; "
            "DA-TC's q16 [5][12][256] F16 and partials; the draft logits [4][32768] F32 and the head product's work "
            "(SP2: five catch-up rows, four steps)",
            { both("retained carry", int64_t(4) * (fn::n_embd / 2) * 4),
              both("draft hidden output", int64_t(4) * (fn::n_embd / 2) * 4),
              both("X-DRAFT-IN own payload", int64_t(fn::draft::max_rows) * fn::xchg::words_draft * 4),
              both("eh_proj input codes", int64_t(fn::draft::max_rows) * 4 * fn::draft::in_width),
              both("eh_proj input scales", int64_t(fn::draft::max_rows) * 4 * (fn::draft::in_width / 32) * 8),
              both("eh_proj output", int64_t(fn::draft::max_rows) * 4 * (fn::n_embd / 2) * 4),
              both("DA-TC q16", int64_t(fn::draft::max_rows) * fn::draft::n_head * 256 * 2),
              both("DA-TC partials", (int64_t) fn::draft::part_bytes()),
              both("draft logits", int64_t(fn::samp::max_drafts) * fn::head::n_draft_card * 4),
              both("draft head work", std::max<int64_t>(256, (int64_t) fn::head::logits_work_bytes(
                                                                 fn::head::n_draft_card, p.head_q8, p.head_q6))),
              both("select depth", 4) }
        });
    }
    // SM1: the sampler's per-slot state (samp.h): the options and decision record, the bias table and penalty counts
    // over the whole vocabulary (both cards hold them, so the re-sharded draft head reads them too), the window's ring
    // (up to the slot's capacity: penalty_last_n = -1), the retained q of 4 draft rows (SP2; kept lists, and the target
    // shard's probabilities on the full paths), and the sampler's workspace
    out.push_back(
        {"sampler (SM1)",
         "samp.h: params and record; bias and counts [248,320] each; the ring [cells] I32; q lists "
         "4 x sizeof(qlist); q shards [4][124160] F32; samp::workspace_bytes",
         {both("sampler params and record", align256(sizeof(fn::samp::params)) + align256(sizeof(fn::samp::record))),
          both("logit bias table", int64_t(fn::samp::n_vocab) * 4),
          both("penalty counts", int64_t(fn::samp::n_vocab) * 4), both("penalty ring", cells * 4),
          both("retained q lists", int64_t(fn::samp::max_drafts) * int64_t(sizeof(fn::samp::qlist))),
          both("retained q shards", int64_t(fn::samp::max_drafts) * fn::samp::n_card * 4),
          both("sampler workspace", (int64_t)fn::samp::workspace_bytes())}});
    // PF1 & PB1: sized by p.chunk_rows (QFFL-KVM1 K3: --fnfl-prompt-chunk 2048|4096|8192, default 8192).
    const int32_t cr = p.chunk_rows > 0 ? p.chunk_rows : prompt_chunk_rows;
    const int32_t hr = cr / 2;
    const int64_t pf_slot = int64_t(cr) * fn::n_embd * 4;
    out.push_back({"prefill staging (PF1)",
                   "FC-PLE1 at prompt rows: two slots of chunk_rows x n_embd F32 (one chunk's PLE input e)",
                   {p.single ? one("PLE staging slot 0", 0, pf_slot) : both("PLE staging slot 0", pf_slot),
                    p.single ? one("PLE staging slot 1", 0, pf_slot) : both("PLE staging slot 1", pf_slot)}});
    // PB1: the bulk prompt path's arena (fn/model/prompt.h: the streams, the messages, the family scratch) and the
    // replicas of the peer's HC and PLE coefficients (FC-PF3's replicated HC) and the draft's full norms
    out.push_back({"prefill arena (PB1)",
                   "prompt.h prompt_arena_bytes: S [chunk_rows][4][n_embd], embeddings, mixed rows, messages, scratch",
                   {part{"prompt arena",
                         {prompt_arena_bytes(cr, hr, p.single, 0, p.single_resident),
                          prompt_arena_bytes(cr, hr, p.single, 1, p.single_resident)}}}});
    out.push_back({ "HC and PLE replicas (PB1)",
                    "prompt.h prompt_replica_bytes: the peer's w_down, w_up and gamma of the 96 HC sublayers, its PLE "
                    "key, value, norms and taps, the draft's full enorm and hnorm",
                    { both("replicas", prompt_replica_bytes(p.single, p.ple_kv, p.ple_conv32)) } });
    return out;
}

bool slot_class(const std::string & name) {
    // MXMU1: with the host-backed tier each slot keeps its own history (the ME6 host keys) and device window.
    // QFFL-KVM1 K1: "index key rings" is a standalone non-pooled slot class (0 B VMM tail).
    return pooled_class(name) || name == "index key rings" || name == "GDN state" ||
           name == "convolution histories" || name == "round and pass (TG1)" || name == "draft round (DR1)" ||
           name == "sampler (SM1)" || name == "target index keys (ME6)" || name == "draft index keys (ME6)" ||
           name == "KV tier (ME1)" || name == "index key windows (ME6)";
}

bool pooled_class(const std::string & name) {
    return name == "target KV (K0)" || name == "draft KV (F16)" || name == "target index keys and summaries" ||
           name == "draft index (SP2)";
}

std::vector<buffer_class> lane_classes() {
    return {{"other-reader arena (MU1)",
             "prompt.h prompt_arena_bytes(4096, 2048): the other-reader lane's streams, messages, PLE history and "
             "family scratch",
             {both("lane arena", prompt_arena_bytes(lane_rows, lane_half_rows))}},
            {"other-reader staging (MU1)",
             "FC-PLE1 at prompt rows: one slot of 4,096 rows x 2,560 F32 (the lane's chunk's PLE input e)",
             {both("lane PLE staging", int64_t(lane_rows) * fn::n_embd * 4)}}};
}

int64_t vision_bplane_offset(int32_t rows) {
    return (int64_t(rows) * 16 + 255) / 256 * 256;
}

int64_t vision_plane_bytes(int32_t rows) {
    return vision_bplane_offset(rows) + (int64_t(rows) / 4 + 1) * 16;
}

std::vector<buffer_class> vision_classes(const vision_params & p) {
    // VIS1B (p.host_weights): encoder weights and scratch are 0 on device (borrowed per image); pinned host class holds shares.
    buffer_class w{ "vision weights (VIS1)",
                    "fn/vision/sizes.h weight_bytes: card 0 blocks 0-13 and the patch embedding, card 1 blocks 14-26 "
                    "and the merger; one box: the image token's embedding row (state.h vtr_*); Route B: 0 weight bytes",
                    {} };
    w.parts.push_back({
        "encoder weights", { p.host_weights ? 0 : p.weights[0], p.host_weights ? 0 : p.weights[1] }
    });
    w.parts.push_back(both("image token row (the draft)", p.token_row ? vision_token_row_bytes : 0));
    buffer_class d{ "vision work (VIS1)",
                    "fn/vision/sizes.h plan_scratch(16,384 patches); a lane's encoder rows 4,096 x n_embd F32, supplied "
                    "rows lane rows x (n_embd / 2) F32 and rope planes",
                    {} };
    d.parts.push_back(both("encoder scratch", p.host_weights ? 0 : p.scratch));
    for (int32_t l = 0; l < 2; ++l) {
        const bool        on   = l < p.lanes;
        const int32_t     rows = on ? p.lane_rows[l] : 0;
        const std::string n    = " (lane " + std::to_string(l) + ")";
        const bool        rw   = on && !p.planes_only;
        d.parts.push_back({
            "encoder rows" + n, { 0, rw ? int64_t(4096) * fn::n_embd * 4 : 0 }
        });
        d.parts.push_back(both("supplied rows" + n, rw ? int64_t(rows) * (fn::n_embd / 2) * 4 : 0));
        d.parts.push_back(both("rope planes" + n, on ? vision_plane_bytes(rows) : 0));
    }
    buffer_class h{ "vision staging (VIS1)",
                    "fn/vision/sizes.h patch_stage_bytes(16,384): one image's patch rows (card 0); each lane's two "
                    "plane upload slots",
                    {} };
    h.parts.push_back({
        "patch rows", { p.patch_stage, 0 }
    });
    for (int32_t l = 0; l < 2; ++l) {
        h.parts.push_back(both("plane slots (lane " + std::to_string(l) + ")",
                               l < p.lanes ? 2 * vision_plane_bytes(p.lane_rows[l]) : 0));
    }
    std::vector<buffer_class> out{ w, d, h };
    if (p.host_weights) {
        buffer_class hw{ "vision host weights (VIS1B)",
                         "Route B: each card's converted share (fn/vision/sizes.h weight_bytes), pinned host memory, "
                         "borrowed to device per image and freed when the image queue drains",
                         {} };
        hw.parts.push_back({
            "converted weights", { p.weights[0], p.weights[1] }
        });
        out.push_back(std::move(hw));
    }
    return out;
}

buffer_class chunk_class(int32_t chunk_rows) {
    // 3,072-row chunks run as two 1,536-row tiles whose buffers are live together (one tile's transfer beside the
    // other's compute); the fallback is one 1,536-row tile (fnfl-prefill-design.md section 3)
    const int32_t tiles = chunk_rows > fn::experts::ep_max_rows ? 2 : 1;
    const int64_t b = chunk_rows / tiles;
    buffer_class c{"prefill chunk buffers (" + std::to_string(chunk_rows) + " rows)",
                   "wp4/prefill-design.json memory_formulas (F32), per tile; EP1's ep_workspace_bytes once a chunk; "
                   "two input upload slots (fnfl-prefill-design.md section 2)",
                   {}};
    for (int32_t t = 0; t < tiles; ++t) {
        const std::string tn = "tile " + std::to_string(t) + " ";
        c.parts.push_back(both(tn + "two residual buffers", 2 * b * 4 * fn::n_embd * 4));
        c.parts.push_back(both(tn + "output partial and peer scratch", 2 * b * fn::n_embd * 4));
        c.parts.push_back(both(tn + "shared full input", b * fn::n_embd * 4));
        c.parts.push_back(both(tn + "GDN projected values (> QSA Q, gate, K, V)",
                               b * (gdn_conv_channels_card + gdn_heads_card * gdn_head_dim + 2 * gdn_heads_card) * 4));
        c.parts.push_back(both(tn + "retained hidden for the draft (own half)", b * 4 * (fn::n_embd / 2) * 4));
    }
    c.parts.push_back(both("EP1 workspace (" + std::to_string(b) + " rows)",
                           (int64_t)fn::experts::ep_workspace_bytes(static_cast<int32_t>(b))));
    c.parts.push_back(
        both("input upload slots x 2 (ids, positions, PLE input F32)", 2LL * chunk_rows * (4 + 4 + fn::n_embd * 4)));
    return c;
}

} // namespace fn::model
